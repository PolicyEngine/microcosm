"""Tests split from packages/microcosm-build/tests/test_us_weeks_unemployed.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_weeks_unemployed import *


def test_public_stage_contract_is_exactly_manifest_pinned() -> None:
    spec = us_weeks_unemployed_stage_spec()

    assert spec.stage == "weeks_unemployed_input"
    assert [operation.kind for operation in spec.operations] == [
        "read_table",
        "derive_weeks_unemployed",
        "impute_weeks_unemployed_to_puf_support",
    ]
    assert dict(spec.operations[0].parameters) == WEEKS_UNEMPLOYED_READ_PARAMETERS
    assert dict(spec.operations[1].parameters) == WEEKS_UNEMPLOYED_DERIVE_PARAMETERS
    assert (
        dict(spec.operations[2].parameters)
        == WEEKS_UNEMPLOYED_PUF_IMPUTATION_PARAMETERS
    )
    # microcosm#2340: no rule ties the PUF half's weeks to benefits, and
    # benefits still predict them.
    assert "zero_unless" not in spec.operations[2].parameters
    assert "unemployment_compensation" in spec.operations[2].parameters["predictors"]
    artifact = next(
        item
        for item in spec.artifacts
        if item.get("member") == ASEC_2023_WEEKS_UNEMPLOYED_MEMBER
    )
    assert artifact["size_bytes"] == ASEC_2023_WEEKS_UNEMPLOYED_ZIP_SIZE_BYTES
    assert artifact["sha256"] == ASEC_2023_WEEKS_UNEMPLOYED_ZIP_SHA256
    assert artifact["member_size_bytes"] == ASEC_2023_WEEKS_UNEMPLOYED_MEMBER_SIZE_BYTES
    assert artifact["member_crc32"] == ASEC_2023_WEEKS_UNEMPLOYED_MEMBER_CRC32
    assert artifact["member_sha256"] == ASEC_2023_WEEKS_UNEMPLOYED_MEMBER_SHA256


def test_loader_verifies_zip_member_identity_and_attaches_audit(tmp_path: Path) -> None:
    path, pins = _mini_source(tmp_path)

    source = load_asec_2023_weeks_unemployed_source(
        path,
        **pins,
        expected_rows=3,
        expected_unique_keys=3,
    )

    assert tuple(source.columns) == ASEC_2023_WEEKS_UNEMPLOYED_SOURCE_COLUMNS
    assert source["PERIDNUM"].str.len().eq(22).all()
    assert source["LKWEEKS"].tolist() == [0, 4, -1]
    assert source.attrs["source_audit"] == {
        "raw_rows": 3,
        "unique_keys": 3,
        "positive_rows": 1,
        "niu_rows": 1,
        "minimum": -1,
        "maximum": 4,
        "weighted_source_share": pytest.approx(1 / 3),
        "weighted_weeks": pytest.approx(8.0),
        "pinned_transform": 0,
    }


def test_fetch_verifies_both_parent_and_member_and_reuses_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    member = _person_csv()
    payload = _zip_bytes(member)
    pins = _pins(payload, member)
    calls = 0

    def _urlopen(_request: object, *, timeout: int) -> io.BytesIO:
        nonlocal calls
        assert timeout == 180
        calls += 1
        return io.BytesIO(payload)

    monkeypatch.setattr(module.urllib.request, "urlopen", _urlopen)
    result = fetch_asec_2023_weeks_unemployed_source(tmp_path, **pins, chunk_size=17)
    assert result.read_bytes() == member
    assert calls == 1

    result_again = fetch_asec_2023_weeks_unemployed_source(
        tmp_path, **pins, chunk_size=17
    )
    assert result_again == result
    assert calls == 1


@pytest.mark.parametrize("tamper", ["parent", "member"])
def test_loader_rejects_tampered_source(
    tmp_path: Path,
    tamper: str,
) -> None:
    path, pins = _mini_source(tmp_path)
    if tamper == "parent":
        path.write_bytes(path.read_bytes() + b"tamper")
    else:
        pins["expected_member_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="SHA-256|byte length"):
        load_asec_2023_weeks_unemployed_source(
            path,
            **pins,
            expected_rows=3,
            expected_unique_keys=3,
        )


def test_loader_rejects_duplicate_or_non_fixed_width_person_keys(
    tmp_path: Path,
) -> None:
    raw = pd.read_csv(io.BytesIO(_person_csv()), dtype={"PERIDNUM": "string"})
    raw.loc[1, "PERIDNUM"] = raw.loc[0, "PERIDNUM"]
    member = raw.to_csv(index=False).encode()
    payload = _zip_bytes(member)
    path = tmp_path / "duplicate.zip"
    path.write_bytes(payload)

    with pytest.raises(ValueError, match="unique|duplicate"):
        load_asec_2023_weeks_unemployed_source(
            path,
            **_pins(payload, member),
            expected_rows=3,
            expected_unique_keys=3,
        )

    raw.loc[1, "PERIDNUM"] = "123"
    member = raw.to_csv(index=False).encode()
    payload = _zip_bytes(member)
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="22-digit"):
        load_asec_2023_weeks_unemployed_source(
            path,
            **_pins(payload, member),
            expected_rows=3,
            expected_unique_keys=3,
        )


def test_fill_repairs_only_2022_and_accepts_cloned_duplicate_peridnum() -> None:
    source = pd.DataFrame(
        {
            "PH_SEQ": [101, 102],
            "P_SEQ": [1, 1],
            "A_LINENO": [1, 1],
            "PERIDNUM": [f"{value:022d}" for value in (1, 2)],
            "LKWEEKS": [7, 9],
        }
    )
    person = pd.DataFrame(
        {
            "source_year": [2022, 2023, 2022],
            "source_household_id": [101, 999, 101],
            "P_SEQ": [1, 1, 1],
            "A_LINENO": [1, 1, 1],
            "PERIDNUM": [f"{value:022d}" for value in (1, 3, 1)],
            "LKWEEKS": [np.nan, 11.0, np.nan],
            "person_support_channel": ["asec", "asec", "puf_tax_detail"],
        }
    )

    result = fill_asec_2022_weeks_unemployed_source(person, source)

    assert result["LKWEEKS"].tolist() == [7.0, 11.0, 7.0]
    assert person["LKWEEKS"].isna().sum() == 2


def test_fill_prefers_raw_source_household_id_over_transformed_ph_seq() -> None:
    source = pd.DataFrame(
        {
            "PH_SEQ": [32],
            "P_SEQ": [1],
            "A_LINENO": [1],
            "PERIDNUM": ["0000000000000000000001"],
            "LKWEEKS": [7],
        }
    )
    person = pd.DataFrame(
        {
            "source_year": [2022],
            # Pooled PH_SEQ is globally transformed; source_household_id is raw.
            "PH_SEQ": [112_033],
            "source_household_id": [32],
            "P_SEQ": [1],
            "A_LINENO": [1],
            "PERIDNUM": ["0000000000000000000001"],
            "LKWEEKS": [np.nan],
        }
    )

    result = fill_asec_2022_weeks_unemployed_source(person, source)

    assert result["LKWEEKS"].tolist() == [7.0]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"PERIDNUM": "0000000000000000000099"}, "does not cover"),
        ({"source_household_id": 999}, "identity mismatch"),
        ({"LKWEEKS": 8.0}, "disagrees"),
    ],
)
def test_fill_fails_closed_on_key_identity_or_existing_value_mismatch(
    mutation: dict[str, object],
    message: str,
) -> None:
    source = pd.DataFrame(
        {
            "PH_SEQ": [101],
            "P_SEQ": [1],
            "A_LINENO": [1],
            "PERIDNUM": ["0000000000000000000001"],
            "LKWEEKS": [7],
        }
    )
    row: dict[str, object] = {
        "source_year": 2022,
        "source_household_id": 101,
        "P_SEQ": 1,
        "A_LINENO": 1,
        "PERIDNUM": "0000000000000000000001",
        "LKWEEKS": np.nan,
    }
    row.update(mutation)

    with pytest.raises(ValueError, match=message):
        fill_asec_2022_weeks_unemployed_source(pd.DataFrame([row]), source)


def test_direct_carry_maps_only_minus_one_and_rejects_invalid_values() -> None:
    operation = _operation("derive_weeks_unemployed")
    source = pd.DataFrame({"LKWEEKS": [-1, 0, 1, 51, 52]})

    result = derive_us_weeks_unemployed_from_manifest(source, operation, None)

    assert result[_OUTPUT].tolist() == [0, 0, 1, 51, 52]
    for bad in (np.nan, np.inf, -2, 53, 1.5):
        with pytest.raises(SourceRuntimeError, match="integer -1 or 0--52"):
            derive_us_weeks_unemployed_from_manifest(
                pd.DataFrame({"LKWEEKS": [bad]}), operation, None
            )


def test_puf_qrf_uses_seed_weights_round_clip_and_keeps_weeks_without_benefits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _CapturingQRF.instances.clear()
    _CapturingQRF.prediction = pd.DataFrame({_OUTPUT: [1.6, 80.4]})
    monkeypatch.setattr(module, "QRF", _CapturingQRF)
    context = SourceRuntimeContext(
        SourceRuntimeConfig(seed=918, target_year=2024), tables={}
    )

    result = impute_us_weeks_unemployed_to_puf_support_from_manifest(
        _imputation_table(),
        _operation("impute_weeks_unemployed_to_puf_support"),
        context,
    )

    # The last person gets no benefits and keeps the draw, clipped to 52.
    assert result[_OUTPUT].tolist() == [0.0, 6.0, 2.0, 52.0]
    fitted = _CapturingQRF.instances[-1]
    assert (fitted.n_estimators, fitted.seed) == (100, 918)
    assert fitted.predictors == [*_REQUIRED_PREDICTORS, "unemployment_compensation"]
    assert fitted.weights.tolist() == [2.0, 3.0]


def _survey_half_and_its_copy(rows: int = 3_000) -> pd.DataFrame:
    """A survey half with a known share of weeks, and a PUF half that copies it.

    One person in 30 has weeks looking for work, and one in ten of those gets
    benefits, so a draw that works gives the share back and a rule that needs
    benefits loses about nine tenths of it.
    """

    rng = np.random.default_rng(2340)
    weeks = np.zeros(rows, dtype=np.float64)
    carriers = rng.choice(rows, size=rows // 30, replace=False)
    weeks[carriers] = rng.integers(1, 52, size=carriers.size)
    benefits = np.zeros(rows, dtype=np.float64)
    benefits[carriers[: carriers.size // 10]] = 4_000.0
    head = rng.random(rows) < 0.6
    half = pd.DataFrame(
        {
            "person_weight": rng.uniform(500.0, 1_500.0, size=rows),
            _OUTPUT: weeks,
            _PREFIX + "age": rng.integers(16, 80, size=rows).astype(np.float64),
            _PREFIX + "is_male": rng.random(rows) < 0.5,
            _PREFIX + "tax_unit_is_joint": rng.random(rows) < 0.4,
            _PREFIX + "is_tax_unit_head": head,
            _PREFIX + "is_tax_unit_spouse": ~head,
            _PREFIX + "is_tax_unit_dependent": np.zeros(rows, dtype=bool),
            _PREFIX + "unemployment_compensation": benefits,
        }
    )
    return pd.concat(
        [
            half.assign(person_support_channel="asec"),
            half.assign(person_support_channel="puf_tax_detail"),
        ],
        ignore_index=True,
    )


def test_puf_draw_gives_a_copy_of_the_survey_half_its_weeks_back() -> None:
    """The known-answer test of microcosm#2340, with a real fit."""

    table = _survey_half_and_its_copy()
    result = impute_us_weeks_unemployed_to_puf_support_from_manifest(
        table,
        _operation("impute_weeks_unemployed_to_puf_support"),
        SourceRuntimeContext(SourceRuntimeConfig(seed=0), tables={}),
    )

    puf = table["person_support_channel"].eq("puf_tax_detail")
    pd.testing.assert_series_equal(result.loc[~puf, _OUTPUT], table.loc[~puf, _OUTPUT])
    weights = table.loc[puf, "person_weight"].to_numpy()
    known = table.loc[puf, _OUTPUT].to_numpy()
    drawn = result.loc[puf, _OUTPUT].to_numpy()
    without_benefits = (
        table.loc[puf, _PREFIX + "unemployment_compensation"].eq(0.0).to_numpy()
    )
    assert 0.6 < weights[drawn > 0].sum() / weights[known > 0].sum() < 1.6
    assert 0.6 < weights @ drawn / (weights @ known) < 1.6
    # Most of the people with weeks get no benefits, as in the survey half.
    assert (
        weights[(drawn > 0) & without_benefits].sum() > 0.5 * weights[drawn > 0].sum()
    )


def test_puf_qrf_omits_uc_predictor_when_source_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _CapturingQRF.instances.clear()
    _CapturingQRF.prediction = pd.DataFrame({_OUTPUT: [-2.4, 99.0]})
    monkeypatch.setattr(module, "QRF", _CapturingQRF)

    result = impute_us_weeks_unemployed_to_puf_support_from_manifest(
        _imputation_table(include_uc=False),
        _operation("impute_weeks_unemployed_to_puf_support"),
        SourceRuntimeContext(SourceRuntimeConfig(seed=1), tables={}),
    )

    assert result[_OUTPUT].tolist() == [0.0, 6.0, 0.0, 52.0]
    assert _CapturingQRF.instances[-1].predictors == list(_REQUIRED_PREDICTORS)


@pytest.mark.parametrize(
    ("prediction", "message"),
    [
        (pd.DataFrame({_OUTPUT: [np.nan, 2.0]}), "nonfinite"),
        (pd.DataFrame({"wrong": [1.0, 2.0]}), "missing"),
        (pd.DataFrame({_OUTPUT: [1.0]}), "expected 2"),
    ],
)
def test_puf_qrf_rejects_adversarial_predictions(
    monkeypatch: pytest.MonkeyPatch,
    prediction: pd.DataFrame,
    message: str,
) -> None:
    _CapturingQRF.prediction = prediction
    monkeypatch.setattr(module, "QRF", _CapturingQRF)

    with pytest.raises(SourceRuntimeError, match=message):
        impute_us_weeks_unemployed_to_puf_support_from_manifest(
            _imputation_table(),
            _operation("impute_weeks_unemployed_to_puf_support"),
            SourceRuntimeContext(SourceRuntimeConfig(seed=1), tables={}),
        )


def test_puf_qrf_caps_training_at_5000_with_build_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row_count = 5_003
    frame = pd.DataFrame(
        {
            "person_support_channel": ["asec"] * row_count + ["puf_tax_detail"] * 2,
            "person_weight": np.arange(1, row_count + 3, dtype=np.float64),
            _OUTPUT: np.resize([0.0, 4.0], row_count + 2),
        }
    )
    for index, predictor in enumerate(_REQUIRED_PREDICTORS):
        frame[_PREFIX + predictor] = np.arange(row_count + 2) + index
    _CapturingQRF.instances.clear()
    _CapturingQRF.prediction = pd.DataFrame({_OUTPUT: [1.0, 2.0]})
    monkeypatch.setattr(module, "QRF", _CapturingQRF)

    impute_us_weeks_unemployed_to_puf_support_from_manifest(
        frame,
        _operation("impute_weeks_unemployed_to_puf_support"),
        SourceRuntimeContext(SourceRuntimeConfig(seed=42), tables={}),
    )

    fitted = _CapturingQRF.instances[-1]
    assert fitted.training is not None
    assert len(fitted.training) == 5_000
    assert fitted.weights is not None
    assert len(fitted.weights) == 5_000


def test_wrapper_runs_before_and_after_support_cloning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "us_weeks_unemployed_stage_spec", _stage_spec)
    direct = with_us_weeks_unemployed(_frame(channels=False), seed=7, time_period=2024)
    assert direct.table("person")[_OUTPUT].tolist() == [2, 4]

    _CapturingQRF.prediction = pd.DataFrame({_OUTPUT: [3.2, 9.8]})
    monkeypatch.setattr(module, "QRF", _CapturingQRF)
    supported = with_us_weeks_unemployed(_frame(), seed=7, time_period=2024)
    assert supported.table("person")[_OUTPUT].tolist() == [2.0, 4.0, 3.0, 10.0]


def test_signal_gate_requires_exact_asec_and_nondefault_integer_both_channels() -> None:
    frame = _gate_frame()
    assert us_weeks_unemployed_signal_gate(frame).passed

    person = frame.table("person").copy()
    person.loc[0, _OUTPUT] = 3.0
    bad = module._replace_person_table(frame, person)
    gate = us_weeks_unemployed_signal_gate(bad)
    assert not gate.passed
    assert any("reconciliation" in failure for failure in gate.failures)

    person = frame.table("person").copy()
    person.loc[1_000, _OUTPUT] = 1.5
    bad = module._replace_person_table(frame, person)
    gate = us_weeks_unemployed_signal_gate(bad)
    assert not gate.passed
    assert any("noninteger" in failure for failure in gate.failures)

    person = frame.table("person").copy()
    person.loc[person["person_support_channel"].eq("puf_tax_detail"), _OUTPUT] = 0.0
    bad = module._replace_person_table(frame, person)
    gate = us_weeks_unemployed_signal_gate(bad)
    assert not gate.passed
    assert any("puf_tax_detail" in failure for failure in gate.failures)


def test_signal_gate_accepts_puf_weeks_without_benefits() -> None:
    frame = _gate_frame()
    summary = us_weeks_unemployed_summary(frame)

    assert summary["channel_roster"] == ["asec", "puf_tax_detail"]
    assert summary["source_rows"] == 1_000
    assert summary["source_reconciliation_rows"] == 1_000
    assert summary["uc_constraint_rows"] == 0
    assert summary["uc_constraint_mismatch_count"] == 0
    person = frame.table("person")
    puf_carriers = person.loc[
        person["person_support_channel"].eq("puf_tax_detail") & person[_OUTPUT].gt(0.0)
    ]
    assert puf_carriers["unemployment_compensation"].eq(0.0).sum() == 48
    assert us_weeks_unemployed_signal_gate(frame).passed


def test_signal_gate_refuses_a_puf_half_whose_weeks_need_benefits() -> None:
    """The half microcosm#2340 reports: weeks only for people with benefits."""

    frame = _gate_frame()
    person = frame.table("person").copy()
    puf = person["person_support_channel"].eq("puf_tax_detail")
    person.loc[puf & person["unemployment_compensation"].le(0.0), _OUTPUT] = 0.0

    gate = us_weeks_unemployed_signal_gate(module._replace_person_table(frame, person))

    assert gate.details["channels"]["puf_tax_detail"]["positive_share"] == 0.006
    assert len(gate.failures) == 2
    assert "puf_tax_detail weeks_unemployed positive share" in gate.failures[0]
    assert "puf_tax_detail weeks_unemployed weighted mean weeks" in gate.failures[1]


def test_signal_gate_grades_the_puf_half_as_the_survey_half_and_census_rows_apart() -> (
    None
):
    legacy = us_weeks_unemployed_summary(_gate_frame())["channels"]
    stacked = us_weeks_unemployed_summary(_stacked_gate_frame())["channels"]

    for band in ("positive_share_band", "weighted_mean_weeks_band"):
        survey = legacy["asec"][band]
        assert legacy["puf_tax_detail"][band] == survey
        for name in ("asec", "puf_tax_detail", "acs_puf_tax_detail"):
            assert stacked[name][band] == survey
    assert stacked["acs"]["positive_share_band"] == [0.001, 0.03]
    assert stacked["acs"]["weighted_mean_weeks_band"] == [0.01, 0.5]


def _stacked_rows(person: pd.DataFrame, channel: str, *, clones: bool) -> pd.Series:
    return person["person_support_channel"].eq(channel) & (
        person["person_support_clone_index"].gt(0).eq(clones)
    )


def test_signal_gate_refuses_a_pooled_puf_half_whose_weeks_need_benefits() -> None:
    """A pooled base is not drawn again at release, so the check must see its half.

    Averaged with the native survey rows, the ASEC clones' lost weeks still reach
    the survey half's floors.
    """

    frame = _stacked_gate_frame()
    person = frame.table("person").copy()
    clones = _stacked_rows(person, "asec", clones=True)
    person.loc[clones & person["unemployment_compensation"].le(0.0), _OUTPUT] = 0.0
    asec = person.loc[person["person_support_channel"].eq("asec"), _OUTPUT]
    assert asec.gt(0.0).mean() == 0.022
    assert asec.mean() == pytest.approx(0.374)

    gate = us_weeks_unemployed_signal_gate(module._replace_person_table(frame, person))

    assert gate.details["channels"]["puf_tax_detail"]["positive_share"] == 0.008
    assert len(gate.failures) == 2
    assert "puf_tax_detail weeks_unemployed positive share" in gate.failures[0]
    assert "puf_tax_detail weeks_unemployed weighted mean weeks" in gate.failures[1]


def test_signal_gate_grades_census_clones_apart_from_native_census_rows() -> None:
    """Census clones learn from the PUF half; native Census rows keep the rule."""

    frame = _stacked_gate_frame()
    person = frame.table("person").copy()
    natives = person.index[_stacked_rows(person, "acs", clones=False)]
    clones = person.index[_stacked_rows(person, "acs", clones=True)]
    person.loc[natives[:19], [_OUTPUT, "unemployment_compensation"]] = 12.0
    person.loc[clones[:39], _OUTPUT] = 16.0
    census = person["person_support_channel"].eq("acs")
    # Native rows at 2.9% and clones at 3.9% are each within their own limits.
    # Together they are over the native rows' 3% ceiling.
    assert person.loc[census, _OUTPUT].gt(0.0).mean() == 0.034
    assert us_weeks_unemployed_signal_gate(
        module._replace_person_table(frame, person)
    ).passed

    # Clones that lose their weeks fail on their own.
    person.loc[clones[6:], _OUTPUT] = 0.0
    gate = us_weeks_unemployed_signal_gate(module._replace_person_table(frame, person))
    assert len(gate.failures) == 2
    assert all(item.startswith("acs_puf_tax_detail ") for item in gate.failures)


def test_signal_gate_derives_stacked_asec_acs_roster_and_reviewed_scopes() -> None:
    frame = _stacked_gate_frame()
    gate = us_weeks_unemployed_signal_gate(frame)
    summary = gate.details

    assert gate.passed
    # Each source's native rows, then its clones.
    assert summary["channel_roster"] == [
        "asec",
        "puf_tax_detail",
        "acs",
        "acs_puf_tax_detail",
    ]
    rows = {name: channel["rows"] for name, channel in summary["channels"].items()}
    assert rows == {
        "asec": 500,
        "puf_tax_detail": 500,
        "acs": 1_000,
        "acs_puf_tax_detail": 1_000,
    }
    assert summary["source_rows"] == 1_000
    assert summary["source_reconciliation_rows"] == 500
    assert summary["source_invalid"] == 0
    assert summary["source_mismatch_count"] == 0
    # The 1,000 native Census rows. The 500 ASEC clones left the scope with
    # microcosm#2340, and eight of them have weeks without benefits.
    assert summary["uc_constraint_rows"] == 1_000
    assert summary["uc_constraint_mismatch_count"] == 0


def test_signal_gate_stacked_source_and_uc_checks_ignore_unowned_rows() -> None:
    frame = _stacked_gate_frame()
    person = frame.table("person").copy()
    acs_clone = person["person_support_channel"].eq("acs")
    person.loc[acs_clone, "LKWEEKS"] = 99.0
    ignored = module._replace_person_table(frame, person)
    assert us_weeks_unemployed_signal_gate(ignored).passed

    asec_clone_one = person["person_support_channel"].eq("asec") & person[
        "person_support_clone_index"
    ].eq(1)
    person.loc[person.index[asec_clone_one][0], "LKWEEKS"] = 99.0
    invalid_source = us_weeks_unemployed_signal_gate(
        module._replace_person_table(frame, person)
    )
    assert not invalid_source.passed
    assert invalid_source.details["source_invalid"] == 1

    person = frame.table("person").copy()
    acs_native = person["person_support_channel"].eq("acs") & person[
        "person_support_clone_index"
    ].eq(0)
    person.loc[person.index[acs_native][0], _OUTPUT] = 1.0
    uc_mismatch = us_weeks_unemployed_signal_gate(
        module._replace_person_table(frame, person)
    )
    assert not uc_mismatch.passed
    assert uc_mismatch.details["uc_constraint_mismatch_count"] == 1


def test_signal_gate_rejects_collapsed_puf_share_and_weighted_weeks() -> None:
    frame = _gate_frame()
    person = frame.table("person").copy()
    puf = person["person_support_channel"].eq("puf_tax_detail")
    person.loc[puf, _OUTPUT] = 0.0
    first_puf = person.index[puf][0]
    person.loc[first_puf, _OUTPUT] = 16.0
    collapsed_share = module._replace_person_table(frame, person)

    gate = us_weeks_unemployed_signal_gate(collapsed_share)

    assert not gate.passed
    assert any("positive share" in failure for failure in gate.failures)

    person.loc[puf, _OUTPUT] = 0.0
    person.loc[person.index[puf][:40], _OUTPUT] = 1.0
    collapsed_weeks = module._replace_person_table(frame, person)

    gate = us_weeks_unemployed_signal_gate(collapsed_weeks)

    assert not gate.passed
    assert not any("positive share" in failure for failure in gate.failures)
    assert any("weighted mean weeks" in failure for failure in gate.failures)


def test_pinned_weighted_weeks_tolerates_only_binary_float_residue() -> None:
    audit = {
        "raw_rows": ASEC_2023_WEEKS_UNEMPLOYED_RAW_ROWS,
        "unique_keys": ASEC_2023_WEEKS_UNEMPLOYED_UNIQUE_KEYS,
        "positive_rows": ASEC_2023_WEEKS_UNEMPLOYED_POSITIVE_ROWS,
        "weighted_source_share": ASEC_2023_WEEKS_UNEMPLOYED_WEIGHTED_SOURCE_SHARE,
        "weighted_weeks": ASEC_2023_WEEKS_UNEMPLOYED_WEIGHTED_WEEKS + 2e-8,
    }
    module._assert_pinned_source_audit(audit)
    audit["weighted_weeks"] = ASEC_2023_WEEKS_UNEMPLOYED_WEIGHTED_WEEKS + 2e-6
    with pytest.raises(ValueError, match="weighted_weeks"):
        module._assert_pinned_source_audit(audit)


def test_optional_full_pinned_source_audit() -> None:
    candidates = [
        Path(value).expanduser()
        for value in (
            os.environ.get("POPULACE_ASEC_2023_WEEKS_SOURCE", ""),
            str(
                Path.home()
                / ".cache"
                / "microcosm"
                / "cps"
                / "asec_2023"
                / "asecpub23csv.zip"
            ),
            "/private/tmp/asecpub23csv.zip",
        )
        if value
    ]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        pytest.skip("pinned ASEC 2023 archive is not mounted")

    source = load_asec_2023_weeks_unemployed_source(path)
    audit = source.attrs["source_audit"]
    assert audit["pinned_transform"]
    assert audit["raw_rows"] == ASEC_2023_WEEKS_UNEMPLOYED_RAW_ROWS
    assert audit["unique_keys"] == ASEC_2023_WEEKS_UNEMPLOYED_UNIQUE_KEYS
    assert audit["positive_rows"] == ASEC_2023_WEEKS_UNEMPLOYED_POSITIVE_ROWS
    assert audit["weighted_source_share"] == pytest.approx(
        ASEC_2023_WEEKS_UNEMPLOYED_WEIGHTED_SOURCE_SHARE, abs=1e-12
    )
    assert audit["weighted_weeks"] == pytest.approx(
        ASEC_2023_WEEKS_UNEMPLOYED_WEIGHTED_WEEKS, abs=1e-6
    )
