"""Tests split from packages/microcosm-build/tests/test_us_scf_wealth.py."""

# ruff: noqa: F403, F405
import pathlib

from test_support.microcosm_build.us_scf_wealth import *


def test_stage_spec_loads_and_declares_outputs() -> None:
    spec = us_scf_wealth_stage_spec()
    assert isinstance(spec, SourceStageSpec)
    assert spec.stage == US_SCF_WEALTH_STAGE_NAME
    for column in (
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
    ):
        assert column in spec.outputs


def test_output_columns_are_the_ssi_countable_resource_leaves() -> None:
    assert US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS == (
        "bank_account_assets",
        "stock_assets",
        "bond_assets",
    )


def test_stock_target_sums_stocks_and_nmmf() -> None:
    assert SCF_FINANCIAL_ASSET_TARGET_COMPONENTS["stock_assets"] == ("stocks", "nmmf")
    assert SCF_FINANCIAL_ASSET_TARGET_COMPONENTS["bank_account_assets"] == ("liq",)
    assert SCF_FINANCIAL_ASSET_TARGET_COMPONENTS["bond_assets"] == ("bond",)


def test_net_worth_target_is_the_direct_signed_scf_anchor() -> None:
    assert SCF_NET_WORTH_TARGET_COMPONENTS == {"net_worth": ("networth",)}
    assert US_SCF_NET_WORTH_OUTPUT_COLUMNS == ("net_worth",)
    assert US_SCF_WEALTH_NONCONSTANT_HOUSEHOLD_COLUMNS == ("net_worth",)

    spec = us_scf_wealth_stage_spec()
    derivation = next(
        operation
        for operation in spec.operations
        if operation.kind == "derive"
        and "net_worth_anchor" in operation.parameters["outputs"]
    )
    assert derivation.parameters["net_worth_source_column"] == "networth"
    fit = next(
        operation
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
    )
    assert fit.parameters["net_worth_target"] == "networth"
    assert fit.parameters["net_worth_signed"] is True
    assert "utils/asset_imputation.py lines 15-19" in spec.notes
    assert "calibration/source_impute.py lines 1324-1338" in spec.notes


def test_load_donor_derives_targets_predictors_and_weight(tmp_path) -> None:
    raw = _raw_scf_summary()
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    donor = load_scf_2022_financial_asset_donor(path)
    for column in (
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
        *SCF_WEALTH_PREDICTORS,
        _DONOR_WEIGHT_COLUMN,
    ):
        assert column in donor.columns
    # stock_assets is the stocks + nmmf sum.
    expected_stock = raw["stocks"].to_numpy() + raw["nmmf"].to_numpy()
    np.testing.assert_allclose(
        np.sort(donor["stock_assets"].to_numpy()), np.sort(expected_stock), rtol=1e-6
    )
    # All weights positive; targets non-negative.
    assert (donor[_DONOR_WEIGHT_COLUMN] > 0).all()
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        assert (donor[column] >= 0).all()
    # Unlike the three SSI leaves, net worth is a signed direct carry.
    np.testing.assert_allclose(donor["net_worth"], raw["networth"], rtol=1e-6)
    assert (donor["net_worth"] < 0).any()
    assert (donor["net_worth"] > 0).any()


def test_load_donor_missing_column_raises(tmp_path) -> None:
    raw = _raw_scf_summary().drop(columns=["liq"])
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    with pytest.raises(ValueError, match="missing required column"):
        load_scf_2022_financial_asset_donor(path)


def test_replace_sentinels_zeroes_scf_missing_codes() -> None:
    series = pd.Series([-1.0, -7.0, -8.0, -9.0, 5_000.0, 0.0])
    cleaned = _replace_sentinels(series).to_numpy()
    np.testing.assert_array_equal(cleaned, [0.0, 0.0, 0.0, 0.0, 5_000.0, 0.0])


def test_recipient_cps_race_mapping() -> None:
    person = pd.DataFrame(
        {
            "PRDTRACE": [1, 2, 4, 3, 1, 5],
            "PRDTHSP": [0, 0, 0, 0, 2, 0],
        }
    )
    race = _recipient_cps_race(person)
    # White, Black, Asian, Other(race 3), Hispanic-overrides, Other(race 5).
    np.testing.assert_array_equal(race, [1.0, 2.0, 4.0, 7.0, 3.0, 7.0])


def test_household_head_mask_is_one_per_household_at_lowest_line() -> None:
    person = pd.DataFrame(
        {
            "person_household_id": [5, 5, 5, 9, 9],
            "A_LINENO": [3, 1, 2, 2, 1],
        }
    )
    mask = _household_head_mask(person)
    # Head of hh 5 is the A_LINENO==1 row (index 1); head of hh 9 is index 4.
    np.testing.assert_array_equal(mask, [False, True, False, False, True])
    assert mask.sum() == 2


def test_impute_head_carries_and_zeroes_non_heads() -> None:
    person = _person_rows(60)
    donor = _donor_table()
    result = impute_us_scf_financial_assets(person, donor, seed=42, n_estimators=20)
    assert list(result.columns) == list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
    assert len(result) == len(person)
    head_mask = _household_head_mask(person)
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        values = result[column].to_numpy()
        assert (values >= 0).all()  # non-negative
        # Every non-head person carries exactly $0 (head-carry).
        assert np.all(values[~head_mask] == 0.0)
    # Heads carry signal: bank assets are not all zero on the heads.
    assert result["bank_account_assets"].to_numpy()[head_mask].sum() > 0


def test_impute_is_deterministic_for_a_seed() -> None:
    person = _person_rows(40)
    donor = _donor_table()
    a = impute_us_scf_financial_assets(person, donor, seed=7, n_estimators=15)
    b = impute_us_scf_financial_assets(person, donor, seed=7, n_estimators=15)
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        np.testing.assert_array_equal(a[column].to_numpy(), b[column].to_numpy())


def test_sipp_scf_blend_is_deterministic_for_fixed_seed(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    repeated = impute_us_sipp_scf_financial_assets(
        person,
        sipp_scf_blend_case["scf_donor"],
        sipp_scf_blend_case["sipp_donor"],
        seed=int(sipp_scf_blend_case["seed"]),
        time_period=TIME_PERIOD,
        n_estimators=int(sipp_scf_blend_case["n_estimators"]),
    )
    np.testing.assert_array_equal(blended.to_numpy(), repeated.to_numpy())
    assert (
        blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
        == repeated.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    )


def test_seeded_household_source_share_is_50_50_within_tolerance(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(blended, pd.DataFrame)
    audit = blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert audit["scf_probability"] == FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY
    assert audit["scf_household_count"] > 0
    assert audit["sipp_household_count"] > 0
    assert 0.4 <= audit["scf_household_share"] <= 0.6

    household_ids = np.arange(1, 401)
    selected = financial_asset_source_is_scf(
        household_ids,
        seed=23,
        time_period=TIME_PERIOD,
    )
    reversed_selected = financial_asset_source_is_scf(
        household_ids[::-1],
        seed=23,
        time_period=TIME_PERIOD,
    )
    np.testing.assert_array_equal(selected, reversed_selected[::-1])
    assert 0.4 <= selected.mean() <= 0.6


def test_sipp_draws_have_lower_median_bank_assets_and_raise_low_tail(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(blended, pd.DataFrame)
    audit = blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert audit["sipp_selected_bank_median"] < audit["scf_selected_bank_median"]
    assert audit["blended_bank_low_tail_share"] > audit["scf_only_bank_low_tail_share"]


def test_blend_uses_one_complete_source_vector_and_reference_person_carry(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    blended = sipp_scf_blend_case["blended"]
    scf = sipp_scf_blend_case["scf"]
    sipp = sipp_scf_blend_case["sipp"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    assert isinstance(scf, pd.DataFrame)
    assert isinstance(sipp, pd.DataFrame)
    head_mask = _household_head_mask(person)
    selected_scf = financial_asset_source_is_scf(
        person.loc[head_mask, "person_household_id"],
        seed=int(sipp_scf_blend_case["seed"]),
        time_period=TIME_PERIOD,
    )
    source_mask = np.zeros(len(person), dtype=bool)
    source_mask[np.flatnonzero(head_mask)] = selected_scf
    expected = sipp.copy()
    expected.loc[source_mask, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)] = scf.loc[
        source_mask, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
    ].to_numpy()
    np.testing.assert_array_equal(blended.to_numpy(), expected.to_numpy())
    assert (
        blended.loc[~head_mask, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)]
        .eq(0.0)
        .all(axis=None)
    )


def test_impute_missing_donor_column_raises() -> None:
    person = _person_rows(10)
    donor = _donor_table().drop(columns=["bond_assets"])
    with pytest.raises(ValueError, match="donor table missing column"):
        impute_us_scf_financial_assets(person, donor, seed=0, n_estimators=10)


def test_impute_net_worth_is_signed_finite_and_household_aligned() -> None:
    person = _person_rows(200)
    household = _us_frame(person).table("household").iloc[::-1].copy()
    result = impute_us_scf_net_worth(
        person,
        household,
        _donor_table(),
        seed=42,
        n_estimators=20,
    )

    assert result.name == "net_worth"
    assert result.index.equals(household.index)
    assert np.isfinite(result.to_numpy()).all()
    assert (result > 0).any()
    assert (result < 0).any()
    assert result.nunique() > 1


def test_with_inputs_writes_asset_and_net_worth_columns() -> None:
    frame = _us_frame(_person_rows(60))
    donor = _donor_table()
    out = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    person = out.table("person")
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        assert column in person.columns
        assert person[column].to_numpy().dtype == np.float64
    assert person["bank_account_assets"].to_numpy().sum() > 0
    net_worth = out.table("household")["net_worth"]
    assert net_worth.to_numpy().dtype == np.float64
    assert net_worth.nunique() > 1
    assert (net_worth < 0).any()


def test_carry_signal_tolerates_a_single_constant_leaf() -> None:
    # Bond holdings are ~97% zero in the donor: a healthy draw on a small
    # frame can produce an all-zero bond column. That must NOT read as an
    # engine-default surface (per-leaf nonconstancy made pass-through
    # platform-dependent — the #510 CI failure). Only an all-leaves-constant
    # surface forces re-imputation.
    frame = _us_frame(_person_rows(60))
    donor = _donor_table()
    once = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )

    def _with_person(base, mutate):
        tables = {entity: base.table(entity).copy() for entity in base.entities}
        mutate(tables["person"])
        return Frame(
            tables,
            base.schema,
            {entity: base.weights_for(entity) for entity in base.weighted_entities},
        )

    def _zero_bond(person):
        person["bond_assets"] = 0.0

    degenerate_bond = _with_person(once, _zero_bond)
    twice = with_us_scf_wealth_inputs(
        degenerate_bond, seed=99, time_period=TIME_PERIOD, scf_donor=donor
    )
    np.testing.assert_array_equal(
        degenerate_bond.table("person")["bank_account_assets"].to_numpy(),
        twice.table("person")["bank_account_assets"].to_numpy(),
    )

    def _zero_all(person):
        for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
            person[column] = 0.0

    redrawn = with_us_scf_wealth_inputs(
        _with_person(once, _zero_all),
        seed=99,
        time_period=TIME_PERIOD,
        scf_donor=donor,
    )
    assert redrawn.table("person")["bank_account_assets"].to_numpy().sum() > 0

    def _distinct_constants(person):
        person["bank_account_assets"] = 5.0
        person["stock_assets"] = 3.0
        person["bond_assets"] = 0.0

    # Three DISTINCT constant leaves are still an untrustworthy surface:
    # flattened cross-leaf uniqueness would wave it through.
    reimputed = with_us_scf_wealth_inputs(
        _with_person(once, _distinct_constants),
        seed=99,
        time_period=TIME_PERIOD,
        scf_donor=donor,
    )
    bank = reimputed.table("person")["bank_account_assets"].to_numpy()
    assert np.unique(bank).size >= 2


def test_with_inputs_is_idempotent_when_signal_present() -> None:
    frame = _us_frame(_person_rows(60))
    donor = _donor_table()
    once = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    twice = with_us_scf_wealth_inputs(
        once, seed=99, time_period=TIME_PERIOD, scf_donor=donor
    )
    # Passing through untouched: the second call (different seed) does not
    # re-impute because the surface already carries signal.
    np.testing.assert_array_equal(
        once.table("person")["bank_account_assets"].to_numpy(),
        twice.table("person")["bank_account_assets"].to_numpy(),
    )
    np.testing.assert_array_equal(
        once.table("household")["net_worth"].to_numpy(),
        twice.table("household")["net_worth"].to_numpy(),
    )


def test_with_inputs_reimputes_when_bank_assets_constant() -> None:
    person = _person_rows(60)
    person["bank_account_assets"] = 0.0  # the engine-default landmine
    person["stock_assets"] = 0.0
    person["bond_assets"] = 0.0
    frame = _us_frame(person)
    donor = _donor_table()
    out = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    assert out.table("person")["bank_account_assets"].to_numpy().sum() > 0


def test_with_inputs_sipp_donor_heals_scf_only_surface_and_preserves_audit(
    monkeypatch,
) -> None:
    person = _person_rows(60)
    head_mask = _household_head_mask(person)
    for offset, column in enumerate(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS, start=1):
        person[column] = np.where(head_mask, np.arange(len(person)) + offset, 0.0)
    net_worth = np.linspace(10_000.0, 100_000.0, 60)
    net_worth[:6] *= -1.0
    frame = _us_frame(person, household_extra={"net_worth": net_worth})
    calls: list[tuple[int, int]] = []

    def fake_blend(
        recipient,
        scf_donor,
        sipp_donor,
        *,
        seed,
        time_period,
        n_estimators=100,
    ):
        del scf_donor, sipp_donor, n_estimators
        calls.append((seed, time_period))
        result = pd.DataFrame(
            {
                column: np.where(head_mask, 100.0 + position, 0.0)
                for position, column in enumerate(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
            },
            index=recipient.index,
        )
        result.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
            "schema_version": 1,
            "seed": seed,
            "time_period": time_period,
            "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
        }
        return result

    monkeypatch.setattr(
        scf_wealth_runtime,
        "impute_us_sipp_scf_financial_assets",
        fake_blend,
    )
    out = with_us_scf_wealth_inputs(
        frame,
        seed=23,
        time_period=TIME_PERIOD,
        scf_donor=pd.DataFrame(),
        sipp_donor=pd.DataFrame(),
    )

    assert calls == [(23, TIME_PERIOD)]
    assert out.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["seed"] == 23
    assert (out.table("person").loc[~head_mask, "bank_account_assets"] == 0.0).all()
    repeated = with_us_scf_wealth_inputs(
        out,
        seed=23,
        time_period=TIME_PERIOD,
        scf_donor=pd.DataFrame(),
        sipp_donor=pd.DataFrame(),
    )
    assert repeated is out
    assert calls == [(23, TIME_PERIOD)]


def test_with_inputs_heals_nonfinite_net_worth_without_redrawing_assets() -> None:
    once = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(60)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    tables = {entity: once.table(entity).copy() for entity in once.entities}
    original_assets = tables["person"]["bank_account_assets"].to_numpy().copy()
    tables["household"].loc[tables["household"].index[0], "net_worth"] = np.inf
    damaged = Frame(
        tables,
        once.schema,
        {entity: once.weights_for(entity) for entity in once.weighted_entities},
    )

    healed = with_us_scf_wealth_inputs(
        damaged,
        seed=99,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )

    np.testing.assert_array_equal(
        healed.table("person")["bank_account_assets"].to_numpy(), original_assets
    )
    assert np.isfinite(healed.table("household")["net_worth"]).all()


def test_signal_gate_passes_on_imputed_surface() -> None:
    frame = _us_frame(_person_rows(200))
    donor = _donor_table()
    out = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    gate = us_scf_wealth_signal_gate(out)
    assert gate.passed, gate.failures


def test_signal_gate_observes_seeded_sipp_scf_blend(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    base = _us_frame(person)
    tables = {entity: base.table(entity).copy() for entity in base.entities}
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        tables["person"][column] = blended[column].to_numpy(dtype=np.float64)
    tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = dict(
        blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    )
    net_worth = np.linspace(10_000.0, 250_000.0, len(tables["household"]))
    net_worth[:24] *= -1.0
    tables["household"]["net_worth"] = net_worth
    frame = Frame(
        tables,
        base.schema,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
    )

    gate = us_scf_wealth_signal_gate(frame, require_sipp_blend=True)
    assert gate.passed, gate.failures
    assert gate.details["financial_asset_blend"]["scf_household_count"] > 0
    assert gate.details["financial_asset_blend"]["sipp_household_count"] > 0

    failed_tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    failed_audit = dict(failed_tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
    failed_audit["scf_only_bank_low_tail_share"] = failed_audit[
        "blended_bank_low_tail_share"
    ]
    failed_tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = failed_audit
    no_low_tail_gain = Frame(
        failed_tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )
    failed_gate = us_scf_wealth_signal_gate(
        no_low_tail_gain,
        require_sipp_blend=True,
    )
    assert not failed_gate.passed
    assert any(
        "low-tail share did not increase" in failure for failure in failed_gate.failures
    )


def test_signal_gate_fails_when_columns_missing() -> None:
    frame = _us_frame(_person_rows(4))
    gate = us_scf_wealth_signal_gate(frame)
    assert not gate.passed
    assert any("missing" in f for f in gate.failures)


def test_signal_gate_fails_on_constant_zero_surface() -> None:
    person = _person_rows(20)
    person["bank_account_assets"] = 0.0
    person["stock_assets"] = 0.0
    person["bond_assets"] = 0.0
    frame = _us_frame(
        person,
        household_extra={"net_worth": np.zeros(20, dtype=np.float64)},
    )
    gate = us_scf_wealth_signal_gate(frame)
    assert not gate.passed
    assert any("constant" in f or "nonzero share" in f for f in gate.failures)


def test_signal_gate_requires_signed_net_worth_support() -> None:
    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    tables["household"]["net_worth"] = (
        np.abs(tables["household"]["net_worth"].to_numpy()) + 1.0
    )
    positive_only = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )

    gate = us_scf_wealth_signal_gate(positive_only)
    assert not gate.passed
    assert any("net_worth negative share" in failure for failure in gate.failures)


def test_summary_reports_shares_and_bands() -> None:
    frame = _us_frame(_person_rows(200))
    out = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=_donor_table()
    )
    summary = us_scf_wealth_summary(out)
    assert 0.0 <= summary["bank_account_assets_nonzero_share"] <= 1.0
    assert "bank_nonzero_share_band" in summary
    assert summary["unique_counts"]["bank_account_assets"] >= 2
    assert summary["net_worth_unique_count"] >= 2
    assert 0.0 < summary["net_worth_negative_share"] < 1.0
    assert 0.0 < summary["net_worth_positive_share"] < 1.0


def test_fetch_returns_cached_file_without_network(tmp_path) -> None:
    cached = tmp_path / "rscfp2022.dta"
    cached.write_bytes(b"stub")
    # A pre-existing non-empty cache file is returned as-is (no network call).
    # Verification is disabled so the stub is trusted; the point of this test is
    # the no-network cache-return path, not the pin.
    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=None,
        expected_zip_sha256=None,
    )
    assert result == cached
    assert result.read_bytes() == b"stub"


def test_fetch_reuses_cache_only_when_member_sha_matches(tmp_path) -> None:
    from microcosm.build.us_runtime.scf_wealth import _sha256_hexdigest

    cached = tmp_path / "rscfp2022.dta"
    cached.write_bytes(b"pinned-payload")
    pinned = _sha256_hexdigest(b"pinned-payload")
    # A cache hit whose digest matches the pin is returned without a network
    # call (any network attempt in this offline test would raise).
    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=pinned,
        expected_zip_sha256=None,
    )
    assert result == cached
    assert result.read_bytes() == b"pinned-payload"


def _serve_zip(monkeypatch, member: str, member_bytes: bytes) -> bytes:
    """Make ``urllib.request.urlopen`` serve a zip holding one member."""

    import io
    import urllib.request
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, member_bytes)
    payload = buffer.getvalue()

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Response(payload))
    return payload


def _cache_files(directory) -> dict[str, bytes]:
    """Every file in a cache directory but the install lock, with its bytes."""

    return {
        p.name: p.read_bytes()
        for p in directory.iterdir()
        if p.name != ".rscfp2022.dta.lock"
    }


def test_fetch_keeps_a_stale_member_and_installs_the_new_one(
    tmp_path, monkeypatch
) -> None:
    from microcosm.build.us_runtime.scf_wealth import _sha256_hexdigest

    cached = tmp_path / "rscfp2022.dta"
    cached.write_bytes(b"the member pinned before the reissue")
    old_digest = _sha256_hexdigest(cached.read_bytes())
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"the reissue")

    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=_sha256_hexdigest(b"the reissue"),
        expected_zip_sha256=_sha256_hexdigest(payload),
    )

    assert result == cached
    assert _cache_files(tmp_path) == {
        "rscfp2022.dta": b"the reissue",
        f"rscfp2022.dta.{old_digest}": b"the member pinned before the reissue",
    }


def test_fetch_defaults_to_the_module_pins() -> None:
    import inspect

    from microcosm.build.us_runtime import scf_wealth

    parameters = inspect.signature(fetch_scf_2022_summary_extract).parameters
    assert parameters["expected_member_sha256"].default == (
        scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256
    )
    assert parameters["expected_zip_sha256"].default == (
        scf_wealth.SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256
    )


def _cached_member(tmp_path, payload: bytes = b"old member"):
    target = tmp_path / "rscfp2022.dta"
    target.write_bytes(payload)
    return target


def test_install_twice_keeps_the_old_member_once(tmp_path) -> None:
    # Two runs that both hashed the old member before either installed: the
    # second finds the new bytes in place and changes nothing.
    from microcosm.build.us_runtime.scf_wealth import (
        _install_verified_member,
        _sha256_hexdigest,
    )

    target = _cached_member(tmp_path)
    _install_verified_member(target, b"new member")
    _install_verified_member(target, b"new member")

    assert _cache_files(tmp_path) == {
        "rscfp2022.dta": b"new member",
        f"rscfp2022.dta.{_sha256_hexdigest(b'old member')}": b"old member",
    }


class _HalfWriter:
    """A file object that writes half of what it is given, then fails."""

    def __init__(self, stream):
        self._stream = stream

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stream.close()
        return False

    def write(self, data):
        self._stream.write(data[: len(data) // 2])
        self._stream.flush()
        raise OSError("injected: stream write failed partway")

    def __getattr__(self, name):
        return getattr(self._stream, name)


@pytest.mark.parametrize("failing", ["stream-write", "fsync", "publish"])
def test_install_failure_leaves_the_old_member_in_place(
    tmp_path, monkeypatch, failing: str
) -> None:
    import os

    from microcosm.build.us_runtime.scf_wealth import _install_verified_member

    target = _cached_member(tmp_path)
    real_fdopen = os.fdopen
    real_replace = os.replace

    def half_writing_fdopen(fd, mode="r", *args, **kwargs):
        stream = real_fdopen(fd, mode, *args, **kwargs)
        return _HalfWriter(stream) if "w" in mode else stream

    def fail_fsync(fd):
        raise OSError("injected: fsync failed after a complete write")

    def fail_publish(src, dst, *args, **kwargs):
        if os.fspath(dst) == os.fspath(target):
            raise OSError("injected: publish failed")
        return real_replace(src, dst, *args, **kwargs)

    if failing == "stream-write":
        monkeypatch.setattr(os, "fdopen", half_writing_fdopen)
    elif failing == "fsync":
        monkeypatch.setattr(os, "fsync", fail_fsync)
    else:
        monkeypatch.setattr(os, "replace", fail_publish)

    with pytest.raises(OSError, match="injected"):
        _install_verified_member(target, b"new member")

    files = _cache_files(tmp_path)
    assert files.pop("rscfp2022.dta") == b"old member"
    assert set(files.values()) <= {b"old member"}
    assert not [name for name in files if name.endswith(".partial")]


def test_install_removes_partials_an_interrupted_run_left(tmp_path) -> None:
    from microcosm.build.us_runtime.scf_wealth import _install_verified_member

    target = _cached_member(tmp_path, b"new member")
    (tmp_path / ".rscfp2022.dta.k3x9.partial").write_bytes(b"new mem")

    _install_verified_member(target, b"new member")

    assert _cache_files(tmp_path) == {"rscfp2022.dta": b"new member"}


def test_install_never_overwrites_a_file_under_the_keep_name(tmp_path) -> None:
    from microcosm.build.us_runtime.scf_wealth import (
        _install_verified_member,
        _sha256_hexdigest,
    )

    target = _cached_member(tmp_path)
    keep = f"rscfp2022.dta.{_sha256_hexdigest(b'old member')}"
    (tmp_path / keep).write_bytes(b"something else")

    _install_verified_member(target, b"new member")

    assert _cache_files(tmp_path) == {
        "rscfp2022.dta": b"new member",
        keep: b"something else",
        f"{keep}.1": b"old member",
    }


def test_install_copies_where_hard_links_are_refused(tmp_path, monkeypatch) -> None:
    import os

    from microcosm.build.us_runtime.scf_wealth import (
        _install_verified_member,
        _sha256_hexdigest,
    )

    def refuse_link(*args, **kwargs):
        raise PermissionError("injected: no hard links here")

    monkeypatch.setattr(os, "link", refuse_link)
    target = _cached_member(tmp_path)

    _install_verified_member(target, b"new member")

    assert _cache_files(tmp_path) == {
        "rscfp2022.dta": b"new member",
        f"rscfp2022.dta.{_sha256_hexdigest(b'old member')}": b"old member",
    }


def _refuse_links(monkeypatch, before_refusing=None) -> None:
    """Make ``os.link`` refuse, as on a file system without hard links."""

    import os

    calls = []

    def refuse_link(src, dst, *args, **kwargs):
        calls.append(dst)
        if before_refusing is not None and len(calls) == 1:
            before_refusing(dst)
        raise PermissionError("injected: no hard links here")

    monkeypatch.setattr(os, "link", refuse_link)


def test_install_never_follows_a_symlink_at_the_keep_name(tmp_path) -> None:
    # A symlink from the keep name to the member itself reads as the old
    # bytes, but it is not a copy: once the member is replaced it would read
    # as the new bytes. The old bytes take the next name instead.
    from microcosm.build.us_runtime.scf_wealth import (
        _install_verified_member,
        _sha256_hexdigest,
    )

    target = _cached_member(tmp_path)
    keep = tmp_path / f"rscfp2022.dta.{_sha256_hexdigest(b'old member')}"
    keep.symlink_to(target.name)

    _install_verified_member(target, b"new member")

    assert target.read_bytes() == b"new member"
    assert keep.is_symlink() and keep.readlink() == pathlib.Path(target.name)
    suffixed = tmp_path / f"{keep.name}.1"
    assert not suffixed.is_symlink()
    assert suffixed.read_bytes() == b"old member"


@pytest.mark.parametrize("pointing_at", ["the member", "nothing"])
def test_install_copy_never_replaces_a_symlink_at_the_keep_name(
    tmp_path, monkeypatch, pointing_at: str
) -> None:
    from microcosm.build.us_runtime.scf_wealth import (
        _install_verified_member,
        _sha256_hexdigest,
    )

    _refuse_links(monkeypatch)
    target = _cached_member(tmp_path)
    keep = tmp_path / f"rscfp2022.dta.{_sha256_hexdigest(b'old member')}"
    link_target = target.name if pointing_at == "the member" else "missing.dta"
    keep.symlink_to(link_target)

    _install_verified_member(target, b"new member")

    assert target.read_bytes() == b"new member"
    assert keep.is_symlink() and keep.readlink() == pathlib.Path(link_target)
    suffixed = tmp_path / f"{keep.name}.1"
    assert not suffixed.is_symlink()
    assert suffixed.read_bytes() == b"old member"


def test_install_copy_never_replaces_an_entry_made_while_it_copies(
    tmp_path, monkeypatch
) -> None:
    # Another writer, one that ignores the install lock, takes the keep name
    # after it was found free. The copy leaves that file alone.
    from microcosm.build.us_runtime.scf_wealth import (
        _install_verified_member,
        _sha256_hexdigest,
    )

    _refuse_links(
        monkeypatch,
        before_refusing=lambda dst: pathlib.Path(dst).write_bytes(b"outside writer"),
    )
    target = _cached_member(tmp_path)
    keep = f"rscfp2022.dta.{_sha256_hexdigest(b'old member')}"

    _install_verified_member(target, b"new member")

    assert _cache_files(tmp_path) == {
        "rscfp2022.dta": b"new member",
        keep: b"outside writer",
        f"{keep}.1": b"old member",
    }


def test_install_removes_a_copy_it_could_not_finish(tmp_path, monkeypatch) -> None:
    import os

    from microcosm.build.us_runtime.scf_wealth import _install_verified_member

    _refuse_links(monkeypatch)
    target = _cached_member(tmp_path)

    def fail_fsync(fd):
        raise OSError("injected: fsync failed")

    monkeypatch.setattr(os, "fsync", fail_fsync)

    with pytest.raises(OSError, match="injected"):
        _install_verified_member(target, b"new member")

    assert _cache_files(tmp_path) == {"rscfp2022.dta": b"old member"}


def test_install_holds_the_cache_lock_while_it_publishes(tmp_path, monkeypatch) -> None:
    import fcntl
    import os

    from microcosm.build.us_runtime.scf_wealth import _install_verified_member

    target = _cached_member(tmp_path)
    real_replace = os.replace
    observed = []

    def replace_and_probe_lock(src, dst, *args, **kwargs):
        if os.fspath(dst) == os.fspath(target):
            with (tmp_path / ".rscfp2022.dta.lock").open("a+b") as other:
                try:
                    fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    observed.append("held")
                else:
                    observed.append("free")
                    fcntl.flock(other.fileno(), fcntl.LOCK_UN)
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace_and_probe_lock)
    _install_verified_member(target, b"new member")

    assert observed == ["held"]


@pytest.mark.parametrize("bad", ["zip", "member"])
def test_fetch_leaves_the_cache_as_it_was_when_a_download_fails_its_pin(
    tmp_path, monkeypatch, bad: str
) -> None:
    from microcosm.build.us_runtime.scf_wealth import _sha256_hexdigest

    cached = tmp_path / "rscfp2022.dta"
    cached.write_bytes(b"an older member")
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"a changed file")

    with pytest.raises(ValueError, match="failed sha-256 verification"):
        fetch_scf_2022_summary_extract(
            cache_dir=tmp_path,
            expected_member_sha256=(
                _sha256_hexdigest(b"a changed file")
                if bad == "zip"
                else _sha256_hexdigest(b"the pinned member")
            ),
            expected_zip_sha256=(
                _sha256_hexdigest(b"another zip")
                if bad == "zip"
                else _sha256_hexdigest(payload)
            ),
        )

    assert _cache_files(tmp_path) == {"rscfp2022.dta": b"an older member"}


def test_summary_extract_pins_factor_and_manifest_artifact() -> None:
    # microcosm#1368: the Fed replaced scfp2022s.zip on 2026-10-09 with a file
    # in 2025 dollars and reissued it on 2026-11-18; the member pinned before
    # the reissue and the original 2022-dollar member stay readable by name.
    from microcosm.build.us_runtime import scf_wealth

    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256 == (
        "474753142e74a474a93a46de2a3ffa3c11ba716fef6467006fe2413f31d23e79"
    )
    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256 == (
        "ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a"
    )
    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256 == (
        "6ff73d5206ed9344a955ba66f8edee2d9f74297188f03e823346413cfacfc4e0"
    )
    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256 == (
        "6b8dd2d935a76ed225ddebc80fb2db22a467f0c80d9a1acaa67b4584aa4bafd1"
    )
    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR == 4789 / 4376
    manifest_artifact = next(
        artifact
        for artifact in us_scf_wealth_stage_spec().artifacts
        if artifact.get("member") == scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER
    )
    assert manifest_artifact["sha256"] == (
        scf_wealth.SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256
    )
    assert manifest_artifact["member_sha256"] == (
        scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256
    )


# The eight columns the Fed restated in 2025 dollars, stated here so that a
# column dropped from the module's list fails the conversion test.
_DOLLAR_COLUMNS = (
    "liq",
    "stocks",
    "nmmf",
    "bond",
    "networth",
    "wageinc",
    "intdivinc",
    "ssretinc",
)

_PIN_BY_READ_CASE = {
    "republished": "SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256",
    "republished_17_nov": "SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256",
    "original": "SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256",
}


@pytest.mark.parametrize(
    "case", ["republished", "republished_17_nov", "original", "other"]
)
def test_read_converts_only_the_republished_extract(
    tmp_path, monkeypatch, case: str
) -> None:
    from microcosm.build.us_runtime import scf_wealth

    raw = _raw_scf_summary()
    raw.loc[0, "liq"] = -1.0  # a missing-data sentinel keeps its code
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    digest = scf_wealth._sha256_hexdigest(path.read_bytes())
    if case in _PIN_BY_READ_CASE:
        monkeypatch.setattr(scf_wealth, _PIN_BY_READ_CASE[case], digest)

    read = scf_wealth.read_scf_2022_summary_extract(path)

    assert set(_DOLLAR_COLUMNS) <= set(raw.columns)
    converted = case in ("republished", "republished_17_nov")
    divisor = 4789 / 4376 if converted else 1.0
    for column in _DOLLAR_COLUMNS:
        expected = raw[column].to_numpy(dtype=np.float64) / divisor
        if column == "liq":
            expected[0] = -1.0
        np.testing.assert_allclose(read[column].to_numpy(), expected, rtol=1e-12)
    for column in raw.columns:
        if column not in _DOLLAR_COLUMNS:
            np.testing.assert_array_equal(
                read[column].to_numpy(), raw[column].to_numpy()
            )
    assert read.attrs[scf_wealth.SCF_2022_SUMMARY_EXTRACT_READ_ATTR] == {
        "member_sha256": digest,
        "dollars": {
            "republished": "2025_dollars_converted_to_2022_dollars",
            "republished_17_nov": "2025_dollars_converted_to_2022_dollars",
            "original": "2022_dollars",
            "other": "unpinned_file_read_as_is",
        }[case],
    }


@pytest.mark.parametrize("case", sorted(_PIN_BY_READ_CASE))
def test_require_pinned_accepts_each_pinned_member(
    tmp_path, monkeypatch, case: str
) -> None:
    from microcosm.build.us_runtime import scf_wealth

    path = tmp_path / "rscfp2022.dta"
    path.write_bytes(b"a pinned member")
    digest = scf_wealth._sha256_hexdigest(b"a pinned member")
    monkeypatch.setattr(scf_wealth, _PIN_BY_READ_CASE[case], digest)

    assert scf_wealth.require_pinned_scf_2022_summary_extract(path) == digest
    if case == "republished":
        assert (
            scf_wealth.require_pinned_scf_2022_summary_extract(
                path, require_current=True
            )
            == digest
        )
    else:
        with pytest.raises(ValueError, match="the fetch verified"):
            scf_wealth.require_pinned_scf_2022_summary_extract(
                path, require_current=True
            )


def test_require_pinned_refuses_an_unpinned_member(tmp_path) -> None:
    from microcosm.build.us_runtime import scf_wealth

    path = tmp_path / "rscfp2022.dta"
    path.write_bytes(b"a file the Fed might reissue")
    digest = scf_wealth._sha256_hexdigest(path.read_bytes())

    with pytest.raises(ValueError, match=digest):
        scf_wealth.require_pinned_scf_2022_summary_extract(path)


def test_read_with_an_expected_digest_reads_only_those_bytes(tmp_path) -> None:
    from microcosm.build.us_runtime import scf_wealth

    path = tmp_path / "rscfp2022.dta"
    _raw_scf_summary().to_stata(path, write_index=False)
    checked = scf_wealth._sha256_hexdigest(path.read_bytes())

    read = scf_wealth.read_scf_2022_summary_extract(
        path, expected_member_sha256=checked
    )
    assert (
        read.attrs[scf_wealth.SCF_2022_SUMMARY_EXTRACT_READ_ATTR]["member_sha256"]
        == checked
    )

    # The file changes after the check: the read refuses it.
    _raw_scf_summary().head(10).to_stata(path, write_index=False)
    with pytest.raises(ValueError, match=checked):
        scf_wealth.read_scf_2022_summary_extract(path, expected_member_sha256=checked)
    with pytest.raises(ValueError, match=checked):
        scf_wealth.load_scf_2022_financial_asset_donor(
            path, expected_member_sha256=checked
        )


def test_read_parses_the_bytes_it_hashed(tmp_path, monkeypatch) -> None:
    # The file changes after the reader hashes it and before pandas parses:
    # the result still comes from the bytes that were hashed.
    from microcosm.build.us_runtime import scf_wealth

    path = tmp_path / "rscfp2022.dta"
    original = _raw_scf_summary()
    original.to_stata(path, write_index=False)
    checked = scf_wealth._sha256_hexdigest(path.read_bytes())
    real_read_stata = pd.read_stata

    def swap_then_parse(source, *args, **kwargs):
        original.assign(liq=original["liq"] + 1.0).to_stata(path, write_index=False)
        return real_read_stata(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_stata", swap_then_parse)
    read = scf_wealth.read_scf_2022_summary_extract(
        path, expected_member_sha256=checked
    )

    np.testing.assert_array_equal(read["liq"].to_numpy(), original["liq"].to_numpy())


def test_read_infers_compression_from_the_file_name(tmp_path) -> None:
    from microcosm.build.us_runtime import scf_wealth

    raw = _raw_scf_summary()
    plain = tmp_path / "rscfp2022.dta"
    compressed = tmp_path / "rscfp2022.dta.gz"
    raw.to_stata(plain, write_index=False)
    raw.to_stata(compressed, write_index=False)
    assert compressed.read_bytes()[:2] == b"\x1f\x8b"

    from_compressed = scf_wealth.read_scf_2022_summary_extract(compressed)
    from_plain = scf_wealth.read_scf_2022_summary_extract(plain)
    # The digests differ, since the bytes on disk differ; the data do not.
    from_compressed.attrs, from_plain.attrs = {}, {}
    pd.testing.assert_frame_equal(from_compressed, from_plain)


@pytest.mark.parametrize("version", [114, 118])
def test_read_parses_raw_stata_under_a_compressed_name(tmp_path, version: int) -> None:
    from microcosm.build.us_runtime import scf_wealth

    raw = _raw_scf_summary()
    plain = tmp_path / "rscfp2022.dta"
    misnamed = tmp_path / "rscfp2022.dta.gz"
    raw.to_stata(plain, write_index=False, version=version)
    raw.to_stata(misnamed, write_index=False, compression=None, version=version)
    assert misnamed.read_bytes() == plain.read_bytes()

    from_misnamed = scf_wealth.read_scf_2022_summary_extract(
        misnamed,
        expected_member_sha256=scf_wealth._sha256_hexdigest(misnamed.read_bytes()),
    )
    pd.testing.assert_frame_equal(
        from_misnamed, scf_wealth.read_scf_2022_summary_extract(plain)
    )
