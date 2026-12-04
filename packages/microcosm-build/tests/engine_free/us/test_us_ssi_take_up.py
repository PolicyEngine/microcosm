"""Tests split from packages/microcosm-build/tests/test_us_ssi_take_up.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_ssi_take_up import *


def test_stage_contract_pins_archived_method_and_band_structure() -> None:
    spec = us_ssi_take_up_stage_spec()
    assert spec.stage == US_SSI_TAKE_UP_STAGE_NAME
    assert spec.source == SSI_TAKE_UP_SSA_SOURCE_URL
    assert spec.outputs == (_OUTPUT,)
    assert [operation.kind for operation in spec.operations] == [
        "read_table",
        "assign_binary_from_rate",
    ]
    assignment = dict(spec.operations[1].parameters)
    assert assignment["rate_target_role"] == SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    assert "uncapped_ssi > 0" in assignment["rate_derivation"]
    # microcosm#507/#508: the capacity basis may be a prior release's
    # delivered-weight diagnostics artifact, and the declared derivation
    # must say so.
    assert "delivered-weight" in assignment["rate_derivation"]
    # Recipient counts live in the ledger and bind via the calibration
    # registry (microcosm#469/#470) — the stage may never hardcode them.
    assert all("target_values" not in artifact for artifact in spec.artifacts)
    assert "42ed5d45" in SSI_TAKE_UP_ARCHIVED_DERIVATION_URL
    assert "cps.py#L650-L657" in SSI_TAKE_UP_ARCHIVED_DERIVATION_URL
    assert "takeup.py#L10-L35" in SSI_TAKE_UP_ARCHIVED_RANDOMNESS_URL
    assert "ssi_targets.py#L41-L74" in SSI_TAKE_UP_ARCHIVED_TARGETS_URL
    assert [
        (band.key, band.minimum_age, band.maximum_age)
        for band in US_SSI_TAKE_UP_AGE_TARGETS
    ] == [("under_18", None, 17), ("18_64", 18, 64), ("65_plus", 65, None)]


def test_assignment_preserves_asec_reporters_and_fans_source_decisions() -> None:
    _, result, _, diagnostics = _assigned()
    person = result.table("person")
    flag = person[_OUTPUT].to_numpy(dtype=bool)
    direct_reporter = (
        person["person_support_channel"].eq("asec")
        & person[US_SSI_TAKE_UP_ANCHOR].gt(0)
    ).to_numpy()
    assert flag[direct_reporter].all()
    assert diagnostics["reporter_anchor_lost_count"] == 0
    assert diagnostics["source_identity_mismatch_count"] == 0
    assert person.groupby("person_source_id")[_OUTPUT].nunique().max() == 1


def test_assignment_accepts_weight_split_puf_clone_indices() -> None:
    """A clone-2 record must arrive the way the tail-transfer stage mints
    it (microcosm#568 review): a NEW household row carrying part of the
    source household's weight — weight actually split, total mass
    conserved — not a relabeled full-weight row."""
    frame, potential = _frame()
    person = frame.table("person").copy()
    household = frame.table("household").copy()
    weights = frame.weights_for("household").values.copy()
    person["person_support_clone_index"] = np.where(
        person["person_support_channel"].eq("asec"),
        0,
        1,
    )

    original_source = "under_18:0"
    source_row = person.index[
        person["person_source_id"].eq(original_source)
        & person["person_support_channel"].eq("puf_tax_detail")
    ][0]
    source_household_id = int(person.loc[source_row, "person_household_id"])
    source_position = int(
        household.index[household["household_id"].eq(source_household_id)][0]
    )

    clone_household_id = int(household["household_id"].max()) + 1
    clone_weight = 4.0
    clone_person = person.loc[[source_row]].copy()
    clone_person["person_id"] = int(person["person_id"].max()) + 1
    clone_person["person_household_id"] = clone_household_id
    clone_person["person_support_clone_index"] = 2
    person = pd.concat([person, clone_person], ignore_index=True)
    potential = np.concatenate([potential, potential[[source_row]]])

    household = pd.concat(
        [household, pd.DataFrame({"household_id": [clone_household_id]})],
        ignore_index=True,
    )
    total_before = weights.sum()
    weights[source_position] -= clone_weight
    weights = np.concatenate([weights, [clone_weight]])
    assert weights.sum() == total_before

    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = person
    tables["household"] = household
    split_frame = Frame(
        tables,
        frame.schema,
        {"household": Weights(values=weights, kind=WeightKind.DESIGN)},
    )

    result, diagnostics = with_us_ssi_take_up(
        split_frame,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
    )

    split = result.table("person")["person_source_id"].eq(original_source)
    assert split.sum() == 3
    assert result.table("person").loc[split, _OUTPUT].nunique() == 1
    assert diagnostics["source_identity_mismatch_count"] == 0


def test_puf_only_ssi_value_is_not_promoted_to_reporter_anchor() -> None:
    frame, potential = _frame()
    baseline, baseline_diagnostics = with_us_ssi_take_up(
        frame,
        uncapped_ssi=potential,
        seed=17,
        targets={key: 20.0 for key in _TARGETS},
    )
    person = frame.table("person").copy()
    puf_only = person["person_source_id"].str.endswith(":7")
    person.loc[puf_only, US_SSI_TAKE_UP_ANCHOR] = 9_999.0
    result, diagnostics = with_us_ssi_take_up(
        _replace_person(frame, person),
        uncapped_ssi=potential,
        seed=17,
        targets={key: 20.0 for key in _TARGETS},
    )
    np.testing.assert_array_equal(
        result.table("person")[_OUTPUT], baseline.table("person")[_OUTPUT]
    )
    assert diagnostics["age_bands"] == baseline_diagnostics["age_bands"]


def test_stacked_asec_sources_own_reporters_across_operator_clones() -> None:
    frame, potential = _stacked_frame()

    reporter_source_ids = us_ssi_take_up_reporter_source_ids(frame)
    expected = frozenset(
        f"{band}:{source_number}" for band in _AGES for source_number in (0, 6)
    )
    assert reporter_source_ids == expected

    result, diagnostics = with_us_ssi_take_up(
        frame,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
    )
    assert diagnostics["reporter_anchor_lost_count"] == 0
    assert (
        result.table("person")
        .loc[result.table("person")["person_source_id"].isin(expected), _OUTPUT]
        .all()
    )

    person = frame.table("person").copy()
    asec_clone = person["person_support_channel"].eq("asec") & person[
        "person_support_clone_index"
    ].eq(1)
    person.loc[asec_clone.idxmax(), US_SSI_TAKE_UP_ANCHOR] = np.nan
    invalid = _replace_person(frame, person)
    with pytest.raises(ValueError, match="physical ASEC source rows"):
        us_ssi_take_up_reporter_source_ids(invalid)
    with pytest.raises(ValueError, match="physical ASEC source rows"):
        with_us_ssi_take_up(
            invalid,
            uncapped_ssi=potential,
            seed=17,
            targets=_TARGETS,
        )


def test_reporter_lineage_survives_when_l0_keeps_only_the_puf_clone() -> None:
    full, potential = _frame()
    reporter_source_ids = us_ssi_take_up_reporter_source_ids(full)
    person = full.table("person")
    dropped = person["person_source_id"].eq("under_18:0") & person[
        "person_support_channel"
    ].eq("asec")
    sparse = full.select(~dropped.to_numpy())
    sparse_potential = potential[~dropped.to_numpy()]
    result, diagnostics = with_us_ssi_take_up(
        sparse,
        uncapped_ssi=sparse_potential,
        seed=17,
        targets=_TARGETS,
        reporter_source_ids=reporter_source_ids,
    )
    surviving_clone = result.table("person")["person_source_id"].eq("under_18:0")
    assert result.table("person").loc[surviving_clone, _OUTPUT].all()
    child = diagnostics["age_bands"][0]
    assert child["reporter_source_identity_count"] == 2


def test_non_candidate_reporter_remains_anchored_but_not_in_recipient_count() -> None:
    _, result, _, diagnostics = _assigned()
    person = result.table("person")
    noncandidate_reporter = person["person_source_id"].str.endswith(":6")
    assert person.loc[noncandidate_reporter, _OUTPUT].all()
    for band in diagnostics["age_bands"]:
        assert band["reporter_source_identity_count"] == 2
        assert band["reporter_candidate_floor"] == 20.0


def test_selection_is_anchors_union_of_seeded_draws_below_the_band_prior() -> None:
    _, result, _, diagnostics = _assigned()
    priors = {
        band["age_band"]: band["assignment_prior"] for band in diagnostics["age_bands"]
    }
    by_source = result.table("person").groupby("person_source_id")[_OUTPUT].first()
    for source_id, flagged in by_source.items():
        prior = priors[source_id.split(":")[0]]
        assert bool(flagged) == _expected_bernoulli_flag(source_id, prior)
    for band in diagnostics["age_bands"]:
        assert not band["saturated"]
        # Anchored-mass-corrected threshold: (50 - 20) / (130 - 20), so the
        # anchors plus the drawn non-anchors expect the target exactly.
        assert band["assignment_prior"] == pytest.approx(_expected_prior(50.0))
        # At assignment time the stored prior and the current-weight
        # recomputation coincide by construction.
        assert band["prior_recomputed_from_current_weights"] == pytest.approx(
            band["assignment_prior"]
        )
    assert diagnostics["bernoulli_law_violation_count"] == 0
    assert diagnostics["measurement_phase"] == "assignment_stage"
    # Schema 4 disambiguates the floor-aware assignment-prior arithmetic from
    # schema 3 artifacts that may carry the old floor-blind arithmetic; pin the
    # literal so reverting the constant alone cannot pass.
    assert diagnostics["schema_version"] == 4
    assert diagnostics["prior_weight_basis"] == {
        "kind": US_SSI_TAKE_UP_PRIOR_BASIS_CURRENT_FRAME,
        "source_sha256": None,
        "source_schema_version": None,
    }
    for band in diagnostics["age_bands"]:
        # Without an artifact basis the prior basis IS this frame's
        # capacity/floor, so the documented arithmetic is auditable in place.
        assert band["prior_basis_candidate_capacity"] == pytest.approx(_BAND_CAPACITY)
        assert band["prior_basis_reporter_candidate_floor"] == pytest.approx(
            _REPORTER_FLOOR
        )
    assert us_ssi_take_up_gate(diagnostics, targets=_TARGETS).passed


def test_saturated_band_prior_falls_back_to_the_observed_reporter_rate() -> None:
    targets = {"under_18": 1_000.0, "18_64": 50.0, "65_plus": 50.0}
    _, result, _, diagnostics = _assigned(targets=targets)
    child, adult, aged = diagnostics["age_bands"]
    assert child["saturated"]
    assert child["assignment_prior"] == pytest.approx(_REPORTER_FLOOR / _BAND_CAPACITY)
    assert child["target_shortfall"] > 0
    assert not adult["saturated"]
    assert adult["assignment_prior"] == pytest.approx(_expected_prior(50.0))
    assert not aged["saturated"]
    by_source = result.table("person").groupby("person_source_id")[_OUTPUT].first()
    for source_id, flagged in by_source.items():
        if not source_id.startswith("under_18:"):
            continue
        assert bool(flagged) == _expected_bernoulli_flag(
            source_id, _REPORTER_FLOOR / _BAND_CAPACITY
        )
    assert us_ssi_take_up_gate(diagnostics, targets=targets).passed


def test_every_band_saturated_stays_nonconstant_and_passes_the_gate() -> None:
    """Universal saturation must not flag the whole pool.

    Build M's first sparse run died here: the restored disability battery put
    SSI candidates in every age band, every band's candidate capacity fell
    short of its SSA target, and a raw target/capacity prior degenerates to
    Bernoulli(1.0) — a constant, signal-free flag. The prior therefore falls
    back to the observed reporter rate (reporter mass over capacity) and the
    pool keeps signal. Candidates are no longer force-selected to chase the
    count (microcosm#469): the SSA-count miss is calibration's to close
    (microcosm#470) and ships in the scorecard.
    """

    targets = {"under_18": 1e6, "18_64": 1e6, "65_plus": 1e6}
    _, result, potential, diagnostics = _assigned(targets=targets)
    person = result.table("person")
    flag = person[_OUTPUT].to_numpy(dtype=bool)
    anchored = (
        person["person_source_id"]
        .str.split(":")
        .str[1]
        .isin(_ANCHORED_SOURCE_NUMBERS)
        .to_numpy()
    )
    assert flag[anchored].all()
    assert not flag[potential > 0].all()
    assert not flag.all()
    fallback = _REPORTER_FLOOR / _BAND_CAPACITY
    by_source = person.groupby("person_source_id")[_OUTPUT].first()
    for source_id, flagged in by_source.items():
        assert bool(flagged) == _expected_bernoulli_flag(source_id, fallback)
    for band in diagnostics["age_bands"]:
        assert band["saturated"]
        assert band["assignment_prior"] == pytest.approx(fallback)
        assert band["target_shortfall"] > 0
    assert us_ssi_take_up_gate(diagnostics, targets=targets).passed


def test_reporter_floor_above_target_never_drops_an_anchor() -> None:
    targets = {key: 5.0 for key in _TARGETS}
    _, result, _, diagnostics = _assigned(targets=targets)
    person = result.table("person")
    direct_reporter = person["person_support_channel"].eq("asec") & person[
        US_SSI_TAKE_UP_ANCHOR
    ].gt(0)
    assert person.loc[direct_reporter, _OUTPUT].all()
    assert diagnostics["reporter_anchor_lost_count"] == 0
    for band in diagnostics["age_bands"]:
        assert band["anchor_excess"] == pytest.approx(_REPORTER_FLOOR - 5.0)
        assert band["selected_recipient_weight"] >= band["reporter_candidate_floor"]
    assert us_ssi_take_up_gate(diagnostics, targets=targets).passed


def test_assignment_is_deterministic_source_keyed_and_seed_sensitive() -> None:
    _, first, _, first_diagnostics = _assigned(seed=17)
    _, repeat, _, repeat_diagnostics = _assigned(seed=17)
    _, alternative, _, _ = _assigned(seed=18)
    np.testing.assert_array_equal(
        first.table("person")[_OUTPUT], repeat.table("person")[_OUTPUT]
    )
    assert first_diagnostics == repeat_diagnostics
    assert not np.array_equal(
        first.table("person")[_OUTPUT], alternative.table("person")[_OUTPUT]
    )


def test_stale_output_is_healed_and_exact_rerun_returns_same_frame() -> None:
    _, result, potential, diagnostics = _assigned(stale_output=True)
    again, again_diagnostics = with_us_ssi_take_up(
        result,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
    )
    assert again is result
    assert again_diagnostics == diagnostics
    assert us_ssi_take_up_gate(again_diagnostics, targets=_TARGETS).passed


def test_matching_numeric_output_is_rewritten_to_canonical_boolean() -> None:
    _, result, potential, _ = _assigned()
    person = result.table("person").copy()
    person[_OUTPUT] = person[_OUTPUT].astype(np.float64)
    numeric = _replace_person(result, person)
    healed, diagnostics = with_us_ssi_take_up(
        numeric,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
    )
    assert healed is not numeric
    assert pd.api.types.is_bool_dtype(healed.table("person")[_OUTPUT])
    assert us_ssi_take_up_gate(diagnostics, targets=_TARGETS).passed


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing_column", "missing person source"),
        ("unknown_channel", "exact ASEC/PUF"),
        ("missing_channel", "complete support provenance"),
        ("cross_age_band", "cross SSA age bands"),
        ("blank_source", "nonblank"),
        ("duplicate_channel", "at most one row"),
    ],
)
def test_source_provenance_failures_are_rejected(mutation: str, message: str) -> None:
    frame, potential = _frame()
    person = frame.table("person").copy()
    if mutation == "missing_column":
        person = person.drop(columns=["person_source_id"])
    elif mutation == "unknown_channel":
        person.loc[person.index[0], "person_support_channel"] = "synthetic"
    elif mutation == "missing_channel":
        person.loc[person.index[0], "person_support_channel"] = None
    elif mutation == "cross_age_band":
        adult = person["person_source_id"].eq("18_64:7")
        person.loc[adult, "person_source_id"] = "under_18:6"
    elif mutation == "blank_source":
        person.loc[person.index[0], "person_source_id"] = "   "
    else:
        person.loc[person.index[1], "person_support_channel"] = "asec"
    with pytest.raises(ValueError, match=message):
        with_us_ssi_take_up(
            _replace_person(frame, person),
            uncapped_ssi=potential,
            seed=17,
            targets=_TARGETS,
        )


@pytest.mark.parametrize(
    ("field", "value", "failure_fragment"),
    [
        ("schema_version", 999, "schema version"),
        ("target_source", "https://example.org", "target source"),
        ("candidate_definition", "is_ssi_eligible", "candidate definition"),
        ("unique_count", 1, "constant"),
        ("reporter_anchor_lost_count", 1, "reporter anchors"),
        ("source_identity_mismatch_count", 1, "source identity"),
        ("bernoulli_law_violation_count", 2, "Bernoulli law"),
        ("prior_weight_basis", {"kind": "handwave"}, "prior weight basis"),
        ("measurement_phase", "handwave", "measurement phase"),
    ],
)
def test_gate_rejects_tampered_top_level_diagnostics(
    field: str, value: object, failure_fragment: str
) -> None:
    _, _, _, diagnostics = _assigned()
    tampered = copy.deepcopy(diagnostics)
    tampered[field] = value
    gate = us_ssi_take_up_gate(tampered, targets=_TARGETS)
    assert not gate.passed
    assert any(failure_fragment in failure for failure in gate.failures)


def test_gate_rejects_hidden_saturation_and_corrupted_band_arithmetic() -> None:
    _, _, _, diagnostics = _assigned()
    hidden = copy.deepcopy(diagnostics)
    hidden["age_bands"][0]["saturated"] = True
    hidden_gate = us_ssi_take_up_gate(hidden, targets=_TARGETS)
    assert not hidden_gate.passed
    assert any("saturation status" in failure for failure in hidden_gate.failures)

    escaped = copy.deepcopy(diagnostics)
    escaped["age_bands"][0]["selected_recipient_weight"] = 0.0
    escaped_gate = us_ssi_take_up_gate(escaped, targets=_TARGETS)
    assert not escaped_gate.passed
    assert any("envelope" in failure for failure in escaped_gate.failures)

    miscomputed = copy.deepcopy(diagnostics)
    miscomputed["age_bands"][0]["prior_recomputed_from_current_weights"] = 0.9
    miscomputed_gate = us_ssi_take_up_gate(miscomputed, targets=_TARGETS)
    assert not miscomputed_gate.passed
    assert any("recomputed prior" in failure for failure in miscomputed_gate.failures)

    invalid_probability = copy.deepcopy(diagnostics)
    invalid_probability["age_bands"][0]["assignment_prior"] = 1.5
    invalid_gate = us_ssi_take_up_gate(invalid_probability, targets=_TARGETS)
    assert not invalid_gate.passed
    assert any("outside [0, 1]" in failure for failure in invalid_gate.failures)


def test_gate_rejects_duplicate_age_band_diagnostics() -> None:
    _, _, _, diagnostics = _assigned()
    duplicated = copy.deepcopy(diagnostics)
    duplicated["age_bands"].append(copy.deepcopy(duplicated["age_bands"][0]))
    gate = us_ssi_take_up_gate(duplicated, targets=_TARGETS)
    assert not gate.passed
    assert any("exactly one diagnostic row" in failure for failure in gate.failures)


def test_existing_assignment_diagnostics_do_not_reassign_flags() -> None:
    _, result, potential, stage_diagnostics = _assigned()
    stage_priors = {
        band["age_band"]: band["assignment_prior"]
        for band in stage_diagnostics["age_bands"]
    }
    original = result.table("person")[_OUTPUT].to_numpy(dtype=bool).copy()
    candidate_selected = original & (potential > 0)
    drifted_weights = np.where(candidate_selected, 100.0, 1.0)
    reweighted = Frame(
        {entity: result.table(entity).copy() for entity in result.entities},
        result.schema,
        {
            "household": Weights(
                drifted_weights,
                WeightKind.CALIBRATED,
            )
        },
        result.strata,
        mass_log=result.mass_log,
    )
    diagnostics = us_ssi_take_up_diagnostics(
        reweighted,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
        assignment_priors=stage_priors,
        prior_basis=ssi_take_up_prior_basis_from_diagnostics(stage_diagnostics),
    )
    np.testing.assert_array_equal(reweighted.table("person")[_OUTPUT], original)
    # Weight drift pushes the measured recipient mass far off target, and the
    # gate still passes: the count miss is calibration's residual
    # (microcosm#469/#470), reported in the scorecard, never a module failure.
    # The published assignment prior stays the one that generated the frozen
    # flags — never recomputed from the drifted weights — while the
    # current-weight recomputation is reported separately and the flags
    # re-verify against the seeded law exactly.
    assert diagnostics["bernoulli_law_violation_count"] == 0
    for band in diagnostics["age_bands"]:
        assert band["selected_recipient_weight"] > band["target"]
        assert band["assignment_prior"] == pytest.approx(stage_priors[band["age_band"]])
        assert band["prior_recomputed_from_current_weights"] != pytest.approx(
            band["assignment_prior"]
        )
    assert us_ssi_take_up_gate(diagnostics, targets=_TARGETS).passed

    recomputed, _ = with_us_ssi_take_up(
        reweighted,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
    )
    assert not np.array_equal(recomputed.table("person")[_OUTPUT], original)


def test_gate_rejects_persisted_flags_that_break_the_bernoulli_law() -> None:
    _, result, potential, stage_diagnostics = _assigned()
    stage_priors = {
        band["age_band"]: band["assignment_prior"]
        for band in stage_diagnostics["age_bands"]
    }
    person = result.table("person").copy()
    # A non-anchored, non-candidate source with both support clones: flipping
    # its flag keeps source-identity consistency and every anchor intact,
    # so only the seeded-law recheck can catch the corruption.
    flipped = person["person_source_id"].eq("18_64:8")
    assert flipped.sum() == 2
    person.loc[flipped, _OUTPUT] = ~person.loc[flipped, _OUTPUT].astype(bool)
    corrupted = _replace_person(result, person)
    diagnostics = us_ssi_take_up_diagnostics(
        corrupted,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
        assignment_priors=stage_priors,
        prior_basis=ssi_take_up_prior_basis_from_diagnostics(stage_diagnostics),
    )
    assert diagnostics["bernoulli_law_violation_count"] == 1
    assert diagnostics["reporter_anchor_lost_count"] == 0
    assert diagnostics["source_identity_mismatch_count"] == 0
    gate = us_ssi_take_up_gate(diagnostics, targets=_TARGETS)
    assert not gate.passed
    assert any("Bernoulli law" in failure for failure in gate.failures)


def test_enforced_bands_are_the_adult_bands_pending_child_disability_stage() -> None:
    """The under-18 band is honestly fenced until microcosm#453/#509 lands.

    Build N's under-18 candidate capacity was 177,582 against the 1,001,922
    ledger target — no seeding basis can truthfully reconcile that band, and
    treating saturation as success would defeat the delivery gate. Flipping
    this roster is a deliberate act for the child-disability lane, not a
    side effect. The tolerance is pinned exactly: loosening the envelope is
    a reviewed decision, never a drive-by constant edit.
    """

    assert US_SSI_TAKE_UP_ENFORCED_BAND_KEYS == ("18_64", "65_plus")
    assert US_SSI_TAKE_UP_BAND_DELIVERY_RELATIVE_TOLERANCE == 0.05


def test_release_artifact_basis_drives_the_band_priors() -> None:
    capacities = {"under_18": 200.0, "18_64": 100.0, "65_plus": 500.0}
    basis = _artifact_basis(capacities=capacities)
    frame, potential = _frame()
    result, diagnostics = with_us_ssi_take_up(
        frame,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
        prior_basis=basis,
    )
    expected = {
        key: _expected_prior(50.0, capacity=value) for key, value in capacities.items()
    }
    by_source = result.table("person").groupby("person_source_id")[_OUTPUT].first()
    for source_id, flagged in by_source.items():
        prior = expected[source_id.split(":")[0]]
        assert bool(flagged) == _expected_bernoulli_flag(source_id, prior)
    assert diagnostics["prior_weight_basis"] == {
        "kind": US_SSI_TAKE_UP_PRIOR_BASIS_RELEASE_ARTIFACT,
        "source_sha256": _BASIS_SHA,
        "source_schema_version": 2,
    }
    for band in diagnostics["age_bands"]:
        key = band["age_band"]
        assert band["assignment_prior"] == pytest.approx(expected[key])
        assert band["prior_basis_candidate_capacity"] == pytest.approx(capacities[key])
        assert band["prior_basis_reporter_candidate_floor"] == pytest.approx(
            _REPORTER_FLOOR
        )
        # The current-weight recomputation still measures THIS frame, so the
        # release diagnostics never misdocument where the priors came from.
        assert band["prior_recomputed_from_current_weights"] == pytest.approx(
            _expected_prior(50.0)
        )
    assert diagnostics["bernoulli_law_violation_count"] == 0
    assert us_ssi_take_up_gate(diagnostics, targets=_TARGETS).passed


def test_saturated_artifact_basis_falls_back_to_the_basis_reporter_rate() -> None:
    basis = _artifact_basis(
        capacities={"under_18": 40.0, "18_64": 100.0, "65_plus": 100.0}
    )
    frame, potential = _frame()
    result, diagnostics = with_us_ssi_take_up(
        frame,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
        prior_basis=basis,
    )
    # target 50 over basis capacity 40 saturates, so the prior falls back to
    # the basis reporter rate 20/40 — never Bernoulli(1.0).
    child = diagnostics["age_bands"][0]
    assert child["age_band"] == "under_18"
    assert child["assignment_prior"] == pytest.approx(0.5)
    by_source = result.table("person").groupby("person_source_id")[_OUTPUT].first()
    for source_id, flagged in by_source.items():
        if source_id.startswith("under_18:"):
            assert bool(flagged) == _expected_bernoulli_flag(source_id, 0.5)
    assert us_ssi_take_up_gate(diagnostics, targets=_TARGETS).passed


def test_build_o_attempt_3_receipts_pin_the_floor_aware_stabilizer() -> None:
    """Regression fixture: Build O attempts 2/3 (microcosm#507, 2026-07-24).

    Attempt 3 recomputed thresholds from attempt 2's delivered-weight
    artifact — the intended basis — and still failed the delivery gate
    because the schema-3 prior was target/capacity while the selection law
    delivers floor + p × (capacity − floor). These are the artifacts' own
    numbers: the old arithmetic prices both enforced bands outside the ±5%
    envelope before any draw noise; the floor-aware prior prices both at
    their targets exactly.
    """

    receipts = {
        # band: (delivered candidate_capacity, reporter_candidate_floor,
        #        ledger target, shipped schema-3 assignment_prior)
        "18_64": (
            5_692_738.613266995,
            2_751_093.418495384,
            3_905_779.0,
            0.6860984256149643,
        ),
        "65_plus": (
            3_978_003.639668682,
            467_367.6056558765,
            2_382_142.0,
            0.5988285119312768,
        ),
    }
    tolerance = US_SSI_TAKE_UP_BAND_DELIVERY_RELATIVE_TOLERANCE
    for key, (capacity, floor, target, shipped_prior) in receipts.items():
        # The shipped prior was the floor-blind ratio.
        assert shipped_prior == pytest.approx(target / capacity)
        # Its expected delivery on the very weights it was computed from
        # misses the gate before any draw realization is added: +22.1% for
        # 18–64, +7.9% for 65+.
        shipped_expected = floor + shipped_prior * (capacity - floor)
        assert shipped_expected - target > tolerance * target, key
        # The floor-aware prior prices expected delivery at the target.
        prior = _band_prior(target, capacity, floor)
        assert prior == pytest.approx((target - floor) / (capacity - floor))
        assert floor + prior * (capacity - floor) == pytest.approx(target)
        assert abs(floor + prior * (capacity - floor) - target) <= 1e-6 * target


def test_prior_basis_round_trips_through_diagnostics() -> None:
    _, result, potential, stage_diagnostics = _assigned()
    recovered = ssi_take_up_prior_basis_from_diagnostics(stage_diagnostics)
    assert recovered.kind == US_SSI_TAKE_UP_PRIOR_BASIS_CURRENT_FRAME
    assert recovered.source_sha256 is None
    for band in recovered.bands:
        assert band.candidate_capacity == pytest.approx(_BAND_CAPACITY)
        assert band.reporter_candidate_floor == pytest.approx(_REPORTER_FLOOR)
    stage_priors = {
        band["age_band"]: band["assignment_prior"]
        for band in stage_diagnostics["age_bands"]
    }
    final = us_ssi_take_up_diagnostics(
        result,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
        assignment_priors=stage_priors,
        prior_basis=recovered,
    )
    assert final["prior_weight_basis"] == stage_diagnostics["prior_weight_basis"]
    assert ssi_take_up_prior_basis_from_diagnostics(final) == recovered
    # The lifecycle marker distinguishes the two measurements forever.
    assert stage_diagnostics["measurement_phase"] == "assignment_stage"
    assert final["measurement_phase"] == "release_final"

    artifact = _artifact_basis(
        capacities={"under_18": 200.0, "18_64": 100.0, "65_plus": 500.0}
    )
    frame, potential = _frame()
    _, artifact_diagnostics = with_us_ssi_take_up(
        frame,
        uncapped_ssi=potential,
        seed=17,
        targets=_TARGETS,
        prior_basis=artifact,
    )
    assert ssi_take_up_prior_basis_from_diagnostics(artifact_diagnostics) == artifact


def test_prior_basis_loader_accepts_current_and_legacy_artifacts() -> None:
    diagnostics = _release_final_diagnostics()
    assert diagnostics["schema_version"] == 4
    payload4 = copy.deepcopy(diagnostics)
    basis4 = ssi_take_up_prior_basis_from_artifact(
        payload4, targets=_TARGETS, source_sha256=_BASIS_SHA
    )
    assert basis4.kind == US_SSI_TAKE_UP_PRIOR_BASIS_RELEASE_ARTIFACT
    assert basis4.source_sha256 == _BASIS_SHA
    assert basis4.source_schema_version == 4
    for band in basis4.bands:
        assert band.candidate_capacity == pytest.approx(_BAND_CAPACITY)
        assert band.reporter_candidate_floor == pytest.approx(_REPORTER_FLOOR)

    # Build O attempts 2/3 published schema-3 artifacts; their capacity/floor
    # measurements stay valid seeds — only the prior arithmetic derived from
    # them changed. A faithful legacy payload has no lifecycle marker and
    # carries the floor-blind target/capacity priors those builds shipped.
    payload3 = copy.deepcopy(diagnostics)
    payload3["schema_version"] = 3
    payload3.pop("measurement_phase")
    for band in payload3["age_bands"]:
        floor_blind = float(band["target"]) / float(band["candidate_capacity"])
        band["assignment_prior"] = floor_blind
        band["prior_recomputed_from_current_weights"] = floor_blind
    basis3 = ssi_take_up_prior_basis_from_artifact(
        payload3, targets=_TARGETS, source_sha256=_BASIS_SHA
    )
    assert basis3.source_schema_version == 3
    assert [
        (band.key, band.candidate_capacity, band.reporter_candidate_floor)
        for band in basis3.bands
    ] == [
        (band.key, band.candidate_capacity, band.reporter_candidate_floor)
        for band in basis4.bands
    ]

    # Build N's certified artifact predates the basis fields and the phase
    # marker (schema 2); the chain must be able to start from it
    # (microcosm#507 Build O attempt 2).
    payload2 = copy.deepcopy(diagnostics)
    payload2["schema_version"] = 2
    payload2.pop("prior_weight_basis")
    payload2.pop("measurement_phase")
    for band in payload2["age_bands"]:
        band.pop("prior_basis_candidate_capacity")
        band.pop("prior_basis_reporter_candidate_floor")
    basis2 = ssi_take_up_prior_basis_from_artifact(
        payload2, targets=_TARGETS, source_sha256=_BASIS_SHA
    )
    assert basis2.source_schema_version == 2
    assert [
        (band.key, band.candidate_capacity, band.reporter_candidate_floor)
        for band in basis2.bands
    ] == [
        (band.key, band.candidate_capacity, band.reporter_candidate_floor)
        for band in basis4.bands
    ]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("schema_1", "schema version"),
        ("unknown_schema", "schema version"),
        ("current_missing_phase", "measurement phase"),
        ("current_stage_phase", "measurement phase"),
        ("legacy_stage_phase", "measurement phase"),
        ("wrong_table", "target table"),
        ("wrong_period", "target period"),
        ("target_contract_drift", "target contract"),
        ("missing_band", "age band"),
        ("duplicate_band", "age band"),
        ("zero_enforced_capacity", "no truthful threshold"),
        ("infeasible_enforced_capacity", "no truthful threshold"),
        ("floor_above_capacity", "reporter floor"),
        ("nonfinite_capacity", "candidate capacity"),
        ("integrity_failed_attempt", "diagnostics gate"),
        ("chained_retry_artifact", "exactly one"),
        ("blank_sha", "sha256"),
    ],
)
def test_prior_basis_loader_rejects_invalid_artifacts(
    mutation: str, message: str
) -> None:
    payload = copy.deepcopy(_release_final_diagnostics())
    sha = _BASIS_SHA
    if mutation == "schema_1":
        payload["schema_version"] = 1
    elif mutation == "unknown_schema":
        payload["schema_version"] = 999
    elif mutation == "current_missing_phase":
        payload.pop("measurement_phase")
    elif mutation == "current_stage_phase":
        # A stage-time payload must never masquerade as delivered weights.
        payload["measurement_phase"] = "assignment_stage"
    elif mutation == "legacy_stage_phase":
        # Schema 3 may omit the marker, but an explicit assignment-stage
        # marker proves the artifact is not a delivered-weight measurement.
        payload["schema_version"] = 3
        payload["measurement_phase"] = "assignment_stage"
    elif mutation == "wrong_table":
        payload["target_table"] = "another_table"
    elif mutation == "wrong_period":
        payload["target_period"] = "2019-12"
    elif mutation == "target_contract_drift":
        payload["age_bands"][2]["target"] = 999.0
    elif mutation == "missing_band":
        payload["age_bands"] = payload["age_bands"][:2]
    elif mutation == "duplicate_band":
        payload["age_bands"].append(copy.deepcopy(payload["age_bands"][0]))
    elif mutation == "zero_enforced_capacity":
        payload["age_bands"][2]["candidate_capacity"] = 0.0
        payload["age_bands"][2]["reporter_candidate_floor"] = 0.0
    elif mutation == "infeasible_enforced_capacity":
        # Delivered capacity at/below the target admits only the fallback,
        # guaranteeing another enforced-band miss: fail before the solve.
        payload["age_bands"][2]["candidate_capacity"] = 50.0
        payload["age_bands"][2]["reporter_candidate_floor"] = 20.0
    elif mutation == "floor_above_capacity":
        payload["age_bands"][1]["reporter_candidate_floor"] = 1_000.0
    elif mutation == "nonfinite_capacity":
        payload["age_bands"][1]["candidate_capacity"] = float("inf")
    elif mutation == "integrity_failed_attempt":
        # A Bernoulli-law-violating attempt's measurements are grounds for
        # investigation, never a basis to chain from.
        payload["bernoulli_law_violation_count"] = 1
    elif mutation == "chained_retry_artifact":
        # The artifact was itself measured on a delivered-weight retry:
        # seeding another recompute from it is retry-of-retry — the deleted
        # microcosm#463-class loop (microcosm#508 permits exactly one).
        payload["prior_weight_basis"] = {
            "kind": "release_artifact",
            "source_sha256": "f" * 64,
            "source_schema_version": 4,
        }
    else:
        sha = "   "
    with pytest.raises(ValueError, match=message):
        ssi_take_up_prior_basis_from_artifact(
            payload, targets=_TARGETS, source_sha256=sha
        )


def test_delivery_gate_passes_within_tolerance_and_reports_the_fenced_band() -> None:
    _, _, _, diagnostics = _assigned()
    delivered = _delivered(
        diagnostics,
        under_18=5.0,  # 90% miss — fenced, must not fail (microcosm#453/#509)
        **{"18_64": 52.4, "65_plus": 47.6},  # within the 5% envelope
    )
    gate = us_ssi_take_up_delivery_gate(delivered, targets=_TARGETS)
    assert gate.passed
    assert gate.details["enforced_band_keys"] == list(US_SSI_TAKE_UP_ENFORCED_BAND_KEYS)
    assert gate.details["relative_tolerance"] == pytest.approx(
        US_SSI_TAKE_UP_BAND_DELIVERY_RELATIVE_TOLERANCE
    )
    fenced = gate.details["fenced_bands"]
    assert [row["age_band"] for row in fenced] == ["under_18"]
    assert "#453" in fenced[0]["fence"] and "#509" in fenced[0]["fence"]
    assert fenced[0]["selected_recipient_weight"] == pytest.approx(5.0)


def test_delivery_gate_fails_an_enforced_band_miss_and_names_the_remedy() -> None:
    _, _, _, diagnostics = _assigned()
    delivered = _delivered(
        diagnostics, **{"18_64": 50.0, "65_plus": 30.0}
    )  # 40% aged miss
    gate = us_ssi_take_up_delivery_gate(delivered, targets=_TARGETS)
    assert not gate.passed
    assert any(
        "65_plus" in failure and "--ssi-take-up-prior-weight-basis" in failure
        for failure in gate.failures
    )
    assert not any("under_18" in failure for failure in gate.failures)


def test_delivery_gate_boundary_sits_at_the_documented_tolerance() -> None:
    _, _, _, diagnostics = _assigned()
    tolerance = US_SSI_TAKE_UP_BAND_DELIVERY_RELATIVE_TOLERANCE
    inside = _delivered(
        diagnostics,
        **{"18_64": 50.0 * (1.0 + tolerance) - 0.01, "65_plus": 50.0},
    )
    assert us_ssi_take_up_delivery_gate(inside, targets=_TARGETS).passed
    outside = _delivered(
        diagnostics,
        **{"18_64": 50.0 * (1.0 + tolerance) + 0.01, "65_plus": 50.0},
    )
    assert not us_ssi_take_up_delivery_gate(outside, targets=_TARGETS).passed


def test_delivery_gate_rejects_malformed_diagnostics() -> None:
    _, _, _, diagnostics = _assigned()
    truncated = _delivered(diagnostics)
    truncated["age_bands"] = truncated["age_bands"][:1]
    gate = us_ssi_take_up_delivery_gate(truncated, targets=_TARGETS)
    assert not gate.passed

    wrong_schema = _delivered(diagnostics)
    wrong_schema["schema_version"] = 2
    assert not us_ssi_take_up_delivery_gate(wrong_schema, targets=_TARGETS).passed

    # Stage-time diagnostics must never satisfy the delivery gate, no
    # matter how good the numbers look (microcosm#507 sol review finding 1).
    stage_gate = us_ssi_take_up_delivery_gate(diagnostics, targets=_TARGETS)
    assert not stage_gate.passed
    assert any("release-final" in failure for failure in stage_gate.failures)

    non_numeric = _delivered(diagnostics)
    non_numeric["age_bands"][1]["selected_recipient_weight"] = "bad"
    corrupt_gate = us_ssi_take_up_delivery_gate(non_numeric, targets=_TARGETS)
    assert not corrupt_gate.passed
    assert any("non-numeric" in failure for failure in corrupt_gate.failures)


def test_delivery_gate_fences_override_enforcement_with_their_adjudication() -> None:
    """microcosm#566/#567: the dense arm fences its adult bands.

    A fenced band's miss must ship in the fenced rows with the supplied
    adjudication text — never fail the release — and the details must
    report the run's EFFECTIVE enforcement (empty here), not the constant.
    """

    _, _, _, diagnostics = _assigned()
    delivered = _delivered(
        diagnostics,
        **{"18_64": 80.0, "65_plus": 90.0},  # both far outside the envelope
    )
    fences = {
        "18_64": "Fenced for the --dense-default-dataset arm (microcosm#566/#567).",
        "65_plus": "Fenced for the --dense-default-dataset arm (microcosm#566/#567).",
    }
    gate = us_ssi_take_up_delivery_gate(
        delivered, targets=_TARGETS, enforcement_fences=fences
    )
    assert gate.passed
    assert gate.details["enforced_band_keys"] == []
    assert gate.details["adjudication_fenced_band_keys"] == ["18_64", "65_plus"]
    assert gate.details["enforced_bands"] == []
    fenced = {row["age_band"]: row for row in gate.details["fenced_bands"]}
    assert set(fenced) == {"under_18", "18_64", "65_plus"}
    # The adult fences carry the supplied adjudication; the under-18 band
    # keeps its own microcosm#453/#509 fence untouched.
    assert fenced["18_64"]["fence"] == fences["18_64"]
    assert fenced["65_plus"]["fence"] == fences["65_plus"]
    assert "#453" in fenced["under_18"]["fence"]
    # The measurement still ships: the fenced rows carry the miss.
    assert fenced["18_64"]["selected_recipient_weight"] == pytest.approx(80.0)
    assert fenced["65_plus"]["selected_recipient_weight"] == pytest.approx(90.0)


def test_delivery_gate_partial_fence_keeps_the_other_band_enforced() -> None:
    _, _, _, diagnostics = _assigned()
    fences = {"65_plus": "Fenced for the --dense-default-dataset arm (microcosm#566)."}
    # The un-fenced band still hard-fails on a miss...
    missed = _delivered(diagnostics, **{"18_64": 80.0, "65_plus": 90.0})
    gate = us_ssi_take_up_delivery_gate(
        missed, targets=_TARGETS, enforcement_fences=fences
    )
    assert not gate.passed
    assert any("18_64" in failure for failure in gate.failures)
    assert not any("65_plus" in failure for failure in gate.failures)
    assert gate.details["enforced_band_keys"] == ["18_64"]
    assert gate.details["adjudication_fenced_band_keys"] == ["65_plus"]
    # ...and passes in-band, with the fenced band's miss shipping as a row.
    inside = _delivered(diagnostics, **{"18_64": 52.0, "65_plus": 90.0})
    gate = us_ssi_take_up_delivery_gate(
        inside, targets=_TARGETS, enforcement_fences=fences
    )
    assert gate.passed
    fenced_keys = [row["age_band"] for row in gate.details["fenced_bands"]]
    assert "65_plus" in fenced_keys and "under_18" in fenced_keys


def test_delivery_gate_refuses_fences_on_never_enforced_or_unknown_bands() -> None:
    """A fence names an enforcement being suspended; fencing a band that is
    never enforced (or does not exist) is a configuration error, not a
    no-op."""

    _, _, _, diagnostics = _assigned()
    delivered = _delivered(diagnostics, **{"18_64": 52.4, "65_plus": 47.6})
    for bogus in ("under_18", "not_a_band"):
        with pytest.raises(ValueError, match="normally-enforced"):
            us_ssi_take_up_delivery_gate(
                delivered,
                targets=_TARGETS,
                enforcement_fences={bogus: "text"},
            )


def test_delivery_gate_refuses_a_fence_without_adjudication_text() -> None:
    """Fail-closed: only nonblank STRING adjudications are fences — a
    None/zero/list value must never half-fence a band (suppressing
    enforcement in the details while the row stays enforced, or vice
    versa), and non-string keys must raise ValueError, not TypeError."""

    _, _, _, diagnostics = _assigned()
    delivered = _delivered(diagnostics, **{"18_64": 52.4, "65_plus": 47.6})
    for bad_value in ("   ", "", None, 0, False, [], {"text": "x"}):
        with pytest.raises(ValueError, match="carries no"):
            us_ssi_take_up_delivery_gate(
                delivered,
                targets=_TARGETS,
                enforcement_fences={"65_plus": bad_value},
            )
    for bad_key in (0, None, ("65_plus",)):
        with pytest.raises(ValueError, match="band-name strings"):
            us_ssi_take_up_delivery_gate(
                delivered,
                targets=_TARGETS,
                enforcement_fences={bad_key: "documented adjudication"},
            )


def test_gate_rejects_basis_arithmetic_drift() -> None:
    """The prior/basis link is weight-free, so the gate can audit it exactly."""

    _, _, _, diagnostics = _assigned()
    drifted = copy.deepcopy(diagnostics)
    drifted["age_bands"][0]["prior_basis_candidate_capacity"] = 1_000.0
    gate = us_ssi_take_up_gate(drifted, targets=_TARGETS)
    assert not gate.passed
    assert any("prior basis" in failure for failure in gate.failures)

    # The prior comparison uses a dimensionless epsilon, so an absurd
    # claimed capacity cannot widen the tolerance until any prior passes
    # (microcosm#507 sol review finding 6).
    absurd = copy.deepcopy(diagnostics)
    absurd["age_bands"][0]["prior_basis_candidate_capacity"] = 1e20
    absurd_gate = us_ssi_take_up_gate(absurd, targets=_TARGETS)
    assert not absurd_gate.passed
    assert any("prior basis" in failure for failure in absurd_gate.failures)


def test_capacity_at_the_target_saturates_and_takes_the_fallback() -> None:
    """capacity == target cannot subsample: fallback prior, saturated=True."""

    targets = {"under_18": _BAND_CAPACITY, "18_64": 50.0, "65_plus": 50.0}
    _, _, _, diagnostics = _assigned(targets=targets)
    child = diagnostics["age_bands"][0]
    assert child["age_band"] == "under_18"
    assert child["saturated"]
    assert child["assignment_prior"] == pytest.approx(_REPORTER_FLOOR / _BAND_CAPACITY)
    assert us_ssi_take_up_gate(diagnostics, targets=targets).passed


def test_anchors_meeting_the_target_draw_zero_even_at_the_saturation_corner() -> None:
    """floor >= target outranks the fallback (sol round 2, finding 4).

    At the degenerate capacity == target == floor corner the fallback
    would return floor/capacity == 1.0 — a constant, overshooting band —
    when zero non-anchor draws is the count-truthful answer.
    """

    assert _band_prior(100.0, 100.0, 100.0) == 0.0
    assert _band_prior(50.0, 130.0, 60.0) == 0.0
    assert _band_prior(1_000.0, 130.0, 20.0) == pytest.approx(20.0 / 130.0)
    assert _band_prior(50.0, 130.0, 20.0) == pytest.approx(30.0 / 110.0)


def test_gate_prior_audit_epsilon_is_dimensionless_at_absurd_capacity() -> None:
    """Regression pin for the mass-scaled-epsilon hole (sol round 2, F10).

    A row claiming 1e20 CURRENT capacity once inflated the shared audit
    epsilon to ~3.6e5, letting any prior in [0, 1] pass the basis
    arithmetic check. Every other field here is kept self-consistent, so
    the drifted assignment prior is the single failure — under the old
    capacity-scaled comparator this payload passed.
    """

    _, _, _, diagnostics = _assigned()
    tampered = copy.deepcopy(diagnostics)
    row = tampered["age_bands"][0]
    row["candidate_capacity"] = 1e20
    row["max_source_candidate_weight"] = 1e20
    row["saturated"] = False
    row["prior_recomputed_from_current_weights"] = _expected_prior(50.0, capacity=1e20)
    row["assignment_prior"] = float(row["assignment_prior"]) + 0.4
    gate = us_ssi_take_up_gate(tampered, targets=_TARGETS)
    assert not gate.passed
    assert gate.failures == tuple(
        failure for failure in gate.failures if "prior basis" in failure
    )


def test_gate_survives_malformed_payload_types_without_raising() -> None:
    """Gates report malformed payloads as failures — they never raise
    (sol round 2, finding 8): a raise upstream of the delivery enforce
    would skip the retry-artifact write."""

    _, _, _, diagnostics = _assigned()
    mangled = copy.deepcopy(diagnostics)
    mangled["missing_or_invalid_count"] = []
    mangled["unique_count"] = "many"
    mangled["age_bands"][1]["candidate_capacity"] = {"nested": "junk"}
    gate = us_ssi_take_up_gate(mangled, targets=_TARGETS)
    assert not gate.passed


def test_writer_emits_strict_json_and_refuses_nan(tmp_path: Path) -> None:
    _, _, _, diagnostics = _assigned()
    path = write_us_ssi_take_up_diagnostics(diagnostics, tmp_path / "ssi.json")
    assert json.loads(path.read_text()) == diagnostics
    invalid = copy.deepcopy(diagnostics)
    invalid["weighted_flag_true_share"] = np.nan
    with pytest.raises(ValueError, match="Out of range float"):
        write_us_ssi_take_up_diagnostics(invalid, tmp_path / "invalid.json")


# --- Location clones: a clone differs only in location ---
#
# block_location.clone_frame_for_location repeats every support row K times
# with person_location_clone_index 0..K-1 and weight w/K, keeping
# person_source_id, channel and support clone index. Each copy is distinct,
# and every copy inherits its source person's one Bernoulli decision.


@pytest.mark.parametrize("scenario", sorted(_K1_GOLDEN_SCENARIOS))
def test_k1_assignment_is_byte_identical_to_the_pre_location_code(
    scenario: str,
) -> None:
    frame, potential = _K1_GOLDEN_SCENARIOS[scenario]()
    assert _LOCATION_CLONE_INDEX not in frame.table("person")
    assert clone_frame_for_location(frame, 1) is frame
    digest = _golden_digest(_scenario_payload(frame, potential))
    assert digest == _K1_GOLDEN_DIGESTS[scenario]


@pytest.mark.parametrize("scenario", sorted(_K1_DUPLICATE_MESSAGES))
def test_k1_duplicate_identity_error_text_is_unchanged(scenario: str) -> None:
    frame, potential = _K1_GOLDEN_SCENARIOS[scenario]()
    assert _duplicate_message(frame, potential) == _K1_DUPLICATE_MESSAGES[scenario]


@pytest.mark.parametrize("clones", [2, 3])
@pytest.mark.parametrize("scenario", sorted(_K1_GOLDEN_SCENARIOS))
def test_location_clones_commute_with_ssi_take_up(scenario: str, clones: int) -> None:
    """Differential: SSI on K location copies is the K = 1 run, repeated."""

    frame, potential = _K1_GOLDEN_SCENARIOS[scenario]()
    base, base_diagnostics = with_us_ssi_take_up(
        frame, uncapped_ssi=potential, seed=17, targets=_TARGETS
    )
    located, located_potential = _located(frame, potential, clones)
    result, diagnostics = with_us_ssi_take_up(
        located, uncapped_ssi=located_potential, seed=17, targets=_TARGETS
    )

    person = result.table("person")
    np.testing.assert_array_equal(
        person[_OUTPUT].to_numpy(dtype=bool),
        np.repeat(base.table("person")[_OUTPUT].to_numpy(dtype=bool), clones),
    )
    pd.testing.assert_series_equal(_source_decisions(result), _source_decisions(base))
    # Assembled support can have several copies in the same channel.
    support_key = ["person_source_id", "person_support_channel"]
    if "person_support_clone_index" in person:
        support_key.append("person_support_clone_index")
    copies = person.groupby(support_key)[_LOCATION_CLONE_INDEX]
    assert copies.nunique().eq(clones).all()
    assert copies.size().eq(clones).all()

    # Per-source mass and the source-grain table are K-invariant; only the
    # number of rows behind each source identity scales by K.
    pd.testing.assert_series_equal(
        _per_source_person_weight(located),
        _per_source_person_weight(frame),
        check_exact=False,
        rtol=1e-12,
    )
    base_rows, base_source = _source_table(frame, uncapped_ssi=potential, seed=17)
    rows, source = _source_table(located, uncapped_ssi=located_potential, seed=17)
    assert "location_clone_index" not in base_rows
    np.testing.assert_array_equal(
        rows["location_clone_index"], np.tile(np.arange(clones), len(base_rows))
    )
    np.testing.assert_array_equal(
        source["row_count"], base_source["row_count"] * clones
    )
    pd.testing.assert_frame_equal(
        source.drop(columns="row_count"),
        base_source.drop(columns="row_count"),
        check_exact=False,
        rtol=1e-12,
    )

    # Diagnostics match K = 1 (band priors, capacities, source identity
    # counts, weighted shares) except per-channel row counts, which scale.
    assert (
        diagnostics["source_identity_count"]
        == base_diagnostics["source_identity_count"]
    )
    assert diagnostics["source_identity_mismatch_count"] == 0
    assert diagnostics["bernoulli_law_violation_count"] == 0
    for channel, values in diagnostics["channel_diagnostics"].items():
        base_rows_count = base_diagnostics["channel_diagnostics"][channel]["rows"]
        assert values["rows"] == clones * base_rows_count
    _assert_nested_close(
        _without_channel_rows(diagnostics), _without_channel_rows(base_diagnostics)
    )
    assert (
        us_ssi_take_up_gate(diagnostics, targets=_TARGETS).passed
        == us_ssi_take_up_gate(base_diagnostics, targets=_TARGETS).passed
    )

    # The release-final measurement also runs at K > 1 and agrees with K = 1.
    final = _release_final_of(result, located_potential, diagnostics)
    base_final = _release_final_of(base, potential, base_diagnostics)
    assert final["bernoulli_law_violation_count"] == 0
    assert final["source_identity_mismatch_count"] == 0
    _assert_nested_close(
        _without_channel_rows(final), _without_channel_rows(base_final)
    )


def test_pruned_location_copies_keep_the_frozen_source_decision() -> None:
    """Selection may drop some location copies; that is not partial lineage."""

    frame, potential = _clone_indexed_frame()
    located, located_potential = _located(frame, potential, 3)
    result, diagnostics = with_us_ssi_take_up(
        located, uncapped_ssi=located_potential, seed=17, targets=_TARGETS
    )
    person = result.table("person")
    keep = ~(
        person[_LOCATION_CLONE_INDEX].eq(2).to_numpy()
        | (
            person[_LOCATION_CLONE_INDEX].eq(1).to_numpy()
            & (person["person_id"].to_numpy() % 2 == 0)
        )
    )
    pruned = result.select(keep)
    final = _release_final_of(pruned, located_potential[keep], diagnostics)
    assert final["bernoulli_law_violation_count"] == 0
    assert final["source_identity_mismatch_count"] == 0
    assert final["source_identity_count"] == diagnostics["source_identity_count"]
    pd.testing.assert_series_equal(_source_decisions(pruned), _source_decisions(result))


@pytest.mark.parametrize("scenario", ["legacy_channel_only", "support_clone_indexed"])
def test_a_genuinely_repeated_location_copy_is_still_refused(scenario: str) -> None:
    frame, potential = _K1_GOLDEN_SCENARIOS[scenario]()
    located, located_potential = _located(frame, potential, 2)
    person = located.table("person").copy()
    # Rows 0 and 1 are location copies 0 and 1 of under_18:0's ASEC row.
    assert person.loc[[0, 1], "person_source_id"].eq("under_18:0").all()
    assert person.loc[[0, 1], _LOCATION_CLONE_INDEX].tolist() == [0, 1]
    person.loc[1, _LOCATION_CLONE_INDEX] = 0
    key = ["source_id", "channel"]
    example: dict[str, object] = {"source_id": "under_18:0", "channel": "asec"}
    if scenario == "support_clone_indexed":
        key.append("clone_index")
        example["clone_index"] = 0
    key.append("location_clone_index")
    example["location_clone_index"] = 0
    expected = (
        "US SSI take-up requires at most one row per clone-aware support "
        f"identity {key}; duplicate examples {[example]}."
    )
    with pytest.raises(ValueError) as error:
        with_us_ssi_take_up(
            _replace_person(located, person),
            uncapped_ssi=located_potential,
            seed=17,
            targets=_TARGETS,
        )
    assert str(error.value) == expected


def test_a_duplicated_support_copy_is_still_refused_at_k_above_one() -> None:
    frame, potential = _clone_indexed_frame()
    located, located_potential = _located(frame, potential, 3)
    person = located.table("person").copy()
    # Relabel every location copy of under_18:0's PUF row as its ASEC copy.
    puf_copies = person["person_source_id"].eq("under_18:0") & person[
        "person_support_channel"
    ].eq("puf_tax_detail")
    assert puf_copies.sum() == 3
    person.loc[puf_copies, "person_support_channel"] = "asec"
    person.loc[puf_copies, "person_support_clone_index"] = 0
    with pytest.raises(ValueError, match="at most one row per clone-aware support"):
        with_us_ssi_take_up(
            _replace_person(located, person),
            uncapped_ssi=located_potential,
            seed=17,
            targets=_TARGETS,
        )


@pytest.mark.parametrize("bad", [-1, 1.5, np.nan, np.inf, None, "one", 2.0**64])
def test_malformed_location_clone_indices_are_refused(bad: object) -> None:
    frame, potential = _clone_indexed_frame()
    located, located_potential = _located(frame, potential, 2)
    person = located.table("person").copy()
    person[_LOCATION_CLONE_INDEX] = person[_LOCATION_CLONE_INDEX].astype(object)
    person.loc[person.index[1], _LOCATION_CLONE_INDEX] = bad
    with pytest.raises(
        ValueError,
        match=(
            "location clone metadata column 'person_location_clone_index' "
            "must contain nonnegative integers"
        ),
    ):
        with_us_ssi_take_up(
            _replace_person(located, person),
            uncapped_ssi=located_potential,
            seed=17,
            targets=_TARGETS,
        )
