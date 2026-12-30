"""Tests split from packages/microcosm-build/tests/test_us_qbi_inputs.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_qbi_inputs import *


def test_archived_coordinates_pin_algorithms_export_clone_and_artifact() -> None:
    urls = (
        QBI_ARCHIVED_ASSUMPTIONS_URL,
        QBI_ARCHIVED_CLONE_URL,
        QBI_ARCHIVED_DERIVATION_URL,
        QBI_ARCHIVED_EXPORT_URL,
        QBI_ARCHIVED_IMPUTATION_URL,
        QBI_ARCHIVED_PUF_ARTIFACT_URL,
        QBI_ARCHIVED_SIMULATION_URL,
    )
    for url in urls:
        assert "42ed5d45c56df80d754fbe24cce21cfeb8d05cbe" in url
        assert "#L" in url


def test_output_contract_is_exact_and_source_declared() -> None:
    expected = {
        "business_is_sstb",
        "estate_income_would_be_qualified",
        "farm_operations_income_would_be_qualified",
        "farm_rent_income_would_be_qualified",
        "partnership_s_corp_income_would_be_qualified",
        "rental_income_would_be_qualified",
        "self_employment_income_would_be_qualified",
        "sstb_self_employment_income_would_be_qualified",
        "qualified_bdc_income",
        "qualified_reit_and_ptp_income",
        "sstb_self_employment_income_before_lsr",
        "sstb_unadjusted_basis_qualified_property",
        "sstb_w2_wages_from_qualified_business",
        "unadjusted_basis_qualified_property",
        "w2_wages_from_qualified_business",
    }
    assert set(US_QBI_OUTPUT_COLUMNS) == expected
    assert set(US_QBI_BOOLEAN_OUTPUT_COLUMNS) == {
        name for name in expected if name.endswith("_would_be_qualified")
    } | {"business_is_sstb"}
    assert set(US_QBI_NONNEGATIVE_OUTPUT_COLUMNS) == {
        "qualified_bdc_income",
        "qualified_reit_and_ptp_income",
        "sstb_unadjusted_basis_qualified_property",
        "sstb_w2_wages_from_qualified_business",
        "unadjusted_basis_qualified_property",
        "w2_wages_from_qualified_business",
    }

    stage = us_qbi_inputs_stage_spec()
    assert expected <= set(stage.outputs)
    assert set(US_QBI_NONNEGATIVE_OUTPUT_COLUMNS) <= set(stage.nonnegative_outputs)
    assert "release://policyengine/irs-soi-puf/1.8.0/puf_2024.h5" in str(
        stage.artifacts
    )


def test_processed_puf_sstb_alias_is_carried_without_redrawing() -> None:
    source = {"sstb_self_employment_income": np.array([-20.0, 0.0, 300.0])}

    values = puf_support_module._person_source_values(
        source, "sstb_self_employment_income_before_lsr"
    )

    assert values.tolist() == [-20.0, 0.0, 300.0]


def _place_flags(
    roles: list[str], self_employment: list[float], units: list[int], drawn: dict
) -> tuple[list[float], object]:
    person = pd.DataFrame(
        {
            "person_tax_unit_id": units,
            "tax_unit_role_input": roles,
            "self_employment_income_before_lsr": self_employment,
            "business_is_sstb": 0.0,
        }
    )
    dropped = puf_support_module._write_person_tax_unit_boolean_counts(
        person,
        # The finalizer lets only the head and spouse hold a flag.
        mask=person["tax_unit_role_input"].ne("DEPENDENT").to_numpy(),
        column="business_is_sstb",
        totals=pd.Series(drawn, dtype="float64"),
        unit_weights=pd.Series(10.0, index=list(drawn)),
        fallback_basis_columns=("self_employment_income_before_lsr",),
    )
    return person["business_is_sstb"].tolist(), dropped


def test_boolean_tax_unit_counts_are_preserved_and_source_aligned() -> None:
    flags, dropped = _place_flags(
        ["DEPENDENT", "SPOUSE", "HEAD", "SPOUSE", "HEAD"],
        [0.0, 50.0, 100.0, 0.0, 25.0],
        [1, 1, 1, 2, 2],
        {1: 2.0, 2: 1.0},
    )
    assert flags == [0.0, 1.0, 1.0, 0.0, 1.0]
    assert dropped.units == 0


def test_a_flag_goes_to_a_filer_and_never_to_a_dependent() -> None:
    # The dependent has the most self-employment income (microcosm#2105).
    flags, dropped = _place_flags(
        ["DEPENDENT", "SPOUSE", "HEAD"], [900.0, 50.0, 0.0], [1, 1, 1], {1: 1.0}
    )
    assert flags == [0.0, 1.0, 0.0]
    assert dropped.units == 0
    # With nothing to choose by, the head has it, wherever the head is listed.
    flags, _ = _place_flags(
        ["DEPENDENT", "SPOUSE", "HEAD"], [900.0, 0.0, 0.0], [1, 1, 1], {1: 1.0}
    )
    assert flags == [0.0, 0.0, 1.0]
    # One filer holds one flag. The second has nobody, so it is counted.
    flags, dropped = _place_flags(["HEAD", "DEPENDENT"], [0.0, 900.0], [1, 1], {1: 2.0})
    assert flags == [1.0, 0.0]
    assert (dropped.units, dropped.weighted_total) == (1, 10.0)


def test_reconciliation_restores_sstb_routes_total_pools_and_exposure_caps() -> None:
    person = _qbi_person(200)
    original_total = (
        person["self_employment_income_before_lsr"]
        + person["sstb_self_employment_income_before_lsr"]
    ).to_numpy(copy=True)
    person.loc[100, "qualified_bdc_income"] = 2_000.0
    person.loc[100, "qualified_reit_and_ptp_income"] = 4_000.0

    result = with_us_qbi_input_reconciliation(_frame(person))
    reconciled = result.table("person")

    np.testing.assert_allclose(
        reconciled["self_employment_income_before_lsr"]
        + reconciled["sstb_self_employment_income_before_lsr"],
        original_total,
    )
    sstb = reconciled["business_is_sstb"].to_numpy()
    assert np.all(reconciled.loc[sstb, "self_employment_income_before_lsr"] == 0)
    assert np.all(reconciled.loc[~sstb, "sstb_self_employment_income_before_lsr"] == 0)
    np.testing.assert_allclose(
        reconciled["sstb_w2_wages_from_qualified_business"],
        np.where(sstb, reconciled["w2_wages_from_qualified_business"], 0.0),
    )
    np.testing.assert_allclose(
        reconciled["sstb_unadjusted_basis_qualified_property"],
        np.where(sstb, reconciled["unadjusted_basis_qualified_property"], 0.0),
    )
    # The base W-2 and UBIA leaves remain total pools; they are not zeroed on
    # all-SSTB rows.
    assert reconciled.loc[sstb, "w2_wages_from_qualified_business"].sum() > 0
    assert reconciled.loc[sstb, "unadjusted_basis_qualified_property"].sum() > 0
    assert reconciled.loc[100, "qualified_bdc_income"] == 1_000.0
    assert reconciled.loc[100, "qualified_reit_and_ptp_income"] == 1_000.0


def test_reconciliation_preserves_child_universe_zero_and_other_qbi_cells() -> None:
    frame = _stacked_qbi_universe_frame()

    result = with_us_qbi_input_reconciliation(frame)
    after = result.table("person").loc[10]
    receipt = us_qbi_reconciliation_universe_receipt(frame)

    assert after["self_employment_income_before_lsr"] == 0.0
    assert after["business_is_sstb"] == 0
    assert after["sstb_self_employment_income_before_lsr"] == 0.0
    assert after["sstb_w2_wages_from_qualified_business"] == 0.0
    assert receipt["rows_excluded_from_base_self_employment_rewrite"] == 1
    assert receipt["rows_included_in_other_qbi_reconciliation"] == 20
    assert (
        receipt["rules"]["self_employment_income_before_lsr"]["source_column"] == "SEMP"
    )
    assert receipt["structurally_absent_base_source_cells_mutated"] is False
    assert len(receipt["sha256"]) == 64


def test_reconciliation_rejects_native_acs_in_universe_null() -> None:
    frame = _stacked_qbi_universe_frame(child_age=15.0)

    with pytest.raises(
        ValueError,
        match="acs_2024_pums_semp_age_15_plus.*raw_in_universe_null_rows=1",
    ):
        with_us_qbi_input_reconciliation(frame)


def test_change_receipt_binds_read_only_qbi_input_columns() -> None:
    baseline = _stacked_qbi_universe_frame()
    changed = _stacked_qbi_universe_frame()
    person = changed.table("person")
    person.loc[0, "partnership_income"] = -500.0
    changed = changed.replace_tables(person=person)

    baseline_output = with_us_qbi_input_reconciliation(baseline)
    changed_output = with_us_qbi_input_reconciliation(changed)
    baseline_receipt = us_qbi_reconciliation_change_receipt(baseline, baseline_output)
    changed_receipt = us_qbi_reconciliation_change_receipt(changed, changed_output)

    pd.testing.assert_frame_equal(
        baseline_output.table("person").loc[:, US_QBI_OUTPUT_COLUMNS],
        changed_output.table("person").loc[:, US_QBI_OUTPUT_COLUMNS],
    )
    assert (
        baseline_receipt["output_declared_person_values_sha256"]
        == changed_receipt["output_declared_person_values_sha256"]
    )
    assert (
        baseline_receipt["input_person_table_sha256"]
        != changed_receipt["input_person_table_sha256"]
    )
    assert baseline_receipt["sha256"] != changed_receipt["sha256"]


def test_change_receipt_rejects_undeclared_output_mutation() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled = with_us_qbi_input_reconciliation(frame)
    person = reconciled.table("person")
    person.loc[0, "partnership_income"] = 999.0
    reconciled = reconciled.replace_tables(person=person)

    with pytest.raises(ValueError, match="undeclared person column"):
        us_qbi_reconciliation_change_receipt(frame, reconciled)


def test_change_receipt_rejects_structural_universe_zero_mutation() -> None:
    frame = _stacked_qbi_universe_frame()
    person = frame.table("person")
    person["self_employment_income_before_lsr"] = person[
        "self_employment_income_before_lsr"
    ].astype("Float64")
    frame = frame.replace_tables(person=person)
    reconciled = with_us_qbi_input_reconciliation(frame)
    changed_person = reconciled.table("person")
    changed_person.loc[10, "self_employment_income_before_lsr"] = 1.0
    reconciled = reconciled.replace_tables(person=changed_person)

    with pytest.raises(ValueError, match="deterministic kernel"):
        us_qbi_reconciliation_change_receipt(frame, reconciled)


@pytest.mark.parametrize("tamper", ["sha256", "negative_count", "extra_field"])
def test_change_receipt_rejects_forged_envelopes(tamper: str) -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled = with_us_qbi_input_reconciliation(frame)
    receipt = us_qbi_reconciliation_change_receipt(frame, reconciled)
    forged = copy.deepcopy(receipt)
    if tamper == "sha256":
        forged["sha256"] = "0" * 64
    elif tamper == "negative_count":
        forged["changed_person_rows"] = -1
    else:
        forged["tampered"] = True

    with pytest.raises(ValueError, match="QBI"):
        validate_us_qbi_reconciliation_receipt(
            forged,
            boundary="forged QBI receipt test",
        )


def test_change_receipt_rejects_mutated_output_even_when_regenerated() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled = with_us_qbi_input_reconciliation(frame)
    person = reconciled.table("person")
    person.loc[0, "qualified_bdc_income"] = 0.25
    reconciled = reconciled.replace_tables(person=person)

    with pytest.raises(ValueError, match="deterministic kernel"):
        us_qbi_reconciliation_change_receipt(frame, reconciled)


def test_live_output_validation_rejects_post_receipt_mutation() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled, receipt = _authorized_qbi_output(frame)
    person = reconciled.table("person")
    person.loc[0, "qualified_bdc_income"] = 0.25
    reconciled = reconciled.replace_tables(person=person)

    with pytest.raises(ValueError, match="output digest"):
        validate_us_qbi_reconciliation_live_output(
            reconciled,
            receipt,
            boundary="mutated live QBI output test",
            expected_transition_authority_sha256=receipt["sha256"],
        )


def test_live_output_validation_rejects_rehashed_universe_semantic_forgery() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled, receipt = _authorized_qbi_output(frame)
    forged = copy.deepcopy(receipt)
    universe = forged["recipient_source_universe"]
    assert isinstance(universe, dict)
    universe["scoped_person_rows"] += 1
    _rehash_forged_stacked_universe_receipt(forged)

    with pytest.raises(ValueError, match="does not exactly match the live frame"):
        validate_us_qbi_reconciliation_live_output(
            reconciled,
            forged,
            boundary="rehashed QBI universe forgery test",
            expected_transition_authority_sha256=receipt["sha256"],
        )


def test_live_output_validation_rejects_rebound_driver_and_fixed_point_output() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled, receipt = _authorized_qbi_output(frame)
    person = reconciled.table("person")
    person.loc[0, "non_qualified_dividend_income"] = 100.0
    person.loc[0, "qualified_bdc_income"] = 50.0
    reconciled = reconciled.replace_tables(person=person)
    forged = copy.deepcopy(receipt)
    forged["output_declared_person_values_sha256"] = (
        qbi_inputs_module._qbi_person_values_sha256(
            person,
            columns=qbi_inputs_module.US_QBI_RECONCILED_PERSON_COLUMNS,
        )
    )
    unsigned = dict(forged)
    unsigned.pop("sha256")
    forged["sha256"] = qbi_inputs_module._qbi_receipt_sha256(unsigned)

    with pytest.raises(ValueError, match="driver-surface digest"):
        validate_us_qbi_reconciliation_live_output(
            reconciled,
            forged,
            boundary="rebound QBI driver/output test",
            expected_transition_authority_sha256=receipt["sha256"],
        )


def test_live_output_validation_rejects_fresh_receipt_for_alternate_fixed_point() -> (
    None
):
    frame = _stacked_qbi_universe_frame()
    reconciled, receipt = _authorized_qbi_output(frame)
    # Frame tables are read-only: change a copy and store it with
    # replace_tables, since the reconciled frame shares its columns' memory.
    person = reconciled.table("person").copy()
    person.loc[0, "non_qualified_dividend_income"] = 100.0
    person.loc[0, "qualified_bdc_income"] = 50.0
    alternate = reconciled.replace_tables(person=person)
    fresh = us_qbi_reconciliation_change_receipt(alternate, alternate)

    with pytest.raises(ValueError, match="independently carried transition authority"):
        validate_us_qbi_reconciliation_live_output(
            alternate,
            fresh,
            boundary="alternate QBI fixed-point receipt test",
            expected_transition_authority_sha256=receipt["sha256"],
        )


def test_qbi_universe_receipt_rejects_boolean_count() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled = with_us_qbi_input_reconciliation(frame)
    receipt = us_qbi_reconciliation_change_receipt(frame, reconciled)
    forged = copy.deepcopy(receipt)
    universe = forged["recipient_source_universe"]
    assert isinstance(universe, dict)
    universe["scoped_person_rows"] = True

    with pytest.raises(ValueError, match="scoped_person_rows.*nonnegative integer"):
        validate_us_qbi_reconciliation_receipt(
            forged,
            boundary="Boolean QBI count test",
        )


def test_live_output_validation_rejects_undeclared_added_person_column() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled, receipt = _authorized_qbi_output(frame)
    reconciled = reconciled.with_columns("person", post_receipt_undeclared_tamper=1)

    with pytest.raises(ValueError, match="person-column inventory changed"):
        validate_us_qbi_reconciliation_live_output(
            reconciled,
            receipt,
            boundary="added QBI person-column test",
            expected_transition_authority_sha256=receipt["sha256"],
        )


def test_live_output_validation_rejects_receipt_laundered_added_column() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled, receipt = _authorized_qbi_output(frame)
    added = "post_receipt_undeclared_tamper"
    person = reconciled.table("person")
    person[added] = 1
    reconciled = reconciled.replace_tables(person=person)
    forged = copy.deepcopy(receipt)
    forged["input_person_columns"].append(added)
    forged["input_person_table_sha256"] = qbi_inputs_module._qbi_person_values_sha256(
        person,
        columns=tuple(forged["input_person_columns"]),
    )
    preservation = forged["undeclared_surface_preservation"]
    assert isinstance(preservation, dict)
    preservation["undeclared_person_columns_verified"] += 1
    unsigned = dict(forged)
    unsigned.pop("sha256")
    forged["sha256"] = qbi_inputs_module._qbi_receipt_sha256(unsigned)

    with pytest.raises(ValueError, match="independently carried transition authority"):
        validate_us_qbi_reconciliation_live_output(
            reconciled,
            forged,
            boundary="laundered QBI person-column test",
            expected_transition_authority_sha256=receipt["sha256"],
        )


def test_live_output_validation_rejects_rehashed_preservation_count() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled, receipt = _authorized_qbi_output(frame)
    forged = copy.deepcopy(receipt)
    preservation = forged["undeclared_surface_preservation"]
    assert isinstance(preservation, dict)
    preservation["undeclared_person_columns_verified"] += 1
    unsigned = dict(forged)
    unsigned.pop("sha256")
    forged["sha256"] = qbi_inputs_module._qbi_receipt_sha256(unsigned)

    with pytest.raises(ValueError, match="preservation receipt does not match"):
        validate_us_qbi_reconciliation_live_output(
            reconciled,
            forged,
            boundary="rehashed QBI preservation-count test",
            expected_transition_authority_sha256=receipt["sha256"],
        )


def test_live_output_validation_allows_only_canonical_seed_person_output() -> None:
    frame = _stacked_qbi_universe_frame()
    reconciled, receipt = _authorized_qbi_output(frame)
    seed_column = "takes_up_medicaid_if_eligible"
    reconciled = reconciled.with_columns("person", **{seed_column: False})

    assert (
        qbi_inputs_module.validate_us_qbi_reconciliation_live_output(
            reconciled,
            receipt,
            boundary="canonical post-QBI seed output test",
            expected_transition_authority_sha256=receipt["sha256"],
            allowed_post_reconciliation_person_columns=(seed_column,),
        )
        == receipt
    )
    with pytest.raises(ValueError, match="allowed post-QBI person columns"):
        qbi_inputs_module.validate_us_qbi_reconciliation_live_output(
            reconciled,
            receipt,
            boundary="non-contract post-QBI seed output test",
            expected_transition_authority_sha256=receipt["sha256"],
            allowed_post_reconciliation_person_columns=(
                "post_receipt_undeclared_tamper",
            ),
        )


def test_qbi_seed_receipt_rejects_non_contract_person_output() -> None:
    with pytest.raises(ValueError, match="non-contract program"):
        qbi_inputs_module.us_qbi_post_reconciliation_person_columns(
            {
                "programs": {
                    "post_receipt_undeclared_tamper": {"entity": "person"},
                }
            }
        )


@pytest.mark.parametrize(
    ("main", "service", "classified", "qualified", "expected"),
    [
        (-500, 200, False, True, (-300, 0)),
        (200, -500, True, True, (0, -300)),
        (-200, 500, True, True, (0, 300)),
        (200, -500, True, False, (-300, 0)),
        (200, -200, True, True, (0, 0)),
    ],
)
def test_mixed_business_draw_keeps_net_and_qualification(
    main, service, classified, qualified, expected
):
    person = _qbi_person()
    person.loc[100, "business_is_sstb"] = classified
    person.loc[100, "self_employment_income_before_lsr"] = main
    person.loc[100, "sstb_self_employment_income_before_lsr"] = service
    person.loc[100, "self_employment_income_would_be_qualified"] = False
    person.loc[100, "sstb_self_employment_income_would_be_qualified"] = qualified
    result = with_us_qbi_input_reconciliation(_frame(person))
    row = result.person.loc[100]
    assert (
        row["self_employment_income_before_lsr"],
        row["sstb_self_employment_income_before_lsr"],
    ) == expected
    assert row["business_is_sstb"] == bool(expected[1])
    assert row["self_employment_income_would_be_qualified"] == (
        qualified and not expected[1]
    )
    assert row["sstb_self_employment_income_would_be_qualified"] == bool(expected[1])
    pd.testing.assert_frame_equal(
        result.person, with_us_qbi_input_reconciliation(result).person
    )


def test_sstb_requires_a_qualified_mapped_source() -> None:
    person = _qbi_person(200)
    row = 100
    person.loc[row, "business_is_sstb"] = True
    person.loc[row, "self_employment_income_before_lsr"] = 500.0
    person.loc[row, "self_employment_income_would_be_qualified"] = False
    person.loc[row, "sstb_self_employment_income_would_be_qualified"] = False
    person.loc[row, "partnership_income"] = 0.0
    person.loc[row, "s_corp_income"] = 0.0
    person.loc[row, "estate_income"] = 0.0

    result = with_us_qbi_input_reconciliation(_frame(person)).table("person")

    assert not result.loc[row, "business_is_sstb"]
    assert result.loc[row, "self_employment_income_before_lsr"] == 500.0
    assert result.loc[row, "sstb_self_employment_income_before_lsr"] == 0.0


def test_asec_channel_policy_is_explicit_and_reconciliation_is_idempotent() -> None:
    first = with_us_qbi_input_reconciliation(_frame(_qbi_person()))
    second = with_us_qbi_input_reconciliation(first)
    asec = second.table("person").query("person_support_channel == 'asec'")

    assert not asec["business_is_sstb"].any()
    assert not asec["sstb_self_employment_income_would_be_qualified"].any()
    # The ASEC channel keeps PolicyEngine-US's qualification defaults:
    # policyengine-us 2.145.3 defaults estate income to non-qualified.
    for column in US_QBI_BOOLEAN_OUTPUT_COLUMNS:
        if column not in {
            "business_is_sstb",
            "sstb_self_employment_income_would_be_qualified",
        }:
            expected = US_QBI_ASEC_QUALIFICATION_DEFAULTS[column]
            assert (asec[column] == expected).all(), column
    assert not asec["estate_income_would_be_qualified"].any()
    pd.testing.assert_frame_equal(first.table("person"), second.table("person"))


def test_signal_gate_passes_reconciled_nondefault_family() -> None:
    reconciled = with_us_qbi_input_reconciliation(_frame(_qbi_person()))

    result = us_qbi_inputs_signal_gate(reconciled)

    assert result.passed, result.failures
    assert all(value == 0 for value in result.details["invariants"].values())


@pytest.mark.parametrize("entry", ["us_base_qbi_inputs", "us_national_qbi_inputs"])
@pytest.mark.parametrize(("holders", "passes"), [(3, False), (4, True), (8, True)])
def test_signal_gate_stops_a_build_that_loses_most_w2_wage_holders(
    entry: str, holders: int, passes: bool
) -> None:
    """The lower limit is 4 in 10,000 people, in both entries."""

    column = "w2_wages_from_qualified_business"
    person = _qbi_person(10_000)
    person[column] = 0.0
    person.loc[5_000 : 5_000 + holders - 1, column] = 2_000.0
    frame = with_us_qbi_input_reconciliation(_frame(person))
    gate = at_declared_thresholds(qbi_inputs_module.us_qbi_inputs_signal_gate, entry)

    result = gate(frame)

    assert result.details["columns"][column]["nonzero_share"] == holders / 10_000
    assert result.passed is passes, result.failures
    assert all(failure.startswith(f"{column}:") for failure in result.failures)


def test_signal_gate_reports_missing_negative_and_identity_failures() -> None:
    person = _qbi_person()
    person.loc[100, "qualified_bdc_income"] = -1.0
    person.loc[100, "business_is_sstb"] = True
    person.loc[100, "self_employment_income_before_lsr"] = 100.0
    person.loc[100, "sstb_self_employment_income_before_lsr"] = 0.0
    frame = _frame(person)

    result = us_qbi_inputs_signal_gate(frame)

    assert not result.passed
    assert any("qualified_bdc_income" in failure for failure in result.failures)
    assert any(
        "sstb_rows_with_non_sstb_income" in failure for failure in result.failures
    )

    missing = person.drop(columns=["qualified_reit_and_ptp_income"])
    missing_result = us_qbi_inputs_signal_gate(_frame(missing))
    assert not missing_result.passed
    assert "qualified_reit_and_ptp_income" in missing_result.failures[0]


def test_reconciliation_rejects_wrong_schema_and_missing_inputs() -> None:
    wrong = Frame(
        {
            "person": pd.DataFrame({"person_id": [1], "person_household_id": [1]}),
            "household": pd.DataFrame({"household_id": [1]}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.ones(1), WeightKind.DESIGN)},
    )
    with pytest.raises(ValueError, match="US schema"):
        with_us_qbi_input_reconciliation(wrong)

    with pytest.raises(ValueError, match="requires PUF-imputed"):
        with_us_qbi_input_reconciliation(
            _frame(_qbi_person().drop(columns=["qualified_bdc_income"]))
        )


@pytest.mark.parametrize(
    "consumer",
    (with_us_qbi_input_reconciliation, us_qbi_inputs_summary),
    ids=("reconciliation", "summary"),
)
def test_present_s_corp_column_retains_exact_whole_pool_nonfinite_check(
    consumer,
) -> None:
    person = _qbi_person(7)
    person["s_corp_income"] = np.nan

    with pytest.raises(
        ValueError,
        match=r"US QBI input 's_corp_income' contains 7 nonfinite value\(s\)\.",
    ):
        consumer(_frame(person))


def test_summary_does_not_mutate_source_frame() -> None:
    reconciled = with_us_qbi_input_reconciliation(_frame(_qbi_person()))
    before = reconciled.table("person").copy(deep=True)

    summary = us_qbi_inputs_summary(reconciled)

    assert set(summary) == {
        "columns",
        "invariants",
        "reconciliation_universe",
    }
    pd.testing.assert_frame_equal(before, reconciled.table("person"))


@pytest.mark.parametrize("suffix", ["", "_before_lsr"])
def test_donor_schedule_c_split_conserves_each_amount(suffix):
    person = _qbi_person()
    total = np.random.default_rng(530).integers(-50_000, 300_000, len(person))
    total[:100] = 0
    service = np.where(np.arange(len(person)) % 2, total, 0)
    source = {
        f"self_employment_income{suffix}": total - service,
        f"sstb_self_employment_income{suffix}": service,
    }
    regular = "self_employment_income_before_lsr"
    sstb = "sstb_self_employment_income_before_lsr"
    for column in (regular, sstb):
        person[column] = puf_support_module._person_source_values(source, column)
    result = with_us_qbi_input_reconciliation(_frame(person)).table("person")
    np.testing.assert_array_equal(result[regular] + result[sstb], total)
    assert (result[regular] * result[sstb] == 0).all()
    assert (result[sstb] != 0).any()
