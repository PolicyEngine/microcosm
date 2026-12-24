"""Tests split from packages/microcosm-build/tests/test_us_batched_target_materialization.py."""

# ruff: noqa: F403, F405
from microcosm.calibrate import StoredTargetRows
from microcosm.calibrate.target_rows import (
    TargetRowAssembler,
    household_values,
)
from test_support.microcosm_build.us_batched_target_materialization import *


def _base_simulation_rows(
    builder, frame, targets, **kwargs
) -> tuple[StoredTargetRows, dict]:
    """The target rows the base simulation adds for ``targets``, and its receipt."""

    assembler = TargetRowAssembler(frame.table("household")["household_id"].to_numpy())
    _, receipt = builder._materialize_base_simulation_rows(
        frame, targets, target_rows=assembler, **kwargs
    )
    return assembler.finish(), receipt


def test_real_engine_batched_base_simulation_matches_unbatched(monkeypatch) -> None:
    """Compare these household-local targets at batch sizes 1, 2 and unbatched."""

    builder = _load_builder_module()
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", ())
    frame = _real_engine_frame()
    targets = (
        _soi("agi_amount", "adjusted_gross_income"),
        _soi(
            "agi_under_50k_count",
            "count",
            agi_lower_bound="-inf",
            agi_upper_bound="50000",
        ),
        _soi("single_returns", "count", filing_status="Single"),
        _soi("wages", "employment_income"),
        _soi("filer_individuals", "tax_filer_individual_count"),
        _population_age("pop_18_to_65", 18, 65),
        _population_age("ca_pop_65_plus", 65, "inf", state_fips="06"),
        _variable("snap_amount", base_variable="snap"),
        _variable("ssi_recipients", base_variable="ssi", measure_mode="indicator_sum"),
        _spec("ca_state_income_tax", "state_income_tax", {"state_fips": "06"}),
        _spec("md_state_income_tax", "state_income_tax", {"state_fips": "24"}),
        _spec("eitc", "fixture"),
    )

    results = {}
    for batch_size in (None, 2, 1):
        target_frame, target_rows, registry, compilation = (
            builder._materialize_target_frame_and_rows(
                frame,
                targets,
                maximum_microsim_batch_size=batch_size,
            )
        )
        assert compilation["dropped_target_names"] == []
        results[batch_size] = (
            _household_with_target_rows(target_frame, target_rows),
            registry.version,
        )

    unbatched, unbatched_version = results[None]
    # The fixture reaches real engine output: taxes, credits and transfers.
    for column in (
        "income_tax",
        "eitc",
        "snap_amount",
        "ssi_recipients",
        "ca_state_income_tax",
        "md_state_income_tax",
    ):
        assert unbatched[column].to_numpy().any(), column
    for batch_size in (2, 1):
        household, version = results[batch_size]
        pd.testing.assert_frame_equal(household, unbatched, check_exact=True)
        assert version == unbatched_version


def test_real_engine_base_batches_build_no_system_and_release_engines(
    monkeypatch,
) -> None:
    """Check variable-file loads and live engines across the base batch loop."""

    import gc

    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    builder = _load_builder_module()
    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    variable_file_loads = [0]
    load_variable_file = TaxBenefitSystem.add_variables_from_file

    def counting_load(self, file_path):
        variable_file_loads[0] += 1
        return load_variable_file(self, file_path)

    monkeypatch.setattr(TaxBenefitSystem, "add_variables_from_file", counting_load)

    def alive_microsimulations() -> int:
        gc.collect()
        return sum(1 for obj in gc.get_objects() if isinstance(obj, Microsimulation))

    frame = _real_engine_frame()
    targets = (
        _soi("agi_amount", "adjusted_gross_income"),
        _variable("snap_amount", base_variable="snap"),
    )
    system = CountryTaxBenefitSystem()
    # Sanity: the counter sees a real build.
    assert variable_file_loads[0] > 1_000
    unbatched, _ = _base_simulation_rows(
        builder,
        frame,
        targets,
        system=system,
        microsimulation_cls=Microsimulation,
        maximum_microsim_batch_size=None,
    )
    alive_before = alive_microsimulations()
    loads_before_batches = variable_file_loads[0]
    batched, receipt = _base_simulation_rows(
        builder,
        frame,
        targets,
        system=system,
        microsimulation_cls=Microsimulation,
        maximum_microsim_batch_size=1,
    )

    assert receipt["batches"] == frame.n("household")
    assert variable_file_loads[0] == loads_before_batches, (
        f"{receipt['batches']} base batches loaded "
        f"{variable_file_loads[0] - loads_before_batches} variable files: a "
        "tax-benefit system was built per batch (microcosm#456)"
    )
    assert alive_microsimulations() <= alive_before
    assert batched.row_names == unbatched.row_names
    np.testing.assert_array_equal(batched.record_ids, unbatched.record_ids)
    np.testing.assert_array_equal(batched.matrix.data, unbatched.matrix.data)
    np.testing.assert_array_equal(batched.matrix.indices, unbatched.matrix.indices)
    np.testing.assert_array_equal(batched.matrix.indptr, unbatched.matrix.indptr)


def test_real_engine_refuses_a_batched_medicaid_cost_target() -> None:
    """Compare guarded materialization with unguarded one-household engines."""

    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    builder = _load_builder_module()
    frame = _medicaid_frame()
    targets = (_variable("medicaid_cost_total", base_variable="medicaid_cost"),)
    system = CountryTaxBenefitSystem()
    whole, receipt = _base_simulation_rows(
        builder,
        frame,
        targets,
        system=system,
        microsimulation_cls=Microsimulation,
        maximum_microsim_batch_size=None,
    )
    assert receipt["batches"] == 1
    assert receipt["population_aggregate_variables_checked"] == []
    pool_cost = household_values(whole, "medicaid_cost_total")
    single_batch, receipt = _base_simulation_rows(
        builder,
        frame,
        targets,
        system=system,
        microsimulation_cls=Microsimulation,
        maximum_microsim_batch_size=frame.n("household"),
    )
    np.testing.assert_array_equal(
        household_values(single_batch, "medicaid_cost_total"), pool_cost
    )
    assert receipt["batches"] == 1

    unguarded_cost = []
    enrolled = 0
    aggregate_periods = []
    for position in range(frame.n("household")):
        batch_frame = builder.select_households_by_position(
            frame, np.asarray([position], dtype=np.int64)
        )
        simulation = Microsimulation(
            dataset=builder._dataset_from_frame(
                batch_frame, assert_no_formula_owned_columns=False
            )
        )
        try:
            batch_columns = builder._base_simulation_household_columns(
                batch_frame, targets, simulation=simulation, system=system
            )
            unguarded_cost.extend(batch_columns["medicaid_cost_total"])
            enrolled += int(
                np.asarray(
                    simulation.calculate("medicaid_enrolled", builder.PERIOD)
                ).sum()
            )
            aggregate_periods.append(
                builder._engine_known_periods(
                    simulation, builder.US_POPULATION_AGGREGATE_VARIABLES
                )
            )
        finally:
            builder.release_engine_simulation(simulation)
    unguarded_cost = np.asarray(unguarded_cost)
    weights = frame.weights_for("household").values
    assert enrolled > 0
    assert aggregate_periods[0] == set()
    # From policyengine-us 2.180.7, medicaid_cost_if_enrolled reads
    # medicaid_slcsp_relative_cost_index, which sums person weights by state
    # and cost cell; the state denominator is no longer on that path.
    assert (
        "medicaid_slcsp_relative_cost_index",
        str(builder.PERIOD),
    ) in aggregate_periods[1]
    assert pool_cost[0] == 0
    assert np.all(pool_cost[1:] > 0)
    # A one-household engine sets each enrollee's relative index to 1.0 (its
    # own cell mean), so it moves cost between households. The index keeps
    # each cell's enrollment-weighted mean at 1.0, so the weighted total does
    # not move: the guard protects each household's contribution to the
    # target, not the total.
    changed = ~np.isclose(unguarded_cost, pool_cost, rtol=1e-6, atol=0.0)
    assert changed.sum() >= 2
    np.testing.assert_allclose(
        # The engine computes the costs in float32, so the totals agree to
        # float32 precision, not exactly.
        np.dot(unguarded_cost, weights),
        np.dot(pool_cost, weights),
        rtol=1e-6,
    )
    print(
        f"Medicaid control: enrollees={enrolled}, "
        f"whole_pool_weighted={np.dot(pool_cost, weights):.9g}, "
        f"unguarded_batch_size_1_weighted={np.dot(unguarded_cost, weights):.9g}, "
        f"changed_households={int(changed.sum())}"
    )

    for batch_size in (1, 2):
        first_aggregate_batch = 2 if batch_size == 1 else 1
        with pytest.raises(
            ValueError,
            match=(
                rf"household batch {first_aggregate_batch}/"
                rf"{frame.n('household') // batch_size} computed .*"
                rf"medicaid_slcsp_relative_cost_index@{builder.PERIOD}"
            ),
        ):
            _base_simulation_rows(
                builder,
                frame,
                targets,
                system=system,
                microsimulation_cls=Microsimulation,
                maximum_microsim_batch_size=batch_size,
            )


def test_population_aggregate_list_matches_installed_engine_sources() -> None:
    """Pin the guard list to weight reads and aggregation markers in US sources.

    The scan covers the package except tests, including module helpers beside
    Variable classes and in tools. It is not a proof of household locality.
    """
    builder = _load_builder_module()
    source_digests = {}
    found = _engine_population_aggregate_sources(source_digests=source_digests)
    triaged = {name: {"np.isin("} for name in _CONSTANT_MEMBERSHIP_FORMULAS}
    triaged.update({name: {"fpg()"} for name in _FPG_GUIDELINE_FORMULAS})
    for reviewed_class in (
        _GUIDELINE_HELPER_FORMULAS,
        _SOCIAL_SECURITY_HELPER_FORMULAS,
        _PARENT_LINK_FORMULAS,
        _OWN_RECORD_FORMULAS,
        _PACKAGE_DATA_FORMULAS,
    ):
        triaged.update(
            {name: set(evidence) for name, evidence in reviewed_class.items()}
        )
    # These search sorted parameter brackets.
    triaged.update(
        {
            name: {"np.searchsorted("}
            for name in (
                "aca_required_contribution_percentage",
                "ak_ui_max_weeks",
                "ca_premium_subsidy_applicable_percentage",
                "ct_temporary_premium_assistance_enhanced_contribution_percentage",
                "md_premium_assistance_target_contribution_percentage",
                "nm_premium_assistance_target_contribution_percentage",
                "pa_ui_weekly_benefit_amount",
                "ri_rimap_applicable_percentage",
                "wa_rca_immigration_window_eligible",
                "wi_chip_premium",
            )
        }
    )
    triaged.update(
        {
            # earnings_decile() searches each person's own earnings against the
            # literal EARNINGS_DECILE_MARKERS (policyengine-us 2.180.7).
            "substitution_elasticity": {"earnings_decile()"},
            # validate_start_month checks each value against the fixed months
            # 1-12, and stored_start_month_index's sum counts people with no
            # start month for its error message only; each start month is the
            # person's own (policyengine-us 2.180.7).
            "is_receiving_unemployment_compensation": {
                "stored_start_month_index()",
                "validate_start_month()",
            },
            # np.unique groups the loop by indexing year; each person still
            # reads their own earnings and the year's common wage index.
            "ss_aime": {"_compute_aime()"},
            # The helper groups a packaged county schedule by effective year,
            # then each household joins its own county and bedroom count.
            "hud_utility_allowance": {"utility_allowance_schedule()"},
            # A lexical collision: ndarray.reshape matches the converter's
            # module helper named reshape. Actual sums use axis=1 on brackets.
            "ny_supplemental_tax_incremental_benefit": {"get_previous_threshold()"},
            "ny_supplemental_tax_phase_in_fraction": {"get_previous_threshold()"},
            # These cross-person joins are permitted only after the frame
            # precondition proves positive claiming IDs stay in the household;
            # medicaid_non_filer_member_sum and the parent-link helpers resolve
            # ids among co-residents only (policyengine-us 2.145.3). From
            # 2.180.7, medicaid_household_sum runs the same claiming-unit joins
            # for household size and pregnancies, and its spouse and non-filer
            # helpers loop over the person's own tax unit, marital unit, family
            # or household, which batching requires to nest in one household.
            "medicaid_has_known_claiming_tax_unit": {"np.isin("},
            # np.isin finds the adults whose family has a child in the same SPM
            # unit. It compares people, but its key is one family inside one SPM
            # unit, and batching requires both to nest in one household.
            "census_money_income": {"np.isin("},
            "medicaid_household_income": {
                "medicaid_claiming_tax_unit_value()",
                "medicaid_external_claimed_sum()",
                "medicaid_non_filer_member_sum()",
            },
            "medicaid_household_size": {"medicaid_household_sum()"},
            "medicaid_household_pregnancies": {
                "expected_children_from_other_members()"
            },
            "medicaid_claimed_by_parent_in_tax_unit": {
                "medicaid_known_claim_by_named_parent()",
                "unlinked_parent()",
            },
            # The sum counts malformed tax units for an error message only.
            "tax_unit_roles_supplied": {".sum()"},
        }
    )
    assert set(found) == set(builder.US_POPULATION_AGGREGATE_VARIABLES) | set(
        triaged
    ), found
    for name, evidence in triaged.items():
        assert set(found[name]) == evidence, (name, found[name])
    # Pin the reviewed exceptions' class and reachable helper source bodies;
    # adding another aggregate to an allowed name still requires a fresh review.
    triaged_digest = hashlib.sha256(
        "\n".join(f"{name}:{source_digests[name]}" for name in sorted(triaged)).encode()
    ).hexdigest()
    assert triaged_digest == (
        "aa174b07cf6f27ca7f742ed3fa59e1bd4bf194e13dca25e06f695ea35a28ac9e"
    ), triaged_digest


def test_forward_reads_match_the_reviewed_engine_sources() -> None:
    """Pin the formulas that may read a later period than the one asked.

    In-build simulations hold PERIOD alone, and the adapter holds the read
    year alone, so a formula that read a later year's stored data would get
    nothing there. The scan marks forward period offsets and holder lookups in
    US Variable classes and the helpers they call. Each one found is reviewed
    here and its source is pinned, so an engine that adds or changes one fails
    until it is reviewed. It is a tripwire, not a proof.
    """
    source_digests = {}
    found = _engine_forward_read_sources(source_digests=source_digests)
    reviewed = {
        # The offset dates a parameter lookup, not a data read.
        "sc_cdcc_potential": {".offset(max_decoupled_year_offset"},
        "md_dependent_care_subtraction": {".offset(max_decoupled_year_offset"},
        # The offset dates a parameter lookup (the March table), not a data read.
        "ms_medicaid_parent_income_limit": {".offset(\n            int"},
        # The offset dates the July 1 whose SNAP or SSI parameters apply, not a
        # data read.
        "mn_msa_housing_assistance": {".offset(6"},
        # policyengine-us 2.239.23: the offset dates the rule that applies to a
        # benefit year or a half-year, not a data read.
        "az_ui_max_weeks": {".offset(int"},
        "co_ui_maximum_benefit_amount": {".offset(6"},
        "co_ui_weekly_benefit_amount": {".offset(6"},
        "ga_ui_max_weeks": {".offset(6"},
        "la_ui_max_weeks": {".offset(6"},
        "la_ui_weekly_payable": {".offset(7"},
        "nc_ui_max_weeks": {".offset(6"},
        "nc_ui_monetarily_eligible": {".offset(7"},
        "tn_ui_max_weeks": {".offset(6"},
        "va_ui_max_weeks": {".offset(int"},
        "va_ui_weekly_benefit_amount": {".offset(int"},
        # The twelve months of the year asked.
        "tx_ceap_eligible": {".offset(month_offset"},
        "mt_liheap_categorical_eligibility": {
            "application_months()",
            "heating_season()",
            "prior_reference_periods()",
            "receives_tanf()",
        },
        "mt_liheap_receives_ssi": {
            "application_months()",
            "has_input_for_period()",
            "prior_reference_periods()",
        },
        "wi_wheap_categorically_eligible": {".offset(offset"},
        # Months of the year asked; an offset into the next year dates parameters
        # only (policyengine-us 2.239.23).
        "mt_liheap_benefit_income": {
            "application_months()",
            "heating_season()",
            "prior_reference_periods()",
            "receives_tanf()",
        },
        "mt_liheap_eligible": {"application_months()", "heating_season()"},
        "mt_liheap_income_limit": {"application_months()", "heating_season()"},
        "mt_liheap_multiplier": {"application_months()", "heating_season()"},
        "part_d_lis_deemed_in_second_half": {
            ".offset(6",
            "dated_ssi_receipt()",
            "earliest_input_year()",
            "full_benefit_medicaid_enrolled()",
            "reported_msp_participation()",
        },
        "ri_works_dependent_care_deduction": {"_monthly_estimates()"},
        # The ACA helpers price the selected plan over the months of the year
        # asked and check its premium input at that year; the LTSS unearned
        # income fallback reads January to December of the year holding the
        # month asked.
        "aca_ptc_before_filing_gate": {"coverage_family_selected_plan_premium()"},
        "aca_ptc_coverage_family_premium": {"coverage_family_selected_plan_premium()"},
        "enrolls_in_aca_marketplace": {
            "has_federal_aca_ptc_subsidy()",
            "has_input_for_period()",
        },
        "medicaid_ltss_gross_unearned_income": {
            "annualized_ltss_unearned_source()",
            "entered_ssi_unearned_income_mask()",
            "get_holder(",
            "sources_added_to_entered_ssi_unearned_income()",
        },
        # Earlier periods only: the prior program year (a negative month
        # offset), the year before, the latest earlier stored year (uprated),
        # and IRMAA's year two years prior or, without one, the earliest
        # stored year, which for a dataset holding the read year is that year.
        # Massachusetts EAEDC takes the latest report that starts before the
        # period asked.
        "id_liheap_income_eligible": {
            ".offset(\n            p.program_year_start_month"
        },
        "hi_temporary_disability_insurance_qualified": {"previous_year_wages()"},
        "foreign_earned_income_exclusion": {"get_holder(", "get_array("},
        "ma_eaedc_countable_assets": {"latest_reported_non_home_equity()"},
        "medicare_irmaa_magi_two_years_prior": {
            ".offset(source_year",
            "earliest_input_year()",
            "get_array(",
            "get_holder(",
        },
        # Earlier months or years only (policyengine-us 2.239.23).
        "employment_income_last_year": {"get_array(", "get_holder("},
        "mn_ccap_copay": {"_prior_months_in_eligibility_period()"},
        "mo_ccs_copay": {"latest_assigned_fee_tier()"},
        "wa_birth_to_three_eceap_income_eligible": {"eceap_income_and_basis()"},
        "wa_eceap_income_eligible": {"eceap_income_and_basis()"},
        "wa_eceap_risk_factor_eligible": {"eceap_income_and_basis()"},
        # The holder is read only at the period asked.
        "has_tin": {"get_holder(", "get_known_periods(", "get_array("},
        "medicaid_slcsp_relative_cost_index": {"get_array("},
        # The holder gives the filing-status enum, not a stored value.
        "gross_medicare_part_b_premium": {"get_holder("},
        # Over a dataset, county returns its last stored year's array when the
        # year asked holds none. A dataset that holds county holds it at the
        # year the build reads, so that read never reaches the lookup.
        "county": {"latest_readable_county()"},
        # These check whether an input is held in any period. In-build
        # simulations hold PERIOD alone. In the projection a later year holds
        # an input only when PERIOD does: extend_single_year_dataset copies
        # PERIOD's tables and only drops or overwrites columns, and uprating
        # walks the columns a year already holds. So each check answers as a
        # check of PERIOD alone would.
        "in_ala": {"get_holder(", "has_input_for_period()"},
        "co_medicaid_ltss_income_trust_invalid": {
            "_explicit_colorado_county()",
            "ltss_is_hospital_inpatient_at()",
        },
        "is_receiving_unemployment_compensation": {"stored_start_month_index()"},
        # LTSS (policyengine-us 2.239.23): most of these list a holder's
        # periods and keep those that start no later than the month asked,
        # cover it, or fall in the year holding it, or drop cached values; the
        # CSRA and pathway checks of any period are presence checks, as above.
        # The CSRA shortcut for a holder with no known period returns -1, the
        # value its snapshot formula gives. The exception is the Pennsylvania
        # and Wisconsin medically needy budgets in
        # is_medicaid_ltss_income_eligible, which read months after the one
        # asked and so can read the next year. On 2.239.23 the new holder
        # lookups inside long-term care were not each read; no formula outside
        # long-term care reads these, and no Microcosm stage names any.
        "medicaid_ltss_age_explicit_marker": {"get_holder("},
        "medicaid_ltss_excluded_impairment_related_work_expenses": {
            "compute_ltss_month_age()"
        },
        "medicaid_ltss_impairment_related_work_expenses": {
            "compute_medicaid_ltss_irwe_exact64()"
        },
        "wa_medicaid_ltss_excluded_income": {"ltss_setting_at()"},
        "is_medicaid_ltss_income_eligible": {
            ".offset(\n                            qm",
            ".offset(1",
            ".offset(_ak",
            ".offset(_mi",
            ".offset(_q_len",
            ".offset(_qk",
            ".offset(_qk6",
            ".offset(_qk_a",
            ".offset(_qk_pa",
            ".offset(_rq_it",
            ".offset(_sk",
            ".offset(m_i",
            ".offset(prev_m",
            ".offset(rel",
            "_annual_unearned_total64()",
            "_b8_eval_reformed_for_non_direct()",
            "_b8_row_explicit_at()",
            "_compute_individual_income_and_id_non_fsi_cp()",
            "compute_ltss_month_age()",
            "compute_medicaid_ltss_gross_earned_effective64()",
            "entered_ssi_unearned_income_mask()",
            "get_array(",
            "get_holder(",
            "get_known_periods(",
            "ltss_is_hospital_inpatient_at()",
            "ltss_reported_unearned_income()",
            "ltss_setting_at()",
            "receives_ssi_for_period()",
            "sources_added_to_entered_ssi_unearned_income()",
        },
        "medicaid_ltss_individual_countable_income": {
            "_compute_individual_income_and_id_non_fsi_cp()"
        },
        "medicaid_ltss_home_equity_eligible": {
            "_probe_exact_formula_fractions()",
            "_residual_period_match()",
            "get_array(",
            "get_holder(",
            "ltss_is_hospital_inpatient_at()",
        },
        "medicaid_ltss_csra": {
            "_compute_batch4_csra_exact64()",
            "_read_optional_snapshot_cents()",
            "_resolve_row_carried_pre_1989_flag()",
            "get_array(",
            "get_holder(",
            "get_known_periods(",
        },
        "medicaid_ltss_csra_resource_eligible": {
            "_apply_precision_residual64()",
            "_compute_batch4_csra_exact64()",
            "_compute_individual_income_and_id_non_fsi_cp()",
            "_is_variable_abolished()",
            "_probe_exact_formula64()",
            "_residual_period_match()",
            "_resolve_row_carried_pre_1989_flag()",
            "get_array(",
            "get_holder(",
            "get_known_periods(",
            "receives_ssi_for_period()",
        },
        "medicaid_ltss_financial_pathway": {
            ".offset(prev_m",
            ".offset(qm",
            "_compute_individual_income_and_id_non_fsi_cp()",
            "compute_ltss_medicare_age()",
            "compute_ltss_month_age()",
            "compute_medicaid_ltss_gross_earned_effective64()",
            "compute_medicaid_ltss_irwe_exact64()",
            "get_holder(",
            "get_known_periods(",
            "ltss_is_hospital_inpatient_at()",
            "ltss_monthly_age_explicit_mask()",
            "ltss_setting_at()",
            "receives_ssi_for_period()",
        },
    }
    for reviewed_class in (
        _SAME_PERIOD_READ_FORMULAS,
        _SOCIAL_SECURITY_PERIOD_FORMULAS,
    ):
        reviewed.update(
            {name: set(evidence) for name, evidence in reviewed_class.items()}
        )
    assert {name: set(evidence) for name, evidence in found.items()} == reviewed
    reviewed_digest = hashlib.sha256(
        "\n".join(
            f"{name}:{source_digests[name]}" for name in sorted(reviewed)
        ).encode()
    ).hexdigest()
    assert reviewed_digest == (
        "dbab72933df2ab07372484e65935e79e256e69827415a4cbdf64bb3aee623994"
    ), reviewed_digest


def test_core_fills_a_missing_period_only_from_earlier_ones() -> None:
    """policyengine-core fills an input missing at the period asked from the
    latest earlier stored input (uprated), or carries over the latest stored
    input that starts no later than the period asked; a later one gives the
    default, uncached. So a dataset cut at the year read and the engine's
    projection agree at that year. A new digest means core changed the rule (in
    ``Simulation._calculate``): re-check the cut, then re-pin. Re-checked on
    core 3.36.1 (17 Nov 2026): only supplied inputs carry or uprate now, never
    a value the simulation calculated, and the rule above still holds.
    Re-checked on core 3.43.0 (10 Dec 2026): its changes record parameter
    reads when tracing (the uprating index included), read the abolitions
    parameter untraced, and mark arrays read-only in a read-only simulation;
    the fill rule is unchanged. Re-checked on core 3.49.37 (22 Dec 2026): its
    changes add optional calculation counts and dependency recording, read the
    abolition switch at the source periods of a month or year conversion, keep
    conversions out of the macro cache, and stop macro-cache writes after a
    spiral; the fill rule is unchanged. Re-checked on core 3.49.44 (23 Dec
    2026): the method moved to a private base class of ``Simulation``. It asks
    a function whether dependencies are being recorded, keeps the macro-cache
    stop on that class, builds each message before raising it, and no longer
    takes an interrupt for a missing uprating parameter; the fill rule is
    unchanged."""
    import inspect

    from policyengine_core.simulations import Simulation

    source = inspect.getsource(Simulation._calculate)
    assert hashlib.sha256(source.encode()).hexdigest() == (
        "cd3475d2731fa6d620426509c7aa4c6aec8bd7e88c915f310f4e57b922090ce3"
    )


def test_in_build_datasets_hold_period_alone_and_match_the_projection(
    monkeypatch,
) -> None:
    """In-build simulations read only PERIOD, so they ask for datasets that
    stop there; by default a dataset keeps policyengine-us's projection.

    Values must match policyengine-us's own projection to later years: the
    target frame with one JCT reform family (a reform system on the cut
    dataset), the ACA source inputs, Medicaid and SNAP eligibility, and
    December SSI amounts.
    """
    from policyengine_us.data import (
        USMultiYearDataset,
        USSingleYearDataset,
        extend_single_year_dataset,
    )

    builder = _load_builder_module()
    # One real family stands for the others: each neutralizes one deduction
    # on the same reform path.
    (salt,) = (
        reform
        for reform in builder.US_JCT_TAX_EXPENDITURE_REFORMS
        if reform.neutralized_variable == "salt_deduction"
    )
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", (salt,))
    frame = _real_engine_frame()
    cut = builder._dataset_from_frame(
        frame, assert_no_formula_owned_columns=False, period_only=True
    )
    projected = builder._dataset_from_frame(
        frame, assert_no_formula_owned_columns=False
    )
    assert isinstance(cut, USMultiYearDataset)
    assert cut.years == [builder.PERIOD]
    assert isinstance(projected, USSingleYearDataset)
    # The forward-read review relies on this: a later year of the projection
    # holds a column only when PERIOD does.
    base_columns = {
        name: set(table.columns)
        for name, table in zip(projected.table_names, projected.tables, strict=True)
    }
    extended = extend_single_year_dataset(projected)
    first = extended.datasets[min(extended.datasets)]
    assert int(first.time_period) == int(builder.PERIOD)
    assert len(extended.datasets) > 1
    for year, later in extended.datasets.items():
        for name, table in zip(later.table_names, later.tables, strict=True):
            assert set(table.columns) <= base_columns[name], (year, name)

    targets = (
        _soi("agi_amount", "adjusted_gross_income"),
        _soi("wages", "employment_income"),
        _population_age("pop_18_to_65", 18, 65),
        _variable("snap_amount", base_variable="snap"),
        _variable("ssi_recipients", base_variable="ssi", measure_mode="indicator_sum"),
        _spec("ca_state_income_tax", "state_income_tax", {"state_fips": "06"}),
        _spec("md_state_income_tax", "state_income_tax", {"state_fips": "24"}),
        _spec("eitc", "fixture"),
        _spec("jct_salt", "jct", measure=salt.measure),
    )

    def run() -> dict[str, object]:
        target_frame, target_rows, _, compilation = (
            builder._materialize_target_frame_and_rows(frame, targets)
        )
        batching = compilation["target_materialization_batching"]
        assert batching["jct_reform_families_simulated"] == 1
        return {
            "targets": _household_with_target_rows(target_frame, target_rows),
            "aca": builder._aca_source_tax_unit_table(frame, {}),
            "medicaid": builder._medicaid_person_eligibility(frame),
            "snap": builder._snap_spm_unit_eligibility(frame),
            "ssi": builder._ssi_person_uncapped_amount(frame),
        }

    dataset_from_frame = builder._dataset_from_frame
    asked: list[bool] = []

    def recording(*args, **kwargs):
        asked.append(kwargs.get("period_only", False))
        return dataset_from_frame(*args, **kwargs)

    def projecting(*args, **kwargs):
        # The in-build sites ask for PERIOD alone; give them the projection.
        return dataset_from_frame(*args, **{**kwargs, "period_only": False})

    monkeypatch.setattr(builder, "_dataset_from_frame", recording)
    with_cut = run()
    # Every site run here asked for PERIOD alone: the target frame, the JCT
    # reform, the ACA source inputs, Medicaid, SNAP and December SSI.
    assert len(asked) >= 6 and all(asked), asked
    monkeypatch.setattr(builder, "_dataset_from_frame", projecting)
    with_projection = run()

    assert with_cut["targets"]["income_tax"].to_numpy().any()
    assert salt.measure in with_cut["targets"].columns
    for name in ("targets", "aca"):
        pd.testing.assert_frame_equal(
            with_cut[name], with_projection[name], check_exact=True, obj=name
        )
    for name in ("medicaid", "snap", "ssi"):
        np.testing.assert_array_equal(
            with_cut[name], with_projection[name], err_msg=name
        )
