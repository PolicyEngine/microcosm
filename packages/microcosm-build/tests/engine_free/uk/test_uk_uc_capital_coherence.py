"""Tests split from packages/microcosm-build/tests/test_uk_uc_capital_coherence.py."""

# ruff: noqa: F403, F405
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame
from test_support.microcosm_build.uk_geographic_clones import with_geographic_clones
from test_support.microcosm_build.uk_uc_capital_coherence import *

RECEIPTS = ("coarsening_levels", "capital_against_investment_income", "property_shares")


def test_manifest_declares_exact_redraw_seed_and_output() -> None:
    stage = _stage()
    redraw = next(
        operation
        for operation in stage.operations
        if operation.kind == "redraw_spi_reporter_capital"
    )

    assert redraw.parameters["output"] == UC_CAPITAL_REDRAW_OUTPUT
    assert redraw.parameters["seed"] == UC_CAPITAL_REDRAW_SEED
    assert redraw.parameters["salt"] == UC_CAPITAL_REDRAW_SALT
    assert redraw.parameters["couple_status"] == "is_uc_couple"
    assert redraw.parameters["rows"] == "spi_channel"
    assert redraw.parameters["minimum_cell_donors"] == UC_CAPITAL_MINIMUM_CELL_DONORS
    assert redraw.parameters["coarsening"] == list(UC_CAPITAL_COARSENING)
    assert redraw.parameters["investment_income_band_edges"] == list(
        UC_CAPITAL_INCOME_BAND_EDGES
    )
    assert stage.outputs == ("uc_reported_capital", "pension_credit_reported_capital")
    assert stage.rewrites == ("frs_benunit_capital", "would_claim_uc")


def test_stage_refuses_a_stale_marriage_based_donor_contract():
    stage = _stage()
    operations = tuple(
        replace(
            operation,
            parameters={**operation.parameters, "couple_status": "is_married"},
        )
        if operation.kind == "redraw_spi_reporter_capital"
        else operation
        for operation in stage.operations
    )
    transform = UKUCCapitalCoherenceStageTransform(
        stage=replace(stage, operations=operations)
    )
    with pytest.raises(ValueError, match="parameters drifted"):
        transform(_frame())


def test_stage_orders_after_every_universal_credit_report_writer() -> None:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    stages = spec.sources.stages
    coherence_index = next(
        index
        for index, stage in enumerate(stages)
        if stage.stage == "uc_capital_coherence"
    )
    reporter_writers = [
        (index, stage.stage)
        for index, stage in enumerate(stages)
        if "universal_credit_reported" in (*stage.outputs, *stage.rewrites)
    ]

    assert reporter_writers
    assert all(index < coherence_index for index, _ in reporter_writers)
    # Y1's limited capability status (microcosm#1095), the housing costs
    # element claim (microcosm#1710), the Universal Credit redraw
    # (microcosm#1334), the Move to UC claim draw (microcosm#1095), the Pension
    # Credit take-up redraw (microcosm#1069 c7), the TV licence draw
    # (microcosm#2040) and the Child Benefit redraw (microcosm#1063 c8) sit
    # between the coherence stage and the deduction attributes; none writes a
    # UC report.
    assert [
        stage.stage for stage in stages[coherence_index + 1 : coherence_index + 9]
    ] == [
        "uc_limited_capability",
        "uc_housing_costs_claim",
        "uc_take_up",
        "uc_legacy_closure_take_up",
        "pension_credit_take_up",
        "tv_licence_holding",
        "child_benefit_take_up",
        "uc_deduction_attributes",
    ]


def test_or_refresh_truth_table_and_same_capital_source() -> None:
    result = cohere_uc_capital(_frame())
    benunit = result.frame.table("benunit").set_index("benunit_id")

    assert benunit.loc[101, "would_claim_uc"]
    assert benunit.loc[201, "would_claim_uc"]
    assert benunit.loc[401, "would_claim_uc"]
    assert not benunit.loc[501, "would_claim_uc"]
    assert benunit.loc[1005, "would_claim_uc"]
    assert benunit.loc[1007, "would_claim_uc"]
    np.testing.assert_array_equal(
        benunit["uc_reported_capital"], benunit["frs_benunit_capital"]
    )
    # Pension Credit reads the same recorded capital, the unavailable
    # sentinel included (pe-uk#2018, uk-data#513).
    np.testing.assert_array_equal(
        benunit["pension_credit_reported_capital"], benunit["frs_benunit_capital"]
    )
    assert result.refreshed_would_claim_count == 4


def test_redraw_is_reporter_conditioned_cell_exact_and_household_weighted() -> None:
    result = cohere_uc_capital(_frame(), minimum_cell_donors=1)
    benunit = result.frame.table("benunit").set_index("benunit_id")

    # benunit 1005's identity draw is 0.364. The weighted donor CDF is
    # [0.1, 1.0], so it selects 200; an unweighted draw would select 100.
    assert benunit.loc[1005, "frs_benunit_capital"] == 200.0
    assert benunit.loc[1007, "frs_benunit_capital"] == 3_000.0
    # The SPI non-reporter is redrawn too, from the base non-reporters of its
    # cell (777,777 and 999,999 at equal weight): its copied answer is gone.
    draw = stable_identity_uniforms(
        np.asarray([1006]), seed=UC_CAPITAL_REDRAW_SEED, salt=UC_CAPITAL_REDRAW_SALT
    )[0]
    expected = 777_777.0 if draw < 0.5 else 999_999.0
    assert benunit.loc[1006, "frs_benunit_capital"] == expected
    assert benunit.loc[401, "frs_benunit_capital"] == 999_999.0
    assert result.redrawn_spi_reporter_count == 2
    assert result.redrawn_spi_benefit_units == 3
    assert result.coarsening_levels["exact_cell"] == 3


def test_capital_donor_cells_use_claimant_partnership_and_preserve_marital_status():
    frame = _frame()
    benunit = frame.table("benunit")
    # Cohabiting couple and a married claimant whose spouse is not in this
    # unit must use the couple and single donor cells respectively.
    benunit.loc[benunit["benunit_id"] == 1007, "is_married"] = False
    benunit.loc[benunit["benunit_id"] == 1005, "is_married"] = True
    frame = frame.replace_tables(benunit=benunit)
    marital_before = benunit["is_married"].copy()

    result = cohere_uc_capital(frame, minimum_cell_donors=1).frame.table("benunit")

    by_id = result.set_index("benunit_id")
    assert by_id.loc[1007, "frs_benunit_capital"] == 3_000.0
    assert by_id.loc[1005, "frs_benunit_capital"] == 200.0
    pd.testing.assert_series_equal(result["is_married"], marital_before)


def test_graph_scoped_capital_redraw_receives_claimant_roles() -> None:
    """The real node must retain role flags through executor input pruning."""

    frame = _frame()
    person = frame.table("person")
    benunit = frame.table("benunit")
    frame = frame.with_columns("household", region="LONDON")
    # The node reads the household's clone index, since the stage folds
    # geographic clones (microcosm#931); this frame is one clone.
    frame = frame.with_columns(
        "household", **{ladder_clone_index_column("household"): 0}
    )
    person["age"] = np.where(person["is_benunit_head"] | person["is_parent"], 40, 5)
    person[support_channel_column("person")] = person["person_benunit_id"].map(
        benunit.set_index("benunit_id")[support_channel_column("benunit")]
    )
    frame = frame.replace_tables(person=person)
    # Legal marriage disagrees with the intended donor cells in both directions.
    benunit.loc[benunit["benunit_id"] == 1007, "is_married"] = False
    benunit.loc[benunit["benunit_id"] == 1005, "is_married"] = True
    frame = frame.replace_tables(benunit=benunit)
    node = uk_spine_graph(source_mode="split").node("uc_capital_coherence")
    context = _project_context(
        node,
        Population.from_frame(frame, "capital-input"),
        key="0" * 64,
        sources={},
        tolerances={},
        numerics={},
    )
    transform = UKUCCapitalCoherenceStageTransform(
        stage=_stage(), minimum_cell_donors=1
    )
    result = UKStageKernel("uc_capital_coherence", transform).run(context)

    capital = result.columns[("benunit", "frs_benunit_capital")]
    assert capital.loc[1005] == 200.0
    assert capital.loc[1007] == 3_000.0
    # The non-reporter draws from base non-reporters, never reporters.
    assert capital.loc[1006] in (777_777.0, 999_999.0)
    assert result.columns[("benunit", "would_claim_uc")].loc[1007]
    assert (
        transform.checkpoint_metadata()["evidence"]["redrawn_spi_reporter_count"] == 2
    )


def test_transform_is_deterministic_and_idempotent() -> None:
    transform = UKUCCapitalCoherenceStageTransform(stage=_stage())

    first = transform(_frame())
    twin = UKUCCapitalCoherenceStageTransform(stage=_stage())(_frame())
    repeated = UKUCCapitalCoherenceStageTransform(stage=_stage())(first)

    for candidate in (twin, repeated):
        for entity in ("person", "benunit", "household"):
            pd.testing.assert_frame_equal(
                first.table(entity), candidate.table(entity), check_exact=True
            )
    evidence = transform.checkpoint_metadata()["evidence"]
    assert {key: evidence[key] for key in evidence if key not in RECEIPTS} == {
        "stage": "uc_capital_coherence",
        "post_fill_reporter_count": 5,
        "redrawn_spi_reporter_count": 2,
        "redrawn_spi_benefit_units": 3,
        "refreshed_would_claim_count": 4,
        "redraw_seed": UC_CAPITAL_REDRAW_SEED,
        "redraw_salt": UC_CAPITAL_REDRAW_SALT,
        "minimum_cell_donors": UC_CAPITAL_MINIMUM_CELL_DONORS,
    }
    # Two base reporters and two base non-reporters cannot fill a 20-donor
    # cell, so every SPI unit draws from its reporter-status pool.
    assert evidence["coarsening_levels"][UC_CAPITAL_COARSENING[-1]] == 3


def test_redraw_is_stable_under_input_row_permutation() -> None:
    frame = _frame()
    person = frame.table("person").copy()
    benunit = frame.table("benunit").copy()
    household = frame.table("household").copy()
    weights = frame.weights_for("household").values.copy()

    def redraw_tables(
        person_table: pd.DataFrame,
        benunit_table: pd.DataFrame,
        household_table: pd.DataFrame,
        household_weight_values: np.ndarray,
    ) -> pd.Series:
        reporter_ids = person_table.loc[
            person_table["universal_credit_reported"] > 0,
            "person_benunit_id",
        ]
        reporter = benunit_table["benunit_id"].isin(reporter_ids).to_numpy()
        base = benunit_table[support_channel_column("benunit")].eq("frs").to_numpy()
        redraw = benunit_table[support_channel_column("benunit")].eq("spi").to_numpy()
        capital = benunit_table["frs_benunit_capital"].to_numpy(dtype=float).copy()
        _redraw_spi_capital(
            benunit_table,
            person=person_table,
            household=household_table,
            weights=_household_to_benunit_weights(
                benunit_table,
                person=person_table,
                household=household_table,
                household_weights=household_weight_values,
            ),
            reporter=reporter,
            base=base,
            redraw=redraw,
            capital=capital,
            investment=benunit_financial_investment_income(person_table, benunit_table),
            minimum_cell_donors=1,
        )
        return pd.Series(capital, index=benunit_table["benunit_id"]).sort_index()

    expected = redraw_tables(person, benunit, household, weights)
    order = np.asarray([7, 2, 5, 0, 6, 1, 4, 3])
    actual = redraw_tables(
        person.sample(frac=1.0, random_state=91).reset_index(drop=True),
        benunit.iloc[order].reset_index(drop=True),
        household.iloc[order].reset_index(drop=True),
        weights[order],
    )

    pd.testing.assert_series_equal(expected, actual)


def test_stage_refuses_the_undefined_negative_interval() -> None:
    # Round-2 residual (a), stage-time arm: the -1 contract has exactly two
    # regions. A carrier value of -0.5 (finite, above the old bare floor,
    # not the sentinel) must refuse at the stage boundary, not flow on.
    frame = _frame()
    frame = frame.with_columns("benunit", frs_benunit_capital=-0.5)
    with pytest.raises(ValueError, match="sentinel or nonnegative"):
        cohere_uc_capital(frame)


def test_stage_refuses_near_sentinel_values_exactly() -> None:
    # #833: np.isclose admitted ~[-1.00001, -0.99999] as "exactly the
    # sentinel", silently reclassifying a corrupted value as a declared
    # absence. Sentinel equality is exact; the near-sentinel sliver refuses.
    frame = _frame()
    frame = frame.with_columns("benunit", frs_benunit_capital=-1.000005)
    with pytest.raises(ValueError, match="sentinel or nonnegative"):
        cohere_uc_capital(frame)


def test_children_band_caps_at_three_plus_and_boolean_helper_is_strict() -> None:
    np.testing.assert_array_equal(
        _dependent_children_band(pd.Series([0, 1, 2, 3, 8])),
        np.asarray([0, 1, 2, 3, 3], dtype=np.int8),
    )
    np.testing.assert_array_equal(
        _boolean_values(pd.Series([False, True], name="flag")),
        np.asarray([False, True]),
    )


def _with_investment_income(frame, income_by_benunit):
    person = frame.table("person")
    heads = person["is_benunit_head"].astype(bool)
    for benunit_id, amount in income_by_benunit.items():
        rows = heads & person["person_benunit_id"].eq(benunit_id)
        person.loc[rows, "dividend_income"] = amount
    return frame.replace_tables(person=person)


def test_investment_income_bands_follow_the_implied_capital_edges() -> None:
    income = np.asarray([0.0, 0.01, 240.0, 240.01, 640.0, 2_000.0, 8_000.0, 9e6])
    np.testing.assert_array_equal(
        _investment_income_band(income), [0, 1, 1, 2, 2, 3, 4, 5]
    )
    with pytest.raises(ValueError, match="nonnegative"):
        _investment_income_band(np.asarray([-1.0]))


def test_spi_capital_follows_the_units_own_investment_income() -> None:
    # Base reporters 101 and 201 hold 100 and 200 with no investment income;
    # give 201 GBP 1,000 of dividends (band 3) and the SPI reporter 1005 the
    # same: in exact cells it can only draw 201's capital.
    frame = _with_investment_income(_frame(), {201: 1_000.0, 1005: 1_000.0})
    result = cohere_uc_capital(frame, minimum_cell_donors=1)
    benunit = result.frame.table("benunit").set_index("benunit_id")
    assert benunit.loc[1005, "frs_benunit_capital"] == 200.0
    # Property income is not financial capital's income.
    frame = _frame()
    frame = frame.with_columns("person", property_income=50_000.0)
    np.testing.assert_array_equal(
        benunit_financial_investment_income(
            frame.table("person"), frame.table("benunit")
        ),
        np.zeros(len(frame.table("benunit"))),
    )


def test_coarsening_widens_in_the_declared_order_and_keeps_reporter_status() -> None:
    # A two-donor floor leaves the 1-child couple reporter cell (one donor)
    # short, so 1007 widens; its pool never includes a non-reporter's capital.
    result = cohere_uc_capital(_frame(), minimum_cell_donors=2)
    benunit = result.frame.table("benunit").set_index("benunit_id")
    assert benunit.loc[1007, "frs_benunit_capital"] in (100.0, 200.0, 3_000.0)
    assert benunit.loc[1005, "frs_benunit_capital"] in (100.0, 200.0, 3_000.0)
    assert benunit.loc[1006, "frs_benunit_capital"] in (777_777.0, 999_999.0)
    levels = result.coarsening_levels
    assert list(levels) == ["exact_cell", *UC_CAPITAL_COARSENING]
    assert sum(levels.values()) == 3
    assert levels["exact_cell"] == 2  # 1005 and 1006 have two donors each
    # Without any donor of its reporter status the unit refuses.
    frame = _frame()
    benunit_table = frame.table("benunit")
    benunit_table.loc[
        benunit_table["benunit_id"].isin([401, 501]), "frs_benunit_capital"
    ] = -1.0
    frame = frame.replace_tables(benunit=benunit_table)
    with pytest.raises(ValueError, match="reporter status False"):
        cohere_uc_capital(frame, minimum_cell_donors=1)


def test_receipt_counts_capital_below_what_the_income_implies() -> None:
    # 1005 reports GBP 1,000 of dividends (GBP 25,000 at 4%) and holds
    # 999,999 before; base 101 holds 100 against GBP 1,000.
    frame = _with_investment_income(_frame(), {101: 1_000.0, 1005: 1_000.0})
    result = cohere_uc_capital(frame, minimum_cell_donors=1)
    receipt = result.capital_against_investment_income
    before = receipt["before"]["implied_above_16000_capital_at_or_below"]
    after = receipt["after"]["implied_above_16000_capital_at_or_below"]
    assert before["frs"]["benefit_units"] == 1  # 101 is a base row: unchanged
    assert after["frs"]["benefit_units"] == 1
    assert before["spi"]["benefit_units"] == 0
    # 1005 now draws from its income band's donor, 101 (GBP 100).
    assert after["spi"]["benefit_units"] == 1
    assert receipt["after"]["spi_reporters_capital_above_16000"] == 0


def _property_tables():
    """Four households covering the shared-household cases (microcosm#1095).

    1: one couple unit. 2: pensioner parents, one of them the household
    reference person, with their working-age child's unit. 3: a lone parent
    with a 17-year-old dependant. 4: two single adults, the second of them the
    household reference person.
    """

    members = [
        # (person, benunit, household, age, is_household_head)
        (1, 11, 1, 40, True),
        (2, 11, 1, 38, False),
        (3, 21, 2, 70, True),
        (4, 21, 2, 68, False),
        (5, 22, 2, 30, False),
        (6, 31, 3, 35, True),
        (7, 31, 3, 17, False),
        (8, 41, 4, 50, False),
        (9, 42, 4, 45, True),
    ]
    person = pd.DataFrame(
        members,
        columns=[
            "person_id",
            "person_benunit_id",
            "person_household_id",
            "age",
            "is_household_head",
        ],
    )
    benunit = pd.DataFrame({"benunit_id": [11, 21, 22, 31, 41, 42]})
    household = pd.DataFrame(
        {
            "household_id": [1, 2, 3, 4],
            "other_residential_property_value": [
                100_000.0,
                90_000.0,
                40_000.0,
                10_000.0,
            ],
            "non_residential_property_value": [20_000.0, 0.0, 0.0, 2_000.0],
            "owned_land": [5_000.0, 30_000.0, 0.0, 0.0],
            "other_residential_property_secured_debt": [0.0, 0.0, 0.0, 0.0],
            "non_residential_property_secured_debt": [0.0, 0.0, 0.0, 0.0],
        }
    )
    return person, benunit, household


def test_the_reference_persons_unit_holds_the_households_property() -> None:
    person, benunit, household = _property_tables()

    uc = uc_property_capital_share(person, benunit, household)
    pension_credit = pension_credit_property_capital_share(person, benunit, household)

    # UC counts other residential and non-residential property at 90% of its
    # value, market value less 10% for the costs of sale. The household
    # reference person's unit holds all of it: the parents' unit and not their
    # child's in household 2, and the second adult's in household 4.
    np.testing.assert_allclose(
        uc, [108_000.0, 81_000.0, 0.0, 36_000.0, 0.0, 10_800.0], rtol=1e-12
    )
    # Pension Credit counts land as well, for the same unit.
    np.testing.assert_allclose(
        pension_credit,
        [112_500.0, 108_000.0, 0.0, 36_000.0, 0.0, 10_800.0],
        rtol=1e-12,
    )
    # No household's units hold more than its property.
    by_household = pd.Series(uc, index=[1, 2, 2, 3, 4, 4]).groupby(level=0).sum()
    np.testing.assert_allclose(
        by_household, [108_000.0, 81_000.0, 36_000.0, 10_800.0], rtol=1e-12
    )


def test_the_property_shares_net_the_debt_secured_on_each_class() -> None:
    """microcosm#1095: the debt secured on each property class comes off its
    value after the costs of sale, floored at zero class by class (UC Regs
    2013 reg 49(1)(b); SPC Regs 2002 reg 19(b)); owned land carries none."""

    person, benunit, household = _property_tables()
    household["other_residential_property_secured_debt"] = [30_000.0, 0.0, 0.0, 0.0]
    # 25,000 on buildings worth 20,000: that class floors at zero and takes
    # nothing off the other residential property.
    household["non_residential_property_secured_debt"] = [25_000.0, 0.0, 0.0, 0.0]

    uc = uc_property_capital_share(person, benunit, household)
    pension_credit = pension_credit_property_capital_share(person, benunit, household)

    np.testing.assert_allclose(
        uc, [60_000.0, 81_000.0, 0.0, 36_000.0, 0.0, 10_800.0], rtol=1e-12
    )
    np.testing.assert_allclose(
        pension_credit,
        [64_500.0, 108_000.0, 0.0, 36_000.0, 0.0, 10_800.0],
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="finite and nonnegative"):
        uc_property_capital_share(
            person,
            benunit,
            household.assign(other_residential_property_secured_debt=-1.0),
        )


def test_a_household_needs_exactly_one_reference_person() -> None:
    person, benunit, household = _property_tables()

    none = person.assign(
        is_household_head=person["is_household_head"] & (person["person_id"] != 9)
    )
    with pytest.raises(ValueError, match="exactly one household reference person"):
        uc_property_capital_share(none, benunit, household)
    two = person.assign(
        is_household_head=person["is_household_head"] | (person["person_id"] == 8)
    )
    with pytest.raises(ValueError, match="exactly one household reference person"):
        uc_property_capital_share(two, benunit, household)
    with pytest.raises(ValueError, match="must be a boolean column"):
        uc_property_capital_share(
            person.assign(is_household_head=1.0), benunit, household
        )


def test_recorded_capital_keeps_zero_and_the_unavailable_sentinel_distinct() -> None:
    share = np.asarray([0.0, 40_000.0, 6_000.0])
    carrier = np.asarray([0.0, 0.0, -1.0])

    np.testing.assert_array_equal(
        recorded_capital_with_property(carrier, share), [0.0, 40_000.0, -1.0]
    )


def test_a_unit_reporting_universal_credit_records_no_uc_property_share() -> None:
    person, benunit, household = _property_tables()
    # The parents' unit in household 2 and the lone parent report Universal
    # Credit. Each is its household reference person's unit.
    person["universal_credit_reported"] = np.where(
        person["person_id"].isin([3, 6]), 4_000.0, 0.0
    )

    recorded = uc_recorded_property_share(person, benunit, household)

    # A reporting unit keeps its receipt, and no other unit of its household
    # takes the property it does not record.
    np.testing.assert_allclose(
        recorded, [108_000.0, 0.0, 0.0, 0.0, 0.0, 10_800.0], rtol=1e-12
    )
    np.testing.assert_allclose(
        uc_property_capital_share(person, benunit, household),
        [108_000.0, 81_000.0, 0.0, 36_000.0, 0.0, 10_800.0],
        rtol=1e-12,
    )


def test_stage_records_capital_with_property_on_both_channels() -> None:
    frame = _frame()
    household = frame.table("household")
    # Base non-reporter 501 and SPI non-reporter 1006 hold other property. So
    # do base reporter 101 and SPI reporter 1005, who keep their receipt. Base
    # non-reporter 401 holds land, which is Pension Credit capital only.
    for household_id, value in (
        (5, 80_000.0),
        (7, 20_000.0),
        (1, 50_000.0),
        (6, 20_000.0),
    ):
        household.loc[
            household["household_id"].eq(household_id),
            "other_residential_property_value",
        ] = value
    household.loc[household["household_id"].eq(4), "owned_land"] = 30_000.0
    frame = frame.replace_tables(household=household)

    result = cohere_uc_capital(frame, minimum_cell_donors=1)
    benunit = result.frame.table("benunit").set_index("benunit_id")
    carrier = benunit["frs_benunit_capital"]

    # Each unit is its household reference person's, and the property counts
    # at 90% of its value.
    assert benunit.loc[501, "uc_reported_capital"] == carrier.loc[501] + 72_000.0
    assert benunit.loc[1006, "uc_reported_capital"] == carrier.loc[1006] + 18_000.0
    # Land is no UC capital.
    assert benunit.loc[401, "uc_reported_capital"] == carrier.loc[401]
    assert (
        benunit.loc[401, "pension_credit_reported_capital"]
        == carrier.loc[401] + 27_000.0
    )
    # A reporter keeps its receipt for UC; its Pension Credit capital still
    # holds the property.
    assert (
        benunit.loc[101, "pension_credit_reported_capital"]
        == carrier.loc[101] + 45_000.0
    )
    # A unit that reports Universal Credit records the carrier alone.
    unchanged = ~benunit.index.isin([501, 1006])
    np.testing.assert_array_equal(
        benunit.loc[unchanged, "uc_reported_capital"], carrier[unchanged]
    )
    receipt = result.property_shares
    assert receipt["owners"] == "household_reference_person_unit"
    assert receipt["valuation"] == 0.9
    assert receipt["universal_credit"]["frs"]["benefit_units_with_share"] == 1
    assert receipt["universal_credit"]["spi"]["benefit_units_with_share"] == 1
    # Pension Credit capital holds the property of every unit above, the two
    # reporters' included, and 401's land.
    assert receipt["pension_credit"]["frs"]["benefit_units_with_share"] == 3
    assert receipt["pension_credit"]["spi"]["benefit_units_with_share"] == 2
    # 101 holds GBP 100 and 1005 draws a reporter's GBP 100 or 200; the
    # property each would hold would take it over GBP 16,000.
    assert receipt["uc_reporters_keeping_receipt"] == {
        "frs": {
            "benefit_units": 1,
            "weighted_share_withheld": 45_000.0,
            "units_kept_at_or_below_16000": 1,
        },
        "spi": {
            "benefit_units": 1,
            "weighted_share_withheld": 9_000.0,
            "units_kept_at_or_below_16000": 1,
        },
    }
    assert receipt["uc_reporters_recorded_capital_above_16000"] == {"frs": 0, "spi": 0}


def test_stage_passes_the_unavailable_sentinel_through_property() -> None:
    frame = _frame()
    benunit_table = frame.table("benunit")
    benunit_table.loc[benunit_table["benunit_id"].eq(501), "frs_benunit_capital"] = -1.0
    frame = frame.replace_tables(benunit=benunit_table)
    household = frame.table("household")
    household.loc[
        household["household_id"].eq(5), "other_residential_property_value"
    ] = 80_000.0
    frame = frame.replace_tables(household=household)

    benunit = (
        cohere_uc_capital(frame, minimum_cell_donors=1)
        .frame.table("benunit")
        .set_index("benunit_id")
    )

    assert benunit.loc[501, "uc_reported_capital"] == -1.0
    assert benunit.loc[501, "pension_credit_reported_capital"] == -1.0


def test_stage_refuses_a_drifted_property_share_declaration() -> None:
    stage = _stage()
    operations = tuple(
        replace(
            operation,
            parameters={
                **operation.parameters,
                "derived": {
                    **operation.parameters["derived"],
                    "uc_reported_capital": "frs_benunit_capital",
                },
            },
        )
        if operation.kind == "derive"
        else operation
        for operation in stage.operations
    )
    transform = UKUCCapitalCoherenceStageTransform(
        stage=replace(stage, operations=operations)
    )
    with pytest.raises(ValueError, match="derive operation"):
        transform(_frame())


def test_geographic_clones_donate_once_at_their_whole_weight() -> None:
    """Two geographic clones of every unit at half its weight donate as the
    units donate alone: every SPI unit's clone 0 draws the capital it draws
    without clones, and a cell's donor count reads units, not clones, so
    each clone draws at its unit's coarsening level (microcosm#931)."""

    alone = cohere_uc_capital(_frame(), minimum_cell_donors=2)
    cloned = cohere_uc_capital(with_geographic_clones(_frame()), minimum_cell_donors=2)
    benunit = cloned.frame.table("benunit")
    first = benunit.loc[benunit[ladder_clone_index_column("benunit")] == 0]
    pd.testing.assert_series_equal(
        first.set_index("benunit_id")["frs_benunit_capital"],
        alone.frame.table("benunit").set_index("benunit_id")["frs_benunit_capital"],
    )
    assert cloned.coarsening_levels == {
        level: 2 * count for level, count in alone.coarsening_levels.items()
    }


def _rebuilt(
    frame, *, person=None, benunit=None, household=None, household_weights=None
):
    """``frame`` with the given tables or weights replaced, at its weight kind."""

    weights = frame.weights_for("household")
    return uk_national_frame(
        person=frame.table("person") if person is None else person,
        benunit=frame.table("benunit") if benunit is None else benunit,
        household=frame.table("household") if household is None else household,
        household_weights=(
            weights.values if household_weights is None else household_weights
        ),
        weight_kind=weights.kind,
        time_period="2024",
    )


def _variant_clones(frame, n_clones: int):
    """``frame`` as ``n_clones`` geographic clones whose base units differ.

    Each base unit's capital rises by one pound a clone, so no donor's clones
    agree on what it donates, and every clone donates as a variant of its own.
    """

    cloned = clone_first_frame(frame, n_clones)
    person = cloned.table("person")
    unit_households = person.drop_duplicates("person_benunit_id").set_index(
        "person_benunit_id"
    )["person_household_id"]
    household_clones = cloned.table("household").set_index("household_id")[
        ladder_clone_index_column("household")
    ]
    benunit = cloned.table("benunit").copy()
    clone = benunit["benunit_id"].map(unit_households).map(household_clones)
    base = benunit[support_channel_column("benunit")].eq("frs")
    benunit["frs_benunit_capital"] += np.where(base, clone, 0)
    return _rebuilt(cloned, benunit=benunit)


def _with_a_high_value_copy(frame, household_id: int, *, offset: int):
    """``frame`` with a high-value support copy of one household.

    The copy keeps its root's source household and every value, with each
    id up ``offset`` and the high-value copy flag and index set.
    """

    person = frame.table("person")
    benunit = frame.table("benunit")
    household = frame.table("household")
    root = household["household_id"].eq(household_id).to_numpy()
    members = person.loc[person["person_household_id"].eq(household_id)].copy()
    units = benunit.loc[benunit["benunit_id"].isin(members["person_benunit_id"])]
    units = units.copy()
    copy = household.loc[root].copy()
    for column in ("person_id", "person_benunit_id", "person_household_id"):
        members[column] += offset
    units["benunit_id"] += offset
    copy["household_id"] += offset
    copy["household_is_high_value_support_copy"] = True
    copy["high_value_support_copy_index"] = 1
    weights = frame.weights_for("household").values
    return _rebuilt(
        frame,
        person=pd.concat([person, members], ignore_index=True),
        benunit=pd.concat([benunit, units], ignore_index=True),
        household=pd.concat([household, copy], ignore_index=True),
        household_weights=np.concatenate([weights, weights[root]]),
    )


def test_a_one_clone_index_redraws_as_a_frame_without_clones() -> None:
    """At one clone every donor row is a survey record of its own, so each
    cell counts its donor rows, as before (microcosm#931)."""

    for minimum in (1, 2, 3):
        alone = cohere_uc_capital(_frame(), minimum_cell_donors=minimum)
        indexed = cohere_uc_capital(
            clone_first_frame(_frame(), 1), minimum_cell_donors=minimum
        )
        for entity in ("person", "benunit"):
            pd.testing.assert_frame_equal(
                indexed.frame.table(entity), alone.frame.table(entity), check_exact=True
            )
        assert indexed.evidence() == alone.evidence()


def test_variant_clones_count_once_toward_a_cells_donors() -> None:
    """A unit's geographic clones that differ donate apart, yet count as one
    survey record toward the donors a cell needs, so at three clones every
    SPI unit's clones draw at its one-clone coarsening level (María's ruling
    of 2026-11-10, microcosm#931). Counted in rows, the couple reporter cell's
    one donor would count three and stop widening there."""

    alone = cohere_uc_capital(_frame(), minimum_cell_donors=2)
    cloned = cohere_uc_capital(_variant_clones(_frame(), 3), minimum_cell_donors=2)
    # The couple reporter unit's exact cell holds one donor, so it widens.
    assert alone.coarsening_levels[UC_CAPITAL_COARSENING[1]] == 1
    assert cloned.coarsening_levels == {
        level: 3 * count for level, count in alone.coarsening_levels.items()
    }


def test_a_high_value_copy_counts_as_a_donor_of_its_own() -> None:
    """A copy other than a geographic clone is a survey record of its own,
    though it keeps its root's source household (María's ruling of
    2026-11-10, microcosm#931): a high-value copy of the couple reporter
    donor gives that cell the two donors it needs."""

    alone = cohere_uc_capital(_frame(), minimum_cell_donors=2)
    copied = cohere_uc_capital(
        _with_a_high_value_copy(_frame(), 3, offset=10_000), minimum_cell_donors=2
    )
    assert alone.coarsening_levels["exact_cell"] == 2
    assert copied.coarsening_levels["exact_cell"] == 3


def test_the_capital_fold_receipt_is_absent_at_one_clone_and_rounded_at_three() -> None:
    """The stage records how its donor fold met its survey records only on a
    frame of more than one geographic clone: the clone count, the selected
    donors' and the varied donors' distinct source households, rounded, and
    the varied share only from ten varied households up (microcosm#931)."""

    from microcosm.build.uk_runtime.household_lineage import GEOGRAPHIC_FOLD_EVIDENCE

    for frame in (_frame(), clone_first_frame(_frame(), 1)):
        result = cohere_uc_capital(frame, minimum_cell_donors=2)
        assert result.geographic_fold is None
        assert GEOGRAPHIC_FOLD_EVIDENCE not in result.evidence()
    # Five base units donate, and no unit's clones differ.
    alike = cohere_uc_capital(clone_first_frame(_frame(), 3), minimum_cell_donors=2)
    assert alike.evidence()[GEOGRAPHIC_FOLD_EVIDENCE] == {
        "clone_count": 3,
        "records": "3-9",
        "varied_records": 0,
        "varied_share": 0,
    }
    # Every base unit's clones differ on the capital it donates.
    varied = cohere_uc_capital(_variant_clones(_frame(), 3), minimum_cell_donors=2)
    assert varied.evidence()[GEOGRAPHIC_FOLD_EVIDENCE] == {
        "clone_count": 3,
        "records": "3-9",
        "varied_records": "3-9",
        "varied_share": "3-9",
    }


def _with_a_sentinel_unit_beside_property() -> object:
    """``_frame()`` with a second unit in household 4, on the unavailable
    sentinel, beside the reference person's unit, which records the
    household's property."""

    frame = _frame()
    person = frame.table("person")
    lodger = person.loc[person["person_id"].eq(4001)].assign(
        person_id=4002, person_benunit_id=402, is_household_head=False
    )
    benunit = frame.table("benunit")
    unit = benunit.loc[benunit["benunit_id"].eq(401)].assign(
        benunit_id=402, frs_benunit_capital=-1.0
    )
    household = frame.table("household").copy()
    household.loc[
        household["household_id"].eq(4), "other_residential_property_value"
    ] = 80_000.0
    return _rebuilt(
        frame,
        person=pd.concat([person, lodger], ignore_index=True)
        .sort_values("person_id")
        .reset_index(drop=True),
        benunit=pd.concat([benunit, unit], ignore_index=True)
        .sort_values("benunit_id")
        .reset_index(drop=True),
        household=household,
    )


def test_sentinel_units_beside_property_count_source_households_at_any_k() -> None:
    """The units on the sentinel beside a unit recording its household's
    property count by source household among geographic clone 0's units, so
    three clones read as one does, where a count of rows would leave the small
    cell (microcosm#931)."""

    frame = _with_a_sentinel_unit_beside_property()
    counts = {
        clones: cohere_uc_capital(
            frame if clones == 1 else clone_first_frame(frame, clones),
            minimum_cell_donors=1,
        ).property_shares["sentinel_units_beside_recorded_property"]
        for clones in (1, 3)
    }
    assert counts[3] == counts[1] == "<3"
