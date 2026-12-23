"""Tests split from packages/microcosm-build/tests/test_us_other_health_insurance.py."""

# ruff: noqa: F403, F405
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime.household_batches import run_input_batches_here
from test_support.microcosm_build.us_other_health_insurance import *


def test_archive_urls_pin_exact_derivation_outputs_predictors_and_splice() -> None:
    commit = "42ed5d45c56df80d754fbe24cce21cfeb8d05cbe"
    urls = (
        OTHER_HEALTH_INSURANCE_ARCHIVED_DERIVATION_URL,
        OTHER_HEALTH_INSURANCE_ARCHIVED_PUF_OUTPUTS_URL,
        OTHER_HEALTH_INSURANCE_ARCHIVED_PUF_PREDICTORS_URL,
        OTHER_HEALTH_INSURANCE_ARCHIVED_PUF_IMPUTATION_URL,
        OTHER_HEALTH_INSURANCE_ARCHIVED_PUF_SPLICE_URL,
    )
    assert all(commit in url for url in urls)
    assert OTHER_HEALTH_INSURANCE_ARCHIVED_DERIVATION_URL.endswith(
        "datasets/cps/cps.py#L828-L944"
    )
    assert OTHER_HEALTH_INSURANCE_ARCHIVED_PUF_OUTPUTS_URL.endswith(
        "datasets/cps/extended_cps.py#L135-L194"
    )
    assert OTHER_HEALTH_INSURANCE_ARCHIVED_PUF_PREDICTORS_URL.endswith(
        "datasets/cps/extended_cps.py#L234-L248"
    )
    assert OTHER_HEALTH_INSURANCE_ARCHIVED_PUF_IMPUTATION_URL.endswith(
        "datasets/cps/extended_cps.py#L639-L745"
    )
    assert OTHER_HEALTH_INSURANCE_ARCHIVED_PUF_SPLICE_URL.endswith(
        "datasets/cps/extended_cps.py#L1014-L1076"
    )


def test_stage_manifest_pins_residual_and_joint_puf_qrf() -> None:
    spec = us_other_health_insurance_stage_spec()

    assert spec.stage == "other_health_insurance_premiums"
    assert spec.survey == "Census CPS ASEC"
    assert spec.source == "https://www.census.gov/programs-surveys/cps.html"
    assert spec.grain == "person"
    assert spec.outputs == US_OTHER_HEALTH_INSURANCE_STAGE_OUTPUT_COLUMNS
    assert spec.outputs == (
        *US_OTHER_HEALTH_INSURANCE_OUTPUT_COLUMNS,
        *US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS,
    )
    assert spec.nonnegative_outputs == (
        *US_OTHER_HEALTH_INSURANCE_OUTPUT_COLUMNS,
        US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS[0],
    )
    assert US_OTHER_HEALTH_INSURANCE_NONCONSTANT_PERSON_COLUMNS == (_OTHER,)
    assert [operation.kind for operation in spec.operations] == [
        "read_table",
        "attribute_self_employed_health_premiums",
        "derive_other_health_insurance_premiums",
        "impute_other_health_insurance_premiums_to_puf_support",
    ]
    assert spec.operations[0].parameters == {
        "table": "person",
        "weight": "person_weight",
    }
    assert spec.operations[2].parameters == {
        "reported_source": _REPORTED,
        "chip_premium_source": "chip_premium",
        "marketplace_net_premium_source": "marketplace_net_premium",
        "medicaid_premium_source": "medicaid_premium",
        "output": _OTHER,
    }
    assert spec.operations[3].parameters == {
        "predictors": list(_PREDICTORS),
        "max_train_samples": 5_000,
        "n_estimators": 100,
        "seed_from_build_config": True,
        "weight": "person_weight",
    }
    assert spec.operations[1].parameters == {
        "reported_source": _REPORTED,
        "self_employment_income_sources": list(
            US_SE_HEALTH_SELF_EMPLOYMENT_INCOME_SOURCES
        ),
        "medicare_age_source": "age",
        "medicare_age_threshold": US_SE_HEALTH_MEDICARE_AGE_THRESHOLD,
        "medicare_ssdi_source": "social_security_disability",
        "employer_coverage_source": "has_esi",
        "output_premiums": US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS[0],
        "output_self_employed_flag": US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS[1],
        "puf_deduction_source": "puf_se_health_deduction",
        "earned_income_limit": "self_employed_health_insurance_earned_income_limit",
        "income_band_edges": [25000, 50000, 100000, 200000, 500000],
        "seed_from_build_config": True,
        "weight": "tax_unit_weight",
    }
    assert "PUF-only residual-order exceedances remain diagnostics" in spec.notes
    assert "departs from that rule: it splits each modeled premium" in spec.notes

    handlers = us_source_operation_handlers()
    assert (
        handlers["derive_other_health_insurance_premiums"]
        is derive_us_other_health_insurance_from_manifest
    )
    assert (
        handlers["impute_other_health_insurance_premiums_to_puf_support"]
        is impute_us_other_health_insurance_to_puf_support_from_manifest
    )
    assert (
        handlers["attribute_self_employed_health_premiums"]
        is attribute_us_se_health_premiums_from_manifest
    )


def test_asec_residual_is_exact_nonnegative_and_does_not_mutate_source() -> None:
    source = pd.DataFrame(
        {
            _REPORTED: [0.0, 100.0, 500.0, 1_000.0],
            "chip_premium": [0.0, 80.0, 100.0, 100.0],
            "marketplace_net_premium": [0.0, 30.0, 200.0, 200.0],
            "medicaid_premium": [0.0, 10.0, 300.0, 300.0],
        }
    )
    original = source.copy(deep=True)

    result = derive_us_other_health_insurance_from_asec(source)

    assert result[_OTHER].tolist() == [0.0, 0.0, 0.0, 400.0]
    pd.testing.assert_frame_equal(source, original)


@pytest.mark.parametrize(
    ("column", "bad_value", "message"),
    [
        (_REPORTED, np.nan, "nonnumeric or nonfinite"),
        ("chip_premium", np.inf, "nonnumeric or nonfinite"),
        ("marketplace_net_premium", -1.0, "negative"),
        ("medicaid_premium", -1.0, "negative"),
    ],
)
def test_asec_residual_fails_closed_on_invalid_sources(
    column: str,
    bad_value: float,
    message: str,
) -> None:
    source = pd.DataFrame(
        {
            _REPORTED: [1_000.0],
            "chip_premium": [0.0],
            "marketplace_net_premium": [0.0],
            "medicaid_premium": [0.0],
        }
    )
    source.loc[0, column] = bad_value

    with pytest.raises(SourceRuntimeError, match=message):
        derive_us_other_health_insurance_from_asec(source)


def test_with_inputs_preserves_measured_asec_and_carries_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)
    frame = _frame()
    original = frame.table("person").copy(deep=True)

    result = with_us_other_health_insurance_inputs(frame, seed=0, time_period=2024)

    pd.testing.assert_frame_equal(frame.table("person"), original)
    np.testing.assert_allclose(result.table("person")[_REPORTED], _REPORTED_VALUES)
    np.testing.assert_allclose(result.table("person")[_OTHER], _REPORTED_VALUES)
    gate = us_other_health_insurance_signal_gate(result)
    assert gate.passed, gate.failures


def test_tax_unit_premiums_are_split_by_reported_premium() -> None:
    frame = _frame()
    person = frame.table("person")
    person.loc[1, "person_tax_unit_id"] = person.loc[0, "person_tax_unit_id"]
    person.loc[3, "person_tax_unit_id"] = person.loc[5, "person_tax_unit_id"]
    frame = frame.replace_tables(
        person=person, tax_unit=frame.table("tax_unit").drop(index=[1, 3])
    )

    allocated = module._tax_unit_values_by_reported_premium(
        frame,
        np.arange(1.0, frame.n("tax_unit") + 1.0) * 100.0,
        variable="chip_premium",
    )

    # The first two people share a unit, and only the second reports a premium.
    assert allocated[:2].tolist() == [0.0, 100.0]
    # The fourth and sixth share a unit with 400 and report 2,000 and 3,000.
    np.testing.assert_allclose(allocated[[3, 5]], [160.0, 240.0], rtol=1e-12)
    # The eighth person, alone in a unit with 600, reports 4,000.
    assert allocated[7] == 600.0
    # Nobody else reports a premium, so their units' amounts go to nobody.
    assert np.flatnonzero(allocated).tolist() == [1, 3, 5, 7]


@pytest.mark.parametrize(
    ("values", "person_units", "reported", "error", "message"),
    [
        ([1.0], [1, 2], [5.0, 5.0], ValueError, "expected \\(2,\\) for tax units"),
        ([1.0, -1.0], [1, 2], [5.0, 5.0], ValueError, "finite and nonnegative"),
        ([1.0, np.nan], [1, 2], [5.0, 5.0], ValueError, "finite and nonnegative"),
        ([1.0, 1.0], [1, 9], [5.0, 5.0], ValueError, "unknown person tax-unit"),
        ([1.0, 1.0], [1, 1], [5.0, 5.0], ValueError, "tax units without people"),
        ([1.0, 1.0], [1, 2], None, SourceRuntimeError, "requires source column"),
        ([1.0, 1.0], [1, 2], [5.0, np.nan], SourceRuntimeError, "nonfinite"),
        ([1.0, 1.0], [1, 2], [5.0, -5.0], SourceRuntimeError, "negative"),
    ],
    ids=[
        "wrong-length",
        "negative-premium",
        "missing-premium",
        "unknown-unit",
        "empty-unit",
        "no-reported-column",
        "missing-report",
        "negative-report",
    ],
)
def test_the_premium_split_refuses_bad_inputs(
    values, person_units, reported, error, message
) -> None:
    person = pd.DataFrame({"person_tax_unit_id": person_units})
    if reported is not None:
        person[_REPORTED] = reported
    tables = {"person": person, "tax_unit": pd.DataFrame({"tax_unit_id": [1, 2]})}

    # A Frame refuses some of these tables itself, so this stands in for one.
    with pytest.raises(error, match=message):
        module._tax_unit_values_by_reported_premium(
            SimpleNamespace(table=tables.__getitem__),
            np.asarray(values),
            variable="chip_premium",
        )


_GROUP_ENTITIES = ("household", "tax_unit", "spm_unit", "family", "marital_unit")


def _premium_frame(
    reported_by_unit: list[list[float]],
    modeled_by_unit: list[tuple[float, float, float]],
    *,
    row_order: list[int] | None = None,
    self_employment: float = 0.0,
) -> Frame:
    """Run the stage with each unit's reports and three modeled premiums."""

    units = np.repeat(
        np.arange(1, len(reported_by_unit) + 1),
        [len(unit) for unit in reported_by_unit],
    )
    count = len(units)
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, count + 1),
            **{f"person_{entity}_id": units for entity in _GROUP_ENTITIES},
            _REPORTED: np.concatenate(reported_by_unit).astype(np.float64),
            "age": 40,
            "has_esi": False,
            "farm_operations_income": 0.0,
            "partnership_self_employment_net_earnings": 0.0,
            "self_employment_income_before_lsr": self_employment,
            "sstb_self_employment_income_before_lsr": 0.0,
            "social_security_disability": 0.0,
        }
    )
    if row_order is not None:
        person = person.iloc[row_order].reset_index(drop=True)
    unit_ids = np.unique(units)
    frame = Frame(
        {
            "person": person,
            **{
                entity: pd.DataFrame({f"{entity}_id": unit_ids})
                for entity in _GROUP_ENTITIES
            },
        },
        US_SCHEMA,
        {"household": Weights(np.ones(len(unit_ids)), WeightKind.DESIGN)},
    )

    class UnitPremiumEngine(_StandInPremiumEngine):
        def premiums(self, batch: Frame) -> dict[str, np.ndarray]:
            rows = batch.table("tax_unit")["tax_unit_id"].to_numpy() - 1
            return dict(
                zip(
                    module.US_OTHER_HEALTH_INSURANCE_MODELED_PREMIUM_VARIABLES,
                    np.asarray(modeled_by_unit, dtype=np.float64)[rows].T,
                    strict=True,
                )
            )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "PolicyEngineUSEngine", UnitPremiumEngine)
        return with_us_other_health_insurance_inputs(frame, seed=0, time_period=2024)


def _other_premiums(
    reported_by_unit, modeled_by_unit, *, row_order=None
) -> pd.DataFrame:
    """Return the people in member order, whatever order the stage saw."""

    result = _premium_frame(reported_by_unit, modeled_by_unit, row_order=row_order)
    return result.table("person").sort_values("person_id", ignore_index=True)


def test_exhausted_premiums_give_no_signal() -> None:
    # Self-employment supplies the separate attribution signal the gate checks.
    result = _premium_frame(
        [[29, 71], [0], [0], [0]], [(100, 0, 0)] + [(0, 0, 0)] * 3, self_employment=1.0
    )
    gate = us_other_health_insurance_signal_gate(result)
    assert not gate.passed
    assert len(gate.failures) == 1
    assert gate.failures[0].startswith(f"{_OTHER}: positive share 0.0000")
    assert result.person[_OTHER].tolist() == [0.0] * 5


def test_exhaustion_uses_the_unit_total_and_relative_rounding() -> None:
    person = _other_premiums(
        [[29, 71], [29, 71], [29, 71], [0.001]],
        [(20, 30, 50), (20, 30, 50 - 5e-8), (20, 30, 50 - 2e-7), (0.001 - 2e-12, 0, 0)],
    )
    assert person[_OTHER].iloc[:4].tolist() == [0.0] * 4
    assert (person[_OTHER].iloc[4:] > 0.0).all()


def test_the_member_who_reports_a_premium_takes_the_subtraction() -> None:
    """The first person reports nothing, so subtracting there loses the 400."""

    person = _other_premiums([[0.0, 1_000.0]], [(400.0, 0.0, 0.0)])

    assert person[_OTHER].tolist() == [0.0, 600.0]
    assert person[_REPORTED].tolist() == [0.0, 1_000.0]


def test_two_reporters_share_the_subtraction() -> None:
    """The first person reports 100, so subtracting there loses 300 of the 400."""

    person = _other_premiums([[100.0, 900.0]], [(100.0, 250.0, 50.0)])

    np.testing.assert_allclose(person[_OTHER], [60.0, 540.0], rtol=1e-12)


_DOLLARS = st.one_of(st.just(0), st.integers(0, 30_000))


@settings(max_examples=100, deadline=None)
@given(
    units=st.lists(
        st.tuples(
            st.lists(_DOLLARS, min_size=1, max_size=5),
            st.tuples(_DOLLARS, _DOLLARS, _DOLLARS),
        ),
        min_size=1,
        max_size=4,
    ),
    shuffler=st.randoms(use_true_random=False),
)
@example(units=[([0, 1_000], (400, 0, 0))], shuffler=None)
def test_each_units_other_premium_is_its_report_less_its_modeled_premium(
    units, shuffler
) -> None:
    """Each unit is its members' reports and its three modeled premiums."""

    reports = [unit_reports for unit_reports, _ in units]
    row_order = list(range(sum(map(len, reports))))
    if shuffler is not None:
        shuffler.shuffle(row_order)

    person = _other_premiums(
        reports, [premiums for _, premiums in units], row_order=row_order
    )

    reported = np.asarray([sum(unit_reports) for unit_reports in reports], dtype=float)
    modeled = np.asarray([sum(premiums) for _, premiums in units], dtype=float)
    other = person.groupby("person_tax_unit_id")[_OTHER].sum().to_numpy()
    np.testing.assert_allclose(
        other, np.maximum(reported - modeled, 0.0), rtol=0.0, atol=1e-6
    )
    # What came off is the modeled premium, up to what the unit reported.
    subtracted = (
        (person[_REPORTED] - person[_OTHER])
        .groupby(person["person_tax_unit_id"])
        .sum()
        .to_numpy()
    )
    np.testing.assert_allclose(
        subtracted, np.minimum(modeled, reported), rtol=0.0, atol=1e-6
    )
    # Nobody's residual is negative or above their own report, and the reports
    # themselves don't change.
    assert person[_OTHER].between(0.0, person[_REPORTED]).all()
    assert person[_REPORTED].tolist() == [
        float(report) for unit_reports in reports for report in unit_reports
    ]


def test_modeled_premiums_batch_by_household_and_realign_tax_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _frame()
    person_tax_unit_ids = np.asarray(
        [210, 201, 209, 202, 208, 203, 207, 204, 206, 205],
        dtype=np.int64,
    )
    frame = frame.with_columns("person", person_tax_unit_id=person_tax_unit_ids)
    calls: list[np.ndarray] = []
    engines: list[_StandInPremiumEngine] = []

    class IdPremiumEngine(_StandInPremiumEngine):
        def __init__(self) -> None:
            super().__init__()
            engines.append(self)

        def premiums(self, batch: Frame) -> dict[str, np.ndarray]:
            tax_unit_ids = batch.table("tax_unit")["tax_unit_id"].to_numpy()
            calls.append(tax_unit_ids.copy())
            factor = tax_unit_ids.astype(np.float64) - 200.0
            return {
                "chip_premium": factor,
                "marketplace_net_premium": factor * 2.0,
                "medicaid_premium": factor * 3.0,
            }

    monkeypatch.setattr(module, "PolicyEngineUSEngine", IdPremiumEngine)

    result = with_us_other_health_insurance_inputs(
        frame,
        seed=0,
        time_period=2024,
        maximum_microsim_batch_size=3,
    )

    assert [len(call) for call in calls] == [3, 3, 3, 1]
    assert set(np.concatenate(calls)) == set(range(201, 211))
    # One adapter for the stage; each batch engine was released.
    (engine,) = engines
    assert len(engine.simulations) == 4
    assert all(simulation.populations == {} for simulation in engine.simulations)
    expected_modeled = (person_tax_unit_ids - 200.0) * 6.0
    np.testing.assert_allclose(
        result.table("person")[_OTHER],
        np.maximum(_REPORTED_VALUES - expected_modeled, 0.0),
    )
    gate = us_other_health_insurance_signal_gate(result)
    assert gate.passed, gate.failures


def test_premium_batches_collect_garbage_like_the_release_tools_loops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic collection is off inside each batch, a youngest-generation
    collection follows each batch, and one full collection ends the pass."""

    import gc

    automatic_collection_in_batches: list[bool] = []
    collections: list[tuple] = []

    class RecordingEngine(_ZeroPremiumEngine):
        def premiums(self, batch: Frame) -> dict[str, np.ndarray]:
            automatic_collection_in_batches.append(gc.isenabled())
            return super().premiums(batch)

    monkeypatch.setattr(module, "PolicyEngineUSEngine", RecordingEngine)
    monkeypatch.setattr(gc, "collect", lambda *args: collections.append(args) or 0)
    assert gc.isenabled()

    module._materialize_modeled_premiums(
        _frame(), time_period=2024, maximum_microsim_batch_size=3
    )

    assert automatic_collection_in_batches == [False] * 4
    assert collections == [(0,)] * 4 + [()]
    assert gc.isenabled()


@pytest.mark.parametrize("refuse_population_aggregates", [None, True])
def test_stage_passes_the_refusal_switch_to_its_premium_batches(
    monkeypatch: pytest.MonkeyPatch, refuse_population_aggregates
) -> None:
    """One batch holds the whole pool, so by default its engine may hold a
    population aggregate; a caller that switches the refusal on through the
    stage gets it refused."""

    class AggregateEngine(_ZeroPremiumEngine):
        def build_microsimulation(self, frame: Frame, period: int):
            simulation = super().build_microsimulation(frame, period)
            simulation.get_holder = lambda variable: SimpleNamespace(
                get_known_periods=lambda: (
                    ["2024"] if variable == "medicaid_slcsp_state_denominator" else []
                )
            )
            return simulation

    monkeypatch.setattr(module, "PolicyEngineUSEngine", AggregateEngine)

    def run_stage():
        return with_us_other_health_insurance_inputs(
            _frame(),
            seed=0,
            time_period=2024,
            refuse_population_aggregates=refuse_population_aggregates,
        )

    if refuse_population_aggregates:
        with pytest.raises(
            ValueError,
            match=(
                "^The other-health-insurance premium pass is not batch-invariant: "
                "the engine for household batch 1/1 computed "
                "medicaid_slcsp_state_denominator@2024"
            ),
        ):
            run_stage()
    else:
        run_stage()


class _TaxUnitIdPremiumEngine(_StandInPremiumEngine):
    """Premiums that depend only on each tax unit's ID, so a batch placed at
    the wrong tax units changes the result."""

    def premiums(self, batch: Frame) -> dict[str, np.ndarray]:
        factor = batch.table("tax_unit")["tax_unit_id"].to_numpy() - 200.0
        return {
            "chip_premium": factor.astype(np.float64),
            "marketplace_net_premium": factor * 2.0,
            "medicaid_premium": factor * 3.0,
        }


def _tax_unit_id_frame() -> Frame:
    frame = _frame()
    return frame.with_columns(
        "person",
        person_tax_unit_id=np.asarray(
            [210, 201, 209, 202, 208, 203, 207, 204, 206, 205], dtype=np.int64
        ),
    )


def test_the_premium_batch_returns_its_tax_units_and_their_premiums() -> None:
    """The per-batch function the pool workers run returns the batch's tax-unit
    IDs and each premium for them, in the batch's tax-unit order (tracker
    task 2.3 · 2)."""

    frame = _tax_unit_id_frame()
    engine = _TaxUnitIdPremiumEngine()
    tax_unit_ids, premiums = module.modeled_premium_batch(
        frame,
        period=2024,
        engine=engine,
        batch=1,
        batches=1,
        refuse_population_aggregates=False,
    )
    expected_ids = frame.table("tax_unit")["tax_unit_id"].to_numpy()
    np.testing.assert_array_equal(tax_unit_ids, expected_ids)
    assert set(premiums) == set(
        module.US_OTHER_HEALTH_INSURANCE_MODELED_PREMIUM_VARIABLES
    )
    np.testing.assert_allclose(premiums["chip_premium"], expected_ids - 200.0)
    np.testing.assert_allclose(
        premiums["medicaid_premium"], (expected_ids - 200.0) * 3.0
    )
    # The batch engine was released.
    (simulation,) = engine.simulations
    assert simulation.populations == {}


def test_a_batch_runner_gets_the_premium_batch_its_period_and_one_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stage hands the runner it is given the household batch plan, the
    per-batch function, a placement callback and the batch arguments: the
    period and one fresh adapter, which each pool worker copies. A runner
    that runs the batches here gives the same premiums as the default."""

    monkeypatch.setattr(module, "PolicyEngineUSEngine", _TaxUnitIdPremiumEngine)
    runner_calls: list[dict[str, object]] = []

    def recording_runner(frame, plan, batch_function, place, **arguments):
        runner_calls.append(
            {
                "frame": frame,
                "batches": len(plan.batches),
                "refusal": plan.refuse_population_aggregates,
                "batch_function": batch_function,
                "arguments": arguments,
            }
        )
        run_input_batches_here(frame, plan, batch_function, place, **arguments)

    frame = _tax_unit_id_frame()
    expected = module._materialize_modeled_premiums(
        frame, time_period=2024, maximum_microsim_batch_size=3
    )
    result = module._materialize_modeled_premiums(
        frame,
        time_period=2024,
        maximum_microsim_batch_size=3,
        run_batches=recording_runner,
    )

    (call,) = runner_calls
    assert call["frame"] is frame
    assert call["batches"] == 4
    assert call["refusal"] is True
    assert call["batch_function"] is module.modeled_premium_batch
    assert set(call["arguments"]) == {"period", "engine"}
    assert call["arguments"]["period"] == 2024
    assert isinstance(call["arguments"]["engine"], _TaxUnitIdPremiumEngine)
    assert call["arguments"]["engine"].simulations != []
    for variable, values in expected.items():
        np.testing.assert_array_equal(result[variable], values)


def test_the_stage_passes_its_batch_runner_to_the_premiums(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)
    runs: list[object] = []

    def recording_runner(frame, plan, batch_function, place, **arguments):
        runs.append(batch_function)
        run_input_batches_here(frame, plan, batch_function, place, **arguments)

    with_us_other_health_insurance_inputs(
        _frame(), seed=0, time_period=2024, run_batches=recording_runner
    )
    assert runs == [module.modeled_premium_batch]


@pytest.mark.parametrize(
    ("returned_batches", "message"),
    [
        ([[999]], "outside the full frame"),
        ([[201, 202], [202]], "overlap tax units"),
    ],
)
def test_placement_refuses_unknown_or_repeated_tax_units(
    monkeypatch: pytest.MonkeyPatch, returned_batches, message
) -> None:
    """A batch result is placed by its tax-unit IDs: an ID the frame does not
    hold, or a tax unit an earlier batch placed, is refused."""

    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)

    def runner_returning_bad_ids(frame, plan, batch_function, place, **arguments):
        for returned_ids in returned_batches:
            ids = np.asarray(returned_ids, dtype=np.int64)
            place(
                (
                    ids,
                    {
                        variable: np.zeros(len(ids))
                        for variable in (
                            module.US_OTHER_HEALTH_INSURANCE_MODELED_PREMIUM_VARIABLES
                        )
                    },
                )
            )

    with pytest.raises(ValueError, match=message):
        module._materialize_modeled_premiums(
            _tax_unit_id_frame(),
            time_period=2024,
            maximum_microsim_batch_size=3,
            run_batches=runner_returning_bad_ids,
        )


def test_shared_units_supply_the_correct_residuals_to_puf_training(monkeypatch) -> None:
    frame = _frame()
    person = frame.person
    # Put a nonreporter before one reporter and exhaust another unit's reports.
    additional = person.iloc[[1, 3]].copy()
    additional["person_id"] = [11, 12]
    additional["tax_unit_role_input"] = "DEPENDENT"
    additional[_REPORTED] = [0.0, 29.0]
    person.loc[3, _REPORTED] = 71.0
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = pd.concat([additional, person], ignore_index=True)
    expanded = clone_us_frame_for_puf_support(
        Frame(tables, US_SCHEMA, {"household": frame.weights_for("household")})
    )

    expanded = expanded.with_columns("tax_unit", puf_se_health_deduction=0.0)

    class PremiumEngine(_ZeroPremiumEngine):
        def premiums(self, batch):
            values = super().premiums(batch)
            values["chip_premium"][:] = 100.0
            return values

    class RecordingQRF:
        def __init__(self, **kwargs):
            pass

        def fit(self, training, predictors, targets, *, weights):
            residual = training.set_index(_REPORTED)[_OTHER]
            assert residual.loc[1_000.0] == 900.0
            assert residual.loc[[29.0, 71.0]].tolist() == [0.0, 0.0]
            return self

        def predict(self, test):
            return pd.DataFrame({_REPORTED: 80.0, _OTHER: 30.0}, index=test.index)

    monkeypatch.setattr(module, "PolicyEngineUSEngine", PremiumEngine)
    monkeypatch.setattr(module, "QRF", RecordingQRF)
    result = with_us_other_health_insurance_inputs(
        expanded, seed=0, time_period=2024, maximum_microsim_batch_size=5
    )
    copies = result.person["person_support_channel"] == "puf_tax_detail"
    assert result.person.loc[copies, _OTHER].tolist() == [30.0] * 12


def test_joint_qrf_replaces_only_puf_and_does_not_invent_clipping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)
    expanded = clone_us_frame_for_puf_support(_frame()).with_columns(
        "tax_unit", puf_se_health_deduction=0.0
    )
    original = expanded.table("person").copy(deep=True)
    calls: dict[str, object] = {}

    class FakeFitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            calls["test"] = test.copy()
            reported = _REPORTED_VALUES.copy()
            other = reported.copy()
            other[1] = 1_500.0
            return pd.DataFrame(
                {_REPORTED: reported, _OTHER: other},
                index=test.index,
            )

    class FakeQRF:
        def __init__(self, **kwargs: object) -> None:
            calls["init"] = kwargs

        def fit(
            self,
            training: pd.DataFrame,
            predictors: list[str],
            targets: list[str],
            *,
            weights: np.ndarray,
        ) -> FakeFitted:
            calls["training"] = training.copy()
            calls["predictors"] = predictors
            calls["targets"] = targets
            calls["weights"] = weights.copy()
            return FakeFitted()

    monkeypatch.setattr(module, "QRF", FakeQRF)

    result = with_us_other_health_insurance_inputs(
        expanded,
        seed=17,
        time_period=2024,
    )

    assert calls["init"] == {"n_estimators": 100, "seed": 17}
    assert calls["predictors"] == list(_PREDICTORS)
    assert calls["targets"] == list(US_OTHER_HEALTH_INSURANCE_OUTPUT_COLUMNS)
    training = calls["training"]
    assert isinstance(training, pd.DataFrame)
    assert list(training.columns) == [
        *_PREDICTORS,
        *US_OTHER_HEALTH_INSURANCE_OUTPUT_COLUMNS,
    ]
    asec_mask = original["person_support_channel"] == "asec"
    np.testing.assert_allclose(
        calls["weights"],
        expanded.resolve_weights("person").values[asec_mask],
    )

    person = result.table("person")
    puf_mask = person["person_support_channel"] == "puf_tax_detail"
    np.testing.assert_allclose(person.loc[~puf_mask, _OTHER], _REPORTED_VALUES)
    assert person.loc[puf_mask, _OTHER].iloc[1] == 1_500.0
    assert person.loc[puf_mask, _REPORTED].iloc[1] == 1_000.0
    gate = us_other_health_insurance_signal_gate(result)
    assert gate.passed, gate.failures
    assert gate.details["other_exceeds_reported_by_channel"] == {
        "asec": 0,
        "puf_tax_detail": 1,
    }
    pd.testing.assert_frame_equal(expanded.table("person"), original)


def test_signal_gate_rejects_missing_default_and_measured_identity_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)
    valid = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)
    assert us_other_health_insurance_signal_gate(valid).passed

    missing = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)
    missing = missing.replace_tables(
        person=missing.table("person").drop(columns=[_OTHER])
    )
    assert not us_other_health_insurance_signal_gate(missing).passed

    default = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)
    default = default.with_columns("person", **{_OTHER: 0.0})
    assert not us_other_health_insurance_signal_gate(default).passed

    invalid = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)
    person = invalid.table("person")
    person.loc[0, _OTHER] = 1.0
    invalid = invalid.replace_tables(person=person)
    gate = us_other_health_insurance_signal_gate(invalid)
    assert not gate.passed
    assert any("measured ASEC" in failure for failure in gate.failures)


def test_se_attribution_is_deterministic_reported_identity_with_guards() -> None:
    source = _attribution_source(
        reported=[5_000.0, 5_000.0, 5_000.0, 5_000.0, 0.0, 5_000.0, 5_000.0],
        self_employment=[30_000.0, 0.0, 30_000.0, 30_000.0, 30_000.0, 0.0, 30_000.0],
        sstb=[0.0, 0.0, 0.0, 0.0, 0.0, 12_000.0, 0.0],
        age=[40.0, 40.0, 65.0, 40.0, 40.0, 40.0, 40.0],
        ssdi=[0.0, 0.0, 0.0, 9_000.0, 0.0, 0.0, 0.0],
        esi=[False, False, False, False, False, False, True],
    )
    original = source.copy(deep=True)

    result = attribute_us_se_health_premiums(source)

    # Attribution copies the reported premium exactly for self-employed
    # people outside the Medicare proxy and outside measured employer
    # coverage (the 162(l)(2)(B) subsidized-plan exclusion proxy), and never
    # invents premium mass.
    assert result[_PREMIUMS_OUTPUT].tolist() == [
        5_000.0,  # self-employed, under 65, no SSDI, no employer coverage
        0.0,  # no self-employment income
        0.0,  # Medicare age proxy
        0.0,  # SSDI proxy
        0.0,  # self-employed with no reported premium
        5_000.0,  # SSTB self-employment income binds the same chain
        0.0,  # measured employer-sponsored coverage excludes the months
    ]
    assert result[_FLAG_OUTPUT].tolist() == [
        True,
        False,
        True,
        True,
        True,
        True,
        True,
    ]
    assert result[_FLAG_OUTPUT].dtype == bool
    pd.testing.assert_frame_equal(source, original)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda source: source.drop(
                columns=["sstb_self_employment_income_before_lsr"]
            ),
            "sstb_self_employment_income_before_lsr",
        ),
        (
            lambda source: source.drop(columns=["age"]),
            "age",
        ),
        (
            lambda source: source.drop(columns=["social_security_disability"]),
            "social_security_disability",
        ),
        (
            lambda source: source.assign(self_employment_income_before_lsr=[np.nan]),
            "nonnumeric or nonfinite",
        ),
        (
            lambda source: source.assign(age=[np.inf]),
            "nonnumeric or nonfinite",
        ),
        (
            lambda source: source.drop(columns=["has_esi"]),
            "has_esi",
        ),
        (
            lambda source: source.assign(has_esi=["True"]),
            "object dtype",
        ),
    ],
)
def test_se_attribution_fails_closed_on_missing_or_invalid_sources(
    mutate,
    message: str,
) -> None:
    source = _attribution_source(reported=[5_000.0], self_employment=[30_000.0])

    with pytest.raises(SourceRuntimeError, match=message):
        attribute_us_se_health_premiums(mutate(source))


def test_se_attribution_allows_negative_self_employment_losses() -> None:
    # Schedule C losses are real measured signal: the mask is strictly
    # positive net income, so loss rows keep the flag off without failing.
    source = _attribution_source(
        reported=[5_000.0, 5_000.0],
        self_employment=[-4_000.0, 3_000.0],
        sstb=[0.0, -8_000.0],
    )

    result = attribute_us_se_health_premiums(source)

    assert result[_PREMIUMS_OUTPUT].tolist() == [0.0, 0.0]
    assert result[_FLAG_OUTPUT].tolist() == [False, False]


def test_with_inputs_materializes_se_attribution_and_carries_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)

    result = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)

    person = result.table("person")
    expected_premiums = np.where(
        (_SELF_EMPLOYMENT_VALUES > 0.0) & ~person["has_esi"].to_numpy(),
        _REPORTED_VALUES,
        0.0,
    )
    np.testing.assert_allclose(person[_PREMIUMS_OUTPUT], expected_premiums)
    assert person[_FLAG_OUTPUT].tolist() == (_SELF_EMPLOYMENT_VALUES > 0.0).tolist()
    assert person[_FLAG_OUTPUT].dtype == bool
    gate = us_other_health_insurance_signal_gate(result)
    assert gate.passed, gate.failures


def test_signal_gate_rejects_broken_or_absent_se_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)

    missing = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)
    missing = missing.replace_tables(
        person=missing.table("person").drop(columns=[_PREMIUMS_OUTPUT])
    )
    gate = us_other_health_insurance_signal_gate(missing)
    assert not gate.passed

    structural_zero = with_us_other_health_insurance_inputs(
        _frame(), seed=0, time_period=2024
    )
    structural_zero = structural_zero.with_columns("person", **{_PREMIUMS_OUTPUT: 0.0})
    gate = us_other_health_insurance_signal_gate(structural_zero)
    assert not gate.passed
    assert any(_PREMIUMS_OUTPUT in failure for failure in gate.failures)

    invented = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)
    person = invented.table("person")
    person.loc[0, _PREMIUMS_OUTPUT] = 123.0
    invented = invented.replace_tables(person=person)
    gate = us_other_health_insurance_signal_gate(invented)
    assert not gate.passed
    assert any("attribution identity" in failure for failure in gate.failures)

    unflagged = with_us_other_health_insurance_inputs(
        _frame(), seed=0, time_period=2024
    )
    unflagged = unflagged.with_columns("person", **{_FLAG_OUTPUT: False})
    gate = us_other_health_insurance_signal_gate(unflagged)
    assert not gate.passed


def test_signal_gate_rejects_malformed_flag_and_nonfinite_identity_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)

    # A null in the flag column must fail rather than coerce (astype(bool)
    # would silently read NaN as True).
    nan_flag = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)
    person = nan_flag.table("person")
    person[_FLAG_OUTPUT] = person[_FLAG_OUTPUT].astype(object)
    carrier_row = person.index[person[_FLAG_OUTPUT].astype(bool)][0]
    person.loc[carrier_row, _FLAG_OUTPUT] = np.nan
    nan_flag = nan_flag.replace_tables(person=person)
    gate = us_other_health_insurance_signal_gate(nan_flag)
    assert not gate.passed
    assert any("non-boolean" in failure for failure in gate.failures)

    # A nonfinite identity source on a noncarrier must fail rather than be
    # silently read as not-self-employed.
    nan_income = with_us_other_health_insurance_inputs(
        _frame(), seed=0, time_period=2024
    )
    person = nan_income.table("person")
    noncarrier_row = person.index[~person[_FLAG_OUTPUT]][0]
    person.loc[noncarrier_row, "self_employment_income_before_lsr"] = np.nan
    nan_income = nan_income.replace_tables(person=person)
    gate = us_other_health_insurance_signal_gate(nan_income)
    assert not gate.passed
    assert any("nonfinite" in failure for failure in gate.failures)

    # Numeric-string flags coerce cleanly through to_numeric but the engine
    # parses the nonempty string "0" as True, so a string-typed column on a
    # healed artifact must fail outright.
    string_flag = with_us_other_health_insurance_inputs(
        _frame(), seed=0, time_period=2024
    )
    person = string_flag.table("person")
    person[_FLAG_OUTPUT] = np.where(person[_FLAG_OUTPUT], "1", "0")
    string_flag = string_flag.replace_tables(person=person)
    gate = us_other_health_insurance_signal_gate(string_flag)
    assert not gate.passed
    assert any("non-boolean" in failure for failure in gate.failures)


def test_legacy_two_column_surface_is_rebuilt_or_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "PolicyEngineUSEngine", _ZeroPremiumEngine)
    legacy = with_us_other_health_insurance_inputs(_frame(), seed=0, time_period=2024)
    legacy = legacy.replace_tables(
        person=legacy.table("person").drop(
            columns=list(US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS)
        )
    )

    # With the measured reported premium still present, the stage re-runs in
    # full instead of passing the pre-attribution surface through untouched.
    rebuilt = with_us_other_health_insurance_inputs(
        legacy,
        seed=0,
        time_period=2024,
        allow_existing_without_source=True,
    )
    person = rebuilt.table("person")
    for column in US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS:
        assert column in person
    assert us_other_health_insurance_signal_gate(rebuilt).passed

    # Without the measured source, a legacy two-column surface no longer
    # carries the full signal, so the heal path refuses it.
    unsourced = with_us_other_health_insurance_inputs(
        _frame(), seed=0, time_period=2024
    )
    unsourced_person = unsourced.table("person")
    unsourced_person.drop(
        columns=list(US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS), inplace=True
    )
    unsourced_person.rename(columns={_REPORTED: "retired_reported"}, inplace=True)
    unsourced = unsourced.replace_tables(person=unsourced_person)

    with pytest.raises(ValueError, match="cannot heal"):
        with_us_other_health_insurance_inputs(
            unsourced,
            seed=0,
            time_period=2024,
            allow_existing_without_source=True,
        )


def test_esi_employer_premium_is_owned_by_its_own_stage_not_proxied_here() -> None:
    """microcosm#454 closed the source-unavailability gap this test once pinned.

    The retired derivation's NOW_* fields are restored from the pinned Census
    person files and the ``meps_esi_premiums`` stage reads them. This stage
    still never proxies the employer premium, and neither stage may fall back
    on ``has_esi`` or ``NOW_GRP``.
    """

    payload = json.loads(
        files("microcosm.build.us").joinpath("ecps_parity_known_gaps.json").read_text()
    )
    assert "employer_sponsored_insurance_premiums" not in payload["known_gaps"]

    esi_stage = US_SOURCE_MANIFEST.stage_map()["meps_esi_premiums"]
    assert "employer_sponsored_insurance_premiums" in esi_stage.outputs
    assert "employer_sponsored_insurance_premiums" not in (
        us_other_health_insurance_stage_spec().outputs
    )
    microdata = next(
        artifact
        for artifact in esi_stage.artifacts
        if artifact["kind"] == "public_microdata"
    )
    source_columns = set(microdata["source_columns"])
    assert {
        "NOW_OWNGRP",
        "NOW_HIPAID",
        "NOW_GRPFTYP",
        "NOW_GRPFTYP2",
    } <= source_columns
    # The employer premium never reads the reported premium: PHIP_VAL stays
    # this stage's source alone.
    assert "PHIP_VAL" not in source_columns
    forbidden_proxies = {"has_esi", "NOW_GRP", "is_esi_dependent", "tax_unit_size"}
    assert forbidden_proxies.isdisjoint(source_columns)
    assert not any(
        operation.kind == "assign_by_plan_type" for operation in esi_stage.operations
    )


def test_shipped_se_health_premium_neutralization_probe() -> None:
    from microcosm.build.us_runtime.release_input_coverage import (
        us_release_input_coverage_required_columns,
        us_release_reform_coverage_probes,
    )

    probe = next(
        probe
        for probe in us_release_reform_coverage_probes()
        if probe.id == "self_employed_health_premium_neutralization"
    )
    assert probe.neutralized_variable == _PREMIUMS_OUTPUT
    assert probe.binding_inputs == US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS
    assert probe.budget_measure == "income_tax"
    assert probe.period == 2024
    assert probe.effect_direction == "baseline_minus_reform"
    assert probe.expected_sign == "negative"
    assert probe.min_abs_effect >= 100_000_000.0
    assert "PolicyEngine/microcosm#451" in probe.issue

    required = us_release_input_coverage_required_columns()
    for column in US_SE_HEALTH_ATTRIBUTION_OUTPUT_COLUMNS:
        assert column in required
