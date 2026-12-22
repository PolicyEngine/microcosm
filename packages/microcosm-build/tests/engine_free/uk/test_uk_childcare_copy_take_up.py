"""The copies' childcare take-up re-draw and the nested universal flag."""

from __future__ import annotations

import gc
import tracemalloc
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.source_manifest import SourceOperationSpec
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime.childcare_copy_take_up import (
    CHILDCARE_COPY_TAKE_UP_STAGE_NAME,
    UKChildcareCopyTakeUpStageTransform,
    copy_benunits,
    redraw_childcare_copy_take_up,
)
from microcosm.build.uk_runtime.frs_take_up import (
    UK_CHILDCARE_HOURS_OUTPUT,
    UK_CHILDCARE_TAKE_UP_OUTPUTS,
    UK_UNDER_TWO_USAGE_OUTPUT,
    assert_universal_childcare_nesting_declaration,
    derive_childcare_take_up,
    derive_under_two_childcare_usage,
    uk_take_up_signal_gate,
    universal_childcare_marginal_rate,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract
from test_support.microcosm_frame.table_layouts import column_arrays

_NATIVES = 6_000
_OFFSET = 100_000
# One branch per copy stage: (household lineage overrides, copy multiple).
_COPY_BRANCHES = (
    ({"household_support_channel": "spi", "household_support_clone_index": 1}, 1),
    ({"household_is_cgt_support_copy": True, "cgt_support_copy_index": 1}, 2),
    (
        {
            "household_is_high_value_support_copy": True,
            "high_value_support_copy_index": 1,
        },
        3,
    ),
    ({"household_is_capital_gains_clone": True}, 4),
    (
        {
            "household_is_cgt_residential_clone": True,
            "cgt_residential_clone_index": 1,
        },
        5,
    ),
)


def _stage():
    return load_country_spec("uk").sources.stage_map()[
        CHILDCARE_COPY_TAKE_UP_STAGE_NAME
    ]


def _frame(contract, *, natives: int = _NATIVES, with_infants: bool = False):
    """Native households plus one copy of each per copy stage.

    Every copy carries its host's childcare draws, as the copy stages leave
    them: ``frs_take_up`` drew them keyed on the host's benefit unit.
    """

    native_ids = np.arange(1, natives + 1, dtype=np.int64)
    lineage = {
        "household_support_channel": "frs",
        "household_support_clone_index": 0,
        "household_is_cgt_support_copy": False,
        "cgt_support_copy_index": 0,
        "household_is_high_value_support_copy": False,
        "high_value_support_copy_index": 0,
        "household_is_capital_gains_clone": False,
        "household_is_cgt_residential_clone": False,
        "cgt_residential_clone_index": 0,
    }
    households = [
        pd.DataFrame(
            {"household_id": native_ids, "source_household_id": native_ids, **lineage}
        )
    ]
    for overrides, multiple in _COPY_BRANCHES:
        households.append(
            pd.DataFrame(
                {
                    "household_id": native_ids + multiple * _OFFSET,
                    "source_household_id": native_ids,
                    **{**lineage, **overrides},
                }
            )
        )
    household = pd.concat(households, ignore_index=True)
    household["household_weight"] = 1.0
    household["region"] = "LONDON"
    ids = household["household_id"].to_numpy(dtype=np.int64)
    sources = household["source_household_id"].to_numpy(dtype=np.int64)
    # Every other host's child is under 2, and its copies inherit its age; with
    # infants, every fourth host's child is under 1, whose usage rate is below
    # one, so the under-2 usage varies as it does in a build.
    ages = np.where(sources % 2 == 0, 1, 3)
    if with_infants:
        ages = np.where(sources % 4 == 0, 0, ages)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_benunit_id": ids,
            "person_household_id": ids,
            "age": ages,
            "months_since_last_birthday": np.zeros(len(ids)),
        }
    )
    benunit = pd.DataFrame(
        {
            "benunit_id": ids,
            "benunit_source_id": sources,
            "benunit_support_clone_index": household[
                "household_support_clone_index"
            ].to_numpy(dtype=np.int64),
        }
    )
    inherited = derive_childcare_take_up(sources, contract=contract)
    for output in UK_CHILDCARE_TAKE_UP_OUTPUTS:
        benunit[output] = inherited[output]
    benunit["would_claim_uc_childcare"] = True
    benunit["is_married"] = False
    # frs_take_up drew each host child's usage keyed on the host's person and
    # unit; the copies inherit it.
    person[UK_UNDER_TWO_USAGE_OUTPUT] = derive_under_two_childcare_usage(
        pd.DataFrame(
            {"person_id": sources, "age": ages, "months_since_last_birthday": 0.0}
        ),
        claiming=inherited["would_claim_extended_childcare"],
        contract=contract,
    )
    return uk_national_frame(
        person=person, benunit=benunit, household=household, time_period="2024"
    )


def test_natives_keep_their_draws_and_copies_are_redrawn_deterministically() -> None:
    contract = load_uk_take_up_contract()
    frame = _frame(contract)
    before = frame.table("benunit")

    first = UKChildcareCopyTakeUpStageTransform(contract=contract, stage=_stage())(
        frame
    )
    second = UKChildcareCopyTakeUpStageTransform(contract=contract, stage=_stage())(
        frame
    )
    after = first.table("benunit")
    native = (before["benunit_id"] <= _NATIVES).to_numpy()

    pd.testing.assert_frame_equal(after, second.table("benunit"))
    for output in UK_CHILDCARE_TAKE_UP_OUTPUTS:
        np.testing.assert_array_equal(
            after.loc[native, output].to_numpy(), before.loc[native, output].to_numpy()
        )
        assert after[output].dtype == before[output].dtype
    # Copies draw on their own benefit units through frs_take_up's helper, so
    # they no longer repeat their host's draws.
    copies = ~native
    redrawn = derive_childcare_take_up(
        after.loc[copies, "benunit_id"].to_numpy(), contract=contract
    )
    for output in UK_CHILDCARE_TAKE_UP_OUTPUTS:
        np.testing.assert_array_equal(
            after.loc[copies, output].to_numpy(), redrawn[output]
        )
    inherited = before.loc[copies, "would_claim_extended_childcare"].to_numpy()
    # Independent draws at rate r disagree with probability 2r(1 - r).
    rate = contract.rate("extended_childcare")
    assert (redrawn["would_claim_extended_childcare"] != inherited).mean() == (
        pytest.approx(2 * rate * (1 - rate), abs=0.03)
    )
    extended = after.loc[copies, "would_claim_extended_childcare"].to_numpy()
    expected = stable_identity_uniforms(
        after.loc[copies, "benunit_id"].to_numpy(),
        seed=0,
        salt="would_claim_extended_childcare",
    ) < contract.rate("extended_childcare")
    np.testing.assert_array_equal(extended, expected)
    # The anchored and UC childcare flags are not touched.
    np.testing.assert_array_equal(
        after["would_claim_uc_childcare"], before["would_claim_uc_childcare"]
    )


def test_copy_draws_hold_the_nesting_and_the_contract_rates() -> None:
    contract = load_uk_take_up_contract()
    after = redraw_childcare_copy_take_up(_frame(contract), contract=contract).table(
        "benunit"
    )
    copies = (after["benunit_id"] > _NATIVES).to_numpy()
    extended = after.loc[copies, "would_claim_extended_childcare"].to_numpy(bool)
    universal = after.loc[copies, "would_claim_universal_childcare"].to_numpy(bool)

    assert not (extended & ~universal).any()
    assert extended.mean() == pytest.approx(
        contract.rate("extended_childcare"), abs=0.02
    )
    assert universal.mean() == pytest.approx(
        universal_childcare_marginal_rate(contract), abs=0.02
    )
    # Among copies not claiming the extended hours, the conditional rate.
    assert universal[~extended].mean() == pytest.approx(
        contract.rate("universal_childcare"), abs=0.03
    )
    for output, key in (
        ("would_claim_tfc", "tax_free_childcare"),
        ("would_claim_targeted_childcare", "targeted_childcare"),
    ):
        realised = after.loc[copies, output].to_numpy(bool).mean()
        assert realised == pytest.approx(contract.rate(key), abs=0.02)
    distribution = contract.continuous_entry(UK_CHILDCARE_HOURS_OUTPUT)
    hours = after.loc[copies, UK_CHILDCARE_HOURS_OUTPUT].to_numpy(float)
    assert hours.min() >= float(distribution["lower"])
    assert hours.max() <= float(distribution["upper"])


def test_copies_are_read_from_every_clone_path() -> None:
    contract = load_uk_take_up_contract()
    frame = _frame(contract, natives=3)
    person, benunit, household = (
        frame.table("person"),
        frame.table("benunit").copy(),
        frame.table("household"),
    )
    copies = copy_benunits(person, benunit, household)

    assert copies.tolist() == [False] * 3 + [True] * 3 * len(_COPY_BRANCHES)
    # A unit's own support clone index marks it a copy as well.
    benunit.loc[0, "benunit_support_clone_index"] = 2
    assert copy_benunits(person, benunit, household)[0]


def test_stage_refuses_a_manifest_without_the_nesting_or_the_rewrites() -> None:
    stage = _stage()
    assert_universal_childcare_nesting_declaration(stage)
    contract = load_uk_take_up_contract()
    stripped = tuple(
        SourceOperationSpec(
            op.kind,
            {k: v for k, v in op.parameters.items() if k != "nested_under"},
        )
        for op in stage.operations
    )
    with pytest.raises(ValueError, match="nested_under"):
        UKChildcareCopyTakeUpStageTransform(
            contract=contract, stage=replace(stage, operations=stripped)
        )(_frame(contract, natives=3))
    with pytest.raises(ValueError, match="must declare the rewrites"):
        UKChildcareCopyTakeUpStageTransform(
            contract=contract,
            stage=replace(stage, rewrites=stage.rewrites[:-1]),
        )(_frame(contract, natives=3))


def test_frs_take_up_nests_universal_and_keeps_the_extended_draw() -> None:
    contract = load_uk_take_up_contract()
    ids = np.arange(1, 20_001, dtype=np.int64)
    drawn = derive_childcare_take_up(ids, contract=contract)
    extended = drawn["would_claim_extended_childcare"]
    universal = drawn["would_claim_universal_childcare"]

    # The extended flag is the draw it always was: same stream, same rate.
    np.testing.assert_array_equal(
        extended,
        stable_identity_uniforms(ids, seed=0, salt="would_claim_extended_childcare")
        < contract.rate("extended_childcare"),
    )
    assert not (extended & ~universal).any()
    np.testing.assert_array_equal(
        universal[~extended],
        stable_identity_uniforms(ids, seed=0, salt="would_claim_universal_childcare")[
            ~extended
        ]
        < contract.rate("universal_childcare"),
    )


def test_signal_gate_targets_the_nested_marginal_and_refuses_violations() -> None:
    contract = load_uk_take_up_contract()
    frame = redraw_childcare_copy_take_up(_frame(contract), contract=contract)
    benunit = frame.table("benunit")
    result = uk_take_up_signal_gate(frame, contract=contract)
    universal = result.details["benunit.would_claim_universal_childcare"]

    assert universal["target"] == pytest.approx(
        universal_childcare_marginal_rate(contract)
    )
    assert universal["extended_without_universal_units"] == 0
    assert not any("universal_childcare" in failure for failure in result.failures)

    broken = benunit.copy()
    broken["would_claim_universal_childcare"] = False
    broken_frame = uk_national_frame(
        person=frame.table("person"),
        benunit=broken,
        household=frame.table("household"),
        time_period="2024",
        household_weights=frame.weights_for("household").values,
    )
    failures = uk_take_up_signal_gate(broken_frame, contract=contract).failures
    assert any("without the universal hours" in failure for failure in failures)


def test_copies_children_redraw_their_under_two_usage_on_their_own_draws() -> None:
    contract = load_uk_take_up_contract()
    frame = _frame(contract)
    before = frame.table("person")
    after_frame = UKChildcareCopyTakeUpStageTransform(
        contract=contract, stage=_stage()
    )(frame)
    after = after_frame.table("person")
    benunit = after_frame.table("benunit")
    native = (after["person_id"] <= _NATIVES).to_numpy()

    # Natives keep their frs_take_up draws.
    np.testing.assert_array_equal(
        after.loc[native, UK_UNDER_TWO_USAGE_OUTPUT].to_numpy(),
        before.loc[native, UK_UNDER_TWO_USAGE_OUTPUT].to_numpy(),
    )
    # A copy's child draws against its own unit's re-drawn flag, keyed on its
    # own person_id.
    copies = ~native
    claiming = benunit.set_index("benunit_id").loc[
        after.loc[copies, "person_benunit_id"], "would_claim_extended_childcare"
    ]
    expected = derive_under_two_childcare_usage(
        after.loc[copies].reset_index(drop=True),
        claiming=claiming.to_numpy(dtype=bool),
        contract=contract,
    )
    np.testing.assert_array_equal(
        after.loc[copies, UK_UNDER_TWO_USAGE_OUTPUT].to_numpy(), expected
    )
    under_two = (after["age"] < 2).to_numpy()
    drawn = (
        copies
        & under_two
        & np.isin(
            after["person_benunit_id"],
            benunit.loc[benunit["would_claim_extended_childcare"], "benunit_id"],
        )
    )
    usage = after.loc[drawn, UK_UNDER_TWO_USAGE_OUTPUT].to_numpy() > 0
    # Every under-2 child here is aged 1.
    assert usage.mean() == pytest.approx(
        contract.rate("extended_childcare_age_1_usage"), abs=0.03
    )
    assert (after.loc[~under_two, UK_UNDER_TWO_USAGE_OUTPUT] == 30.0).all()


def test_stage_records_the_redrawn_flags_for_its_signal_gate() -> None:
    """The copy stage measures the five flags it re-draws over the whole frame,
    after the re-draw, for the stage-time take-up signal gate (microcosm#1095)."""
    from microcosm.build import load_country_spec
    from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate

    contract = load_uk_take_up_contract()
    stage = UKChildcareCopyTakeUpStageTransform(contract=contract, stage=_stage())
    with pytest.raises(RuntimeError, match="completed stage run"):
        stage.checkpoint_metadata()
    stage(_frame(contract))
    evidence = stage.checkpoint_metadata()["evidence"]
    assert evidence["stage"] == "childcare_copy_take_up"
    gate = next(
        entry
        for entry in load_country_spec("uk").gates.gates
        if entry.id == "uk_stage_childcare_copy_take_up_signal"
    )
    assert [row["output"] for row in evidence["take_up_signal"]["flags"]] == list(
        gate.parameters["outputs"]
    )
    result = uk_stage_health_gate(
        evidence=evidence,
        stage="childcare_copy_take_up",
        check="take_up_signal",
        parameters=dict(gate.parameters),
    )
    assert not any("omits" in f or "undeclared" in f for f in result.failures)


def test_the_copy_stage_gate_passes_end_to_end_through_the_spine_battery() -> None:
    """The copy stage's receipt, read through the binding of its check,
    ``uk_stage_take_up_signal``, with the committed gate parameters, passes on
    a frame whose flags vary (the re-review of microcosm#1422)."""
    from microcosm.build import load_country_spec
    from microcosm.build.check_registry import check_bindings
    from microcosm.build.gate_battery import EvidenceContext

    contract = load_uk_take_up_contract()
    stage = UKChildcareCopyTakeUpStageTransform(contract=contract, stage=_stage())
    stage(_frame(contract, with_infants=True))
    gate = next(
        entry
        for entry in load_country_spec("uk").gates.gates
        if entry.id == "uk_stage_childcare_copy_take_up_signal"
    )
    assert gate.phase == "spine.transferred"
    assert gate.gate == "uk_stage_take_up_signal"
    evidence = {"childcare_copy_take_up": stage.checkpoint_metadata()["evidence"]}
    result = check_bindings("uk")[gate.gate].evaluate(
        EvidenceContext(artifacts={"stage_evidence": evidence}), dict(gate.parameters)
    )
    assert result.passed, result.failures
    assert result.details["flags_withheld_unchecked"] == []


# The numeric, true-or-false and text columns each table holds when this stage
# runs: the outputs of every node before it in ``uk_spine_graph()``.
_BUILD_COLUMNS = {
    "person": {"number": 141, "flag": 43, "text": 25},
    "benunit": {"number": 12, "flag": 14, "text": 2},
    "household": {"number": 106, "flag": 14, "text": 24},
}
# Twenty households with the one-copy build's people and benefit units for each
# household (2.15 and 1.16: ``entity_row_counts`` in
# ``uk/spine_candidate_acceptance.json``), as the people of each benefit unit.
_HOUSEHOLD_SHAPES = ((1,),) * 8 + ((2,),) * 6 + ((3,),) * 2 + ((2, 2),) * 3 + ((5,),)


def _kind(dtype) -> str:
    if pd.api.types.is_bool_dtype(dtype):
        return "flag"
    return "number" if pd.api.types.is_numeric_dtype(dtype) else "text"


def _build_sized_frame(contract, *, people: int):
    """Tables with the one-copy build's columns and its share of copies.

    That build adds about three SPI copies to every five FRS households, then
    the capital gains clone copies every household, so 11 benefit units in 16
    are copies. Each child is its benefit unit's third person.
    """

    people_of_shapes = sum(sum(shape) for shape in _HOUSEHOLD_SHAPES)
    households = people // people_of_shapes * len(_HOUSEHOLD_SHAPES) // 16 * 16
    household_ids = np.arange(1, households + 1, dtype=np.int64)
    shapes = [
        _HOUSEHOLD_SHAPES[row % len(_HOUSEHOLD_SHAPES)] for row in range(households)
    ]
    unit_household = np.repeat(household_ids, [len(shape) for shape in shapes])
    unit_sizes = np.array([size for shape in shapes for size in shape])
    unit_ids = np.arange(1, len(unit_sizes) + 1, dtype=np.int64)
    person_unit = np.repeat(unit_ids, unit_sizes)
    position = np.arange(len(person_unit)) - np.repeat(
        np.cumsum(unit_sizes) - unit_sizes, unit_sizes
    )
    is_spi = household_ids % 8 >= 5
    is_gains_clone = household_ids > households // 2
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "source_household_id": household_ids,
            "household_support_channel": np.where(is_spi, "spi", "frs"),
            "household_support_clone_index": is_spi.astype(np.int64),
            "household_is_cgt_support_copy": False,
            "cgt_support_copy_index": 0,
            "household_is_capital_gains_clone": is_gains_clone,
            "household_is_cgt_residential_clone": False,
            "cgt_residential_clone_index": 0,
            "region": "LONDON",
        }
    )
    benunit = pd.DataFrame(
        {
            "benunit_id": unit_ids,
            "benunit_support_clone_index": is_spi[unit_household - 1].astype(np.int64),
        }
    )
    drawn = derive_childcare_take_up(unit_ids, contract=contract)
    for output in UK_CHILDCARE_TAKE_UP_OUTPUTS:
        benunit[output] = drawn[output]
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(person_unit) + 1, dtype=np.int64),
            "person_benunit_id": person_unit,
            "person_household_id": unit_household[person_unit - 1],
            "age": np.where(position == 2, 1, 40),
            "months_since_last_birthday": 0.0,
            UK_UNDER_TWO_USAGE_OUTPUT: 0.0,
        }
    )
    values = np.random.default_rng(34)
    tables = {"person": person, "benunit": benunit, "household": household}
    for entity, counts in _BUILD_COLUMNS.items():
        rows = len(tables[entity])
        more = {
            "number": lambda rows=rows: values.random(rows),
            "flag": lambda rows=rows: values.random(rows) < 0.5,
            "text": lambda rows=rows: pd.array(["value"] * rows, dtype="str"),
        }
        held = Counter(map(_kind, tables[entity].dtypes))
        others = {
            f"{entity}_{kind}_{number}": more[kind]()
            for kind, count in counts.items()
            for number in range(count - held[kind])
        }
        tables[entity] = pd.concat(
            [tables[entity], pd.DataFrame(others, copy=False)], axis="columns"
        )
    return uk_national_frame(
        **tables, household_weights=np.ones(households), time_period="2024"
    )


def test_stage_needs_a_fifth_of_its_input_above_it_at_its_peak() -> None:
    """The stage's own memory, with the build's columns and share of copies.

    It holds the columns it writes, the rows of copied people and what its
    checks of ids and memberships allocate, not a copy of any table.
    """

    contract = load_uk_take_up_contract()
    redraw_childcare_copy_take_up(
        _build_sized_frame(contract, people=2_000), contract=contract
    )  # loads what the first call loads, outside the measurement
    frame = _build_sized_frame(contract, people=200_000)
    tables = [frame.table(entity) for entity in _BUILD_COLUMNS]
    copies = copy_benunits(*tables)
    assert [Counter(map(_kind, table.dtypes)) for table in tables] == list(
        _BUILD_COLUMNS.values()
    )
    assert len(tables[0]) == pytest.approx(200_000, rel=0.01)
    assert copies.mean() == pytest.approx(11 / 16, abs=0.01)
    input_bytes = sum(
        array.nbytes
        for table in tables
        for _, column in table.items()
        for array in column_arrays(column)
    )

    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        result = redraw_childcare_copy_take_up(frame, contract=contract)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert result.table("person")[UK_UNDER_TWO_USAGE_OUTPUT].gt(0).any()
    assert (peak - before) / input_bytes <= 0.2
