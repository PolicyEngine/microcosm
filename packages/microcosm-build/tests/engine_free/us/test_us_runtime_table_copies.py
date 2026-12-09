"""US runtime stage functions build their frames without copying every table.

Each stage function used to copy every table of its input frame and pass the
copies to the default ``Frame`` constructor, which copied them again. A stage
now builds its result with ``Frame.with_columns`` or ``Frame.replace_tables``,
so under pandas copy-on-write the result holds the input's memory for every
column the stage does not write, and a table the stage writes to is a new
DataFrame object over the same data (``copy_for_pandas_writes``) rather than a
deep copy. Copy-on-write keeps a write made through pandas on either frame
from reaching the other.

The tests check, on each stage's own test fixture:

- the source holds no comprehension that copies every table of a frame, and
  no function passes every table of a frame to the ``Frame`` constructor,
  which copies them;
- each unchanged column of the result is the input's memory, the mass log
  and metadata are carried, and the input frame is unchanged;
- a table a stage hands to ``run_source_stage`` is a shallow copy of the
  frame's table, not a deep copy;
- the ASEC handlers that add a column to their input table copy no data;
- the H5 export adds the household weight to a table split into many blocks
  without pandas' "highly fragmented" warning.
"""

from __future__ import annotations

import ast
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import ModuleType
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import (
    adult_care,
    child_support,
    childcare,
    disability_benefits,
    education_assistance_source,
    energy_subsidy,
    h5_io,
    housing_inputs,
    medicare_take_up,
    other_health_insurance,
    prior_year_income,
    public_assistance_type_source,
    qbi_inputs,
    retired_stored_inputs,
    retirement_distributions,
    stacked_spine,
    weeks_unemployed,
    workers_compensation,
)
from microcosm.build.us_runtime.support_provenance import support_clone_index_column
from microcosm.frame import Frame, MassChangeRecord
from test_support.microcosm_build import us_adult_care as adult_care_fixtures
from test_support.microcosm_build import us_child_support as child_support_fixtures
from test_support.microcosm_build import us_childcare as childcare_fixtures
from test_support.microcosm_build import (
    us_disability_benefits as disability_benefits_fixtures,
)
from test_support.microcosm_build import us_energy_subsidy as energy_subsidy_fixtures
from test_support.microcosm_build import us_housing_inputs as housing_inputs_fixtures
from test_support.microcosm_build import (
    us_medicare_take_up as medicare_take_up_fixtures,
)
from test_support.microcosm_build import (
    us_other_health_insurance as other_health_insurance_fixtures,
)
from test_support.microcosm_build import (
    us_prior_year_income as prior_year_income_fixtures,
)
from test_support.microcosm_build import us_qbi_inputs as qbi_inputs_fixtures
from test_support.microcosm_build import (
    us_retirement_distributions as retirement_distributions_fixtures,
)
from test_support.microcosm_build import (
    us_weeks_unemployed as weeks_unemployed_fixtures,
)
from test_support.microcosm_build import (
    us_workers_compensation as workers_compensation_fixtures,
)
from test_support.microcosm_build.fragmented_tables import (
    fragmentation_warning_messages,
    with_fragmented_table,
)
from test_support.microcosm_build.us_acs_spm_role import acs_frame
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
_US_RUNTIME = _TEST_PATHS.package / "src" / "microcosm" / "build" / "us_runtime"

#: Functions that still copy every table of a frame, with the reason each one
#: stays. The graph kernel copies a frame it has just loaded from its source
#: files and builds its result with the validating constructor; it is a graph
#: kernel rather than a stage function and outside this change. The two
#: ``acs_local_*`` steps, added by microcosm#1754, are ACS local steps like
#: those below, which tracker task 2.2 · 5 moves to ``Frame.replace_tables``.
_ALLOWED_TABLE_COPIES = {
    "graph_kernels.USPostTransferCreateKernel.run",
    "acs_local_se_health_premiums.with_acs_local_se_health_premiums",
    "acs_local_status_inputs.map_acs_local_status_inputs",
}
#: Functions that may still pass every table of a frame to the ``Frame``
#: constructor: the ``acs_local_*`` steps of the local-area release tool and
#: of the ACS staging builder whose H5 it reads, which tracker task 2.2 · 5
#: moves to ``Frame.replace_tables``. The last seven were added by
#: microcosm#1754.
_ALLOWED_TABLE_REBUILDS = {
    "acs_local_hours._with_person",
    "acs_local_immigration.with_acs_local_immigration_inputs",
    "acs_local_income._with_person_table",
    "acs_local_receipt_anchors.with_acs_local_snap_receipt_anchor",
    "acs_local_ssi_disability.with_acs_local_ssi_disability_criteria",
    "acs_local_ssi_medicaid_take_up._with_person",
    "acs_local_take_up.with_acs_local_take_up_inputs",
    "acs_local_work_disability.map_acs_local_work_disability_inputs",
    "acs_local_aca_take_up._with_tax_unit",
    "acs_local_coverage_anchors.with_acs_local_coverage_anchors",
    "acs_local_group_quarters_housing.with_acs_local_group_quarters_housing",
    "acs_local_se_health_premiums.with_acs_local_se_health_premiums",
    "acs_local_status_inputs.map_acs_local_status_inputs",
    "acs_local_voluntary_filing.with_acs_local_voluntary_filing",
    "acs_local_weeks_deferrals._with_person",
}


def _enclosing_names(tree: ast.Module) -> Iterator[tuple[ast.AST, str]]:
    """Each node of ``tree`` with the dotted name of the function holding it."""

    def visit(node: ast.AST, scope: tuple[str, ...]) -> Iterator[tuple[ast.AST, str]]:
        for child in ast.iter_child_nodes(node):
            child_scope = scope
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                child_scope = (*scope, child.name)
            yield child, ".".join(child_scope) or "<module>"
            yield from visit(child, child_scope)

    yield from visit(tree, ())


def _copies_every_table(node: ast.AST) -> bool:
    """Whether ``node`` is ``{name: <frame>.table(name).copy(...) for name in
    <frame>.entities}`` or the same over ``<frame>.links``, in any variant
    whose value calls ``.copy``."""

    if not isinstance(node, ast.DictComp) or len(node.generators) != 1:
        return False
    iterated = node.generators[0].iter
    if not (
        isinstance(iterated, ast.Attribute) and iterated.attr in {"entities", "links"}
    ):
        return False
    return any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "copy"
        for child in ast.walk(node.value)
    )


def _functions_copying_every_table() -> set[str]:
    found = set()
    for module_file in sorted(_US_RUNTIME.glob("*.py")):
        tree = ast.parse(module_file.read_text(encoding="utf-8"))
        for node, function_name in _enclosing_names(tree):
            if _copies_every_table(node):
                found.add(f"{module_file.stem}.{function_name}")
    return found


def _is_every_table_comprehension(node: ast.AST) -> bool:
    """Whether ``node`` is ``{name: <frame>.table(name) ... for name in
    <frame>.entities}``, with or without a copy."""

    if not isinstance(node, ast.DictComp) or len(node.generators) != 1:
        return False
    iterated = node.generators[0].iter
    if not (isinstance(iterated, ast.Attribute) and iterated.attr == "entities"):
        return False
    return any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "table"
        for child in ast.walk(node.value)
    )


def _holds_every_table(argument: ast.AST, every_table_names: set[str]) -> bool:
    """Whether a constructor argument is every table of a frame: the
    comprehension itself, a name bound to one in the same function, or a
    dict display that unpacks either."""

    if _is_every_table_comprehension(argument):
        return True
    if isinstance(argument, ast.Name):
        return argument.id in every_table_names
    if isinstance(argument, ast.Dict):
        return any(
            key is None and _holds_every_table(value, every_table_names)
            for key, value in zip(argument.keys, argument.values, strict=True)
        )
    return False


def _frame_rebuilds(tree: ast.Module, module_name: str) -> set[str]:
    """Functions in ``tree`` that pass every table of a frame to ``Frame(...)``."""

    names_by_function: dict[str, set[str]] = {}
    constructor_calls: list[tuple[str, ast.Call]] = []
    for node, function_name in _enclosing_names(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _is_every_table_comprehension(node.value)
        ):
            names_by_function.setdefault(function_name, set()).add(node.targets[0].id)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "Frame"
            and node.args
        ):
            constructor_calls.append((function_name, node))
    return {
        f"{module_name}.{function_name}"
        for function_name, call in constructor_calls
        if _holds_every_table(call.args[0], names_by_function.get(function_name, set()))
    }


def _functions_rebuilding_every_table() -> set[str]:
    found = set()
    for module_file in sorted(_US_RUNTIME.glob("*.py")):
        tree = ast.parse(module_file.read_text(encoding="utf-8"))
        found |= _frame_rebuilds(tree, module_file.stem)
    return found


def test_us_runtime_holds_no_comprehension_copying_every_table() -> None:
    assert _US_RUNTIME.is_dir(), _US_RUNTIME

    assert _functions_copying_every_table() == _ALLOWED_TABLE_COPIES


def test_the_scan_finds_each_form_of_table_copy() -> None:
    sources = {
        "entities": "{entity: frame.table(entity).copy() for entity in frame.entities}",
        "deep": "{e: f.table(e).copy(deep=True) for e in f.entities}",
        "one_kept": (
            "{entity: person if entity == 'person' else frame.table(entity).copy()"
            " for entity in frame.entities}"
        ),
        "links": "{link: frame.link(link).copy() for link in frame.links}",
    }
    for label, source in sources.items():
        expression = ast.parse(source, mode="eval").body
        assert _copies_every_table(expression), label
    shallow = ast.parse(
        "{entity: frame.table(entity) for entity in frame.entities}", mode="eval"
    ).body
    assert not _copies_every_table(shallow)


def test_us_runtime_rebuilds_no_frame_from_every_table() -> None:
    assert _functions_rebuilding_every_table() <= _ALLOWED_TABLE_REBUILDS


def test_the_scan_finds_each_form_of_frame_rebuild() -> None:
    every_table = "{entity: frame.table(entity) for entity in frame.entities}"
    sources = {
        "inline": f"def step(frame):\n    return Frame({every_table}, frame.schema)\n",
        "bound": (
            f"def step(frame, person):\n    tables = {every_table}\n"
            "    tables['person'] = person\n    return Frame(tables, frame.schema)\n"
        ),
        "unpacked": (
            f"def step(frame, person):\n"
            f"    return Frame({{**{every_table}, 'person': person}}, frame.schema)\n"
        ),
    }
    for label, source in sources.items():
        assert _frame_rebuilds(ast.parse(source), "module") == {"module.step"}, label
    new_tables = (
        "def step(frame, person):\n    return Frame({'person': person}, frame.schema)\n"
    )
    assert _frame_rebuilds(ast.parse(new_tables), "module") == set()
    replaced = (
        f"def step(frame, person):\n    tables = {every_table}\n"
        "    return frame.replace_tables(**tables)\n"
    )
    assert _frame_rebuilds(ast.parse(replaced), "module") == set()


# ---------------------------------------------------------------------------
# Stage results share the input's unchanged columns.


def _with_receipts(frame: Frame) -> Frame:
    """``frame`` with one more mass-log entry and one more metadata key."""

    household_total = float(frame.weights_for("household").total)
    return Frame(
        {entity: frame.table(entity) for entity in frame.entities},
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=(
            *frame.mass_log,
            MassChangeRecord(
                entity="household",
                old_total=household_total,
                new_total=household_total,
                declared_factor=1.0,
                reason="fixture step before the stage",
            ),
        ),
        metadata={**frame.metadata, "fixture_receipt": {"step": "before the stage"}},
    )


def _numpy_columns(table: pd.DataFrame) -> list[str]:
    """Columns whose data ``to_numpy()`` returns without copying."""

    return [
        column for column in table.columns if isinstance(table[column].dtype, np.dtype)
    ]


def _unchanged_columns_in_other_memory(
    result: pd.DataFrame, source: pd.DataFrame
) -> list[str]:
    """``source``'s NumPy columns that ``result`` holds unchanged in other memory."""

    return [
        column
        for column in _numpy_columns(source)
        if column in result
        and result[column].equals(source[column])
        and not np.shares_memory(result[column].to_numpy(), source[column].to_numpy())
    ]


@dataclass(frozen=True)
class _StageCase:
    """A stage function and the test fixture it runs on.

    ``replaced_by_run_source_stage`` names the tables the stage replaces with
    the table ``run_source_stage`` returns, a copy that shares no memory with
    the input; only the other tables are checked for shared columns.
    ``written_person_columns`` names the person columns the stage writes on
    every row, as its module declares them: on the fixture some come out
    equal to the input, but they hold the stage's new values, so they are not
    expected to share memory.
    """

    build_frame: Callable[[], Frame]
    run: Callable[[Frame], Frame]
    replaced_by_run_source_stage: tuple[str, ...] = ()
    written_person_columns: tuple[str, ...] = ()


def _frame_with_retired_inputs() -> Frame:
    """Two ACS-shaped people storing both retired inputs."""

    frame = acs_frame([[(20, 40.0)], [(20, 35.0)]])
    person = frame.table("person").copy()
    person[retired_stored_inputs.RETIRED_WIC_INPUT] = [True, False]
    person[retired_stored_inputs.RETIRED_PART_B_INPUT] = [12.0, 0.0]
    return frame.replace_tables(person=person)


def _with_live_stored_inputs(frame: Frame) -> Frame:
    return retired_stored_inputs.with_live_stored_inputs(
        frame,
        engine_variables={retired_stored_inputs.LIVE_WIC_INPUT, "age", "person_id"},
        may_lack_decision=np.zeros(len(frame.table("person")), dtype=bool),
    ).frame


def _frame_with_clone_two_rows() -> Frame:
    """Three ACS-shaped people, the third a clone-2 row of the capital-gains
    tail pass, each with a Schedule D capital-gain distribution."""

    frame = acs_frame([[(20, 40.0)], [(20, 35.0)], [(20, 50.0)]])
    person = frame.table("person").copy()
    person[support_clone_index_column("person")] = [0, 1, 2]
    person["schedule_d_capital_gain_distributions"] = [100.0, 200.0, 300.0]
    return frame.replace_tables(person=person)


def _with_other_health_insurance_inputs(frame: Frame) -> Frame:
    """The stage with the fixture module's zero-premium engine in place of
    policyengine-us, which the engine-free test jobs do not install."""

    with mock.patch.object(
        other_health_insurance,
        "PolicyEngineUSEngine",
        other_health_insurance_fixtures._ZeroPremiumEngine,
    ):
        return other_health_insurance.with_us_other_health_insurance_inputs(
            frame, seed=0, time_period=2024
        )


def _prepare_stacked_tail_derivation(frame: Frame) -> Frame:
    """The stage with its stacked-spine manifest check replaced by a stub: the
    fixture frame carries no stacked-spine manifest."""

    with mock.patch.object(
        stacked_spine, "validate_stacked_spine_frame", return_value={}
    ):
        prepared, _receipt = stacked_spine.prepare_stacked_tail_derivation(frame)
    return prepared


_STAGE_CASES = {
    "adult_care": _StageCase(
        adult_care_fixtures._frame,
        lambda frame: adult_care.with_us_adult_care_inputs(
            frame, seed=7, time_period=2024
        ),
    ),
    "child_support": _StageCase(
        child_support_fixtures._frame,
        lambda frame: child_support.with_us_child_support_inputs(
            frame, seed=0, time_period=2024
        ),
    ),
    "childcare": _StageCase(
        childcare_fixtures._frame,
        lambda frame: childcare.with_us_childcare_inputs(
            frame, seed=0, time_period=2024
        ),
    ),
    "disability_benefits": _StageCase(
        disability_benefits_fixtures._frame,
        lambda frame: disability_benefits.with_us_disability_benefits(
            frame, seed=0, time_period=2024
        ),
    ),
    "energy_subsidy": _StageCase(
        energy_subsidy_fixtures._frame,
        lambda frame: energy_subsidy.with_us_energy_subsidy_input(
            frame, seed=0, time_period=2024
        ),
    ),
    "housing_inputs": _StageCase(
        housing_inputs_fixtures._frame,
        housing_inputs.derive_us_housing_inputs,
    ),
    "live_stored_inputs": _StageCase(
        _frame_with_retired_inputs, _with_live_stored_inputs
    ),
    "medicare_take_up": _StageCase(
        medicare_take_up_fixtures._frame,
        lambda frame: medicare_take_up.with_us_medicare_take_up_input(
            frame, seed=0, time_period=2024
        ),
    ),
    "other_health_insurance": _StageCase(
        other_health_insurance_fixtures._frame,
        _with_other_health_insurance_inputs,
        written_person_columns=(
            other_health_insurance.US_OTHER_HEALTH_INSURANCE_STAGE_OUTPUT_COLUMNS
        ),
    ),
    "prior_year_income": _StageCase(
        prior_year_income_fixtures._source_frame,
        lambda frame: prior_year_income.with_us_prior_year_income_inputs(
            frame, seed=0, time_period=2024
        ),
        replaced_by_run_source_stage=("person",),
    ),
    "qbi_inputs": _StageCase(
        lambda: qbi_inputs_fixtures._frame(qbi_inputs_fixtures._qbi_person(200)),
        qbi_inputs.with_us_qbi_input_reconciliation,
        written_person_columns=qbi_inputs.US_QBI_RECONCILED_PERSON_COLUMNS,
    ),
    "retirement_distributions": _StageCase(
        retirement_distributions_fixtures._frame,
        lambda frame: retirement_distributions.with_us_retirement_distribution_inputs(
            frame, seed=0, time_period=2024
        ),
    ),
    "stacked_tail_derivation": _StageCase(
        _frame_with_clone_two_rows, _prepare_stacked_tail_derivation
    ),
    "weeks_unemployed": _StageCase(
        lambda: weeks_unemployed_fixtures._frame(channels=False),
        lambda frame: weeks_unemployed.with_us_weeks_unemployed(
            frame, seed=7, time_period=2024
        ),
        replaced_by_run_source_stage=("person",),
    ),
    "workers_compensation": _StageCase(
        workers_compensation_fixtures._frame,
        lambda frame: workers_compensation.with_us_workers_compensation(
            frame, seed=0, time_period=2024
        ),
    ),
}


@pytest.mark.parametrize("stage", sorted(_STAGE_CASES))
def test_stage_result_shares_unchanged_columns_and_carries_receipts(
    stage: str,
) -> None:
    case = _STAGE_CASES[stage]
    frame = _with_receipts(case.build_frame())
    input_tables = {
        entity: frame.table(entity).copy(deep=True) for entity in frame.entities
    }

    result = case.run(frame)

    checked = [
        entity
        for entity in frame.entities
        if entity not in case.replaced_by_run_source_stage
    ]
    unchanged_in_other_memory = {
        entity: _unchanged_columns_in_other_memory(
            result.table(entity), frame.table(entity)
        )
        for entity in checked
    }
    if "person" in unchanged_in_other_memory:
        unchanged_in_other_memory["person"] = [
            column
            for column in unchanged_in_other_memory["person"]
            if column not in case.written_person_columns
        ]
    assert unchanged_in_other_memory == {entity: [] for entity in checked}
    assert result.mass_log == frame.mass_log
    assert result.metadata == frame.metadata
    for entity, table in input_tables.items():
        pd.testing.assert_frame_equal(frame.table(entity), table)


# ---------------------------------------------------------------------------
# Tables handed to run_source_stage.

_SOURCE_STAGE_MODULES: dict[str, ModuleType] = {
    "adult_care": adult_care,
    "child_support": child_support,
    "disability_benefits": disability_benefits,
    "energy_subsidy": energy_subsidy,
    "medicare_take_up": medicare_take_up,
    "other_health_insurance": other_health_insurance,
    "prior_year_income": prior_year_income,
    "retirement_distributions": retirement_distributions,
    "weeks_unemployed": weeks_unemployed,
    "workers_compensation": workers_compensation,
}


@pytest.mark.parametrize("stage", sorted(_SOURCE_STAGE_MODULES))
def test_tables_handed_to_run_source_stage_share_the_frames_memory(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _SOURCE_STAGE_MODULES[stage]
    case = _STAGE_CASES[stage]
    frame = _with_receipts(case.build_frame())
    handed: dict[str, pd.DataFrame] = {}
    original_runner = module.run_source_stage

    def record_tables(*arguments, tables, **options):
        handed.update(tables)
        return original_runner(*arguments, tables=tables, **options)

    monkeypatch.setattr(module, "run_source_stage", record_tables)

    case.run(frame)

    entity_tables = {
        name: table for name, table in handed.items() if name in frame.entities
    }
    assert entity_tables, f"{stage} hands no entity table to run_source_stage"
    assert {
        name: _unchanged_columns_in_other_memory(table, frame.table(name))
        for name, table in entity_tables.items()
    } == {name: [] for name in entity_tables}


# ---------------------------------------------------------------------------
# ASEC handlers that add a column to the person table they are given.


def _person_with_modeled_premiums() -> pd.DataFrame:
    """The other-health-insurance fixture's persons with the modeled premiums
    the handler subtracts, which the stage supplies before it runs."""

    person = other_health_insurance_fixtures._frame().table("person")
    return person.assign(
        chip_premium=0.0, marketplace_net_premium=0.0, medicaid_premium=0.0
    )


_PERSON_HANDLERS: dict[
    str, tuple[Callable[[], pd.DataFrame], Callable[[pd.DataFrame], pd.DataFrame]]
] = {
    "child_support": (
        lambda: child_support_fixtures._frame().table("person"),
        child_support.derive_us_child_support_from_asec,
    ),
    "disability_benefits": (
        lambda: disability_benefits_fixtures._frame().table("person"),
        disability_benefits.derive_us_disability_benefits_from_asec,
    ),
    "other_health_insurance": (
        _person_with_modeled_premiums,
        other_health_insurance.derive_us_other_health_insurance_from_asec,
    ),
    "workers_compensation": (
        lambda: workers_compensation_fixtures._frame().table("person"),
        workers_compensation.derive_us_workers_compensation_from_asec,
    ),
}


@pytest.mark.parametrize("handler", sorted(_PERSON_HANDLERS))
def test_asec_handler_result_shares_the_persons_unchanged_columns(
    handler: str,
) -> None:
    build_person, derive = _PERSON_HANDLERS[handler]
    person = build_person()
    input_person = person.copy(deep=True)

    result = derive(person)

    assert set(result.columns) > set(person.columns)
    assert _unchanged_columns_in_other_memory(result, person) == []
    pd.testing.assert_frame_equal(person, input_person)


# ---------------------------------------------------------------------------
# ASEC fill functions that add or fill one column of the person table.


def _asec_person() -> pd.DataFrame:
    """Three pooled ASEC persons, two from income year 2022 and one from 2023."""

    return pd.DataFrame(
        {
            "source_year": np.array([2022, 2022, 2023], dtype=np.int64),
            "PERIDNUM": [f"{value:022d}" for value in (1, 2, 3)],
            "PH_SEQ": np.array([101, 102, 103], dtype=np.int64),
            "P_SEQ": np.ones(3, dtype=np.int64),
            "A_LINENO": np.ones(3, dtype=np.int64),
            "age": np.array([40.0, 8.0, 30.0]),
            "LKWEEKS": np.array([np.nan, np.nan, 11.0]),
        }
    )


def _asec_sidecar() -> pd.DataFrame:
    """The Census person records the fill functions join on ``PERIDNUM``."""

    return pd.DataFrame(
        {
            "source_year": np.array([2022, 2022, 2023], dtype=np.int64),
            "PH_SEQ": np.array([101, 102, 103], dtype=np.int64),
            "P_SEQ": np.ones(3, dtype=np.int64),
            "A_LINENO": np.ones(3, dtype=np.int64),
            "PERIDNUM": [f"{value:022d}" for value in (1, 2, 3)],
            "ED_VAL": np.array([0.0, 2_500.0, 0.0]),
            "PAW_VAL": np.array([0, 0, 1_200], dtype=np.int64),
            "PAW_TYP": np.array([0, 0, 1], dtype=np.int64),
            "LKWEEKS": np.array([7, 9, 4], dtype=np.int64),
        }
    )


_ASEC_FILLS: dict[
    str, tuple[Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame], str]
] = {
    "education_assistance": (
        education_assistance_source.fill_asec_education_assistance_source,
        "ED_VAL",
    ),
    "public_assistance_type": (
        public_assistance_type_source.fill_asec_public_assistance_type_source,
        "PAW_TYP",
    ),
    "weeks_unemployed": (
        weeks_unemployed.fill_asec_2022_weeks_unemployed_source,
        "LKWEEKS",
    ),
}


@pytest.mark.parametrize("fill", sorted(_ASEC_FILLS))
def test_asec_fill_shares_the_persons_unchanged_columns(fill: str) -> None:
    fill_person, filled_column = _ASEC_FILLS[fill]
    person = _asec_person()
    input_person = person.copy(deep=True)

    result = fill_person(person, _asec_sidecar())

    assert filled_column in result
    assert _unchanged_columns_in_other_memory(result, person) == []
    pd.testing.assert_frame_equal(person, input_person)
    assert person.attrs == {}


# ---------------------------------------------------------------------------
# Column inserts into tables split into many blocks.


def test_h5_export_adds_the_household_weight_without_a_fragmentation_warning():
    """A household table that reaches the H5 export keeps the blocks of every
    stage's added columns; adding the household weight must not print
    pandas' "highly fragmented" warning."""

    fragmented = with_fragmented_table(
        acs_frame([[(20, 40.0)], [(20, 35.0)]]), "household"
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        exported = h5_io._export_table(fragmented, "household")

    assert fragmentation_warning_messages(recorded) == []
    np.testing.assert_array_equal(
        exported["household_weight"].to_numpy(),
        fragmented.weights_for("household").values,
    )
