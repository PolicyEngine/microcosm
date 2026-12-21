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

- each unchanged column of the result is the input's memory, the mass log
  and metadata are carried, and the input frame is unchanged;
- a table a stage hands to ``run_source_stage`` is a shallow copy of the
  frame's table, not a deep copy;
- the ASEC handlers that add a column to their input table copy no data;
- the H5 export adds the household weight to a table split into many blocks
  without pandas' "highly fragmented" warning.

``test_runtime_table_copies.py`` checks the source of both countries' build
code for functions that copy whole tables.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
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
from microcosm.frame import Frame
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
from test_support.microcosm_build.frame_contents import (
    unchanged_columns_in_other_memory,
    with_receipts,
)
from test_support.microcosm_build.us_acs_spm_role import acs_frame

# ---------------------------------------------------------------------------
# Stage results share the input's unchanged columns.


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
    frame = with_receipts(case.build_frame())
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
        entity: unchanged_columns_in_other_memory(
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
    frame = with_receipts(case.build_frame())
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
        name: unchanged_columns_in_other_memory(table, frame.table(name))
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
    assert unchanged_columns_in_other_memory(result, person) == []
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
            "A_LFSR": np.array([1, 0, 1], dtype=np.int64),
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
    assert unchanged_columns_in_other_memory(result, person) == []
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
