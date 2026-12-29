"""Microcosm's US readers leave policyengine-us's own tax-benefit system unchanged.

policyengine-us builds one current-law tax-benefit system when it is imported
(``Microsimulation.default_tax_benefit_system_instance``). Every batch
simulation given no system runs on it, and every reader of policyengine-us
variables and parameters in Microcosm's US code reads it
(``policyengine_us_current_law_system``). policyengine-core has no read-only
mode for a system, so a reader that changed it in place, with a
``neutralize_variable`` for example, would change every later simulation in
the process, and nothing would fail.

The test records a fingerprint of the shared system (each variable object's
identity, formulas and the attributes readers read, and every parameter's
values on every date and its metadata), runs a small fixture through each
reader, and requires the same fingerprint after
each one, with no current-law ``CountryTaxBenefitSystem`` built on the way.
Static aging (``build_annual_static_aging``) is a whole candidate build; it
hands the system only to ``uprating_series`` and ``series_provenance``, which
the test calls on the fixture's columns and years as it does.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from microcosm.build.us_runtime import (
    org_wages,
    ssi_disability_criteria,
    static_aging_backcast,
)
from microcosm.build.us_runtime.validation_input_coverage import (
    assert_validation_leaf_registry_current,
)
from microcosm.frame.adapters.policyengine_us import (
    PolicyEngineUSEngine,
    PolicyEngineUSVariableMetadataIndex,
    series_provenance,
    uprating_series,
)
from test_support.microcosm_build.us_acs_local_release_tool import (
    staging_households_of,
    take_up_engine_runs,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
    _real_engine_frame,
    _soi,
    _spec,
    _variable,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
#: The dates each parameter is read on: the builds' year, a projected year
#: and static aging's last year.
# The variable attributes the readers read, and those a simulation reads
# when it computes or stores a variable.
_FINGERPRINT_VARIABLE_ATTRIBUTES = (
    "entity",
    "value_type",
    "default_value",
    "definition_period",
    "defined_for",
    "adds",
    "subtracts",
    "uprating",
    "set_input",
    "is_neutralized",
    "end",
    "label",
    "unit",
    "metadata",
)
_STATIC_AGING_YEARS = tuple(range(2024, 2036))


def _tool(name: str):
    """A module of ``tools/``, loaded under its own name."""

    path = _TEST_PATHS.repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_shared_system_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _county_agi_fixtures():
    """The county AGI engine test's six households and check-tool loader."""

    path = Path(__file__).with_name("test_us_acs_county_agi_support_engine.py")
    spec = importlib.util.spec_from_file_location("county_agi_engine_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _fingerprint(system) -> dict[str, dict]:
    """Each variable object and its formulas, by identity, with the
    attributes in :data:`_FINGERPRINT_VARIABLE_ATTRIBUTES`; and each
    parameter's values, with the date each starts on, and its metadata."""

    from policyengine_core.parameters import Parameter

    variables = {
        name: (
            id(variable),
            tuple((start, id(formula)) for start, formula in variable.formulas.items()),
            tuple(
                repr(getattr(variable, attribute, None))
                for attribute in _FINGERPRINT_VARIABLE_ATTRIBUTES
            ),
        )
        for name, variable in system.variables.items()
    }
    parameters = {
        parameter.name: (
            tuple(
                (value_at_instant.instant_str, repr(value_at_instant.value))
                for value_at_instant in parameter.values_list
            ),
            repr(parameter.metadata),
        )
        for parameter in system.parameters.get_descendants()
        if isinstance(parameter, Parameter)
    }
    return {"variables": variables, "parameters": parameters}


def _changes(before: dict[str, dict], after: dict[str, dict]) -> dict[str, list]:
    """The variables and parameters whose fingerprint differs, at most ten of
    each."""

    return {
        part: sorted(
            name
            for name in before[part].keys() | after[part].keys()
            if before[part].get(name) != after[part].get(name)
        )[:10]
        for part in before
    }


def _with_pending_aca_cell(frame):
    """``frame`` as a pre-pass view whose first tax unit has not had its ACA
    take-up assigned yet, so the pre-pass reads that cell's engine default."""

    view = frame.select(np.ones(frame.n("person"), dtype=bool))
    tax_unit = view.table("tax_unit").copy()
    pending = tax_unit["takes_up_aca_if_eligible"].astype(object)
    pending.iloc[0] = None
    tax_unit["takes_up_aca_if_eligible"] = pending
    return view.replace_tables(tax_unit=tax_unit)


def test_us_readers_build_no_current_law_system_and_change_none(
    tmp_path, monkeypatch
) -> None:
    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    shared_system = Microsimulation.default_tax_benefit_system_instance
    # The reader that is running, which each current-law build is recorded
    # against.
    reader = "the test's setup"
    current_law_systems_built: list[str] = []
    build_system = CountryTaxBenefitSystem.__init__

    def counting_build(self, *args, **kwargs):
        reform = kwargs["reform"] if "reform" in kwargs else (args or (None,))[0]
        if reform is None:
            current_law_systems_built.append(reader)
        build_system(self, *args, **kwargs)

    monkeypatch.setattr(CountryTaxBenefitSystem, "__init__", counting_build)

    builder = _load_builder_module()
    reform = builder.US_JCT_TAX_EXPENDITURE_REFORMS[0]
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", (reform,))
    targets = (
        _soi("agi_amount", "adjusted_gross_income"),
        _soi("returns", "count"),
        _variable("snap_amount", base_variable="snap"),
        _spec(reform.measure, "jct"),
    )
    frame = _real_engine_frame()

    county_agi = _county_agi_fixtures()
    check = county_agi._check()
    release = check._release_tool()
    agi_frame = county_agi._frame(with_nulls=True)
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {
                        "entity": "person",
                        "column": "taxable_interest_income",
                        "missing_rows": 1,
                        "rows": 10,
                    }
                ]
            }
        )
    )
    fills_check = _tool("check_us_acs_local_reviewed_fills")
    scoring = _tool("score_us_fiscal_targets")

    def compile_in_a_pool_worker() -> None:
        batches = tuple(builder.household_position_batches(frame.n("household"), 2))
        household_ids = frame.table("household")["household_id"].to_numpy()
        directory = tmp_path / "batches"
        directory.mkdir()
        files = builder.HouseholdBatchFiles(
            directory,
            builder._target_compilation_batch_frames(frame, batches, household_ids),
            label=builder._TARGET_COMPILATION_BATCH_FILE_LABEL,
            writer=builder._TARGET_COMPILATION_BATCH_FILE_WRITER,
        )
        worker = builder._TargetCompilationWorker(files.files, targets)
        units = builder.target_compilation_units(
            len(batches),
            ((reform.measure, reform.neutralized_variable),),
            refuse_population_aggregates=True,
        )
        for unit in units:
            result = worker.run(unit)
            assert result.failure is None, (unit.describe(), result.failure)

    def read_adapter_metadata() -> None:
        engine = PolicyEngineUSEngine()
        assert "age" in engine.variables()
        assert engine.formula_owned_outputs(["income_tax", "age"]) == {"income_tax"}
        engine.take_up_contract()
        engine.default_values(["age", "employment_income"])
        engine.variable_metadata("employment_income")

    def read_uprating_series() -> None:
        columns = [
            column for entity in frame.entities for column in frame.table(entity)
        ]
        totals, _indices, _mapping = uprating_series(columns, _STATIC_AGING_YEARS)
        series_provenance(totals, _STATIC_AGING_YEARS)

    def run_the_local_area_agi_pass() -> None:
        directory = tmp_path / "agi"
        directory.mkdir()
        with staging_households_of(release, agi_frame, directory) as (
            staging,
            staging_h5,
        ):
            release._household_agi(
                agi_frame, staging, summary, staging_h5=staging_h5, hh_chunk=2
            )

    readers = {
        "serial target compilation with a JCT reform": lambda: (
            builder._materialize_target_frame_and_rows(
                frame, targets, maximum_microsim_batch_size=2
            )
        ),
        "a pool worker's target compilation units": compile_in_a_pool_worker,
        "the PolicyEngine-US adapter's metadata": read_adapter_metadata,
        "static aging's uprating series and their provenance": read_uprating_series,
        "the static-aging backcast's parameters": lambda: (
            static_aging_backcast._engine_parameters(
                ["employment_income"], (2023, 2024)
            )
        ),
        "the overtime rules' parameters": lambda: org_wages._flsa_policy(2024),
        "the SSI screen's parameters": lambda: (
            ssi_disability_criteria._ssi_policy_screen_values(2024)
        ),
        "the validation input check": assert_validation_leaf_registry_current,
        "the county AGI check's engine inputs": lambda: check.agi_engine_inputs(
            PolicyEngineUSVariableMetadataIndex(follow_helpers=True), 2024
        ),
        "the county AGI check's AGI pass": lambda: check.household_agi(
            agi_frame, summary, release=release, hh_chunk=2, batch=1
        ),
        "the local-area AGI pass": run_the_local_area_agi_pass,
        "the reviewed-null rules": lambda: release._reviewed_null_context(summary),
        "the take-up runs' system": lambda: take_up_engine_runs(
            release,
            county_agi._frame(with_nulls=False),
            tmp_path,
            summary_path=summary,
            hh_chunk=2,
        ).tax_benefit_system(),
        "the pre-pass contract": lambda: release._prepass_view_contract(
            _with_pending_aca_cell(agi_frame), summary_path=summary
        ),
        "the reviewed-fill check's system": fills_check._tax_benefit_system,
        "the scoring tool's entity map": scoring._policyengine_variable_entity_map,
    }

    fingerprint = _fingerprint(shared_system)
    for reader, read in readers.items():
        read()
        after = _fingerprint(shared_system)
        assert after == fingerprint, (reader, _changes(fingerprint, after))
    assert Microsimulation.default_tax_benefit_system_instance is shared_system
    assert current_law_systems_built == []
