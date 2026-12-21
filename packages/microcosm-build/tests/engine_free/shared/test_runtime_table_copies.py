"""Neither country's build code adds a function that copies whole frame tables.

The scan (``test_support/microcosm_build/table_copy_scan.py``) finds each
function that deep-copies a frame's table, or that calls the ``Frame``
constructor, which deep-copies every table it is given. These tests compare
what it finds in ``us_runtime/`` and ``uk_runtime/`` with the lists below, for
equality: a new function that copies in a form the scan finds fails them, and so
does an entry whose function no longer copies.

- The two US lists hold functions that stay as they are, each with the reason:
  those that call ``Frame`` and those that copy a table. A function that may do
  one may not start to do the other.
- The UK waiting list holds functions that still copy, under the conversion
  that removes each copy. A conversion deletes its functions from the list.
- The UK kept list holds functions whose ``Frame`` call stays, each with the
  reason. One that also copies a table is on the waiting list for that copy.
"""

from __future__ import annotations

import ast
import textwrap

import pytest

from test_support.microcosm_build.table_copy_scan import (
    CopyingFunctions,
    scan_module,
    scan_package,
)
from test_support.paths import paths_for

_RUNTIME_PARENT = paths_for("microcosm-build").package / "src" / "microcosm" / "build"

_WHAT_TO_WRITE_INSTEAD = """\
To write some columns of a table and share the rest, use
copy_for_pandas_writes(frame.table(entity)), or table_with_weights(frame, entity)
when the code reads the weight column too. Build the result with
frame.with_columns(...) or frame.replace_tables(...), or with Frame.adopt(...)
when every table is new. Copy a table with copy_table(...) only where the code
writes to its memory through NumPy."""

#: US functions that call the ``Frame`` constructor, and why each one stays.
_US_CALLING_FRAME = {
    "acs_local_esi_premiums._narrow_view": (
        "builds a frame of the few columns the premium rule reads"
    ),
    "acs_transfer._model_frame": "builds a small new frame to fit a model on",
    "block_location.clone_frame_for_location": (
        "repeats every row once per location, so every table is new"
    ),
    "graph_kernels._frame_from_context": (
        "builds a frame from the read-only tables a graph kernel is given"
    ),
    "h5_io._load_us_multispine_pool": "loads its tables from an H5 file",
    "l0_refit_export.load_us_frame": "loads its tables from an H5 file",
    "puf_capital_gains_tail._clone_and_transfer": (
        "joins the cloned tax units' rows to each table, so every table is new"
    ),
    "puf_qrf_chain._recipient_checkpoint_frame": (
        "builds a small new frame to save in a checkpoint"
    ),
    "puf_support._tax_unit_model_frame": "builds a small new frame to fit a model on",
    "puf_support.clone_us_frame_for_puf_support": (
        "joins a clone of every row to each table, so every table is new"
    ),
    "spine_assembly.assemble_spines": "joins the source frames' rows into new tables",
    "static_aging_backcast.read_us_base_frame": "loads its tables from an H5 file",
    "warm_start_selection._load_us_frame_from_h5": "loads its tables from an H5 file",
}

#: US functions that deep-copy a whole table, and why each one stays.
_US_COPYING_A_TABLE = {
    "aca_take_up.derive_us_aca_price_response_inputs": (
        "returns its table parameter with the take-up columns rewritten"
    ),
    "acs_pums._with_microunit_income_aliases": (
        "adds income columns to a raw survey table before any frame exists"
    ),
    "acs_pums._with_structural_columns": (
        "adds relationship columns to a raw survey table before any frame exists"
    ),
    "alimony.derive_us_alimony_from_asec": (
        "returns its table parameter with the three other-income columns added"
    ),
    "asec_pool._remap_source_year": (
        "renumbers one survey year's raw table before any frame exists"
    ),
    "asec_pool._with_relationship_recode": (
        "adds one column to a raw survey table before any frame exists"
    ),
    "congressional_district_geography.assign_congressional_districts_to_households": (
        "returns its table parameter with the district column added"
    ),
    "education_assistance_source.fill_asec_labor_force_status_source": (
        "returns its person table parameter with the labour force status filled"
    ),
    "geography_ladder.assign_us_geography_ladder": (
        "returns its table parameter with the geography columns added"
    ),
    "immigration.reconcile_us_immigration_humanitarian_transfer": (
        "returns its person table parameter with the immigration columns redrawn"
    ),
    "l0_refit_export.load_us_frame": (
        "copies the tables of the dataset object that read the H5 file"
    ),
    "pension_source.fill_asec_pension_source": (
        "returns its table parameter with the pension columns filled"
    ),
    "prior_year_income.us_prior_year_income_source_reconciliation_gate": (
        "copies the survey's own rows to recompute them, which are every row only "
        "when the person table has no support-role columns"
    ),
    "puf_donor_aging.UsPufDonorAging.apply": (
        "ages the tax-unit table of the PUF donor, which is in no frame"
    ),
    "puf_qrf_chain.finalize_primary_puf_qrf_chain": (
        "adds the weights to the donor table it loads from a checkpoint"
    ),
    "puma_ladder.assign_us_puma_ladder": (
        "returns its table parameter with the geography columns added"
    ),
    "spine_assembly._prepared_tables": (
        "renumbers the IDs of each source frame's tables before they are joined"
    ),
    "warm_start_selection._load_us_frame_from_h5": (
        "copies the tables of the dataset object that read the H5 file"
    ),
}

#: Parameters and local names that hold a frame's whole table and that the scan
#: can't tell from a raw survey table, so they are named here.
_UK_TABLE_NAMES = {
    "frs_aging._lend_household_keys": "table",
    "rowwise_geography.assign_household_geography": "households",
    "rowwise_geography.clone_entity_frame": "frame",
    "spi_support._clone_support_frame": "frame",
    "spi_support.fill_support_channel_from_source": "frame",
}

#: UK functions that still copy, under the conversion that removes the copies.
_UK_WAITING: dict[str, frozenset[str]] = {
    "frames that share the tables they are given": frozenset(
        {
            "frs_pool.mint_frs_frame_ids",
            "frs_pool.mint_frs_pool_ids",
            "national_frame.uk_national_frame",
            "national_frame.uk_release_identifier_tables",
            "national_sampling.UKSampledSpineRootTransform._sample",
        }
    ),
    "survey and take-up steps": frozenset(
        {
            "carers_allowance_take_up.redraw_carers_allowance_take_up",
            "child_benefit_take_up.redraw_child_benefit_take_up",
            "childcare_copy_take_up.redraw_childcare_copy_take_up",
            "frs_aging._lend_household_keys",
            "frs_annual_income.add_frs_annual_income_spells",
            "frs_council_tax.UKScottishCouncilTaxLevelStageTransform.__call__",
            "frs_council_tax.add_frs_council_tax",
            "frs_disability.add_frs_disability",
            "frs_education.add_frs_education",
            "frs_education_grants.add_frs_education_grant_split",
            "frs_employment.add_frs_employment",
            "frs_household_draws.add_frs_household_draws",
            "frs_legacy_proxies.add_frs_legacy_proxies",
            "frs_person_draws.add_frs_person_draws_with_receipt",
            "frs_relationships.add_frs_relationships",
            "frs_take_up.add_frs_take_up",
            "legacy_closure_take_up.assign_uc_claim_at_legacy_closure",
            "pension_credit_take_up.redraw_pension_credit_take_up",
            "pip_points.store_pip_points",
            "private_school_attendance.store_private_school_attendance",
            "student_loans.assign_student_loan_plans",
            "trading_allowance_receipts.store_trading_allowance_claim_status",
            "tv_licence_holding.assign_tv_licence_holding",
            "uc_capital_coherence.cohere_uc_capital",
            "uc_deduction_attributes.assign_uc_deduction_attributes",
            "uc_housing_costs_claim.assign_uc_housing_costs_claim",
            "uc_limited_capability.assign_uc_limited_capability",
            "uc_new_claimant_draw.assign_uc_new_claimant_draw",
            "uc_reporter_redraw._materialize_screen_inputs",
            "uc_reporter_redraw.redraw_spi_reported_uc",
            "uc_take_up.redraw_uc_take_up",
        }
    ),
    "imputation steps": frozenset(
        {
            "aps_occupation.UKAPSOccupationStageTransform.__call__",
            "aps_occupation.impute_soc2020_sub_major_group",
            "cgt_asset_type.assign_uk_cgt_asset_types",
            "cgt_imputation.impute_uk_capital_gains_with_report",
            "company_cars._frame_with",
            "company_cars.impute_company_cars",
            "etb_services.UKETBServicesStageTransform.__call__",
            "etb_vat.UKETBVATStageTransform.__call__",
            "isa_subscriptions.UKISASubscriptionsStageTransform.__call__",
            "lcfs_consumption.UKLCFSConsumptionStageTransform.__call__",
            "lcfs_consumption.derive_energy_from_lcfs",
            "nts_bus_travel.UKNTSBusTravelStageTransform.__call__",
            "property_components.UKPropertyComponentsStageTransform.__call__",
            "property_purchases.impute_property_purchases",
            "regional_uprating.UKRegionalPropertyUpratingStageTransform.__call__",
            "regional_uprating.uprate_household_property_by_region",
            "salary_sacrifice.impute_salary_sacrifice",
            "spi_benefit_coherence._redraw_spi_uc_take_up",
            "spi_benefit_coherence.apply_spi_benefit_coherence",
            "spi_employment_shell.UKSPIEmploymentShellStageTransform.__call__",
            "spi_employment_shell.impute_spi_employment_shell",
            "spi_housing_shell.UKSPIHousingShellStageTransform.__call__",
            "spi_housing_shell.household_housing_predictors",
            "spi_housing_shell.impute_spi_housing_shell",
            "spi_income._derive_policyengine_employment_input",
            "spi_income._floor_employment_pay_at_minimum_wage",
            "spi_income._initialize_frs_channel_columns",
            "spi_income._resample_band_donor_leaves",
            "spi_income._seed_frs_hmrc_auxiliary_leaves",
            "spi_income.derive_hmrc_income_auxiliaries",
            "spi_income.impute_uk_spi_income_support",
            "spi_spine.UKFRSHMRCSpineLeavesStageTransform.__call__",
            "spi_support._allocate_spi_prior_mass",
            "spi_support._clone_support_frame",
            "spi_support._prepare_household_lineage",
            "spi_support.create_uk_spi_support_tables",
            "spi_support.fill_support_channel_from_source",
            "spi_support.replace_uk_spi_support_tables",
            "was_lisa.UKWASLISAStageTransform.__call__",
            "was_wealth.UKWASWealthStageTransform.__call__",
        }
    ),
    "row-adding and geography steps": frozenset(
        {
            "cgt_residential_split.split_cgt_residential_households",
            "cgt_structure.anchor_cgt_incidence",
            "cgt_structure.clone_cgt_incidence",
            "cgt_support.split_cgt_support_households",
            "geographic_expand._with_source_year_and_key",
            "geographic_identity.key_uk_households_by_clone_path",
            "geography_ladder.derive_uk_ladder_locations",
            "high_value_home_support._with_tables",
            "high_value_home_support.split_high_value_support_households",
            "rowwise_geography._prepare_households",
            "rowwise_geography.assign_household_geography",
            "rowwise_geography.clone_entity_frame",
            "spi_band_donors.stack_spi_income_band_donors",
            "spine_council_tax.localise_uk_spine_council_tax",
            "spine_geography._with_household",
            "spine_geography.assign_uk_spine_areas",
            "spine_geography.assign_uk_spine_brmas",
            "spine_geography.flag_uk_spine_rfdr",
            "spine_geography.place_uk_copies",
            "spine_geography.resolve_uk_spine_local_authorities",
            "spine_private_rent.localise_uk_spine_private_rents",
        }
    ),
    "calibration, its reports and the UK tools": frozenset(
        {
            "council_tax_collection_check.with_council_tax_after_reduction",
            "full_build_cli._materialize_size_checkpoint",
            "full_measure._engine_block_frames",
            "graph_calibration.restore_uk_graph_result",
            "graph_national.decode_national_result",
            "graph_national.national_result_from_manifest",
            "graph_terminal.UKFullGateKernel.run",
            "hmrc_calibration._person_with_interest_outside_isas",
            "hmrc_calibration.materialize_uk_hmrc_calibration_frame",
            "ledger_targets.UKFrameTargetAdapter.__init__",
            "ledger_targets.UKFrameTargetAdapter.to_frame",
            "local_rowwise.finish_uk_full_solve",
            "measure_simulation._engine_scratch_frame",
            "national_calibration.CalibrationFrameAdapter.__init__",
            "national_calibration.CalibrationFrameAdapter.prepared_frame",
            "national_calibration.CalibrationFrameAdapter.restore",
            "rowwise_dataset.apply_uk_source_lineage_modulus",
            "rowwise_dataset.clone_uk_dataset_tables_with_rowwise_geography",
            "rowwise_dataset.expand_uk_geographic_pool",
        }
    ),
}

#: UK functions whose ``Frame`` call stays, and why.
_UK_KEPT = {
    "cgt_calibration.materialize_uk_cgt_calibration_frame": (
        "builds a small new frame of the columns the capital gains targets read"
    ),
    "hmrc_calibration.materialize_uk_hmrc_calibration_frame": (
        "builds a small new frame of the columns the income tax targets read"
    ),
    "spi_income._person_fit_frame": "builds a small new frame to fit a model on",
}


def _difference(found: set[str], listed: set[str]) -> str:
    """What differs between the code and its list, and what to do about it."""

    parts = []
    if added := sorted(found - listed):
        parts.append(
            "These functions copy a frame's whole tables and no list holds them:\n  "
            + "\n  ".join(added)
            + "\n"
            + _WHAT_TO_WRITE_INSTEAD
        )
    if gone := sorted(listed - found):
        parts.append(
            "These list entries no longer copy what their list says. Delete them:\n  "
            + "\n  ".join(gone)
        )
    return "\n\n".join(parts)


def test_us_runtime_calls_the_frame_constructor_only_where_listed() -> None:
    found = scan_package(_RUNTIME_PARENT / "us_runtime").calling_frame
    listed = set(_US_CALLING_FRAME)

    assert found == listed, _difference(found, listed)


def test_us_runtime_copies_a_whole_table_only_where_listed() -> None:
    found = scan_package(_RUNTIME_PARENT / "us_runtime").copying_a_table
    listed = set(_US_COPYING_A_TABLE)

    assert found == listed, _difference(found, listed)


def test_uk_runtime_copies_whole_tables_only_where_listed() -> None:
    found = scan_package(_RUNTIME_PARENT / "uk_runtime", table_names=_UK_TABLE_NAMES)
    copying = (found.calling_frame - set(_UK_KEPT)) | found.copying_a_table
    waiting = set().union(*_UK_WAITING.values())

    assert copying == waiting, _difference(copying, waiting)


def test_each_kept_uk_function_still_calls_the_frame_constructor() -> None:
    found = scan_package(_RUNTIME_PARENT / "uk_runtime").calling_frame

    assert set(_UK_KEPT) <= found, _difference(found, found | set(_UK_KEPT))


def test_each_uk_function_waits_for_one_conversion() -> None:
    entries = [function for functions in _UK_WAITING.values() for function in functions]

    assert sorted(entries) == sorted(set(entries))


# ---------------------------------------------------------------------------
# The scan's own rules.


def _scan(source: str) -> CopyingFunctions:
    return scan_module(ast.parse(textwrap.dedent(source)), "module")


_TABLE_COPIES = {
    "table_call": """
        def step(frame):
            return frame.table("person").copy()
    """,
    "table_call_deep": """
        def step(frame):
            return frame.table("person").copy(deep=True)
    """,
    "link_call": """
        def step(frame):
            return frame.link("business").copy()
    """,
    "person_attribute": """
        def step(frame):
            return frame.person.copy()
    """,
    "every_table_comprehension": """
        def step(frame):
            return {entity: frame.table(entity).copy() for entity in frame.entities}
    """,
    "bound_name": """
        def step(frame, entity):
            table = frame.table(entity)
            return table.copy()
    """,
    "bound_name_in_a_loop": """
        def step(frame):
            for entity in frame.entities:
                table = frame.table(entity)
                yield table.copy()
    """,
    "bound_names_in_a_tuple": """
        def step(frame):
            person, household = frame.person, frame.table("household")
            return household.copy()
    """,
    "annotated_name": """
        def step(frame):
            person: pd.DataFrame = frame.person
            return person.copy()
    """,
    "name_bound_inside_an_expression": """
        def step(frame):
            if len(person := frame.person):
                return person.copy()
    """,
    "entity_parameter": """
        def step(household: pd.DataFrame):
            return household.copy()
    """,
    "optional_entity_parameter": """
        def step(*, tax_unit: pd.DataFrame | None = None):
            return tax_unit.copy(deep=True)
    """,
    "quoted_entity_parameter": """
        def step(benunit: "pd.DataFrame"):
            return benunit.copy()
    """,
    "copy_in_a_lambda": """
        def step(frame):
            return map(lambda entity: frame.table(entity).copy(), frame.entities)
    """,
    "renumbered_rows": """
        def step(frame):
            return frame.table("person").reset_index(drop=True).copy()
    """,
    "name_bound_to_renumbered_rows": """
        def step(frame):
            person = frame.table("person").reset_index(drop=True)
            return person.copy()
    """,
    "name_bound_to_another_name": """
        def step(frame):
            person = frame.person
            table = person
            return table.copy()
    """,
    "shared_table_copied_again": """
        def step(frame):
            person = copy_for_pandas_writes(frame.person)
            return person.copy()
    """,
    "either_table": """
        def step(frame, person, entity):
            return (person if entity == "person" else frame.table(entity)).copy()
    """,
    "engine_table": """
        def step(frame):
            return engine_tables(frame)["person"].copy()
    """,
    "name_bound_to_engine_tables": """
        def step(frame):
            tables = materialize.engine_tables(frame)
            return tables["person"].copy()
    """,
    "tables_parameter": """
        def step(tables: Mapping[str, pd.DataFrame], entity):
            table = tables[entity]
            return table.copy()
    """,
    "dictionary_of_tables": """
        def step(frame, household):
            tables = {"person": frame.person}
            return dict({**tables, "household": household})["person"].copy()
    """,
    "loop_over_the_items_of_a_tables_attribute": """
        def step(adapter):
            return {name: table.copy() for name, table in adapter.tables.items()}
    """,
    "loop_over_the_values_of_a_tables_attribute": """
        def step(adapter):
            for table in adapter.link_tables.values():
                yield table.copy()
    """,
    "every_entity_of_an_unknown_mapping": """
        def step(frame, ready):
            return {entity: ready[entity].copy() for entity in frame.entities}
    """,
    "every_entity_through_a_function": """
        def step(frame):
            return {entity: _ready(frame, entity).copy() for entity in frame.entities}
    """,
    "every_entity_but_one": """
        def step(frame, person, ready):
            return {
                entity: person if entity == "person" else ready[entity].copy()
                for entity in frame.entities
            }
    """,
    "every_entity_inside_another_call": """
        def step(frame, ready):
            return {
                entity: _filled(ready[entity].copy(), entity)
                for entity in frame.entities
            }
    """,
    "every_entity_renumbered": """
        def step(frame, ready):
            return {
                entity: ready[entity].reset_index(drop=True).copy()
                for entity in frame.entities
            }
    """,
    "every_entity_without_its_working_columns": """
        def step(frame, ready):
            return {
                entity: ready[entity].drop(columns="order").copy()
                for entity in frame.entities
            }
    """,
    "every_entity_from_either_source": """
        def step(frame, person, ready):
            return {
                entity: (person if entity == "person" else ready[entity]).copy()
                for entity in frame.entities
            }
    """,
    "entry_by_get": """
        def step(frame):
            return engine_tables(frame).get("person").copy()
    """,
    "household_attribute": """
        def step(result):
            return result.household.copy()
    """,
    "tables_parameter_of_any_value_type": """
        def step(tables: Mapping[str, object]):
            return {entity: table.copy() for entity, table in tables.items()}
    """,
    "dictionary_filled_in_a_loop": """
        def step(frame):
            tables = {}
            for entity in frame.entities:
                tables[entity] = frame.table(entity)
            return tables["person"].copy()
    """,
    "loop_over_a_tuple_of_tables": """
        def step(frame):
            return [table.copy() for table in (frame.person, frame.table("household"))]
    """,
    "loop_over_sorted_items": """
        def step(adapter):
            return [table.copy() for name, table in sorted(adapter.tables.items())]
    """,
    "name_declared_nonlocal": """
        def step(frame):
            table = frame.person
            def copied():
                nonlocal table
                table = table.copy()
            return copied
    """,
}


@pytest.mark.parametrize("form", sorted(_TABLE_COPIES))
def test_the_scan_finds_each_form_of_table_copy(form: str) -> None:
    found = _scan(_TABLE_COPIES[form])

    assert found.calling_frame == set()
    assert found.copying_a_table in ({"module.step"}, {"module.step.copied"})


@pytest.mark.parametrize("constructor", ["Frame", "frame_module.Frame"])
def test_the_scan_finds_a_call_of_the_frame_constructor(constructor: str) -> None:
    source = f"""
        def step(tables, schema, weights):
            return {constructor}(tables, schema, weights)
    """

    assert _scan(source) == CopyingFunctions(calling_frame={"module.step"})


_SHARING_SOURCES = {
    "row_selection": """
        def step(frame, mask):
            person = frame.person
            return person.loc[mask].copy()
    """,
    "column_selection": """
        def step(frame):
            return frame.table("person")[["age", "sex"]].copy()
    """,
    "one_column": """
        def step(frame):
            return frame.person["age"].copy()
    """,
    "shallow_copy": """
        def step(frame):
            return frame.table("person").copy(deep=False)
    """,
    "shallow_copy_by_position": """
        def step(frame):
            return frame.table("person").copy(False)
    """,
    "shared_copying_functions": """
        def step(frame):
            person = copy_for_pandas_writes(frame.person)
            household = copy_table(frame.table("household"))
            return engine_tables(frame), person, household
    """,
    "adopted_frame": """
        def step(tables, schema, weights):
            return Frame.adopt(tables, schema, weights)
    """,
    "donor_table_parameter": """
        def step(donor: pd.DataFrame):
            return donor.copy()
    """,
    "entity_parameter_of_another_type": """
        def step(person: np.ndarray):
            return person.copy()
    """,
    "parameter_hiding_an_outer_name": """
        def step(frame):
            table = frame.person
            def inner(table):
                return table.copy()
            return inner
    """,
    "inner_name_hiding_an_outer_name": """
        def step(frame):
            table = frame.person
            def inner(rows):
                table = rows.head()
                return table.copy()
            return inner
    """,
    "method_reading_a_global_named_like_a_class_attribute": """
        class Step:
            table = SCHEMA.person
            def run(self):
                return table.copy()
    """,
    "one_column_of_every_table": """
        def step(frame):
            return {
                entity: frame.table(entity)["weight"].copy()
                for entity in frame.entities
            }
    """,
    "loop_over_another_mapping": """
        def step(arrays):
            return {name: array.copy() for name, array in arrays.items()}
    """,
}


@pytest.mark.parametrize("form", sorted(_SHARING_SOURCES))
def test_the_scan_leaves_out_code_that_copies_no_whole_table(form: str) -> None:
    assert _scan(_SHARING_SOURCES[form]) == CopyingFunctions()


@pytest.mark.parametrize("table_name", ["frame", "prepared"])
def test_the_scan_reads_a_name_its_caller_says_holds_a_table(table_name: str) -> None:
    source = f"""
        def step(frame: pd.DataFrame):
            prepared = _prepared(frame)
            return {table_name}.copy()
    """
    tree = ast.parse(textwrap.dedent(source))

    assert scan_module(tree, "module") == CopyingFunctions()
    assert scan_module(
        tree, "module", table_names={"module.step": table_name}
    ) == CopyingFunctions(copying_a_table={"module.step"})


@pytest.mark.parametrize("function", ["steps.step", "steps.gone"])
def test_the_scan_refuses_a_table_name_no_function_binds(tmp_path, function) -> None:
    (tmp_path / "steps.py").write_text("def step(frame):\n    return table(frame)\n")

    with pytest.raises(ValueError, match=f"{function}: table"):
        scan_package(tmp_path, table_names={function: "table"})


def test_the_scan_names_methods_nested_functions_and_module_code() -> None:
    source = """
        FRAME = Frame(TABLES, SCHEMA, WEIGHTS)

        class Kernel:
            def run(self, context):
                return Frame(context.tables, SCHEMA, WEIGHTS)

        def outer(frame):
            table = frame.person
            def inner():
                return table.copy()
            return inner
    """

    found = _scan(source)

    assert found == CopyingFunctions(
        calling_frame={"module.<module>", "module.Kernel.run"},
        copying_a_table={"module.outer.inner"},
    )
    assert found.all == {"module.<module>", "module.Kernel.run", "module.outer.inner"}


def test_the_scan_reads_modules_in_folders_below_the_package(tmp_path) -> None:
    module_file = tmp_path / "inner" / "steps.py"
    module_file.parent.mkdir()
    module_file.write_text(
        textwrap.dedent(_TABLE_COPIES["table_call"]), encoding="utf-8"
    )

    assert scan_package(tmp_path).all == {"inner.steps.step"}


def test_the_scan_refuses_a_package_directory_that_is_not_there(tmp_path) -> None:
    with pytest.raises(ValueError, match="No package directory"):
        scan_package(tmp_path / "missing")
