"""Tests split from packages/microcosm-build/tests/test_uk_graph.py."""

# ruff: noqa: F403, F405
import functools
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import NamedTuple

from microcosm.graph import graph_schema
from microcosm.graph.schema import validate_graph_schema
from test_support.microcosm_build.derived_binding_rule import (
    FIRST_PARTY_SCOPE,
    GRAPH_RECORD_REASONS,
    BindingRule,
    KernelWalk,
    KeyedWalk,
    RuleTables,
    Walk,
    class_named,
    findings,
    hashed_by,
    hashed_modules,
    kernel_classes_defined,
    merged,
    module_definitions,
)
from test_support.microcosm_build.first_party_imports import hashed_module_names
from test_support.microcosm_build.uk_graph import *


def test_uk_expand_contract_carries_cells_links_weights_and_design_lineage() -> None:
    expanded = patch(_expand_population(), _expand_node(), _expand_result())

    person = expanded.frame.table("person")
    assert person["person_id"].tolist() == [1, 2, 3]
    assert person["person_household_id"].tolist() == [10, 20, 30]
    assert person["hidden_payload"].tolist() == [1.25, 9.5, 1.25]
    assert expanded.frame.table("household")["is_clone"].tolist() == [
        False,
        False,
        True,
    ]
    assert expanded.frame.weights_for("household").kind is WeightKind.IMPORTANCE
    np.testing.assert_array_equal(
        expanded.frame.weights_for("household").values,
        np.array([0.5, 2.0, 0.5]),
    )
    np.testing.assert_array_equal(
        expanded.design_weights["household"], np.array([1.0, 2.0, 1.0])
    )
    assert expanded.frame.mass_log[-1].reason == "test clone mass is conserved"
    assert expanded.mass_ledger[-1].operation == "expand"


def test_uk_expand_contract_rejects_unknown_source_ids() -> None:
    with pytest.raises(PopulationError, match="unknown 'person' source ids"):
        patch(_expand_population(), _expand_node(), _expand_result(bad_source=True))


def test_uk_spine_graph_contains_every_manifest_stage() -> None:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    expected = tuple(stage.stage for stage in spec.sources.stages)
    graph = uk_spine_graph(spec)
    ids = {node.id for node in graph.nodes}

    # 35 with the #832 uc_reporter_redraw, #685 uc_deduction_attributes,
    # #791 frs_relationships, #725 hmrc_cgt_asset_type_spine, #970
    # cgt_incidence_anchor, #930 nts_bus_travel and the income-anchor lane's
    # (PolicyEngine/chronicle#280) spi_income_band_donors stages, the #1012
    # spi_housing_shell, the #1003 was_lisa, the microcosm#1069
    # pension_credit_take_up and the microcosm#1063 child_benefit_take_up; the
    # frs_hmrc_retained_leaves / hmrc_spi_income certified-pair alternatives
    # are retired (#901), so the manifest roster is the graph roster.
    # microcosm#1063 also adds cgt_residential_split after the anchor,
    # microcosm#1095 the spi_benefit_coherence pass after uc_reporter_redraw,
    # microcosm#1106 property_components after the regional uprating, and
    # microcosm#1240 high_value_home_support between those two; microcosm#1095
    # adds property_purchases and uc_legacy_closure_take_up, microcosm#1112
    # regional_home_values, microcosm#1319 carers_allowance_take_up, the
    # copies' childcare re-draw childcare_copy_take_up, and microcosm#1334
    # uc_take_up and frs_annual_income_spells; microcosm#1428 the last stage,
    # trading_allowance_receipts; and company_cars after hmrc_spi_income_spine
    # (PolicyEngine/uk-autumn-budget-dashboard-2026#316); and microcosm#1490
    # spi_employment_shell after company_cars, then aps_occupation; and
    # microcosm#1095 (P1) pip_points just before trading_allowance_receipts,
    # and (Y1) uc_limited_capability just before uc_take_up; and
    # microcosm#931 geographic_expand and geographic_identity after
    # frs_annual_income_spells, before frs_take_up; and then the area stages
    # (atomic_area_assign, local_authority and rfdr) after them, area_brma in
    # frs_brma's place, spi_copy_areas after spi_income_band_donors and
    # private_rent after spi_housing_shell; and microcosm#931 retires
    # regional_home_values, whose England and Wales home values was_wealth
    # now reads off each owner's constituency; and microcosm#931 adds
    # council_tax_localise, the council tax at each household's local
    # authority, after private_rent and just before was_wealth; and
    # microcosm#1095 uc_new_claimant_draw last, after
    # trading_allowance_receipts; and B1 of microcosm#1710
    # uc_housing_costs_claim after uc_limited_capability; and microcosm#1765
    # frs_year_aging after frs_annual_income_spells, and
    # scottish_council_tax_level after it; and microcosm#2040
    # tv_licence_holding just after pension_credit_take_up.
    assert len(expected) == 68
    assert "frs_brma" not in expected
    assert "regional_home_values" not in expected
    assert {"frs_hmrc_retained_leaves", "hmrc_spi_income"}.isdisjoint(expected)
    assert set(expected) <= ids
    assert {"frs_hmrc_retained_leaves", "hmrc_spi_income"}.isdisjoint(ids)
    root_dtypes = {
        (owned.entity, owned.column): owned.dtype
        for owned in graph.node("create_uk_frs").outputs
    }
    assert root_dtypes[("person", "is_uc_claimant")] == "bool"
    expanding = {
        node.id for node in graph.nodes if node.structural is StructuralDelta.EXPAND
    }
    assert expanding == UK_SPINE_STRUCTURAL_STAGES
    # The geographic clones expand the frame; their keys are a column the
    # clones carry (microcosm#931).
    assert "geographic_expand" in expanding
    assert "geographic_identity" not in expanding
    assert graph.node("geographic_identity").structural is StructuralDelta.NONE


def test_uk_spine_compile_order_is_derived_from_declared_inputs() -> None:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    expected = tuple(stage.stage for stage in spec.sources.stages)
    compiled = compile_graph(uk_spine_graph(spec))
    stage_order = tuple(node_id for node_id in compiled.order if node_id in expected)

    assert set(stage_order) == set(expected)
    assert len(stage_order) == len(expected)
    assert all(
        set(compiled.predecessors[node_id]) <= set(compiled.order[:index])
        for index, node_id in enumerate(compiled.order)
    )
    assert all(
        compiled.graph.node(node_id).inputs
        for node_id in expected[1:]
        if node_id not in UK_SPINE_STRUCTURAL_STAGES
    )
    graph = compiled.graph
    reversed_declaration = Graph(
        graph.country, graph.sources, tuple(reversed(graph.nodes))
    )
    assert compile_graph(reversed_declaration).order == compiled.order
    assert "frs_employment" in compiled.predecessors["frs_legacy_proxies"]
    assert "was_wealth" in compiled.predecessors["regional_property_uprating.boundary"]
    assert (
        "regional_property_uprating" in compiled.predecessors["high_value_home_support"]
    )
    assert "high_value_home_support" in compiled.predecessors["property_components"]
    assert "property_components" in compiled.predecessors["lcfs_consumption"]
    assert "spi_support_channel" in compiled.predecessors["spi_income_band_donors"]
    # The SPI income stage opens its own version after the band donors; the
    # SPI copies' areas follow the housing shell, whose drawn band they are
    # drawn by, and the private rents open their own version after them
    # (microcosm#931, María's ruling of 2026-11-25).
    assert (
        "spi_income_band_donors"
        in compiled.predecessors["hmrc_spi_income_spine.boundary"]
    )
    assert "spi_housing_shell" in compiled.predecessors["spi_copy_areas"]
    assert "spi_copy_areas" in compiled.predecessors["private_rent.boundary"]
    assert compiled.predecessors["hmrc_spi_income_spine"] == (
        "hmrc_spi_income_spine.boundary",
    )
    # The council-tax localisation rewrites the housing shell's person council
    # tax reduction, which private_rent's finite reader anchors on, so it opens
    # a version of its own: private_rent reads the shell's cells, not the
    # localisation's, and the WAS chain reads the localised ones (microcosm#931).
    assert compiled.predecessors["council_tax_localise"] == (
        "council_tax_localise.boundary",
    )
    assert "council_tax_localise" not in compiled.predecessors["private_rent"]
    assert "council_tax_localise" in compiled.predecessors["was_wealth"]


def _provider(compiled, version: str, entity: str, column: str) -> str:
    """The node whose cell a reader in ``version`` receives: the version's
    owner of the coordinate, or the owner in the nearest base that has one."""

    while (owner := compiled.owners.get((version, entity, column))) is None:
        version = compiled.graph.node(version).base
    return owner


def test_the_was_chain_reads_the_localised_council_tax_and_private_rent_the_shells():
    """microcosm#931: was_wealth and was_lisa bind the council-tax
    localisation's bill, rebate and person reduction and the paid bill it
    keeps, council_tax_frs_bill, for their predictors; private_rent, before
    it, binds no council-tax cell: since spi_copy_areas runs between the
    housing shell and the private rents (María's ruling of 2026-11-25), its
    person shape anchor is no longer the shell's reduction."""

    graph = uk_spine_graph()
    compiled = compile_graph(graph)
    council_tax_cells = {
        ("household", "council_tax"),
        ("household", "council_tax_rebate"),
        ("household", "council_tax_frs_bill"),
        ("person", "council_tax_benefit_reported"),
    }

    def providers(node_id: str) -> dict[tuple[str, str], str]:
        version = compiled.versions[node_id]
        read = {
            (slice_.entity, column)
            for slice_ in graph.node(node_id).inputs
            for column in slice_.columns
        }
        return {
            cell: _provider(compiled, version, *cell)
            for cell in read & council_tax_cells
        }

    for reader in ("was_wealth", "was_lisa"):
        assert providers(reader) == dict.fromkeys(
            council_tax_cells, "council_tax_localise"
        ), reader
    assert providers("private_rent") == {}


def test_uk_production_graph_binds_split_donor_sources_and_runtime_config() -> None:
    graph = uk_spine_graph(
        source_mode="split",
        sample_fraction=0.1,
        sample_seed=999,
    )

    assert {source.name for source in graph.sources} == {
        "frs",
        "was",
        "was_person",
        "nts_household",
        "nts_individual",
        "nts_trip",
        "nts_stage",
        "nts_ticket",
        "nts_vehicle",
        "lcfs_household",
        "lcfs_person",
        "etb",
        "aps",
        "spi",
        "hmrc_income",
        # The conditioned atomic-area supports (microcosm#931).
        "uk_ew_output_area_2021_conditioned_support",
        "uk_scotland_output_area_2022_conditioned_support",
        "uk_ni_data_zone_2021_conditioned_support",
    }
    # The supports are raw bytes; every other split source is a table.
    assert {
        source.name for source in graph.sources if source.codec == "raw-bytes-v1"
    } == {
        "uk_ew_output_area_2021_conditioned_support",
        "uk_scotland_output_area_2022_conditioned_support",
        "uk_ni_data_zone_2021_conditioned_support",
    }
    assert {source.codec for source in graph.sources} == {"csv-tables", "raw-bytes-v1"}
    # The area draw, the fuel-relief flag's roster, the SPI copies' own draw,
    # the council-tax localisation's draw cells, the housing shell's
    # reference Band D for SPI copies and the high-value support copies' own
    # draw read them, in the systems' order; no other node does.
    support_readers = (
        "atomic_area_assign",
        "rfdr",
        "spi_copy_areas",
        "spi_housing_shell",
        "council_tax_localise",
        "high_value_home_support",
    )
    for stage in support_readers:
        assert graph.node(stage).sources == (
            "uk_ew_output_area_2021_conditioned_support",
            "uk_scotland_output_area_2022_conditioned_support",
            "uk_ni_data_zone_2021_conditioned_support",
        ), stage
    assert {
        node.id
        for node in graph.nodes
        if any(name.endswith("_conditioned_support") for name in node.sources)
    } == set(support_readers)
    # The NTS household and vehicle tabs feed the zero-emission share by income
    # fifth and the household-paid road-fuel mix (microcosm#1095 B3).
    assert graph.node("lcfs_consumption").sources == (
        "lcfs_household",
        "lcfs_person",
        "nts_household",
        "nts_vehicle",
    )
    assert graph.node("was_lisa").sources == ("was", "was_person")
    assert graph.node("aps_occupation").sources == ("aps",)
    assert graph.node("hmrc_spi_income_spine").sources == (
        "spi",
        "hmrc_income",
    )
    assert graph.node("hmrc_cgt_gains_spine").sources == ()
    create = graph.node("create_uk_frs")
    assert create.params["sample_fraction"] == 0.1
    assert create.params["sample_seed"] == 999
    assert len(str(create.params["stage_contract_sha256"])) == 64
    assert all(
        len(str(node.params["stage_contract_sha256"])) == 64
        for node in graph.nodes
        if "stage" in node.params
    )


def test_uk_registry_covers_every_kernel_ref_and_hashes_stage_modules() -> None:
    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)

    assert set(registry.refs()) == {node.kernel for node in graph.nodes}
    assert registry.implementation_hash(
        "uk.stage.frs_employment@1"
    ) != registry.implementation_hash("uk.stage.frs_council_tax@1")


def test_uc_relationship_helper_changes_affected_kernel_hashes(monkeypatch) -> None:
    from microcosm.build.uk_runtime import uc_relationships

    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    affected_refs = (
        graph.node("create_uk_frs").kernel,
        graph.node("uc_reporter_redraw").kernel,
        graph.node("uc_capital_coherence").kernel,
    )
    control_ref = graph.node("frs_council_tax").kernel
    before = {
        ref: registry.implementation_hash(ref) for ref in (*affected_refs, control_ref)
    }
    helper_path = Path(uc_relationships.__file__).resolve()
    original_read_bytes = Path.read_bytes

    def changed_helper_bytes(path: Path) -> bytes:
        content = original_read_bytes(path)
        if path.resolve() == helper_path:
            return content + b"\n# A helper-only source change.\n"
        return content

    monkeypatch.setattr(Path, "read_bytes", changed_helper_bytes)

    for ref in affected_refs:
        assert registry.implementation_hash(ref) != before[ref]
    assert registry.implementation_hash(control_ref) == before[control_ref]


def test_spi_income_source_changes_invalidate_the_stages_that_run_it(monkeypatch):
    # The SPI income stage's module only imports the imputation, the band-donor
    # resample and its receipt from spi_income, so spi_income is bound as the
    # stage's helper; the landlords' stage already binds it (microcosm#1278).
    from microcosm.build.uk_runtime import spi_income

    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    affected = [
        graph.node(stage).kernel
        for stage in ("hmrc_spi_income_spine", "property_components")
    ]
    control = graph.node("frs_council_tax").kernel
    before = {ref: registry.implementation_hash(ref) for ref in (*affected, control)}
    helper_path = Path(spi_income.__file__).resolve()
    original = Path.read_bytes

    def changed_helper_bytes(path: Path) -> bytes:
        content = original(path)
        if path.resolve() == helper_path:
            return content + b"\n# A helper-only source change.\n"
        return content

    monkeypatch.setattr(Path, "read_bytes", changed_helper_bytes)
    for ref in affected:
        assert registry.implementation_hash(ref) != before[ref]
    assert registry.implementation_hash(control) == before[control]


def _imported_module_names(module) -> set[str]:
    import ast
    import inspect

    tree = ast.parse(Path(inspect.getfile(module)).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module.rsplit(".", 1)[-1])
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            names.update(alias.name.rsplit(".", 1)[-1] for alias in node.names)
    return names


#: Stages that bind frs_spine for names that count nothing: its tab reader, id
#: normaliser and interview dates. frs_spine imports receipt_counts for its own
#: receipts since microcosm#1095, but these stages' modules import no counting
#: module and their walks reach none, which the test below checks, so they need
#: not bind them, and frs_employment stays the next test's control
#: (microcosm#931; the rule's name-only exemption, as for the copy-id table).
# frs_relationships left the list when it began to band its grid repairs'
# receipt (the review of #1838): it counts now.
_COUNTING_NAME_ONLY_STAGES = frozenset(
    {"frs_education", "frs_employment", "frs_legacy_proxies"}
)


def test_every_stage_that_counts_by_lineage_binds_the_counting_modules() -> None:
    """An edit to how a floor counts moves the hash of every stage that counts.

    ``source_hash`` does not follow imports, so the receipts' counting rules,
    the shared lineage reader and the UK's lineage declaration are bound into
    each stage whose module or helpers import one of them (microcosm#931),
    save the stages that bind such a helper for names that count nothing
    (``_COUNTING_NAME_ONLY_STAGES``), whose walks reach no counting module.
    """
    from microcosm.build.uk_runtime import graph_kernels

    counting = {"receipt_counts", "household_lineage", "source_lineage"}
    expected = {
        stage
        for stage in graph_kernels._STAGE_MODULES
        if any(
            counting & _imported_module_names(module)
            for module in (
                graph_kernels._stage_module(stage),
                *graph_kernels._STAGE_HELPER_MODULES.get(stage, ()),
            )
        )
    }
    assert _COUNTING_NAME_ONLY_STAGES <= expected
    assert set(graph_kernels._COUNTING_STAGES) == (
        expected - _COUNTING_NAME_ONLY_STAGES
    )
    counting_modules = {module.__name__ for module in graph_kernels._COUNTING_MODULES}
    walks = _stage_walks()
    for stage in sorted(_COUNTING_NAME_ONLY_STAGES):
        module = graph_kernels._stage_module(stage)
        assert not counting & _imported_module_names(module), stage
        _, _, walk = walks[stage]
        assert not counting_modules & set(walk.reach), stage


def test_counting_module_changes_invalidate_every_stage_that_counts(monkeypatch):
    from microcosm.build import source_lineage
    from microcosm.build.uk_runtime import (
        geographic_clones,
        graph_kernels,
        receipt_counts,
    )

    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    # The root stage's transform runs in the CREATE node; the node named
    # after it only claims its cells. frs_employment reads no counting
    # module, so its hash must stay.
    runs = {"frs_spine": "create_uk_frs"}
    affected = [
        graph.node(runs.get(stage, stage)).kernel
        for stage in sorted(graph_kernels._COUNTING_STAGES)
    ]
    control = graph.node("frs_employment").kernel
    for module in (receipt_counts, source_lineage, geographic_clones):
        before = {
            ref: registry.implementation_hash(ref) for ref in (*affected, control)
        }
        helper_path = Path(module.__file__).resolve()
        original = Path.read_bytes

        def changed_helper_bytes(path: Path, helper=helper_path, read=original):
            content = read(path)
            if path.resolve() == helper:
                return content + b"\n# A helper-only source change.\n"
            return content

        with monkeypatch.context() as patched:
            patched.setattr(Path, "read_bytes", changed_helper_bytes)
            for ref in affected:
                assert registry.implementation_hash(ref) != before[ref], ref
            assert registry.implementation_hash(control) == before[control]


#: The two SPI support stages mint their copies' ids through the support
#: channel's clone helper (``spi_support``), which reads the copy-id table;
#: every other minting stage's module reads the table itself (microcosm#931).
_SPI_COPY_ID_STAGES = frozenset({"spi_support_channel", "spi_income_band_donors"})
#: Stages that bind ``spi_support``, ``frs_spine`` or ``stage_health``, which
#: read the copy-id table, for names that never mint, decode or bound a copy
#: id: constants, the support channel's column names and source fill,
#: frs_spine's tab reader, id normaliser, interview dates and self-employment
#: rule, and stage_health's latent-attribute tolerance (the band donor check
#: reads the table since microcosm#931). They need not bind the table; the
#: helper rule below holds that none of them reaches the table's code another
#: way.
_COPY_ID_TABLE_NAME_ONLY_STAGES = frozenset(
    {
        "aps_occupation",
        "company_cars",
        "etb_services",
        "etb_vat",
        "isa_subscriptions",
        "lcfs_consumption",
        "nts_bus_travel",
        "property_components",
        "spi_benefit_coherence",
        "uc_capital_coherence",
        "uc_deduction_attributes",
        "uc_housing_costs_claim",
        "uc_limited_capability",
        "uc_new_claimant_draw",
        "uc_take_up",
        "was_lisa",
        "was_wealth",
    }
)
#: The helpers those stages bind for table-free names, and the functions
#: they may import from them.
_COPY_ID_TABLE_READING_HELPERS = frozenset({"spi_support", "frs_spine", "stage_health"})
_COPY_ID_TABLE_FREE_HELPER_FUNCTIONS = frozenset(
    {
        "fill_support_channel_from_source",
        "frs_interview_dates",
        "frs_tab_artifacts",
        "latent_attribute_tolerance",
        "normalize_ids",
        "read_pinned_tab",
        "support_channel_column",
        "support_source_id_column",
        "uc_gainful_self_employment",
    }
)


def _names_imported_from(module, helpers: set[str]) -> set[str]:
    import ast
    import inspect

    tree = ast.parse(Path(inspect.getfile(module)).read_text(encoding="utf-8"))
    return {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module
        and node.module.rsplit(".", 1)[-1] in helpers
        for alias in node.names
    }


def test_every_stage_that_mints_or_bounds_copy_ids_binds_the_copy_id_table() -> None:
    """``source_hash`` does not follow imports, so every stage whose module or
    bound helpers read the copy-id table binds it, save the stages that bind
    a reading helper for table-free names alone (microcosm#931)."""
    from microcosm.build.uk_runtime import copy_id_table, graph_kernels, spi_support

    reading = {
        stage
        for stage in graph_kernels._STAGE_MODULES
        if any(
            "copy_id_table" in _imported_module_names(module)
            for module in (
                graph_kernels._stage_module(stage),
                *graph_kernels._STAGE_HELPER_MODULES.get(stage, ()),
            )
        )
    }
    binding = {
        stage
        for stage, helpers in graph_kernels._STAGE_HELPER_MODULES.items()
        if copy_id_table in helpers
    }
    assert _COPY_ID_TABLE_NAME_ONLY_STAGES <= reading
    assert binding == reading - _COPY_ID_TABLE_NAME_ONLY_STAGES
    assert _SPI_COPY_ID_STAGES <= binding
    for stage in _SPI_COPY_ID_STAGES:
        assert spi_support in graph_kernels._STAGE_HELPER_MODULES[stage]
    for stage in _COPY_ID_TABLE_NAME_ONLY_STAGES:
        module = graph_kernels._stage_module(stage)
        assert "copy_id_table" not in _imported_module_names(module), stage
        functions = {
            name
            for name in _names_imported_from(module, _COPY_ID_TABLE_READING_HELPERS)
            if not name.isupper()
        }
        assert functions <= _COPY_ID_TABLE_FREE_HELPER_FUNCTIONS, stage


def test_copy_id_table_changes_invalidate_every_stage_that_reads_it(monkeypatch):
    from microcosm.build.uk_runtime import copy_id_table, graph_kernels

    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    stages = sorted(
        stage
        for stage, helpers in graph_kernels._STAGE_HELPER_MODULES.items()
        if copy_id_table in helpers
    )
    # The root stage's node is the CREATE kernel.
    affected = [
        graph.node("create_uk_frs" if stage == "frs_spine" else stage).kernel
        for stage in stages
    ]
    controls = [
        graph.node(stage).kernel
        for stage in (
            "uc_limited_capability",
            "hmrc_cgt_gains_spine",
            "isa_subscriptions",
        )
    ]
    before = {ref: registry.implementation_hash(ref) for ref in affected + controls}
    helper_path = Path(copy_id_table.__file__).resolve()
    original = Path.read_bytes

    def changed_helper_bytes(path: Path) -> bytes:
        content = original(path)
        if path.resolve() == helper_path:
            return content + b"\n# A helper-only source change.\n"
        return content

    monkeypatch.setattr(Path, "read_bytes", changed_helper_bytes)
    # Twenty-two: the geographic clones mint their ids in the table's
    # geographic_support field, and regional_home_values, which read clone 0
    # from it, retired. The area stages read the root's decile and band flag
    # from frs_area_draw_columns, which holds names alone, so they bind
    # neither frs_spine nor the table (microcosm#931). The six stages that
    # join a pooled FRS year's raw tabs mint the tabs' ids in its vintage
    # field, the geography keys (geographic_identity, spi_copy_areas) clear
    # those digits from each source id, and the two stages with year rules
    # (frs_disability, frs_education_grant_split) and the year ager
    # (frs_year_aging) split a pooled frame by them (microcosm#1765).
    assert "geographic_expand" in stages
    assert "regional_home_values" not in stages
    assert len(affected) == 22
    for ref in affected:
        assert registry.implementation_hash(ref) != before[ref], ref
    for ref in controls:
        assert registry.implementation_hash(ref) == before[ref], ref


_STOCHASTIC_ASSIGNMENT = "microcosm.build.stochastic_assignment"
#: Stages that import a function drawing through the keyed-draw helpers
#: (``microcosm.build.stochastic_assignment``) but never call it, so need not
#: bind them: the stage's transform, the drawing names its module imports, and
#: why the transform never calls them. None at present: the support channel,
#: the one stage listed before, binds frs_take_up, which imports the helpers,
#: so it must list them too, and does (microcosm#931).
_STOCHASTIC_ASSIGNMENT_UNBOUND: dict[str, tuple[str, frozenset[str], str]] = {}


class _DrawFacts(NamedTuple):
    """What one first-party module imports and what its definitions name."""

    imports: tuple[tuple[str, str, str], ...]
    module_aliases: dict[str, str]
    references: dict[str, frozenset[str]]


@functools.cache
def _draw_facts(name: str) -> _DrawFacts | None:
    import ast
    import importlib.util

    if not name.startswith("microcosm.") or name == _STOCHASTIC_ASSIGNMENT:
        return None
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not (spec.origin or "").endswith(".py"):
        return None
    package = name if spec.submodule_search_locations else name.rpartition(".")[0]
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    imports: list[tuple[str, str, str]] = []
    module_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = package.rsplit(".", node.level - 1)[0] if node.level else ""
            origin = (
                ".".join(part for part in (base, node.module) if part)
                if node.level
                else node.module or ""
            )
            for alias in node.names:
                local = alias.asname or alias.name
                imports.append((local, origin, alias.name))
                module_aliases[local] = f"{origin}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    module_aliases[alias.asname] = alias.name
    references = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    names.add(sub.id)
                elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
                    names.add(f"{sub.value.id}.{sub.attr}")
            references[node.name] = frozenset(names)
    return _DrawFacts(tuple(imports), module_aliases, references)


def _drawing_names(roots) -> dict[str, frozenset[str]]:
    """Each first-party module's names that draw through the keyed-draw helpers.

    A definition draws when it names one of their functions or another drawing
    name, of its own module or imported from (or reached by attribute on)
    another; a module's drawing names include the drawing names it imports, so
    a re-export draws too. A fixed point over every module the roots reach.
    """

    facts: dict[str, _DrawFacts] = {}
    pending = list(roots)
    while pending:
        name = pending.pop()
        if name in facts:
            continue
        found = _draw_facts(name)
        if found is None:
            continue
        facts[name] = found
        pending.extend(origin for _, origin, _ in found.imports)
        pending.extend(found.module_aliases.values())
    drawing: dict[str, set[str]] = {name: set() for name in facts}

    def draws(module: str, local: str) -> bool:
        info = facts[module]
        if local in drawing[module]:
            return True
        if "." in local:
            head, _, attribute = local.partition(".")
            target = info.module_aliases.get(head)
            return target == _STOCHASTIC_ASSIGNMENT or attribute in drawing.get(
                target, ()
            )
        return any(
            local == alias
            and (
                origin == _STOCHASTIC_ASSIGNMENT or imported in drawing.get(origin, ())
            )
            for alias, origin, imported in info.imports
        )

    changed = True
    while changed:
        changed = False
        for module, info in facts.items():
            for local, _, _ in info.imports:
                if local not in drawing[module] and draws(module, local):
                    drawing[module].add(local)
                    changed = True
            for definition, names in info.references.items():
                if definition not in drawing[module] and any(
                    draws(module, name) for name in names
                ):
                    drawing[module].add(definition)
                    changed = True
    return {module: frozenset(names) for module, names in drawing.items()}


def _stochastic_assignment_reach() -> dict[str, frozenset[str]]:
    """Every spine stage that draws through the keyed-draw helpers, and how.

    A stage draws when its module or a bound helper imports the helpers, or
    imports from another first-party module a function that draws through
    them. Each such stage maps to the drawing names it imports that way, as
    ``module.name`` (empty when it imports the helpers themselves).
    """

    from microcosm.build.uk_runtime import graph_kernels

    hashed = {
        stage: (
            graph_kernels._stage_module(stage),
            *graph_kernels._STAGE_HELPER_MODULES.get(stage, ()),
        )
        for stage in graph_kernels._STAGE_MODULES
    }
    drawing = _drawing_names(
        {module.__name__ for modules in hashed.values() for module in modules}
    )
    reach: dict[str, frozenset[str]] = {}
    for stage, modules in hashed.items():
        if any(
            "stochastic_assignment" in _imported_module_names(module)
            for module in modules
        ):
            reach[stage] = frozenset()
            continue
        found = set()
        for module in modules:
            facts = _draw_facts(module.__name__)
            if facts is None:
                continue
            for _, origin, imported in facts.imports:
                if imported in drawing.get(origin, ()):
                    found.add(f"{origin.rpartition('.')[2]}.{imported}")
            # A drawing function reached by attribute on an imported module.
            for names in facts.references.values():
                for name in names:
                    head, _, attribute = name.partition(".")
                    target = facts.module_aliases.get(head) if attribute else None
                    if target and attribute in drawing.get(target, ()):
                        found.add(f"{target.rpartition('.')[2]}.{attribute}")
        if found:
            reach[stage] = frozenset(found)
    return reach


def _stages_drawing_through_stochastic_assignment() -> set[str]:
    return set(_stochastic_assignment_reach())


def test_every_stage_that_draws_through_stochastic_assignment_binds_it() -> None:
    """``source_hash`` does not follow imports, so every stage whose module or
    bound helpers import the keyed-draw helpers, or import another module's
    function that draws through them, binds them, or an edit to how a uniform
    is keyed would replay the stage's stale output (microcosm#931), save the
    stages ``_STOCHASTIC_ASSIGNMENT_UNBOUND`` names with a reason."""
    from microcosm.build import stochastic_assignment
    from microcosm.build.uk_runtime import graph_kernels

    reach = _stochastic_assignment_reach()
    binding = {
        stage
        for stage, helpers in graph_kernels._STAGE_HELPER_MODULES.items()
        if stochastic_assignment in helpers
    }
    assert binding == set(reach) - set(_STOCHASTIC_ASSIGNMENT_UNBOUND)
    # frs_hmrc_spine_leaves' module imports the employer pension draw, which
    # draws through the helpers; the stage binds the draw's module as well.
    spi_spine = graph_kernels._stage_module("frs_hmrc_spine_leaves").__name__
    employer = "microcosm.build.uk_runtime.employer_pension_contributions"
    drawing = _drawing_names([spi_spine])[employer]
    assert "draw_employer_pension_contributions" in drawing
    assert "frs_hmrc_spine_leaves" in reach
    # An exempt stage imports exactly the drawing names its reason covers, and
    # its transform names none of them, directly or through its module.
    for stage, (transform, names, _) in _STOCHASTIC_ASSIGNMENT_UNBOUND.items():
        assert reach.get(stage) == names, stage
        module = graph_kernels._stage_module(stage).__name__
        assert transform in _draw_facts(module).references, stage
        assert transform not in _drawing_names([module])[module], stage


def test_stochastic_assignment_changes_invalidate_every_stage_that_draws(
    monkeypatch,
):
    from microcosm.build import stochastic_assignment
    from microcosm.build.uk_runtime import graph_kernels

    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    stages = sorted(
        stage
        for stage, helpers in graph_kernels._STAGE_HELPER_MODULES.items()
        if stochastic_assignment in helpers
    )
    # frs_hmrc_spine_leaves draws through the employer pension helper, which
    # it binds too.
    assert "frs_hmrc_spine_leaves" in stages
    # The CGT redraw and the asset types key their walk offsets on labels
    # through the helpers (microcosm#931).
    assert {"hmrc_cgt_gains_spine", "hmrc_cgt_asset_type_spine"} <= set(stages)
    # The root stage's node is the CREATE kernel.
    affected = [
        graph.node("create_uk_frs" if stage == "frs_spine" else stage).kernel
        for stage in stages
    ]
    # Three stages that draw through nothing of it.
    control_stages = (
        "frs_education_grant_split",
        "regional_property_uprating",
        "private_school_attendance",
    )
    drawing = _stages_drawing_through_stochastic_assignment()
    assert not set(control_stages) & drawing
    controls = [graph.node(stage).kernel for stage in control_stages]
    before = {ref: registry.implementation_hash(ref) for ref in affected + controls}
    helper_path = Path(stochastic_assignment.__file__).resolve()
    original = Path.read_bytes

    def changed_helper_bytes(path: Path) -> bytes:
        content = original(path)
        if path.resolve() == helper_path:
            return content + b"\n# A helper-only source change.\n"
        return content

    monkeypatch.setattr(Path, "read_bytes", changed_helper_bytes)
    assert len(affected) == len(drawing - set(_STOCHASTIC_ASSIGNMENT_UNBOUND))
    for ref in affected:
        assert registry.implementation_hash(ref) != before[ref], ref
    for ref in controls:
        assert registry.implementation_hash(ref) == before[ref], ref


def test_isa_statistics_source_changes_invalidate_the_stages_that_read_them(
    monkeypatch,
):
    # The ISA subscriptions and the Lifetime ISA anchor read HMRC's ISA tables
    # through the typed loader, so it is bound as both stages' helper
    # (microcosm#1415).
    from microcosm.build.uk_runtime import hmrc_isa_statistics

    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    affected = [graph.node(stage).kernel for stage in ("isa_subscriptions", "was_lisa")]
    control = graph.node("frs_council_tax").kernel
    before = {ref: registry.implementation_hash(ref) for ref in (*affected, control)}
    helper_path = Path(hmrc_isa_statistics.__file__).resolve()
    original = Path.read_bytes

    def changed_helper_bytes(path: Path) -> bytes:
        content = original(path)
        if path.resolve() == helper_path:
            return content + b"\n# A helper-only source change.\n"
        return content

    monkeypatch.setattr(Path, "read_bytes", changed_helper_bytes)
    for ref in affected:
        assert registry.implementation_hash(ref) != before[ref]
    assert registry.implementation_hash(control) == before[control]


#: What calls a rules engine, whatever it is called on: ``materialize`` (the
#: RulesEngine protocol), the shared batch driver, and the predictor
#: materialization of ``microcosm.frame.rules``, which calls it.
_ENGINE_CALLS = frozenset(
    {"materialize", "materialize_in_batches", "materialize_rules_engine_predictors"}
)

#: Stages whose transform takes the engine without computing through it, each
#: with why. The ISA subscriptions only check that the engine is the UK's
#: (assert_rules_engine_country).
_ENGINE_TAKEN_FOR_ITS_COUNTRY_ONLY = frozenset({"isa_subscriptions"})
#: Stages whose module calls the engine only in another stage's transform, so
#: their own transform neither takes nor calls one: spine_geography holds the
#: area draw, the local authority and the fuel-relief flag beside the BRMA and
#: the SPI copies' areas, the two that call it (microcosm#931). The test below
#: holds each transform to taking no engine and naming no engine method.
_ENGINE_FREE_TRANSFORMS_OF_AN_ENGINE_MODULE = frozenset(
    {"atomic_area_assign", "local_authority", "rfdr"}
)


def _calls_the_engine(module) -> bool:
    """Whether a module calls a rules engine: any call named in
    ``_ENGINE_CALLS``, on any receiver (``engine``, ``self.engine``,
    ``self._engine``, ``rules_engine`` ...) or as a bare name."""
    import ast
    import inspect

    tree = ast.parse(Path(inspect.getfile(module)).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if isinstance(function, ast.Attribute) and function.attr in _ENGINE_CALLS:
            return True
        if isinstance(function, ast.Name) and function.id in _ENGINE_CALLS:
            return True
    return False


def _takes_an_engine(module) -> bool:
    """Whether a class the module defines (a stage transform) takes an
    ``engine`` when it is built."""
    import inspect

    for _name, member in inspect.getmembers(module, inspect.isclass):
        if member.__module__ != module.__name__:
            continue
        try:
            parameters = inspect.signature(member).parameters
        except (TypeError, ValueError):
            continue
        if "engine" in parameters:
            return True
    return False


@functools.cache
def _engine_use() -> tuple[frozenset[str], frozenset[str]]:
    """The stages whose module calls the engine, and those whose transform
    takes one."""
    from microcosm.build.uk_runtime import graph_kernels

    modules = {
        stage: graph_kernels._stage_module(stage)
        for stage in graph_kernels._STAGE_MODULES
    }
    return (
        frozenset(
            stage for stage, module in modules.items() if _calls_the_engine(module)
        ),
        frozenset(
            stage for stage, module in modules.items() if _takes_an_engine(module)
        ),
    )


def _engine_stages() -> frozenset[str]:
    """The stages that compute through the engine: those that call it or take
    one, less those that take it for its country only."""

    calling, taking = _engine_use()
    return (calling | (taking - _ENGINE_TAKEN_FOR_ITS_COUNTRY_ONLY)) - (
        _ENGINE_FREE_TRANSFORMS_OF_AN_ENGINE_MODULE
    )


def test_every_stage_that_calls_the_engine_binds_the_engine_modules() -> None:
    """How an engine call runs, and clone by clone once a frame carries more
    than one clone, is the adapter's, the shared engine-block machinery's,
    the shared release functions' and the UK declaration's (microcosm#931).
    ``source_hash`` does not follow imports, so every stage whose module calls
    the engine, or whose transform takes one, binds each of them
    (``_ENGINE_MODULES``), and no other stage binds any of them in the stage
    table. Each such stage also binds what else the injected engine
    computes through for it (``_ENGINE_COMPUTE_MODULES``, which the next test
    derives); another stage binds a module of that group only where its own
    transform computes through it. The one exception takes the engine only to
    check its country and computes nothing through it. Every stage also
    hashes the adapter beside national_frame, which stamps its frames with
    the adapter's ISA income contract and savings income projection
    (test_engine_module_changes_invalidate_every_stage_that_calls_the_engine)."""
    from microcosm.build.uk_runtime import graph_kernels

    engine_modules = set(graph_kernels._ENGINE_MODULES)
    compute_modules = set(graph_kernels._ENGINE_COMPUTE_MODULES)
    calling, taking = _engine_use()
    assert {
        "frs_legacy_proxies",
        "area_brma",
        "spi_copy_areas",
        "was_lisa",
        "uc_take_up",
        "private_school_attendance",
        "company_cars",
    } <= calling
    # The exception is still one: it takes the engine and never calls it.
    assert _ENGINE_TAKEN_FOR_ITS_COUNTRY_ONLY <= taking - calling
    # The engine-free transforms of a module that calls the engine take no
    # engine and name none of its methods (microcosm#931).
    import importlib
    import inspect

    engine_class = _engine_class()
    for module, name in (
        _stage_transforms()[stage]
        for stage in sorted(_ENGINE_FREE_TRANSFORMS_OF_AN_ENGINE_MODULE)
    ):
        transform = getattr(importlib.import_module(module), name)
        assert "engine" not in inspect.signature(transform).parameters, name
    for stage in sorted(_ENGINE_FREE_TRANSFORMS_OF_AN_ENGINE_MODULE):
        assert stage in calling, stage
        assert not _engine_methods(engine_class, _transform_walks()[stage]), stage
    computing = _engine_stages()
    transform_walks = _transform_walks()
    for stage in graph_kernels._STAGE_MODULES:
        bound = set(graph_kernels._STAGE_HELPER_MODULES.get(stage, ()))
        if stage in computing:
            assert engine_modules | compute_modules <= bound, stage
        else:
            assert not engine_modules & bound, stage
            own = {
                module
                for module in compute_modules
                if module.__name__ in transform_walks[stage].reach
            }
            assert bound & compute_modules == own, stage
    # The SPI spine's three stages and the band donors bind frame.materialize
    # for their own tables.
    assert {
        stage
        for stage in set(graph_kernels._STAGE_MODULES) - computing
        if compute_modules & set(graph_kernels._STAGE_HELPER_MODULES.get(stage, ()))
    } == {
        "frs_hmrc_spine_leaves",
        "spi_support_channel",
        "hmrc_spi_income_spine",
        "spi_income_band_donors",
    }


def test_the_engine_stages_bind_what_the_injected_engine_computes_through() -> None:
    """Every stage that calls the engine computes through the
    PolicyEngineUKEngine the builds inject, whose code the walk from the
    stage's transform does not follow (microcosm#931 ruling 5). A second walk
    is rooted at that class (``_ENGINE_CLASS``): it follows the methods the
    stage's code names on it, by attribute or through ``getattr``, with the
    constructor and every method they call on ``self``, at the first-party
    scope with the stage rule's tables (``engine_walk``), and the methods
    its own reach names on any receiver outside the engine's classes, as a
    helper handed the engine might call, to a fixed point
    (``_engine_reach``). ``_stage_walks``
    adds it to the walk from the transform, so the rule's tests hold what it
    reaches like any other module the stage computes through. Every engine
    stage names ``materialize``, the RulesEngine protocol's call. Together the
    walks reach exactly ``_ENGINE_MODULES`` and
    ``_ENGINE_COMPUTE_MODULES``: a module an engine method newly computes
    through fails here until it joins the group, which every engine stage
    binds (the test above), and so does one that leaves the group."""
    from microcosm.build.uk_runtime import graph_kernels

    roots = _engine_root_walks()
    assert set(roots) == _engine_stages()
    engine_class = _engine_class()
    transform_walks = _transform_walks()
    for stage in roots:
        methods = _engine_methods(engine_class, transform_walks[stage])
        assert "materialize" in methods, stage
    engine_modules = {module.__name__ for module in graph_kernels._ENGINE_MODULES}
    compute_modules = {
        module.__name__ for module in graph_kernels._ENGINE_COMPUTE_MODULES
    }
    assert not engine_modules & compute_modules
    reached = set().union(*(set(walk.reach) for walk in roots.values()))
    assert reached == engine_modules | compute_modules, sorted(
        reached ^ (engine_modules | compute_modules)
    )


def test_the_engine_root_is_the_engine_the_builds_inject() -> None:
    """The second root is the class of the engine both builders construct
    and hand the engine stages: graph_kernels' hermetic H2 builder and the
    spine build's rules engine (microcosm#931 ruling 5)."""
    import ast

    from microcosm.build.uk_runtime import graph_kernels, spine_build

    for module, function in (
        (graph_kernels.__name__, "_fixture_implementations"),
        (spine_build.__name__, "_rules_engine"),
    ):
        node = _module_definitions(module, _HELPER_SCOPE).definitions[function]
        built = {
            _resolve(module, sub.func.id, _HELPER_SCOPE)
            for sub in ast.walk(node)
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
        }
        assert _ENGINE_CLASS in built, (module, function)


def test_the_engine_call_scan_sees_any_receiver(tmp_path) -> None:
    import types

    for source, calls in (
        ("rules_engine.materialize(frame, names, period)", True),
        ("self._engine.materialize(frame, names, period)", True),
        ("helpers.materialize_in_batches(frame, names, period)", True),
        ("materialize_rules_engine_predictors(frame)", True),
        ("frame.select(rows)", False),
    ):
        path = tmp_path / "stage.py"
        path.write_text(f"def transform(self, frame):\n    {source}\n")
        module = types.ModuleType("stage")
        module.__file__ = str(path)
        assert _calls_the_engine(module) is calls, source


@pytest.mark.parametrize(
    ("module_name", "every_stage"),
    [
        # national_frame stamps every frame through the adapter's ISA income
        # contract and savings income projection, so every stage hashes it.
        ("microcosm.frame.adapters.policyengine_uk", True),
        ("microcosm.frame.adapters.engine_population", False),
        # Each batch's engine is released through it.
        ("microcosm.frame.adapters.engine_release", False),
        ("microcosm.frame.adapters.policyengine_uk_population", False),
        # The adapter builds each simulation's dataset through it.
        ("microcosm.frame.materialize", False),
        # And the ids each simulation holds (microcosm#931).
        ("microcosm.frame.adapters.engine_identifiers", False),
    ],
)
def test_engine_module_changes_invalidate_every_stage_that_calls_the_engine(
    monkeypatch, module_name, every_stage
):
    import importlib

    from microcosm.build.uk_runtime import graph_kernels

    module = importlib.import_module(module_name)
    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    stages = sorted(
        stage
        for stage, helpers in graph_kernels._STAGE_HELPER_MODULES.items()
        if module in helpers
    )
    assert "frs_legacy_proxies" in stages and "private_school_attendance" in stages
    affected = [graph.node(stage).kernel for stage in stages]
    controls = [
        graph.node(stage).kernel
        for stage in ("frs_council_tax", "uc_capital_coherence", "isa_subscriptions")
    ]
    before = {ref: registry.implementation_hash(ref) for ref in affected + controls}
    module_path = Path(module.__file__).resolve()
    original = Path.read_bytes

    def changed_module_bytes(path):
        content = original(path)
        return (
            content + b"\n# engine-module-only change\n"
            if path.resolve() == module_path
            else content
        )

    monkeypatch.setattr(Path, "read_bytes", changed_module_bytes)
    for ref in affected:
        assert registry.implementation_hash(ref) != before[ref], ref
    for ref in controls:
        assert (registry.implementation_hash(ref) != before[ref]) is every_stage, ref


# The rule behind the bindings above, for every helper (microcosm#931):
# ``source_hash`` does not follow imports, so a node's hash must name every
# module whose code can change what the node computes. The tests below
# derive those modules from what a stage's transform, or a UK graph kernel's
# own code, names, and follow each named definition into the module that
# defines it, through re-exports and module attributes, to a fixed point.
# The walk is country-neutral (test_support.microcosm_build.
# derived_binding_rule); the tables below are the UK's, and the stage table,
# the engine root and the gate-battery phase walk are the UK's own.

#: The packages the rule follows: every first-party package, each under the
#: microcosm namespace (microcosm-build, -calibrate, -data, -diagnostics,
#: -fit, -frame and -graph). It binds what the stages and kernels compute
#: through there as in microcosm.build: microcosm.fit's QRF, model,
#: categorical, donor and held-out modules; microcosm.frame's materialize and
#: rules modules and the engine adapter, which national_frame stamps every
#: frame through; microcosm.graph's keyed uniforms, canonical encoder,
#: weight-update receipt and content store; and microcosm.calibrate's solver,
#: targets and region tier. It stops at the core modules every node runs
#: through (``_CORE_MODULES``).
_HELPER_SCOPE = FIRST_PARTY_SCOPE
#: Where the rule stops. What a stage reads from these is its own
#: declaration, which its node key already hashes as the stage contract: its
#: operations, artifacts and resource pins (graph._stage_contract_sha256).
_DECLARATION_MODULES = (
    "microcosm.build.country_spec",
    "microcosm.build.source_manifest",
    "microcosm.build.spec_engine",
)
#: The Frame's reason, which its three modules share.
_FRAME_REASON = (
    "the spine stages' transforms compute on it, every spine stage kernel "
    "builds one, and the executor holds every population version in one. No "
    "spine key hashes it, and H2 cannot catch an edit to it, since the "
    "graph's spine and the legacy stage plan both run through it. H1, whose "
    "fixtures run four wrapped kernels through run_graph against stored "
    "bytes, catches one only on those kernels' frames, so an edit that changes "
    "a UK value is otherwise left to the Frame's own tests; the totals the UK "
    "exact-total corrections target are pinned here "
    "(test_the_frame_totals_the_uk_corrections_target_are_numpys_sums)"
)
#: The core modules every node runs through, which the rule neither follows
#: nor asks a stage to bind, each with what runs through it and what catches
#: an edit to it that would change values. Binding one would re-key every
#: node on any edit to it. The Frame's are the only ones a stage's transform
#: names; the executor and the modules that compute node keys run every node
#: from outside it. microcosm.graph.canonical also encodes every key, but
#: the WAS stage's area home values draw through it (microcosm#931), so that
#: stage binds it instead.
#: test_the_core_modules_are_on_every_nodes_path checks the table.
_CORE_MODULES: dict[str, str] = {
    "microcosm.frame.bundle": f"the Frame: {_FRAME_REASON}",
    "microcosm.frame.schema": f"the Frame's entity schema: {_FRAME_REASON}",
    "microcosm.frame.weights": (
        f"the Frame's typed weights and mass records: {_FRAME_REASON}"
    ),
    "microcosm.graph.executor": (
        "runs every node (run_graph): keys it, projects its declared inputs, "
        "calls its kernel and applies its result. No spine key hashes it, so "
        "an edit that changes a value on H2's fixture fails H2, which compares "
        "every cell of the spine run through it with the legacy stage plan's, "
        "which does not run through it"
    ),
    "microcosm.graph.population": (
        "the executor applies every node's result to its population version "
        "through it (patch); as for the executor, H2 catches an edit that "
        "changes a value on its fixture"
    ),
    "microcosm.graph.kernel": (
        "every node's inputs and outputs pass through its KernelContext and "
        "KernelResult, where H2 catches a changed value as for the executor; "
        "every spine stage kernel's implementation hash is computed through "
        "its source_hash, so an edit that changes what that returns changes "
        "every key"
    ),
    "microcosm.graph.keys": (
        "computes every node's key and its artifacts' keys (node_key), so an "
        "edit that changes what it returns changes every key; no spine stage "
        "kernel reads the generator the executor seeds from a key (each "
        "declares SeedSource.NONE)"
    ),
    "microcosm.graph.decl": (
        "node_key hashes every node's normative declaration and resolves its "
        "inputs and population version through the compiled graph, as the "
        "executor does, so an edit that changes how a node is declared or "
        "what it reads changes its key"
    ),
}
#: The definitions of the executor's and the key modules that the UK graph
#: kernels' own code names, each with why naming it binds nothing the kernel's
#: key misses (test_the_core_definitions_the_kernels_name_are_listed). The
#: Frame's definitions, which kernels build and read frames with, are the
#: Frame's reason's; a stage's transform meets the Frame's modules alone
#: (test_the_core_modules_are_on_every_nodes_path). The graph's records and
#: enums take their reasons from the graph's own facts
#: (derived_binding_rule.GRAPH_RECORD_REASONS), which every country shares; the
#: kernels name some of them through microcosm.graph's lazy exports, which the
#: walk follows since microcosm#931 ruling 8.
_KERNEL_CORE_NAMES: dict[tuple[str, str], str] = {
    ("microcosm.graph.population", "dtype_for_token"): (
        "maps a node's declared dtype token to the dtype its owned cells are "
        "stored at. The executor stores every node's owned cells at the dtype "
        "it returns (patch, checked), so a kernel that casts its cells through "
        "it first hands the executor what the executor stores anyway, and an "
        "edit to it moves every node's stored dtypes alike: H2 catches one on "
        "the dtypes its spine fixture carries, and graph.population's own "
        "tests the rest"
    ),
    **{
        item: GRAPH_RECORD_REASONS[item]
        for item in (
            ("microcosm.graph.decl", "ArtifactType"),
            ("microcosm.graph.decl", "Owned"),
            ("microcosm.graph.decl", "StructuralDelta"),
            ("microcosm.graph.kernel", "KernelRole"),
            ("microcosm.graph.kernel", "Capabilities"),
            ("microcosm.graph.kernel", "Determinism"),
            ("microcosm.graph.kernel", "Numeric"),
            ("microcosm.graph.kernel", "SeedSource"),
        )
    },
    ("microcosm.graph.kernel", "KernelContext"): (
        "the frozen record of what the executor hands a kernel to read, which "
        "a kernel names to annotate it; it only checks and freezes the fields "
        "the executor fills, and every node's inputs pass through it, where "
        "H2 catches a changed value (graph.kernel's core reason)"
    ),
    ("microcosm.graph.kernel", "KernelResult"): (
        "the frozen record a kernel returns its outputs in, which holds what "
        "the kernel puts in it and computes nothing; the executor validates "
        "every field and applies it through graph.population's patch, where "
        "H2 catches a changed value as for the executor"
    ),
}
#: Checks that read values only to decide whether to refuse, each with why it
#: cannot change what its caller computes. The rule does not follow them, and
#: a definition that names nothing else of value needs no binding for them;
#: test_the_refusal_only_helpers_return_and_write_nothing checks each one. A
#: kernel's method is named ``Class.method``; the kernel rule leaves it out of
#: what the kernel runs.
_REFUSAL_ONLY_HELPERS: dict[tuple[str, str], str] = {
    (
        "microcosm.build.uk_runtime.graph_evidence",
        "require_uk_spine_gate_admission",
    ): (
        "refuses a node unless the spine gates admitted its input; the spine "
        "stage after the assembled gate and the dense measures call it before "
        "they compute anything"
    ),
    (
        "microcosm.build.uk_runtime.graph_terminal",
        "_require_full_gate_admission",
    ): (
        "decodes a full gate report and refuses, with its caller's message, "
        "unless the report permits the artifact; the export description and "
        "the rotated holdout call it before they compute anything"
    ),
    ("microcosm.build.uk_runtime.graph_calibration", "UKDenseSolveKernel._admit"): (
        "refuses the dense solve unless its declared admission holds: the "
        "source preflight's report permits the artifact, or the bound spine's "
        "provenance binds its gate report; the solve calls it before it "
        "computes anything"
    ),
    ("microcosm.build.uk_runtime.cgt_structure", "_assert_closed_world_operations"): (
        "compares a stage's declared operations with the reviewed mapping, in "
        "order and in full, and refuses on any difference; the stages' "
        "parameter checks call it"
    ),
    ("microcosm.build.uk_runtime.spi_support", "_require_entity"): (
        "returns its argument unchanged and refuses anything but person, "
        "benunit or household; the support channel's column names call it"
    ),
    ("microcosm.build.uk_runtime.full_measure", "_require_engine_clone_count"): (
        "reads only the frame's geographic clone count, through "
        "geographic_clone_count, and refuses the frame unless it holds the K "
        "its caller binds; the engine blocks call it before they split the "
        "frame or resolve anything, for the dense measures at the spine's K "
        "and for the national line at one (microcosm#931)"
    ),
    ("microcosm.frame.rules", "assert_rules_engine_country"): (
        "reads the engine's declared country and refuses one that declares "
        "none or another; the stages that take an engine call it before "
        "computing"
    ),
    ("microcosm.build.uk_runtime.gate_phase_codes", "require_current_phase_code"): (
        "reads its node's <phase>_code parameter and the phase's own code, "
        "which it recomputes through source_hash from its battery's table, and "
        "refuses the node unless they match; the spine gates' and the full "
        "gates' run call it before they read anything of their node but its "
        "parameters (test_each_gate_kernel_checks_its_phase_code_first). A "
        "phase's own code reaches its key through that parameter, which the "
        "graph construction computes through source_hash too and node_key "
        "hashes, so no gate kernel's hash binds the module "
        "(test_no_uk_graph_kernel_hashes_the_phase_codes), and an edit that "
        "changes what source_hash returns changes the parameter and the check "
        "alike (microcosm#931, ruled 9 Nov (late))"
    ),
    (
        "microcosm.build.uk_runtime.ledger_targets",
        "_assert_household_type_bindings_declared",
    ): (
        "compares the target contract's ons_household_type bindings with the "
        "ONS household type domain (frs_relationships) and refuses a binding "
        "outside it, two composition rows binding one value, or composition "
        "rows that leave a value unbound, writing only into the dict and set "
        "it creates. Its one caller, compile_uk_target_registry, calls it in a "
        "statement of its own before the loop that compiles the references, "
        "and the full build's target compilation and the national targets "
        "both reach it there, so neither computes through frs_relationships "
        "(test_the_household_type_check_refuses_before_the_targets_compile; "
        "microcosm#931, ruled 9 Nov (late))"
    ),
}
#: Names a stage reads from a module that neither its node nor any node
#: upstream of it hashes, each with why an edit to them cannot leave the
#: stage's output stale. A name hashed upstream needs no entry: node keys
#: chain on their predecessors' keys, so an edit there re-keys the stage too.
#: Only a single string, a function returning one column name, or a record
#: can be listed (``_helper_kind``); the tests hold the table to exactly what
#: they find, so a new one is bound or listed here with its reason.
_STAGE_UNBOUND_NAMES: dict[tuple[str, str], str] = {
    ("microcosm.frame.concepts", "SOURCE_HOUSEHOLD_ID_COLUMN"): (
        "names the source household column, CopyLineage's default source. "
        "geographic_expand writes it through the constant and declares it by "
        "its literal name, in its outputs, which its contract hashes, and in "
        "its graph cell, and its transform refuses a stage whose declared "
        "outputs are not the columns it writes. So under a renamed constant "
        "the spine build refuses it before any node runs, and the declaration "
        "edit the rename needs re-keys geographic_expand and every node after "
        "it. A node is given only its declared columns: every stage after "
        "geographic_expand that reads the name is given the column, declared "
        "by that name or as an open surface, and one that counts before the "
        "copies is given the geographic clone index too; the one stage before "
        "it that reads the name, frs_annual_income_spells, is given neither "
        "the column nor any copy column, and counts each household as its own "
        "source (checked; microcosm#931)"
    ),
}
#: The same for the UK graph kernels: names a kernel reads from a module its
#: key does not hash, each with why.
_KERNEL_UNBOUND_NAMES: dict[tuple[str, str], str] = {
    ("microcosm.build.uk_runtime.frs_spine", "FRS_TABLE_ROLE"): (
        "names the raw FRS tables' artifact role in the packaged spine "
        "stages, which the certifier's package check "
        "(uk_household_base_package, through "
        "spine_build.uk_spine_package_pin_failures) reads to pick the "
        "artifacts whose pins it compares with the household base's. That "
        "check is an entry of stage national_release.final, which only the "
        "certifier runs, outside any graph: no node's gate scope names it, so "
        "the national gates, which reach it through the whole registry, "
        "never evaluate it (2.1 · 1)"
    ),
    **{
        ("microcosm.build.uk_runtime.geography_sources", name): (
            "the LAD23 names lookup's pinned URL and digest: "
            "local_authority_input refuses an input whose declared source "
            "differs from them, and reads nothing through them"
        )
        for name in ("LAD23_NAMES_SHA256", "LAD23_NAMES_URL")
    },
    ("microcosm.build.uk_runtime.geographic_clones", "ladder_clone_index_column"): (
        "names the geographic clone index columns. geographic_expand writes "
        "them on every spine from microcosm#931 group (b) on, and its key "
        "hashes geographic_clones, since it counts by lineage. The national "
        "gates, whose support-family fold reads them on the national frame, "
        "hash it too. The dense line builds on the spine's version as it "
        "stands (microcosm#931): the calibrated gates' support-family fold "
        "reads the household's on the dense frame, and the dense measures "
        "read it only to split their frame into the engine blocks their "
        "engine_blocks parameter asks for, and refuse a frame without it; "
        "their frame's clone count, which they hold to their "
        "geographic_clones parameter, they read only through a refusal-only "
        "check. "
        "Their population is the spine's version, so their keys chain on "
        "geographic_expand's on a composed spine, and on the bound "
        "checkpoint's on a bound one, whose kernel hashes geographic_clones "
        "for the clone count it holds its sidecar's to. The national problem "
        "resolves its measures in one block of one clone, which never reads "
        "it but through that refusal-only check "
        "(full_measure._engine_block_frames; checked); its early refusal of a "
        "spine of another clone count reads the bound sidecar's count, not "
        "the columns"
    ),
    ("microcosm.frame.concepts", "SOURCE_HOUSEHOLD_ID_COLUMN"): (
        "names the source household column, CopyLineage's default source, "
        "which the calibrated gates and the national gates read to count "
        "true sources (through receipt_counts.SOURCE_HOUSEHOLD_COLUMN and "
        "household_lineage.UK_COPY_LINEAGE, which both keys hash; "
        "microcosm#1095). Its value is a column's name: a rename changes "
        "which column the shared reader looks up, never what a count "
        "computes, and the reader refuses a frame without the column it "
        "names (source_lineage.record_sources). The column's bytes are the "
        "frame's, which the gates' keys chain on: on a composed spine "
        "geographic_expand's, which writes and declares the column (the "
        "stage table's reason), and on a bound one the checkpoint's. So no "
        "gate can serve a stale count of another column under a renamed "
        "constant (microcosm#931)"
    ),
    ("microcosm.build.donor_aging", "DonorAgingError"): (
        "the shared donor-aging kernel's error, a record. The spine gates' "
        "transferred phase reaches it only where the UK resolver's declaration "
        "readers raise it to refuse a missing or malformed aging declaration: "
        "the road-fuel level check reads the LCFS stage's declared litre "
        "proxies through donor_aging_columns_view. Nothing on that path "
        "catches it, and the battery's fail-closed wrapper turns any raising "
        "evaluator into a failed gate that names the class. The resolver "
        "imports the class by that name, so a rename edits the resolver, which "
        "the phase's own code hashes (checked). A class that gained a method "
        "or a field would be a value, which the rule follows into the kernel's "
        "module, and every spine stage that ages a donor hashes that module"
    ),
}
#: Where the kernel rule stops, each with why a kernel that names the
#: definition need not hash what lies beyond it;
#: test_the_kernel_rule_stops_only_where_its_reasons_hold checks each.
_KERNEL_STOPS: dict[tuple[str, str], str] = {
    ("microcosm.build.uk_runtime.graph_kernels", "_FixtureTransformResolver"): (
        "resolves the hermetic H2 fixture's transform for the node's stage, "
        "which _fixture_implementations builds and which is the stage's own "
        "transform: the stage rule holds what each transform computes "
        "through, from where graph_kernels builds it, and what the "
        "PolicyEngineUKEngine it builds and injects into the engine stages "
        "computes through for them, from the methods they call on it (its "
        "second root, _ENGINE_CLASS; microcosm#931 ruling 5)"
    ),
    ("microcosm.graph.codecs", "load_source"): (
        "decodes a declared source into a frame. The create kernel calls it "
        "only where no root transform is bound, the hermetic registry's "
        "data-only path, which loads the captured root tables of the H2 "
        "fixture. The spine build installs the root's transform, and H2 "
        "parity binds it too (fixture_stage_plan_inputs), so neither takes "
        "that path (checked). Hashing microcosm.graph.codecs, and the content "
        "store it names, would re-key the spine root, and with it every spine "
        "node and every node downstream of the spine, on edits to code no "
        "build runs; microcosm-graph's codec tests hold what it decodes "
        "(microcosm#931 ruling 8)"
    ),
    ("microcosm.build.uk_runtime.spi_spine", "uk_spi_support_mass_change_reason"): (
        "_minimal_frame rebuilds the SPI support allocation's mass record "
        "through it for the hmrc_spi_income_spine stage alone, inside the "
        "branch on that stage's name, and that stage's node hashes everything "
        "it computes through; the spine gates, which rebuild their frame "
        "through _minimal_frame too, name no stage"
    ),
    ("microcosm.build.check_registry", "check_bindings"): (
        "hands a run the bindings of its country's checks, by check name. The "
        "bound spine builds a battery run through it only for the "
        "checkpoint's gate digests, which read the manifest, and the run "
        "reads the bindings only to refuse a parameter a binding does not "
        "declare. The rule follows the kernels that evaluate checks through "
        "it past it, into the code a UK call runs (_UK_REGISTRY_CALLS; "
        "microcosm#931 ruling 6): each gate battery phase into what the "
        "checks it declares compute through (_GATE_BATTERY_KERNELS), and the "
        "national gates into the UK bindings' whole reach "
        "(_WHOLE_REGISTRY_KERNELS)"
    ),
}
#: The check registry: every kernel's walk stops there (``_KERNEL_STOPS``) but
#: the walks of the kernels that evaluate checks through it.
_GATE_REGISTRY = ("microcosm.build.check_registry", "check_bindings")
#: What a UK call of the check registry runs: its ``country == "uk"`` branch
#: returns ``_selected(_uk_bindings(), country, checks)``
#: (test_the_battery_model_reads_the_declared_dispatch checks the shape).
_UK_REGISTRY_CALLS = (
    ("microcosm.build.check_registry", "_uk_bindings"),
    ("microcosm.build.check_registry", "_selected"),
)
#: The UK bindings, one per check name: a battery phase follows only the
#: bindings of the checks it declares (``_registry_bindings``), the national
#: gates the whole table.
_UK_BINDINGS_TABLE = (
    "microcosm.build.uk_runtime.battery_bindings",
    "UK_CHECK_BINDINGS",
)
#: The gate batteries' kernels, each with its battery (``_gate_batteries``).
#: A battery's phases run one kernel's code, whose hash they share, and each
#: evaluates the gates its manifest declares for it. The rule holds each phase
#: to what it computes through (``_battery_phase_walk``): its key, that hash
#: with the phase's own code, which its node carries as ``<phase>_code``,
#: covers it and carries nothing only another phase computes through, so no
#: other phase's own key re-keys on an edit only one phase computes through.
#: Key chaining still re-keys another phase where a node upstream of it hashes
#: the edited module: a stage before the assembled gate, for a module only
#: the transferred phase computes through, or a spine, target, population or
#: solve kernel before the preflight and the solve, for one only the terminal
#: phase does (microcosm#931 ruling 6;
#: test_each_gate_battery_phase_keys_on_its_own_reach).
_GATE_BATTERY_KERNELS: dict[str, str] = {
    "uk.spine-gates@1": "spine",
    "uk.full-gates.preflight@1": "full",
    "uk.full-gates@1": "full",
}
#: Kernels that can evaluate any gate the registry binds, each with why. The
#: rule walks them past the registry's stop, so their keys bind everything
#: its bindings compute through (microcosm#931 ruling 6).
_WHOLE_REGISTRY_KERNELS: dict[str, str] = {
    "uk.full.national-gates@1": (
        "evaluates one part of the check file, which its node's gate_part "
        "parameter names, so no phase of its can be keyed on another's code; "
        "it hashes every module the UK bindings compute through "
        "(battery_bindings.UK_GATE_REGISTRY_MODULES)"
    ),
}
#: The stage-health dispatcher, which runs the one receipt check a stage
#: receipt check's binding names (``UKStageReceiptBinding.check``), each in its
#: own ``if check == ...`` branch. A battery phase follows only the branches of
#: the receipt checks it declares, and what the dispatcher runs outside them
#: (test_the_battery_model_reads_the_declared_dispatch checks the shape).
_STAGE_HEALTH_DISPATCH = (
    "microcosm.build.uk_runtime.stage_health",
    "uk_stage_health_gate",
)
#: Functions that hand a battery's phases evidence artifacts as one literal
#: mapping by artifact name, each with why a phase computes through an entry
#: only where one of its declared gates reads that artifact
#: (``_artifacts_read``).
_EVIDENCE_ARTIFACT_TABLES: dict[tuple[str, str], str] = {
    ("microcosm.build.uk_runtime.graph_evidence", "uk_spine_gate_artifacts"): (
        "hands every spine phase, and the calibrated gates' context, the rules "
        "engine and two frame-only enum domains. An enum gate reads only the "
        "domain its one declared column names, so the CGT asset type domain, "
        "which only a transferred-phase gate checks, is the transferred "
        "phase's alone, and the ONS household type domain the assembled "
        "phase's. The rules engine entry names no first-party definition: it "
        "is the engine the kernel is built with, whose methods a phase's gates "
        "call the walk follows from its class (_BATTERY_ENGINES)"
    ),
}
#: Artifacts a gate's evaluator reads beyond those its binding declares
#: (``required_artifacts``), by gate: what it reads, from an entry's
#: parameters, and why.
_UNDECLARED_ARTIFACT_READS: dict[str, tuple[Callable, str]] = {
    "uk_enum_domain": (
        lambda parameters: frozenset(
            {f"{tuple(parameters['columns'])[0]}_enum_domain", "rules_engine"}
        ),
        "battery_bindings._evaluate_enum_domain reads the domain its one "
        "declared column names, and resolves it from the rules engine where "
        "that artifact is absent",
    ),
}
#: The rule over the UK's tables (test_support.microcosm_build.
#: derived_binding_rule, whose controls are in
#: tests/engine_free/shared/test_derived_binding_rule.py). The lazy exports it
#: follows are the first-party packages' (``LAZY_EXPORT_TABLES`` there).
_RULE = BindingRule(
    RuleTables(
        core_modules=_CORE_MODULES,
        refusal_only=_REFUSAL_ONLY_HELPERS,
        stops=_KERNEL_STOPS,
        declaration_modules=_DECLARATION_MODULES,
    )
)
# The shared machinery and the rule's methods, under the names the UK code
# below uses.
_Walk = Walk
_KernelWalk = KernelWalk
_KeyedWalk = KeyedWalk
_module_definitions = module_definitions
_class_named = class_named
_merged = merged
_hashed_by = hashed_by
_hashed_modules = hashed_modules
_resolve = _RULE.resolve
_named = _RULE.named
_helper_kind = _RULE.helper_kind
_walk = _RULE.walk
_helper_walk = _RULE.helper_walk
_helper_reach = _RULE.helper_reach
_kernel_classes = _RULE.kernel_classes
_kernel_body = _RULE.kernel_body
_kernel_walk = _RULE.kernel_walk
_engine_methods = _RULE.engine_methods
_engine_roots = _RULE.engine_roots
_engine_seeds = _RULE.engine_seeds
_engine_methods_beyond = _RULE.engine_methods_beyond
_engine_reach = _RULE.engine_reach


#: The class of the engine the builds inject into the stages that compute
#: through the engine, the second root of their walk (microcosm#931 ruling 5):
#: graph_kernels' hermetic H2 builder and the spine build both construct it
#: (test_the_engine_root_is_the_engine_the_builds_inject).
_ENGINE_CLASS = ("microcosm.frame.adapters.policyengine_uk", "PolicyEngineUKEngine")


def _engine_class() -> type:
    return _class_named(_ENGINE_CLASS)


def _stage_transforms() -> dict[str, tuple[str, str]]:
    """Each spine stage's transform, as graph_kernels builds it for the
    hermetic registry and the legacy plan: ``(module, name)``."""

    import ast

    from microcosm.build.uk_runtime import graph_kernels

    tree = ast.parse(Path(graph_kernels.__file__).read_text(encoding="utf-8"))
    package = graph_kernels.__name__.rpartition(".")[0]
    transforms = {}
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.name not in {
            "_fixture_implementations",
            "fixture_stage_plan_inputs",
        }:
            continue
        local = {
            alias.asname or alias.name: (f"{package}.{sub.module}", alias.name)
            for sub in ast.walk(function)
            if isinstance(sub, ast.ImportFrom) and sub.level == 1
            for alias in sub.names
        }
        built = []
        for sub in ast.walk(function):
            if isinstance(sub, ast.Dict):
                built.extend(zip(sub.keys, sub.values, strict=True))
            elif isinstance(sub, ast.Assign) and isinstance(
                sub.targets[0], ast.Subscript
            ):
                built.append((sub.targets[0].slice, sub.value))
        for key, value in built:
            if (
                isinstance(key, ast.Constant)
                and isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id in local
            ):
                transforms[key.value] = _resolve(*local[value.func.id], _HELPER_SCOPE)
    return transforms


@functools.cache
def _transform_walks() -> MappingProxyType:
    """The walk from each spine stage's transform (``_helper_walk``)."""

    from microcosm.build.uk_runtime import graph_kernels

    walks = {}
    for stage, transform in sorted(_stage_transforms().items()):
        assert transform[0] == graph_kernels._stage_module(stage).__name__, stage
        walks[stage] = _helper_walk(transform)
    return MappingProxyType(walks)


@functools.cache
def _engine_root_walks() -> MappingProxyType:
    """Each engine stage's second walk (``_engine_reach``): from the methods
    of the injected engine its transform's walk names, and those the engine
    walk's own reach names, to a fixed point."""

    engine_class = _engine_class()
    walks = _transform_walks()
    return MappingProxyType(
        {
            stage: _engine_reach(engine_class, walks[stage])
            for stage in sorted(_engine_stages())
        }
    )


@functools.cache
def _stage_walks() -> dict[str, tuple[str, frozenset[str], tuple]]:
    """Each spine stage's node id, the modules its node hashes, and what it
    computes through: the walk from its transform and, for a stage that
    calls the engine, the walk from the engine methods it calls
    (``_engine_root_walks``)."""

    from microcosm.build.uk_runtime import graph_kernels

    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    roots = _engine_root_walks()
    walks = {}
    for stage, walk in _transform_walks().items():
        # The root stage's node is the CREATE kernel.
        node = graph.node("create_uk_frs" if stage == "frs_spine" else stage)
        hashed = frozenset(
            hashed_module_names(registry.get(node.kernel), graph_kernels)
        )
        if stage in roots:
            walk = _merged(walk, roots[stage])
        walks[stage] = (node.id, hashed, walk)
    return walks


def test_every_stage_hashes_each_helper_its_transform_computes_through() -> None:
    """A stage's hash names every module holding code its transform can run
    to compute a value, so an edit to any of them re-keys the stage instead
    of replaying a stale output (microcosm#931).

    The rule starts at the transform graph_kernels builds for the stage and
    follows every definition it names, annotations included (an injected
    contract or table is called through them), into the module defining it,
    in any first-party package. It does not follow a listed refusal-only
    check, a stage declaration or a listed core module every node runs
    through, and stops at a single string, a column-name function or a record
    (see ``_helper_kind``), whose module the next test accounts for. Anything
    else is a value, a collection of strings and a number included, and
    needs its module bound. The rule starts at the transform, not at the
    kernel that runs it: the kernel's code, in graph_kernels, which every
    stage hashes, builds every stage's transform for the hermetic registry,
    so following it would bind every helper into every stage. For a stage
    that calls the engine it also starts at the methods the stage calls on
    the engine the builds inject (``_engine_root_walks``).

    What the rule cannot see: a call through any other object whose class
    the code never names, a name looked up by a computed string, and data
    files read by path.
    """
    from microcosm.build.uk_runtime import graph_kernels

    walks = _stage_walks()
    assert set(walks) == set(graph_kernels._STAGE_MODULES)
    unhashed = {
        stage: sorted(set(walk.reach) - hashed)
        for stage, (_, hashed, walk) in walks.items()
        if set(walk.reach) - hashed
    }
    assert not unhashed, unhashed


def test_every_name_a_stage_reads_is_hashed_with_it_upstream_or_listed() -> None:
    """Where the rule stops at a name, the name's module is hashed by the
    stage's node or by a node upstream of it, whose key the stage's key
    chains on, or the name is listed in ``_STAGE_UNBOUND_NAMES`` with its
    reason; the table lists nothing else (microcosm#931)."""
    from microcosm.build.uk_runtime import graph_kernels
    from microcosm.graph.decl import compile_graph

    graph = uk_spine_graph()
    compiled = compile_graph(graph)
    walks = _stage_walks()
    hashed_by_node = {node_id: hashed for node_id, hashed, _ in walks.values()}
    registry = uk_registry(graph=graph)
    for node in graph.nodes:
        if node.id not in hashed_by_node:
            hashed_by_node[node.id] = frozenset(
                hashed_module_names(registry.get(node.kernel), graph_kernels)
            )

    def upstream(node_id: str) -> set[str]:
        seen, pending = set(), list(compiled.predecessors[node_id])
        while pending:
            item = pending.pop()
            if item not in seen:
                seen.add(item)
                pending.extend(compiled.predecessors[item])
        return seen

    unlisted: dict[tuple[str, str], list[str]] = {}
    for stage, (node_id, hashed, walk) in walks.items():
        covered = set(hashed).union(
            *(hashed_by_node[item] for item in upstream(node_id))
        )
        for module, name in walk.stops:
            if module not in covered:
                unlisted.setdefault((module, name), []).append(stage)
    assert set(unlisted) == set(_STAGE_UNBOUND_NAMES), sorted(
        set(unlisted) ^ set(_STAGE_UNBOUND_NAMES)
    )
    # The source household column's reason. geographic_expand declares it by
    # its literal name, in its outputs and its graph cell, and its transform
    # refuses other outputs (test_uk_geographic_expand). Every stage after it
    # that reads the name is given the column, and the one before it neither
    # the column nor a copy column, counting before the copies; a stage after
    # it that counts before the copies is held to the clone index too
    # (test_clone_lineage_reaches_every_stage_counting_before_the_copies).
    from microcosm.build.uk_runtime.geographic_expand import (
        GEOGRAPHIC_EXPAND_STAGE_NAME,
        UK_GEOGRAPHIC_EXPAND_OUTPUT_COLUMNS,
    )
    from microcosm.build.uk_runtime.household_lineage import UK_COPY_LINEAGE
    from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN

    spec = load_country_spec("uk")
    assert spec.sources is not None
    declared = spec.sources.stage_map()
    roster = [stage.stage for stage in spec.sources.stages]
    clones = roster.index(GEOGRAPHIC_EXPAND_STAGE_NAME)
    assert declared[GEOGRAPHIC_EXPAND_STAGE_NAME].outputs == (
        UK_GEOGRAPHIC_EXPAND_OUTPUT_COLUMNS
    )
    assert SOURCE_HOUSEHOLD_ID_COLUMN in UK_GEOGRAPHIC_EXPAND_OUTPUT_COLUMNS
    assert ("household", SOURCE_HOUSEHOLD_ID_COLUMN) in {
        (owned.entity, owned.column)
        for owned in graph.node(f"{GEOGRAPHIC_EXPAND_STAGE_NAME}.owned").outputs
    }
    copy_columns = set(UK_COPY_LINEAGE.copy_columns)
    readers = unlisted[("microcosm.frame.concepts", "SOURCE_HOUSEHOLD_ID_COLUMN")]
    # In roster order. frs_council_tax counts its bill provenance's source
    # households before the copies through the receipts' reader (microcosm#931).
    before = sorted(
        (stage for stage in readers if roster.index(stage) < clones),
        key=roster.index,
    )
    assert before == ["frs_council_tax", "frs_annual_income_spells"]
    for stage in readers:
        read = _household_inputs(graph.node(walks[stage][0]))
        if roster.index(stage) > clones:
            assert SOURCE_HOUSEHOLD_ID_COLUMN in read, stage
        elif stage in before:
            assert not read & ({SOURCE_HOUSEHOLD_ID_COLUMN} | copy_columns), stage
            assert _counts_before_copies(walks[stage][2]), stage
    # The geography key's name is the geographic_clones leaf's, which
    # geographic_identity hashes as a counting stage, so the stage reads it
    # bound; the dense line's atomic_area_support re-exports it, and the stage
    # reaches nothing of that module.
    from microcosm.build.uk_runtime import atomic_area_support, geographic_clones
    from microcosm.build.uk_runtime.geographic_identity import (
        GEOGRAPHIC_IDENTITY_STAGE_NAME,
        UK_GEOGRAPHIC_IDENTITY_OUTPUT_COLUMNS,
    )

    key = geographic_clones.GEOGRAPHY_HOUSEHOLD_KEY_COLUMN
    assert atomic_area_support.IDENTITY_COLUMN is key
    assert UK_GEOGRAPHIC_IDENTITY_OUTPUT_COLUMNS == (key,)
    assert declared[GEOGRAPHIC_IDENTITY_STAGE_NAME].outputs == (key,)
    identity_node, identity_hashed, identity_walk = walks[
        GEOGRAPHIC_IDENTITY_STAGE_NAME
    ]
    assert geographic_clones.__name__ in identity_hashed
    assert (
        geographic_clones.__name__,
        "GEOGRAPHY_HOUSEHOLD_KEY_COLUMN",
    ) in identity_walk.stops
    assert atomic_area_support.__name__ not in identity_walk.reach
    assert not any(
        module == atomic_area_support.__name__ for module, _ in identity_walk.stops
    )
    assert [
        (owned.entity, owned.column) for owned in graph.node(identity_node).outputs
    ] == [("household", key)]


def _household_inputs(node) -> set[str]:
    """The household columns a node is given."""

    return {
        column
        for slice_ in node.inputs
        if slice_.entity == "household"
        for column in slice_.columns
    }


def test_clone_lineage_reaches_every_stage_counting_before_the_copies() -> None:
    """A stage after geographic_expand that counts its receipts' support
    before the copies is given each household's true source and its
    geographic clone index (microcosm#931). The shared reader counts by the
    source column wherever the frame carries it and refuses the clone index
    without it, but a node given neither counts every clone as a source of
    its own, and the source column's check passes such a stage: this rule
    catches it. frs_take_up, frs_person_draws and property_purchases are
    among the stages it holds, so it is not vacuous."""

    from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
    from microcosm.build.uk_runtime.geographic_expand import (
        GEOGRAPHIC_EXPAND_STAGE_NAME,
    )
    from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN

    graph = uk_spine_graph()
    walks = _stage_walks()
    roster = [stage.stage for stage in load_country_spec("uk").sources.stages]
    after = roster[roster.index(GEOGRAPHIC_EXPAND_STAGE_NAME) + 1 :]
    counting = [stage for stage in after if _counts_before_copies(walks[stage][2])]
    assert {"frs_take_up", "frs_person_draws", "property_purchases"} <= set(counting)
    lineage = {SOURCE_HOUSEHOLD_ID_COLUMN, ladder_clone_index_column("household")}
    unread = {
        stage: sorted(lineage - _household_inputs(graph.node(walks[stage][0])))
        for stage in counting
    }
    assert not any(unread.values()), unread


def test_every_stage_that_folds_geographic_clones_reads_the_clone_index() -> None:
    """A stage whose fits fold each survey record's geographic clones onto
    its lowest-id clone (``household_lineage.fold_geographic_clones``) is
    given the household clone index the fold's key reads: a node given none
    folds nothing, so its fits would count each clone as a record of its own
    (microcosm#931). property_components declares it too, so that a check of
    the stage can read its frame's clone count."""

    from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column

    graph = uk_spine_graph()
    walks = _stage_walks()
    lineage = "microcosm.build.uk_runtime.household_lineage"
    folds = {"fold_geographic_clones", "collapse_geographic_clones"}
    folding = sorted(
        stage
        for stage, (_, _, walk) in walks.items()
        if folds & set(walk.reach.get(lineage, ()))
    )
    assert {"spi_employment_shell", "spi_housing_shell", "uc_capital_coherence"} <= (
        set(folding)
    )
    clone_index = ladder_clone_index_column("household")
    unread = [
        stage
        for stage in (*folding, "property_components")
        if clone_index not in _household_inputs(graph.node(walks[stage][0]))
    ]
    assert not unread, unread


def test_the_raw_tab_readers_and_the_draws_read_nothing_the_other_writes() -> None:
    """frs_hmrc_spine_leaves and frs_annual_income_spells moved ahead of
    frs_take_up, frs_person_draws and frs_household_draws, with the
    geographic clones between them (microcosm#931). The move changes no value:
    neither group reads a column the other writes, they write no column in
    common, and none of them sets weights."""

    graph = uk_spine_graph()
    moved = ("frs_hmrc_spine_leaves", "frs_annual_income_spells")
    draws = ("frs_take_up", "frs_person_draws", "frs_household_draws")

    def reads(stages: tuple[str, ...]) -> set[tuple[str, str]]:
        return {
            (slice_.entity, column)
            for stage in stages
            for slice_ in graph.node(stage).inputs
            for column in slice_.columns
        }

    def writes(stages: tuple[str, ...]) -> set[tuple[str, str]]:
        return {
            (owned.entity, owned.column)
            for stage in stages
            for owned in graph.node(stage).outputs
        }

    assert writes(moved) and writes(draws)
    assert not reads(moved) & writes(draws)
    assert not reads(draws) & writes(moved)
    assert not writes(moved) & writes(draws)
    for stage in (*moved, *draws):
        node = graph.node(stage)
        assert node.structural is StructuralDelta.NONE, stage
        assert node.weights is None, stage
    order = [node.id for node in graph.nodes]
    assert max(map(order.index, moved)) < order.index("geographic_expand")
    assert order.index("geographic_identity") < min(map(order.index, draws))


def _counts_before_copies(walk: _Walk) -> set[tuple[str, str]]:
    """The definitions a walk reaches that count sources before the copies:
    each passes ``before_copies=True`` to a lineage reader, which then counts
    a household as its own source where the frame carries neither the source
    column nor a copy column."""

    import ast

    found = set()
    for module, names in walk.reach.items():
        definitions = _module_definitions(module, _HELPER_SCOPE).definitions
        for name in names:
            if any(
                isinstance(sub, ast.keyword)
                and sub.arg == "before_copies"
                and isinstance(sub.value, ast.Constant)
                and sub.value.value is True
                for sub in ast.walk(definitions[name])
            ):
                found.add((module, name))
    return found


def test_the_core_modules_are_on_every_nodes_path() -> None:
    """Each listed core module is on every node's path, as its reason says,
    and is no stage's own helper (microcosm#931). The walk from run_graph,
    which keys, runs and patches every node, meets each. The core modules a
    stage's transform meets are the Frame's, all three or none, so the table
    exempts no module that only some stages compute through; no stage's
    transform meets the executor or a key module, whose reasons rest on their
    running every node from outside it. The key module's reason holds too:
    every spine stage kernel declares SeedSource.NONE."""
    from microcosm.graph import SeedSource

    off_path = _RULE.core_modules_off_run_graph_path()
    assert not off_path, off_path
    frame = {
        module for module in _CORE_MODULES if module.startswith("microcosm.frame.")
    }
    walks = _stage_walks()
    met = {stage: walk.core for stage, (_, _, walk) in walks.items()}
    assert set().union(*met.values()) == frame
    uneven = {
        stage: sorted(core) for stage, core in met.items() if core and core != frame
    }
    assert not uneven, uneven
    graph = uk_spine_graph()
    registry = uk_registry(graph=graph)
    for stage, (node_id, _, _) in walks.items():
        kernel = registry.get(graph.node(node_id).kernel)
        # The WAS stage's area home values draw their keyed uniforms through
        # microcosm.graph.randomness, whose contract asks a kernel drawing
        # through it to declare SeedSource.KEYED. Every spine stage kernel,
        # the WAS stage's included, declares NONE through the one stage
        # kernel class, as María ruled on 9 Nov for the retired
        # regional_home_values (microcosm#931 ruling 7): the stream is a stage
        # parameter, which the stage's contract hash covers, and it reads no
        # generator the executor seeds (C-43).
        assert kernel.capabilities.seed_source is SeedSource.NONE, stage


def test_the_refusal_only_helpers_return_and_write_nothing() -> None:
    violations = _RULE.refusal_only_violations()
    assert not violations, violations


@functools.cache
def _uk_graph_kernels() -> MappingProxyType:
    """Every kernel the UK registries register, by ref: the spine's (the
    hermetic registry, whose stage kernels the production spine also uses)
    with its gate battery, the full build's, its gate batteries and terminal,
    household land and inspection kernels, and the national
    line's."""

    from microcosm.build.uk_runtime.graph_build import register_uk_full_kernels
    from microcosm.build.uk_runtime.graph_evidence import register_spine_gate_kernel
    from microcosm.build.uk_runtime.graph_national import register_uk_national_kernels
    from microcosm.build.uk_runtime.graph_terminal import (
        register_uk_full_gate_kernels,
        register_uk_terminal_kernels,
    )
    from microcosm.build.uk_runtime.household_land_leaf import (
        register_uk_household_land_kernel,
    )
    from microcosm.build.uk_runtime.inspection_export import (
        register_uk_inspection_export_kernel,
    )
    from microcosm.build.uk_runtime.purchase_report_leaf import (
        register_uk_purchase_report_kernel,
    )

    registry = uk_registry(graph=uk_spine_graph())
    register_spine_gate_kernel(
        registry,
        spec=load_country_spec("uk"),
        engine=object(),
        engine_identity="declaration-only",
    )
    register_uk_full_kernels(registry)
    register_uk_full_gate_kernels(
        registry, coverage_engine=object(), engine_identity="declaration-only"
    )
    register_uk_terminal_kernels(registry)
    register_uk_household_land_kernel(registry)
    register_uk_purchase_report_kernel(registry)
    register_uk_inspection_export_kernel(registry)
    register_uk_national_kernels(registry, resolver_factory=None)
    return MappingProxyType({ref: registry.get(ref) for ref in registry.refs()})


@functools.cache
def _registry_bindings() -> MappingProxyType:
    """Each check the UK bindings bind, to the module and the expression of
    its binding, read from the literal tuple ``UK_CHECK_BINDINGS``: each
    binding a call that names its check in a literal ``name``, and the stage
    receipt checks one starred generator over ``UK_STAGE_RECEIPT_CHECKS``,
    whose call names each ``uk_stage_<check>``."""
    import ast

    from microcosm.build.uk_runtime.battery_bindings import UK_STAGE_RECEIPT_CHECKS

    module, name = _UK_BINDINGS_TABLE
    value = _module_definitions(module, _HELPER_SCOPE).definitions[name].value
    assert isinstance(value, ast.Tuple), _UK_BINDINGS_TABLE
    found: dict[str, tuple[str, object]] = {}
    for item in value.elts:
        if isinstance(item, ast.Starred):
            generator = item.value
            assert isinstance(generator, ast.GeneratorExp), ast.unparse(item)
            (loop,) = generator.generators
            assert ast.unparse(loop.iter) == "UK_STAGE_RECEIPT_CHECKS"
            assert isinstance(generator.elt, ast.Call), ast.unparse(item)
            for check in UK_STAGE_RECEIPT_CHECKS:
                assert f"uk_stage_{check}" not in found, check
                found[f"uk_stage_{check}"] = (module, generator.elt)
            continue
        assert isinstance(item, ast.Call), ast.unparse(item)
        (named,) = [keyword.value for keyword in item.keywords if keyword.arg == "name"]
        assert isinstance(named, ast.Constant), ast.unparse(item)
        assert named.value not in found, named.value
        found[named.value] = (module, item)
    return MappingProxyType(found)


@functools.cache
def _live_bindings() -> Mapping:
    """The UK bindings as the registry hands them to a UK run."""
    from microcosm.build.check_registry import check_bindings

    return check_bindings("uk")


def _checked_name(statement) -> str | None:
    """The check an ``if check == "<name>":`` statement with no ``else`` runs,
    or None."""
    import ast

    test = getattr(statement, "test", None)
    if (
        isinstance(statement, ast.If)
        and not statement.orelse
        and isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "check"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and isinstance(test.comparators[0], ast.Constant)
        and isinstance(test.comparators[0].value, str)
    ):
        return test.comparators[0].value
    return None


@functools.cache
def _stage_health_dispatch() -> tuple[MappingProxyType, tuple]:
    """The stage-health dispatcher's branches, by the check each runs, and its
    statements outside them (``_STAGE_HEALTH_DISPATCH``)."""

    module, name = _STAGE_HEALTH_DISPATCH
    node = _module_definitions(module, _HELPER_SCOPE).definitions[name]
    branches: dict[str, tuple] = {}
    common = []
    for statement in node.body:
        check = _checked_name(statement)
        if check is None:
            common.append(statement)
        else:
            assert check not in branches, check
            branches[check] = tuple(statement.body)
    return MappingProxyType(branches), tuple(common)


def _phase_test(test) -> str | None:
    """The phase an ``if`` test ``phase == "<name>"`` selects, or None."""
    import ast

    if (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "phase"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and isinstance(test.comparators[0], ast.Constant)
        and isinstance(test.comparators[0].value, str)
    ):
        return test.comparators[0].value
    return None


def _phase_branch(statement, phase: str):
    """``statement`` as it runs for ``phase``: each ``if phase == "<name>"``
    keeps only the branch ``phase`` takes, down its ``elif`` chain."""
    import ast
    import copy

    class _Prune(ast.NodeTransformer):
        def visit_If(self, node):
            selected = _phase_test(node.test)
            if selected is None:
                self.generic_visit(node)
                return node
            kept = []
            for item in node.body if selected == phase else node.orelse:
                visited = self.visit(item)
                kept.extend(visited if isinstance(visited, list) else [visited])
            return kept or [ast.Pass()]

    return _Prune().visit(copy.deepcopy(statement))


@functools.cache
def _artifact_table(table: tuple[str, str]) -> MappingProxyType:
    """An evidence-artifact table's entries (``_EVIDENCE_ARTIFACT_TABLES``):
    each artifact's name to the expression of its value. The function returns
    one literal mapping with string keys, after at most a docstring."""
    import ast

    module, name = table
    node = _module_definitions(module, _HELPER_SCOPE).definitions[name]
    body = [
        statement
        for statement in node.body
        if not (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
        )
    ]
    assert len(body) == 1 and isinstance(body[0], ast.Return), table
    mapping = body[0].value
    assert isinstance(mapping, ast.Dict), table
    entries = {}
    for key, value in zip(mapping.keys, mapping.values, strict=True):
        assert isinstance(key, ast.Constant) and isinstance(key.value, str), table
        entries[key.value] = value
    return MappingProxyType(entries)


def _artifacts_read(entry) -> frozenset[str]:
    """The evidence artifacts a gate entry reads: those its binding declares
    for its parameters (``required_artifacts``, an absent one of which makes
    it ``evidence_absent``), and those its evaluator reads beyond them
    (``_UNDECLARED_ARTIFACT_READS``)."""
    read = set(_live_bindings()[entry.gate].required_artifacts(entry.parameters))
    if entry.gate in _UNDECLARED_ARTIFACT_READS:
        read |= _UNDECLARED_ARTIFACT_READS[entry.gate][0](entry.parameters)
    return frozenset(read)


def _battery_phase_walk(
    kernel_class: type,
    gates,
    phase: str,
    engine: tuple[tuple[str, str], frozenset[str]] | None = None,
) -> _KernelWalk:
    """What one phase of a gate battery computes through (microcosm#931
    ruling 6): the kernel rule's walk from what the kernel runs, each ``if
    phase == ...`` taking the branch ``phase`` takes (``_phase_branch``), and
    from the binding of each gate the manifest ``gates`` declares at a stage
    whose step is ``phase`` (``spine.transferred`` and ``national.end`` are
    the ``transferred`` and ``end`` steps; ``_registry_bindings``), and from
    the code a UK call of the registry runs (``_UK_REGISTRY_CALLS``) up to
    the bindings table, the registry's stop aside. An entry the manifest
    excuses as not applicable, or whose check has no binding, evaluates
    nothing. The stage-health dispatcher is followed only into the branches
    of the receipt checks the phase declares (``_STAGE_HEALTH_DISPATCH``),
    and an evidence-artifact table the
    walk meets only into the entries the phase's gates read
    (``_EVIDENCE_ARTIFACT_TABLES``, ``_artifacts_read``). ``engine`` is the
    class the battery's kernel is built with and the artifacts that hand it
    to the gates (``_BATTERY_ENGINES``): where the phase's gates read one,
    the engine's walk from the methods the phase's reach names joins the
    phase's, to a fixed point, as for an engine stage (``_engine_reach``).
    ``met`` holds the listed kernel stops it meets."""

    entries = [
        entry
        for entry in gates.gates
        if entry.phase.rpartition(".")[2] == phase and entry.not_applicable is None
    ]
    roots = {(cls.__module__, cls.__name__) for cls in _kernel_classes(kernel_class)}
    seeds = [
        (found, (cls.__module__, f"{cls.__name__}.{name}"))
        for cls, statement, name in _kernel_body(kernel_class)
        for found in _named(
            cls.__module__, _phase_branch(statement, phase), _HELPER_SCOPE
        )
    ]
    bindings = _registry_bindings()
    # A gate with no binding evaluates nothing: its entry is evidence_absent.
    for gate in sorted({entry.gate for entry in entries} & set(bindings)):
        module, value = bindings[gate]
        seeds.extend(
            (found, (module, f"{_UK_BINDINGS_TABLE[1]}[{gate!r}]"))
            for found in _named(module, value, _HELPER_SCOPE)
        )
    for call in _UK_REGISTRY_CALLS:
        roots.add(call)
        seeds.extend(
            (found, call)
            for found in _named(
                call[0],
                _module_definitions(call[0], _HELPER_SCOPE).definitions[call[1]],
                _HELPER_SCOPE,
            )
        )
    from microcosm.build.uk_runtime.battery_bindings import UKStageReceiptBinding

    live = _live_bindings()
    checks = sorted(
        {
            binding.check
            for entry in entries
            if isinstance(binding := live.get(entry.gate), UKStageReceiptBinding)
        }
    )
    if checks:
        branches, common = _stage_health_dispatch()
        roots.add(_STAGE_HEALTH_DISPATCH)
        seeds.extend(
            (found, _STAGE_HEALTH_DISPATCH)
            for statement in (
                *common,
                *(item for check in checks for item in branches.get(check, ())),
            )
            for found in _named(_STAGE_HEALTH_DISPATCH[0], statement, _HELPER_SCOPE)
        )
    read = frozenset().union(*map(_artifacts_read, entries))
    halts = {
        **_KERNEL_STOPS,
        _UK_BINDINGS_TABLE: "the declared checks' bindings, seeded above",
        _STAGE_HEALTH_DISPATCH: "the stage-health dispatch",
        **_EVIDENCE_ARTIFACT_TABLES,
    }
    # A phase whose gates read the engine the kernel hands them computes
    # through the methods they call on it.
    handed = (
        _class_named(engine[0]) if engine is not None and read & engine[1] else None
    )
    methods: frozenset[str] = frozenset()
    followed: set[tuple[str, str]] = set()
    while True:
        walk, met, core_names = _walk(roots, seeds, _HELPER_SCOPE, halts=halts)
        tables = (set(_EVIDENCE_ARTIFACT_TABLES) & set(met)) - followed
        more = (
            methods | _engine_methods_beyond(handed, walk)
            if handed is not None
            else methods
        )
        if not tables and more == methods:
            break
        if more != methods:
            roots |= _engine_roots(handed)
            seeds.extend(_engine_seeds(handed, more))
            methods = more
        for table in sorted(tables):
            roots.add(table)
            seeds.extend(
                (found, table)
                for artifact, value in _artifact_table(table).items()
                if artifact in read
                for found in _named(table[0], value, _HELPER_SCOPE)
            )
        followed |= tables
    return _KernelWalk(
        walk.reach,
        walk.stops,
        walk.core,
        {item: namers for item, namers in met.items() if item in _KERNEL_STOPS},
        core_names,
    )


@functools.cache
def _uk_registry_reach() -> _Walk:
    """What a UK call of the check registry computes through: the code it
    runs (``_UK_REGISTRY_CALLS``) and every UK binding's reach."""

    reach = _helper_walk(_UK_REGISTRY_CALLS[0])
    for call in _UK_REGISTRY_CALLS[1:]:
        reach = _merged(reach, _helper_walk(call))
    return reach


def _whole_registry_walk(kernel_class: type) -> _KernelWalk:
    """What a kernel that can evaluate any UK check computes through
    (``_WHOLE_REGISTRY_KERNELS``; microcosm#931 ruling 6): the kernel rule's
    walk from what the kernel runs, and past the check registry's stop from
    the code a UK call of it runs (``_UK_REGISTRY_CALLS``), which names the
    whole UK bindings table. The registry's branches for the other countries
    are not followed: a UK run never takes them."""

    roots = {(cls.__module__, cls.__name__) for cls in _kernel_classes(kernel_class)}
    seeds = [
        (found, (cls.__module__, f"{cls.__name__}.{name}"))
        for cls, statement, name in _kernel_body(kernel_class)
        for found in _named(cls.__module__, statement, _HELPER_SCOPE)
    ]
    for call in _UK_REGISTRY_CALLS:
        roots.add(call)
        seeds.extend(
            (found, call)
            for found in _named(
                call[0],
                _module_definitions(call[0], _HELPER_SCOPE).definitions[call[1]],
                _HELPER_SCOPE,
            )
        )
    walk, met, core_names = _walk(roots, seeds, _HELPER_SCOPE, halts=_KERNEL_STOPS)
    return _KernelWalk(walk.reach, walk.stops, walk.core, met, core_names)


#: The engine each gate battery's kernel is built with, and the evidence
#: artifacts through which its run hands that engine to the gates, by
#: battery. The spine gates hand the rules engine the spine build injects
#: (spine_build._rules_engine) as ``rules_engine`` (uk_spine_gate_artifacts).
#: The full build's preflight and calibrated gates hand the coverage engine
#: the driver builds them with as ``coverage_engine``, and the gate context
#: hands it on as ``rules_engine`` (full_gates.build_full_gate_context). A
#: phase whose gates read one computes through the methods they call on the
#: engine, which the walk follows from its class (``_battery_phase_walk``),
#: as the engine stages' walks follow the engine they call (microcosm#931
#: ruling 5; test_each_gate_battery_walks_the_engine_its_build_hands_it).
_BATTERY_ENGINES: dict[str, tuple[tuple[str, str], frozenset[str]]] = {
    "spine": (_ENGINE_CLASS, frozenset({"rules_engine"})),
    "full": (
        (
            "microcosm.build.uk_runtime.release_input_coverage",
            "PolicyEngineUKCoverageEngine",
        ),
        frozenset({"coverage_engine", "rules_engine"}),
    ),
}


class _Battery(NamedTuple):
    """A gate battery: the manifest its kernels evaluate, the kernel each
    phase runs under, and the table of each phase's own code
    (``gate_phase_codes``)."""

    gates: object
    phases: Mapping[str, str]
    codes: Mapping[str, Callable[[], str]]


@functools.cache
def _gate_batteries() -> MappingProxyType:
    """The UK gate batteries (``_GATE_BATTERY_KERNELS``), each by step: the
    spine gates, whose one kernel runs both steps of the spine part it is
    bound to, and the full build's preflight and calibrated gates, each
    running every stage of the one step it declares of the full build's
    manifest."""
    from microcosm.build.uk_runtime import gate_phase_codes
    from microcosm.build.uk_runtime.full_gates import uk_full_gate_manifest

    kernels = _uk_graph_kernels()
    spine = kernels["uk.spine-gates@1"]
    full = ("uk.full-gates.preflight@1", "uk.full-gates@1")
    return MappingProxyType(
        {
            "spine": _Battery(
                spine.gates,
                MappingProxyType(
                    {stage.partition(".")[2]: spine.ref for stage in spine.gates.phases}
                ),
                gate_phase_codes.UK_SPINE_GATE_PHASE_CODE,
            ),
            "full": _Battery(
                uk_full_gate_manifest(),
                MappingProxyType(
                    {phase: ref for ref in full for phase in kernels[ref].phases}
                ),
                gate_phase_codes.UK_FULL_GATE_PHASE_CODE,
            ),
        }
    )


def _phase_code_modules(battery: _Battery, phase: str) -> frozenset[str]:
    """Every module a phase's own code hashes (``_hashed_by``), uncached."""

    code = battery.codes.get(phase)
    if code is None:
        return frozenset()
    return _hashed_by(getattr(code, "__wrapped__", code))


@functools.cache
def _kernel_rule_walks() -> MappingProxyType:
    """What the kernel rule holds each UK graph kernel to, by ref and label:
    each walk with the modules its key hashes. An ordinary kernel has one, its
    walk (``_kernel_walk``) against its implementation hash; one listed in
    ``_WHOLE_REGISTRY_KERNELS`` walks past the gate registry's stop. A gate
    battery's kernel has one per phase it runs, labelled ``"<ref> <phase>"``
    (``_battery_phase_walk``), against its hash with the phase's own code. A
    class with several kernels (the spine's stage kernels) is walked once.
    Every UK graph kernel is walked, the target and problem kernels among
    them (microcosm#931 ruling 6)."""

    kernels = _uk_graph_kernels()
    batteries = _gate_batteries()
    by_class: dict[type, list[tuple[str, object]]] = {}
    for ref, kernel in sorted(kernels.items()):
        by_class.setdefault(type(kernel), []).append((ref, kernel))
    rule = {}
    for kernel_class, members in by_class.items():
        refs = {ref for ref, _ in members}
        if refs & set(_GATE_BATTERY_KERNELS):
            assert refs <= set(_GATE_BATTERY_KERNELS), kernel_class
            for ref, kernel in members:
                battery = batteries[_GATE_BATTERY_KERNELS[ref]]
                shared = _hashed_modules(kernel)
                rule[ref] = {
                    f"{ref} {phase}": _KeyedWalk(
                        _battery_phase_walk(
                            kernel_class,
                            battery.gates,
                            phase,
                            _BATTERY_ENGINES[_GATE_BATTERY_KERNELS[ref]],
                        ),
                        shared | _phase_code_modules(battery, phase),
                    )
                    for phase, runner in battery.phases.items()
                    if runner == ref
                }
            continue
        whole = {ref in _WHOLE_REGISTRY_KERNELS for ref in refs}
        assert len(whole) == 1, kernel_class
        walk = (
            _whole_registry_walk(kernel_class)
            if whole == {True}
            else _kernel_walk(kernel_class)
        )
        for ref, kernel in members:
            rule[ref] = {ref: _KeyedWalk(walk, _hashed_modules(kernel))}
    return MappingProxyType(rule)


def test_the_kernel_rule_sees_every_kernel_the_uk_runtime_defines() -> None:
    """The kernels the rule enumerates are every kernel class the UK runtime
    defines, so a new one cannot escape it, and the gate batteries' and
    whole-registry kernels are among them, each listed once (microcosm#931).
    The shared atomic-geography kernels are not the UK's: a geography-first
    spine assigns its areas in its own stages, and the dense line, which ran
    them, takes its areas from the spine (microcosm#931)."""
    from microcosm.build import graph_atomic_geography
    from microcosm.build.uk_runtime import graph_kernels

    files = sorted(Path(graph_kernels.__file__).parent.glob("*.py"))
    defined = kernel_classes_defined(
        (f"{graph_kernels.__package__}.{path.stem}", path) for path in files
    )
    kernels = _uk_graph_kernels()
    assert {type(kernel) for kernel in kernels.values()} == defined
    shared = kernel_classes_defined(
        [(graph_atomic_geography.__name__, Path(graph_atomic_geography.__file__))]
    )
    assert shared and not shared & {type(kernel) for kernel in kernels.values()}
    listed = (set(_GATE_BATTERY_KERNELS), set(_WHOLE_REGISTRY_KERNELS))
    for table in listed:
        assert table <= set(kernels)
    assert sum(map(len, listed)) == len(set().union(*listed))


def test_every_uk_graph_kernel_hashes_each_helper_it_computes_through() -> None:
    """The stage rule, for every other UK graph kernel (microcosm#931): each
    module holding code a kernel's own methods can run to compute a value is
    in what its key really hashes, recorded at the ``source_hash`` calls it
    makes, and every name the rule stops at outside that key is listed in
    ``_KERNEL_UNBOUND_NAMES`` with its reason.

    The rule starts at what the kernel runs (``_kernel_body``: its methods by
    method resolution order, without the hash itself, the methods only the
    hash calls and the listed refusal-only methods), not at its class, and
    stops at the declaration, refusal-only and core-module tables as for the
    stages, and at ``_KERNEL_STOPS``. Where a class has several kernels (the
    spine's stage kernels, one per stage), each one's key is held to it. A
    gate battery is held to it one phase at a time, each phase's key being
    the battery's hash with the phase's own code (``_battery_phase_walk``),
    and the national gates past the gate registry's stop
    (``_WHOLE_REGISTRY_KERNELS``; microcosm#931 ruling 6). The target and
    problem kernels are held to it as every other kernel is: it replaces
    microcosm#1497's per-kernel import record for them (microcosm#931 ruling
    6), and test_uk_target_compile_modules keeps only what it does not cover.
    A name microcosm.graph exports lazily, through its module ``__getattr__``,
    is followed to the runtime module that defines it like any other
    (``LAZY_EXPORT_TABLES``): the kernels' capability and context records are
    listed core names, and the create kernel's ``load_source``, which it calls
    only where no root transform is bound, is a listed stop."""
    import ast
    import inspect

    from microcosm.build.uk_runtime import (
        geographic_clones,
        graph_build,
        graph_kernels,
        graph_national,
        graph_population,
        graph_targets,
        rowwise_geography,
    )

    kernels = _uk_graph_kernels()
    found = findings(_kernel_rule_walks())
    assert not found.unhashed, found.unhashed
    assert found.unlisted == set(_KERNEL_UNBOUND_NAMES), sorted(
        found.unlisted ^ set(_KERNEL_UNBOUND_NAMES)
    )
    assert found.met == set(_KERNEL_STOPS), sorted(found.met ^ set(_KERNEL_STOPS))
    # The clone index columns' reason for the measures. The dense measures'
    # population is the spine's version (microcosm#931):
    # append_uk_target_nodes takes it with no default, and the full build
    # passes it. The national problem resolves its measures in one block, and
    # the engine blocks return a one-block frame before they read the
    # columns' name.
    population = inspect.signature(graph_targets.append_uk_target_nodes).parameters
    assert population["population"].default is inspect.Parameter.empty
    # The shared donor-aging error's reason: the UK resolver raises the
    # kernel's own class, and the spine gates' transferred code hashes the
    # resolver.
    from microcosm.build import donor_aging as shared_donor_aging
    from microcosm.build.uk_runtime import donor_aging as uk_donor_aging

    assert uk_donor_aging.DonorAgingError is shared_donor_aging.DonorAgingError
    assert "microcosm.build.uk_runtime.donor_aging" in _phase_code_modules(
        _gate_batteries()["spine"], "transferred"
    )
    # And the premises of their reason for the writers. On the spine, the
    # geographic expansion alone writes the clone index columns, and its key
    # hashes geographic_clones; the spine build installs it at the clone count
    # its --n-clones asks for, one by default. The dense expand refuses a spine
    # carrying them (test_dense_refuses_a_clone_first_spine_at_any_clone_count).
    from microcosm.build.uk_runtime import spine_build
    from microcosm.build.uk_runtime.graph import uk_registry

    spine = uk_spine_graph()
    writers: dict[tuple[str, str], set[str]] = {}
    for node in spine.nodes:
        for owned in node.outputs:
            writers.setdefault((owned.entity, owned.column), set()).add(node.id)
    for entity in ("person", "benunit", "household"):
        assert writers[
            (entity, geographic_clones.ladder_clone_index_column(entity))
        ] == {"geographic_expand.owned"}
    expand = uk_registry(graph=spine).get(spine.node("geographic_expand").kernel)
    assert geographic_clones.__name__ in hashed_module_names(expand, graph_kernels)
    assert spine_build._GEOGRAPHIC_CLONES == 1
    # The national gates fold the national frame, which carries the columns
    # from a clone-first spine, so their key hashes the leaf; so does the
    # bound checkpoint's, which counts the frame's clones.
    national_gates = kernels["uk.full.national-gates@1"]
    assert geographic_clones.__name__ in _hashed_modules(national_gates)
    assert geographic_clones.__name__ in _hashed_modules(
        kernels["uk.full.bound_spine@1"]
    )

    def calls(module, name: str) -> list:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        return [
            sub
            for sub in ast.walk(tree)
            if isinstance(sub, ast.Call)
            and getattr(sub.func, "id", getattr(sub.func, "attr", None)) == name
        ]

    appending = calls(graph_build, "append_uk_target_nodes")
    assert appending and all(
        "population" in {keyword.arg for keyword in call.keywords} for call in appending
    )
    resolving = calls(graph_national, "resolve_uk_full_measures")
    assert resolving and all(
        [ast.unparse(item.value) for item in call.keywords if item.arg == "blocks"]
        == ["1"]
        # The national line holds its frame to one clone (microcosm#931).
        and [ast.unparse(item.value) for item in call.keywords if item.arg == "clones"]
        == ["1"]
        for call in resolving
    )
    blocks = _module_definitions(
        "microcosm.build.uk_runtime.full_measure", _HELPER_SCOPE
    ).definitions["_engine_block_frames"]
    statements = [ast.unparse(statement) for statement in blocks.body]
    (one,) = [
        index
        for index, statement in enumerate(blocks.body)
        if isinstance(statement, ast.If)
        and ast.unparse(statement.test) == "blocks == 1"
        and isinstance(statement.body[0], ast.Return)
    ]
    assert all(
        "ladder_clone_index_column" not in statement for statement in statements[:one]
    )
    # The dense line mints no clone of its own (microcosm#931): its one
    # population kernel, the keep-all pool checkpoint, hashes neither the
    # clone helpers nor the leaf.
    pool = kernels["uk.full.pool@1"]
    assert type(pool) is graph_population.UKPoolCheckpointKernel
    assert not {rowwise_geography.__name__, geographic_clones.__name__} & set(
        _hashed_modules(pool)
    )


def test_each_gate_battery_phase_keys_on_its_own_reach() -> None:
    """Each phase of a gate battery keys on what it computes through and on
    nothing only another phase computes through (microcosm#931 ruling 6).

    A battery's phases run one kernel's code, and that kernel's hash is the
    code they share: it holds what every phase computes through and nothing
    only some of them do. Each phase's own code, which its node carries as
    ``<phase>_code``, holds exactly the rest of what that phase computes
    through, and a phase that computes through nothing of its own carries
    none. So the assembled gate's own key, which the spine stages after it
    chain on, carries nothing only the transferred phase computes through,
    and the preflight's, which the dense solve chains on, nothing only the
    terminal phase does. An edit to such a module still re-keys the sibling
    phase where a node upstream of it hashes the module (gate_phase_codes'
    docstrings name where). What a phase computes through is its walk
    (``_battery_phase_walk``), which the kernel rule's test holds each phase's
    key to cover. That each gate node carries its own phase's code, and only
    its own, is held in test_uk_graph_evidence and test_uk_graph_terminal."""
    kernels = _uk_graph_kernels()
    rule = _kernel_rule_walks()
    problems: dict[tuple[str, str], object] = {}
    for name, battery in _gate_batteries().items():
        reaches = {
            phase: frozenset(rule[ref][f"{ref} {phase}"].walk.reach)
            for phase, ref in battery.phases.items()
        }
        every = frozenset.intersection(*reaches.values())
        some = frozenset.union(*reaches.values()) - every
        (shared,) = {_hashed_modules(kernels[ref]) for ref in battery.phases.values()}
        if every - shared:
            problems[(name, "shared hash misses")] = sorted(every - shared)
        if shared & some:
            problems[(name, "shared hash holds a phase's own")] = sorted(shared & some)
        assert set(battery.codes) <= set(battery.phases), name
        for phase, reach in reaches.items():
            own = _phase_code_modules(battery, phase)
            if own != reach - shared:
                problems[(name, phase)] = {
                    "missing": sorted(reach - shared - own),
                    "extra": sorted(own - (reach - shared)),
                }
            if (phase in battery.codes) != bool(reach - shared):
                problems[(name, f"{phase} code")] = sorted(reach - shared)
    assert not problems, problems


def test_each_gate_kernel_checks_its_phase_code_first() -> None:
    """Each gate battery's kernel refuses a stale or missing ``<phase>_code``
    before it reads anything of its node but its parameters, as the stale-code
    check's refusal-only reason says (microcosm#931, ruled 9 Nov (late)). Its
    run calls gate_phase_codes.require_current_phase_code in a statement of
    its own, on its node's parameters, the phase it evaluates and its own
    battery's table. No statement before that reads the context beyond its
    parameters (the node's artifacts, sources and population), returns or
    yields, so every path through the run reaches the check or refuses
    before it. The run binds ``phase`` once, from its node's parameter,
    before the check, and never again, and it names each stage it evaluates
    from ``phase``, so the stages it evaluates are the checked phase's. So the spine gates refuse a stale code as the full gates do.
    A kernel that read a phase-code table outside the check would compute
    through gate_phase_codes, which the kernel rule's test would find
    unhashed, since the rule does not follow the listed check."""
    import ast

    from microcosm.build.uk_runtime import gate_phase_codes

    nested = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef

    def exits(node) -> bool:
        """Whether ``node`` returns or yields, outside the functions, lambdas
        and classes it defines."""

        pending = [node]
        while pending:
            item = pending.pop()
            if isinstance(item, ast.Return | ast.Yield | ast.YieldFrom):
                return True
            pending.extend(
                child
                for child in ast.iter_child_nodes(item)
                if not isinstance(child, nested)
            )
        return False

    def binds_phase(node) -> bool:
        """Whether ``node`` binds or deletes the name ``phase``: an assignment
        or loop target, an augmented or annotated assignment, a ``with`` or
        walrus target, an exception handler, an import or a match capture."""

        if isinstance(node, ast.Name):
            return node.id == "phase" and isinstance(node.ctx, ast.Store | ast.Del)
        if isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar):
            return node.name == "phase"
        if isinstance(node, ast.alias):
            return (node.asname or node.name.partition(".")[0]) == "phase"
        return False

    check = (gate_phase_codes.__name__, "require_current_phase_code")
    assert check in _REFUSAL_ONLY_HELPERS
    kernels = _uk_graph_kernels()
    for ref, battery in _GATE_BATTERY_KERNELS.items():
        ((owner, run),) = [
            (cls, statement)
            for cls, statement, name in _kernel_body(type(kernels[ref]))
            if name == "run"
        ]
        calls = [
            index
            for index, item in enumerate(run.body)
            if isinstance(item, ast.Expr)
            and isinstance(item.value, ast.Call)
            and _named(owner.__module__, item.value.func, _HELPER_SCOPE) == {check}
        ]
        assert len(calls) == 1, ref
        (index,) = calls
        assert ast.unparse(run.body[index].value) == (
            f"require_current_phase_code(context.params, phase, battery={battery!r})"
        ), ref
        before = run.body[:index]
        assert "phase = str(context.params['phase'])" in map(ast.unparse, before), ref
        for item in before:
            params = {
                id(sub.value)
                for sub in ast.walk(item)
                if isinstance(sub, ast.Attribute)
                and isinstance(sub.value, ast.Name)
                and sub.attr == "params"
            }
            assert all(
                id(sub) in params
                for sub in ast.walk(item)
                if isinstance(sub, ast.Name) and sub.id == "context"
            ), (ref, ast.unparse(item))
            assert not exits(item), (ref, ast.unparse(item))
        # The phase the run evaluates is the one it checked: the run binds it
        # once, before the check, anywhere in its body, nested scopes included.
        bound = [
            ast.unparse(item)
            for item in run.body
            for sub in ast.walk(item)
            if binds_phase(sub)
        ]
        assert bound == ["phase = str(context.params['phase'])"], (ref, bound)
        # The calls that evaluate a stage, and the argument that names it:
        # the battery's ``evaluate_phase(gates, stage)`` and the check
        # runner's ``run_stage_in_node(gates, part, stage)`` (2.1 · 1).
        stage_arguments = {
            "evaluate_phase": (1, "phase"),
            "run_stage_in_node": (2, "stage"),
        }
        evaluated = [
            sub
            for item in run.body[index + 1 :]
            for sub in ast.walk(item)
            if isinstance(sub, ast.Call)
            and getattr(sub.func, "id", None) in stage_arguments
        ]
        # Each stage it evaluates is named by that phase: every place the run
        # binds the name it passes reads ``phase`` (``spine_stage``, and each
        # ``stage`` of the full gates' ``full_gate_step_stages(gates, phase)``).
        bindings: dict[str, list[bool]] = {}
        for item in run.body:
            for sub in ast.walk(item):
                if isinstance(sub, ast.Assign):
                    targets, value = sub.targets, sub.value
                elif isinstance(sub, ast.comprehension | ast.For):
                    targets, value = [sub.target], sub.iter
                else:
                    continue
                reads_phase = any(
                    isinstance(name, ast.Name) and name.id == "phase"
                    for name in ast.walk(value)
                )
                for target in targets:
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            bindings.setdefault(name.id, []).append(reads_phase)
        stages = [
            getattr(stage, "id", None)
            for sub in evaluated
            for position, keyword in (stage_arguments[sub.func.id],)
            for stage in (
                *sub.args[position : position + 1],
                *(word.value for word in sub.keywords if word.arg == keyword),
            )
        ]
        assert evaluated and len(stages) == len(evaluated), ref
        for stage in stages:
            assert stage in bindings and all(bindings[stage]), (ref, stage)


def test_the_phase_code_check_refuses_what_its_tables_leave_out() -> None:
    """The stale-code check's two other branches (microcosm#931, ruled 9 Nov
    (late)). A phase its battery's table leaves out computes through nothing
    of its own, so its node passes carrying no ``<phase>_code`` and is
    refused carrying one, whatever its value; a battery with no table is
    refused. Both tables cover every phase their kernels run today, so no
    gate node reaches either branch."""
    from microcosm.build.uk_runtime.gate_phase_codes import (
        UK_FULL_GATE_PHASE_CODE,
        UK_SPINE_GATE_PHASE_CODE,
        require_current_phase_code,
    )

    tables = {"spine": UK_SPINE_GATE_PHASE_CODE, "full": UK_FULL_GATE_PHASE_CODE}
    for battery, other in (("spine", "full"), ("full", "spine")):
        for phase, code in tables[other].items():
            assert phase not in tables[battery], (battery, phase)
            require_current_phase_code({"phase": phase}, phase, battery=battery)
            for value in ("0" * 64, code()):
                with pytest.raises(
                    ValueError, match=f"UK {battery} gate {phase}-only code"
                ):
                    require_current_phase_code(
                        {"phase": phase, f"{phase}_code": value},
                        phase,
                        battery=battery,
                    )
    for phase, code in UK_SPINE_GATE_PHASE_CODE.items():
        with pytest.raises(ValueError, match="No UK gate battery 'local'"):
            require_current_phase_code(
                {"phase": phase, f"{phase}_code": code()}, phase, battery="local"
            )


def test_no_uk_graph_kernel_hashes_the_phase_codes() -> None:
    """The phase codes and their stale-code check live in gate_phase_codes,
    which no UK graph kernel's key covers, the gate kernels' implementation
    hashes among them (microcosm#931, ruled 9 Nov (late)). A phase's own code
    reaches its key through the ``<phase>_code`` parameter alone, so an edit
    to a phase's list in gate_phase_codes moves that parameter, which re-keys
    that phase's node and every node after it, and moves no kernel's hash,
    graph_evidence's and graph_terminal's hashers included: neither of those
    modules, which define the gate kernels, carries the tables, the code
    functions or the check."""
    from microcosm.build.uk_runtime import (
        gate_phase_codes,
        graph_evidence,
        graph_terminal,
    )

    kernels = _uk_graph_kernels()
    for ref in _GATE_BATTERY_KERNELS:
        assert gate_phase_codes.__name__ not in _hashed_modules(kernels[ref]), ref
    keyed = sorted(
        label
        for walks in _kernel_rule_walks().values()
        for label, walk in walks.items()
        if gate_phase_codes.__name__ in walk.key
    )
    assert not keyed, keyed
    batteries = _gate_batteries()
    assert batteries["spine"].codes is gate_phase_codes.UK_SPINE_GATE_PHASE_CODE
    assert batteries["full"].codes is gate_phase_codes.UK_FULL_GATE_PHASE_CODE
    moved = {
        "UK_SPINE_GATE_PHASE_CODE",
        "UK_FULL_GATE_PHASE_CODE",
        "require_current_phase_code",
        *(
            code.__name__
            for battery in batteries.values()
            for code in battery.codes.values()
        ),
    }
    for module in (graph_evidence, graph_terminal):
        assert not moved & set(vars(module)), module.__name__


def test_the_household_type_check_refuses_before_the_targets_compile() -> None:
    """The household-type check's refusal-only reason (microcosm#931, ruled
    9 Nov (late)): ledger_targets' check is listed, its one caller is
    compile_uk_target_registry, which calls it in a statement of its own, on
    the contract's targets, before the loop that compiles the references, and
    the full build's target compilation and the national targets both reach
    that caller. Neither kernel computes through frs_relationships another
    way, so neither key hashes it. The kernels that compute through it for
    their own reasons still hash it: the frs_relationships stage, whose
    transform it defines, and the assembled spine gate, whose own code holds
    the domain its enum gate checks. Unlisted, the check would put the domain
    in both kernels' walks, which the kernel rule's test would find
    unhashed."""
    import ast

    from microcosm.build.uk_runtime import frs_relationships, ledger_targets

    check = (ledger_targets.__name__, "_assert_household_type_bindings_declared")
    caller = (ledger_targets.__name__, "compile_uk_target_registry")
    assert check in _REFUSAL_ONLY_HELPERS
    build = Path(ledger_targets.__file__).parents[1]
    naming = sorted(
        path.relative_to(build).as_posix()
        for path in build.rglob("*.py")
        if check[1] in path.read_text(encoding="utf-8")
    )
    assert naming == ["uk_runtime/ledger_targets.py"], naming

    def calls_check(node) -> bool:
        return any(
            isinstance(sub, ast.Call)
            and _named(check[0], sub.func, _HELPER_SCOPE) == {check}
            for sub in ast.walk(node)
        )

    definitions = _module_definitions(check[0], _HELPER_SCOPE).definitions
    callers = sorted(
        name
        for name, node in definitions.items()
        if name != check[1] and calls_check(node)
    )
    assert callers == [caller[1]], callers
    body = definitions[caller[1]].body
    (index,) = [
        position
        for position, statement in enumerate(body)
        if isinstance(statement, ast.Expr) and calls_check(statement)
    ]
    assert ast.unparse(body[index].value) == (
        "_assert_household_type_bindings_declared(_uk_contract_targets())"
    )
    assert not any(calls_check(statement) for statement in body[index + 1 :])
    loops = [
        position
        for position, statement in enumerate(body)
        if isinstance(statement, ast.For)
        and ast.unparse(statement.iter) == "spec.target_references"
    ]
    assert loops and index < min(loops), (index, loops)
    domain = frs_relationships.__name__
    rule = _kernel_rule_walks()
    for ref in ("uk.full.target_compilation@1", "uk.full.national_targets@1"):
        ((walk, key),) = rule[ref].values()
        assert caller[1] in walk.reach.get(caller[0], ()), ref
        assert domain not in walk.reach, ref
        assert not [item for item in walk.stops if item[0] == domain], ref
        assert domain not in key, ref
    keyed = sorted(
        label
        for walks in rule.values()
        for label, (_, key) in walks.items()
        if domain in key
    )
    assert keyed == ["uk.spine-gates@1 assembled", "uk.stage.frs_relationships@1"]
    assert domain in rule["uk.spine-gates@1"]["uk.spine-gates@1 assembled"].walk.reach
    _, hashed, stage = _stage_walks()["frs_relationships"]
    assert domain in stage.reach and domain in hashed


def test_every_reader_of_the_annuity_and_trust_column_hashes_its_module() -> None:
    """The annuity and trust column's name lives in annuity_trust_column,
    which holds that name alone, and every uk_runtime module that reads it
    imports it from there, under whatever name the import binds, or reads it
    as an attribute of annuity_trust_column itself, never of another module
    that imports it
    (microcosm#931, ruled 9 Nov (late)). The measure resolver reads zeros
    where a frame lacks the column, so a renamed constant would change the
    measures without re-keying them, and the name cannot be listed as
    unbound. Every stage and kernel whose code reads it hashes the module:
    the spine root, which writes the column; the SPI income stage, which
    zeros it on the rows it draws, though it could chain on the root's key;
    and the dense measures and the national problem, which compute through
    nothing in frs_spine, so their keys leave it out
    (test_uk_target_compile_modules holds both kernels' hashes to an edit to
    either module). frs_spine itself is held as the household-type test holds
    frs_relationships: every key that covers it is the create kernel's or a
    spine stage's, and neither runs on the local or the national line on a
    bound spine, whose root is the bound spine checkpoint, so an edit to
    frs_spine re-keys no node of either line there."""
    import ast

    from microcosm.build.uk_runtime import annuity_trust_column, frs_spine

    column = (annuity_trust_column.__name__, "ANNUITY_AND_TRUST_INCOME_COLUMN")
    holder = _module_definitions(column[0], _HELPER_SCOPE).definitions
    assert set(holder) == {column[1]}
    assert _helper_kind(*column) == "name"

    def origin(node: ast.ImportFrom) -> str:
        # Resolved as _module_definitions resolves it; every uk_runtime
        # module's package is frs_spine's.
        if not node.level:
            return node.module or ""
        base = frs_spine.__package__.rsplit(".", node.level - 1)[0]
        return ".".join(part for part in (base, node.module) if part)

    runtime = Path(frs_spine.__file__).parent
    for path in sorted(runtime.glob("*.py")):
        if path.stem == "annuity_trust_column":
            continue
        name = frs_spine.__package__
        if path.stem != "__init__":
            name = f"{name}.{path.stem}"
        facts = _module_definitions(name, _HELPER_SCOPE)
        assert column[1] not in facts.definitions, name
        assert facts.imports.get(column[1], column) == column, name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # Every import of the name, whatever name it binds: facts.imports is
        # keyed by the bound name, so it misses an aliased import through
        # frs_spine, and keeps only the last of two imports that bind one name.
        origins = {
            origin(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and any(alias.name == column[1] for alias in node.names)
        }
        assert origins <= {column[0]}, (name, sorted(origins))
        through = sorted(
            ast.unparse(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr == column[1]
            and not (
                isinstance(node.value, ast.Name)
                and facts.modules.get(node.value.id) == column[0]
            )
        )
        assert not through, (name, through)
    stages = {
        stage: annuity_trust_column.__name__ in hashed
        for stage, (_, hashed, walk) in _stage_walks().items()
        if column in walk.stops
    }
    assert {"frs_spine", "hmrc_spi_income_spine"} <= set(stages), stages
    assert all(stages.values()), stages
    readers = {
        label: (walk, key)
        for walks in _kernel_rule_walks().values()
        for label, (walk, key) in walks.items()
        if column in walk.stops
    }
    assert {"uk.full.measures@1", "uk.full.national_problem@1"} <= set(readers)
    for label, (_, key) in readers.items():
        assert annuity_trust_column.__name__ in key, label
    for label in ("uk.full.measures@1", "uk.full.national_problem@1"):
        walk, key = readers[label]
        assert frs_spine.__name__ not in walk.reach, label
        assert not [item for item in walk.stops if item[0] == frs_spine.__name__]
        assert frs_spine.__name__ not in key, label
    keyed = sorted(
        label
        for walks in _kernel_rule_walks().values()
        for label, (_, key) in walks.items()
        if frs_spine.__name__ in key
    )
    assert "uk.create@1" in keyed, keyed
    assert all(
        label == "uk.create@1" or label.startswith("uk.stage.") for label in keyed
    ), keyed


def test_each_gate_battery_walks_the_engine_its_build_hands_it() -> None:
    """The engine a battery's phase walk follows (``_BATTERY_ENGINES``) is
    the one its build constructs the battery's kernel with, and the kernel
    hands it to the gates as one of the battery's engine artifacts
    (microcosm#931 review):

    - the spine build hands the spine gates the engine ``_rules_engine``
      builds, the class the engine stages' root follows
      (test_the_engine_root_is_the_engine_the_builds_inject), and the gates'
      artifact table hands it on as ``rules_engine``;
    - the full build's driver hands the preflight and calibrated gates a new
      coverage engine, and their source evidence hands it on as
      ``coverage_engine``;
    - each spine phase's enum gates read the rules engine, so each phase's
      walk reaches the engine's class, through which they resolve a domain no
      artifact supplies, and the spine gates' shared hash binds its module."""
    import ast

    from microcosm.build.uk_runtime import (
        full_build_cli,
        graph_evidence,
        graph_terminal,
        spine_build,
    )

    for module, register, keyword, battery in (
        (spine_build, "register_spine_gate_kernel", "engine", "spine"),
        (full_build_cli, "register_uk_full_gate_kernels", "coverage_engine", "full"),
    ):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        handed = []
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef):
                continue
            bound = {
                target.id: sub.value
                for sub in ast.walk(function)
                if isinstance(sub, ast.Assign)
                for target in sub.targets
                if isinstance(target, ast.Name)
            }
            for call in ast.walk(function):
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == register
                ):
                    continue
                (value,) = [item.value for item in call.keywords if item.arg == keyword]
                if isinstance(value, ast.Name):
                    value = bound[value.id]
                assert isinstance(value, ast.Call), (module.__name__, register)
                assert isinstance(value.func, ast.Name), (module.__name__, register)
                handed.append(_resolve(module.__name__, value.func.id, _HELPER_SCOPE))
        engine = _BATTERY_ENGINES[battery][0]
        expected = (
            (spine_build.__name__, "_rules_engine") if battery == "spine" else engine
        )
        assert handed and set(handed) == {expected}, (battery, handed)

    for module, function, artifact in (
        (graph_evidence.__name__, "uk_spine_gate_artifacts", "rules_engine"),
        (graph_terminal.__name__, "_source_gate_evidence", "coverage_engine"),
    ):
        node = _module_definitions(module, _HELPER_SCOPE).definitions[function]
        (table,) = [sub.value for sub in ast.walk(node) if isinstance(sub, ast.Return)]
        assert isinstance(table, ast.Dict), function
        values = {
            key.value: value
            for key, value in zip(table.keys, table.values, strict=True)
            if isinstance(key, ast.Constant)
        }
        assert ast.unparse(values[artifact]) == "engine", function
        assert (
            artifact
            in _BATTERY_ENGINES[
                "spine" if function == "uk_spine_gate_artifacts" else "full"
            ][1]
        )

    rule = _kernel_rule_walks()
    engine_module, engine_name = _ENGINE_CLASS
    for phase in _gate_batteries()["spine"].phases:
        walk = rule["uk.spine-gates@1"][f"uk.spine-gates@1 {phase}"].walk
        assert engine_name in walk.reach.get(engine_module, ()), phase
    assert engine_module in _hashed_modules(_uk_graph_kernels()["uk.spine-gates@1"])


def test_the_battery_model_reads_the_declared_dispatch() -> None:
    """The per-phase walk models how a battery reaches each evaluator
    (``_battery_phase_walk``), and each part of the model holds against the
    code (microcosm#931 ruling 6):

    - a UK call of the check registry runs only its UK branch's calls, and
      the UK bindings' literal tuple is the table Python builds: the same
      checks, each binding's evaluator the function its expression names, and
      each stage receipt check's binding the receipt check its name names;
    - the stage-health dispatcher runs each receipt check in its own branch,
      which every receipt check the UK spec declares has, and outside them
      only fails a receipt for another stage or an unknown check; in the UK
      bindings' reach and the batteries', only the stage receipt bindings'
      evaluator names it;
    - every ``if`` on ``phase`` in a battery kernel's code is one the walk
      prunes, or only refuses;
    - an evidence-artifact table's entry the model can skip is a domain an
      enum gate reads by its one declared column, which nothing else in those
      reaches reads by its key, or names no first-party definition;
    - each battery's kernels are the listed ones, and run its phases."""
    import ast

    from microcosm.build.uk_runtime import battery_bindings

    # The registry's UK branch, and the bindings table.
    registry = _module_definitions(_GATE_REGISTRY[0], _HELPER_SCOPE).definitions[
        _GATE_REGISTRY[1]
    ]
    uk_branches = [
        statement
        for statement in ast.walk(registry)
        if isinstance(statement, ast.If)
        and ast.unparse(statement.test) == "country == 'uk'"
    ]
    assert [ast.unparse(item) for branch in uk_branches for item in branch.body] == [
        "return _selected(_uk_bindings(), country, checks)"
    ]
    assert {name for _, name in _UK_REGISTRY_CALLS} == {"_uk_bindings", "_selected"}
    bindings = _registry_bindings()
    live = _live_bindings()
    assert set(bindings) == set(live)
    for gate, (module, value) in bindings.items():
        binding = live[gate]
        assert isinstance(value, ast.Call), gate
        if isinstance(binding, battery_bindings.UKStageReceiptBinding):
            assert _named(module, value.func, _HELPER_SCOPE) == {
                (battery_bindings.__name__, "UKStageReceiptBinding")
            }, gate
            assert gate == f"uk_stage_{binding.check}"
            continue
        keyword = "evaluator" if hasattr(binding, "evaluator") else "gate"
        function = getattr(binding, keyword)
        (named,) = [item.value for item in value.keywords if item.arg == keyword]
        assert _named(module, named, _HELPER_SCOPE) == {
            (function.__module__, function.__name__)
        }, gate
    # The stage-health dispatch.
    branches, common = _stage_health_dispatch()
    declared = {
        live[entry.gate].check
        for entry in load_country_spec("uk").gates.gates
        if isinstance(live.get(entry.gate), battery_bindings.UKStageReceiptBinding)
    }
    assert declared
    assert declared <= set(branches), sorted(declared - set(branches))
    for check, body in branches.items():
        assert len(body) == 1 and isinstance(body[0], ast.Return), check
    for statement in common:
        if isinstance(statement, ast.Expr) and isinstance(
            statement.value, ast.Constant
        ):
            continue
        body = statement.body if isinstance(statement, ast.If) else [statement]
        assert not getattr(statement, "orelse", None), ast.unparse(statement)
        assert (
            len(body) == 1
            and isinstance(body[0], ast.Return)
            and isinstance(body[0].value, ast.Call)
            and ast.unparse(body[0].value.func) == "GateResult"
        ), ast.unparse(statement)
    # The UK bindings' whole reach, with every battery phase's.
    merged = _uk_registry_reach()
    for ref in _GATE_BATTERY_KERNELS:
        for keyed in _kernel_rule_walks()[ref].values():
            merged = _merged(merged, _Walk(keyed.walk.reach, frozenset(), frozenset()))
    reach = merged.reach
    dispatchers = set()
    domain_reads: dict[tuple[str, str], set[str]] = {}
    for module, names in reach.items():
        definitions = _module_definitions(module, _HELPER_SCOPE).definitions
        for name in names:
            node = definitions[name]
            if _STAGE_HEALTH_DISPATCH in _named(module, node, _HELPER_SCOPE):
                dispatchers.add((module, name))
            for sub in ast.walk(node):
                key = None
                if isinstance(sub, ast.Subscript) and ast.unparse(sub.value).endswith(
                    "artifacts"
                ):
                    key = sub.slice
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and ast.unparse(sub.func.value).endswith("artifacts")
                    and sub.args
                ):
                    key = sub.args[0]
                last = key.values[-1] if isinstance(key, ast.JoinedStr) else key
                if isinstance(last, ast.Constant) and str(last.value).endswith(
                    "_enum_domain"
                ):
                    domain_reads.setdefault((module, name), set()).add(ast.unparse(key))
    assert dispatchers == {(battery_bindings.__name__, "_evaluate_stage_health")}
    enum = (battery_bindings.__name__, "_evaluate_enum_domain")
    assert domain_reads == {enum: {"f'{column}_enum_domain'"}}, domain_reads
    assigned = {
        ast.unparse(sub)
        for sub in ast.walk(
            _module_definitions(enum[0], _HELPER_SCOPE).definitions[enum[1]]
        )
        if isinstance(sub, ast.Assign)
    }
    assert {
        "columns = tuple(parameters.get('columns', ()))",
        "column = columns[0]",
    } <= assigned
    # The phase tests.
    kernels = _uk_graph_kernels()
    for ref in _GATE_BATTERY_KERNELS:
        for _, statement, name in _kernel_body(type(kernels[ref])):
            for sub in ast.walk(statement):
                if not isinstance(sub, ast.If) or not any(
                    isinstance(item, ast.Name) and item.id == "phase"
                    for item in ast.walk(sub.test)
                ):
                    continue
                assert _phase_test(sub.test) is not None or all(
                    isinstance(item, ast.Raise) for item in sub.body
                ), (ref, name, ast.unparse(sub.test))
    # The evidence-artifact tables.
    for table in _EVIDENCE_ARTIFACT_TABLES:
        for artifact, value in _artifact_table(table).items():
            if not artifact.endswith("_enum_domain"):
                assert not _named(table[0], value, _HELPER_SCOPE), (table, artifact)
    # The batteries and their phases.
    batteries = _gate_batteries()
    assert {
        ref: name
        for name, battery in batteries.items()
        for ref in battery.phases.values()
    } == _GATE_BATTERY_KERNELS
    assert dict(batteries["spine"].phases) == {
        "assembled": "uk.spine-gates@1",
        "transferred": "uk.spine-gates@1",
    }
    assert dict(batteries["full"].phases) == {
        "preflight": "uk.full-gates.preflight@1",
        "end": "uk.full-gates@1",
    }


def test_the_national_gates_key_on_the_gate_registrys_whole_reach() -> None:
    """The national gates evaluate whichever gates their node's gate scope
    names, so they key on everything the gate registry's bindings compute
    through (microcosm#931 ruling 6): battery_bindings lists exactly that,
    and each such kernel's hash covers it."""
    from microcosm.build.uk_runtime import battery_bindings

    reach = set(_uk_registry_reach().reach)
    listed = set(battery_bindings.UK_GATE_REGISTRY_MODULES)
    assert listed == reach, sorted(listed ^ reach)
    assert len(listed) == len(battery_bindings.UK_GATE_REGISTRY_MODULES)
    assert {
        module.__name__ for module in battery_bindings.uk_gate_registry_modules()
    } == listed
    kernels = _uk_graph_kernels()
    for ref in _WHOLE_REGISTRY_KERNELS:
        assert reach <= _hashed_modules(kernels[ref]), ref


def test_the_kernel_rule_stops_only_where_its_reasons_hold() -> None:
    """Each listed kernel stop is met only where its reason says
    (microcosm#931)."""
    import ast

    from microcosm.build import check_run
    from microcosm.build.uk_runtime import (
        graph_evidence,
        graph_kernels,
        graph_national,
        graph_terminal,
        release_certification,
        spi_spine,
    )
    from microcosm.build.uk_runtime.graph_evidence import add_uk_spine_gate_nodes

    kernels = _uk_graph_kernels()
    namers: dict[tuple[str, str], dict[str, frozenset]] = {}
    for ref, walks in _kernel_rule_walks().items():
        for keyed in walks.values():
            for stop, by in keyed.walk.met.items():
                held = namers.setdefault(stop, {})
                held[ref] = held.get(ref, frozenset()) | by

    # The fixture resolver resolves the stage's own transform: of what holds a
    # value, it names only the builder the stage rule starts from.
    resolver = (graph_kernels.__name__, "_FixtureTransformResolver")
    definitions = _module_definitions(graph_kernels.__name__, _HELPER_SCOPE).definitions
    named = {
        item
        for item in _named(
            graph_kernels.__name__, definitions[resolver[1]], _HELPER_SCOPE
        )
        if not item[0].startswith(_DECLARATION_MODULES)
        and item[0] not in _CORE_MODULES
        and _helper_kind(*item, _HELPER_SCOPE) == "value"
    }
    assert named == {(graph_kernels.__name__, "_fixture_implementations")}
    assert set(namers[resolver]) == {
        kernel.ref
        for kernel in kernels.values()
        if isinstance(
            kernel, graph_kernels.UKStageKernel | graph_kernels.UKExpandStageKernel
        )
    }

    # The SPI support allocation's mass record: _minimal_frame names it only
    # inside its branch on the SPI income stage, whose node hashes all it
    # computes through.
    stage = "hmrc_spi_income_spine"
    reason = (spi_spine.__name__, "uk_spi_support_mass_change_reason")
    assert {namer for by in namers[reason].values() for namer in by} == {
        (graph_kernels.__name__, "_minimal_frame")
    }
    minimal = definitions["_minimal_frame"]
    guarded = set()
    for branch in ast.walk(minimal):
        if (
            isinstance(branch, ast.If)
            and ast.unparse(branch.test) == f"context.params.get('stage') == '{stage}'"
        ):
            guarded |= {id(sub) for item in branch.body for sub in ast.walk(item)}
    references = [
        sub
        for sub in ast.walk(minimal)
        if isinstance(sub, ast.Name | ast.Attribute)
        and reason in _named(graph_kernels.__name__, sub, _HELPER_SCOPE)
    ]
    assert references and all(id(sub) in guarded for sub in references)
    reach = _helper_walk(reason)
    hashed = _hashed_modules(kernels[f"uk.stage.{stage}@1"])
    assert set(reach.reach) | {module for module, _ in reach.stops} <= hashed
    # The spine gates rebuild their frame through _minimal_frame too, and no
    # spine gate node names a stage, so none takes that branch.
    assert "uk.spine-gates@1" in namers[reason]
    gated = add_uk_spine_gate_nodes(
        uk_spine_graph(),
        spec=load_country_spec("uk"),
        engine_identity="declaration-only",
    )
    gate_nodes = [node for node in gated.nodes if node.kernel == "uk.spine-gates@1"]
    assert gate_nodes and not any("stage" in node.params for node in gate_nodes)

    # The source codecs: only the create kernel's run loads a source through
    # them, and only inside its branch for an unbound root transform. The
    # spine build installs the root's transform, and fixture_stage_plan_inputs,
    # which H2 parity builds its registry from, adds it.
    loading = ("microcosm.graph.codecs", "load_source")
    assert namers[loading] == {
        "uk.create@1": frozenset({(graph_kernels.__name__, "UKCreateKernel.run")})
    }
    (run,) = [
        item
        for item in definitions["UKCreateKernel"].body
        if isinstance(item, ast.FunctionDef) and item.name == "run"
    ]
    unbound = set()
    for branch in ast.walk(run):
        if (
            isinstance(branch, ast.If)
            and ast.unparse(branch.test) == "self.transform is None"
        ):
            unbound |= {id(sub) for item in branch.body for sub in ast.walk(item)}
    references = [
        sub
        for sub in ast.walk(run)
        if isinstance(sub, ast.Name | ast.Attribute)
        and loading in _named(graph_kernels.__name__, sub, _HELPER_SCOPE)
    ]
    assert references and all(id(sub) in unbound for sub in references)
    assert "frs_spine" in {install.stage for install in _spine_build_installs()}
    plan = definitions["fixture_stage_plan_inputs"]
    assert any(
        isinstance(sub, ast.Assign)
        and ast.unparse(sub.targets[0]) == "implementations['frs_spine']"
        for sub in ast.walk(plan)
    )

    # The check registry: the bound spine derives its gate digests through
    # it, in _manifest_digests, which returns the battery run's digests
    # alone. The gate batteries' runs evaluate through it, and each phase is
    # followed past it into the checks it declares; the national gates' run
    # evaluates through it too, and is followed past it into the UK
    # bindings' whole reach (_whole_registry_walk). The spine, national and
    # calibrated gates' runs also open the shared check runner's run, which
    # evaluates through it (check_run.open_check_run; the calibrated gates'
    # since 2.1 · 2, the source preflight's stays outside it, so the dense
    # solve's key holds none of the runner); the national gates' whole reach
    # holds release_certification, whose _manifest_digests names it (2.1 · 1).
    registry = _GATE_REGISTRY
    assert namers[registry] == {
        "uk.full.bound_spine@1": frozenset(
            {(release_certification.__name__, "_manifest_digests")}
        ),
        "uk.spine-gates@1": frozenset(
            {
                (graph_evidence.__name__, "UKSpineGateKernel.run"),
                (check_run.__name__, "open_check_run"),
            }
        ),
        "uk.full-gates.preflight@1": frozenset(
            {(graph_terminal.__name__, "UKFullGateKernel.run")}
        ),
        "uk.full-gates@1": frozenset(
            {
                (graph_terminal.__name__, "UKFullGateKernel.run"),
                (check_run.__name__, "open_check_run"),
            }
        ),
        "uk.full.national-gates@1": frozenset(
            {
                (graph_national.__name__, "UKNationalGateKernel.run"),
                (check_run.__name__, "open_check_run"),
                (release_certification.__name__, "_manifest_digests"),
            }
        ),
    }
    assert set(namers[registry]) - {"uk.full.bound_spine@1"} == set(
        _GATE_BATTERY_KERNELS
    ) | set(_WHOLE_REGISTRY_KERNELS)
    for ref in _WHOLE_REGISTRY_KERNELS:
        assert registry in _kernel_rule_walks()[ref][ref].walk.met, ref
    assert _kernel_walk(type(kernels["uk.full.national-gates@1"])).met[
        registry
    ] == frozenset(
        {
            (graph_national.__name__, "UKNationalGateKernel.run"),
            (check_run.__name__, "open_check_run"),
        }
    )
    digests = _module_definitions(
        release_certification.__name__, _HELPER_SCOPE
    ).definitions["_manifest_digests"]
    (returned,) = [sub for sub in ast.walk(digests) if isinstance(sub, ast.Return)]
    assert {ast.unparse(value) for value in returned.value.values} == {
        "run.gates_manifest_sha256",
        "run.policy_sha256",
        "run.spec_fingerprint",
    }


def test_the_core_definitions_the_kernels_name_are_listed() -> None:
    """The kernel version of the stage rule's core check (microcosm#931
    review): the definitions of the core modules other than the Frame's that
    the UK graph kernels' own code names are exactly ``_KERNEL_CORE_NAMES``,
    and the executor stores every node's owned cells through the dtype
    tokens' map, as that entry's reason says."""
    named = findings(_kernel_rule_walks()).core_names
    assert named == set(_KERNEL_CORE_NAMES), sorted(named ^ set(_KERNEL_CORE_NAMES))
    patching = _helper_walk(("microcosm.graph.population", "patch"), follow_core=True)
    assert "dtype_for_token" in patching.reach["microcosm.graph.population"]


def test_no_spine_or_national_line_kernel_hashes_the_source_codecs() -> None:
    """The create kernel's ``load_source`` stop keeps the spine's keys off
    microcosm.graph.codecs (microcosm#931 ruling 8): no spine kernel hashes
    it, so an edit to it re-keys no spine node, nor any node downstream of
    the spine through it, and no kernel of the national line, whose root is
    the bound spine checkpoint, hashes it either: each kernel the national
    graph's nodes run, read from that graph, and the readback of its output.
    The shared atomic geography kernels, which read their sources' bytes
    through it, do; the UK registers none of them, since a geography-first
    spine assigns its areas in its own stages and the dense line takes them
    from it (microcosm#931)."""
    from microcosm.build.graph_atomic_geography import AtomicSupportImportKernel
    from microcosm.build.uk_runtime import graph_national
    from microcosm.build.uk_runtime.graph_build import bound_spine_graph
    from microcosm.build.uk_runtime.national_doctrine import uk_doctrine_with_overrides
    from microcosm.graph import codecs
    from test_support.microcosm_build import uk_calibration_run as seam

    spine = uk_registry(graph=uk_spine_graph())
    for ref in spine.refs():
        assert codecs.__name__ not in _hashed_modules(spine.get(ref)), ref
    doctrine, receipt = uk_doctrine_with_overrides(epochs=5)
    national = graph_national.uk_national_graph(
        graph_national.UKNationalBuildConfig(
            calibration_year=2025,
            time_period="2023",
            source_year=2023,
            doctrine=doctrine,
            doctrine_overrides=receipt,
        ),
        spine=bound_spine_graph(seam._frame()),
        spine_population="uk.full.spine_checkpoint",
        review_date="2026-09-10",
    )
    line = {node.kernel for node in national.graph.nodes}
    assert {
        "uk.full.bound_spine@1",
        graph_national.UKNationalGateKernel.ref,
    } <= line
    kernels = _uk_graph_kernels()
    for ref in sorted(line | {graph_national.UKNationalReadbackKernel.ref}):
        assert codecs.__name__ not in _hashed_modules(kernels[ref]), ref
    assert AtomicSupportImportKernel.ref not in kernels
    assert codecs.__name__ in _hashed_modules(AtomicSupportImportKernel())


def test_the_frame_totals_the_uk_corrections_target_are_numpys_sums() -> None:
    """H2 cannot catch an edit to the Frame, which the graph's spine and the
    legacy stage plan both run through (``_FRAME_REASON``). The UK exact-total
    corrections correct a vector until NumPy's sum of it equals a frame's
    ``Weights.total``, so this pins that the total is that same sum, bit for
    bit, on vectors whose pairwise and correctly rounded sums differ
    (microcosm#931 review)."""
    import math

    rng = np.random.default_rng(11)
    differing = 0
    for size in (7, 129, 1_000, 100_003):
        values = rng.lognormal(3.0, 2.0, size)
        total = Weights(values, WeightKind.IMPORTANCE).total
        assert total == float(values.sum())
        differing += total != math.fsum(values)
    assert differing


#: Adapters the spine build installs around a stage's own transform, each with
#: why it computes no value.
_SPINE_BUILD_ADAPTERS: dict[tuple[str, str], str] = {
    ("microcosm.build.uk_runtime.spine_build", "_GraphSourceTransform"): (
        "builds the stage's own transform from the node's declared sources and calls it"
    ),
    ("microcosm.build.uk_runtime.spine_build", "_FRSYearsTransform"): (
        "builds the stage's own transform from the node's declared sources, once "
        "per pooled FRS year through frs_pool, which the stage's node binds "
        "(microcosm#1765)"
    ),
    ("microcosm.build.uk_runtime.spine_build", "_frs_year_rules"): (
        "returns the stage's own transform for one FRS year, or builds it once "
        "per pooled year at that year's survey year through frs_pool, which the "
        "stage's node binds (microcosm#1765)"
    ),
    ("microcosm.build.observation", "ObservedTransform"): (
        "times the wrapped transform's call and records its frames' sizes, and "
        "forwards every other attribute, the declared modules included (checked)"
    ),
}
#: Adapters whose first argument is the stage's own transform, or builds it,
#: and which do not hand the node what that transform declares: the source
#: adapter builds it only when the node runs, after the node is keyed, and the
#: rung sampler declares its own modules alone. What either wraps must live in
#: the stage's module, which the node hashes.
_SPINE_BUILD_WRAPPERS = frozenset(
    {
        ("microcosm.build.uk_runtime.spine_build", "_GraphSourceTransform"),
        ("microcosm.build.uk_runtime.spine_build", "_FRSYearsTransform"),
        ("microcosm.build.uk_runtime.spine_build", "_frs_year_rules"),
        ("microcosm.build.uk_runtime.national_sampling", "UKSampledSpineRootTransform"),
    }
)


class _Install(NamedTuple):
    """One class or factory the spine build installs (``_spine_build_installs``)."""

    stage: str | None
    found: tuple[str, str]
    wrapper: tuple[str, str] | None


def _spine_build_installs() -> list[_Install]:
    """Each class or factory the production spine build installs as a
    stage's transform, seen through the adapters above, the local names it
    assigns and the stage entries a wrapper reads back. ``stage`` is ``None``
    for an adapter it installs around every stage; ``wrapper`` is the
    innermost wrapping adapter (``_SPINE_BUILD_WRAPPERS``) the install sits
    inside, or ``None``."""

    import ast

    from microcosm.build.uk_runtime import spine_build

    module = spine_build.__name__
    tree = ast.parse(Path(spine_build.__file__).read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "prepare_uk_spine_execution"
    )

    def entry(target) -> str | None:
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "implementations"
            and isinstance(target.slice, ast.Constant)
        ):
            return target.slice.value
        return None

    local: dict[str, list] = {}
    entries: dict[str, list] = {}
    for sub in ast.walk(function):
        if not isinstance(sub, ast.Assign) or len(sub.targets) != 1:
            continue
        target = sub.targets[0]
        if isinstance(target, ast.Name):
            local.setdefault(target.id, []).append(sub.value)
            if target.id == "implementations" and isinstance(sub.value, ast.Dict):
                for key, value in zip(sub.value.keys, sub.value.values, strict=True):
                    entries.setdefault(key.value, []).append(value)
        elif entry(target) is not None:
            entries.setdefault(entry(target), []).append(sub.value)
    installs: list[_Install] = []

    def follow(expression, stage, wrapper=None, seen=frozenset()) -> None:
        if isinstance(expression, ast.Lambda):
            follow(expression.body, stage, wrapper, seen)
        elif isinstance(expression, ast.Name) and expression.id not in seen:
            for value in local.get(expression.id, ()):
                follow(value, stage, wrapper, seen | {expression.id})
        elif entry(expression) is not None and ("entry", entry(expression)) not in seen:
            # A wrapper reads back the stage's entry: what was installed there
            # before it now sits inside it.
            for value in entries.get(entry(expression), ()):
                follow(value, stage, wrapper, seen | {("entry", entry(expression))})
        elif isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name):
            found = _resolve(module, expression.func.id, _HELPER_SCOPE)
            if found is None:
                return
            installs.append(_Install(stage, found, wrapper))
            adapts = found in _SPINE_BUILD_ADAPTERS or found in _SPINE_BUILD_WRAPPERS
            if adapts and stage and expression.args:
                inner = found if found in _SPINE_BUILD_WRAPPERS else wrapper
                follow(expression.args[0], stage, inner, seen)

    for sub in ast.walk(function):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
            target = sub.targets[0]
            if isinstance(target, ast.Name) and target.id == "implementations":
                if isinstance(sub.value, ast.Dict):
                    for key, value in zip(
                        sub.value.keys, sub.value.values, strict=True
                    ):
                        follow(value, key.value)
                elif isinstance(sub.value, ast.DictComp):
                    follow(sub.value.value, None)
            elif entry(target) is not None:
                follow(sub.value, entry(target))
    return installs


def test_every_transform_the_spine_build_installs_is_hashed_with_its_stage() -> None:
    """The production spine builds its stages' transforms in spine_build, not
    in graph_kernels, so the rule above, which starts at graph_kernels'
    transforms, does not see them. Each class or factory spine_build
    installs for a stage is defined in the stage's module, declares the
    modules it computes through (``graph_implementation_dependencies``, which
    the stage's node hashes), or is an adapter listed with why it computes no
    value. Inside a wrapping adapter, which hands the node nothing the wrapped
    transform declares, only the stage's own module's classes and the listed
    adapters may be installed (microcosm#931)."""
    import importlib

    from microcosm.build.observation import ObservedTransform
    from microcosm.build.uk_runtime import graph_kernels, national_sampling

    installs = _spine_build_installs()
    assert {install.stage for install in installs if install.stage} == set(
        graph_kernels._STAGE_MODULES
    )
    assert {install.found for install in installs if install.stage is None} == {
        ("microcosm.build.observation", "ObservedTransform")
    }
    # Both wrappers wrap something: every source adapter wraps its stage's
    # transform, and the rung sampler wraps the root's source adapter.
    assert {install.wrapper for install in installs} - {None} == _SPINE_BUILD_WRAPPERS
    unhashed = []
    for stage, (module, name), wrapper in installs:
        own = bool(stage) and module == graph_kernels._stage_module(stage).__name__
        if own or (module, name) in _SPINE_BUILD_ADAPTERS:
            continue
        declared = getattr(
            getattr(importlib.import_module(module), name),
            "graph_implementation_dependencies",
            None,
        )
        if wrapper is not None or not callable(declared):
            unhashed.append((stage, f"{module}.{name}", wrapper))
    assert not unhashed, unhashed
    # The observation adapter hands the node the declared modules of what it
    # wraps, the rung sampler's among them.
    sampler = national_sampling.UKSampledSpineRootTransform(None, fraction=0.1, seed=1)
    observed = ObservedTransform(
        sampler, stage_id="frs_spine", produced_column_count=0, observer=None
    )
    assert hashed_module_names(
        graph_kernels.UKCreateKernel(observed), graph_kernels
    ) == hashed_module_names(graph_kernels.UKCreateKernel(sampler), graph_kernels)


def test_the_sampled_spine_root_hashes_what_it_samples_through(monkeypatch) -> None:
    """The spine build wraps the root's transform in the rung sampler, whose
    code lives in national_sampling and the shared core. The root node hashes
    national_sampling at every rung, since the sampler resets the root's
    indexes at f100 too, and the shared core only below f100, where
    sample_uk_spine_root calls it; there it hashes every module the rule
    finds the sampler computing through (microcosm#931)."""
    from microcosm.build import frame_sampling
    from microcosm.build.uk_runtime import graph_kernels, national_sampling

    plain = hashed_module_names(graph_kernels.UKCreateKernel(), graph_kernels)
    hashed = {}
    for fraction in (1.0, 0.1):
        sampler = national_sampling.UKSampledSpineRootTransform(
            None, fraction=fraction, seed=1
        )
        hashed[fraction] = hashed_module_names(
            graph_kernels.UKCreateKernel(sampler), graph_kernels
        )
    assert hashed[1.0] - plain == {national_sampling.__name__}
    assert hashed[0.1] - plain == {national_sampling.__name__, frame_sampling.__name__}
    reach = _helper_reach((national_sampling.__name__, "UKSampledSpineRootTransform"))
    assert {national_sampling.__name__, frame_sampling.__name__} <= set(reach)
    assert set(reach) <= hashed[0.1], sorted(set(reach) - hashed[0.1])

    # At f100 the root returns before the shared core samples anything.
    def refuse(*args, **kwargs):
        raise AssertionError("f100 must not sample")

    for name in ("sample_frame_households", "normalize_sampled_household_mass"):
        monkeypatch.setattr(national_sampling, name, refuse)
    frame = object()
    assert national_sampling.sample_uk_spine_root(frame, fraction=1.0, seed=1) == (
        frame,
        None,
    )


def test_uk_graph_json_round_trip_is_canonical() -> None:
    graph = uk_spine_graph()
    serialized = graph_to_json(graph)

    assert graph_from_json(serialized) == graph
    assert graph_to_json(graph_from_json(serialized)) == serialized


def test_uk_spine_schema_validates_and_binds_each_materialized_expand_claim() -> None:
    compiled = compile_graph(uk_spine_graph())
    schema = graph_schema(compiled)
    materialized_claims = [
        binding
        for binding in schema["input_bindings"]
        if binding["kind"] == "materialized_expand_output"
    ]
    # Every column an operation declares as an output, by that operation.
    declared_outputs = {
        (operation["id"], output["entity"], output["column"])
        for operation in schema["graph"]["nodes"]
        for output in operation["outputs"]
    }
    operation_ids = {operation["id"] for operation in schema["graph"]["nodes"]}

    assert materialized_claims
    assert validate_graph_schema(schema) == schema
    for claim in materialized_claims:
        # The claimant declares the column it reads from the EXPAND version.
        assert claim["declared_in"] == claim["node"]
        assert (claim["node"], claim["entity"], claim["column"]) in declared_outputs
        assert claim["provider"] == claim["population"]
        assert claim["population"] in operation_ids


def test_conserve_rejects_a_mass_shift_across_household_sizes() -> None:
    # The executor's ledger is person mass: an expansion that conserves the
    # weight entity's mass but shifts it between households of different size
    # cannot pass ``conserve``.  This is the class that refused the SPI support
    # channel on the licensed FRS 2024-25 spine (68.25m -> 65.44m persons).
    with pytest.raises(PopulationError, match="changed stratum"):
        patch(
            _mixed_size_population(),
            _expand_node(),
            _mass_shifting_expand_result(declared=False),
        )


def test_declared_accepts_the_same_expansion_with_the_kernel_ledger() -> None:
    node = Node(
        id="stack",
        kernel="uk.stage.expand.test@1",
        structural=StructuralDelta.EXPAND,
        base="root",
        params=_expand_node().params,
        mass="declared",
    )
    expanded = patch(
        _mixed_size_population(),
        node,
        _mass_shifting_expand_result(declared=True),
    )

    assert expanded.frame.table("person")["person_household_id"].tolist() == [
        10,
        20,
        20,
        30,
    ]
    assert expanded.frame.weights_for("household").total == pytest.approx(3.0)
    record = expanded.mass_ledger[-1]
    assert record.policy == "declared"
    assert record.before_total == pytest.approx(5.0)
    assert record.after_total == pytest.approx(4.5)


def test_spi_support_channel_declares_its_mass_change_and_cgt_clones_conserve() -> None:
    graph = uk_spine_graph(load_country_spec("uk"))

    assert graph.node("spi_support_channel").mass == "declared"
    assert graph.node("cgt_support_split").mass == "conserve"
    assert graph.node("cgt_incidence_clone").mass == "conserve"
    assert graph.node("cgt_incidence_anchor").mass == "conserve"
    assert graph.node("cgt_incidence_anchor").params["expand_cells"] == ()
    assert "cgt_incidence_anchor.owned" not in {node.id for node in graph.nodes}


def test_zero_row_expand_conserves_mass_through_the_executor() -> None:
    """An EXPAND may add no rows and only move weight between incumbent rows."""

    expanded = patch(
        _expand_population(),
        _zero_row_expand_node(),
        _zero_row_expand_result([0.25, 2.75], total=3.0),
    )

    assert expanded.version == "anchor"
    assert expanded.frame.table("person")["person_id"].tolist() == [1, 2]
    assert expanded.frame.table("household")["household_id"].tolist() == [10, 20]
    weights = expanded.frame.weights_for("household")
    assert weights.kind is WeightKind.IMPORTANCE
    np.testing.assert_array_equal(weights.values, np.array([0.25, 2.75]))
    assert weights.total == 3.0
    record = expanded.mass_ledger[-1]
    assert record.operation == "expand"
    assert record.before_total == 3.0
    assert record.after_total == 3.0
    np.testing.assert_array_equal(
        expanded.design_weights["household"], np.array([1.0, 2.0])
    )
    assert expanded.frame.mass_log[-1].declared_factor == 1.0


def test_zero_row_expand_still_refuses_a_shift_across_household_sizes() -> None:
    # Conservation stays on person mass: a zero-row EXPAND that moves weight
    # between households of different size changes the stratum ledger and is
    # rejected, so the anchor can only move mass within same-size pairs.
    with pytest.raises(PopulationError, match="changed stratum"):
        patch(
            _mixed_size_population(),
            _zero_row_expand_node(),
            _zero_row_expand_result([0.5, 2.5], total=3.0),
        )


def test_property_components_reads_cover_the_stage_inputs() -> None:
    """A node receives its declared cells alone, so the declaration must name
    every person column the landlord stage requires (the recipient flag joined
    them with microcosm#840; the 13 October twin build failed at the node
    before the declaration followed)."""
    from microcosm.build.uk_runtime.graph import _STAGE_CONSUMES
    from microcosm.build.uk_runtime.property_components import (
        PROPERTY_COMPONENTS_PERSON_INPUTS,
    )

    declared = _STAGE_CONSUMES["property_components"]
    assert declared is not None
    required = {("person", column) for column in PROPERTY_COMPONENTS_PERSON_INPUTS}
    assert required <= declared, sorted(required - declared)


def test_every_node_reading_the_cgt_income_proxy_reads_loss_relief() -> None:
    """The CGT income proxy takes each person's losses brought forward off
    their trading profit when the frame carries loss relief (microcosm#1095),
    and sums the profit before losses when it does not. A node receives its
    declared cells alone, so every stage whose module calls the proxy, and
    whose surface is finite, declares loss relief: the CGT gains redraw did
    not, and on the H2 fixture it banded gainers with losses brought forward
    on their profit before losses and drew other gains than the legacy plan
    (microcosm#1879). The incidence clone and anchor call it too, and the
    anchor's surface is finite."""
    import ast
    import inspect
    from pathlib import Path

    from microcosm.build.uk_runtime import graph_kernels
    from microcosm.build.uk_runtime.graph import _STAGE_CONSUMES
    from microcosm.build.uk_runtime.hmrc_income import LOSS_RELIEF_COLUMN

    proxy = {"uk_cgt_component_sum_income", "uk_cgt_taxable_income_proxy"}
    runtime = Path(inspect.getfile(graph_kernels)).parent
    readers = {}
    for stage, module in graph_kernels._STAGE_MODULES.items():
        tree = ast.parse((runtime / f"{module}.py").read_text(encoding="utf-8"))
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in proxy
            for node in ast.walk(tree)
        ):
            readers[stage] = _STAGE_CONSUMES.get(stage)
    assert {
        "hmrc_cgt_gains_spine",
        "isa_subscriptions",
        "cgt_incidence_clone",
        "cgt_incidence_anchor",
    } <= set(readers)
    missing = sorted(
        stage
        for stage, consumes in readers.items()
        if consumes is not None and ("person", LOSS_RELIEF_COLUMN) not in consumes
    )
    assert not missing, missing


def test_spi_benefit_coherence_reads_cover_its_work_tests() -> None:
    """The contributory awards' work tests read the copy's earnings and its
    twin's hours, and the receipt reads its pension payments and counts by
    source household: the node gets only its declared cells (the 4 November
    b5j spine failed at the node before the hours followed)."""
    from microcosm.build.uk_runtime.graph import _STAGE_CONSUMES
    from microcosm.build.uk_runtime.spi_benefit_coherence import (
        SPI_PENSION_PAYMENTS_COLUMN,
        SPI_WITHIN_LIMIT_EARNINGS_COLUMNS,
        SPI_WITHIN_LIMIT_HOURS_COLUMN,
        SPI_WITHIN_LIMIT_REPORT_COLUMNS,
    )

    declared = _STAGE_CONSUMES["spi_benefit_coherence"]
    assert declared is not None
    required = {
        ("person", column)
        for column in (
            *SPI_WITHIN_LIMIT_REPORT_COLUMNS,
            *SPI_WITHIN_LIMIT_EARNINGS_COLUMNS,
            SPI_WITHIN_LIMIT_HOURS_COLUMN,
            SPI_PENSION_PAYMENTS_COLUMN,
        )
    } | {("household", "source_household_id")}
    assert required <= declared, sorted(required - declared)


def test_council_tax_localise_reads_its_draw_cells_and_the_support_channels_branch():
    """microcosm#931: the council-tax localisation is given each household's
    draw inputs, drawn area, system and local authority, its bill's provenance
    and the statute's single-adult flag, its true source and clone, and the
    support channel's branch of the copy lineage alone: the later branches'
    columns are not yet written where it runs, and the compiler refuses a
    consumed cell no node owns. Its rewritten bill, rebate and person
    reduction arrive as the rewrite's incumbents."""
    from microcosm.build.uk_runtime.atomic_area_conditioning import (
        SUPPORT_CHANNEL_BRANCH,
    )
    from microcosm.build.uk_runtime.graph import _STAGE_CONSUMES
    from microcosm.build.uk_runtime.household_lineage import (
        GEOGRAPHIC_SUPPORT_BRANCH,
        UK_COPY_LINEAGE,
    )
    from microcosm.build.uk_runtime.spine_council_tax import (
        UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_INPUTS,
        UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES,
    )

    declared = _STAGE_CONSUMES["council_tax_localise"]
    assert declared is not None
    support_channel = next(
        branch.columns
        for branch in UK_COPY_LINEAGE.branches
        if branch.name == SUPPORT_CHANNEL_BRANCH
    )
    assert set(support_channel) == {
        "household_support_channel",
        "household_support_clone_index",
    }
    assert declared == {
        ("household", column)
        for column in (
            "geography_household_key",
            "region",
            "imd_decile",
            "council_tax_band",
            "council_tax_band_observed",
            "atomic_area_code",
            "atomic_area_system",
            "local_authority_code",
            "council_tax_bill_provenance",
            "council_tax_single_adult_raw",
            *support_channel,
            "source_household_id",
            "household_clone_index",
        )
    }
    # The copy layers after it: the CGT and high-value branches.
    later_branches = {
        column
        for branch in UK_COPY_LINEAGE.branches
        if branch.name not in (SUPPORT_CHANNEL_BRANCH, GEOGRAPHIC_SUPPORT_BRANCH)
        for column in branch.columns
    }
    assert later_branches
    assert not {column for _, column in declared} & later_branches
    read = set(UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_INPUTS) - set(
        UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES
    )
    assert {("household", column) for column in read} <= declared


def test_the_housing_shell_reads_no_household_area_column() -> None:
    """microcosm#931: council_tax_localise localises the housing shell's
    council tax on the rows the SPI support channel copied, so the shell's
    bill stays free of the area, or the area would enter it twice. Until the
    shell is given the drawn area, it reads no household area column; the
    change that gives it one replaces this pin with a test that holds the
    shell's council tax free of the area."""
    from microcosm.build.uk_runtime.atomic_area_conditioning import (
        UK_SPINE_AREA_COLUMNS,
    )
    from microcosm.build.uk_runtime.graph import _STAGE_CONSUMES

    declared = _STAGE_CONSUMES["spi_housing_shell"]
    assert declared is not None
    area = {
        ("household", column)
        for column in (
            *UK_SPINE_AREA_COLUMNS,
            "local_authority",
            "brma",
            "in_rural_fuel_duty_relief_area",
        )
    }
    assert not declared & area, (
        "spi_housing_shell reads the household area columns "
        f"{sorted(column for _, column in declared & area)}, and "
        "council_tax_localise would localise an SPI bill that already carries "
        "the area. Replace this pin with a test that holds the shell's council "
        "tax free of the area (microcosm#931, (d) default D-37)."
    )


def test_the_root_types_its_area_carriers_and_geographic_expand_owns_the_sources() -> (
    None
):
    """microcosm#931: the root's IMD decile is an int64 cell and its band flag
    a bool one; the households' source columns are geographic_expand's cells,
    and spi_support_channel, whose copies inherit them, owns none of them."""
    from microcosm.build.uk_runtime.frs_spine import (
        FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
        FRS_IMD_DECILE_COLUMN,
    )

    graph = uk_spine_graph()
    root = {
        (owned.entity, owned.column): owned.dtype
        for owned in graph.node("create_uk_frs").outputs
    }
    assert root[("household", FRS_IMD_DECILE_COLUMN)] == "int64"
    assert root[("household", FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN)] == "bool"

    sources = {
        ("household", column)
        for column in ("source_household_id", "source_year", "source_household_key")
    }
    expand = {
        (owned.entity, owned.column)
        for owned in graph.node("geographic_expand.owned").outputs
    }
    support = {
        (owned.entity, owned.column)
        for owned in graph.node("spi_support_channel.owned").outputs
    }
    assert sources <= expand
    assert sources.isdisjoint(support)


def test_microdf_version_joins_every_spine_nodes_numerical_dependencies() -> None:
    """microcosm#931, O7: microdf-python's installed version ("not-installed"
    without it) is a numerical dependency of the root and of every stage, so
    a microdf change re-keys the spine; it is bound, not declared, until the
    next lock bump."""
    from importlib import metadata

    from microcosm.build.uk_runtime.graph import _numerical_dependency_versions

    try:
        installed = metadata.version("microdf-python")
    except metadata.PackageNotFoundError:
        installed = "not-installed"
    versions = dict(_numerical_dependency_versions())
    assert versions["microdf-python"] == installed

    graph = uk_spine_graph()
    bound = [node for node in graph.nodes if "numerical_dependencies" in node.params]
    assert {node.id for node in bound} >= {"create_uk_frs", "geographic_expand"}
    for node in bound:
        assert dict(node.params["numerical_dependencies"]) == versions, node.id


def test_the_wealth_stage_that_runs_the_area_home_values_is_bitwise() -> None:
    """microcosm#931: the area home values (G8) run inside was_wealth's stage
    kernel, whose numeric class is BITWISE, the class of every spine stage
    (design default C-2). F10, whether the G stages declare the platform-bitwise
    class, is Max's question: a ruling for it changes this pin on purpose."""
    from microcosm.build.uk_runtime.graph_kernels import UKStageKernel
    from microcosm.graph import Numeric

    assert UKStageKernel("was_wealth").capabilities.numeric is Numeric.BITWISE


def test_council_tax_localise_is_bitwise_and_declares_its_cells() -> None:
    """microcosm#931: the council-tax localisation's stage kernel is BITWISE,
    like every spine stage (F10, the platform-bitwise class, is Max's
    question). It writes the kept paid bill and rewrites the bill, the rebate
    and the person council tax reduction, all float64; frs_council_tax writes
    the bill and its provenance, a string cell."""
    from microcosm.build.uk_runtime.graph_kernels import UKStageKernel
    from microcosm.graph import Numeric

    assert UKStageKernel("council_tax_localise").capabilities.numeric is Numeric.BITWISE
    graph = uk_spine_graph()
    assert {
        (owned.entity, owned.column, owned.dtype, owned.rewrite)
        for owned in graph.node("council_tax_localise").outputs
    } == {
        ("household", "council_tax_frs_bill", "float64", False),
        ("household", "council_tax", "float64", True),
        ("household", "council_tax_rebate", "float64", True),
        ("person", "council_tax_benefit_reported", "float64", True),
    }
    assert {
        (owned.entity, owned.column, owned.dtype, owned.rewrite)
        for owned in graph.node("frs_council_tax").outputs
    } == {
        ("household", "council_tax", "float64", False),
        ("household", "council_tax_bill_provenance", "string", False),
    }
    assert graph.node("council_tax_localise.boundary").base == "private_rent.boundary"
