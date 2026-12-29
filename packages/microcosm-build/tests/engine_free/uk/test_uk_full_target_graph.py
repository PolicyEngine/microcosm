"""Actual full graph on synthetic target and engine-source adapters."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.uk_full_target_graph import *

#: The dense line's own population and geography nodes, retired with its
#: sampler, expansion, identity and area draw (microcosm#931).
_RETIRED_DENSE_NODES = (
    "uk.full.sample",
    "uk.full.normalize",
    "uk.full.expand",
    "uk.full.expand.owned",
    "uk.full.identity",
    "uk.full.locations",
    "uk.full.geography_mapping",
    "uk.full.geography_gate",
    "uk.full.geography.assign",
    "uk.full.geography.derive",
    "uk.full.geography.local_authority",
    "uk.full.geography.gate",
)


def test_default_scope_contains_all_levels_and_never_depends_on_k_or_k_small():
    from microcosm.build.uk_runtime.graph import uk_spine_graph

    default = UKFullBuildConfig(calibration_year=2026)
    for config, clones in (
        (default, 1),
        (replace(default, n_clones=3), 3),
        (
            replace(
                default,
                calibration=replace(default.calibration, dataset_households=20),
            ),
            1,
        ),
    ):
        graph = uk_full_graph(
            config,
            spine=uk_spine_graph(source_mode="split", geographic_clones=clones),
        ).graph
        assert graph.node("uk.full.target_selection").params["geography_levels"] is None


def test_the_dense_line_composes_its_pool_on_the_spines_version():
    """The dense line samples, expands, keys and places nothing of its own
    (microcosm#931): its targets read the spine's version, the keep-all pool
    checkpoint follows them on it with no typed edge, and the spine's
    geography key, which geographic_identity writes, spi_copy_areas rewrites
    on the SPI support channel's copies and high_value_home_support on its
    own copies, reaches the pool with no dense node writing it."""
    from microcosm.build.uk_runtime.geographic_clones import (
        GEOGRAPHY_HOUSEHOLD_KEY_COLUMN,
    )
    from microcosm.build.uk_runtime.graph import uk_spine_endpoint, uk_spine_graph

    spine = uk_spine_graph(source_mode="split")
    graph = uk_full_graph(UKFullBuildConfig(calibration_year=2026), spine=spine).graph
    endpoint = uk_spine_endpoint(spine).population
    assert not {node.id for node in graph.nodes} & set(_RETIRED_DENSE_NODES)
    pool = graph.node("uk.full.pool")
    assert pool.base == endpoint
    assert pool.artifact_inputs == ()
    # It conserves mass, so the executor refuses a FILTER that drops a row.
    assert pool.mass == "conserve"
    for node_id in (
        "uk.full.target_compilation",
        "uk.full.target_selection",
        "uk.full.measures",
        "uk.full.problem",
    ):
        assert graph.node(node_id).population == endpoint
    assert GEOGRAPHY_HOUSEHOLD_KEY_COLUMN in next(
        part.columns for part in pool.inputs if part.entity == "household"
    )
    writers = [
        node.id
        for node in graph.nodes
        for owned in node.outputs
        if (owned.entity, owned.column) == ("household", GEOGRAPHY_HOUSEHOLD_KEY_COLUMN)
    ]
    assert writers == [
        "geographic_identity",
        "spi_copy_areas",
        "high_value_home_support.owned",
    ]


def test_the_pool_checkpoint_keeps_every_person():
    """The pool kernel keeps every row of the spine's version: its keep mask
    is True for every person, by person id, on an invented person table
    (microcosm#931)."""
    from types import SimpleNamespace

    import pandas as pd

    from microcosm.build.uk_runtime.graph_population import UKPoolCheckpointKernel

    person = pd.DataFrame(
        {"person_id": [11, 12, 21, 31], "person_household_id": [1, 1, 2, 3]}
    )
    result = UKPoolCheckpointKernel().run(SimpleNamespace(tables={"person": person}))
    assert result.keep.dtype == bool and result.keep.all()
    assert result.keep.index.tolist() == [11, 12, 21, 31]
    assert result.keep.index.name == "person_id"
    assert result.receipt == {"scope": "complete_pool_checkpoint"}


def test_the_measures_take_the_spines_transferred_gate_admission():
    """The measures, the first dense node to read the spine's version, take
    the spine's transferred-gate admission the retired sample node held; a
    spine without gate nodes declares none (microcosm#931)."""
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.graph import uk_spine_graph
    from microcosm.build.uk_runtime.graph_evidence import add_uk_spine_gate_nodes

    gated = add_uk_spine_gate_nodes(
        uk_spine_graph(source_mode="split"),
        spec=load_country_spec("uk"),
        engine_identity="declaration-only",
        release_candidate=True,
    )
    measures = uk_full_graph(
        UKFullBuildConfig(calibration_year=2026), spine=gated
    ).graph.node("uk.full.measures")
    (admission,) = [
        edge for edge in measures.artifact_inputs if edge.name == "spine_gate"
    ]
    assert (admission.producer, admission.artifact) == (
        "spine.gates.transferred",
        "gate_report",
    )
    assert measures.params["spine_gate_phase"] == "transferred"
    assert measures.params["spine_gate_release_candidate"] is True
    assert measures.params["spine_gate_synthetic_smoke"] is False
    plain = uk_full_graph(
        UKFullBuildConfig(calibration_year=2026),
        spine=uk_spine_graph(source_mode="split"),
    ).graph.node("uk.full.measures")
    assert "spine_gate" not in {edge.name for edge in plain.artifact_inputs}
    assert "spine_gate_phase" not in plain.params


def test_a_composed_spine_of_another_clone_count_is_refused():
    """K is the spine's (microcosm#931): a full build configured for another
    clone count than its composed spine makes is refused, naming both."""
    from microcosm.build.uk_runtime.graph import uk_spine_graph

    with pytest.raises(ValueError, match=r"K = 3 .* K = 1"):
        uk_full_graph(
            UKFullBuildConfig(calibration_year=2026, n_clones=3),
            spine=uk_spine_graph(source_mode="split"),
        )


def test_the_measures_bind_the_spines_clone_count_beside_their_engine_blocks():
    """The measures node carries the spine's K, the clone count its engine
    blocks hold the frame to at every block count, beside one or K blocks
    (microcosm#931). Composed directly, the target nodes refuse other blocks
    and a K that is not a positive integer, naming K only."""
    from microcosm.build.uk_runtime.graph import uk_spine_endpoint, uk_spine_graph
    from microcosm.build.uk_runtime.graph_targets import append_uk_target_nodes

    for clones, blocks in ((1, 1), (3, 1), (3, 3)):
        measures = uk_full_graph(
            UKFullBuildConfig(
                calibration_year=2026, n_clones=clones, engine_blocks=blocks
            ),
            spine=uk_spine_graph(source_mode="split", geographic_clones=clones),
        ).graph.node("uk.full.measures")
        assert (
            measures.params["geographic_clones"],
            measures.params["engine_blocks"],
        ) == (clones, blocks)
    spine = uk_spine_graph(source_mode="split", geographic_clones=3)
    common = {
        "population": uk_spine_endpoint(spine).population,
        "calibration_year": 2026,
        "time_period": "2023",
    }
    with pytest.raises(ValueError) as refused:
        append_uk_target_nodes(spine, engine_blocks=2, geographic_clones=3, **common)
    assert str(refused.value) == (
        "Engine blocks must be one or one per geographic clone, K = 3 (microcosm#931)."
    )
    for clones in (0, True, 1.0):
        with pytest.raises(ValueError, match="must be a positive integer"):
            append_uk_target_nodes(spine, geographic_clones=clones, **common)


class _ResolvedError(Exception):
    """The stand-in resolver was reached; nothing past it runs."""


@pytest.mark.parametrize(("blocks", "clones"), [(1, 3), (3, 3), (1, 1)])
def test_the_measures_kernel_hands_its_engine_blocks_the_spines_clone_count(
    monkeypatch, blocks, clones
):
    """The measures kernel passes its geographic_clones parameter, the
    spine's K, to the engine blocks beside its engine_blocks (microcosm#931),
    so the blocks hold the frame to K at every block count."""
    from microcosm.build.uk_runtime import graph_evidence

    seen = []
    frame = object()

    def resolve(resolved, national, **kwargs):
        seen.append((resolved, kwargs["blocks"], kwargs["clones"]))
        raise _ResolvedError

    monkeypatch.setattr(
        graph_evidence, "require_uk_spine_gate_admission", lambda context: None
    )
    monkeypatch.setattr(graph_targets, "context_frame", lambda context: frame)
    monkeypatch.setattr(
        graph_targets,
        "registry_from_payload",
        lambda payload: TargetRegistry([], country="uk"),
    )
    monkeypatch.setattr(graph_targets, "resolve_uk_full_national_problem", resolve)
    context = SimpleNamespace(
        params={"engine_blocks": blocks, "geographic_clones": clones},
        artifacts={
            "surface": SimpleNamespace(
                payload=json.dumps({"calibration_year": 2026, "band_edge_registry": {}})
            ),
            "selection": SimpleNamespace(payload=json.dumps({"registry": {}})),
        },
    )
    with pytest.raises(_ResolvedError):
        graph_targets.UKFullMeasureKernel().run(context)
    assert seen == [(frame, blocks, clones)]


def test_local_surface_selection_keeps_exact_target_periods():
    rows = pd.DataFrame(
        {
            "target_name": ["same", "same", "different"],
            "period": [2025, 2026, 2026],
            "value": [2.0, 3.0, 4.0],
        }
    )
    selected = [
        TargetSpec(
            name="same",
            entity="household",
            measure="count",
            value=3.0,
            period=2026,
            source="fixture",
            family="fixture",
        )
    ]
    actual = graph_targets._selected_local_surface(rows, selected)
    assert actual.to_dict(orient="records") == [
        {"target_name": "same", "period": 2026, "value": 3.0}
    ]


def test_local_problem_targets_come_from_chronicle_with_assignment_rosters(
    target_inputs, toy_ladder
):
    from microcosm.build.uk_runtime.full_problem import build_uk_full_local_problem
    from microcosm.build.uk_runtime.rowwise_dataset import (
        clone_uk_dataset_with_ladder_geography,
    )
    from test_support.microcosm_build.uk_full_population_graph import source_frame

    ladder, _ = toy_ladder
    clone = clone_uk_dataset_with_ladder_geography(
        source_frame(),
        ladder,
        n_clones=10,
        seed=7,
        source_year=2023,
        expected_constituency_vintage="2024_pcon",
    )
    ids = clone.frame.table("household")["household_id"]
    metrics = {
        grain: pd.DataFrame({"households": np.ones(len(ids))}, index=ids)
        for grain in ("constituency", "la")
    }
    local = target_inputs["local"]
    uprating = ledger_targets.uk_census_household_uprating(
        local, {"value": 33.0, "period": 2026}, period=2026
    )
    _, problem, receipt, _, _ = build_uk_full_local_problem(
        SimpleNamespace(result=clone, ladder=ladder),
        local_registry=local,
        national_registry=TargetRegistry([], country="uk"),
        local_metrics=metrics,
        period=2026,
        sample_fraction=1.0,
        reviewed_unbound_higher_targets={},
        census_household_uprating=uprating,
    )
    expected = target_inputs["surface"]()[0].set_index("target_name")["value"]
    actual = problem.target_frame.set_index("target_name")["value"]
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index())
    assert set(actual.index) == {spec.name for spec in local}
    assert receipt["census_household_uprating"]["household_cells"]["cells"] == 10


def test_the_local_problem_binds_scotlands_brma_rows_on_their_partial_grain(
    toy_ladder,
):
    """microcosm#1305 re-review (1305-20): BRMA rows through the problem builder.

    A Scottish household joins its BRMA's cell through its BRMA's S33 code;
    every other household belongs to no BRMA area, so the BRMA row's matrix
    row holds the Scottish clones only, and the full-scale coverage check
    reads Scotland's assigned BRMAs alone.
    """
    from microcosm.build.uk_runtime.full_problem import build_uk_full_local_problem
    from microcosm.build.uk_runtime.rowwise_dataset import (
        clone_uk_dataset_with_ladder_geography,
    )
    from test_support.microcosm_build.uk_full_population_graph import source_frame

    ladder, _ = toy_ladder
    clone = clone_uk_dataset_with_ladder_geography(
        source_frame(),
        ladder,
        n_clones=10,
        seed=7,
        source_year=2023,
        expected_constituency_vintage="2024_pcon",
    )
    household = clone.frame.table("household").copy()
    scottish = household["region"].astype(str).to_numpy() == "SCOTLAND"
    household["brma"] = np.where(scottish, "LOTHIAN", "MAIDSTONE")
    ids = household["household_id"]
    metrics = {
        "constituency": pd.DataFrame({"households": np.ones(len(ids))}, index=ids),
        "brma": pd.DataFrame(
            {"rent/private_rent_brma": np.full(len(ids), 9_000.0)}, index=ids
        ),
    }
    rows = [
        {
            "target_name": f"ons.census.households@{code}",
            "value": 10.0,
            "family": "census_households",
            "area_type": "constituency",
            "area_code": code,
            "metric": "households",
        }
        for code in sorted(set(household["constituency_code"].astype(str)))
    ]
    rows.append(
        {
            "target_name": "ons.rent.private_rent_brma@S33000011",
            "value": 90_000.0,
            "family": "private_rent",
            "area_type": "brma",
            "area_code": "S33000011",
            "metric": "rent/private_rent_brma",
        }
    )
    assignment = SimpleNamespace(
        result=SimpleNamespace(frame=SimpleNamespace(table=lambda entity: household)),
        ladder=ladder,
    )
    _, problem, _, local_bound, _ = build_uk_full_local_problem(
        assignment,
        local_registry=TargetRegistry([], country="uk"),
        national_registry=TargetRegistry([], country="uk"),
        local_metrics=metrics,
        period=2025,
        sample_fraction=1.0,
        reviewed_unbound_higher_targets={},
        selected_surface=pd.DataFrame(rows),
    )
    assert "private_rent/brma" in local_bound
    assert problem.assigned_areas_by_grain["brma"] == tuple(
        "S33000011" if flag else "" for flag in scottish
    )
    brma = problem.target_frame.set_index("target_name").loc[
        "ons.rent.private_rent_brma@S33000011"
    ]
    assert brma["area_type"] == "brma"
    matrix = problem.matrix.tocsr()
    (row,) = np.flatnonzero(
        problem.target_frame["target_name"].to_numpy()
        == "ons.rent.private_rent_brma@S33000011"
    )
    columns = matrix.indices[matrix.indptr[row] : matrix.indptr[row + 1]]
    assert set(columns) == set(np.flatnonzero(scottish)) and scottish.sum() == 10


def test_target_kernel_identity_includes_reconciliation_and_ladder_diagnostics(
    monkeypatch,
):
    hashed = []
    monkeypatch.setattr(
        graph_targets, "source_hash", lambda *objects: hashed.extend(objects) or "test"
    )
    graph_targets.UKFullTargetCompilationKernel().implementation_hash()
    assert graph_targets.cross_grain in hashed
    assert graph_targets.ladder_targets in hashed


def test_joint_surface_keeps_region_rows_as_cross_grain_controls():
    """The joint surface carries the whole national register, region rows
    included, as main's rowwise tool does; a country-only filter left the
    region_over_constituency legs unparented on the first licensed graph build."""
    from microcosm.build.uk_runtime import full_problem
    from microcosm.calibrate import TargetRegistry, TargetSpec

    def spec(name, level, geography_id):
        return TargetSpec(
            name=name,
            entity="person",
            value=1.0,
            measure="age",
            period=2025,
            source="test",
            family="age",
            metadata={
                "contract_target_id": name,
                "geography_level": level,
                "geography_id": geography_id,
            },
        )

    national = TargetRegistry(
        [spec("age_uk", "country", "K02000001"), spec("age_ne", "region", "E12000001")],
        country="uk",
    )
    local = TargetRegistry(
        [spec("age_pcon", "constituency", "E14000530")], country="uk"
    )
    joint = full_problem._joint_surface_registry(local, national)
    assert [s.name for s in joint.specs] == ["age_pcon", "age_uk", "age_ne"]
    assert full_problem._national_contract_target_ids(national) == ("age_ne", "age_uk")


def test_stored_surface_round_trip_restores_the_hierarchy():
    """The local surface crosses the node boundary as JSON; its schema-8
    hierarchy must come back as a CalibrationHierarchy, or the problem assembly
    refuses every hierarchy-bearing target (first licensed graph build)."""
    import json

    import pandas as pd

    from microcosm.build.uk_runtime import graph_targets
    from microcosm.calibrate.hierarchy import CalibrationHierarchy
    from test_support.microcosm_build.uk_hierarchy_fixtures import uk_fixture_hierarchy

    name = "hmrc.self_employment_income.amount@E14001063"
    hierarchy = uk_fixture_hierarchy(
        name, level="constituency", geography_id="E14001063"
    )
    frame = pd.DataFrame(
        [
            {"target_name": name, "value": 1.5, "hierarchy": hierarchy},
            {"target_name": "plain@E14001063", "value": 2.0, "hierarchy": None},
        ]
    )
    payload = json.loads(
        json.dumps(
            {
                "surface": graph_targets._surface_records(frame),
                "surface_columns": frame.columns.tolist(),
            }
        )
    )
    assert isinstance(payload["surface"][0]["hierarchy"], dict)
    restored = graph_targets._surface_frame(payload)
    assert restored.columns.tolist() == frame.columns.tolist()
    assert isinstance(restored["hierarchy"][0], CalibrationHierarchy)
    assert restored["hierarchy"][0] == hierarchy
    assert restored["hierarchy"][1] is None
    assert restored["value"].tolist() == [1.5, 2.0]


def test_the_compiles_unsupported_report_crosses_the_surface_to_the_parity_gate(
    target_inputs, toy_ladder, monkeypatch
):
    """The full-build path of the report, end to end: the target-compilation
    payload writes it beside the compiled registries, the full gate kernel's
    evidence reads it back with integer period keys, and the parity gate then
    reads the unresolved reference as ledger_absent."""

    from microcosm.build.gate_battery import EvidenceContext
    from microcosm.build.uk_runtime import battery_bindings, graph_terminal

    national = target_inputs["national"]
    missing, *resolved = national.specs
    unresolved = {"name": missing.name, "period": 2026, "reason": "no fact"}
    # The compile resolved every reference but one, and reported that one.
    inputs = {
        **target_inputs["inputs"],
        "uk_ledger_compiled_registries": {2026: TargetRegistry(resolved, country="uk")},
        "uk_ledger_compile_unsupported": {2026: (unresolved,)},
    }
    _, ladder_path = toy_ladder

    payload = graph_targets.compile_uk_full_target_surface(inputs, ladder_path)

    # The surface crosses the node boundary as JSON, with string period keys.
    stored = json.dumps(payload)
    assert json.loads(stored)["uk_ledger_compile_unsupported"] == {"2026": [unresolved]}
    assert json.loads(stored)["uk_ledger_compile_local_unsupported"] == {"2026": []}
    evidence = graph_terminal._source_gate_evidence(
        SimpleNamespace(
            artifacts={"surface": SimpleNamespace(payload=stored)},
            params={"spine_stage_names": ("frs_spine",), "review_date": "2026-09-10"},
        ),
        engine=None,
    )
    assert evidence["uk_ledger_compile_unsupported"] == {2026: (unresolved,)}
    assert evidence["uk_ledger_compile_local_unsupported"] == {2026: ()}

    # The fixture still carries the row, signed as ledger_absent.
    monkeypatch.setattr(
        battery_bindings,
        "_load_ledger_compile_parity_fixture",
        lambda resource: national,
    )
    parameters = {
        "fixture_resource": "synthetic.json",
        "target_period": 2026,
        "signed_differences": (
            {
                "fixture_value": missing.value,
                "kind": "ledger_absent",
                "name": missing.name,
                "period": missing.period,
                "reason": "reviewed: the pinned feed no longer resolves it",
            },
        ),
    }
    context = EvidenceContext(artifacts=evidence)
    result = battery_bindings._evaluate_ledger_compile_parity(context, parameters)
    assert result.passed, result.failures
    assert result.details["unsupported_reference_count"] == 1
    # Without the report on the surface, the same signed row changes kind.
    dropped = {**evidence, "uk_ledger_compile_unsupported": {2026: ()}}
    refused = battery_bindings._evaluate_ledger_compile_parity(
        EvidenceContext(artifacts=dropped), parameters
    )
    assert not refused.passed
    assert "changed kind" in refused.failures[0]


def test_the_problem_step_builds_its_local_rows_once(
    target_inputs, toy_ladder, tmp_path, monkeypatch
):
    """The problem step compiles its local-area rows from the local-area
    matrix it builds, and evaluates no local-area target's full-length row;
    its problem holds the bytes the prepared targets compile to in full."""
    from microcosm.build.uk_runtime import full_problem
    from microcosm.calibrate.artifacts import encode_problem
    from microcosm.calibrate.matrix import build_constraint_matrix
    from microcosm.calibrate.target import Target

    matrix_builds = []
    full_length_local_rows = []
    compiles = []
    problem_step_running = False
    real_problem_step = graph_targets.UKFullProblemKernel.run
    real_matrix_builder = full_problem.build_uk_rowwise_local_surface_matrix
    real_constraint_row = Target.constraint_row
    real_compile = graph_targets.compile_uk_full_problem

    def problem_step(self, context):
        nonlocal problem_step_running
        problem_step_running = True
        try:
            return real_problem_step(self, context)
        finally:
            problem_step_running = False

    def counted_matrix_builder(*args, **kwargs):
        if problem_step_running:
            matrix_builds.append(kwargs.get("area_codes_by_grain"))
        return real_matrix_builder(*args, **kwargs)

    def counted_constraint_row(self, frame):
        if problem_step_running and "area_code" in self.metadata:
            full_length_local_rows.append(self.row_name)
        return real_constraint_row(self, frame)

    def recorded_compile(prepared):
        compiled = real_compile(prepared)
        compiles.append((prepared, compiled))
        return compiled

    monkeypatch.setattr(graph_targets.UKFullProblemKernel, "run", problem_step)
    monkeypatch.setattr(graph_targets, "compile_uk_full_problem", recorded_compile)
    monkeypatch.setattr(
        full_problem, "build_uk_rowwise_local_surface_matrix", counted_matrix_builder
    )
    monkeypatch.setattr(Target, "constraint_row", counted_constraint_row)
    _, ladder_path = toy_ladder

    _, manifest, problem = build(tmp_path, ladder_path, None, n_clones=10)

    assert "uk.full.problem" in manifest.nodes
    assert any(
        metadata["materialization"] == "uk_local_surface"
        for metadata in problem.target_metadata
    )
    assert len(matrix_builds) == 1
    assert full_length_local_rows == []
    ((prepared, compiled),) = compiles
    # The national rows are stored rows, read as the local-area rows are.
    national_targets = prepared.target_set.targets[prepared.problem.matrix.shape[0] :]
    assert national_targets
    assert all(hasattr(target.measure, "sparse_entries") for target in national_targets)
    expected = build_constraint_matrix(prepared.frame, prepared.target_set, "household")
    for name in ("data", "indices", "indptr"):
        compiled_array = getattr(compiled.matrix, name)
        expected_array = getattr(expected.matrix, name)
        assert compiled_array.dtype == expected_array.dtype, name
        assert compiled_array.tobytes() == expected_array.tobytes(), name
    household_ids = prepared.problem.household_ids
    assert encode_problem(compiled, entity_ids=household_ids) == encode_problem(
        expected, entity_ids=household_ids
    )
