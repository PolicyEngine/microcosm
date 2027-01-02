"""Checked transport bindings with three engine-free adapters in one run."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import microcosm.build.transport.registry as registry_module
from microcosm.build.check_registry import shared_check_bindings
from microcosm.build.transport.codecs import (
    DONOR_SOURCE_CODEC,
    FACTS_SOURCE_CODEC,
    RULESPEC_SOURCE_CODEC,
)
from microcosm.build.transport.registry import (
    binding_relation_dependencies,
    build_transport_registry,
    transport_entity_schema,
)
from microcosm.build.transport.terminal_kernels import EXPORT_SOURCE_CODEC
from microcosm.frame import (
    EntitySchema,
    ExportContract,
    Frame,
    VariableMetadata,
    WeightKind,
    Weights,
)
from microcosm.frame.adapters.axiom import NZ_SCHEMA, AxiomEngine, AxiomPeriod
from microcosm.frame.kernels import SimulateRulesKernel
from microcosm.frame.rules_kernels import SimulateRulesByRefKernel
from microcosm.frame.unit_construction import (
    MultiUnitRule,
    TaxUnitRule,
    UnitDeclaration,
)
from microcosm.graph import (
    Capabilities,
    ContentStore,
    Determinism,
    Graph,
    KernelBase,
    KernelContext,
    KernelRegistry,
    KernelResult,
    Node,
    Numeric,
    Owned,
    SeedSource,
    Slice,
    SourceRef,
    StructuralDelta,
    compile_graph,
    run_graph,
)
from microcosm.graph.codecs import load_raw_bytes
from test_support.microcosm_build.transport_composed import (
    ToyRulesEngine,
    write_rulespec_tree,
)
from test_support.microcosm_build.transport_population import UNIT_RULE

#: The checks Belgium, New Zealand, Armenia and Canada share, by name.
SHARED_BINDINGS = shared_check_bindings()


class _ToyEngine:
    """Pure adapter whose formula and configuration have explicit identities."""

    def __init__(self, root: Path, binding: Mapping, *, offset: float = 0.0):
        self.rulespec_root = root
        self.binding = binding
        self.offset = offset
        self.relation_checks = []

    def cache_identity(self) -> Mapping:
        return {"offset": self.offset}

    def assert_no_relations(self, entity: str) -> None:
        self.relation_checks.append(entity)
        if self._program()["relations"]:
            raise NotImplementedError(f"{self.binding['id']} declares relations")

    def _program(self) -> Mapping:
        return json.loads(
            (self.rulespec_root / self.binding["rulespec_path"]).read_text()
        )

    def variable_metadata(self, name: str) -> VariableMetadata:
        if name not in self.binding["variables"]:
            raise ValueError(f"Unknown toy output {name!r}")
        return VariableMetadata(name, self._program()["entity"], "float", "year")

    def variables(self) -> Sequence[str]:
        return (self._program()["input"],)

    def entity_schema(self) -> EntitySchema:
        return NZ_SCHEMA

    def materialize(
        self, bundle: Frame, variables: Sequence[str], period: int | str
    ) -> Mapping[str, np.ndarray]:
        program = self._program()
        values = bundle.table(program["entity"])[program["input"]].to_numpy(
            dtype=np.float64
        )
        return {
            name: values * program["coefficient"] + self.offset for name in variables
        }

    def export_contract(self) -> ExportContract:
        return ExportContract.empty()

    def write_dataset(self, bundle: Frame, path: str | Path, period: int | str):
        raise NotImplementedError("The toy fixture does not export datasets")


def _fixture(tmp_path: Path):
    root = tmp_path / "rulespec"
    root.mkdir(exist_ok=True)
    rows = []
    for name, entity, column, coefficient in (
        ("main_benefit", "person", "age", 2.0),
        ("pension", "person", "age", 3.0),
        ("housing", "family", "cost", 4.0),
    ):
        payload = json.dumps(
            {
                "entity": entity,
                "input": column,
                "coefficient": coefficient,
                "relations": [],
            },
            sort_keys=True,
        ).encode()
        module = root / f"{name}.yaml"
        module.write_bytes(payload)
        rows.append(
            {
                "id": name,
                "rulespec_path": module.name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "entity": entity,
                "engine_entity": entity.capitalize(),
                "period": "2026-27",
                "variables": [f"toy_{name}"],
            }
        )
    document = {
        "engine": {"commit": "a" * 40, "wheel_sha256": "b" * 64},
        "rulespec": {"commit": "c" * 40},
        "entity_names": {
            "person": "Person",
            "household": "Household",
            "family": "Family",
        },
        "periods": {
            "2026-27": {
                "kind": "tax_year",
                "start": "2026-04-01",
                "end": "2027-03-31",
            }
        },
        "bindings": rows,
    }
    engines = {row["id"]: _ToyEngine(root, row) for row in rows}
    return root, document, engines


def test_registers_available_kernels_and_codecs(tmp_path):
    root, document, engines = _fixture(tmp_path)
    result = build_transport_registry(
        document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
    )
    assert isinstance(
        result.kernels.get("simulate.rules_by_ref@1"), SimulateRulesByRefKernel
    )
    assert "simulate.rules@1" not in result.kernels.refs()
    assert {
        "transport.create@1",
        "transport.boundary@1",
        "geography.assign_atomic@1",
        "targets.compile@1",
        "targets.problem@1",
        "calibrate.ordered_adam@1",
        "diagnostics.calibration@1",
        "export.prepare@1",
        "export.readback@1",
        "transport.package@1",
    } <= set(result.kernels.refs())
    gate = result.kernels.get("gates.battery@1")
    assert all(
        gate.registry[name] is binding for name, binding in SHARED_BINDINGS.items()
    )
    for codec in (
        DONOR_SOURCE_CODEC,
        FACTS_SOURCE_CODEC,
        RULESPEC_SOURCE_CODEC,
        EXPORT_SOURCE_CODEC,
    ):
        assert callable(result.codecs.get(codec))
    assert all(
        engine.relation_checks == [engine.binding["entity"]]
        for engine in engines.values()
    )
    assert len(result.engines) == 3
    assert all(
        json.loads(ref)["engine"] == "python-rules-engine" for ref in result.engines
    )
    with pytest.raises(TypeError):
        result.engine_refs["other"] = "unused"
    with pytest.raises(TypeError):
        result.engines["other"] = engines["housing"]


@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(st.integers(min_value=-20, max_value=20))
def test_added_binding_and_prose_leave_existing_refs_and_hashes_unchanged(
    tmp_path, offset
):
    root, document, engines = _fixture(tmp_path)
    engines["main_benefit"].offset = float(offset)
    first_document = copy.deepcopy(document)
    first_document["bindings"] = first_document["bindings"][:2]
    first = build_transport_registry(
        first_document,
        root,
        unit_rule=UNIT_RULE,
        engines_by_binding={
            name: engines[name] for name in ("main_benefit", "pension")
        },
    )
    document["description"] = "Different explanatory prose"
    document["bindings"][0]["notes"] = "This is not an engine configuration"
    document["periods"]["unused_period"] = {
        "kind": "year",
        "start": "2028-01-01",
        "end": "2028-12-31",
    }
    second = build_transport_registry(
        document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
    )
    assert all(
        second.engine_refs[name] == ref for name, ref in first.engine_refs.items()
    )
    assert first.kernels.implementation_hash(
        "simulate.rules_by_ref@1"
    ) == second.kernels.implementation_hash("simulate.rules_by_ref@1")


@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(st.integers(min_value=1, max_value=30))
def test_adapter_configuration_changes_only_its_reference(tmp_path, offset):
    root, document, engines = _fixture(tmp_path)
    first = build_transport_registry(
        document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
    )
    engines["housing"].offset = float(offset)
    second = build_transport_registry(
        document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
    )
    assert first.engine_refs["housing"] != second.engine_refs["housing"]
    assert first.engine_refs["main_benefit"] == second.engine_refs["main_benefit"]
    assert first.engine_refs["pension"] == second.engine_refs["pension"]
    assert first.kernels.implementation_hash(
        "simulate.rules_by_ref@1"
    ) == second.kernels.implementation_hash("simulate.rules_by_ref@1")


@settings(
    max_examples=8,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(st.binary(min_size=1, max_size=8))
def test_rulespec_tree_bytes_change_refs_without_changing_kernel_hash(tmp_path, edit):
    root, document, engines = _fixture(tmp_path)
    shared = root / "shared-resource.txt"
    shared.write_bytes(b"before")
    first = build_transport_registry(
        document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
    )
    shared.write_bytes(b"after" + edit)
    second = build_transport_registry(
        document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
    )
    assert all(first.engine_refs[name] != second.engine_refs[name] for name in engines)
    assert first.kernels.implementation_hash(
        "simulate.rules_by_ref@1"
    ) == second.kernels.implementation_hash("simulate.rules_by_ref@1")


def test_native_engines_use_pinned_refs_before_relation_compilation(
    tmp_path, monkeypatch
):
    root, document, _ = _fixture(tmp_path)
    document["periods"]["unused_period"] = {
        "kind": "year",
        "start": "2028-01-01",
        "end": "2028-12-31",
    }
    checks = []

    def check(engine, entity):
        assert engine._pinned_tree_sha256 is not None
        assert engine._schema == NZ_SCHEMA
        assert engine._nesting == {"family": "household"}
        assert engine._rulespec_roots == (root.resolve(),)
        assert engine._output_dtypes == "graph"
        assert engine._periods == {
            "2026-27": AxiomPeriod("2026-04-01", "2027-03-31", "tax_year")
        }
        checks.append((engine._module.name, entity))

    def metadata(engine, name):
        row = next(row for row in document["bindings"] if name in row["variables"])
        return VariableMetadata(name, row["entity"], "float", "year")

    monkeypatch.setattr(registry_module, "assert_no_relations", check)
    monkeypatch.setattr(AxiomEngine, "variable_metadata", metadata)
    monkeypatch.setattr(AxiomEngine, "graph_dtype", lambda engine, name: "float64")
    result = build_transport_registry(document, root, unit_rule=UNIT_RULE)
    assert len(checks) == 3
    assert all(isinstance(engine, AxiomEngine) for engine in result.engines.values())
    for row in document["bindings"]:
        ref = json.loads(result.engine_refs[row["id"]])
        assert ref["engine"] == "axiom-rules-engine"
        assert ref["module_sha256"] == row["sha256"]
        assert ref["module"] == row["rulespec_path"]
        assert ref["periods"] == {row["period"]: document["periods"][row["period"]]}


def _relation_manifest():
    return {
        "predicate": "family_member",
        "key": "family_member:0:1",
        "current_slot": 0,
        "related_slot": 1,
        "arguments": ["Family", "Person"],
        "root_entity": "family",
        "related_entity": "person",
        "membership_column": "person_family_id",
        "related_inputs": {"member_income": "income"},
        "cardinality": "many",
        "period": "2026-27",
        "role_column": "person_family_role",
        "roles": ["head", "partner"],
    }


def _native_relation_fixture(tmp_path, monkeypatch):
    root, document, _ = _fixture(tmp_path)
    document["bindings"] = [document["bindings"][-1]]
    row = document["bindings"][0]
    row["relations"] = [_relation_manifest()]
    checks = []

    def check(engine, entity):
        assert engine._pinned_tree_sha256 is not None
        checks.append((entity, tuple(item.to_dict() for item in engine._relations)))

    monkeypatch.setattr(AxiomEngine, "assert_declared_relations", check)
    monkeypatch.setattr(registry_module, "assert_no_relations", lambda *args: None)
    monkeypatch.setattr(
        AxiomEngine,
        "variable_metadata",
        lambda engine, name: VariableMetadata(name, "family", "float", "year"),
    )
    monkeypatch.setattr(AxiomEngine, "graph_dtype", lambda engine, name: "float64")
    return root, document, checks


def test_explicit_relation_is_pinned_and_checked_before_preparation_returns(
    tmp_path, monkeypatch
):
    root, document, checks = _native_relation_fixture(tmp_path, monkeypatch)
    prepared = build_transport_registry(document, root, unit_rule=UNIT_RULE)
    reference = json.loads(prepared.engine_refs["housing"])
    assert reference["relations"] == document["bindings"][0]["relations"]
    assert checks == [("family", tuple(reference["relations"]))]
    engine = prepared.engines[prepared.engine_refs["housing"]]
    # Preparation keeps declarations, never data-derived offsets or arrays.
    assert len(engine._relations) == 1
    assert engine._relations[0].related_inputs == {"member_income": "income"}


@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(st.integers(min_value=1, max_value=30))
def test_relation_input_and_selector_semantics_change_only_own_reference(
    tmp_path, monkeypatch, suffix
):
    root, document, _ = _native_relation_fixture(tmp_path, monkeypatch)
    document["bindings"].append(_fixture(tmp_path)[1]["bindings"][0])
    monkeypatch.setattr(
        AxiomEngine,
        "variable_metadata",
        lambda engine, name: VariableMetadata(
            name,
            next(
                row["entity"]
                for row in document["bindings"]
                if name in row["variables"]
            ),
            "float",
            "year",
        ),
    )
    first = build_transport_registry(document, root, unit_rule=UNIT_RULE)
    row = document["bindings"][0]
    row["relations"][0]["related_inputs"]["member_income"] = f"income_{suffix}"
    second = build_transport_registry(document, root, unit_rule=UNIT_RULE)
    assert first.engine_refs["housing"] != second.engine_refs["housing"]
    row["relations"][0]["roles"] = [f"role_{suffix}"]
    third = build_transport_registry(document, root, unit_rule=UNIT_RULE)
    assert second.engine_refs["housing"] != third.engine_refs["housing"]
    assert (
        first.engine_refs["main_benefit"]
        == second.engine_refs["main_benefit"]
        == third.engine_refs["main_benefit"]
    )
    assert first.kernels.implementation_hash(
        "simulate.rules_by_ref@1"
    ) == third.kernels.implementation_hash("simulate.rules_by_ref@1")


def test_absent_relation_declaration_stays_absent(tmp_path, monkeypatch):
    root, document, _ = _native_relation_fixture(tmp_path, monkeypatch)
    document["bindings"][0].pop("relations")
    prepared = build_transport_registry(document, root, unit_rule=UNIT_RULE)
    reference = json.loads(prepared.engine_refs["housing"])
    assert "relations" not in reference
    assert "views" not in reference
    engine = prepared.engines[prepared.engine_refs["housing"]]
    assert engine._relations is None


def test_relation_dependencies_share_physical_native_inputs(tmp_path, monkeypatch):
    root, document, _ = _native_relation_fixture(tmp_path, monkeypatch)
    binding = document["bindings"][0]
    prepared = build_transport_registry(document, root, unit_rule=UNIT_RULE)
    engine = prepared.engines[prepared.engine_refs["housing"]]
    expected = (
        ("family", "family_id"),
        ("person", "income"),
        ("person", "person_family_id"),
        ("person", "person_family_role"),
        ("person", "person_id"),
    )
    assert (
        binding_relation_dependencies(
            binding, entity_names=document["entity_names"], schema=prepared.schema
        )
        == expected
    )
    assert engine.relation_dependencies("family") == expected
    binding.pop("relations")
    assert (
        binding_relation_dependencies(
            binding, entity_names=document["entity_names"], schema=prepared.schema
        )
        == ()
    )


def test_relation_dependencies_refuse_a_binding_period_mismatch(tmp_path, monkeypatch):
    _, document, _ = _native_relation_fixture(tmp_path, monkeypatch)
    binding = document["bindings"][0]
    binding["relations"][0]["period"] = "2027-28"
    with pytest.raises(ValueError, match="period must equal the binding period"):
        binding_relation_dependencies(
            binding, entity_names=document["entity_names"], schema=NZ_SCHEMA
        )


def test_declared_units_derive_the_same_registry_schema_as_create():
    declaration = MultiUnitRule(
        units=(
            UnitDeclaration(kind="benefit_unit", rule=UNIT_RULE),
            UnitDeclaration(
                kind="tax_unit",
                rule=TaxUnitRule(
                    entity="tax_unit",
                    pairing_eligibility_column="joint_assessment_eligible",
                    provenance={"method": "pinned classification input"},
                ),
            ),
        )
    )
    schema, nesting = transport_entity_schema(declaration)
    assert (schema, nesting) == declaration.entity_schema()
    assert schema.group_entities == ("household", "family", "tax_unit")
    assert nesting == {"family": "household", "tax_unit": "household"}
    assert transport_entity_schema(UNIT_RULE) == transport_entity_schema(
        MultiUnitRule.from_benefit_unit(UNIT_RULE)
    )
    with pytest.raises(TypeError, match="BenefitUnitRule or MultiUnitRule"):
        transport_entity_schema(object())


def test_declared_tax_unit_relation_uses_the_shared_partition_schema(
    tmp_path, monkeypatch
):
    root, document, _ = _native_relation_fixture(tmp_path, monkeypatch)
    declaration = MultiUnitRule(
        units=(
            UnitDeclaration(kind="benefit_unit", rule=UNIT_RULE),
            UnitDeclaration(
                kind="tax_unit",
                rule=TaxUnitRule(
                    entity="tax_unit",
                    pairing_eligibility_column="joint_assessment_eligible",
                    provenance={"method": "pinned classification input"},
                ),
            ),
        )
    )
    document["entity_names"]["tax_unit"] = "TaxUnit"
    binding = document["bindings"][0]
    binding["entity"] = "tax_unit"
    binding["engine_entity"] = "TaxUnit"
    relation = binding["relations"][0]
    relation["root_entity"] = "tax_unit"
    relation["arguments"] = ["TaxUnit", "Person"]
    relation["membership_column"] = "person_tax_unit_id"
    relation["role_column"] = "person_tax_unit_role"
    monkeypatch.setattr(
        AxiomEngine,
        "variable_metadata",
        lambda engine, name: VariableMetadata(name, "tax_unit", "float", "year"),
    )
    prepared = build_transport_registry(document, root, unit_rule=declaration)
    assert (prepared.schema, prepared.nesting) == declaration.entity_schema()
    engine = prepared.engines[prepared.engine_refs["housing"]]
    assert engine._nesting == {"family": "household", "tax_unit": "household"}
    assert ("person", "person_tax_unit_id") in engine.relation_dependencies("tax_unit")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("root_entity", "household", "root_entity"),
        ("related_entity", "household", "related persons"),
        ("membership_column", "person_household_id", "partition membership"),
        ("period", "2027-28", "period"),
        ("arguments", ["Person", "Family"], "arguments"),
        ("cardinality", "maybe", "cardinality"),
        ("current_slot", True, "slot"),
        ("current_slot", 1, "slot"),
        ("key", "family_member:1:0", "key"),
        ("arguments", "Family,Person", "list"),
        ("related_inputs", [], "mapping"),
        ("roles", "head", "list"),
        ("roles", ["head", "head"], "roles"),
        ("role_column", None, "role"),
        ("undocumented", "value", "exactly"),
    ],
)
def test_relation_manifest_validation(tmp_path, monkeypatch, field, value, match):
    root, document, _ = _native_relation_fixture(tmp_path, monkeypatch)
    document["bindings"][0]["relations"][0][field] = value
    with pytest.raises((TypeError, ValueError), match=match):
        build_transport_registry(document, root, unit_rule=UNIT_RULE)


@pytest.mark.parametrize(
    ("problem", "error", "match"),
    [
        ("scalar", TypeError, "list of relation manifests"),
        ("duplicate", ValueError, "repeats a compiled relation key"),
        ("missing", ValueError, "manifests require exactly"),
        ("views", ValueError, "at least one view"),
    ],
)
def test_relation_declaration_refuses_ambiguous_or_future_shapes(
    tmp_path, monkeypatch, problem, error, match
):
    root, document, _ = _native_relation_fixture(tmp_path, monkeypatch)
    row = document["bindings"][0]
    if problem == "scalar":
        row["relations"] = None
    elif problem == "duplicate":
        row["relations"].append(copy.deepcopy(row["relations"][0]))
    elif problem == "missing":
        row["relations"][0].pop("related_inputs")
    else:
        row["views"] = []
    with pytest.raises(error, match=match):
        build_transport_registry(document, root, unit_rule=UNIT_RULE)


def test_injected_axiom_relation_configuration_must_match(tmp_path, monkeypatch):
    root, document, _ = _native_relation_fixture(tmp_path, monkeypatch)
    prepared = build_transport_registry(document, root, unit_rule=UNIT_RULE)
    engine = prepared.engines[prepared.engine_refs["housing"]]
    engine._relations = None
    with pytest.raises(ValueError, match="relations do not match"):
        build_transport_registry(
            document,
            root,
            unit_rule=UNIT_RULE,
            engines_by_binding={"housing": engine},
        )


def test_python_adapter_does_not_claim_native_relation_execution(tmp_path):
    root, document, engines = _fixture(tmp_path)
    document["bindings"][-1]["relations"] = [_relation_manifest()]
    with pytest.raises(TypeError, match="relation manifests require an AxiomEngine"):
        build_transport_registry(
            document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
        )


@pytest.mark.parametrize(
    "problem", ["root", "module", "schema", "periods", "names", "nesting", "dtypes"]
)
def test_injected_axiom_configuration_must_match_the_binding(tmp_path, problem):
    root, document, _ = _fixture(tmp_path)
    periods = {"2026-27": AxiomPeriod("2026-04-01", "2027-03-31", "tax_year")}
    engines = {
        row["id"]: AxiomEngine(
            root / row["rulespec_path"],
            schema=NZ_SCHEMA,
            rulespec_roots=(root,),
            periods=periods,
            entity_names=document["entity_names"],
            nesting={"family": "household"},
            output_dtypes="graph",
        )
        for row in document["bindings"]
    }
    engine = engines["main_benefit"]
    if problem == "root":
        engine._rulespec_roots = (tmp_path,)
    elif problem == "module":
        engine._module = root / "pension.yaml"
    elif problem == "schema":
        engine._schema = EntitySchema(group_entities=("household",))
    elif problem == "periods":
        engine._periods = None
    elif problem == "names":
        engine._entity_names = {"person": "DifferentPerson"}
    elif problem == "nesting":
        engine._nesting = {}
    else:
        engine._output_dtypes = "native"
    with pytest.raises(ValueError, match="rules binding 'main_benefit'"):
        build_transport_registry(
            document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
        )


@pytest.mark.parametrize(
    ("section", "field"),
    [("engine", "commit"), ("engine", "wheel_sha256"), ("rulespec", "commit")],
)
def test_missing_pin_names_the_activation_gap(tmp_path, section, field):
    root, document, engines = _fixture(tmp_path)
    document[section][field] = None
    with pytest.raises(ValueError, match=rf"axiom_rules_bindings\.{section}\.{field}"):
        build_transport_registry(
            document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
        )


@pytest.mark.parametrize(
    ("problem", "match"),
    [
        ("hash", r"rules binding 'main_benefit'\.sha256 does not match"),
        (
            "path",
            r"rules binding 'main_benefit'\.rulespec_path must be a canonical relative path",
        ),
        (
            "period",
            r"rules binding 'main_benefit'\.period 'unmapped' has no explicit period bounds",
        ),
        ("duplicate", r"axiom_rules_bindings\.bindings repeats a binding id"),
        (
            "entity",
            r"rules binding 'main_benefit'\.engine_entity disagrees with entity_names",
        ),
    ],
)
def test_malformed_binding_is_refused(tmp_path, problem, match):
    root, document, engines = _fixture(tmp_path)
    first = document["bindings"][0]
    if problem == "hash":
        first["sha256"] = "d" * 64
    elif problem == "path":
        first["rulespec_path"] = "../outside.yaml"
    elif problem == "period":
        first["period"] = "unmapped"
    elif problem == "duplicate":
        document["bindings"].append(dict(first))
    else:
        first["engine_entity"] = "Family"
    with pytest.raises(ValueError, match=match):
        build_transport_registry(
            document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
        )


@pytest.mark.parametrize("toy", ["registry", "composed"])
def test_injected_adapter_entity_is_independent_of_binding(tmp_path, toy):
    root, document, engines = _fixture(tmp_path)
    if toy == "composed":
        document["bindings"] = write_rulespec_tree(root)
        engines = {row["id"]: ToyRulesEngine(root, row) for row in document["bindings"]}
    first = document["bindings"][0]
    first["entity"] = "family"
    first["engine_entity"] = "Family"
    with pytest.raises(ValueError, match="belongs to another entity"):
        build_transport_registry(
            document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
        )


@pytest.mark.parametrize(
    ("problem", "match"),
    [
        (
            "root",
            "rules binding 'housing' engine root must equal the resolved RuleSpec tree",
        ),
        (
            "schema",
            "rules binding 'housing' engine schema does not match the transport schema",
        ),
        ("relations", "relations"),
        (
            "identity",
            r"rules binding 'housing' injected engine must expose cache_identity\(\)",
        ),
        ("keys", "engines_by_binding must cover exactly the declared binding ids"),
    ],
)
def test_injected_adapter_contract_is_checked(tmp_path, problem, match):
    root, document, engines = _fixture(tmp_path)
    engine = engines["housing"]
    if problem == "root":
        engine.rulespec_root = tmp_path
    elif problem == "schema":
        engine.entity_schema = lambda: EntitySchema(group_entities=("household",))
    elif problem == "relations":
        engine.assert_no_relations = lambda entity: (_ for _ in ()).throw(
            NotImplementedError("relations")
        )
    elif problem == "identity":
        engine.cache_identity = None
    else:
        engines.pop("housing")
    with pytest.raises((TypeError, ValueError, NotImplementedError), match=match):
        build_transport_registry(
            document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
        )


@pytest.mark.parametrize("value", [float("nan"), {1: "key"}, lambda: None])
def test_adapter_identity_uses_closed_canonical_data(tmp_path, value):
    root, document, engines = _fixture(tmp_path)
    engines["housing"].cache_identity = lambda: {"configuration": value}
    with pytest.raises((TypeError, ValueError)):
        build_transport_registry(
            document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
        )


def _frame(document: Mapping) -> Frame:
    return Frame(
        {
            "person": pd.DataFrame(document["person"]).astype("int64"),
            "household": pd.DataFrame(document["household"]).astype("int64"),
            "family": pd.DataFrame(document["family"]).astype(
                {"family_id": "int64", "cost": "float64"}
            ),
        },
        NZ_SCHEMA,
        {
            "household": Weights(
                np.asarray(document["weights"], dtype=np.float64), WeightKind.DESIGN
            )
        },
    )


class _Population(KernelBase):
    ref = "test.registry_population@1"
    capabilities = Capabilities(
        determinism=Determinism.DETERMINISTIC,
        numeric=Numeric.BITWISE,
        seed_source=SeedSource.NONE,
        structural=StructuralDelta.CREATE,
    )

    def run(self, context: KernelContext) -> KernelResult:
        return KernelResult(
            frame=_frame(json.loads(context.sources["population"].read_text()))
        )


def _node(
    row: Mapping, reference: str, kernel: str = SimulateRulesByRefKernel.ref
) -> Node:
    inputs = (Slice("person", ("age",)),)
    if row["entity"] == "family":
        inputs += (Slice("family", ("cost",)),)
    return Node(
        f"toy.rules.{row['id']}",
        kernel,
        sources=("rulespec_nz",),
        inputs=inputs,
        outputs=tuple(
            Owned(row["entity"], name, "float64") for name in row["variables"]
        ),
        params={
            "engine_ref": reference,
            "period": row["period"],
            "variables": tuple(row["variables"]),
        },
    )


def test_three_engines_run_together_and_equal_single_engine_dispatch(tmp_path):
    root, document, engines = _fixture(tmp_path)
    result = build_transport_registry(
        document, root, unit_rule=UNIT_RULE, engines_by_binding=engines
    )
    result.codecs.register_bytes("raw-bytes-v1", load_raw_bytes)
    result.kernels.register(_Population())
    population_path = tmp_path / "population.json"
    population_path.write_text(
        json.dumps(
            {
                "person": {
                    "person_id": [1, 2, 3],
                    "person_household_id": [10, 10, 20],
                    "person_family_id": [100, 100, 200],
                    "age": [20, 5, 70],
                },
                "household": {"household_id": [10, 20]},
                "family": {"family_id": [100, 200], "cost": [12.5, 32.0]},
                "weights": [1.5, 2.5],
            }
        )
    )
    population = Node(
        "toy.create",
        _Population.ref,
        sources=("population",),
        structural=StructuralDelta.CREATE,
        outputs=(Owned("person", "age", "int64"), Owned("family", "cost", "float64")),
    )
    sources = (
        SourceRef("population", "raw-bytes-v1"),
        SourceRef("rulespec_nz", RULESPEC_SOURCE_CODEC),
    )
    nodes = tuple(
        _node(row, result.engine_refs[row["id"]]) for row in document["bindings"]
    )
    graph = Graph("toy.registry", sources, (population, *nodes))
    store = ContentStore(tmp_path / "combined", codecs=result.codecs)
    manifest = run_graph(
        compile_graph(graph),
        sources={"population": population_path, "rulespec_nz": root},
        store=store,
        kernels=result.kernels,
        resume="forbid",
    )
    assert len(manifest.nodes) == 4
    assert all(not node.hit for node in manifest.nodes.values())
    warm = run_graph(
        compile_graph(graph),
        sources={"population": population_path, "rulespec_nz": root},
        store=store,
        kernels=result.kernels,
        resume="require",
    )
    assert all(node.hit for node in warm.nodes.values())
    for row in document["bindings"]:
        ref = result.engine_refs[row["id"]]
        registry = KernelRegistry()
        registry.register(_Population())
        registry.register(SimulateRulesKernel(ref, engines[row["id"]]))
        direct_node = _node(row, ref, SimulateRulesKernel.ref)
        direct_graph = Graph("toy.registry.direct", sources, (population, direct_node))
        direct_store = ContentStore(
            tmp_path / f"direct-{row['id']}", codecs=result.codecs
        )
        direct = run_graph(
            compile_graph(direct_graph),
            sources={"population": population_path, "rulespec_nz": root},
            store=direct_store,
            kernels=registry,
            resume="forbid",
        )
        for variable in row["variables"]:
            coordinate = (row["entity"], variable)
            combined = store.load_column(
                manifest.nodes[direct_node.id].artifacts[coordinate]
            )
            single = direct_store.load_column(
                direct.nodes[direct_node.id].artifacts[coordinate]
            )
            assert combined.to_numpy().tobytes() == single.to_numpy().tobytes()
            assert combined.dtype == single.dtype == np.dtype("float64")
        assert dict(manifest.nodes[direct_node.id].receipt) == dict(
            direct.nodes[direct_node.id].receipt
        )
