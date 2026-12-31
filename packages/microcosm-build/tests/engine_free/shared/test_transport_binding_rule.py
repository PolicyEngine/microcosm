"""Every transport kernel's hash binds what its code computes through.

``source_hash`` does not follow imports, so a node's hash must name every
module whose code can change what the node computes (microcosm#931). The
derived binding rule (``test_support.microcosm_build.derived_binding_rule``),
which test_uk_graph holds the UK stages and kernels to, holds here every
kernel ``build_transport_registry`` registers: the shared transport package
Belgium and New Zealand compose their graphs with, the shared atomic
geography, the ordered solve and the rules kernels. The rule follows what a
kernel's own code names into the module that defines it, to a fixed point,
and each module it reaches must be in what the kernel's key hashes, recorded
at its ``source_hash`` calls.

The transport's own tables say where the rule stops, each entry with a reason
a test below checks: the core modules every node runs through
(``CORE_MODULES``), the core definitions the kernels name
(``KERNEL_CORE_NAMES``), the checks that only refuse
(``REFUSAL_ONLY_HELPERS``), the kernel stops (``KERNEL_STOPS``), the stops one
kernel takes alone (``KERNEL_HALTS``) and the names
the rule may stop at outside a key (``KERNEL_UNBOUND_NAMES``, none). Beside
what a kernel's code names, the rule walks what the registry hands it
(``HANDED_CLASSES``, ``HANDED_VALUES``) and holds what a key binds beyond its
``source_hash`` calls (``KEYS_BEYOND_SOURCE_HASH``). The transport lists no
declaration modules: its kernels read spec data through canonical document
parameters, which their node keys hash, not through a stage contract, and
compute through country_spec's code (the gates manifest, the reference
validators), which the rule follows.

The rule replaced microcosm#1497's per-kernel import record for the transport
compile kernels; test_transport_compile_modules keeps the compile list's own
closure check. What the rule cannot see: a call through an object whose class
the code never names and the tables do not list, a name looked up by a
computed string, and data files read by path. The source codecs are keyed by
their versioned names, not their code, as in the UK.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import importlib
import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from types import FunctionType, MappingProxyType, MethodType, ModuleType

import pytest

import microcosm.build.transport as transport_package
from microcosm.build import (
    check_registry,
    check_run,
    graph_atomic_geography,
    graph_check_runs,
)
from microcosm.build.check_registry import shared_check_bindings
from microcosm.build.transport import (
    binding_identity,
    evidence_kernels,
    gate_kernels,
    population_kernels,
    quantile_kernels,
    registry,
    target_kernels,
)
from microcosm.build.transport.gate_kernels import GateBatteryKernel
from microcosm.build.transport.registry import build_transport_registry
from microcosm.calibrate import artifacts as calibrate_artifacts
from microcosm.calibrate.ordered_kernels import CalibrateOrderedAdamKernel
from microcosm.frame import rules_kernels
from microcosm.frame.rules import RulesEngine
from microcosm.frame.rules_kernels import (
    SimulateCounterfactualKernel,
    SimulateRulesByRefKernel,
    SimulateSolveZeroKernel,
)
from microcosm.graph import SeedSource
from test_support.microcosm_build.derived_binding_rule import (
    FIRST_PARTY_SCOPE,
    GRAPH_RECORD_REASONS,
    BindingRule,
    RuleTables,
    findings,
    hashed_modules,
    kernel_classes_defined,
    module_definitions,
)
from test_support.microcosm_build.transport_composed import (
    ToyRulesEngine,
    toy_rules_bindings,
    write_rulespec_tree,
)
from test_support.microcosm_build.transport_kernels import transport_kernels
from test_support.microcosm_build.transport_population import UNIT_RULE

#: The checks Belgium, New Zealand, Armenia and Canada share, by name.
SHARED_BINDINGS = shared_check_bindings()

#: What catches an edit to the Frame, whose three modules share it.
_FRAME_REASON = (
    "the kernels compute on frames, and the executor holds every population "
    "version in one. The rule asks no transport kernel to hash it, and an "
    "edit to it re-keys only the kernels whose keys name it for their own "
    "reasons (the matrix kernels, the ordered solve, the battery, the rules "
    "kernels and export among them); the transport graph tests, which run "
    "composed graphs through run_graph (test_transport_composed_graph and "
    "test_nz_transport_toy_graph among them), catch an edit that changes a "
    "value on their fixtures, and the Frame's own tests the rest"
)
#: The core modules every node runs through, which the rule neither follows
#: nor asks a kernel to bind, each with what runs through it and what catches
#: an edit to it that would change values. Binding one would re-key every
#: node on any edit to it. They are the modules the executor runs every node
#: through (test_the_core_modules_are_on_every_nodes_path).
CORE_MODULES: dict[str, str] = {
    "microcosm.frame.bundle": f"the Frame: {_FRAME_REASON}",
    "microcosm.frame.schema": f"the Frame's entity schema: {_FRAME_REASON}",
    "microcosm.frame.weights": (
        f"the Frame's typed weights and mass records: {_FRAME_REASON}"
    ),
    "microcosm.graph.executor": (
        "runs every node (run_graph): keys it, projects its declared inputs, "
        "calls its kernel and applies its result. No transport key hashes it; "
        "the transport graph tests run every node of their composed graphs "
        "through it"
    ),
    "microcosm.graph.population": (
        "the executor applies every node's result to its population version "
        "through it (patch); as for the executor, the transport graph tests "
        "apply every result of their composed graphs through it"
    ),
    "microcosm.graph.kernel": (
        "every node's inputs and outputs pass through its KernelContext and "
        "KernelResult, and every transport kernel's implementation hash is "
        "computed through its source_hash, so an edit that changes what that "
        "returns changes every key"
    ),
    "microcosm.graph.keys": (
        "computes every node's key and its artifacts' keys (node_key), so an "
        "edit that changes what it returns changes every key; no transport "
        "kernel reads the generator the executor seeds from a key (none "
        "declares SeedSource.EXECUTOR; checked)"
    ),
    "microcosm.graph.decl": (
        "node_key hashes every node's normative declaration and resolves its "
        "inputs and population version through the compiled graph, as the "
        "executor does, so an edit that changes how a node is declared or "
        "what it reads changes its key"
    ),
}
#: The core modules' definitions the transport kernels' own code names, each
#: with why naming it binds nothing the kernel's key misses
#: (test_the_core_definitions_the_kernels_name_are_listed). The Frame's
#: definitions are the Frame's reason's. The graph's records, enums and
#: constants take the graph's own reasons, which every country shares; the
#: other four rest on the transport's checks.
KERNEL_CORE_NAMES: dict[tuple[str, str], str] = {
    **{
        item: GRAPH_RECORD_REASONS[item]
        for item in (
            ("microcosm.graph.decl", "ArtifactOutput"),
            ("microcosm.graph.decl", "ArtifactType"),
            ("microcosm.graph.decl", "GATE_OUTCOMES"),
            ("microcosm.graph.decl", "Node"),
            ("microcosm.graph.decl", "Ownership"),
            ("microcosm.graph.decl", "ROWS_ALL"),
            ("microcosm.graph.decl", "Slice"),
            ("microcosm.graph.decl", "StructuralDelta"),
            ("microcosm.graph.kernel", "ArtifactValue"),
            ("microcosm.graph.kernel", "Capabilities"),
            ("microcosm.graph.kernel", "Determinism"),
            ("microcosm.graph.kernel", "KernelBase"),
            ("microcosm.graph.kernel", "KernelRole"),
            ("microcosm.graph.kernel", "Numeric"),
            ("microcosm.graph.kernel", "SeedSource"),
        )
    },
    ("microcosm.graph.population", "dtype_for_token"): (
        "maps a node's declared dtype token to the dtype its owned cells are "
        "stored at. The executor stores every node's owned cells at the dtype "
        "it returns (patch, checked), so a kernel that casts its cells through "
        "it first hands the executor what the executor stores anyway, and an "
        "edit to it moves every node's stored dtypes alike: the transport "
        "graph tests catch one on the dtypes their composed graphs carry, and "
        "graph.population's own tests the rest"
    ),
    ("microcosm.graph.kernel", "KernelContext"): (
        "the frozen record of what the executor hands a kernel to read, which "
        "a kernel names to annotate it; it only checks and freezes the fields "
        "the executor fills, and every node's inputs pass through it "
        "(graph.kernel's core reason)"
    ),
    ("microcosm.graph.kernel", "KernelResult"): (
        "the frozen record a kernel returns its outputs in, which holds what "
        "the kernel puts in it and computes nothing; the executor validates "
        "every field and applies it through graph.population's patch "
        "(graph.population's core reason)"
    ),
    ("microcosm.graph.kernel", "source_hash"): (
        "hashes the source files of the modules it is given. The evidence "
        "producers write their own implementation hash, computed through it "
        "(evidence_contract.evidence_implementation_hash), into each evidence "
        "header, and the battery recomputes it only to refuse a header that "
        "claims another; the rules kernels and the second quantile map name "
        "it through the kernel classes they follow whole. An edit that "
        "changes what it returns changes those hashes and every key alike "
        "(graph.kernel's core reason)"
    ),
}
#: Checks that read values only to decide whether to refuse, each with why it
#: cannot change what its caller computes. The rule does not follow them;
#: test_the_refusal_only_helpers_return_and_write_nothing checks each.
REFUSAL_ONLY_HELPERS: dict[tuple[str, str], str] = {
    ("microcosm.build.transport.graph_inputs", "require_outputs"): (
        "refuses a node whose declared typed outputs differ from its kernel's "
        "(artifact_types.KERNEL_OUTPUTS), and returns nothing. The table it "
        "reads types the outputs of every kernel, the problem's and the "
        "diagnostics' among them, whose modules (calibrate.artifacts, "
        "diagnostics.schema) only the kernels that write or read those "
        "outputs compute through (the battery, the ordered solve and the "
        "weights audit among the readers), and the rule holds each of those "
        "to hash them"
    ),
    ("microcosm.build.reference_profiles", "_validate_interval_resolution"): (
        "binds recorded interval scaling to the selected factors, and to the "
        "interval document where it is given one, and refuses on any "
        "mismatch, returning nothing. Target compilation, which the compile "
        "kernels run, gives it no interval document (checked); "
        "calibration.prepare@1 and targets.problem@1, which apply interval "
        "tables, hash reference_intervals"
    ),
}
#: Where the kernel rule stops, each with why a kernel that names the
#: definition need not hash what lies beyond it;
#: test_the_kernel_rule_stops_only_where_its_reasons_hold checks each.
KERNEL_STOPS: dict[tuple[str, str], str] = {
    ("microcosm.build.transport.target_kernels", "_COMPILE_MODULES"): (
        "the imported compile list (compile_modules.transport_compile_modules), "
        "which only implementation hashes read: every reference to it in the "
        "transport package sits inside an implementation_hash (checked). The "
        "walk meets it only because the second quantile map's run names the "
        "first quantile map, whose class it follows whole, that hash included; "
        "the second quantile map hashes the list itself"
    ),
}
#: Where the rule stops for one kernel alone, by kernel ref, each with why
#: that kernel need not hash what lies beyond it;
#: test_the_kernel_halts_hold_where_their_reasons_say checks each.
_DECODED_TARGETS_REASON = (
    "the kernel decodes a calibration problem, whose targets' class, "
    "calibrate.target's Target, names CalibrationHierarchy only for a target "
    "that carries a hierarchy, and calibrate.artifacts' _read_target, which "
    "builds every target a problem decodes to, passes none. The income "
    "evidence kernels' module lists leave the hierarchy out on the same "
    "premise (HIERARCHY_GUARD in test_transport_income_evidence_kernels)"
)
DECODED_TARGET_KERNELS = (
    "transport.native_band_report@1",
    "transport.omission_register@1",
)
#: The check node's stop: the bindings a check run takes when it is given none.
CHECK_RUN_DEFAULT_BINDINGS = ("microcosm.build.check_registry", "check_bindings")
KERNEL_HALTS: dict[str, dict[tuple[str, str], str]] = {
    **{
        ref: {
            ("microcosm.calibrate.hierarchy", "CalibrationHierarchy"): (
                _DECODED_TARGETS_REASON
            )
        }
        for ref in DECODED_TARGET_KERNELS
    },
    "gates.battery@1": {
        CHECK_RUN_DEFAULT_BINDINGS: (
            "the check run looks a country's bindings up only when it is "
            "given none (check_run.open_check_run), and the node gives it its "
            "own, whose source closures its key holds "
            "(KEYS_BEYOND_SOURCE_HASH)"
        )
    },
}
#: Names a kernel reads from a module its key does not hash, each with why.
#: None: every name the rule stops at lies inside its kernel's key.
KERNEL_UNBOUND_NAMES: dict[tuple[str, str], str] = {}

#: The class of the engines build_transport_registry builds, one per rules
#: binding, unless the caller injects pure-Python engines.
ENGINE_CLASS = ("microcosm.frame.adapters.axiom", "AxiomEngine")
_ENGINE_REASON = (
    "build_transport_registry builds each binding's engine as an AxiomEngine "
    "and hands the engine mapping to the three rules kernels and to the "
    "evidence producers' input closure (checked); their code calls the "
    "engines' methods, and names the class only to check an engine's kind"
)
#: Objects the registry hands kernels, whose classes their code need not
#: name, by kernel ref: the class, which the walk follows from the methods the
#: kernel's walk names on it (BindingRule.keyed_walk), and why.
HANDED_CLASSES: dict[str, tuple[tuple[str, str], str]] = {
    ref: (ENGINE_CLASS, _ENGINE_REASON)
    for ref in (
        "simulate.rules_by_ref@1",
        "simulate.counterfactual@1",
        "simulate.solve_zero@1",
        "transport.input_closure@1",
    )
}
#: Definitions the registry hands kernels by value, by kernel ref, which the
#: walk follows from their definitions, and why.
HANDED_VALUES: dict[str, tuple[tuple[str, str], str]] = {
    "gates.battery@1": (
        ("microcosm.build.transport.gate_bindings", "SHARED_CHECK_BINDINGS"),
        "build_transport_registry builds the battery with the shared checks' "
        "bindings (register_gate_kernel over shared_check_bindings(), which "
        "maps these by name; checked), which the battery's code never names: "
        "it evaluates each declared check through its binding",
    ),
}


def _binding_sources(kernel) -> frozenset[str]:
    """The modules whose source the battery's bindings can run, which its
    implementation hash digests (binding_identity.describe)."""

    return frozenset(
        module
        for binding in kernel.registry.values()
        for module in binding_identity.describe(binding)[1]
    )


#: Modules a kernel's key binds beyond its ``source_hash`` calls, by kernel
#: ref: how to read them from the kernel, and why.
KEYS_BEYOND_SOURCE_HASH: dict[str, tuple[Callable[[object], frozenset[str]], str]] = {
    "gates.battery@1": (
        _binding_sources,
        "the battery's implementation hash digests the source closure of each "
        "binding (binding_identity.describe) beside its code's hash, so an "
        "edit to a module a binding can run re-keys it (checked)",
    ),
}

_RULE = BindingRule(
    RuleTables(
        core_modules=CORE_MODULES,
        refusal_only=REFUSAL_ONLY_HELPERS,
        stops=KERNEL_STOPS,
    )
)


def _keyed_walk(ref: str, kernel):
    """One kernel's walk, with what the registry hands it and the stops it
    takes alone, against what its key hashes (``BindingRule.keyed_walk``)."""

    handed_class = HANDED_CLASSES.get(ref)
    handed_value = HANDED_VALUES.get(ref)
    beyond = KEYS_BEYOND_SOURCE_HASH.get(ref)
    return _RULE.keyed_walk(
        kernel,
        halts={**KERNEL_STOPS, **KERNEL_HALTS.get(ref, {})},
        handed_classes=() if handed_class is None else (handed_class[0],),
        handed_values=() if handed_value is None else (handed_value[0],),
        key=() if beyond is None else beyond[0](kernel),
    )


@functools.cache
def _transport_rule_walks() -> MappingProxyType:
    """What the rule holds each transport kernel to, by ref, one label each."""

    return MappingProxyType(
        {
            ref: {ref: _keyed_walk(ref, kernel)}
            for ref, kernel in sorted(transport_kernels().items())
        }
    )


def _package_sources(package) -> list[tuple[str, Path]]:
    """Each module of ``package`` with its file, the package's own included."""

    return [
        (
            package.__name__
            if path.stem == "__init__"
            else f"{package.__name__}.{path.stem}",
            path,
        )
        for path in sorted(Path(package.__file__).parent.glob("*.py"))
    ]


@pytest.fixture(scope="module")
def toy_registry(tmp_path_factory):
    """build_transport_registry itself, built engine-free with the toy
    package's engines, and the engines it was handed, by binding id."""

    root = tmp_path_factory.mktemp("rulespec")
    rows = write_rulespec_tree(root)
    engines = {row["id"]: ToyRulesEngine(root, row) for row in rows}
    prepared = build_transport_registry(
        toy_rules_bindings(rows), root, unit_rule=UNIT_RULE, engines_by_binding=engines
    )
    return prepared, MappingProxyType(engines)


def _holds(root, targets: frozenset[int]) -> bool:
    """Whether ``root`` holds an object whose id is in ``targets``, at any
    depth: through its attributes, slots included, mappings, collections,
    bound methods, partials and closures."""

    pending, seen = [root], set()
    while pending:
        item = pending.pop()
        if id(item) in targets:
            return True
        if id(item) in seen or isinstance(
            item, type | ModuleType | str | bytes | int | float
        ):
            continue
        seen.add(id(item))
        if isinstance(item, Mapping):
            pending.extend((*item.keys(), *item.values()))
        elif isinstance(item, tuple | list | set | frozenset):
            pending.extend(item)
        elif isinstance(item, functools.partial):
            pending.extend((item.func, *item.args, *item.keywords.values()))
        elif isinstance(item, MethodType):
            pending.extend((item.__self__, item.__func__))
        elif isinstance(item, FunctionType):
            for cell in item.__closure__ or ():
                with contextlib.suppress(ValueError):
                    pending.append(cell.cell_contents)
        else:
            pending.extend(getattr(item, "__dict__", {}).values())
            for cls in type(item).__mro__:
                slots = getattr(cls, "__slots__", ())
                for name in (slots,) if isinstance(slots, str) else slots:
                    with contextlib.suppress(AttributeError):
                        pending.append(getattr(item, name))
    return False


def test_the_rule_sees_every_kernel_the_transport_registers(toy_registry) -> None:
    """The kernels the rule walks are every kernel class the transport package
    defines, all registered, and the eight the registry registers from
    elsewhere: the shared atomic geography's four, the ordered solve and the
    three rules kernels. The replicated registration registers each ref with
    the class build_transport_registry registers it with, so a new kernel
    cannot escape the rule, and each table names a registered kernel."""
    kernels = transport_kernels()
    classes = {type(kernel) for kernel in kernels.values()}
    defined = kernel_classes_defined(_package_sources(transport_package))
    assert defined <= classes, sorted(cls.__name__ for cls in defined - classes)
    assert classes - defined == kernel_classes_defined(
        [(graph_atomic_geography.__name__, Path(graph_atomic_geography.__file__))]
    ) | {
        CalibrateOrderedAdamKernel,
        SimulateRulesByRefKernel,
        SimulateCounterfactualKernel,
        SimulateSolveZeroKernel,
    }
    prepared, _ = toy_registry
    assert {
        ref: type(prepared.kernels.get(ref)) for ref in prepared.kernels.refs()
    } == {ref: type(kernel) for ref, kernel in kernels.items()}
    for table in (
        KERNEL_HALTS,
        HANDED_CLASSES,
        HANDED_VALUES,
        KEYS_BEYOND_SOURCE_HASH,
    ):
        assert set(table) <= set(kernels), sorted(set(table) - set(kernels))


def test_every_transport_kernel_hashes_each_helper_it_computes_through() -> None:
    """Each module holding code a transport kernel's own methods, or what the
    registry hands it, can run to compute a value is in what its key really
    hashes, every name the rule stops at lies inside that key or is listed,
    and the listed stops are met (microcosm#931).

    The rule starts at what the kernel runs (its methods by method resolution
    order, without the hash itself, the methods only the hash calls and the
    listed refusal-only methods), stops at the core-module, refusal-only and
    stop tables and at the kernel's own halts, and follows the engines and the
    gate registry the registry hands the kernels that take them
    (``BindingRule.keyed_walk``)."""
    found = findings(_transport_rule_walks())
    assert not found.unhashed, found.unhashed
    assert found.unlisted == set(KERNEL_UNBOUND_NAMES), sorted(
        found.unlisted ^ set(KERNEL_UNBOUND_NAMES)
    )
    listed = set(KERNEL_STOPS).union(*KERNEL_HALTS.values())
    assert found.met == listed, sorted(found.met ^ listed)


@pytest.mark.parametrize(
    ("ref", "helpers"),
    [
        ("takeup.draw@1", {"receipt_contract", "concepts"}),
        ("measure.prorate@1", set()),
        ("pensions.boundary@1", set()),
    ],
)
def test_each_pension_kernel_hashes_the_modules_its_code_calls(ref, helpers) -> None:
    """The draw's numbers depend on the key's spelling and on the hash of a seed."""
    found = {
        module.rpartition(".")[2] for module in hashed_modules(transport_kernels()[ref])
    }
    assert found >= {"pension_kernels", "column_kernels", "graph_inputs", *helpers}
    assert found.isdisjoint({"receipt_contract", "concepts"} - helpers)


def test_the_core_modules_are_on_every_nodes_path() -> None:
    """Each listed core module is on every node's path, as its reason says:
    the walk from run_graph, which keys, runs and patches every node, meets
    each. The key module's reason holds too: no transport kernel reads the
    generator the executor seeds from a node key."""
    off_path = _RULE.core_modules_off_run_graph_path()
    assert not off_path, off_path
    seeded = {
        ref
        for ref, kernel in transport_kernels().items()
        if kernel.capabilities.seed_source is SeedSource.EXECUTOR
    }
    assert not seeded, sorted(seeded)


def test_the_core_definitions_the_kernels_name_are_listed() -> None:
    """The definitions of the core modules other than the Frame's that the
    transport kernels' code names are exactly ``KERNEL_CORE_NAMES``, and the
    executor stores every node's owned cells through the dtype tokens' map,
    as that entry's reason says."""
    named = findings(_transport_rule_walks()).core_names
    assert named == set(KERNEL_CORE_NAMES), sorted(named ^ set(KERNEL_CORE_NAMES))
    patching = _RULE.helper_walk(
        ("microcosm.graph.population", "patch"), follow_core=True
    )
    assert "dtype_for_token" in patching.reach["microcosm.graph.population"]


def test_the_refusal_only_helpers_return_and_write_nothing() -> None:
    """Each listed check returns nothing and writes nothing
    (``writes_nothing``), and target compilation gives the interval check no
    interval document, as its reason says."""
    violations = _RULE.refusal_only_violations()
    assert not violations, violations
    compile_surface = module_definitions(
        target_kernels.__name__, FIRST_PARTY_SCOPE
    ).definitions["compile_target_surface"]
    calls = [
        sub
        for sub in ast.walk(compile_surface)
        if isinstance(sub, ast.Call)
        and getattr(sub.func, "id", None) == "validate_reference_resolution"
    ]
    assert calls
    for call in calls:
        assert "interval_document" not in {item.arg for item in call.keywords}


def test_the_kernel_rule_stops_only_where_its_reasons_hold() -> None:
    """The compile list is met only through the first two quantile maps'
    classes, which the next quantile map's run names, and every reference to it
    in the transport package sits inside an implementation hash."""
    namers: dict[tuple[str, str], set] = {}
    for walks in _transport_rule_walks().values():
        for walk, _ in walks.values():
            for stop, by in walk.met.items():
                if stop in KERNEL_STOPS:
                    namers.setdefault(stop, set()).update(by)
    compile_list = (target_kernels.__name__, "_COMPILE_MODULES")
    assert namers == {
        compile_list: {
            (population_kernels.__name__, "TransportQuantileMapKernel"),
            (quantile_kernels.__name__, "TransportQuantileMapV2Kernel"),
        }
    }
    for module, path in _package_sources(transport_package):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        hashing = {
            id(sub)
            for function in ast.walk(tree)
            if isinstance(function, ast.FunctionDef)
            and function.name == "implementation_hash"
            for sub in ast.walk(function)
        }
        for sub in ast.walk(tree):
            reads = (isinstance(sub, ast.Name) and sub.id == compile_list[1]) or (
                isinstance(sub, ast.Attribute) and sub.attr == compile_list[1]
            )
            if reads and not isinstance(sub.ctx, ast.Store):
                assert id(sub) in hashing, (module, sub.lineno)


def test_the_kernel_halts_hold_where_their_reasons_say() -> None:
    """The evidence kernels' halts are met through calibrate.target's Target
    alone, the class their reason names; without them, the kernel's walk
    reaches the halted modules and nothing else outside its key; and the
    target decoder passes no hierarchy, the premise the income evidence
    kernels' module lists rest on (test_no_decoded_target_carries_a_hierarchy
    there)."""
    kernels = transport_kernels()
    target = ("microcosm.calibrate.target", "Target")
    for ref in DECODED_TARGET_KERNELS:
        halts = KERNEL_HALTS[ref]
        (halted,) = _transport_rule_walks()[ref].values()
        assert {stop: halted.walk.met.get(stop) for stop in halts} == dict.fromkeys(
            halts, frozenset({target})
        ), ref
        unhalted = _RULE.keyed_walk(kernels[ref])
        assert set(unhalted.walk.reach) - unhalted.key == {
            module for module, _ in halts
        }, ref
    assert "hierarchy" not in inspect.getsource(calibrate_artifacts._read_target)


def test_the_check_node_gives_its_check_run_its_own_bindings() -> None:
    """The check node's halt is met through ``open_check_run`` alone, which
    looks a country's bindings up only under ``registry is None``; and the node
    passes its own bindings, which reach it unchanged."""
    ref = "gates.battery@1"
    assert set(KERNEL_HALTS[ref]) == {CHECK_RUN_DEFAULT_BINDINGS}
    (halted,) = _transport_rule_walks()[ref].values()
    assert halted.walk.met[CHECK_RUN_DEFAULT_BINDINGS] == frozenset(
        {(check_run.__name__, "open_check_run")}
    )

    opened = ast.parse(inspect.getsource(check_run.open_check_run))
    lookups = {
        id(sub)
        for sub in ast.walk(opened)
        if isinstance(sub, ast.Name) and sub.id == CHECK_RUN_DEFAULT_BINDINGS[1]
    }
    (default,) = [
        sub
        for sub in ast.walk(opened)
        if isinstance(sub, ast.If) and ast.unparse(sub.test) == "registry is None"
    ]
    assert lookups
    assert lookups <= {id(sub) for sub in ast.walk(default)}

    def passed(source, callee: str) -> list[str]:
        return [
            ast.unparse(keyword.value)
            for call in ast.walk(ast.parse(inspect.cleandoc(source)))
            if isinstance(call, ast.Call) and ast.unparse(call.func) == callee
            for keyword in call.keywords
            if keyword.arg == "registry"
        ]

    node = inspect.getsource(gate_kernels)
    assert passed(node, "run_stage_in_node") == ["self.registry"]
    stage = inspect.getsource(graph_check_runs.run_stage_in_node)
    assert passed(stage, "open_check_run") == ["registry"]


def test_the_registry_hands_the_kernels_what_the_tables_list(toy_registry) -> None:
    """build_transport_registry builds AxiomEngine engines, and no other
    rules-engine class, and hands their mapping to exactly the rules kernels
    and the evidence producers, which hand it to the input closure alone (it
    also returns the mapping, in the TransportRegistry its caller runs the
    graph with), and builds the battery with the transport gate registry: the
    objects ``HANDED_CLASSES`` and ``HANDED_VALUES`` list for those kernels.
    Built with the toy package's engines, the registry's kernels that hold
    one of the engines it was handed, however they hold it, are exactly the
    kernels ``HANDED_CLASSES`` lists."""
    builder = module_definitions(registry.__name__, FIRST_PARTY_SCOPE).definitions[
        "build_transport_registry"
    ]

    def called(node, module: str) -> list[tuple[tuple[str, str] | None, ast.Call]]:
        return [
            (_RULE.resolve(module, sub.func.id), sub)
            for sub in ast.walk(node)
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
        ]

    def handed(node, module: str, argument: str) -> set:
        return {
            callee
            for callee, call in called(node, module)
            if any(
                isinstance(value, ast.Name) and value.id == argument
                for value in (*call.args, *(item.value for item in call.keywords))
            )
        }

    calls = called(builder, registry.__name__)
    protocol = {name for name in vars(RulesEngine) if not name.startswith("_")}
    built = {
        found
        for sub in ast.walk(builder)
        if isinstance(sub, ast.Call)
        for found in _RULE.named(registry.__name__, sub.func)
        if isinstance(
            definition := getattr(importlib.import_module(found[0]), found[1]), type
        )
        and protocol <= set(dir(definition))
    }
    assert built == {ENGINE_CLASS}
    assert handed(builder, registry.__name__, "engine_mapping") == {
        (rules_kernels.__name__, "SimulateRulesByRefKernel"),
        (rules_kernels.__name__, "SimulateCounterfactualKernel"),
        (rules_kernels.__name__, "SimulateSolveZeroKernel"),
        (evidence_kernels.__name__, "register_evidence_kernels"),
        (registry.__name__, "TransportRegistry"),
    }
    producers = module_definitions(
        evidence_kernels.__name__, FIRST_PARTY_SCOPE
    ).definitions["register_evidence_kernels"]
    assert handed(producers, evidence_kernels.__name__, "engines") == {
        (evidence_kernels.__name__, "TransportInputClosureKernel")
    }
    kernels = transport_kernels()
    assert {type(kernels[ref]) for ref in HANDED_CLASSES} == {
        SimulateRulesByRefKernel,
        SimulateCounterfactualKernel,
        SimulateSolveZeroKernel,
        evidence_kernels.TransportInputClosureKernel,
    }
    prepared, engines = toy_registry
    injected = frozenset(map(id, engines.values()))
    holding = {
        ref
        for ref in prepared.kernels.refs()
        if _holds(prepared.kernels.get(ref), injected)
    }
    assert holding == set(HANDED_CLASSES), sorted(holding ^ set(HANDED_CLASSES))
    (battery,) = [
        call
        for callee, call in calls
        if callee == (gate_kernels.__name__, "register_gate_kernel")
    ]
    value = battery.args[1]
    assert isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
    assert not value.args and not value.keywords
    assert _RULE.resolve(registry.__name__, value.func.id) == (
        check_registry.__name__,
        "shared_check_bindings",
    )
    module, name = HANDED_VALUES["gates.battery@1"][0]
    handed = getattr(importlib.import_module(module), name)
    assert list(map(id, shared_check_bindings().values())) == list(map(id, handed))


def test_the_battery_key_binds_its_bindings_sources(monkeypatch) -> None:
    """The modules the battery's key binds beyond its ``source_hash`` calls
    are its bindings' source closures: a changed digest of one of them, which
    its code's hash does not cover, re-keys the battery."""
    kernel = transport_kernels()["gates.battery@1"]
    sources, _ = KEYS_BEYOND_SOURCE_HASH["gates.battery@1"]
    beyond = sorted(sources(kernel) - hashed_modules(kernel))
    assert beyond
    before = GateBatteryKernel(SHARED_BINDINGS).implementation_hash()
    describe = binding_identity.describe

    def edited(binding, *, path: str = "binding"):
        description, digests = describe(binding, path=path)
        return description, {
            module: "0" * 64 if module == beyond[0] else digest
            for module, digest in digests.items()
        }

    monkeypatch.setattr(binding_identity, "describe", edited)
    assert GateBatteryKernel(SHARED_BINDINGS).implementation_hash() != before
