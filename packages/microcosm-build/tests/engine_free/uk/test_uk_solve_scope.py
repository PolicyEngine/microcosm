"""The UK solve never reads a gate-only register (microcosm#1301).

A second local release build signs build 1's failing cells and areas in the
gate-only registers and must reuse build 1's solve. Every node the solve
depends on keys on the *solve fingerprint* (every packaged resource but
``UK_GATE_ONLY_RESOURCES``), so this suite checks the claim that makes that
sound from both sides: the source names no gate-only file outside the gate
machinery, and editing each one leaves every solve kernel's key unchanged
while the calibrated gates re-key. A solve kernel here is a kernel of the
full (local) line that keys on the solve fingerprint (``_solve_kernels``).

The declared target sets (``spec/target_sets.yaml``, a typed resource of the
spec bundle) are in the solve fingerprint by their normative content, not by
their bytes (microcosm#1755): an edit to their prose or their layout leaves
every solve kernel's key as it was, and an edit to a clause, a level or an
exclusion changes every one of them.

The national line is out of this suite's scope. Its target, problem and gate
kernels (``uk_runtime/graph_national.py``) key on the bytes of every UK
resource, ``load_country_spec("uk").fingerprint``, so an edit to the prose of
the declared target sets re-keys them.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import types
from dataclasses import replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build import country_spec
from microcosm.build.check_registry import check_bindings
from microcosm.build.uk_runtime import battery_bindings, weighted_integrity
from microcosm.build.uk_runtime.graph_evidence import UKSpineGateKernel
from microcosm.build.uk_runtime.graph_targets import (
    UKFullMeasureKernel,
    UKFullProblemKernel,
    UKFullTargetCompilationKernel,
    UKFullTargetSelectionKernel,
)
from microcosm.build.uk_runtime.graph_terminal import (
    UKFullGateKernel,
    UKFullHoldoutKernel,
    UKFullPreflightGateKernel,
)
from microcosm.build.uk_runtime.solve_scope import (
    UK_CONTENT_KEYED_RESOURCES,
    UK_GATE_ONLY_RESOURCES,
    UK_POST_SOLVE_RESOURCES,
    uk_solve_fingerprint,
)
from microcosm.build.uk_runtime.stock_cells import STOCK_CELL_RESOURCES
from microcosm.build.uk_runtime.target_compile_modules import (
    UK_TARGET_COMPILE_MODULE_NAMES,
)
from microcosm.build.uk_runtime.target_sets import (
    UK_TARGET_SETS_RESOURCE,
    uk_target_sets_path,
)
from test_support.paths import paths_for

_PATHS = paths_for("microcosm-build")
_REPOSITORY = _PATHS.repository
_BUILD_SOURCE = _PATHS.package / "src" / "microcosm" / "build"

#: The country packages, ``microcosm/build/<country>/country_package.json``.
_COUNTRIES = frozenset(
    path.parent.name for path in _BUILD_SOURCE.glob("*/country_package.json")
)

#: Names that reach a gate-only register: the loaders and the resource-name
#: constants. A module naming one of these reads (or can read) a gate-only
#: register, whatever country's code it is. A gate-only filename reads one
#: too, unless it names another country's register (``_names_gate_only``).
_GATE_ONLY_READERS = frozenset(
    {
        "uk_default_target_fit_reviewed_exclusions",
        "uk_default_local_target_fit_reviewed_exclusions",
        "uk_default_input_mass_reviewed_exclusions",
        "load_uk_local_area_support_exclusion_register",
        "UK_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE",
        "UK_LOCAL_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE",
        "UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE",
    }
)

#: Every module allowed to name a gate-only register, with the reason. A new
#: reader fails the scan until it is reviewed here: if it is on the solve's
#: path, the file is not gate-only and must leave ``UK_GATE_ONLY_RESOURCES``.
_REVIEWED_READERS = {
    "packages/microcosm-build/src/microcosm/build/uk_runtime/weighted_integrity.py": (
        "defines the register loaders and the resource names"
    ),
    "packages/microcosm-build/src/microcosm/build/uk_runtime/terminal_gates.py": (
        "the cached loaders of the committed target-fit registers"
    ),
    "packages/microcosm-build/src/microcosm/build/uk_runtime/battery_bindings.py": (
        "the terminal gate evaluators, which only the calibrated gates run"
    ),
    "packages/microcosm-build/src/microcosm/build/uk_runtime/__init__.py": (
        "re-exports the area-support register loader"
    ),
    "packages/microcosm-build/src/microcosm/build/uk_runtime/solve_scope.py": (
        "declares the gate-only set"
    ),
    "packages/microcosm-build/src/microcosm/build/uk_runtime/graph_terminal.py": (
        "names the area-support register as a label in the candidate manifest "
        "projected after the build"
    ),
    "packages/microcosm-build/src/microcosm/build/uk_runtime/rowwise_cli.py": (
        "the command line's refusal of a solve-reuse gate clock outside an "
        "in-line sign-off's window, checked before any node runs"
    ),
    "tools/measure_uk_atomic_assignment.py": ("a measurement tool that no build runs"),
    "tools/draft_uk_dense_signoff.py": (
        "the sign-off drafting tool, which writes the registers between builds "
        "(microcosm#1301)"
    ),
}

#: Reviewed readers limited to named functions: graph_terminal also holds the
#: holdout kernel, which is on the solve's path, and rowwise_cli is the
#: shared command surface of both lines.
_READER_SCOPES = {
    "packages/microcosm-build/src/microcosm/build/uk_runtime/graph_terminal.py": {
        "rowwise_candidate_manifest_from_graph"
    },
    "packages/microcosm-build/src/microcosm/build/uk_runtime/rowwise_cli.py": {
        "gate_only_signoffs"
    },
}

#: Modules on the solve's path beyond the target-compile modules: the graph
#: composition, the spine and population, the solve and size stages.
_SOLVE_MODULES = (
    "microcosm.build.uk_runtime.graph",
    "microcosm.build.uk_runtime.graph_build",
    "microcosm.build.uk_runtime.graph_calibration",
    "microcosm.build.uk_runtime.graph_evidence",
    "microcosm.build.uk_runtime.graph_kernels",
    "microcosm.build.uk_runtime.graph_population",
    "microcosm.build.uk_runtime.graph_targets",
    "microcosm.build.uk_runtime.full_measure",
    "microcosm.build.uk_runtime.measure_simulation",
    "microcosm.build.uk_runtime.full_problem",
    "microcosm.build.uk_runtime.full_targets",
    "microcosm.build.uk_runtime.support_floor",
    "microcosm.build.uk_runtime.local_doctrine",
    "microcosm.build.uk_runtime.local_rowwise",
    "microcosm.build.uk_runtime.dataset_size",
    "microcosm.build.uk_runtime.national_doctrine",
    "microcosm.build.uk_runtime.target_weights",
    "microcosm.build.uk_runtime.spine_build",
)

#: The offline generators of the committed solve surfaces.
_SOLVE_GENERATORS = (
    "tools/generate_uk_local_target_references.py",
    "tools/generate_uk_target_references.py",
)


def _module_path(name: str) -> str:
    """The repository path of a first-party module in any workspace package:
    the compile modules include ``microcosm.calibrate`` ones (microcosm#1492)."""
    shard, *rest = name.split(".")[1:]
    relative = Path(*rest).with_suffix(".py")
    source = _REPOSITORY / "packages" / f"microcosm-{shard}" / "src" / "microcosm"
    return str((source / shard / relative).relative_to(_REPOSITORY))


def _code_countries(relative: str) -> frozenset[str]:
    """The countries whose own code the file at repository path ``relative``
    is: the country of the ``<country>_runtime`` package or the country
    package it is in, or each country a tool's file name has as a word.
    Shared code is no one country's, so its set is empty."""

    parts = PurePosixPath(relative).parts
    build = _BUILD_SOURCE.relative_to(_REPOSITORY).parts
    if parts[: len(build)] == build and len(parts) > len(build) + 1:
        return frozenset({parts[len(build)].removesuffix("_runtime")}) & _COUNTRIES
    if parts[:1] == ("tools",):
        return frozenset(PurePosixPath(relative).stem.split("_")) & _COUNTRIES
    return frozenset()


def _docstrings(tree: ast.Module) -> set[int]:
    nodes = [tree] + [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    found = set()
    for node in nodes:
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            found.add(id(body[0].value))
    return found


def _references(
    path: Path,
    readers: frozenset[str] | None = None,
    resources: frozenset[str] | None = None,
    countries: frozenset[str] | None = None,
) -> set[str]:
    """The qualified scopes of ``path`` that name a gate-only register (or,
    with ``readers`` and ``resources``, another excluded set). ``countries``
    are the countries whose own code ``path`` is: by default, those of its
    repository path (``_code_countries``)."""

    readers = _GATE_ONLY_READERS if readers is None else readers
    resources = UK_GATE_ONLY_RESOURCES if resources is None else resources
    if countries is None:
        countries = (
            _code_countries(path.relative_to(_REPOSITORY).as_posix())
            if path.is_relative_to(_REPOSITORY)
            else frozenset()
        )

    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = _docstrings(tree)
    scopes: set[str] = set()

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(
                    child,
                    child.name if scope == "<module>" else f"{scope}.{child.name}",
                )
                continue
            if _names_gate_only(child, docstrings, readers, resources, countries):
                scopes.add(scope)
            visit(child, scope)

    visit(tree, "<module>")
    return scopes


def _names_gate_only(
    node: ast.AST,
    docstrings: set[int],
    readers: frozenset[str] = _GATE_ONLY_READERS,
    resources: frozenset[str] = UK_GATE_ONLY_RESOURCES,
    countries: frozenset[str] = frozenset(),
) -> bool:
    """Whether ``node`` names a gate-only register as code would use it.

    A string is a use when it is a reader's name or a path-like literal
    holding a gate-only filename. Prose that cites a register by name (a
    docstring, or a rationale with spaces in it) reads nothing.

    A filename is the register of the country whose folder the literal puts
    it in. A bare filename is a register of the code's own country
    (``countries``): another country's code names its own register so (the
    US export input-mass register has the UK input-mass register's file
    name, microcosm#2133), and UK or shared code can read the UK's. A
    reader's name reaches the UK's register from any country's code.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        value = node.value
        if id(node) in docstrings or any(character.isspace() for character in value):
            return False
        if value in readers:
            return True
        if not any(name in value for name in resources):
            return False
        folders = _COUNTRIES.intersection(PurePosixPath(value).parts[:-1])
        if folders:
            return "uk" in folders
        return not countries or "uk" in countries
    if isinstance(node, ast.Name):
        return node.id in readers
    if isinstance(node, ast.Attribute):
        return node.attr in readers
    if isinstance(node, ast.alias):
        return node.name in readers or (
            node.asname is not None and node.asname in readers
        )
    return False


@pytest.fixture(scope="module")
def readers() -> dict[str, set[str]]:
    paths = [
        *sorted(_BUILD_SOURCE.rglob("*.py")),
        *sorted(_REPOSITORY.glob("tools/*.py")),
    ]
    found = {}
    for path in paths:
        scopes = _references(path)
        if scopes:
            found[str(path.relative_to(_REPOSITORY))] = scopes
    return found


def _perturbed(*resources: str) -> country_spec.ResolvedCountrySpec:
    """The packaged spec after an edit to the content of each resource: its
    byte hash changes, and so does its content hash when it has one."""

    spec = country_spec.load_country_spec("uk")
    hashes = dict(spec.resource_hashes)
    content = dict(spec.content_hashes)
    for resource in resources:
        hashes[resource] = hashlib.sha256(hashes[resource].encode()).hexdigest()
        if resource in content:
            content[resource] = hashlib.sha256(content[resource].encode()).hexdigest()
    return replace(
        spec,
        resource_hashes=MappingProxyType(hashes),
        content_hashes=MappingProxyType(content),
    )


_TARGET_SETS_SCHEMA = "target_sets.schema.json"


def _with_target_sets(text: str, tmp_path: Path) -> country_spec.ResolvedCountrySpec:
    """The packaged spec with ``text`` as its ``spec/target_sets.yaml``.

    The byte hash is the hash of the text. The content hash is the one the
    loader gives a typed resource: the hash of its normative projection
    (``country_spec.typed_resource_content_sha256``). The other resources are
    as packaged.
    """

    path = tmp_path / "target_sets.yaml"
    path.write_text(text, encoding="utf-8")
    spec = country_spec.load_country_spec("uk")
    return replace(
        spec,
        resource_hashes=MappingProxyType(
            {
                **spec.resource_hashes,
                UK_TARGET_SETS_RESOURCE: hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest(),
            }
        ),
        content_hashes=MappingProxyType(
            {
                **spec.content_hashes,
                UK_TARGET_SETS_RESOURCE: country_spec.typed_resource_content_sha256(
                    path, _TARGET_SETS_SCHEMA
                ),
            }
        ),
    )


# ---------------------------------------------------------------------------
# The declared set
# ---------------------------------------------------------------------------


def test_the_gate_only_set_is_the_gate_registers_in_lockstep():
    spec = country_spec.load_country_spec("uk")
    assert UK_GATE_ONLY_RESOURCES <= set(spec.resources)
    area_support = (
        inspect.signature(
            weighted_integrity.load_uk_local_area_support_exclusion_register
        )
        .parameters["resource"]
        .default
    )
    assert UK_GATE_ONLY_RESOURCES == {
        weighted_integrity.UK_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE,
        weighted_integrity.UK_LOCAL_TARGET_FIT_EXCLUSION_REGISTER_RESOURCE,
        weighted_integrity.UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
        area_support,
    }
    named = {}
    for entry in spec.gates.gates:
        for key in ("reviewed_exclusions_resource", "exclusions_resource"):
            resource = (entry.parameters or {}).get(key)
            if resource is not None:
                named.setdefault(resource, set()).add(entry.phase)
    # Each gate-only register is a gate's own register, read at an end stage
    # only. The degenerate register is a gate register too, but stays
    # solve-scoped by ruling: the release contract pins its digest.
    assert set(named) - UK_GATE_ONLY_RESOURCES == {
        "degenerate_reviewed_exclusions.json"
    }
    assert UK_GATE_ONLY_RESOURCES <= set(named)
    for resource in UK_GATE_ONLY_RESOURCES:
        assert {stage.rpartition(".")[2] for stage in named[resource]} == {"end"}, (
            resource
        )


def test_the_solve_reuse_refusal_reads_every_gate_only_register():
    """A second build is refused a gate clock outside any in-line sign-off's
    window (``rowwise_cli.check_solve_reuse_arguments``, microcosm#1301), so
    the sign-offs it reads must cover every gate-only register, as the local
    line's gates scope them."""
    from microcosm.build.uk_runtime import rowwise_cli

    signoffs = rowwise_cli.gate_only_signoffs()
    assert set(signoffs) == UK_GATE_ONLY_RESOURCES
    for resource, records in signoffs.items():
        for key, record in records.items():
            # The area-support gate window-checks its bound families on
            # every line; every other entry stands on the local line.
            assert record.applies_on("local") or key.startswith(
                "bound_despite_support_floor/"
            ), (resource, key)


def test_no_spine_stage_pins_a_gate_only_register():
    spec = country_spec.load_country_spec("uk")
    pinned = {
        str(artifact["resource"])
        for stage in spec.sources.stages
        for artifact in stage.artifacts
        if "resource" in artifact
    }
    assert not pinned & UK_GATE_ONLY_RESOURCES


def test_every_gate_reading_a_gate_only_register_is_terminal():
    """Bindings whose evaluator reaches a gate-only loader, however
    indirectly within the bindings module, evaluate at the terminal phase."""

    functions = {
        name: value
        for name, value in vars(battery_bindings).items()
        if inspect.isfunction(value) and value.__module__ == battery_bindings.__name__
    }

    def names(code: types.CodeType) -> set[str]:
        used = set(code.co_names)
        for constant in code.co_consts:
            if isinstance(constant, types.CodeType):
                used |= names(constant)
        return used

    used = {name: names(function.__code__) for name, function in functions.items()}
    reading = {name for name, found in used.items() if found & _GATE_ONLY_READERS}
    while True:
        more = {
            name
            for name, found in used.items()
            if name not in reading and found & reading
        }
        if not more:
            break
        reading |= more

    def computes_through(binding) -> set[str]:
        """The names a binding computes through: its evaluator and evidence
        hook, and what its class's evaluate and evidence_payload call (a
        stage receipt check's binding calls the module's functions there)."""

        hooks = {
            getattr(function, "__name__", None)
            for function in (
                getattr(binding, "evaluator", None),
                getattr(binding, "evidence", None),
            )
            if function is not None
        }
        for method in ("evaluate", "evidence_payload"):
            hooks |= names(getattr(type(binding), method).__code__)
        return hooks

    gates = {
        binding.name
        for binding in check_bindings("uk").values()
        if computes_through(binding) & reading
    }
    # Positive control: the scan finds the three register-reading gates.
    assert {"uk_target_fit", "uk_input_mass_parity", "uk_area_support"} <= gates
    phases = {}
    for entry in country_spec.load_country_spec("uk").gates.gates:
        if entry.gate in gates:
            phases.setdefault(entry.gate, set()).add(entry.phase)
    assert phases and all(
        {stage.rpartition(".")[2] for stage in found} == {"end"}
        for found in phases.values()
    ), phases


# ---------------------------------------------------------------------------
# The solve fingerprint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "resource",
    sorted(country_spec.load_country_spec("uk").resource_hashes),
)
def test_only_a_gate_only_edit_leaves_the_solve_fingerprint(resource):
    spec = country_spec.load_country_spec("uk")
    edited = _perturbed(resource)
    assert edited.fingerprint != spec.fingerprint
    assert (uk_solve_fingerprint(edited) == uk_solve_fingerprint(spec)) is (
        resource in UK_GATE_ONLY_RESOURCES | UK_POST_SOLVE_RESOURCES
    )


def test_fingerprint_excluding_refuses_what_it_cannot_honour():
    spec = country_spec.load_country_spec("uk")
    with pytest.raises(ValueError, match="undeclared resource"):
        spec.fingerprint_excluding({"not_a_resource.json"})
    with pytest.raises(ValueError, match="country_package.json"):
        spec.fingerprint_excluding({"country_package.json"})
    with pytest.raises(TypeError, match="collection"):
        spec.fingerprint_excluding("checks.json")
    # The excluded names are bound: another set is another fingerprint, and
    # excluding nothing is not the full fingerprint.
    assert spec.fingerprint_excluding(()) != spec.fingerprint
    excluded = UK_GATE_ONLY_RESOURCES | UK_POST_SOLVE_RESOURCES
    by_content = UK_CONTENT_KEYED_RESOURCES
    solve = uk_solve_fingerprint()
    assert spec.fingerprint_excluding(excluded, by_content=by_content) == solve
    assert (
        spec.fingerprint_excluding(UK_GATE_ONLY_RESOURCES, by_content=by_content)
        != solve
    )
    assert (
        spec.fingerprint_excluding(
            excluded | {"degenerate_reviewed_exclusions.json"}, by_content=by_content
        )
        != solve
    )
    # The resources hashed by content are bound too: the same exclusions with
    # every resource hashed by its bytes is another fingerprint.
    assert spec.fingerprint_excluding(excluded) != solve
    with pytest.raises(ValueError, match="have no content hash"):
        spec.fingerprint_excluding(excluded, by_content={"checks.json"})
    with pytest.raises(ValueError, match="both excluded and hashed by content"):
        spec.fingerprint_excluding(excluded | by_content, by_content=by_content)
    with pytest.raises(TypeError, match="collection"):
        spec.fingerprint_excluding(excluded, by_content=UK_TARGET_SETS_RESOURCE)


# ---------------------------------------------------------------------------
# Kernel keys
# ---------------------------------------------------------------------------


def _solve_kernels():
    """The kernels of the full (local) line that key on the solve fingerprint.

    The national kernels are not here: they key on the byte fingerprint of
    every UK resource, so each case below would re-key them.
    """

    return {
        "target_compilation": UKFullTargetCompilationKernel(),
        "target_selection": UKFullTargetSelectionKernel(),
        "measures": UKFullMeasureKernel(),
        "problem": UKFullProblemKernel(),
        "preflight": UKFullPreflightGateKernel(
            coverage_engine=object(), engine_identity="fixture"
        ),
        "holdout": UKFullHoldoutKernel(),
        "spine_gates": UKSpineGateKernel(
            gates=None, engine=object(), engine_identity="fixture"
        ),
    }


@pytest.fixture
def stand_in_dependency_versions(monkeypatch):
    """The holdout hashes its dependencies' versions; the engine-free
    environment lacks policyengine-uk, so absent ones read as a stand-in."""
    from importlib import metadata

    installed = metadata.version

    def version(distribution):
        try:
            return installed(distribution)
        except metadata.PackageNotFoundError:
            return "0+stand-in"

    monkeypatch.setattr(metadata, "version", version)


def _hashes(monkeypatch, *resources, spec=None):
    """Every solve kernel's key and the calibrated gates' key: on the packaged
    spec, after an edit to ``resources``, or on ``spec``."""

    calibrated = UKFullGateKernel(coverage_engine=object(), engine_identity="fixture")
    with monkeypatch.context() as patch:
        if resources or spec is not None:
            edited = _perturbed(*resources) if spec is None else spec
            patch.setattr(
                country_spec, "_load_packaged_country_spec", lambda _country: edited
            )
        solve = {
            name: kernel.implementation_hash()
            for name, kernel in _solve_kernels().items()
        }
        return solve, calibrated.implementation_hash()


@pytest.mark.parametrize("resource", sorted(UK_GATE_ONLY_RESOURCES))
def test_a_gate_only_edit_rekeys_the_calibrated_gates_and_no_solve_kernel(
    resource, monkeypatch, stand_in_dependency_versions
):
    solve, calibrated = _hashes(monkeypatch)
    edited_solve, edited_calibrated = _hashes(monkeypatch, resource)
    assert edited_solve == solve
    assert edited_calibrated != calibrated


def test_a_solve_scoped_edit_rekeys_every_solve_kernel(
    monkeypatch, stand_in_dependency_versions
):
    solve, calibrated = _hashes(monkeypatch)
    edited_solve, edited_calibrated = _hashes(
        monkeypatch, "calibration_measure_exclusions.json"
    )
    assert {name for name in solve if edited_solve[name] == solve[name]} == set()
    assert edited_calibrated != calibrated


# ---------------------------------------------------------------------------
# The declared target sets: in the solve fingerprint by content
# ---------------------------------------------------------------------------


def _target_sets() -> dict:
    """The packaged file as authored: parsed, before defaults and sorting."""

    from microcosm.build.spec_engine import load_yaml12_file

    return load_yaml12_file(uk_target_sets_path())


def _as_text(raw: dict) -> str:
    """``raw`` as a file. JSON is YAML 1.2, so the strict reader takes it."""

    return json.dumps(raw, indent=1, ensure_ascii=False) + "\n"


def _full_levels(raw: dict) -> dict:
    """The full build's selection by level: the first product's one mode."""

    (mode,) = raw["products"][0]["modes"]
    assert (raw["products"][0]["id"], mode["id"]) == ("full", "levels")
    return mode


def _calibration_lines(raw: dict) -> list:
    product = raw["products"][1]
    assert product["id"] == "calibration_line"
    return product["modes"]


def _reworded(raw: dict) -> str:
    """Every description and rationale of the file, with words added."""

    raw["description"] += " More words."
    raw["level_rule"]["rationale"] += " More words."
    for product in raw["products"]:
        for mode in product["modes"]:
            mode["description"] += " More words."
            for entry in (*mode["compiled"], *mode.get("built", ())):
                entry["rationale"] += " More words."
    return _as_text(raw)


def _reformatted(raw: dict) -> str:
    """The same declarations in another layout: JSON in place of block YAML,
    another indent, no final newline, and the fields of every object in the
    reverse order."""

    def relaid(node):
        if isinstance(node, dict):
            return {key: relaid(node[key]) for key in reversed(node)}
        if isinstance(node, list):
            return [relaid(item) for item in node]
        return node

    relaid_raw = relaid(raw)
    assert list(relaid_raw) != list(raw)
    return json.dumps(relaid_raw, indent=4, ensure_ascii=False)


def _level_names_reordered(raw: dict) -> str:
    """The names in a list of levels are a set: their order is not content."""

    raw["level_rule"]["values"].reverse()
    return _as_text(raw)


def _level_added(raw: dict) -> str:
    raw["level_rule"]["values"].append("ward")
    return _as_text(raw)


def _clause_level_changed(raw: dict) -> str:
    _full_levels(raw)["compiled"][0]["levels"] = ["region"]
    return _as_text(raw)


def _clause_family_changed(raw: dict) -> str:
    _full_levels(raw)["compiled"][0]["families"] = ["tax"]
    return _as_text(raw)


def _exclusion_removed(raw: dict) -> str:
    del _calibration_lines(raw)[0]["compiled"][0]["exclude"]
    return _as_text(raw)


def _clauses_reordered(raw: dict) -> str:
    _full_levels(raw)["compiled"].reverse()
    return _as_text(raw)


def _modes_reordered(raw: dict) -> str:
    """The calibration lines are in declared order: a refusal lists them."""

    _calibration_lines(raw).reverse()
    return _as_text(raw)


def test_the_packaged_target_sets_have_the_content_hash_of_the_bundle():
    """The solve keys on the hash the bundle gives the typed resource, and the
    builds read the object the bundle holds."""

    spec = country_spec.load_country_spec("uk")
    assert UK_CONTENT_KEYED_RESOURCES == {UK_TARGET_SETS_RESOURCE}
    assert UK_CONTENT_KEYED_RESOURCES <= set(spec.resources)
    assert not UK_CONTENT_KEYED_RESOURCES & (
        UK_GATE_ONLY_RESOURCES | UK_POST_SOLVE_RESOURCES
    )
    # Every typed resource has a content hash, and no legacy JSON file has.
    typed = {row.path for row in spec.resource_rows if row.kind != "legacy_json"}
    assert set(spec.content_hashes) == typed
    assert spec.content_hashes[UK_TARGET_SETS_RESOURCE] == (
        country_spec.typed_resource_content_sha256(
            uk_target_sets_path(), _TARGET_SETS_SCHEMA
        )
    )
    assert spec.resolved_spec.domain("target_sets").to_wire() == (
        country_spec.load_country_target_sets("uk")
    )


def test_the_unedited_target_sets_text_gives_the_packaged_hashes(tmp_path):
    """The helper that edits the file gives the loader's own hashes."""

    spec = country_spec.load_country_spec("uk")
    text = uk_target_sets_path().read_text(encoding="utf-8")
    same = _with_target_sets(text, tmp_path)
    assert same.resource_hashes == spec.resource_hashes
    assert same.content_hashes == spec.content_hashes
    # The same declarations as JSON have other bytes and the same content.
    as_json = _with_target_sets(_as_text(_target_sets()), tmp_path)
    assert as_json.resource_hashes != spec.resource_hashes
    assert as_json.content_hashes == spec.content_hashes


@pytest.mark.parametrize("edit", [_reworded, _reformatted, _level_names_reordered])
def test_a_target_set_prose_or_layout_edit_rekeys_no_solve_kernel(
    edit, tmp_path, monkeypatch, stand_in_dependency_versions
):
    spec = country_spec.load_country_spec("uk")
    edited = _with_target_sets(edit(_target_sets()), tmp_path)
    assert edited.resource_hashes != spec.resource_hashes
    assert edited.fingerprint != spec.fingerprint
    assert uk_solve_fingerprint(edited) == uk_solve_fingerprint(spec)

    solve, calibrated = _hashes(monkeypatch)
    edited_solve, edited_calibrated = _hashes(monkeypatch, spec=edited)
    assert edited_solve == solve
    # The calibrated gates key on every byte of the package.
    assert edited_calibrated != calibrated


@pytest.mark.parametrize(
    "edit",
    [
        _level_added,
        _clause_level_changed,
        _clause_family_changed,
        _exclusion_removed,
        _clauses_reordered,
        _modes_reordered,
    ],
)
def test_a_target_set_content_edit_rekeys_every_solve_kernel(
    edit, tmp_path, monkeypatch, stand_in_dependency_versions
):
    spec = country_spec.load_country_spec("uk")
    edited = _with_target_sets(edit(_target_sets()), tmp_path)
    assert uk_solve_fingerprint(edited) != uk_solve_fingerprint(spec)

    solve, calibrated = _hashes(monkeypatch)
    edited_solve, edited_calibrated = _hashes(monkeypatch, spec=edited)
    assert {name for name in solve if edited_solve[name] == solve[name]} == set()
    assert edited_calibrated != calibrated


# ---------------------------------------------------------------------------
# The source scan
# ---------------------------------------------------------------------------


def test_only_reviewed_modules_name_a_gate_only_register(readers):
    present = {path for path in _REVIEWED_READERS if (_REPOSITORY / path).is_file()}
    assert set(readers) == present, {
        "unreviewed": sorted(set(readers) - present),
        "stale": sorted(present - set(readers)),
    }
    for path, allowed in _READER_SCOPES.items():
        assert readers[path] <= allowed, (path, readers[path])


def test_no_solve_module_or_generator_names_a_gate_only_register(readers):
    solve = {
        _module_path(name)
        for name in (*UK_TARGET_COMPILE_MODULE_NAMES, *_SOLVE_MODULES)
    }
    assert all((_REPOSITORY / path).is_file() for path in solve), sorted(
        path for path in solve if not (_REPOSITORY / path).is_file()
    )
    assert not solve & set(readers)
    assert not set(_SOLVE_GENERATORS) & set(readers)
    assert all((_REPOSITORY / path).is_file() for path in _SOLVE_GENERATORS)


def test_the_scan_sees_a_reader_that_prose_does_not_make(tmp_path):
    """Control: a loader call, an imported loader and path literals are found;
    the same names in a docstring or a cited rationale are not."""
    module = tmp_path / "module.py"
    module.write_text(
        '"""Reads local_area_support_exclusions.json, in prose."""\n'
        "from somewhere import uk_default_target_fit_reviewed_exclusions\n"
        "def documented():\n"
        '    """uk_default_input_mass_reviewed_exclusions, in prose."""\n'
        '    return "deferred (see uk/local_area_support_exclusions.json)"\n'
        "def reader():\n"
        "    return uk_default_input_mass_reviewed_exclusions()\n"
        "class Holder:\n"
        "    def literal(self):\n"
        '        return "target_fit_reviewed_exclusions.json"\n'
        "    def path(self):\n"
        '        return "uk/local_area_support_exclusions.json"\n'
    )
    assert _references(module) == {
        "<module>",
        "reader",
        "Holder.literal",
        "Holder.path",
    }


#: How a module can name a gate-only register, with whether the scan finds
#: that use in UK or shared code, and in another country's code.
_USES = {
    "reader name": ("def scope():\n    return {reader}()\n", True, True),
    "imported reader": ("from somewhere import {reader}\n", True, True),
    "reader attribute": (
        "def scope(module):\n    return module.{reader}()\n",
        True,
        True,
    ),
    "reader name in a string": (
        'def scope(module):\n    return getattr(module, "{reader}")\n',
        True,
        True,
    ),
    "bare filename": ('def scope():\n    return "{resource}"\n', True, False),
    "filename in the UK's folder": (
        'def scope():\n    return "microcosm/build/uk/{resource}"\n',
        True,
        True,
    ),
    "filename in another country's folder": (
        'def scope():\n    return "{other}/{resource}"\n',
        False,
        False,
    ),
    "prose": (
        'def scope():\n    """Reads {resource} through {reader}."""\n',
        False,
        False,
    ),
}


@settings(max_examples=200, deadline=None)
@given(
    use=st.sampled_from(sorted(_USES)),
    reader=st.sampled_from(sorted(_GATE_ONLY_READERS)),
    resource=st.sampled_from(sorted(UK_GATE_ONLY_RESOURCES)),
    other=st.sampled_from(sorted(_COUNTRIES - {"uk"})),
    countries=st.frozensets(st.sampled_from(sorted(_COUNTRIES))),
)
# microcosm#2133: the US export input-mass register's own module names that
# register by its bare filename, which is the UK input-mass register's too.
@example(
    use="bare filename",
    reader="UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE",
    resource="input_mass_reviewed_exclusions.json",
    other="us",
    countries=frozenset({"us"}),
)
# The same filename in shared code can be the UK's register.
@example(
    use="bare filename",
    reader="UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE",
    resource="input_mass_reviewed_exclusions.json",
    other="us",
    countries=frozenset(),
)
# US code that imports the UK's loader reads the UK's register.
@example(
    use="imported reader",
    reader="uk_default_input_mass_reviewed_exclusions",
    resource="input_mass_reviewed_exclusions.json",
    other="us",
    countries=frozenset({"us"}),
)
def test_a_filename_is_the_register_of_its_folder_or_of_its_code_s_country(
    use, reader, resource, other, countries, tmp_path_factory
):
    """A reader's name is a use in any country's code. A filename in a
    country's folder is that country's register. A bare filename is the UK's
    in UK or shared code, and not in another country's code."""
    template, in_uk_or_shared_code, in_another_country_s_code = _USES[use]
    module = tmp_path_factory.mktemp("scan") / "module.py"
    module.write_text(
        template.format(reader=reader, resource=resource, other=other),
        encoding="utf-8",
    )
    another_country_s = bool(countries) and "uk" not in countries
    expected = in_another_country_s_code if another_country_s else in_uk_or_shared_code
    assert bool(_references(module, countries=countries)) == expected


@pytest.mark.parametrize(
    ("relative", "countries"),
    [
        # microcosm#2133: the US export input-mass register's module, and the
        # tool that lists that register among the US package's resources.
        (
            "packages/microcosm-build/src/microcosm/build/us_runtime/input_mass_reference.py",
            {"us"},
        ),
        ("tools/generate_us_bundle_from_constants.py", {"us"}),
        (
            "packages/microcosm-build/src/microcosm/build/uk_runtime/weighted_integrity.py",
            {"uk"},
        ),
        ("tools/draft_uk_dense_signoff.py", {"uk"}),
        ("tools/build_nz_transport_graph.py", {"nz"}),
        # Shared code is no one country's.
        ("packages/microcosm-build/src/microcosm/build/input_mass_policy.py", set()),
        ("tools/ci_test_plan.py", set()),
    ],
)
def test_code_is_its_runtime_package_s_or_its_tool_name_s_country_s(
    relative, countries
):
    assert {"uk", "us"} <= _COUNTRIES
    assert (_REPOSITORY / relative).is_file()
    assert _code_countries(relative) == countries


# ---------------------------------------------------------------------------
# The stock cells' land side (microcosm#1524)
# ---------------------------------------------------------------------------

#: Names that reach a post-solve resource: its loaders.
_POST_SOLVE_READERS = frozenset(
    {
        "load_uk_stock_cells_structure",
        "load_uk_la_land_shares",
        "load_uk_constituency_land_totals",
        "load_uk_stock_cells_provenance",
    }
)

#: Every module allowed to name a post-solve resource, with the reason.
_REVIEWED_POST_SOLVE_READERS = {
    "packages/microcosm-build/src/microcosm/build/uk_runtime/stock_cells.py": (
        "defines the loaders and the resource names"
    ),
    "packages/microcosm-build/src/microcosm/build/uk_runtime/solve_scope.py": (
        "declares the post-solve set"
    ),
    "packages/microcosm-build/src/microcosm/build/uk_runtime/household_land_leaf.py": (
        "the household land leaf, which runs after the solve and before the "
        "export (microcosm#1521)"
    ),
    "tools/build_uk_stock_cells.py": "writes the resources, after no solve",
}

#: Modules that only a post-solve step may import: no solve module reaches
#: one through any chain of first-party imports.
_POST_SOLVE_LEAVES = frozenset(
    {
        "microcosm.build.uk_runtime.household_land_leaf",
        "microcosm.build.uk_runtime.household_land_overlay",
        # The main-home purchase report (microcosm#1521, workstream 6). The
        # rule it reads, purchase_probability, is the property purchases
        # spine stage's too, so the solve reaches that module.
        "microcosm.build.uk_runtime.purchase_report_leaf",
    }
)
#: The leaves the dense line composes, which reach every module above.
_POST_SOLVE_LEAF_ROOTS = (
    "microcosm.build.uk_runtime.household_land_leaf",
    "microcosm.build.uk_runtime.purchase_report_leaf",
)


def test_the_post_solve_set_is_the_stock_cells_land_side():
    spec = country_spec.load_country_spec("uk")
    assert UK_POST_SOLVE_RESOURCES <= set(spec.resources)
    assert not UK_POST_SOLVE_RESOURCES & UK_GATE_ONLY_RESOURCES
    # The value block stays in the solve fingerprint: the frame's home values
    # will be read from it (María's ruling, 12 November 2026).
    assert UK_POST_SOLVE_RESOURCES == set(STOCK_CELL_RESOURCES.values()) - {
        STOCK_CELL_RESOURCES["value"]
    }
    assert STOCK_CELL_RESOURCES["value"] in spec.resources
    assert not any(
        resource in UK_POST_SOLVE_RESOURCES
        for stage in spec.sources.stages
        for artifact in stage.artifacts
        for resource in [artifact.get("resource")]
    )


@pytest.mark.parametrize("resource", sorted(UK_POST_SOLVE_RESOURCES))
def test_a_post_solve_edit_rekeys_the_calibrated_gates_and_no_solve_kernel(
    resource, monkeypatch, stand_in_dependency_versions
):
    solve, calibrated = _hashes(monkeypatch)
    edited_solve, edited_calibrated = _hashes(monkeypatch, resource)
    assert edited_solve == solve
    assert edited_calibrated != calibrated


def test_the_stock_cells_value_block_rekeys_every_solve_kernel(
    monkeypatch, stand_in_dependency_versions
):
    solve, _ = _hashes(monkeypatch)
    edited, _ = _hashes(monkeypatch, STOCK_CELL_RESOURCES["value"])
    assert {name for name in solve if edited[name] == solve[name]} == set()


def test_only_reviewed_modules_name_a_post_solve_resource():
    paths = [
        *sorted(_BUILD_SOURCE.rglob("*.py")),
        *sorted(_REPOSITORY.glob("tools/*.py")),
    ]
    found = {
        str(path.relative_to(_REPOSITORY))
        for path in paths
        if _references(path, _POST_SOLVE_READERS, UK_POST_SOLVE_RESOURCES)
    }
    present = {
        path for path in _REVIEWED_POST_SOLVE_READERS if (_REPOSITORY / path).is_file()
    }
    assert found == present, {
        "unreviewed": sorted(found - present),
        "stale": sorted(present - found),
    }
    solve = {
        _module_path(name)
        for name in (*UK_TARGET_COMPILE_MODULE_NAMES, *_SOLVE_MODULES)
    }
    assert not solve & found
    assert not set(_SOLVE_GENERATORS) & found


def _source_of(name: str) -> Path | None:
    """A first-party module's source file, a package's ``__init__.py``, or
    None for a name that is no first-party module."""
    parts = name.split(".")
    if len(parts) < 2 or parts[0] != "microcosm":
        return None
    shard, rest = parts[1], parts[2:]
    base = _REPOSITORY / "packages" / f"microcosm-{shard}" / "src" / "microcosm"
    base = base / shard
    module = base.joinpath(*rest).with_suffix(".py") if rest else None
    if module is not None and module.is_file():
        return module
    package = base.joinpath(*rest, "__init__.py")
    return package if package.is_file() else None


def _first_party_imports(name: str) -> set[str]:
    """Every first-party module ``name`` imports, at any depth of its code
    (an import inside a function included)."""
    path = _source_of(name)
    package = name.split(".")
    if path.name != "__init__.py":
        package = package[:-1]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                stem = package[: len(package) - (node.level - 1)]
                module = ".".join([*stem, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            found.add(module)
            found |= {f"{module}.{alias.name}" for alias in node.names}
    return {module for module in found if _source_of(module) is not None}


def _import_closure(roots) -> set[str]:
    """The first-party modules importing ``roots`` loads: each import, its
    imports, and the packages above each."""
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        parts = name.split(".")
        pending.extend(
            parent
            for parent in (".".join(parts[:i]) for i in range(2, len(parts)))
            if _source_of(parent) is not None
        )
        pending.extend(_first_party_imports(name) - seen)
    return seen


def test_no_solve_module_reaches_a_post_solve_leaf():
    """The household land leaf and the overlay it calls, and the purchase
    probability leaf and the probability it calls (microcosm#1521), are
    outside every import chain of the solve's modules, so no solve kernel can
    read the land model or the probability; the leaves themselves reach both
    (the control)."""
    roots = (*UK_TARGET_COMPILE_MODULE_NAMES, *_SOLVE_MODULES)
    assert all(_source_of(name) is not None for name in roots)
    solve = _import_closure(roots)
    assert "microcosm.build.uk_runtime.graph_terminal" in solve
    assert not solve & _POST_SOLVE_LEAVES, sorted(solve & _POST_SOLVE_LEAVES)
    assert _POST_SOLVE_LEAVES <= _import_closure(_POST_SOLVE_LEAF_ROOTS)
