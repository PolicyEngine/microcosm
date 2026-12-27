"""Synthetic dense full-build fixtures for the canonical UK CLI: the
kernel stand-ins, payload builders, the prepared build, the stand-in spine
roster and binding, and the ``graph_dense_bundle`` runner the release
pre-flight and assembler tests feed. The dense line takes its clones,
sampling and areas from the spine it binds (microcosm#931), so the synthetic
preparation binds a stand-in spine as the real one does."""

# ruff: noqa: F401

import base64
import copy
import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from microcosm.build.gate_battery import (
    GateOutcome,
    GatePhaseReport,
    GateStatus,
    gate_phase_report_payload,
)
from microcosm.build.gates import GateResult
from microcosm.build.logbook import LOGBOOK_ROW_FIELDS, load_spool_rows
from microcosm.build.logbook_adoption import local_artifact_reference
from microcosm.build.uk_runtime import full_build_cli as cli
from microcosm.build.uk_runtime.dataset_size import uk_size_search_bracket
from microcosm.build.uk_runtime.full_gates import (
    uk_full_gate_conditions,
    uk_full_gate_manifest,
)
from microcosm.build.uk_runtime.geography_first_roster import (
    GEOGRAPHY_FIRST_OPERATIONS,
    GEOGRAPHY_FIRST_STAGES,
    SIDECAR_GEOGRAPHY_KEYS,
)
from microcosm.build.uk_runtime.graph_build import UKFullBuildConfig, UKFullGraph
from microcosm.build.uk_runtime.graph_calibration import (
    SIZE_RECEIPT_TYPE,
    UKCalibrationNodes,
)
from microcosm.build.uk_runtime.graph_targets import (
    TARGET_SELECTION_TYPE,
    TARGET_SURFACE_TYPE,
    registry_payload,
)
from microcosm.build.uk_runtime.graph_terminal import (
    FULL_DIAGNOSTICS_CSV_TYPE,
    FULL_DIAGNOSTICS_TYPE,
    FULL_GATE_REPORT_TYPE,
    FULL_HIGH_VALUE_SUPPORT_CSV_TYPE,
    FULL_HOLDOUT_TYPE,
    FULL_SUPPORT_CSV_TYPE,
    add_uk_export_preparation,
    register_uk_terminal_kernels,
)
from microcosm.build.uk_runtime.local_doctrine import UK_LOCAL_CLONE_COUNT
from microcosm.build.uk_runtime.release_identity import UK_DENSE_RELEASE_ID
from microcosm.build.uk_runtime.spine_posture import (
    require_national_exclusion_signed as _unpatched_exclusion_check,
)
from microcosm.calibrate import (
    Target,
    TargetRegistry,
    TargetSet,
    build_constraint_matrix,
)
from microcosm.calibrate.artifacts import PROBLEM_TYPE, encode_problem
from microcosm.graph import (
    ArtifactInput,
    ArtifactOutput,
    Capabilities,
    Determinism,
    Graph,
    KernelBase,
    KernelRegistry,
    KernelResult,
    Node,
    Owned,
    SourceRef,
    StructuralDelta,
)
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.uk_full_population_graph import (
    toy_geography_binding,
)
from test_support.microcosm_build.uk_graph_terminal import _frame
from test_support.paths import paths_for

PIN = "0" * 64

#: The stand-in spine's atomic-area support pins (microcosm#931): the toy
#: supports its areas are drawn on, which the synthetic spine's geography
#: binding carries and :func:`patch_support_register` registers as the
#: conditioned supports, so a synthetic release candidate passes the register
#: check the way a real one passes on ``sources.yaml``.
SYNTHETIC_SUPPORT_PINS = toy_geography_binding()["support_pins"]
#: The synthetic spine's geographic clone count: the local doctrine's, at which
#: a dense release builds (microcosm#931; 4 since microcosm#1765).
SYNTHETIC_SPINE_CLONES = UK_LOCAL_CLONE_COUNT


def synthetic_geography_binding(clones: int = SYNTHETIC_SPINE_CLONES) -> dict:
    """The spine's geography binding as the dense preparation records it: the
    stand-in sidecar's ``geography`` block with the spine's clone count."""
    return {**synthetic_spine_geography(), "geographic_clone_count": int(clones)}


def synthetic_spine_binding(
    clones: int = SYNTHETIC_SPINE_CLONES,
    *,
    release_candidate: bool = False,
    fraction: float = 1.0,
) -> dict:
    """The stand-in spine the synthetic preparation binds, as the request
    bindings record it: ``clones`` geographic clones at the ``fraction`` rung
    (drawn at the default seed below f100)."""
    from microcosm.build.uk_runtime.national_sampling import (
        UK_SAMPLE_RUNG_TOKENS,
        UK_SAMPLE_SEED_DEFAULT,
    )

    sampled = float(fraction) != 1.0
    return {
        "geographic_clone_count": int(clones),
        "sampling": {
            "fraction": float(fraction),
            "seed": UK_SAMPLE_SEED_DEFAULT if sampled else None,
            "sampled": sampled,
            "rung_token": UK_SAMPLE_RUNG_TOKENS[float(fraction)],
        },
        "release_posture": "release_candidate" if release_candidate else "development",
    }


def bind_synthetic_spine(args, build) -> None:
    """Make ``args``' clone count and sampling the synthetic spine's, as the
    real preparation makes them the bound spine's (microcosm#931); for tests
    that execute a synthetic build without preparing it."""
    cli._bind_spine_arguments(args, build.bindings["spine"])


def patch_support_register(monkeypatch, pins=None) -> None:
    """Register ``pins`` (default the stand-in's) as the conditioned supports
    in place of sources.yaml.

    A release's areas are drawn on the conditioned supports (microcosm#931),
    and its binding check reads that register only, so a reader that asks for
    the base register here fails loudly.
    """
    from microcosm.build.uk_runtime import country_adapter

    register = {
        k: dict(v)
        for k, v in (SYNTHETIC_SUPPORT_PINS if pins is None else pins).items()
    }

    def conditioned_register(spec=None, *, conditioned=False):
        if not conditioned:
            raise AssertionError(
                "A release's support pins are held to the conditioned "
                "register (microcosm#931); this reader asked for the base one."
            )
        return {k: dict(v) for k, v in register.items()}

    monkeypatch.setattr(
        country_adapter, "uk_atomic_support_register", conditioned_register
    )


def release_spine_supports(monkeypatch, directory: Path) -> tuple[list[str], dict]:
    """The three ``--spine-support-*`` flags a release check on a bound spine
    takes (``spine_build.SPINE_SUPPORT_FLAGS``), naming the toy conditioned
    supports written under ``directory``, and the geography block those
    supports compose (microcosm#931).

    The toys are registered in place of sources.yaml's conditioned supports
    (:func:`patch_support_register`), for the binding check and for the
    support files the dense build and the national certifier read alike
    (``spine_build.registered_atomic_support_payloads``). A spine whose
    sidecar records the block, and the package's pins for its stages
    (``spine_build.uk_spine_package_pins``), is a release spine of this
    package on those supports.
    """
    from microcosm.build.uk_runtime import country_adapter, spine_build
    from microcosm.build.uk_runtime.country_adapter import (
        UK_SPINE_SUPPORT_REGISTER,
        uk_spine_geography_binding,
    )
    from test_support.microcosm_build.uk_conditioned_support_fixtures import (
        toy_conditioned_support_payloads,
    )

    payloads = toy_conditioned_support_payloads()
    block = uk_spine_geography_binding(payloads, register=UK_SPINE_SUPPORT_REGISTER)
    patch_support_register(monkeypatch, pins=block["support_pins"])
    monkeypatch.setattr(
        spine_build,
        "uk_atomic_support_register",
        country_adapter.uk_atomic_support_register,
    )
    directory.mkdir(parents=True, exist_ok=True)
    flags: list[str] = []
    for system, flag in spine_build.SPINE_SUPPORT_FLAGS.items():
        path = directory / f"{system}.npz"
        path.write_bytes(payloads[system])
        flags += [flag, str(path)]
    return flags, block


#: A stand-in sidecar ``geography`` block's values, by key: the stand-in
#: spine's own binding, read off the definition and toy supports its areas are
#: drawn with (``uk_full_population_graph.toy_geography_binding``), which the
#: release-candidate binding check holds to the register
#: :func:`patch_support_register` puts in place (microcosm#931).
_SYNTHETIC_SPINE_GEOGRAPHY = toy_geography_binding()


def synthetic_spine_geography() -> dict:
    """A stand-in sidecar ``geography`` block under the leaf's keys, each once.

    A key the leaf gains without a stand-in value here fails loudly.
    """
    return {
        key: copy.deepcopy(_SYNTHETIC_SPINE_GEOGRAPHY[key])
        for key in SIDECAR_GEOGRAPHY_KEYS
    }


def geography_first_sidecar_fields(*stages: str) -> dict:
    """The roster fields of a stand-in build sidecar the dense line accepts.

    ``stages`` run first, then every geography-first stage and every stage a
    geography-first operation runs in that ``stages`` does not name. Each stage
    records the operation kinds the leaf requires of it and no other, and the
    sidecar records a stand-in ``geography`` block (microcosm#931). Merge it
    into a stand-in sidecar.
    """
    names = list(
        dict.fromkeys((*stages, *GEOGRAPHY_FIRST_STAGES, *GEOGRAPHY_FIRST_OPERATIONS))
    )
    return {
        "stages": names,
        "operations": {
            name: list(GEOGRAPHY_FIRST_OPERATIONS.get(name, ())) for name in names
        },
        "geography": synthetic_spine_geography(),
    }


#: A test register's window for the national line's area-basis entry
#: (microcosm#931). The dates are invented, and the tests review inside it or
#: across its edges with explicit dates, never the wall clock.
NATIONAL_EXCLUSION_WINDOW = {"approved_on": "2026-12-01", "expires_on": "2027-06-01"}


def write_national_exclusion_register(
    path: Path,
    *,
    release_lines: tuple[str, ...] | None = ("local", "national"),
    approved_on: str = NATIONAL_EXCLUSION_WINDOW["approved_on"],
    expires_on: str = NATIONAL_EXCLUSION_WINDOW["expires_on"],
) -> Path:
    """Write a test degenerate-surface register to ``path`` and return it.

    It holds the entry the national line needs signed
    (``spine_posture.NATIONAL_AREA_EXCLUSION``) alone, on ``release_lines``
    (``None``: an entry that names no line, so applies on every one) and in
    the given window, with an invented receipt (microcosm#931).
    """
    from microcosm.build.uk_runtime.spine_posture import NATIONAL_AREA_EXCLUSION

    entry: dict[str, object] = {
        "reason": "synthetic area-basis entry",
        "approved_by": "synthetic_reviewer",
        "adjudication": "synthetic decision",
        "approved_on": approved_on,
        "expires_on": expires_on,
    }
    if release_lines is not None:
        entry["release_lines"] = list(release_lines)
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "description": "A test degenerate-surface register.",
                "exclusions": {NATIONAL_AREA_EXCLUSION: entry},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def use_national_exclusion_register(monkeypatch, path: Path) -> list:
    """Hold the household-base stage's exclusion check to the test register
    at ``path`` in place of the committed one: the real check, on that
    register (microcosm#931), in place of any stand-in an earlier call set
    (``stand_in_signed_national_exclusion``). Returns the review dates it is
    evaluated on, in order."""
    from microcosm.build.uk_runtime import spine_posture

    evaluated: list = []

    def check(review_date, *, source=None):
        evaluated.append(review_date)
        _unpatched_exclusion_check(review_date, source=path)

    monkeypatch.setattr(spine_posture, "require_national_exclusion_signed", check)
    return evaluated


def stand_in_signed_national_exclusion(monkeypatch) -> list:
    """Stand the household-base stage's exclusion check in as passed, for
    tests of what a national build does once the area-basis exclusion is
    signed for the national line (microcosm#931); the check's own tests hold
    it to registers at explicit dates. Returns the review dates it was handed,
    in order, and reads no register."""
    from microcosm.build.uk_runtime import spine_posture

    evaluated: list = []
    monkeypatch.setattr(
        spine_posture,
        "require_national_exclusion_signed",
        lambda review_date, *, source=None: evaluated.append(review_date),
    )
    return evaluated


def committed_registers_review_date() -> str:
    """A fixed review date for a national graph run on the committed
    reviewed-exclusion registers: the latest approval across them.

    The national graph evaluates the real registers on its review date, and a
    reviewed entry approved after that date is refused as not yet in force
    (the South East target-fit deferral, approved 2026-10-02, failed a review
    at 2026-09-29; microcosm#1063). Reviewing at the latest approval keeps
    every entry in force without pinning a calendar date that the next
    approval would break, and without reading the wall clock (microcosm#931);
    an expired entry still fails, as the real build's review would, which is
    the register's discipline.
    """
    from microcosm.build.uk_runtime.measure_simulation import (
        load_uk_calibration_measure_exclusions,
    )
    from microcosm.build.uk_runtime.support_floor import (
        load_uk_support_floor_declaration,
    )
    from microcosm.build.uk_runtime.terminal_gates import (
        uk_default_degenerate_reviewed_exclusions,
        uk_default_target_fit_reviewed_exclusions,
    )
    from microcosm.build.uk_runtime.weighted_integrity import (
        uk_default_input_mass_reviewed_exclusions,
    )

    def records(value):
        if hasattr(value, "approved_on"):
            yield value
        elif isinstance(value, dict) and "approved_on" in value:
            yield value
        elif hasattr(value, "values"):
            for item in value.values():
                yield from records(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from records(item)

    def field(record, name):
        return record[name] if isinstance(record, dict) else getattr(record, name)

    entries = [
        record
        for register in (
            uk_default_target_fit_reviewed_exclusions(),
            uk_default_degenerate_reviewed_exclusions(),
            uk_default_input_mass_reviewed_exclusions(),
            load_uk_calibration_measure_exclusions(),
            # The sparse-band support floor's signature (microcosm#1095 U3).
            [load_uk_support_floor_declaration() or {}],
        )
        for record in records(register)
    ]
    latest_approval = max(str(field(record, "approved_on")) for record in entries)
    earliest_expiry = min(str(field(record, "expires_on")) for record in entries)
    assert latest_approval < earliest_expiry, (latest_approval, earliest_expiry)
    return latest_approval


STEM = "microcosm_uk_2024_25_local"
#: The retired UK report-signing key's variable: tests unset it to show that
#: no build step reads it.
SIGNING_KEY_ENV = "MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY"

_TEST_PATHS = paths_for("microcosm-build")

# The real parser, bound before any test patches ``cli.parse_args`` to return
# one prepared namespace: a test that runs ``main`` twice must still parse
# its second request rather than receive the first one's.
_PARSE_ARGS = cli.parse_args


def _placeholder(path: Path, payload: bytes) -> str:
    if not path.exists():
        path.write_bytes(payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arguments(
    tmp_path,
    *extra,
    role="dense",
    staging="--no-staging",
):
    """A dense request over stand-in input files, with staging disabled.

    The pins are the stand-ins' real digests so the validator and a real
    preparation would both accept them; the Ledger pins are synthetic
    because these tests never compile targets. ``staging=None`` passes no
    staging switch at all, which is the remote (``local_and_remote``) mode.
    The stand-in spine has no WAS stage, so a dense request allows a build
    without the household land leaf (microcosm#1521); the national role
    refuses that leave, so it never gets it.
    """
    spine = tmp_path / "spine.h5"
    ladder = tmp_path / "ladder.npz"
    return _PARSE_ARGS(
        [
            "--release-role",
            role,
            *(("--allow-no-household-land",) if role == "dense" else ()),
            "--input-h5",
            str(spine),
            "--input-sha256",
            _placeholder(spine, b"spine stand-in"),
            "--ladder",
            str(ladder),
            "--ladder-sha256",
            _placeholder(ladder, b"ladder stand-in"),
            "--ledger-facts",
            str(tmp_path / "ledger"),
            "--ledger-facts-sha256",
            PIN,
            "--ledger-manifest-sha256",
            PIN,
            "--out",
            str(tmp_path / "out"),
            *(() if staging is None else (staging,)),
            *extra,
        ]
    )


def local_ref(path: Path) -> str:
    """The Logbook receipt reference of a file, as the driver writes it."""
    return local_artifact_reference(path, repository_hint=cli.REPOSITORY)


def spool_rows(out: Path):
    rows = load_spool_rows(out / "logbook-spool")
    for row in rows:
        assert frozenset(row.to_mapping()) == LOGBOOK_ROW_FIELDS
    return rows


def single_run_id(out: Path) -> str:
    runs = sorted(path.name for path in (out / "staging" / "runs").iterdir())
    assert len(runs) == 1, runs
    return runs[0]


def load_tool(name: str):
    """Execute ``tools/<name>.py`` as a private module copy (its seams patchable)."""
    root = _TEST_PATHS.repository
    spec = importlib.util.spec_from_file_location(name, root / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _national_argv(tmp_path, *extra):
    return [
        "--release-role",
        "national",
        "--input-h5",
        str(tmp_path / "spine.h5"),
        "--input-sha256",
        PIN,
        "--out",
        str(tmp_path / "out"),
        "--ledger-facts",
        str(tmp_path / "ledger"),
        "--ledger-facts-sha256",
        PIN,
        "--ledger-manifest-sha256",
        PIN,
        "--no-staging",
        *extra,
    ]


SELECTION = {
    "schema": "microcosm.calibrate.target-selection.v1",
    "selector": {"geography_levels": None, "explicit": False},
    "included": [
        {"name": "count", "period": 2025, "geography_level": "country"},
        {"name": "local", "period": 2025, "geography_level": "constituency"},
    ],
    "excluded": [],
}


#: The ``failed`` of a dense build blocked by one signable local check: a
#: build that stages its own bundle, since a finished build leaves staging to
#: ``run_uk_cut.py local``'s ``stage`` step.
BLOCKED_AT_AREA_SUPPORT = (("uk_local_area_support", "ESS 42.3 < 50"),)


def failure_lines(failed) -> dict[str, str]:
    """Gate ids to fail with their failure line.

    ``failed`` is one gate id (line ``"synthetic failure"``), a tuple of
    ``(gate_id, line)`` pairs, or ``None``; the pair form rides on a node
    parameter (tuples of strings), so a synthetic evidence node can fail
    several gates with distinct lines.
    """
    if failed is None:
        return {}
    if isinstance(failed, str):
        return {failed: "synthetic failure"}
    return {str(gate_id): str(line) for gate_id, line in failed}


#: The ``uk_local_area_support`` details the synthetic evidence nodes report,
#: when a test sets them (the real gate's details over a synthetic table, say);
#: otherwise every gate reports empty details.
AREA_SUPPORT_DETAILS: dict | None = None


def gate_payload(step, failed=None, release_candidate=False):
    """A full check document of ``step``: one stage report per stage."""
    from microcosm.build.uk_runtime.graph_terminal import (
        _full_gate_enforcement,
        full_gate_step_stages,
    )

    gates = uk_full_gate_manifest(SELECTION)
    conditions = uk_full_gate_conditions(SELECTION)
    lines = failure_lines(failed)

    def inapplicable(entry) -> str | None:
        """The entry's ``otherwise`` when its run condition is false, as the
        full check node records it."""
        condition = entry.applies_when
        if condition is None or conditions[condition.condition]:
            return None
        return condition.otherwise

    reports = tuple(
        GatePhaseReport(
            stage,
            tuple(
                GateOutcome(
                    entry, GateStatus.NOT_APPLICABLE, reason=inapplicable(entry)
                )
                if inapplicable(entry) is not None
                else GateOutcome(
                    entry,
                    GateStatus.FAILED if entry.id in lines else GateStatus.PASSED,
                    GateResult(
                        name=entry.id,
                        passed=entry.id not in lines,
                        details=(
                            dict(AREA_SUPPORT_DETAILS)
                            if entry.id == "uk_local_area_support"
                            and AREA_SUPPORT_DETAILS is not None
                            else {}
                        ),
                        failures=(lines[entry.id],) if entry.id in lines else (),
                    ),
                )
                for entry in gates.gates
                if entry.phase == stage
            ),
        )
        for stage in full_gate_step_stages(gates, step)
    )
    document = {
        "schema_version": 2,
        "kind": "uk_full_gate_report",
        "selection_receipt": SELECTION,
        "sample_fraction": 1.0,
        "release_candidate": bool(release_candidate),
        "stage_reports": [
            gate_phase_report_payload(report, gates=gates) for report in reports
        ],
    }
    document["enforcement"] = _full_gate_enforcement(document, reports, step=step)
    return canonical_json(document)


def _stand_in_registry(manifest, lines: dict[str, str]) -> dict:
    """A stand-in binding for each check ``manifest`` uses, reading no frame
    and no evidence: it passes each entry, or fails it with its line when
    ``lines`` names it. Entries that share a check differ in their
    parameters, so each call finds its entry by them."""
    from microcosm.build.gate_battery import EvaluatorBinding

    keys: dict[str, set[str]] = {}
    entries: dict[tuple[str, bytes], str] = {}
    for entry in manifest.gates:
        keys.setdefault(entry.gate, set()).update(entry.parameters)
        entries[(entry.gate, canonical_json(dict(entry.parameters)))] = entry.id

    def decide(name: str):
        def evaluate(context, parameters):
            entry_id = entries[(name, canonical_json(dict(parameters)))]
            if entry_id in lines:
                return GateResult(name=name, passed=False, failures=(lines[entry_id],))
            return GateResult(name=name, passed=True)

        return evaluate

    return {
        name: EvaluatorBinding(
            name=name,
            evaluator=decide(name),
            parameter_keys=frozenset(parameters),
            needs_frame=False,
        )
        for name, parameters in keys.items()
    }


def _reduction(sample_fraction: float):
    from microcosm.build.gate_battery import ReducedBuild

    return None if sample_fraction == 1.0 else ReducedBuild(sample_fraction)


def part_stage_payloads(
    step,
    failed=None,
    *,
    release_candidate=False,
    sample_fraction=1.0,
    household_base_from_file=True,
) -> dict[str, bytes]:
    """The saved stages the calibrated check node (``step`` ``end``) returns
    beside its ``gate_report`` (2.1 · 2): one ``check_results_<part>`` for the part of
    each stage the step runs, decided by stand-in checks that pass every
    entry but those ``failed`` names (:func:`failure_lines`), under the
    settings and conditions every run of the build's part states."""
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import EvidenceContext, part_manifest
    from microcosm.build.uk_runtime.full_gates import uk_full_build_part_conditions
    from microcosm.build.uk_runtime.graph_check_runs import (
        NODE_RUN_RELEASE_ID,
        run_stage_in_node,
    )
    from microcosm.build.uk_runtime.graph_terminal import full_gate_step_stages

    gates = load_country_spec("uk").gates
    lines = failure_lines(failed)
    payloads: dict[str, bytes] = {}
    for stage in full_gate_step_stages(uk_full_gate_manifest(SELECTION), step):
        part = stage.split(".", 1)[0]
        manifest = part_manifest(gates, part)
        _, payloads[f"check_results_{part}"] = run_stage_in_node(
            manifest,
            part,
            stage,
            release_id=NODE_RUN_RELEASE_ID,
            release_candidate=bool(release_candidate),
            reduced_build=_reduction(sample_fraction),
            synthetic_smoke=False,
            conditions=uk_full_build_part_conditions(
                part, SELECTION, household_base_from_file=household_base_from_file
            ),
            evidence=EvidenceContext(),
            registry=_stand_in_registry(manifest, lines),
        )
    return payloads


def check_results_outputs(step) -> tuple:
    """The check node's outputs of its parts' saved stages
    (:func:`part_stage_payloads`): the real node's."""
    from microcosm.build.uk_runtime.graph_terminal import (
        check_results_outputs as node_outputs,
    )

    return node_outputs(step)


def save_household_base_stage(args, build, failed=None) -> Path:
    """Save stage ``calibration.household_base`` where the local-area
    preparation saves it under ``args.out``, in the settings every run of the
    build's calibration part states, every entry passed but those ``failed``
    names: what the real preparation leaves for the driver to carry into the
    part it finishes after the graph (2.1 · 2)."""
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import EvidenceContext, part_manifest
    from microcosm.build.uk_runtime.calibration_run import run_household_base_stage
    from microcosm.build.uk_runtime.frs_release import load_uk_frs_release
    from microcosm.build.uk_runtime.full_gates import uk_full_build_part_conditions

    results_path, save_path = cli.local_household_base_paths(
        Path(args.out),
        posture=cli.posture_of(args),
        vintage=str(load_uk_frs_release().vintage),
    )
    manifest = part_manifest(load_country_spec("uk").gates, "calibration")
    run_household_base_stage(
        EvidenceContext(),
        release_id=UK_DENSE_RELEASE_ID,
        results_path=results_path,
        save_path=save_path,
        release_candidate=bool(args.release_candidate),
        reduced_build=_reduction(build.full.config.effective_sample_fraction),
        conditions=uk_full_build_part_conditions(
            "calibration", household_base_from_file=True
        ),
        registry=_stand_in_registry(manifest, failure_lines(failed)),
    )
    return save_path


LADDER_TARGET = "ons.census.households@E14000001"
#: Tests flip ``THIN_BRMA_ROW`` to stage a Scottish BRMA row that rests on
#: fewer than ten source households; it carries its model figures like any
#: other row (María's ruling of 2026-10-26).
THIN_BRMA_ROW = False
BRMA_TARGET = "ons.rent.private_rent_brma@S33000001"

#: The synthetic measures node's engine resolution, as the problem bindings
#: carry it: ``run_dense_main`` sets the block count from ``--engine-blocks``;
#: tests flip ``ENGINE_POPULATION_EXACT`` to stage an inexact per-block run.
ENGINE_BLOCKS = 1
ENGINE_POPULATION_EXACT = True


def measure_resolution_evidence() -> dict:
    evidence: dict = {"blocks": ENGINE_BLOCKS}
    if ENGINE_BLOCKS > 1:
        evidence["engine_population_representation"] = {
            "mode": "block_weights_scaled_to_pool",
            "exact": bool(ENGINE_POPULATION_EXACT),
            "blocks": ENGINE_BLOCKS,
            "factor_by_block": {
                str(index): float(ENGINE_BLOCKS) for index in range(ENGINE_BLOCKS)
            },
        }
    return evidence


def problem_payload() -> bytes:
    """One ordered local problem over the two fixture households."""
    frame = _frame()
    targets = [
        Target(
            LADDER_TARGET,
            "household",
            lambda f: np.ones(f.n("household")),
            100.0,
            period=2025,
        )
    ]
    metadata = [
        {
            "materialization": "uk_local_surface",
            "geography_level": "constituency",
            "geography_id": "E14000001",
            "family": "census_households",
            "source": "fixture",
        }
    ]
    if THIN_BRMA_ROW:
        targets.append(
            Target(
                BRMA_TARGET,
                "household",
                lambda f: np.ones(f.n("household")),
                1000.0,
                period=2025,
            )
        )
        metadata.append(
            {
                "materialization": "uk_local_surface",
                "geography_level": "brma",
                "geography_id": "S33000001",
                "family": "private_rent",
                "source": "fixture",
            }
        )
    return encode_problem(
        build_constraint_matrix(frame, TargetSet(targets), weight_entity="household"),
        entity_ids=frame.table("household")["household_id"].tolist(),
        target_metadata=metadata,
        bindings={
            "mass_reason": "fixture selected constraints",
            "max_weight_ratio": 10.0,
            "target_loss_weights": [1.0] * len(targets),
            "target_loss_cap": 10.0,
            "bound_families": ["census_households/constituency"],
            "binding_adjudications": {
                "stood_on": {"census_households/constituency": ["fixture"]}
            },
            "rung_surface": {"dropped_cells": 0},
            "measure_resolution": measure_resolution_evidence(),
            "cross_geography": {
                "unbound_bridges": [],
                "empty_legs_licensed": [],
                "census_household_uprating": uprating_receipt(),
            },
            "measure_exclusions": measure_exclusions(),
            "calibration_year": 2025,
        },
    )


def uprating_receipt() -> dict:
    def hold(name: str) -> dict:
        return {
            "target_name": name,
            "geography_level": "constituency",
            "from_period": 2021,
            "to_period": 2025,
            "attempted": True,
            "eligible": True,
            "applied": True,
            "skipped": False,
            "reason": "census_vintage_hold_uprated",
        }

    cells = {
        "applied": True,
        "cells": 1,
        "total_cells": 1,
        "attempted_cells": 1,
        "eligible_cells": 1,
        "skipped_cells": 0,
    }
    return {
        "applied": True,
        "grains": {
            "constituency": {"factor": 1.0335597414671631},
            "local_authority": {"factor": 1.0335595204737118},
        },
        "household_cells": {**cells, "holds": [hold(LADDER_TARGET)]},
        "tenure_cells": {
            **cells,
            "holds": [hold("ons.tenure.owned_outright@E14000001")],
        },
    }


#: The synthetic approval window. Release validation compares it with the
#: real date, so a real-looking month-long window made every test that
#: assembles this candidate fail once it lapsed (2026-10-04). The window is
#: synthetic, so it does not lapse; expiry itself is tested with explicit
#: dates (test_assembler_rejects_expired_or_missing_measure_approval).
SYNTHETIC_APPROVAL = {"approved_on": "2026-09-03", "expires_on": "2099-12-31"}


def measure_exclusions() -> dict:
    return {
        "obr.housing_benefit": {
            "reason": "synthetic gap",
            "tracking": "microcosm#869",
            "approved_by": "synthetic_reviewer",
            "adjudication": "synthetic decision",
            **SYNTHETIC_APPROVAL,
        }
    }


def surface_payload() -> bytes:
    return canonical_json(
        {
            "local_registry": registry_payload(TargetRegistry([], country="uk")),
            "census_household_uprating": uprating_receipt(),
            "household_dispersion": {"constituency": {"max_ratio": 1.0}},
            "ladder_provenance": {"constituency": "2024_pcon"},
            "measure_exclusions": measure_exclusions(),
            "source_validation": {
                "targets": {
                    "chronicle": {
                        "path_name": "chronicle-uk-artifact-fixture",
                        "facts_sha256": PIN,
                        "manifest_sha256": PIN,
                        "fact_row_count": 1,
                        "schema_version": "v1",
                    },
                    "paired_ladder_sha256": PIN,
                }
            },
            "calibration_year": 2025,
        }
    )


def diagnostics_payload(*, rotated_holdout: bool = False) -> bytes:
    # A legacy-schema stand-in, like the rowwise-tool candidate fixture in the
    # assembler tests: the assembler validates only the current schema
    # (microcosm#1007), which the real gate kernel emits; this fake drives the
    # driver's plumbing, not the diagnostics contract. The holdout is the
    # measured report only when the request opted in (microcosm#1301), else
    # the schema's bare skip marker, as the real gate kernel records it.
    return canonical_json(
        {
            "schema_version": 6,
            "n_records": 2,
            "n_nonzero": 2,
            "initial_loss": 0.5,
            "final_loss": 0.01,
            "realized_max_weight_ratio": 1.0,
            "fraction_within_10pct": 1.0,
            "past_cap_census": {
                "n_targets": 1,
                "initial_past_cap": 0,
                "final_past_cap": 0,
                "escaped": 0,
                "frozen": 0,
                "pushed_out": 0,
            },
            "targets": [
                {
                    "name": f"{LADDER_TARGET}@2025",
                    "target": 100.0,
                    "compiled_target": 100.0,
                    "initial_estimate": 90.0,
                    "final_estimate": 100.0,
                }
            ],
            "target_registry": {"country": "uk", "specs": []},
            "uk_diagnostics": {
                "weights": {"n_nonzero": 2},
                "weakest_families": [],
                "weakest_areas_by_fit": {},
                "rotated_holdout": holdout_payload_dict()
                if rotated_holdout
                else {"skipped": True},
            },
        }
    )


#: The synthetic holdout node's report when the request did not opt in.
SKIPPED_HOLDOUT = {
    "report_only": True,
    "skipped": True,
    "reason": "Not requested: opt-in diagnostic; no out-of-sample claim.",
}


def holdout_payload_dict() -> dict:
    return {
        "report_only": True,
        "method": "rotated_folds",
        "n_folds": 5,
        "mean_holdout_loss": 0.2,
        "worst_holdout_loss": 0.3,
        "folds": [],
    }


TARGET_ROWS_CSV = (
    "name,target_name,target,estimate,relative_error,abs_relative_error,family,"
    "geography_level,area_type,area_code,metric\n"
    f"{LADDER_TARGET}@2025,{LADDER_TARGET}@2025,100.0,100.0,0.0,0.0,"
    "census_households,constituency,constituency,E14000001,households\n"
).encode()


def target_rows_csv() -> bytes:
    """The terminal targets table, with the thin BRMA row when it is staged."""

    if not THIN_BRMA_ROW:
        return TARGET_ROWS_CSV
    return (
        TARGET_ROWS_CSV
        + (
            f"{BRMA_TARGET}@2025,{BRMA_TARGET}@2025,1000.0,900.0,-0.1,0.1,"
            "private_rent,brma,brma,S33000001,rent/private_rent_brma\n"
        ).encode()
    )


SUPPORT_CSV = (
    b"area_code,assigned_households,nonzero_households,nonzero_source_households,"
    b"weight_sum,max_weight,effective_sample_size,geography_level\n"
    b"E14000001,1,1,1,13.0,13.0,1.0,constituency\n"
    b"E14000002,1,1,1,87.0,87.0,1.0,constituency\n"
    b"E09000001,1,1,1,13.0,13.0,1.0,local_authority\n"
    b"E07000008,1,1,1,87.0,87.0,1.0,local_authority\n"
)

# microcosm#1240: the per-area high-value support table stays a candidate
# artifact; the harness carries a header and one row so materialisation and
# replay bind it like the other terminal CSVs.
HV_SUPPORT_CSV = (
    b"geography_level,area_code,threshold_id,nonzero_households,"
    b"nonzero_source_households,weight_sum,max_source_share\n"
    b"constituency,E14000001,over_gbp_2m,0,0,0.0,0.0\n"
)


class Fixture(KernelBase):
    ref = "uk.test.cli-frame@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC, structural=StructuralDelta.CREATE
    )

    def implementation_hash(self):
        return hashlib.sha256(self.ref.encode()).hexdigest()

    def run(self, context):
        return KernelResult(frame=_frame())


class Evidence(KernelBase):
    ref = "uk.test.cli-evidence@1"
    capabilities = Capabilities(Determinism.DETERMINISTIC)

    def implementation_hash(self):
        return hashlib.sha256(self.ref.encode()).hexdigest()

    def run(self, context):
        phase = context.params["phase"]
        release_candidate = bool(context.params.get("release_candidate"))
        artifacts = {
            "gate_report": gate_payload(
                phase,
                context.params.get("failed"),
                release_candidate=release_candidate,
            ),
        }
        if phase == "end":
            artifacts.update(
                part_stage_payloads(
                    phase,
                    context.params.get("failed"),
                    release_candidate=release_candidate,
                    sample_fraction=float(context.params.get("sample_fraction", 1.0)),
                )
            )
            artifacts.update(
                calibration_diagnostics=diagnostics_payload(
                    rotated_holdout=bool(context.params.get("rotated_holdout"))
                ),
                target_diagnostics_csv=target_rows_csv(),
                area_support_csv=SUPPORT_CSV,
                high_value_home_support_csv=HV_SUPPORT_CSV,
            )
        return KernelResult(artifacts=artifacts)


class Holdout(Evidence):
    ref = "uk.test.cli-holdout@1"

    def run(self, context):
        rotated = bool(context.params.get("rotated_holdout"))
        return KernelResult(
            artifacts={
                "holdout": canonical_json(
                    holdout_payload_dict() if rotated else SKIPPED_HOLDOUT
                ),
                "selection": canonical_json(
                    {"registry": {"country": "uk", "specs": []}, "receipt": SELECTION}
                ),
            }
        )


class SizeReceipt(Evidence):
    """A sized build's refit receipt: requested and realized household counts."""

    ref = "uk.test.cli-size@1"

    def run(self, context):
        receipt = size_receipt(int(context.params["households"]))
        return KernelResult(artifacts={"size": canonical_json(receipt)})


def size_receipt(households: int) -> dict:
    """The stand-in size receipt of a build that realized its request.

    Its search ran in the doctrine's L0 bracket (microcosm#1301), which the
    pre-flight checks on a sized release.
    """

    lower, upper = uk_size_search_bracket()
    return {
        "method": "exact_k_informed_l0",
        "requested_households": households,
        "realized_households": households,
        "selection_pi_hi": 0.5,
        "baseline_pi_floor": 0.5,
        "selection_search_bracket": {"lower": lower, "upper": upper},
    }


class Targets(Evidence):
    """The compiled surface and the ordered problem the projection reads."""

    ref = "uk.test.cli-targets@1"

    def run(self, context):
        return KernelResult(
            artifacts={"surface": surface_payload(), "problem": problem_payload()}
        )


#: The early support check itself, before the fixture below stands it in.
EARLY_SUPPORT_CHECK = cli._require_bound_spine_local_support


@pytest.fixture(autouse=True)
def early_support_check_calls(monkeypatch) -> list:
    """Toy spines of a few households support none of the real local cells,
    so the preparation and command tests stand the early support check in
    (microcosm#1815) and record what each call is given.
    ``test_uk_local_support_preflight`` holds the check itself, and
    ``test_uk_full_build_preparation`` its wiring."""

    calls: list[dict] = []

    def stand_in(frame, **keywords):
        calls.append(keywords)

    monkeypatch.setattr(cli, "_require_bound_spine_local_support", stand_in)
    return calls


def run_dense_main(
    tmp_path,
    monkeypatch,
    *extra,
    staging="--no-staging",
    failed=None,
    on_prepare=None,
    build=None,
) -> tuple[int, Path]:
    """Run the synthetic dense build through ``main``; return its status and bundle.

    ``failed`` fails those gates on the synthetic evidence nodes (see
    :func:`failure_lines`); ``on_prepare(args, telemetry)`` runs inside the
    patched preparation, where the driver's own solve observer can be driven
    with synthetic epochs (the synthetic graph has no calibration kernel);
    ``build`` replaces the synthetic prepared build (a :func:`prepared` with
    an altered configuration, say).
    """
    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)
    args = arguments(tmp_path, *extra, staging=staging)
    households = (
        int(extra[extra.index("--dataset-households") + 1])
        if "--dataset-households" in extra
        else None
    )
    build = (
        prepared(
            tmp_path,
            failed,
            release_candidate="--release-candidate" in extra,
            size_households=households,
            rotated_holdout="--rotated-holdout" in extra,
            clones=_asserted_clones(args),
        )
        if build is None
        else build
    )

    def prepare(args, *, telemetry=None, attempt=None):
        # The real preparation makes the run's clone count and sampling the
        # bound spine's before anything records them (microcosm#931), and
        # saves the household-base stage it decides before the graph.
        bind_synthetic_spine(args, build)
        if not args.dry_run:
            save_household_base_stage(args, build)
        if on_prepare is not None:
            on_prepare(args, telemetry)
        return build

    monkeypatch.setattr(cli, "parse_args", lambda argv: args)
    monkeypatch.setattr(cli, "prepare_full_build", prepare)
    monkeypatch.setattr(sys.modules[__name__], "ENGINE_BLOCKS", int(args.engine_blocks))
    return cli.main([]), args.out


def _asserted_clones(args) -> int:
    """The stand-in spine's clone count: the request's asserted --n-clones,
    else the doctrine's, so the synthetic spine is built at the K a request
    asserts."""
    if "n_clones" in getattr(args, "_explicit_arguments", frozenset()):
        return int(args.n_clones)
    return SYNTHETIC_SPINE_CLONES


def graph_dense_bundle(tmp_path, monkeypatch, *extra, staging="--no-staging") -> Path:
    """Run the synthetic dense build through ``main`` and return its bundle.

    The other UK test modules feed the resulting ``rowwise_candidate_manifest.json``
    to the release pre-flight and the dense assembler.
    """
    status, out = run_dense_main(tmp_path, monkeypatch, *extra, staging=staging)
    assert status == 0
    return out


def prepared(
    tmp_path,
    failed=None,
    *,
    release_candidate=False,
    size_households=None,
    rotated_holdout=False,
    clones=SYNTHETIC_SPINE_CLONES,
    spine_fraction=1.0,
):
    """The synthetic prepared build; its gate nodes evaluate in the request's
    posture (``release_candidate``), as the real gate nodes do. A sized
    request (``size_households``) adds a stand-in size refit receipt. The
    holdout is measured only when the request opted in (``rotated_holdout``,
    microcosm#1301); otherwise the holdout node records the skip marker. It
    binds a stand-in spine of ``clones`` geographic clones at the
    ``spine_fraction`` rung, as the request bindings record the spine
    (microcosm#931)."""
    request = {
        "target_scope": "all",
        "spine": synthetic_spine_binding(
            clones, release_candidate=release_candidate, fraction=spine_fraction
        ),
        "geography": synthetic_geography_binding(clones),
    }
    # Only a release-candidate request adds the parameter, so every other
    # synthetic build keeps its node keys; likewise the holdout opt-in.
    posture = {"release_candidate": True} if release_candidate else {}
    rotation = {"rotated_holdout": True} if rotated_holdout else {}
    # A sampled spine's check runs state its reduction, as the real nodes do.
    sampling = {} if spine_fraction == 1.0 else {"sample_fraction": spine_fraction}
    frame = _frame()
    fixture = tmp_path / "fixture.txt"
    fixture.write_text("constant source")
    identifiers = {
        "person_id",
        "person_household_id",
        "person_benunit_id",
        "household_id",
        "benunit_id",
    }
    root = Node(
        "uk.full.calibrated",
        Fixture.ref,
        structural=StructuralDelta.CREATE,
        sources=("fixture",),
        outputs=tuple(
            Owned(
                e,
                str(c),
                "string"
                if frame.table(e)[c].dtype.kind in "OUS"
                else str(frame.table(e)[c].dtype),
            )
            for e in frame.entities
            for c in frame.table(e).columns
            if c not in identifiers
        ),
    )
    nodes = [
        root,
        Node(
            "uk.full.gates.preflight",
            Evidence.ref,
            population=root.id,
            params={"phase": "preflight", "failed": failed, **posture, **sampling},
            # As the real source preflight's: its report alone, whose
            # outcomes the build records into the part (2.1 · 2).
            artifact_outputs=(ArtifactOutput("gate_report", FULL_GATE_REPORT_TYPE),),
        ),
        Node(
            "uk.full.gates.calibrated",
            Evidence.ref,
            population=root.id,
            params={
                "phase": "end",
                "failed": failed,
                **posture,
                **rotation,
                **sampling,
            },
            artifact_outputs=(
                ArtifactOutput("gate_report", FULL_GATE_REPORT_TYPE),
                *check_results_outputs("end"),
                ArtifactOutput("calibration_diagnostics", FULL_DIAGNOSTICS_TYPE),
                ArtifactOutput("target_diagnostics_csv", FULL_DIAGNOSTICS_CSV_TYPE),
                ArtifactOutput("area_support_csv", FULL_SUPPORT_CSV_TYPE),
                ArtifactOutput(
                    "high_value_home_support_csv", FULL_HIGH_VALUE_SUPPORT_CSV_TYPE
                ),
            ),
        ),
        Node(
            "uk.full.holdout",
            Holdout.ref,
            population=root.id,
            params=rotation,
            artifact_outputs=(
                ArtifactOutput("holdout", FULL_HOLDOUT_TYPE),
                ArtifactOutput("selection", TARGET_SELECTION_TYPE),
            ),
        ),
        # CLI materialization consumes the public target-selection endpoint.
        Node(
            "uk.full.target_selection",
            Holdout.ref,
            population=root.id,
            artifact_outputs=(
                ArtifactOutput("holdout", FULL_HOLDOUT_TYPE),
                ArtifactOutput("selection", TARGET_SELECTION_TYPE),
            ),
        ),
        # The manifest projection reads the compiled surface and the ordered
        # problem; the spine binding and the ladder gate come from the export
        # descriptor.
        Node(
            "uk.full.target_compilation",
            Targets.ref,
            population=root.id,
            artifact_outputs=(
                ArtifactOutput("surface", TARGET_SURFACE_TYPE),
                ArtifactOutput("problem", PROBLEM_TYPE),
            ),
        ),
        Node(
            "uk.full.problem",
            Targets.ref,
            population=root.id,
            artifact_outputs=(
                ArtifactOutput("surface", TARGET_SURFACE_TYPE),
                ArtifactOutput("problem", PROBLEM_TYPE),
            ),
        ),
    ]
    if size_households is not None:
        nodes.append(
            Node(
                "uk.full.size_refit",
                SizeReceipt.ref,
                population=root.id,
                params={"households": int(size_households)},
                artifact_outputs=(ArtifactOutput("size", SIZE_RECEIPT_TYPE),),
            )
        )
    nodes = [
        replace(
            node,
            artifact_inputs=(
                ArtifactInput(
                    "preflight",
                    "uk.full.gates.preflight",
                    "gate_report",
                    FULL_GATE_REPORT_TYPE,
                ),
                ArtifactInput(
                    "holdout", "uk.full.holdout", "holdout", FULL_HOLDOUT_TYPE
                ),
                ArtifactInput(
                    "selection",
                    "uk.full.target_selection",
                    "selection",
                    TARGET_SELECTION_TYPE,
                ),
                ArtifactInput(
                    "surface",
                    "uk.full.target_compilation",
                    "surface",
                    TARGET_SURFACE_TYPE,
                ),
                ArtifactInput("problem", "uk.full.problem", "problem", PROBLEM_TYPE),
            ),
        )
        if node.id == "uk.full.gates.calibrated"
        else node
        for node in nodes
    ]
    graph = Graph("uk", (SourceRef("fixture", "raw-bytes-v1"),), tuple(nodes))
    graph = add_uk_export_preparation(
        graph,
        population=root.id,
        bindings=request,
        solve_year=2025,
        artifact_inputs=(
            ArtifactInput(
                "gates",
                "uk.full.gates.calibrated",
                "gate_report",
                FULL_GATE_REPORT_TYPE,
            ),
        ),
    )
    calibration = UKCalibrationNodes(
        (), root.id, "unused", "unused", "unused", None, "unused"
    )
    full = UKFullGraph(
        graph,
        calibration,
        UKFullBuildConfig(
            calibration_year=2025,
            n_clones=int(clones),
            source_sample_fraction=float(spine_fraction),
        ),
    )
    kernels = KernelRegistry()
    for kernel in (
        Fixture(),
        Evidence(),
        Holdout(),
        Targets(),
        SizeReceipt(),
    ):
        kernels.register(kernel)
    register_uk_terminal_kernels(kernels)
    spine = tmp_path / "spine.h5"
    ladder = tmp_path / "ladder.npz"
    pins = {
        "dataset": {
            "sha256": _placeholder(spine, b"spine stand-in"),
            "size_bytes": spine.stat().st_size,
        },
        "ladder": {
            "sha256": _placeholder(ladder, b"ladder stand-in"),
            "size_bytes": ladder.stat().st_size,
        },
    }
    inputs = {
        name: {
            "path": str(path.resolve()),
            "sha256": pins[name]["sha256"],
            "bytes": pins[name]["size_bytes"],
            "pin_verified": True,
        }
        for name, path in (("dataset", spine), ("ladder", ladder))
    }
    return cli.PreparedUKFullBuild(
        full,
        kernels,
        {"fixture": fixture},
        request,
        pins=pins,
        inputs=inputs,
    )


def _remote_hub(monkeypatch, client_options=None, **kwargs):
    """One fake Hub for the run files and the bundle the build's emitter commits."""
    from test_support.microcosm_build.telemetry import share_fake_hub
    from test_support.microcosm_build.uk_rowwise_candidate import _FakeHub

    hub = _FakeHub(**kwargs)
    share_fake_hub(monkeypatch, hub, **(client_options or {}))
    return hub


def _bundle_emitter_for(hub):
    """The re-stage tool's own short-lived emitter, committing to ``hub``."""
    from test_support.microcosm_build.emitter import FakeEmitterClient

    return lambda: FakeEmitterClient(hub_files=hub.files, hub_api=hub)


def _edit_an_output(out):
    """Change a CSV output, keeping the manifest consistent.

    The directory still verifies against its own manifest, so only a record
    of the bytes from elsewhere (a landed bundle, a Modal run's receipt) can
    tell that it changed.
    """
    manifest_path = out / cli.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    key, entry = next(
        (key, entry)
        for key, entry in manifest["outputs"].items()
        if entry and str(entry["path"]).endswith(".csv")
    )
    path = out / Path(entry["path"]).name
    path.write_bytes(path.read_bytes() + b"edited,after,landing\n")
    manifest["outputs"][key] = {
        **entry,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


#: Where the dataset registry stages the UK releases' bundles: the UK staging
#: repository, which also receives the UK builds' run files under ``runs/``.
UK_STAGING_REPOSITORY = "policyengine/populace-uk-staging"


def uk_staging_paths(hub, folder: str) -> list[str]:
    """The fake Hub's paths under ``<folder>/`` of the UK staging repository.

    ``folder`` is ``runs`` for a build's run files or ``staged`` for its
    bundles, which share the repository.
    """
    return [
        path
        for path in hub.paths(UK_STAGING_REPOSITORY)
        if path.startswith(f"{folder}/")
    ]


__all__ = [name for name in globals() if not name.startswith("__")]
