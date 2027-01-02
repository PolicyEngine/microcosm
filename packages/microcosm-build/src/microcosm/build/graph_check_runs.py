"""Check stages that run inside graph nodes, and the parts they finish.

A check node (the UK builds' own, and ``gates.battery@1``, the check node of
the countries built from specifications) runs inside ``run_graph``, which
keeps its result and reuses it when a build resumes, so the node cannot stop
the build itself. It runs its stage in a check run of its own that records
the stage without stopping (:func:`run_stage_in_node`) and returns the
stage's saved results as bytes, which the node stores as an artifact. A node
whose stage an earlier block stops saves none (:func:`saved_without_stages`).
A stage a node evaluated outside any
check run, such as the UK source preflight whose key the dense solve's
holds, is saved after the graph from its outcomes
(:func:`saved_stage_from_outcomes`). After the graph the build hands those
bytes to :func:`finish_part`, which carries them into the part's run and
finishes it: that writes the part file and raises
:class:`~microcosm.build.check_run.StageBlockedError` when a stage blocks.

Carrying a saved stage compares the part, the check file, the entry policy,
the conditions, the release-candidate setting and the reduction
(``CheckRun._read_saved``), so every run of one part states the same three
settings, which each caller passes through unchanged.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from microcosm.build.check_run import StageResult, open_check_run
from microcosm.build.gate_battery import (
    EvidenceContext,
    GateBinding,
    GateOutcome,
    GatesManifest,
    ReducedBuild,
)
from microcosm.graph import ArtifactType

__all__ = [
    "CHECK_RESULTS_STAGE_TYPE",
    "NODE_RUN_RELEASE_ID",
    "finish_part",
    "run_stage_in_node",
    "saved_stage_from_outcomes",
    "saved_without_stages",
]

#: The release id a check node's own run states. A node's result is kept and
#: reused whichever build runs it, so it states no build's id; its saved file
#: records none, and the run that finishes the part states the build's.
NODE_RUN_RELEASE_ID = "graph-check-node"

#: A check node's saved stage (:func:`run_stage_in_node`): one unfinished part
#: file holding the node's stage, which the build carries into the part it
#: finishes after the graph. Every check node outputs it.
CHECK_RESULTS_STAGE_TYPE = ArtifactType("microcosm.check-results-stage", 1)


def run_stage_in_node(
    manifest: GatesManifest,
    part: str,
    stage: str,
    *,
    release_id: str,
    release_candidate: bool,
    reduced_build: ReducedBuild | None,
    synthetic_smoke: bool,
    conditions: Mapping[str, bool] | None,
    evidence: EvidenceContext,
    artifacts: Mapping[str, object] | None = None,
    registry: Mapping[str, GateBinding] | None = None,
    waivers: Mapping[str, Sequence[str]] | None = None,
    checks_file: Mapping[str, object] | None = None,
) -> tuple[StageResult, bytes]:
    """Run ``stage`` of ``part`` in a run that records without stopping.

    The run's results and saved files are written in a temporary folder,
    which is removed before this returns; the saved file's bytes are the
    stage as :func:`finish_part` carries it. The saved file records
    ``run.mode`` ``report``.

    Args:
        manifest: The part's manifest (``part_manifest``).
        part: The part's name.
        stage: The stage to run, one of ``manifest``'s.
        release_id: The build the stage belongs to.
        release_candidate, reduced_build, synthetic_smoke, conditions: The
            settings of every run of the part, as the build states them.
        evidence: The stage's evidence.
        artifacts: Artifacts added to ``evidence``.
        registry: The bindings of the part's checks, for a test that brings
            its own; by default the country's.
        waivers: The entries the run waives, each with the options that
            waive it, as the build states them.
        checks_file: The check file ``manifest`` was read from, for a node
            that holds its document and digest as parameters; by default the
            country's packaged file (``open_check_run``).

    Returns:
        The stage's :class:`~microcosm.build.check_run.StageResult` and the
        saved file's bytes.
    """

    with tempfile.TemporaryDirectory(prefix="microcosm-check-stage-") as folder:
        save_path = Path(folder) / f"{stage}.json"
        run = open_check_run(
            manifest,
            part,
            release_id=release_id,
            results_path=Path(folder) / f"{part}.check_results.json",
            save_path=save_path,
            release_candidate=release_candidate,
            registry=registry,
            reduced_build=reduced_build,
            synthetic_smoke=synthetic_smoke,
            conditions=conditions,
            waivers=waivers,
            mode="report",
            checks_file=checks_file,
        )
        # The run is not entered: a node's run is its own, never the open
        # run of its part that ``check_run.run_stage`` finds by name.
        result = run.run_stage(stage, evidence, artifacts=artifacts)
        run.save()
        return result, save_path.read_bytes()


def saved_stage_from_outcomes(
    manifest: GatesManifest,
    part: str,
    stage: str,
    outcomes: Iterable[GateOutcome],
    *,
    release_id: str,
    release_candidate: bool,
    reduced_build: ReducedBuild | None,
    synthetic_smoke: bool,
    conditions: Mapping[str, bool] | None,
) -> bytes:
    """``stage`` of ``part``, saved from outcomes evaluated elsewhere.

    Records the outcomes in a run that records without stopping, evaluating
    nothing (:meth:`~microcosm.build.check_run.CheckRun.record_stage`), and
    returns the saved file's bytes, which :func:`finish_part` carries as it
    carries a stage :func:`run_stage_in_node` saved.

    Args:
        manifest: The part's manifest (``part_manifest``).
        part: The part's name.
        stage: The stage, one of ``manifest``'s.
        outcomes: The stage's outcomes: exactly its entries', each once.
        release_id: The build the stage belongs to.
        release_candidate, reduced_build, synthetic_smoke, conditions: The
            settings of every run of the part, as the build states them.

    Raises:
        ValueError: The outcomes are not the stage's entries', or an outcome
            does not resolve an entry ``manifest`` declares.
    """

    with tempfile.TemporaryDirectory(prefix="microcosm-check-stage-") as folder:
        save_path = Path(folder) / f"{stage}.json"
        run = open_check_run(
            manifest,
            part,
            release_id=release_id,
            results_path=Path(folder) / f"{part}.check_results.json",
            save_path=save_path,
            release_candidate=release_candidate,
            registry={},
            reduced_build=reduced_build,
            synthetic_smoke=synthetic_smoke,
            conditions=conditions,
            mode="report",
        )
        run.record_stage(stage, outcomes)
        run.save()
        return save_path.read_bytes()


def saved_without_stages(
    manifest: GatesManifest,
    part: str,
    *,
    release_id: str,
    release_candidate: bool,
    reduced_build: ReducedBuild | None,
    synthetic_smoke: bool,
    conditions: Mapping[str, bool] | None,
    checks_file: Mapping[str, object] | None = None,
) -> bytes:
    """A saved file of ``part`` that holds no stage, for a node that ran
    none: carried into the part, it adds nothing. ``checks_file`` is
    :func:`run_stage_in_node`'s."""

    with tempfile.TemporaryDirectory(prefix="microcosm-check-stage-") as folder:
        save_path = Path(folder) / "no-stage.json"
        run = open_check_run(
            manifest,
            part,
            release_id=release_id,
            results_path=Path(folder) / f"{part}.check_results.json",
            save_path=save_path,
            release_candidate=release_candidate,
            registry={},
            reduced_build=reduced_build,
            synthetic_smoke=synthetic_smoke,
            conditions=conditions,
            mode="report",
            checks_file=checks_file,
        )
        run.save()
        return save_path.read_bytes()


def finish_part(
    manifest: GatesManifest,
    part: str,
    *,
    release_id: str,
    results_path: Path,
    carried: Iterable[tuple[str, bytes | Path]],
    release_candidate: bool,
    reduced_build: ReducedBuild | None,
    synthetic_smoke: bool,
    conditions: Mapping[str, bool] | None,
    registry: Mapping[str, GateBinding] | None = None,
    waivers: Mapping[str, Sequence[str]] | None = None,
    require_carried: bool = False,
) -> dict[str, object]:
    """Finish ``part`` with the stages earlier runs saved, and write its file.

    Args:
        manifest: The part's manifest (``part_manifest``).
        part: The part's name.
        release_id: The build the part belongs to.
        results_path: Where the finished part file is written.
        carried: ``(stage, saved)`` pairs in run order: each saved stage's
            bytes, as :func:`run_stage_in_node` returned them, or the path of
            a file a check run saved. A stage saved under other settings is
            recorded as missing evidence, unless ``require_carried``.
        release_candidate, reduced_build, synthetic_smoke, conditions: The
            settings of every run of the part.
        registry: The bindings of the part's checks, for a test that brings
            its own; by default the country's.
        waivers: The entries the run waives, each with the options that
            waive it. A carried stage is decided again under these, not the
            saving run's, so the build passes the waivers it gave the node.
        require_carried: Refuse a saved stage the part can't take, before the
            part file is written.

    Returns:
        The finished part file's document.

    Raises:
        ValueError: With ``require_carried``, a saved stage can't be taken;
            the message says why.
        StageBlockedError: A stage blocks; the part file is written first,
            stopped at that stage.
    """

    with tempfile.TemporaryDirectory(prefix="microcosm-check-part-") as folder:
        sources: list[tuple[str, Path]] = []
        for index, (stage, saved) in enumerate(carried):
            if isinstance(saved, bytes):
                source = Path(folder) / f"{index:02d}.{stage}.json"
                source.write_bytes(saved)
            else:
                source = Path(saved)
            sources.append((stage, source))
        run = open_check_run(
            manifest,
            part,
            release_id=release_id,
            results_path=results_path,
            release_candidate=release_candidate,
            registry=registry,
            carry_from=sources,
            reduced_build=reduced_build,
            synthetic_smoke=synthetic_smoke,
            conditions=conditions,
            waivers=waivers,
        )
        if require_carried and run.missing:
            raise ValueError("; ".join(run.missing))
        with run:
            document = run.finish()
    assert document is not None
    return document
