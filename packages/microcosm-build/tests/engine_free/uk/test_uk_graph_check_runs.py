"""A graph node's stage carried into the part its build finishes.

A UK check node runs inside ``run_graph``, which caches its result and
reuses it on resume, so it runs its stage in a run of its own that records
and doesn't stop (``run_stage_in_node``) and returns the saved file's bytes
as an artifact. After the graph the build carries those bytes into the part's
run and finishes it (``finish_part``), which writes the part file and stops
on a block. Carrying compares the run's settings, so a stage saved under
another reduction is missing evidence in the finished part.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from microcosm.build.check_run import StageBlockedError
from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import EvidenceContext, ReducedBuild, part_manifest
from microcosm.build.uk_runtime.graph_check_runs import finish_part, run_stage_in_node
from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.uk_household_base import passing_registry

_RELEASE_ID = "uk-graph-check-runs-test"


def _spine_part():
    manifest = part_manifest(load_country_spec("uk").gates, "spine")
    return manifest, passing_registry(manifest)


def _node_stage(manifest, registry, stage: str, *, reduced_build=None):
    return run_stage_in_node(
        manifest,
        "spine",
        stage,
        release_id=_RELEASE_ID,
        release_candidate=False,
        reduced_build=reduced_build,
        synthetic_smoke=False,
        conditions=None,
        evidence=EvidenceContext(),
        registry=registry,
    )


def _finish(manifest, registry, results_path: Path, carried, *, reduced_build=None):
    return finish_part(
        manifest,
        "spine",
        release_id=_RELEASE_ID,
        results_path=results_path,
        carried=carried,
        release_candidate=False,
        reduced_build=reduced_build,
        synthetic_smoke=False,
        conditions=None,
        registry=registry,
    )


def test_a_node_stage_carries_into_the_finished_part(tmp_path: Path) -> None:
    """Each node's stage, saved as bytes in a run that records without
    stopping, carries into the run the build finishes: the part file holds
    both stages passed, finished, in ``enforce`` mode."""
    manifest, registry = _spine_part()
    carried = []
    for stage in manifest.phases:
        result, saved = _node_stage(manifest, registry, stage)
        assert result.stage == stage
        assert result.blocking == ()
        document = json.loads(saved)
        CheckResultsV1.model_validate(document)
        (part,) = document["parts"]
        assert (part["finished"], part["run"]["mode"]) == (False, "report")
        assert [row["stage"] for row in part["stages"]] == [stage]
        carried.append((stage, saved))
    results_path = tmp_path / "spine.check_results.json"
    _finish(manifest, registry, results_path, carried)
    document = json.loads(results_path.read_text(encoding="utf-8"))
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    assert part["part"] == "spine"
    assert (part["finished"], part["stopped_at"]) == (True, None)
    assert part["run"]["mode"] == "enforce"
    assert [(row["stage"], row["status"]) for row in part["stages"]] == [
        (stage, "passed") for stage in manifest.phases
    ]


def test_a_node_stage_that_blocks_stops_the_finished_part(tmp_path: Path) -> None:
    """A node's run records a block without stopping; the run that finishes
    the part stops on it, writing the part file stopped at that stage."""
    from microcosm.build.gate_battery import EvaluatorBinding
    from microcosm.build.gates import GateResult

    manifest, registry = _spine_part()
    entry = next(
        entry
        for entry in manifest.gates
        if entry.phase == "spine.assembled" and entry.criticality == "release_blocking"
    )
    registry[entry.gate] = EvaluatorBinding(
        name=entry.gate,
        evaluator=lambda context, parameters: GateResult(
            name=entry.gate, passed=False, failures=("synthetic failure",)
        ),
        parameter_keys=registry[entry.gate].parameter_keys,
        needs_frame=False,
    )
    result, saved = _node_stage(manifest, registry, "spine.assembled")
    assert entry.id in result.blocking
    results_path = tmp_path / "spine.check_results.json"
    with pytest.raises(StageBlockedError) as stopped:
        _finish(manifest, registry, results_path, [("spine.assembled", saved)])
    assert stopped.value.stopped_at == "spine.assembled"
    (part,) = json.loads(results_path.read_text(encoding="utf-8"))["parts"]
    assert part["stopped_at"] == "spine.assembled"


def test_a_stage_saved_under_another_reduction_is_missing_evidence(
    tmp_path: Path,
) -> None:
    """A stage a node saved on a sample build, carried into a run that
    states no reduction, is not read: its entries have no evidence in the
    finished part."""
    manifest, registry = _spine_part()
    stage = manifest.phases[0]
    _, saved = _node_stage(
        manifest, registry, stage, reduced_build=ReducedBuild(sample_fraction=0.1)
    )
    results_path = tmp_path / "spine.check_results.json"
    try:
        _finish(manifest, registry, results_path, [(stage, saved)])
    except StageBlockedError:
        pass
    (part,) = json.loads(results_path.read_text(encoding="utf-8"))["parts"]
    (row,) = [row for row in part["stages"] if row["stage"] == stage]
    assert row["outcomes"]
    assert {outcome["status"] for outcome in row["outcomes"]} == {"evidence_absent"}


def _recorded_stage(manifest, stage: str, outcomes):
    from microcosm.build.uk_runtime.graph_check_runs import saved_stage_from_outcomes

    return saved_stage_from_outcomes(
        manifest,
        "spine",
        stage,
        outcomes,
        release_id=_RELEASE_ID,
        release_candidate=False,
        reduced_build=None,
        synthetic_smoke=False,
        conditions=None,
    )


def test_a_stage_recorded_from_outcomes_finishes_as_an_evaluated_one(
    tmp_path: Path,
) -> None:
    """A stage whose outcomes another process evaluated, recorded without
    evaluating anything (2.1 · 2), carries into the finished part as the
    stage evaluated in a node's run does: the two part files hold the same
    stage rows."""
    manifest, registry = _spine_part()
    first = manifest.phases[0]
    evaluated = {}
    for stage in manifest.phases:
        result, saved = _node_stage(manifest, registry, stage)
        evaluated[stage] = (result, saved)
    recorded = _recorded_stage(
        manifest, first, tuple(evaluated[first][0].outcomes.values())
    )
    (part,) = json.loads(recorded)["parts"]
    assert (part["finished"], part["run"]["mode"]) == (False, "report")
    assert [row["stage"] for row in part["stages"] if row["status"] != "pending"] == [
        first
    ]
    rows = {}
    for name, first_saved in (
        ("evaluated", evaluated[first][1]),
        ("recorded", recorded),
    ):
        carried = [
            (stage, first_saved if stage == first else saved)
            for stage, (_, saved) in evaluated.items()
        ]
        results_path = tmp_path / f"{name}.check_results.json"
        _finish(manifest, registry, results_path, carried)
        document = json.loads(results_path.read_text(encoding="utf-8"))
        CheckResultsV1.model_validate(document)
        (finished,) = document["parts"]
        rows[name] = finished["stages"]
    assert rows["recorded"] == rows["evaluated"]


def test_recording_refuses_outcomes_that_are_not_the_stages_entries() -> None:
    """The outcomes recorded for a stage are exactly its entries': one
    missing, or one of another stage, is refused."""
    manifest, registry = _spine_part()
    first, second = manifest.phases[:2]
    first_outcomes = tuple(_node_stage(manifest, registry, first)[0].outcomes.values())
    second_outcomes = tuple(
        _node_stage(manifest, registry, second)[0].outcomes.values()
    )
    with pytest.raises(ValueError, match="entries"):
        _recorded_stage(manifest, first, first_outcomes[1:])
    with pytest.raises(ValueError, match="entries"):
        _recorded_stage(manifest, first, (*first_outcomes, *second_outcomes))
