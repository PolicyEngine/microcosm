"""The pool decides its checks through the shared check runner (microcosm#1585 item 11).

``tools/build_us_multispine_pool.py`` opens the ``pool`` part of
``us/checks.json`` around its build, and each place that has a stage's
evidence runs that stage through ``run_stage``. Each of the pool's failures
stops it where it stopped before the move: a failed location, hours-worked
or weights-audit check raises, so the process exits 1, and a failed end check
marks the pool not ready and the tool returns 1. The error names the failed
entries and their failure lines, and the part's results file,
``<out dir>/<pool stem>.check_results.json``, records where the run stopped.

These cases run the tool's entry point on the stacked pool's fixtures, which
read the US engine's variable metadata. The hours-worked case is in
``tests/engine_free/us/test_us_multispine_pool_check_run.py``, and the
block-location case in ``test_us_multispine_pool_block_location.py``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import ModuleType

import pytest

import microcosm.build.gates as gates_module
import microcosm.build.us_runtime.puma_ladder as us_puma_ladder_module
from microcosm.build.check_run import StageBlockedError
from microcosm.build.gates import GateResult
from microcosm.build.logbook import load_logbook_row
from test_support.microcosm_build.us_multispine_pool_tool import (  # noqa: F401
    _install_stacked_entrypoint_stubs,
    _prime_worker_identity,
    _stacked_main_argv,
    pool_tool,
)

# Test functions take the imported ``pool_tool`` fixture as a parameter.
# ruff: noqa: F811


def _part(path: Path) -> dict:
    """The one part a results file holds."""

    (part,) = json.loads(path.read_text(encoding="utf-8"))["parts"]
    assert part["part"] == "pool"
    return part


def _stage(part: dict, name: str) -> dict:
    return next(stage for stage in part["stages"] if stage["stage"] == name)


def _outcome(part: dict, entry_id: str) -> dict:
    return next(
        outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
        if outcome["entry"] == entry_id
    )


def _tool_results(tmp_path: Path) -> dict:
    """The part file the tool writes beside ``--out``'s pool."""

    return _part(tmp_path / "stacked-pool.check_results.json")


def _only_logbook_row(tmp_path: Path):
    (path,) = (tmp_path / "logbook-spool").glob("*.json")
    return load_logbook_row(path)


def _logbook_row_after(tmp_path: Path, predecessor_digest: str):
    """The Logbook row the attempt after ``predecessor_digest``'s wrote."""

    rows = [
        load_logbook_row(path) for path in (tmp_path / "logbook-spool").glob("*.json")
    ]
    return next(row for row in rows if row.prev_row_digest == predecessor_digest)


def _saved_stages(tmp_path: Path) -> dict[str, list[str]]:
    """Each checkpoint's saved check results: the stages its file holds."""

    return {
        path.stem: [stage["stage"] for stage in _part(path)["stages"]]
        for path in tmp_path.rglob("check_results/*.json")
    }


def test_a_failed_puma_ladder_stops_a_cold_pool_at_its_location_stage(
    pool_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_stacked_entrypoint_stubs(
        pool_tool,
        monkeypatch,
        tmp_path,
        terminal="success",
        real_geography_assignment=True,
    )
    failing = GateResult(
        name="us_puma_ladder", passed=False, failures=("fixture ladder failure",)
    )
    # The check calls the ladder gate on its own module.
    monkeypatch.setattr(
        us_puma_ladder_module,
        "us_puma_ladder_gate",
        lambda *_args, **_kwargs: failing,
    )

    with pytest.raises(StageBlockedError) as raised:
        pool_tool.main(_stacked_main_argv(tmp_path))

    assert "[us_pool_puma_ladder] fixture ladder failure" in str(raised.value)
    part = _tool_results(tmp_path)
    assert part["stopped_at"] == "pool.location"
    assert _stage(part, "pool.location")["status"] == "failed"
    ladder = _outcome(part, "us_pool_puma_ladder")
    assert (ladder["status"], ladder["blocking"], ladder["failures"]) == (
        "failed",
        True,
        ["fixture ladder failure"],
    )
    # The legacy location rule draws no block.
    assert _outcome(part, "us_pool_block_location")["status"] == "not_applicable"
    assert _stage(part, "pool.end")["status"] == "unreached"
    row = _only_logbook_row(tmp_path)
    assert row.disposition == "failed"
    assert row.gate_verdicts["pipeline_error"]["verdict"] == "error"


def test_a_failed_weights_audit_stops_the_pool_before_its_transferred_checkpoint(
    pool_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    _install_stacked_entrypoint_stubs(
        pool_tool,
        monkeypatch,
        tmp_path,
        terminal="success",
        real_geography_assignment=True,
    )
    failing = GateResult(
        name="weights_audit", passed=False, failures=("fixture audit failure",)
    )
    # The check calls the shared fit weight audit on its own module.
    monkeypatch.setattr(gates_module, "weights_audit_gate", lambda fit_records: failing)

    with pytest.raises(StageBlockedError) as raised:
        pool_tool.main(_stacked_main_argv(tmp_path))

    assert "[us_pool_weights_audit] fixture audit failure" in str(raised.value)
    part = _tool_results(tmp_path)
    assert part["stopped_at"] == "pool.weights_audit"
    assert _stage(part, "pool.location")["status"] == "passed"
    audit = _outcome(part, "us_pool_weights_audit")
    assert (audit["status"], audit["blocking"], audit["failures"]) == (
        "failed",
        True,
        ["fixture audit failure"],
    )
    # The assembled checkpoint saved the location stage it came after; the
    # transferred checkpoint was never reached.
    (assembled,) = tmp_path.rglob("check_results/assembled.json")
    assert [stage["stage"] for stage in _part(assembled)["stages"]] == ["pool.location"]
    assert not list(tmp_path.rglob("check_results/transferred.json"))
    assert _only_logbook_row(tmp_path).disposition == "failed"


_END_RECORD_NAMES = (
    "us_stacked_completeness",
    "us_by_origin_battery",
    "immigration_composition",
)


def _report_pool_manifest(tmp_path: Path) -> dict:
    """The manifest a ``--checks report`` pool wrote, which its failed
    stage marks not ready: its ``agreement_gate`` holds that stage's failed
    verdict beside the end checks, which pass."""

    manifest = json.loads(
        (tmp_path / "stacked-pool.manifest.json").read_text(encoding="utf-8")
    )
    assert (manifest["status"], manifest["simulation_ready"]) == ("gate_failed", False)
    assert manifest["terminal_gates"] == manifest["agreement_gate"]
    assert manifest["agreement_gate"]["passed"] is False
    gates = manifest["agreement_gate"]["gates"]
    assert all(gates[name]["passed"] for name in _END_RECORD_NAMES)
    return manifest


def test_a_report_pool_goes_on_past_a_failed_puma_ladder_and_is_not_ready(
    pool_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    _install_stacked_entrypoint_stubs(
        pool_tool,
        monkeypatch,
        tmp_path,
        terminal="success",
        real_geography_assignment=True,
    )
    failing = GateResult(
        name="us_puma_ladder", passed=False, failures=("fixture ladder failure",)
    )
    # The check calls the ladder gate on its own module, and the tool's
    # receipt check computes it again through its own import, so a real
    # failure fails in both.
    for module in (us_puma_ladder_module, pool_tool):
        monkeypatch.setattr(
            module, "us_puma_ladder_gate", lambda *_args, **_kwargs: failing
        )

    assert pool_tool.main([*_stacked_main_argv(tmp_path), "--checks", "report"]) == 1

    manifest = _report_pool_manifest(tmp_path)
    assert set(manifest["agreement_gate"]["gates"]) == {
        *_END_RECORD_NAMES,
        "us_puma_ladder",
    }
    assert manifest["agreement_gate"]["gates"]["us_puma_ladder"]["failures"] == [
        "fixture ladder failure"
    ]
    # The location receipt records the failure the build went on past.
    assert manifest["geography_assignment"]["gate"]["passed"] is False
    part = _tool_results(tmp_path)
    assert (part["run"]["mode"], part["finished"], part["stopped_at"]) == (
        "report",
        True,
        None,
    )
    assert _stage(part, "pool.location")["status"] == "failed"
    assert _outcome(part, "us_pool_puma_ladder")["blocking"] is True
    assert _stage(part, "pool.end")["status"] == "passed"
    row = _only_logbook_row(tmp_path)
    assert row.disposition == "failed"
    assert row.gate_verdicts["us_puma_ladder"]["verdict"] == "failed"


def test_a_report_pool_goes_on_past_a_failed_weights_audit_and_is_not_ready(
    pool_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    _install_stacked_entrypoint_stubs(
        pool_tool,
        monkeypatch,
        tmp_path,
        terminal="success",
        real_geography_assignment=True,
    )
    failing = GateResult(
        name="weights_audit", passed=False, failures=("fixture audit failure",)
    )
    monkeypatch.setattr(gates_module, "weights_audit_gate", lambda fit_records: failing)

    assert pool_tool.main([*_stacked_main_argv(tmp_path), "--checks", "report"]) == 1

    manifest = _report_pool_manifest(tmp_path)
    assert set(manifest["agreement_gate"]["gates"]) == {
        *_END_RECORD_NAMES,
        "weights_audit",
    }
    part = _tool_results(tmp_path)
    assert (part["run"]["mode"], part["stopped_at"]) == ("report", None)
    assert _stage(part, "pool.weights_audit")["status"] == "failed"
    # The checkpoint after the audit is written, with the stage it decided.
    (transferred,) = tmp_path.rglob("check_results/transferred.json")
    assert "pool.weights_audit" in [
        stage["stage"] for stage in _part(transferred)["stages"]
    ]
    assert _only_logbook_row(tmp_path).disposition == "failed"


@pytest.mark.parametrize(
    ("terminal", "entry_id", "record_name", "line", "failed_stage"),
    [
        (
            "red",
            "us_pool_by_origin_battery",
            "us_by_origin_battery",
            "fixture terminal failure",
            "pool.end",
        ),
        (
            "immigration_red",
            "us_pool_immigration_composition",
            "immigration_composition",
            "fixture immigration terminal failure",
            "pool.immigration",
        ),
    ],
)
def test_a_failed_end_check_marks_the_pool_not_ready_and_returns_1(
    pool_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    terminal: str,
    entry_id: str,
    record_name: str,
    line: str,
    failed_stage: str,
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    _install_stacked_entrypoint_stubs(
        pool_tool,
        monkeypatch,
        tmp_path,
        terminal=terminal,
    )

    assert pool_tool.main(_stacked_main_argv(tmp_path)) == 1

    manifest = json.loads(
        (tmp_path / "stacked-pool.manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "gate_failed"
    assert manifest["simulation_ready"] is False
    assert manifest["terminal_gates"]["gates"][record_name] == {
        "passed": False,
        "failures": [line],
        "details": {},
    }
    row = _only_logbook_row(tmp_path)
    assert row.disposition == "failed"
    assert row.gate_verdicts[record_name]["verdict"] == "failed"
    part = _tool_results(tmp_path)
    assert part["finished"] is True
    # The results name the first failed stage in the check file's order as
    # where the run stopped, whichever call decided it.
    assert part["stopped_at"] == failed_stage
    failed = _outcome(part, entry_id)
    assert (failed["status"], failed["blocking"], failed["failures"]) == (
        "failed",
        True,
        [line],
    )
    # The immigration check runs on the persistent frame in a stage of its
    # own, which the end stage decides.
    assert _stage(part, "pool.immigration")["decided_at"] == "pool.end"
    assert _stage(part, failed_stage)["status"] == "failed"


def test_a_stacked_end_check_that_raises_ends_the_pool_with_its_own_error(
    pool_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    sealed_names = gates_module._STACKED_AUTHORITY_GATE_NAMES
    _install_stacked_entrypoint_stubs(
        pool_tool,
        monkeypatch,
        tmp_path,
        terminal="completeness_raises",
    )
    # As in a real build, the pool's manifest accepts the completeness and
    # by-origin results only as their checks seal them, which the failed
    # result of a check that raised is not.
    monkeypatch.setattr(gates_module, "_STACKED_AUTHORITY_GATE_NAMES", sealed_names)

    with pytest.raises(Exception) as raised:
        pool_tool.main(_stacked_main_argv(tmp_path))

    assert "fixture completeness crash" in str(raised.value)
    assert isinstance(raised.value, RuntimeError)
    assert not (tmp_path / "stacked-pool.manifest.json").exists()
    part = _tool_results(tmp_path)
    failed = _outcome(part, "us_pool_stacked_completeness")
    assert failed["status"] == "failed"
    assert failed["details"]["evaluation_error"] == {
        "type": "ValueError",
        "message": "fixture completeness crash",
    }


def test_a_resumed_pool_carries_the_stages_its_checkpoints_saved(
    pool_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    _install_stacked_entrypoint_stubs(
        pool_tool,
        monkeypatch,
        tmp_path,
        terminal="success",
        real_geography_assignment=True,
    )
    assert pool_tool.main(_stacked_main_argv(tmp_path)) == 0
    first = _tool_results(tmp_path)
    assert first["finished"] is True and first["stopped_at"] is None
    # Each checkpoint saved the stages decided since the one before it.
    each_checkpoints_stages = {
        "assembled": ["pool.location"],
        "transferred": ["pool.weights_audit"],
        "simulated": [],
    }
    assert _saved_stages(tmp_path) == each_checkpoints_stages
    row = _only_logbook_row(tmp_path)
    checkpoint_root = next(
        (tmp_path / "stacked-pool.checkpoints" / "stacked").iterdir()
    )

    # Resumed from the simulated checkpoint, then, with the later checkpoints
    # removed, from the transferred and the assembled ones: each resume
    # carries the stages its checkpoints saved, decides the rest, and saves
    # the checkpoints it writes again with only the stages it decided.
    for removed in ((), ("simulated",), ("transferred", "simulated")):
        for checkpoint in removed:
            for suffix in (".h5", ".manifest.json"):
                (checkpoint_root / f"{checkpoint}.checkpoint{suffix}").unlink()
        assert (
            pool_tool.main(_stacked_main_argv(tmp_path, predecessor=row.row_digest))
            == 0
        )
        row = _logbook_row_after(tmp_path, row.row_digest)

        resumed = _tool_results(tmp_path)
        assert resumed["finished"] is True and resumed["stopped_at"] is None
        for name in ("pool.location", "pool.weights_audit"):
            assert _stage(resumed, name) == _stage(first, name)
        assert _stage(resumed, "pool.end")["status"] == "passed"
        assert _saved_stages(tmp_path) == each_checkpoints_stages


def test_a_checkpoint_saved_before_the_pools_check_results_resumes_without_outcomes(
    pool_tool: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    _install_stacked_entrypoint_stubs(
        pool_tool,
        monkeypatch,
        tmp_path,
        terminal="success",
        real_geography_assignment=True,
    )
    assert pool_tool.main(_stacked_main_argv(tmp_path)) == 0
    first_row = _only_logbook_row(tmp_path)
    # A checkpoint written before the pool saved its check results has none.
    (results_directory,) = {
        path.parent for path in tmp_path.rglob("check_results/*.json")
    }
    shutil.rmtree(results_directory)

    assert (
        pool_tool.main(_stacked_main_argv(tmp_path, predecessor=first_row.row_digest))
        == 0
    )

    # The stages before the checkpoint have no outcome, which blocks nothing
    # on a pool, and each says which step saved no check results and why.
    resumed = _tool_results(tmp_path)
    assert resumed["finished"] is True and resumed["stopped_at"] is None
    advice = (
        "the assembled step saved no check results: a checkpoint written "
        "before the pool saved its check results"
    )
    for name in ("pool.location", "pool.weights_audit"):
        stage = _stage(resumed, name)
        assert stage["status"] == "passed"
        absent = [
            outcome
            for outcome in stage["outcomes"]
            if outcome["status"] == "evidence_absent"
        ]
        assert absent
        for outcome in absent:
            assert outcome["blocking"] is False
            assert advice in outcome["reason"]
    assert _stage(resumed, "pool.end")["status"] == "passed"
