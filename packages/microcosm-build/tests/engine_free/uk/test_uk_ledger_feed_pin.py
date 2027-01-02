"""The UK national build's Chronicle feed pin, as an entry that
``--allow-unpinned-feed`` waives (2.1 · 4).

The national targets node holds the Ledger artifact it loads to the
committed feed pin (``uk/chronicle_feed.json``). Without the option a feed
that differs is refused before anything compiles, as before this entry
existed. With it the build goes on, and after the graph stage
``national_feed.pin`` records each mismatch between the feed and the pin the
node recorded under entry ``uk_national_ledger_feed_pin``: failed, waived by
the option and not blocking, in the part file of ``national_feed``, a part of
its own that certification leaves out. The stage runs after the graph, as
the source preflight's does (2.1 · 2), so no node's key holds the check
runner.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.check_registry import check_bindings
from microcosm.build.check_run import StageBlockedError
from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import part_manifest
from microcosm.build.uk_runtime import full_targets, graph_national
from microcosm.build.uk_runtime.chronicle_feed import (
    UKChronicleFeedPinError,
    load_uk_chronicle_feed,
    require_committed_uk_chronicle_feed_pin,
    uk_chronicle_feed_pin_mismatches,
)
from microcosm.diagnostics.check_results import CheckResultsV1

_ENTRY = "uk_national_ledger_feed_pin"
_STAGE = "national_feed.pin"
_OPTION = "--allow-unpinned-feed"
_RELEASE_ID = "uk-national-feed-pin-test"
#: The facts digest of a feed that is not the committed one.
_FOREIGN_FACTS = "0" * 64


def _foreign_feed_lines() -> tuple[str, ...]:
    pin = load_uk_chronicle_feed()
    return uk_chronicle_feed_pin_mismatches(
        _FOREIGN_FACTS, manifest_sha256=pin.manifest_sha256, pin=pin
    )


def _finished_part(tmp_path: Path, saved: bytes, *, allow_unpinned_feed: bool) -> dict:
    """Finish the part as the national build does after its graph, and
    return its one part, validated against the published schema."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    results_path = tmp_path / "microcosm_uk_2024_25.national_feed.check_results.json"
    graph_national.finish_uk_national_feed(
        saved,
        release_id=_RELEASE_ID,
        results_path=results_path,
        allow_unpinned_feed=allow_unpinned_feed,
    )
    document = json.loads(results_path.read_text(encoding="utf-8"))
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    return part


def _only_outcome(part: dict) -> dict:
    (stage,) = part["stages"]
    assert stage["stage"] == _STAGE
    (row,) = stage["outcomes"]
    assert (row["entry"], row["check"]) == (_ENTRY, "uk_ledger_feed_pin")
    return row


def test_the_only_waivable_uk_entry_is_the_feed_pin():
    """``uk/checks.json`` declares one waivable entry, the feed pin: a
    release-blocking entry with no parameters that applies to every run of
    its part, ``national_feed``, whose one stage follows the calibration
    part's. The UK bindings bind its check."""
    gates = load_country_spec("uk").gates
    assert [entry.id for entry in gates.gates if entry.waivable] == [_ENTRY]
    (entry,) = (entry for entry in gates.gates if entry.id == _ENTRY)
    assert (entry.gate, entry.phase, entry.criticality) == (
        "uk_ledger_feed_pin",
        _STAGE,
        "release_blocking",
    )
    assert dict(entry.parameters) == {}
    assert entry.applies_when is None
    part = part_manifest(gates, "national_feed")
    assert part.phases == (_STAGE,)
    assert [entry.id for entry in part.gates] == [_ENTRY]
    stages = list(gates.phases)
    assert stages.index(_STAGE) == stages.index("calibration.end") + 1
    assert "uk_ledger_feed_pin" in check_bindings("uk")


@pytest.mark.parametrize("allow_unpinned_feed", [False, True])
def test_a_pinned_feed_passes_the_entry(tmp_path, allow_unpinned_feed):
    """The committed feed leaves no mismatch, so the node's stage passes
    the entry, with or without the option, and the finished part passes:
    nothing is waived, though the run names the option it was given."""
    pin = load_uk_chronicle_feed()
    assert (
        uk_chronicle_feed_pin_mismatches(
            pin.facts_sha256, manifest_sha256=pin.manifest_sha256, pin=pin
        )
        == ()
    )
    result, saved = graph_national.run_national_feed_stage(
        (), allow_unpinned_feed=allow_unpinned_feed
    )
    assert result.stage == _STAGE
    assert result.blocking == ()
    assert result.outcomes[_ENTRY].status.value == "passed"
    part = _finished_part(tmp_path, saved, allow_unpinned_feed=allow_unpinned_feed)
    assert (part["part"], part["finished"], part["stopped_at"]) == (
        "national_feed",
        True,
        None,
    )
    assert part["run"]["mode"] == "enforce"
    assert part["run"]["conditions"] == {}
    assert part["run"]["waivers"] == (
        {_ENTRY: [_OPTION]} if allow_unpinned_feed else {}
    )
    assert part["stages"][0]["status"] == "passed"
    row = _only_outcome(part)
    assert (row["status"], row["waived"], row["blocking"]) == ("passed", False, False)


def test_the_mismatches_are_the_recorded_feed_against_the_recorded_pin():
    """After the graph the stage's lines come from the targets node's
    register: its ``chronicle_provenance``, the feed it loaded, against its
    ``chronicle_feed_pin``, the pin it held the feed to. They are the lines
    the loader's own check names, facts then manifest, and none for the
    pinned feed."""
    pin = load_uk_chronicle_feed()

    def register(facts_sha256: str, manifest_sha256: str | None) -> dict:
        loaded = {"facts_sha256": facts_sha256, "artifact_id": "fixture"}
        if manifest_sha256 is not None:
            loaded["manifest_sha256"] = manifest_sha256
        return {"chronicle_provenance": loaded, "chronicle_feed_pin": pin.to_dict()}

    assert (
        graph_national.national_feed_pin_mismatches(
            register(pin.facts_sha256, pin.manifest_sha256)
        )
        == ()
    )
    assert (
        graph_national.national_feed_pin_mismatches(
            register(_FOREIGN_FACTS, pin.manifest_sha256)
        )
        == _foreign_feed_lines()
    )
    assert graph_national.national_feed_pin_mismatches(
        register(_FOREIGN_FACTS, None)
    ) == uk_chronicle_feed_pin_mismatches(_FOREIGN_FACTS, manifest_sha256=None, pin=pin)


def test_an_unpinned_feed_is_refused_at_the_node_as_today(monkeypatch, tmp_path):
    """Without the option the targets loader refuses a feed that is not the
    committed one, with the message it gave before the entry existed and
    before the register compiles, so the build never reaches the stage. The
    mismatch lines are the ones that message names. Given them without the
    option, the stage would block the entry, and finishing the part would
    stop the build."""
    pin = load_uk_chronicle_feed()
    lines = _foreign_feed_lines()
    assert lines == (f"facts: loaded {_FOREIGN_FACTS}, committed {pin.facts_sha256}",)
    with pytest.raises(UKChronicleFeedPinError) as refused:
        require_committed_uk_chronicle_feed_pin(
            _FOREIGN_FACTS,
            manifest_sha256=pin.manifest_sha256,
            allow_unpinned_feed=False,
            pin=pin,
        )
    assert str(refused.value) == (
        "Chronicle artifact differs from the committed UK national feed pin: "
        f"{lines[0]}; pass --allow-unpinned-feed only for an explicitly "
        "reviewed diagnostic run"
    )
    foreign = SimpleNamespace(
        facts=({"feed": True},),
        facts_sha256=_FOREIGN_FACTS,
        manifest_sha256=pin.manifest_sha256,
        fact_schema_versions=pin.consumer_fact_schema_versions,
        provenance=lambda: {"artifact_id": "foreign"},
    )
    monkeypatch.setattr(
        full_targets, "load_ledger_consumer_artifact", lambda *args, **kwargs: foreign
    )

    def compile_must_not_run(facts, *, target_period):
        raise AssertionError("the register compiled before the feed pin was checked")

    monkeypatch.setattr(
        full_targets, "compile_uk_target_registry", compile_must_not_run
    )
    with pytest.raises(UKChronicleFeedPinError, match="facts: loaded 0"):
        full_targets.load_uk_national_target_inputs(
            "facts.jsonl",
            calibration_year=2025,
            exclusions_evaluated_on=date(2026, 10, 16),
        )
    result, saved = graph_national.run_national_feed_stage(
        lines, allow_unpinned_feed=False
    )
    assert result.blocking == (_ENTRY,)
    with pytest.raises(StageBlockedError) as stopped:
        _finished_part(tmp_path, saved, allow_unpinned_feed=False)
    assert stopped.value.stopped_at == _STAGE


def test_the_option_waives_the_entry_and_the_build_goes_on(tmp_path):
    """With the option the stage records each mismatch line as the
    entry's failure, waived and not blocking, and the finished part passes
    its stage and names the option that waived the entry. The finish decides
    the carried stage again under its own waivers, so a finish without the
    option's waiver stops the build."""
    lines = _foreign_feed_lines()
    result, saved = graph_national.run_national_feed_stage(
        lines, allow_unpinned_feed=True
    )
    assert result.blocking == ()
    outcome = result.outcomes[_ENTRY]
    assert outcome.status.value == "failed"
    assert tuple(outcome.result.failures) == lines
    part = _finished_part(tmp_path / "waived", saved, allow_unpinned_feed=True)
    assert (part["finished"], part["stopped_at"]) == (True, None)
    assert part["run"]["waivers"] == {_ENTRY: [_OPTION]}
    assert part["stages"][0]["status"] == "passed"
    row = _only_outcome(part)
    assert (row["status"], row["waived"], row["blocking"]) == ("failed", True, False)
    assert tuple(row["failures"]) == lines
    with pytest.raises(StageBlockedError):
        _finished_part(tmp_path / "unwaived", saved, allow_unpinned_feed=False)
