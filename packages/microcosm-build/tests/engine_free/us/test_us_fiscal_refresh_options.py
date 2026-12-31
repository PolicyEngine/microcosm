"""The US national tool's options that relax its checks (2.1 · 4).

``tools/build_us_fiscal_refresh_release.py`` relaxes its checks through
``--checks`` alone (``test_us_checks_option.py``), and through receipts in
committed lists. Thirteen options that skipped or relaxed a check, or gave a
per-run list of exceptions, are gone, and the parser refuses them. Two
reviewed diagnostic settings stay, each waiving its own ``waivable`` entry of
``us/checks.json``: ``--allow-unpinned-feed`` (``us_national_ledger_feed_pin``
and ``us_national_esi_anchor_feed``) and ``--allow-unaged-dollar-targets``
(``us_national_dollar_target_aging``). A waived entry's failure is recorded
``failed``, ``waived`` and not blocking, and the build goes on as it did with
the option before; without the setting the entry stops the build where it
runs, as the build stopped before.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from types import SimpleNamespace

import pytest

from microcosm.build.check_run import StageBlockedError
from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed
from microcosm.calibrate.registry import TargetRegistry, TargetSpec
from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.us_national_gate_battery import (
    NATIONAL_PART,
    open_national_check_run,
)
from test_support.microcosm_build.us_tool_checks import load_us_gate_tool

#: The options 2.1 · 4 removed, each with a value where it took one.
_REMOVED_OPTIONS: tuple[tuple[str, ...], ...] = (
    ("--allow-input-mass-drift",),
    ("--allow-ecps-parity-gaps",),
    ("--allow-input-coverage-gaps",),
    ("--allow-esi-premium-gaps",),
    ("--allow-qrf-tail-concentration",),
    ("--allow-reform-coverage-smoke-failures",),
    ("--skip-reform-coverage-smoke",),
    ("--skip-reform-validation",),
    ("--skip-out-of-sample-reforms",),
    ("--skip-demographics",),
    ("--allow-gate-failed-base-pool",),
    ("--qrf-tail-concentration-exclusions", "exclusions.json"),
    ("--fence-ssi-adult-bands",),
)

#: A national build's required options.
_REQUIRED_ARGV = (
    "--base-h5",
    "pool.h5",
    "--ledger-facts",
    "facts.jsonl",
    "--out",
    "release",
    "--no-staging",
)

_FEED_PIN_STAGE = "national.ledger_feed_pin"
_FEED_PIN_ENTRY = "us_national_ledger_feed_pin"
_DOLLAR_AGING_STAGE = "national.dollar_target_aging"
_DOLLAR_AGING_ENTRY = "us_national_dollar_target_aging"


@pytest.fixture
def release(monkeypatch):
    module = load_us_gate_tool(NATIONAL_PART)
    monkeypatch.setattr(module, "_ACTIVE_EMITTER", None, raising=False)
    monkeypatch.setattr(module, "_ACTIVE_PROGRESS", None, raising=False)
    monkeypatch.setattr(module, "_ACTIVE_DRY_RUN", None, raising=False)
    module._close_national_check_run()
    yield module
    module._close_national_check_run()


@pytest.mark.parametrize("option", _REMOVED_OPTIONS, ids=lambda option: option[0])
def test_removed_options_are_refused(release, option, capsys) -> None:
    # The build parses without it, so the refusal is the option's own.
    parsed = release._parse_args(list(_REQUIRED_ARGV))
    assert parsed.checks == "enforce"
    with pytest.raises(SystemExit) as refused:
        release._parse_args([*_REQUIRED_ARGV, *option])
    assert refused.value.code == 2
    assert f"unrecognized arguments: {' '.join(option)}" in capsys.readouterr().err


def test_a_dry_run_runs_with_checks_enforce_only(release, capsys) -> None:
    # The dry run records every stage without stopping already.
    dry_run = [*_REQUIRED_ARGV, "--dry-run-gates-report", "gates.json"]
    assert release._parse_args(dry_run).checks == "enforce"
    for mode in ("report", "skip"):
        with pytest.raises(SystemExit) as refused:
            release._parse_args([*dry_run, "--checks", mode])
        assert refused.value.code == 2
        assert "runs with --checks enforce only" in capsys.readouterr().err


def test_certification_refuses_a_build_that_skipped_its_checks(release) -> None:
    record = SimpleNamespace(
        build="microcosm-us-test",
        certify_args=lambda *, evidence_release: argparse.Namespace(
            checks="skip", evidence_release=evidence_release
        ),
    )
    with pytest.raises(SystemExit, match="ran with --checks skip"):
        release._certify_us_build(
            record, certification=SimpleNamespace(evidence_release=False)
        )


def _outcome(release, arguments, entry_id: str) -> tuple[dict, dict]:
    """The run's record of ``entry_id`` and the run's header, in the results
    file the run wrote, validated against the results schema."""

    document = json.loads(release._national_check_results_path(arguments).read_text())
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    (outcome,) = [
        outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
        if outcome["entry"] == entry_id
    ]
    return outcome, part["run"]


def _another_feed():
    """The committed US pin, with a facts digest no feed has."""

    return dataclasses.replace(load_us_chronicle_feed(), facts_sha256="f" * 64)


def _unaged_registry() -> TargetRegistry:
    """A registry holding one dollar target that compiled without aging."""

    spec = TargetSpec(
        name="unaged_dollar_target",
        entity="tax_unit",
        value=1_000.0,
        measure="adjusted_gross_income",
        period=2024,
        source="stand-in",
        metadata={"period_contract_waiver": "allow_unaged_dollar_targets"},
    )
    return TargetRegistry((spec,), country="us")


@pytest.mark.parametrize(
    ("option", "entry_id"),
    [
        ("--allow-unpinned-feed", _FEED_PIN_ENTRY),
        ("--allow-unaged-dollar-targets", _DOLLAR_AGING_ENTRY),
    ],
)
def test_each_kept_setting_waives_its_entry_and_keeps_the_build_result(
    release, tmp_path, option, entry_id
) -> None:
    destination = option.removeprefix("--").replace("-", "_")
    stage = _FEED_PIN_STAGE if entry_id == _FEED_PIN_ENTRY else _DOLLAR_AGING_STAGE
    pin = load_us_chronicle_feed()
    feed = _another_feed()

    def run_the_entry():
        if entry_id == _FEED_PIN_ENTRY:
            return release._check_committed_us_ledger_feed_pin(
                feed.facts_sha256, manifest_sha256=feed.manifest_sha256, pin=pin
            )
        return release._check_unaged_dollar_targets(_unaged_registry())

    # With the setting, the build goes on past the failure, as it did.
    with open_national_check_run(
        release, tmp_path / "waived", at_stage=stage, **{destination: True}
    ):
        run_the_entry()
        release._finish_national_checks()
    outcome, run = _outcome(
        release,
        SimpleNamespace(out=tmp_path / "waived", dry_run_gates_report=None),
        entry_id,
    )
    assert outcome["status"] == "failed"
    assert outcome["waived"] is True
    assert outcome["blocking"] is False
    assert run["waivers"][entry_id] == [option]

    # Without it, the entry stops the build where it runs: exit 1.
    with open_national_check_run(release, tmp_path / "enforced", at_stage=stage):
        with pytest.raises((StageBlockedError, RuntimeError)) as stopped:
            run_the_entry()
    assert entry_id in str(stopped.value)
    outcome, run = _outcome(
        release,
        SimpleNamespace(out=tmp_path / "enforced", dry_run_gates_report=None),
        entry_id,
    )
    assert outcome["status"] == "failed"
    assert outcome["blocking"] is True
    assert entry_id not in run["waivers"]


def test_a_feed_that_matches_the_pin_passes_the_entry(release, tmp_path) -> None:
    pin = load_us_chronicle_feed()
    with open_national_check_run(release, tmp_path / "out", at_stage=_FEED_PIN_STAGE):
        assert (
            release._check_committed_us_ledger_feed_pin(
                pin.facts_sha256, manifest_sha256=pin.manifest_sha256, pin=pin
            )
            == []
        )


def test_qrf_record_limit_requires_checks(release, capsys):
    argv = [*_REQUIRED_ARGV, "--enforce-qrf-record-limit"]
    assert release._parse_args(argv).enforce_qrf_record_limit
    with pytest.raises(SystemExit) as refused:
        release._parse_args([*argv, "--checks", "skip"])
    assert refused.value.code == 2
    assert (
        "--enforce-qrf-record-limit cannot run with --checks skip because "
        "the QRF record check would be skipped." in capsys.readouterr().err
    )
