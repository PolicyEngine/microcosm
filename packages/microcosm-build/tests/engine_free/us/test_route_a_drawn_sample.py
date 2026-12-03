"""Route A's sample mode on a sample another run drew, without an engine.

With ``SAMPLE_DRAWN_RECEIPT`` and ``SAMPLE_DRAWN_SHA``, ``route_a.sh --sample``
draws no sample: it checks the named receipt against its sample settings and
the sampled H5 against ``SAMPLE_DRAWN_SHA``, and builds the release on that
sample. The before-and-after comparison runs its second commit this way, on
the first commit's sample.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from test_support.microcosm_build.route_a_driver import (
    ROUTE_A_TOOLS,
    run_driver_settings,
)

BASE_SHA = "a" * 64
SAMPLE_NAME = "base_populace_us_2024_puf_support.h5"
SAMPLE_SETTINGS = {
    "SAMPLE_BASE_H5": f"/fixture/base-out/{SAMPLE_NAME}",
    "SAMPLE_BASE_SHA": BASE_SHA,
}


def _driver_source() -> str:
    return (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")


def _function(name: str) -> str:
    match = re.search(rf"(?ms)^{name}\(\)\s*\{{.*?^\}}", _driver_source())
    assert match is not None, f"driver has no {name} function"
    return match.group(0)


def _between(start: str, end: str) -> str:
    source = _driver_source()
    assert start in source and end in source, (start, end)
    return source[source.index(start) : source.index(end)]


def _shell_settings(settings: dict[str, str]) -> str:
    return "".join(f"{name}={shlex.quote(value)}\n" for name, value in settings.items())


def _run_script(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False, timeout=30
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _drawn_sample(root: Path, **receipt_changes: Any) -> tuple[Path, str]:
    """A sample another run drew: its H5 and its receipt, as
    ``tools/sample_us_base_households.py`` writes it. Returns the receipt and
    the sampled H5's sha256."""

    sample = root / "before" / "route-a" / "sample-before" / "sample"
    sample.mkdir(parents=True)
    sample_h5 = sample / SAMPLE_NAME
    sample_h5.write_bytes(b"households the before run drew")
    receipt: dict[str, Any] = {
        "kind": "us_base_source_household_sample",
        "schema_version": 1,
        "source": {"path": SAMPLE_SETTINGS["SAMPLE_BASE_H5"], "sha256": BASE_SHA},
        "design": {"fraction": 0.05, "seed": 0},
        "output": {"path": str(sample_h5), "sha256": _sha256(sample_h5)},
    }
    for name, value in receipt_changes.items():
        section, _, key = name.partition("__")
        if key:
            receipt[section][key] = value
        else:
            receipt[section] = value
    receipt_path = sample / "sample_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=1))
    return receipt_path, _sha256(sample_h5)


def _sample_stage(
    root: Path, changes: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the driver's base-or-sample section (its stage 4) and the base
    hashing after it in sample mode. A sampler stage, if one runs, writes a
    sample and its receipt and records that it ran."""

    run_root = root / "after"
    run = run_root / "sample-after"
    run.mkdir(parents=True, exist_ok=True)
    settings = {
        "MODE": "sample",
        "RUN_ROOT": str(run_root),
        "RUN": str(run),
        "LOG": str(run_root / "route_a.log"),
        "PY": sys.executable,
        "W": "/fixture/worktree",
        "BUILD_ENV": "{}",
        "HOUSEHOLD_SAMPLER": "tools/sample_us_base_households.py",
        **SAMPLE_SETTINGS,
        "SAMPLE_FRACTION": "0.05",
        "SAMPLE_SEED": "0",
        "SAMPLE_RAM_GIB": "8",
        "SAMPLE_MEMORY_LIMIT_GIB": "28",
        "SAMPLE_DRAWN_RECEIPT": "",
        "SAMPLE_DRAWN_SHA": "",
        "PRUNE_BASE_CHECKPOINTS": "0",
        "CONFIGURED": str(root / "configured.txt"),
        "RESOURCE_WAIT_HOURS": "12",
        **(changes or {}),
    }
    stubs = r"""
PROBE_LAUNCHER=(/usr/bin/env -u HF_TOKEN)
wait_prior_supervisor() { :; }
write_config() {
  printf '%s\n' "$*" >> "$CONFIGURED"
}
run_stage() {
  local dir=$RUN/$1-sup
  mkdir -p "$dir"
  "$PY" -c 'import json, sys; json.dump({"argv": sys.argv[2:]}, open(sys.argv[1], "w"))' \
    "$dir/COMMAND.json" "${SAMPLE_ARGV[@]}"
  echo "returncode=0" > "$dir/ACCEPTED"
  mkdir -p "$SAMPLE_DIR"
  printf 'households this run drew' > "$BASE_H5"
  printf '{}' > "$SAMPLE_RECEIPT"
  echo "ran $1" >> "$CONFIGURED"
}
"""
    script = "set -u\n" + _shell_settings(settings)
    script += _between("log() {", "free_bytes() {") + stubs
    for name in ("stage_done", "stage_ran", "sample_command", "result_accepted"):
        script += _function(name) + "\n"
    script += _between("BASE_CKPT=$RUN/base-checkpoints\n", "# --- 5.")
    script += (
        'printf "BASE_H5=%s\\nBASE_SHA=%s\\nSAMPLE_RECEIPT=%s\\n" '
        '"$BASE_H5" "$BASE_SHA" "$SAMPLE_RECEIPT"\n'
    )
    return _run_script(script)


def _printed(result: subprocess.CompletedProcess[str]) -> dict[str, str]:
    return dict(
        line.split("=", 1)
        for line in result.stdout.splitlines()
        if re.match(r"^(BASE_H5|BASE_SHA|SAMPLE_RECEIPT)=", line)
    )


# --- The settings -------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"SAMPLE_DRAWN_RECEIPT": "/fixture/sample_receipt.json"}, "SAMPLE_DRAWN_SHA"),
        ({"SAMPLE_DRAWN_SHA": "b" * 64}, "SAMPLE_DRAWN_RECEIPT"),
        (
            {
                "SAMPLE_DRAWN_RECEIPT": "/fixture/sample_receipt.json",
                "SAMPLE_DRAWN_SHA": "B" * 64,
            },
            "SAMPLE_DRAWN_SHA",
        ),
        (
            {
                "SAMPLE_DRAWN_RECEIPT": "/fixture/sample_receipt.json",
                "SAMPLE_DRAWN_SHA": "b" * 63,
            },
            "SAMPLE_DRAWN_SHA",
        ),
    ],
    ids=["receipt_alone", "digest_alone", "upper_case_digest", "short_digest"],
)
def test_a_drawn_sample_needs_its_receipt_and_its_digest(
    tmp_path: Path, changes: dict[str, str], message: str
) -> None:
    """The two settings come together, and the digest is a sha256 in
    lowercase hexadecimal; either refusal comes before the run root is made."""
    overrides = {**SAMPLE_SETTINGS, **changes}
    result = run_driver_settings(tmp_path, overrides, "\necho PASSED\n", ("--sample",))
    assert result.returncode == 64, result.stdout.decode() + result.stderr.decode()
    assert message in result.stderr.decode()
    assert b"PASSED" not in result.stdout
    assert not (tmp_path / "run_root").exists()


def test_the_drawn_sample_settings_pass_the_settings_check(tmp_path: Path) -> None:
    overrides = {
        **SAMPLE_SETTINGS,
        "SAMPLE_DRAWN_RECEIPT": "/fixture/sample_receipt.json",
        "SAMPLE_DRAWN_SHA": "b" * 64,
    }
    result = run_driver_settings(tmp_path, overrides, "\necho PASSED\n", ("--sample",))
    assert result.returncode == 0, result.stderr.decode()
    assert b"PASSED" in result.stdout


# --- The sample stage ---------------------------------------------------------


def test_a_run_given_a_drawn_sample_builds_on_it_without_drawing_one(
    tmp_path: Path,
) -> None:
    """No sampler stage runs and this run's own sample folder is never
    made: the release's base is the drawn H5, hashed as the base is, and
    its receipt is the drawn receipt."""
    receipt, digest = _drawn_sample(tmp_path)
    result = _sample_stage(
        tmp_path, {"SAMPLE_DRAWN_RECEIPT": str(receipt), "SAMPLE_DRAWN_SHA": digest}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "configured.txt").exists()
    assert not (tmp_path / "after" / "sample-after" / "sample").exists()
    printed = _printed(result)
    assert printed["BASE_H5"] == str(receipt.parent / SAMPLE_NAME)
    assert printed["BASE_SHA"] == digest
    assert printed["SAMPLE_RECEIPT"] == str(receipt)
    assert "drawn by another run" in (tmp_path / "after" / "route_a.log").read_text()


@pytest.mark.parametrize(
    ("receipt_changes", "settings_changes", "message"),
    [
        ({"source__sha256": "c" * 64}, {}, "SAMPLE_BASE_SHA"),
        ({"design__fraction": 0.1}, {}, "SAMPLE_FRACTION"),
        ({"design__seed": 7}, {}, "SAMPLE_SEED"),
        ({}, {"SAMPLE_FRACTION": "0.1"}, "SAMPLE_FRACTION"),
        ({"output__sha256": "d" * 64}, {}, "SAMPLE_DRAWN_SHA"),
        ({"kind": "us_export_household_sample"}, {}, "not a receipt"),
    ],
    ids=[
        "other_base",
        "other_fraction",
        "other_seed",
        "fraction_setting",
        "receipt_digest",
        "other_kind",
    ],
)
def test_a_drawn_sample_whose_receipt_does_not_match_is_refused(
    tmp_path: Path,
    receipt_changes: dict[str, Any],
    settings_changes: dict[str, str],
    message: str,
) -> None:
    receipt, digest = _drawn_sample(tmp_path, **receipt_changes)
    result = _sample_stage(
        tmp_path,
        {
            "SAMPLE_DRAWN_RECEIPT": str(receipt),
            "SAMPLE_DRAWN_SHA": digest,
            **settings_changes,
        },
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stdout
    assert "BASE_H5=" not in result.stdout
    assert not (tmp_path / "configured.txt").exists()


def test_a_drawn_sample_whose_file_changed_is_refused(tmp_path: Path) -> None:
    """The drawn H5 is hashed: a file that no longer matches the digest is
    refused, even when the receipt still names the digest."""
    receipt, digest = _drawn_sample(tmp_path)
    (receipt.parent / SAMPLE_NAME).write_bytes(b"other households")
    result = _sample_stage(
        tmp_path, {"SAMPLE_DRAWN_RECEIPT": str(receipt), "SAMPLE_DRAWN_SHA": digest}
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "SAMPLE_DRAWN_SHA" in result.stdout
    assert "BASE_SHA=" not in result.stdout


def test_a_missing_drawn_receipt_is_refused(tmp_path: Path) -> None:
    result = _sample_stage(
        tmp_path,
        {
            "SAMPLE_DRAWN_RECEIPT": str(tmp_path / "absent" / "sample_receipt.json"),
            "SAMPLE_DRAWN_SHA": "b" * 64,
        },
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "cannot read" in result.stdout
    assert not (tmp_path / "configured.txt").exists()


def test_a_run_that_drew_its_own_sample_refuses_a_drawn_one(tmp_path: Path) -> None:
    """A run folder keeps the sample it drew: building it again on another
    run's sample would mix two samples in one run, so it stops."""
    own = _sample_stage(tmp_path)
    assert own.returncode == 0, own.stdout + own.stderr
    assert (tmp_path / "configured.txt").read_text().splitlines()[-1] == "ran sample"
    receipt, digest = _drawn_sample(tmp_path)
    refused = _sample_stage(
        tmp_path, {"SAMPLE_DRAWN_RECEIPT": str(receipt), "SAMPLE_DRAWN_SHA": digest}
    )
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert "drew its own sample" in refused.stdout


# --- The hand-over ------------------------------------------------------------


def _sampled_record(tmp_path: Path, drawn_receipt: str) -> dict[str, Any]:
    """Run the driver's sample hand-over on a finished release and return
    the ROUTE_A_SAMPLED.json it writes."""

    run_root = tmp_path / "run-root"
    run = run_root / "sample-abc"
    (run / "release-sup").mkdir(parents=True)
    (run / "release-sup" / "ACCEPTED").write_text("returncode=0 2026-12-03 20:00:00\n")
    receipt = tmp_path / "sample" / "sample_receipt.json"
    receipt.parent.mkdir()
    receipt.write_text("{}")
    rel_out = run / "release-out" / "populace-us-2024-x"
    rel_out.mkdir(parents=True)
    (rel_out / "build_record.json").write_text("{}")
    settings = {
        "MODE": "sample",
        "RUN_ROOT": str(run_root),
        "RUN": str(run),
        "REL_OUT": str(rel_out),
        "RID": "populace-us-2024-x",
        "PY": sys.executable,
        "C": "c" * 40,
        "PEUS": "2.145.3",
        "BASE_H5": str(receipt.parent / "base.h5"),
        "BASE_SHA": "d" * 64,
        **SAMPLE_SETTINGS,
        "SAMPLE_FRACTION": "0.05",
        "SAMPLE_SEED": "0",
        "SAMPLE_RECEIPT": str(receipt),
        "SAMPLE_DRAWN_RECEIPT": drawn_receipt,
        "SAMPLE_RAM_GIB": "8",
        "SAMPLE_MEMORY_LIMIT_GIB": "28",
        "PF_BLOCKED": "0",
        "BUILT_FAILED_GATES_RC": "3",
        "ROUTE_A_CERTIFY": "0",
        "ROUTE_A_DRY_RUN": "1",
        "ROUTE_A_CERTIFY_TIER": "certified",
        "ROUTE_A_EVIDENCE_FAILURE_OWNERS": "",
        "LOG": str(run_root / "route_a.log"),
    }
    script = "set -u\n" + _shell_settings(settings)
    script += _between("log() {", "free_bytes() {")
    script += _between(
        '[ -f "$REL_OUT/build_record.json" ] || fail', "wait_prior_supervisor certify\n"
    )
    result = _run_script(script)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads((run_root / "ROUTE_A_SAMPLED.json").read_text())


@pytest.mark.parametrize(
    ("drawn_receipt", "drawn_by_this_run"),
    [("", True), ("/fixture/before/sample/sample_receipt.json", False)],
    ids=["own_sample", "drawn_sample"],
)
def test_the_hand_over_says_whether_this_run_drew_its_sample(
    tmp_path: Path, drawn_receipt: str, drawn_by_this_run: bool
) -> None:
    record = _sampled_record(tmp_path, drawn_receipt)
    assert record.get("sample_drawn_by_this_run") is drawn_by_this_run
