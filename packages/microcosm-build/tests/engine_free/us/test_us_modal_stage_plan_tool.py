"""Unit tests for the US Modal stage runner.

``tools/modal_us_stage_plan.py`` builds the plan, argv and sha256 receipts
that ``tools/modal_us_stage.py`` executes on Modal. The app's helpers are
imported against a stub ``modal`` module, so nothing here needs the Modal
client, a Modal connection or the network (git runs against a local repo).
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import functools
import hashlib
import importlib.util
import inspect
import json
import math
import operator
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from test_support.git_isolation import GIT_CONFIG_CARRIERS, GIT_QUARANTINE_ENV
from test_support.git_repositories import (
    NO_BACKGROUND_MAINTENANCE,
    NO_BACKGROUND_MAINTENANCE_ENV,
)
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    COMMIT,
    DUMMY_COLLECTOR_TOKEN,
    FEED_SHA,
    LADDER_SHA,
    RECORDED_EMITTER_STATUS,
    RECORDED_EMITTER_VERSION,
    ROOT,
    RUNNER_TOKEN_SECRET,
    STAGING_SHA,
    TEST_COLLECTOR_ORIGIN,
    TEST_TOKEN_EXPIRES_AT,
    install_fake_runner,
    load_app,
    plan_lib,
    registered_plan_data,
)
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    FAKE_PAYLOAD as _FAKE_PAYLOAD,
)
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    fake_plan as _fake_plan,
)
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    fake_tool as _fake_tool,
)
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    plan_data as _plan_data,
)
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    smoke_plan_data as _smoke_plan_data,
)


@pytest.fixture
def app(monkeypatch):
    """``tools/modal_us_stage.py`` imported against a stub ``modal`` module."""

    return load_app(monkeypatch)


def test_a_release_plan_passes_the_donor_files(app, monkeypatch) -> None:
    """Materialize measures the donor's limitations from its files (tracker
    task 3.1 · 8), which a Modal run has only as inputs: staging recorded its
    own container's paths. Each of the four donor inputs reaches the program
    as its flag, which the program's parser accepts (review round 3)."""

    tool = plan_lib.US_ACS_LOCAL_RELEASE
    flags = {
        "donor_h5": "--donor-h5",
        "donor_release_manifest": "--donor-release-manifest",
        "donor_build_manifest": "--donor-build-manifest",
        "donor_calibration_diagnostics": "--donor-calibration-diagnostics",
    }
    assert set(flags) <= set(tool.inputs)
    # Only the inputs name the files: an option could name others.
    assert set(flags.values()) <= tool.owned_flags

    plan = plan_lib.parse_plan(
        registered_plan_data(
            tool.name,
            "materialize",
            optional_inputs=("county_facts", *flags),
            digests=_facts_pins(),
            options=_COUNTY_OPTIONS,
        )
    )
    argv = plan_lib.planned_argv(plan)
    for input_name, flag in flags.items():
        given = argv.index(flag)
        assert argv[given + 1] == f"/work/inputs/{input_name}/{input_name}"

    monkeypatch.setattr(app.plan_lib, "IMAGE_REPO_ROOT", str(ROOT))
    result = app._parse_check(
        plan,
        [sys.executable, *argv[1:]],
        dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )
    assert result["returncode"] == 0, result

    without = plan_lib.planned_argv(
        plan_lib.parse_plan(
            registered_plan_data(
                tool.name,
                "materialize",
                optional_inputs=("county_facts",),
                digests=_facts_pins(),
                options=_COUNTY_OPTIONS,
            )
        )
    )
    assert not set(flags.values()) & set(without)


# --------------------------------------------------------------------------- #
# Plan validation                                                              #
# --------------------------------------------------------------------------- #


def test_valid_plan_parses_with_stage_resources() -> None:
    plan = plan_lib.parse_plan(_plan_data())
    assert plan.stage == "materialize"
    assert plan.resources.name == "long"
    assert plan.repo_url == plan_lib.DEFAULT_REPO_URL
    assert set(plan.inputs) == {
        "staging_h5",
        "staging_summary",
        "feed",
        "ladder",
        "donor_snap_take_up",
    }
    ladder = plan.inputs["ladder"]
    assert (ladder.kind, ladder.repo_type, ladder.repo_id) == (
        "hf",
        "dataset",
        "policyengine/populace-us",
    )
    assert ladder.revision == "populace-us-2024-spm-receipts-20260923"
    assert ladder.path_in_repo == "inputs/us_puma_ladder_2020.npz"
    assert plan.inputs["feed"].volume_path.endswith("/consumer_facts.jsonl")


@pytest.mark.parametrize(
    ("stage", "resources"),
    [
        ("materialize", "long"),
        ("calibrate", "heavy"),
        ("all", "long"),
        ("qa", "light"),
        ("finalize", "light"),
        ("package", "light"),
    ],
)
def test_every_stage_maps_to_a_sized_class(stage: str, resources: str) -> None:
    assert plan_lib.parse_plan(_plan_data(stage)).resources.name == resources


def test_the_container_sizes() -> None:
    sizes = {
        name: (item.cpu, item.cpu_limit, item.memory_gib, item.timeout_s / 3600)
        for name, item in plan_lib.RESOURCE_CLASSES.items()
    }
    # 23 hours is the longest a size can have: a launch asks for a collector
    # token for the size's time plus an hour, and the collector grants 24.
    assert sizes == {
        "check": (2.0, None, 8.0, 0.5),
        "light": (2.0, None, 48.0, 12.0),
        "heavy": (4.0, None, 128.0, 23.0),
        "long": (16.0, 16.0, 128.0, 23.0),
        "base": (4.0, 4.0, 112.0, 16_500 / 3600),
        "acs-staging": (16.0, 16.0, 80.0, 17.0),
    }


#: Whether each registered stage's program starts worker processes. A new
#: stage has to be added here, so its container is checked for them.
_STARTS_WORKER_PROCESSES = {
    # The planner's pools for household chunks and take-up runs.
    ("us-acs-local-release", "materialize"): True,
    ("us-acs-local-release", "all"): True,
    ("us-acs-local-release", "calibrate"): False,
    ("us-acs-local-release", "qa"): False,
    ("us-acs-local-release", "finalize"): False,
    ("us-acs-local-release", "package"): False,
    # One engine batch at a time.
    ("us-acs-county-agi-check", "check-county-agi"): False,
    # Forest fits and predictions, spread over the cores.
    ("us-acs-multispine-staging", "all"): True,
    ("us-puf-support-base", "all"): True,
    ("us-puf-support-base-rerun", "all"): True,
    ("us-puf-support-base-income-2023-2025", "all"): True,
    ("us-puf-support-base-block-v1", "all"): True,
    # One process each: they read frames and count or compare.
    ("us-national-reference", "reference"): False,
    ("us-national-preflight", "preflight-base"): False,
    # The build's pools for its input runs, which the dry run also does, and
    # for compiling its targets.
    ("us-national-dry-run", "release-dry-run"): True,
    ("us-national-release", "release"): True,
    # The comparison with the published build.
    ("us-national-certification", "certify"): True,
    ("us-national-preflight", "preflight-release"): False,
    ("us-national-preflight", "preflight-evidence-release"): False,
    ("runner-smoke", "smoke"): False,
}


def test_every_stage_that_starts_workers_has_at_least_64_gib() -> None:
    registered = {
        (tool.name, stage.name): stage.resources.memory_gib
        for tool in plan_lib.TOOLS.values()
        for stage in tool.stages.values()
    }
    assert set(registered) == set(_STARTS_WORKER_PROCESSES)
    too_small = {
        name: memory_gib
        for name, memory_gib in registered.items()
        if _STARTS_WORKER_PROCESSES[name] and memory_gib < 64
    }
    assert too_small == {}


@pytest.mark.parametrize("stage", ["materialize", "all"])
@pytest.mark.parametrize("placement", [{}, {"nonpreemptible": False}])
def test_a_long_stage_refuses_a_container_modal_may_interrupt(
    stage: str, placement: dict
) -> None:
    # Modal stops an ordinary container about 0.67 times an hour (runbook), so
    # a step of 10 hours or more would almost never finish in one.
    data = _plan_data(stage)
    del data["nonpreemptible"]
    data.update(placement)
    with pytest.raises(plan_lib.PlanError, match='"nonpreemptible": true'):
        plan_lib.parse_plan(data)
    data["nonpreemptible"] = True
    assert plan_lib.parse_plan(data).resources.name == "long"


def test_every_size_covers_measured_peaks_with_headroom() -> None:
    for (tool, stage), measured in plan_lib.MEASURED.items():
        spec = plan_lib.TOOLS[tool].stages[stage]
        request_bytes = spec.resources.memory_mib * 1024 * 1024
        assert request_bytes >= 1.5 * measured.peak_rss_bytes, (stage, measured)
    # The state SOI surface reported ~94 GB for materialize (2026-09-22).
    materialize = plan_lib.US_ACS_LOCAL_RELEASE.stages["materialize"]
    assert materialize.resources.memory_mib * 1024 * 1024 > 94e9 * 1.3


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(schema="other/1"), "schema"),
        (lambda d: d.update(tool="us-nope"), "unknown tool"),
        (lambda d: d.update(stage="publish"), "no stage"),
        (lambda d: d.update(run_id="Bad Run"), "run_id"),
        (lambda d: d["source"].update(commit="4d773a4"), "40-hex"),
        (lambda d: d["source"].pop("branch"), "branch"),
        (lambda d: d["source"].update(branch="../x"), "branch"),
        (
            lambda d: d["source"].update(repo_url="https://evil.example/x.git"),
            "repo_url",
        ),
        (lambda d: d.update(extra=1), "unknown plan keys"),
        (lambda d: d["inputs"].pop("feed"), "requires inputs"),
        (
            lambda d: d["inputs"].update(puf={"uri": "volume://x", "sha256": "d" * 64}),
            "takes no inputs",
        ),
        (lambda d: d["inputs"]["feed"].update(sha256="ABC"), "64 lowercase hex"),
        (lambda d: d["inputs"]["feed"].pop("sha256"), "exactly"),
        (
            lambda d: d["inputs"]["feed"].update(uri="s3://bucket/feed.jsonl"),
            "unsupported uri",
        ),
        (
            lambda d: d["inputs"]["feed"].update(uri="volume://../etc/passwd"),
            "clean relative",
        ),
        (
            lambda d: d["inputs"]["feed"].update(uri="volume:///abs/feed.jsonl"),
            "clean relative",
        ),
        (
            lambda d: d["inputs"]["feed"].update(
                uri=f"volume://cas/sha256/{'e' * 64}/consumer_facts.jsonl"
            ),
            "own digest",
        ),
        (
            lambda d: d["inputs"]["ladder"].update(
                uri="hf://datasets/policyengine/populace-us/inputs/x.npz"
            ),
            "@revision",
        ),
        (
            lambda d: d["inputs"]["ladder"].update(
                uri="hf://spaces/policyengine/populace-us@main/x.npz"
            ),
            "hf://datasets/",
        ),
        (lambda d: d["options"].update(allow_dirty=True), "not allowlisted"),
        (lambda d: d["options"].update(checkpoint_dir="/tmp"), "not allowlisted"),
        (lambda d: d["options"].update(hh_chunk="20000"), "must be int"),
        (lambda d: d["options"].update(hh_chunk=True), "must be int"),
        (lambda d: d["options"].update(resume="yes"), "must be bool"),
        (lambda d: d["options"].update(soi_mode="--out=/x"), "must be str"),
        (lambda d: d.update(env={"HF_TOKEN": "x"}), "not allowlisted"),
        (lambda d: d.update(env={"MICROCOSM_X": 1}), "must be a string"),
    ],
)
def test_loose_or_unsafe_plans_are_refused(mutate, message: str) -> None:
    data = copy.deepcopy(_plan_data())
    mutate(data)
    with pytest.raises(plan_lib.PlanError, match=message):
        plan_lib.parse_plan(data)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["source"].update(commit=COMMIT + "\n"), "40-hex"),
        (lambda d: d.update(run_id="acs-local-20260923\n"), "run_id"),
        (lambda d: d["source"].update(branch="us-modal-stage-runner\n"), "branch"),
        (
            lambda d: d["source"].update(repo_url=plan_lib.DEFAULT_REPO_URL + "\n"),
            "repo_url",
        ),
        (lambda d: d.update(env={"MICROCOSM_X\n": "1"}), "not allowlisted"),
        (lambda d: d["inputs"]["feed"].update(sha256=FEED_SHA + "\n"), "64 lowercase"),
        (
            lambda d: d["inputs"]["feed"].update(
                uri=f"volume://cas/sha256/{FEED_SHA}/consumer_facts.jsonl\n"
            ),
            "unsafe file name",
        ),
        (
            lambda d: d["inputs"]["ladder"].update(
                uri="hf://datasets/policyengine/populace-us@main\n/x.npz"
            ),
            "@revision",
        ),
    ],
)
def test_a_trailing_newline_never_matches(mutate, message: str) -> None:
    # re.match with a "$" anchor accepts "value\n"; every field uses fullmatch.
    data = copy.deepcopy(_plan_data())
    mutate(data)
    with pytest.raises(plan_lib.PlanError, match=message):
        plan_lib.parse_plan(data)


@pytest.mark.parametrize("field", ["tool", "stage"])
@pytest.mark.parametrize("value", [["materialize"], {"a": 1}, 3, None])
def test_non_string_tool_or_stage_is_a_plan_error(field: str, value) -> None:
    data = _plan_data()
    data[field] = value
    with pytest.raises(plan_lib.PlanError):
        plan_lib.parse_plan(data)


def test_validate_cli_refuses_a_non_string_stage(tmp_path: Path, capsys) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_plan_data(stage=["materialize"])))
    assert plan_lib.main(["validate", str(plan_path)]) == 2
    assert "REFUSED" in capsys.readouterr().err


@pytest.mark.parametrize(
    "key",
    [
        "POPULACE_LEDGER_API_KEY",
        "POPULACE_LEDGER_KEY",
        "POPULACE_LEDGER_EXPORT_KEY",
        "MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY",
        "MICROCOSM_HF_TOKEN",
        "POPULACE_DB_PASSWORD",
        "MICROCOSM_CLIENT_SECRET",
        "POPULACE_SERVICE_CREDENTIALS",
    ],
)
def test_credential_env_keys_are_refused_under_allowlisted_prefixes(key: str) -> None:
    with pytest.raises(plan_lib.PlanError, match="names a credential"):
        plan_lib.parse_plan(_plan_data(env={key: "x"}))


def test_non_credential_env_keys_still_pass() -> None:
    env = {
        "MICROCOSM_ACS_POOL_PEAK_LIMIT_BYTES": "100000000000",
        "POPULACE_FIT_N_JOBS": "1",
        "OMP_NUM_THREADS": "4",
    }
    assert dict(plan_lib.parse_plan(_plan_data(env=env)).env) == env


def test_the_committed_plans_parse() -> None:
    for name in (
        # The acceptance plan of 23 September 2026 is not here: it records a
        # run from before materialize needed the donor's SNAP take-up file.
        "us-modal-stage-example-plan.json",
        "us-modal-stage-smoke-plan.json",
        "us-modal-stage-route-a-base-plan.json",
        "us-modal-stage-acs-multispine-staging-plan.json",
        "us-modal-stage-county-release-plan.json",
    ):
        plan_lib.parse_plan(json.loads((ROOT / "docs" / name).read_text()))


def test_later_stages_need_neither_the_feed_nor_the_donor_s_take_up() -> None:
    data = _plan_data("calibrate")
    data["inputs"].pop("feed")
    data["inputs"].pop("donor_snap_take_up")
    argv = plan_lib.planned_argv(plan_lib.parse_plan(data))
    assert "--feed" not in argv
    assert "--donor-snap-take-up" not in argv


@pytest.mark.parametrize("stage", ["materialize", "all"])
def test_materialize_needs_the_donor_s_take_up_file(stage: str) -> None:
    # The build refuses a materialize without it in its first minutes
    # (microcosm#1712); the plan refuses it before a container starts.
    data = _plan_data(stage)
    del data["inputs"]["donor_snap_take_up"]
    with pytest.raises(plan_lib.PlanError, match="requires inputs.*donor_snap_take_up"):
        plan_lib.parse_plan(data)


def test_plan_digest_is_key_order_independent() -> None:
    data = _plan_data()
    reordered = json.loads(json.dumps(data, sort_keys=True))
    assert plan_lib.plan_digest(data) == plan_lib.plan_digest(reordered)
    changed = _plan_data(run_id="acs-local-20260924")
    assert plan_lib.plan_digest(data) != plan_lib.plan_digest(changed)


# --------------------------------------------------------------------------- #
# Argv                                                                         #
# --------------------------------------------------------------------------- #


def test_materialize_argv_is_exact() -> None:
    plan = plan_lib.parse_plan(_plan_data())
    assert plan_lib.planned_argv(plan) == [
        "/opt/venv/bin/python",
        "-B",
        "tools/build_us_acs_local_release.py",
        "--stage",
        "materialize",
        "--staging-h5",
        "/work/inputs/staging_h5/acs_multispine_staging.h5",
        "--staging-summary",
        "/work/inputs/staging_summary/acs_multispine_staging.summary.json",
        "--ladder",
        "/work/inputs/ladder/us_puma_ladder_2020.npz",
        "--feed",
        "/work/inputs/feed/consumer_facts.jsonl",
        "--feed-sha256",
        FEED_SHA,
        "--donor-snap-take-up",
        "/work/inputs/donor_snap_take_up/us_snap_state_take_up.json",
        "--checkpoint-dir",
        "/work/state/checkpoints",
        "--out-h5",
        "/work/state/populace_us_2024_acs_local.h5",
        "--hh-chunk",
        "20000",
        "--soi-mode",
        "totals",
    ]


def test_package_argv_adds_release_root_and_bool_flags() -> None:
    data = _plan_data("package")
    data["options"] = {"resume": False, "allow_partial_geography": True}
    argv = plan_lib.planned_argv(plan_lib.parse_plan(data))
    assert argv[argv.index("--out") + 1] == "/work/state/out"
    assert "--allow-partial-geography" in argv
    assert "--resume" not in argv
    assert "--allow-dirty" not in argv
    # The container has no Hugging Face credential, so the package step
    # stages nothing on Modal (tracker task 3.1 · 9).
    assert "--no-staging" in argv


def test_all_argv_does_not_stage() -> None:
    """``all`` ends in the package step, which stages its run's files unless
    told not to; a Modal container has no Hugging Face credential, so the
    runner passes ``--no-staging``, and no plan may name it. The stages
    before package stage nothing and get no such flag (tracker task 3.1 · 9)."""
    argv = plan_lib.planned_argv(plan_lib.parse_plan(_plan_data("all")))
    assert "--no-staging" in argv
    assert "--no-staging" in plan_lib.US_ACS_LOCAL_RELEASE.owned_flags
    for stage in ("materialize", "calibrate", "qa", "finalize"):
        assert "--no-staging" not in plan_lib.planned_argv(
            plan_lib.parse_plan(_plan_data(stage))
        )


@pytest.mark.parametrize("stage", ["finalize", "package"])
@pytest.mark.parametrize(
    ("key", "value"), [("allow_esi_premium_gaps", True), ("checks", "report")]
)
def test_no_local_area_plan_relaxes_the_checks(stage, key, value) -> None:
    # The release tool's --allow-esi-premium-gaps is gone, and its --checks
    # is the runner's: no plan can name either, so every step of a Modal run
    # stops where its checks block.
    data = _plan_data(stage)
    data["options"] = {key: value}
    with pytest.raises(plan_lib.PlanError, match="is not allowlisted"):
        plan_lib.parse_plan(data)
    argv = plan_lib.planned_argv(plan_lib.parse_plan(_plan_data(stage)))
    assert not [
        argument
        for argument in argv
        if argument.split("=")[0] in ("--checks", "--allow-esi-premium-gaps")
    ]


def test_no_modal_run_forwards_the_esi_premium_waiver_or_a_checks_mode() -> None:
    # microcosm#454: the staging waiver is the builder's own diagnostic flag.
    # A staging plan cannot name it, and the runner owns it so that no
    # option can reach it, so every Modal staging run qualifies the donor
    # and enforces both ESI gates.
    staging = plan_lib.US_ACS_MULTISPINE_STAGING
    assert "allow_esi_premium_gaps" not in staging.options
    assert "--allow-esi-premium-gaps" in staging.owned_flags
    # No tool takes the waiver as an option now.
    assert not [
        tool.name
        for tool in plan_lib.TOOLS.values()
        for option in tool.options.values()
        if option.flag == "--allow-esi-premium-gaps"
    ]
    # The base and the local-area release tools take --checks; the runner
    # owns it on both, so no option can reach it and it is never passed.
    for tool in (plan_lib.US_PUF_SUPPORT_BASE, plan_lib.US_ACS_LOCAL_RELEASE):
        assert "--checks" in tool.owned_flags, tool.name
        assert "checks" not in tool.options, tool.name
    assert "--checks" in plan_lib.PUF_SUPPORT_BASE_WITHHELD_FLAGS


def test_argv_paths_are_stable_across_stages() -> None:
    # run_identity.json records the staging path and every later stage
    # re-verifies the staging digest, so staged paths must not move.
    argvs = [
        plan_lib.planned_argv(plan_lib.parse_plan(_plan_data(stage)))
        for stage in ("materialize", "calibrate", "qa", "finalize", "package")
    ]
    for argv in argvs:
        for flag in ("--staging-h5", "--checkpoint-dir", "--out-h5", "--ladder"):
            assert argv[argv.index(flag) + 1] == argvs[0][argvs[0].index(flag) + 1]


def test_no_option_maps_to_a_runner_owned_flag() -> None:
    # Not by name, by an abbreviation argparse would expand, or with '='.
    for tool in plan_lib.TOOLS.values():
        flags = {option.flag for option in tool.options.values()}
        assert not flags & tool.owned_flags
        for key, option in tool.options.items():
            assert (
                plan_lib.option_flag_problem(key, option.flag, tool.owned_flags) is None
            ), (tool.name, key)


# --------------------------------------------------------------------------- #
# Today's county and district builds                                           #
# --------------------------------------------------------------------------- #


def _facts_pin(file_name: str) -> str:
    """The digest of the facts file that this checkout pins in ``file_name``."""

    pins = ROOT / "packages/microcosm-build/src/microcosm/build/us"
    return json.loads((pins / file_name).read_text())["facts_sha256"]


def _facts_pins() -> dict[str, str]:
    return {
        "feed": _facts_pin("chronicle_feed.json"),
        "county_facts": _facts_pin("chronicle_county_facts.json"),
    }


#: The settings that docs/us-county-files-final-build.md passes to every stage
#: of a county release (its step 3).
_COUNTY_RUNBOOK_OPTIONS = {
    "families": "snap,medicaid,soi,age,aca,ssa",
    "geographies": "state,cd,county",
    "soi_mode": "state_county",
    "county_column": "county_fips_2023",
    "county_holdout_fraction": 0.1,
    "county_holdout_salt": "acs-local-county-v1",
    "county_min_support": 3,
    "county_target_loss_cap": 10,
    "county_max_weight_ratio": 5,
    "hh_chunk": 20_000,
    "seed": 0,
}
_COUNTY_OPTIONS = {
    **_COUNTY_RUNBOOK_OPTIONS,
    # The runbook's later calibration on the same materialize, and the choice
    # that docs/calibration-local-area-machinery.md describes.
    "target_family_loss_multiplier": ["ssa=4"],
    "county_target_loss_cap_scope": "county_rows",
}
#: The settings a district release may take, as its runbook lists them
#: (microcosm#2164): each option at a value other than the build's default.
#: Its choice of a blocking district ESS check is left out: 2.1 · 5 removed
#: ``--district-ess-gate-blocking``.
_DISTRICT_OPTIONS = {
    "families": "snap,medicaid,soi,age,aca,ssa",
    "geographies": "state,cd",
    "soi_mode": "state_cd",
    "target_family_loss_multiplier": ["ssa=4", "census_population=4"],
    "weight_bound_reference": "district_mean",
    "max_weight_ratio": 40,
    "target_loss_cap": 10,
    "epochs": 1500,
    "cd_holdout_fraction": 0.05,
    "district_ess_floor": 20,
    "district_ess_relative_floor": 0.2,
    "hh_chunk": 20_000,
    "seed": 0,
}
_STAGING_OPTIONS = {
    "period": 2024,
    "seed": 0,
    "geography_seed": 0,
    "n_estimators": 32,
    "max_targets_per_fit": 8,
    "chunksize": 100_000,
    "donor_channel": "auto",
    "hours_under15_policy": "us_hours_under15_zero_completion_v1",
}
#: The public files that staging would otherwise download into its home cache.
_STAGING_DONOR_FILES = {
    "sipp_2023_csv",
    "sipp_2023_tips_csv",
    "scf_2022_summary_dta",
    "scf_2022_full_dta",
    "org_2024_wages_gz",
}
#: The settings without which a plan for the national build, or its dry run, is
#: refused.
_NATIONAL_BUILD_OPTIONS = {
    "release_id": "populace-us-2024-national-test",
    "target_surface": "national_state",
    "maximum_microsim_batch_size": 2000,
    "dense_default_dataset": True,
}
_NEEDED_OPTIONS = {
    "us-national-dry-run": _NATIONAL_BUILD_OPTIONS,
    "us-national-release": _NATIONAL_BUILD_OPTIONS,
}
_RELEASE_STAGES = ("materialize", "calibrate", "qa", "finalize", "package")


def _planned_step(name, tool_name, stage, options, optional_inputs=()):
    return pytest.param(tool_name, stage, options, optional_inputs, id=name)


_TODAYS_STEPS = [
    # Both builds take the national build as their donor, and its base draws
    # each household's block.
    _planned_step("base", "us-puf-support-base-block-v1", "all", {}),
    *(
        _planned_step(
            f"{build}-staging",
            "us-acs-multispine-staging",
            "all",
            {**_STAGING_OPTIONS, "acs_share": acs_share},
        )
        for build, acs_share in (("county", 0.5), ("district", 0.8))
    ),
    _planned_step(
        "county-check",
        "us-acs-county-agi-check",
        "check-county-agi",
        {
            "county_column": "county_fips_2023",
            "county_min_support": 3,
            "seed": 0,
            "hh_chunk": 20_000,
            "batch": 2_000,
        },
    ),
    # One plan serves every stage of a release: only its stage changes.
    *(
        _planned_step(
            f"{build}-{stage}", "us-acs-local-release", stage, options, inputs
        )
        for build, options, inputs in (
            (
                "county",
                _COUNTY_OPTIONS,
                ("feed", "donor_snap_take_up", "county_facts"),
            ),
            ("district", _DISTRICT_OPTIONS, ("feed", "donor_snap_take_up")),
        )
        for stage in _RELEASE_STAGES
    ),
    # The national build's steps after its base. The base check and the dry run
    # have no parser function to call here: test_us_modal_stage_national.py
    # parses the planned command of all four.
    _planned_step("national-reference", "us-national-reference", "reference", {}),
    _planned_step(
        "national-release",
        "us-national-release",
        "release",
        _NATIONAL_BUILD_OPTIONS,
    ),
]


@functools.cache
def _build_program(script: str):
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _program_parser(tool: plan_lib.ToolSpec) -> Callable[[list[str]], object]:
    """The parser that the check calls in the pinned tree, from this checkout."""

    assert tool.script is not None and tool.parse_function is not None
    return operator.attrgetter(tool.parse_function)(_build_program(tool.script))


@pytest.mark.parametrize(
    ("tool_name", "stage", "options", "optional_inputs"), _TODAYS_STEPS
)
def test_todays_settings_pass_each_tools_own_parser(
    tool_name: str, stage: str, options: dict, optional_inputs: tuple[str, ...]
) -> None:
    assert tool_name in plan_lib.TOOLS
    data = registered_plan_data(
        tool_name,
        stage,
        optional_inputs=optional_inputs,
        digests=_facts_pins(),
        options=options,
    )
    plan = plan_lib.parse_plan(data)
    argv = plan_lib.planned_argv(plan)
    assert argv[1:3] == ["-B", plan.tool.script]
    parsed = _program_parser(plan.tool)(argv[3:])
    assert {key: getattr(parsed, key) for key in options} == options
    if tool_name == "us-acs-multispine-staging":
        assert _STAGING_DONOR_FILES <= set(plan.stage_spec.required_inputs)


@pytest.mark.parametrize(
    "tool", [plan_lib.US_ACS_LOCAL_RELEASE, plan_lib.US_ACS_COUNTY_AGI_CHECK]
)
def test_the_program_still_has_every_flag_its_plans_offer_or_withhold(
    tool: plan_lib.ToolSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A flag that a program drops leaves an option that ends the paid run at
    # its first step (microcosm#2293 dropped --allow-esi-premium-gaps).
    parsers: list[argparse.ArgumentParser] = []

    def stop_at_the_parser(parser, *_args, **_kwargs):
        parsers.append(parser)
        raise SystemExit

    parse = _program_parser(tool)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_at_the_parser)
    with pytest.raises(SystemExit):
        parse([])
    (parser,) = parsers
    accepted = set(parser._option_string_actions)
    offered = {option.flag for option in tool.options.values()}
    assert sorted(offered - accepted) == []
    assert sorted(tool.owned_flags - accepted) == []


def _county_runbook_command(
    start: str, end: str, tool: plan_lib.ToolSpec
) -> tuple[dict[str, str], dict[str, str]]:
    """The variables and flags of one command in the county runbook.

    The command runs from ``start`` to ``end``. The flags the runner writes
    itself are left out.
    """

    runbook = (ROOT / "docs" / "us-county-files-final-build.md").read_text()
    command = start + runbook.split(start, 1)[1].split(end, 1)[0]
    words = shlex.split(command.replace("\\\n", " "))
    variables = dict(
        word.split("=", 1) for word in words if re.match(r"[A-Z_]+=", word)
    )
    flags = {
        word: words[index + 1]
        for index, word in enumerate(words)
        if word.startswith("--")
        and word != "--no-sync"
        and word not in tool.owned_flags
    }
    return variables, flags


def _flag_values(tool: plan_lib.ToolSpec, options: dict) -> dict[str, str]:
    return {tool.options[key].flag: str(value) for key, value in options.items()}


def test_the_county_settings_are_the_county_runbook_s() -> None:
    # A setting added to the runbook's command, or changed there, has to reach
    # the plan's options too.
    tool = plan_lib.US_ACS_LOCAL_RELEASE
    assert set(_COUNTY_RUNBOOK_OPTIONS) <= set(tool.options)
    _, given = _county_runbook_command("\nr2() {\n", "\n}\n", tool)
    assert given == _flag_values(tool, _COUNTY_RUNBOOK_OPTIONS)
    example = ROOT / "docs" / "us-modal-stage-county-release-plan.json"
    plan = plan_lib.parse_plan(json.loads(example.read_text()))
    assert dict(plan.options) == _COUNTY_RUNBOOK_OPTIONS
    # The build program refuses these settings without the county facts.
    assert "county_facts" in plan.inputs


def test_the_staging_example_plan_is_the_county_runbook_s_staging() -> None:
    # The two limits matter: the export's default is below staging's peak, so
    # without them a paid run stops when it writes its output.
    tool = plan_lib.US_ACS_MULTISPINE_STAGING
    limits, given = _county_runbook_command(
        "\nPOPULACE_ACS_POOL_PEAK_LIMIT_BYTES=", "\n```\n", tool
    )
    example = ROOT / "docs" / "us-modal-stage-acs-multispine-staging-plan.json"
    plan = plan_lib.parse_plan(json.loads(example.read_text()))
    assert given == _flag_values(tool, plan.options)
    assert len(limits) == 2
    assert dict(plan.env) == {"PYTHONUNBUFFERED": "1", **limits}


def test_a_release_plan_passes_the_county_facts(app, monkeypatch) -> None:
    """A county materialize runs on Modal (microcosm#922).

    The plan's ``county_facts`` input reaches the program as
    ``--county-facts`` and ``--county-facts-sha256``. The check stage hands
    the command to the program's own parser, which accepts it, and refuses a
    ``state_county`` materialize whose plan leaves the file out.
    """

    tool = plan_lib.US_ACS_LOCAL_RELEASE
    assert "county_facts" in tool.inputs
    # Only the input names the file: an option could name another one.
    assert {"--county-facts", "--county-facts-sha256"} <= tool.owned_flags

    def parse(optional_inputs: tuple[str, ...]) -> tuple[list[str], dict]:
        plan = plan_lib.parse_plan(
            registered_plan_data(
                tool.name,
                "materialize",
                optional_inputs=optional_inputs,
                digests=_facts_pins(),
                options=_COUNTY_OPTIONS,
            )
        )
        argv = plan_lib.planned_argv(plan)
        # The check's own parse, in this checkout instead of the image.
        result = app._parse_check(
            plan,
            [sys.executable, *argv[1:]],
            dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        return argv, result

    monkeypatch.setattr(app.plan_lib, "IMAGE_REPO_ROOT", str(ROOT))
    argv, accepted = parse(("county_facts",))
    facts = argv.index("--county-facts")
    assert argv[facts : facts + 4] == [
        "--county-facts",
        "/work/inputs/county_facts/county_facts",
        "--county-facts-sha256",
        _facts_pin("chronicle_county_facts.json"),
    ]
    assert accepted["returncode"] == 0, accepted

    argv, refused = parse(())
    assert not [item for item in argv if item.startswith("--county-facts")]
    assert refused["returncode"] == 2, refused
    assert (
        "--soi-mode state_county needs --county-facts and --county-facts-sha256"
        in refused["stderr_tail"]
    ), refused


def test_the_county_check_reads_the_staging_and_writes_its_report_to_the_state(
    tmp_path: Path,
) -> None:
    assert "us-acs-county-agi-check" in plan_lib.TOOLS
    tool = plan_lib.TOOLS["us-acs-county-agi-check"]
    assert tool.script == "tools/check_us_acs_county_agi_support.py"
    assert set(tool.stages) == {"check-county-agi"}
    assert tool.stages["check-county-agi"].resources is plan_lib.HEAVY
    assert set(tool.options) == {
        "county_column",
        "county_min_support",
        "seed",
        "hh_chunk",
        "batch",
    }
    data = registered_plan_data(
        tool.name,
        "check-county-agi",
        digests=_facts_pins(),
        options={"county_min_support": 3},
    )
    assert set(data["inputs"]) == {"staging_h5", "staging_summary", "ladder", "feed"}
    plan = plan_lib.parse_plan(data)
    assert plan_lib.planned_argv(plan) == [
        "/opt/venv/bin/python",
        "-B",
        "tools/check_us_acs_county_agi_support.py",
        "--h5",
        "/work/inputs/staging_h5/staging_h5",
        "--staging-summary",
        "/work/inputs/staging_summary/staging_summary",
        "--puma-ladder",
        "/work/inputs/ladder/ladder",
        "--feed",
        "/work/inputs/feed/feed",
        "--expect-feed-sha256",
        _facts_pin("chronicle_feed.json"),
        "--out",
        "/work/state/county_agi_support.json",
        "--county-min-support",
        "3",
    ]
    # Every flag of the program is either an option or set by the runner.
    source = (ROOT / tool.script).read_text()
    flags = set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', source))
    assert flags == tool.owned_flags | {item.flag for item in tool.options.values()}
    # It runs before materialize, on a run with no state yet.
    assert plan_lib.prior_state_problems(plan, tmp_path, None) == []


# A repeatable option --------------------------------------------------------- #


def test_a_repeatable_option_passes_its_flag_once_for_each_item() -> None:
    multipliers = ["ssa=4", "census_population=2", "usda_snap=0.5"]
    data = _plan_data()
    data["options"] = {"target_family_loss_multiplier": multipliers, "seed": 0}
    argv = plan_lib.planned_argv(plan_lib.parse_plan(data))
    flag = "--target-family-loss-multiplier"
    assert [
        argv[index + 1] for index, item in enumerate(argv) if item == flag
    ] == multipliers


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("target_family_loss_multiplier", "ssa=4", "must be a list of str"),
        ("target_family_loss_multiplier", [], "must be a list of str"),
        ("target_family_loss_multiplier", {"ssa": 4}, "must be a list of str"),
        ("target_family_loss_multiplier", ["ssa=4", 4], "must be str, got 4"),
        ("target_family_loss_multiplier", ["ssa=4", ""], "must be str, got ''"),
        ("target_family_loss_multiplier", ["--out=/x"], "must be str, got '--out=/x'"),
        # Only a repeatable option takes a list.
        ("families", ["snap", "soi"], "must be str"),
        ("county_min_support", [3], "must be int"),
        ("county_min_support", 3.0, "must be int"),
        ("allow_partial_geography", 1, "must be bool"),
    ],
)
def test_each_item_of_a_repeatable_option_is_checked_like_a_single_value(
    option: str, value: object, message: str
) -> None:
    assert option in plan_lib.US_ACS_LOCAL_RELEASE.options
    data = _plan_data()
    data["options"] = {option: value}
    with pytest.raises(plan_lib.PlanError, match=re.escape(message)):
        plan_lib.parse_plan(data)


def test_build_stage_argv_requires_every_staged_path() -> None:
    plan = plan_lib.parse_plan(_plan_data())
    with pytest.raises(plan_lib.PlanError, match="no staged path"):
        plan_lib.build_stage_argv(
            plan, python="python", input_paths={"staging_h5": "x"}, state_dir="/s"
        )


def test_image_pins_the_commit_and_the_lock() -> None:
    plan = plan_lib.parse_plan(_plan_data())
    commands = plan_lib.image_build_commands(plan)
    joined = "\n".join(commands)
    assert f"fetch -q --depth 1 origin {COMMIT}" in joined
    assert f'test "$(git -C /root/microcosm rev-parse HEAD)" = {COMMIT}' in joined
    assert "checkout -q -B us-modal-stage-runner FETCH_HEAD" in joined
    assert "uv sync --all-packages --extra us --frozen" in joined
    # The clean-tree assertion runs after the sync, so the release tool's
    # own dirty-tree refusal and recorded sha match the pushed commit.
    assert commands[-1].startswith('test -z "$(git')


def test_image_replaces_the_base_pip_before_any_package_download(app) -> None:
    """The cached base's pip downloads only the hash-pinned pip that replaces it."""

    stub = sys.modules["modal"]
    image_steps = [
        name.rsplit(".", 1)[-1]
        for name, _, _ in stub.mock_calls
        if name.startswith("Image.debian_slim")
    ]
    # The bootstrap follows the CA store upgrade and precedes every pip_install.
    assert image_steps[:4] == [
        "debian_slim",
        "apt_install",
        "run_commands",
        "pip_install",
    ]
    image = stub.Image.debian_slim.return_value
    image.apt_install.return_value.pip_install.assert_not_called()
    (bootstrap_command,) = image.apt_install.return_value.run_commands.call_args.args
    assert bootstrap_command == plan_lib.image_pip_bootstrap_command()
    assert bootstrap_command == (
        "printf '%s\\n' 'pip==26.2.2 --hash=sha256:"
        "fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70'"
        " > /tmp/pip-bootstrap.txt"
        " && python -m pip install --require-hashes --no-deps"
        " -r /tmp/pip-bootstrap.txt"
        " && rm /tmp/pip-bootstrap.txt"
    )


def test_image_installs_the_emitter_command_on_its_own(app) -> None:
    """Builds start the separately installed emitter, never the synced one."""

    plan = plan_lib.parse_plan(_plan_data())
    commands = plan_lib.image_build_commands(plan)
    sync = next(index for index, command in enumerate(commands) if "uv sync" in command)
    install_command = (
        "UV_TOOL_BIN_DIR=/usr/local/bin uv tool install 'microcosm-emitter>=0.25.0'"
    )
    assert install_command in commands
    install = commands.index(install_command)
    # Outside the build's environment, after it is synced and before the
    # clean-tree check. The image does not build unless the command runs.
    assert sync < install < len(commands) - 1
    assert commands[install + 1] == "/usr/local/bin/microcosm-emitter version"
    # The interface in the build finds the command through the image's
    # environment, which the stage tool inherits.
    image = sys.modules["modal"].Image.debian_slim.return_value
    after_pip_bootstrap = image.apt_install.return_value.run_commands.return_value
    image_env = after_pip_bootstrap.pip_install.return_value.env
    environment = image_env.call_args.args[0]
    assert environment["MICROCOSM_EMITTER_COMMAND"] == (
        "/usr/local/bin/microcosm-emitter"
    )
    tool_env, removed = plan_lib.tool_environment(
        {"PATH": "/usr/local/bin:/usr/bin", **environment}, {}
    )
    assert tool_env["MICROCOSM_EMITTER_COMMAND"] == "/usr/local/bin/microcosm-emitter"
    assert "MICROCOSM_EMITTER_COMMAND" not in removed


#: The one file that holds the oldest emitter release builds start and the
#: image installs: microcosm-build's package data.
MINIMUM_EMITTER_VERSION_FILE = (
    ROOT
    / "packages"
    / "microcosm-build"
    / "src"
    / "microcosm"
    / "build"
    / "minimum_emitter_version.json"
)


def _image_emitter_install(plan: plan_lib.Plan) -> str:
    (install,) = [
        command
        for command in plan_lib.image_build_commands(plan)
        if "uv tool install" in command
    ]
    return install


def test_builds_and_the_image_take_the_oldest_emitter_from_one_file() -> None:
    """The build adapter and the image's install step read one packaged file.

    The adapter reads it as package data of microcosm-build. The runner,
    which imports nothing from the workspace, reads it by its path in the
    checkout that launches the app. At launch the two can still come from
    two trees: the install step from the launching checkout, the minimum
    from the commit the plan pins.
    """

    from microcosm.build.telemetry_emitter import MINIMUM_EMITTER_VERSION

    assert MINIMUM_EMITTER_VERSION_FILE.is_file()
    assert json.loads(MINIMUM_EMITTER_VERSION_FILE.read_text(encoding="utf-8")) == {
        "minimum_emitter_version": MINIMUM_EMITTER_VERSION
    }
    plan = plan_lib.parse_plan(_plan_data())
    assert _image_emitter_install(plan).endswith(
        f"uv tool install 'microcosm-emitter>={MINIMUM_EMITTER_VERSION}'"
    )
    # The runner runs the image emitter's `status`, which 0.13.0 added.
    release = tuple(int(part) for part in MINIMUM_EMITTER_VERSION.split("."))
    assert release >= (0, 13, 0)


def test_the_image_installs_the_release_the_file_names_when_the_app_is_defined(
    monkeypatch, tmp_path: Path
) -> None:
    version_file = tmp_path / "minimum_emitter_version.json"
    version_file.write_text('{"minimum_emitter_version": "9.8.7"}\n')
    monkeypatch.setattr(
        plan_lib, "MINIMUM_EMITTER_VERSION_FILE", version_file, raising=False
    )

    plan = plan_lib.parse_plan(_plan_data())

    assert _image_emitter_install(plan) == (
        "UV_TOOL_BIN_DIR=/usr/local/bin uv tool install 'microcosm-emitter>=9.8.7'"
    )


@pytest.mark.parametrize(
    "content",
    [
        None,
        "0.13.0\n",
        '{"minimum_emitter_version": "0.13"}\n',
        '{"minimum_emitter_version": 13}\n',
        '{"minimum": "0.13.0"}\n',
        '["0.13.0"]\n',
    ],
    ids=["missing", "not JSON", "not X.Y.Z", "a number", "another key", "a list"],
)
def test_the_image_is_not_defined_without_a_usable_emitter_floor(
    monkeypatch, tmp_path: Path, content: str | None
) -> None:
    version_file = tmp_path / "minimum_emitter_version.json"
    if content is not None:
        version_file.write_text(content)
    monkeypatch.setattr(
        plan_lib, "MINIMUM_EMITTER_VERSION_FILE", version_file, raising=False
    )
    plan = plan_lib.parse_plan(_plan_data())

    with pytest.raises(plan_lib.PlanError, match="minimum_emitter_version.json"):
        plan_lib.image_build_commands(plan)


def _import_plan_module_copy(path: Path, monkeypatch):
    """Import the plan module at ``path`` as the container imports its copy."""

    name = "modal_us_stage_plan_image_copy"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # dataclasses resolve string annotations through sys.modules.
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_the_check_in_the_container_reports_the_emitter_floor_the_image_was_built_with(
    app, monkeypatch, tmp_path: Path
) -> None:
    """The container's plan module is the copy the image adds, without a checkout.

    The check (``check_stage``) runs there and calls ``summarize``, which
    builds the image's install step. That must name the release the image
    was built with: the launching checkout's, as the app defined the image.
    """

    version_file = tmp_path / "launching-checkout" / "minimum_emitter_version.json"
    version_file.parent.mkdir()
    version_file.write_text('{"minimum_emitter_version": "9.8.7"}\n')
    monkeypatch.setattr(plan_lib, "MINIMUM_EMITTER_VERSION_FILE", version_file)
    data = _plan_data()
    monkeypatch.setattr(app, "_LOADED", (data, plan_lib.parse_plan(data)))
    modal = sys.modules["modal"]
    modal.reset_mock()
    app._image()

    # What the image adds, all of it beside the plan module's copy, copied
    # into a directory with no checkout around it.
    container_root = tmp_path / "container-root"
    container_root.mkdir()
    beside = PurePosixPath(app.PLAN_MODULE_REMOTE).parent
    added = [
        entry.args for entry in modal.mock_calls if entry[0].endswith("add_local_file")
    ]
    for local, remote in added:
        assert PurePosixPath(remote).parent == beside
        shutil.copyfile(local, container_root / PurePosixPath(remote).name)
    copy_of_the_module = _import_plan_module_copy(
        container_root / PurePosixPath(app.PLAN_MODULE_REMOTE).name, monkeypatch
    )

    summary = copy_of_the_module.summarize(copy_of_the_module.parse_plan(data))

    assert [
        command
        for command in summary["image_build_commands"]
        if "uv tool install" in command
    ] == ["UV_TOOL_BIN_DIR=/usr/local/bin uv tool install 'microcosm-emitter>=9.8.7'"]


def test_the_package_s_version_file_wins_over_a_stray_one_beside_the_plan_module(
    monkeypatch, tmp_path: Path
) -> None:
    """In a checkout, a file left beside the plan module changes nothing.

    Only the container, which has no checkout around the plan module's copy,
    reads the copy of the file the image adds beside it.
    """

    checkout = tmp_path / "checkout"
    (checkout / "tools").mkdir(parents=True)
    shutil.copyfile(
        ROOT / "tools" / "modal_us_stage_plan.py",
        checkout / "tools" / "modal_us_stage_plan.py",
    )
    (checkout / "tools" / "minimum_emitter_version.json").write_text(
        '{"minimum_emitter_version": "9.9.9"}\n'
    )
    package = checkout / "packages" / "microcosm-build" / "src" / "microcosm" / "build"
    package.mkdir(parents=True)
    (package / "minimum_emitter_version.json").write_text(
        '{"minimum_emitter_version": "1.2.3"}\n'
    )
    copy_in_a_checkout = _import_plan_module_copy(
        checkout / "tools" / "modal_us_stage_plan.py", monkeypatch
    )

    assert copy_in_a_checkout.image_emitter_requirement() == "microcosm-emitter>=1.2.3"


def test_the_app_never_runs_an_emitter_installed_where_the_image_puts_it(
    app, monkeypatch, tmp_path: Path
) -> None:
    """A machine with a command at the image's emitter path never runs it here."""

    ran = tmp_path / "emitter-ran"
    command = tmp_path / "microcosm-emitter"
    command.write_text(f"#!/bin/sh\ntouch '{ran}'\necho '{{}}'\n")
    command.chmod(0o755)
    monkeypatch.setattr(plan_lib, "IMAGE_EMITTER_COMMAND", str(command))
    # _runner_identity() also hashes the image clone's uv.lock. The image's
    # /root/microcosm is unreadable on a CI runner, where Python 3.13's
    # Path.exists() raises PermissionError, so point it at an empty folder.
    monkeypatch.setattr(plan_lib, "IMAGE_REPO_ROOT", str(tmp_path / "repo"))

    # What the stand-in for the image emitter's `version` answers.
    recorded = RECORDED_EMITTER_VERSION
    assert app._emitter_version() == recorded
    assert app._runner_identity()["microcosm_emitter"] == recorded
    assert app._emitter_status(dict(os.environ)) == RECORDED_EMITTER_STATUS
    assert not ran.exists()


# --------------------------------------------------------------------------- #
# Hashing, mirroring, receipts                                                 #
# --------------------------------------------------------------------------- #


def test_copy_with_sha256_hashes_in_the_same_pass(tmp_path: Path) -> None:
    payload = os.urandom(3 * 1024 * 1024 + 17)
    src = tmp_path / "src.bin"
    src.write_bytes(payload)
    sha, size = plan_lib.copy_with_sha256(src, tmp_path / "a" / "b" / "dst.bin")
    assert (sha, size) == (hashlib.sha256(payload).hexdigest(), len(payload))
    assert (tmp_path / "a" / "b" / "dst.bin").read_bytes() == payload
    assert not list(tmp_path.rglob("*.partial"))


def test_verify_digest_refuses_a_mismatch() -> None:
    ref = plan_lib.parse_plan(_plan_data()).inputs["feed"]
    plan_lib.verify_digest(ref, FEED_SHA)
    with pytest.raises(plan_lib.PlanError, match="plan pins"):
        plan_lib.verify_digest(ref, "0" * 64)


def test_mirror_actions_copy_changed_and_delete_removed() -> None:
    source = {"a": (1, 10), "b": (2, 20), "c": (3, 30)}
    destination = {"a": (1, 10), "b": (2, 99), "stale.mmap": (5, 50)}
    copy_, delete = plan_lib.mirror_actions(source, destination)
    assert copy_ == ["b", "c"]
    assert delete == ["stale.mmap"]


def test_mirror_tree_round_trip_is_a_no_op(tmp_path: Path) -> None:
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "checkpoints").mkdir(parents=True)
    (src / "checkpoints" / "targets.json").write_text("[]")
    (src / "artifact.h5").write_bytes(b"h5")
    counts = plan_lib.mirror_tree(src, dst)
    assert counts == {"copied": 2, "deleted": 0, "partials_removed": 0}
    counts = plan_lib.mirror_tree(src, dst)
    assert counts == {"copied": 0, "deleted": 0, "partials_removed": 0}
    (src / "artifact.h5").unlink()
    counts = plan_lib.mirror_tree(src, dst)
    assert counts == {"copied": 0, "deleted": 1, "partials_removed": 0}
    assert plan_lib.tree_listing(dst).keys() == {"checkpoints/targets.json"}


def _receipt(tmp_path: Path, returncode: int = 0) -> tuple[dict, Path]:
    state = tmp_path / "state"
    (state / "checkpoints").mkdir(parents=True)
    (state / "checkpoints" / "run_identity.json").write_text('{"staging_sha256": "x"}')
    (state / "populace_us_2024_acs_local.h5").write_bytes(b"\x89HDF" * 100)
    data = _plan_data()
    plan = plan_lib.parse_plan(data)
    receipt = plan_lib.build_receipt(
        plan,
        data,
        argv=plan_lib.planned_argv(plan),
        returncode=returncode,
        started_at="2026-09-23T03:00:00Z",
        finished_at="2026-09-23T04:24:27Z",
        wall_seconds=5067.1,
        peak_rss_bytes=74_760_110_080,
        inputs_verified=[{"name": "feed", "sha256": FEED_SHA, "bytes": 1}],
        outputs=plan_lib.hash_tree(state),
        git={"head": COMMIT, "tree_clean": True},
        runner={"python": "3.13"},
    )
    return json.loads(json.dumps(receipt)), state


def test_receipt_records_plan_source_outputs_and_cost(tmp_path: Path) -> None:
    receipt, state = _receipt(tmp_path)
    assert receipt["schema"] == plan_lib.RECEIPT_SCHEMA
    assert receipt["status"] == "COMPLETED"
    assert receipt["plan_sha256"] == plan_lib.plan_digest(_plan_data())
    assert receipt["source"]["commit"] == COMMIT
    assert receipt["resources"] == {
        "class": "long",
        "cpu": 16.0,
        "cpu_limit": 16.0,
        "memory_mib": 131072,
        "timeout_s": 82800,
        "nonpreemptible": True,
    }
    paths = [item["path"] for item in receipt["outputs"]]
    assert paths == ["checkpoints/run_identity.json", "populace_us_2024_acs_local.h5"]
    # Every output is on the volume (only a resume-state stage leaves some).
    assert receipt["outputs_not_mirrored"] == []
    h5 = receipt["outputs"][1]
    assert h5["sha256"] == hashlib.sha256(b"\x89HDF" * 100).hexdigest()
    # 16 cores + 128 GiB for the measured materialize wall, at three times the
    # list price, which is what Modal charges for a container it won't stop.
    assert receipt["estimated_usd_at_list_price"] == pytest.approx(7.51, abs=0.01)
    assert plan_lib.verify_receipt(receipt, state) == []


def test_receipt_prices_the_whole_container_when_given(tmp_path: Path) -> None:
    receipt, _ = _receipt(tmp_path)
    assert "container_wall_seconds" not in receipt
    data = _plan_data()
    plan = plan_lib.parse_plan(data)
    priced = plan_lib.build_receipt(
        plan,
        data,
        argv=plan_lib.planned_argv(plan),
        returncode=0,
        started_at="2026-09-23T03:00:00Z",
        finished_at="2026-09-23T04:24:27Z",
        wall_seconds=5067.1,
        peak_rss_bytes=None,
        inputs_verified=[],
        outputs=[],
        git={"head": COMMIT, "tree_clean": True},
        runner={},
        container_wall_seconds=5067.1 + 3600,
    )
    assert priced["container_wall_seconds"] == pytest.approx(8667.1)
    # One more hour of the long class at three times list price: about $5.33.
    assert priced["estimated_usd_container_at_list_price"] - priced[
        "estimated_usd_at_list_price"
    ] == pytest.approx(5.33, abs=0.01)


def test_failed_stage_receipt_is_marked_failed(tmp_path: Path) -> None:
    receipt, _ = _receipt(tmp_path, returncode=1)
    assert receipt["status"] == "FAILED"


def test_verify_receipt_reports_tampering(tmp_path: Path) -> None:
    receipt, state = _receipt(tmp_path)
    (state / "populace_us_2024_acs_local.h5").write_bytes(b"\x89HDF" * 99 + b"XXXX")
    (state / "checkpoints" / "run_identity.json").unlink()
    (state / "extra.json").write_text("{}")
    problems = plan_lib.verify_receipt(receipt, state)
    assert problems == [
        "missing: checkpoints/run_identity.json",
        "sha256 mismatch: populace_us_2024_acs_local.h5",
    ]
    strict = plan_lib.verify_receipt(receipt, state, strict=True)
    assert strict[-1] == "not in receipt: extra.json"
    assert plan_lib.verify_receipt({"schema": "x"}, state) == [
        f"not a {plan_lib.RECEIPT_SCHEMA} receipt"
    ]


def test_prior_state_check_refuses_missing_or_foreign_runs(tmp_path: Path) -> None:
    materialize = plan_lib.parse_plan(_plan_data("materialize"))
    calibrate = plan_lib.parse_plan(_plan_data("calibrate"))
    assert plan_lib.prior_state_problems(materialize, tmp_path, None) == []
    (missing,) = plan_lib.prior_state_problems(calibrate, tmp_path, None)
    assert "checkpoints/run_identity.json" in missing
    assert "run materialize" in missing
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "run_identity.json").write_text("cut sho")
    (unreadable,) = plan_lib.prior_state_problems(calibrate, tmp_path, None)
    assert "holds no run identity" in unreadable
    good = {"staging_sha256": STAGING_SHA, "ladder_sha256": LADDER_SHA}
    assert plan_lib.prior_state_problems(calibrate, tmp_path, good) == []
    foreign = {"staging_sha256": "f" * 64, "ladder_sha256": "e" * 64}
    problems = plan_lib.prior_state_problems(calibrate, tmp_path, foreign)
    assert [p.split(" sha256")[0] for p in problems] == ["staging_h5", "ladder"]


def test_cas_path_and_digest_cli(tmp_path: Path, capsys) -> None:
    path = tmp_path / "consumer_facts.jsonl"
    path.write_text('{"fact": 1}\n')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert plan_lib.cas_volume_path(sha, path.name) == (
        f"cas/sha256/{sha}/consumer_facts.jsonl"
    )
    assert plan_lib.main(["digest", str(path)]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line["input"] == {
        "uri": f"volume://cas/sha256/{sha}/consumer_facts.jsonl",
        "sha256": sha,
    }
    assert line["upload"].startswith(f"modal volume put {plan_lib.INPUTS_VOLUME} ")
    # The emitted input parses as a plan input.
    ref = plan_lib.parse_input("feed", line["input"])
    assert ref.volume_path == f"cas/sha256/{sha}/consumer_facts.jsonl"


def test_validate_cli_prints_argv_and_estimate(tmp_path: Path, capsys) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_plan_data()))
    assert plan_lib.main(["validate", str(plan_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["resources"]["class"] == "long"
    assert summary["measured_locally"]["peak_rss_gb"] == 74.8
    assert summary["estimated_usd_at_measured_wall"] == pytest.approx(7.51, abs=0.01)
    bad = _plan_data()
    bad["source"]["commit"] = "abc"
    plan_path.write_text(json.dumps(bad))
    assert plan_lib.main(["validate", str(plan_path)]) == 2
    assert "REFUSED" in capsys.readouterr().err


def test_verify_receipt_cli_exit_codes(tmp_path: Path, capsys) -> None:
    receipt, state = _receipt(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    args = ["verify-receipt", str(receipt_path), "--state-root", str(state)]
    assert plan_lib.main(args) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    (state / "populace_us_2024_acs_local.h5").write_bytes(b"changed")
    assert plan_lib.main(args) == 1


def test_example_plan_in_the_runbook_parses() -> None:
    example = ROOT / "docs" / "us-modal-stage-example-plan.json"
    plan = plan_lib.parse_plan(json.loads(example.read_text()))
    assert plan.tool is plan_lib.US_ACS_LOCAL_RELEASE


def test_every_stage_uses_a_resource_class_the_app_can_run() -> None:
    # tools/modal_us_stage.py defines one Modal function per class.
    for tool in plan_lib.TOOLS.values():
        for stage in tool.stages.values():
            assert stage.resources is plan_lib.RESOURCE_CLASSES[stage.resources.name]


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        (60, True),
        (10_800, True),
        (20 * 3600, True),
        (59, False),
        (23 * 3600, False),
        (True, False),
    ],
)
def test_max_wall_seconds_is_bounded_below_the_hard_timeout(value, ok) -> None:
    data = _plan_data(max_wall_seconds=value)
    if ok:
        assert plan_lib.parse_plan(data).max_wall_seconds == value
    else:
        with pytest.raises(plan_lib.PlanError, match="max_wall_seconds"):
            plan_lib.parse_plan(data)


def test_budget_stop_marks_the_receipt_failed(tmp_path: Path) -> None:
    data = _plan_data(max_wall_seconds=3600)
    plan = plan_lib.parse_plan(data)
    receipt = plan_lib.build_receipt(
        plan,
        data,
        argv=["python"],
        returncode=0,
        started_at="t0",
        finished_at="t1",
        wall_seconds=3600.0,
        peak_rss_bytes=None,
        inputs_verified=[],
        outputs=[],
        git={},
        runner={},
        stopped_at_budget=True,
    )
    assert receipt["status"] == "FAILED"
    assert (receipt["max_wall_seconds"], receipt["stopped_at_budget"]) == (3600, True)


def test_runner_smoke_is_inline_and_check_sized() -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    assert plan.resources is plan_lib.CHECK
    argv = plan_lib.planned_argv(plan)
    assert argv[:3] == ["/opt/venv/bin/python", "-B", "-c"]
    assert "import microcosm.build" in argv[3]
    assert argv[4:] == [
        "/work/state",
        "/work/inputs/ladder/us_puma_ladder_2020.npz",
    ]


def test_preempted_attempts_are_charged_to_the_wall_budget() -> None:
    data = _plan_data(max_wall_seconds=20_000)
    plan = plan_lib.parse_plan(data)
    sha = plan_lib.plan_digest(data)

    def record(start: float, seen: float, **kw) -> dict:
        return plan_lib.attempt_record(
            plan,
            sha,
            attempt_id=f"a{start}",
            started_epoch=start,
            last_seen_epoch=seen,
            **kw,
        )

    preempted = record(0.0, 3_300.0)
    finished = record(10_000.0, 16_000.0, finished=True, receipt="receipts/x.json")
    other_plan = {**record(0.0, 9_000.0), "plan_sha256": "0" * 64}
    other_stage = {**record(0.0, 9_000.0), "stage": "calibrate"}
    prior = plan_lib.unfinished_attempts(
        [preempted, finished, other_plan, other_stage, {"schema": "junk"}], plan, sha
    )
    # Only this plan's own attempt that never wrote a receipt is charged.
    assert [item["attempt_id"] for item in prior] == [preempted["attempt_id"]]
    assert prior[0]["elapsed_seconds"] == 3_300.0
    assert plan_lib.remaining_wall_seconds(plan, prior) == 16_700
    assert plan_lib.remaining_wall_seconds(plan, []) == 20_000
    unbudgeted = plan_lib.parse_plan(_plan_data())
    assert plan_lib.remaining_wall_seconds(unbudgeted, prior) is None
    # Two preemptions that used the budget leave nothing to start with.
    spent = [record(0.0, 10_000.0), record(20_000.0, 30_000.0)]
    assert plan_lib.remaining_wall_seconds(plan, spent) < plan_lib.MIN_ATTEMPT_SECONDS


def test_receipt_prices_earlier_preempted_attempts() -> None:
    data = _plan_data("calibrate", max_wall_seconds=20_000)
    plan = plan_lib.parse_plan(data)
    sha = plan_lib.plan_digest(data)
    preempted = plan_lib.attempt_record(
        plan, sha, attempt_id="a", started_epoch=0.0, last_seen_epoch=3_600.0
    )
    receipt = plan_lib.build_receipt(
        plan,
        data,
        argv=plan_lib.planned_argv(plan),
        returncode=0,
        started_at="2026-09-23T07:00:00Z",
        finished_at="2026-09-23T08:00:00Z",
        wall_seconds=3_000.0,
        peak_rss_bytes=None,
        inputs_verified=[],
        outputs=[],
        git={"head": COMMIT, "tree_clean": True},
        runner={},
        container_wall_seconds=3_600.0,
        prior_attempts=[preempted],
        budget_seconds=16_400,
    )
    assert receipt["budget_seconds_this_attempt"] == 16_400
    assert receipt["prior_unfinished_attempts"][0]["elapsed_seconds"] == 3_600.0
    # Two container-hours of the heavy class at list price: about $2.42.
    assert receipt["estimated_usd_all_attempts_at_list_price"] == pytest.approx(
        2.42, abs=0.01
    )
    assert receipt["estimated_usd_container_at_list_price"] == pytest.approx(
        1.21, abs=0.01
    )


# --------------------------------------------------------------------------- #
# Branch verification                                                          #
# --------------------------------------------------------------------------- #


# The branch check runs git itself, from os.environ, so the settings that
# keep background maintenance out of these repositories travel as variables.
_GIT_ENV = {
    "PATH": os.environ.get("PATH", ""),
    "HOME": os.environ.get("HOME", "/"),
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
    **NO_BACKGROUND_MAINTENANCE_ENV,
}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=_GIT_ENV,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def remote(tmp_path: Path) -> dict[str, str]:
    """A local remote: main c1-c2-c4 and feature/x c1-c2-c3."""

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "remote"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "uploadpack.allowFilter", "true")
    shas = {}
    for name in ("c1", "c2"):
        _git(repo, "commit", "-q", "--allow-empty", "-m", name)
        shas[name] = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "feature/x")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "c3")
    shas["c3"] = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "c4")
    shas["c4"] = _git(repo, "rev-parse", "HEAD")
    return {"url": repo.as_uri(), **shas}


@pytest.mark.parametrize(
    ("branch", "commit", "verified", "check"),
    [
        ("feature/x", "c3", True, "is the branch tip"),
        ("feature/x", "c2", True, "is an ancestor of the tip"),
        ("feature/x", "c4", False, "not reachable"),
        ("main", "c3", False, "not reachable"),
        ("no-such-branch", "c3", False, "could not be fetched"),
    ],
)
def test_branch_is_verified_against_the_remote(
    app, remote, monkeypatch, branch, commit, verified, check
) -> None:
    for key, value in _GIT_ENV.items():
        monkeypatch.setenv(key, value)
    plan = dataclasses.replace(
        plan_lib.parse_plan(_plan_data()),
        repo_url=remote["url"],
        branch=branch,
        commit=remote[commit],
    )
    result = app._verify_branch(plan)
    assert result["branch_verified"] is verified
    assert check in result["branch_check"]
    if verified:
        assert result["branch_tip"] == remote["c3"]


@pytest.fixture
def bystander(tmp_path: Path) -> dict[str, Path]:
    """An unrelated repository with a linked worktree.

    It stands in for the developer's clone: git exports an absolute
    ``GIT_DIR`` (the linked worktree's git directory) to the hooks,
    ``rebase --exec`` commands and shell aliases it runs in a linked worktree.
    """

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "bystander"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "bystander")
    linked = tmp_path / "bystander-linked"
    _git(repo, "worktree", "add", "-q", str(linked), "-b", "side")
    return {
        "work_tree": repo,
        "git_dir": repo / ".git",
        "linked_git_dir": Path(_git(linked, "rev-parse", "--absolute-git-dir")),
    }


def _git_dir_bytes(git_dir: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(git_dir)): path.read_bytes()
        for path in sorted(git_dir.rglob("*"))
        if path.is_file()
    }


def _changed(before: dict[str, bytes], after: dict[str, bytes]) -> list[str]:
    return sorted(
        path
        for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    )


_INHERITED_GIT_ENVS = {
    "git_dir": lambda b: {"GIT_DIR": str(b["git_dir"])},
    "linked_worktree_hook": lambda b: {
        "GIT_DIR": str(b["linked_git_dir"]),
        "GIT_INDEX_FILE": str(b["linked_git_dir"] / "index"),
    },
    "common_dir": lambda b: {"GIT_COMMON_DIR": str(b["git_dir"])},
    "object_directory": lambda b: {
        "GIT_OBJECT_DIRECTORY": str(b["git_dir"] / "objects")
    },
    "work_tree": lambda b: {"GIT_WORK_TREE": str(b["work_tree"])},
    # What git gives a pre-receive hook; git init fails at HEAD under it.
    "pre_receive_quarantine": lambda b: {
        "GIT_QUARANTINE_PATH": str(b["git_dir"] / "objects")
    },
    "git_dir_and_work_tree": lambda b: {
        "GIT_DIR": str(b["git_dir"]),
        "GIT_WORK_TREE": str(b["work_tree"]),
    },
}


@pytest.mark.parametrize("inherited", sorted(_INHERITED_GIT_ENVS))
def test_an_inherited_git_repository_never_receives_the_branch_check(
    app, remote, bystander, monkeypatch, inherited
) -> None:
    # Before the runner dropped these variables, the commits-only fetch went
    # to the repository they name: a promisor remote and filter in its
    # config, refs/branch-check/tip and promisor packs; GIT_WORK_TREE and
    # GIT_QUARANTINE_PATH made the scratch init fail, so a good branch went
    # unverified.
    for key, value in {**_GIT_ENV, **_INHERITED_GIT_ENVS[inherited](bystander)}.items():
        monkeypatch.setenv(key, value)
    before = _git_dir_bytes(bystander["git_dir"])
    plan = dataclasses.replace(
        plan_lib.parse_plan(_plan_data()),
        repo_url=remote["url"],
        branch="feature/x",
        commit=remote["c3"],
    )
    result = app._verify_branch(plan)
    assert _changed(before, _git_dir_bytes(bystander["git_dir"])) == []
    assert result == {
        "branch_verified": True,
        "branch_tip": remote["c3"],
        "branch_check": "commit is the branch tip",
    }


def test_the_clone_s_git_state_is_read_from_the_clone_alone(
    app, bystander, tmp_path: Path, monkeypatch
) -> None:
    clone = tmp_path / "clone"
    clone.mkdir()
    _git(clone, "init", "-q", "-b", "us-modal-stage-runner")
    _git(clone, "commit", "-q", "--allow-empty", "-m", "pinned")
    head = _git(clone, "rev-parse", "HEAD")
    monkeypatch.setattr(plan_lib, "IMAGE_REPO_ROOT", str(clone))
    for key, value in {
        **_GIT_ENV,
        **_INHERITED_GIT_ENVS["linked_worktree_hook"](bystander),
    }.items():
        monkeypatch.setenv(key, value)
    before = _git_dir_bytes(bystander["git_dir"])
    assert app._git("rev-parse", "HEAD") == head
    assert app._git("status", "--porcelain") == ""
    assert app._git("branch", "--show-current") == "us-modal-stage-runner"
    assert _changed(before, _git_dir_bytes(bystander["git_dir"])) == []


def test_every_repository_variable_git_names_is_withheld(tmp_path: Path) -> None:
    # Differential: the installed git's own list of variables that pick the
    # repository, less the ``git -c`` carriers it keeps across repositories.
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    names = set(_git(tmp_path, "rev-parse", "--local-env-vars").split())
    assert {"GIT_DIR", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR"} <= names
    assert names - GIT_CONFIG_CARRIERS <= plan_lib.GIT_REPOSITORY_ENV
    assert not GIT_CONFIG_CARRIERS & plan_lib.GIT_REPOSITORY_ENV
    # Git 2.55 leaves the hook's quarantine out of its list; both guards add it.
    assert GIT_QUARANTINE_ENV in plan_lib.GIT_REPOSITORY_ENV


def test_the_branch_check_starts_no_git_maintenance(
    app, remote, monkeypatch, tmp_path
) -> None:
    """Its fetch leaves no maintenance process writing to the scratch clone."""

    trace = tmp_path / "trace2-events"
    for key, value in {**_GIT_ENV, "GIT_TRACE2_EVENT": str(trace)}.items():
        monkeypatch.setenv(key, value)
    plan = dataclasses.replace(
        plan_lib.parse_plan(_plan_data()),
        repo_url=remote["url"],
        branch="feature/x",
        commit=remote["c3"],
    )
    assert app._verify_branch(plan)["branch_verified"] is True
    started = [
        event["argv"]
        for event in map(json.loads, trace.read_text(encoding="utf-8").splitlines())
        if event["event"] in ("start", "child_start")
    ]
    # The trace is live: it holds the fetch's own start.
    assert any("fetch" in argv for argv in started)
    assert [argv for argv in started if {"maintenance", "gc"} & set(argv)] == []


def test_the_maintenance_variables_set_what_the_options_set(tmp_path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    base = {
        key: value
        for key, value in _GIT_ENV.items()
        if key not in NO_BACKGROUND_MAINTENANCE_ENV
    }

    def command_scope(options: tuple[str, ...], extra: dict[str, str]) -> list[str]:
        listed = subprocess.run(
            ["git", *options, "config", "--list", "--show-scope"],
            cwd=tmp_path,
            env={**base, **extra},
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return [line for line in listed.splitlines() if line.startswith("command\t")]

    by_options = command_scope(NO_BACKGROUND_MAINTENANCE, {})
    assert len(by_options) == len(NO_BACKGROUND_MAINTENANCE) // 2
    assert command_scope((), dict(NO_BACKGROUND_MAINTENANCE_ENV)) == by_options


def test_branch_check_argvs_never_touch_the_pinned_clone() -> None:
    argvs = plan_lib.branch_check_argvs(
        plan_lib.DEFAULT_REPO_URL, "us-modal-stage-runner", COMMIT, "/tmp/check.git"
    )
    for argv in argvs:
        assert plan_lib.IMAGE_REPO_ROOT not in argv
    assert argvs[1][-1] == "+refs/heads/us-modal-stage-runner:refs/branch-check/tip"
    assert "--filter=tree:0" in argvs[1]
    assert argvs[-1][-3:] == ["--is-ancestor", COMMIT, "refs/branch-check/tip"]


def test_branch_verdict_needs_a_proven_ancestry() -> None:
    verdict = plan_lib.branch_verdict
    assert verdict("b", COMMIT, fetch_returncode=0, tip=COMMIT, ancestor_returncode=0)[
        "branch_verified"
    ]
    for kwargs in (
        {"fetch_returncode": 128, "fetch_stderr": "fatal: couldn't find remote ref"},
        {"fetch_returncode": 0, "tip": "f" * 40, "ancestor_returncode": 1},
        {"fetch_returncode": 0, "tip": "f" * 40, "ancestor_returncode": 128},
        {"fetch_returncode": 0, "tip": None, "ancestor_returncode": None},
    ):
        assert verdict("b", COMMIT, **kwargs)["branch_verified"] is False


def test_nonpreemptible_placement_is_opt_in_and_priced_at_three_times_list() -> None:
    plain = plan_lib.parse_plan(_plan_data("calibrate", max_wall_seconds=3600))
    assert plain.nonpreemptible is False
    assert plain.price_multiplier == 1.0
    data = _plan_data("calibrate", max_wall_seconds=3600, nonpreemptible=True)
    plan = plan_lib.parse_plan(data)
    assert plan.nonpreemptible is True
    summary = plan_lib.summarize(plan)
    assert summary["resources"]["nonpreemptible"] is True
    # The heavy class for the #974 calibrate wall: $0.14 at list, x3.
    assert summary["estimated_usd_at_measured_wall"] == pytest.approx(0.42, abs=0.01)
    # The budget plus the runner's 15 minutes of staging and mirroring.
    assert plan_lib.summarize(plain)["estimated_usd_at_max_wall"] == pytest.approx(
        1.51, abs=0.01
    )
    assert summary["estimated_usd_at_max_wall"] == pytest.approx(4.54, abs=0.01)
    receipt = plan_lib.build_receipt(
        plan,
        data,
        argv=plan_lib.planned_argv(plan),
        returncode=0,
        started_at="2026-09-23T07:00:00Z",
        finished_at="2026-09-23T08:00:00Z",
        wall_seconds=3_600.0,
        peak_rss_bytes=None,
        inputs_verified=[],
        outputs=[],
        git={"head": COMMIT, "tree_clean": True},
        runner={},
        container_wall_seconds=3_600.0,
    )
    assert receipt["resources"]["nonpreemptible"] is True
    assert receipt["estimated_usd_at_list_price"] == pytest.approx(3.63, abs=0.01)
    with pytest.raises(plan_lib.PlanError, match="true or false"):
        plan_lib.parse_plan(_plan_data("calibrate", nonpreemptible="yes"))


# --------------------------------------------------------------------------- #
# The tool's environment                                                       #
# --------------------------------------------------------------------------- #


def test_tool_environment_strips_credentials_and_stays_offline() -> None:
    base = {
        "PATH": "/usr/bin",
        "HOME": "/root",
        "HF_TOKEN": "hf_secret",
        "HUGGING_FACE_HUB_TOKEN": "hf_secret",
        "HF_HUB_OFFLINE": "0",
        "AWS_SECRET_ACCESS_KEY": "x",
        "MODAL_IDENTITY_TOKEN": "x",
        "OMP_NUM_THREADS": "8",
    }
    plan_env = {"OMP_NUM_THREADS": "4", "MICROCOSM_ACS_POOL_PEAK_LIMIT_BYTES": "1"}
    env, removed = plan_lib.tool_environment(base, plan_env)
    assert removed == [
        "AWS_SECRET_ACCESS_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "MODAL_IDENTITY_TOKEN",
    ]
    assert not set(removed) & set(env)
    assert "hf_secret" not in env.values()
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["OMP_NUM_THREADS"] == "4"  # the plan's override wins
    assert env["PATH"] == "/usr/bin"
    assert env["MICROCOSM_ACS_POOL_PEAK_LIMIT_BYTES"] == "1"


def test_a_build_the_runner_starts_keeps_its_staged_bundle_in_the_container() -> None:
    """A build on Modal uploads nothing from its container: the runner's
    environment switches the Hub off, and a build that sees that hands no
    dataset bundle to its emitter (the bundle is staged later from the
    workstation)."""
    from microcosm.build.staging_dataset import hub_offline

    env, _removed = plan_lib.tool_environment(
        {"PATH": "/usr/bin", "HF_HUB_OFFLINE": "0", "HF_TOKEN": "hf_secret"}, {}
    )
    assert hub_offline(env)


@pytest.mark.parametrize(
    "key",
    [
        "HF_HUB_OFFLINE",
        "HF_TOKEN",
        "POPULACE_LEDGER_KEY",
        "PYTHONHASHSEED",
        "MICROCOSM_MODAL_RESOURCES",
    ],
)
def test_tool_environment_refuses_an_unvalidated_plan_env(key: str) -> None:
    with pytest.raises(plan_lib.PlanError, match="may not be passed"):
        plan_lib.tool_environment({}, {key: "x"})


def test_tool_environment_withholds_git_repository_variables() -> None:
    # The tool records the clone's commit with git; an inherited GIT_DIR
    # would make it record another repository's.
    base = {
        "PATH": "/usr/bin",
        "GIT_DIR": "/elsewhere/.git/worktrees/x",
        "GIT_INDEX_FILE": "/elsewhere/.git/worktrees/x/index",
        "GIT_CONFIG_PARAMETERS": "'core.quotepath'='false'",
        "GIT_TERMINAL_PROMPT": "0",
    }
    env, removed = plan_lib.tool_environment(base, {})
    assert removed == ["GIT_DIR", "GIT_INDEX_FILE"]
    assert env == {
        "PATH": "/usr/bin",
        "GIT_CONFIG_PARAMETERS": "'core.quotepath'='false'",
        "GIT_TERMINAL_PROMPT": "0",
        "HF_HUB_OFFLINE": "1",
        plan_lib.TELEMETRY_REQUIRED_ENV: "1",
    }


@settings(max_examples=200, deadline=None)
@given(
    base=st.dictionaries(
        st.sampled_from(
            sorted(
                plan_lib.GIT_REPOSITORY_ENV
                | {"PATH", "GIT_CONFIG_PARAMETERS", "GIT_TERMINAL_PROMPT", "HF_TOKEN"}
            )
        ),
        st.text(max_size=6),
        max_size=8,
    )
)
def test_no_git_repository_variable_reaches_git_or_the_tool(base) -> None:
    # For any inherited environment: the runner's git commands and the tool
    # get none of the repository variables and every other value unchanged
    # (the tool also loses credentials), and the receipt names each one
    # withheld.
    keep = {
        key: value
        for key, value in base.items()
        if key not in plan_lib.GIT_REPOSITORY_ENV
    }
    assert plan_lib.git_environment(base) == keep
    env, removed = plan_lib.tool_environment(base, {})
    assert not plan_lib.GIT_REPOSITORY_ENV & set(env)
    assert plan_lib.GIT_REPOSITORY_ENV & set(base) <= set(removed)
    assert {key: env[key] for key in keep if key != "HF_TOKEN"} == {
        key: value for key, value in keep.items() if key != "HF_TOKEN"
    }


# A probe value: any hash seed other than the local run's "0".
_PROBE_SEED = "12345"


@pytest.mark.parametrize("container", [None, "0", _PROBE_SEED, "random", ""])
def test_the_container_s_hash_seed_never_reaches_the_tool(container) -> None:
    base = {"PATH": "/usr/bin", "HOME": "/root"}
    if container is not None:
        base["PYTHONHASHSEED"] = container
    env, removed = plan_lib.tool_environment(base, {"PYTHONUNBUFFERED": "1"})
    # Neutralized: whatever the container sets, the tool gets none, so the
    # base's pinned tool gives its stages "0" (its setdefault), as locally.
    assert "PYTHONHASHSEED" not in env
    assert removed == ([] if container is None else ["PYTHONHASHSEED"])
    assert plan_lib.hash_seed_problem(env) is None
    base_tool = plan_lib.US_PUF_SUPPORT_BASE
    assert plan_lib.hash_seed_record(base_tool, base, env) == {
        "container": container,
        "passed_to_tool": None,
        "stages_run_with": "0",
    }
    # A tool without its own default: its interpreters pick their own seed.
    acs = plan_lib.US_ACS_LOCAL_RELEASE
    assert plan_lib.hash_seed_record(acs, base, env)["stages_run_with"] is None


@pytest.mark.parametrize("value", [_PROBE_SEED, "1", "random", "", " 0"])
def test_a_tool_environment_forcing_another_hash_seed_is_refused(value) -> None:
    problem = plan_lib.hash_seed_problem({"PYTHONHASHSEED": value})
    assert problem is not None and f"PYTHONHASHSEED={value!r}" in problem
    assert plan_lib.hash_seed_problem({"PYTHONHASHSEED": "0"}) is None
    assert plan_lib.hash_seed_problem({}) is None
    # No plan can ask for one: it is outside the env allowlist.
    with pytest.raises(plan_lib.PlanError, match="not allowlisted"):
        plan_lib.parse_plan(_plan_data(env={"PYTHONHASHSEED": value or "0"}))


@settings(max_examples=200, deadline=None)
@given(
    base=st.dictionaries(
        st.sampled_from(
            ["PATH", "HOME", "PYTHONHASHSEED", "HF_TOKEN", "OMP_NUM_THREADS", "X"]
        ),
        st.text(max_size=6),
        max_size=6,
    ),
    plan_env=st.dictionaries(
        st.sampled_from(["OMP_NUM_THREADS", "PYTHONUNBUFFERED", "MICROCOSM_X"]),
        st.text(max_size=4),
        max_size=3,
    ),
)
def test_every_tool_environment_passes_the_hash_seed_check(base, plan_env) -> None:
    # For any container environment and any allowlisted plan environment,
    # the tool's environment carries no hash seed, so the runner's refusal
    # never fires on what tool_environment builds; the record says what the
    # container had.
    env, removed = plan_lib.tool_environment(base, plan_env)
    assert "PYTHONHASHSEED" not in env
    assert ("PYTHONHASHSEED" in removed) == ("PYTHONHASHSEED" in base)
    assert plan_lib.hash_seed_problem(env) is None
    record = plan_lib.hash_seed_record(plan_lib.US_PUF_SUPPORT_BASE, base, env)
    assert record["container"] == base.get("PYTHONHASHSEED")
    assert (record["passed_to_tool"], record["stages_run_with"]) == (None, "0")


# --------------------------------------------------------------------------- #
# Attempt ledger: outcomes, charging and the run's lock                        #
# --------------------------------------------------------------------------- #


def _attempt(
    attempt_id: str,
    *,
    seen: float,
    started: float = 0.0,
    plan_data: dict | None = None,
    **kw,
) -> dict:
    data = plan_data or _plan_data(max_wall_seconds=20_000)
    return plan_lib.attempt_record(
        plan_lib.parse_plan(data),
        plan_lib.plan_digest(data),
        attempt_id=attempt_id,
        started_epoch=started,
        last_seen_epoch=seen,
        **kw,
    )


def test_attempt_records_carry_outcome_note_and_modal_ids() -> None:
    record = _attempt(
        "20260923T050000000000Z",
        seen=60.0,
        outcome=plan_lib.OUTCOME_ERROR,
        note="PlanError: input 'feed' ...",
        modal={"input_id": "in-1", "function_call_id": "fc-1"},
    )
    assert record["outcome"] == "error"
    assert record["finished"] is False
    assert record["modal"] == {"input_id": "in-1", "function_call_id": "fc-1"}
    assert _attempt("a", seen=1.0)["outcome"] is None


def test_charging_counts_every_attempt_that_did_not_finish() -> None:
    data = _plan_data(max_wall_seconds=20_000)
    plan, sha = plan_lib.parse_plan(data), plan_lib.plan_digest(data)
    preempted = _attempt("a1", seen=3_000.0)
    errored = _attempt("a2", seen=500.0, outcome=plan_lib.OUTCOME_ERROR)
    refused = _attempt("a3", seen=270.0, finished=True, outcome="refused")
    stopped = _attempt(
        "a4", seen=9_000.0, finished=True, outcome="receipt", receipt="r.json"
    )
    own = _attempt("a5", seen=10.0)
    charged = plan_lib.unfinished_attempts(
        [preempted, errored, refused, stopped, own], plan, sha, before="a5"
    )
    assert [item["attempt_id"] for item in charged] == ["a1", "a2"]
    # A budget stop wrote a FAILED receipt, so the same plan starts afresh.
    assert plan_lib.remaining_wall_seconds(plan, charged) == 20_000 - 3_500


def test_charging_leaves_out_attempts_that_started_later() -> None:
    # A later launch's record stays unfinished through its branch check and
    # its wait at the lock, so the attempt it waits for is not charged for
    # it. A later attempt that died is charged by the next launch after it.
    data = _plan_data(max_wall_seconds=20_000)
    plan, sha = plan_lib.parse_plan(data), plan_lib.plan_digest(data)
    earlier = _attempt("a1", seen=3_000.0)
    own = _attempt("a5", seen=10.0)
    later_running = _attempt("a6", seen=400.0)
    later_errored = _attempt("a7", seen=200.0, outcome=plan_lib.OUTCOME_ERROR)
    records = [earlier, own, later_running, later_errored]
    charged = plan_lib.unfinished_attempts(records, plan, sha, before="a5")
    assert [item["attempt_id"] for item in charged] == ["a1"]
    assert plan_lib.remaining_wall_seconds(plan, charged) == 20_000 - 3_000
    # The check has no attempt of its own and reads every unfinished one.
    every_unfinished = plan_lib.unfinished_attempts(records, plan, sha)
    assert [item["attempt_id"] for item in every_unfinished] == [
        "a1",
        "a5",
        "a6",
        "a7",
    ]


def test_recent_unfinished_attempts_are_the_run_s_possible_lock_holders() -> None:
    now = 10_000.0
    window = plan_lib.ATTEMPT_LIVE_WINDOW_SECONDS
    other_run = _attempt(
        "b", seen=now, plan_data=_plan_data(run_id="another-run", stage="calibrate")
    )
    records = [
        _attempt("fresh", seen=now - 10),
        _attempt("edge", seen=now - window + 1),
        _attempt("stale", seen=now - window - 1),
        _attempt("ended", seen=now - 10, outcome=plan_lib.OUTCOME_ERROR),
        _attempt("done", seen=now - 10, finished=True, outcome="receipt"),
        _attempt("mine", seen=now),
        other_run,
        # A record from the runner before outcomes existed.
        {
            key: value
            for key, value in _attempt("legacy", seen=now - 5).items()
            if key not in {"outcome", "note", "modal"}
        },
    ]
    recent = plan_lib.recent_unfinished_attempts(
        records, "acs-local-20260923", now=now, exclude="mine"
    )
    assert [item["attempt_id"] for item in recent] == ["fresh", "edge", "legacy"]


class _Ledger:
    """Attempt records as successive reads of the runs volume return them."""

    def __init__(self, *reads: list[dict]) -> None:
        self.reads = list(reads)
        self.sleeps: list[float] = []

    def read(self) -> list[dict]:
        return self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


OWN = "20260923T060000000000Z"
EARLIER = "20260923T050000000000Z"
LATER = "20260923T070000000000Z"


def _lock(ledger: _Ledger, now: float = 10_000.0) -> list[dict]:
    return plan_lib.live_attempts(
        ledger.read,
        "acs-local-20260923",
        own_attempt_id=OWN,
        now=lambda: now,
        sleep=ledger.sleep,
    )


def test_lock_is_free_without_recent_earlier_attempts() -> None:
    ledger = _Ledger([_attempt(EARLIER, seen=1_000.0), _attempt(OWN, seen=10_000.0)])
    assert _lock(ledger) == []
    assert ledger.sleeps == []


def test_lock_waits_out_a_preempted_predecessor_and_starts() -> None:
    # Modal restarted this input moments after preempting it: the earlier
    # attempt's record is recent but never moves again.
    dead = _attempt(EARLIER, seen=9_950.0)
    ledger = _Ledger([dead], [dead])
    assert _lock(ledger) == []
    assert ledger.sleeps == [plan_lib.ATTEMPT_RECHECK_SECONDS]


def test_lock_refuses_while_an_earlier_attempt_keeps_writing() -> None:
    ledger = _Ledger(
        [_attempt(EARLIER, seen=9_950.0)], [_attempt(EARLIER, seen=10_200.0)]
    )
    running = _lock(ledger)
    assert [item["attempt_id"] for item in running] == [EARLIER]


def test_lock_frees_when_the_earlier_attempt_finishes_during_the_wait() -> None:
    ledger = _Ledger(
        [_attempt(EARLIER, seen=9_950.0)],
        [_attempt(EARLIER, seen=10_200.0, finished=True, outcome="receipt")],
    )
    assert _lock(ledger) == []


def test_lock_leaves_a_later_attempt_to_refuse_itself() -> None:
    ledger = _Ledger([_attempt(LATER, seen=10_000.0)])
    assert _lock(ledger) == []
    assert ledger.sleeps == []


def test_lock_covers_every_stage_and_plan_of_the_run() -> None:
    calibrate = _attempt(
        EARLIER, seen=9_950.0, plan_data=_plan_data("calibrate", max_wall_seconds=600)
    )
    moved = {**calibrate, "last_seen_epoch": 10_100.0}
    assert len(_lock(_Ledger([calibrate], [moved]))) == 1


def test_app_attempt_record_cannot_be_overwritten_after_it_ends(
    app, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(plan_lib, "RUNS_MOUNT", str(tmp_path))
    data = _plan_data(max_wall_seconds=600)
    plan = plan_lib.parse_plan(data)
    attempt = app._Attempt(plan, plan_lib.plan_digest(data), started=1_000.0)
    attempt.write()
    record = json.loads(attempt.path.read_text())
    assert (record["finished"], record["outcome"]) == (False, None)
    assert record["modal"] == {"input_id": "in-test", "function_call_id": "fc-test"}
    attempt.end("receipt", finished=True, receipt="receipts/x.json")
    attempt.write()  # a heartbeat that lost the race
    record = json.loads(attempt.path.read_text())
    assert (record["finished"], record["outcome"]) == (True, "receipt")
    assert record["receipt"] == "receipts/x.json"
    assert not list(attempt.path.parent.glob("*.tmp"))
    assert app.runs_volume.commit.call_count == 2
    assert [item["attempt_id"] for item in attempt.records()] == [attempt.attempt_id]
    app.runs_volume.reload.assert_called()


@pytest.mark.parametrize(
    ("raised", "outcome", "finished"),
    [("refusal", "refused", True), ("error", "error", False)],
)
def test_app_run_stage_ends_the_attempt_with_its_outcome(
    app, tmp_path: Path, monkeypatch, raised: str, outcome: str, finished: bool
) -> None:
    monkeypatch.setattr(plan_lib, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(
        app,
        "_git_state",
        lambda plan: {
            "head_matches_plan": True,
            "tree_clean": True,
            "branch_verified": True,
            "tool_present": True,
            "tree_files_verified": True,
        },
    )
    error = app._Refusal("lock held") if raised == "refusal" else OSError("disk full")

    def attempt_stage(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(app, "_attempt_stage", attempt_stage)
    with pytest.raises(type(error)):
        app._run_stage(_plan_data(max_wall_seconds=600))
    (path,) = (tmp_path / "runs" / "acs-local-20260923" / "attempts").glob("*.json")
    record = json.loads(path.read_text())
    assert (record["outcome"], record["finished"]) == (outcome, finished)
    assert str(error) in record["note"]


def test_a_git_command_failing_in_the_clone_check_leaves_a_charged_record(
    app, tmp_path: Path, monkeypatch
) -> None:
    # The record comes before the clone check, so a git command that exits
    # nonzero in the image's clone ends like any exception after the record:
    # outcome "error", unfinished, and charged to the plan's budget.
    monkeypatch.setattr(plan_lib, "RUNS_MOUNT", str(tmp_path))
    failure = subprocess.CalledProcessError(128, ["git", "status", "--porcelain"])

    def git_state_that_fails(_plan):
        raise failure

    monkeypatch.setattr(app, "_git_state", git_state_that_fails)
    monkeypatch.setattr(
        app,
        "_attempt_stage",
        lambda *_args, **_kwargs: pytest.fail("the attempt went past its clone check"),
    )
    with pytest.raises(subprocess.CalledProcessError):
        app._run_stage(_plan_data(max_wall_seconds=600))
    (path,) = (tmp_path / "runs" / "acs-local-20260923" / "attempts").glob("*.json")
    record = json.loads(path.read_text())
    assert (record["outcome"], record["finished"]) == ("error", False)
    assert record["note"].startswith("CalledProcessError:")


# --------------------------------------------------------------------------- #
# Atomic mirroring and the pulled-state check                                  #
# --------------------------------------------------------------------------- #


def test_a_mirror_cut_short_never_leaves_a_half_written_file(
    tmp_path: Path, monkeypatch
) -> None:
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "a.npz").write_bytes(b"old-a")
    (src / "b.h5").write_bytes(b"old-b")
    plan_lib.mirror_tree(src, dst)
    (src / "a.npz").write_bytes(b"new-a-longer")
    (src / "b.h5").write_bytes(b"new-b-longer")
    real_copy = plan_lib.copy_hashed

    def copy_then_die(source, target):
        if Path(source).name == "b.h5":
            Path(target).write_bytes(b"new-")  # the partial copy, then preemption
            raise KeyboardInterrupt
        return real_copy(source, target)

    monkeypatch.setattr(plan_lib, "copy_hashed", copy_then_die)
    with pytest.raises(KeyboardInterrupt):
        plan_lib.mirror_tree(src, dst)
    # a.npz was replaced whole, b.h5 still holds its old bytes, and the
    # partial copy is invisible to listings.
    assert (dst / "a.npz").read_bytes() == b"new-a-longer"
    assert (dst / "b.h5").read_bytes() == b"old-b"
    assert (dst / f".b.h5{plan_lib.MIRROR_PARTIAL_SUFFIX}").exists()
    assert set(plan_lib.tree_listing(dst)) == {"a.npz", "b.h5"}
    monkeypatch.setattr(plan_lib, "copy_hashed", real_copy)
    counts = plan_lib.mirror_tree(src, dst)
    assert counts["partials_removed"] == 1
    assert (dst / "b.h5").read_bytes() == b"new-b-longer"
    assert not list(dst.rglob(f"*{plan_lib.MIRROR_PARTIAL_SUFFIX}"))


def _state_receipt(
    state: Path, finished_at: str, stage: str = "materialize", run_id: str = ""
) -> dict:
    data = _plan_data(stage, run_id=run_id or "acs-local-20260923")
    plan = plan_lib.parse_plan(data)
    return plan_lib.build_receipt(
        plan,
        data,
        argv=["python"],
        returncode=0,
        started_at=finished_at,
        finished_at=finished_at,
        wall_seconds=1.0,
        peak_rss_bytes=None,
        inputs_verified=[],
        outputs=plan_lib.hash_tree(state),
        git={},
        runner={},
    )


def test_latest_receipt_is_by_finish_time_not_by_name(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    materialize = _state_receipt(state, "2026-09-23T09:00:00Z")
    calibrate = _state_receipt(state, "2026-09-23T10:00:00Z", stage="calibrate")
    foreign = _state_receipt(state, "2026-09-23T11:00:00Z", run_id="other-run")
    receipts = [
        ("calibrate-2026-09-23T100000Z.json", calibrate),
        ("materialize-2026-09-23T090000Z.json", materialize),
        ("materialize-2026-09-23T110000Z.json", foreign),
        ("truncated.json", {}),
    ]
    name, receipt = plan_lib.latest_receipt(receipts, "acs-local-20260923")
    assert name == "calibrate-2026-09-23T100000Z.json"
    assert receipt["stage"] == "calibrate"
    assert plan_lib.latest_receipt([("x.json", {})], "acs-local-20260923") is None


def test_pulled_state_must_be_what_the_latest_receipt_lists(tmp_path: Path) -> None:
    state = tmp_path / "state"
    assert plan_lib.pulled_state_problems(state, None) == []
    (state / "checkpoints").mkdir(parents=True)
    (state / "checkpoints" / "targets.json").write_text("[]")
    # State with no receipt at all: a first stage cut short after mirroring.
    (problem,) = plan_lib.pulled_state_problems(state, None)
    assert "has no receipt" in problem
    receipt = _state_receipt(state, "2026-09-23T09:00:00Z")
    latest = ("materialize-2026-09-23T090000Z.json", receipt)
    assert plan_lib.pulled_state_problems(state, latest) == []
    # A later stage's mirror cut short: one file replaced, one added.
    (state / "checkpoints" / "targets.json").write_text("[1]")
    (state / "weights_latest.npz").write_bytes(b"w")
    problems = plan_lib.pulled_state_problems(state, latest)
    assert problems == [
        "state differs from receipt materialize-2026-09-23T090000Z.json: "
        "size mismatch: checkpoints/targets.json is 3 bytes, receipt 2",
        "state differs from receipt materialize-2026-09-23T090000Z.json: "
        "not in receipt: weights_latest.npz",
    ]


def test_receipt_names_the_receipt_the_pulled_state_matched(tmp_path: Path) -> None:
    data = _plan_data("calibrate")
    plan = plan_lib.parse_plan(data)
    receipt = plan_lib.build_receipt(
        plan,
        data,
        argv=["python"],
        returncode=0,
        started_at="t0",
        finished_at="t1",
        wall_seconds=1.0,
        peak_rss_bytes=None,
        inputs_verified=[],
        outputs=[],
        git={},
        runner={},
        attempt_id=OWN,
        prior_state_verified_against="materialize-2026-09-23T090000Z.json",
    )
    assert receipt["attempt_id"] == OWN
    assert receipt["prior_state_verified_against"] == (
        "materialize-2026-09-23T090000Z.json"
    )


def test_app_reads_receipts_even_when_one_is_truncated(app, tmp_path: Path) -> None:
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    (receipts / "materialize-2026-09-23T090000Z.json").write_text('{"schema": "x"}')
    (receipts / "calibrate-2026-09-23T100000Z.json").write_text('{"sche')
    (receipts / ".calibrate-2026-09-23T110000Z.json.tmp").write_text("{}")
    rows = app._receipts(tmp_path)
    assert [(name, data) for name, data, _ in rows] == [
        ("calibrate-2026-09-23T100000Z.json", {}),
        ("materialize-2026-09-23T090000Z.json", {"schema": "x"}),
    ]


# --------------------------------------------------------------------------- #
# Non-preemptible placement                                                    #
# --------------------------------------------------------------------------- #


def test_nonpreemptible_is_refused_for_the_check_class() -> None:
    data = _smoke_plan_data()
    data["nonpreemptible"] = True
    with pytest.raises(plan_lib.PlanError, match="always runs preemptible"):
        plan_lib.parse_plan(data)


def test_every_valid_plan_has_a_runner_with_its_class_and_placement(app) -> None:
    keys = {
        (plan.resources.name, plan.nonpreemptible)
        for plan in [
            plan_lib.parse_plan(
                registered_plan_data(
                    tool.name,
                    stage,
                    options=_NEEDED_OPTIONS.get(tool.name, {}),
                    nonpreemptible=flag,
                )
            )
            for tool in plan_lib.TOOLS.values()
            for stage, spec in tool.stages.items()
            if spec.resources.name != "check"
            for flag in (False, True)
            # A long stage's plan parses only with a container Modal won't stop.
            if flag or spec.resources.name != "long"
        ]
        + [plan_lib.parse_plan(_smoke_plan_data())]
    }
    assert keys == set(app.RUNNERS)
    for (name, nonpreemptible), runner in app.RUNNERS.items():
        resources = plan_lib.RESOURCE_CLASSES[name]
        options = runner.modal_options
        assert (options["cpu"], options["memory"], options["timeout"]) == (
            resources.modal_cpu,
            resources.memory_mib,
            resources.timeout_s,
        )
        assert options.get("nonpreemptible", False) is nonpreemptible
        assert options["retries"] == 0
        # Without them the function reads no input and keeps no state.
        assert options["volumes"] == app.VOLUMES
        # Memory is a request everywhere (an int, never a (request, limit)).
        assert isinstance(options["memory"], int)
    # The base sets a CPU limit equal to its request, and Modal throttles CPU
    # use above the limit, which is what the $15 ceiling counts on; the ACS
    # classes keep request-only.
    for nonpreemptible in (False, True):
        assert app.RUNNERS[("base", nonpreemptible)].modal_options["cpu"] == (
            4.0,
            4.0,
        )
    assert app.RUNNERS[("heavy", True)].modal_options["cpu"] == 4.0
    assert app.RUNNERS[("long", True)].modal_options["cpu"] == (16.0, 16.0)
    # The check never asks for non-preemptible placement.
    assert "nonpreemptible" not in app.check_stage.modal_options


def test_nonpreemptible_prices_every_attempt_at_three_times_list() -> None:
    data = _plan_data("calibrate", max_wall_seconds=20_000, nonpreemptible=True)
    plan = plan_lib.parse_plan(data)
    preempted = _attempt("a1", seen=3_600.0, plan_data=data)
    receipt = plan_lib.build_receipt(
        plan,
        data,
        argv=["python"],
        returncode=0,
        started_at="t0",
        finished_at="t1",
        wall_seconds=3_600.0,
        peak_rss_bytes=None,
        inputs_verified=[],
        outputs=[],
        git={},
        runner={},
        container_wall_seconds=3_600.0,
        prior_attempts=[preempted],
    )
    # One heavy container-hour is $1.21 at list; x3, and two hours in all.
    assert receipt["estimated_usd_container_at_list_price"] == pytest.approx(3.63)
    assert receipt["estimated_usd_all_attempts_at_list_price"] == pytest.approx(7.27)
    # The flag is part of the plan, so switching it is a new plan digest.
    assert plan_lib.plan_digest(data) != plan_lib.plan_digest(
        _plan_data("calibrate", max_wall_seconds=20_000)
    )


#: A plan's opt-out: its launch asks for no collector token.
_NO_TELEMETRY = {"MICROCOSM_TELEMETRY_REQUIRED": "0"}


@pytest.mark.parametrize(
    ("status", "returncode", "stopped", "fails"),
    [
        ("COMPLETED", 0, False, False),
        ("FAILED", 0, True, True),  # stopped at the budget; the tool exited 0
        ("FAILED", 1, False, True),
    ],
)
def test_app_main_exits_nonzero_unless_the_stage_completed(
    app, monkeypatch, capsys, status, returncode, stopped, fails
) -> None:
    # Without telemetry, so the launch asks this machine for no token.
    data = _plan_data(max_wall_seconds=600, env=_NO_TELEMETRY)
    monkeypatch.setattr(app, "_LOADED", (data, plan_lib.parse_plan(data)))
    receipt = {
        "status": status,
        "stage": "materialize",
        "run_id": "acs-local-20260923",
        "wall_seconds": 600.0,
        "peak_rss_bytes": 1,
        "returncode": returncode,
        "stopped_at_budget": stopped,
        "estimated_usd_at_list_price": 0.2,
        "receipt_path": "runs/acs-local-20260923/receipts/x.json",
        "outputs": [],
    }
    runner = MagicMock()
    runner.remote.return_value = receipt
    monkeypatch.setitem(app.RUNNERS, ("long", True), runner)
    if fails:
        with pytest.raises(SystemExit, match=f"STAGE {status}"):
            app.main(run=True)
    else:
        app.main(run=True)
    assert json.loads(capsys.readouterr().out)["stopped_at_budget"] is stopped


def test_app_main_spawn_returns_the_call_id_without_waiting(
    app, monkeypatch, capsys
) -> None:
    data = _plan_data(max_wall_seconds=600, env=_NO_TELEMETRY)
    plan = plan_lib.parse_plan(data)
    monkeypatch.setattr(app, "_LOADED", (data, plan))
    runner = MagicMock()
    runner.spawn.return_value = MagicMock(object_id="fc-123")
    monkeypatch.setitem(app.RUNNERS, ("long", True), runner)
    app.main(run=True, spawn=True)
    runner.spawn.assert_called_once_with(data)
    runner.remote.assert_not_called()
    assert json.loads(capsys.readouterr().out) == {
        "run_id": plan.run_id,
        "stage": plan.stage,
        "function_call_id": "fc-123",
        "collector_token": None,
    }


def test_app_main_refuses_spawn_without_run(app, monkeypatch) -> None:
    data = _plan_data(max_wall_seconds=600)
    monkeypatch.setattr(app, "_LOADED", (data, plan_lib.parse_plan(data)))
    runner = MagicMock()
    monkeypatch.setitem(app.RUNNERS, ("long", True), runner)
    check = MagicMock()
    monkeypatch.setattr(app, "check_stage", check)
    with pytest.raises(SystemExit, match="--spawn needs --run"):
        app.main(spawn=True)
    runner.spawn.assert_not_called()
    check.remote.assert_not_called()


@pytest.mark.parametrize("key", plan_lib.THREAD_ENV_KEYS)
def test_every_documented_thread_count_is_allowlisted(key) -> None:
    assert plan_lib._ENV_KEY.fullmatch(key)


@pytest.mark.parametrize("key", ["VECLIB_MAXIMUM_THREADS", "FOO_NUM_THREADS"])
def test_an_undocumented_thread_variable_is_refused_by_name(key) -> None:
    assert not plan_lib._ENV_KEY.fullmatch(key)


# --------------------------------------------------------------------------- #
# One read per file: hashing while mirroring, verifying while pulling          #
# --------------------------------------------------------------------------- #

_TREE_DIRS = ("", "a", "a/b", "c")
# File names carry a dot and directory names do not, so no path is both.
_TREE_NAME = st.from_regex(r"[a-z]{1,3}\.(h5|json|npz)", fullmatch=True)
_TREE = st.dictionaries(
    st.tuples(st.sampled_from(_TREE_DIRS), _TREE_NAME).map(
        lambda item: f"{item[0]}/{item[1]}".lstrip("/")
    ),
    st.binary(max_size=64),
    max_size=8,
)
_TREE_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _fresh(tmp_path: Path) -> Path:
    root = tmp_path / uuid.uuid4().hex
    root.mkdir()
    return root


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    """Make ``root`` hold exactly ``files``; untouched files keep their mtime."""

    for rel in plan_lib.tree_listing(root):
        if rel not in files:
            (root / rel).unlink()
    for rel, payload in files.items():
        path = root / rel
        if path.is_file() and path.read_bytes() == payload:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def _contents(root: Path) -> dict[str, bytes]:
    return {rel: (root / rel).read_bytes() for rel in plan_lib.tree_listing(root)}


@_TREE_SETTINGS
@given(old=_TREE, new=_TREE)
def test_mirror_tree_hashed_equals_hash_tree_then_mirror_tree(
    tmp_path: Path, old: dict[str, bytes], new: dict[str, bytes]
) -> None:
    # Differential: the one-pass push lists exactly what hash_tree lists and
    # leaves the destination exactly as mirror_tree would, from any prior
    # destination state.
    root = _fresh(tmp_path)
    src, dst, ref = root / "src", root / "dst", root / "ref"
    for path in (src, dst, ref):
        path.mkdir()
    _write_tree(src, old)
    plan_lib.mirror_tree(src, dst)
    plan_lib.mirror_tree(src, ref)
    _write_tree(src, new)
    outputs, counts = plan_lib.mirror_tree_hashed(src, dst)
    assert outputs == plan_lib.hash_tree(src)
    plan_lib.mirror_tree(src, ref)
    assert _contents(dst) == _contents(ref) == new
    assert plan_lib.tree_listing(dst) == plan_lib.tree_listing(src)
    assert counts["copied"] + counts["hashed_in_place"] + counts["hashes_reused"] == (
        len(new)
    )
    assert counts["hashes_reused"] == 0
    # Mirrored again with the digests it just computed: nothing is copied
    # or read again.
    known = plan_lib.known_hashes(src, outputs)
    again, counts = plan_lib.mirror_tree_hashed(src, dst, known=known)
    assert again == outputs
    assert (counts["copied"], counts["hashed_in_place"]) == (0, 0)
    assert counts["hashes_reused"] == len(new)


@_TREE_SETTINGS
@given(declared=_TREE, present=_TREE, with_receipt=st.booleans())
def test_pulled_outputs_problems_equal_pulled_state_problems(
    tmp_path: Path,
    declared: dict[str, bytes],
    present: dict[str, bytes],
    with_receipt: bool,
) -> None:
    # Differential: verifying the pulled state from the digests taken while
    # pulling it reports what re-reading it (verify_receipt, strict) reports.
    root = _fresh(tmp_path)
    receipt_tree, state = root / "receipt", root / "state"
    receipt_tree.mkdir()
    state.mkdir()
    _write_tree(receipt_tree, declared)
    _write_tree(state, present)
    latest = (
        (
            "stage-x.json",
            {
                "schema": plan_lib.RECEIPT_SCHEMA,
                "outputs": plan_lib.hash_tree(receipt_tree),
            },
        )
        if with_receipt
        else None
    )
    assert plan_lib.pulled_outputs_problems(
        plan_lib.hash_tree(state), latest
    ) == plan_lib.pulled_state_problems(state, latest)


def test_a_pull_hashes_once_and_a_push_reuses_the_untouched_digests(
    tmp_path: Path,
) -> None:
    volume, local = tmp_path / "volume", tmp_path / "local"
    _write_tree(volume, {"ckpt/000.h5": b"frame0", "ckpt/001.h5": b"frame1"})
    pulled, counts = plan_lib.mirror_tree_hashed(volume, local)
    assert counts["copied"] == 2 and pulled == plan_lib.hash_tree(volume)
    known = plan_lib.known_hashes(local, pulled)
    # The tool adds a checkpoint and rewrites one; the other is untouched.
    (local / "ckpt" / "002.h5").write_bytes(b"frame2")
    (local / "ckpt" / "001.h5").write_bytes(b"frame1-redone")
    outputs, counts = plan_lib.mirror_tree_hashed(local, volume, known=known)
    assert outputs == plan_lib.hash_tree(local) == plan_lib.hash_tree(volume)
    assert counts == {
        "copied": 2,
        "hashed_in_place": 0,
        "hashes_reused": 1,
        "deleted": 0,
        "partials_removed": 0,
    }


_PUSH_FIRST = st.lists(
    st.sampled_from(["a", "a/b", "c", "zz.h5", "a/x.json", "c/q.npz"]),
    max_size=3,
    unique=True,
)


@_TREE_SETTINGS
@given(old=_TREE, new=_TREE, first=_PUSH_FIRST, clean_exit=st.booleans())
def test_push_state_copies_first_paths_first_and_after_a_clean_exit_only_them(
    tmp_path: Path,
    old: dict[str, bytes],
    new: dict[str, bytes],
    first: list[str],
    clean_exit: bool,
) -> None:
    # Properties of the runner's push, from any prior destination state:
    # the receipt always lists the whole source tree as hash_tree does; the
    # copies follow push_order (the first paths' files, in their order,
    # before every other file); without copy_only the destination mirrors
    # the source; with it the destination holds every first-path file and
    # nothing that differs from the source, and the files it lacks are
    # exactly the ones reported as not mirrored, which verify_receipt names.
    root = _fresh(tmp_path)
    src, dst = root / "src", root / "dst"
    src.mkdir()
    dst.mkdir()
    _write_tree(src, old)
    plan_lib.mirror_tree(src, dst)
    _write_tree(src, new)
    copy_only = tuple(first) if clean_exit and first else None
    copied: list[str] = []
    real = plan_lib.copy_hashed

    def spy(source, target):
        copied.append(Path(source).relative_to(src).as_posix())
        return real(source, target)

    plan_lib.copy_hashed = spy
    try:
        outputs, counts, not_mirrored = plan_lib.push_state(
            src, dst, first=first, copy_only=copy_only
        )
    finally:
        plan_lib.copy_hashed = real
    assert outputs == plan_lib.hash_tree(src)
    order = plan_lib.push_order(plan_lib.tree_listing(src), first)
    assert sorted(order) == sorted(new) and len(order) == len(set(order))
    in_first = [
        any(plan_lib.under_state_path(rel, path) for path in first) for rel in order
    ]
    # Every first-path file comes before every other file.
    assert in_first == sorted(in_first, reverse=True)
    # And the first paths keep their order: the index in ``first`` of each
    # file's first matching path (len(first) for a file under none) never
    # decreases along the push, and the files of one index are sorted.
    ranks = [
        next(
            (
                index
                for index, path in enumerate(first)
                if plan_lib.under_state_path(rel, path)
            ),
            len(first),
        )
        for rel in order
    ]
    assert ranks == sorted(ranks)
    for rank in set(ranks):
        group = [rel for rel, r in zip(order, ranks, strict=True) if r == rank]
        assert group == sorted(group)
    assert copied == [rel for rel in order if rel in set(copied)]
    on_dst = _contents(dst)
    if copy_only is None:
        assert on_dst == new and not_mirrored == []
    else:
        assert all(new.get(rel) == payload for rel, payload in on_dst.items())
        assert all(
            on_dst.get(rel) == new[rel]
            for rel, flag in zip(order, in_first, strict=True)
            if flag
        )
        assert not_mirrored == sorted(set(new) - set(on_dst))
        assert counts["hashed_not_copied"] == len(not_mirrored)
    receipt = {
        "schema": plan_lib.RECEIPT_SCHEMA,
        "outputs": outputs,
        "outputs_not_mirrored": not_mirrored,
    }
    assert plan_lib.verify_receipt(receipt, dst, strict=True) == [
        f"missing: {item['path']} (outputs_not_mirrored: hashed in the container, "
        "never copied to the runs volume)"
        for item in outputs
        if item["path"] in not_mirrored
    ]


def test_push_copy_only_applies_to_a_clean_exit_of_a_resume_state_stage() -> None:
    resources = plan_lib.CHECK
    resumable = plan_lib.StageSpec(
        "run", resources, (), mirror_first=("out",), rest_is_resume_state=True
    )
    for returncode, stopped, expected in (
        (0, False, ("out",)),
        (0, True, None),
        (1, False, None),
        (-9, True, None),
    ):
        assert (
            plan_lib.push_copy_only(
                resumable, returncode=returncode, stopped_at_budget=stopped
            )
            == expected
        )
    ordered_only = plan_lib.StageSpec("run", resources, (), mirror_first=("out",))
    assert (
        plan_lib.push_copy_only(ordered_only, returncode=0, stopped_at_budget=False)
        is None
    )
    with pytest.raises(ValueError, match="needs mirror_first"):
        plan_lib.StageSpec("run", resources, (), rest_is_resume_state=True)
    with pytest.raises(ValueError, match="clean relative path"):
        plan_lib.StageSpec("run", resources, (), mirror_first=("../out",))


# --------------------------------------------------------------------------- #
# The run path end to end, against local directories                          #
# --------------------------------------------------------------------------- #


@pytest.fixture
def fake_runner(app, tmp_path: Path, monkeypatch):
    """The app with its mounts, clone and venv pointed at local directories."""

    return install_fake_runner(app, tmp_path, monkeypatch)


def _new_container(tmp_path: Path) -> None:
    """A new attempt starts on an empty work disk, in a later second."""

    shutil.rmtree(tmp_path / "work")
    (tmp_path / "work").mkdir()
    time.sleep(1.1)  # receipts are named to the second


def _records(tmp_path: Path) -> list[dict]:
    attempts = tmp_path / "runs" / "runs" / "fake-run" / "attempts"
    return [json.loads(path.read_text()) for path in sorted(attempts.glob("*.json"))]


def test_a_stage_runs_resumes_and_refuses_tampered_state_end_to_end(
    fake_runner, tmp_path: Path
) -> None:
    app = fake_runner(_fake_tool())
    volume_state = tmp_path / "runs" / "runs" / "fake-run" / "state"

    first = app._run_stage(_fake_plan(max_wall_seconds=600))
    assert first["status"] == "COMPLETED"
    assert first["outputs"] == plan_lib.hash_tree(volume_state)
    assert (
        plan_lib.verify_receipt(
            first, volume_state, strict=True, require_completed=True
        )
        == []
    )
    assert [item["path"] for item in first["outputs"]][:1] == ["ckpt/step1.bin"]
    assert first["runner"]["state_pulled"]["copied"] == 0
    assert first["runner"]["state_pushed"]["copied"] == len(first["outputs"]) == 3
    budget = first["runner"]["tool_budget"]
    assert (budget["seconds"], budget["limited_by"]) == (600, "max_wall_seconds")

    # A second attempt of the run pulls the state, hashed and verified in
    # one pass, resumes, and re-reads nothing it did not change.
    _new_container(tmp_path)
    second = app._run_stage(_fake_plan(max_wall_seconds=600))
    assert second["status"] == "COMPLETED"
    assert (
        second["prior_state_verified_against"]
        == first["receipt_path"].rsplit("/", 1)[1]
    )
    assert second["runner"]["state_pulled"]["copied"] == 3
    pushed = second["runner"]["state_pushed"]
    # The new log and the rewritten output are copied; the checkpoint and
    # the first log keep the digests the pull verified.
    assert (pushed["copied"], pushed["hashes_reused"], pushed["hashed_in_place"]) == (
        2,
        2,
        0,
    )
    assert second["outputs"] == plan_lib.hash_tree(volume_state)
    assert (volume_state / "out" / "result.txt").read_text() == "resumed=True\n"

    # State on the volume that its latest receipt does not list is refused
    # before anything uses it.
    (volume_state / "ckpt" / "step1.bin").write_bytes(b"x" * len(_FAKE_PAYLOAD * 3))
    _new_container(tmp_path)
    with pytest.raises(plan_lib.PlanError, match="not what its latest receipt lists"):
        app._run_stage(_fake_plan(max_wall_seconds=600))
    outcomes = [(item["outcome"], item["finished"]) for item in _records(tmp_path)]
    assert outcomes == [("receipt", True), ("receipt", True), ("error", False)]


def test_a_second_launch_while_the_first_fetches_its_branch_is_refused(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    # Issue #2363: two launches of one run, seconds apart. The first is held
    # in its branch check; the second must find the first's record at its
    # lock, see it move while it waits, and refuse.
    app = fake_runner(_fake_tool())
    # Records round last_seen_epoch to 0.1 s, so the first's record moves
    # several times during the second's wait.
    monkeypatch.setattr(plan_lib, "ATTEMPT_HEARTBEAT_SECONDS", 0.05)
    monkeypatch.setattr(plan_lib, "ATTEMPT_RECHECK_SECONDS", 0.5)
    passing_git_state = app._git_state
    first_is_fetching = threading.Event()
    second_has_ended = threading.Event()

    def git_state_held_on_the_first_call(plan):
        if not first_is_fetching.is_set():
            first_is_fetching.set()
            second_has_ended.wait(timeout=30)
        return passing_git_state(plan)

    monkeypatch.setattr(app, "_git_state", git_state_held_on_the_first_call)
    first_outcome: dict[str, object] = {}

    def launch_first() -> None:
        try:
            first_outcome["receipt"] = app._run_stage(_fake_plan(max_wall_seconds=600))
        except BaseException as error:  # noqa: BLE001 - checked below
            first_outcome["error"] = error

    first_launch = threading.Thread(target=launch_first, daemon=True)
    first_launch.start()
    second_outcome: dict[str, object] = {}
    try:
        assert first_is_fetching.wait(timeout=30)
        try:
            second_outcome["receipt"] = app._run_stage(_fake_plan(max_wall_seconds=600))
        except plan_lib.PlanError as error:
            second_outcome["error"] = error
    finally:
        # The first goes on at once, and ends before monkeypatch puts the
        # real functions back.
        second_has_ended.set()
        first_launch.join(timeout=60)

    assert not first_launch.is_alive()
    assert "receipt" not in second_outcome
    assert "has a running attempt" in str(second_outcome["error"])
    assert "error" not in first_outcome
    receipt = first_outcome["receipt"]
    assert receipt["status"] == "COMPLETED"
    assert receipt["prior_unfinished_attempts"] == []
    receipts = tmp_path / "runs" / "runs" / "fake-run" / "receipts"
    assert len(list(receipts.glob("*.json"))) == 1
    first_record, second_record = _records(tmp_path)
    assert first_record["attempt_id"] == receipt["attempt_id"]
    assert (first_record["outcome"], first_record["finished"]) == ("receipt", True)
    assert (second_record["outcome"], second_record["finished"]) == ("refused", True)
    assert "has a running attempt" in second_record["note"]


def test_an_attempt_is_not_charged_for_a_later_one(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    # An unfinished record of the same plan that sorts after any attempt the
    # runner makes (its IDs are the container's start time): a later launch
    # in its branch check or its wait at the lock.
    app = fake_runner(_fake_tool())
    # Costs are rounded to cents; at the list price the stand-in's 2 cores
    # and 8 GiB cost under a cent for 100 s, so a core-second costs a dollar
    # here, and the later record's 100 s would add $200.
    monkeypatch.setattr(plan_lib, "CPU_USD_PER_CORE_SECOND", 1.0)
    data = _fake_plan(max_wall_seconds=600)
    later_attempt_id = "29991231T000000000000Z"
    now = time.time()
    later = plan_lib.attempt_record(
        plan_lib.parse_plan(data),
        plan_lib.plan_digest(data),
        attempt_id=later_attempt_id,
        started_epoch=now - 100,
        last_seen_epoch=now,
    )
    assert (later["elapsed_seconds"], later["outcome"]) == (100.0, None)
    attempts = tmp_path / "runs" / "runs" / "fake-run" / "attempts"
    attempts.mkdir(parents=True)
    (attempts / f"run-{later_attempt_id}.json").write_text(json.dumps(later))

    receipt = app._run_stage(data)
    assert receipt["status"] == "COMPLETED"
    assert receipt["prior_unfinished_attempts"] == []
    assert receipt["budget_seconds_this_attempt"] == 600
    budget = receipt["runner"]["tool_budget"]
    assert (budget["plan_remaining_seconds"], budget["seconds"]) == (600, 600)
    assert (
        receipt["estimated_usd_all_attempts_at_list_price"]
        == receipt["estimated_usd_container_at_list_price"]
    )


def test_the_container_deadline_stops_a_tool_before_the_class_timeout(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    # No max_wall_seconds, a class timeout of 8 s and a 5 s reserve: the
    # tool (which would sleep 60 s) is stopped about 3 s in, and the state
    # is still mirrored with a receipt inside the timeout.
    monkeypatch.setattr(plan_lib, "MIN_ATTEMPT_SECONDS", 1)
    app = fake_runner(_fake_tool(timeout_s=8, overhead=5))
    started = time.monotonic()
    receipt = app._run_stage(_fake_plan(env={"MICROCOSM_FAKE_SLEEP": "60"}))
    assert time.monotonic() - started < 8
    assert (receipt["status"], receipt["stopped_at_budget"]) == ("FAILED", True)
    assert receipt["budget_seconds_this_attempt"] is None
    budget = receipt["runner"]["tool_budget"]
    assert budget["limited_by"] == "container_timeout"
    assert budget["seconds"] == budget["container_seconds"] <= 3
    volume_state = tmp_path / "runs" / "runs" / "fake-run" / "state"
    assert receipt["outputs"] == plan_lib.hash_tree(volume_state)


def test_a_container_left_without_tool_time_refuses_to_start_the_tool(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(plan_lib, "MIN_ATTEMPT_SECONDS", 1)
    app = fake_runner(_fake_tool(timeout_s=8, overhead=8))
    with pytest.raises(plan_lib.PlanError, match="of tool time is left"):
        app._run_stage(_fake_plan())
    ((outcome, finished),) = [
        (item["outcome"], item["finished"]) for item in _records(tmp_path)
    ]
    assert (outcome, finished) == ("error", False)
    assert not (tmp_path / "runs" / "runs" / "fake-run" / "receipts").exists()


def test_a_clean_exit_pushes_only_the_stage_s_first_paths_end_to_end(
    fake_runner, tmp_path: Path
) -> None:
    # A stage whose other state only serves a resume (the base's frame
    # checkpoints): after a clean exit the checkpoint is hashed into the
    # receipt but not copied, the output and the log are on the volume and
    # verify, and the finished run cannot be resumed.
    app = fake_runner(
        _fake_tool(mirror_first=("out", "logs"), rest_is_resume_state=True)
    )
    volume_state = tmp_path / "runs" / "runs" / "fake-run" / "state"
    receipt = app._run_stage(_fake_plan(max_wall_seconds=600))
    assert (receipt["status"], receipt["stopped_at_budget"]) == ("COMPLETED", False)
    assert receipt["outputs_not_mirrored"] == ["ckpt/step1.bin"]
    listed = {item["path"]: item for item in receipt["outputs"]}
    assert listed["ckpt/step1.bin"]["sha256"] == (
        hashlib.sha256(_FAKE_PAYLOAD * 3).hexdigest()
    )
    assert not (volume_state / "ckpt").exists()
    pushed = receipt["runner"]["state_pushed"]
    assert (pushed["copied"], pushed["hashed_not_copied"]) == (2, 1)
    for prefix in ("out", "logs"):
        assert (
            plan_lib.verify_receipt(
                receipt,
                volume_state,
                prefix=prefix,
                strict=True,
                require_completed=True,
            )
            == []
        )
    assert plan_lib.verify_receipt(receipt, volume_state, strict=True) == [
        "missing: ckpt/step1.bin (outputs_not_mirrored: hashed in the container, "
        "never copied to the runs volume)"
    ]
    _new_container(tmp_path)
    with pytest.raises(
        plan_lib.PlanError, match="that receipt kept outputs off the volume"
    ):
        app._run_stage(_fake_plan(max_wall_seconds=600))


def test_a_stopped_stage_pushes_its_whole_state_first_paths_first(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    # Stopped at the container deadline, the same stage copies everything
    # (the next attempt resumes from it), the output and log first.
    monkeypatch.setattr(plan_lib, "MIN_ATTEMPT_SECONDS", 1)
    app = fake_runner(
        _fake_tool(
            timeout_s=8,
            overhead=5,
            mirror_first=("out", "logs"),
            rest_is_resume_state=True,
        )
    )
    work_state = tmp_path / "work" / "state"
    copied: list[str] = []
    real = plan_lib.copy_hashed

    def spy(source, target):
        copied.append(Path(source).relative_to(work_state).as_posix())
        return real(source, target)

    monkeypatch.setattr(plan_lib, "copy_hashed", spy)
    receipt = app._run_stage(_fake_plan(env={"MICROCOSM_FAKE_SLEEP": "60"}))
    assert (receipt["status"], receipt["stopped_at_budget"]) == ("FAILED", True)
    assert receipt["outputs_not_mirrored"] == []
    assert len(copied) == 3
    assert copied[0] == "out/result.txt"
    assert copied[1].startswith("logs/")
    assert copied[2] == "ckpt/step1.bin"
    volume_state = tmp_path / "runs" / "runs" / "fake-run" / "state"
    assert receipt["outputs"] == plan_lib.hash_tree(volume_state)


# A stand-in tool that finishes at once but leaves a process holding its
# output open for a few seconds. With ``own_session`` that process is outside
# the tool's process group, like the emitter a build starts (the interface
# starts it with ``start_new_session=True`` and no ``stderr=``, so it holds
# the tool's output while it delivers its last events). Without it, the
# process stays in the tool's group, like a child stage its parent left.
_HOLDER_TOOL = """\
import pathlib, subprocess, sys
state = pathlib.Path(sys.argv[1])
(state / "out").mkdir(parents=True, exist_ok=True)
(state / "out" / "result.txt").write_text("done\\n")
hold = "import sys, time; time.sleep(float(sys.argv[1]))"
subprocess.Popen(
    [sys.executable, "-c", hold, sys.argv[2]],
    start_new_session=sys.argv[3] == "own_session",
)
print("tool done", flush=True)
"""


def _holder_tool(hold_seconds: float, placement: str) -> plan_lib.ToolSpec:
    return dataclasses.replace(
        _fake_tool(timeout_s=8, overhead=5),
        argv_builder=lambda plan, paths, state: [
            "-c",
            _HOLDER_TOOL,
            state,
            str(hold_seconds),
            placement,
        ],
    )


def test_a_tool_that_exits_before_its_budget_is_not_stopped_while_its_emitter_holds_its_output(
    fake_runner, tmp_path: Path, monkeypatch, capsys
) -> None:
    # The tool exits 0 at once; a process in its own session (the emitter's
    # place) holds the output past the tool's budget of about 3 s. The runner
    # waits for the output to end, so the emitter can deliver, but the stage
    # finished before its budget and is not recorded as stopped at it.
    monkeypatch.setattr(plan_lib, "MIN_ATTEMPT_SECONDS", 1)
    app = fake_runner(_holder_tool(5, "own_session"))
    started = time.monotonic()
    receipt = app._run_stage(_fake_plan())
    assert time.monotonic() - started >= 4.5
    assert receipt["runner"]["tool_budget"]["seconds"] <= 3
    assert (receipt["status"], receipt["stopped_at_budget"], receipt["returncode"]) == (
        "COMPLETED",
        False,
        0,
    )
    assert "BUDGET: stopping the tool" not in capsys.readouterr().out


def test_a_tool_that_exits_but_leaves_its_group_running_is_still_stopped_at_its_budget(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    # A process left in the tool's group (a child stage whose parent died)
    # would hold the output until it finished: the budget still stops it.
    monkeypatch.setattr(plan_lib, "MIN_ATTEMPT_SECONDS", 1)
    app = fake_runner(_holder_tool(60, "tool_group"))
    started = time.monotonic()
    receipt = app._run_stage(_fake_plan())
    assert time.monotonic() - started < 8
    assert (receipt["status"], receipt["stopped_at_budget"]) == ("FAILED", True)


# --------------------------------------------------------------------------- #
# The hash seed and the disk floor, through the app                           #
# --------------------------------------------------------------------------- #

# A stand-in tool that records the hash seed its environment gives it.
_SEED_TOOL = """\
import json, os, pathlib, sys
state = pathlib.Path(sys.argv[1])
(state / "out").mkdir(parents=True, exist_ok=True)
(state / "out" / "seed.json").write_text(
    json.dumps({"PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")})
)
"""


def _seed_tool(**stage: object) -> plan_lib.ToolSpec:
    return dataclasses.replace(
        _fake_tool(**stage),
        argv_builder=lambda plan, paths, state: ["-c", _SEED_TOOL, state],
    )


def test_the_container_s_hash_seed_is_neutralized_end_to_end(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    # The container sets a probe seed; the tool runs without it, and the
    # receipt says so.
    monkeypatch.setenv("PYTHONHASHSEED", _PROBE_SEED)
    app = fake_runner(_seed_tool())
    receipt = app._run_stage(_fake_plan(max_wall_seconds=600))
    assert receipt["status"] == "COMPLETED"
    volume_state = tmp_path / "runs" / "runs" / "fake-run" / "state"
    seen = json.loads((volume_state / "out" / "seed.json").read_text())
    assert seen == {"PYTHONHASHSEED": None}
    assert receipt["runner"]["python_hash_seed"] == {
        "container": _PROBE_SEED,
        "passed_to_tool": None,
        "stages_run_with": None,  # the stand-in sets no default of its own
    }
    assert "PYTHONHASHSEED" in receipt["runner"]["tool_env_removed"]


def test_a_forced_hash_seed_is_refused_before_anything_is_staged(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    app = fake_runner(_seed_tool())
    real = plan_lib.tool_environment

    def forced(base, plan_env, **options):
        env, removed = real(base, plan_env, **options)
        return {**env, "PYTHONHASHSEED": _PROBE_SEED}, removed

    monkeypatch.setattr(plan_lib, "tool_environment", forced)
    with pytest.raises(app._Refusal, match=f"PYTHONHASHSEED='{_PROBE_SEED}'"):
        app._run_stage(_fake_plan(max_wall_seconds=600))
    ((outcome, finished),) = [
        (item["outcome"], item["finished"]) for item in _records(tmp_path)
    ]
    # A refusal: finished and not charged; nothing pulled, staged or run.
    assert (outcome, finished) == ("refused", True)
    assert not (tmp_path / "work" / "inputs").exists()
    assert not (tmp_path / "work" / "state").exists()
    run_dir = tmp_path / "runs" / "runs" / "fake-run"
    assert not (run_dir / "state").exists() and not (run_dir / "receipts").exists()


def test_check_stage_fails_when_the_run_would_refuse(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    # The check must not say OK for a stage whose paid run would refuse:
    # a work disk below the stage's floor, or a forced hash seed.
    app = fake_runner(_seed_tool(min_free_disk_gib=70))
    # The check reads the clone's tree-file rows too; the stand-in has none.
    clone = app._git_state(None)
    monkeypatch.setattr(app, "_git_state", lambda plan: {**clone, "tree_files": []})
    usage = collections.namedtuple("usage", "total used free")
    free = {"gib": 20}
    monkeypatch.setattr(
        app.shutil,
        "disk_usage",
        lambda _path: usage(512 * 1024**3, 0, free["gib"] * 1024**3),
    )
    monkeypatch.setenv("PYTHONHASHSEED", _PROBE_SEED)
    report = app.check_stage(_fake_plan())
    assert report["work_disk"]["would_refuse"].endswith("needs 70 GiB")
    assert report["ok"] is False
    (disk,) = [item for item in report["problems"] if item.startswith("work disk:")]
    assert "20.0 GiB free" in disk and "check container" in disk
    # The container's seed is withheld, so it is recorded, not a problem.
    assert report["python_hash_seed"]["container"] == _PROBE_SEED
    assert report["python_hash_seed"]["passed_to_tool"] is None
    assert not [item for item in report["problems"] if "PYTHONHASHSEED" in item]

    free["gib"] = 70
    report = app.check_stage(_fake_plan())
    assert report["work_disk"]["would_refuse"] is None
    assert not [item for item in report["problems"] if item.startswith("work disk")]

    real = plan_lib.tool_environment
    monkeypatch.setattr(
        plan_lib,
        "tool_environment",
        lambda base, plan_env, **options: (
            {**real(base, plan_env, **options)[0], "PYTHONHASHSEED": _PROBE_SEED},
            [],
        ),
    )
    report = app.check_stage(_fake_plan())
    assert report["ok"] is False
    assert [item for item in report["problems"] if "PYTHONHASHSEED" in item]


# --------------------------------------------------------------------------- #
# Telemetry: the collector token a launched stage's emitter uses              #
# --------------------------------------------------------------------------- #

#: The variables microcosm-emitter 0.11.0 and later read a given token from.
COLLECTOR_TOKEN_NAMES = (
    "MICROCOSM_COLLECTOR_TOKEN",
    "MICROCOSM_COLLECTOR_TOKEN_EXPIRES_AT",
    "MICROCOSM_COLLECTOR_ORIGIN",
)
#: A made-up token that a stand-in workstation emitter hands the launch.
LAUNCH_TOKEN = "launch-dummy-token-not-a-credential"


@pytest.mark.parametrize("key", [*COLLECTOR_TOKEN_NAMES, *RUNNER_TOKEN_SECRET])
def test_a_plan_may_not_set_the_collector_token_variables(key: str) -> None:
    # Only the runner's per-launch secret supplies them; an origin alone, which
    # a plan could set before, makes the emitter exit at start.
    with pytest.raises(plan_lib.PlanError, match="only the runner's per-launch"):
        plan_lib.parse_plan(_plan_data(env={key: "x"}))
    with pytest.raises(plan_lib.PlanError, match="may not be passed"):
        plan_lib.tool_environment({}, {key: "x"})


@pytest.mark.parametrize("value", ["1", "", "true", "2", " 0", "no"])
def test_a_plan_may_set_the_telemetry_requirement_only_to_0(value: str) -> None:
    # The runner sets 1; a plan may only opt out. Any other value is refused
    # when the plan is loaded: in the build it would raise only after the
    # runner had staged the inputs.
    with pytest.raises(
        plan_lib.PlanError, match="MICROCOSM_TELEMETRY_REQUIRED may only be 0"
    ) as refused:
        plan_lib.parse_plan(_plan_data(env={"MICROCOSM_TELEMETRY_REQUIRED": value}))
    assert "outside PolicyEngine" in str(refused.value)
    with pytest.raises(plan_lib.PlanError, match="may only be 0"):
        plan_lib.tool_environment({}, {"MICROCOSM_TELEMETRY_REQUIRED": value})
    env = {"MICROCOSM_TELEMETRY_REQUIRED": "0"}
    assert dict(plan_lib.parse_plan(_plan_data(env=env)).env) == env


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "-1",
        "+4",
        " 3 ",
        "4.0",
        "four",
        pytest.param("9" * 5000, id="longer_than_int_parses"),
    ],
)
def test_a_plan_s_thread_setting_must_be_a_positive_whole_number(value: str) -> None:
    # The base tool's check step loads it without running its start-up step,
    # so a bad value would otherwise stop the run only after the runner had
    # staged the inputs.
    with pytest.raises(plan_lib.PlanError, match="MICROCOSM_THREADS"):
        plan_lib.parse_plan(_plan_data(env={"MICROCOSM_THREADS": value}))
    env = {"MICROCOSM_THREADS": "4"}
    assert dict(plan_lib.parse_plan(_plan_data(env=env)).env) == env


def test_the_tool_gets_the_collector_token_only_from_the_runner_s_secret() -> None:
    assert dict(plan_lib.RUNNER_TOKEN_SECRET_ENV) == dict(
        zip(RUNNER_TOKEN_SECRET, COLLECTOR_TOKEN_NAMES, strict=True)
    )
    base = {
        "PATH": "/usr/bin",
        "HF_TOKEN": "hf_secret",
        **RUNNER_TOKEN_SECRET,
        # The same names from anywhere else (another attached secret, say).
        "MICROCOSM_COLLECTOR_TOKEN": "elsewhere-token",
        "MICROCOSM_COLLECTOR_TOKEN_EXPIRES_AT": "2030-01-01T00:00:00+00:00",
        "MICROCOSM_COLLECTOR_ORIGIN": "https://elsewhere.invalid",
    }
    env, removed = plan_lib.tool_environment(base, {})
    assert env["MICROCOSM_COLLECTOR_TOKEN"] == DUMMY_COLLECTOR_TOKEN
    assert env["MICROCOSM_COLLECTOR_TOKEN_EXPIRES_AT"] == TEST_TOKEN_EXPIRES_AT
    assert env["MICROCOSM_COLLECTOR_ORIGIN"] == TEST_COLLECTOR_ORIGIN
    assert env["MICROCOSM_TELEMETRY_REQUIRED"] == "1"
    assert not set(RUNNER_TOKEN_SECRET) & set(env)
    assert "HF_TOKEN" not in env
    assert set(removed) == {"HF_TOKEN", *RUNNER_TOKEN_SECRET, *COLLECTOR_TOKEN_NAMES}
    assert "elsewhere-token" not in env.values()


def test_without_the_runner_s_whole_secret_the_tool_gets_no_collector_token() -> None:
    partial = dict(RUNNER_TOKEN_SECRET)
    del partial["MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT"]
    for base in (
        {"PATH": "/usr/bin"},
        {"PATH": "/usr/bin", **partial},
        {"PATH": "/usr/bin", "MICROCOSM_COLLECTOR_ORIGIN": "https://x.invalid"},
    ):
        env, _ = plan_lib.tool_environment(base, {})
        assert not set(COLLECTOR_TOKEN_NAMES) & set(env)
        assert env["MICROCOSM_TELEMETRY_REQUIRED"] == "1"


def test_a_plan_that_opts_out_runs_its_tool_without_a_collector_token() -> None:
    env, _ = plan_lib.tool_environment(
        {"PATH": "/usr/bin", **RUNNER_TOKEN_SECRET},
        {"MICROCOSM_TELEMETRY_REQUIRED": "0"},
    )
    assert env["MICROCOSM_TELEMETRY_REQUIRED"] == "0"
    assert not set(COLLECTOR_TOKEN_NAMES) & set(env)


#: The variables a build program reads for its telemetry run
#: (``microcosm.build.program_telemetry``); the runner and the programs set
#: them, a plan never does.
TELEMETRY_RUN_NAMES = ("MICROCOSM_TELEMETRY_RUN_ID", "MICROCOSM_TELEMETRY_PARENT_PID")


def test_each_stage_reports_under_the_plan_s_run_and_its_stage() -> None:
    from microcosm.build import program_telemetry

    assert plan_lib.TELEMETRY_RUN_ID_ENV == program_telemetry.TELEMETRY_RUN_ID_VARIABLE
    assert (
        plan_lib.TELEMETRY_PARENT_PID_ENV
        == program_telemetry.TELEMETRY_PARENT_PID_VARIABLE
    )
    plan = plan_lib.parse_plan(_plan_data(stage="calibrate"))
    run_id = plan_lib.telemetry_run_id(plan)
    assert run_id == "acs-local-20260923.calibrate"
    # The program names the plan's run as the telemetry run's candidate.
    assert program_telemetry.telemetry_run_identity(
        "us_acs_local_release", environ={"MICROCOSM_TELEMETRY_RUN_ID": run_id}
    ) == (run_id, "acs-local-20260923")
    # Only from the runner: a value anywhere else in the container is removed.
    env, removed = plan_lib.tool_environment(
        {"PATH": "/usr/bin", "MICROCOSM_TELEMETRY_RUN_ID": "elsewhere.run"},
        {},
        telemetry_run_id=run_id,
    )
    assert env["MICROCOSM_TELEMETRY_RUN_ID"] == run_id
    assert removed == ["MICROCOSM_TELEMETRY_RUN_ID"]


def test_every_registered_stage_s_telemetry_run_id_is_one_the_collector_accepts() -> (
    None
):
    from microcosm.build import program_telemetry

    longest_run_id = "r" * 80
    for tool in plan_lib.TOOLS.values():
        for stage in tool.stages:
            assert "." not in stage, (tool.name, stage)
            data = _plan_data(stage="materialize", run_id=longest_run_id)
            plan = dataclasses.replace(
                plan_lib.parse_plan(data), tool=tool, stage=stage
            )
            run_id = plan_lib.telemetry_run_id(plan)
            assert program_telemetry.telemetry_run_identity(
                "pipeline", environ={"MICROCOSM_TELEMETRY_RUN_ID": run_id}
            ) == (run_id, longest_run_id)


def test_the_runner_removes_the_telemetry_run_variables_from_the_container() -> None:
    base = {
        "PATH": "/usr/bin",
        "MICROCOSM_TELEMETRY_RUN_ID": "elsewhere.run",
        "MICROCOSM_TELEMETRY_PARENT_PID": "1",
    }
    env, removed = plan_lib.tool_environment(base, {})
    # Without a run ID from the runner the tool makes its own; a parent ID
    # from the container would make a build program start no emitter.
    assert not set(TELEMETRY_RUN_NAMES) & set(env)
    assert removed == sorted(TELEMETRY_RUN_NAMES)
    env, removed = plan_lib.tool_environment(base, {}, telemetry_run_id="plan.run")
    assert env["MICROCOSM_TELEMETRY_RUN_ID"] == "plan.run"
    assert "MICROCOSM_TELEMETRY_PARENT_PID" not in env
    assert removed == sorted(TELEMETRY_RUN_NAMES)


def test_the_check_probes_the_tool_in_the_environment_with_its_telemetry_run(
    fake_runner, monkeypatch
) -> None:
    app = fake_runner(_seed_tool())
    clone = app._git_state(None)
    monkeypatch.setattr(app, "_git_state", lambda plan: {**clone, "tree_files": []})
    real = plan_lib.tool_environment
    seen: list[str | None] = []

    def spy(base, plan_env, **options):
        env, removed = real(base, plan_env, **options)
        seen.append(env.get("MICROCOSM_TELEMETRY_RUN_ID"))
        return env, removed

    monkeypatch.setattr(plan_lib, "tool_environment", spy)
    app.check_stage(_fake_plan())
    assert seen == ["fake-run.run"]


@pytest.mark.parametrize("key", TELEMETRY_RUN_NAMES)
def test_a_plan_may_not_choose_the_stage_s_telemetry_run(key: str) -> None:
    with pytest.raises(plan_lib.PlanError, match="the runner and the build") as refused:
        plan_lib.parse_plan(_plan_data(env={key: "chosen-by-the-plan"}))
    assert key in str(refused.value)
    with pytest.raises(plan_lib.PlanError, match="may not be passed"):
        plan_lib.tool_environment({}, {key: "chosen-by-the-plan"})


def test_a_plan_may_not_name_its_container_s_resource_request() -> None:
    with pytest.raises(plan_lib.PlanError, match="resource class") as refused:
        plan_lib.parse_plan(_plan_data(env={"MICROCOSM_MODAL_RESOURCES": "{}"}))
    assert "MICROCOSM_MODAL_RESOURCES" in str(refused.value)


def test_the_check_probes_the_tool_with_its_resource_request(
    fake_runner, monkeypatch
) -> None:
    app = fake_runner(_seed_tool())
    clone = app._git_state(None)
    monkeypatch.setattr(app, "_git_state", lambda plan: {**clone, "tree_files": []})
    real = plan_lib.tool_environment
    seen: list[str | None] = []

    def spy(base, plan_env, **options):
        env, removed = real(base, plan_env, **options)
        seen.append(env.get("MICROCOSM_MODAL_RESOURCES"))
        return env, removed

    monkeypatch.setattr(plan_lib, "tool_environment", spy)
    data = _fake_plan()
    app.check_stage(data)
    resources = plan_lib.parse_plan(data).resources
    request = {
        "class": resources.name,
        "cpu": resources.cpu,
        "cpu_limit": resources.cpu_limit,
        "memory_mib": resources.memory_mib,
    }
    assert seen
    assert [json.loads(value or "null") for value in seen] == [request] * len(seen)


def test_the_image_emitter_s_version_runs_without_credentials_or_the_token(
    monkeypatch, tmp_path: Path
) -> None:
    app = load_app(monkeypatch, real_emitter_version=True)
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("MICROCOSM_COLLECTOR_ORIGIN", "https://elsewhere.invalid")
    calls = []

    def run(argv, **options):
        calls.append((argv, options))
        return SimpleNamespace(
            returncode=0, stdout=json.dumps(RECORDED_EMITTER_VERSION), stderr=""
        )

    monkeypatch.setattr(app.subprocess, "run", run)
    assert app._emitter_version() == RECORDED_EMITTER_VERSION
    ((argv, options),) = calls
    assert argv == [plan_lib.IMAGE_EMITTER_COMMAND, "version"]
    env = options["env"]
    assert env["PATH"] == os.environ["PATH"]
    assert not {"HF_TOKEN", *RUNNER_TOKEN_SECRET, *COLLECTOR_TOKEN_NAMES} & set(env)


# The launch, on the operator's machine ------------------------------------- #


def _token_answer(lifetime_seconds: int, **overrides: object) -> str:
    """What ``microcosm-emitter telemetry-token`` prints for that lifetime."""

    expires = datetime.fromtimestamp(time.time() + lifetime_seconds, UTC)
    answer = {
        "access_token": LAUNCH_TOKEN,
        "expires_at": expires.isoformat(timespec="seconds"),
        "collector_origin": TEST_COLLECTOR_ORIGIN,
        **overrides,
    }
    return json.dumps(answer)


def _install_workstation_emitter(
    monkeypatch, directory: Path, answer: str = "", exit_code: int = 0
) -> Path:
    """A stand-in for the operator's ``microcosm-emitter``.

    Named in ``MICROCOSM_EMITTER_COMMAND``, it writes its arguments, one per
    line, to the returned file, prints ``answer`` on standard output and a
    line on standard error, and exits ``exit_code``.
    """

    directory.mkdir()
    (directory / "answer").write_text(answer)
    arguments = directory / "arguments"
    command = directory / "microcosm-emitter"
    command.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > '{arguments}'\n"
        f"cat '{directory / 'answer'}'\n"
        "echo 'the stand-in emitter says why' >&2\n"
        f"exit {exit_code}\n"
    )
    command.chmod(0o755)
    monkeypatch.setenv("MICROCOSM_EMITTER_COMMAND", str(command))
    return arguments


def test_the_launch_asks_for_a_token_for_the_class_timeout_plus_an_hour(
    monkeypatch, tmp_path: Path
) -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    lifetime = plan.resources.timeout_s + 3600
    assert plan_lib.telemetry_token_lifetime_seconds(plan) == lifetime
    assert plan_lib.summarize(plan)["telemetry"] == {
        "required": True,
        "collector_token_lifetime_seconds": lifetime,
        "image_emitter_collector_origin": None,
        "collector_token": None,
        "token_needed_until": None,
        "undelivered_events": None,
    }
    arguments = _install_workstation_emitter(
        monkeypatch, tmp_path / "bin", _token_answer(lifetime + 5)
    )

    token = plan_lib.request_telemetry_token(plan, os.environ)

    assert arguments.read_text().split() == [
        "telemetry-token",
        "--lifetime-seconds",
        str(lifetime),
    ]
    assert token is not None
    assert token.access_token == LAUNCH_TOKEN
    assert token.origin == TEST_COLLECTOR_ORIGIN
    assert token.secret_values() == {
        "MICROCOSM_MODAL_TELEMETRY_TOKEN": LAUNCH_TOKEN,
        "MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT": token.expires_at,
        "MICROCOSM_MODAL_TELEMETRY_ORIGIN": TEST_COLLECTOR_ORIGIN,
    }
    assert token.record() == {
        "expires_at": token.expires_at,
        "origin": TEST_COLLECTOR_ORIGIN,
    }
    assert LAUNCH_TOKEN not in repr(token)


@pytest.mark.parametrize(
    ("exit_code", "meaning"),
    [
        (2, "0.11.0 or later"),
        (3, "no Hugging Face login"),
        (4, "refused the Hugging Face login"),
        (5, "could not be reached"),
        (6, "does not accept a token lifetime"),
        (7, "failed unexpectedly"),
        (1, "exited 1"),
    ],
)
def test_the_launch_refuses_on_every_failing_exit_code(
    monkeypatch, tmp_path: Path, exit_code: int, meaning: str
) -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    lifetime = plan_lib.telemetry_token_lifetime_seconds(plan)
    # Even with a usable answer on standard output.
    _install_workstation_emitter(
        monkeypatch, tmp_path / "bin", _token_answer(lifetime + 5), exit_code
    )
    with pytest.raises(plan_lib.PlanError) as refused:
        plan_lib.request_telemetry_token(plan, os.environ)
    message = str(refused.value)
    assert meaning in message
    assert "MICROCOSM_TELEMETRY_REQUIRED=0" in message
    assert "outside PolicyEngine" in message
    assert LAUNCH_TOKEN not in message


def test_the_launch_refuses_a_token_shorter_than_it_asked_for(
    monkeypatch, tmp_path: Path
) -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    lifetime = plan_lib.telemetry_token_lifetime_seconds(plan)
    _install_workstation_emitter(
        monkeypatch, tmp_path / "bin", _token_answer(lifetime - 60)
    )
    with pytest.raises(plan_lib.PlanError, match="shorter") as refused:
        plan_lib.request_telemetry_token(plan, os.environ)
    assert LAUNCH_TOKEN not in str(refused.value)


@pytest.mark.parametrize(
    "answer",
    [
        "not JSON",
        json.dumps(["a", "list"]),
        _token_answer(7200, access_token=None),
        _token_answer(7200, access_token="has a space"),
        _token_answer(7200, expires_at="2099-01-01T00:00:00"),
        _token_answer(7200, expires_at="tomorrow"),
        _token_answer(7200, collector_origin="http://collector.invalid"),
        _token_answer(7200, collector_origin="https://collector.invalid/path"),
        _token_answer(7200, collector_origin=None),
    ],
    ids=[
        "not-json",
        "not-an-object",
        "no-token",
        "unsendable-token",
        "expiry-without-zone",
        "expiry-not-a-time",
        "origin-not-https",
        "origin-with-path",
        "no-origin",
    ],
)
def test_the_launch_refuses_an_unusable_token_answer(
    monkeypatch, tmp_path: Path, answer: str
) -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    _install_workstation_emitter(monkeypatch, tmp_path / "bin", answer)
    with pytest.raises(plan_lib.PlanError, match="unusable answer") as refused:
        plan_lib.request_telemetry_token(plan, os.environ)
    assert LAUNCH_TOKEN not in str(refused.value)
    assert "MICROCOSM_TELEMETRY_REQUIRED=0" in str(refused.value)
    assert "outside PolicyEngine" in str(refused.value)


def test_the_launch_needs_the_emitter_installed_on_this_machine(
    monkeypatch, tmp_path: Path
) -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    monkeypatch.setenv(
        "MICROCOSM_EMITTER_COMMAND", str(tmp_path / "missing" / "microcosm-emitter")
    )
    with pytest.raises(plan_lib.PlanError, match="uv tool install"):
        plan_lib.request_telemetry_token(plan, os.environ)


def test_a_plan_that_opts_out_asks_for_no_token(monkeypatch, tmp_path: Path) -> None:
    data = _smoke_plan_data()
    data["env"] = {"MICROCOSM_TELEMETRY_REQUIRED": "0"}
    plan = plan_lib.parse_plan(data)
    arguments = _install_workstation_emitter(
        monkeypatch, tmp_path / "bin", _token_answer(9000)
    )
    assert plan_lib.request_telemetry_token(plan, os.environ) is None
    assert not arguments.exists()
    assert plan_lib.summarize(plan)["telemetry"] == {
        "required": False,
        "collector_token_lifetime_seconds": None,
        "image_emitter_collector_origin": None,
        "collector_token": None,
        "token_needed_until": None,
        "undelivered_events": None,
    }


def _launch(app, monkeypatch, data: dict, *, run: bool = True, spawn: bool = True):
    """Run the app's local entrypoint on ``data``; return the stage's stub."""

    plan = plan_lib.parse_plan(data)
    monkeypatch.setattr(app, "_LOADED", (data, plan))
    runner = MagicMock(name="stage function")
    runner.spawn.return_value.object_id = "fc-launched"
    runner.with_options.return_value.spawn.return_value.object_id = "fc-launched"
    monkeypatch.setitem(app.RUNNERS, (plan.resources.name, plan.nonpreemptible), runner)
    app.main(run=run, spawn=spawn)
    return runner


def test_a_run_launch_attaches_a_secret_made_for_it_and_keeps_the_plan_unchanged(
    app, monkeypatch, tmp_path: Path, capsys
) -> None:
    modal = sys.modules["modal"]
    # On the operator's machine, with a Hugging Face secret named for inputs.
    modal.is_local.return_value = True
    monkeypatch.setenv("MICROCOSM_MODAL_HF_SECRET", "hub-secret-name")
    data = _smoke_plan_data()
    sent = copy.deepcopy(data)
    lifetime = plan_lib.telemetry_token_lifetime_seconds(plan_lib.parse_plan(data))
    _install_workstation_emitter(
        monkeypatch, tmp_path / "bin", _token_answer(lifetime + 5)
    )

    runner = _launch(app, monkeypatch, data)

    ((values,), _) = modal.Secret.from_dict.call_args
    assert set(values) == set(RUNNER_TOKEN_SECRET)
    assert values["MICROCOSM_MODAL_TELEMETRY_TOKEN"] == LAUNCH_TOKEN
    assert values["MICROCOSM_MODAL_TELEMETRY_ORIGIN"] == TEST_COLLECTOR_ORIGIN
    # with_options replaces a function's secrets, so the Hub secret goes too.
    runner.with_options.assert_called_once_with(
        secrets=[
            modal.Secret.from_name.return_value,
            modal.Secret.from_dict.return_value,
        ]
    )
    runner.with_options.return_value.spawn.assert_called_once_with(sent)
    runner.spawn.assert_not_called()
    assert data == sent
    printed = capsys.readouterr().out
    assert LAUNCH_TOKEN not in printed
    assert json.loads(printed)["collector_token"] == {
        "expires_at": values["MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT"],
        "origin": TEST_COLLECTOR_ORIGIN,
    }


def test_a_launch_that_cannot_get_a_token_launches_nothing(
    app, monkeypatch, tmp_path: Path
) -> None:
    _install_workstation_emitter(monkeypatch, tmp_path / "bin", "", exit_code=5)
    with pytest.raises(SystemExit, match="REFUSED to launch"):
        _launch(app, monkeypatch, _smoke_plan_data())
    runner = app.RUNNERS[("check", False)]
    runner.spawn.assert_not_called()
    runner.with_options.assert_not_called()


def test_an_opted_out_launch_and_a_check_ask_for_no_token(
    app, monkeypatch, tmp_path: Path, capsys
) -> None:
    arguments = _install_workstation_emitter(
        monkeypatch, tmp_path / "bin", _token_answer(9000)
    )
    data = _smoke_plan_data()
    data["env"] = {"MICROCOSM_TELEMETRY_REQUIRED": "0"}
    runner = _launch(app, monkeypatch, data)
    runner.with_options.assert_not_called()
    runner.spawn.assert_called_once_with(data)
    assert "outside PolicyEngine" in capsys.readouterr().err

    check = MagicMock(name="check_stage")
    check.remote.return_value = {"ok": True, "problems": []}
    monkeypatch.setattr(app, "check_stage", check)
    _launch(app, monkeypatch, _smoke_plan_data(), run=False, spawn=False)
    check.remote.assert_called_once()
    assert not arguments.exists()


# The container, before it stages anything ----------------------------------- #


def _telemetry_environment(**overrides: str) -> dict[str, str]:
    return {"PATH": "/usr/bin", **RUNNER_TOKEN_SECRET, **overrides}


def test_the_token_must_outlast_the_tool_s_kill_plus_the_emitter_s_exit_and_drain() -> (
    None
):
    plan = plan_lib.parse_plan(_smoke_plan_data())
    started = 1_000_000.0
    # By the class timeout less its reserve the runner sends the tool SIGTERM,
    # and SIGKILL 60 s later. The emitter notices its build has exited within
    # 0.5 s, then delivers for up to 15 s, and stops sending a given token
    # 30 s before it expires.
    terminated = (
        started + plan.resources.timeout_s - (plan.stage_spec.runner_overhead_seconds)
    )
    needed = math.ceil(terminated + 60 + 0.5 + 15 + 30)

    def check(expires_epoch: float):
        expires_at = datetime.fromtimestamp(expires_epoch, UTC).isoformat()
        return plan_lib.telemetry_check(
            plan,
            _telemetry_environment(
                MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT=expires_at
            ),
            RECORDED_EMITTER_VERSION,
            container_started=started,
        )

    record, problem = check(needed)
    assert problem is None
    assert record["required"] is True
    assert record["collector_token"] == {
        "expires_at": datetime.fromtimestamp(needed, UTC).isoformat(),
        "origin": TEST_COLLECTOR_ORIGIN,
    }
    assert record["image_emitter_collector_origin"] == TEST_COLLECTOR_ORIGIN
    assert record["token_needed_until"] == datetime.fromtimestamp(
        needed, UTC
    ).isoformat(timespec="seconds")
    assert set(record) == set(plan_lib.TelemetryRecord.__annotations__)
    # The undelivered-event count waits on a decision: not measured yet.
    assert record["undelivered_events"] is None
    assert DUMMY_COLLECTOR_TOKEN not in json.dumps(record)

    _, problem = check(needed - 1)
    assert problem is not None and "expires" in problem
    assert DUMMY_COLLECTOR_TOKEN not in problem


@pytest.mark.parametrize(
    ("environment", "image_emitter", "refusal"),
    [
        ({"PATH": "/usr/bin"}, RECORDED_EMITTER_VERSION, "no collector token"),
        (
            {
                "PATH": "/usr/bin",
                "MICROCOSM_MODAL_TELEMETRY_TOKEN": DUMMY_COLLECTOR_TOKEN,
                "MICROCOSM_MODAL_TELEMETRY_ORIGIN": TEST_COLLECTOR_ORIGIN,
            },
            RECORDED_EMITTER_VERSION,
            "no collector token",
        ),
        (
            _telemetry_environment(
                MICROCOSM_MODAL_TELEMETRY_ORIGIN="https://other-collector.invalid"
            ),
            RECORDED_EMITTER_VERSION,
            "another collector",
        ),
        (
            _telemetry_environment(),
            {"emitter_version": "0.10.0", "protocol_versions": [1]},
            "0.11.0",
        ),
        (_telemetry_environment(), None, "did not answer `version`"),
        (
            _telemetry_environment(MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT="soon"),
            RECORDED_EMITTER_VERSION,
            "expiry",
        ),
    ],
    ids=[
        "missing",
        "incomplete",
        "other-origin",
        "emitter-without-origin",
        "emitter-does-not-run",
        "unreadable-expiry",
    ],
)
def test_a_container_without_a_usable_token_is_refused(
    environment, image_emitter, refusal
) -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    _, problem = plan_lib.telemetry_check(
        plan, environment, image_emitter, container_started=time.time()
    )
    assert problem is not None and refusal in problem
    assert DUMMY_COLLECTOR_TOKEN not in problem
    assert "MICROCOSM_TELEMETRY_REQUIRED=0" in problem
    if image_emitter is not None and "collector_origin" not in image_emitter:
        # An image built before 0.11.0 keeps that emitter until rebuilt, once.
        assert "MODAL_FORCE_BUILD=1" in problem
        assert "for one launch" in problem


def test_a_container_of_a_plan_that_opts_out_needs_no_token() -> None:
    data = _smoke_plan_data()
    data["env"] = {"MICROCOSM_TELEMETRY_REQUIRED": "0"}
    record, problem = plan_lib.telemetry_check(
        plan_lib.parse_plan(data),
        {"PATH": "/usr/bin"},
        None,
        container_started=time.time(),
    )
    assert problem is None
    assert record["required"] is False
    assert record["collector_token"] is None


# A stand-in tool that records what its environment says about telemetry,
# never the token itself: only whether the token it got is the expected one.
_TELEMETRY_TOOL = """\
import hashlib, json, os, pathlib, sys
state = pathlib.Path(sys.argv[1])
(state / "out").mkdir(parents=True, exist_ok=True)
token = os.environ.get("MICROCOSM_COLLECTOR_TOKEN")
(state / "out" / "telemetry.json").write_text(json.dumps({
    "names": sorted(
        name for name in os.environ
        if name.startswith(("MICROCOSM_COLLECTOR_", "MICROCOSM_MODAL_TELEMETRY_"))
    ),
    "required": os.environ.get("MICROCOSM_TELEMETRY_REQUIRED"),
    "expires_at": os.environ.get("MICROCOSM_COLLECTOR_TOKEN_EXPIRES_AT"),
    "origin": os.environ.get("MICROCOSM_COLLECTOR_ORIGIN"),
    "token_sha256": token and hashlib.sha256(token.encode()).hexdigest(),
}))
"""


def _telemetry_tool() -> plan_lib.ToolSpec:
    return dataclasses.replace(
        _fake_tool(),
        argv_builder=lambda plan, paths, state: ["-c", _TELEMETRY_TOOL, state],
    )


def _seen_by_the_tool(tmp_path: Path) -> dict:
    state = tmp_path / "runs" / "runs" / "fake-run" / "state"
    return json.loads((state / "out" / "telemetry.json").read_text())


def test_a_stage_passes_its_token_to_the_tool_and_records_only_its_expiry_and_origin(
    fake_runner, tmp_path: Path
) -> None:
    app = fake_runner(_telemetry_tool())
    receipt = app._run_stage(_fake_plan(max_wall_seconds=600))
    assert receipt["status"] == "COMPLETED"
    seen = _seen_by_the_tool(tmp_path)
    assert seen == {
        "names": sorted(COLLECTOR_TOKEN_NAMES),
        "required": "1",
        "expires_at": TEST_TOKEN_EXPIRES_AT,
        "origin": TEST_COLLECTOR_ORIGIN,
        "token_sha256": hashlib.sha256(DUMMY_COLLECTOR_TOKEN.encode()).hexdigest(),
    }
    telemetry = receipt["runner"]["telemetry"]
    assert telemetry["required"] is True
    assert telemetry["collector_token"] == {
        "expires_at": TEST_TOKEN_EXPIRES_AT,
        "origin": TEST_COLLECTOR_ORIGIN,
    }
    assert telemetry["image_emitter_collector_origin"] == TEST_COLLECTOR_ORIGIN
    # What the image emitter's `status` reported after the tool.
    assert telemetry["undelivered_events"] == RECORDED_EMITTER_STATUS
    run_dir = tmp_path / "runs" / "runs" / "fake-run"
    for path in [*run_dir.rglob("*.json"), *run_dir.rglob("*.log")]:
        assert DUMMY_COLLECTOR_TOKEN not in path.read_text(), path


# A stand-in tool that records the telemetry run its environment names.
_TELEMETRY_RUN_TOOL = """\
import json, os, pathlib, sys
state = pathlib.Path(sys.argv[1])
(state / "out").mkdir(parents=True, exist_ok=True)
(state / "out" / "telemetry-run.json").write_text(json.dumps({
    name: os.environ.get(name)
    for name in ("MICROCOSM_TELEMETRY_RUN_ID", "MICROCOSM_TELEMETRY_REQUIRED")
}))
"""


@pytest.mark.parametrize("env", [{}, {"MICROCOSM_TELEMETRY_REQUIRED": "0"}])
def test_a_stage_gives_its_tool_the_plan_s_run_and_stage_as_its_telemetry_run(
    fake_runner, tmp_path: Path, env: dict
) -> None:
    app = fake_runner(
        dataclasses.replace(
            _fake_tool(),
            argv_builder=lambda plan, paths, state: [
                "-c",
                _TELEMETRY_RUN_TOOL,
                state,
            ],
        )
    )
    receipt = app._run_stage(_fake_plan(max_wall_seconds=600, env=env))
    assert receipt["status"] == "COMPLETED"
    state = tmp_path / "runs" / "runs" / "fake-run" / "state"
    seen = json.loads((state / "out" / "telemetry-run.json").read_text())
    # A plan that opts out still names the run: its build's emitter, if one
    # starts, keeps its events under it in the container.
    assert seen == {
        "MICROCOSM_TELEMETRY_RUN_ID": "fake-run.run",
        "MICROCOSM_TELEMETRY_REQUIRED": env.get("MICROCOSM_TELEMETRY_REQUIRED", "1"),
    }


@pytest.mark.parametrize("problem", ["missing", "expires-too-soon", "other-origin"])
def test_a_stage_without_a_usable_token_is_refused_before_anything_is_staged(
    fake_runner, tmp_path: Path, monkeypatch, problem: str
) -> None:
    app = fake_runner(_telemetry_tool())
    if problem == "missing":
        for name in RUNNER_TOKEN_SECRET:
            monkeypatch.delenv(name)
    elif problem == "expires-too-soon":
        # In the format telemetry-token prints.
        soon = datetime.fromtimestamp(time.time() + 60, UTC)
        monkeypatch.setenv(
            "MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT",
            soon.isoformat(timespec="seconds"),
        )
    else:
        monkeypatch.setenv(
            "MICROCOSM_MODAL_TELEMETRY_ORIGIN", "https://other-collector.invalid"
        )
    with pytest.raises(app._Refusal):
        app._run_stage(_fake_plan(max_wall_seconds=600))
    ((outcome, finished, note),) = [
        (item["outcome"], item["finished"], item["note"]) for item in _records(tmp_path)
    ]
    # A refusal: finished and not charged; nothing pulled, staged or run.
    assert (outcome, finished) == ("refused", True)
    assert DUMMY_COLLECTOR_TOKEN not in note
    # The record keeps the refusal's first ATTEMPT_NOTE_MAX_CHARS characters,
    # and they name the opt-out.
    assert "MICROCOSM_TELEMETRY_REQUIRED=0" in note
    assert not (tmp_path / "work" / "inputs").exists()
    assert not (tmp_path / "work" / "state").exists()
    run_dir = tmp_path / "runs" / "runs" / "fake-run"
    assert not (run_dir / "state").exists() and not (run_dir / "receipts").exists()


def test_a_stage_whose_plan_opts_out_runs_without_a_token(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    app = fake_runner(_telemetry_tool())
    for name in RUNNER_TOKEN_SECRET:
        monkeypatch.delenv(name)
    receipt = app._run_stage(
        _fake_plan(max_wall_seconds=600, env={"MICROCOSM_TELEMETRY_REQUIRED": "0"})
    )
    assert receipt["status"] == "COMPLETED"
    assert _seen_by_the_tool(tmp_path) == {
        "names": [],
        "required": "0",
        "expires_at": None,
        "origin": None,
        "token_sha256": None,
    }
    telemetry = receipt["runner"]["telemetry"]
    assert (telemetry["required"], telemetry["collector_token"]) == (False, None)
    # The opt-out is recorded with the plan, as every plan variable is.
    assert receipt["plan"]["env"] == {"MICROCOSM_TELEMETRY_REQUIRED": "0"}


# The image emitter's `status`, after the tool ----------------------------- #

# A stand-in tool that finishes at once and leaves, in its own session, a
# process that holds its standard error for 2 s and then writes a marker
# file: the place of the emitter a build starts, which delivers its last
# events after the build exits.
_EMITTER_HOLDER_TOOL = """\
import pathlib, subprocess, sys
state, marker = pathlib.Path(sys.argv[1]), sys.argv[2]
(state / "out").mkdir(parents=True, exist_ok=True)
(state / "out" / "result.txt").write_text("done\\n")
hold = (
    "import pathlib, sys, time; time.sleep(2); "
    "pathlib.Path(sys.argv[1]).write_text('finished')"
)
# Like the emitter host the interface starts: in its own session, with its
# standard output sent nowhere, so it holds the runner's pipe only through
# the standard error it inherits.
subprocess.Popen(
    [sys.executable, "-c", hold, marker],
    start_new_session=True,
    stdout=subprocess.DEVNULL,
)
print("tool done", flush=True)
"""


def test_the_runner_asks_the_image_emitter_for_its_status_once_the_tool_and_its_emitter_finish(
    fake_runner, tmp_path: Path, monkeypatch
) -> None:
    marker = tmp_path / "emitter-finished"
    app = fake_runner(
        dataclasses.replace(
            _fake_tool(),
            argv_builder=lambda plan, paths, state: [
                "-c",
                _EMITTER_HOLDER_TOOL,
                state,
                str(marker),
            ],
        )
    )
    answer = {
        "runs": [
            {
                "run_id": "fake-run.run",
                "producer_id": "the-build",
                "upload_state": "local_only",
                "reason": "missing_huggingface_credential",
                "undelivered_events": 4,
            }
        ],
        "problem": None,
    }
    asked = []

    def status(env: dict[str, str]) -> dict:
        asked.append((marker.exists(), dict(env)))
        return copy.deepcopy(answer)

    monkeypatch.setattr(app, "_emitter_status", status, raising=False)
    receipt = app._run_stage(_fake_plan(max_wall_seconds=600))

    assert receipt["status"] == "COMPLETED"
    # Asked once, after the process holding the tool's output had finished.
    assert [finished for finished, _ in asked] == [True]
    # In the tool's environment, from which the build's emitter took the
    # path of its event queue file.
    ((_, env),) = asked
    assert env["MICROCOSM_TELEMETRY_RUN_ID"] == "fake-run.run"
    assert env["MICROCOSM_TELEMETRY_REQUIRED"] == "1"
    assert env["XDG_CACHE_HOME"] == os.environ["XDG_CACHE_HOME"]
    assert receipt["runner"]["telemetry"]["undelivered_events"] == answer


def _install_status_emitter(
    monkeypatch,
    directory: Path,
    *,
    stdout: str = "",
    stderr: str = "",
    exit_code: int = 0,
    sleep_seconds: float = 0,
) -> Path:
    """A stand-in for the image's emitter, at ``plan_lib.IMAGE_EMITTER_COMMAND``.

    It writes its arguments and environment as JSON to the returned file,
    waits ``sleep_seconds``, prints ``stdout`` and ``stderr`` and exits with
    ``exit_code``.
    """

    log = directory / "status-call.json"
    command = directory / "microcosm-emitter"
    command.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        f"with open({str(log)!r}, 'w') as log:\n"
        "    json.dump({'argv': sys.argv[1:], 'env': dict(os.environ)}, log)\n"
        f"time.sleep({sleep_seconds!r})\n"
        f"sys.stdout.write({stdout!r})\n"
        f"sys.stderr.write({stderr!r})\n"
        f"sys.exit({exit_code!r})\n"
    )
    command.chmod(0o755)
    monkeypatch.setattr(plan_lib, "IMAGE_EMITTER_COMMAND", str(command))
    return log


@pytest.fixture
def status_runner(tmp_path: Path, monkeypatch):
    """The fake runner with the app's own ``_emitter_status``."""

    app = load_app(monkeypatch, real_emitter_status=True)
    return install_fake_runner(app, tmp_path, monkeypatch)(_fake_tool())


_PRINTED_RUNS = [
    {
        "run_id": "fake-run.run",
        "producer_id": "the-build",
        "upload_state": "local_only",
        "reason": "run_registration_rejected",
        "undelivered_events": 2,
    },
    {
        "run_id": "fake-run.run",
        "producer_id": "the-child-stage",
        "upload_state": "pending",
        "reason": None,
        "undelivered_events": 0,
    },
]
_NO_STATUS_COMMAND = (
    "usage: microcosm-emitter [-h] {host,version,telemetry-token} ...\n"
    "microcosm-emitter: error: argument command: invalid choice: 'status' "
    "(choose from host, version, telemetry-token)\n"
)


@pytest.mark.parametrize(
    ("answer", "recorded"),
    [
        (
            {"stdout": json.dumps({"runs": _PRINTED_RUNS}) + "\n"},
            {"runs": _PRINTED_RUNS, "problem": None},
        ),
        ({"stdout": '{"runs": []}\n'}, {"runs": [], "problem": None}),
        (
            {
                "stderr": "No event queue file exists at /root/.cache/microcosm/"
                "telemetry/events.sqlite3; nothing was read.\n",
                "exit_code": 8,
            },
            {"runs": [], "problem": None},
        ),
        (
            {
                "stderr": "The file at /root/.cache/microcosm/telemetry/"
                "events.sqlite3 is not an event queue file.\n",
                "exit_code": 9,
            },
            {
                "runs": None,
                "problem": "`microcosm-emitter status` exited 9: The file at "
                "/root/.cache/microcosm/telemetry/events.sqlite3 is not an event "
                "queue file.",
            },
        ),
        (
            {"stderr": _NO_STATUS_COMMAND, "exit_code": 2},
            {
                "runs": None,
                "problem": "`microcosm-emitter status` exited 2: microcosm-emitter: "
                "error: argument command: invalid choice: 'status' (choose from "
                "host, version, telemetry-token)",
            },
        ),
        (
            {"exit_code": 1},
            {
                "runs": None,
                "problem": "`microcosm-emitter status` exited 1 without a message",
            },
        ),
        (
            {"stdout": "runs: 2\n"},
            {
                "runs": None,
                "problem": "`microcosm-emitter status` exited 0 but did not print "
                "its JSON list of runs",
            },
        ),
        (
            {
                "stdout": json.dumps(
                    {"runs": [{**_PRINTED_RUNS[0], "undelivered_events": "2"}]}
                )
            },
            {
                "runs": None,
                "problem": "`microcosm-emitter status` exited 0 but did not print "
                "its JSON list of runs",
            },
        ),
        (
            {"stdout": json.dumps({"runs": [{"run_id": "fake-run.run"}]})},
            {
                "runs": None,
                "problem": "`microcosm-emitter status` exited 0 but did not print "
                "its JSON list of runs",
            },
        ),
    ],
    ids=[
        "runs",
        "no runs",
        "no event queue file",
        "an unusable file",
        "an emitter without status",
        "a failure without a message",
        "not JSON",
        "a count that is not a number",
        "a run without its fields",
    ],
)
def test_the_receipt_records_what_the_image_emitter_s_status_answered(
    status_runner, tmp_path: Path, monkeypatch, answer: dict, recorded: dict
) -> None:
    _install_status_emitter(monkeypatch, tmp_path, **answer)

    receipt = status_runner._run_stage(_fake_plan(max_wall_seconds=600))

    assert receipt["runner"]["telemetry"]["undelivered_events"] == recorded
    # Whatever `status` answered, the stage's result is the tool's.
    assert receipt["status"] == "COMPLETED"
    assert [item["outcome"] for item in _records(tmp_path)] == ["receipt"]


def test_a_problem_line_is_one_bounded_line(
    status_runner, tmp_path: Path, monkeypatch
) -> None:
    message = "The emitter\tsays " + "x" * 2000 + "\r\n"
    _install_status_emitter(monkeypatch, tmp_path, stderr=message, exit_code=9)

    receipt = status_runner._run_stage(_fake_plan(max_wall_seconds=600))

    undelivered = receipt["runner"]["telemetry"]["undelivered_events"]
    assert isinstance(undelivered, dict)
    problem = undelivered["problem"]
    assert problem.startswith("`microcosm-emitter status` exited 9: The emitter says x")
    assert len(problem) == 300
    assert problem.endswith("…")
    assert not {"\n", "\r", "\t"} & set(problem)


def _status_output_with_an_extra_field(depth: int) -> str:
    """``status``'s output for one run with an extra field, objects ``depth`` deep."""

    printed = json.dumps({"runs": [_PRINTED_RUNS[0]]})
    assert printed.endswith("}]}")
    nested = '{"a": ' * depth + "0" + "}" * depth
    return f'{printed[:-3]}, "extra": {nested}}}]}}'


@pytest.mark.parametrize(("depth", "recorded"), [(32, True), (33, False)])
def test_runs_with_a_field_nested_deeper_than_32_levels_are_recorded_as_a_problem(
    depth: int, recorded: bool
) -> None:
    """The runs are kept as printed, but none nested more than 32 levels deep.

    The receipt holds the runs six levels deeper and is written with indented
    JSON, whose memory grows with the square of the depth: a field nested
    tens of thousands of levels deep, which the parser accepts, would take
    gigabytes to write, or fail to and leave no receipt. ``status`` prints
    flat fields, so a bound of 32 refuses nothing it prints.
    """

    stdout = _status_output_with_an_extra_field(depth)

    record = plan_lib.undelivered_events_from_status(0, stdout, "")

    if recorded:
        assert record == {"runs": json.loads(stdout)["runs"], "problem": None}
    else:
        assert record == {
            "runs": None,
            "problem": "`microcosm-emitter status` exited 0 but printed runs "
            "nested more than 32 levels deep",
        }


def test_deeply_nested_output_is_recorded_as_a_problem(
    status_runner, tmp_path: Path, monkeypatch
) -> None:
    # Nested deeper than Python's JSON parser recurses (RecursionError).
    depth = 1_000_000
    _install_status_emitter(monkeypatch, tmp_path, stdout="[" * depth + "]" * depth)

    try:
        receipt = status_runner._run_stage(_fake_plan(max_wall_seconds=600))
    except RecursionError:
        pytest.fail("deeply nested output from status ended the attempt")

    assert receipt["runner"]["telemetry"]["undelivered_events"] == {
        "runs": None,
        "problem": "`microcosm-emitter status` exited 0 but did not print its "
        "JSON list of runs",
    }
    assert receipt["status"] == "COMPLETED"


def test_the_receipt_records_a_status_that_hangs_or_cannot_start(
    status_runner, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(plan_lib, "EMITTER_STATUS_TIMEOUT_SECONDS", 1, raising=False)
    _install_status_emitter(
        monkeypatch, tmp_path, stdout='{"runs": []}', sleep_seconds=5
    )
    hung = status_runner._run_stage(_fake_plan(max_wall_seconds=600))
    monkeypatch.setattr(plan_lib, "IMAGE_EMITTER_COMMAND", str(tmp_path / "absent"))
    _new_container(tmp_path)
    absent = status_runner._run_stage(_fake_plan(max_wall_seconds=600))

    assert hung["runner"]["telemetry"]["undelivered_events"] == {
        "runs": None,
        "problem": "`microcosm-emitter status` did not answer within 1 s",
    }
    assert absent["runner"]["telemetry"]["undelivered_events"] == {
        "runs": None,
        "problem": "`microcosm-emitter status` could not run (FileNotFoundError)",
    }
    assert (hung["status"], absent["status"]) == ("COMPLETED", "COMPLETED")


def test_the_image_emitter_s_status_gets_the_tool_s_environment_without_credentials(
    status_runner, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret_not_a_credential")
    log = _install_status_emitter(monkeypatch, tmp_path, stdout='{"runs": []}')

    status_runner._run_stage(_fake_plan(max_wall_seconds=600))

    assert log.is_file(), "the image emitter's status did not run"
    call = json.loads(log.read_text())
    # The emitter's own default path, from the tool's environment.
    assert call["argv"] == ["status"]
    env = call["env"]
    assert env["MICROCOSM_TELEMETRY_RUN_ID"] == "fake-run.run"
    assert env["XDG_CACHE_HOME"] == os.environ["XDG_CACHE_HOME"]
    assert env["PATH"] == os.environ["PATH"]
    assert not {"HF_TOKEN", *RUNNER_TOKEN_SECRET, *COLLECTOR_TOKEN_NAMES} & set(env)
    assert not any(DUMMY_COLLECTOR_TOKEN in value for value in env.values())


def test_check_stage_reports_whether_the_image_s_emitter_can_take_a_token(
    fake_runner, monkeypatch
) -> None:
    app = fake_runner(_seed_tool())
    clone = app._git_state(None)
    monkeypatch.setattr(app, "_git_state", lambda plan: {**clone, "tree_files": []})
    report = app.check_stage(_fake_plan())
    assert report["telemetry"] == {
        "required": True,
        "collector_token_lifetime_seconds": 3600 + 3600,
        "image_emitter_collector_origin": TEST_COLLECTOR_ORIGIN,
        "collector_token": None,
        "token_needed_until": None,
        "undelivered_events": None,
    }
    assert not [item for item in report["problems"] if "collector" in item]

    monkeypatch.setattr(
        app,
        "_emitter_version",
        lambda: {"emitter_version": "0.10.0", "protocol_versions": [1]},
    )
    report = app.check_stage(_fake_plan())
    (old_image,) = [item for item in report["problems"] if "emitter" in item]
    assert "0.11.0" in old_image and "MODAL_FORCE_BUILD=1" in old_image
    assert "for one launch" in old_image
    assert "MICROCOSM_TELEMETRY_REQUIRED=0" in old_image
    report = app.check_stage(_fake_plan(env={"MICROCOSM_TELEMETRY_REQUIRED": "0"}))
    assert not [item for item in report["problems"] if "0.11.0" in item]

    # An emitter that does not run is one cause: reported once.
    monkeypatch.setattr(app, "_emitter_version", lambda: None)
    report = app.check_stage(_fake_plan())
    (not_running,) = [item for item in report["problems"] if "emitter" in item]
    assert "does not run" in not_running


def test_the_shell_s_runner_token_names_never_reach_a_test() -> None:
    # Outside the stub container (load_app), which sets them itself, a shell
    # that exports the runner's token names must not reach a test.
    assert not set(RUNNER_TOKEN_SECRET) & set(os.environ)


def test_the_token_bound_covers_the_grace_the_budget_watch_gives_the_tool(app) -> None:
    # The budget sends SIGTERM and gives the tool its grace before SIGKILL; a
    # build that closes its emitter in that grace starts its drain only then.
    grace = (
        inspect.signature(app._BudgetWatch.__init__).parameters["grace_seconds"].default
    )
    assert grace == plan_lib.STOP_GRACE_SECONDS
    plan = plan_lib.parse_plan(_smoke_plan_data())
    started = 1_000_000.0
    terminated = started + plan_lib.container_tool_seconds(plan, 0)

    def problem_for(expires_epoch: float) -> str | None:
        expires_at = datetime.fromtimestamp(expires_epoch, UTC).isoformat()
        _, problem = plan_lib.telemetry_check(
            plan,
            _telemetry_environment(
                MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT=expires_at
            ),
            RECORDED_EMITTER_VERSION,
            container_started=started,
        )
        return problem

    # Enough for a build that exits at SIGTERM, not for one that uses its grace.
    assert problem_for(terminated + 15 + 30) is not None
    assert problem_for(math.ceil(terminated + grace + 0.5 + 15 + 30)) is None


def test_a_plan_may_not_choose_the_emitter_the_build_starts() -> None:
    # The check and the run ask the image's emitter its version and origin;
    # the build must start that same emitter.
    with pytest.raises(plan_lib.PlanError, match="the image's emitter"):
        plan_lib.parse_plan(
            _plan_data(env={"MICROCOSM_EMITTER_COMMAND": "/opt/other/emitter"})
        )
    with pytest.raises(plan_lib.PlanError, match="may not be passed"):
        plan_lib.tool_environment(
            {}, {"MICROCOSM_EMITTER_COMMAND": "/opt/other/emitter"}
        )


def test_every_telemetry_record_has_the_same_fields(fake_runner) -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    fields = set(plan_lib.TelemetryRecord.__annotations__)
    summary = plan_lib.summarize(plan)["telemetry"]
    check, _ = plan_lib.telemetry_check_report(plan, RECORDED_EMITTER_VERSION)
    before_the_tool, _ = plan_lib.telemetry_check(
        plan,
        _telemetry_environment(),
        RECORDED_EMITTER_VERSION,
        container_started=time.time(),
    )
    receipt = fake_runner(_fake_tool())._run_stage(_fake_plan(max_wall_seconds=600))
    after_the_tool = receipt["runner"]["telemetry"]
    assert set(summary) == set(check) == set(before_the_tool) == set(after_the_tool)
    assert set(after_the_tool) == fields
    # No emitter has been asked before the tool runs; the receipt holds what
    # the image emitter's `status` answered after it.
    assert summary["undelivered_events"] is None
    assert check["undelivered_events"] is None
    assert before_the_tool["undelivered_events"] is None
    undelivered = after_the_tool["undelivered_events"]
    assert isinstance(undelivered, dict)
    assert set(undelivered) == {"runs", "problem"}


def test_the_tool_gets_the_runner_s_token_values_stripped() -> None:
    padded = {name: f"  {value}\n" for name, value in RUNNER_TOKEN_SECRET.items()}
    env, _ = plan_lib.tool_environment({"PATH": "/usr/bin", **padded}, {})
    assert env["MICROCOSM_COLLECTOR_TOKEN"] == DUMMY_COLLECTOR_TOKEN
    assert env["MICROCOSM_COLLECTOR_TOKEN_EXPIRES_AT"] == TEST_TOKEN_EXPIRES_AT
    assert env["MICROCOSM_COLLECTOR_ORIGIN"] == TEST_COLLECTOR_ORIGIN


@pytest.mark.parametrize(
    ("failure", "refusal"),
    [
        (subprocess.TimeoutExpired(["microcosm-emitter"], 120), "within 120 s"),
        (PermissionError("not permitted"), "could not run (PermissionError)"),
    ],
    ids=["hangs", "cannot-run"],
)
def test_the_launch_refuses_when_the_emitter_hangs_or_cannot_run(
    monkeypatch, tmp_path: Path, failure, refusal
) -> None:
    plan = plan_lib.parse_plan(_smoke_plan_data())
    _install_workstation_emitter(monkeypatch, tmp_path / "bin", _token_answer(9000))

    def run(*arguments, **options):
        raise failure

    with pytest.raises(plan_lib.PlanError) as refused:
        plan_lib.request_telemetry_token(plan, os.environ, run=run)
    assert refusal in str(refused.value)
    assert "MICROCOSM_TELEMETRY_REQUIRED=0" in str(refused.value)
    assert "outside PolicyEngine" in str(refused.value)
    assert "not permitted" not in str(refused.value)


def test_a_run_launch_without_a_hub_secret_attaches_only_the_token_s(
    app, monkeypatch, tmp_path: Path
) -> None:
    modal = sys.modules["modal"]
    modal.is_local.return_value = True
    monkeypatch.delenv("MICROCOSM_MODAL_HF_SECRET", raising=False)
    data = _smoke_plan_data()
    lifetime = plan_lib.telemetry_token_lifetime_seconds(plan_lib.parse_plan(data))
    _install_workstation_emitter(
        monkeypatch, tmp_path / "bin", _token_answer(lifetime + 5)
    )

    runner = _launch(app, monkeypatch, data)

    modal.Secret.from_name.assert_not_called()
    runner.with_options.assert_called_once_with(
        secrets=[modal.Secret.from_dict.return_value]
    )
    runner.with_options.return_value.spawn.assert_called_once_with(data)


def test_every_class_s_token_fits_within_the_collector_s_cap() -> None:
    # The collector grants at most 24 hours; a class whose timeout plus an
    # hour asked for more would make every launch refuse a shorter token.
    assert plan_lib.COLLECTOR_TOKEN_LIFETIME_CAP_SECONDS == 86_400
    for resources in plan_lib.RESOURCE_CLASSES.values():
        lifetime = resources.timeout_s + plan_lib.TELEMETRY_TOKEN_EXTRA_SECONDS
        assert lifetime <= plan_lib.COLLECTOR_TOKEN_LIFETIME_CAP_SECONDS, resources


def test_every_container_refusal_names_the_opt_out_within_the_note_s_limit() -> None:
    # _run_stage keeps a refusal's first ATTEMPT_NOTE_MAX_CHARS characters in
    # the attempt record, which an operator reads after --detach --spawn.
    assert plan_lib.ATTEMPT_NOTE_MAX_CHARS == 500
    plan = plan_lib.parse_plan(_smoke_plan_data())
    started = time.time()
    # Origins longer than a collector's, and the expiry as telemetry-token
    # prints it.
    long_origin = "https://" + "telemetry-collector." * 3 + "invalid"
    other_origin = "https://" + "another-telemetry-collector." * 2 + "invalid"
    soon = datetime.fromtimestamp(started + 60, UTC).isoformat(timespec="seconds")
    image = {**RECORDED_EMITTER_VERSION, "collector_origin": long_origin}
    cases = {
        "missing": ({"PATH": "/usr/bin"}, image),
        "unreadable-expiry": (
            _telemetry_environment(MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT="soon"),
            image,
        ),
        "silent-emitter": (_telemetry_environment(), None),
        "old-emitter": (
            _telemetry_environment(),
            {"emitter_version": "0.10.0", "protocol_versions": [1]},
        ),
        "other-origin": (
            _telemetry_environment(MICROCOSM_MODAL_TELEMETRY_ORIGIN=other_origin),
            image,
        ),
        "expires-too-soon": (
            _telemetry_environment(
                MICROCOSM_MODAL_TELEMETRY_ORIGIN=long_origin,
                MICROCOSM_MODAL_TELEMETRY_TOKEN_EXPIRES_AT=soon,
            ),
            image,
        ),
    }
    for case, (environment, image_emitter) in cases.items():
        _, problem = plan_lib.telemetry_check(
            plan, environment, image_emitter, container_started=started
        )
        assert problem is not None, case
        assert len(problem) <= plan_lib.ATTEMPT_NOTE_MAX_CHARS, (case, len(problem))
        assert "MICROCOSM_TELEMETRY_REQUIRED=0" in problem, case
        # The opt-out is only for people outside PolicyEngine.
        assert "outside PolicyEngine" in problem, case


def test_the_tool_environment_names_the_stage_s_resource_request() -> None:
    """A build on Modal reports what its container requested (2e · 4)."""

    env, removed = plan_lib.tool_environment(
        {"PATH": "/usr/bin", "MICROCOSM_MODAL_RESOURCES": '{"class": "stale"}'},
        {},
        resources=plan_lib.HEAVY,
    )
    assert json.loads(env.get("MICROCOSM_MODAL_RESOURCES", "null")) == {
        "class": "heavy",
        "cpu": plan_lib.HEAVY.cpu,
        "cpu_limit": plan_lib.HEAVY.cpu_limit,
        "memory_mib": plan_lib.HEAVY.memory_mib,
    }
    # Like the telemetry run ID, the container's own value is removed and
    # the runner's put in its place.
    assert "MICROCOSM_MODAL_RESOURCES" in removed
    # Without a resource class, the container's own value is not passed on.
    env, removed = plan_lib.tool_environment(
        {"PATH": "/usr/bin", "MICROCOSM_MODAL_RESOURCES": '{"class": "stale"}'}, {}
    )
    assert "MICROCOSM_MODAL_RESOURCES" not in env
    assert "MICROCOSM_MODAL_RESOURCES" in removed


def test_a_stage_s_tool_gets_its_resource_request(fake_runner, monkeypatch) -> None:
    """The runner fixes the tool's environment with the plan's resource class."""

    app = fake_runner(_fake_tool())
    real_tool_environment = plan_lib.tool_environment
    given: list[object] = []

    def tool_environment(base, plan_env, **options):
        given.append(options.get("resources"))
        return real_tool_environment(base, plan_env, **options)

    monkeypatch.setattr(plan_lib, "tool_environment", tool_environment)
    data = _fake_plan(max_wall_seconds=600)
    app._run_stage(data)
    assert given
    assert all(resources == plan_lib.parse_plan(data).resources for resources in given)
