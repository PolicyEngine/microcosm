"""The US certification on Modal, and the release check that follows it.

``us-national-certification`` runs ``tools/certify_build.py`` on the build
folder that the run's ``release`` stage left in its state. The two release
checks of ``us-national-preflight`` then read the release manifest that
certification wrote: ``preflight-release`` in the national release's folder
and ``preflight-evidence-release`` in the evidence release's.

Nothing here builds, certifies or reaches the network: the planned commands
are read by the programs' own parsers, and the run over all six national
stages starts stand-in programs that write the files the real ones write.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import time
import types
from pathlib import Path

import pytest

from microcosm.data.contract import US_EVIDENCE_RELEASE_ID, US_NATIONAL_RELEASE_ID
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    COMMIT,
    FAKE_PAYLOAD,
    FAKE_SHA,
    ROOT,
    install_fake_runner,
    load_app,
    plan_lib,
)
from test_support.microcosm_build.us_tool_checks import load_us_gate_tool
from tools import certify_build

CERTIFICATION = "us-national-certification"
PREFLIGHT = "us-national-preflight"
RUN_ID = "us-national-20261224"
BUILD_RECORD = "build-folder/build_record.json"
#: Each release check, and the release manifest it reads from the run's state.
RELEASE_CHECKS = {
    "preflight-release": (
        f"build-folder/releases/{US_NATIONAL_RELEASE_ID}/release_manifest.json"
    ),
    "preflight-evidence-release": (
        f"build-folder/releases/{US_EVIDENCE_RELEASE_ID}/release_manifest.json"
    ),
}
#: Every step of the two US builds: the tool and stage that run it on Modal,
#: and the program they start.
US_BUILD_STEPS = {
    "base": (
        "us-puf-support-base-block-v1",
        "all",
        "tools/build_us_puf_support_base.py",
    ),
    "national reference": (
        "us-national-reference",
        "reference",
        "tools/resolve_us_reference.py",
    ),
    "national base check": (
        PREFLIGHT,
        "preflight-base",
        "tools/preflight_us_release_gates.py",
    ),
    "national dry run": (
        "us-national-dry-run",
        "release-dry-run",
        "tools/dry_run_us_release_gates.py",
    ),
    "national build": (
        "us-national-release",
        "release",
        "tools/build_us_fiscal_refresh_release.py",
    ),
    "national certification": (CERTIFICATION, "certify", "tools/certify_build.py"),
    "national release check": (
        PREFLIGHT,
        "preflight-release",
        "tools/preflight_us_release_gates.py",
    ),
    "local-area staging": (
        "us-acs-multispine-staging",
        "all",
        "tools/build_us_acs_multispine_base.py",
    ),
    "local-area county check": (
        "us-acs-county-agi-check",
        "check-county-agi",
        "tools/check_us_acs_county_agi_support.py",
    ),
    **{
        f"local-area {stage}": (
            "us-acs-local-release",
            stage,
            "tools/build_us_acs_local_release.py",
        )
        for stage in ("materialize", "calibrate", "qa", "finalize", "package")
    },
}


def _plan_data(
    tool: str,
    stage: str,
    *,
    extra_inputs: tuple[str, ...] = (),
    options: dict[str, object] | None = None,
    **overrides: object,
) -> dict:
    """A plan for ``stage`` with its required inputs and ``extra_inputs``."""

    spec = plan_lib.TOOLS[tool].stages[stage]
    data = {
        "schema": plan_lib.PLAN_SCHEMA,
        "tool": tool,
        "stage": stage,
        "run_id": RUN_ID,
        "source": {"commit": COMMIT, "branch": "main"},
        "inputs": {
            name: {
                "uri": f"volume://cas/sha256/{FAKE_SHA}/{name}.bin",
                "sha256": FAKE_SHA,
            }
            for name in (*spec.required_inputs, *extra_inputs)
        },
        "options": dict(options or {}),
        "nonpreemptible": spec.resources.name == "long",
    }
    data.update(overrides)
    return data


def _tool_arguments(data: dict) -> list[str]:
    """What the plan passes to its program, after the interpreter and script."""

    plan = plan_lib.parse_plan(data)
    _python, _no_bytecode, script, *arguments = plan_lib.planned_argv(plan)
    assert script == plan.tool.script
    return arguments


# --------------------------------------------------------------------------- #
# Registration                                                                 #
# --------------------------------------------------------------------------- #


def test_every_step_of_both_us_builds_has_a_modal_stage() -> None:
    assert len(US_BUILD_STEPS) == 14
    missing = {
        step: (tool, stage)
        for step, (tool, stage, _script) in US_BUILD_STEPS.items()
        if tool not in plan_lib.TOOLS or stage not in plan_lib.TOOLS[tool].stages
    }
    assert missing == {}
    assert {
        step: plan_lib.TOOLS[tool].script
        for step, (tool, _stage, _script) in US_BUILD_STEPS.items()
    } == {step: script for step, (_tool, _stage, script) in US_BUILD_STEPS.items()}


def test_every_registered_program_exists_in_the_repository() -> None:
    absent = {
        name: tool.script
        for name, tool in plan_lib.TOOLS.items()
        if tool.script is not None and not (ROOT / tool.script).is_file()
    }
    assert absent == {}


def test_certification_runs_alone_for_up_to_22_and_a_half_hours() -> None:
    stage = plan_lib.TOOLS[CERTIFICATION].stages["certify"]
    assert stage.resources is plan_lib.LONG
    assert stage.resources.timeout_s - stage.runner_overhead_seconds == 22.5 * 3600
    # Route A's own floor for certification (tools/route_a/README.md).
    assert stage.min_free_disk_gib == 45
    data = _plan_data(CERTIFICATION, "certify")
    plan = plan_lib.parse_plan(data)
    assert (
        plan_lib.telemetry_token_lifetime_seconds(plan)
        <= plan_lib.COLLECTOR_TOKEN_LIFETIME_CAP_SECONDS
    )
    with pytest.raises(plan_lib.PlanError, match="nonpreemptible"):
        plan_lib.parse_plan({**data, "nonpreemptible": False})


# --------------------------------------------------------------------------- #
# The certification command                                                    #
# --------------------------------------------------------------------------- #


def test_the_national_certification_command_is_read_by_its_own_parser() -> None:
    arguments = _tool_arguments(_plan_data(CERTIFICATION, "certify"))
    assert vars(certify_build._parser().parse_args(arguments)) == {
        "build_folder": Path("/work/state/build-folder"),
        "no_staging": True,
        "ledger_facts": Path("/work/inputs/ledger_facts/ledger_facts.bin"),
        "staging_run_id": f"{RUN_ID}.certify",
        "evidence_release": False,
        "evidence_failure_owners": None,
        "reference_build": None,
        "staging_dir": None,
        "allow_missing_staging": False,
        "allow_incomplete_reform_validation": False,
        # A plan certifies with --checks enforce, the default.
        "checks": None,
    }


def test_the_evidence_certification_command_has_its_own_run_and_owners_file() -> None:
    arguments = _tool_arguments(
        _plan_data(
            CERTIFICATION,
            "certify",
            extra_inputs=("evidence_failure_owners",),
            options={"evidence_release": True, "reference_build": "listed-build"},
        )
    )
    parsed = certify_build._parser().parse_args(arguments)
    assert parsed.evidence_release is True
    assert parsed.evidence_failure_owners == Path(
        "/work/inputs/evidence_failure_owners/evidence_failure_owners.bin"
    )
    assert parsed.reference_build == "listed-build"
    # The collector refuses a second release under one telemetry run ID.
    assert parsed.staging_run_id == f"{RUN_ID}.certify-evidence"
    assert parsed.no_staging is True


@pytest.mark.parametrize("options", [{}, {"evidence_release": False}])
def test_an_owners_file_without_the_evidence_release_is_refused(options) -> None:
    data = _plan_data(
        CERTIFICATION,
        "certify",
        extra_inputs=("evidence_failure_owners",),
        options=options,
    )
    with pytest.raises(plan_lib.PlanError, match="evidence_release"):
        plan_lib.parse_plan(data)


def test_a_plan_sets_only_the_reference_build_and_the_tier() -> None:
    tool = plan_lib.TOOLS[CERTIFICATION]
    declared = {
        flag
        for action in certify_build._parser()._actions
        for flag in action.option_strings
        if flag.startswith("--")
    } - {"--help"}
    assert {key: option.flag for key, option in tool.options.items()} == {
        "reference_build": "--reference-build",
        "evidence_release": "--evidence-release",
    }
    assert tool.owned_flags == declared - {"--reference-build", "--evidence-release"}


# --------------------------------------------------------------------------- #
# The release checks                                                           #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("stage", RELEASE_CHECKS)
def test_a_release_check_is_the_base_check_with_the_release_manifest(stage) -> None:
    parser = load_us_gate_tool("release_check_preflight")._parser(
        selection_source_required=False
    )
    base_check, release_check = (
        vars(parser.parse_args(_tool_arguments(_plan_data(PREFLIGHT, name))))
        for name in ("preflight-base", stage)
    )
    changed = {
        name: value
        for name, value in release_check.items()
        if value != base_check[name]
    }
    assert changed == {
        "release_manifest": Path("/work/state") / RELEASE_CHECKS[stage],
        "json_out": Path(f"/work/state/{stage}.json"),
    }
    assert release_check["new_lineage"] is True
    # It reads what the base check reads from the run, and the manifest.
    tool = plan_lib.TOOLS[PREFLIGHT]
    assert "--release-manifest" in tool.owned_flags
    base_files = [item.path for item in tool.stages["preflight-base"].needs_state]
    assert base_files
    assert [item.path for item in tool.stages[stage].needs_state] == [
        *base_files,
        RELEASE_CHECKS[stage],
    ]


def test_the_runbook_s_certification_plan_gives_the_planned_command() -> None:
    runbook = (ROOT / "docs" / "us-modal-stage-runbook.md").read_text()
    section = runbook.split("\n## Certifying a US national build on Modal\n")[1]
    (example,) = re.findall(
        r"```json\n(.*?)```", section.split("\n## ")[0], flags=re.DOTALL
    )
    for blank, value in (
        ("<the build's run_id>", RUN_ID),
        ("<the build's commit>", COMMIT),
        ("<sha256>", FAKE_SHA),
    ):
        assert blank in example
        example = example.replace(blank, value)
    data = json.loads(example)
    assert _tool_arguments(data) == [
        "/work/state/build-folder",
        "--no-staging",
        "--ledger-facts",
        "/work/inputs/ledger_facts/consumer_facts.jsonl",
        "--staging-run-id",
        f"{RUN_ID}.certify",
    ]


# --------------------------------------------------------------------------- #
# The stages in one run, with stand-in programs                                #
# --------------------------------------------------------------------------- #

#: Stands in for each national program: it writes the files the real one
#: writes, where its arguments say, and appends what it was given to the
#: file that ``MICROCOSM_STAND_IN_CALLS`` names.
STAND_IN_PROGRAM = '''\
"""A stand-in for a national build program."""
import json, os, sys
from pathlib import Path

script, arguments = Path(sys.argv[0]).name, sys.argv[1:]


def value(flag):
    return Path(arguments[arguments.index(flag) + 1])


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


with open(os.environ["MICROCOSM_STAND_IN_CALLS"], "a") as calls:
    call = {"script": script, "offline": os.environ.get("HF_HUB_OFFLINE")}
    calls.write(json.dumps(call) + "\\n")

if script == "resolve_us_reference.py":
    write(value("--output-dir") / "input_mass_reference.json", {})
    write(value("--output-dir") / "reference.json", {})
elif script == "build_us_fiscal_refresh_release.py":
    write(value("--checkpoint-root") / "target_frame.json", {})
    write(value("--out") / "artifacts" / "microcosm_us_2024.h5", {})
    write(value("--out") / "build_record.json", {"build": "stand-in"})
elif script == "certify_build.py":
    if "MICROCOSM_STAND_IN_REFUSES" in os.environ:
        sys.exit("a check failed before the manifests were written")
    folder = Path(arguments[0])
    record = json.loads((folder / "build_record.json").read_text())
    tier = "evidence" if "--evidence-release" in arguments else "national"
    release = folder / "releases" / f"microcosm-us-2024-{tier}"
    write(release / "release_manifest.json", record)
else:
    if "--release-manifest" in arguments:
        json.loads(value("--release-manifest").read_text())
    write(value("--json-out"), {})
    sys.exit(int(os.environ.get("MICROCOSM_STAND_IN_CHECK_EXIT", "0")))
'''
#: The national stages in the order a run takes them, with each one's options.
BUILD_OPTIONS = {
    # The build refuses an ID without this prefix.
    "release_id": "populace-us-2024-stand-in",
    "target_surface": "national_state",
    "maximum_microsim_batch_size": 2000,
    "dense_default_dataset": True,
}
BUILD_STAGES = (
    ("us-national-reference", "reference", {}),
    (PREFLIGHT, "preflight-base", {}),
    ("us-national-dry-run", "release-dry-run", BUILD_OPTIONS),
    ("us-national-release", "release", BUILD_OPTIONS),
)


@pytest.fixture
def national_run(tmp_path: Path, monkeypatch):
    """Runs one stage of run ``RUN_ID`` in a new container, with stand-ins."""

    app = load_app(monkeypatch)
    install = install_fake_runner(app, tmp_path, monkeypatch)
    calls = tmp_path / "calls.jsonl"
    calls.touch()
    monkeypatch.setenv("MICROCOSM_STAND_IN_CALLS", str(calls))
    # Modal's default disk quota, so the free space of the machine that runs
    # the tests does not decide whether a stage is refused.
    quota = 512 * 1024**3
    monkeypatch.setattr(
        app.shutil,
        "disk_usage",
        lambda _directory: types.SimpleNamespace(total=quota, used=0, free=quota),
    )
    staged = tmp_path / "inputs" / "cas" / "sha256" / FAKE_SHA
    for name in ("us-national-reference", PREFLIGHT, CERTIFICATION) + (
        "us-national-dry-run",
        "us-national-release",
    ):
        # The stand-ins read no donor file, so none is pinned to a real one.
        tool = dataclasses.replace(plan_lib.TOOLS[name], home_seeds=())
        install(tool)
        program = tmp_path / "repo" / tool.script
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_text(STAND_IN_PROGRAM)
        for role in tool.inputs:
            (staged / f"{role}.bin").write_bytes(FAKE_PAYLOAD)

    def run_stage(tool: str, stage: str, **plan: object) -> dict:
        shutil.rmtree(tmp_path / "work")
        (tmp_path / "work").mkdir()
        time.sleep(1.1)  # receipts are named and ordered to the second
        return app._run_stage(_plan_data(tool, stage, **plan))

    run_stage.calls = lambda: [
        json.loads(line) for line in calls.read_text().splitlines()
    ]
    run_stage.state = tmp_path / "runs" / "runs" / RUN_ID / "state"
    return run_stage


def _build(national_run) -> None:
    for tool, stage, options in BUILD_STAGES:
        assert national_run(tool, stage, options=options)["status"] == "COMPLETED"


def test_all_six_national_stages_run_under_one_run_id(national_run) -> None:
    _build(national_run)
    certified = national_run(CERTIFICATION, "certify")
    checked = national_run(PREFLIGHT, "preflight-release")

    assert (certified["status"], checked["status"]) == ("COMPLETED", "COMPLETED")
    # Only the two programs that read the published build from the public
    # release repository run without HF_HUB_OFFLINE.
    assert [(call["script"], call["offline"]) for call in national_run.calls()] == [
        ("resolve_us_reference.py", None),
        ("preflight_us_release_gates.py", "1"),
        ("dry_run_us_release_gates.py", "1"),
        ("build_us_fiscal_refresh_release.py", "1"),
        ("certify_build.py", None),
        ("preflight_us_release_gates.py", "1"),
    ]
    # What publishing reads, the release folder and the dataset, is on the
    # runs volume and matches certification's receipt.
    listed = {item["path"] for item in certified["outputs"]}
    assert {
        BUILD_RECORD,
        RELEASE_CHECKS["preflight-release"],
        "build-folder/artifacts/microcosm_us_2024.h5",
    } <= listed
    assert certified["outputs_not_mirrored"] == []
    assert (
        plan_lib.verify_receipt(
            certified,
            national_run.state,
            prefix="build-folder",
            strict=True,
            require_completed=True,
        )
        == []
    )
    assert (national_run.state / "preflight-release.json").is_file()


def test_an_evidence_certification_is_checked_by_its_own_stage(national_run) -> None:
    _build(national_run)
    assert (
        national_run(CERTIFICATION, "certify", options={"evidence_release": True})[
            "status"
        ]
        == "COMPLETED"
    )
    # Certification wrote no national release, so its check has nothing to read.
    with pytest.raises(plan_lib.PlanError, match=RELEASE_CHECKS["preflight-release"]):
        national_run(PREFLIGHT, "preflight-release")
    checked = national_run(PREFLIGHT, "preflight-evidence-release")
    assert checked["status"] == "COMPLETED"
    assert (national_run.state / "preflight-evidence-release.json").is_file()


def test_a_refused_certification_can_run_again_and_an_at_risk_check_reports(
    national_run,
) -> None:
    _build(national_run)
    refused = national_run(
        CERTIFICATION, "certify", env={"MICROCOSM_STAND_IN_REFUSES": "1"}
    )
    assert (refused["status"], refused["returncode"]) == ("FAILED", 1)
    certified = national_run(CERTIFICATION, "certify")
    assert certified["status"] == "COMPLETED"

    # Exit 2 means that the release check found only risks. The runner calls
    # every code but 0 a failure, so publishing goes by certify's receipt.
    checked = national_run(
        PREFLIGHT, "preflight-release", env={"MICROCOSM_STAND_IN_CHECK_EXIT": "2"}
    )
    assert (checked["status"], checked["returncode"]) == ("FAILED", 2)
    assert (national_run.state / "preflight-release.json").is_file()
    assert (
        plan_lib.verify_receipt(
            certified,
            national_run.state,
            prefix="build-folder",
            strict=True,
            require_completed=True,
        )
        == []
    )


@pytest.mark.parametrize(
    ("tool", "stage", "needed"),
    [
        (CERTIFICATION, "certify", BUILD_RECORD),
        *((PREFLIGHT, stage, needed) for stage, needed in RELEASE_CHECKS.items()),
    ],
)
def test_a_stage_without_the_folder_it_reads_is_refused(
    national_run, tool: str, stage: str, needed: str
) -> None:
    with pytest.raises(plan_lib.PlanError, match=needed):
        national_run(tool, stage)
    assert national_run.calls() == []
