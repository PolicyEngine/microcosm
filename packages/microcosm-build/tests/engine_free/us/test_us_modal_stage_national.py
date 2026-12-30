"""The US national build's stages on the Modal runner.

Four tools run under one run ID, one stage each: the export input-mass
reference, the base check, the build's dry run and the build. The planned
commands are compared with Route A's own (``tools/route_a/route_a.sh``) and
given to the four programs' own argument parsers. The run itself uses small
stand-in programs and local directories: no Modal, no network, no engine.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import time
import types
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pytest

from microcosm.data import release_certification
from test_support.microcosm_build.route_a_driver import (
    ROUTE_A_TOOLS,
    run_driver_settings,
)
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    COMMIT,
    ROOT,
    install_fake_runner,
    load_app,
    plan_lib,
)

REFERENCE = "us-national-reference"
BASE_CHECK = "us-national-preflight"
DRY_RUN = "us-national-dry-run"
BUILD = "us-national-release"
#: The stages before certification, by tool, in the order a run starts them.
NATIONAL_STAGES = {
    REFERENCE: "reference",
    BASE_CHECK: "preflight-base",
    DRY_RUN: "release-dry-run",
    BUILD: "release",
}
RELEASE_TOOLS = (DRY_RUN, BUILD)
#: Each stage's program.
PROGRAMS = {
    REFERENCE: "tools/resolve_us_reference.py",
    BASE_CHECK: "tools/preflight_us_release_gates.py",
    DRY_RUN: "tools/dry_run_us_release_gates.py",
    BUILD: "tools/build_us_fiscal_refresh_release.py",
}
RUN_ID = "us-national-20261224"
RELEASE_ID = "populace-us-2024-national-test"
#: The options of a full (dense) build: the ``RELEASE_EXTRA_ARGS`` of
#: ``route_a.env.example``, and the build ID Route A makes itself.
DENSE_OPTIONS = {
    "release_id": RELEASE_ID,
    "target_surface": "national_state",
    "maximum_microsim_batch_size": 2000,
    "dense_default_dataset": True,
}
#: The options of a sparse build, as Route A's sparse release passes them.
SPARSE_OPTIONS = {
    "release_id": RELEASE_ID,
    "target_surface": "national_state",
    "maximum_microsim_batch_size": 2000,
    "l0_target_records": 57_000,
    "max_weight_ratio": 10.0,
    "target_loss_multiplier": ["first.target@2024=4", "second.target@2024=0.5"],
}
#: The files the build downloads when its cache lacks them, by the helper that
#: Route A's ``prefetch`` step calls for each, and the plan input of each.
DONOR_INPUTS = {
    "fetch_scf_2022_summary_extract": "scf_2022_summary_dta",
    "fetch_scf_2022_full_extract": "scf_2022_full_dta",
    "fetch_sipp_2023_financial_asset_donor": "sipp_2023_csv",
    "fetch_sipp_2023_tip_donor": "sipp_2023_tips_csv",
    "fetch_org_2024_donor": "org_2024_wages_gz",
}
SCF_2025_INPUTS = ("scf_2025_summary_dta", "scf_2025_full_dta")
FILENAMES = {
    "base_h5": "base_populace_us_2024_puf_support.h5",
    "ledger_facts": "consumer_facts.jsonl",
    "ssi_take_up_prior_weights": "ssi_take_up_prior_weights.json",
    "sample_receipt": "sample_receipt.json",
}
#: The state files the reference's stage leaves for the later stages.
REFERENCE_FILES = ("reference/input_mass_reference.json", "reference/reference.json")
#: The file the build writes last, which certification starts from.
BUILD_RECORD = "build-folder/build_record.json"


def _tool(name: str) -> plan_lib.ToolSpec:
    tool = plan_lib.TOOLS.get(name)
    assert tool is not None, f"tool {name} is not registered"
    return tool


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _plan_data(name: str, *, extra_inputs: tuple[str, ...] = (), **overrides) -> dict:
    """A plan for one national stage, with every input the stage requires."""

    tool = _tool(name)
    stage = NATIONAL_STAGES[name]
    pins = {seed.input: seed.sha256 for seed in tool.home_seeds}
    names = {seed.input: Path(seed.path).name for seed in tool.home_seeds}
    inputs = {}
    for role in (*tool.stages[stage].required_inputs, *extra_inputs):
        sha256 = pins.get(role, _digest(role))
        filename = names.get(role) or FILENAMES[role]
        inputs[role] = {
            "uri": f"volume://cas/sha256/{sha256}/{filename}",
            "sha256": sha256,
        }
    data = {
        "schema": plan_lib.PLAN_SCHEMA,
        "tool": name,
        "stage": stage,
        "run_id": RUN_ID,
        "source": {"commit": COMMIT, "branch": "main"},
        "inputs": inputs,
        "options": dict(DENSE_OPTIONS) if name in RELEASE_TOOLS else {},
    }
    data.update(overrides)
    return data


def _planned(name: str, **overrides) -> list[str]:
    """The planned command's arguments, after ``python -B <script>``."""

    argv = plan_lib.planned_argv(plan_lib.parse_plan(_plan_data(name, **overrides)))
    assert argv[:3] == [f"{plan_lib.IMAGE_VENV}/bin/python", "-B", PROGRAMS[name]]
    return argv[3:]


def _settings(arguments: list[str]) -> dict[str, list[str]]:
    """Each flag with every value it is given, whatever the flags' order."""

    settings: dict[str, list[str]] = {}
    for token in arguments:
        if token.startswith("--"):
            flag = token
            settings.setdefault(flag, [])
        else:
            settings[flag].append(token)
    return settings


@functools.cache
def _program(name: str):
    """One program of the checkout, loaded from its file."""

    path = ROOT / PROGRAMS[name]
    spec = importlib.util.spec_from_file_location(f"{path.stem}_for_plans", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Registration                                                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", NATIONAL_STAGES)
def test_every_national_step_has_a_modal_stage(name: str) -> None:
    tool = _tool(name)
    assert tool.script == PROGRAMS[name]
    assert NATIONAL_STAGES[name] in tool.stages
    stage = tool.stages[NATIONAL_STAGES[name]]
    if name in RELEASE_TOOLS:
        assert stage.resources is plan_lib.ACS_STAGING
        assert (stage.resources.cpu, stage.resources.memory_gib) == (16.0, 80.0)
        # Route A's own admission floor for the build (route_a.sh, section 6).
        assert stage.min_free_disk_gib == 45
    else:
        assert stage.resources is plan_lib.LIGHT
    # The whole state is copied, the build's checkpoints included: the runner
    # refuses a later stage of a run whose receipt left files behind.
    assert not stage.rest_is_resume_state


def test_all_five_steps_before_certification_have_a_modal_stage() -> None:
    # The base is a run of its own: its receipt keeps its checkpoints off the
    # volume, so no other stage can follow it under one run ID.
    steps = ("us-puf-support-base-block-v1", *NATIONAL_STAGES)
    assert [name for name in steps if name in plan_lib.TOOLS] == list(steps)


def test_national_stages_can_share_one_run_id() -> None:
    # The runner names logs, receipts, attempts and telemetry by run and
    # stage, so tools that share a run ID need different stage names.
    stages = [stage for name in NATIONAL_STAGES for stage in _tool(name).stages]
    assert len(set(stages)) == len(stages)
    telemetry = {
        plan_lib.telemetry_run_id(plan_lib.parse_plan(_plan_data(name)))
        for name in NATIONAL_STAGES
    }
    assert telemetry == {f"{RUN_ID}.{stage}" for stage in NATIONAL_STAGES.values()}


# --------------------------------------------------------------------------- #
# The planned commands                                                         #
# --------------------------------------------------------------------------- #


def _route_a_release(tmp_path: Path, *, sample: bool) -> tuple[list[str], str, str]:
    """Route A's build command, and the facts and SSI digests it pins.

    ``release_command`` of ``route_a.sh`` with ``ROUTE_A_STAGING=0`` and the
    ``RELEASE_EXTRA_ARGS`` of ``route_a.env.example``.
    """

    example = shlex.quote(str(ROUTE_A_TOOLS / "route_a.env.example"))
    commands = f"""
unset RELEASE_EXTRA_ARGS
. {example}
W=/fixture/worktree
PY=/fixture/python
BASE_H5=/fixture/base.h5
REL_OUT=/fixture/release-out
REL_CKPT=/fixture/release-checkpoints
RID=route-a-build
SAMPLE_RECEIPT=/fixture/sample_receipt.json
MODE={"sample" if sample else "run"}
release_command
printf '%s\\0' "$FEED_SHA" "$SSI_SHA" "${{RELEASE_ARGV[@]}}"
"""
    result = run_driver_settings(
        tmp_path,
        {"ROUTE_A_STAGING": "0"},
        commands,
        environment={"HOME": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr.decode()
    facts, ssi, *argv = result.stdout.decode().rstrip("\0").split("\0")
    script = argv.index(PROGRAMS[BUILD])
    return argv[script + 1 :], facts, ssi


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("name", RELEASE_TOOLS)
def test_the_planned_build_passes_route_a_s_settings(
    tmp_path: Path, name: str, sample: bool
) -> None:
    data = _plan_data(name, extra_inputs=("sample_receipt",) if sample else ())
    route_a_arguments, facts, ssi = _route_a_release(tmp_path, sample=sample)
    for role, sha256 in (("ledger_facts", facts), ("ssi_take_up_prior_weights", ssi)):
        data["inputs"][role] = {
            "uri": f"volume://cas/sha256/{sha256}/{FILENAMES[role]}",
            "sha256": sha256,
        }
    planned = plan_lib.planned_argv(plan_lib.parse_plan(data))[3:]
    if name == DRY_RUN:
        # The dry run's own arguments, then the build's after "--".
        separator = planned.index("--")
        assert planned[:separator] == [
            "--json-out",
            f"{plan_lib.WORK_ROOT}/state/release-dry-run.json",
        ]
        planned = planned[separator + 1 :]
    modal, route_a = _settings(planned), _settings(route_a_arguments)

    # Route A names no --staging-run-id: its telemetry takes the build ID.
    assert set(modal) - set(route_a) == {"--staging-run-id"}
    assert set(route_a) - set(modal) == set()
    different = {flag for flag in route_a if modal[flag] != route_a[flag]}
    paths = {flag for flag in different if "".join(route_a[flag]).startswith("/")}
    assert different - paths == {"--release-id"}
    assert all(modal[flag][0].startswith(f"{plan_lib.WORK_ROOT}/") for flag in paths)
    assert "--no-staging" in modal
    assert modal["--seed"] == ["0"]
    assert modal["--staging-run-id"] == [f"{RUN_ID}.release"]
    assert ("--sample-receipt" in modal) is sample


def test_the_dry_run_checks_the_command_the_build_runs() -> None:
    dry_run = _planned(DRY_RUN)
    assert dry_run[dry_run.index("--") + 1 :] == _planned(BUILD)


def test_planned_paths_keep_one_run_s_files_apart() -> None:
    state = f"{plan_lib.WORK_ROOT}/state"
    record = f"{state}/reference/input_mass_reference.json"
    assert _planned(REFERENCE) == ["--output-dir", f"{state}/reference"]
    assert _planned(REFERENCE, options={"reference_build": "an-earlier-build"}) == [
        "--output-dir",
        f"{state}/reference",
        "--build",
        "an-earlier-build",
    ]
    base_check = _settings(_planned(BASE_CHECK))
    assert base_check == {
        "--base-h5": [f"{plan_lib.WORK_ROOT}/inputs/base_h5/{FILENAMES['base_h5']}"],
        "--ledger-facts": [
            f"{plan_lib.WORK_ROOT}/inputs/ledger_facts/{FILENAMES['ledger_facts']}"
        ],
        "--ledger-facts-sha256": [_digest("ledger_facts")],
        "--export-input-mass-reference-record": [record],
        "--new-lineage": [],
        "--json-out": [f"{state}/preflight-base.json"],
    }
    build = _settings(_planned(BUILD))
    assert build["--export-input-mass-reference-record"] == [record]
    assert build["--out"] == [f"{state}/build-folder"]
    assert build["--checkpoint-root"] == [f"{state}/release-checkpoints"]


@pytest.mark.parametrize(
    ("name", "options"),
    [
        (REFERENCE, {}),
        (REFERENCE, {"reference_build": "an-earlier-build"}),
        (BASE_CHECK, {}),
        (DRY_RUN, DENSE_OPTIONS),
        (
            DRY_RUN,
            dict(DENSE_OPTIONS, target_family_loss_multiplier=["ssa=4", "irs=2"]),
        ),
        (DRY_RUN, SPARSE_OPTIONS),
        (BUILD, DENSE_OPTIONS),
        (BUILD, dict(DENSE_OPTIONS, target_family_loss_multiplier=["ssa=4", "irs=2"])),
        (BUILD, {**DENSE_OPTIONS, "scf_education_debt": True}),
        (BUILD, SPARSE_OPTIONS),
    ],
)
def test_each_planned_command_passes_its_program_s_own_parser(
    name: str, options: dict
) -> None:
    extra = SCF_2025_INPUTS if options.get("scf_education_debt") else ()
    arguments = _planned(name, options=options, extra_inputs=extra)
    if name == BASE_CHECK:
        # main() lifts the required selection source for --new-lineage.
        parser = _program(name)._parser(selection_source_required=False)
        assert parser.parse_args(arguments).new_lineage is True
        return
    if name == REFERENCE:
        parsed = _program(name)._parse_args(arguments)
        assert parsed.build == options.get("reference_build")
        return
    if name == DRY_RUN:
        separator = arguments.index("--")
        own = _program(name)._parser().parse_args(arguments[:separator])
        arguments = _program(name).build_release_argv(
            arguments[separator + 1 :], json_out=own.json_out, overrides={}, margins={}
        )
    parsed = _program(BUILD)._parse_args(arguments)
    assert parsed.no_staging is True
    assert parsed.release_id == RELEASE_ID
    assert parsed.target_surface == "national_state"
    assert parsed.maximum_microsim_batch_size == 2000
    assert parsed.dense_default_dataset is bool(options.get("dense_default_dataset"))
    assert parsed.scf_education_debt is bool(options.get("scf_education_debt"))
    if "target_family_loss_multiplier" in options:
        assert parsed.target_family_loss_multipliers == {"ssa": 4, "irs": 2}
    if options is SPARSE_OPTIONS:
        assert parsed.l0_target_records == 57_000
        assert parsed.max_weight_ratio == 10.0
        assert len(parsed.target_loss_multipliers) == 2
    # The program reports under the ID the runner gives a stage of this name.
    telemetry_run_id = _program(BUILD)._telemetry_run_id(
        parsed, timestamp=datetime.now(UTC)
    )
    assert telemetry_run_id == f"{RUN_ID}.{NATIONAL_STAGES[name]}"


@pytest.mark.parametrize("name", RELEASE_TOOLS)
def test_a_sample_plan_passes_the_build_s_own_parser(name: str, tmp_path: Path) -> None:
    base = tmp_path / "sampled.h5"
    base.write_bytes(b"sampled base")
    receipt = tmp_path / "receipt" / "sample_receipt.json"
    receipt.parent.mkdir()
    receipt.write_text(
        json.dumps(
            {
                "kind": "us_base_source_household_sample",
                "schema_version": 1,
                "output": {"sha256": hashlib.sha256(b"sampled base").hexdigest()},
                "source": {"sha256": _digest("full base")},
                "design": {"fraction": 0.05, "seed": 0},
                "selection": {"households": 6000, "source_households": 3000},
            }
        )
    )
    options = {**DENSE_OPTIONS, "release_id": "populace-us-2024-sample-5pct"}
    arguments = _planned(name, options=options, extra_inputs=("sample_receipt",))
    if name == DRY_RUN:
        arguments = arguments[arguments.index("--") + 1 :]
    placed = {"--base-h5": str(base), "--sample-receipt": str(receipt)}
    for flag, local in placed.items():
        arguments[arguments.index(flag) + 1] = local
    parsed = _program(BUILD)._parse_args(arguments)
    assert parsed.sample["households"] == 6000
    assert parsed.maximum_microsim_batch_size == 2000


# --------------------------------------------------------------------------- #
# What a plan may and must say                                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", RELEASE_TOOLS)
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"release_id": None}, "release_id"),
        ({"maximum_microsim_batch_size": None}, "maximum_microsim_batch_size"),
        ({"target_surface": None}, "target_surface"),
        ({"dense_default_dataset": None}, "exactly one of"),
        ({"dense_default_dataset": False}, "exactly one of"),
        ({"l0_target_records": 57_000}, "exactly one of"),
        ({"scf_education_debt": True}, "scf_2025_summary_dta"),
        ({"target_family_loss_multiplier": "ssa=4"}, "must be a list"),
        ({"target_family_loss_multiplier": []}, "at least one item"),
        # Route A's rule for a sparse build (SPARSE_MAX_WEIGHT_RATIO). The build would
        # refuse some of these, but only after it has compiled its targets.
        ({"max_weight_ratio": 1.0}, "max_weight_ratio.*above 1"),
        ({"max_weight_ratio": -10.0}, "max_weight_ratio.*above 1"),
        ({"max_weight_ratio": float("nan")}, "max_weight_ratio.*above 1"),
        ({"max_weight_ratio": float("inf")}, "max_weight_ratio.*above 1"),
    ],
)
def test_a_build_plan_must_state_its_settings(
    name: str, options: dict, message: str
) -> None:
    merged = {**DENSE_OPTIONS, **options}
    data = _plan_data(
        name, options={key: value for key, value in merged.items() if value is not None}
    )
    with pytest.raises(plan_lib.PlanError, match=message):
        plan_lib.parse_plan(data)


@pytest.mark.parametrize("name", RELEASE_TOOLS)
@pytest.mark.parametrize(
    "release_id",
    [
        RUN_ID,
        "microcosm-us-2024-national",
        "microcosm-us-2024-evidence",
        "populace-us-2024-evidence-test",
    ],
)
def test_a_plan_refuses_a_build_id_that_the_build_refuses(
    name: str, release_id: str
) -> None:
    # The build checks its ID only after it has read the base, so neither its
    # parser nor the check would find a wrong one.
    with pytest.raises(ValueError):
        _program(BUILD)._assert_us_release_id(release_id)
    _program(BUILD)._assert_us_release_id(RELEASE_ID)
    data = _plan_data(name, options={**DENSE_OPTIONS, "release_id": release_id})
    with pytest.raises(plan_lib.PlanError, match="release_id.*populace-us-"):
        plan_lib.parse_plan(data)


@pytest.mark.parametrize("name", RELEASE_TOOLS)
@pytest.mark.parametrize(
    ("release_id", "accepted"),
    [
        ("populace-us-2024-0a1b2c3-0123456789ab-20261224T100000Z", True),
        ("populace-us-2024-" + "x" * 102, True),
        ("populace-us-2024-" + "x" * 103, False),
        ("populace-us-2024-0a1b2c3-2026-12-24T10:00:00Z", False),
        ("populace-us-2024-national/test", False),
        ("populace-us-2024-national test", False),
        ("populace-us-2024-national\n", False),
    ],
)
def test_a_plan_accepts_the_build_ids_that_certification_accepts(
    name: str, release_id: str, accepted: bool
) -> None:
    # The build doesn't check these. Certification would refuse the finished
    # build, whose record holds the ID. An evidence release makes it longer.
    published = _program(BUILD)._evidence_build_id(release_id)
    pattern = release_certification._BUILD_ID_RE
    assert bool(pattern.fullmatch(published)) is accepted
    data = _plan_data(name, options={**DENSE_OPTIONS, "release_id": release_id})
    if accepted:
        assert plan_lib.parse_plan(data).options["release_id"] == release_id
    else:
        with pytest.raises(plan_lib.PlanError, match="release_id"):
            plan_lib.parse_plan(data)


@pytest.mark.parametrize("missing", SCF_2025_INPUTS)
def test_education_debt_needs_both_2025_files(missing: str) -> None:
    options = {**DENSE_OPTIONS, "scf_education_debt": True}
    data = _plan_data(BUILD, options=options, extra_inputs=SCF_2025_INPUTS)
    assert plan_lib.parse_plan(data).options["scf_education_debt"] is True
    del data["inputs"][missing]
    with pytest.raises(plan_lib.PlanError, match=missing):
        plan_lib.parse_plan(data)


def _build_flags() -> list[str]:
    """Every flag that the build's ``_parse_args`` adds under a literal name."""

    tree = ast.parse((ROOT / PROGRAMS[BUILD]).read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_args"
    )
    return sorted(
        {
            call.args[0].value
            for call in ast.walk(function)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "add_argument"
            and isinstance(call.args[0], ast.Constant)
        }
    )


@pytest.mark.parametrize("name", RELEASE_TOOLS)
def test_a_plan_cannot_pass_a_flag_that_route_a_refuses(
    tmp_path: Path, name: str
) -> None:
    flags = _build_flags()
    assert "--allow-unpinned-feed" in flags
    result = run_driver_settings(
        tmp_path,
        {"DENSE_RELEASE_D122": "1"},
        # The driver's own fail also writes to its log.
        "fail() { exit 1; }\n"
        "for flag in " + " ".join(flags) + "; do\n"
        "  (RELEASE_EXTRA_ARGS=$flag; refuse_bad_release_args) >/dev/null 2>&1 "
        '|| echo "$flag"\ndone\n',
    )
    refused = set(result.stdout.decode().split())
    assert {"--no-staging", "--release-id", "--allow-unpinned-feed"} <= refused
    tool = _tool(name)
    assert refused - {"--release-id"} <= tool.owned_flags
    # The two that a plan may set, and no option that reaches an owned flag.
    options = {option.flag for option in tool.options.values()}
    assert {"--release-id", "--dense-default-dataset"} <= options
    for key, option in tool.options.items():
        assert (
            plan_lib.option_flag_problem(key, option.flag, tool.owned_flags) is None
        ), key
    # Every flag the runner writes itself is one no plan can write.
    assert set(_settings(_planned(name))) - options - {"--"} <= tool.owned_flags


def test_the_build_still_has_every_flag_that_its_plans_offer_or_withhold() -> None:
    flags = set(_build_flags())
    offered = {option.flag for option in _tool(BUILD).options.values()}
    assert sorted(offered - flags) == []
    assert sorted(plan_lib.US_NATIONAL_RELEASE_WITHHELD_FLAGS - flags) == []


@pytest.mark.parametrize("name", [BASE_CHECK, *RELEASE_TOOLS])
def test_no_option_can_change_how_a_program_s_checks_run(name: str) -> None:
    # The base check and the build take --checks, which can leave their checks
    # out, and the dry run passes the build's arguments on.
    problem = plan_lib.option_flag_problem(
        "checks", "--checks", _tool(name).owned_flags
    )
    assert problem == "option 'checks' maps to runner-owned flag --checks"


# --------------------------------------------------------------------------- #
# The donor files                                                              #
# --------------------------------------------------------------------------- #


def test_the_build_s_donor_files_are_the_ones_route_a_downloads() -> None:
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    prefetch = source[source.index("write_config prefetch ") :]
    prefetch = prefetch[: prefetch.index("run_stage prefetch")]
    assert set(re.findall(r"fetch_\w+", prefetch)) == set(DONOR_INPUTS)
    for name in RELEASE_TOOLS:
        tool = _tool(name)
        required = tool.stages[NATIONAL_STAGES[name]].required_inputs
        seeded = {seed.input for seed in tool.home_seeds}
        assert set(DONOR_INPUTS.values()) <= set(required)
        assert seeded == {*DONOR_INPUTS.values(), *SCF_2025_INPUTS, "asec_2023_archive"}
        assert "asec_2023_archive" not in required
        # The 2025 files are read only with --scf-education-debt.
        assert not set(SCF_2025_INPUTS) & set(required)


@pytest.mark.parametrize("role", [*DONOR_INPUTS.values(), "asec_2023_archive"])
def test_a_build_plan_needs_every_donor_file_at_its_pinned_digest(role: str) -> None:
    data = _plan_data(BUILD, extra_inputs=("asec_2023_archive",))
    plan_lib.parse_plan(data)
    changed = {**data, "inputs": dict(data["inputs"])}
    changed["inputs"][role] = {
        "uri": f"volume://cas/sha256/{'e' * 64}/other.bin",
        "sha256": "e" * 64,
    }
    with pytest.raises(plan_lib.PlanError, match="pins that file"):
        plan_lib.parse_plan(changed)
    del changed["inputs"][role]
    if role == "asec_2023_archive":
        plan_lib.parse_plan(changed)
    else:
        with pytest.raises(plan_lib.PlanError, match=role):
            plan_lib.parse_plan(changed)


def test_the_2025_wealth_files_are_read_from_the_cache_without_a_download(
    tmp_path: Path, monkeypatch
) -> None:
    from microcosm.build.us_runtime import scf_education_debt

    seeds = {seed.input: seed for seed in _tool(BUILD).home_seeds}
    pinned = {
        "scf_2025_summary_dta": scf_education_debt.SCF_2025_SUMMARY_EXTRACT,
        "scf_2025_full_dta": scf_education_debt.SCF_2025_FULL_EXTRACT,
    }
    monkeypatch.setenv("HOME", str(tmp_path))

    def refuse_download(*_args, **_kwargs):
        raise AssertionError("the program tried to download a donor file")

    monkeypatch.setattr(urllib.request, "urlopen", refuse_download)
    for role, public_file in pinned.items():
        assert seeds[role].sha256 == public_file.member_sha256
        payload = role.encode()
        cached = tmp_path / seeds[role].path
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(payload)
        stand_in = dataclasses.replace(
            public_file, member_sha256=hashlib.sha256(payload).hexdigest()
        )
        assert scf_education_debt.fetch_scf_public_file(stand_in) == cached


# --------------------------------------------------------------------------- #
# What an earlier stage must have written, and the reference's Hub access      #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", [BASE_CHECK, DRY_RUN, BUILD])
def test_a_stage_refuses_a_run_without_the_reference(tmp_path: Path, name: str) -> None:
    plan = plan_lib.parse_plan(_plan_data(name))
    assert [item.path for item in plan.stage_spec.needs_state] == list(REFERENCE_FILES)
    problems = plan_lib.prior_state_problems(plan, tmp_path, None)
    assert len(problems) == 2
    for problem, path in zip(problems, REFERENCE_FILES, strict=True):
        assert path in problem
        assert REFERENCE in problem
        assert RUN_ID in problem
    (tmp_path / "reference").mkdir()
    # The reference's program writes its resolution record last.
    (tmp_path / REFERENCE_FILES[0]).write_text("{}")
    [problem] = plan_lib.prior_state_problems(plan, tmp_path, None)
    assert REFERENCE_FILES[1] in problem
    (tmp_path / REFERENCE_FILES[1]).write_text("{}")
    assert plan_lib.prior_state_problems(plan, tmp_path, None) == []


def test_the_first_stage_needs_nothing_from_the_run(tmp_path: Path) -> None:
    plan = plan_lib.parse_plan(_plan_data(REFERENCE))
    assert plan_lib.prior_state_problems(plan, tmp_path, None) == []


@pytest.mark.parametrize(
    ("name", "written"), [(REFERENCE, REFERENCE_FILES[1]), (BUILD, BUILD_RECORD)]
)
def test_a_run_holds_one_reference_and_one_build(
    tmp_path: Path, name: str, written: str
) -> None:
    # The build program would write a second build over one that failed its
    # checks, though that one could still be certified as an evidence release.
    for path in (*REFERENCE_FILES, written):
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text("{}")
    plan = plan_lib.parse_plan(_plan_data(name))
    problems = plan_lib.prior_state_problems(plan, tmp_path, None)
    assert len(problems) == 1
    assert written in problems[0]
    assert "new run_id" in problems[0]
    (tmp_path / written).unlink()
    if name == BUILD:
        assert plan_lib.prior_state_problems(plan, tmp_path, None) == []


def test_validate_shows_what_a_stage_needs_writes_once_and_reads_online() -> None:
    build = plan_lib.summarize(plan_lib.parse_plan(_plan_data(BUILD)))
    assert build.get("needs_state") == [
        {"path": path, "written_by": REFERENCE} for path in REFERENCE_FILES
    ]
    assert build["writes_once"] == [BUILD_RECORD]
    assert build["reads_public_hub"] is False
    reference = plan_lib.summarize(plan_lib.parse_plan(_plan_data(REFERENCE)))
    assert reference["needs_state"] == []
    assert reference["writes_once"] == [REFERENCE_FILES[1]]
    assert reference["reads_public_hub"] is True


def test_the_build_is_copied_to_the_volume_before_its_checkpoints() -> None:
    assert _tool(BUILD).stages["release"].mirror_first == ("build-folder",)


# --------------------------------------------------------------------------- #
# Uploading a sampled base                                                     #
# --------------------------------------------------------------------------- #


def _sampled_base(tmp_path: Path, *, described: str = "base.h5") -> Path:
    """A base in the sampler's own folder, with the receipt it writes beside it."""

    folder = tmp_path / "sample"
    folder.mkdir()
    (folder / "base.h5").write_bytes(b"sampled base")
    (folder / "sample_receipt.json").write_text(
        json.dumps(
            {
                "kind": "us_base_source_household_sample",
                "output": {"path": f"/elsewhere/{described}"},
            }
        )
    )
    return folder / "base.h5"


def _upload_plan(name: str, base: Path, *, extra_inputs: tuple[str, ...] = ()):
    data = _plan_data(name, extra_inputs=extra_inputs)
    sha256 = hashlib.sha256(base.read_bytes()).hexdigest()
    data["inputs"]["base_h5"] = {
        "uri": f"volume://cas/sha256/{sha256}/{base.name}",
        "sha256": sha256,
    }
    return plan_lib.parse_plan(data)


@pytest.mark.parametrize("name", RELEASE_TOOLS)
def test_a_sampled_base_is_not_uploaded_for_a_plan_without_its_receipt(
    tmp_path: Path, name: str
) -> None:
    # On Modal each input has a folder of its own, so the build program can't
    # see the receipt beside the base and would record a full build.
    base = _sampled_base(tmp_path)
    with pytest.raises(plan_lib.PlanError, match="sample_receipt"):
        plan_lib.upload_rows(_upload_plan(name, base), {"base_h5": base})
    plan = _upload_plan(name, base, extra_inputs=("sample_receipt",))
    assert len(plan_lib.upload_rows(plan, {"base_h5": base})) == 1


def test_the_runner_and_the_build_look_for_the_same_sample_receipt() -> None:
    build = _program(BUILD)
    assert plan_lib.SAMPLE_RECEIPT_FILENAME == build.US_SAMPLE_RECEIPT_FILENAME
    assert plan_lib.SAMPLE_RECEIPT_KIND == build.US_SAMPLE_RECEIPT_KIND


def test_only_the_file_a_sample_receipt_describes_counts_as_a_sample(
    tmp_path: Path,
) -> None:
    base = _sampled_base(tmp_path, described="another.h5")
    rows = plan_lib.upload_rows(_upload_plan(BUILD, base), {"base_h5": base})
    assert [row["role"] for row in rows] == ["base_h5"]


def test_a_sampled_base_is_not_uploaded_for_the_base_check(tmp_path: Path) -> None:
    # Route A runs no base check on a sample. Once such a file is on the
    # volume, nothing there tells it from a full base.
    base = _sampled_base(tmp_path)
    with pytest.raises(plan_lib.PlanError, match=f"{BASE_CHECK}.*takes no sample"):
        plan_lib.upload_rows(_upload_plan(BASE_CHECK, base), {"base_h5": base})


def test_digest_says_that_a_file_is_a_sampled_base(tmp_path: Path, capsys) -> None:
    base = _sampled_base(tmp_path)
    assert plan_lib.main(["digest", str(base)]) == 0
    printed = capsys.readouterr()
    assert "sample_receipt.json" in printed.err
    assert "sample_receipt.json" not in printed.out
    (base.parent / "sample_receipt.json").unlink()
    assert plan_lib.main(["digest", str(base)]) == 0
    assert capsys.readouterr().err == ""


def test_only_the_reference_step_reads_the_public_hub() -> None:
    readers = [name for name in NATIONAL_STAGES if _tool(name).reads_public_hub]
    assert readers == [REFERENCE]


@pytest.mark.parametrize("inherited", [None, "0", "1"])
def test_a_hub_reader_gets_no_offline_setting_and_no_credential(
    inherited: str | None,
) -> None:
    assert _tool(REFERENCE).reads_public_hub
    base = {"PATH": "/usr/bin", "HF_TOKEN": "must-be-withheld"}
    if inherited is not None:
        base["HF_HUB_OFFLINE"] = inherited
    online, removed = plan_lib.tool_environment(base, {}, reads_public_hub=True)
    assert "HF_HUB_OFFLINE" not in online
    assert "must-be-withheld" not in online.values()
    assert removed == ["HF_TOKEN"]
    offline, _ = plan_lib.tool_environment(base, {})
    assert offline["HF_HUB_OFFLINE"] == "1"


# --------------------------------------------------------------------------- #
# One run of the four stages                                                   #
# --------------------------------------------------------------------------- #

#: What every stand-in program does first.
_STAND_IN_START = """\
import argparse, hashlib, json, os, pathlib, sys
assert "HF_TOKEN" not in os.environ
offline = os.environ.get("HF_HUB_OFFLINE")
if sys.argv[1:] == ["--help"]:
    sys.exit(0)
"""
_STAND_INS = {
    REFERENCE: _STAND_IN_START
    + """\
def _parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--build")
    return parser.parse_args(argv)
if __name__ == "__main__":
    assert offline is None
    args = _parse_args()
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "input_mass_reference.json").write_text('{"totals": 1}')
    (args.output_dir / "reference.json").write_text('{"reference": "stand-in"}')
""",
    BASE_CHECK: _STAND_IN_START
    + """\
if __name__ == "__main__":
    assert offline == "1"
    values = dict(zip(sys.argv[1:], sys.argv[2:]))
    assert pathlib.Path(values["--base-h5"]).read_bytes() == b"base_h5"
    record = pathlib.Path(values["--export-input-mass-reference-record"])
    assert json.loads(record.read_text()) == {"totals": 1}
    pathlib.Path(values["--json-out"]).write_text('{"verdict": "AT-RISK"}')
    sys.exit(2)
""",
    DRY_RUN: _STAND_IN_START
    + """\
if __name__ == "__main__":
    assert offline == "1"
    values = dict(zip(sys.argv[1:], sys.argv[2:]))
    pathlib.Path(values["--json-out"]).write_text(json.dumps(values, sort_keys=True))
""",
    BUILD: _STAND_IN_START
    + """\
def _parse_args(argv=None):
    parser = argparse.ArgumentParser()
    for flag in ("--base-h5", "--out", "--checkpoint-root", "--sample-receipt",
                 "--export-input-mass-reference-record", "--release-id"):
        parser.add_argument(flag, type=pathlib.Path)
    parser.add_argument("--target-surface", choices=("national_state", "full"))
    args, _ = parser.parse_known_args(argv)
    if args.sample_receipt is not None:
        described = json.loads(args.sample_receipt.read_text())["output"]["sha256"]
        if hashlib.sha256(args.base_h5.read_bytes()).hexdigest() != described:
            parser.error("the receipt describes another base")
    return args
if __name__ == "__main__":
    assert offline == "1"
    args = _parse_args()
    cached = sorted(
        str(path.relative_to(pathlib.Path.home()))
        for path in (pathlib.Path.home() / ".cache" / "microcosm").rglob("*")
        if path.is_file()
    )
    assert json.loads(args.export_input_mass_reference_record.read_text())
    # Like the real program, it writes over a build that failed its checks.
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "build_record.json").write_text(
        json.dumps({"build": str(args.release_id), "donors": cached})
    )
    args.checkpoint_root.mkdir(parents=True, exist_ok=True)
    (args.checkpoint_root / "target_frame_checkpoint.h5").write_bytes(b"checkpoint")
    sys.exit(3)
""",
}


@pytest.fixture
def national_runner(tmp_path: Path, monkeypatch):
    """The app on local directories, with stand-ins for the four programs.

    Each donor's pin is replaced by the digest of a few bytes, which stand for
    the file on the inputs volume. ``HOME`` is a temporary directory: the
    runner copies the donors into its cache.
    """

    for name in NATIONAL_STAGES:
        _tool(name)
    app = load_app(monkeypatch)
    install = install_fake_runner(app, tmp_path, monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_TOKEN", "must-be-withheld")
    monkeypatch.setattr(
        app.shutil,
        "disk_usage",
        lambda _path: types.SimpleNamespace(
            total=512 * 1024**3, used=0, free=100 * 1024**3
        ),
    )
    (tmp_path / "repo" / "tools").mkdir()
    for name, source in _STAND_INS.items():
        (tmp_path / "repo" / PROGRAMS[name]).write_text(source)
        tool = plan_lib.TOOLS[name]
        install(
            dataclasses.replace(
                tool,
                home_seeds=tuple(
                    dataclasses.replace(seed, sha256=_digest(seed.input))
                    for seed in tool.home_seeds
                ),
            )
        )
    return app


def _put_inputs(tmp_path: Path, data: dict, **payloads: bytes) -> dict:
    """``data`` with its inputs on the volume; each file holds its role's name."""

    for role, item in data["inputs"].items():
        payload = payloads.get(role, role.encode())
        sha256 = hashlib.sha256(payload).hexdigest()
        filename = item["uri"].rsplit("/", 1)[1]
        item.update(uri=f"volume://cas/sha256/{sha256}/{filename}", sha256=sha256)
        stored = tmp_path / "inputs" / "cas" / "sha256" / sha256 / filename
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_bytes(payload)
    return data


def _new_container(tmp_path: Path) -> None:
    """Another stage starts on an empty work disk and an empty home."""

    shutil.rmtree(tmp_path / "work")
    shutil.rmtree(tmp_path / "home", ignore_errors=True)
    (tmp_path / "work").mkdir()
    time.sleep(1.1)  # a run's latest receipt is told apart by the second


def test_four_stages_run_under_one_run_id(national_runner, tmp_path: Path) -> None:
    receipts = {}
    state = tmp_path / "runs" / "runs" / RUN_ID / "state"
    for name in NATIONAL_STAGES:
        _new_container(tmp_path)
        data = _put_inputs(tmp_path, _plan_data(name, max_wall_seconds=600))
        receipts[name] = national_runner._run_stage(data)
        # Each stage's receipt lists the whole run's state on the volume.
        assert receipts[name]["outputs"] == plan_lib.hash_tree(state)
        assert receipts[name]["outputs_not_mirrored"] == []
    # An exit code that says "finished, but a check failed" leaves a FAILED
    # receipt, and the run's next stage still starts.
    assert {name: receipt["returncode"] for name, receipt in receipts.items()} == {
        REFERENCE: 0,
        BASE_CHECK: 2,
        DRY_RUN: 0,
        BUILD: 3,
    }
    assert {name: receipt["status"] for name, receipt in receipts.items()} == {
        REFERENCE: "COMPLETED",
        BASE_CHECK: "FAILED",
        DRY_RUN: "COMPLETED",
        BUILD: "FAILED",
    }
    written = {
        path.relative_to(state).as_posix()
        for path in state.rglob("*")
        if path.is_file() and path.parent.name != "logs"
    }
    assert written == {
        *REFERENCE_FILES,
        "preflight-base.json",
        "release-dry-run.json",
        BUILD_RECORD,
        "release-checkpoints/target_frame_checkpoint.h5",
    }
    record = json.loads((state / BUILD_RECORD).read_text())
    seeds = {seed.input: seed.path for seed in plan_lib.TOOLS[BUILD].home_seeds}
    assert record["donors"] == sorted(seeds[role] for role in DONOR_INPUTS.values())
    assert "must-be-withheld" not in json.dumps(receipts)


@pytest.mark.parametrize("name", [BASE_CHECK, DRY_RUN, BUILD])
def test_a_stage_without_the_reference_starts_no_attempt(
    national_runner, tmp_path: Path, name: str
) -> None:
    data = _put_inputs(tmp_path, _plan_data(name, max_wall_seconds=600))
    with pytest.raises(plan_lib.PlanError, match="reference/reference.json"):
        national_runner._run_stage(data)
    assert not (tmp_path / "runs" / "runs" / RUN_ID / "attempts").exists()


def test_a_second_build_leaves_the_run_s_first_one_alone(
    national_runner, tmp_path: Path
) -> None:
    state = tmp_path / "runs" / "runs" / RUN_ID / "state"
    for name in (REFERENCE, BUILD):
        _new_container(tmp_path)
        national_runner._run_stage(
            _put_inputs(tmp_path, _plan_data(name, max_wall_seconds=600))
        )
    kept = plan_lib.hash_tree(state)
    _new_container(tmp_path)
    second = _plan_data(
        BUILD,
        max_wall_seconds=600,
        options={**DENSE_OPTIONS, "release_id": f"{RELEASE_ID}-2"},
    )
    with pytest.raises(plan_lib.PlanError, match=BUILD_RECORD):
        national_runner._run_stage(_put_inputs(tmp_path, second))
    assert plan_lib.hash_tree(state) == kept


def test_a_build_that_waited_for_another_one_does_not_replace_it(
    national_runner, tmp_path: Path, monkeypatch
) -> None:
    _new_container(tmp_path)
    reference = _plan_data(REFERENCE, max_wall_seconds=600)
    national_runner._run_stage(_put_inputs(tmp_path, reference))
    _new_container(tmp_path)
    first = _put_inputs(tmp_path, _plan_data(BUILD, max_wall_seconds=600))
    second = _plan_data(
        BUILD,
        max_wall_seconds=600,
        options={**DENSE_OPTIONS, "release_id": f"{RELEASE_ID}-2"},
    )
    waits = []

    def let_the_first_build_finish(*_args, **_options) -> list:
        waits.append("waited")
        if len(waits) == 1:
            assert national_runner._run_stage(first)["returncode"] == 3
            _new_container(tmp_path)
        return []

    monkeypatch.setattr(plan_lib, "live_attempts", let_the_first_build_finish)
    with pytest.raises(national_runner._Refusal, match=BUILD_RECORD):
        national_runner._run_stage(_put_inputs(tmp_path, second))
    record = tmp_path / "runs" / "runs" / RUN_ID / "state" / BUILD_RECORD
    assert json.loads(record.read_text())["build"] == RELEASE_ID
    # Refused before staging, so the time isn't charged to the plan's budget.
    attempts = tmp_path / "runs" / "runs" / RUN_ID / "attempts"
    records = [json.loads(path.read_text()) for path in attempts.glob("*.json")]
    outcomes = sorted(
        (record["outcome"], record["finished"])
        for record in records
        if record["stage"] == "release"
    )
    assert outcomes == [("receipt", True), ("refused", True)]


def test_a_running_attempt_reloads_the_volume_only_under_its_lock(
    national_runner, tmp_path: Path, monkeypatch
) -> None:
    # A reload fails while the attempt's heartbeat has its record open.
    attempts = []
    unlocked = []
    start = national_runner._Attempt.start

    def note_the_attempt(attempt) -> None:
        attempts.append(attempt)
        start(attempt)

    def note_an_unlocked_reload() -> None:
        unlocked.extend(item for item in attempts if not item.lock.locked())

    monkeypatch.setattr(national_runner._Attempt, "start", note_the_attempt)
    national_runner.runs_volume.reload.side_effect = note_an_unlocked_reload
    data = _put_inputs(tmp_path, _plan_data(REFERENCE, max_wall_seconds=600))
    assert national_runner._run_stage(data)["returncode"] == 0
    assert len(attempts) == 1
    assert unlocked == []


def _check(app, monkeypatch, data: dict) -> dict:
    """``check_stage`` with the image's own probes answered."""

    git_state = {
        "head_matches_plan": True,
        "tree_clean": True,
        "branch_verified": True,
        "tool_present": True,
        "tree_files_verified": True,
        "tree_files": [],
    }
    monkeypatch.setattr(app, "_git_state", lambda _plan: git_state)
    monkeypatch.setattr(app, "_write_probe", lambda _plan: {"test": "fast"})
    run = subprocess.run

    def answer_environment_probe(command, **options):
        if "import microcosm.build" in command[-1]:
            return types.SimpleNamespace(returncode=0, stdout="{}", stderr="")
        return run(command, **options)

    monkeypatch.setattr(app.subprocess, "run", answer_environment_probe)
    return app.check_stage(data)


def test_the_check_runs_the_reference_s_parser_with_the_hub_reachable(
    national_runner, tmp_path: Path, monkeypatch
) -> None:
    seen = {}
    parse_check = national_runner._parse_check

    def record_environment(plan, argv, env):
        seen.update(env)
        return parse_check(plan, argv, env)

    monkeypatch.setattr(national_runner, "_parse_check", record_environment)
    report = _check(national_runner, monkeypatch, _plan_data(REFERENCE))
    assert report["ok"], report["problems"]
    assert "HF_HUB_OFFLINE" not in seen
    assert "HF_TOKEN" not in seen


def test_the_check_names_the_file_a_missing_stage_would_have_written(
    national_runner, tmp_path: Path, monkeypatch
) -> None:
    data = _put_inputs(tmp_path, _plan_data(BASE_CHECK))
    report = _check(national_runner, monkeypatch, data)
    assert not report["ok"]
    assert [
        path
        for path in REFERENCE_FILES
        if any(path in problem for problem in report["problems"])
    ] == list(REFERENCE_FILES)


def test_the_check_reports_an_attempt_that_ran_while_the_inputs_were_hashed(
    national_runner, tmp_path: Path, monkeypatch
) -> None:
    data = _put_inputs(tmp_path, _plan_data(BASE_CHECK))
    plan = plan_lib.parse_plan(data)
    folder = tmp_path / "runs" / "runs" / RUN_ID / "attempts"
    folder.mkdir(parents=True)

    def write_record(*, seconds_old: float) -> None:
        record = plan_lib.attempt_record(
            plan,
            "0" * 64,
            attempt_id="20261224T100000000000Z",
            started_epoch=time.time() - 3600,
            last_seen_epoch=time.time() - seconds_old,
            modal={},
        )
        (folder / "running.json").write_text(json.dumps(record))

    check_input = national_runner._check_input

    def hash_for_a_long_time(ref, work):
        # What the container last read of the record is 400 seconds old now.
        write_record(seconds_old=400)
        return check_input(ref, work)

    # The attempt itself is still writing, so a reload brings a new record.
    national_runner.runs_volume.reload.side_effect = lambda: write_record(seconds_old=0)
    monkeypatch.setattr(national_runner, "_check_input", hash_for_a_long_time)
    report = _check(national_runner, monkeypatch, data)
    assert [item["attempt_id"] for item in report["recent_unfinished_attempts"]] == [
        "20261224T100000000000Z"
    ]


def _sample_plan(
    tmp_path: Path, *, name: str = BUILD, base: bytes = b"sampled base", **overrides
) -> dict:
    """A build of a sampled base, whose receipt describes ``b"sampled base"``."""

    receipt = {"output": {"sha256": hashlib.sha256(b"sampled base").hexdigest()}}
    return _put_inputs(
        tmp_path,
        _plan_data(name, extra_inputs=("sample_receipt",), **overrides),
        base_h5=base,
        sample_receipt=json.dumps(receipt).encode(),
    )


@pytest.mark.parametrize("name", RELEASE_TOOLS)
@pytest.mark.parametrize("base", [b"sampled base", b"another base"])
def test_the_argument_check_reads_a_sample_s_receipt_and_base(
    national_runner, tmp_path: Path, name: str, base: bytes
) -> None:
    # The build's parser opens the receipt and hashes the base, so both must
    # be at their planned paths before the check runs it.
    plan = plan_lib.parse_plan(_sample_plan(tmp_path, name=name, base=base))
    env, _ = plan_lib.tool_environment({"PATH": "/usr/bin"}, {})
    result = national_runner._parse_check(plan, plan_lib.planned_argv(plan), env)
    if base == b"sampled base":
        assert result["returncode"] == 0, result
    else:
        assert result["returncode"] != 0
        assert "describes another base" in result["stderr_tail"]
    # Only those two: the check never copies the donor files.
    staged = {path.name for path in (tmp_path / "work").glob("inputs/*")}
    assert staged == {"base_h5", "sample_receipt"}


def test_the_argument_check_reports_a_sample_receipt_that_is_not_on_the_volume(
    national_runner, tmp_path: Path, monkeypatch
) -> None:
    data = _sample_plan(tmp_path)
    receipt = data["inputs"]["sample_receipt"]["uri"].removeprefix("volume://")
    (tmp_path / "inputs" / receipt).unlink()
    report = _check(national_runner, monkeypatch, data)
    assert not report["ok"]
    assert any("sample_receipt" in problem for problem in report["problems"])
    assert not any("parser refuses" in problem for problem in report["problems"])


def test_the_check_copies_no_sample_for_a_run_without_the_reference(
    national_runner, tmp_path: Path, monkeypatch
) -> None:
    report = _check(national_runner, monkeypatch, _sample_plan(tmp_path))
    assert not report["ok"]
    for path in REFERENCE_FILES:
        assert any(path in problem for problem in report["problems"]), path
    assert not (tmp_path / "work" / "inputs").exists()
    # It says why the arguments weren't checked, and doesn't blame the parser.
    assert "not run" in report["tool_argument_parse"]["problem"]
    assert not any("parser refuses" in problem for problem in report["problems"])


@pytest.mark.parametrize("name", RELEASE_TOOLS)
def test_the_check_gives_the_build_s_arguments_to_the_build_s_parser(
    national_runner, tmp_path: Path, name: str
) -> None:
    # The dry run forwards what follows "--" to the build, so a setting the
    # build refuses has to fail the dry run's cheap check too.
    env, _ = plan_lib.tool_environment({"PATH": "/usr/bin"}, {})
    results = []
    for target_surface in ("national_state", "no-such-surface"):
        options = {**DENSE_OPTIONS, "target_surface": target_surface}
        plan = plan_lib.parse_plan(_plan_data(name, options=options))
        results.append(
            national_runner._parse_check(plan, plan_lib.planned_argv(plan), env)
        )
    assert results[0]["returncode"] == 0, results[0]
    assert results[1]["returncode"] != 0
    assert "no-such-surface" in results[1]["stderr_tail"]


def test_a_plan_without_a_sample_copies_nothing_for_the_argument_check(
    national_runner, tmp_path: Path
) -> None:
    plan = plan_lib.parse_plan(_put_inputs(tmp_path, _plan_data(BUILD)))
    env, _ = plan_lib.tool_environment({"PATH": "/usr/bin"}, {})
    result = national_runner._parse_check(plan, plan_lib.planned_argv(plan), env)
    assert result["returncode"] == 0, result
    assert not (tmp_path / "work" / "inputs").exists()


# --------------------------------------------------------------------------- #
# The runbook                                                                  #
# --------------------------------------------------------------------------- #


def _runbook_section() -> str:
    runbook = (ROOT / "docs" / "us-modal-stage-runbook.md").read_text(encoding="utf-8")
    heading = "\n## A US national build on Modal\n"
    assert heading in runbook
    return runbook.split(heading, 1)[1].split("\n## ", 1)[0]


def test_the_runbook_describes_the_national_run_in_order() -> None:
    section = _runbook_section()
    positions = [section.index(f"`{name}`") for name in NATIONAL_STAGES]
    assert positions == sorted(positions)
    for name in NATIONAL_STAGES:
        for option in _tool(name).options:
            assert f"`{option}`" in section, option
        for role in _tool(name).inputs:
            assert f"`{role}`" in section, role


def test_the_runbook_s_example_plan_is_valid_once_its_inputs_are_filled_in() -> None:
    (example,) = re.findall(r"```json\n(.*?)```", _runbook_section(), re.DOTALL)
    data = json.loads(example)
    complete = _plan_data(data["tool"])
    # A build that Modal stops part-way starts again from nothing.
    assert data.pop("nonpreemptible", False) is True
    assert data.keys() == complete.keys()
    assert data["inputs"].keys() < complete["inputs"].keys()
    data["source"] = complete["source"]
    data["inputs"] = complete["inputs"]
    data["options"]["release_id"] = RELEASE_ID
    assert plan_lib.parse_plan(data).options == complete["options"]


def test_the_national_parsers_are_checked_as_registered() -> None:
    # The check calls a parser that takes the arguments themselves. The base
    # check's doesn't, so it runs --help there, and a test above parses it.
    assert {name: _tool(name).parse_function for name in NATIONAL_STAGES} == {
        REFERENCE: "_parse_args",
        BASE_CHECK: None,
        DRY_RUN: "_parse_args",
        BUILD: "_parse_args",
    }
