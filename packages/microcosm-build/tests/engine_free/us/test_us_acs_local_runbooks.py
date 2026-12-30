"""Parse the documented and generated commands without running a build."""

import re
import shlex
from pathlib import Path

import pytest

from microcosm.build import release_publication
from microcosm.build.us_runtime.acs_local_hours import ACS_UNDER15_ZERO_POLICY
from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed
from test_support.microcosm_build.us_acs_local_release_tool import (
    _load,
    load_staging_builder_module,
    load_tool_module,
)
from test_support.paths import paths_for

DOCS = paths_for("microcosm-build").repository / "docs"


def _commands(page):
    source = (DOCS / page).read_text().replace("\\\n  ", " ")
    lines = [line.strip() for line in source.splitlines()]
    exports = dict(
        shlex.split(line, comments=True)[1].split("=", 1)
        for line in lines
        if line.startswith("export ")
    )
    # A short invented solve for the operator-supplied district step count.
    exports["DISTRICT_EPOCHS"] = "12"
    return [
        shlex.split(
            re.sub(
                r"\$\{(DISTRICT_EPOCHS):[^}]+\}|\$([A-Z_][A-Z_0-9]*)",
                lambda m: exports[m[1] or m[2]],
                line.removeprefix("clean && "),
            )
        )
        for line in lines
        if line.removeprefix("clean && ").startswith(
            ("uv run --no-sync python tools/", "uv run --no-sync microcosm-", "r2 --")
        )
    ]


@pytest.mark.parametrize(
    "page, share, mode, levels, cap, steps",
    [
        (
            "us-county-files-final-build.md",
            0.5,
            "state_county",
            "state,cd,county",
            10,
            1500,
        ),
        ("us-state-district-files-build.md", 0.8, "state_cd", "state,cd", 1, 12),
    ],
)
def test_local_runbook(page, share, mode, levels, cap, steps):
    release = load_tool_module()
    stages = []
    checks = []
    staging = common = None
    for command in _commands(page):
        if command[0] == "r2":
            assert staging is not None and common is not None
            args = release._parse_args(command[1:] + common)
            stages.append(args.stage)
            assert args.staging_h5 == staging.out_h5
            assert args.staging_summary == staging.summary
            assert args.ladder == staging.puma_ladder
            assert args.families == "snap,medicaid,soi,age,aca,ssa"
            assert (args.soi_mode, args.geographies) == (mode, levels)
            assert (args.target_loss_cap, args.epochs) == (cap, steps)
            if args.stage == "materialize":
                assert args.donor_snap_take_up.name == "us_snap_state_take_up.json"
                assert args.feed_sha256 == load_us_chronicle_feed().facts_sha256
                if mode == "state_cd":
                    assert args.cd_holdout_fraction == 0.1
                    assert args.county_facts is None
        elif command[3] == "microcosm-publish-release-build":
            assert release_publication._parser().parse_args(command[4:]).preflight_only
            checks.append("preflight")
        else:
            name = Path(command[4]).stem
            if name == "build_us_acs_multispine_base":
                staging = load_staging_builder_module()._legacy._parse_args(command[5:])
                assert staging.acs_share == share
                assert staging.hours_under15_policy == ACS_UNDER15_ZERO_POLICY
                assert staging.donor_release_manifest
            elif name == "build_us_acs_local_release":
                assert command[5] == "$@"
                common = command[6:]
            else:
                check = _load(name)._parse_args(command[5:])
                assert check.staging_summary == staging.summary
                checks.append(name)
    assert stages == ["materialize", "calibrate", "qa", "finalize", "package"]
    expected = ["check_us_acs_local_reviewed_fills"]
    if mode == "state_county":
        expected += ["check_us_acs_county_agi_support", "preflight"]
    assert checks == expected


@pytest.mark.parametrize("share", [0.5, 0.8])
def test_local_refresh_commands(share):
    release = load_tool_module()
    summary = {
        "orchestration": {
            "acs_share": share,
            "provenance": {
                "hours_modeled_completion": {"policy": ACS_UNDER15_ZERO_POLICY}
            },
        }
    }
    command = release.staging_refresh_recipe(summary)
    staged = load_staging_builder_module()._legacy._parse_args(shlex.split(command)[3:])
    assert staged.acs_share == share
    assert staged.hours_under15_policy == ACS_UNDER15_ZERO_POLICY
    command = release.release_refresh_recipe(
        "state_cd", 0.1, families="snap,medicaid,soi,age,aca,ssa"
    )
    args = release._parse_args(shlex.split(command)[3:])
    assert args.staging_h5 == staged.out_h5
    assert args.ladder == staged.puma_ladder
    assert args.donor_snap_take_up == Path("<us_snap_state_take_up.json>")
    assert args.feed_sha256 == load_us_chronicle_feed().facts_sha256
    assert args.stage == "all"


def test_county_rung_example():
    (command,) = _commands("us-acs-local-county-rung.md")
    args = load_tool_module()._parse_args(command[5:])
    assert args.soi_mode == "state_county"
    assert args.donor_snap_take_up.name == "us_snap_state_take_up.json"
    assert args.feed_sha256 == load_us_chronicle_feed().facts_sha256
