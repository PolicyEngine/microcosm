"""The County Files runbook's commands (microcosm#1661).

``docs/us-county-files-final-build.md`` is the one written set of commands for
the County Files build. These tests run its shell blocks under bash with the
tools replaced by a recorder, and parse every recorded command with the tool's
own argument parser, so a flag that a tool drops, or a command that would
leave the county surface, fails here. The command that links the district
build's staging and the one that reads its share run as written, on synthetic
files.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from test_support.microcosm_build.us_acs_local_release_tool import (
    load_staging_builder_module,
    load_tool_module,
)
from test_support.paths import paths_for

_REPOSITORY = paths_for("microcosm-build").repository
_RUNBOOK = _REPOSITORY / "docs" / "us-county-files-final-build.md"
_US = _REPOSITORY / "packages/microcosm-build/src/microcosm/build/us"
_COUNTY_SCOPE = Path(
    "packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts_scope.json"
)
_PLACEHOLDER = "MARIA_TO_SET"
#: María's calls with a variable, at the values a test run fills in: the
#: district build's staging, the tool's default epochs, no SSA multiplier and
#: the district build's worker setting.
_DEFAULT_RULINGS = {
    "ACS_SHARE": "0.8",
    "R2_EPOCHS": "800",
    "R2_SSA_MULTIPLIER": "",
    "MICROCOSM_LOCAL_MATERIALIZE_WORKERS": "3",
}
_RECORD_SEPARATOR = "\x1e"
_NATIONAL_OUT = Path("national-build/release-out/BUILD_ID")
_DONOR_DIR = _NATIONAL_OUT / "releases/microcosm-us-2024-national"
_STAGES = ["materialize", "calibrate", "qa", "finalize", "package"]

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None, reason="the runbook's blocks run under bash"
)


def _blocks() -> list[str]:
    return re.findall(r"```bash\n(.*?)```", _RUNBOOK.read_text(), flags=re.DOTALL)


def _block(marker: str) -> str:
    found = [block for block in _blocks() if marker in block]
    assert len(found) == 1, f"{len(found)} runbook blocks contain {marker!r}"
    return found[0]


def _load(name: str) -> ModuleType:
    path = _REPOSITORY / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"county_runbook_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pin(name: str) -> dict:
    return json.loads((_US / name).read_text())


@pytest.fixture(scope="module")
def release_tool() -> ModuleType:
    return load_tool_module()


class _Shell:
    """Runs runbook blocks under bash, with ``uv`` and ``git`` replaced.

    ``uv run --no-sync python -c ...`` runs the code on this interpreter;
    every other ``uv run`` is recorded and not run, and exits 3 for the stage
    named in ``failing_stage``. ``/usr/bin/time -l`` is dropped: it would
    start the real ``uv``, not the recorder. ``caffeinate`` drops its flags
    and runs its command, as macOS's does while it holds the Mac awake.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.record = tmp_path / "recorded"
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.git_status = ""
        self.failing_stage = "none"

    def _preamble(self) -> str:
        return f"""
uv() {{
  shift 2
  if [ "$1" = python ] && [ "$2" = -c ]; then shift; "{sys.executable}" "$@"; return; fi
  if [ "$1" = python ]; then shift; fi
  printf '%s\\0' "$@" >> "{self.record}"; printf '\\036' >> "{self.record}"
  case " $* " in *" --stage $FAILING_STAGE "*) return 3;; esac
}}
caffeinate() {{ shift; "$@"; }}
git() {{ printf '%s' "$GIT_STATUS"; }}
"""

    def run(self, *blocks: str, extra: str = "") -> subprocess.CompletedProcess:
        text = "\n".join(blocks)
        text = text.replace("/abs/path/", f"{self.root}/")
        text = text.replace("/usr/bin/time -l uv run", "uv run")
        script = self._preamble() + text + "\n" + extra
        return subprocess.run(
            ["bash", "-c", script],
            cwd=_REPOSITORY,
            env={
                "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                "HOME": str(self.home),
                "GIT_STATUS": self.git_status,
                "FAILING_STAGE": self.failing_stage,
            },
            capture_output=True,
            text=True,
            check=False,
        )

    def recorded(self) -> list[list[str]]:
        if not self.record.exists():
            return []
        records = self.record.read_text().split(_RECORD_SEPARATOR)
        return [record.split("\0")[:-1] for record in records if record]

    @property
    def county_run(self) -> Path:
        return self.root / "county-files-build"


@pytest.fixture
def shell(tmp_path: Path) -> _Shell:
    return _Shell(tmp_path)


def _rulings(**overrides: str) -> str:
    values = {**_DEFAULT_RULINGS, **overrides}
    return "\n".join(f"export {name}='{value}'" for name, value in values.items())


def _inputs() -> str:
    return _block("export DONOR_DIR=")


def _settings() -> str:
    return _block("settled()")


_LATER_STAGES = "r2 --stage calibrate \\\n"
_RESUMED_STAGES = "r2 --stage calibrate --resume"
_LINK = 'ln "$DISTRICT_RUN'
_SHARE_READING = 'share = s["orchestration"]["acs_share"]'


def _r2_block() -> str:
    """The stage commands of step 3: the functions, materialize, the rest."""

    return "\n".join(
        (
            _block("r2() {"),
            _block("r2 --stage materialize"),
            _block(_LATER_STAGES),
        )
    )


def _r2_stages(shell: _Shell, release_tool: ModuleType, **overrides: str) -> list:
    before = len(shell.recorded())
    result = shell.run(_inputs(), _settings(), _rulings(**overrides), _r2_block())
    assert result.returncode == 0, result.stdout + result.stderr
    commands = shell.recorded()[before:]
    assert all(
        command[0] == "tools/build_us_acs_local_release.py" for command in commands
    )
    return [release_tool._parse_args(command[1:]) for command in commands]


# ---------------------------------------------------------------------------
# The inputs and María's placeholders
# ---------------------------------------------------------------------------


def test_both_digests_are_read_from_the_checkouts_pins(shell):
    result = shell.run(
        _inputs(), extra='printf "%s\\n%s" "$FEED_SHA256" "$COUNTY_FACTS_SHA256"'
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        _pin("chronicle_feed.json")["facts_sha256"],
        _pin("chronicle_county_facts.json")["facts_sha256"],
    ]
    assert (shell.county_run / "logs").is_dir()


def test_the_runbook_names_the_pins_as_the_checkout_holds_them():
    # The text gives each pin's digest by its ends, and the county file's rows.
    text = _RUNBOOK.read_text()
    for name in ("chronicle_feed.json", "chronicle_county_facts.json"):
        digest = _pin(name)["facts_sha256"]
        assert f"`{digest[:8]}…{digest[-4:]}`" in text
    rows = _pin("chronicle_county_facts.json")["fact_row_count"]
    assert f"{rows:,} rows" in text
    assert _pin("chronicle_feed.json")["source_commit"] in text
    assert (
        _pin("chronicle_county_facts.json")["source_commit"]
        == _pin("chronicle_feed.json")["source_commit"]
    )


def test_the_county_facts_command_builds_the_file_the_inputs_name(shell):
    feed_tool = _load("build_us_chronicle_feed")
    result = shell.run(_inputs(), _block(_COUNTY_SCOPE.name))
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    assert command[0] == "tools/build_us_chronicle_feed.py"
    args = feed_tool._parse_args(command[1:])
    assert Path(args.scope) == _COUNTY_SCOPE
    assert (_REPOSITORY / _COUNTY_SCOPE).is_file()
    assert args.chronicle_root == shell.root / "chronicle"
    assert args.chronicle_command == "uv run --frozen --python 3.13 chronicle"
    assert args.out == shell.root / "county-facts"
    assert args.skip_artifact is True
    # A rebuild into an existing folder needs --replace; the runbook never
    # passes it.
    assert args.replace is False
    printed = shell.run(_inputs(), extra='printf "%s" "$COUNTY_FACTS"')
    assert Path(printed.stdout) == args.out / "consumer_facts.jsonl"


def test_every_ruling_starts_as_a_placeholder(shell):
    settings = _settings()
    placeholders = re.findall(rf"^export (\w+)={_PLACEHOLDER}$", settings, re.MULTILINE)
    assert sorted(placeholders) == sorted(_DEFAULT_RULINGS)


@pytest.mark.parametrize(
    "marker",
    [
        "build_us_acs_multispine_base.py",
        _SHARE_READING,
        "r2 --stage materialize",
        _LATER_STAGES,
        _RESUMED_STAGES,
    ],
)
def test_a_placeholder_stops_each_command_that_reads_a_setting(shell, marker):
    for rulings in ("", _rulings(R2_EPOCHS=_PLACEHOLDER)):
        result = shell.run(
            _inputs(), _settings(), rulings, _block("r2() {"), _block(marker)
        )
        assert result.returncode != 0
        assert "rulings not filled in" in result.stdout
        assert f"R2_EPOCHS={_PLACEHOLDER}" in result.stdout
        assert shell.recorded() == []


def test_the_shell_blocks_carry_no_comments():
    # An interactive zsh does not read "#" as a comment, so a pasted line
    # with one fails or sets something else.
    for block in _blocks():
        outside_python = re.sub(r"python -c '.*?'", "", block, flags=re.DOTALL)
        assert "#" not in outside_python, outside_python


# ---------------------------------------------------------------------------
# Step 1: the staging
# ---------------------------------------------------------------------------


def _district_staging(shell: _Shell, *, share: float = 0.8) -> Path:
    district = shell.root / "district-build"
    district.mkdir()
    (district / "acs_multispine_staging.h5").write_bytes(b"staging")
    summary = {
        "orchestration": {"acs_share": share},
        "base": {"donor_release": {"build": "BUILD_ID"}},
        "engine_versions": {"policyengine_us": "2.180.7"},
    }
    (district / "acs_multispine_staging.summary.json").write_text(json.dumps(summary))
    return district


def test_the_district_builds_staging_gets_a_second_name_in_the_run(shell):
    district = _district_staging(shell)
    result = shell.run(_inputs(), _block(_LINK))
    assert result.returncode == 0, result.stderr
    staging = shell.county_run / "acs_multispine_staging.h5"
    # One file under two names: no copy, and the district build's stays.
    assert staging.samefile(district / "acs_multispine_staging.h5")
    assert not staging.is_symlink()
    summary = shell.county_run / "acs_multispine_staging.summary.json"
    assert (
        summary.read_text()
        == (district / "acs_multispine_staging.summary.json").read_text()
    )
    # It never replaces a staging the run already holds.
    again = shell.run(_inputs(), _block(_LINK))
    assert again.returncode != 0
    assert shell.recorded() == []


@pytest.mark.parametrize(("ruling", "status"), [("0.8", 0), ("0.5", 1)])
def test_the_share_reading_holds_the_staging_to_marias_share(shell, ruling, status):
    _district_staging(shell, share=0.8)
    result = shell.run(
        _inputs(),
        _settings(),
        _rulings(ACS_SHARE=ruling),
        _block(_LINK),
        _block(_SHARE_READING),
    )
    assert result.returncode == status, result.stdout + result.stderr
    assert "acs_share: 0.8" in result.stdout
    assert '"build": "BUILD_ID"' in result.stdout
    assert ("ACS share 0.8, expected 0.5" in result.stderr) == bool(status)


@pytest.mark.parametrize("share", ["0.5", "0.8"])
def test_the_staging_command_runs_r1_at_marias_share(shell, share):
    staging_tool = load_staging_builder_module()._load_legacy_module()
    result = shell.run(
        _inputs(),
        _settings(),
        _rulings(ACS_SHARE=share),
        _block("build_us_acs_multispine_base.py"),
    )
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    assert command[0] == "tools/build_us_acs_multispine_base.py"
    args = staging_tool._parse_args(command[1:])
    assert args.acs_share == float(share)
    assert args.out_h5 == shell.county_run / "acs_multispine_staging.h5"
    assert args.summary == shell.county_run / "acs_multispine_staging.summary.json"
    assert args.base_h5 == shell.root / _NATIONAL_OUT / "artifacts/microcosm_us_2024.h5"
    assert (
        args.donor_release_manifest == shell.root / _DONOR_DIR / "release_manifest.json"
    )
    assert args.location_rule == "legacy"
    assert (args.seed, args.geography_seed, args.period) == (0, 0, 2024)
    # Nothing a diagnostic run would pass.
    assert args.max_households is None
    assert args.source_manifest is None
    assert not args.allow_esi_premium_gaps
    assert not args.allow_default_donor_column
    assert (shell.county_run / "logs" / "r1.log").exists()


# ---------------------------------------------------------------------------
# Step 2: the checks
# ---------------------------------------------------------------------------


def test_the_reviewed_fill_check_parses(shell):
    check = _load("check_us_acs_local_reviewed_fills")
    result = shell.run(_inputs(), _block("check_us_acs_local_reviewed_fills.py"))
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    args = check._parse_args(command[1:])
    run = shell.county_run
    assert Path(args.staging_summary) == run / "acs_multispine_staging.summary.json"
    assert Path(args.out) == run / "reviewed_fills_precheck.json"


def test_the_county_agi_check_reads_what_materialize_reads(shell, release_tool):
    check = _load("check_us_acs_county_agi_support")
    # The check reads none of María's settings, so it runs without them.
    result = shell.run(_inputs(), _block("check_us_acs_county_agi_support.py"))
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    assert command[0] == "tools/check_us_acs_county_agi_support.py"
    # C3's times are for one process: the check hands its take-up passes no
    # worker plan, where materialize hands them its own.
    assert "workers=" not in inspect.getsource(check.main)
    assert "workers=materialize_workers" in inspect.getsource(release_tool)
    args = check._parse_args(command[1:])
    run = shell.county_run
    assert args.h5 == run / "acs_multispine_staging.h5"
    assert args.staging_summary == run / "acs_multispine_staging.summary.json"
    assert args.out == run / "county_agi_support.json"
    assert args.expect_feed_sha256 == _pin("chronicle_feed.json")["facts_sha256"]
    assert (run / "logs" / "county_agi_check.log").exists()

    # The check plans R2's own support moves, so it takes R2's feed, seed,
    # chunk, county column, ladder and minimum support.
    materialize = _r2_stages(shell, release_tool)[0]
    assert args.feed == Path(materialize.feed)
    assert args.expect_feed_sha256 == materialize.feed_sha256
    assert (args.seed, args.hh_chunk) == (materialize.seed, materialize.hh_chunk)
    assert args.county_column == materialize.county_column
    assert args.county_min_support == materialize.county_min_support
    assert args.puma_ladder == Path(materialize.ladder)


# ---------------------------------------------------------------------------
# Step 3: R2
# ---------------------------------------------------------------------------


def test_the_release_stages_run_in_order_on_the_county_surface(shell, release_tool):
    parsed = _r2_stages(shell, release_tool)
    assert [args.stage for args in parsed] == _STAGES
    run = shell.county_run
    for args in parsed:
        assert args.soi_mode == "state_county"
        assert args.geographies == "state,cd,county"
        assert args.families == "snap,medicaid,soi,age,aca,ssa"
        assert args.staging_h5 == run / "acs_multispine_staging.h5"
        assert args.checkpoint_dir == run / "checkpoints"
        assert args.out_h5 == run / "populace_us_2024_acs_local.h5"
        assert (args.hh_chunk, args.seed) == (20000, 0)
        # A county row turns on the county solver profile, on every row.
        assert args.county_solver_profile == {
            "scope": "run",
            "target_loss_cap": 10.0,
            "max_weight_ratio": 5.0,
        }
        assert args.weight_bound_reference == "own"
        assert args.county_column == "county_fips_2023"
        assert args.county_holdout_fraction == 0.1
        assert args.county_holdout_salt == "acs-local-county-v1"
        assert args.county_min_support == 3
        # No district SOI row, so nothing for a district hold-out to hold.
        assert args.cd_holdout_fraction is None
        assert args.epochs == 800
        assert args.target_family_loss_multipliers == {}
        assert args.district_ess_gate_blocking is False
        assert not args.allow_esi_premium_gaps
        assert not args.allow_partial_geography

    materialize, package = parsed[0], parsed[-1]
    assert Path(materialize.feed) == shell.root / "district-feed/consumer_facts.jsonl"
    assert materialize.feed_sha256 == _pin("chronicle_feed.json")["facts_sha256"]
    assert (
        Path(materialize.county_facts)
        == shell.root / "county-facts/consumer_facts.jsonl"
    )
    assert (
        materialize.county_facts_sha256
        == _pin("chronicle_county_facts.json")["facts_sha256"]
    )
    assert materialize.sample_fraction == 1.0
    assert (
        materialize.donor_snap_take_up
        == shell.root / _DONOR_DIR / "us_snap_state_take_up.json"
    )
    assert all(args.donor_snap_take_up is None for args in parsed[1:])
    assert all(args.county_facts is None for args in parsed[1:])
    assert package.out == run / "release"


def test_the_epochs_and_the_ssa_multiplier_reach_every_stage(shell, release_tool):
    parsed = _r2_stages(shell, release_tool, R2_EPOCHS="1500", R2_SSA_MULTIPLIER="2")
    assert len(parsed) == 5
    for args in parsed:
        assert args.epochs == 1500
        assert args.target_family_loss_multipliers == {"ssa": 2.0}
        assert args.county_solver_profile is not None


def test_the_surface_binds_what_the_runbook_says():
    # Step 3 says every family binds at state level, the county rows are the
    # SOI shares and the ACS households, and the district rows are the
    # population rows alone. The declaration is what the tool selects from.
    declaration = yaml.safe_load((_US / "spec" / "target_sets.yaml").read_text())
    (local,) = (
        product for product in declaration["products"] if product["id"] == "local"
    )
    (mode,) = (mode for mode in local["modes"] if mode["id"] == "state_county")
    levels = {clause["id"]: clause["levels"] for clause in mode["compiled"]}
    families = "snap,medicaid,soi,age,aca,ssa".split(",")
    assert f"--families {','.join(families)} " in _block("r2() {")
    assert all(levels[family] == ["state"] for family in families)
    assert levels["county_soi"] == ["county"]
    assert levels["acs_households"] == ["state", "county"]
    district = [
        clause for clause, at in levels.items() if "congressional_district" in at
    ]
    assert district == ["population_cd"]
    assert {"population_state", "population_county"} <= set(levels)


def test_the_materialize_worker_setting_is_one_the_tool_reads():
    from microcosm.build.us_runtime.local_materialize_pool import (
        LOCAL_MATERIALIZE_WORKERS_VARIABLE,
    )

    assert LOCAL_MATERIALIZE_WORKERS_VARIABLE in _DEFAULT_RULINGS


def test_a_dirty_tree_stops_the_stages_before_materialize(shell):
    shell.git_status = " M tools/build_us_acs_local_release.py\n"
    result = shell.run(_inputs(), _settings(), _rulings(), _r2_block())
    assert result.returncode != 0
    assert "dirty tree" in result.stdout
    assert shell.recorded() == []


@pytest.mark.parametrize("failing", ["calibrate", "qa", "finalize"])
def test_a_stage_that_fails_stops_the_later_stages(shell, failing):
    # Each stage is piped to its log; the stage's exit status, not tee's,
    # decides whether the next one starts.
    shell.failing_stage = failing
    result = shell.run(_inputs(), _settings(), _rulings(), _r2_block())
    assert result.returncode == 3
    stages = [command[command.index("--stage") + 1] for command in shell.recorded()]
    assert stages == _STAGES[: _STAGES.index(failing) + 1]
    logs = shell.county_run / "logs"
    assert sorted(path.name for path in logs.iterdir()) == sorted(
        f"r2_{stage}.log" for stage in stages
    )


def test_packaging_at_a_new_commit_calibrates_again_from_the_saved_weights(
    shell, release_tool
):
    # Package refuses a calibrated file another commit wrote. At the new
    # commit, calibrate --resume writes it again from the saved weights, so
    # every stage keeps step 3's arguments and only calibrate adds --resume.
    first = _r2_stages(shell, release_tool)
    result = shell.run(
        _inputs(), _settings(), _rulings(), _block("r2() {"), _block(_RESUMED_STAGES)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    step_3 = {args.stage: vars(args) for args in first}
    resumed = [
        release_tool._parse_args(command[1:])
        for command in shell.recorded()[len(first) :]
    ]
    assert [args.stage for args in resumed] == _STAGES[1:]
    for args in resumed:
        assert vars(args) == {**step_3[args.stage], "resume": args.stage == "calibrate"}
    for guarded in ("calibrate --resume", "package"):
        assert f"settled && clean && r2 --stage {guarded}" in _block(_RESUMED_STAGES)


def test_materialize_and_the_later_stages_are_separate_commands():
    # A data entry may come into the checkout between the two, and calibrate
    # refuses a checkout that moves while it runs.
    materialize = _block("r2 --stage materialize")
    later = _block(_LATER_STAGES)
    assert materialize.strip().count("\n") == 0
    assert "--stage calibrate" not in materialize
    for stage in _STAGES[1:]:
        assert f"r2 --stage {stage}" in later
    for guarded in ("materialize", "calibrate", "package"):
        assert f"settled && clean && r2 --stage {guarded}" in materialize + later


def test_the_long_commands_keep_the_mac_awake():
    # R1, the AGI check and every R2 stage run for hours; the Mac must not
    # sleep under them.
    timed = "caffeinate -ims /usr/bin/time -l uv run --no-sync python tools/"
    for tool, marker in (
        ("build_us_acs_multispine_base.py", "build_us_acs_multispine_base.py"),
        ("check_us_acs_county_agi_support.py", "check_us_acs_county_agi_support.py"),
        ("build_us_acs_local_release.py", "r2() {"),
    ):
        block = _block(marker)
        assert timed + tool in block
        assert "set -o pipefail" in block


# ---------------------------------------------------------------------------
# What to send
# ---------------------------------------------------------------------------


def test_the_evidence_command_leaves_the_h5s_out(shell):
    run = shell.county_run
    (run / "checkpoints").mkdir(parents=True)
    (run / "logs").mkdir()
    for name in (
        "acs_multispine_staging.h5",
        "acs_multispine_staging.summary.json",
        "checkpoints/calibration_summary.json",
        "logs/r2_calibrate.log",
    ):
        (run / name).write_text("{}")
    result = shell.run(_inputs(), _block("county-files-evidence"))
    assert result.returncode == 0, result.stderr
    archive = Path(result.stdout.strip().splitlines()[-1])
    assert archive.parent == shell.home
    listed = subprocess.run(
        ["tar", "-tzf", str(archive)], capture_output=True, text=True, check=True
    ).stdout.split()
    assert sorted(listed) == [
        "./acs_multispine_staging.summary.json",
        "./checkpoints/calibration_summary.json",
        "./logs/r2_calibrate.log",
    ]
