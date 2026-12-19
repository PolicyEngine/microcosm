"""The district build runbook's commands (microcosm#1730).

``docs/us-district-build.md`` is the one written set of commands for the
congressional district build. These tests run its shell blocks under bash
with the tools replaced by a recorder, and parse every recorded command with
the tool's own argument parser, so a flag that a tool drops, or a district
command that would switch to the county profile, fails here. The two reading
commands and the evidence command run as written, on synthetic records.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from test_support.microcosm_build.us_acs_local_release_tool import (
    load_staging_builder_module,
    load_tool_module,
)
from test_support.paths import paths_for

_REPOSITORY = paths_for("microcosm-build").repository
_RUNBOOK = _REPOSITORY / "docs" / "us-district-build.md"
_PLACEHOLDER = "MARIA_TO_SET"
#: The tool's own defaults for María's calls, as the runbook's table gives
#: them: the values a test run fills in.
_DEFAULT_RULINGS = {
    "R2_FAMILIES": "snap,medicaid,soi,age,aca",
    "R2_SSA_MULTIPLIER": "",
    "R2_POPULATION_MULTIPLIER": "",
    "R2_BOUND_REFERENCE": "own",
    "R2_MAX_WEIGHT_RATIO": "5",
    "R2_TARGET_LOSS_CAP": "1.0",
    "R2_EPOCHS": "800",
    "R2_CD_HOLDOUT": "0.1",
    "R2_ESS_FLOOR": "15",
    "R2_ESS_RELATIVE_FLOOR": "0.25",
    "R2_ESS_BLOCKING": "",
    "MICROCOSM_LOCAL_MATERIALIZE_WORKERS": "3",
}
_RECORD_SEPARATOR = "\x1e"
#: Where the inputs block puts the national donor, under the shell's root:
#: certification leaves the manifests and the SNAP take-up report in the
#: release's folder and the H5 in the artifact root, until publication.
_NATIONAL_OUT = Path("national-build/release-out/BUILD_ID")
_DONOR_DIR = _NATIONAL_OUT / "releases/microcosm-us-2024-national"
_DONOR_H5 = _NATIONAL_OUT / "artifacts/microcosm_us_2024.h5"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None, reason="the runbook's blocks run under bash"
)


def _blocks() -> list[str]:
    return re.findall(r"```bash\n(.*?)```", _RUNBOOK.read_text(), flags=re.DOTALL)


def _block(marker: str) -> str:
    found = [block for block in _blocks() if marker in block]
    assert len(found) == 1, f"{len(found)} runbook blocks contain {marker!r}"
    return found[0]


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def release_tool() -> ModuleType:
    return load_tool_module()


@pytest.fixture(scope="module")
def staging_tool() -> ModuleType:
    return load_staging_builder_module()._load_legacy_module()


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


#: The markers of the two blocks that run calibrate: step 4's chain, and the
#: chain that packages at a new commit, which calibrates again from the saved
#: weights.
_LATER_STAGES = "r2 --stage calibrate \\\n"
_RESUMED_STAGES = "r2 --stage calibrate --resume"


def _r2_block() -> str:
    """The stage commands of step 4: the functions, materialize, the rest."""

    return "\n".join(
        (
            _block("r2() {"),
            _block("r2 --stage materialize"),
            _block(_LATER_STAGES),
        )
    )


def _r2_stages(shell: _Shell, **overrides: str) -> list[list[str]]:
    result = shell.run(_inputs(), _settings(), _rulings(**overrides), _r2_block())
    assert result.returncode == 0, result.stdout + result.stderr
    return shell.recorded()


# ---------------------------------------------------------------------------
# The inputs and María's placeholders
# ---------------------------------------------------------------------------


def test_the_feed_digest_is_read_from_the_checkouts_pin(shell):
    pin = json.loads(
        (
            _REPOSITORY
            / "packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json"
        ).read_text()
    )
    result = shell.run(_inputs(), extra='printf "%s" "$FEED_SHA256"')
    assert result.returncode == 0, result.stderr
    assert result.stdout == pin["facts_sha256"]
    assert (shell.root / "district-build").is_dir()


def test_the_feed_command_builds_the_feed_the_inputs_name(shell):
    # The national of 17 December read the feed from before microcosm#2036,
    # so the district build builds its own, as the national's was built.
    feed_tool = _load(
        _REPOSITORY / "tools" / "build_us_chronicle_feed.py",
        "runbook_build_us_chronicle_feed",
    )
    result = shell.run(_inputs(), _block("build_us_chronicle_feed.py"))
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    assert command[0] == "tools/build_us_chronicle_feed.py"
    args = feed_tool._parse_args(command[1:])
    assert args.chronicle_root == shell.root / "chronicle"
    assert args.chronicle_command == "uv run --frozen --python 3.13 chronicle"
    assert args.out == shell.root / "district-feed"
    assert args.skip_artifact is True
    # A rebuild into an existing folder needs --replace; the runbook never
    # passes it, and the checkout's own scope file decides the rows.
    assert args.replace is False
    assert args.scope is None
    printed = shell.run(_inputs(), extra='printf "%s" "$FEED"')
    assert Path(printed.stdout) == args.out / "consumer_facts.jsonl"


def test_the_donor_reviews_folder_is_outside_the_run_folder(shell):
    # Section 8 collects every JSON under $RUN. The donor review's JSON files
    # stay under the H5's access rules, so the inputs put them elsewhere.
    result = shell.run(_inputs(), extra='printf "%s\\n%s" "$RUN" "$DONOR_REVIEW"')
    assert result.returncode == 0, result.stderr
    run, review = (Path(line) for line in result.stdout.splitlines())
    assert run == shell.root / "district-build"
    assert review == shell.root / "district-donor-review"
    assert review.is_dir()
    assert run not in (review, *review.parents)
    assert review not in run.parents
    evidence = _block("district-build-evidence")
    assert 'cd "$RUN"' in evidence
    assert "DONOR_REVIEW" not in evidence


def test_every_ruling_starts_as_a_placeholder_and_stops_the_commands(shell):
    settings = _settings()
    placeholders = re.findall(rf"^export (\w+)={_PLACEHOLDER}$", settings, re.MULTILINE)
    assert sorted(placeholders) == sorted(_DEFAULT_RULINGS)

    result = shell.run(_inputs(), settings, _r2_block())
    assert result.returncode != 0
    assert "rulings not filled in" in result.stdout
    for name in _DEFAULT_RULINGS:
        assert f"{name}={_PLACEHOLDER}" in result.stdout
    assert shell.recorded() == []


def test_one_placeholder_left_still_stops_the_commands(shell):
    result = shell.run(
        _inputs(),
        _settings(),
        _rulings(),
        f"export R2_EPOCHS={_PLACEHOLDER}",
        _r2_block(),
    )
    assert result.returncode != 0
    assert f"R2_EPOCHS={_PLACEHOLDER}" in result.stdout
    assert shell.recorded() == []


def test_the_shell_blocks_carry_no_comments():
    # An interactive zsh does not read "#" as a comment, so a pasted line
    # with one fails or sets something else.
    for block in _blocks():
        outside_python = re.sub(r"python -c '.*?'", "", block, flags=re.DOTALL)
        assert "#" not in outside_python, outside_python


# ---------------------------------------------------------------------------
# The donor's lineage review
# ---------------------------------------------------------------------------


def test_the_review_commands_parse_with_the_review_tool(shell):
    review = _load(
        _REPOSITORY / "tools" / "review_us_national_donor_lineage.py",
        "runbook_review_us_national_donor_lineage",
    )
    blocks = [
        block for block in _blocks() if "review_us_national_donor_lineage.py" in block
    ]
    assert len(blocks) == 2
    result = shell.run(_inputs(), *blocks)
    assert result.returncode == 0, result.stderr
    figures, entry = shell.recorded()
    assert figures[0] == entry[0] == "tools/review_us_national_donor_lineage.py"

    args = review._parse_args(figures[1:])
    assert Path(args.release_dir) == shell.root / _DONOR_DIR
    # The certified build's H5 is not beside its manifests: both commands
    # name it in the artifact root.
    assert Path(args.h5) == shell.root / _DONOR_H5
    assert Path(args.feed) == shell.root / "district-feed/consumer_facts.jsonl"
    review_folder = shell.root / "district-donor-review"
    assert Path(args.out) == review_folder / "donor_lineage_review.json"
    assert not args.holds

    args = review._parse_args(entry[1:])
    assert Path(args.release_dir) == shell.root / _DONOR_DIR
    assert Path(args.h5) == shell.root / _DONOR_H5
    assert set(args.holds) <= set(review.LIMITATIONS)
    assert len(args.holds) == 2
    assert Path(args.out) == review_folder / "donor_lineage_rulings.json"


def test_the_social_security_check_command_parses(shell, capsys):
    check = _load(
        _REPOSITORY / "tools" / "check_us_donor_social_security.py",
        "runbook_check_us_donor_social_security",
    )
    result = shell.run(_inputs(), _block("check_us_donor_social_security.py"))
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    assert command[0] == "tools/check_us_donor_social_security.py"
    out = shell.root / "district-donor-review/donor_social_security_check.json"
    # The label is the build ID, the name of the national's release-out folder.
    assert command[1:] == [
        str(shell.root / _DONOR_H5),
        "--label",
        "BUILD_ID",
        "--out",
        str(out),
    ]
    # The tool's own parser takes the command: an option it does not know
    # would raise SystemExit. It goes on to the H5, which this test has not,
    # refuses, and writes nothing.
    assert check.main(command[1:]) == 2
    assert "while reading the H5" in capsys.readouterr().err
    assert not out.exists()


# ---------------------------------------------------------------------------
# R1
# ---------------------------------------------------------------------------


def test_the_staging_command_parses_at_a_share_of_0_8(shell, staging_tool):
    result = shell.run(_inputs(), _block("build_us_acs_multispine_base.py"))
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    assert command[0] == "tools/build_us_acs_multispine_base.py"
    args = staging_tool._parse_args(command[1:])

    assert args.acs_share == 0.8
    run = shell.root / "district-build"
    assert args.out_h5 == run / "acs_multispine_staging.h5"
    assert args.summary == run / "acs_multispine_staging.summary.json"
    assert args.base_h5 == shell.root / _DONOR_H5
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


def test_the_staging_command_raises_both_memory_limits():
    block = _block("build_us_acs_multispine_base.py")
    for limit in (
        "POPULACE_ACS_POOL_PEAK_LIMIT_BYTES",
        "POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES",
    ):
        assert f"{limit}=100000000000 \\\n" in block
    assert "/usr/bin/time -l uv run --no-sync python" in block


def _staging_summary(*, share: float = 0.8) -> dict:
    """A staging summary with the keys the reading command prints."""

    def district(spine: str, ess: float, weight_share: float) -> dict:
        return {
            "congressional_district_geoid": "0101",
            "spine": spine,
            "kish_ess_rows": ess,
            "kish_ess_source_households": ess,
            "district_weight_share": weight_share,
        }

    receipt = {"columns": {}, "outcome": {"weighted_total": 1.0}}
    return {
        "orchestration": {"acs_share": share},
        "base": {"donor_release": {"build": "build", "release": "release"}},
        "engine_versions": {"policyengine_us": "0.0.0"},
        "rows": {"combined": {"household": 2}},
        "spine_totals": {
            "acs_2024_1yr": {"household_weight_total": 80.0},
            "asec_puf": {"household_weight_total": 20.0},
        },
        "weights_audit": {"passed": True},
        "local_hours_gate": {"passed": True},
        "acs_local_snap_asset_predictors": {"method": "method"},
        "acs_local_snap_asset_predictors_gate": {"passed": True},
        "acs_local_tips": receipt,
        "acs_local_overtime": receipt,
        "acs_local_auto_loans": {**receipt, "qualified_share": {"applied_share": 0.5}},
        "acs_local_voluntary_filing": {
            "column": "would_file_taxes_voluntarily",
            "filled_units": 2,
            "unfilled_acs_units": 0,
            "outcome": {"acs_weighted_true_share": 0.5},
        },
        "acs_local_start_receipts": {
            "status": "recorded",
            "household_rows": 2,
            "persons_without_tax_unit": 0,
            "tax_units_spanning_households": 0,
            "districts": {
                "lines": [
                    district("acs_2024_1yr", 400.0, 0.8),
                    district("asec_puf", 200.0, 0.2),
                ]
            },
        },
    }


def _read_staging(shell: _Shell, summary: dict) -> subprocess.CompletedProcess:
    run = shell.root / "district-build"
    run.mkdir(exist_ok=True)
    (run / "acs_multispine_staging.summary.json").write_text(json.dumps(summary))
    return shell.run(_inputs(), _block("acs_local_start_receipts"))


def test_the_staging_reading_passes_a_staging_at_the_share(shell):
    result = _read_staging(shell, _staging_summary())
    assert result.returncode == 0, result.stderr
    assert "acs_share: 0.8" in result.stdout
    assert '"weights_audit": true' in result.stdout
    assert '"acs_local_snap_asset_predictors_gate": true' in result.stdout
    for block in ("tips", "overtime", "auto_loans", "voluntary_filing"):
        assert f"acs_local_{block}: " in result.stdout
    assert "acs_2024_1yr district_weight_share by district" in result.stdout
    assert "asec_puf kish_ess_source_households by district" in result.stdout


def test_the_staging_reading_refuses_another_share(shell):
    result = _read_staging(shell, _staging_summary(share=0.5))
    assert result.returncode == 1
    assert "ACS share 0.5, expected 0.8" in result.stdout
    log = shell.root / "district-build/logs/staging_reading.log"
    assert "ACS share 0.5, expected 0.8" in log.read_text()


def test_the_staging_reading_refuses_a_failed_gate(shell):
    summary = _staging_summary()
    summary["local_hours_gate"]["passed"] = False
    result = _read_staging(shell, summary)
    assert result.returncode == 1
    assert "gate failed: local_hours_gate" in result.stdout


def test_the_staging_reading_names_the_snap_gate_as_r1_records_it(staging_tool):
    from microcosm.build.us_runtime.acs_local_snap_asset_predictors import (
        ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY,
    )

    text = _RUNBOOK.read_text()
    assert f"`{ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY}`" in text
    assert f"`{ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY}_gate`" in text
    # R1 checks the donor's SNAP receipt before it fetches or fits anything.
    assert callable(staging_tool._require_snap_asset_donor)


def test_the_staging_reading_refuses_start_receipts_that_failed(shell):
    summary = _staging_summary()
    summary["acs_local_start_receipts"] = {"status": "error", "error": "KeyError: x"}
    result = _read_staging(shell, summary)
    assert result.returncode == 1
    assert "start receipts: KeyError: x" in result.stdout


def test_the_reviewed_fill_check_parses(shell):
    check = _load(
        _REPOSITORY / "tools" / "check_us_acs_local_reviewed_fills.py",
        "runbook_check_us_acs_local_reviewed_fills",
    )
    result = shell.run(_inputs(), _block("check_us_acs_local_reviewed_fills.py"))
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    args = check._parse_args(command[1:])
    run = shell.root / "district-build"
    assert Path(args.staging_summary) == run / "acs_multispine_staging.summary.json"
    assert Path(args.out) == run / "reviewed_fills_precheck.json"


def test_the_runbook_runs_no_county_check():
    text = _RUNBOOK.read_text()
    assert "check_us_acs_county_agi_support.py" not in text
    assert "--county" not in text


# ---------------------------------------------------------------------------
# R2
# ---------------------------------------------------------------------------


def test_the_release_stages_run_in_order_in_district_mode(shell, release_tool):
    commands = _r2_stages(shell)
    assert all(
        command[0] == "tools/build_us_acs_local_release.py" for command in commands
    )
    parsed = [release_tool._parse_args(command[1:]) for command in commands]
    assert [args.stage for args in parsed] == [
        "materialize",
        "calibrate",
        "qa",
        "finalize",
        "package",
    ]
    run = shell.root / "district-build"
    for args in parsed:
        assert args.soi_mode == "state_cd"
        assert args.geographies == "state,cd"
        assert args.families == "snap,medicaid,soi,age,aca"
        assert args.staging_h5 == run / "acs_multispine_staging.h5"
        assert args.checkpoint_dir == run / "checkpoints"
        assert args.out_h5 == run / "populace_us_2024_acs_local.h5"
        assert (args.hh_chunk, args.seed) == (20000, 0)
        # No county row, so the county solver profile stays off and the cap
        # and the bound are the ones the command names.
        assert args.county_solver_profile is None
        assert args.county_facts is None
        assert args.target_loss_cap == 1.0
        assert args.max_weight_ratio == 5.0
        assert args.weight_bound_reference == "own"
        assert args.epochs == 800
        assert args.cd_holdout_fraction == 0.1
        assert args.target_family_loss_multipliers == {}
        assert args.district_ess_floor == 15.0
        assert args.district_ess_relative_floor == 0.25
        assert args.district_ess_gate_blocking is False
        assert not args.allow_esi_premium_gaps
        assert not args.allow_partial_geography

    materialize, package = parsed[0], parsed[-1]
    assert Path(materialize.feed).name == "consumer_facts.jsonl"
    assert re.fullmatch(r"[0-9a-f]{64}", materialize.feed_sha256)
    assert materialize.sample_fraction == 1.0
    assert package.out == run / "release"
    # Only materialize reads the national's SNAP take-up report, which
    # certification writes beside the manifests.
    assert (
        materialize.donor_snap_take_up
        == shell.root / _DONOR_DIR / "us_snap_state_take_up.json"
    )
    assert all(args.donor_snap_take_up is None for args in parsed[1:])


def test_materialize_refuses_a_command_without_the_donors_snap_report(release_tool):
    # Why step 4 names the report: without it the tool stops before it reads
    # the feed (microcosm#1712).
    with pytest.raises(SystemExit, match="--donor-snap-take-up is required"):
        release_tool.acs_local_snap_take_up_targets(
            "facts.jsonl",
            compiled=(SimpleNamespace(specs=[]), []),
            donor_snap_take_up=None,
        )
    assert '--donor-snap-take-up "$DONOR_SNAP_TAKE_UP"' in _block(
        "r2 --stage materialize"
    )


def test_the_optional_rulings_reach_every_stage(shell, release_tool):
    commands = _r2_stages(
        shell,
        R2_FAMILIES="snap,medicaid,soi,age,aca,ssa",
        R2_SSA_MULTIPLIER="2",
        R2_POPULATION_MULTIPLIER="4",
        R2_BOUND_REFERENCE="district_mean",
        R2_MAX_WEIGHT_RATIO="40",
        R2_EPOCHS="1500",
        R2_CD_HOLDOUT="0",
        R2_ESS_FLOOR="100",
        R2_ESS_RELATIVE_FLOOR="0",
        R2_ESS_BLOCKING="1",
    )
    assert len(commands) == 5
    for command in commands:
        args = release_tool._parse_args(command[1:])
        assert args.families == "snap,medicaid,soi,age,aca,ssa"
        assert args.target_family_loss_multipliers == {
            "census_population": 4.0,
            "ssa": 2.0,
        }
        assert args.weight_bound_reference == "district_mean"
        assert args.max_weight_ratio == 40.0
        assert args.epochs == 1500
        assert args.cd_holdout_fraction == 0.0
        assert args.district_ess_floor == 100.0
        assert args.district_ess_relative_floor == 0.0
        assert args.district_ess_gate_blocking is True
        assert args.county_solver_profile is None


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
    order = ["materialize", "calibrate", "qa", "finalize", "package"]
    assert stages == order[: order.index(failing) + 1]
    logs = shell.root / "district-build" / "logs"
    assert sorted(path.name for path in logs.iterdir()) == sorted(
        f"r2_{stage}.log" for stage in stages
    )


def test_packaging_at_a_new_commit_calibrates_again_from_the_saved_weights(
    shell, release_tool
):
    # Package refuses a calibrated file another commit wrote. At the new
    # commit, calibrate --resume writes it again from the saved weights and
    # refuses weights saved under other solver settings, so every stage keeps
    # step 4's arguments and only calibrate adds --resume.
    first = _r2_stages(shell)
    result = shell.run(
        _inputs(), _settings(), _rulings(), _block("r2() {"), _block(_RESUMED_STAGES)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    step_4 = {
        args.stage: vars(args)
        for args in (release_tool._parse_args(command[1:]) for command in first)
    }
    resumed = [
        release_tool._parse_args(command[1:])
        for command in shell.recorded()[len(first) :]
    ]
    assert [args.stage for args in resumed] == [
        "calibrate",
        "qa",
        "finalize",
        "package",
    ]
    for args in resumed:
        assert vars(args) == {**step_4[args.stage], "resume": args.stage == "calibrate"}
    # The stages log where step 4's do.
    logs = shell.root / "district-build" / "logs"
    assert sorted(path.name for path in logs.iterdir()) == sorted(
        f"r2_{stage}.log" for stage in step_4
    )
    for guarded in ("calibrate --resume", "package"):
        assert f"settled && clean && r2 --stage {guarded}" in _block(_RESUMED_STAGES)


def test_the_long_commands_keep_the_mac_awake():
    # R1 and every R2 stage run for hours; the Mac must not sleep under them.
    timed = "caffeinate -ims /usr/bin/time -l uv run --no-sync python tools/"
    assert timed + "build_us_acs_multispine_base.py" in _block(
        "build_us_acs_multispine_base.py"
    )
    assert timed + "build_us_acs_local_release.py" in _block("r2() {")


@pytest.mark.skipif(
    shutil.which("caffeinate") is None, reason="caffeinate is macOS's own command"
)
def test_caffeinate_passes_on_the_commands_exit_status():
    # The stages are chained with && and piped with pipefail: a stage that
    # fails under caffeinate must still stop the later ones.
    result = subprocess.run(
        ["bash", "-c", "set -o pipefail; caffeinate -ims sh -c 'exit 3' | cat"],
        check=False,
    )
    assert result.returncode == 3


def test_materialize_and_the_later_stages_are_separate_commands():
    # The donor's lineage entry may come into the checkout between the two,
    # and calibrate refuses a checkout that moves while it runs.
    materialize = _block("r2 --stage materialize")
    later = _block(_LATER_STAGES)
    assert materialize.strip().count("\n") == 0
    assert "--stage calibrate" not in materialize
    for stage in ("calibrate", "qa", "finalize", "package"):
        assert f"r2 --stage {stage}" in later
    for guarded in ("materialize", "calibrate", "package"):
        assert f"settled && clean && r2 --stage {guarded}" in materialize + later


def test_the_materialize_worker_setting_is_one_the_tool_reads():
    from microcosm.build.us_runtime.local_materialize_pool import (
        LOCAL_MATERIALIZE_WORKERS_VARIABLE,
        plan_local_materialize_workers,
    )

    assert LOCAL_MATERIALIZE_WORKERS_VARIABLE in _DEFAULT_RULINGS
    # The runbook's own chunk of households.
    assert "--hh-chunk 20000" in _block("r2() {")
    gib = 2**30
    plans = {
        setting: plan_local_materialize_workers(
            {LOCAL_MATERIALIZE_WORKERS_VARIABLE: setting},
            total_memory_bytes=128 * gib,
            usable_cores=16,
            batch_size=20000,
        )
        for setting in ("3", "auto", "serial")
    }
    # The runbook's figures for a 128 GiB machine.
    assert plans["3"].workers == 3
    assert plans["3"].memory_cap_bytes == 30 * gib
    assert plans["auto"].workers == 11
    assert round(plans["auto"].memory_cap_bytes / gib, 1) == 8.2
    assert plans["serial"].serial is True


def _calibration_summary() -> dict:
    """A calibration summary with the keys the reading command prints."""

    def origin(lowest: float) -> dict:
        floors = {"n": 436, "lowest": lowest, "median": 500.0, "under_200": 0}
        return {
            "rows": 4,
            "effective_sample_size_rows": 3.0,
            "weight_share_by_spine": {"acs_2024_1yr": 0.8, "asec_puf": 0.2},
            "district_effective_sample_size_summary": {
                "thresholds": [100, 150, 200],
                "rows": floors,
                "distinct_households": floors,
            },
            "donor_weight_share_by_district_distribution": {"median": 0.2},
        }

    errors = {"fraction_within_10pct": 0.9, "mean_abs_rel_error": 0.05}
    return {
        "n_targets": 3,
        "n_holdout_targets": 1,
        "final_loss": 0.1,
        "effective_sample_size": 3.0,
        "weight_origin": {"design": origin(350.0), "calibrated": origin(250.0)},
        "fit_by_family_level_role": {
            "cells": [
                {
                    "family": "irs_soi",
                    "geography_level": "congressional_district",
                    "role": "train",
                    "rows": 3,
                    "design": errors,
                    "calibrated": errors,
                }
            ]
        },
        "cd_holdout": {
            "n_targets": 1,
            "calibrated": errors,
            "pro_rata_baseline": errors,
            "targets": [{"name": "row"}],
        },
    }


def test_the_district_reading_prints_the_district_records(shell):
    checkpoints = shell.root / "district-build" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "calibration_summary.json").write_text(
        json.dumps(_calibration_summary())
    )
    result = shell.run(_inputs(), _block("district_effective_sample_size_summary"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "design district ESS: " in result.stdout
    assert "calibrated district ESS: " in result.stdout
    assert '"lowest": 250.0' in result.stdout
    assert "fit: irs_soi / congressional_district / train, 3 rows" in result.stdout
    assert "district hold-out: " in result.stdout
    # The per-row list of the hold-out stays out of the reading.
    assert '"name": "row"' not in result.stdout


def test_the_district_reading_names_keys_the_tool_writes():
    from microcosm.build import target_holdouts

    sys.path.insert(0, str(_REPOSITORY / "tools"))
    try:
        cd_surface = _load(
            _REPOSITORY / "tools" / "us_acs_local_cd_surface.py",
            "runbook_us_acs_local_cd_surface",
        )
    finally:
        sys.path.remove(str(_REPOSITORY / "tools"))
    summary = cd_surface.weight_origin_summary(
        [1.0, 2.0, 3.0, 4.0],
        spine=["acs_2024_1yr", "acs_2024_1yr", "asec_puf", "asec_puf"],
        source_id=[1, 2, 3, 3],
        district=["0101", "0101", "0102", "0102"],
    )
    block = _block("district_effective_sample_size_summary")
    for key in (
        "effective_sample_size_rows",
        "effective_sample_size_distinct_households",
        "weight_share_by_spine",
        "district_effective_sample_size_summary",
        "donor_weight_share_by_district_distribution",
    ):
        assert key in summary
        assert key in block
    floors = summary["district_effective_sample_size_summary"]
    assert set(floors) == {"thresholds", "rows", "distinct_households"}
    assert "fraction_within_10pct" in target_holdouts.error_summary(
        [1.0], [1.0], cap=1.0
    )
    assert "fraction_within_10pct" in block


def test_the_runbook_names_the_gate_as_finalize_records_it(release_tool):
    text = _RUNBOOK.read_text()
    assert f"gates.{release_tool.DISTRICT_ESS_GATE}" in text
    assert release_tool.DISTRICT_ESS_FLOOR == float(_DEFAULT_RULINGS["R2_ESS_FLOOR"])
    assert release_tool.DISTRICT_ESS_RELATIVE_FLOOR == float(
        _DEFAULT_RULINGS["R2_ESS_RELATIVE_FLOOR"]
    )
    assert _DEFAULT_RULINGS["R2_FAMILIES"] == release_tool.DEFAULT_FAMILIES


# ---------------------------------------------------------------------------
# The preflight and the evidence
# ---------------------------------------------------------------------------


def test_the_preflight_command_parses_and_publishes_nothing(shell):
    from microcosm.build import release_publication

    result = shell.run(_inputs(), _block("microcosm-publish-release-build"))
    assert result.returncode == 0, result.stderr
    (command,) = shell.recorded()
    assert command[0] == "microcosm-publish-release-build"
    args = release_publication._parser().parse_args(command[1:])
    run = shell.root / "district-build"
    assert Path(args.release_dir) == run / "release/releases/microcosm-us-2024-local"
    assert Path(args.artifact_root) == run / "release"
    assert args.preflight_only is True
    assert not args.make_current
    assert not args.promote


def test_the_evidence_command_leaves_the_data_files_out(shell):
    run = shell.root / "district-build"
    (run / "checkpoints").mkdir(parents=True)
    (run / "acs_multispine_staging.summary.json").write_text("{}")
    (run / "checkpoints" / "gate_summary.json").write_text("{}")
    (run / "r1.log").write_text("log")
    (run / "acs_multispine_staging.h5").write_text("data")
    (run / "checkpoints" / "target_matrix.npz").write_text("data")

    result = shell.run(_inputs(), _block("district-build-evidence"))
    assert result.returncode == 0, result.stderr
    archive = Path(result.stdout.strip())
    assert archive.parent == shell.home
    with tarfile.open(archive) as tar:
        # macOS tar adds a "._name" member for a file with extended
        # attributes: metadata, not the file.
        names = sorted(
            Path(name).as_posix().removeprefix("./")
            for name in tar.getnames()
            if not Path(name).name.startswith("._")
        )
    assert names == [
        "acs_multispine_staging.summary.json",
        "checkpoints/gate_summary.json",
        "r1.log",
    ]
