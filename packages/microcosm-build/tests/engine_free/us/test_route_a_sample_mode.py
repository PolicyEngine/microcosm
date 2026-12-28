"""Route A's sample mode (``route_a.sh --sample``), without a country engine.

The sample mode draws a household sample of a named base H5 with the base
household sampler, dry-runs the release's checks on it, builds the release on
it with ``--sample-receipt``, without staging, each stage stopped at the memory
budget, and stops at the build record.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from test_support.microcosm_build.route_a_driver import (
    ROUTE_A_TOOLS,
    SECRET_ALIASES,
    run_driver_settings,
)

#: Sample settings the driver accepts; each test changes what it checks.
SAMPLE_SETTINGS = {
    "SAMPLE_BASE_H5": "/fixture/base-out/base_populace_us_2024_puf_support.h5",
    "SAMPLE_BASE_SHA": "a" * 64,
}


def _driver_source() -> str:
    return (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")


def _function(name: str) -> str:
    match = re.search(rf"(?ms)^{name}\(\)\s*\{{.*?^\}}", _driver_source())
    assert match is not None, f"driver has no {name} function"
    return match.group(0)


def _position(text: str | list[str], fragment: str, start: int = 0) -> int:
    """Where ``fragment`` first appears in ``text`` from ``start``, which it must."""
    assert fragment in text[start:], f"not found: {fragment!r}"
    return text.index(fragment, start)


def _driver_helpers() -> str:
    """The driver's own log, fail, sha_of and file_bytes."""
    source = _driver_source()
    return source[source.index("log() {") : source.index("free_bytes() {")]


def _shell_settings(settings: dict[str, str]) -> str:
    return "".join(f"{name}={shlex.quote(value)}\n" for name, value in settings.items())


def _run_script(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False, timeout=30
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _printed_settings(
    tmp_path: Path, overrides: dict[str, str], arguments: tuple[str, ...]
) -> dict[str, str]:
    """The driver's settings once it has read and checked them."""
    names = ("ROUTE_A_STAGING SAMPLE_FRACTION SAMPLE_SEED RELEASE_FLAGS").split()
    commands = "\n" + "".join(
        f'printf "%s=%s\\n" {name} "${{{name}-}}"\n' for name in names
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    result = run_driver_settings(tmp_path, overrides, commands, arguments)
    assert result.returncode == 0, result.stderr.decode()
    return dict(
        line.split("=", 1)
        for line in result.stdout.decode().splitlines()
        if "=" in line
    )


def test_the_sample_mode_is_a_mode_of_its_own(tmp_path: Path) -> None:
    script = ROUTE_A_TOOLS / "route_a.sh"
    env = {"PATH": "/usr/bin:/bin", "ROUTE_A_ENV": str(tmp_path / "absent.env")}
    known = subprocess.run(
        ["bash", str(script), "--sample"], capture_output=True, env=env, timeout=20
    )
    assert known.returncode == 64
    assert b"missing settings" in known.stderr
    both = subprocess.run(
        ["bash", str(script), "--sample", "--probe"],
        capture_output=True,
        env=env,
        timeout=20,
    )
    assert both.returncode == 64
    assert b"one mode at a time" in both.stderr
    usage = subprocess.run(
        ["bash", str(script), "--help"], capture_output=True, env=env, timeout=20
    )
    assert usage.returncode == 0
    assert b"--sample" in usage.stdout


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"SAMPLE_BASE_H5": ""}, "SAMPLE_BASE_H5"),
        ({"SAMPLE_BASE_SHA": ""}, "SAMPLE_BASE_SHA"),
        ({"SAMPLE_BASE_SHA": "A" * 64}, "SAMPLE_BASE_SHA"),
        ({"SAMPLE_BASE_SHA": "a" * 63}, "SAMPLE_BASE_SHA"),
        ({"SAMPLE_FRACTION": "0"}, "SAMPLE_FRACTION"),
        ({"SAMPLE_FRACTION": "0.0"}, "SAMPLE_FRACTION"),
        ({"SAMPLE_FRACTION": "1.5"}, "SAMPLE_FRACTION"),
        ({"SAMPLE_FRACTION": "5e-2"}, "SAMPLE_FRACTION"),
        ({"SAMPLE_SEED": "-1"}, "SAMPLE_SEED"),
        ({"SAMPLE_SEED": "zero"}, "SAMPLE_SEED"),
        # The free memory a sample run waited for is no longer a setting.
        ({"SAMPLE_RAM_GIB": "8"}, "SAMPLE_RAM_GIB"),
        # Every run's certification follows its build mode (tracker task
        # 3.1 · 6); a sample run stops at its build record.
        ({"ROUTE_A_CERTIFY": "1"}, "ROUTE_A_CERTIFY is refused"),
    ],
)
def test_the_sample_mode_refuses_settings_it_cannot_use(
    tmp_path: Path, changes: dict[str, str], message: str
) -> None:
    """Each refusal comes with the other settings' checks, before the run
    root is made or any ref is fetched."""
    overrides = {**SAMPLE_SETTINGS, **changes}
    overrides = {name: value for name, value in overrides.items() if value}
    result = run_driver_settings(tmp_path, overrides, "\necho PASSED\n", ("--sample",))
    assert result.returncode == 64, result.stdout.decode() + result.stderr.decode()
    assert message in result.stderr.decode()
    assert b"PASSED" not in result.stdout
    assert not (tmp_path / "run_root").exists()


def test_the_sample_mode_refuses_a_base_from_another_run(tmp_path: Path) -> None:
    """A sample draws its base from SAMPLE_BASE_H5, so a release on another
    run's accepted base (BASE_FROM_RUN, microcosm#1928) is refused with it,
    before the run root is made."""
    run = tmp_path / "earlier" / "run-123456789abc"
    (run / "base-sup").mkdir(parents=True)
    (run / "base-sup" / "ACCEPTED").write_text("returncode=0\n")
    (run / "base.sha256").write_text(f"{'a' * 64}  base.h5\n")
    overrides = {**SAMPLE_SETTINGS, "BASE_FROM_RUN": str(run)}
    result = run_driver_settings(tmp_path, overrides, "\necho PASSED\n", ("--sample",))
    assert result.returncode == 64, result.stdout.decode() + result.stderr.decode()
    assert "BASE_FROM_RUN does not combine with --sample" in result.stderr.decode()
    assert b"PASSED" not in result.stdout
    assert not (tmp_path / "run_root").exists()


def test_the_sample_mode_turns_staging_off(tmp_path: Path) -> None:
    """Whatever the settings file says for a full build, a sample run stages
    nothing. It sets no memory figure of its own: as in a full build, a stage
    waits for what the pool planner plans for it, and the supervisor stops
    a stage at the memory budget."""
    full_build = {"ROUTE_A_STAGING": "1"}
    sample = _printed_settings(
        tmp_path / "default", {**full_build, **SAMPLE_SETTINGS}, ("--sample",)
    )
    assert sample["ROUTE_A_STAGING"] == "0"
    assert sample["SAMPLE_FRACTION"] == "0.05"
    assert sample["SAMPLE_SEED"] == "0"
    flags = sample["RELEASE_FLAGS"].split()
    assert "--no-staging" in flags
    assert "--sample-receipt" in flags

    build = _printed_settings(tmp_path / "build", full_build, ())
    assert build["ROUTE_A_STAGING"] == "1"
    assert "--sample-receipt" not in build["RELEASE_FLAGS"].split()
    assert "--no-staging" not in build["RELEASE_FLAGS"].split()


def test_the_sample_mode_hashes_only_what_the_sampler_and_release_read(
    tmp_path: Path,
) -> None:
    """The sampled base H5 and the release's own inputs are hashed; the base
    stage's raw inputs, which the sample mode never reads, are not, and the
    block ladder check of a block_v1 base is not made."""
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    base = inputs / "base_populace_us_2024_puf_support.h5"
    base.write_bytes(b"base household tables")
    feed = inputs / "feed.jsonl"
    feed.write_bytes(b'{"fact": 1}\n')
    # A block_v1 build would refuse this ladder, which no NPZ reader can open.
    ladder = inputs / "us_block_ladder_2020.npz"
    ladder.write_bytes(b"not an NPZ archive")
    overrides = {
        "SAMPLE_BASE_H5": str(base),
        "FEED": str(feed),
        "FEED_SHA": _sha256(feed),
        "FEED_BYTES": str(feed.stat().st_size),
        "LOCATION_RULE": "block_v1",
        "LADDER": str(ladder),
    }
    commands = (
        "\nverify_inputs\n"
        'for problem in ${INPUT_PROBLEMS[@]+"${INPUT_PROBLEMS[@]}"}; do '
        'printf "PROBLEM %s\\n" "$problem"; done\n'
    )

    def resolved(case: str, base_sha: str) -> tuple[list[dict[str, str]], str]:
        root = tmp_path / case
        root.mkdir()
        result = run_driver_settings(
            root,
            {**overrides, "SAMPLE_BASE_SHA": base_sha},
            commands,
            ("--sample",),
        )
        assert result.returncode == 0, result.stderr.decode()
        record = json.loads((root / "run_root" / "inputs.resolved.json").read_text())
        return record["inputs"], result.stdout.decode()

    rows, printed = resolved("matching", _sha256(base))
    assert [row["role"] for row in rows] == [
        "sample_base_h5",
        "release_ledger_facts",
        "ssi_take_up_prior_basis",
        "scf_summary_extract",
    ]
    statuses = {row["role"]: row["status"] for row in rows}
    assert statuses["sample_base_h5"] == "ok"
    assert statuses["release_ledger_facts"] == "ok"
    assert rows[0]["path"] == str(base)
    assert "asec" not in printed
    assert "block_ladder_npz" not in printed

    rows, printed = resolved("other", "b" * 64)
    assert {row["role"]: row["status"] for row in rows}["sample_base_h5"] == (
        "sha_mismatch"
    )
    assert f"PROBLEM sample_base_h5 sha256 {_sha256(base)} != {'b' * 64}" in printed


def test_the_sampler_draws_from_the_named_base_without_credentials(
    tmp_path: Path,
) -> None:
    """The sampler stage runs the base household sampler on the named base,
    as the probe runs: without the Hugging Face credentials. Every flag it
    passes is one the commit check looks for in the sampler's parser."""
    source = _driver_source()
    launcher = re.search(r"(?ms)^PROBE_LAUNCHER=\(.*?\)\n", source)
    assert launcher is not None
    declared = run_driver_settings(
        tmp_path,
        SAMPLE_SETTINGS,
        '\nprintf "%s\\n" "$HOUSEHOLD_SAMPLER" "$HOUSEHOLD_SAMPLER_FLAGS"\n',
        ("--sample",),
    )
    assert declared.returncode == 0, declared.stderr.decode()
    sampler, sampler_flags = declared.stdout.decode().splitlines()
    assert sampler == "tools/sample_us_base_households.py"
    settings = {
        "PY": "/fixture/python",
        "HOUSEHOLD_SAMPLER": sampler,
        "SAMPLE_BASE_H5": "/fixture/base dir/base.h5",
        "SAMPLE_FRACTION": "0.05",
        "SAMPLE_SEED": "0",
        "SAMPLE_DIR": "/fixture/run/sample",
    }
    script = "set -u\n" + _shell_settings(settings) + launcher.group(0)
    script += _function("sample_command")
    script += '\nsample_command\nprintf "%s\\0" "${SAMPLE_ARGV[@]}"\n'
    result = _run_script(script)
    assert result.returncode == 0, result.stderr
    argv = result.stdout.rstrip("\0").split("\0")
    command = [
        "/fixture/python",
        "-B",
        "tools/sample_us_base_households.py",
        "--base",
        "/fixture/base dir/base.h5",
        "--fraction",
        "0.05",
        "--seed",
        "0",
        "--out",
        "/fixture/run/sample",
    ]
    assert argv[-len(command) :] == command
    credentials_removed = argv[: -len(command)]
    assert credentials_removed[0] == "/usr/bin/env"
    for name in ("HF_TOKEN", *SECRET_ALIASES):
        assert name in credentials_removed
    passed = {token for token in command if token.startswith("--")}
    assert passed == set(sampler_flags.split())


@pytest.mark.parametrize("mode", ["sample", "run"])
def test_the_release_reads_the_sample_with_its_receipt(mode: str) -> None:
    settings = {
        "MODE": mode,
        "ROUTE_A_STAGING": "0",
        "W": "/fixture/worktree",
        "PY": "/fixture/python",
        "BASE_H5": "/fixture/run/sample/base.h5",
        "SAMPLE_RECEIPT": "/fixture/run/sample/sample_receipt.json",
        "FEED": "/fixture/feed.jsonl",
        "FEED_SHA": "a" * 64,
        "SSI": "/fixture/ssi.json",
        "SSI_SHA": "b" * 64,
        "SCF": "/fixture/scf.dta",
        "EXPORT_MASS_REF_RECORD": "/fixture/run/reference/input_mass_reference.json",
        "REL_OUT": "/fixture/release-out",
        "RID": "fixture-release",
        "REL_CKPT": "/fixture/checkpoints",
        "RELEASE_EXTRA_ARGS": "--target-surface national_state",
        "TOKEN_WRAPPER": "/fixture/with_hf_token.sh",
        "AGENT_SECRET": "/fixture/agent-secret",
    }
    script = "set -eu\nfail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
    script += _shell_settings(settings) + _function("release_command")
    script += '\nrelease_command\nprintf "%s\\0" "${RELEASE_ARGV[@]}"\n'
    result = _run_script(script)
    assert result.returncode == 0, result.stderr
    argv = result.stdout.rstrip("\0").split("\0")
    assert argv[_position(argv, "--base-h5") + 1] == "/fixture/run/sample/base.h5"
    # A sample run compares its export with the reference its run resolved, as
    # a full run does (microcosm#2133).
    reference = _position(argv, "--export-input-mass-reference-record")
    assert argv[reference + 1] == "/fixture/run/reference/input_mass_reference.json"
    assert "--no-staging" in argv
    if mode == "sample":
        receipt = _position(argv, "--sample-receipt")
        assert argv[receipt + 1] == "/fixture/run/sample/sample_receipt.json"
        # The driver's receipt comes before the extra arguments, as its other
        # flags do.
        assert receipt < _position(argv, "--target-surface")
    else:
        assert "--sample-receipt" not in argv


@pytest.mark.parametrize(
    "extra", ["--sample-receipt", "--sample-receipt=/fixture/receipt.json"]
)
def test_extra_release_arguments_may_not_name_a_sample_receipt(extra: str) -> None:
    script = "set -eu\nfail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
    script += f"RELEASE_EXTRA_ARGS={shlex.quote(extra)}\nDENSE_RELEASE_D122=0\n"
    script += _function("refuse_bad_release_args") + "\nrefuse_bad_release_args\n"
    result = _run_script(script)
    assert result.returncode != 0
    assert extra in result.stderr


@pytest.mark.parametrize(
    ("mode", "id_prefix"),
    [
        ("sample", "populace-us-2024-sample-"),
        ("run", "populace-us-2024-"),
        ("rebuild", "populace-us-2024-"),
    ],
)
def test_only_a_sample_build_s_id_carries_the_sample_segment(
    mode: str, id_prefix: str
) -> None:
    # The release requires "-sample-" in the ID of a build with
    # --sample-receipt and refuses it in any other build's ID, and the dry run
    # passes the release's own ID on, so the driver's ID follows the release's
    # default shape: populace-us-2024-[sample-]<base digest>-<commit>-<time>.
    settings = {"MODE": mode, "BASE_SHA": "c" * 64, "C": "d" * 40}
    script = "set -eu\n" + _shell_settings(settings)
    script += _function("new_release_id") + "\nnew_release_id\n"
    result = _run_script(script)
    assert result.returncode == 0, result.stderr
    build_id = result.stdout.strip()
    assert re.fullmatch(re.escape(id_prefix) + r"c{7}-d{12}-\d{8}T\d{6}Z", build_id), (
        build_id
    )
    assert ("-sample-" in build_id) == (mode == "sample")
    source = _driver_source()
    pending = _position(source, "  RELEASE_PENDING=1\n")
    assigned = _position(source, "  RID=$(new_release_id)\n", pending)
    assert assigned < _position(source, "  release_command\n", pending)
    assert "RID=populace-us-2024-" not in source


def _tiny_main(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    """A throwaway local repository standing in for ``$MAIN`` at one commit."""
    main = tmp_path / "main-repo"
    for relative, text in files.items():
        path = main / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    git = [
        "git",
        "-C",
        str(main),
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ]
    for arguments in (
        ["init", "-q"],
        ["add", "-A"],
        ["commit", "-q", "-m", "fixture"],
        ["update-ref", "refs/remotes/origin/main", "HEAD"],
    ):
        subprocess.run([*git, *arguments], check=True, capture_output=True, timeout=20)
    commit = subprocess.run(
        [*git, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout.strip()
    return main, commit


def test_the_commit_check_needs_the_sampler_and_the_release_s_receipt_flag(
    tmp_path: Path,
) -> None:
    """A sample run needs the build commit's base household sampler with the
    flags the driver passes it, and a release parser that declares
    --sample-receipt; a full build needs neither."""
    # run_driver_settings runs a copy of the driver from tmp_path, its
    # SCRIPT_DIR, so the flag checker goes beside it.
    shutil.copy(ROUTE_A_TOOLS / "check_flags.py", tmp_path / "check_flags.py")
    # --l0-target-records is the sparse release's household count, which a
    # full build passes (tracker task 3.1 · 5).
    release_flags = (
        "--base-h5 --ledger-facts --ledger-facts-sha256 "
        "--ssi-take-up-prior-weight-basis "
        "--ssi-take-up-prior-weight-basis-sha256 --scf-summary-extract "
        "--export-input-mass-reference-record --checks --out "
        "--release-id --checkpoint-root --seed --no-staging --l0-target-records"
    ).split()

    def parser(flags: list[str]) -> str:
        return "".join(f"parser.add_argument({flag!r})\n" for flag in flags)

    sampler = parser(["--base", "--fraction", "--seed", "--out"])
    release = parser(release_flags) + "def _certify_parser():\n    pass\n"
    complete = {
        "tools/certify_build.py": "",
        "tools/dry_run_us_release_gates.py": "",
        "tools/build_us_fiscal_refresh_release.py": release
        + parser(["--sample-receipt"]),
        "tools/sample_us_base_households.py": sampler,
    }

    def lines(case: str, files: dict[str, str], arguments: tuple[str, ...]):
        main, commit = _tiny_main(tmp_path / case, files)
        report = (
            f"\ncheck_commit {commit} {commit}\n"
            'for x in ${COMMIT_NOTES[@]+"${COMMIT_NOTES[@]}"}; do '
            "printf 'NOTE %s\\n' \"$x\"; done\n"
            'for x in ${COMMIT_BLOCKERS[@]+"${COMMIT_BLOCKERS[@]}"}; do '
            "printf 'BLOCKER %s\\n' \"$x\"; done\n"
        )
        result = run_driver_settings(
            tmp_path, {"MAIN": str(main), **SAMPLE_SETTINGS}, report, arguments
        )
        assert result.returncode == 0, result.stderr.decode()
        return result.stdout.decode().splitlines()

    def blockers(found: list[str]) -> list[str]:
        return [line for line in found if line.startswith("BLOCKER")]

    complete_lines = lines("complete", complete, ("--sample",))
    assert any(
        line.startswith("NOTE") and "sample_us_base_households.py at" in line
        for line in complete_lines
    )
    assert not [line for line in blockers(complete_lines) if "sampl" in line]
    assert not [line for line in blockers(complete_lines) if "release parser" in line]

    no_sampler = {
        name: text
        for name, text in complete.items()
        if name != "tools/sample_us_base_households.py"
    }
    assert any(
        "sample_us_base_households.py is absent" in line and "--sample" in line
        for line in blockers(lines("no-sampler", no_sampler, ("--sample",)))
    )
    old_sampler = {
        **complete,
        "tools/sample_us_base_households.py": parser(["--base", "--out"]),
    }
    assert any(
        "sample_us_base_households.py at" in line
        for line in blockers(lines("old-sampler", old_sampler, ("--sample",)))
    )
    no_receipt = {**complete, "tools/build_us_fiscal_refresh_release.py": release}
    assert any(
        "release parser at" in line
        for line in blockers(lines("no-receipt", no_receipt, ("--sample",)))
    )
    full_build = lines("full-build", no_receipt | no_sampler, ())
    assert not [line for line in blockers(full_build) if "sampl" in line]
    assert not [line for line in blockers(full_build) if "release parser" in line]


def _sample_stage(
    root: Path,
    changes: dict[str, str] | None = None,
    *,
    drivers_run_stage: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run the driver's base-or-sample section (its stage 4) in sample mode,
    with stages that record their configuration and a sampler stage that
    writes a sample and its receipt. With ``drivers_run_stage``, the driver's
    own run_stage runs instead, which accepts an earlier supervisor's
    result; a launch then only records that it would have started."""
    source = _driver_source()
    start = _position(source, "BASE_CKPT=$RUN/base-checkpoints\n")
    end = _position(source, "# --- 5.")
    run_root = root / "run-root"
    run = run_root / "sample-abc"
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
        "SAMPLE_BASE_H5": "/fixture/base-out/base_populace_us_2024_puf_support.h5",
        "SAMPLE_BASE_SHA": "a" * 64,
        "SAMPLE_FRACTION": "0.05",
        "SAMPLE_SEED": "0",
        "PRUNE_BASE_CHECKPOINTS": "1",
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
  printf 'sampled households' > "$BASE_H5"
  printf '{}' > "$SAMPLE_RECEIPT"
  echo "ran $*" >> "$CONFIGURED"
}
"""
    script = "set -u\n" + _shell_settings(settings) + _driver_helpers() + stubs
    names = ["stage_done", "stage_ran", "sample_command", "result_accepted"]
    if drivers_run_stage:
        names.append("run_stage")
        script += 'wait_resources() { echo "launched $2" >> "$CONFIGURED"; exit 1; }\n'
    for name in names:
        script += _function(name) + "\n"
    script += source[start:end]
    script += 'printf "BASE_H5=%s\\nBASE_SHA=%s\\n" "$BASE_H5" "$BASE_SHA"\n'
    return _run_script(script)


def test_the_sample_stage_takes_the_base_stage_s_place(tmp_path: Path) -> None:
    """The sampler stage runs in the base stage's place, with no memory
    figure of its own, the base stage never runs, and the release's base is
    the sample, hashed as the base is."""
    result = _sample_stage(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    configured = (tmp_path / "configured.txt").read_text().splitlines()
    assert configured[0].startswith("sample 10 7200 14400 ")
    assert "-- /usr/bin/env -u HF_TOKEN " in configured[0]
    assert "tools/sample_us_base_households.py --base " in configured[0]
    assert configured[1] == "ran sample 0"
    assert len(configured) == 2
    sample = tmp_path / "run-root" / "sample-abc" / "sample"
    sample_h5 = sample / "base_populace_us_2024_puf_support.h5"
    printed = dict(
        line.split("=", 1)
        for line in result.stdout.splitlines()
        if line.startswith("BASE_")
    )
    assert printed["BASE_H5"] == str(sample_h5)
    assert printed["BASE_SHA"] == _sha256(sample_h5)
    assert (sample / "sample_receipt.json").is_file()


def test_an_accepted_sample_is_kept_only_for_the_settings_it_was_drawn_with(
    tmp_path: Path,
) -> None:
    """A rerun keeps the accepted sample when the sampler's command and the
    sampled base's sha256 are the ones it was drawn with, and stops,
    without sampling, when either changed."""
    first = _sample_stage(tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    configured = tmp_path / "configured.txt"
    configured.write_text("")

    again = _sample_stage(tmp_path)
    assert again.returncode == 0, again.stdout + again.stderr
    assert configured.read_text() == ""

    other_fraction = _sample_stage(tmp_path, {"SAMPLE_FRACTION": "0.1"})
    assert other_fraction.returncode == 1
    assert "drawn with other settings" in other_fraction.stdout
    assert configured.read_text() == ""

    other_base = _sample_stage(tmp_path, {"SAMPLE_BASE_SHA": "c" * 64})
    assert other_base.returncode == 1
    assert "drawn from a base H5 with sha256" in other_base.stdout
    assert configured.read_text() == ""


def _finished_by_an_earlier_supervisor(root: Path) -> Path:
    """Draw a sample, then leave it as a driver stopped during the sample
    stage leaves it: its supervisor finished and recorded an accepted result,
    but no driver marked the stage accepted."""
    drawn = _sample_stage(root)
    assert drawn.returncode == 0, drawn.stdout + drawn.stderr
    supervisor = root / "run-root" / "sample-abc" / "sample-sup"
    (supervisor / "ACCEPTED").unlink()
    (supervisor / "RESULT.json").write_text(
        json.dumps({"refusal": None, "returncode": 0}, indent=1) + "\n"
    )
    (root / "configured.txt").write_text("")
    return supervisor


def test_a_sample_an_earlier_supervisor_finished_is_kept_only_for_its_settings(
    tmp_path: Path,
) -> None:
    """The driver's run_stage accepts a result an earlier supervisor left;
    the sample is compared with the current settings before that, so a
    changed fraction or base stops the run, without sampling, and leaves the
    record of the base the sample was drawn from as it was."""
    for case, changes, reason in (
        ("fraction", {"SAMPLE_FRACTION": "0.1"}, "drawn with other settings"),
        ("base", {"SAMPLE_BASE_SHA": "c" * 64}, "drawn from a base H5 with sha256"),
    ):
        root = tmp_path / case
        supervisor = _finished_by_an_earlier_supervisor(root)
        refused = _sample_stage(root, changes, drivers_run_stage=True)
        assert refused.returncode == 1, refused.stdout + refused.stderr
        assert reason in refused.stdout
        assert not (supervisor / "ACCEPTED").exists()
        assert (root / "configured.txt").read_text() == ""
        recorded = root / "run-root" / "sample-abc" / "sample-base.sha256"
        assert recorded.read_text().strip() == "a" * 64

    root = tmp_path / "same"
    supervisor = _finished_by_an_earlier_supervisor(root)
    kept = _sample_stage(root, drivers_run_stage=True)
    assert kept.returncode == 0, kept.stdout + kept.stderr
    assert "sample finished earlier (rc 0); accepted" in kept.stdout
    assert (supervisor / "ACCEPTED").is_file()
    assert "launched" not in (root / "configured.txt").read_text()


def test_a_fresh_draw_moves_an_earlier_attempt_s_sample_aside(tmp_path: Path) -> None:
    """A sample stage that runs again after a failed or stopped attempt does
    not draw into that attempt's files: they are moved aside, and kept."""
    sample = tmp_path / "run-root" / "sample-abc" / "sample"
    sample.mkdir(parents=True)
    (sample / "partial.h5").write_text("an attempt that stopped")
    result = _sample_stage(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (sample / "partial.h5").exists()
    aside = list(sample.parent.glob("sample.failed-*"))
    assert len(aside) == 1
    assert (aside[0] / "partial.h5").read_text() == "an attempt that stopped"
    assert (sample / "sample_receipt.json").is_file()


def _after_the_sample_release(
    tmp_path: Path,
    *,
    returncode: int,
    dry_run: str = "1",
    recorded_check: str | None = "returncode=2 2026-12-03 19:00:00",
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the driver from the release stage's acceptance towards
    certification, in sample mode, on a release that exited ``returncode``.
    ``recorded_check`` is what the driver recorded, as the release started,
    about the dry run that checked it (None: nothing recorded)."""
    source = _driver_source()
    start = _position(source, '[ -f "$REL_OUT/build_record.json" ] || fail')
    end = _position(source, "wait_prior_supervisor certify\n")
    run_root = tmp_path / "run-root"
    run = run_root / "sample-abc"
    (run / "release-sup").mkdir(parents=True)
    (run / "release-sup" / "ACCEPTED").write_text(
        f"returncode={returncode} 2026-12-03 20:00:00\n"
    )
    (run / "release-dry-run-sup").mkdir()
    (run / "release-dry-run-sup" / "ACCEPTED").write_text(
        "returncode=2 2026-12-03 19:00:00\n"
    )
    if recorded_check is not None:
        (run / "release-dry-run.result").write_text(recorded_check + "\n")
    sample = run / "sample"
    sample.mkdir()
    receipt = sample / "sample_receipt.json"
    receipt.write_text('{"fraction": 0.05}')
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
        "BASE_H5": str(sample / "base.h5"),
        "BASE_SHA": "d" * 64,
        "SAMPLE_BASE_H5": "/fixture/base-out/base.h5",
        "SAMPLE_BASE_SHA": "a" * 64,
        "SAMPLE_FRACTION": "0.05",
        "SAMPLE_SEED": "0",
        "SAMPLE_RECEIPT": str(receipt),
        "PF_BLOCKED": "0",
        "BUILT_FAILED_GATES_RC": "3",
        "ROUTE_A_DRY_RUN": dry_run,
        "LOG": str(run_root / "route_a.log"),
    }
    script = "set -u\n" + _shell_settings(settings) + _driver_helpers()
    script += source[start:end] + "echo REACHED_THE_CERTIFY_STAGE\n"
    return _run_script(script), run_root


@pytest.mark.parametrize(("returncode", "failed"), [(0, False), (3, True)])
def test_the_sample_mode_stops_at_the_build_record(
    tmp_path: Path, returncode: int, failed: bool
) -> None:
    """A sample build is never probed, certified or handed over as a build:
    the run writes ROUTE_A_SAMPLED.json, naming the sample and the build, and
    exits 0, or 3 when the build failed its release gates."""
    result, run_root = _after_the_sample_release(tmp_path, returncode=returncode)
    assert result.returncode == returncode, result.stdout + result.stderr
    assert "REACHED_THE_CERTIFY_STAGE" not in result.stdout
    assert not (run_root / "ROUTE_A_BUILT.json").exists()
    handed_over = json.loads((run_root / "ROUTE_A_SAMPLED.json").read_text())
    run = run_root / "sample-abc"
    receipt = run / "sample" / "sample_receipt.json"
    assert handed_over == {
        **handed_over,
        "state": "sampled",
        "certified": False,
        "published": False,
        "staging": False,
        "build_commit": "c" * 40,
        "policyengine_us": "2.145.3",
        "sampled_base_h5": "/fixture/base-out/base.h5",
        "sampled_base_sha256": "a" * 64,
        "sample_fraction": 0.05,
        "sample_seed": 0,
        "sample_h5": str(run / "sample" / "base.h5"),
        "sample_sha256": "d" * 64,
        "sample_receipt": str(receipt),
        "sample_receipt_sha256": _sha256(receipt),
        "release_id": "populace-us-2024-x",
        "build_dir": str(run / "release-out" / "populace-us-2024-x"),
        "build_record": str(
            run / "release-out" / "populace-us-2024-x" / "build_record.json"
        ),
        "release_gates_failed": failed,
        "release_dry_run": "returncode=2 2026-12-03 19:00:00",
    }
    assert "next" in handed_over
    # The driver sets no memory figure for a sample run; the build record
    # holds the budget the release read.
    assert "memory_wait_gib" not in handed_over
    assert "memory_limit_gib" not in handed_over
    log = (run_root / "route_a.log").read_text()
    assert "ROUTE A SAMPLED" in log
    assert "certif" not in log.split("ROUTE A SAMPLED", 1)[0].lower()


@pytest.mark.parametrize(
    ("dry_run", "recorded_check", "reported"),
    [
        # A rerun with the dry run turned off still reports the dry run that
        # checked the build when its release started.
        ("0", "returncode=2 2026-12-03 19:00:00", "returncode=2 2026-12-03 19:00:00"),
        # A build released without a dry run is reported so, whatever dry
        # run an earlier attempt left.
        ("1", "not run (ROUTE_A_DRY_RUN=0)", "not run (ROUTE_A_DRY_RUN=0)"),
        # A build released before the driver recorded it says so.
        ("1", None, "not recorded"),
    ],
)
def test_the_sample_hand_over_reports_what_checked_the_build(
    tmp_path: Path, dry_run: str, recorded_check: str | None, reported: str
) -> None:
    """The record's release_dry_run is what the driver recorded about the
    dry run as the release started, not the rerun's ROUTE_A_DRY_RUN or
    whichever dry run's acceptance marker is present."""
    result, run_root = _after_the_sample_release(
        tmp_path, returncode=0, dry_run=dry_run, recorded_check=recorded_check
    )
    assert result.returncode == 0, result.stdout + result.stderr
    handed_over = json.loads((run_root / "ROUTE_A_SAMPLED.json").read_text())
    assert handed_over["release_dry_run"] == reported


def _release_start(
    tmp_path: Path, *, pending: str, dry_run: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the driver's release stage start, with a run_stage that only
    records that it ran, over a dry run accepted with exit 2."""
    source = _driver_source()
    start = _position(source, 'rm -f "$RUN/release.STOPPED"\n')
    end = _position(source, "RID=$(accepted_release_id)")
    run = tmp_path / "run-root" / "sample-abc"
    (run / "release-dry-run-sup").mkdir(parents=True)
    (run / "release-dry-run-sup" / "ACCEPTED").write_text(
        "returncode=2 2026-12-03 19:00:00\n"
    )
    (run / "release-dry-run.result").write_text("returncode=0 from an earlier start\n")
    settings = {
        "RUN": str(run),
        "RUN_ROOT": str(run.parent),
        "LOG": str(run.parent / "route_a.log"),
        "RELEASE_PENDING": pending,
        "ROUTE_A_DRY_RUN": dry_run,
        # The build mode the driver reads from ROUTE_A_CHECKS before this
        # section runs (tracker task 3.1 · 6).
        "ROUTE_A_BUILD_CHECKS": "enforce",
        "BUILT_FAILED_GATES_RC": "3",
    }
    script = "set -u\n" + _shell_settings(settings) + _driver_helpers()
    script += 'run_stage() { echo "ran $1"; }\n' + _function("stage_done") + "\n"
    script += source[start:end]
    return _run_script(script), run


@pytest.mark.parametrize(
    ("pending", "dry_run", "recorded"),
    [
        ("1", "1", "returncode=2 2026-12-03 19:00:00"),
        ("1", "0", "not run (ROUTE_A_DRY_RUN=0)"),
        # A release an earlier, stopped driver's supervisor finished keeps
        # what that driver recorded as it started.
        ("0", "0", "returncode=0 from an earlier start"),
    ],
)
def test_the_release_records_the_dry_run_that_checked_it_as_it_starts(
    tmp_path: Path, pending: str, dry_run: str, recorded: str
) -> None:
    result, run = _release_start(tmp_path, pending=pending, dry_run=dry_run)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ran release" in result.stdout
    assert (run / "release-dry-run.result").read_text().strip() == recorded


def test_the_sample_mode_s_stages_and_hand_over() -> None:
    """A sample run removes the hand-over an earlier one left before it
    starts, runs no release-gate preflight on its base, and configures the
    dry run and the release as a full build does; it keeps its stages in a
    run directory of its own."""
    source = _driver_source()
    lock = _position(source, 'echo $$ > "$LOCK/pid"')
    removed = _position(source, 'rm -f "$RUN_ROOT/ROUTE_A_SAMPLED.json"')
    started = _position(source, 'log "route A driver start (pid $$)"')
    assert lock < removed < started
    assert "RUN=$RUN_ROOT/sample-${C:0:12}" in source
    no_preflight = _position(
        source, 'if [ "$MODE" = sample ]; then\n  log "preflight-base: not run'
    )
    preflight_choice = _position(
        source, 'elif [ -z "$PREFLIGHT_NEW_LINEAGE_ARGS" ]; then'
    )
    assert no_preflight < preflight_choice
    assert 'write_config release-dry-run 22 14400 50000 "$W"' in source
    assert (
        'write_config release 45 "${RELEASE_WALL_SECONDS:-345600}" 2000000 "$W"'
        in source
    )
    # The sample hand-over comes before the probe and certification.
    handed_over = _position(source, '"$RUN_ROOT/ROUTE_A_SAMPLED.json"', removed + 1)
    probe = _position(source, 'if [ "$MODE" = probe ]; then\n  probe_commands')
    certify = _position(source, "run_stage certify 0")
    assert handed_over < probe < certify
