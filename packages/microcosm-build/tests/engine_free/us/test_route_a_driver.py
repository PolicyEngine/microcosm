"""Exercise Route A orchestration without loading a country engine."""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from test_support.microcosm_build.route_a_driver import (
    ROUTE_A_TOOLS,
    SECRET_ALIASES,
    run_driver_settings,
    write_executable,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


#: The release stage's supervisor configuration: the free disk it waits for,
#: then its wall time.
_RELEASE_CONFIG = 'write_config release 45 "${RELEASE_WALL_SECONDS:-345600}"'
#: The guard that refuses to keep an accepted build built with other settings.
_RERUN_GUARD = (
    'if { [ "$MODE" = run ] || [ "$MODE" = sample ]; } && '
    '[ "$RELEASE_PENDING" = 0 ]; then'
)


def _function(name: str) -> str:
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    match = re.search(rf"(?ms)^{name}\(\)\s*\{{.*?^\}}", source)
    assert match is not None, f"driver has no {name} function"
    return match.group(0)


def _release_result(
    staging: str | None, *, checks: str | None = None, extras: str = ""
) -> subprocess.CompletedProcess[bytes]:
    """release_command on fixture settings. ``checks`` is the build mode
    (ROUTE_A_BUILD_CHECKS, which ROUTE_A_CHECKS sets), left unset when None."""
    settings = {
        "W": "/fixture/worktree",
        "PY": sys.executable,
        "BASE_H5": "/fixture/base with spaces.h5",
        "FEED": "/fixture/feed.jsonl",
        "FEED_SHA": "a" * 64,
        "SSI": "/fixture/ssi.json",
        "SSI_SHA": "b" * 64,
        "SCF": "/fixture/scf.dta",
        "EXPORT_MASS_REF_RECORD": "/fixture/reference/input_mass_reference.json",
        "REL_OUT": "/fixture/release-out",
        "RID": "fixture-release",
        "REL_CKPT": "/fixture/checkpoints",
        "RELEASE_EXTRA_ARGS": extras,
        "TOKEN_WRAPPER": str(ROUTE_A_TOOLS / "with_hf_token.sh"),
        "AGENT_SECRET": "/fixture/agent-secret",
    }
    script = "set -eu\nfail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
    script += "\n".join(
        f"{key}={shlex.quote(value)}" for key, value in settings.items()
    )
    script += "\nunset ROUTE_A_STAGING ROUTE_A_BUILD_CHECKS\n"
    if staging is not None:
        script += f"ROUTE_A_STAGING={shlex.quote(staging)}\n"
    if checks is not None:
        script += f"ROUTE_A_BUILD_CHECKS={shlex.quote(checks)}\n"
    script += _function("release_command")
    script += '\nrelease_command\nprintf "%s\\0" "${RELEASE_ARGV[@]}"\n'
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, check=False, timeout=20
    )


def _release_argv(staging: str | None, **kwargs: str) -> list[str]:
    result = _release_result(staging, **kwargs)
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode().rstrip("\0").split("\0")


def _flag_checker():
    spec = importlib.util.spec_from_file_location(
        "route_a_check_flags", ROUTE_A_TOOLS / "check_flags.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shell_sources() -> list[Path]:
    return sorted(ROUTE_A_TOOLS.glob("*.sh")) + [ROUTE_A_TOOLS / "route_a.env.example"]


def _example_extra_args() -> str:
    source = shlex.quote(str(ROUTE_A_TOOLS / "route_a.env.example"))
    result = subprocess.run(
        [
            "bash",
            "-c",
            "PE=/fixture; unset RELEASE_EXTRA_ARGS; "
            f". {source}; "
            'printf "%s" "$RELEASE_EXTRA_ARGS"',
        ],
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode()


@pytest.mark.parametrize("override", [False, True])
def test_feed_and_crosswalk_pins_keep_defaults_or_settings_overrides(
    tmp_path: Path, override: bool
) -> None:
    historical_feed = "b85437390021777e746f507c5890305496baf5fc7f2c78ba08ddb090f4839801"
    historical_crosswalk = (
        "c7cb040b1f57ca2ea2adcbfe60cc2b250ca23acbc4b640cd421e766fa54c1aec"
    )
    overrides = (
        {
            "FEED_SHA": "a" * 64,
            "FEED_BYTES": "123",
            "CROSSWALK_SHA": "b" * 64,
            "BASE_LEDGER_FACTS": str(tmp_path / "historical-base-feed.jsonl"),
            "BASE_LEDGER_FACTS_SHA": historical_feed,
        }
        if override
        else {}
    )
    result = run_driver_settings(
        tmp_path,
        overrides,
        '\ninput_rows\nprintf "crosswalk|%s\\n" "$CROSSWALK_SHA"\n',
    )
    assert result.returncode == 0, result.stderr.decode()
    rows = {
        row[0]: row[1:]
        for row in map(lambda s: s.split("|"), result.stdout.decode().splitlines())
    }
    release = rows["release_ledger_facts"]
    base = rows["base_ledger_facts"]
    assert release[1:3] == (
        ["a" * 64, "123"] if override else [historical_feed, "164603204"]
    )
    assert rows["crosswalk"] == ["b" * 64 if override else historical_crosswalk]
    assert base[1] == historical_feed
    assert base[0] == (overrides["BASE_LEDGER_FACTS"] if override else release[0])


@pytest.mark.parametrize("mismatch", [None, "sha", "size"])
def test_overridden_feed_pin_still_verifies_digest_and_size(
    tmp_path: Path, mismatch: str | None
) -> None:
    feed = tmp_path / "new-feed.jsonl"
    payload = b'{"fixture": "new release feed"}\n'
    feed.write_bytes(payload)
    result = run_driver_settings(
        tmp_path,
        {
            "FEED": str(feed),
            "FEED_SHA": "0" * 64
            if mismatch == "sha"
            else hashlib.sha256(payload).hexdigest(),
            "FEED_BYTES": str(len(payload) + (mismatch == "size")),
        },
        """
# Exercise the driver's registered release row with real tiny bytes; no
# production input or git repository is read. The driver's own size helper
# runs, so this also proves it on the CI runner's (GNU) stat.
registered_rows=$(input_rows)
input_rows() { printf '%s\\n' "$registered_rows" | awk -F '|' '$1 == "release_ledger_facts"'; }
verify_inputs
printf '%s\\n' "${#INPUT_PROBLEMS[@]}"
""",
    )
    assert result.returncode == 0, result.stderr.decode()
    assert result.stdout.decode().strip() == ("0" if mismatch is None else "1")
    report = json.loads((tmp_path / "run_root" / "inputs.resolved.json").read_text())
    assert len(report["inputs"]) == 1
    assert report["inputs"][0]["status"] == (
        "ok" if mismatch is None else f"{mismatch}_mismatch"
    )


@pytest.mark.parametrize("override", [False, True])
def test_ladder_pins_keep_defaults_or_settings_overrides(
    tmp_path: Path, override: bool
) -> None:
    overrides = {"LADDER_SHA": "d" * 64, "LADDER_BYTES": "456"} if override else {}
    result = run_driver_settings(tmp_path, overrides, "\ninput_rows\n")
    assert result.returncode == 0, result.stderr.decode()
    rows = {
        row[0]: row[1:]
        for row in (line.split("|") for line in result.stdout.decode().splitlines())
    }
    # The default is the published run's d713 ladder.
    assert rows["block_ladder_npz"][1:3] == (
        ["d" * 64, "456"]
        if override
        else [
            "6840b990acdfa2003d7723da5595e3cfff7205a4fa3d8d6206ed835c85c3f233",
            "18991218",
        ]
    )


@pytest.mark.parametrize(
    ("rule", "members", "problem"),
    [
        ("block_v1", ("block_geoid.npy", "puma.npy"), None),
        ("block_v1", ("block_geoid.npy",), "has no per-block puma array"),
        ("block_v1", None, "could not be read to list its arrays"),
        ("legacy", ("block_geoid.npy",), None),
    ],
)
def test_block_v1_requires_the_ladder_s_puma_array(
    tmp_path: Path, rule: str, members: tuple[str, ...] | None, problem: str | None
) -> None:
    ladder = tmp_path / "ladder.npz"
    if members is None:
        ladder.write_bytes(b"not a zip archive\n")
    else:
        with zipfile.ZipFile(ladder, "w") as archive:
            for name in members:
                archive.writestr(name, b"fixture")
    payload = ladder.read_bytes()
    result = run_driver_settings(
        tmp_path,
        {
            "LOCATION_RULE": rule,
            "LADDER": str(ladder),
            "LADDER_SHA": hashlib.sha256(payload).hexdigest(),
            "LADDER_BYTES": str(len(payload)),
        },
        """
# Only the ladder row, with its true digest and size, so any problem is the
# PUMA check's.
registered_rows=$(input_rows)
input_rows() { printf '%s\\n' "$registered_rows" | awk -F '|' '$1 == "block_ladder_npz"'; }
verify_inputs
printf '%s\\n' ${INPUT_PROBLEMS[@]+"${INPUT_PROBLEMS[@]}"}
""",
    )
    assert result.returncode == 0, result.stderr.decode()
    problems = [line for line in result.stdout.decode().splitlines() if line]
    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1
        assert problem in problems[0]
        assert str(ladder) in problems[0]


@pytest.mark.parametrize(
    "openssl",
    [
        # Nothing on stdout: openssl could not open the file.
        "openssl() { return 1; }",
        # An error on stdout instead of a digest.
        "openssl() { echo 'Operation not permitted'; }",
        # A digest-shaped line that is not 64 hex digits.
        "openssl() { echo '0123 *x'; }",
    ],
)
def test_an_input_openssl_cannot_read_is_unreadable_not_an_empty_digest(
    tmp_path: Path, openssl: str
) -> None:
    # On 2026-11-17 a launchd job's /usr/bin/openssl could not read the
    # archive drive, and sha_of turned that into an empty digest. Now it
    # prints nothing and fails, and the input is reported as unreadable.
    feed = tmp_path / "new-feed.jsonl"
    payload = b'{"fixture": "feed"}\n'
    feed.write_bytes(payload)
    result = run_driver_settings(
        tmp_path,
        {
            "FEED": str(feed),
            "FEED_SHA": hashlib.sha256(payload).hexdigest(),
            "FEED_BYTES": str(len(payload)),
        },
        f"""
registered_rows=$(input_rows)
input_rows() {{ printf '%s\\n' "$registered_rows" | awk -F '|' '$1 == "release_ledger_facts"'; }}
{openssl}
if out=$(sha_of "{feed}"); then echo "sha_of ok [$out]"; else echo "sha_of failed [$out]"; fi
verify_inputs
printf '%s\\n' "${{INPUT_PROBLEMS[@]}}"
""",
    )
    assert result.returncode == 0, result.stderr.decode()
    lines = result.stdout.decode().splitlines()
    assert lines[0] == "sha_of failed []"
    assert lines[1:] == [f"release_ledger_facts could not be read to hash it: {feed}"]
    report = json.loads((tmp_path / "run_root" / "inputs.resolved.json").read_text())
    assert report["inputs"][0]["status"] == "unreadable"
    assert report["inputs"][0]["observed_sha256"] == ""


def test_the_crosswalk_and_base_digests_refuse_an_unreadable_file() -> None:
    # These run after the fetch, where the settings harness stops, so the
    # source is checked: neither compares nor records an empty digest.
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    assert (
        'CROSSWALK_ACTUAL=$(sha_of "$W/$CROSSWALK_REL") || fail "could not read'
        in source
    )
    assert 'BASE_SHA=$(sha_of "$BASE_H5") || fail "could not read $BASE_H5' in source
    assert "[[ $BASE_SHA =~ ^[0-9a-f]{64}$ ]] || fail" in source
    assert '"$(sha_of ' not in source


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
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["commit", "-q", "-m", "fixture"],
        # check_commit looks for the commit on origin's branches.
        ["update-ref", "refs/remotes/origin/main", "HEAD"],
    ):
        subprocess.run([*git, *args], check=True, capture_output=True, timeout=20)
    sha = subprocess.run(
        [*git, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout.strip()
    return main, sha


_FEED_PIN_REL = "packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json"
_CROSSWALK_DATA = "packages/microcosm-build/src/microcosm/build/us_runtime/data"
#: The packaged crosswalk each location rule's base command passes.
_CROSSWALK_RELS = {
    "legacy": f"{_CROSSWALK_DATA}/congressional_district_vintage_crosswalk_118_to_119.csv",
    "block_v1": f"{_CROSSWALK_DATA}/congressional_district_vintage_crosswalk.csv",
}
_EMITTER_FLOOR_REL = (
    "packages/microcosm-build/src/microcosm/build/minimum_emitter_version.json"
)


def _report_lines(commands: str) -> str:
    return (
        commands
        + """
for x in ${COMMIT_NOTES[@]+"${COMMIT_NOTES[@]}"}; do printf 'NOTE %s\\n' "$x"; done
for x in ${COMMIT_BLOCKERS[@]+"${COMMIT_BLOCKERS[@]}"}; do printf 'BLOCKER %s\\n' "$x"; done
"""
    )


@pytest.mark.parametrize("location_rule", sorted(_CROSSWALK_RELS))
def test_stale_feed_and_crosswalk_blockers_name_the_commits_pins(
    tmp_path: Path, location_rule: str
) -> None:
    """The driver keeps the published run's pins by default; a commit that
    moved them gets blockers naming the commit's own values, so a rerun's
    settings can copy them."""

    crosswalk = "state,district\nCT,1\n"
    main, sha = _tiny_main(
        tmp_path,
        {
            _FEED_PIN_REL: json.dumps({"facts_sha256": "c" * 64}, indent=2) + "\n",
            _CROSSWALK_RELS[location_rule]: crosswalk,
        },
    )
    result = run_driver_settings(
        tmp_path,
        {
            "MAIN": str(main),
            "FEED_SHA": "a" * 64,
            "CROSSWALK_SHA": "b" * 64,
            "LOCATION_RULE": location_rule,
        },
        _report_lines(f"\ncheck_commit {sha} {sha}\n"),
    )
    assert result.returncode == 0, result.stderr.decode()
    lines = result.stdout.decode().splitlines()
    digest = hashlib.sha256(crosswalk.encode()).hexdigest()
    assert any(
        line.startswith("BLOCKER ")
        and f"does not pin facts_sha256 {'a' * 64}" in line
        and f"it pins {'c' * 64}" in line
        for line in lines
    ), lines
    assert any(
        line.startswith("BLOCKER ")
        and f"crosswalk at {sha} is {digest}, not {'b' * 64}" in line
        for line in lines
    ), lines
    # check_commit ends with the emitter check (no floor file here).
    assert f"NOTE no {_EMITTER_FLOOR_REL} at {sha}; emitter not checked" in lines


@pytest.mark.parametrize("location_rule", sorted(_CROSSWALK_RELS))
def test_a_missing_crosswalk_blocks_without_naming_a_digest(
    tmp_path: Path, location_rule: str
) -> None:
    main, sha = _tiny_main(
        tmp_path,
        {_FEED_PIN_REL: json.dumps({"facts_sha256": "c" * 64}) + "\n"},
    )
    result = run_driver_settings(
        tmp_path,
        {"MAIN": str(main), "FEED_SHA": "c" * 64, "LOCATION_RULE": location_rule},
        _report_lines(f"\ncheck_commit {sha} {sha}\n"),
    )
    assert result.returncode == 0, result.stderr.decode()
    lines = result.stdout.decode().splitlines()
    assert (
        f"BLOCKER no packaged CD vintage crosswalk at {sha} "
        f"({_CROSSWALK_RELS[location_rule]})"
    ) in lines
    assert not [line for line in lines if "set CROSSWALK_SHA" in line]


@pytest.mark.parametrize("location_rule", sorted(_CROSSWALK_RELS))
def test_matching_feed_and_crosswalk_pins_are_notes_not_blockers(
    tmp_path: Path, location_rule: str
) -> None:
    crosswalk = "state,district\nCT,1\n"
    digest = hashlib.sha256(crosswalk.encode()).hexdigest()
    main, sha = _tiny_main(
        tmp_path,
        {
            _FEED_PIN_REL: json.dumps({"facts_sha256": "c" * 64}, indent=2) + "\n",
            _CROSSWALK_RELS[location_rule]: crosswalk,
        },
    )
    result = run_driver_settings(
        tmp_path,
        {
            "MAIN": str(main),
            "FEED_SHA": "c" * 64,
            "CROSSWALK_SHA": digest,
            "LOCATION_RULE": location_rule,
        },
        _report_lines(f"\ncheck_commit {sha} {sha}\n"),
    )
    assert result.returncode == 0, result.stderr.decode()
    lines = result.stdout.decode().splitlines()
    assert f"NOTE us/chronicle_feed.json at {sha} pins facts_sha256 {'c' * 64}" in lines
    assert f"NOTE packaged CD vintage crosswalk at {sha} = {digest}" in lines
    blockers = [line for line in lines if line.startswith("BLOCKER ")]
    assert not [line for line in blockers if "chronicle_feed.json" in line], blockers
    assert not [line for line in blockers if "CD vintage crosswalk" in line], blockers


@pytest.mark.parametrize(
    ("location_rule", "mode", "builds_a_base"),
    [
        ("legacy", "MODE=run CERTIFY_ONLY=0", True),
        # --resolve checks the commit before it knows whether a build is accepted.
        ("legacy", "MODE=resolve; unset CERTIFY_ONLY", True),
        # block_v1 draws no district from the facts file.
        ("block_v1", "MODE=run CERTIFY_ONLY=0", False),
        # A sample run draws from a base that is already built.
        ("legacy", "MODE=sample CERTIFY_ONLY=0", False),
        ("legacy", "MODE=probe CERTIFY_ONLY=1", False),
        ("legacy", "MODE=run CERTIFY_ONLY=1", False),
        ("legacy", "MODE=run CERTIFY_ONLY=1 REBUILD=1", True),
        # A release on another run's accepted base builds none.
        ("legacy", "MODE=run CERTIFY_ONLY=0 BASE_FROM_RUN=/earlier/run", False),
        (
            "legacy",
            "MODE=resolve BASE_FROM_RUN=/earlier/run; unset CERTIFY_ONLY",
            False,
        ),
    ],
)
def test_a_legacy_base_refuses_a_facts_file_of_its_own(
    tmp_path: Path, location_rule: str, mode: str, builds_a_base: bool
) -> None:
    """A run that builds a legacy base draws its districts from the facts file."""

    main, sha = _tiny_main(
        tmp_path,
        {_FEED_PIN_REL: json.dumps({"facts_sha256": "c" * 64}, indent=2) + "\n"},
    )
    settings = {
        "MAIN": str(main),
        "FEED_SHA": "c" * 64,
        "LOCATION_RULE": location_rule,
    }
    refused = {}
    for base_facts in ("a" * 64, "c" * 64):
        result = run_driver_settings(
            tmp_path,
            {**settings, "BASE_LEDGER_FACTS_SHA": base_facts},
            _report_lines(f"\n{mode}\ncheck_commit {sha} {sha}\n"),
        )
        assert result.returncode == 0, result.stderr.decode()
        refused[base_facts] = [
            line
            for line in result.stdout.decode().splitlines()
            if line.startswith("BLOCKER BASE_LEDGER_FACTS_SHA ")
        ]
    assert len(refused["a" * 64]) == int(builds_a_base)
    assert refused["c" * 64] == []


def _emitter_stub(
    where: Path, answer: str, status: int = 0, name: str = "emitter-stub"
) -> Path:
    return write_executable(
        where / name,
        "#!/bin/bash\n"
        '[ "$#" = 1 ] && [ "$1" = version ] || exit 64\n'
        f"printf '%s\\n' {shlex.quote(answer)}\n"
        f"exit {status}\n",
    )


_FLOOR = '{"minimum_emitter_version": "0.16.0"}\n'
_GOOD_EMITTER = '{"emitter_version": "0.16.0", "protocol_versions": [1]}'


def _emitter_line(floor: str, env: dict[str, str], cwd: Path | None = None) -> str:
    """The one line ``tools/route_a/check_emitter.py`` prints."""

    result = subprocess.run(
        [sys.executable, "-I", str(ROUTE_A_TOOLS / "check_emitter.py")],
        input=floor,
        env={"PATH": "/usr/bin:/bin", **env},
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == 1, lines
    return lines[0]


def _assert_problem(line: str, problem: str, required: bool) -> None:
    assert problem in line, line
    if required:
        assert line.startswith("BLOCKER "), line
        assert "would stop before any work" in line
    else:
        assert line.startswith("NOTE "), line
        assert "without collector telemetry" in line


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize(
    ("answer", "status", "problem"),
    [
        (_GOOD_EMITTER, 0, None),
        ('{"emitter_version": "0.17.2rc1", "protocol_versions": [1, 2]}', 0, None),
        (
            '{"emitter_version": "0.13.0", "protocol_versions": [1]}',
            0,
            "older than the commit's floor 0.16.0",
        ),
        (
            '{"emitter_version": "0.9.10", "protocol_versions": [1]}',
            0,
            "older than the commit's floor 0.16.0",
        ),
        ("not json", 0, "printed no JSON object"),
        ('["0.16.0"]', 0, "printed no JSON object"),
        ('{"emitter_version": "dev"}', 0, "reported no release version"),
        (
            '{"emitter_version": "v0.16.0", "protocol_versions": [1]}',
            0,
            "reported no release version",
        ),
        (_GOOD_EMITTER, 7, "exited 7"),
    ],
)
def test_emitter_check_follows_the_releases_version_rules(
    tmp_path: Path, answer: str, status: int, problem: str | None, required: bool
) -> None:
    """``check_emitter.py`` repeats ``telemetry_emitter._start_emitter``: the
    version command must exit 0 with a JSON object whose ``emitter_version``
    starts with a release at or above the floor."""

    env = {"MICROCOSM_EMITTER_COMMAND": str(_emitter_stub(tmp_path, answer, status))}
    if required:
        env["MICROCOSM_TELEMETRY_REQUIRED"] = "1"
    line = _emitter_line(_FLOOR, env)
    if problem is None:
        assert line.startswith("NOTE microcosm-emitter 0."), line
        assert line.endswith("meets the commit's floor 0.16.0")
        return
    _assert_problem(line, problem, required)


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ('{"emitter_version": "0.17.2"}', "printed no list of protocol versions"),
        (
            '{"emitter_version": "0.17.2", "protocol_versions": ["1"]}',
            "printed no list of protocol versions",
        ),
        (
            '{"emitter_version": "0.17.2", "protocol_versions": [2]}',
            "not protocol version 1",
        ),
    ],
)
def test_a_required_build_also_needs_protocol_version_1(
    tmp_path: Path, answer: str, problem: str
) -> None:
    command = str(_emitter_stub(tmp_path, answer))
    required = _emitter_line(
        _FLOOR,
        {"MICROCOSM_EMITTER_COMMAND": command, "MICROCOSM_TELEMETRY_REQUIRED": "1"},
    )
    _assert_problem(required, problem, True)
    # The release reads the protocol list only when telemetry is required.
    optional = _emitter_line(_FLOOR, {"MICROCOSM_EMITTER_COMMAND": command})
    assert optional.startswith("NOTE microcosm-emitter 0.17.2 at "), optional


def test_emitter_command_lookup_follows_the_release(tmp_path: Path) -> None:
    stub = _emitter_stub(tmp_path, _GOOD_EMITTER)
    # Padding, Unicode whitespace included, is stripped as str.strip() does.
    padded = _emitter_line(_FLOOR, {"MICROCOSM_EMITTER_COMMAND": f"\u0085 {stub}\t"})
    assert (
        padded
        == f"NOTE microcosm-emitter 0.16.0 at {stub} meets the commit's floor 0.16.0"
    )
    # Unset, the default name on PATH.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    on_path = _emitter_stub(bin_dir, _GOOD_EMITTER, name="microcosm-emitter")
    found = _emitter_line(_FLOOR, {"PATH": f"{bin_dir}:/usr/bin:/bin"})
    assert found.startswith(f"NOTE microcosm-emitter 0.16.0 at {on_path} "), found
    missing = _emitter_line(_FLOOR, {})
    _assert_problem(
        missing, "no microcosm-emitter found (microcosm-emitter on PATH)", False
    )
    # A relative path resolves against the working directory, and the stages
    # run in the build worktree, so it is refused even where it resolves.
    relative = _emitter_line(
        _FLOOR,
        {
            "MICROCOSM_EMITTER_COMMAND": "bin/microcosm-emitter",
            "MICROCOSM_TELEMETRY_REQUIRED": "1",
        },
        cwd=tmp_path,
    )
    _assert_problem(relative, "is the relative path 'bin/microcosm-emitter'", True)


def test_a_relative_path_entry_before_the_emitter_is_refused(
    tmp_path: Path,
) -> None:
    """``shutil.which`` searches relative and empty PATH entries against the
    working directory, and the stages run in the build worktree."""

    local = tmp_path / "bin"
    local.mkdir()
    _emitter_stub(local, _GOOD_EMITTER, name="microcosm-emitter")
    required = {"MICROCOSM_TELEMETRY_REQUIRED": "1"}
    relative = _emitter_line(
        _FLOOR, {**required, "PATH": "bin:/usr/bin:/bin"}, cwd=tmp_path
    )
    _assert_problem(relative, "the relative PATH entry 'bin' comes before", True)
    empty = _emitter_line(_FLOOR, {**required, "PATH": ":/usr/bin:/bin"}, cwd=local)
    _assert_problem(empty, "an empty PATH entry (the working directory)", True)
    # Found in an absolute entry first: the relative one after it is never
    # searched.
    absolute = tmp_path / "abs"
    absolute.mkdir()
    found = _emitter_stub(absolute, _GOOD_EMITTER, name="microcosm-emitter")
    line = _emitter_line(
        _FLOOR, {**required, "PATH": f"{absolute}:bin:/usr/bin"}, cwd=tmp_path
    )
    assert line.startswith(f"NOTE microcosm-emitter 0.16.0 at {found} "), line
    # An absolute MICROCOSM_EMITTER_COMMAND does not search PATH.
    line = _emitter_line(
        _FLOOR,
        {**required, "PATH": "bin:/usr/bin", "MICROCOSM_EMITTER_COMMAND": str(found)},
        cwd=tmp_path,
    )
    assert line.startswith(f"NOTE microcosm-emitter 0.16.0 at {found} "), line


@pytest.mark.parametrize("required", [False, True])
def test_undecodable_standard_error_does_not_fail_the_check_as_in_the_release(
    tmp_path: Path, required: bool
) -> None:
    """The release reads ``version`` through microcosm-emitter-interface, which
    decodes the command's output with replacement characters, so bytes on
    standard error that are not UTF-8 do not stop a valid answer."""

    stub = write_executable(
        tmp_path / "bytes-emitter",
        "#!/bin/bash\n"
        f"printf '%s\\n' {shlex.quote(_GOOD_EMITTER)}\n"
        "printf '\\377\\n' >&2\n",
    )
    env = {"MICROCOSM_EMITTER_COMMAND": str(stub)}
    if required:
        env["MICROCOSM_TELEMETRY_REQUIRED"] = "1"
    line = _emitter_line(_FLOOR, env)
    assert line == (
        f"NOTE microcosm-emitter 0.16.0 at {stub} meets the commit's floor 0.16.0"
    )


@pytest.mark.parametrize("required", [False, True])
def test_an_undecodable_version_answer_is_no_json_object_as_in_the_release(
    tmp_path: Path, required: bool
) -> None:
    stub = write_executable(
        tmp_path / "bytes-emitter", "#!/bin/bash\nprintf '\\377\\n'\n"
    )
    env = {"MICROCOSM_EMITTER_COMMAND": str(stub)}
    if required:
        env["MICROCOSM_TELEMETRY_REQUIRED"] = "1"
    line = _emitter_line(_FLOOR, env)
    _assert_problem(line, "printed no JSON object", required)


def test_a_version_command_that_hangs_is_cut_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location(
        "route_a_check_emitter", ROUTE_A_TOOLS / "check_emitter.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.TIMEOUT_SECONDS == 15.0  # the release's STARTUP_TIMEOUT_SECONDS
    monkeypatch.setattr(module, "TIMEOUT_SECONDS", 0.5)
    hang = write_executable(tmp_path / "hang", "#!/bin/bash\nexec sleep 30\n")
    monkeypatch.setenv("MICROCOSM_EMITTER_COMMAND", str(hang))
    monkeypatch.setenv("MICROCOSM_TELEMETRY_REQUIRED", "1")
    _assert_problem(module.check(_FLOOR), "did not answer within 0.5 s", True)


@pytest.mark.parametrize(
    "floor",
    [
        '{"minimum_emitter_version": "0.16.0junk"}',
        '{"minimum_emitter_version": "0.16"}',
        '{"minimum_emitter_version": ""}',
        "{}",
        "not json",
    ],
)
def test_a_floor_the_release_cannot_read_blocks(tmp_path: Path, floor: str) -> None:
    command = str(_emitter_stub(tmp_path, _GOOD_EMITTER))
    line = _emitter_line(floor, {"MICROCOSM_EMITTER_COMMAND": command})
    assert line.startswith("BLOCKER the commit's minimum_emitter_version.json"), line


@pytest.mark.parametrize("setting", ["yes", "true", " 1", ""])
def test_a_telemetry_setting_the_release_refuses_blocks(
    tmp_path: Path, setting: str
) -> None:
    command = str(_emitter_stub(tmp_path, _GOOD_EMITTER))
    line = _emitter_line(
        _FLOOR,
        {"MICROCOSM_EMITTER_COMMAND": command, "MICROCOSM_TELEMETRY_REQUIRED": setting},
    )
    assert line == (
        f"BLOCKER MICROCOSM_TELEMETRY_REQUIRED is {setting!r}; the release "
        "accepts only 1, 0 or unset and refuses anything else"
    )


def _driver_emitter(tmp_path: Path, overrides: dict[str, str], sha: str) -> list[str]:
    result = run_driver_settings(
        tmp_path,
        overrides,
        _report_lines(
            f"\nSCRIPT_DIR={shlex.quote(str(ROUTE_A_TOOLS))}\n"
            f"COMMIT_NOTES=(); COMMIT_BLOCKERS=()\ncheck_emitter {sha}\n"
        ),
    )
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode().splitlines()


def test_driver_settings_reach_the_emitter_check_and_the_stages(tmp_path: Path) -> None:
    """Settings-file values are exported, so the check and the stages (which
    inherit the driver's environment) see them."""

    main, sha = _tiny_main(tmp_path, {_EMITTER_FLOOR_REL: _FLOOR})
    old = str(_emitter_stub(tmp_path, '{"emitter_version": "0.13.0"}'))
    good = str(_emitter_stub(tmp_path, _GOOD_EMITTER, name="good-emitter"))
    required = {"MAIN": str(main), "MICROCOSM_TELEMETRY_REQUIRED": "1"}
    assert _driver_emitter(
        tmp_path, {**required, "MICROCOSM_EMITTER_COMMAND": old}, sha
    ) == [
        f"BLOCKER microcosm-emitter 0.13.0 at {old} is older than the commit's floor "
        "0.16.0 (uv tool install --upgrade 'microcosm-emitter>=0.16.0', or point "
        "MICROCOSM_EMITTER_COMMAND at a newer one); MICROCOSM_TELEMETRY_REQUIRED=1, "
        "so the release would stop before any work"
    ]
    assert _driver_emitter(
        tmp_path, {**required, "MICROCOSM_EMITTER_COMMAND": good}, sha
    ) == [f"NOTE microcosm-emitter 0.16.0 at {good} meets the commit's floor 0.16.0"]
    exported = run_driver_settings(
        tmp_path,
        {**required, "MICROCOSM_EMITTER_COMMAND": good},
        "\nprintenv MICROCOSM_TELEMETRY_REQUIRED\nprintenv MICROCOSM_EMITTER_COMMAND\n",
    )
    assert exported.stdout.decode().splitlines() == ["1", good]


def test_the_post_export_worker_setting_reaches_certification(tmp_path: Path) -> None:
    """A settings-file ``MICROCOSM_POST_EXPORT_WORKERS`` is exported, so the
    certify stage (which inherits the driver's environment) scores with the
    workers it names, or serially."""

    main, _ = _tiny_main(tmp_path, {_EMITTER_FLOOR_REL: _FLOOR})
    exported = run_driver_settings(
        tmp_path,
        {"MAIN": str(main), "MICROCOSM_POST_EXPORT_WORKERS": "serial"},
        "\nprintenv MICROCOSM_POST_EXPORT_WORKERS\n",
    )
    assert exported.stdout.decode().splitlines() == ["serial"]
    example = (ROUTE_A_TOOLS / "route_a.env.example").read_text(encoding="utf-8")
    assert "MICROCOSM_POST_EXPORT_WORKERS" in example


def test_the_build_engine_worker_setting_reaches_the_release_build(
    tmp_path: Path,
) -> None:
    """A settings-file ``MICROCOSM_BUILD_ENGINE_WORKERS`` is exported, so the
    release stage (which inherits the driver's environment) compiles its
    targets, and its export audit's, and runs its input runs with the workers
    it names, or serially (tracker tasks 2.3 · 1 and 2.3 · 2)."""

    main, _ = _tiny_main(tmp_path, {_EMITTER_FLOOR_REL: _FLOOR})
    exported = run_driver_settings(
        tmp_path,
        {"MAIN": str(main), "MICROCOSM_BUILD_ENGINE_WORKERS": "serial"},
        "\nprintenv MICROCOSM_BUILD_ENGINE_WORKERS\n",
    )
    assert exported.stdout.decode().splitlines() == ["serial"]
    example = (ROUTE_A_TOOLS / "route_a.env.example").read_text(encoding="utf-8")
    assert "MICROCOSM_BUILD_ENGINE_WORKERS" in example


def test_the_resource_settings_reach_every_stage(tmp_path: Path) -> None:
    """Settings-file ``MICROCOSM_MEMORY_BUDGET`` and ``MICROCOSM_MAX_CORES`` are
    exported, so every stage (which inherits the driver's environment) holds
    to them (tracker task 1.8 · 1)."""

    main, _ = _tiny_main(tmp_path, {_EMITTER_FLOOR_REL: _FLOOR})
    exported = run_driver_settings(
        tmp_path,
        {
            "MAIN": str(main),
            "MICROCOSM_MEMORY_BUDGET": "24GiB",
            "MICROCOSM_MAX_CORES": "6",
        },
        "\nprintenv MICROCOSM_MEMORY_BUDGET\nprintenv MICROCOSM_MAX_CORES\n",
    )
    assert exported.stdout.decode().splitlines() == ["24GiB", "6"]
    unset = run_driver_settings(
        tmp_path,
        {"MAIN": str(main)},
        "\nprintenv MICROCOSM_MEMORY_BUDGET || echo unset\n",
    )
    assert unset.stdout.decode().splitlines() == ["unset"]
    example = (ROUTE_A_TOOLS / "route_a.env.example").read_text(encoding="utf-8")
    assert "MICROCOSM_MEMORY_BUDGET" in example
    assert "MICROCOSM_MAX_CORES" in example


def test_the_driver_waits_on_the_builds_one_reading_of_free_memory(
    tmp_path: Path,
) -> None:
    """``avail_ram_bytes`` prints ``host_resources.available_memory_bytes``
    (through ``tools/load_host_resources.py``), which a container's limits
    also bound, not psutil's machine-wide figure alone. Inside a Modal
    container that requested 1 MiB, with psutil reporting 1 KiB free of the
    machine's memory, the room left in the request is none."""

    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "psutil.py").write_text(
        "from types import SimpleNamespace\n"
        "def virtual_memory():\n    return SimpleNamespace(available=1024)\n",
        encoding="utf-8",
    )
    script = (
        f"PY={shlex.quote(sys.executable)}\n"
        f"SCRIPT_DIR={shlex.quote(str(ROUTE_A_TOOLS))}\n"
        f"{_function('avail_ram_bytes')}\n"
        "avail_ram_bytes\n"
    )

    def available(modal_request: dict | None) -> int:
        environment = {
            name: value
            for name, value in os.environ.items()
            if name != "MICROCOSM_MODAL_RESOURCES"
        }
        environment["PYTHONPATH"] = str(fake)
        if modal_request is not None:
            environment["MICROCOSM_MODAL_RESOURCES"] = json.dumps(modal_request)
        completed = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            env=environment,
            check=False,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr.decode()
        return int(completed.stdout)

    assert 0 <= available(None) <= 1024
    request = {"class": "check", "cpu": 2.0, "cpu_limit": None, "memory_mib": 1}
    assert available(request) == 0


def test_the_emitter_floor_is_read_at_the_requested_commit(tmp_path: Path) -> None:
    """``--resolve`` reads the floor of the commit it checks, not of the
    checkout: an older commit with a lower floor accepts an older emitter."""

    main, older = _tiny_main(
        tmp_path, {_EMITTER_FLOOR_REL: '{"minimum_emitter_version": "0.13.0"}\n'}
    )
    (main / _EMITTER_FLOOR_REL).write_text(_FLOOR, encoding="utf-8")
    git = ["git", "-C", str(main), "-c", "user.name=fixture"]
    git += ["-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false"]
    git += ["-c", "core.hooksPath=/dev/null"]
    subprocess.run([*git, "commit", "-qam", "raise"], check=True, timeout=20)
    old = str(
        _emitter_stub(
            tmp_path, '{"emitter_version": "0.13.0", "protocol_versions": [1]}'
        )
    )
    settings = {
        "MAIN": str(main),
        "MICROCOSM_TELEMETRY_REQUIRED": "1",
        "MICROCOSM_EMITTER_COMMAND": old,
    }
    assert _driver_emitter(tmp_path, settings, older) == [
        f"NOTE microcosm-emitter 0.13.0 at {old} meets the commit's floor 0.13.0"
    ]
    line = _driver_emitter(tmp_path, settings, "HEAD")
    assert len(line) == 1 and "older than the commit's floor 0.16.0" in line[0]


def test_emitter_check_skips_a_commit_without_a_floor(tmp_path: Path) -> None:
    main, sha = _tiny_main(tmp_path, {"README.md": "fixture\n"})
    assert _driver_emitter(
        tmp_path,
        {"MAIN": str(main), "MICROCOSM_EMITTER_COMMAND": str(tmp_path / "never-run")},
        sha,
    ) == [f"NOTE no {_EMITTER_FLOOR_REL} at {sha}; emitter not checked"]


_SYNC_SHA = "d" * 40


def _ensure_worktree(
    tmp_path: Path,
    overrides: dict[str, str],
    marker: str | None = None,
    environment: str = "",
) -> tuple[subprocess.CompletedProcess[bytes], Path]:
    """Run ``ensure_worktree`` with stub ``git`` and ``uv``; ``marker`` is an
    earlier sync's ``.route_a_synced`` in a worktree that already exists, and
    ``environment`` is shell run first (exports a caller's shell would hand
    down). The stub refuses ``--locked`` whenever ``UV_FROZEN`` is set; uv
    0.11 refuses it beside a true value and fails to parse an empty one."""

    recorded = tmp_path / "uv-args"
    uv = write_executable(
        tmp_path / "uv-stub",
        "#!/bin/bash\n"
        'if [ -n "${UV_FROZEN+set}" ]; then\n'
        '  for a in "$@"; do\n'
        '    [ "$a" != --locked ] || {\n'
        "      echo 'error: the argument `--locked` cannot be used with `UV_FROZEN`' >&2\n"
        "      exit 2\n"
        "    }\n"
        "  done\n"
        "fi\n"
        f'printf "%s\\n" "$@" > {shlex.quote(str(recorded))}\n'
        "mkdir -p .venv/bin\n"
        "printf '#!/bin/bash\\nexit 0\\n' > .venv/bin/python\n"
        "chmod +x .venv/bin/python\n",
    )
    if marker is not None:
        venv = tmp_path / "wt_root" / f"microcosm-route-a-{_SYNC_SHA[:12]}" / ".venv"
        venv.mkdir(parents=True)
        (venv / ".route_a_synced").write_text(marker, encoding="utf-8")
    commands = (
        "\ngit() {\n"
        '  case "$3" in\n'
        '    worktree) mkdir -p "$6" ;;\n'
        "    status) : ;;\n"
        '    rev-parse) printf "%s\\n" "$FIXTURE_SHA" ;;\n'
        "  esac\n"
        "}\n"
        f"FIXTURE_SHA={_SYNC_SHA}\n"
        + environment
        + "\n"
        + _function("ensure_worktree")
        + '\nensure_worktree "$FIXTURE_SHA"\n'
    )
    run_root = tmp_path / "run-root"
    run_root.mkdir()
    result = run_driver_settings(
        tmp_path, {"UV": str(uv), "RUN_ROOT": str(run_root), **overrides}, commands
    )
    return result, recorded


@pytest.mark.parametrize("setting", [None, "3.13"])
def test_worktree_sync_names_its_interpreter(
    tmp_path: Path, setting: str | None
) -> None:
    """A fresh worktree's uv sync names an interpreter the lock has wheels
    for; without one uv takes the newest installed CPython."""

    overrides = {} if setting is None else {"UV_SYNC_PYTHON": setting}
    result, recorded = _ensure_worktree(tmp_path, overrides)
    assert result.returncode == 0, result.stderr.decode()
    assert recorded.read_text(encoding="utf-8").splitlines() == [
        "sync",
        "--python",
        setting or "3.14",
        "--all-packages",
        "--locked",
        "--extra",
        "us",
    ]
    marker = tmp_path / "wt_root" / f"microcosm-route-a-{_SYNC_SHA[:12]}"
    synced = (marker / ".venv" / ".route_a_synced").read_text(encoding="utf-8")
    assert synced.splitlines()[1] == f"python={setting or '3.14'}"


@pytest.mark.parametrize("frozen", ["1", ""])
def test_worktree_sync_drops_an_inherited_uv_frozen(
    tmp_path: Path, frozen: str
) -> None:
    """A driver started from a shell that exports UV_FROZEN=1 (as a profile
    may) still syncs: uv refuses --locked beside a true UV_FROZEN and fails on
    an empty one, so the sync drops it."""

    result, recorded = _ensure_worktree(
        tmp_path, {}, environment=f"export UV_FROZEN={shlex.quote(frozen)}"
    )
    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()
    assert "--locked" in recorded.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize(
    ("marker", "setting", "outcome"),
    [
        ("2026-11-16 10:00:00\npython=3.14\n", None, "kept"),
        ("2026-11-16 10:00:00\npython=3.13\n", "3.13", "kept"),
        ("2026-11-16 10:00:00\n", None, "unrecorded"),
        ("2026-11-16 10:00:00\npython=3.13\n", None, "refused"),
    ],
)
def test_a_resumed_worktree_keeps_its_venv_only_for_the_same_interpreter(
    tmp_path: Path, marker: str, setting: str | None, outcome: str
) -> None:
    overrides = {} if setting is None else {"UV_SYNC_PYTHON": setting}
    result, recorded = _ensure_worktree(tmp_path, overrides, marker)
    out = result.stdout.decode()
    assert not recorded.exists(), "a synced worktree is not synced again"
    if outcome == "refused":
        assert result.returncode == 1
        assert "was synced with --python 3.13, not UV_SYNC_PYTHON=3.14" in out
        assert (tmp_path / "run-root" / "ROUTE_A_FAILED").exists()
        return
    assert result.returncode == 0, result.stderr.decode()
    assert ("before its interpreter was recorded" in out) == (outcome == "unrecorded")


def test_shell_scripts_are_valid_bash() -> None:
    scripts = _shell_sources()
    assert scripts
    for script in scripts:
        result = subprocess.run(
            ["bash", "-n", str(script)], capture_output=True, check=False, timeout=20
        )
        assert result.returncode == 0, result.stderr.decode()


def test_shell_scripts_pass_shellcheck() -> None:
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        pytest.skip("shellcheck is not installed")
    scripts = _shell_sources()
    assert scripts
    result = subprocess.run(
        [shellcheck, *map(str, scripts)], capture_output=True, check=False, timeout=120
    )
    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()


@pytest.mark.parametrize("checks", [None, "report", "skip"])
@pytest.mark.parametrize("staging", [None, "1", "0"])
def test_every_release_flag_is_declared(
    staging: str | None, checks: str | None
) -> None:
    checker = _flag_checker()
    source = (
        _TEST_PATHS.repository / "tools" / "build_us_fiscal_refresh_release.py"
    ).read_text(encoding="utf-8")
    argv = _release_argv(
        staging,
        checks=checks,
        extras=_example_extra_args() + " --epochs 6000",
    )
    flags = [item.partition("=")[0] for item in argv if item.startswith("--")]
    assert flags
    assert not checker.missing_flags(source, flags)
    assert checker.missing_flags(source, ["--route-a-undeclared-flag"])


@pytest.mark.parametrize("staging", [None, "1", "0"])
def test_staging_controls_only_release_wrapper_and_no_staging_flag(
    staging: str | None,
) -> None:
    argv = _release_argv(staging)
    enabled = staging != "0"
    assert ("--no-staging" in argv) is not enabled
    assert argv.count("--no-staging") == (0 if enabled else 1)
    if enabled:
        assert argv[:2] == [
            str(ROUTE_A_TOOLS / "with_hf_token.sh"),
            "/fixture/agent-secret",
        ]
    else:
        assert argv[:9] == [
            "/usr/bin/env",
            "-u",
            "HF_TOKEN",
            "-u",
            "HUGGING_FACE_HUB_TOKEN",
            "-u",
            "HUGGINGFACE_HUB_TOKEN",
            "-u",
            "HUGGING_FACE_TOKEN_MAX",
        ]
        assert argv[9] == sys.executable
        assert str(ROUTE_A_TOOLS / "with_hf_token.sh") not in argv
    assert argv[argv.index("--base-h5") + 1] == "/fixture/base with spaces.h5"


@pytest.mark.parametrize("staging", ["", "2", "false", "yes"])
def test_release_rejects_invalid_staging_setting(tmp_path: Path, staging: str) -> None:
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    prefix, delimiter, _ = source.partition('mkdir -p "$RUN_ROOT"')
    assert delimiter
    # Execute only settings validation. The remainder can fetch refs and run
    # stages, so it must never be executed by an engine-free test.
    script = tmp_path / "settings-check.sh"
    script.write_text(prefix, encoding="utf-8")
    required = (
        "PE MAIN WT_ROOT RUN_ROOT CHAIN_ROOT CHAIN_LOG DISK_PATH UV PYTHON "
        "STORAGE EDU FEED LADDER SSI SCF AGENT_SECRET"
    ).split()
    settings = tmp_path / "route_a.env"
    settings.write_text(
        "\n".join(f"{key}=/fixture/{key.lower()}" for key in required)
        + f"\nROUTE_A_STAGING={shlex.quote(staging)}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "ROUTE_A_ENV": str(settings)},
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert result.returncode != 0
    assert "ROUTE_A_STAGING" in result.stderr.decode()


@pytest.mark.parametrize("rule", ["block_v2", "Block_v1", "block-v1", "legacy "])
def test_an_unknown_location_rule_is_refused(tmp_path: Path, rule: str) -> None:
    result = run_driver_settings(tmp_path, {"LOCATION_RULE": rule}, "\n")
    assert result.returncode == 64
    assert "LOCATION_RULE must be legacy or block_v1" in result.stderr.decode()


@pytest.mark.parametrize("rule", [None, "legacy", "block_v1"])
def test_check_commit_checks_the_location_flags_only_under_block_v1(
    tmp_path: Path, rule: str | None
) -> None:
    overrides = {} if rule is None else {"LOCATION_RULE": rule}
    result = run_driver_settings(tmp_path, overrides, '\nprintf "%s" "$BASE_FLAGS"\n')
    assert result.returncode == 0, result.stderr.decode()
    flags = result.stdout.decode().split()
    # The legacy list is the published run's, so an older commit stays clear.
    for flag in ("--ledger-facts", "--assign-congressional-districts"):
        assert flag in flags
    location = {"--location-rule", "--location-seed"}
    if rule == "block_v1":
        assert location <= set(flags)
    else:
        assert not location & set(flags)


@pytest.mark.parametrize(
    "extra",
    [
        "--no-staging",
        "--no-staging=0",
        "--out=/fixture",
        "--base-h5=/fixture",
        "--allow-unpinned-feed",
        "--skip-reform-validation",
        "--dense-default-dataset",
    ],
)
def test_release_extra_arguments_preserve_refusals(extra: str) -> None:
    script = "set -eu\nfail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
    script += f"RELEASE_EXTRA_ARGS={shlex.quote(extra)}\nDENSE_RELEASE_D122=0\n"
    script += _function("refuse_bad_release_args") + "\nrefuse_bad_release_args\n"
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, check=False, timeout=20
    )
    assert result.returncode != 0
    assert extra in result.stderr.decode()


def test_flag_checker_reads_argument_declarations() -> None:
    checker = _flag_checker()
    source = """
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--real", "-r")
group = parser.add_mutually_exclusive_group()
group.add_argument("--other")
unrelated = "--not-declared"
# parser.add_argument("--comment")
"""
    assert checker.declared_flags(source) == {"--real", "-r", "--other"}
    assert not checker.missing_flags(source, ["--real", "--other"])
    assert set(checker.missing_flags(source, ["--comment", "--not-declared"])) == {
        "--comment",
        "--not-declared",
    }


def test_wrapper_secret_reaches_only_child_environment(tmp_path: Path) -> None:
    """The wrapper hands the credential to the exec'd child's environment only.

    Engine-free and psutil-free: it runs the wrapper directly under ``bash -x``.
    The same check through the real supervisor, which needs psutil, lives in
    ``engine_workflow/us/test_route_a_driver.py``.
    """

    wrapper_source = (ROUTE_A_TOOLS / "with_hf_token.sh").read_text(encoding="utf-8")
    assert re.search(r"(?m)^export HF_TOKEN\s*$", wrapper_source)
    assert re.search(r'(?m)^exec "\$@"\s*$', wrapper_source)
    # An intermediate `env HF_TOKEN=...` launcher would expose the credential
    # briefly even when the final child's argv is clean.
    assert not re.search(r"\b(?:exec|env)\b[^\n]*\bHF_TOKEN\b", wrapper_source)
    # This deliberately does not resemble a Hub credential and never invokes
    # the actual agent-secret executable.
    marker = "route-a-dummy-environment-value"
    secret = write_executable(
        tmp_path / "secret-stub",
        """#!/bin/bash
set -eu
[ "$#" = 2 ] && [ "$1" = get ] && [ "$2" = HUGGING_FACE_TOKEN_MAX ]
printf '%s\\n' "$ROUTE_A_TEST_SECRET"
printf '%s\\n' "$ROUTE_A_TEST_SECRET" >&2
""",
    )
    report = tmp_path / "child-report.json"
    child = tmp_path / "child.py"
    child.write_text(
        """import json, os, subprocess, sys
marker = os.environ["ROUTE_A_TEST_SECRET"]
argv = subprocess.run(
    ["ps", "-ww", "-o", "args=", "-p", str(os.getpid())],
    capture_output=True, text=True, check=True,
).stdout
payload = {
    "token_present": os.environ.get("HF_TOKEN") == marker,
    "argv_read": bool(argv.strip()),
    "argv_contains_token": marker in argv,
    "aliases_present": [key for key in (
        "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_TOKEN_MAX"
    ) if key in os.environ],
    "pid": os.getpid(),
}
with open(sys.argv[1], "w") as stream:
    json.dump(payload, stream)
print("dummy release child finished")
""",
        encoding="utf-8",
    )
    env = {**os.environ, "ROUTE_A_TEST_SECRET": marker, "HF_TOKEN": "stale-value"}
    env.update(dict.fromkeys(SECRET_ALIASES, "stale-value"))
    process = subprocess.Popen(
        [
            "bash",
            "-x",
            str(ROUTE_A_TOOLS / "with_hf_token.sh"),
            str(secret),
            sys.executable,
            str(child),
            str(report),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = process.communicate(timeout=60)
    assert process.returncode == 0, stderr.decode()
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["token_present"] is True
    assert payload["argv_read"] is True
    assert payload["argv_contains_token"] is False
    assert payload["aliases_present"] == []
    # exec, not a fork: the release runs as the wrapper's own process.
    assert payload["pid"] == process.pid
    assert marker.encode() not in stdout + stderr
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert marker.encode() not in path.read_bytes(), path.name


@pytest.mark.parametrize("secret_result", ["empty", "failed"])
def test_wrapper_refuses_missing_secret(tmp_path: Path, secret_result: str) -> None:
    secret = write_executable(
        tmp_path / "secret-stub",
        "#!/bin/bash\n"
        + (
            "exit 0\n"
            if secret_result == "empty"
            else "printf 'dummy-lookup-output\\n'\nexit 9\n"
        ),
    )
    sentinel = tmp_path / "child-started"
    child = write_executable(tmp_path / "child-stub", '#!/bin/bash\ntouch "$1"\n')
    result = subprocess.run(
        [
            "bash",
            str(ROUTE_A_TOOLS / "with_hf_token.sh"),
            str(secret),
            str(child),
            str(sentinel),
        ],
        env={**os.environ, "HF_TOKEN": "inherited-value-must-not-be-used"},
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert result.returncode != 0
    assert not sentinel.exists()


def test_route_a_sources_contain_no_machine_paths_or_credentials() -> None:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(_TEST_PATHS.repository),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            "tools/route_a/",
        ],
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr.decode()
    source_paths = sorted(
        ROUTE_A_TOOLS / Path(path).relative_to("tools/route_a")
        for path in result.stdout.decode().rstrip("\0").split("\0")
        if path
    )
    assert source_paths
    credential = re.compile(
        r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|"
        r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    )
    for path in source_paths:
        source = path.read_text(encoding="utf-8")
        assert "/Users/" not in source, path.name
        assert not credential.search(source), path.name


def test_route_a_preflights_the_build_in_its_release_directory() -> None:
    """Certification places every build in the national release's directory,
    a failed one in report mode (tracker task 3.1 · 6), and the publication
    command that publishes into build folders uploads it from there
    (microcosm#1570)."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")

    assert (
        "REL_RELEASE=microcosm-us-2024-national\n"
        "REL_DIR=$REL_OUT/releases/$REL_RELEASE\n"
    ) in source
    assert "microcosm-us-2024-evidence" not in source
    assert '"$W/.venv/bin/microcosm-publish-release-build"' in source
    assert '"$W/.venv/bin/microcosm-publish-release" ' not in source


def test_size_and_free_disk_helpers_run_on_this_host_s_stat_and_df(
    tmp_path: Path,
) -> None:
    # GNU stat (Linux) takes -c %s and BSD stat (macOS) -f %z; df -P keeps one
    # line per filesystem. Both helpers must work on whichever host runs them.
    sized = tmp_path / "sized.bin"
    sized.write_bytes(b"x" * 1234)
    disk = tmp_path / "disk"
    disk.mkdir()
    result = run_driver_settings(
        tmp_path,
        {"DISK_PATH": str(disk)},
        f"""
file_bytes "{sized}"
free_bytes
""",
    )
    assert result.returncode == 0, result.stderr.decode()
    size, free = result.stdout.decode().split()
    assert size == "1234"
    assert int(free) > 0


@pytest.mark.parametrize(("value", "status"), [("0", 0), ("1", 0), ("yes", 64)])
def test_stop_before_release_accepts_only_zero_or_one(
    tmp_path: Path, value: str, status: int
) -> None:
    result = run_driver_settings(
        tmp_path, {"STOP_BEFORE_RELEASE": value}, '\necho "$STOP_BEFORE_RELEASE"\n'
    )
    assert result.returncode == status, result.stderr.decode()
    if status == 0:
        assert result.stdout.decode().strip() == value
    else:
        assert "STOP_BEFORE_RELEASE must be 0 or 1" in result.stderr.decode()


def test_the_stop_before_release_sits_after_the_release_config_and_before_its_run() -> (
    None
):
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    assert _RELEASE_CONFIG in source
    config = source.index(_RELEASE_CONFIG)
    stop = source.index(
        'if [ "$STOP_BEFORE_RELEASE" = 1 ] && ! stage_done release; then'
    )
    # The release stage also accepts a build that failed its release gates
    # (exit 3, microcosm#1585 item 11), which certification can only ship as
    # evidence.
    run = source.index(
        'run_stage release "0 $BUILT_FAILED_GATES_RC" "Set PRUNE_BASE_CHECKPOINTS=1'
    )
    assert config < stop < run


def test_route_a_certifies_every_build_it_does_not_skip() -> None:
    """The release tool builds and stops; the driver certifies every build
    whose build mode is not skip, runs the release-gate preflight on it, then
    verifies, stages and uploads it (tracker task 3.1 · 6). A skip run ends
    after its build record."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")

    assert "ROUTE_A_CERTIFY=0" not in source
    built = source.index('[ -f "$REL_OUT/build_record.json" ]')
    skipped = source.index('if [ "$ROUTE_A_BUILD_CHECKS" = skip ]; then\n  "$PY" -')
    certify = source.index("run_stage certify 0")
    certified = source.index('[ -f "$REL_DIR/release_manifest.json" ]')
    preflight = source.index("run_stage preflight-release")
    verify = source.index('run_stage verify "0 1"')
    stage = source.index("run_stage stage-bundle 0")
    upload = source.index("run_stage upload 0")
    assert built < skipped < certify < certified < preflight < verify < stage < upload
    assert '"$RUN_ROOT/ROUTE_A_BUILT.json"' in source
    assert "publisher-preflight" not in source
    # The certify stage runs the command certify_command builds, in the
    # release stage's environment.
    section = source[source.index("if ! stage_done certify; then\n") : certify]
    assert section.index("  certify_command\n") < section.index(
        "    write_config certify 45 "
        '"${CERTIFY_WALL_SECONDS:-345600}" 2000000 "$W" "$BUILD_ENV" -- \\\n'
        '      "${CERTIFY_ARGV[@]}"\n'
    )


def _certify_argv(
    staging: str | None,
    *,
    failed: str = "0",
    build_mode: str = "enforce",
    reference_build: str = "",
) -> list[str]:
    """certify_command on fixture settings: ``failed`` is BUILD_FAILED_GATES,
    ``build_mode`` ROUTE_A_BUILD_CHECKS and ``reference_build``
    REFERENCE_BUILD."""
    settings = {
        "W": "/fixture/worktree",
        "REL_OUT": "/fixture/release-out",
        "TOKEN_WRAPPER": str(ROUTE_A_TOOLS / "with_hf_token.sh"),
        "AGENT_SECRET": "/fixture/agent-secret",
        "BUILD_FAILED_GATES": failed,
        "ROUTE_A_BUILD_CHECKS": build_mode,
        "REFERENCE_BUILD": reference_build,
    }
    script = "set -eu\nfail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
    script += "\n".join(
        f"{key}={shlex.quote(value)}" for key, value in settings.items()
    )
    script += "\nunset ROUTE_A_STAGING\n"
    if staging is not None:
        script += f"ROUTE_A_STAGING={shlex.quote(staging)}\n"
    script += _function("certify_command")
    script += '\ncertify_command\nprintf "%s\\0" "${CERTIFY_ARGV[@]}"\n'
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, check=False, timeout=20
    )
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode().rstrip("\0").split("\0")


@pytest.mark.parametrize("staging", [None, "1", "0"])
def test_certification_stages_like_the_release(staging: str | None) -> None:
    """Certification opens a staging run where its build staged, so it gets
    the release stage's staging credential; without staging it runs as the
    release stage does, online and without the HF tokens (microcosm#1585
    item 11, PR 4a)."""
    argv = _certify_argv(staging)
    command = [
        "/fixture/worktree/.venv/bin/python",
        "-B",
        "tools/certify_build.py",
        "/fixture/release-out",
    ]
    if staging == "0":
        release = _release_argv("0")
        launcher = release[: release.index(sys.executable)]
        assert launcher == [
            "/usr/bin/env",
            "-u",
            "HF_TOKEN",
            "-u",
            "HUGGING_FACE_HUB_TOKEN",
            "-u",
            "HUGGINGFACE_HUB_TOKEN",
            "-u",
            "HUGGING_FACE_TOKEN_MAX",
        ]
        assert argv == [*launcher, *command, "--no-staging"]
    else:
        assert argv == [
            str(ROUTE_A_TOOLS / "with_hf_token.sh"),
            "/fixture/agent-secret",
            *command,
        ]


@pytest.mark.parametrize(
    ("failed", "build_mode", "reference", "expected"),
    [
        ("0", "enforce", "", []),
        ("1", "enforce", "", ["--checks", "report"]),
        ("0", "report", "", ["--checks", "report"]),
        ("1", "report", "", ["--checks", "report"]),
        (
            "0",
            "enforce",
            "populace-us-2024-pinned",
            ["--reference-build", "populace-us-2024-pinned"],
        ),
    ],
)
def test_the_certify_stage_passes_report_mode_and_the_pinned_reference(
    failed: str, build_mode: str, reference: str, expected: list[str]
) -> None:
    """Certification runs in report mode when the release stage failed its
    checks or the build mode is report, so the build reaches verification
    with its failures recorded, and names a pinned REFERENCE_BUILD, so its
    record says the comparison was pinned (tracker task 3.1 · 6)."""
    command = [
        "/fixture/worktree/.venv/bin/python",
        "-B",
        "tools/certify_build.py",
        "/fixture/release-out",
    ]
    launcher = [str(ROUTE_A_TOOLS / "with_hf_token.sh"), "/fixture/agent-secret"]
    assert _certify_argv(
        "1", failed=failed, build_mode=build_mode, reference_build=reference
    ) == [*launcher, *command, *expected]


def test_route_a_keeps_a_build_that_failed_its_release_gates() -> None:
    """A build that failed its release gates writes its H5 and record and
    exits 3 (the release tool's US_BUILD_FAILED_RELEASE_GATES_EXIT). The
    release stage accepts that, so the build is kept and certified in report
    mode rather than moved aside and built again (tracker task 3.1 · 6)."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    tool = (ROUTE_A_TOOLS.parent / "build_us_fiscal_refresh_release.py").read_text(
        encoding="utf-8"
    )

    assert "US_BUILD_FAILED_RELEASE_GATES_EXIT = 3\n" in tool
    assert "BUILT_FAILED_GATES_RC=3\n" in source
    assert 'stage_kept release "0 $BUILT_FAILED_GATES_RC"' in source
    assert 'run_stage release "0 $BUILT_FAILED_GATES_RC"' in source
    assert "run_stage release 0 " not in source
    assert "refuses it at the certified tier" not in source
    skipped = source.index('if [ "$ROUTE_A_BUILD_CHECKS" = skip ]; then\n  "$PY" -')
    certify = source.index("run_stage certify 0")
    built_only = source[skipped:certify]
    assert '"release_gates_failed": failed,' in built_only
    assert built_only.index("exit 3") < built_only.index(
        "wait_prior_supervisor certify"
    )


def test_route_a_removes_the_build_only_hand_off_once_certified() -> None:
    """Once certification is accepted, the build-only ROUTE_A_BUILT.json an
    earlier run left no longer holds, whatever the preflights after it find,
    so it goes then, not only with a run that succeeds (review of #1681)."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    certified = source.index('[ -f "$REL_DIR/release_manifest.json" ] || fail')
    removed = source.index('rm -f "$RUN_ROOT/ROUTE_A_BUILT.json"')
    preflight = source.index("run_stage preflight-release")
    assert certified < removed < preflight
    assert source.count('rm -f "$RUN_ROOT/ROUTE_A_BUILT.json"') == 1
    readme = " ".join((ROUTE_A_TOOLS / "README.md").read_text(encoding="utf-8").split())
    assert (
        "Once certification is accepted the driver removes `ROUTE_A_BUILT.json`"
        in readme
    )


#: The dense release's extra arguments in the section runner below:
#: ``route_a.env.example``'s, and a weight cap of its own.
_DENSE_EXTRA_ARGS = (
    "--maximum-microsim-batch-size 2000 --target-surface national_state "
    "--dense-default-dataset --max-weight-ratio 7"
)
#: The dense build's ID in the section runner below.
_DENSE_RID = "populace-us-2024-x"

#: Stand-ins for the driver's stage functions in the section runner below.
#: write_config records the stage's command in its config, as the driver's
#: does; run_stage records that the stage ran, writes the command its
#: supervisor would record, accepts the stage with the exit code
#: ``STAGE_RC_<stage>`` gives (0 by default), and writes a build record into
#: a release's --out.
_STAGE_STUBS = r"""
wait_prior_supervisor() { :; }
supervisor_running() { return 1; }
release_inputs_key() { echo inputs-1; }
verify_inputs() { echo VERIFIED_INPUTS; INPUT_PROBLEMS=(); }
report_resolution() { :; }
write_config() {
  local name=$1
  shift 7
  "$PY" -c 'import json, sys; json.dump({"argv": sys.argv[2:]}, open(sys.argv[1], "w"))' \
    "$RUN/$name-config.json" "$@"
  echo "configured $name" >> "$STAGES"
}
run_stage() {
  local dir=$RUN/$1-sup variable rc out
  echo "ran $1" >> "$STAGES"
  mkdir -p "$dir"
  cp "$RUN/$1-config.json" "$dir/COMMAND.json"
  variable=STAGE_RC_${1//-/_}
  rc=${!variable:-0}
  echo "returncode=$rc 2026-12-27 12:00:00" > "$dir/ACCEPTED"
  case $1 in
    release|sparse-release)
      out=$("$PY" -c 'import json, sys; a = json.load(open(sys.argv[1]))["argv"]; print(a[a.index("--out") + 1])' "$dir/COMMAND.json")
      mkdir -p "$out"
      if [ "$1" = sparse-release ] && [ -n "${SPARSE_BUILD_RECORD-}" ]; then
        printf '%s\n' "$SPARSE_BUILD_RECORD" > "$out/build_record.json"
      else
        echo '{}' > "$out/build_record.json"
      fi
      ;;
  esac
}
"""


def _driver_functions(source: str, names: list[str]) -> str:
    """The driver's functions of these names, each that it defines."""
    found = []
    for name in names:
        match = re.search(rf"(?ms)^{name}\(\)\s*\{{.*?^\}}", source)
        if match is not None:
            found.append(match.group(0) + "\n")
    return "".join(found)


def _after_the_dense_release(
    tmp_path: Path,
    *,
    sparse_returncode: int = 0,
    dense_returncode: int = 0,
    blocked: str = "0",
    base_from_run: str | None = None,
    checks: str = "enforce",
    dry_run: str = "0",
    households: str = "57240",
    ratio: str = "",
    multipliers: str = "",
    release_pending: str = "1",
    certify_only: str = "0",
    stop_before_release: str = "0",
    recorded_dense_extra_args: str | None = None,
    dense_files: dict[str, str] | None = None,
    sparse_build_record: str = "",
    before: str = "",
    after: str = "",
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the driver from the dense release stage's acceptance to the certify
    stage, with the stage functions in :data:`_STAGE_STUBS`, on a dense
    release that exited ``dense_returncode``; the sparse release stage, when
    it runs, exits ``sparse_returncode``. The run directory is
    ``tmp_path / "run-root" / "run-abc"``, and a second call with the same
    ``tmp_path`` reruns the driver on it. The dense release's recorded command
    is the one the driver makes, with ``recorded_dense_extra_args`` as
    RELEASE_EXTRA_ARGS when given; ``dense_files`` (relative path: text) go
    into the dense build's folder. ``base_from_run``, when given, is the run
    whose accepted base the build used; otherwise the setting is left unset,
    as in a driver from before it existed. ``checks`` is ROUTE_A_CHECKS, one
    mode for the build and the promotion, ``dry_run`` ROUTE_A_DRY_RUN, ``households``, ``ratio`` and
    ``multipliers`` the three sparse settings, ``certify_only`` CERTIFY_ONLY
    (a run that hashed no input at its start; checking them prints
    VERIFIED_INPUTS), ``stop_before_release`` STOP_BEFORE_RELEASE,
    ``sparse_build_record`` the text of the build record the sparse release
    stage writes (``{}`` when empty), ``before`` shell run before the
    section, and ``after`` shell run once it has. The stages that were
    configured and ran are listed in ``<run>/stages.txt``."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    start = source.index('[ -f "$REL_OUT/build_record.json" ] || fail')
    end = source.index("wait_prior_supervisor certify\n")
    run_root = tmp_path / "run-root"
    run = run_root / "run-abc"
    (run / "release-sup").mkdir(parents=True, exist_ok=True)
    (run / "release-sup" / "ACCEPTED").write_text(
        f"returncode={dense_returncode} 2026-11-18 20:00:00\n"
    )
    rel_out = run / "release-out" / _DENSE_RID
    rel_out.mkdir(parents=True, exist_ok=True)
    (rel_out / "build_record.json").write_text("{}")
    for relative, text in (dense_files or {}).items():
        (rel_out / relative).parent.mkdir(parents=True, exist_ok=True)
        (rel_out / relative).write_text(text)
    settings = {
        "RUN_ROOT": str(run_root),
        "RUN": str(run),
        "REL_OUT": str(rel_out),
        "RID": _DENSE_RID,
        "REL_CKPT": str(run / "release-checkpoints"),
        "PY": sys.executable,
        "PYTHON": sys.executable,
        "W": "/fixture/worktree",
        "C": "c" * 40,
        "PEUS": "2.145.3",
        "BASE_H5": "/fixture/base.h5",
        "BASE_SHA": "b" * 64,
        "FEED": "/fixture/feed.jsonl",
        "FEED_SHA": "f" * 64,
        "SSI": "/fixture/ssi.json",
        "SSI_SHA": "5" * 64,
        "SCF": "/fixture/scf.dta",
        "EXPORT_MASS_REF_RECORD": "/fixture/reference/input_mass_reference.json",
        "RELEASE_EXTRA_ARGS": _DENSE_EXTRA_ARGS,
        "TOKEN_WRAPPER": "/fixture/with_hf_token.sh",
        "AGENT_SECRET": "/fixture/agent-secret",
        "BUILD_ENV": "{}",
        "PF_BLOCKED": blocked,
        "BUILT_FAILED_GATES_RC": "3",
        "RELEASE_PENDING": release_pending,
        "CERTIFY_ONLY": certify_only,
        "STOP_BEFORE_RELEASE": stop_before_release,
        "ROUTE_A_STAGING": "1",
        "ROUTE_A_CHECKS": checks,
        "ROUTE_A_BUILD_CHECKS": checks,
        "ROUTE_A_PROMOTION_CHECKS": checks,
        "ROUTE_A_DRY_RUN": dry_run,
        "SPARSE_HOUSEHOLDS": households,
        "SPARSE_MAX_WEIGHT_RATIO": ratio,
        "SPARSE_TARGET_LOSS_MULTIPLIERS": multipliers,
        "STAGE_RC_sparse_release": str(sparse_returncode),
        "SPARSE_BUILD_RECORD": sparse_build_record,
        "STAGES": str(run / "stages.txt"),
        "LOG": str(run_root / "route_a.log"),
        "MODE": "run",
    }
    if base_from_run is not None:
        settings["BASE_FROM_RUN"] = base_from_run
    # The driver's own log, fail and sha_of, so the run is the driver's.
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    script = "set -u\n"
    script += "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += helpers
    script += _driver_functions(
        source,
        [
            "release_command",
            "release_settings_key",
            "stage_ran",
            "release_ran",
            "dry_run_command",
            "new_release_id",
            "accepted_release_id",
            "certify_command",
            "check_sparse_target_loss_multipliers",
            "link_target_frame",
            "dry_run_outcome",
            "sparse_settings",
        ],
    )
    script += (
        'stage_done() { [ -f "$RUN/$1-sup/ACCEPTED" ]; }\n'
        + _driver_functions(source, ["result_accepted"])
        + 'stage_kept() { stage_done "$1" || result_accepted "$RUN/$1-sup" "$2" >/dev/null; }\n'
    )
    script += _STAGE_STUBS
    # The dense release's command, as its supervisor recorded it.
    recorded = (
        _DENSE_EXTRA_ARGS
        if recorded_dense_extra_args is None
        else recorded_dense_extra_args
    )
    script += (
        f"RELEASE_EXTRA_ARGS={shlex.quote(recorded)} release_command\n"
        '"$PY" -c \'import json, sys; json.dump({"argv": sys.argv[2:]}, '
        'open(sys.argv[1], "w"))\' "$RUN/release-sup/COMMAND.json" '
        '"${RELEASE_ARGV[@]}"\n'
    )
    script += before + source[start:end]
    script += "echo REACHED_THE_CERTIFY_STAGE\n" + after
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=60
    )
    return result, run_root


def _after_the_release_stage(
    tmp_path: Path, *, returncode: int, **options
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the driver from the release stages' acceptance to the certify
    stage, on a sparse release stage, the build certification reads, that
    exited ``returncode`` after a dense one that exited 0
    (:func:`_after_the_dense_release`)."""
    return _after_the_dense_release(tmp_path, sparse_returncode=returncode, **options)


def _stages(run_root: Path) -> list[str]:
    path = run_root / "run-abc" / "stages.txt"
    return path.read_text().splitlines() if path.exists() else []


def _recorded_argv(run_root: Path, stage: str) -> list[str]:
    command = run_root / "run-abc" / f"{stage}-sup" / "COMMAND.json"
    return json.loads(command.read_text())["argv"]


#: The values the stages after the section and the hand-offs read, which
#: an ``after`` of :func:`_after_the_dense_release` prints, one
#: ``NAME=value`` line each; SPARSE_DRY_RUN is what the build-only hand-off
#: reports of the sparse build's dry run.
_BUILD_VALUES = (
    "".join(
        f'echo "{name}=${name}"\n'
        for name in (
            "RID",
            "REL_OUT",
            "REL_DIR",
            "BUILD_FAILED_GATES",
            "SPARSE_BUILT_HOUSEHOLDS",
            "SPARSE_KEPT_HOUSEHOLDS",
            "SPARSE_SIZE",
            "DENSE_RID",
            "DENSE_REL_OUT",
            "DENSE_BUILD_FAILED_GATES",
            "DENSE_DRY_RUN",
        )
    )
    + 'echo "SPARSE_DRY_RUN=$(cat "$RUN/sparse-release-dry-run.result" '
    '2>/dev/null || dry_run_outcome sparse-release-dry-run)"\n'
)


def _build_values(result: subprocess.CompletedProcess[str]) -> dict[str, str]:
    """The ``NAME=value`` lines :data:`_BUILD_VALUES` printed."""
    values = {}
    for printed in result.stdout.splitlines():
        name, separator, value = printed.partition("=")
        if separator and re.fullmatch(r"[A-Z_]+", name):
            values[name] = value
    return values


def test_route_a_certifies_a_failed_sparse_build_in_report_mode(
    tmp_path: Path,
) -> None:
    """Run, not read: a sparse release stage that exited 3 (a build that
    failed its release gates) is kept and goes on to certification in report
    mode, which records each failure, and a passing one is certified with its
    checks enforced. A run whose build mode is skip hands the sparse build
    over in ROUTE_A_BUILT.json, names the dense build beside it and exits 3
    before certification (tracker task 3.1 · 6)."""
    certify = 'certify_command\nprintf "CERTIFY %s\\n" "${CERTIFY_ARGV[*]}"\n'

    def certify_argv(result: subprocess.CompletedProcess[str]) -> str:
        [line] = [
            line for line in result.stdout.splitlines() if line.startswith("CERTIFY ")
        ]
        return line

    failed, _ = _after_the_release_stage(tmp_path / "a", returncode=3, after=certify)
    assert failed.returncode == 0, failed.stdout + failed.stderr
    assert "REACHED_THE_CERTIFY_STAGE" in failed.stdout
    assert certify_argv(failed).endswith("--checks report")
    passed, _ = _after_the_release_stage(tmp_path / "b", returncode=0, after=certify)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert "--checks" not in certify_argv(passed)

    skipped, root = _after_the_release_stage(
        tmp_path / "c", returncode=0, checks="skip"
    )
    assert skipped.returncode == 3, skipped.stdout + skipped.stderr
    assert "REACHED_THE_CERTIFY_STAGE" not in skipped.stdout
    hand_off = json.loads((root / "ROUTE_A_BUILT.json").read_text())
    assert hand_off["certified"] is False
    assert hand_off["release_build"] == "sparse"
    assert hand_off["release_id"] == _option(
        _recorded_argv(root, "sparse-release"), "--release-id"
    )
    assert hand_off["release_dry_run"] == "not run (ROUTE_A_CHECKS=skip)"
    assert hand_off["dense_build"]["release_id"] == _DENSE_RID
    # The base was built with its checks skipped, and --rebuild keeps it, so
    # a build to ship starts again under a fresh RUN_ROOT (review round 3).
    assert "rerun this driver with --rebuild" not in hand_off["next"]
    assert "under a fresh RUN_ROOT" in hand_off["next"]
    assert "without BASE_FROM_RUN" in hand_off["next"]
    assert "ROUTE_A_CHECKS=enforce or report" in hand_off["next"]


def test_route_a_checks_the_certification_parser_for_the_flags_it_passes() -> None:
    """The flags the certify stage passes are checked against the build
    commit's certification parser, not its build parser, which declares
    --evidence-release for its dry run (microcosm#1585 item 11): --checks
    always, since a failed release is certified in report mode, and
    --reference-build when the run pins its reference (tracker task 3.1 · 6)."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    assert (
        '"$PYTHON" "$SCRIPT_DIR/check_flags.py" --in-function _certify_parser '
        "$CERTIFY_FLAGS"
    ) in source
    checker = _flag_checker()
    tool = (ROUTE_A_TOOLS.parent / "build_us_fiscal_refresh_release.py").read_text(
        encoding="utf-8"
    )
    flags = ["--checks", "--reference-build", "--no-staging"]
    assert checker.missing_flags(tool, flags, function="_certify_parser") == []
    # The build parser declares them too, so only the narrowed check tells a
    # certification parser without the tier apart.
    assert checker.missing_flags(tool, ["--evidence-release"]) == []
    without_tier = (
        "def _certify_parser():\n"
        "    parser.add_argument('build_dir')\n"
        "    parser.add_argument('--no-staging')\n"
        "def _parse_args():\n"
        "    parser.add_argument('--evidence-release')\n"
    )
    assert checker.missing_flags(
        without_tier, ["--evidence-release"], function="_certify_parser"
    ) == ["--evidence-release"]
    assert checker.missing_flags(without_tier, ["--evidence-release"]) == []
    assert checker.missing_flags("x = 1\n", ["--a"], function="_certify_parser") == [
        "--a"
    ]


def test_route_a_certifies_an_accepted_build_without_hashing_its_inputs() -> None:
    """Certification and the stages after it read none of the raw inputs,
    which the builds verified when they ran, so a run on an accepted dense
    and sparse build hashes them neither at the start nor after the wait
    (microcosm#1585 item 11, PR 4a); --rebuild, which builds both again, and
    a sparse release the run builds again read them."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    decided = source.index(
        'if [ "$MODE" = run ] && [ "$REBUILD" != 1 ] && '
        '[ -f "$RUN_ROOT/run-${C:0:12}/release-sup/ACCEPTED" ]; then'
    )
    both = source.index(
        '  if [ -f "$RUN_ROOT/run-${C:0:12}/sparse-release-sup/ACCEPTED" ]; then\n'
        "    CERTIFY_ONLY=1\n"
    )
    first = source.index("verify_inputs\nfi\ncheck_commit")
    waited = source.index('if [ "$CERTIFY_ONLY" != 1 ]; then\n  verify_inputs\n')
    assert decided < both < first < waited
    # The run directory the decision reads is the one the stages use.
    assert "RUN=$RUN_ROOT/run-${C:0:12}\n" in source
    # A real run calls it only inside those two guards and, when it builds
    # the sparse release again, in a third; --resolve, which exits before
    # the real run, hashes them as before.
    real_run = source[source.index("# Real run.") :]
    calls = [line for line in real_run.splitlines() if line.strip() == "verify_inputs"]
    assert calls == ["  verify_inputs", "  verify_inputs", "      verify_inputs"]
    sparse = source.index("# --- 6c. The sparse national build")
    assert (
        source.index('    if [ "$CERTIFY_ONLY" = 1 ]; then\n      verify_inputs\n')
        > sparse
    )


@pytest.mark.parametrize("flag", ["--resolve", "--rebuild", "--probe", "--sample"])
def test_route_a_parses_its_modes_before_reading_settings(
    tmp_path: Path, flag: str
) -> None:
    script = ROUTE_A_TOOLS / "route_a.sh"
    env = {**os.environ, "ROUTE_A_ENV": str(tmp_path / "absent.env")}
    known = subprocess.run(
        ["bash", str(script), flag], capture_output=True, env=env, timeout=20
    )
    assert known.returncode == 64
    assert b"missing settings" in known.stderr
    unknown = subprocess.run(
        ["bash", str(script), "--bogus"], capture_output=True, env=env, timeout=20
    )
    assert unknown.returncode == 64
    assert b"[--resolve|--rebuild|--probe|--sample]" in unknown.stderr
    both = subprocess.run(
        ["bash", str(script), flag, "--probe"],
        capture_output=True,
        env=env,
        timeout=20,
    )
    assert both.returncode == 64
    assert b"one mode at a time" in both.stderr


def _run_functions(names: list[str], settings: dict[str, str], commands: str):
    """Run driver functions on their own, with ``settings`` as shell variables."""
    script = "set -u\nfail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
    script += "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += "".join(_function(name) + "\n" for name in names)
    script += commands
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False, timeout=30
    )


@pytest.mark.parametrize(("value", "status"), [("0", 0), ("1", 0), ("yes", 64)])
def test_the_dry_run_setting_accepts_only_zero_or_one(
    tmp_path: Path, value: str, status: int
) -> None:
    result = run_driver_settings(
        tmp_path, {"ROUTE_A_DRY_RUN": value}, '\necho "$ROUTE_A_DRY_RUN"\n'
    )
    assert result.returncode == status, result.stderr.decode()
    if status == 0:
        assert result.stdout.decode().strip() == value
    else:
        assert "ROUTE_A_DRY_RUN must be 0 or 1" in result.stderr.decode()


#: The opening of the release dry run's section: it runs only for a
#: release that will start, with ROUTE_A_DRY_RUN=1, and when the run enforces
#: its checks.
_DRY_RUN_GUARD = (
    'if [ "$RELEASE_PENDING" = 1 ] && [ "$ROUTE_A_DRY_RUN" = 1 ] && '
    '[ "$ROUTE_A_BUILD_CHECKS" = enforce ]; then'
)


def test_the_release_gates_are_dry_run_before_the_release_starts() -> None:
    """The dry run is a stage between the release config and the release: 0
    and 2 let the release start, a certain failure (1) stops the run, and a
    dry run counts only for the settings it checked (microcosm#1042; the
    build is one command)."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    assert _RELEASE_CONFIG in source
    config = source.index(_RELEASE_CONFIG)
    guard = source.index(_DRY_RUN_GUARD)
    dry_run = source.index('( run_stage release-dry-run "0 2" )')
    key = source.index('echo "$DRY_KEY" > "$RUN/release-dry-run.key"')
    stop = source.index(
        'if [ "$STOP_BEFORE_RELEASE" = 1 ] && ! stage_done release; then'
    )
    run = source.index(
        'run_stage release "0 $BUILT_FAILED_GATES_RC" "Set PRUNE_BASE_CHECKPOINTS=1'
    )
    # The settings key is recorded as the dry run starts, so a dry run an
    # earlier, stopped driver's supervisor finished carries the key of the
    # settings it checked.
    assert config < guard < key < dry_run < stop < run
    assert "stop point S1" in source[dry_run:stop]
    # A stale dry run is moved aside, never deleted.
    assert (
        'mv "$RUN/release-dry-run-sup" "$RUN/release-dry-run-sup.stale-$(date +%s)"'
        in source[guard:dry_run]
    )


def _dry_run_left_by_a_stopped_driver(
    tmp_path: Path, *, recorded_key: str, checks: str = "enforce"
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the driver's release-gate dry run section where an earlier driver
    was stopped during the dry run and its supervisor then finished it: an
    accepted result, no acceptance marker, and ``recorded_key`` as the
    recorded settings key. A launch only records that it would have
    started. ``checks`` is the build mode (ROUTE_A_BUILD_CHECKS)."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    opening = _DRY_RUN_GUARD + "\n"
    assert opening in source
    start = source.index(opening)
    end = source.index("\nfi\n", start) + len("\nfi\n")
    run = tmp_path / "run-root" / "run-abc"
    supervisor = run / "release-dry-run-sup"
    supervisor.mkdir(parents=True)
    (supervisor / "RESULT.json").write_text(
        json.dumps({"refusal": None, "returncode": 2}, indent=1) + "\n"
    )
    (run / "release-dry-run.key").write_text(recorded_key + "\n")
    settings = {
        "RELEASE_PENDING": "1",
        "ROUTE_A_DRY_RUN": "1",
        "ROUTE_A_BUILD_CHECKS": checks,
        "RUN": str(run),
        "RUN_ROOT": str(run.parent),
        "LOG": str(run.parent / "route_a.log"),
        "PY": sys.executable,
        "RID": "populace-us-2024-x",
        "INPUTS_KEY": "inputs-1",
        "W": "/fixture/worktree",
        "BUILD_ENV": "{}",
        "RESOURCE_WAIT_HOURS": "12",
        "LAUNCHED": str(tmp_path / "launched.txt"),
    }
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += helpers
    script += "RELEASE_ARGV=(/w/python -B release.py --release-id populace-us-2024-x)\n"
    script += "wait_prior_supervisor() { :; }\n"
    script += "dry_run_command() { DRY_RUN_ARGV=(/w/python -B dry_run.py); }\n"
    script += "write_config() { :; }\n"
    script += 'wait_resources() { echo launched >> "$LAUNCHED"; exit 0; }\n'
    for name in ("release_settings_key", "stage_done", "result_accepted", "run_stage"):
        script += _function(name) + "\n"
    script += source[start:end] + 'echo "KEY=${DRY_KEY-}"\n'
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=30
    )
    return result, run


def test_a_dry_run_an_earlier_supervisor_finished_counts_only_for_its_settings(
    tmp_path: Path,
) -> None:
    """A dry run that the supervisor of an earlier, stopped driver finished
    is kept only for the release settings it checked: with other settings it
    is moved aside and the dry run starts again, and the key it records is
    the settings now checked."""
    changed, run = _dry_run_left_by_a_stopped_driver(
        tmp_path / "changed", recorded_key="settings checked before"
    )
    assert changed.returncode == 0, changed.stdout + changed.stderr
    launched = tmp_path / "changed" / "launched.txt"
    assert launched.is_file(), changed.stdout
    assert launched.read_text() == "launched\n"
    assert len(list(run.glob("release-dry-run-sup.stale-*"))) == 1
    key_now = re.search(r"^KEY=([0-9a-f]{64})$", changed.stdout, re.M)
    assert key_now is not None
    assert (run / "release-dry-run.key").read_text().strip() == key_now.group(1)

    same, run = _dry_run_left_by_a_stopped_driver(
        tmp_path / "same", recorded_key=key_now.group(1)
    )
    assert same.returncode == 0, same.stdout + same.stderr
    assert not (tmp_path / "same" / "launched.txt").exists()
    assert "release-dry-run finished earlier (rc 2); accepted" in same.stdout
    assert not list(run.glob("release-dry-run-sup.stale-*"))


@pytest.mark.parametrize("staging", ["1", "0"])
def test_the_dry_run_starts_the_release_tool_as_the_release_stage_does(
    staging: str,
) -> None:
    settings = {
        "ROUTE_A_STAGING": staging,
        "TOKEN_WRAPPER": "/fixture/with_hf_token.sh",
        "AGENT_SECRET": "/fixture/agent-secret",
        "PY": "/fixture/python",
        "RUN": "/fixture/run dir",
    }
    result = _run_functions(
        ["dry_run_command"],
        settings,
        'dry_run_command\nprintf "%s\\0" "${DRY_RUN_ARGV[@]}"\n',
    )
    assert result.returncode == 0, result.stderr
    argv = result.stdout.rstrip("\0").split("\0")
    tail = [
        "/fixture/python",
        "-B",
        "tools/dry_run_us_release_gates.py",
        "--release-config",
        "/fixture/run dir/release-config.json",
        "--json-out",
        "/fixture/run dir/release-dry-run.json",
    ]
    assert argv[-len(tail) :] == tail
    launcher = argv[: -len(tail)]
    if staging == "1":
        assert launcher == ["/fixture/with_hf_token.sh", "/fixture/agent-secret"]
    else:
        assert launcher[0] == "/usr/bin/env"
        assert "/fixture/with_hf_token.sh" not in launcher
        for alias in ("HF_TOKEN", *SECRET_ALIASES):
            assert alias in launcher


def test_the_release_settings_key_ignores_only_the_build_id() -> None:
    def key(build: str, *argv: str) -> str:
        result = _run_functions(
            ["release_settings_key"],
            {"PY": sys.executable},
            "release_settings_key " + " ".join(map(shlex.quote, (build, *argv))) + "\n",
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    first = key(
        "b-1", "--out", "/run/release-out/b-1", "--release-id", "b-1", "--seed", "0"
    )
    restart = key(
        "b-2", "--out", "/run/release-out/b-2", "--release-id", "b-2", "--seed", "0"
    )
    changed = key(
        "b-2", "--out", "/run/release-out/b-2", "--release-id", "b-2", "--seed", "1"
    )
    assert re.fullmatch(r"[0-9a-f]{64}", first)
    assert first == restart != changed


def test_release_ran_compares_the_command_the_release_ran(tmp_path: Path) -> None:
    (tmp_path / "release-sup").mkdir()
    argv = [
        "/w/python",
        "-B",
        "tools/build_us_fiscal_refresh_release.py",
        "--seed",
        "0",
    ]
    (tmp_path / "release-sup" / "COMMAND.json").write_text(json.dumps({"argv": argv}))
    settings = {"PY": sys.executable, "RUN": str(tmp_path)}
    same = _run_functions(
        ["stage_ran", "release_ran"], settings, "release_ran " + shlex.join(argv) + "\n"
    )
    assert same.returncode == 0, same.stderr
    other = _run_functions(
        ["stage_ran", "release_ran"],
        settings,
        "release_ran " + shlex.join([*argv[:-1], "1"]) + "\n",
    )
    assert other.returncode == 1


def test_a_build_rerun_with_other_settings_is_refused_until_rebuild() -> None:
    """A rerun to build keeps an accepted build only for the settings it was
    built with; with others it says how to build again, rather than keep the
    build without a word (review of #1681). Every build run certifies, so the
    check holds for every run that resumes one (tracker task 3.1 · 6); the
    probe reads the build, so it skips the check."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    rid = source.index("RID=$(accepted_release_id)")
    assert _RERUN_GUARD in source
    guard = source.index(_RERUN_GUARD)
    check = source.index('release_ran "${RELEASE_ARGV[@]}"')
    inputs = source.index("inputs_now=$(release_inputs_key)")
    handoff = source.index('if [ "$ROUTE_A_BUILD_CHECKS" = skip ]; then\n  "$PY" -')
    assert rid < guard < check < inputs < handoff
    # rebuild_advice names --rebuild, or a fresh RUN_ROOT for a certified
    # build (test_the_changed_settings_advice_follows_certification).
    assert "  rebuild_advice\n" in source[guard:check]
    assert "$REBUILD_ADVICE" in source[check:inputs]
    assert "$REBUILD_ADVICE" in source[inputs:handoff]
    # The key the guard compares is the one the release was launched with,
    # and the dry run's key carries it too.
    launched = source.index('echo "$INPUTS_KEY" > "$RUN/release-inputs.key"')
    assert _RELEASE_CONFIG in source
    config = source.index(_RELEASE_CONFIG)
    assert config < launched < rid
    assert '"inputs=$INPUTS_KEY"' in source


def _inputs_key_result(tmp_path: Path, **changes: str):
    """release_inputs_key over a fixture's inputs, with ``changes`` applied."""
    settings = {
        "STORAGE": "/fixture/storage",
        "EDU": "/fixture/edu",
        "BASE_LEDGER_FACTS": "/fixture/feed.jsonl",
        "BASE_LEDGER_FACTS_SHA": "a" * 64,
        "LADDER": "/fixture/ladder.npz",
        "LADDER_SHA": "b" * 64,
        "LADDER_BYTES": "1",
        "FEED": "/fixture/feed.jsonl",
        "FEED_SHA": "a" * 64,
        "FEED_BYTES": "1",
        "SSI": "/fixture/ssi.json",
        "SSI_SHA": "d" * 64,
        "SCF": "/fixture/scf.dta",
        "BASE_SHA": "e" * 64,
        # resolve_export_mass_reference sets it from the run's record.
        "EXPORT_MASS_REF_SHA": hashlib.sha256(b"reference").hexdigest(),
    }
    for name in (
        "ASEC_2025_SHA",
        "ASEC_2024_SHA",
        "ASEC_2023_SHA",
        "ASEC_EDU_2023_SHA",
        "ASEC_EDU_2024_SHA",
        "ASEC_EDU_2025_SHA",
    ):
        settings[name] = "f" * 64
    settings.update(changes)
    return _run_functions(
        [
            "input_rows",
            "base_input_rows",
            "release_input_rows",
            "sha_of",
            "release_inputs_key",
        ],
        settings,
        "release_inputs_key\n",
    )


def _inputs_key(tmp_path: Path, **changes: str) -> str:
    result = _inputs_key_result(tmp_path, **changes)
    assert result.returncode == 0, result.stderr
    key = result.stdout.strip()
    assert re.fullmatch(r"[0-9a-f]{64}", key), key
    return key


def test_the_rerun_guard_keys_the_files_the_release_reads(tmp_path: Path) -> None:
    """The rerun guard compares the digests of what the release reads by
    path beside its command: another export input-mass reference record, a
    rebuilt base or another pinned release input changes the key; a base-only
    input does not (review of #1676). The release reads no QRF tail register
    of the run's (its exclusions are a committed list), so the retired
    QRF_TAIL_EXCLUSIONS_SHA is no input. Without the run's resolved record
    there is no key, so no release starts (microcosm#2088)."""
    same = _inputs_key(tmp_path)
    assert _inputs_key(tmp_path) == same
    assert (
        _inputs_key(
            tmp_path, TAIL="/fixture/tail.json", QRF_TAIL_EXCLUSIONS_SHA="9" * 64
        )
        == same
    )
    assert _inputs_key(tmp_path, BASE_SHA="8" * 64) != same
    assert _inputs_key(tmp_path, SSI_SHA="7" * 64) != same
    # The base's own inputs belong to the base, which --rebuild keeps.
    assert _inputs_key(tmp_path, LADDER_SHA="6" * 64) == same
    other = hashlib.sha256(b"another reference").hexdigest()
    assert _inputs_key(tmp_path, EXPORT_MASS_REF_SHA=other) != same
    assert _inputs_key_result(tmp_path, EXPORT_MASS_REF_SHA="").returncode != 0


def _rebuild(
    tmp_path: Path, *, certified: bool
) -> tuple[subprocess.CompletedProcess, Path]:
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    start = source.index('if [ "$REBUILD" = 1 ]; then')
    end = source.index("\nfi\n", start) + len("\nfi\n")
    run_root = tmp_path / "run-root"
    run = run_root / "run-abc"
    for stage in (
        "release",
        "release-dry-run",
        "sparse-release",
        "sparse-release-dry-run",
        "probe-sample",
        "probe",
        "base",
    ):
        (run / f"{stage}-sup").mkdir(parents=True)
        (run / f"{stage}-sup" / "ACCEPTED").write_text("returncode=0\n")
    (run / "probe" / "report").mkdir(parents=True)
    (run / "release-dry-run.key").write_text("k\n")
    (run_root / "ROUTE_A_BUILT.json").write_text("{}")
    # The dense frame the sparse release linked, and another sparse build's.
    for households in ("57240", "100000"):
        frame = run / f"sparse-{households}-checkpoints" / "target_frame_checkpoint.h5"
        frame.parent.mkdir()
        frame.write_bytes(b"the earlier dense release's frame\n")
    if certified:
        (run / "certify-sup").mkdir()
        (run / "certify-sup" / "ACCEPTED").write_text("returncode=0\n")
    settings = {
        "REBUILD": "1",
        "RUN": str(run),
        "RUN_ROOT": str(run_root),
        "C": "c" * 40,
        "LOG": str(run_root / "route_a.log"),
    }
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += helpers + "wait_prior_supervisor() { :; }\n" + source[start:end]
    script += "echo REBUILT\n"
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=30
    )
    return result, run


def test_rebuild_sets_the_accepted_build_aside_and_keeps_it(tmp_path: Path) -> None:
    """--rebuild moves the accepted dense and sparse releases and the probe
    aside, so the run builds both again on the accepted base under new build
    IDs; nothing is deleted, and each dry run's settings key decides whether
    it runs again (review of #1681). The target frame each sparse checkpoint
    root holds is the earlier dense release's, so it is set aside too, and
    the sparse release links the frame the dense release makes now."""
    result, run = _rebuild(tmp_path / "a", certified=False)
    assert result.returncode == 0, result.stderr
    assert "REBUILT" in result.stdout
    for stage in ("release", "sparse-release", "probe-sample", "probe"):
        assert not (run / f"{stage}-sup").exists()
        [aside] = run.glob(f"{stage}-sup.set-aside-*")
        assert (aside / "ACCEPTED").is_file()
    [probe] = run.glob("probe.set-aside-*")
    assert (probe / "report").is_dir()
    assert (run / "base-sup" / "ACCEPTED").is_file()
    assert (run / "release-dry-run-sup" / "ACCEPTED").is_file()
    assert (run / "sparse-release-dry-run-sup" / "ACCEPTED").is_file()
    assert (run / "release-dry-run.key").is_file()
    assert (
        "set aside release-sup sparse-release-sup probe-sample-sup probe-sup "
        "probe ROUTE_A_BUILT.json" in result.stdout
    )
    assert not (run.parent / "ROUTE_A_BUILT.json").exists()
    [hand_off] = run.glob("ROUTE_A_BUILT.json.set-aside-*")
    assert hand_off.read_text() == "{}"
    for households in ("57240", "100000"):
        checkpoints = run / f"sparse-{households}-checkpoints"
        assert not (checkpoints / "target_frame_checkpoint.h5").exists()
        [frame] = checkpoints.glob("target_frame_checkpoint.h5.set-aside-*")
        assert frame.read_bytes() == b"the earlier dense release's frame\n"
        assert f"{checkpoints.name}/target_frame_checkpoint.h5" in result.stdout


def test_rebuild_never_sets_a_certified_build_aside(tmp_path: Path) -> None:
    result, run = _rebuild(tmp_path / "b", certified=True)
    assert result.returncode == 1
    assert "is certified" in result.stdout
    assert (run / "release-sup" / "ACCEPTED").is_file()
    assert not list(run.glob("*.set-aside-*"))


def _probe_record(tmp_path: Path) -> Path:
    rel_out = tmp_path / "release-out" / "populace-us-2024-x"
    rel_out.mkdir(parents=True)
    (rel_out / "build_record.json").write_text(
        json.dumps(
            {
                "layout": {
                    "build_dir": "build",
                    "artifact_root": "artifacts",
                    "dataset_filename": "microcosm_us_2024.h5",
                },
                "manifest": {
                    "target_surface_selection": {
                        "mode": "national_state",
                        "dropped_congressional_district_targets": 436,
                    }
                },
            }
        )
    )
    return rel_out


@pytest.mark.parametrize("failed", ["0", "1"])
def test_the_probe_reads_its_export_and_reference_from_the_build_record(
    tmp_path: Path, failed: str
) -> None:
    """A build that passed its gates is the probe's reference; a failed build
    is none, so its own fit and target surface are passed instead, as the
    probe requires (review of #1681)."""
    rel_out = _probe_record(tmp_path)
    run = tmp_path / "run dir"
    result = _run_functions(
        ["probe_record_arguments", "probe_commands"],
        {
            "PY": sys.executable,
            "REL_OUT": str(rel_out),
            "RUN": str(run),
            "PROBE_STAGES": "take_up_participation,demographics",
        },
        "PROBE_LAUNCHER=(/usr/bin/env -u HF_TOKEN)\n"
        f"probe_commands {failed}\n"
        'printf "%s\\0" "${PROBE_SAMPLE_ARGV[@]}"; printf "\\n"\n'
        'printf "%s\\0" "${PROBE_ARGV[@]}"\n',
    )
    assert result.returncode == 0, result.stderr
    sample_line, probe_line = result.stdout.split("\n", 1)
    sample = sample_line.rstrip("\0").split("\0")
    probe = probe_line.rstrip("\0").split("\0")
    export = str(rel_out / "artifacts" / "microcosm_us_2024.h5")
    assert sample == [
        "/usr/bin/env",
        "-u",
        "HF_TOKEN",
        sys.executable,
        "-B",
        "tools/sample_us_export_households.py",
        "--export",
        export,
        "--fraction",
        "0.05",
        "--seed",
        "0",
        "--out",
        f"{run}/probe/subsample",
    ]
    assert probe[:9] == [
        "/usr/bin/env",
        "-u",
        "HF_TOKEN",
        sys.executable,
        "-B",
        "tools/probe_us_post_export.py",
        "--export",
        f"{run}/probe/subsample/microcosm_us_2024.h5",
        "--out",
    ]
    assert probe[9] == f"{run}/probe/report"
    assert probe[-2:] == ["--stages", "take_up_participation,demographics"]
    reference = probe[10:-2]
    if failed == "0":
        assert reference == ["--reference-release-dir", str(rel_out / "build")]
    else:
        assert reference == [
            "--calibration-diagnostics",
            str(rel_out / "build" / "calibration_diagnostics.json"),
            "--target-surface",
            "national_state",
            "--dropped-congressional-district-targets",
            "436",
        ]


@pytest.mark.parametrize(
    ("register", "reference"),
    [
        (None, True),
        ("this build", False),
        ("no record", False),
        ("another build", True),
        ("unreadable", False),
    ],
)
def test_a_build_whose_certification_failed_is_no_reference_to_the_probe(
    tmp_path: Path, register: str | None, reference: bool
) -> None:
    """A build that passed its gates and then failed certification is no
    reference (certification_failures.json), so the probe gets its fit and
    target surface instead; only attempts on this build's record count
    (review of #1676)."""
    rel_out = _probe_record(tmp_path)
    record_path = rel_out / "build_record.json"
    record = json.loads(record_path.read_text())
    record["record_sha256"] = "r" * 64
    record_path.write_text(json.dumps(record))
    attempt = {"failures": ["Reform coverage smoke failed: x"]}
    contents = {
        "this build": json.dumps(
            {"attempts": [{**attempt, "record_sha256": "r" * 64}]}
        ),
        "no record": json.dumps({"attempts": [attempt]}),
        "another build": json.dumps(
            {"attempts": [{**attempt, "record_sha256": "o" * 64}]}
        ),
        "unreadable": "{",
    }
    if register is not None:
        (rel_out / "certification_failures.json").write_text(contents[register])
    result = _run_functions(
        ["probe_record_arguments"],
        {"PY": sys.executable, "REL_OUT": str(rel_out)},
        "probe_record_arguments 0\n",
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert ("--reference-release-dir" in lines) is reference
    assert ("--calibration-diagnostics" in lines) is not reference


def test_the_probe_runs_only_on_an_accepted_build_and_stops_after_it() -> None:
    """--probe needs an accepted dense build and an accepted sparse one, hashes
    no input, runs its two stages on the sparse build once it is identified
    and before any certification, and stops; its stages leave the QRF tail
    stage out."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    needs = source.index(
        '  [ -f "$RUN_ROOT/run-${C:0:12}/release-sup/ACCEPTED" ] \\\n'
        '    || fail "--probe: no accepted build'
    )
    needs_sparse = source.index(
        '  [ -f "$RUN_ROOT/run-${C:0:12}/sparse-release-sup/ACCEPTED" ] \\\n'
        '    || fail "--probe: no accepted sparse build'
    )
    hashed = source.index('if [ "$CERTIFY_ONLY" = 1 ]; then\n  log "inputs: not hashed')
    identified = source.index('[ -f "$REL_OUT/build_record.json" ] || fail')
    sparse = source.index("RID=$(accepted_release_id sparse-release)")
    probe = source.index('if [ "$MODE" = probe ]; then\n  probe_commands')
    certify = source.index("run_stage certify 0")
    assert needs < needs_sparse < hashed < identified < sparse < probe < certify
    block = source[probe : source.index("\nfi\n", probe)]
    assert block.index("run_stage probe-sample 0") < block.index("run_stage probe 0")
    assert "exit 0" in block
    stages = re.search(r"^PROBE_STAGES=(\S+)$", source, re.M)
    assert stages is not None
    assert "qrf_tail_concentration" not in stages.group(1).split(",")
    assert {"reform_coverage_smoke", "reform_validation", "demographics"} <= set(
        stages.group(1).split(",")
    )


def test_check_commit_refuses_a_commit_that_cannot_certify_at_any_tier(
    tmp_path: Path,
) -> None:
    """Every build is certified at its commit later, so check_commit checks
    the certification tool and parser (review of #1681), whose parser must
    declare --checks, which every certification is given (tracker task
    3.1 · 6), and the dry-run and probe tools when they run."""

    # run_driver_settings runs a copy of the driver from tmp_path, its
    # SCRIPT_DIR, so the flag checker the checks call goes beside it.
    shutil.copy(ROUTE_A_TOOLS / "check_flags.py", tmp_path / "check_flags.py")
    cases = itertools.count()

    def lines(files: dict[str, str], prefix: str = "", **overrides: str) -> list[str]:
        main, sha = _tiny_main(tmp_path / f"case-{next(cases)}", files)
        result = run_driver_settings(
            tmp_path,
            {"MAIN": str(main), **overrides},
            _report_lines(f"\n{prefix}check_commit {sha} {sha}\n"),
        )
        assert result.returncode == 0, result.stderr.decode()
        return result.stdout.decode().splitlines()

    release = "def _certify_parser():\n    parser.add_argument('--checks')\n"
    complete = {
        "tools/certify_build.py": "",
        "tools/build_us_fiscal_refresh_release.py": release,
        "tools/dry_run_us_release_gates.py": "",
    }
    ok = lines(complete)
    assert not [line for line in ok if "certif" in line and line.startswith("BLOCKER")]
    assert any(
        "certification parser at" in line for line in ok if line.startswith("NOTE")
    )
    no_tool = lines(
        {
            key: value
            for key, value in complete.items()
            if key != "tools/certify_build.py"
        }
    )
    assert any(
        line.startswith("BLOCKER") and "certify_build.py is absent" in line
        for line in no_tool
    )
    no_parser = lines(
        {**complete, "tools/build_us_fiscal_refresh_release.py": "x = 1\n"}
    )
    assert any(
        line.startswith("BLOCKER") and "certification parser at" in line
        for line in no_parser
    )
    without_checks = lines(
        {
            **complete,
            "tools/build_us_fiscal_refresh_release.py": (
                "def _certify_parser():\n    pass\n"
            ),
        }
    )
    assert any(
        line.startswith("BLOCKER")
        and "certification parser at" in line
        and "(--checks)" in line
        for line in without_checks
    )
    without_dry_run = {
        key: value
        for key, value in complete.items()
        if key != "tools/dry_run_us_release_gates.py"
    }
    assert any(
        line.startswith("BLOCKER") and "ROUTE_A_DRY_RUN=0" in line
        for line in lines(without_dry_run)
    )
    assert not any(
        "dry_run_us_release_gates.py" in line
        for line in lines(without_dry_run, ROUTE_A_DRY_RUN="0")
    )
    probe_blockers = [
        line
        for line in lines(complete, prefix="MODE=probe\n")
        if line.startswith("BLOCKER") and "--probe cannot run" in line
    ]
    assert len(probe_blockers) == 2
    assert not [line for line in ok if "--probe cannot run" in line]


def test_the_flag_checker_refuses_a_source_without_the_named_parser() -> None:
    checker = ROUTE_A_TOOLS / "check_flags.py"

    def run(source: str, *flags: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(checker), *flags],
            input=source,
            capture_output=True,
            text=True,
            timeout=20,
        )

    missing = run("x = 1\n", "--in-function", "_certify_parser")
    assert missing.returncode == 1
    assert "defines no function _certify_parser" in missing.stderr
    present = run(
        "def _certify_parser():\n    pass\n", "--in-function", "_certify_parser"
    )
    assert present.returncode == 0, present.stderr
    assert run("x = 1\n").returncode == 0


def test_check_commit_refuses_a_driver_that_is_not_the_build_commits(
    tmp_path: Path,
) -> None:
    """The driver loads itself and its helpers from the checkout it runs in,
    so check_commit compares that copy with tools/route_a at the build commit
    and refuses another commit's driver, which can run other stages under the
    same settings."""
    own = {"route_a.sh": "echo driver\n", "README.md": "readme\n"}
    main, sha = _tiny_main(
        tmp_path / "with-driver",
        {f"tools/route_a/{name}": text for name, text in own.items()},
    )
    # run_driver_settings runs its copy of the driver from tmp_path.
    for name, text in own.items():
        (tmp_path / name).write_text(text)

    def lines(main_repo: Path, commit: str) -> list[str]:
        result = run_driver_settings(
            tmp_path,
            {"MAIN": str(main_repo)},
            _report_lines(f"\ncheck_commit {commit} {commit}\n"),
        )
        assert result.returncode == 0, result.stderr.decode()
        return result.stdout.decode().splitlines()

    assert f"NOTE this driver is the build commit's own (tools/route_a at {sha})" in (
        lines(main, sha)
    )
    (tmp_path / "README.md").write_text("another commit's readme\n")
    [blocker] = [
        line for line in lines(main, sha) if line.startswith("BLOCKER this driver")
    ]
    assert "differs from tools/route_a at" in blocker
    assert blocker.split("in:")[1].split(".")[0].split() == ["README"]
    assert f"git checkout --detach {sha}" in blocker
    bare, bare_sha = _tiny_main(tmp_path / "without-driver", {"x.txt": "x\n"})
    assert any(
        line.startswith("BLOCKER") and "has no tools/route_a" in line
        for line in lines(bare, bare_sha)
    )


#: A stand-in for the build worktree's interpreter running
#: tools/resolve_us_reference.py: it records its working directory and
#: arguments, then writes the two records the resolver writes.
_RESOLVER_STUB = r"""
import hashlib
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
Path(os.environ["RESOLVER_CALLS"]).open("a").write(json.dumps([os.getcwd(), *args]) + "\n")
out = Path(args[args.index("--output-dir") + 1])
build = args[args.index("--build") + 1] if "--build" in args else "current-build"
out.mkdir(parents=True, exist_ok=True)
record = out / "input_mass_reference.json"
record.write_text(json.dumps({"label": f"line@{build}"}))
(out / "reference.json").write_text(json.dumps({
    "reference": {"build": build, "selection": "pinned" if "--build" in args else "current"},
    "input_mass_reference": {
        "label": f"line@{build}",
        "sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
    },
}))
"""


def _resolve_reference(
    tmp_path: Path, **settings: str
) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
    """Run resolve_export_mass_reference on its own, with a stub resolver."""
    stub = tmp_path / "resolver_stub.py"
    stub.write_text(_RESOLVER_STUB)
    python = write_executable(
        tmp_path / "python",
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {stub} "$@"\n',
    )
    worktree = tmp_path / "worktree"
    worktree.mkdir(exist_ok=True)
    calls = tmp_path / "resolver-calls.jsonl"
    reference = tmp_path / "root" / "reference"
    values = {
        "W": str(worktree),
        "PY": str(python),
        "PYTHON": sys.executable,
        "LOG": str(tmp_path / "route_a.log"),
        "REFERENCE_DIR": str(reference),
        "EXPORT_MASS_REF_RECORD": str(reference / "input_mass_reference.json"),
        "EXPORT_MASS_REF_SHA": "",
        "REFERENCE_RESOLVER": "tools/resolve_us_reference.py",
        "REFERENCE_BUILD": "",
        "CERTIFY_ONLY": "0",
        "RESOLVER_CALLS": str(calls),
        **settings,
    }
    result = _run_functions(
        ["sha_of", "reference_record_field", "resolve_export_mass_reference"],
        values,
        "export RESOLVER_CALLS\n"
        "log() { printf 'LOG %s\\n' \"$*\"; }\n"
        "PROBE_LAUNCHER=(/usr/bin/env -u HF_TOKEN)\n"
        "resolve_export_mass_reference\n"
        'printf "SHA %s\\n" "$EXPORT_MASS_REF_SHA"\n',
    )
    made = (
        [json.loads(line) for line in calls.read_text().splitlines()]
        if calls.exists()
        else []
    )
    return result, made


def test_a_run_resolves_its_export_reference_once_and_keeps_it(
    tmp_path: Path,
) -> None:
    """The run resolves the national line's current build with the build
    worktree's resolver, and a rerun keeps the reference it started with
    (microcosm#2088): the resolver runs once, and the rerun key reads the
    record's sha256."""
    first, calls = _resolve_reference(tmp_path)
    assert first.returncode == 0, first.stderr
    worktree = str(tmp_path / "worktree")
    reference = str(tmp_path / "root" / "reference")
    assert calls == [
        [worktree, "-B", "tools/resolve_us_reference.py", "--output-dir", reference]
    ]
    record = tmp_path / "root" / "reference" / "input_mass_reference.json"
    sha = hashlib.sha256(record.read_bytes()).hexdigest()
    assert f"SHA {sha}" in first.stdout.splitlines()

    again, calls = _resolve_reference(tmp_path)
    assert again.returncode == 0, again.stderr
    assert len(calls) == 1
    assert f"SHA {sha}" in again.stdout.splitlines()


def test_a_named_reference_build_is_passed_and_then_kept(tmp_path: Path) -> None:
    first, calls = _resolve_reference(tmp_path, REFERENCE_BUILD="listed-build")
    assert first.returncode == 0, first.stderr
    assert calls[0][-2:] == ["--build", "listed-build"]
    assert "listed-build (pinned)" in first.stdout

    changed, _ = _resolve_reference(tmp_path, REFERENCE_BUILD="another-build")
    assert changed.returncode != 0
    assert "a run keeps its reference" in changed.stderr
    unset, _ = _resolve_reference(tmp_path)
    assert unset.returncode != 0
    assert "resolved the pinned build listed-build" in unset.stderr


def test_a_reference_record_changed_after_resolution_stops_the_run(
    tmp_path: Path,
) -> None:
    assert _resolve_reference(tmp_path)[0].returncode == 0
    record = tmp_path / "root" / "reference" / "input_mass_reference.json"
    record.write_text('{"label": "edited"}')

    result, calls = _resolve_reference(tmp_path)

    assert result.returncode != 0
    assert "changed after the run resolved it" in result.stderr
    assert len(calls) == 1


def test_certifying_an_accepted_build_resolves_no_reference(tmp_path: Path) -> None:
    """A run that only certifies or probes an accepted build compares the
    record its build read, so it never resolves another one."""
    result, calls = _resolve_reference(tmp_path, CERTIFY_ONLY="1")

    assert result.returncode != 0
    assert "holds none" in result.stderr
    assert calls == []


def test_the_export_reference_is_resolved_before_any_stage_reads_it() -> None:
    """The run resolves its reference before the base, so a Hub failure
    stops it in minutes; the preflight, the dry run and the release read the
    record; and --resolve reports it."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    call = source.index("\nresolve_export_mass_reference\n")
    assert call < source.index("# --- 3. Prefetch")
    assert call < source.index("# --- 4. Base stage")
    assert call < source.index("INPUTS_KEY=$(release_inputs_key)")
    assert call < source.index("PF_COMMON=(")
    assert '--export-input-mass-reference-record "$EXPORT_MASS_REF_RECORD"' in (
        _function("release_command")
    )
    assert (
        'PF_COMMON+=(--export-input-mass-reference-record "$EXPORT_MASS_REF_RECORD")'
        in source
    )
    resolve = source[source.index('if [ "$MODE" = resolve ]; then') :]
    assert "\n  report_reference\n" in resolve[: resolve.index("\nfi\n")]


def test_a_settings_file_naming_the_retired_reference_is_refused(
    tmp_path: Path,
) -> None:
    result = run_driver_settings(
        tmp_path, {"EXPORT_MASS_REF_H5": str(tmp_path / "mass.h5")}, "\nexit 0\n"
    )

    assert result.returncode == 64
    assert "EXPORT_MASS_REF_H5 is retired" in result.stderr.decode()


@pytest.mark.parametrize(
    ("setting", "value", "replacement"),
    [
        ("RELEASE_DESPITE_PREFLIGHT_FAIL", "1", "ROUTE_A_CHECKS=report"),
        ("RELEASE_DESPITE_PREFLIGHT_FAIL", "yes", "ROUTE_A_CHECKS=report"),
        (
            "QRF_TAIL_EXCLUSIONS",
            "/fixture/qrf_tail_exclusions.json",
            "packages/microcosm-build/src/microcosm/build/us/"
            "qrf_tail_reviewed_exclusions.json",
        ),
    ],
)
def test_a_settings_file_naming_a_retired_variable_is_refused(
    tmp_path: Path, setting: str, value: str, replacement: str
) -> None:
    """A settings file that still sets a retired variable to a value that
    would change the run is refused before anything runs, naming what
    replaces it."""
    result = run_driver_settings(tmp_path, {setting: value}, "\nexit 0\n")

    assert result.returncode == 64
    stderr = result.stderr.decode()
    assert f"{setting} is retired" in stderr
    assert replacement in stderr


@pytest.mark.parametrize(
    "retired",
    [
        {"RELEASE_DESPITE_PREFLIGHT_FAIL": "0"},
        {"RELEASE_DESPITE_PREFLIGHT_FAIL": ""},
        {"QRF_TAIL_EXCLUSIONS": "", "QRF_TAIL_EXCLUSIONS_SHA": "f" * 64},
    ],
)
def test_a_settings_file_with_the_old_preflight_default_still_starts(
    tmp_path: Path, retired: dict[str, str]
) -> None:
    """Settings files copied from route_a.env.example set
    RELEASE_DESPITE_PREFLIGHT_FAIL to 0, which changed nothing, so such a file
    starts with no edit, and its run enforces its checks. So does an empty
    QRF_TAIL_EXCLUSIONS; its SHA-256 setting is no longer read."""
    result = run_driver_settings(tmp_path, retired, '\necho "$ROUTE_A_CHECKS"\n')

    assert result.returncode == 0, result.stderr.decode()
    assert result.stdout.decode().strip() == "enforce"


@pytest.mark.parametrize(
    "extra",
    ["--export-input-mass-reference-h5=/x.h5", "--export-input-mass-reference-record"],
)
def test_release_extra_arguments_may_not_name_the_export_reference(
    tmp_path: Path, extra: str
) -> None:
    result = _run_functions(
        ["refuse_bad_release_args"],
        {"RELEASE_EXTRA_ARGS": extra},
        "refuse_bad_release_args\n",
    )

    assert result.returncode != 0
    assert "set by the driver" in result.stderr


def test_check_commit_requires_the_reference_resolver(tmp_path: Path) -> None:
    shutil.copy(ROUTE_A_TOOLS / "check_flags.py", tmp_path / "check_flags.py")
    cases = itertools.count()
    resolver = (
        "import argparse\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--build')\n"
        "parser.add_argument('--output-dir')\n"
    )

    def lines(files: dict[str, str], **overrides: str) -> list[str]:
        main, sha = _tiny_main(tmp_path / f"case-{next(cases)}", files)
        result = run_driver_settings(
            tmp_path,
            {"MAIN": str(main), **overrides},
            _report_lines(f"\ncheck_commit {sha} {sha}\n"),
        )
        assert result.returncode == 0, result.stderr.decode()
        return [
            line
            for line in result.stdout.decode().splitlines()
            if "resolve_us_reference" in line
        ]

    [absent] = lines({"x.txt": "x\n"})
    assert absent.startswith("BLOCKER") and "is absent" in absent
    [declared] = lines({"tools/resolve_us_reference.py": resolver})
    assert declared.startswith("NOTE")
    [pinned] = lines(
        {"tools/resolve_us_reference.py": resolver}, REFERENCE_BUILD="listed-build"
    )
    assert pinned.startswith("NOTE")
    without_build = resolver.replace("parser.add_argument('--build')\n", "")
    [undeclared] = lines(
        {"tools/resolve_us_reference.py": without_build},
        REFERENCE_BUILD="listed-build",
    )
    assert undeclared.startswith("BLOCKER") and "--build" in undeclared


def _rerun_guard(
    tmp_path: Path,
    *,
    ran: list[str],
    key_file: str | None,
    key_now: str,
    mode: str = "run",
) -> subprocess.CompletedProcess[str]:
    """Run the driver's rerun guard, in build or sample mode, on an accepted
    release."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    assert _RERUN_GUARD + "\n" in source
    start = source.index(_RERUN_GUARD + "\n")
    end = source.index("\nfi\n", start) + len("\nfi\n")
    run_root = tmp_path / "run-root"
    run = run_root / "run-abc"
    (run / "release-sup").mkdir(parents=True)
    (run / "release-sup" / "COMMAND.json").write_text(json.dumps({"argv": ran}))
    if key_file is not None:
        (run / "release-inputs.key").write_text(key_file + "\n")
    settings = {
        "MODE": mode,
        "RELEASE_PENDING": "0",
        "RUN": str(run),
        "RUN_ROOT": str(run_root),
        "RID": "populace-us-2024-x",
        "PY": sys.executable,
        "KEY_NOW": key_now,
        "LOG": str(run_root / "route_a.log"),
    }
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += helpers + _function("stage_ran") + "\n" + _function("release_ran") + "\n"
    script += _function("rebuild_advice") + "\n"
    script += "release_command() { RELEASE_ARGV=(/w/python -B release.py --seed 0); }\n"
    script += "release_inputs_key() { printf '%s\\n' \"$KEY_NOW\"; }\n"
    script += source[start:end] + "echo PASSED\n"
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=30
    )


def test_the_rerun_guard_compares_the_command_and_the_inputs(tmp_path: Path) -> None:
    """Run, not read: a build-mode rerun on an accepted release passes only
    when both the command and the release inputs' key are the ones the
    release was launched with, and names --rebuild otherwise (review of
    #1676)."""
    command = ["/w/python", "-B", "release.py", "--seed", "0"]
    same = _rerun_guard(tmp_path / "a", ran=command, key_file="k1", key_now="k1")
    assert same.returncode == 0, same.stdout + same.stderr
    assert "PASSED" in same.stdout

    moved = _rerun_guard(tmp_path / "b", ran=command, key_file="k1", key_now="k2")
    assert moved.returncode == 1
    assert "other release inputs" in moved.stdout
    assert "rerun with --rebuild" in moved.stdout
    assert (tmp_path / "b" / "run-root" / "ROUTE_A_FAILED").is_file()

    other = _rerun_guard(
        tmp_path / "c", ran=[*command[:-1], "1"], key_file="k1", key_now="k1"
    )
    assert other.returncode == 1
    assert "other release settings" in other.stdout

    older = _rerun_guard(tmp_path / "d", ran=command, key_file=None, key_now="k1")
    assert older.returncode == 0, older.stdout + older.stderr
    assert "release inputs not compared" in older.stdout


def test_a_sample_rerun_with_other_settings_is_refused(tmp_path: Path) -> None:
    """A --sample rerun keeps its accepted build only for the release command
    and inputs it was built with, as a build does, and says to move the
    sample run directory aside, since --rebuild is a mode of its own."""
    command = ["/w/python", "-B", "release.py", "--seed", "0"]

    def guard(case: str, ran: list[str], key_now: str):
        return _rerun_guard(
            tmp_path / case, ran=ran, key_file="k1", key_now=key_now, mode="sample"
        )

    same = guard("a", command, "k1")
    assert same.returncode == 0, same.stdout + same.stderr
    assert "PASSED" in same.stdout
    for case, ran, key_now, reason in (
        ("b", [*command[:-1], "1"], "k1", "other release settings"),
        ("c", command, "k2", "other release inputs"),
    ):
        refused = guard(case, ran, key_now)
        assert refused.returncode == 1
        assert reason in refused.stdout
        assert "aside" in refused.stdout
        assert "--rebuild" not in refused.stdout


# ---------------------------------------------------------------------------
# A release on another run's accepted base (BASE_FROM_RUN).
# ---------------------------------------------------------------------------


def _recorded_base_argv(*checks: str) -> list[str]:
    """A base stage's command as its supervisor records it in COMMAND.json,
    with ``checks`` just before its --out, where the driver puts them."""

    return [
        "/earlier/worktree/.venv/bin/python",
        "-B",
        "tools/build_us_puf_support_base.py",
        "--stage",
        "all",
        "--target-year",
        "2024",
        "--seed",
        "0",
        *checks,
        "--out",
        "/earlier/run-123456789abc/base-out",
    ]


def _accepted_base_run(
    root: Path,
    *,
    payload: bytes = b"fixture base\n",
    recorded: str | None = None,
    base_argv: list[str] | None = None,
) -> Path:
    """An earlier run's directory with an accepted base, whose base.sha256
    records ``recorded`` (the payload's own digest by default) and whose
    supervisor recorded ``base_argv`` as the base's command (one without
    --checks by default)."""

    run = root / "run-123456789abc"
    (run / "base-sup").mkdir(parents=True)
    (run / "base-sup" / "ACCEPTED").write_text("returncode=0 2026-11-27 19:00:00\n")
    (run / "base-sup" / "COMMAND.json").write_text(
        json.dumps(
            {
                "argv": _recorded_base_argv() if base_argv is None else base_argv,
                "cwd": "/earlier/worktree",
            }
        )
    )
    base = run / "base-out" / "base_populace_us_2024_puf_support.h5"
    base.parent.mkdir()
    base.write_bytes(payload)
    digest = recorded or hashlib.sha256(payload).hexdigest()
    (run / "base.sha256").write_text(f"{digest}  {base}\n")
    return run


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ("relative", "BASE_FROM_RUN must be an absolute path"),
        ("unaccepted", "has no accepted base (base-sup/ACCEPTED)"),
        ("undigested", "has no base.sha256"),
        ("accepted", None),
    ],
)
def test_base_from_run_must_name_an_accepted_base(
    tmp_path: Path, state: str, message: str | None
) -> None:
    run = _accepted_base_run(tmp_path / "earlier")
    if state == "unaccepted":
        (run / "base-sup" / "ACCEPTED").unlink()
    if state == "undigested":
        (run / "base.sha256").unlink()
    value = "earlier/run-123456789abc" if state == "relative" else str(run)
    result = run_driver_settings(
        tmp_path, {"BASE_FROM_RUN": value}, '\necho "$BASE_FROM_RUN"\n'
    )
    if message is None:
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == str(run)
    else:
        assert result.returncode == 64
        assert message in result.stderr.decode()


def test_a_run_on_another_runs_base_reads_only_the_release_inputs(
    tmp_path: Path,
) -> None:
    """A release on another run's base builds no base, so the input check
    reads and hashes only the release's own inputs."""
    run = _accepted_base_run(tmp_path / "earlier")
    rows = "\ninput_rows\necho ---\nbase_input_rows\n"
    (tmp_path / "own").mkdir()
    (tmp_path / "reused").mkdir()
    own = run_driver_settings(tmp_path / "own", {}, rows)
    reused = run_driver_settings(tmp_path / "reused", {"BASE_FROM_RUN": str(run)}, rows)
    assert own.returncode == 0, own.stderr.decode()
    assert reused.returncode == 0, reused.stderr.decode()

    def names(text: str) -> list[str]:
        return [line.split("|")[0] for line in text.splitlines() if line]

    own_rows, base_rows = own.stdout.decode().split("---\n")
    reused_rows, _ = reused.stdout.decode().split("---\n")
    base = names(base_rows)
    assert {"asec_2025_h5", "base_ledger_facts", "block_ladder_npz"} <= set(base)
    assert names(own_rows)[: len(base)] == base
    assert names(reused_rows) == names(own_rows)[len(base) :]
    assert {"release_ledger_facts", "ssi_take_up_prior_basis"} <= set(
        names(reused_rows)
    )


def _base_section(
    tmp_path: Path, *, base_from_run: Path, run: Path
) -> subprocess.CompletedProcess[str]:
    """Run the driver's base section, from the base paths to the base
    preflight, on a run that builds on ``base_from_run``'s base."""

    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    start = source.index("BASE_CKPT=$RUN/base-checkpoints\n")
    end = source.index("PF_COMMON=(")
    run_root = run.parent
    run.mkdir(parents=True, exist_ok=True)
    (run / "base-checkpoints").mkdir(exist_ok=True)
    (run / "base-checkpoints" / "stage.frame.h5").write_text("this run's own")
    settings = {
        "RUN_ROOT": str(run_root),
        "RUN": str(run),
        "BASE_FROM_RUN": str(base_from_run),
        "PRUNE_BASE_CHECKPOINTS": "1",
        "LOG": str(run_root / "route_a.log"),
    }
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += "stage_done() { echo STAGE_DONE_CALLED; return 1; }\n"
    script += "run_stage() { echo BASE_STAGE_RAN; }\n"
    script += helpers + source[start:end]
    script += 'echo "BASE_H5=$BASE_H5"\necho "BASE_SHA=$BASE_SHA"\n'
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=30
    )


def test_a_run_on_another_runs_base_builds_none_and_checks_its_digest(
    tmp_path: Path,
) -> None:
    """Run, not read: no base stage runs, the release reads the earlier run's
    base, which must still hash to the digest that run recorded, and nothing
    is pruned."""
    payload = b"fixture base\n"
    earlier = _accepted_base_run(tmp_path / "earlier", payload=payload)
    run = tmp_path / "sparse-root" / "run-fedcba987654"
    result = _base_section(tmp_path, base_from_run=earlier, run=run)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "BASE_STAGE_RAN" not in result.stdout
    assert "STAGE_DONE_CALLED" not in result.stdout
    base = earlier / "base-out" / "base_populace_us_2024_puf_support.h5"
    digest = hashlib.sha256(payload).hexdigest()
    assert f"BASE_H5={base}" in result.stdout
    assert f"BASE_SHA={digest}" in result.stdout
    assert "none built; the release builds on the accepted base of" in result.stdout
    assert (run / "base.sha256").read_text().startswith(digest)
    # PRUNE_BASE_CHECKPOINTS=1 prunes nothing on a run that built no base.
    assert (run / "base-checkpoints" / "stage.frame.h5").is_file()
    assert base.read_bytes() == payload

    moved = _accepted_base_run(tmp_path / "moved", payload=payload, recorded="0" * 64)
    refused = _base_section(
        tmp_path, base_from_run=moved, run=tmp_path / "other-root" / "run-fedcba987654"
    )
    assert refused.returncode == 1
    assert f"not the {'0' * 64} that {moved}/base.sha256 recorded" in refused.stdout
    assert (tmp_path / "other-root" / "ROUTE_A_FAILED").is_file()

    own = _base_section(tmp_path, base_from_run=earlier, run=earlier)
    assert own.returncode == 1
    assert "BASE_FROM_RUN is this run's own directory" in own.stdout


def _seed_target_frame(
    tmp_path: Path, *, base_from_run: Path, pending: str = "1"
) -> tuple[subprocess.CompletedProcess[str], Path]:
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    start = source.index("# A release on BASE_FROM_RUN's base starts from")
    end = source.index("# --- 6a. The release's gates")
    run_root = tmp_path / "sparse-root"
    rel_ckpt = run_root / "run-fedcba987654" / "release-checkpoints"
    run_root.mkdir(parents=True, exist_ok=True)
    settings = {
        "RUN_ROOT": str(run_root),
        "RELEASE_PENDING": pending,
        "BASE_FROM_RUN": str(base_from_run),
        "REL_CKPT": str(rel_ckpt),
        "LOG": str(run_root / "route_a.log"),
    }
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += helpers + source[start:end]
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=30
    )
    return result, rel_ckpt / "target_frame_checkpoint.h5"


def test_a_run_on_another_runs_base_starts_from_its_target_frame(
    tmp_path: Path,
) -> None:
    """Run, not read: the earlier run's compiled target frame is linked into
    this run's checkpoint root before the release starts, once, and the
    earlier run's file is never written."""
    earlier = _accepted_base_run(tmp_path / "earlier")
    frame = earlier / "release-checkpoints" / "target_frame_checkpoint.h5"
    frame.parent.mkdir()
    frame.write_bytes(b"compiled targets\n")

    seeded, path = _seed_target_frame(tmp_path / "a", base_from_run=earlier)
    assert seeded.returncode == 0, seeded.stdout + seeded.stderr
    assert path.read_bytes() == b"compiled targets\n"
    assert os.path.samefile(path, frame)
    assert "linked the target frame" in seeded.stdout

    # A frame already in place (this run's own, or the link) is kept.
    path.unlink()
    path.write_bytes(b"this run's frame\n")
    again, _ = _seed_target_frame(tmp_path / "a", base_from_run=earlier)
    assert again.returncode == 0, again.stdout + again.stderr
    assert path.read_bytes() == b"this run's frame\n"
    assert frame.read_bytes() == b"compiled targets\n"

    accepted, untouched = _seed_target_frame(
        tmp_path / "b", base_from_run=earlier, pending="0"
    )
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr
    assert not untouched.exists()

    bare = _accepted_base_run(tmp_path / "bare")
    absent, nothing = _seed_target_frame(tmp_path / "c", base_from_run=bare)
    assert absent.returncode == 0, absent.stdout + absent.stderr
    assert not nothing.exists()
    assert "the release compiles its targets" in absent.stdout


def test_the_hand_off_names_the_run_whose_base_the_build_used(
    tmp_path: Path,
) -> None:
    earlier = str(tmp_path / "earlier" / "run-123456789abc")
    reused, root, _ = _release_stages(tmp_path / "a", base_from_run=earlier)
    assert reused.returncode == 0, reused.stdout + reused.stderr
    assert _done_file(root)["base_from_run"] == earlier
    own, root, _ = _release_stages(tmp_path / "b")
    assert own.returncode == 0, own.stdout + own.stderr
    assert _done_file(root)["base_from_run"] is None
    skipped, root, _ = _release_stages(
        tmp_path / "c", build_mode="skip", base_from_run=earlier
    )
    assert skipped.returncode == 3, skipped.stdout + skipped.stderr
    assert (
        json.loads((root / "ROUTE_A_BUILT.json").read_text())["base_from_run"]
        == earlier
    )


def test_the_sparse_release_flags_are_declared_and_pass_the_release_args_check() -> (
    None
):
    """The release tool declares the options the sparse release passes, and
    RELEASE_EXTRA_ARGS may still carry the two optional ones, which the
    dense release passes and the sparse settings replace."""
    checker = _flag_checker()
    source = (
        _TEST_PATHS.repository / "tools" / "build_us_fiscal_refresh_release.py"
    ).read_text(encoding="utf-8")
    flags = [
        "--l0-target-records",
        "--max-weight-ratio",
        "--target-loss-multiplier",
    ]
    assert not checker.missing_flags(source, flags)
    result = _run_functions(
        ["refuse_bad_release_args"],
        {
            "RELEASE_EXTRA_ARGS": "--target-surface national_state "
            "--max-weight-ratio 10 --target-loss-multiplier a@2024=4",
            "DENSE_RELEASE_D122": "0",
        },
        "refuse_bad_release_args\necho ACCEPTED_ARGS\n",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ACCEPTED_ARGS" in result.stdout


# ---------------------------------------------------------------------------
# The sparse national build in every run (tracker task 3.1 · 5): after its
# dense release, a run that builds makes a sparse build of SPARSE_HOUSEHOLDS
# households on the same base and compiled targets, and certifies that one.
# ---------------------------------------------------------------------------

#: A row name of the US calibration diagnostics, as a loss weight names it.
_INCOME_TAX_ROW = (
    "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024"
)
#: The dense build's calibration diagnostics, whose row names the sparse
#: build's per-target loss weights are checked against.
_DENSE_DIAGNOSTICS = {
    "build/calibration_diagnostics.json": json.dumps(
        {"targets": [{"name": _INCOME_TAX_ROW}, {"name": "b@2024"}]}
    )
}


def _option(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_every_run_makes_the_sparse_build_after_the_dense_one(
    tmp_path: Path,
) -> None:
    """Run, not read: once the dense release is accepted, the run dry-runs
    and builds a sparse release of SPARSE_HOUSEHOLDS households: the dense
    release's command without --dense-default-dataset, with
    --l0-target-records, under a build ID, --out and --checkpoint-root of its
    own. From then on the run names the sparse build, which it goes on to
    certify, and keeps the dense build's values for the hand-offs. A --sample
    run stops before the sparse stages."""
    result, root = _after_the_dense_release(
        tmp_path / "a", dry_run="1", after=_BUILD_VALUES
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REACHED_THE_CERTIFY_STAGE" in result.stdout
    run = root / "run-abc"
    assert _stages(root) == [
        "configured sparse-release",
        "configured sparse-release-dry-run",
        "ran sparse-release-dry-run",
        "ran sparse-release",
    ]
    dense = _recorded_argv(root, "release")
    sparse = _recorded_argv(root, "sparse-release")
    rid = _option(sparse, "--release-id")
    assert rid != _DENSE_RID
    assert rid.startswith("populace-us-2024-bbbbbbb-cccccccccccc-")
    out = run / "sparse-57240-out" / rid
    assert _option(sparse, "--out") == str(out)
    assert _option(sparse, "--checkpoint-root") == str(run / "sparse-57240-checkpoints")
    # Everything else is the dense release's command: its base, inputs and
    # arguments, without --dense-default-dataset and with the household count.
    seed = dense.index("--seed")
    for name in ("--out", "--release-id", "--checkpoint-root"):
        assert dense.index(name) < seed
    replaced = {"--out", "--release-id", "--checkpoint-root"}

    def fixed(argv: list[str]) -> list[str]:
        kept = []
        for index, token in enumerate(argv):
            if token in replaced or (index and argv[index - 1] in replaced):
                continue
            kept.append(token)
        return kept

    dense_extras = dense[seed + 2 :]
    assert dense_extras == _DENSE_EXTRA_ARGS.split()
    assert (
        fixed(sparse)[: fixed(sparse).index("--seed") + 2]
        == fixed(dense)[: fixed(dense).index("--seed") + 2]
    )
    assert sparse[sparse.index("--seed") + 2 :] == [
        "--maximum-microsim-batch-size",
        "2000",
        "--target-surface",
        "national_state",
        "--max-weight-ratio",
        "7",
        "--l0-target-records",
        "57240",
    ]
    # The sparse dry run checks the sparse release's config.
    dry = _recorded_argv(root, "sparse-release-dry-run")
    assert dry[-4:] == [
        "--release-config",
        str(run / "sparse-release-config.json"),
        "--json-out",
        str(run / "sparse-release-dry-run.json"),
    ]
    values = _build_values(result)
    assert values["RID"] == rid
    assert values["REL_OUT"] == str(out)
    assert values["REL_DIR"] == f"{out}/releases/microcosm-us-2024-national"
    assert values["SPARSE_BUILT_HOUSEHOLDS"] == "57240"
    assert values["SPARSE_DRY_RUN"].startswith("returncode=0")
    assert values["DENSE_RID"] == _DENSE_RID
    assert values["DENSE_REL_OUT"] == str(run / "release-out" / _DENSE_RID)
    assert values["DENSE_BUILD_FAILED_GATES"] == "0"
    assert values["DENSE_DRY_RUN"] == "not run"

    # The sparse settings take the place of the dense release's weight cap
    # and per-target loss weights, sorted, once their names are rows of the
    # dense build's calibration diagnostics.
    weighted, root = _after_the_dense_release(
        tmp_path / "b",
        ratio="10",
        multipliers=f"b@2024=2 {_INCOME_TAX_ROW}=4",
        dense_files=_DENSE_DIAGNOSTICS,
    )
    assert weighted.returncode == 0, weighted.stdout + weighted.stderr
    sparse = _recorded_argv(root, "sparse-release")
    assert sparse[sparse.index("--seed") + 2 :] == [
        "--maximum-microsim-batch-size",
        "2000",
        "--target-surface",
        "national_state",
        "--l0-target-records",
        "57240",
        "--max-weight-ratio",
        "10",
        "--target-loss-multiplier",
        "b@2024=2",
        "--target-loss-multiplier",
        f"{_INCOME_TAX_ROW}=4",
    ]
    # A name that is no row of the dense build's diagnostics stops the run
    # before any sparse stage.
    unknown, root = _after_the_dense_release(
        tmp_path / "c",
        multipliers="b@2024=2 zzz@2024=4",
        dense_files=_DENSE_DIAGNOSTICS,
    )
    assert unknown.returncode == 1, unknown.stdout + unknown.stderr
    assert "no target of the dense build is named zzz@2024" in unknown.stdout
    assert _stages(root) == []

    # STOP_BEFORE_RELEASE=1 stops before the sparse release as before the
    # dense one, after its dry run.
    stopped, root = _after_the_dense_release(
        tmp_path / "d", dry_run="1", stop_before_release="1"
    )
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    assert _stages(root) == [
        "configured sparse-release",
        "configured sparse-release-dry-run",
        "ran sparse-release-dry-run",
    ]
    assert "STOP_BEFORE_RELEASE=1: stopped before the sparse release" in (
        stopped.stdout
    )
    assert (root / "run-abc" / "sparse-release.STOPPED").is_file()
    assert "REACHED_THE_CERTIFY_STAGE" not in stopped.stdout
    resumed, _ = _after_the_dense_release(tmp_path / "d", dry_run="1")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert _stages(root)[-1] == "ran sparse-release"
    assert not (root / "run-abc" / "sparse-release.STOPPED").exists()

    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    dense_stage = 'run_stage release "0 $BUILT_FAILED_GATES_RC"'
    sample_stop = 'log "ROUTE A SAMPLED: build $RID'
    sparse_stage = 'run_stage sparse-release "0 $BUILT_FAILED_GATES_RC"'
    assert sparse_stage in source
    assert (
        source.index(dense_stage)
        < source.index(sample_stop)
        < source.index(sparse_stage)
        < source.index("run_stage certify 0")
    )
    # The commit check holds the release tool to the option it passes.
    flags = run_driver_settings(tmp_path, {}, '\necho "$RELEASE_FLAGS"\n')
    assert flags.returncode == 0, flags.stderr.decode()
    assert "--l0-target-records" in flags.stdout.decode().split()


def test_the_sparse_build_reuses_the_dense_release_target_frame(
    tmp_path: Path,
) -> None:
    """Run, not read: the sparse release builds on the dense release's base,
    and the dense release's compiled target frame is linked into the sparse
    release's checkpoint root before its stages start, so it reuses the
    compiled targets when their identity matches; the dense file is never
    written. A frame already there is kept."""
    frame = tmp_path / "a" / "run-root" / "run-abc" / "release-checkpoints"
    frame.mkdir(parents=True)
    frame = frame / "target_frame_checkpoint.h5"
    frame.write_bytes(b"compiled targets\n")
    result, root = _after_the_dense_release(tmp_path / "a", dry_run="1")
    assert result.returncode == 0, result.stdout + result.stderr
    run = root / "run-abc"
    linked = run / "sparse-57240-checkpoints" / "target_frame_checkpoint.h5"
    assert os.path.samefile(linked, frame)
    assert frame.read_bytes() == b"compiled targets\n"
    assert f"sparse release checkpoint: linked the target frame {frame}" in (
        result.stdout
    )
    # Linked before the sparse stages start, its dry run included.
    log = (root / "route_a.log").read_text()
    assert log.index("linked the target frame") < log.index("sparse-release-dry-run")
    sparse = _recorded_argv(root, "sparse-release")
    dense = _recorded_argv(root, "release")
    assert _option(sparse, "--checkpoint-root") == str(linked.parent)
    for name in ("--base-h5", "--ledger-facts", "--ssi-take-up-prior-weight-basis"):
        assert _option(sparse, name) == _option(dense, name)

    kept_frame = tmp_path / "b" / "run-root" / "run-abc" / "sparse-57240-checkpoints"
    kept_frame.mkdir(parents=True)
    (kept_frame / "target_frame_checkpoint.h5").write_bytes(b"this build's own\n")
    dense_frame = tmp_path / "b" / "run-root" / "run-abc" / "release-checkpoints"
    dense_frame.mkdir()
    (dense_frame / "target_frame_checkpoint.h5").write_bytes(b"compiled targets\n")
    kept, _ = _after_the_dense_release(tmp_path / "b")
    assert kept.returncode == 0, kept.stdout + kept.stderr
    assert (kept_frame / "target_frame_checkpoint.h5").read_bytes() == (
        b"this build's own\n"
    )

    absent, root = _after_the_dense_release(tmp_path / "c")
    assert absent.returncode == 0, absent.stdout + absent.stderr
    assert "the sparse release compiles its targets" in absent.stdout
    assert not (
        root / "run-abc" / "sparse-57240-checkpoints" / "target_frame_checkpoint.h5"
    ).exists()
    assert "ran sparse-release" in _stages(root)


def test_certification_certifies_the_sparse_build(tmp_path: Path) -> None:
    """Run, not read: certification, its preflight and the hand-off read the
    sparse build, whose release stage decides whether it is certified in
    report mode; the dense build is named beside it, not certified."""
    result, root = _after_the_dense_release(
        tmp_path / "a",
        after=(
            'echo "REL_OUT=$REL_OUT"\necho "REL_DIR=$REL_DIR"\n'
            'certify_command\nprintf "CERTIFY %s\\n" "${CERTIFY_ARGV[*]}"\n'
        ),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REACHED_THE_CERTIFY_STAGE" in result.stdout
    rid = _option(_recorded_argv(root, "sparse-release"), "--release-id")
    out = root / "run-abc" / "sparse-57240-out" / rid
    assert f"REL_OUT={out}\n" in result.stdout
    assert f"REL_DIR={out}/releases/microcosm-us-2024-national\n" in result.stdout
    assert (
        "CERTIFY /fixture/with_hf_token.sh /fixture/agent-secret "
        f"/fixture/worktree/.venv/bin/python -B tools/certify_build.py {out}\n"
    ) in result.stdout

    # A dense build that failed its release gates does not stop the sparse
    # build's certification, which enforces its checks; a sparse build that
    # failed them is certified in report mode.
    dense_failed, root = _after_the_dense_release(
        tmp_path / "b",
        dense_returncode=3,
        after='certify_command\nprintf "CERTIFY %s\\n" "${CERTIFY_ARGV[*]}"\n',
    )
    assert dense_failed.returncode == 0, dense_failed.stdout + dense_failed.stderr
    assert "REACHED_THE_CERTIFY_STAGE" in dense_failed.stdout
    assert "ran sparse-release" in _stages(root)
    assert "--checks report" not in dense_failed.stdout
    sparse_failed, failed_root = _after_the_dense_release(
        tmp_path / "c",
        sparse_returncode=3,
        after='certify_command\nprintf "CERTIFY %s\\n" "${CERTIFY_ARGV[*]}"\n',
    )
    assert sparse_failed.returncode == 0, sparse_failed.stdout + sparse_failed.stderr
    assert "REACHED_THE_CERTIFY_STAGE" in sparse_failed.stdout
    failed_out = _option(_recorded_argv(failed_root, "sparse-release"), "--out")
    assert f"tools/certify_build.py {failed_out} --checks report\n" in (
        sparse_failed.stdout
    )

    # The hand-off names the certified sparse build, then the dense one.
    dense_out = tmp_path / "d" / "dense-out"
    done, root, _ = _release_stages(
        tmp_path / "d",
        sparse={
            "SPARSE_BUILT_HOUSEHOLDS": "57240",
            "SPARSE_KEPT_HOUSEHOLDS": "57198",
            "SPARSE_SIZE": "57240 households asked for, 57198 kept",
            "DENSE_RID": _DENSE_RID,
            "DENSE_REL_OUT": str(dense_out),
            "DENSE_BUILD_FAILED_GATES": "1",
            "DENSE_DRY_RUN": "returncode=2 2026-12-27 10:00:00",
        },
    )
    assert done.returncode == 0, done.stdout + done.stderr
    hand_off = json.loads((root / "ROUTE_A_DONE.json").read_text())
    assert hand_off["release_build"] == "sparse"
    assert hand_off["sparse_households"] == 57240
    assert hand_off["sparse_households_kept"] == 57198
    assert hand_off["release_id"] == _BUILD_ID
    assert hand_off["build"] == _BUILD_ID
    assert hand_off["release_dir"].endswith("/releases/microcosm-us-2024-national")
    # With LOCAL_AREA=0 the dense build's stages do not run (tracker task
    # 3.1 · 9), so they record no result.
    assert hand_off["dense_build"] == {
        "release_id": _DENSE_RID,
        "build_dir": str(dense_out),
        "build_record": f"{dense_out}/build_record.json",
        "release_gates_failed": True,
        "release_dry_run": "returncode=2 2026-12-27 10:00:00",
        "verdict": None,
        "report": None,
        "staged_run_id": None,
        "uploaded": False,
        "made_current": False,
        "not_run": "LOCAL_AREA=0",
    }
    assert "57240 households asked for, 57198 kept" in done.stdout


def test_a_rerun_with_another_household_count_rebuilds_only_the_sparse_build(
    tmp_path: Path,
) -> None:
    """Run, not read: a rerun on the same RUN_ROOT with another
    SPARSE_HOUSEHOLDS, weight cap or per-target loss weights sets the sparse
    build and every stage that read it aside, and builds the sparse release
    again under a new build ID, while the dense build stays accepted. The
    sparse build's files stay on disk; with the same settings nothing runs
    again."""
    first, root = _after_the_dense_release(tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    run = root / "run-abc"
    # The first sparse build was made a day earlier: a build ID names the
    # second it was made in, and the reruns below run in the same one.
    first = _option(_recorded_argv(root, "sparse-release"), "--release-id")
    old = "populace-us-2024-bbbbbbb-cccccccccccc-20261226T120000Z"
    command = run / "sparse-release-sup" / "COMMAND.json"
    command.write_text(command.read_text().replace(first, old))
    (run / "sparse-57240-out" / first).rename(run / "sparse-57240-out" / old)
    old_out = run / "sparse-57240-out" / old
    # The run went on to certify, verify, stage and upload the sparse build,
    # and hand it over.
    for stage in ("certify", "preflight-release", "verify", "stage-bundle", "upload"):
        (run / f"{stage}-sup").mkdir()
        (run / f"{stage}-sup" / "ACCEPTED").write_text("returncode=0\n")
    done_text = json.dumps({"state": "done", "build_commit": "c" * 40})
    (root / "ROUTE_A_DONE.json").write_text(done_text)
    (run / "stages.txt").unlink()

    same, _ = _after_the_dense_release(tmp_path, release_pending="0")
    assert same.returncode == 0, same.stdout + same.stderr
    assert _stages(root) == []
    assert not list(run.glob("*.set-aside-*"))

    other, _ = _after_the_dense_release(
        tmp_path, release_pending="0", households="100000"
    )
    assert other.returncode == 0, other.stdout + other.stderr
    assert _stages(root) == ["configured sparse-release", "ran sparse-release"]
    new = _recorded_argv(root, "sparse-release")
    rid = _option(new, "--release-id")
    assert rid != old
    assert _option(new, "--l0-target-records") == "100000"
    assert _option(new, "--out") == str(run / "sparse-100000-out" / rid)
    for stage in (
        "sparse-release",
        "certify",
        "preflight-release",
        "verify",
        "stage-bundle",
        "upload",
    ):
        [aside] = run.glob(f"{stage}-sup.set-aside-*")
        assert (aside / "ACCEPTED").is_file()
        assert not (run / f"{stage}-sup").exists() or stage == "sparse-release"
    [done] = run.glob("ROUTE_A_DONE.json.set-aside-*")
    assert done.read_text() == done_text
    assert not (root / "ROUTE_A_DONE.json").exists()
    # The earlier sparse build's files, and the dense build, stay.
    assert (old_out / "build_record.json").is_file()
    assert (run / "release-sup" / "ACCEPTED").read_text().startswith("returncode=0")
    assert "ran release" not in _stages(root)

    assert "VERIFIED_INPUTS" not in other.stdout

    # A run whose builds were both accepted hashed no input at its start, so
    # it checks them before it builds the sparse release again.
    (run / "stages.txt").unlink()
    capped, _ = _after_the_dense_release(
        tmp_path,
        certify_only="1",
        release_pending="0",
        households="100000",
        ratio="10",
    )
    assert capped.returncode == 0, capped.stdout + capped.stderr
    assert _stages(root) == ["configured sparse-release", "ran sparse-release"]
    assert _option(_recorded_argv(root, "sparse-release"), "--max-weight-ratio") == "10"
    assert "VERIFIED_INPUTS" in capped.stdout

    # The sparse build takes the dense build's release settings: with other
    # ones than it was built with, the run stops before the sparse release.
    (run / "stages.txt").unlink()
    changed, _ = _after_the_dense_release(
        tmp_path,
        release_pending="0",
        households="200000",
        recorded_dense_extra_args="--target-surface national_state "
        "--dense-default-dataset",
    )
    assert changed.returncode == 1, changed.stdout + changed.stderr
    assert "with other release settings than route_a.env gives now" in (changed.stdout)
    assert "ran sparse-release" not in _stages(root)


def test_the_hand_off_names_the_dry_run_that_checked_the_sparse_build(
    tmp_path: Path,
) -> None:
    """Run, not read: the run records what checked the sparse build's
    settings as its release started, which the build-only hand-off reports. A sparse build made again without a dry
    run (ROUTE_A_DRY_RUN=0) is reported so, not with the dry run an earlier
    sparse build of other settings left on disk."""
    first, root = _after_the_dense_release(tmp_path, dry_run="1", after=_BUILD_VALUES)
    assert first.returncode == 0, first.stdout + first.stderr
    assert _build_values(first)["SPARSE_DRY_RUN"].startswith("returncode=0")
    (root / "run-abc" / "stages.txt").unlink()
    again, _ = _after_the_dense_release(
        tmp_path,
        dry_run="0",
        release_pending="0",
        households="100000",
        after=_BUILD_VALUES,
    )
    assert again.returncode == 0, again.stdout + again.stderr
    assert _stages(root) == ["configured sparse-release", "ran sparse-release"]
    values = _build_values(again)
    assert values["SPARSE_BUILT_HOUSEHOLDS"] == "100000"
    assert values["SPARSE_DRY_RUN"] == "not run (ROUTE_A_DRY_RUN=0)"


def test_the_hand_off_names_how_many_households_the_sparse_build_kept(
    tmp_path: Path,
) -> None:
    """Run, not read: the release tool's search for the household count can
    end elsewhere, so the hand-off and its log report the count asked for
    (sparse_households) beside the count the build record says the H5 holds
    (sparse_households_kept), or none when the record names none; the end
    stages' hand-off writes them (test_certification_certifies_the_sparse_build)."""
    record = {"manifest": {"default_dataset": {"n_exported_households": 57198}}}
    kept, root = _after_the_dense_release(
        tmp_path / "a", sparse_build_record=json.dumps(record), after=_BUILD_VALUES
    )
    assert kept.returncode == 0, kept.stdout + kept.stderr
    values = _build_values(kept)
    assert values["SPARSE_BUILT_HOUSEHOLDS"] == "57240"
    assert values["SPARSE_KEPT_HOUSEHOLDS"] == "57198"
    assert "57240 households asked for, 57198 kept" in kept.stdout

    unnamed, root = _after_the_dense_release(tmp_path / "b", after=_BUILD_VALUES)
    assert unnamed.returncode == 0, unnamed.stdout + unnamed.stderr
    values = _build_values(unnamed)
    assert values["SPARSE_BUILT_HOUSEHOLDS"] == "57240"
    assert values["SPARSE_KEPT_HOUSEHOLDS"] == ""
    assert "57240 households asked for; its build record names no count kept" in (
        unnamed.stdout
    )


def test_a_sparse_build_that_cannot_be_set_aside_stops_the_run(
    tmp_path: Path,
) -> None:
    """Run, not read: when the earlier sparse build cannot be moved aside,
    the run stops before it records the new sparse settings, so the next run
    still finds the earlier build made for other settings, and builds the new
    one once the move works."""
    first, root = _after_the_dense_release(tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    run = root / "run-abc"
    (run / "stages.txt").unlink()
    refusing_move = (
        "mv() {\n"
        '  case "$1" in */sparse-release-sup) echo "mv: refused" >&2; return 1 ;; esac\n'
        '  command mv "$@"\n'
        "}\n"
    )
    stopped, _ = _after_the_dense_release(
        tmp_path, release_pending="0", households="60000", before=refusing_move
    )
    assert stopped.returncode == 1, stopped.stdout + stopped.stderr
    assert "could not set aside" in stopped.stdout
    assert "ran sparse-release" not in _stages(root)
    assert "households=57240 " in (run / "sparse-release.settings").read_text()

    (run / "stages.txt").unlink()
    again, _ = _after_the_dense_release(
        tmp_path, release_pending="0", households="60000"
    )
    assert again.returncode == 0, again.stdout + again.stderr
    assert _stages(root) == ["configured sparse-release", "ran sparse-release"]
    assert _option(_recorded_argv(root, "sparse-release"), "--l0-target-records") == (
        "60000"
    )


def test_a_sparse_build_from_another_dense_build_is_made_again(
    tmp_path: Path,
) -> None:
    """Run, not read: the sparse build is kept only for the dense build it was
    made from, as recorded in sparse-release.settings; with the same sparse
    settings, a sparse build recorded as made from another dense build is set
    aside and made again."""
    first, root = _after_the_dense_release(tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    run = root / "run-abc"
    old = _option(_recorded_argv(root, "sparse-release"), "--release-id")
    settings = run / "sparse-release.settings"
    settings.write_text(
        settings.read_text().replace(
            f"dense_build={_DENSE_RID}", "dense_build=populace-us-2024-another"
        )
    )
    (run / "stages.txt").unlink()
    again, _ = _after_the_dense_release(tmp_path, release_pending="0")
    assert again.returncode == 0, again.stdout + again.stderr
    assert _stages(root) == ["configured sparse-release", "ran sparse-release"]
    [aside] = run.glob("sparse-release-sup.set-aside-*")
    assert old in (aside / "COMMAND.json").read_text()
    assert f"dense_build={_DENSE_RID}\n" in settings.read_text()


def test_a_sparse_release_stops_when_the_dense_builds_inputs_changed(
    tmp_path: Path,
) -> None:
    """Run, not read: the sparse release reads the dense build's inputs, so a
    run whose release inputs digest differs from the one the dense build was
    made with stops before the sparse release, and sets nothing aside."""
    first, root = _after_the_dense_release(tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    run = root / "run-abc"
    (run / "release-inputs.key").write_text("inputs-0\n")
    (run / "stages.txt").unlink()
    changed, _ = _after_the_dense_release(
        tmp_path, release_pending="0", households="100000"
    )
    assert changed.returncode == 1, changed.stdout + changed.stderr
    assert (
        "was built from other release inputs than the sparse release would read now"
        in (changed.stdout)
    )
    assert "ran sparse-release" not in _stages(root)
    assert not list(run.glob("*.set-aside-*"))


def test_a_stop_before_the_sparse_release_keeps_the_earlier_sparse_build(
    tmp_path: Path,
) -> None:
    """Run, not read: a rerun with other sparse settings that stops before
    the sparse release (STOP_BEFORE_RELEASE=1) sets nothing aside, so the
    earlier sparse build, its certification and its hand-off stay accepted,
    and a run with the earlier settings again builds nothing."""
    first, root = _after_the_dense_release(tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    run = root / "run-abc"
    old = _option(_recorded_argv(root, "sparse-release"), "--release-id")
    (run / "certify-sup").mkdir()
    (run / "certify-sup" / "ACCEPTED").write_text("returncode=0\n")
    done_text = json.dumps({"state": "done", "build_commit": "c" * 40})
    (root / "ROUTE_A_DONE.json").write_text(done_text)
    (run / "stages.txt").unlink()

    stopped, _ = _after_the_dense_release(
        tmp_path,
        release_pending="0",
        households="100000",
        stop_before_release="1",
    )
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    assert "STOP_BEFORE_RELEASE=1: stopped before the sparse release" in (
        stopped.stdout
    )
    assert not list(run.glob("*.set-aside-*"))
    assert _option(_recorded_argv(root, "sparse-release"), "--release-id") == old
    assert (run / "certify-sup" / "ACCEPTED").is_file()
    assert (root / "ROUTE_A_DONE.json").read_text() == done_text
    assert "households=57240 " in (run / "sparse-release.settings").read_text()

    (run / "stages.txt").unlink()
    kept, _ = _after_the_dense_release(tmp_path, release_pending="0")
    assert kept.returncode == 0, kept.stdout + kept.stderr
    assert _stages(root) == []
    assert not list(run.glob("*.set-aside-*"))


def test_the_hand_off_names_the_dry_run_that_checked_the_dense_build(
    tmp_path: Path,
) -> None:
    """Run, not read: the dense build in the hand-off is reported with what
    checked its settings as its release started (release-dry-run.result),
    not with a dry run of other settings left on disk."""
    run = tmp_path / "run-root" / "run-abc"
    (run / "release-dry-run-sup").mkdir(parents=True)
    (run / "release-dry-run-sup" / "ACCEPTED").write_text(
        "returncode=0 2026-12-20 12:00:00\n"
    )
    (run / "release-dry-run.result").write_text("not run (ROUTE_A_DRY_RUN=0)\n")
    result, root = _after_the_dense_release(tmp_path, after=_BUILD_VALUES)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _build_values(result)["DENSE_DRY_RUN"] == "not run (ROUTE_A_DRY_RUN=0)"


def test_a_sparse_release_sets_aside_the_stages_another_build_left(
    tmp_path: Path,
) -> None:
    """Run, not read: stages that read a build, left in a run that has no
    sparse build for these settings (a run stopped while it set an earlier
    sparse build aside), read another build than the sparse release makes
    now. The sparse release sets them aside with this run's hand-off files,
    and keeps them on disk, so certification, the preflights, verification,
    staging and the upload run on the sparse build. A hand-off file another commit's run wrote in the same
    RUN_ROOT stays where it is."""
    root = tmp_path / "run-root"
    run = root / "run-abc"
    for stage in (
        "probe-sample",
        "probe",
        "certify",
        "preflight-release",
        "verify",
        "stage-bundle",
        "upload",
    ):
        (run / f"{stage}-sup").mkdir(parents=True)
        (run / f"{stage}-sup" / "ACCEPTED").write_text("returncode=0\n")
    (run / "probe").mkdir()
    done_text = json.dumps({"state": "done", "build_commit": "c" * 40})
    (root / "ROUTE_A_DONE.json").write_text(done_text)
    other_commit = json.dumps({"state": "built", "build_commit": "a" * 40})
    (root / "ROUTE_A_BUILT.json").write_text(other_commit)
    result, root = _after_the_dense_release(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _stages(root) == ["configured sparse-release", "ran sparse-release"]
    for stage in (
        "probe-sample",
        "probe",
        "certify",
        "preflight-release",
        "verify",
        "stage-bundle",
        "upload",
    ):
        assert not (run / f"{stage}-sup").exists()
        [aside] = run.glob(f"{stage}-sup.set-aside-*")
        assert (aside / "ACCEPTED").is_file()
    assert not (run / "probe").exists()
    assert len(list(run.glob("probe.set-aside-*"))) == 1
    assert not (root / "ROUTE_A_DONE.json").exists()
    [done] = run.glob("ROUTE_A_DONE.json.set-aside-*")
    assert done.read_text() == done_text
    assert (root / "ROUTE_A_BUILT.json").read_text() == other_commit
    assert not list(run.glob("ROUTE_A_BUILT.json.set-aside-*"))
    assert "REACHED_THE_CERTIFY_STAGE" in result.stdout


@pytest.mark.parametrize(
    ("overrides", "arguments", "message"),
    [
        ({"SPARSE_HOUSEHOLDS": ""}, (), "set SPARSE_HOUSEHOLDS"),
        ({"SPARSE_HOUSEHOLDS": ""}, ("--rebuild",), "set SPARSE_HOUSEHOLDS"),
        ({"SPARSE_HOUSEHOLDS": ""}, ("--resolve",), "set SPARSE_HOUSEHOLDS"),
        ({"SPARSE_HOUSEHOLDS": "0"}, (), "a whole number of households above 0"),
        ({"SPARSE_HOUSEHOLDS": "57k"}, (), "a whole number of households above 0"),
        ({"SPARSE_HOUSEHOLDS": "-5"}, (), "a whole number of households above 0"),
        ({"SPARSE_HOUSEHOLDS": "1.5"}, (), "a whole number of households above 0"),
        ({"SPARSE_HOUSEHOLDS": "057240"}, (), "a whole number of households above 0"),
        ({"SPARSE_MAX_WEIGHT_RATIO": "1"}, (), "must be a number above 1"),
        ({"SPARSE_MAX_WEIGHT_RATIO": "10x"}, (), "must be a number above 1"),
        (
            {"SPARSE_TARGET_LOSS_MULTIPLIERS": "b@2024"},
            (),
            "is not NAME@PERIOD=MULTIPLIER with a positive multiplier",
        ),
        (
            {"SPARSE_TARGET_LOSS_MULTIPLIERS": "b=4"},
            (),
            "is not NAME@PERIOD=MULTIPLIER with a positive multiplier",
        ),
        (
            {"SPARSE_TARGET_LOSS_MULTIPLIERS": "b@2024=0"},
            (),
            "is not NAME@PERIOD=MULTIPLIER with a positive multiplier",
        ),
        (
            {"SPARSE_TARGET_LOSS_MULTIPLIERS": "b@2024=2 b@2024=3"},
            (),
            "'b@2024' is named twice",
        ),
        ({"SPARSE_CUT_HOUSEHOLDS": "57240"}, (), "SPARSE_CUT_HOUSEHOLDS is retired"),
        (
            {"SPARSE_CUT_FROM_RUN": "/runs/run-abc"},
            (),
            "SPARSE_CUT_FROM_RUN is retired",
        ),
        (
            {"SPARSE_CUT_MAX_WEIGHT_RATIO": "10"},
            (),
            "SPARSE_CUT_MAX_WEIGHT_RATIO is retired",
        ),
        (
            {"SPARSE_CUT_TARGET_LOSS_MULTIPLIERS": "b@2024=2"},
            (),
            "SPARSE_CUT_TARGET_LOSS_MULTIPLIERS is retired",
        ),
        ({"SPARSE_CUT_RUN_ROOT": "/runs/sparse"}, (), "SPARSE_CUT_RUN_ROOT is retired"),
        # The first release is the dense build, of every household: a
        # household count in its arguments would make it a sparse one.
        (
            {
                "RELEASE_EXTRA_ARGS": "--target-surface national_state --l0-target-records 40000"
            },
            (),
            "RELEASE_EXTRA_ARGS may not carry --l0-target-records",
        ),
        (
            {"RELEASE_EXTRA_ARGS": "--l0-target-records=40000"},
            (),
            "RELEASE_EXTRA_ARGS may not carry --l0-target-records",
        ),
    ],
)
def test_sparse_households_is_required(
    tmp_path: Path, overrides: dict[str, str], arguments: tuple[str, ...], message: str
) -> None:
    """A run that builds needs SPARSE_HOUSEHOLDS, a whole number of households
    above 0, and refuses a sparse setting it cannot use, or one that
    tools/route_a/sparse_cut.sh read, before any stage."""
    result = run_driver_settings(
        tmp_path, overrides, "\necho SETTINGS_READ\n", arguments
    )
    assert result.returncode == 64, result.stdout.decode() + result.stderr.decode()
    assert message in result.stderr.decode()
    assert b"SETTINGS_READ" not in result.stdout
    if "is retired" in message:
        assert "tools/route_a/sparse_cut.sh" in result.stderr.decode()


@pytest.mark.parametrize(
    ("overrides", "arguments"),
    [
        ({}, ()),
        ({"SPARSE_MAX_WEIGHT_RATIO": "10", "SPARSE_HOUSEHOLDS": "100000"}, ()),
        # A run that builds no sparse build needs no household count.
        ({"SPARSE_HOUSEHOLDS": ""}, ("--probe",)),
        (
            {
                "SPARSE_HOUSEHOLDS": "",
                "SAMPLE_BASE_H5": "/fixture/base.h5",
                "SAMPLE_BASE_SHA": "a" * 64,
            },
            ("--sample",),
        ),
    ],
)
def test_a_run_reads_the_sparse_settings_it_needs(
    tmp_path: Path, overrides: dict[str, str], arguments: tuple[str, ...]
) -> None:
    result = run_driver_settings(
        tmp_path,
        overrides,
        '\necho "SETTINGS_READ $SPARSE_TARGET_LOSS_MULTIPLIERS"\n',
        arguments,
    )
    assert result.returncode == 0, result.stderr.decode()
    assert b"SETTINGS_READ" in result.stdout


def test_the_sparse_loss_weights_are_sorted_once_read(tmp_path: Path) -> None:
    result = run_driver_settings(
        tmp_path,
        {"SPARSE_TARGET_LOSS_MULTIPLIERS": f" {_INCOME_TAX_ROW}=4   b@2024=2 "},
        '\necho "WEIGHTS=$SPARSE_TARGET_LOSS_MULTIPLIERS"\n',
    )
    assert result.returncode == 0, result.stderr.decode()
    assert f"WEIGHTS=b@2024=2 {_INCOME_TAX_ROW}=4\n" in result.stdout.decode()


@pytest.mark.parametrize(
    ("ratio", "multipliers", "read_as"),
    [
        ("10", "b@2024=2", "max_weight_ratio=10 target_loss_multipliers=b@2024=2"),
        (
            "10.0",
            "b@2024=2.0",
            "max_weight_ratio=10 target_loss_multipliers=b@2024=2",
        ),
        (
            "010.50",
            f"b@2024=02.250 {_INCOME_TAX_ROW}=4.00",
            "max_weight_ratio=10.5 target_loss_multipliers="
            f"b@2024=2.25 {_INCOME_TAX_ROW}=4",
        ),
    ],
)
def test_the_sparse_settings_are_compared_as_numbers(
    tmp_path: Path, ratio: str, multipliers: str, read_as: str
) -> None:
    """The sparse settings a sparse build was made with are compared as
    numbers: each number is read in its plain form, which sparse_settings
    records, so 10 and 10.0 are the same weight cap and a rerun keeps the
    sparse build made with either (the coordinator's answer to Vahid's review
    of #2412)."""
    result = run_driver_settings(
        tmp_path,
        {
            "SPARSE_MAX_WEIGHT_RATIO": ratio,
            "SPARSE_TARGET_LOSS_MULTIPLIERS": multipliers,
        },
        '\necho "KEY=max_weight_ratio=$SPARSE_MAX_WEIGHT_RATIO '
        'target_loss_multipliers=$SPARSE_TARGET_LOSS_MULTIPLIERS"\n',
    )
    assert result.returncode == 0, result.stderr.decode()
    assert f"KEY={read_as}\n" in result.stdout.decode()


def test_the_readme_documents_the_sparse_build_and_another_runs_base() -> None:
    readme = " ".join((ROUTE_A_TOOLS / "README.md").read_text(encoding="utf-8").split())
    assert "## Building on another run's base" in readme
    assert "## The sparse national build" in readme
    for setting in (
        "SPARSE_HOUSEHOLDS",
        "SPARSE_MAX_WEIGHT_RATIO",
        "SPARSE_TARGET_LOSS_MULTIPLIERS",
    ):
        assert f"`{setting}`" in readme
    assert "BASE_FROM_RUN" in readme
    example = (ROUTE_A_TOOLS / "route_a.env.example").read_text(encoding="utf-8")
    assert ': "${SPARSE_HOUSEHOLDS:=' in example


# ---------------------------------------------------------------------------
# ROUTE_A_CHECKS: how the base's and the release's checks run (the tools'
# --checks option), and the release dry run and preflights around them.
# ---------------------------------------------------------------------------

_CHECKS_MODES = ["enforce", "report", "skip"]


def _driver_base_command(tmp_path: Path, overrides: dict[str, str]) -> list[str]:
    """The base stage's command (section 4 of route_a.sh), as bash expands it
    after the driver's settings part, with ``overrides`` as settings."""

    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    match = re.search(r'(?ms)^  write_config base .*?--out "\$BASE_OUT"$', source)
    assert match is not None, "route_a.sh has no base write_config"
    commands = "\n".join(
        [
            "",
            # write_config takes six settings and '--', then the command.
            "write_config() { shift 7; printf '%s\\0' \"$@\"; }",
            "PY=/fixture/worktree/.venv/bin/python",
            "W=/fixture/worktree",
            "BASE_CKPT=/fixture/run/base-checkpoints",
            "BASE_OUT=/fixture/run/base-out",
            "base_disk=26",
            "BUILD_ENV='{}'",
            "base_location_args",
            match.group(0),
            "",
        ]
    )
    result = run_driver_settings(tmp_path, overrides, commands)
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode().rstrip("\0").split("\0")


@pytest.mark.parametrize("checks", [None, *_CHECKS_MODES])
def test_route_a_passes_checks_only_when_not_enforce(
    tmp_path: Path, checks: str | None
) -> None:
    """ROUTE_A_CHECKS, enforce when unset, reaches the base and the release as
    --checks <mode> only when it is not enforce, so an enforcing run's
    commands are those of a run before the setting existed. The commit check
    requires the build commit's base and release tools to declare --checks
    whatever the mode, and the preflight commit's preflight tool only when
    the preflights get it, at report."""
    overrides = {} if checks is None else {"ROUTE_A_CHECKS": checks}
    mode = checks or "enforce"
    passed = [] if mode == "enforce" else ["--checks", mode]

    base = _driver_base_command(tmp_path, overrides)
    assert base.count("--checks") == len(passed) // 2
    # On a line of its own, just before --out, the base command's last flag.
    out = base.index("--out")
    assert base[out:] == ["--out", "/fixture/run/base-out"]
    assert base[out - len(passed) : out] == passed

    release = _release_argv("1", checks=checks)
    assert release.count("--checks") == len(passed) // 2
    if passed:
        given = release.index("--checks")
        assert release[given : given + 2] == passed
        # Before --seed, where it has always been: a rerun keeps an accepted
        # build only while its recorded command is the one the driver gives.
        assert given < release.index("--seed")

    flags = run_driver_settings(
        tmp_path,
        overrides,
        '\nprintf "%s\\n" "$BASE_FLAGS" "$RELEASE_FLAGS" "$PREFLIGHT_FLAGS"\n',
    )
    assert flags.returncode == 0, flags.stderr.decode()
    base_flags, release_flags, preflight_flags = (
        line.split() for line in flags.stdout.decode().splitlines()
    )
    assert "--checks" in base_flags
    assert "--checks" in release_flags
    assert "--qrf-tail-concentration-exclusions" not in release_flags
    assert ("--checks" in preflight_flags) is (mode == "report")


@pytest.mark.parametrize("value", ["Report", "relaxed", "enforce ", "0"])
def test_an_unknown_checks_mode_is_refused(tmp_path: Path, value: str) -> None:
    result = run_driver_settings(tmp_path, {"ROUTE_A_CHECKS": value}, "\nexit 0\n")
    assert result.returncode == 64
    assert "ROUTE_A_CHECKS must be enforce, report or skip" in result.stderr.decode()


@pytest.mark.parametrize("location_rule", ["legacy", "block_v1"])
def test_every_base_flag_is_declared(tmp_path: Path, location_rule: str) -> None:
    """Every flag the commit check requires of the base tool is declared by
    this checkout's base tool, as the check reads it (a quoted flag in the
    source)."""
    result = run_driver_settings(
        tmp_path, {"LOCATION_RULE": location_rule}, '\nprintf "%s" "$BASE_FLAGS"\n'
    )
    assert result.returncode == 0, result.stderr.decode()
    source = (ROUTE_A_TOOLS.parent / "build_us_puf_support_base.py").read_text(
        encoding="utf-8"
    )
    flags = result.stdout.decode().split()
    assert flags
    assert [flag for flag in flags if f'"{flag}"' not in source] == []


def _release_start(
    tmp_path: Path, *, checks: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the driver's release stage start on a pending release, with a
    run_stage that only records that it ran, over a dry run an earlier attempt
    accepted with exit 2."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    start = source.index('rm -f "$RUN/release.STOPPED"\n')
    end = source.index("RID=$(accepted_release_id)")
    run = tmp_path / "run-root" / "run-abc"
    (run / "release-dry-run-sup").mkdir(parents=True)
    (run / "release-dry-run-sup" / "ACCEPTED").write_text(
        "returncode=2 2026-12-03 19:00:00\n"
    )
    settings = {
        "RUN": str(run),
        "RUN_ROOT": str(run.parent),
        "LOG": str(run.parent / "route_a.log"),
        "RELEASE_PENDING": "1",
        "ROUTE_A_DRY_RUN": "1",
        "ROUTE_A_BUILD_CHECKS": checks,
        "BUILT_FAILED_GATES_RC": "3",
    }
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += helpers + 'run_stage() { echo "ran $1"; }\n'
    script += _function("stage_done") + "\n" + source[start:end]
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=30
    )
    return result, run


def _preflight_sections(
    tmp_path: Path, *, checks: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the driver's two preflight sections, on the base and
    on the certified build, with stages that record their command and the
    exit codes they accept."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    on_base = source[
        source.index("# --- 5. Release-gate preflight on the fresh base") : (
            source.index("# --- 6. Release tool")
        )
    ]
    on_build = source[
        source.index("# --- 7. Release-gate preflight against the built release") : (
            source.index("# --- 8. Verification")
        )
    ]
    run_root = tmp_path / "run-root"
    run = run_root / "run-abc"
    run.mkdir(parents=True)
    settings = {
        "MODE": "run",
        "ROUTE_A_BUILD_CHECKS": checks,
        "PREFLIGHT_NEW_LINEAGE_ARGS": "--new-lineage",
        "RUN_ROOT": str(run_root),
        "RUN": str(run),
        "LOG": str(run_root / "route_a.log"),
        "PW": "/fixture/preflight-worktree",
        "PF_ENV": "{}",
        "BASE_H5": "/fixture/base.h5",
        "FEED": "/fixture/feed.jsonl",
        "FEED_SHA": "a" * 64,
        "EXPORT_MASS_REF_RECORD": str(run_root / "reference" / "absent.json"),
        "REL_DIR": "/fixture/release-out/releases/microcosm-us-2024-national",
    }
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += helpers + "NOSECRETS=(/usr/bin/env -u HF_TOKEN)\n"
    script += "stage_done() { return 1; }\n"
    script += (
        "write_config() { local name=$1; shift 7; "
        'printf "%s\\0" "$@" > "$RUN/$name.argv"; }\n'
    )
    script += (
        'run_stage() { mkdir -p "$RUN/$1-sup"; '
        'echo "returncode=0 fixture" > "$RUN/$1-sup/ACCEPTED"; '
        'echo "STAGE $1 accepts $2"; }\n'
    )
    script += on_base + on_build + 'echo "PF_BLOCKED=$PF_BLOCKED"\n'
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=30
    )
    return result, run


@pytest.mark.parametrize("checks", _CHECKS_MODES)
def test_route_a_runs_the_dry_run_and_preflights_by_checks_mode(
    tmp_path: Path, checks: str
) -> None:
    """Run, not read: the release dry run runs only when the run enforces its
    checks, and a release started without it records why. The preflight-base
    and preflight-release stages accept 0 and 2 at enforce; at report they run
    with --checks report and also accept 1, a failure they still report; at
    skip neither runs, and the build-only hand-off of a skip run says so."""
    enforcing = checks == "enforce"

    dry_run, run = _dry_run_left_by_a_stopped_driver(
        tmp_path / "dry-run", recorded_key="settings checked before", checks=checks
    )
    assert dry_run.returncode == 0, dry_run.stdout + dry_run.stderr
    assert (tmp_path / "dry-run" / "launched.txt").is_file() is enforcing
    assert bool(list(run.glob("release-dry-run-sup.stale-*"))) is enforcing

    started, run = _release_start(tmp_path / "release", checks=checks)
    assert started.returncode == 0, started.stdout + started.stderr
    assert "ran release" in started.stdout
    recorded = (run / "release-dry-run.result").read_text().strip()
    if enforcing:
        assert recorded == "returncode=2 2026-12-03 19:00:00"
    else:
        assert recorded == f"not run (ROUTE_A_CHECKS={checks})"

    preflights, run = _preflight_sections(tmp_path / "preflights", checks=checks)
    assert preflights.returncode == 0, preflights.stdout + preflights.stderr
    assert "PF_BLOCKED=0" in preflights.stdout
    for stage in ("preflight-base", "preflight-release"):
        if checks == "skip":
            assert f"STAGE {stage}" not in preflights.stdout
            assert f"{stage}: not run (ROUTE_A_CHECKS=skip)" in preflights.stdout
            assert not (run / f"{stage}.argv").exists()
            continue
        accepted = "0 2" if enforcing else "0 1 2"
        assert f"STAGE {stage} accepts {accepted}\n" in preflights.stdout
        argv = (run / f"{stage}.argv").read_text().rstrip("\0").split("\0")
        assert "tools/preflight_us_release_gates.py" in argv
        assert argv.count("--checks") == (0 if enforcing else 1)
        if not enforcing:
            assert argv[argv.index("--checks") + 1] == "report"

    if checks == "skip":
        built, root, calls = _release_stages(tmp_path / "built", build_mode=checks)
        assert built.returncode == 3, built.stdout + built.stderr
        assert calls == []
        hand_off = json.loads((root / "ROUTE_A_BUILT.json").read_text())
        assert hand_off["preflight_base"] == "not run (ROUTE_A_CHECKS=skip)"
        assert hand_off["release_dry_run"] == "not run (ROUTE_A_CHECKS=skip)"


@pytest.mark.parametrize(
    ("extra", "refused"),
    [
        ("--checks report", "--checks"),
        ("--checks=report", "--checks=report"),
        ("--checks=skip", "--checks=skip"),
    ],
)
def test_route_a_refuses_checks_in_release_extra_args(extra: str, refused: str) -> None:
    """The release's --checks comes from ROUTE_A_CHECKS alone, so the base and
    the release always run their checks alike."""
    result = _run_functions(
        ["refuse_bad_release_args"],
        {
            "RELEASE_EXTRA_ARGS": f"--target-surface national_state {extra}",
            "DENSE_RELEASE_D122": "0",
        },
        "refuse_bad_release_args\necho ACCEPTED_ARGS\n",
    )
    assert result.returncode != 0
    assert f"may not carry {refused}" in result.stderr
    assert "ROUTE_A_CHECKS" in result.stderr
    assert "ACCEPTED_ARGS" not in result.stdout


@pytest.mark.parametrize(
    ("recorded", "checks", "refusal"),
    [
        # A base command without --checks enforced its checks: any run may
        # build on it.
        ((), "enforce", None),
        ((), "report", None),
        ((), "skip", None),
        (("--checks", "enforce"), "enforce", None),
        (("--checks", "enforce"), "skip", None),
        # A base whose checks were relaxed is used only by a run whose checks
        # are relaxed the same way.
        (("--checks", "report"), "enforce", "built its base with --checks report"),
        (("--checks", "report"), "report", None),
        (("--checks", "report"), "skip", "built its base with --checks report"),
        (("--checks", "skip"), "enforce", "built its base with --checks skip"),
        (("--checks", "skip"), "report", "built its base with --checks skip"),
        (("--checks", "skip"), "skip", None),
        (("--checks=report",), "enforce", "built its base with --checks report"),
        (("--checks=report",), "report", None),
        # Without the base's recorded command its checks cannot be told.
        (None, "enforce", "cannot read the command"),
    ],
)
def test_route_a_refuses_a_base_built_with_relaxed_checks(
    tmp_path: Path,
    recorded: tuple[str, ...] | None,
    checks: str,
    refusal: str | None,
) -> None:
    run = _accepted_base_run(
        tmp_path / "earlier", base_argv=_recorded_base_argv(*(recorded or ()))
    )
    if recorded is None:
        (run / "base-sup" / "COMMAND.json").unlink()
    result = run_driver_settings(
        tmp_path,
        {"BASE_FROM_RUN": str(run), "ROUTE_A_CHECKS": checks},
        "\necho STARTED\n",
    )
    if refusal is None:
        assert result.returncode == 0, result.stderr.decode()
        assert "STARTED" in result.stdout.decode()
        return
    assert result.returncode == 64
    stderr = result.stderr.decode()
    assert refusal in stderr
    assert str(run) in stderr
    if recorded:
        mode = recorded[-1].removeprefix("--checks=")
        assert f"ROUTE_A_CHECKS={mode}" in stderr


@pytest.mark.parametrize(
    ("recorded", "checks", "refused"),
    [
        ((), "enforce", False),
        ((), "skip", False),
        (("--checks", "report"), "report", False),
        (("--checks", "report"), "enforce", True),
        (("--checks", "skip"), "skip", False),
        (("--checks", "skip"), "enforce", True),
        (("--checks", "skip"), "report", True),
        (("--checks", "skip"), "build=enforce promotion=skip", True),
    ],
)
def test_route_a_refuses_a_relaxed_base_its_run_root_accepted(
    tmp_path: Path, recorded: tuple[str, ...], checks: str, refused: bool
) -> None:
    """A run builds on the base its own RUN_ROOT accepted only under the rule
    BASE_FROM_RUN follows: a base whose checks were relaxed is used only by a
    run whose build mode is relaxed the same way. Otherwise the run would
    certify for days a build whose verification takes the base's mode, the
    least strict, and fails its build group; --rebuild keeps the base, so the
    run stops at its start (review round 3 of tracker task 3.1 · 6)."""
    run = _accepted_base_run(
        tmp_path / "run-root", base_argv=_recorded_base_argv(*recorded)
    )
    (tmp_path / "run_root").mkdir()
    result = run_driver_settings(
        tmp_path,
        {"ROUTE_A_CHECKS": checks},
        f"\nrefuse_a_relaxed_accepted_base {shlex.quote(str(run))}\necho STARTED\n",
    )
    output = result.stdout.decode()
    if not refused:
        assert result.returncode == 0, output + result.stderr.decode()
        assert "STARTED" in output
        return
    assert result.returncode == 1, output + result.stderr.decode()
    assert "STARTED" not in output
    mode = recorded[-1]
    assert f"was built with --checks {mode}" in output
    assert "under a fresh RUN_ROOT without BASE_FROM_RUN" in output
    assert "--rebuild keeps the base" in output
    assert (tmp_path / "run_root" / "ROUTE_A_FAILED").is_file()


def test_route_a_checks_its_own_accepted_base_before_hashing_inputs() -> None:
    """Every run that builds checks the base its RUN_ROOT accepted before it
    hashes any input or starts a stage; a run on BASE_FROM_RUN builds on
    another run's base, which the settings check refuses on the same rule."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    real_run = source[source.index("# Real run.") :]
    call = (
        'if [ "$MODE" = run ] && [ -z "${BASE_FROM_RUN:-}" ]; then\n'
        '  refuse_a_relaxed_accepted_base "$RUN_ROOT/run-${C:0:12}"\n'
        "fi\n"
    )
    assert real_run.count(call) == 1
    assert real_run.index(call) < real_run.index("CERTIFY_ONLY=0\n")
    assert real_run.index(call) < real_run.index("  verify_inputs\n")


@pytest.mark.parametrize(
    "launcher",
    [
        [str(ROUTE_A_TOOLS / "with_hf_token.sh"), "/earlier/bin/agent-secret"],
        ["/usr/bin/env", "-u", "HF_TOKEN", "-u", "HUGGING_FACE_HUB_TOKEN"],
    ],
    ids=["token_wrapper", "env_without_tokens"],
)
def test_route_a_reads_a_base_s_checks_after_the_wrapper(
    tmp_path: Path, launcher: list[str]
) -> None:
    """The recorded base command may start with a launcher before the
    interpreter, so its --checks is found wherever it is in the command, not
    at a fixed place."""
    run = _accepted_base_run(
        tmp_path / "earlier",
        base_argv=[*launcher, *_recorded_base_argv("--checks", "report")],
    )
    enforcing = run_driver_settings(
        tmp_path, {"BASE_FROM_RUN": str(run), "ROUTE_A_CHECKS": "enforce"}, "\n"
    )
    assert enforcing.returncode == 64
    assert "built its base with --checks report" in enforcing.stderr.decode()
    reporting = run_driver_settings(
        tmp_path,
        {"BASE_FROM_RUN": str(run), "ROUTE_A_CHECKS": "report"},
        "\necho STARTED\n",
    )
    assert reporting.returncode == 0, reporting.stderr.decode()
    assert "STARTED" in reporting.stdout.decode()


def test_the_example_and_readme_document_the_checks_setting() -> None:
    """The example settings set ROUTE_A_CHECKS and no retired variable, the
    README's settings table documents it, and the README names the retired
    variables beside the other retired setting."""
    example = (ROUTE_A_TOOLS / "route_a.env.example").read_text(encoding="utf-8")
    assert ': "${ROUTE_A_CHECKS:=enforce}"' in example
    for retired in ("RELEASE_DESPITE_PREFLIGHT_FAIL", "QRF_TAIL_EXCLUSIONS"):
        assert retired not in example
    readme = (ROUTE_A_TOOLS / "README.md").read_text(encoding="utf-8")
    assert "| `ROUTE_A_CHECKS` |" in readme
    assert "| `QRF_TAIL_EXCLUSIONS` |" not in readme
    flowed = " ".join(readme.split())
    for retired in ("RELEASE_DESPITE_PREFLIGHT_FAIL", "QRF_TAIL_EXCLUSIONS"):
        assert f"`{retired}`" in flowed
    assert "qrf_tail_reviewed_exclusions.json" in flowed


# ---------------------------------------------------------------------------
# Every run ends in verification, staging and upload (tracker task 3.1 · 6)
# ---------------------------------------------------------------------------

#: The US national release's repository, which Route A uploads to.
_US_RELEASE_REPOSITORY = "policyengine/populace-us"
_US_NATIONAL_RELEASE = "microcosm-us-2024-national"
#: The token the fake secret store gives for the builder's item.
_BUILDER_TOKEN = "fixture-builder-token"
_BUILD_ID = "populace-us-2024-x"
#: The release stage's telemetry run, which its build record names.
_TELEMETRY_RUN_ID = "populace-us-2024-x-telemetry"
#: The fake of every command a stage after the release runs. It records its
#: call, then does what the real command does to the files the driver reads.
_FAKE_STAGE_COMMAND = """
import hashlib
import json
import os
import sys
from pathlib import Path

fixture = Path(os.environ["ROUTE_A_FAKE_FIXTURE"])
command = Path(sys.argv[0]).name
arguments = sys.argv[1:]
if command == "python":
    # "python -B tools/<tool>.py ...": the tool is the command.
    command = Path(arguments[1]).name
    arguments = arguments[2:]
watched = ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "UV")
with (fixture / "calls.jsonl").open("a", encoding="utf-8") as calls:
    calls.write(
        json.dumps(
            {
                "command": command,
                "argv": arguments,
                "env": {name: os.environ.get(name) for name in watched},
            }
        )
        + "\\n"
    )
settings = json.loads((fixture / "settings.json").read_text(encoding="utf-8"))


def option(name):
    return arguments[arguments.index(name) + 1]


if command == "certify_build.py":
    release_dir = Path(arguments[0]) / "releases" / settings["release"]
    release_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"release": settings["release"], "build": settings["build"]}
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    (release_dir / "national_release.check_results.json").write_text("{}")
elif command == "preflight_us_release_gates.py":
    report = Path(option("--json-out"))
    report.write_text("{}")
    report.with_name(report.stem + ".check_results.json").write_text("{}")
elif command == "microcosm-verify-release-build":
    if settings.get("verify_writes_nothing"):
        # A failed token lookup in the wrapper, or a crash: exit 1, as a
        # failed report does, with no report written.
        sys.exit(1)
    # The report names what verification was given, as a real report's
    # check results and promotion group do.
    given = [
        arguments[index + 1]
        for index, word in enumerate(arguments)
        if word == "--part-results"
    ]
    report = {
        **settings["report"],
        "fixture_given": {
            "checks": option("--checks"),
            "part_results": {
                part: hashlib.sha256(Path(part).read_bytes()).hexdigest()
                for part in given
            },
        },
    }
    report_path = Path(arguments[0]) / "verification_report.json"
    report_path.write_text(json.dumps(report))
    # The release manifest lists the report, as verification does.
    manifest_path = Path(arguments[0]) / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"] = {
        "verification_report.json": {
            "path": "verification_report.json",
            "role": "verification_report",
            "repo_id": settings["repository"],
            "sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        }
    }
    manifest_path.write_text(json.dumps(manifest))
    sys.exit(0 if report["verdict"] == "passed" else 1)
elif command == "microcosm-stage-release-build":
    if settings.get("stage_error"):
        print(settings["stage_error"], file=sys.stderr)
        sys.exit(1)
    # The staging repository holds one file per staged run, with the digest
    # of the report staged there. A run that holds this build with another
    # report refuses it, as the real command does; without --run-id the
    # bundle is staged under the command's own run ID.
    release_dir = Path(arguments[0])
    report_sha256 = hashlib.sha256(
        (release_dir / "verification_report.json").read_bytes()
    ).hexdigest()
    if "--run-id" in arguments:
        run_id = option("--run-id")
    else:
        from microcosm.build.build_folder_staging import default_staged_run_id

        run_id = default_staged_run_id(
            release_dir, artifact_root=option("--artifact-root")
        )
    held = fixture / "staged" / run_id
    if held.is_file() and held.read_text() != report_sha256:
        print(
            f"error: staged/{run_id}/ already holds build {settings['build']} "
            "with another verification report",
            file=sys.stderr,
        )
        sys.exit(1)
    held.parent.mkdir(exist_ok=True)
    held.write_text(report_sha256)
    print(json.dumps({"mode": "staged", "run_id": run_id}))
elif command == "microcosm-publish-release-build":
    if settings.get("upload_fails"):
        sys.exit(1)
    current = settings["report"]["groups"]["promotion"]["verdict"] == "passed"
    if settings.get("upload_keeps_it_not_current"):
        current = False
    if settings.get("upload_reason"):
        outcome = {"current": current, "not_current_reason": settings["upload_reason"]}
        print(json.dumps(outcome, indent=2))
    (fixture / "hub.txt").write_text(f"1 {int(current)}\\n")
    if settings.get("upload_fails_after_listing"):
        # Its own check after the hand-over failed.
        sys.exit(1)
"""


#: What staged/<run ID>/ holds in the fake staging repository that the fake
#: staging command writes, in place of the driver's read of the Hub.
_FAKE_STAGED_STATE = """
staged_state() {
  "$PY" - "$ROUTE_A_FAKE_FIXTURE/staged/$1" "$REL_DIR/verification_report.json" <<'EOF'
import hashlib
import sys
from pathlib import Path

held, report = Path(sys.argv[1]), Path(sys.argv[2])
if not held.is_file():
    print("absent")
elif held.read_text() == hashlib.sha256(report.read_bytes()).hexdigest():
    print("same_report")
else:
    print("other_report")
EOF
}
"""


def _verification_report(
    *,
    build: str = "passed",
    promotion: str = "passed",
    candidate: bool = True,
    promotion_blocking: tuple[str, ...] = (),
) -> dict:
    """A verification report with these group verdicts (3.1 · 1's shape)."""

    def group(verdict: str, blocking: list[str]) -> dict:
        return {
            "mode": "enforce",
            "verdict": verdict,
            "entries": 3,
            "blocking": blocking,
            "waived": [],
        }

    passed = build == "passed" and promotion == "passed" and candidate
    return {
        "verdict": "passed" if passed else "failed",
        "release_candidate": candidate,
        "verified_at": "2026-12-28T12:00:00Z",
        "groups": {
            "build": group(build, [] if build == "passed" else ["us_national_fixture"]),
            "promotion": group(
                promotion,
                list(promotion_blocking)
                or ([] if promotion == "passed" else ["us_national_fixture_promotion"]),
            ),
        },
    }


def _release_stages(
    tmp_path: Path,
    *,
    report: dict | None = None,
    release_returncode: int = 0,
    build_mode: str = "enforce",
    promotion_mode: str = "enforce",
    staging: str = "1",
    blocked: str = "0",
    reference_build: str = "",
    stage_error: str | None = None,
    staging_run_id: str | None = _TELEMETRY_RUN_ID,
    base_from_run: str | None = None,
    upload_state_fails: bool = False,
    base_check_results: bool = True,
    sparse: dict[str, str] | None = None,
    upload_keeps_it_not_current: bool = False,
    upload_reason: str | None = None,
    upload_fails: bool = False,
    upload_fails_after_listing: bool = False,
    verify_writes_nothing: bool = False,
    release_check_results: str = "{}",
) -> tuple[subprocess.CompletedProcess[str], Path, list[dict]]:
    """Run the driver from the end of the sparse release (tracker task 3.1 ·
    5) to its end, on a sparse release stage that exited
    ``release_returncode``, with the driver's own
    stage commands and token wrapper. Every stage's command is a fake that
    records its call (:data:`_FAKE_STAGE_COMMAND`); ``write_config`` records
    the stage's configuration and ``run_stage`` runs its command as the
    supervisor would, accepting the codes the driver names. ``base_from_run``,
    when given, is the run whose accepted base the build used.
    ``upload_state_fails`` makes the read of the Hub's releases.json fail, and
    without ``base_check_results`` the base wrote no check results.
    ``sparse`` replaces the values the sparse block leaves for the hand-offs
    (its household counts and the dense build's ID, folder, gate result and
    dry run). With ``upload_keeps_it_not_current`` the upload exits 0 and
    leaves the build not current whatever the report's promotion group says,
    printing its outcome with ``upload_reason`` as its ``not_current_reason``
    when one is given. With ``upload_fails`` the upload exits 1, and with
    ``upload_fails_after_listing`` it exits 1 once releases.json lists the
    build; with
    ``verify_writes_nothing`` verification exits 1 without writing a report;
    ``release_check_results`` is the release stage's part file. Called again
    on the same ``tmp_path``, it resumes the same run with these settings,
    and the calls are every run's. Returns the run, its run root and the
    calls in order."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    start = source.index("REL_RELEASE=microcosm-us-2024-national\n")
    fixture = tmp_path / "fixture"
    fixture.mkdir(parents=True, exist_ok=True)
    worktree = tmp_path / "worktree"
    commands = worktree / ".venv" / "bin"
    commands.mkdir(parents=True, exist_ok=True)
    for name in (
        "python",
        "microcosm-verify-release-build",
        "microcosm-stage-release-build",
        "microcosm-publish-release-build",
    ):
        write_executable(commands / name, f"#!{sys.executable}\n{_FAKE_STAGE_COMMAND}")
    secret = write_executable(
        tmp_path / "agent-secret",
        '#!/bin/sh\n[ "$1 $2" = "get HUGGING_FACE_TOKEN_MAX" ] && '
        f"echo {_BUILDER_TOKEN}\n",
    )
    run_root = tmp_path / "run-root"
    run = run_root / "run-abc"
    (run / "release-sup").mkdir(parents=True, exist_ok=True)
    (run / "release-sup" / "ACCEPTED").write_text(
        f"returncode={release_returncode} 2026-12-28 10:00:00\n"
    )
    rel_out = run / "release-out" / _BUILD_ID
    rel_out.mkdir(parents=True, exist_ok=True)
    record = {"staging": {"run_id": staging_run_id} if staging_run_id else None}
    (rel_out / "build_record.json").write_text(json.dumps(record))
    (rel_out / "check_results.json").write_text(release_check_results)
    base_out = run / "base-out"
    base_out.mkdir(exist_ok=True)
    if base_check_results:
        (base_out / "check_results.json").write_text("{}")
    (fixture / "settings.json").write_text(
        json.dumps(
            {
                "release": _US_NATIONAL_RELEASE,
                "build": _BUILD_ID,
                "repository": _US_RELEASE_REPOSITORY,
                "report": report or _verification_report(),
                "stage_error": stage_error,
                "upload_keeps_it_not_current": upload_keeps_it_not_current,
                "upload_reason": upload_reason,
                "upload_fails": upload_fails,
                "upload_fails_after_listing": upload_fails_after_listing,
                "verify_writes_nothing": verify_writes_nothing,
            }
        )
    )
    settings = {
        "RUN_ROOT": str(run_root),
        "RUN": str(run),
        "REL_OUT": str(rel_out),
        "RID": _BUILD_ID,
        "PY": sys.executable,
        "C": "c" * 40,
        "PC": "c" * 40,
        "PEUS": "2.145.3",
        "BASE_H5": str(base_out / "base_populace_us_2024_puf_support.h5"),
        "BASE_SHA": "b" * 64,
        "PF_BLOCKED": blocked,
        "PF_ACCEPT": "0 2",
        "BUILT_FAILED_GATES_RC": "3",
        "REL_RC": str(release_returncode),
        "BUILD_FAILED_GATES": "1" if release_returncode == 3 else "0",
        "SPARSE_BUILT_HOUSEHOLDS": "57240",
        "SPARSE_KEPT_HOUSEHOLDS": "",
        "SPARSE_SIZE": "57240 households asked for; its build record names no count kept",
        "DENSE_RID": "populace-us-2024-dense",
        "DENSE_REL_OUT": str(run / "release-out" / "populace-us-2024-dense"),
        "DENSE_BUILD_FAILED_GATES": "0",
        "DENSE_DRY_RUN": "not run",
        "ROUTE_A_BUILD_CHECKS": build_mode,
        "ROUTE_A_PROMOTION_CHECKS": promotion_mode,
        "ROUTE_A_STAGING": staging,
        "REFERENCE_BUILD": reference_build,
        "LOG": str(run_root / "route_a.log"),
        "MODE": "run",
        "W": str(worktree),
        "PW": str(worktree),
        "UV": "/fixture/bin/uv",
        "TOKEN_WRAPPER": str(ROUTE_A_TOOLS / "with_hf_token.sh"),
        "AGENT_SECRET": str(secret),
        "BUILD_ENV": '{"PYTHONUNBUFFERED": "1"}',
        "PF_ENV": '{"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}',
        # The dense build's stages and the local-area build after the
        # national ones have tests of their own (test_route_a_local_area.py,
        # tracker task 3.1 · 9).
        "LOCAL_AREA": "0",
    }
    if base_from_run is not None:
        settings["BASE_FROM_RUN"] = base_from_run
    settings.update(sparse or {})
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    acceptance = source[
        source.index("stage_done() {") : source.index("# --- 1. Clean worktree")
    ]
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += f"export ROUTE_A_FAKE_FIXTURE={shlex.quote(str(fixture))}\n"
    script += helpers + acceptance
    script += f". {shlex.quote(str(ROUTE_A_TOOLS / 'local_area.sh'))}\n"
    script += (
        "NOSECRETS=(/usr/bin/env -u HF_TOKEN HF_HUB_OFFLINE=1)\n"
        'PF_COMMON=(--base-h5 "$BASE_H5")\n'
        "PF_MODE=(--new-lineage)\n"
        "wait_prior_supervisor() { :; }\n"
        "write_config() {\n"
        "  local name=$1 wall=$3 cpu=$4 cwd=$5 envj=$6; shift 7\n"
        '  "$PY" -c \'import json, sys; json.dump({"argv": sys.argv[6:], '
        '"cwd": sys.argv[2], "env": json.loads(sys.argv[3]), '
        '"wall_seconds": int(sys.argv[4]), "cpu_seconds": int(sys.argv[5])}, '
        'open(sys.argv[1], "w"), indent=1)\' '
        '"$RUN/$name-config.json" "$cwd" "$envj" "$wall" "$cpu" "$@"\n'
        "}\n"
        "run_stage() {\n"
        "  local name=$1 accept=$2 dir=$RUN/$1-sup rc\n"
        '  mkdir -p "$dir"\n'
        '  "$PY" -c \'import json, os, subprocess, sys\n'
        "config = json.load(open(sys.argv[1]))\n"
        'with open(sys.argv[2], "w") as log:\n'
        '    sys.exit(subprocess.run(config["argv"], cwd=config["cwd"], '
        'env={**os.environ, **config["env"]}, stdout=log, '
        "stderr=subprocess.STDOUT).returncode)' "
        '"$RUN/$name-config.json" "$dir/run.log"\n'
        "  rc=$?\n"
        '  case " $accept " in *" $rc "*) '
        'echo "returncode=$rc fixture" > "$dir/ACCEPTED"; return 0 ;; esac\n'
        '  fail "$name exited $rc; log $dir/run.log"\n'
        "}\n"
        + (
            "upload_state() { echo 'fixture: the Hub did not answer' >&2; return 1; }\n"
            if upload_state_fails
            else 'upload_state() { cat "$ROUTE_A_FAKE_FIXTURE/hub.txt" '
            "2>/dev/null || echo '0 0'; }\n"
        )
        + _FAKE_STAGED_STATE
    )
    script += "".join(
        _function(name) + "\n"
        for name in (
            "dry_run_outcome",
            "certify_command",
            "verify_command",
            "stage_bundle_command",
            "upload_command",
        )
    )
    script += source[start:]
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        env={"PATH": os.environ["PATH"]},
    )
    calls_file = fixture / "calls.jsonl"
    calls = (
        [json.loads(line) for line in calls_file.read_text().splitlines()]
        if calls_file.exists()
        else []
    )
    return result, run_root, calls


def _commands(calls: list[dict]) -> list[str]:
    return [call["command"] for call in calls]


def _call(calls: list[dict], command: str) -> dict:
    (found,) = [call for call in calls if call["command"] == command]
    return found


def _done_file(run_root: Path, name: str = "ROUTE_A_DONE.json") -> dict:
    return json.loads((run_root / name).read_text())


def test_a_run_ends_in_verify_stage_and_upload(tmp_path: Path) -> None:
    """A run certifies its build, runs the release-gate preflight on it, then
    verifies it, stages it with its report and uploads it, which makes it the
    release's current build when the report allows; it exits 0."""
    result, run_root, calls = _release_stages(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _commands(calls) == [
        "certify_build.py",
        "preflight_us_release_gates.py",
        "microcosm-verify-release-build",
        "microcosm-stage-release-build",
        "microcosm-publish-release-build",
    ]
    upload = _call(calls, "microcosm-publish-release-build")
    rel_out = run_root / "run-abc" / "release-out" / _BUILD_ID
    release_dir = rel_out / "releases" / _US_NATIONAL_RELEASE
    assert upload["argv"] == [
        str(release_dir),
        "--repo-id",
        _US_RELEASE_REPOSITORY,
        "--artifact-root",
        str(rel_out / "artifacts"),
    ]
    stage = _call(calls, "microcosm-stage-release-build")
    assert stage["argv"] == [
        str(release_dir),
        "--artifact-root",
        str(rel_out / "artifacts"),
        "--run-id",
        _TELEMETRY_RUN_ID,
    ]
    done = _done_file(run_root)
    assert done["uploaded"] is True
    assert done["made_current"] is True
    assert "promote_command" not in done
    assert not (run_root / "ROUTE_A_BLOCKED.json").exists()
    # The publisher preflight is gone: the upload runs its checks itself.
    assert not (run_root / "run-abc" / "publisher-preflight-config.json").exists()


def test_verification_reads_every_part_file_the_run_wrote(tmp_path: Path) -> None:
    """Verification reads the base's, the release's and certification's check
    results and the release-gate preflight's on the certified build, not the
    one on the base, and takes only the promotion mode as --checks."""
    result, run_root, calls = _release_stages(tmp_path, promotion_mode="report")
    assert result.returncode == 0, result.stdout + result.stderr
    run = run_root / "run-abc"
    rel_out = run / "release-out" / _BUILD_ID
    release_dir = rel_out / "releases" / _US_NATIONAL_RELEASE
    verify = _call(calls, "microcosm-verify-release-build")
    assert verify["argv"] == [
        str(release_dir),
        "--artifact-root",
        str(rel_out / "artifacts"),
        "--part-results",
        str(run / "base-out" / "check_results.json"),
        "--part-results",
        str(rel_out / "check_results.json"),
        "--part-results",
        str(release_dir / "national_release.check_results.json"),
        "--part-results",
        str(run / "preflight-release.check_results.json"),
        "--checks",
        "promotion=report",
    ]


def test_a_failed_build_group_is_staged_and_not_uploaded(tmp_path: Path) -> None:
    """A report whose build group failed is staged, so its failure is on the
    staging pages, and is not uploaded: the run exits 3."""
    for case, report in (
        ("failed", _verification_report(build="failed")),
        ("not-a-candidate", _verification_report(candidate=False)),
    ):
        result, run_root, calls = _release_stages(tmp_path / case, report=report)
        assert result.returncode == 3, result.stdout + result.stderr
        assert "microcosm-stage-release-build" in _commands(calls)
        assert "microcosm-publish-release-build" not in _commands(calls)
        done = _done_file(run_root)
        assert done["uploaded"] is False
        assert done["made_current"] is False
        assert done["verdict"] == "failed"


def test_a_failed_promotion_group_is_uploaded_and_not_current(tmp_path: Path) -> None:
    """A report whose promotion group failed is uploaded without becoming
    current: the run exits 5, and the hand-off names the promotion a person
    may make with a reason."""
    result, run_root, calls = _release_stages(
        tmp_path, report=_verification_report(promotion="failed")
    )
    assert result.returncode == 5, result.stdout + result.stderr
    assert "microcosm-publish-release-build" in _commands(calls)
    done = _done_file(run_root)
    assert done["uploaded"] is True
    assert done["made_current"] is False
    assert shlex.split(done["promote_command"]) == [
        "microcosm-promote-release-build",
        _US_RELEASE_REPOSITORY,
        _US_NATIONAL_RELEASE,
        _BUILD_ID,
        "--forced-reason",
        "<reason>",
    ]


def test_a_build_the_upload_kept_from_current_names_the_upload_s_reason(
    tmp_path: Path,
) -> None:
    """The upload can leave a build whose promotion group passed not current
    (3.1 · 4): when releases.json could not be read, when the current build
    changed after verification, or when the report lists waived outcomes. The
    hand-off then names the reason the upload gave, or its log when it gave
    none, and offers no forced promotion, since no promotion check failed
    (review round 3 of tracker task 3.1 · 6)."""
    reason = (
        "releases.json could not be read (fixture), so the release's current "
        "build is not known to be the one its verification report compared it "
        "with; once it can be read, make the build current with "
        f"microcosm-promote-release-build {_US_RELEASE_REPOSITORY} "
        f"{_US_NATIONAL_RELEASE} {_BUILD_ID}"
    )
    result, run_root, _ = _release_stages(
        tmp_path / "reason", upload_keeps_it_not_current=True, upload_reason=reason
    )
    assert result.returncode == 5, result.stdout + result.stderr
    done = _done_file(run_root)
    assert done["uploaded"] is True
    assert done["made_current"] is False
    assert "promote_command" not in done
    assert "did not pass" not in done["next"]
    assert reason in done["next"]
    assert "did not pass" not in result.stdout

    unexplained, run_root, _ = _release_stages(
        tmp_path / "no-reason", upload_keeps_it_not_current=True
    )
    assert unexplained.returncode == 5, unexplained.stdout + unexplained.stderr
    done = _done_file(run_root)
    assert "promote_command" not in done
    assert "did not pass" not in done["next"]
    assert str(run_root / "run-abc" / "upload-sup" / "run.log") in done["next"]


def test_a_pinned_reference_prints_no_promote_command(tmp_path: Path) -> None:
    """A build compared with a pinned REFERENCE_BUILD is certified with
    --reference-build, so its promotion entry fails; the promotion refuses
    --forced-reason for it, so no promote_command is printed."""
    result, run_root, calls = _release_stages(
        tmp_path,
        reference_build="populace-us-2024-pinned",
        report=_verification_report(
            promotion="failed",
            promotion_blocking=("us_national_reference_is_current_build",),
        ),
    )
    assert result.returncode == 5, result.stdout + result.stderr
    certify = _call(calls, "certify_build.py")
    assert certify["argv"][-2:] == ["--reference-build", "populace-us-2024-pinned"]
    done = _done_file(run_root)
    assert done["uploaded"] is True
    assert "promote_command" not in done


def test_staging_off_still_uploads(tmp_path: Path) -> None:
    """With ROUTE_A_STAGING=0 the build is verified and uploaded, not staged."""
    result, run_root, calls = _release_stages(
        tmp_path, staging="0", staging_run_id=None
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _commands(calls) == [
        "certify_build.py",
        "preflight_us_release_gates.py",
        "microcosm-verify-release-build",
        "microcosm-publish-release-build",
    ]
    assert _done_file(run_root)["staged_run_id"] is None


def test_the_done_file_records_the_outcome(tmp_path: Path) -> None:
    """ROUTE_A_DONE.json names the report's verdict, the report and its
    digest, the staged run, and whether the build was uploaded and made
    current; the commands Route A printed are gone, and so is the tier."""
    result, run_root, _ = _release_stages(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    done = _done_file(run_root)
    release_dir = (
        run_root
        / "run-abc"
        / "release-out"
        / _BUILD_ID
        / "releases"
        / (_US_NATIONAL_RELEASE)
    )
    report = release_dir / "verification_report.json"
    assert done["verdict"] == "passed"
    assert done["report"] == {
        "path": str(report),
        "sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
    }
    assert done["staged_run_id"] == _TELEMETRY_RUN_ID
    assert done["uploaded"] is True
    assert done["made_current"] is True
    assert done["release"] == _US_NATIONAL_RELEASE
    assert done["build"] == _BUILD_ID
    for retired in (
        "published",
        "publish_command",
        "promote_command",
        "tier",
        "publisher_preflight_only",
    ):
        assert retired not in done


def test_blocked_preflights_stage_and_do_not_upload(tmp_path: Path) -> None:
    """A run whose release-gate preflights were blocked verifies and stages
    its build, but no build whose preflights never ran is uploaded: it
    writes ROUTE_A_BLOCKED.json and exits 4."""
    result, run_root, calls = _release_stages(tmp_path, blocked="1")
    assert result.returncode == 4, result.stdout + result.stderr
    assert _commands(calls) == [
        "certify_build.py",
        "microcosm-verify-release-build",
        "microcosm-stage-release-build",
    ]
    verify = _call(calls, "microcosm-verify-release-build")
    assert not any(
        argument.endswith("preflight-release.check_results.json")
        for argument in verify["argv"]
    )
    blocked = _done_file(run_root, "ROUTE_A_BLOCKED.json")
    assert blocked["state"] == "blocked"
    assert blocked["uploaded"] is False
    assert not (run_root / "ROUTE_A_DONE.json").exists()


def test_a_stage_the_command_refuses_stops_the_run(tmp_path: Path) -> None:
    """A staging command that refuses the bundle stops the run there: it
    exits 1, nothing is uploaded, and ROUTE_A_FAILED names the command's
    error, which says what to do."""
    error = (
        "error: staged/populace-us-2024-x-v20261228T120000Z/ already holds build "
        "populace-us-2024-x with another verification report, verified at the "
        "same second as this folder's report; verify the folder again, then "
        "stage it."
    )
    result, run_root, calls = _release_stages(tmp_path, stage_error=error)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "microcosm-publish-release-build" not in _commands(calls)
    assert error in (run_root / "ROUTE_A_FAILED").read_text()


def test_a_build_verified_again_is_staged_under_its_own_run_id(tmp_path: Path) -> None:
    """A run whose upload failed, resumed with other checks, verifies the
    build again. The release stage's run already holds the build with the
    first report, so the bundle is staged under its own run ID,
    <build>-v<verified_at>, without --run-id; the run goes on to the upload,
    the stage records the run ID, and ROUTE_A_DONE.json names it. Resumed
    once more, the run keeps that run ID (Anthony, 2026-12-29)."""
    first, run_root, _ = _release_stages(tmp_path, upload_fails=True)
    assert first.returncode == 1, first.stdout + first.stderr
    second_report = {
        **_verification_report(promotion="failed"),
        "verified_at": "2026-12-30T09:15:00Z",
    }

    second, run_root, calls = _release_stages(
        tmp_path, promotion_mode="skip", report=second_report, upload_fails=True
    )

    assert second.returncode == 1, second.stdout + second.stderr
    own_run_id = f"{_BUILD_ID}-v20261230T091500Z"
    stages = [
        call for call in calls if call["command"] == "microcosm-stage-release-build"
    ]
    assert stages[0]["argv"][-2:] == ["--run-id", _TELEMETRY_RUN_ID]
    assert "--run-id" not in stages[1]["argv"]
    assert (
        run_root / "run-abc" / "stage-bundle-sup" / "STAGED_RUN_ID"
    ).read_text() == (own_run_id + "\n")
    assert _count(calls, "microcosm-publish-release-build") == 2
    log = (run_root / "route_a.log").read_text()
    assert (
        f"staged/{_TELEMETRY_RUN_ID}/ holds this build with another verification "
        f"report, so it is staged under its own run ID, {own_run_id}"
    ) in log

    third, run_root, calls = _release_stages(
        tmp_path, promotion_mode="skip", report=second_report
    )

    assert third.returncode == 5, third.stdout + third.stderr
    assert _count(calls, "microcosm-stage-release-build") == 2
    done = _done_file(run_root)
    assert done["staged_run_id"] == own_run_id
    assert done["uploaded"] is True


def _count(calls: list[dict], command: str) -> int:
    return _commands(calls).count(command)


def _verifications(calls: list[dict]) -> list[dict]:
    return [
        call for call in calls if call["command"] == "microcosm-verify-release-build"
    ]


def test_a_resumed_run_verifies_again_when_its_promotion_mode_changes(
    tmp_path: Path,
) -> None:
    """A run whose upload failed, resumed with ROUTE_A_CHECKS naming
    promotion=skip, verifies the build again in that mode, stages it again
    with the new report and uploads it, not current. Its first report, which
    ran the promotion checks, is not reused (review of tracker task 3.1 · 6,
    finding 1)."""
    first, run_root, _ = _release_stages(tmp_path, upload_fails=True)
    assert first.returncode == 1, first.stdout + first.stderr

    second, run_root, calls = _release_stages(
        tmp_path,
        promotion_mode="skip",
        report=_verification_report(promotion="failed"),
    )

    assert second.returncode == 5, second.stdout + second.stderr
    verifications = _verifications(calls)
    assert len(verifications) == 2
    assert verifications[-1]["argv"][-2:] == ["--checks", "promotion=skip"]
    assert _count(calls, "microcosm-stage-release-build") == 2
    done = _done_file(run_root)
    report = json.loads(Path(done["report"]["path"]).read_text())
    assert report["fixture_given"]["checks"] == "promotion=skip"
    assert done["uploaded"] is True
    assert done["made_current"] is False
    run = run_root / "run-abc"
    assert len(list(run.glob("verify-sup.superseded-*"))) == 1
    assert len(list(run.glob("stage-bundle-sup.superseded-*"))) == 1
    log = (run_root / "route_a.log").read_text()
    assert "promotion checks: enforce when verified, skip now" in log


def test_a_resumed_run_verifies_again_once_its_preflight_ran(tmp_path: Path) -> None:
    """A run whose release-gate preflights were blocked verified its build
    without the preflight's results. Resumed with the preflight mode set, the
    preflight runs and verification runs again with its part file, so a
    failure it recorded in report mode reaches the report: here the new
    report's build group fails, and nothing is uploaded (review of tracker
    task 3.1 · 6, finding 1)."""
    first, run_root, _ = _release_stages(tmp_path, blocked="1", build_mode="report")
    assert first.returncode == 4, first.stdout + first.stderr

    second, run_root, calls = _release_stages(
        tmp_path,
        build_mode="report",
        report=_verification_report(build="failed"),
    )

    assert second.returncode == 3, second.stdout + second.stderr
    verifications = _verifications(calls)
    assert len(verifications) == 2
    preflight_part = str(run_root / "run-abc" / "preflight-release.check_results.json")
    assert preflight_part not in verifications[0]["argv"]
    assert preflight_part in verifications[1]["argv"]
    assert _count(calls, "microcosm-stage-release-build") == 2
    assert "microcosm-publish-release-build" not in _commands(calls)
    done = _done_file(run_root)
    assert done["verdict"] == "failed"
    assert done["uploaded"] is False
    log = (run_root / "route_a.log").read_text()
    assert "preflight-release.check_results.json: given now, not when verified" in log


def test_a_resumed_run_verifies_again_when_a_part_file_changes(tmp_path: Path) -> None:
    """A part file whose bytes changed since verification read it is read
    again."""
    first, _, _ = _release_stages(tmp_path, upload_fails=True)
    assert first.returncode == 1, first.stdout + first.stderr

    second, run_root, calls = _release_stages(
        tmp_path, release_check_results='{"parts": []}'
    )

    assert second.returncode == 0, second.stdout + second.stderr
    assert len(_verifications(calls)) == 2
    log = (run_root / "route_a.log").read_text()
    assert "check_results.json: changed since it was verified" in log


def test_an_unchanged_resumed_run_keeps_its_verification(tmp_path: Path) -> None:
    """Resumed with the same checks and part files, a run keeps its accepted
    verification and staging, and only runs the upload again."""
    first, _, _ = _release_stages(tmp_path, upload_fails=True)
    assert first.returncode == 1, first.stdout + first.stderr

    second, run_root, calls = _release_stages(tmp_path)

    assert second.returncode == 0, second.stdout + second.stderr
    assert len(_verifications(calls)) == 1
    assert _count(calls, "microcosm-stage-release-build") == 1
    assert _count(calls, "microcosm-publish-release-build") == 2
    assert not list((run_root / "run-abc").glob("verify-sup.*"))


def test_an_uploaded_build_is_not_verified_again(tmp_path: Path) -> None:
    """Once the build is uploaded, with the report its upload carries, a run
    resumed with other checks stops instead of verifying it again, and says
    why."""
    first, _, _ = _release_stages(tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr

    second, run_root, calls = _release_stages(tmp_path, promotion_mode="skip")

    assert second.returncode == 1, second.stdout + second.stderr
    assert len(_verifications(calls)) == 1
    failed = (run_root / "ROUTE_A_FAILED").read_text()
    assert f"build {_BUILD_ID} is already uploaded" in failed
    assert "promotion checks: enforce when verified, skip now" in failed


def test_a_listed_build_whose_upload_failed_is_not_verified_again(
    tmp_path: Path,
) -> None:
    """An upload that listed the build in releases.json and then failed its
    own check has still uploaded it: a run resumed with other checks stops
    instead of verifying the listed build again, as the UK drivers do
    (tracker task 3.1 · 7)."""
    first, _, _ = _release_stages(tmp_path, upload_fails_after_listing=True)
    assert first.returncode == 1, first.stdout + first.stderr

    second, run_root, calls = _release_stages(tmp_path, promotion_mode="skip")

    assert second.returncode == 1, second.stdout + second.stderr
    assert len(_verifications(calls)) == 1
    failed = (run_root / "ROUTE_A_FAILED").read_text()
    assert f"build {_BUILD_ID} is already uploaded" in failed


def test_a_verification_that_wrote_no_report_is_not_accepted(tmp_path: Path) -> None:
    """A verify stage that exits 1 without writing a report (the token
    wrapper's failed lookup, or a crash) is not accepted: the run stops, the
    stage is set aside, and a resumed run verifies again (review of tracker
    task 3.1 · 6, finding 2)."""
    first, run_root, calls = _release_stages(tmp_path, verify_writes_nothing=True)

    assert first.returncode == 1, first.stdout + first.stderr
    failed = (run_root / "ROUTE_A_FAILED").read_text()
    assert "wrote no new verification report" in failed
    assert "microcosm-stage-release-build" not in _commands(calls)
    run = run_root / "run-abc"
    assert not (run / "verify-sup").exists()
    assert len(list(run.glob("verify-sup.failed-*"))) == 1

    second, run_root, calls = _release_stages(tmp_path)

    assert second.returncode == 0, second.stdout + second.stderr
    assert len(_verifications(calls)) == 2


def test_a_verification_again_that_wrote_no_report_keeps_no_earlier_report(
    tmp_path: Path,
) -> None:
    """Verified again, a stage that exits 1 without writing leaves the
    earlier report in the folder; it is not taken as the new one, so nothing
    is uploaded on it."""
    first, _, _ = _release_stages(tmp_path, upload_fails=True)
    assert first.returncode == 1, first.stdout + first.stderr

    second, run_root, calls = _release_stages(
        tmp_path, promotion_mode="skip", verify_writes_nothing=True
    )

    assert second.returncode == 1, second.stdout + second.stderr
    assert (
        "wrote no new verification report" in (run_root / "ROUTE_A_FAILED").read_text()
    )
    assert _count(calls, "microcosm-publish-release-build") == 1

    third, run_root, calls = _release_stages(
        tmp_path,
        promotion_mode="skip",
        report=_verification_report(promotion="failed"),
    )

    assert third.returncode == 5, third.stdout + third.stderr
    assert len(_verifications(calls)) == 3
    assert _done_file(run_root)["made_current"] is False


def test_the_hub_stages_outlast_their_commands_waits(tmp_path: Path) -> None:
    """The supervisor stops a stage at its wall limit, so the upload's limit
    is longer than the upload command can take (its simulation, its wait for
    the emitter, its wait for the collector and its load check) and the
    stage-bundle stage's longer than the stage command waits (review round 1
    of tracker task 3.1 · 6)."""
    from microcosm.build import release_publication, release_simulation
    from microcosm.build.collector_submissions import (
        COLLECTOR_SUBMISSION_WAIT_SECONDS,
    )
    from microcosm.build.staging_dataset import RESTAGE_WAIT_SECONDS

    result, run_root, _ = _release_stages(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    run = run_root / "run-abc"
    upload = json.loads((run / "upload-config.json").read_text())
    stage = json.loads((run / "stage-bundle-config.json").read_text())

    upload_waits = (
        release_simulation.SIMULATION_TIMEOUT_SECONDS
        + release_publication.PUBLICATION_WAIT_SECONDS
        + COLLECTOR_SUBMISSION_WAIT_SECONDS
        + release_simulation.LOAD_TIMEOUT_SECONDS
    )
    assert upload["wall_seconds"] > upload_waits
    assert stage["wall_seconds"] > RESTAGE_WAIT_SECONDS


def test_an_unread_releases_record_stops_the_run_naming_the_read(
    tmp_path: Path,
) -> None:
    """When the Hub's releases.json cannot be read after an accepted upload,
    the run stops saying so, not that the upload listed nothing (review round
    1 of tracker task 3.1 · 6)."""
    result, run_root, _ = _release_stages(tmp_path, upload_state_fails=True)

    assert result.returncode == 1, result.stdout + result.stderr
    failed = (run_root / "ROUTE_A_FAILED").read_text()
    assert (
        f"cannot read whether {_US_RELEASE_REPOSITORY}'s releases.json lists "
        f"build {_BUILD_ID}"
    ) in failed
    assert "does not list" not in failed
    assert not (run_root / "ROUTE_A_DONE.json").exists()


def test_an_unreadable_report_stops_the_run_naming_it(tmp_path: Path) -> None:
    """A verification report whose verdicts cannot be read stops the run,
    naming the report, before anything is staged or uploaded (review round 1
    of tracker task 3.1 · 6)."""
    result, run_root, calls = _release_stages(tmp_path, report={"verdict": "passed"})

    assert result.returncode == 1, result.stdout + result.stderr
    failed = (run_root / "ROUTE_A_FAILED").read_text()
    assert "cannot read the verdicts of" in failed
    assert "verification_report.json" in failed
    assert "microcosm-stage-release-build" not in _commands(calls)
    assert "microcosm-publish-release-build" not in _commands(calls)
    assert not (run_root / "ROUTE_A_DONE.json").exists()


@pytest.mark.parametrize(
    ("blocked", "report", "outcome", "exit_code"),
    [
        ("1", None, "ROUTE_A_BLOCKED.json", 4),
        ("0", "failed", "ROUTE_A_DONE.json", 3),
    ],
    ids=["blocked", "not-uploaded"],
)
def test_a_run_without_staging_says_it_staged_nothing(
    tmp_path: Path,
    blocked: str,
    report: str | None,
    outcome: str,
    exit_code: int,
) -> None:
    """With ROUTE_A_STAGING=0 the hand-off and the log say the build was not
    staged (review round 1 of tracker task 3.1 · 6)."""
    result, run_root, _ = _release_stages(
        tmp_path,
        staging="0",
        blocked=blocked,
        report=None if report is None else _verification_report(build=report),
    )

    assert result.returncode == exit_code, result.stdout + result.stderr
    done = _done_file(run_root, outcome)
    assert done["staged_run_id"] is None
    assert "staged" not in done["next"].replace("not staged", "")
    assert "not staged (ROUTE_A_STAGING=0)" in done["next"]
    log = (run_root / "route_a.log").read_text()
    final = [line for line in log.splitlines() if "ROUTE A " in line][-1]
    assert "not staged (ROUTE_A_STAGING=0)" in final


def test_verification_logs_each_part_file_it_does_not_find(tmp_path: Path) -> None:
    """A part file the run did not write is left out of verification, and the
    log names it, so the run's log says which check results the report did
    not read (review round 1 of tracker task 3.1 · 6)."""
    result, run_root, calls = _release_stages(tmp_path, base_check_results=False)

    assert result.returncode == 0, result.stdout + result.stderr
    missing = run_root / "run-abc" / "base-out" / "check_results.json"
    verify = _call(calls, "microcosm-verify-release-build")
    assert str(missing) not in verify["argv"]
    log = (run_root / "route_a.log").read_text()
    assert f"verify: no part file {missing}" in log


def test_an_unwritten_hand_off_stops_the_run(tmp_path: Path) -> None:
    """When the hand-off record cannot be written (here, a report with no
    promotion group), the run stops saying so instead of exiting as though
    the record named its outcome (review round 2 of tracker task 3.1 · 6)."""
    report = {
        "verdict": "failed",
        "release_candidate": False,
        "groups": {"build": {"verdict": "passed"}},
    }
    result, run_root, _ = _release_stages(tmp_path, report=report)

    assert result.returncode == 1, result.stdout + result.stderr
    failed = (run_root / "ROUTE_A_FAILED").read_text()
    assert f"cannot write the hand-off record {run_root / 'ROUTE_A_DONE.json'}" in (
        failed
    )


def test_a_build_not_uploaded_is_built_again_under_a_fresh_run_root(
    tmp_path: Path,
) -> None:
    """Every build whose checks were not skipped is certified, and --rebuild
    refuses a certified build, so the hand-off of a build that was not
    uploaded names a fresh RUN_ROOT building on this run's base, not
    --rebuild (review round 2 of tracker task 3.1 · 6)."""
    result, run_root, _ = _release_stages(
        tmp_path, report=_verification_report(build="failed")
    )

    assert result.returncode == 3, result.stdout + result.stderr
    advice = _done_file(run_root)["next"]
    assert "--rebuild" not in advice
    assert f"a fresh RUN_ROOT with BASE_FROM_RUN={run_root / 'run-abc'}" in advice


@pytest.mark.parametrize("certified", [False, True])
def test_the_changed_settings_advice_follows_certification(
    tmp_path: Path, certified: bool
) -> None:
    """A rerun with changed release settings names --rebuild while the build
    is not certified, and a fresh RUN_ROOT with BASE_FROM_RUN once it is,
    since --rebuild refuses a certified build (review round 2 of tracker
    task 3.1 · 6)."""
    run = tmp_path / "run-abc"
    (run / "certify-sup").mkdir(parents=True)
    if certified:
        (run / "certify-sup" / "ACCEPTED").write_text("returncode=0 fixture\n")
    script = f"RUN={shlex.quote(str(run))}\nMODE=run\n"
    script += _function("rebuild_advice")
    script += '\nrebuild_advice\nprintf "%s\\n" "$REBUILD_ADVICE"\n'
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    advice = result.stdout.strip()
    if certified:
        assert "--rebuild" not in advice
        assert f"a fresh RUN_ROOT with BASE_FROM_RUN={run}" in advice
    else:
        assert advice == "rerun with --rebuild to build again with these"


def test_a_failed_release_is_certified_in_report_mode(tmp_path: Path) -> None:
    """A release stage that exited 3 (its build failed its checks) is
    certified with --checks report into the national release, verified and
    staged with its failed report, and not uploaded. A run whose build mode
    is report is certified in report mode too; an enforcing run whose release
    passed is certified as before."""
    result, run_root, calls = _release_stages(
        tmp_path / "failed",
        release_returncode=3,
        report=_verification_report(build="failed"),
    )
    assert result.returncode == 3, result.stdout + result.stderr
    certify = _call(calls, "certify_build.py")
    assert certify["argv"][1:] == ["--checks", "report"]
    assert "microcosm-stage-release-build" in _commands(calls)
    assert "microcosm-publish-release-build" not in _commands(calls)
    assert not (run_root / "ROUTE_A_FAILED").exists()
    reported, _, calls = _release_stages(tmp_path / "report", build_mode="report")
    assert reported.returncode == 0, reported.stdout + reported.stderr
    assert _call(calls, "certify_build.py")["argv"][1:] == ["--checks", "report"]
    enforced, _, calls = _release_stages(tmp_path / "enforce")
    assert enforced.returncode == 0, enforced.stdout + enforced.stderr
    assert _call(calls, "certify_build.py")["argv"][1:] == []


def test_a_skip_run_ends_after_its_build_record(tmp_path: Path) -> None:
    """A run whose build mode is skip is not certified, verified, staged or
    uploaded: certification refuses a build whose checks were skipped, and
    verification needs certification's part. It writes ROUTE_A_BUILT.json and
    exits 3."""
    result, run_root, calls = _release_stages(tmp_path, build_mode="skip")
    assert result.returncode == 3, result.stdout + result.stderr
    assert calls == []
    built = json.loads((run_root / "ROUTE_A_BUILT.json").read_text())
    assert built["certified"] is False
    assert built["release_id"] == _BUILD_ID
    assert not (run_root / "ROUTE_A_DONE.json").exists()


def test_the_upload_stages_run_online_with_the_builders_token(tmp_path: Path) -> None:
    """verify, stage-bundle and upload are configured like the release stage:
    their environment sets neither offline variable, and their command starts
    with the token wrapper and the builder's secret store, so each runs online
    with the builder's own token."""
    result, run_root, calls = _release_stages(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    run = run_root / "run-abc"
    for stage in ("verify", "stage-bundle", "upload"):
        config = json.loads((run / f"{stage}-config.json").read_text())
        assert "HF_HUB_OFFLINE" not in config["env"], stage
        assert "TRANSFORMERS_OFFLINE" not in config["env"], stage
        assert config["argv"][:2] == [
            str(ROUTE_A_TOOLS / "with_hf_token.sh"),
            str(tmp_path / "agent-secret"),
        ], stage
    for command in (
        "microcosm-verify-release-build",
        "microcosm-stage-release-build",
        "microcosm-publish-release-build",
    ):
        environment = _call(calls, command)["env"]
        assert environment["HF_TOKEN"] == _BUILDER_TOKEN, command
        assert environment["HF_HUB_OFFLINE"] is None, command


def test_the_upload_stage_names_the_drivers_uv(tmp_path: Path) -> None:
    """The upload simulates a sample of the build in a temporary uv
    environment, so its stage names the driver's uv, as the removed
    publisher preflight did."""
    result, run_root, calls = _release_stages(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    config = json.loads((run_root / "run-abc" / "upload-config.json").read_text())
    after_wrapper = config["argv"][2:]
    assert after_wrapper[:2] == ["/usr/bin/env", "UV=/fixture/bin/uv"]
    assert after_wrapper[2] == str(
        tmp_path / "worktree" / ".venv" / "bin" / "microcosm-publish-release-build"
    )
    assert _call(calls, "microcosm-publish-release-build")["env"]["UV"] == (
        "/fixture/bin/uv"
    )


def _write_access_check(
    tmp_path: Path,
    *,
    answer: str = "ok write policyengine/populace-us: can write",
    exit_code: int = 0,
    **settings: str,
) -> tuple[subprocess.CompletedProcess[bytes], Path]:
    """Run the driver's write-access check after its settings, with a fake
    check command that records its arguments, prints ``answer`` and exits
    ``exit_code``. ``settings`` are shell variables set before the check."""
    worktree = tmp_path / "worktree"
    (worktree / ".venv" / "bin").mkdir(parents=True)
    recorded = tmp_path / "check.argv"
    write_executable(
        worktree / ".venv" / "bin" / "microcosm-check-release-write-access",
        f'#!/bin/sh\nprintf "%s\\n" "$@" > {shlex.quote(str(recorded))}\n'
        f"printf '%s\\n' {shlex.quote(answer)}\n"
        f'[ "$HF_TOKEN" = {_BUILDER_TOKEN} ] || exit 9\n'
        f"exit {exit_code}\n",
    )
    secret = write_executable(
        tmp_path / "agent-secret",
        '#!/bin/sh\n[ "$1 $2" = "get HUGGING_FACE_TOKEN_MAX" ] && '
        f"echo {_BUILDER_TOKEN}\n",
    )
    # The driver runs from a copy in tmp_path, so it is given the token
    # wrapper beside the real driver.
    settings = {"TOKEN_WRAPPER": str(ROUTE_A_TOOLS / "with_hf_token.sh"), **settings}
    assignments = "".join(
        f"{name}={shlex.quote(value)}\n" for name, value in settings.items()
    )
    result = run_driver_settings(
        tmp_path,
        {"AGENT_SECRET": str(secret)},
        f"\nW={shlex.quote(str(worktree))}\n{assignments}"
        "check_release_write_access\necho CHECKED\n",
    )
    return result, recorded


def test_a_token_that_cannot_write_stops_the_run_before_any_stage(
    tmp_path: Path,
) -> None:
    """The check runs at the end of the driver's first section, after the
    pool planner and before the wait for the overnight chain and any stage:
    a token that cannot write stops the run there, with the command's own
    lines, which name each repository and what is missing."""
    refusal = "refused write policyengine/populace-us: the token cannot write it"
    result, recorded = _write_access_check(tmp_path, answer=refusal, exit_code=1)
    assert result.returncode == 1
    assert "CHECKED" not in result.stdout.decode()
    failed = (tmp_path / "run_root" / "ROUTE_A_FAILED").read_text()
    assert refusal in failed
    assert recorded.read_text().split() == ["--release", _US_NATIONAL_RELEASE]
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    main_flow = source[source.index("# Real run.") :]
    called = main_flow.index("\ncheck_release_write_access\n")
    assert main_flow.index("RUN_PLANS=$(") < called
    assert called < main_flow.index("# --- 2. Wait for the overnight chain")
    first_stage = re.search(r'run_stage [a-z][a-z-]* ("|\d)', main_flow)
    assert first_stage is not None
    assert called < first_stage.start()


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, ["--release", _US_NATIONAL_RELEASE]),
        ({"ROUTE_A_STAGING": "0"}, ["--release", _US_NATIONAL_RELEASE, "--no-staging"]),
        (
            {"ROUTE_A_BUILD_CHECKS": "skip"},
            ["--release", _US_NATIONAL_RELEASE, "--no-upload"],
        ),
        ({"MODE": "probe"}, ["--release", _US_NATIONAL_RELEASE, "--no-upload"]),
        ({"MODE": "sample", "ROUTE_A_STAGING": "0"}, None),
    ],
    ids=["default", "staging-off", "skip", "probe", "sample"],
)
def test_the_write_access_check_follows_the_switches(
    tmp_path: Path, settings: dict[str, str], expected: list[str] | None
) -> None:
    """The staging repository is checked unless staging is off, the release
    repository unless the run stops before its upload (--probe, --sample or
    build mode skip); with neither, no check runs."""
    result, recorded = _write_access_check(tmp_path, **settings)
    assert result.returncode == 0, result.stderr.decode()
    assert "CHECKED" in result.stdout.decode()
    if expected is None:
        assert not recorded.exists()
    else:
        assert recorded.read_text().split() == expected


@pytest.mark.parametrize(
    ("checks", "build_mode", "promotion_mode"),
    [
        ("build=report promotion=skip", "report", "skip"),
        ("build=enforce promotion=report", "enforce", "report"),
        ("promotion=skip", "enforce", "skip"),
    ],
)
def test_the_build_mode_of_a_mode_pair_runs_the_build(
    tmp_path: Path, checks: str, build_mode: str, promotion_mode: str
) -> None:
    """A mode pair runs the base, the release, the dry run and the preflights
    as its build mode alone does, and verification gets the promotion mode."""
    # The commands name the settings folder, so the pair and its build mode
    # alone run from the same one.
    for folder in ("parsed", "commands"):
        (tmp_path / folder).mkdir()
    parsed = run_driver_settings(
        tmp_path / "parsed",
        {"ROUTE_A_CHECKS": checks},
        '\nprintf "%s %s\\n" "$ROUTE_A_BUILD_CHECKS" "$ROUTE_A_PROMOTION_CHECKS"\n',
    )
    assert parsed.returncode == 0, parsed.stderr.decode()
    assert parsed.stdout.decode().split() == [build_mode, promotion_mode]
    assert _driver_base_command(
        tmp_path / "commands", {"ROUTE_A_CHECKS": checks}
    ) == _driver_base_command(tmp_path / "commands", {"ROUTE_A_CHECKS": build_mode})
    release = (
        "\nW=/fixture/worktree PY=/fixture/worktree/.venv/bin/python "
        "BASE_H5=/fixture/base.h5 EXPORT_MASS_REF_RECORD=/fixture/reference.json "
        "REL_OUT=/fixture/out RID=fixture REL_CKPT=/fixture/checkpoints\n"
        'release_command\nprintf "%s\\n" "${RELEASE_ARGV[@]}"\n'
    )
    pair = run_driver_settings(
        tmp_path / "commands", {"ROUTE_A_CHECKS": checks}, release
    )
    plain = run_driver_settings(
        tmp_path / "commands", {"ROUTE_A_CHECKS": build_mode}, release
    )
    assert pair.returncode == 0, pair.stderr.decode()
    assert pair.stdout == plain.stdout
    started, run = _release_start(tmp_path / "release", checks=build_mode)
    assert started.returncode == 0, started.stdout + started.stderr
    recorded = (run / "release-dry-run.result").read_text().strip()
    assert recorded.startswith("returncode=") is (build_mode == "enforce")
    preflights, _ = _preflight_sections(tmp_path / "preflights", checks=build_mode)
    accepted = "0 2" if build_mode == "enforce" else "0 1 2"
    assert f"STAGE preflight-base accepts {accepted}\n" in preflights.stdout
    finished, _, calls = _release_stages(
        tmp_path / "stages", build_mode=build_mode, promotion_mode=promotion_mode
    )
    assert finished.returncode == 0, finished.stdout + finished.stderr
    verify = _call(calls, "microcosm-verify-release-build")
    assert verify["argv"][-2:] == ["--checks", f"promotion={promotion_mode}"]


@pytest.mark.parametrize(
    "value",
    [
        "build=report build=skip",
        "promotion=skip promotion=report",
        "enforce promotion=skip",
        "report skip",
        "build=relaxed",
        "pool=report",
        "build=report  promotion=skip",
    ],
)
def test_a_mode_pair_the_verifier_would_refuse_is_refused(
    tmp_path: Path, value: str
) -> None:
    """ROUTE_A_CHECKS follows the verifier's rules: one plain mode alone, or
    build= and promotion= at most once each."""
    result = run_driver_settings(tmp_path, {"ROUTE_A_CHECKS": value}, "\nexit 0\n")
    assert result.returncode == 64
    assert "ROUTE_A_CHECKS must be enforce, report or skip" in result.stderr.decode()


@pytest.mark.parametrize(
    ("overrides", "named"),
    [
        ({"ROUTE_A_CERTIFY": "1"}, "ROUTE_A_CERTIFY"),
        ({"ROUTE_A_CERTIFY": "0"}, "ROUTE_A_CERTIFY"),
        ({"ROUTE_A_CERTIFY_TIER": "evidence"}, "ROUTE_A_CERTIFY_TIER"),
        ({"ROUTE_A_CERTIFY_TIER": "gold"}, "ROUTE_A_CERTIFY_TIER"),
        (
            {"ROUTE_A_EVIDENCE_FAILURE_OWNERS": "/fixture/owners.json"},
            "ROUTE_A_EVIDENCE_FAILURE_OWNERS",
        ),
    ],
)
def test_route_a_refuses_the_retired_certification_settings(
    tmp_path: Path, overrides: dict[str, str], named: str
) -> None:
    """Route A certifies every run whose build mode is not skip, into the
    national release, so the settings that asked for certification or chose
    the evidence tier are refused by name, before the run root is made.
    ROUTE_A_CERTIFY_TIER=certified and an empty owners setting change
    nothing and are accepted."""
    result = run_driver_settings(tmp_path, overrides, "\necho STARTED\n")
    assert result.returncode == 64
    stderr = result.stderr.decode()
    assert f"{named} is refused" in stderr
    assert "STARTED" not in result.stdout.decode()
    accepted = run_driver_settings(
        tmp_path,
        {
            "ROUTE_A_CERTIFY": "",
            "ROUTE_A_CERTIFY_TIER": "certified",
            "ROUTE_A_EVIDENCE_FAILURE_OWNERS": "",
        },
        "\necho STARTED\n",
    )
    assert accepted.returncode == 0, accepted.stderr.decode()
    assert "STARTED" in accepted.stdout.decode()


def test_the_certify_option_is_refused_before_the_settings(tmp_path: Path) -> None:
    """--certify is refused by name, before the settings are read: every run
    certifies its build."""
    env = {**os.environ, "ROUTE_A_ENV": str(tmp_path / "absent.env")}
    result = subprocess.run(
        ["bash", str(ROUTE_A_TOOLS / "route_a.sh"), "--certify"],
        capture_output=True,
        env=env,
        timeout=20,
    )
    assert result.returncode == 64
    assert b"--certify is refused" in result.stderr
    assert b"missing settings" not in result.stderr
