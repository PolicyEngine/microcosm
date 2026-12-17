"""Exercise the feed builder with local repositories and a stand-in CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_support.git_repositories import (
    NO_BACKGROUND_MAINTENANCE,
    NO_BACKGROUND_MAINTENANCE_ENV,
)
from tools import build_us_chronicle_feed as feed


def _checkout(root: Path) -> str:
    root.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *NO_BACKGROUND_MAINTENANCE, *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    (root / "README").write_text(root.name)
    git("add", "README")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "--no-gpg-sign",
        "-qm",
        root.name,
    )
    return git("rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("name", "relative"),
    [("GIT_DIR", ".git"), ("GIT_WORK_TREE", "."), ("GIT_INDEX_FILE", ".git/index")],
)
def test_require_checkout_checks_the_named_tree(tmp_path, monkeypatch, name, relative):
    root = tmp_path / "chronicle"
    other = tmp_path / "other"
    commit = _checkout(root)
    other_commit = _checkout(other)
    monkeypatch.setenv(name, str(other / relative))

    feed.require_checkout(root, commit)
    with pytest.raises(SystemExit, match="not the scope's commit"):
        feed.require_checkout(root, other_commit)

    (root / "README").write_text("edited")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        feed.require_checkout(root, commit)


# Put the intended package after PYTHONPATH, as with an installed package.
_STAND_IN = """
import json
import os
import sys
from pathlib import Path

sys.path.append(str(Path.cwd() / "src"))
import feed_sentinel

out = Path(sys.argv[sys.argv.index("--out") + 1])
out.mkdir()
(out / "probe.json").write_text(json.dumps({
    "origin": feed_sentinel.__file__,
    "inherited": sorted(set(sys.argv[1].split(",")) & os.environ.keys()),
    "marker": os.environ.get("FEED_TEST_MARKER"),
    "config": os.environ.get("GIT_CONFIG_COUNT"),
    "options": os.environ.get("GIT_CONFIG_PARAMETERS"),
}))
if sys.argv[2] == "build-consumer-artifact":
    (out / "manifest.json").write_text("{}")
    (out / "consumer_facts.jsonl").write_bytes(b"")
"""


@pytest.mark.parametrize("stage", ["bundle", "artifact"])
def test_chronicle_uses_its_own_package(tmp_path, monkeypatch, stage):
    root = tmp_path / "chronicle"
    decoy = tmp_path / "other"
    for base in (root / "src", decoy):
        package = base / "feed_sentinel"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
    script = tmp_path / "stand_in.py"
    script.write_text(_STAND_IN)
    out = tmp_path / "out"
    inherited = {
        "GIT_DIR": str(decoy / ".git"),
        "GIT_WORK_TREE": str(decoy),
        "GIT_INDEX_FILE": str(decoy / ".git/index"),
        "GIT_QUARANTINE_PATH": str(decoy),
        "PYTHONPATH": str(decoy),
        "PYTHONHOME": sys.base_prefix,
        "PYTHONUSERBASE": str(decoy),
        "PYTHONSTARTUP": str(decoy / "startup.py"),
        "PYTHONEXECUTABLE": sys.executable,
        "PYTHONPLATLIBDIR": sys.platlibdir,
        "PYTHONINSPECT": "",
        "VIRTUAL_ENV": str(decoy),
        "CONDA_PREFIX": str(decoy),
        "UV_PROJECT_ENVIRONMENT": str(decoy),
        "UV_PROJECT": str(decoy),
        "UV_NO_PROJECT": "1",
        "UV_PYTHON": sys.executable,
        "UV_ENV_FILE": str(decoy / "env"),
    }
    options = "'core.quotepath'='false'"
    for name, value in (inherited | NO_BACKGROUND_MAINTENANCE_ENV).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", options)
    monkeypatch.setenv("FEED_TEST_MARKER", "kept")

    command = (sys.executable, str(script), ",".join(inherited))
    if stage == "bundle":
        feed.run_bundle(command, root, 2024, ["packages/test"], out)
    else:
        facts = tmp_path / "facts.jsonl"
        facts.touch()
        feed.build_artifact(command, root, facts, out)

    probe = json.loads((out / "probe.json").read_text())
    assert Path(probe["origin"]) == root / "src/feed_sentinel/__init__.py"
    assert probe["inherited"] == []
    assert probe["marker"] == "kept"
    assert probe["config"] == NO_BACKGROUND_MAINTENANCE_ENV["GIT_CONFIG_COUNT"]
    assert probe["options"] == options
    assert os.environ["PYTHONPATH"] == str(decoy)


def test_missing_git_keeps_git_settings_but_still_filters_python(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("GIT_DIR", "other")
    monkeypatch.setenv("PYTHONPATH", "other")
    monkeypatch.setenv("__PYVENV_LAUNCHER__", "other")
    env = feed._chronicle_environment()
    assert env["GIT_DIR"] == "other"
    assert "PYTHONPATH" not in env
    assert "__PYVENV_LAUNCHER__" not in env
