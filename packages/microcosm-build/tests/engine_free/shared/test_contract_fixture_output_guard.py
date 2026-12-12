"""Exercise both fixture CLIs against disposable trees only."""

import importlib.util
from pathlib import Path

import pytest

from test_support.paths import paths_for


def _generate(root: Path) -> None:
    (root / "nested").mkdir(parents=True)
    (root / "index").write_bytes(b"fresh index")
    (root / "nested" / "item").write_bytes(b"fresh item")


@pytest.fixture(params=["release", "staging"])
def generator(request, monkeypatch):
    name = f"generate_{request.param}_contract_fixtures"
    path = paths_for("microcosm-build").repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_generate", _generate)
    return module


def _snapshot(root):
    """Include empty directories, links and external targets under the test root."""
    entries = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            content = path.readlink()
        elif path.is_file():
            content = path.read_bytes()
        else:
            content = None
        info = path.lstat()
        entries[path.relative_to(root)] = (info.st_ino, info.st_mtime_ns, content)
    return entries


@pytest.mark.parametrize(
    ("relative", "kind"),
    [
        ("extra", "file"),
        ("nested/extra", "file"),
        ("empty", "directory"),
        ("nested", "file"),
        ("index", "directory"),
        (".", "file"),
        (".", "directory-link"),
        (".", "dangling-link"),
        ("nested", "directory-link"),
        ("nested/item", "file-link"),
        ("nested/item", "dangling-link"),
    ],
)
def test_refuses_unowned_output(generator, tmp_path, relative, kind):
    output = tmp_path / "output"
    entry = output / relative
    entry.parent.mkdir(parents=True, exist_ok=True)
    if relative == "index":
        (output / "nested").mkdir()
        (output / "nested" / "item").write_bytes(b"old item")
    elif relative != ".":
        (output / "index").write_bytes(b"old index")
    if kind == "file":
        entry.write_bytes(b"keep me")
    elif kind == "directory":
        entry.mkdir()
    else:
        target = tmp_path / "outside"
        if kind == "directory-link" and relative == ".":
            _generate(target)
        elif kind == "directory-link":
            target.mkdir()
            (target / "item").write_bytes(b"outside")
        elif kind == "file-link":
            target.write_bytes(b"outside")
        entry.symlink_to(target, target_is_directory=kind == "directory-link")

    before = _snapshot(tmp_path)
    with pytest.raises(SystemExit, match="Refusing to replace"):
        generator.main(["--output", str(output)])
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("state", ["missing", "incomplete", "stale"])
def test_regenerates_owned_output(generator, tmp_path, monkeypatch, state):
    output = tmp_path / "output"
    if state != "missing":
        _generate(output)
        (output / "index").write_bytes(b"stale")
        if state == "incomplete":
            (output / "nested" / "item").unlink()

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", lambda path: pytest.fail(f"Read {path}"))
        assert generator.main(["--output", str(output)]) == 0
    assert (output / "index").read_bytes() == b"fresh index"
    assert (output / "nested" / "item").read_bytes() == b"fresh item"


@pytest.mark.parametrize("matches", [True, False])
def test_check_only_compares_contents(generator, tmp_path, matches):
    output = tmp_path / "output"
    _generate(output)
    if not matches:
        (output / "index").write_bytes(b"stale")
    before = _snapshot(tmp_path)
    args = ["--check", "--output", str(output)]
    if matches:
        assert generator.main(args) == 0
    else:
        with pytest.raises(SystemExit, match="not reproducible"):
            generator.main(args)
    assert _snapshot(tmp_path) == before
