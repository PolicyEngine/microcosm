"""Exercise the pool repinner without starting the engine or lock generator."""

import json
import subprocess
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from tools import repin_us_pool_engine_contracts as repin

_DIGEST = "a" * 64
_MODULE = (
    "# Keep this comment.\n"
    "POOL_REMAINING_STAGE_INPUT_MANIFEST_SHA256 = (\n"
    f'    "{_DIGEST}"\n)\n'
    '"""Pinned content digest of all 1,234 post-transfer consumer/input rows."""\n'
).encode()
_LOCK = b'{"synthetic": true}\n'


def _success(rows: int = 1234) -> subprocess.CompletedProcess[str]:
    payload = {
        "engine_version": "synthetic",
        "manifest_sha256": _DIGEST,
        "manifest_rows": rows,
    }
    return subprocess.CompletedProcess(["child"], 0, json.dumps(payload), "")


def _failure(message: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["child"], 1, "", message)


@pytest.fixture
def pool_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    module = tmp_path / "us_runtime" / "multispine_pool.py"
    lock = tmp_path / "us" / "engine_abi.lock.json"
    module.parent.mkdir()
    lock.parent.mkdir()
    module.write_bytes(_MODULE)
    lock.write_bytes(_LOCK)
    monkeypatch.setattr(repin, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(repin, "MODULE_PATH", module)

    def regenerate() -> subprocess.CompletedProcess[str]:
        lock.write_bytes(b'{"regenerated": true}\n')
        return subprocess.CompletedProcess(["generator"], 0, "", "")

    generator = Mock(side_effect=regenerate)
    monkeypatch.setattr(repin, "_regenerate_engine_abi_lock", generator)
    return module, lock, generator


@pytest.mark.parametrize(
    ("result", "outcome"),
    [
        pytest.param(_success(), nullcontext(), id="current"),
        pytest.param(
            _failure("generated lock is stale or non-canonical"),
            pytest.raises(SystemExit, match=r"us/engine_abi\.lock\.json"),
            id="stale-lock",
        ),
        pytest.param(
            _failure(f"Remaining-stage input manifest drifted. observed={'b' * 64}."),
            pytest.raises(SystemExit, match="contracts are stale"),
            id="stale-contract",
        ),
        pytest.param(
            _success(1235),
            pytest.raises(SystemExit, match="manifest row count"),
            id="row-count",
        ),
        pytest.param(
            _failure("unexpected failure"),
            pytest.raises(SystemExit, match="child failed"),
            id="unexpected",
        ),
        pytest.param(
            KeyboardInterrupt(), pytest.raises(KeyboardInterrupt), id="interrupt"
        ),
    ],
)
def test_check_never_writes(
    pool_files, monkeypatch: pytest.MonkeyPatch, result, outcome
) -> None:
    module, lock, generator = pool_files
    child = Mock(side_effect=[result, _success()])
    monkeypatch.setattr(repin, "_run_child", child)

    # A rewrite of identical text would pass both byte comparisons.
    writes = []
    original_open = Path.open

    def track_open(path, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            writes.append(path)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    with outcome:
        assert repin.main(["--check"]) == 0

    assert writes == []
    assert module.read_bytes() == _MODULE
    assert lock.read_bytes() == _LOCK
    child.assert_called_once_with()
    generator.assert_not_called()


@pytest.mark.parametrize("rows", [1234, 1235])
def test_write_regenerates_stale_lock_and_retries(
    pool_files, monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    module, lock, generator = pool_files
    child = Mock(
        side_effect=[
            _failure("generated lock is stale or non-canonical"),
            _success(rows),
        ]
    )
    monkeypatch.setattr(repin, "_run_child", child)

    assert repin.main([]) == 0
    generator.assert_called_once_with()
    assert child.call_count == 2
    assert lock.read_bytes() == b'{"regenerated": true}\n'
    assert module.read_bytes() == _MODULE.replace(b"1,234", f"{rows:,}".encode())
