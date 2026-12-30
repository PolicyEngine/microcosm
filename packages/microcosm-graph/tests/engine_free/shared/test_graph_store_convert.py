"""``python -m microcosm.graph.store_convert`` converts a store in place.

Each test starts from a store that the reference copy of the earlier writer
built, in the layout `microcosm-graph-content-store-v1`: column, frame, bytes
and JSON objects, two of which hold an identical payload. The converter must
keep every payload table and byte, finish a conversion that stopped after any
one move, copy or ``meta.json`` replacement when it is run again, and convert
back to the earlier store byte for byte.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.graph.store_convert as store_convert
from microcosm.frame import Frame
from microcosm.graph.store import ContentStore, StoreCorrupt, StoreUnavailable
from test_support.microcosm_graph.earlier_content_store import (
    EARLIER_STORE_FORMAT,
    EarlierFormatStore,
)
from test_support.paths import paths_for

_PATHS = paths_for("microcosm-graph")
if "_toy" not in sys.modules:
    _SPEC = importlib.util.spec_from_file_location("_toy", _PATHS.tests / "_toy.py")
    _TOY = importlib.util.module_from_spec(_SPEC)
    sys.modules["_toy"] = _TOY
    _SPEC.loader.exec_module(_TOY)
toy = sys.modules["_toy"]

_STORE_FORMAT = "microcosm-graph-content-store-v2"


def _key(character: str) -> str:
    return character * 64


_IDS = pd.Index([11, 12, 13], name="person_id")
_SHARED_VALUES = pd.Series([1.5, -0.0, np.nan], index=_IDS, dtype="float64")


def _frame(source: Path) -> Frame:
    return toy.read_toy_frame(source)


def _earlier_store(root: Path, fixtures: Path) -> dict[str, object]:
    """Write the earlier store's objects at ``root``; return what each holds."""
    store = EarlierFormatStore(root)
    labels = pd.Series(["alpha", pd.NA, "nul\0inside"], index=_IDS, dtype="string")
    flags = pd.Series([True, pd.NA, False], index=_IDS, dtype="boolean")
    store.put_column(_key("1"), _SHARED_VALUES, declared_dtype="float64")
    # The same values and ids under another key: the converter moves the
    # second object's files over the identical files the first one moved.
    store.put_column(_key("e"), _SHARED_VALUES, declared_dtype="float64")
    store.put_column(_key("5"), labels, declared_dtype="string")
    store.put_column(_key("8"), flags, declared_dtype="boolean")
    store.put_frame(_key("a"), _frame(fixtures))
    store.put_bytes(_key("c"), b"opaque \x00 bytes")
    store.put_json(_key("f"), {"answer": 42, "label": "cached record"})
    # A folder beside objects/, such as a UK full build's attempts, is not
    # the converter's to touch.
    (root / "uk-full-attempts").mkdir()
    (root / "uk-full-attempts" / "attempt.json").write_text('{"kept": true}')
    return {
        _key("1"): _SHARED_VALUES,
        _key("e"): _SHARED_VALUES,
        _key("5"): labels,
        _key("8"): flags,
        _key("a"): "frame",
        _key("c"): b"opaque \x00 bytes",
        _key("f"): {"answer": 42, "label": "cached record"},
    }


@pytest.fixture
def earlier(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    fixtures = toy.toy_sources(tmp_path / "fixtures")["survey"]
    root = tmp_path / "earlier"
    return root, _earlier_store(root, fixtures)


def _tree(root: Path) -> dict[str, bytes | None]:
    """Every folder and file under ``root``, files with their bytes."""
    tree: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        tree[relative] = path.read_bytes() if path.is_file() else None
    return tree


def _objects_tree(root: Path) -> dict[str, bytes | None]:
    return {
        name: content
        for name, content in _tree(root).items()
        if name == "objects" or name.startswith("objects/")
    }


def _meta(root: Path, key: str) -> dict:
    return json.loads(
        (root / "objects" / key[:2] / key / "meta.json").read_text(encoding="utf-8")
    )


def _object_keys(root: Path) -> list[str]:
    return sorted(path.parent.name for path in root.glob("objects/*/*/meta.json"))


def _copy(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination


def _counting_replace(
    monkeypatch: pytest.MonkeyPatch, *, stop_at: int | None = None
) -> list[int]:
    """Count ``os.replace`` calls, raising instead of the ``stop_at``-th."""
    real_replace = os.replace
    calls = [0]

    def replace(source, destination) -> None:
        calls[0] += 1
        if calls[0] == stop_at:
            raise OSError(f"stopped at replacement {calls[0]}")
        real_replace(source, destination)

    monkeypatch.setattr(store_convert.os, "replace", replace)
    return calls


def _assert_loads(root: Path, contents: dict[str, object], fixtures: Path) -> None:
    store = ContentStore(root)
    for key, expected in contents.items():
        if isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(
                store.load_column(key), expected, check_exact=True
            )
        elif isinstance(expected, bytes):
            assert store.load_bytes(key) == expected
        elif isinstance(expected, dict):
            assert store.load_json(key) == expected
        else:
            loaded = store.load_frame(key)
            original = _frame(fixtures)
            for entity in original.entities:
                pd.testing.assert_frame_equal(
                    loaded.table(entity), original.table(entity), check_exact=True
                )


def test_conversion_keeps_every_payload_table_and_byte(
    earlier: tuple[Path, dict[str, object]], tmp_path: Path
) -> None:
    root, contents = earlier
    before = {key: _meta(root, key) for key in _object_keys(root)}
    files = {
        (key, name): (root / "objects" / key[:2] / key / name).read_bytes()
        for key, metadata in before.items()
        for name in metadata["payloads"]
    }
    beside = (root / "uk-full-attempts" / "attempt.json").read_bytes()

    summary = store_convert.convert_store(root)

    assert summary.objects == len(before)
    assert summary.files == len(files)
    assert summary.bytes == sum(len(data) for data in files.values())
    store = ContentStore(root)
    for key, metadata in before.items():
        after = _meta(root, key)
        assert after == {**metadata, "format": _STORE_FORMAT}
        assert store.metadata(key)["payloads"] == metadata["payloads"]
        assert [path.name for path in store.object_path(key).iterdir()] == ["meta.json"]
        for name in metadata["payloads"]:
            assert store.payload_path(key, name).read_bytes() == files[(key, name)]
    # The two objects with identical payloads now share their files.
    for name in before[_key("1")]["payloads"]:
        assert store.payload_path(_key("1"), name) == store.payload_path(
            _key("e"), name
        )
    assert (root / "uk-full-attempts" / "attempt.json").read_bytes() == beside
    assert list(store.tmp.iterdir()) == []
    _assert_loads(root, contents, toy.toy_sources(tmp_path / "again")["survey"])


def test_a_conversion_stopped_at_any_step_finishes_when_run_again(
    earlier: tuple[Path, dict[str, object]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _contents = earlier
    finished = _copy(root, tmp_path / "finished")
    with monkeypatch.context() as counting:
        calls = _counting_replace(counting)
        store_convert.convert_store(finished)
    expected = _tree(finished)
    assert calls[0] > len(_object_keys(root))

    for stop_at in range(1, calls[0] + 1):
        case = _copy(root, tmp_path / f"stopped-{stop_at}")
        with monkeypatch.context() as stopped:
            _counting_replace(stopped, stop_at=stop_at)
            with pytest.raises(OSError, match=f"stopped at replacement {stop_at}"):
                store_convert.convert_store(case)
        store_convert.convert_store(case)
        assert _tree(case) == expected, stop_at
        shutil.rmtree(case)


def test_converting_back_gives_the_earlier_store_byte_for_byte(
    earlier: tuple[Path, dict[str, object]],
) -> None:
    root, _contents = earlier
    original = _objects_tree(root)
    beside = _tree(root / "uk-full-attempts")

    store_convert.convert_store(root)
    summary = store_convert.convert_store_back(root)

    assert summary.objects == len(_object_keys(root))
    assert _objects_tree(root) == original
    assert not (root / "payloads").exists()
    assert list((root / "tmp").iterdir()) == []
    assert _tree(root / "uk-full-attempts") == beside
    for key in _object_keys(root):
        assert _meta(root, key)["format"] == EARLIER_STORE_FORMAT


def test_converting_back_stopped_at_any_step_finishes_when_run_again(
    earlier: tuple[Path, dict[str, object]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _contents = earlier
    original = _tree(root)
    converted = _copy(root, tmp_path / "converted")
    store_convert.convert_store(converted)
    finished = _copy(converted, tmp_path / "finished")
    with monkeypatch.context() as counting:
        calls = _counting_replace(counting)
        store_convert.convert_store_back(finished)
    assert _tree(finished) == original
    assert calls[0] > len(_object_keys(root))

    for stop_at in range(1, calls[0] + 1):
        case = _copy(converted, tmp_path / f"stopped-{stop_at}")
        with monkeypatch.context() as stopped:
            _counting_replace(stopped, stop_at=stop_at)
            with pytest.raises(OSError, match=f"stopped at replacement {stop_at}"):
                store_convert.convert_store_back(case)
        store_convert.convert_store_back(case)
        assert _tree(case) == original, stop_at
        shutil.rmtree(case)


def test_a_conversion_back_finishes_a_stopped_conversion(
    earlier: tuple[Path, dict[str, object]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--to-v1`` also undoes a conversion that stopped part-way."""
    root, _contents = earlier
    original = _tree(root)
    with monkeypatch.context() as stopped:
        _counting_replace(stopped, stop_at=5)
        with pytest.raises(OSError, match="stopped at replacement 5"):
            store_convert.convert_store(root)

    store_convert.convert_store_back(root)

    assert _tree(root) == original


def test_a_damaged_payload_stops_its_object_and_names_its_file(
    earlier: tuple[Path, dict[str, object]],
) -> None:
    root, _contents = earlier
    damaged_key = _key("8")
    folder = root / "objects" / damaged_key[:2] / damaged_key
    path = folder / "values.npy"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    unconverted = _tree(folder)

    relative = path.relative_to(root).as_posix()
    with pytest.raises(StoreCorrupt) as caught:
        store_convert.convert_store(root)

    assert str(caught.value) == (
        f"Stored object {damaged_key}: payload 'values.npy' failed its "
        f"size/SHA-256 check ({relative})."
    )
    # Objects are taken in key order; nothing of the damaged object moved.
    assert _tree(folder) == unconverted
    for key in _object_keys(root):
        expected = _STORE_FORMAT if key < damaged_key else EARLIER_STORE_FORMAT
        assert _meta(root, key)["format"] == expected, key
    assert list((root / "tmp").iterdir()) == []


def test_running_the_conversion_twice_changes_nothing(
    earlier: tuple[Path, dict[str, object]],
) -> None:
    root, _contents = earlier
    store_convert.convert_store(root)
    converted = _tree(root)

    summary = store_convert.convert_store(root)

    assert (summary.objects, summary.files, summary.bytes) == (0, 0, 0)
    assert summary.unchanged == len(_object_keys(root))
    assert _tree(root) == converted


def test_the_conversion_checks_objects_already_converted(
    earlier: tuple[Path, dict[str, object]],
) -> None:
    root, _contents = earlier
    store_convert.convert_store(root)
    store = ContentStore(root)
    store.payload_path(_key("c"), "payload.bin").unlink()

    with pytest.raises(StoreCorrupt, match=re.escape("payloads/")):
        store_convert.convert_store(root)


def test_after_the_command_a_run_reads_every_step_as_a_hit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = toy.toy_sources(tmp_path / "sources")
    graph = toy.Graph(
        "toy",
        (toy.SOURCE,),
        (
            toy.CREATE,
            toy.derive("resources", ("age", "income"), "resources", scale=1.5),
            toy.select_node(),
            toy.POOL,
            toy.calibrated_node(),
        ),
    )
    root = tmp_path / "run" / "store"
    first = toy.run_toy(
        graph, tmp_path / "run", sources=sources, store=EarlierFormatStore(root)
    )
    tables = {key: _meta(root, key)["payloads"] for key in _object_keys(root)}
    with pytest.raises(StoreUnavailable, match=re.escape(str(root))):
        toy.run_toy(graph, tmp_path / "run", sources=sources, store=ContentStore(root))

    assert store_convert.main([str(root)]) == 0
    printed = capsys.readouterr().out
    assert f"Converted {len(tables)} objects" in printed
    assert str(root) in printed

    store = ContentStore(root)
    for key, table in tables.items():
        assert store.metadata(key)["payloads"] == table
    registry = toy.toy_registry()
    second = toy.run_toy(
        graph, tmp_path / "run", sources=sources, registry=registry, store=store
    )
    assert second.misses() == set()
    assert toy.total_calls(registry) == 0
    assert second.manifest.key == first.manifest.key


def test_the_command_converts_back_and_reports_errors(
    earlier: tuple[Path, dict[str, object]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, _contents = earlier
    original = _tree(root)
    assert store_convert.main([str(root)]) == 0
    assert store_convert.main(["--to-v1", str(root)]) == 0
    printed = capsys.readouterr().out
    assert "copied" in printed and EARLIER_STORE_FORMAT in printed
    assert _tree(root) == original

    missing = tmp_path / "no-store"
    assert store_convert.main([str(missing)]) == 1
    assert "objects" in capsys.readouterr().err


def test_an_unknown_format_is_refused_before_anything_moves(
    earlier: tuple[Path, dict[str, object]],
) -> None:
    root, _contents = earlier
    meta_path = root / "objects" / _key("1")[:2] / _key("1") / "meta.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["format"] = "microcosm-graph-content-store-v9"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    before = _tree(root)

    with pytest.raises(StoreUnavailable, match="v9"):
        store_convert.convert_store(root)
    assert _tree(root) == before


def test_converting_back_refuses_a_damaged_shared_file(
    earlier: tuple[Path, dict[str, object]],
) -> None:
    """The copy is hashed as it is read; a damaged one never reaches a folder."""
    root, _contents = earlier
    store_convert.convert_store(root)
    damaged_key = _key("c")
    damaged = ContentStore(root).payload_path(damaged_key, "payload.bin")
    data = bytearray(damaged.read_bytes())
    data[0] ^= 0x01
    damaged.write_bytes(bytes(data))
    folder = root / "objects" / damaged_key[:2] / damaged_key

    relative = damaged.relative_to(root).as_posix()
    with pytest.raises(StoreCorrupt) as caught:
        store_convert.convert_store_back(root)

    assert str(caught.value) == (
        f"Stored object {damaged_key}: payload 'payload.bin' failed its "
        f"size/SHA-256 check ({relative})."
    )
    assert [path.name for path in folder.iterdir()] == ["meta.json"]
    assert _meta(root, damaged_key)["format"] == _STORE_FORMAT
    assert list((root / "tmp").iterdir()) == []


def test_converting_back_copies_nothing_of_an_object_with_a_damaged_payload(
    earlier: tuple[Path, dict[str, object]],
) -> None:
    """Every copy of one object is checked before any reaches its folder."""
    root, _contents = earlier
    store_convert.convert_store(root)
    damaged_key = _key("8")
    names = list(_meta(root, damaged_key)["payloads"])
    assert len(names) > 1 and names[-1] == "values.npy"
    damaged = ContentStore(root).payload_path(damaged_key, "values.npy")
    data = bytearray(damaged.read_bytes())
    data[-1] ^= 0x01
    damaged.write_bytes(bytes(data))
    folder = root / "objects" / damaged_key[:2] / damaged_key

    relative = damaged.relative_to(root).as_posix()
    with pytest.raises(StoreCorrupt) as caught:
        store_convert.convert_store_back(root)

    assert str(caught.value) == (
        f"Stored object {damaged_key}: payload 'values.npy' failed its "
        f"size/SHA-256 check ({relative})."
    )
    assert [path.name for path in folder.iterdir()] == ["meta.json"]
    assert _meta(root, damaged_key)["format"] == _STORE_FORMAT
    assert list((root / "tmp").iterdir()) == []


def test_a_conversion_after_a_stopped_conversion_back_names_the_command(
    earlier: tuple[Path, dict[str, object]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An object holding copies beside a new meta.json points to ``--to-v1``."""
    root, _contents = earlier
    store_convert.convert_store(root)
    with monkeypatch.context() as stopped:
        _counting_replace(stopped, stop_at=2)
        with pytest.raises(OSError, match="stopped at replacement 2"):
            store_convert.convert_store_back(root)

    with pytest.raises(StoreCorrupt) as caught:
        store_convert.convert_store(root)

    message = str(caught.value)
    assert f"Stored object {_key('1')} holds " in message
    assert f"python -m microcosm.graph.store_convert --to-v1 {root}" in message
    store_convert.convert_store_back(root)
    store_convert.convert_store(root)


# Ends the process at its first matching os.replace with no cleanup, as a kill
# or a power loss does: no finally block runs.
_KILLED_CONVERSION = """
import os
import sys
from pathlib import Path

import microcosm.graph.store_convert as store_convert

root, direction, stop_at = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
real_replace = os.replace


def replace(source, destination):
    if (Path(destination).name == "meta.json") == (stop_at == "meta.json"):
        os._exit(3)
    real_replace(source, destination)


os.replace = replace
if direction == "forward":
    store_convert.convert_store(root)
else:
    store_convert.convert_store_back(root)
"""


@pytest.mark.parametrize(
    ("direction", "stop_at"), [("forward", "meta.json"), ("back", "payload")]
)
def test_a_conversion_killed_part_way_leaves_nothing_once_run_again(
    earlier: tuple[Path, dict[str, object]],
    tmp_path: Path,
    direction: str,
    stop_at: str,
) -> None:
    root, _contents = earlier
    if direction == "forward":
        finished = _copy(root, tmp_path / "finished")
        store_convert.convert_store(finished)
        expected = _tree(finished)
    else:
        expected = _tree(root)
        store_convert.convert_store(root)

    killed = subprocess.run(
        [sys.executable, "-c", _KILLED_CONVERSION, str(root), direction, stop_at],
        check=False,
    )
    assert killed.returncode == 3
    if direction == "forward":
        store_convert.convert_store(root)
    else:
        store_convert.convert_store_back(root)

    assert _tree(root) == expected


def test_an_unreadable_payload_names_its_object(
    earlier: tuple[Path, dict[str, object]],
) -> None:
    root, _contents = earlier
    key = _key("5")
    name = sorted(_meta(root, key)["payloads"])[-1]
    path = root / "objects" / key[:2] / key / name
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("this user reads a file whatever its permissions")
        with pytest.raises(StoreCorrupt) as caught:
            store_convert.convert_store(root)
    finally:
        path.chmod(0o644)

    relative = path.relative_to(root).as_posix()
    assert str(caught.value) == (
        f"Stored object {key}: payload {name!r} cannot be read ({relative})."
    )
