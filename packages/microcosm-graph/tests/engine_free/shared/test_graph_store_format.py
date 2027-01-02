"""The store keeps each distinct payload file once, under ``payloads/``.

`microcosm-graph-content-store-v2` stores an object's ``meta.json`` alone in
its folder and each payload's bytes at ``payloads/<first two hex digits>/
<SHA-256>``. These tests check that the payload tables and run evidence are
the earlier format's, that an object of the earlier format is refused with
the command that converts its store, and that a damaged shared file is
written again by the runs that replace damaged files today.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import re
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.graph.store as store_module
from microcosm.graph import (
    collect_execution_evidence,
    graph_schema,
    record_run_binding,
    save_run_evidence,
)
from microcosm.graph.store import (
    ContentStore,
    StoreCorrupt,
    StoreMiss,
    StoreUnavailable,
)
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

_OBJECT_KEY = re.compile(r"Stored object ([0-9a-f]{64})")


def _key(character: str) -> str:
    return character * 64


def _structural_graph():
    """CREATE, a FILTER, an EXPAND with its claim, and two REWEIGHT steps."""
    return toy.Graph(
        "toy",
        (toy.SOURCE,),
        (
            toy.CREATE,
            toy.derive("resources", ("age", "income"), "resources", scale=1.5),
            toy.select_node(),
            *toy.entrant_expand_node(),
            toy.POOL,
            toy.calibrated_node(),
        ),
    )


def _payload_files(store: ContentStore) -> set[Path]:
    return {path for path in store.payloads.rglob("*") if path.is_file()}


def _object_keys(store: ContentStore) -> list[str]:
    return sorted(path.parent.name for path in store.objects.glob("*/*/meta.json"))


def _metadata_without_format(store: ContentStore, key: str) -> dict:
    metadata = json.loads(
        (store.object_path(key) / "meta.json").read_text(encoding="utf-8")
    )
    metadata.pop("format")
    return metadata


def _shared_payload(store: ContentStore, manifest) -> tuple[str, str, str]:
    """A frame payload that a column object of the same step also names.

    Returns the frame's key, the column object's key and the shared SHA-256.
    """
    for receipt in manifest.nodes.values():
        if not receipt.frame_key:
            continue
        frame_digests = {
            record["sha256"]
            for record in store.metadata(receipt.frame_key)["payloads"].values()
        }
        for column_key in receipt.artifacts.values():
            for record in store.metadata(column_key)["payloads"].values():
                if record["sha256"] in frame_digests:
                    return receipt.frame_key, column_key, record["sha256"]
    raise AssertionError("no column object shares a payload file with its frame")


def _damage(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))


def _relative_payload_name(digest: str) -> str:
    return f"payloads/{digest[:2]}/{digest}"


def test_two_objects_with_an_identical_payload_share_one_file(tmp_path: Path) -> None:
    store = ContentStore(tmp_path / "store")
    values = pd.Series([1.5, -0.0, 2.5], index=pd.Index([7, 8, 9], name="person_id"))
    store.put_column(_key("a"), values, declared_dtype="float64")
    store.put_column(_key("b"), values, declared_dtype="float64")

    first = store.payload_path(_key("a"), "values.npy")
    second = store.payload_path(_key("b"), "values.npy")
    assert first == second
    digest = store.metadata(_key("a"))["payloads"]["values.npy"]["sha256"]
    assert first == store.root / _relative_payload_name(digest)
    # The values, the ids' values and nothing else: each stored once.
    assert len(_payload_files(store)) == 2
    for key in (_key("a"), _key("b")):
        assert [path.name for path in store.object_path(key).iterdir()] == ["meta.json"]
        pd.testing.assert_series_equal(store.load_column(key), values, check_exact=True)


def test_evict_removes_the_object_and_leaves_the_shared_file(tmp_path: Path) -> None:
    store = ContentStore(tmp_path / "store")
    values = pd.Series([1, 2, 3], dtype="int64")
    store.put_column(_key("a"), values, declared_dtype="int64")
    store.put_column(_key("b"), values, declared_dtype="int64")
    shared = store.payload_path(_key("a"), "values.npy")

    assert store.evict(_key("a"))

    assert not store.has(_key("a"))
    assert shared.is_file()
    pd.testing.assert_series_equal(store.load_column(_key("b")), values)
    with pytest.raises(StoreMiss):
        store.load_column(_key("a"))


def test_a_partly_written_payload_under_tmp_is_never_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ContentStore(tmp_path / "store")
    payload = b"the whole payload"

    def stop_before_publishing(source, destination) -> None:
        # The writer stops with its file half written under tmp/.
        Path(source).write_bytes(payload[: len(payload) // 2])
        raise OSError("stopped while publishing a payload")

    with monkeypatch.context() as stopped:
        stopped.setattr(store_module.os, "replace", stop_before_publishing)
        with pytest.raises(OSError, match="stopped while publishing"):
            store.put_bytes(_key("c"), payload)

    # The payload is published before meta.json, so no object names it.
    assert not store.has(_key("c"))
    assert _payload_files(store) == set()
    with pytest.raises(StoreMiss):
        store.load_bytes(_key("c"))

    # A new instance, as a new process would be, writes the whole file.
    rerun = ContentStore(tmp_path / "store")
    rerun.put_bytes(_key("c"), payload)
    assert rerun.load_bytes(_key("c")) == payload
    assert rerun.payload_path(_key("c"), "payload.bin").read_bytes() == payload
    assert list(rerun.tmp.iterdir()) == []


def test_an_object_folder_must_hold_only_its_metadata(tmp_path: Path) -> None:
    store = ContentStore(tmp_path / "store")
    store.put_bytes(_key("d"), b"payload")
    (store.object_path(_key("d")) / "payload.bin").write_bytes(b"payload")

    with pytest.raises(StoreCorrupt) as caught:
        store.load_bytes(_key("d"))
    assert str(caught.value) == (
        f"Stored object {_key('d')} holds 'payload.bin' beside meta.json; its "
        "payloads belong under payloads/. A conversion back that stopped "
        "part-way leaves copies here: finish it with "
        f"python -m microcosm.graph.store_convert --to-v1 {store.root}, then "
        "convert the store again."
    )


def test_the_converter_command_in_a_message_is_quoted_for_the_shell(
    tmp_path: Path,
) -> None:
    root = tmp_path / "a store"
    EarlierFormatStore(root).put_bytes(_key("a"), b"payload")

    with pytest.raises(StoreUnavailable) as caught:
        ContentStore(root).load_bytes(_key("a"))

    assert str(caught.value).endswith(
        f"python -m microcosm.graph.store_convert {shlex.quote(str(root))}"
    )


def test_a_missing_payload_file_is_corrupt_and_names_its_file(tmp_path: Path) -> None:
    store = ContentStore(tmp_path / "store")
    store.put_bytes(_key("e"), b"payload")
    path = store.payload_path(_key("e"), "payload.bin")
    path.unlink()

    relative = path.relative_to(store.root).as_posix()
    with pytest.raises(StoreCorrupt, match=re.escape(relative)):
        store.load_bytes(_key("e"))


def test_a_damaged_payload_is_corrupt_and_names_its_file(tmp_path: Path) -> None:
    store = ContentStore(tmp_path / "store")
    store.put_bytes(_key("f"), b"payload bytes")
    path = store.payload_path(_key("f"), "payload.bin")
    _damage(path)

    relative = path.relative_to(store.root).as_posix()
    expected = (
        f"Stored object {_key('f')}: payload 'payload.bin' failed its "
        f"size/SHA-256 check ({relative})."
    )
    with pytest.raises(StoreCorrupt) as caught:
        ContentStore(tmp_path / "store").load_bytes(_key("f"))
    assert str(caught.value) == expected


def test_an_unreadable_payload_is_written_again_by_the_same_instance(
    tmp_path: Path,
) -> None:
    """A check that cannot read a file stops trusting it, as a failed hash does."""
    store = ContentStore(tmp_path / "store")
    values = pd.Series([1.0, 2.0], dtype="float64")
    store.put_column(_key("a"), values, declared_dtype="float64")
    path = store.payload_path(_key("a"), "values.npy")
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("this user reads a file whatever its permissions")
        relative = path.relative_to(store.root).as_posix()
        with pytest.raises(StoreCorrupt) as caught:
            store.metadata(_key("a"))
        assert str(caught.value) == (
            f"Stored object {_key('a')}: payload 'values.npy' cannot be read "
            f"({relative})."
        )

        store.put_column(_key("b"), values, declared_dtype="float64")

        assert os.access(path, os.R_OK)
    finally:
        if path.exists():
            path.chmod(0o644)
    pd.testing.assert_series_equal(
        ContentStore(tmp_path / "store").load_column(_key("b")),
        values,
        check_exact=True,
    )


def test_a_shortened_file_is_written_again_by_the_instance_that_wrote_it(
    tmp_path: Path,
) -> None:
    """A file of the wrong size is written again, even by the instance that
    wrote or checked its SHA-256: the writer already has the size."""
    store = ContentStore(tmp_path / "store")
    values = pd.Series([1.5, 2.5, 3.5], dtype="float64")
    store.put_column(_key("a"), values, declared_dtype="float64")
    path = store.payload_path(_key("a"), "values.npy")
    original = path.read_bytes()
    path.write_bytes(original[:-8])

    store.put_column(_key("b"), values, declared_dtype="float64")

    assert path.read_bytes() == original
    pd.testing.assert_series_equal(
        ContentStore(tmp_path / "store").load_column(_key("b")),
        values,
        check_exact=True,
    )


def test_an_object_of_the_earlier_format_names_the_converter(tmp_path: Path) -> None:
    root = tmp_path / "store"
    earlier = EarlierFormatStore(root)
    earlier.put_column(
        _key("a"), pd.Series([1.0, 2.0], dtype="float64"), declared_dtype="float64"
    )
    earlier.put_json(_key("b"), {"answer": 42})
    store = ContentStore(root)

    expected = (
        f"Stored object {_key('a')} is in the earlier store format "
        f"'{EARLIER_STORE_FORMAT}'. Convert its store once, while no run uses "
        f"it: python -m microcosm.graph.store_convert {root}"
    )
    for read in (
        lambda: store.load_column(_key("a")),
        lambda: store.metadata(_key("a")),
    ):
        with pytest.raises(StoreUnavailable) as caught:
            read()
        assert str(caught.value) == expected
    with pytest.raises(StoreUnavailable, match="store_convert"):
        store.load_json(_key("b"))

    # A graph run on such a store stops with the same message: it is never
    # treated as a miss and computed again.
    sources = toy.toy_sources(tmp_path / "sources", name="source")
    toy.run_toy(
        toy.small_graph(),
        tmp_path / "earlier-run",
        sources={"survey": sources["survey"]},
        store=EarlierFormatStore(tmp_path / "earlier-run" / "store"),
    )
    registry = toy.toy_registry()
    with pytest.raises(
        StoreUnavailable, match="python -m microcosm.graph.store_convert"
    ):
        toy.run_toy(
            toy.small_graph(),
            tmp_path / "earlier-run",
            sources={"survey": sources["survey"]},
            registry=registry,
            store=ContentStore(tmp_path / "earlier-run" / "store"),
        )
    assert toy.total_calls(registry) == 0


def _without_run_metadata(manifest):
    """The manifest with its run metadata fixed: times, host and wall times.

    The two runs compared differ in those, and the project compares runs with
    them excluded.
    """
    return dataclasses.replace(
        manifest,
        nodes={
            node_id: dataclasses.replace(receipt, wall_time=0.0)
            for node_id, receipt in manifest.nodes.items()
        },
        started_at="",
        finished_at="",
        host="",
        populations={},
        mass_ledgers=dict(manifest.mass_ledgers),
        source_identities=dict(manifest.source_identities),
        verification_epoch={},
    )


def _evidence_files(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def test_payload_tables_and_run_evidence_equal_the_earlier_formats(
    tmp_path: Path,
) -> None:
    sources = toy.toy_sources(tmp_path / "sources", name="source")
    graph = _structural_graph()
    current = toy.run_toy(
        graph,
        tmp_path / "current",
        sources={"survey": sources["survey"]},
        store=ContentStore(tmp_path / "current" / "store"),
    )
    earlier = toy.run_toy(
        graph,
        tmp_path / "earlier",
        sources={"survey": sources["survey"]},
        store=EarlierFormatStore(tmp_path / "earlier" / "store"),
    )

    keys = _object_keys(current.store)
    assert keys == _object_keys(earlier.store)
    assert keys
    for key in keys:
        assert _metadata_without_format(current.store, key) == (
            _metadata_without_format(earlier.store, key)
        ), key
        assert current.store.metadata(key)["format"] == (
            "microcosm-graph-content-store-v2"
        )
        assert earlier.store.metadata(key)["format"] == EARLIER_STORE_FORMAT
        for name, record in current.store.metadata(key)["payloads"].items():
            assert (
                current.store.payload_path(key, name).read_bytes()
                == (earlier.store.object_path(key) / name).read_bytes()
            ), (key, name)
            assert (
                record["size"] == current.store.payload_path(key, name).stat().st_size
            )

    schema = graph_schema(current.compiled)
    overlays = []
    saved = []
    for run, label in ((current, "current"), (earlier, "earlier")):
        manifest = _without_run_metadata(run.manifest)
        binding = record_run_binding(
            run.compiled, manifest, attempt_id="attempt", phase="numerical"
        )
        overlays.append(
            collect_execution_evidence(schema, runs=[binding], store=run.store)
        )
        directory = tmp_path / f"{label}-evidence"
        save_run_evidence(
            run.compiled,
            manifest,
            store=run.store,
            directory=directory,
            attempt_id="attempt",
            phase="numerical",
        )
        saved.append(_evidence_files(directory))
    assert overlays[0] == overlays[1]
    assert saved[0] == saved[1]


def _run(graph, root: Path, sources: Mapping[str, Path], store, *, resume="auto"):
    return toy.run_toy(
        graph,
        root,
        sources=dict(sources),
        store=store,
        resume=resume,
    )


def test_forbid_and_evict_write_a_damaged_shared_file_again(tmp_path: Path) -> None:
    sources = {"survey": toy.toy_sources(tmp_path / "sources", name="source")["survey"]}
    graph = _structural_graph()
    root = tmp_path / "run"
    first = _run(graph, root, sources, ContentStore(root / "store"))
    frame_key, column_key, digest = _shared_payload(first.store, first.manifest)
    shared = first.store.root / _relative_payload_name(digest)
    original = shared.read_bytes()

    # Every later run is a new process: a new store instance, which trusts no
    # payload file it has neither written nor checked.
    _damage(shared)
    with pytest.raises(StoreCorrupt) as caught:
        _run(graph, root, sources, ContentStore(root / "store"))
    assert _relative_payload_name(digest) in str(caught.value)

    forbid = _run(graph, root, sources, ContentStore(root / "store"), resume="forbid")
    assert forbid.manifest.key == first.manifest.key
    assert shared.read_bytes() == original
    after_forbid = _run(graph, root, sources, ContentStore(root / "store"))
    assert after_forbid.misses() == set()
    for key in (frame_key, column_key):
        ContentStore(root / "store").metadata(key)

    # Evicting each object the next run names, one run at a time, ends with a
    # run that writes the file again. One store instance runs them all, so the
    # instance also stops trusting a file whose check failed.
    _damage(shared)
    store = ContentStore(root / "store")
    evicted: list[str] = []
    for _attempt in range(len(_object_keys(store)) + 1):
        try:
            final = _run(graph, root, sources, store)
        except StoreCorrupt as error:
            message = str(error)
            assert _relative_payload_name(digest) in message
            match = _OBJECT_KEY.search(message)
            assert match is not None, message
            assert store.evict(match.group(1))
            evicted.append(match.group(1))
        else:
            break
    else:
        raise AssertionError(f"the run still fails after evicting {evicted}")
    assert evicted
    assert final.misses()
    assert shared.read_bytes() == original
    assert _run(graph, root, sources, ContentStore(root / "store")).misses() == set()


def test_payload_path_names_the_file_of_every_payload(tmp_path: Path) -> None:
    store = ContentStore(tmp_path / "store")
    frame = toy.read_toy_frame(
        toy.toy_sources(tmp_path / "sources", name="source")["survey"]
    )
    store.put_frame(_key("9"), frame)
    for name, record in store.metadata(_key("9"))["payloads"].items():
        path = store.payload_path(_key("9"), name)
        assert path == store.root / _relative_payload_name(record["sha256"])
        assert path.stat().st_size == record["size"]
    with pytest.raises(KeyError, match="no payload"):
        store.payload_path(_key("9"), "missing.npy")
    assert np.issubdtype(
        np.load(store.payload_path(_key("9"), "weights/w00000.npy")).dtype, np.floating
    )
