"""Convert a content store between its earlier and its current layout.

``python -m microcosm.graph.store_convert ROOT`` converts every object of the
store at ``ROOT`` from ``microcosm-graph-content-store-v1``, which kept each
object's payload files inside its folder, to
``microcosm-graph-content-store-v2``, which keeps each payload once under
``payloads/<sha256[:2]>/<sha256>``. ``--to-v1`` converts it back, copying each
payload file into every object folder that names it.

Run it once, while no build or run uses the store. It reads and writes only
``objects/``, ``payloads/`` and ``tmp/`` under ``ROOT``.

Before it changes anything, it reads every object's ``meta.json`` and refuses
a format it does not know. Then it takes the objects in key order. It checks
the size and SHA-256 of all of an object's payload files before any of them
moves into ``payloads/`` or, converting back, before any copy reaches the
object's folder (each copy is hashed as it is made under ``tmp/``). So a
damaged file stops the command at that object with the file's path, leaves
that object as it was, and the objects before it stay converted.

Each move, copy and ``meta.json`` replacement is one ``os.replace``, and a
``meta.json`` is replaced only after the payload files it names are in
place. A command stopped after any of them finishes when it is run again,
and removes the files a stopped run left under ``tmp/``; ``--to-v1`` also
undoes a conversion that stopped part-way. The new ``meta.json`` is the old
one with only its ``format`` changed, written canonically, so a conversion
back gives the earlier store byte for byte.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .store import (
    _EARLIER_STORE_FORMAT,
    _KEY,
    _STORE_FORMAT,
    StoreCorrupt,
    StoreError,
    StoreUnavailable,
    _canonical_json,
    _fsync_directory,
    _is_regular_file,
    _load_json_file,
    _object_metadata,
    _payload_file,
    _payload_relative,
    _sha256_file,
    _verified_meta,
)

__all__ = ["ConversionSummary", "convert_store", "convert_store_back", "main"]


@dataclass(frozen=True)
class ConversionSummary:
    """What one run of the converter changed.

    ``objects`` counts the objects whose files or ``meta.json`` it changed,
    ``files`` and ``bytes`` the payload files it moved (or, converting back,
    copied), and ``unchanged`` the objects already in the requested format.
    """

    objects: int
    files: int
    bytes: int
    unchanged: int


def _object_folders(root: Path) -> list[Path]:
    """Every object folder under ``root / "objects"``, in key order."""
    objects = root / "objects"
    if objects.is_symlink() or not objects.is_dir():
        raise StoreUnavailable(
            f"No content store at {root}: it has no objects/ folder."
        )
    folders: list[Path] = []
    for prefix in sorted(objects.iterdir()):
        if prefix.is_symlink() or not prefix.is_dir():
            raise StoreCorrupt(f"Store entry {prefix} is not an object prefix folder.")
        for folder in sorted(prefix.iterdir()):
            if _KEY.fullmatch(folder.name) is None or folder.name[:2] != prefix.name:
                raise StoreCorrupt(f"Store entry {folder} is not an object folder.")
            folders.append(folder)
    return folders


def _read_formats(folders: Sequence[Path]) -> dict[Path, str]:
    """Each object's format, every ``meta.json`` checked before any change."""
    formats: dict[Path, str] = {}
    for folder in folders:
        metadata_path = folder / "meta.json"
        if folder.is_symlink() or not folder.is_dir():
            raise StoreCorrupt(f"Stored object path is not a real directory: {folder}.")
        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise StoreCorrupt(f"Stored object {folder} has no regular meta.json.")
        metadata = _load_json_file(metadata_path, label=f"metadata for {folder.name}")
        store_format = metadata.get("format") if isinstance(metadata, dict) else None
        if store_format not in {_STORE_FORMAT, _EARLIER_STORE_FORMAT}:
            raise StoreUnavailable(
                f"Stored object {folder} needs unsupported format {store_format!r}."
            )
        _object_metadata(folder, store_format=store_format)
        formats[folder] = store_format
    return formats


def _folder_files(folder: Path) -> Iterator[tuple[str, Path]]:
    """Each file in an object folder except ``meta.json``, by payload name."""
    for candidate in sorted(folder.rglob("*")):
        if candidate.is_symlink():
            raise StoreCorrupt(f"Stored object contains a symlink: {candidate}.")
        if candidate.is_file() and candidate != folder / "meta.json":
            yield candidate.relative_to(folder).as_posix(), candidate


def _check_file(
    path: Path, record: Mapping[str, Any], *, key: str, name: str, relative: str
) -> None:
    try:
        matches = (
            _is_regular_file(path)
            and path.stat().st_size == record["size"]
            and _sha256_file(path) == record["sha256"]
        )
    except OSError as error:
        raise StoreCorrupt(
            f"Stored object {key}: payload {name!r} cannot be read ({relative})."
        ) from error
    if not matches:
        raise StoreCorrupt(
            f"Stored object {key}: payload {name!r} failed its size/SHA-256 "
            f"check ({relative})."
        )


def _check_folder_payloads(
    root: Path, folder: Path, metadata: Mapping[str, Any], *, check_moved: bool
) -> dict[str, bool]:
    """Check the payloads of an object whose folder may still hold files.

    A file in the folder is checked there. With ``check_moved``, a payload
    whose file is not in the folder is checked under ``payloads/``, where a
    stopped conversion moved it. Returns, for each payload name, whether its
    file is in the folder.
    """
    payloads = metadata["payloads"]
    in_folder = dict(_folder_files(folder))
    extra = sorted(set(in_folder) - set(payloads))
    if extra:
        raise StoreCorrupt(
            f"Stored object {folder.name} holds {extra[0]!r}, which its payload "
            "table does not name."
        )
    for name, record in payloads.items():
        if name in in_folder:
            relative = (folder / name).relative_to(root).as_posix()
            _check_file(
                in_folder[name], record, key=folder.name, name=name, relative=relative
            )
            continue
        if not check_moved:
            continue
        digest = record["sha256"]
        shared = _payload_file(root, digest)
        if not _is_regular_file(shared):
            relative = (folder / name).relative_to(root).as_posix()
            raise StoreCorrupt(
                f"Stored object {folder.name} is missing payload {name!r} ({relative})."
            )
        _check_file(
            shared,
            record,
            key=folder.name,
            name=name,
            relative=_payload_relative(digest),
        )
    return {name: name in in_folder for name in payloads}


_STAGED_PREFIX = "store-convert-"


def _staged_path(root: Path, suffix: str) -> Path:
    """A new file name under ``tmp/`` that marks the file as this command's."""
    return root / "tmp" / f"{_STAGED_PREFIX}{uuid.uuid4().hex}-{suffix}"


def _remove_staged_leftovers(root: Path) -> None:
    """Remove the files a run of this command left under ``tmp/`` when it ended.

    A run removes its staged files when it raises, but not when its process
    is killed or the machine stops; the next run removes them here. Nothing
    else in the store writes files with this prefix.
    """
    for leftover in (root / "tmp").glob(f"{_STAGED_PREFIX}*"):
        if _is_regular_file(leftover):
            leftover.unlink()


def _replace_metadata(
    root: Path, folder: Path, metadata: Mapping[str, Any], store_format: str
) -> None:
    """Write ``meta.json`` again with only its ``format`` changed."""
    staged = _staged_path(root, "meta.json")
    try:
        with staged.open("wb") as stream:
            stream.write(_canonical_json({**metadata, "format": store_format}))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, folder / "meta.json")
    finally:
        if staged.exists():
            staged.unlink()
    _fsync_directory(folder)


def _fsync_folders(folder: Path) -> None:
    """Force every directory of an object folder to disk, deepest first."""
    subfolders = [path for path in folder.rglob("*") if path.is_dir()]
    for subfolder in sorted(subfolders, key=lambda path: len(path.parts), reverse=True):
        _fsync_directory(subfolder)
    _fsync_directory(folder)


def _make_folders(root: Path, names: Sequence[str]) -> None:
    created = False
    for name in names:
        if not (root / name).is_dir():
            (root / name).mkdir()
            created = True
    if created:
        _fsync_directory(root)


def _remove_empty_folders(folder: Path) -> None:
    """Remove the subfolders a conversion emptied, deepest first."""
    subfolders = [path for path in folder.rglob("*") if path.is_dir()]
    for subfolder in sorted(subfolders, key=lambda path: len(path.parts), reverse=True):
        subfolder.rmdir()
        _fsync_directory(subfolder.parent)


def _convert_object(root: Path, folder: Path) -> tuple[int, int]:
    """Move one earlier-format object's payload files to ``payloads/``."""
    metadata = _object_metadata(folder, store_format=_EARLIER_STORE_FORMAT)
    in_folder = _check_folder_payloads(root, folder, metadata, check_moved=True)
    files = 0
    moved_bytes = 0
    touched: set[Path] = set()
    for name, record in metadata["payloads"].items():
        if not in_folder[name]:
            continue
        target = _payload_file(root, record["sha256"])
        if not target.parent.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            _fsync_directory(target.parent.parent)
        os.replace(folder / name, target)
        touched.add(target.parent)
        files += 1
        moved_bytes += int(record["size"])
    for directory in sorted(touched):
        _fsync_directory(directory)
    _remove_empty_folders(folder)
    _fsync_directory(folder)
    _replace_metadata(root, folder, metadata, _STORE_FORMAT)
    return files, moved_bytes


def _stage_copy(
    root: Path, folder: Path, name: str, record: Mapping[str, Any], staged: Path
) -> None:
    """Copy one payload file to ``staged`` under ``tmp/``, hashing as it reads.

    Raises :class:`StoreCorrupt` unless the copy's size and SHA-256 equal the
    payload's record.
    """
    digest = record["sha256"]
    source = _payload_file(root, digest)
    relative = _payload_relative(digest)
    if not _is_regular_file(source):
        raise StoreCorrupt(
            f"Stored object {folder.name} is missing payload {name!r} ({relative})."
        )
    copied = hashlib.sha256()
    size = 0
    with source.open("rb") as reader, staged.open("wb") as writer:
        while chunk := reader.read(1024 * 1024):
            copied.update(chunk)
            size += len(chunk)
            writer.write(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    if size != record["size"] or copied.hexdigest() != digest:
        raise StoreCorrupt(
            f"Stored object {folder.name}: payload {name!r} failed its "
            f"size/SHA-256 check ({relative})."
        )


def _convert_object_back(
    root: Path, folder: Path, store_format: str
) -> tuple[bool, int, int]:
    """Copy one object's payload files back into its folder.

    Takes an object of either format: one converted before, and one whose
    conversion stopped after some of its files moved. Returns whether the
    object changed, and the number and bytes of the files copied.
    """
    metadata = _object_metadata(folder, store_format=store_format)
    in_folder = _check_folder_payloads(root, folder, metadata, check_moved=False)
    missing = {
        name: record
        for name, record in metadata["payloads"].items()
        if not in_folder[name]
    }
    # Every copy is made and checked under tmp/ before any reaches the
    # folder, so a damaged payload leaves the object as it was.
    staged = {name: _staged_path(root, "payload") for name in missing}
    try:
        for name, record in missing.items():
            _stage_copy(root, folder, name, record, staged[name])
        for name in missing:
            destination = folder / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged[name], destination)
    finally:
        for path in staged.values():
            if path.exists():
                path.unlink()
    files = len(missing)
    copied_bytes = sum(int(record["size"]) for record in missing.values())
    _fsync_folders(folder)
    if store_format != _EARLIER_STORE_FORMAT:
        _replace_metadata(root, folder, metadata, _EARLIER_STORE_FORMAT)
    changed = files > 0 or store_format != _EARLIER_STORE_FORMAT
    return changed, files, copied_bytes


def convert_store(root: Path | str) -> ConversionSummary:
    """Convert the store at ``root`` to ``microcosm-graph-content-store-v2``."""
    root = Path(root)
    formats = _read_formats(_object_folders(root))
    _make_folders(root, ("payloads", "tmp"))
    _remove_staged_leftovers(root)
    objects = files = moved_bytes = unchanged = 0
    for folder, store_format in formats.items():
        if store_format == _STORE_FORMAT:
            _verified_meta(folder)
            unchanged += 1
            continue
        object_files, object_bytes = _convert_object(root, folder)
        objects += 1
        files += object_files
        moved_bytes += object_bytes
    return ConversionSummary(objects, files, moved_bytes, unchanged)


def convert_store_back(root: Path | str) -> ConversionSummary:
    """Convert the store at ``root`` back to ``microcosm-graph-content-store-v1``.

    Removes ``payloads/`` once every object holds its own files again.
    """
    root = Path(root)
    formats = _read_formats(_object_folders(root))
    _make_folders(root, ("tmp",))
    _remove_staged_leftovers(root)
    objects = files = copied_bytes = unchanged = 0
    for folder, store_format in formats.items():
        changed, object_files, object_bytes = _convert_object_back(
            root, folder, store_format
        )
        objects += changed
        unchanged += not changed
        files += object_files
        copied_bytes += object_bytes
    payloads = root / "payloads"
    if payloads.exists():
        shutil.rmtree(payloads)
        _fsync_directory(root)
    return ConversionSummary(objects, files, copied_bytes, unchanged)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m microcosm.graph.store_convert",
        description=(
            f"Convert a content store from {_EARLIER_STORE_FORMAT} to "
            f"{_STORE_FORMAT} in place. Run it while no build or run uses the "
            "store; run it again to finish a conversion that stopped."
        ),
    )
    parser.add_argument("root", type=Path, help="the store folder that holds objects/")
    parser.add_argument(
        "--to-v1",
        action="store_true",
        help=f"convert the store back to {_EARLIER_STORE_FORMAT}",
    )
    arguments = parser.parse_args(argv)
    root: Path = arguments.root
    try:
        if arguments.to_v1:
            summary = convert_store_back(root)
            target_format, verb = _EARLIER_STORE_FORMAT, "copied"
        else:
            summary = convert_store(root)
            target_format, verb = _STORE_FORMAT, "moved"
    except (StoreError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        f"Converted {summary.objects} objects to {target_format} in {root}: "
        f"{summary.files} payload files, {summary.bytes} bytes {verb}; "
        f"{summary.unchanged} objects were already in that format."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
