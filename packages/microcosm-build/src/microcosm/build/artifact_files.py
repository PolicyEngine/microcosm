"""Atomic filesystem materialization of declared, portable build artifacts."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

from .trace import sha256_file


class FileArtifact(TypedDict):
    """The measured identity of a regular file."""

    filename: str
    sha256: str
    size_bytes: int


def file_artifact(path: str | Path) -> FileArtifact:
    """Bind one regular file without loading its entire payload into memory."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"Artifact is not a regular file: {source}.")
    before = source.stat()
    digest = sha256_file(source)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise ValueError(f"Artifact changed while binding its identity: {source}.")
    return {"filename": source.name, "sha256": digest, "size_bytes": after.st_size}


def materialize_bytes(payload: bytes, path: str | Path) -> FileArtifact:
    """Write deterministic bytes atomically, including after a graph cache hit."""
    if not isinstance(payload, bytes):
        raise TypeError("Artifact payload must be immutable bytes.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return file_artifact(destination)


def validate_file_inventory(
    inventory: Mapping[str, Mapping[str, object]], *, root: str | Path
) -> None:
    """Check exact bytes and sizes for each named file in a bundle directory."""
    directory = Path(root).resolve()
    for role, expected in inventory.items():
        name = expected.get("filename")
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name in {".", ".."}
        ):
            raise ValueError(f"Artifact {role!r} has an invalid bundle filename.")
        path = directory / name
        if path.resolve().parent != directory:
            raise ValueError(
                f"Artifact {role!r} filename escapes its bundle directory."
            )
        if file_artifact(path) != dict(expected):
            raise ValueError(f"Artifact {role!r} identity differs from its inventory.")


def publish_staged_bundle(
    staged: Mapping[str, str | Path],
    destinations: Mapping[str, str | Path],
    *,
    completion_role: str = "manifest",
    expected: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, FileArtifact]:
    """Publish a validated bundle with rollback and the completion marker last.

    The marker is absent while files change. Handled failures, including
    KeyboardInterrupt, restore the prior bundle before restoring its marker.
    This is a transaction over individual atomic renames, not a claim of
    multi-file atomicity across process kill or power loss. The destinations
    may lie in several directories (a UK national build folder's
    ``artifacts/``, its top and its ``build/``); a directory the publication
    created is removed again when it fails.
    """
    import shutil

    if set(staged) != set(destinations) or completion_role not in staged:
        raise ValueError(
            "Staged bundle roles must match destinations and include a completion marker."
        )
    source = {role: Path(path) for role, path in staged.items()}
    target = {role: Path(path) for role, path in destinations.items()}
    if len({path.resolve() for path in target.values()}) != len(target):
        raise ValueError("Bundle destinations must be distinct files.")
    directories = sorted({path.parent.resolve() for path in target.values()})
    inventory = {}
    for role in source:
        if source[role].is_symlink() or target[role].is_symlink():
            raise ValueError("Bundle publication does not accept symlink files.")
        if source[role].resolve() == target[role].resolve():
            raise ValueError("Bundle sources must be separate staging files.")
        if source[role].name != target[role].name:
            raise ValueError("Staged bundle filenames must match their destination.")
        record = file_artifact(source[role])
        if expected is not None and (
            role not in expected
            or any(expected[role].get(key) != value for key, value in record.items())
        ):
            raise ValueError(
                f"Staged artifact {role!r} differs from its declared identity."
            )
        inventory[role] = record
    # Every directory the publication creates, parents included, deepest
    # last, so a failed publication removes them deepest first.
    created: list[Path] = []
    for directory in directories:
        for ancestor in (*reversed(directory.parents), directory):
            if not ancestor.exists() and ancestor not in created:
                created.append(ancestor)
        directory.mkdir(parents=True, exist_ok=True)
    # One backup directory beside each destination directory, so every
    # rename stays inside its own directory tree.
    backups = {
        directory: Path(
            tempfile.mkdtemp(prefix=".bundle-backup-", dir=directory.parent)
        )
        for directory in directories
    }

    def backup(role: str) -> Path:
        return backups[target[role].parent.resolve()] / target[role].name

    order = tuple(role for role in staged if role != completion_role) + (
        completion_role,
    )
    saved, published = [], []
    succeeded = False
    try:
        # Remove the old completion marker before replacing any old payload.
        for role in (
            completion_role,
            *[role for role in order if role != completion_role],
        ):
            if target[role].exists():
                if not target[role].is_file():
                    raise ValueError(
                        f"Bundle destination is not a regular file: {target[role]}."
                    )
                target[role].replace(backup(role))
                saved.append(role)
        for role in order:
            # Recheck just before moving; publication never binds mixed bytes.
            if file_artifact(source[role]) != inventory[role]:
                raise ValueError(
                    f"Staged artifact {role!r} changed during publication."
                )
            source[role].replace(target[role])
            published.append(role)
        succeeded = True
        return inventory
    finally:
        if not succeeded:
            for role in reversed(published):
                target[role].unlink(missing_ok=True)
            # The previous marker returns only after all previous payloads.
            for role in (
                *[role for role in saved if role != completion_role],
                *([completion_role] if completion_role in saved else []),
            ):
                backup(role).replace(target[role])
        for kept in backups.values():
            shutil.rmtree(kept)
        if not succeeded:
            for directory in reversed(created):
                try:
                    directory.rmdir()
                except OSError:
                    pass
