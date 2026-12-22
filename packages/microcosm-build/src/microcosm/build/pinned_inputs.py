"""Raw inputs checked against their Chronicle registrations.

Chronicle registers a raw-only input with a manifest that pins each file's
bytes (sha256 and size) without carrying them. A builder that reads such a
file checks its local copy against the pin first, then records what it
verified, so a committed resource names the exact bytes it was built from.

Nothing here is country-specific: the manifest names the publisher, the
licence and the files. The functions moved here from the UK high-value home
stock builder (microcosm#1524), which keeps its old private names as aliases.
:func:`read_pinned_columns` reads the named columns of such a file after its
pin check, a block of rows at a time, for the UK survey reader.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

__all__ = [
    "LICENCE_FIELDS",
    "licence_of",
    "manifest_files",
    "read_pinned_columns",
    "registration",
    "sha256_of_file",
    "verify_pinned_file",
]

#: The licence fields a Chronicle manifest states, in the order a methods
#: note quotes them.
LICENCE_FIELDS: tuple[str, ...] = (
    "license",
    "license_url",
    "attribution",
    "license_evidence",
    "license_verified_at",
)


def sha256_of_file(path: Path | str) -> str:
    """The sha256 of a file's bytes, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML's safe loader, refusing a mapping that gives a key twice (which
    the safe loader would otherwise collapse to the last value) and a merge
    key (``<<``), whose values a later key may silently override."""


def _unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep=False):
    seen = set()
    for key_node, _ in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            raise ValueError(
                f"merge key << not allowed (line {key_node.start_mark.line + 1})"
            )
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in seen
        except TypeError:  # an unhashable key; construct_mapping refuses it
            continue
        if duplicate:
            raise ValueError(
                f"key {key!r} given twice (line {key_node.start_mark.line + 1})"
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


def manifest_files(
    manifest_path: Path, *, unique_keys: bool = False
) -> tuple[dict, dict[str, dict]]:
    """A Chronicle manifest and its file entries, keyed by text.

    YAML reads a year key such as ``2026`` as an integer; the keys are
    returned as text so that every caller sees one spelling. With
    ``unique_keys``, a manifest that gives any key twice, is not a mapping,
    has a file entry that is not a mapping (such as a list of pairs), or has
    two file keys with one spelling as text (``2026`` and ``"2026"``) is
    refused rather than read with the last value of each key; so is a
    merge key (``<<``), or YAML the loader cannot read. Each refusal names
    the manifest.
    """
    text = manifest_path.read_text(encoding="utf-8")
    if unique_keys:
        try:
            manifest = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{manifest_path}: {exc}") from None
        if not isinstance(manifest, dict):
            raise ValueError(f"{manifest_path} is not a YAML mapping.")
    else:
        manifest = yaml.safe_load(text)
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{manifest_path} declares no files.")
    if not unique_keys:
        return manifest, {str(key): dict(value) for key, value in files.items()}
    entries: dict[str, dict] = {}
    for key, value in files.items():
        if not isinstance(value, dict):
            raise ValueError(f"{manifest_path}: file {key!r} is not a mapping.")
        if str(key) in entries:
            raise ValueError(f"{manifest_path}: file key {str(key)!r} given twice.")
        entries[str(key)] = dict(value)
    return manifest, entries


def verify_pinned_file(
    path: Path, entry: Mapping[str, object], *, skip: bool = False
) -> dict[str, object]:
    """Check a local file against its manifest entry and describe the pin.

    The file must be a regular file, not a link. Its size is always checked;
    its sha256 is checked unless ``skip`` (development only). The result is
    the record a builder stores: file name, sha256, size, the publisher's
    URL and the R2 key. An entry that names no file, such as a stage's
    survey tab artifact, records the file's own name.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path} must be a regular local file.")
    size = path.stat().st_size
    if size != int(entry["size_bytes"]):
        raise ValueError(
            f"{path}: size {size} differs from the registered {entry['size_bytes']}."
        )
    if not skip:
        digest = sha256_of_file(path)
        if digest != str(entry["sha256"]):
            raise ValueError(f"{path}: sha256 differs from the registered pin.")
    return {
        "filename": str(entry.get("filename", path.name)),
        "sha256": str(entry["sha256"]),
        "size_bytes": int(entry["size_bytes"]),
        "source_url": str(entry.get("source_url", "")),
        "r2_key": str(((entry.get("storage") or {}).get("r2") or {}).get("key", "")),
    }


def read_pinned_columns(
    path: Path,
    entry: Mapping[str, object],
    columns: Iterable[str],
    *,
    separator: str = "\t",
    block_rows: int = 20_000,
) -> pd.DataFrame:
    """The named columns of a pinned file, as text, read a block of rows at a time.

    The file is checked against ``entry`` first (:func:`verify_pinned_file`).
    Each of ``columns`` is matched to the header's names without regard to
    case, and must match exactly one of them: a name the header lacks, or
    gives more than once in any case, is refused, naming it in lower case. The
    named columns are read as text ``block_rows`` rows at a time, so a column
    whose values turn from numbers to text partway through reads like any
    other, and each column's blocks are joined in row order. The result holds
    them under the header's names, in the file's column order, with the
    file's own text: a field pandas reads as missing by default (an empty
    one, say) is missing, and nothing is converted.

    A first row of data with more fields than the header has names (every
    row ending in a separator, say) is refused, naming the file: pandas would
    read its first field as a row label and shift each column. A later row's
    fields past the header's names are left out, as pandas leaves them out.
    """

    verify_pinned_file(path, entry)
    # The header read as a row of text, so that a name the file repeats keeps
    # its own spelling rather than the suffix pandas gives a repeated name.
    header = [
        str(name)
        for name in pd.read_csv(
            path, sep=separator, header=None, nrows=1, dtype=str, na_filter=False
        ).iloc[0]
    ]
    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(header):
        positions_by_name.setdefault(name.lower(), []).append(position)
    wanted = list(dict.fromkeys(str(column).lower() for column in columns))
    if not wanted:
        raise ValueError(f"Reading {path.name} needs at least one column name.")
    missing = sorted(name for name in wanted if name not in positions_by_name)
    if missing:
        raise ValueError(f"{path.name} is missing required column(s): {missing}.")
    repeated = sorted(name for name in wanted if len(positions_by_name[name]) > 1)
    if repeated:
        raise ValueError(
            f"{path.name} has duplicate column(s) after lower-casing: {repeated}."
        )
    try:
        first_row_fields = pd.read_csv(
            path,
            sep=separator,
            header=None,
            skiprows=1,
            nrows=1,
            dtype=str,
            na_filter=False,
        ).shape[1]
    except pd.errors.EmptyDataError:  # a header and no rows
        first_row_fields = len(header)
    if first_row_fields > len(header):
        raise ValueError(
            f"{path.name}: its first row of data has {first_row_fields} fields, "
            f"but its header has {len(header)} names, so pandas would read the "
            "first field as a row label and shift each column."
        )
    positions = sorted(positions_by_name[name][0] for name in wanted)
    blocks_by_position: dict[int, list[pd.Series]] = {
        position: [] for position in positions
    }
    for block in pd.read_csv(
        path, sep=separator, usecols=positions, dtype=str, chunksize=block_rows
    ):
        # pandas keeps the file's column order whatever order usecols gives.
        for offset, position in enumerate(positions):
            blocks_by_position[position].append(block.iloc[:, offset])
    joined = {}
    for position in positions:
        blocks = blocks_by_position.pop(position)
        joined[header[position]] = (
            pd.concat(blocks, ignore_index=True)
            if blocks
            else pd.Series(np.array([], dtype=object), dtype=str)
        )
    return pd.DataFrame(joined)


def registration(
    manifest: Mapping[str, object], files: Mapping[str, Mapping[str, object]]
) -> dict:
    """The registration record of a package: its ids and verified files."""
    return {
        "chronicle_source_id": manifest.get("source_id"),
        "chronicle_package_id": manifest.get("package_id"),
        "registration_kind": manifest.get("registration_kind", "committed"),
        "files": {key: files[key] for key in sorted(files)},
    }


def licence_of(
    manifest: Mapping[str, object], *, declared: Mapping[str, object] | None = None
) -> dict[str, str]:
    """The licence a manifest states for its package, as the publisher words it.

    Returns the package id and each of :data:`LICENCE_FIELDS` the manifest
    carries. A methods note builds its attribution text from these fields,
    so it never restates a licence from memory.

    Some older manifests state no licence fields at all. A builder may then
    pass ``declared``, the licence fields it records for that package itself.
    ``license_source`` says which of the two the record quotes, so a reader
    can tell a manifest's words from a builder's. A manifest that states some
    licence fields but no licence is refused, since mixing the two would hide
    a manifest to fix.
    """
    if not manifest.get("package_id"):
        raise ValueError("The manifest names no package_id.")
    package_id = str(manifest["package_id"])
    out = {"package_id": package_id}
    for field in LICENCE_FIELDS:
        value = manifest.get(field)
        if value not in (None, ""):
            out[field] = str(value)
    if "license" in out:
        out["license_source"] = "manifest"
        return out
    if declared is None:
        raise ValueError(f"The manifest of {package_id} states no licence.")
    partial = sorted(set(out) - {"package_id"})
    if partial:
        raise ValueError(
            f"The manifest of {package_id} states {partial} but no licence."
        )
    for field in LICENCE_FIELDS:
        value = declared.get(field)
        if value not in (None, ""):
            out[field] = str(value)
    if "license" not in out:
        raise ValueError(f"The licence declared for {package_id} states no licence.")
    out["license_source"] = "declared"
    return out
