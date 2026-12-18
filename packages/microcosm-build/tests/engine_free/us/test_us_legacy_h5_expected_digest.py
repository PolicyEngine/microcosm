"""The legacy calibrated US H5 loaders refuse a file a caller did not hash.

A caller that reads one file in several parts, or that recorded the file's
SHA-256 before reading it, passes that digest as ``expected_sha256``.
``load_legacy_calibrated_us_h5``, ``load_legacy_calibrated_us_h5_columns`` and
``LegacyCalibratedUSH5Households`` then refuse a file whose bytes, when they
open it, are not those bytes. Each already refuses a file whose digest when it
closes it differs from its digest when it opened it. These tests cover a file
each partial loader reads in parts and a file it reads whole because one of
its tables cannot be read in parts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.h5_io import (
    LegacyCalibratedUSH5Households,
    load_legacy_calibrated_us_h5,
    load_legacy_calibrated_us_h5_columns,
)
from microcosm.frame.units import US_SCHEMA

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="PyTables is required for HDF5 frame tables",
)

#: A SHA-256 no fixture file has.
_ANOTHER_FILES_DIGEST = "0" * 64
_REFUSAL = "is not the file the caller hashed"


def _partial_read_fixtures():
    """The calibrated H5 fixtures of the partial-read loaders' own tests."""

    spec = importlib.util.spec_from_file_location(
        "calibrated_h5_partial_read_fixtures",
        Path(__file__).with_name("test_us_calibrated_h5_partial_reads.py"),
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)
    return fixtures


def _write(layout: str, directory: Path) -> Path:
    """A calibrated H5 read in parts, or one whose family table the partial
    loaders cannot read in parts, so they load the whole file instead."""

    fixtures = _partial_read_fixtures()
    path = directory / "calibrated.h5"
    if layout == "read_in_parts":
        return fixtures._write_calibrated(path)
    return fixtures._file_with_a_table_format_family(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _whole_load(path: Path, **digest):
    return load_legacy_calibrated_us_h5(path, **digest)


def _column_load(path: Path, **digest):
    return load_legacy_calibrated_us_h5_columns(
        path, {"person": ["age"], "household": ["VEH"]}, **digest
    )


def _household_selection(path: Path, **digest):
    with LegacyCalibratedUSH5Households(path, **digest) as households:
        return households.select(np.array([0, 2, 5], dtype=np.int64))


_LOADERS = {
    "whole load": (load_legacy_calibrated_us_h5, _whole_load),
    "column load": (load_legacy_calibrated_us_h5_columns, _column_load),
    "household reader": (LegacyCalibratedUSH5Households, _household_selection),
}
_LAYOUTS = ("read_in_parts", "read_whole")


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("loader", list(_LOADERS))
def test_a_loader_given_the_files_digest_loads_what_it_loads_without_one(
    tmp_path, loader, layout
) -> None:
    takes_digest, load = _LOADERS[loader]
    assert "expected_sha256" in inspect.signature(takes_digest).parameters
    path = _write(layout, tmp_path)
    with_digest = load(path, expected_sha256=_sha256(path))
    without_digest = load(path)
    for entity in US_SCHEMA.entities:
        pd.testing.assert_frame_equal(
            with_digest.table(entity), without_digest.table(entity), check_exact=True
        )
    np.testing.assert_array_equal(
        with_digest.weights_for("household").values,
        without_digest.weights_for("household").values,
    )


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("loader", list(_LOADERS))
def test_a_loader_refuses_a_file_the_caller_did_not_hash(
    tmp_path, loader, layout
) -> None:
    takes_digest, load = _LOADERS[loader]
    assert "expected_sha256" in inspect.signature(takes_digest).parameters
    path = _write(layout, tmp_path)
    with pytest.raises(ValueError, match=_REFUSAL) as refused:
        load(path, expected_sha256=_ANOTHER_FILES_DIGEST)
    # The refusal names the file and both digests.
    assert str(path) in str(refused.value)
    assert _sha256(path) in str(refused.value)
    assert _ANOTHER_FILES_DIGEST in str(refused.value)


@pytest.mark.parametrize("loader", ["column load", "household reader"])
def test_the_whole_load_fallback_refuses_a_file_the_caller_did_not_hash(
    tmp_path, monkeypatch, loader
) -> None:
    """A partial loader's whole-load fallback compares the file again.

    The partial loader compares the file with the expected digest when it
    opens it, then finds the family table it cannot read in parts and loads
    the whole file instead. Here the file's digest is right when the partial
    loader opens it and wrong when the fallback opens it, as if the file had
    been replaced in between; the fallback must refuse it.
    """

    import microcosm.build.us_runtime.h5_io as h5_io

    path = _write("read_whole", tmp_path)
    digest = _sha256(path)
    hashed: list[Path] = []

    def right_then_another_files_digest(target) -> str:
        hashed.append(Path(target))
        return digest if len(hashed) == 1 else _ANOTHER_FILES_DIGEST

    monkeypatch.setattr(h5_io, "_file_sha256_stream", right_then_another_files_digest)
    _, load = _LOADERS[loader]
    with pytest.raises(ValueError, match=_REFUSAL):
        load(path, expected_sha256=digest)
    # Once when the partial loader opened the file, once when the fallback did.
    assert hashed == [path, path]
