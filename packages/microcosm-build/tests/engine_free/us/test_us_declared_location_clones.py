"""On each non-empty entity table of a located base, the largest location
clone index must be K - 1, for the K its H5 declares (#1814)."""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

import microcosm.build.us_runtime.l0_refit_export as l0_refit_export
import microcosm.build.us_runtime.release_gate_preflight as preflight_module
from microcosm.build.us_runtime.h5_io import (
    POPULACE_LOCATION_CLONES_ATTR,
    require_declared_location_clones,
)
from microcosm.build.us_runtime.puf_capital_gains_tail import (
    assert_puf_capital_gains_tail_survives_selection,
)
from microcosm.build.us_runtime.support_provenance import location_clone_index_column
from microcosm.frame import Frame
from test_support.microcosm_build.us_puf_capital_gains_tail import (
    household_person_mask,
    located_frame,
    rebuild_frame,
    synthetic_tail_frame,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
_CONSUMER = "declared-K test"


def _base(clones: int) -> Frame:
    frame = synthetic_tail_frame(
        household_weights=[6.0, 12.0],
        tax_units_per_household=[1, 2],
        applied=[True, False, True],
        donor_ids=[501, 502, 503],
    )
    return located_frame(frame, clones)


def _without_copy(frame: Frame, index: int) -> Frame:
    copies = frame.table("household")[location_clone_index_column("household")]
    return frame.select(household_person_mask(frame, (copies != index).to_numpy()))


def _write_h5(tmp_path: Path, declared: object, name: str = "base.h5") -> Path:
    path = tmp_path / name
    with h5py.File(path, mode="w") as h5:
        if declared is not None:
            h5.attrs[POPULACE_LOCATION_CLONES_ATTR] = declared
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_k1_base_is_not_opened(tmp_path: Path) -> None:
    frame = _base(1)
    for entity in frame.entities:
        assert location_clone_index_column(entity) not in frame.table(entity)

    require_declared_location_clones(
        frame, tmp_path / "absent.h5", consumer=_CONSUMER, expected_sha256="0" * 64
    )


@pytest.mark.parametrize("clones", [2, 3])
@pytest.mark.parametrize("stored_as", [str, np.bytes_])
def test_a_base_with_every_declared_copy_passes(
    tmp_path: Path, clones: int, stored_as: type
) -> None:
    path = _write_h5(tmp_path, stored_as(str(clones)))
    with h5py.File(path, mode="r") as h5:
        assert type(h5.attrs[POPULACE_LOCATION_CLONES_ATTR]) is stored_as

    require_declared_location_clones(
        _base(clones), path, consumer=_CONSUMER, expected_sha256=_sha256(path)
    )


def test_a_base_without_its_highest_copy_is_refused(tmp_path: Path) -> None:
    """The tail check reads the pruned base as K = 2 and passes it."""

    path = _write_h5(tmp_path, "3")
    pruned = _without_copy(_base(3), 2)
    receipt = assert_puf_capital_gains_tail_survives_selection(
        pruned, pruned, require_present=True
    )
    assert receipt["passed"] is True

    with pytest.raises(ValueError, match="declares 3 location copies") as error:
        require_declared_location_clones(pruned, path, consumer=_CONSUMER)
    for entity in pruned.entities:
        assert f"'{location_clone_index_column(entity)}': 1" in str(error.value)


@pytest.mark.parametrize("entity", ["person", "household", "tax_unit", "spm_unit"])
def test_one_entity_table_without_its_highest_copy_is_refused(
    tmp_path: Path, entity: str
) -> None:
    path = _write_h5(tmp_path, "2")
    base = _base(2)
    column = location_clone_index_column(entity)
    table = base.table(entity).copy()
    table[column] = 0
    moved = rebuild_frame(base, tables={entity: table})

    with pytest.raises(ValueError, match="declares 2 location copies") as error:
        require_declared_location_clones(moved, path, consumer=_CONSUMER)
    assert f"{{'{column}': 0}}" in str(error.value)


def test_a_base_with_more_copies_than_declared_is_refused(tmp_path: Path) -> None:
    path = _write_h5(tmp_path, "2")

    with pytest.raises(ValueError, match="declares 2 location copies"):
        require_declared_location_clones(_base(3), path, consumer=_CONSUMER)


@pytest.mark.parametrize("declared", [None, "", "0", "02", "-2", "2.0", "two", 2.5])
def test_a_located_base_without_a_declared_count_is_refused(
    tmp_path: Path, declared: object
) -> None:
    path = _write_h5(tmp_path, declared)

    with pytest.raises(ValueError, match="instead of a copy count"):
        require_declared_location_clones(_base(2), path, consumer=_CONSUMER)


def test_partial_location_columns_are_refused_before_the_file_is_opened(
    tmp_path: Path,
) -> None:
    base = _base(2)
    column = location_clone_index_column("family")
    partial = rebuild_frame(
        base, tables={"family": base.table("family").drop(columns=column)}
    )

    with pytest.raises(ValueError, match=rf"lacks \['{column}'\]"):
        require_declared_location_clones(
            partial, tmp_path / "absent.h5", consumer=_CONSUMER
        )


def test_a_base_replaced_as_its_count_is_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The replacement declares the tables' K, so only its digest can refuse it."""

    path = _write_h5(tmp_path, "3")
    read_as = _sha256(path)
    replacement = _write_h5(tmp_path, "2", name="replacement.h5")
    open_h5 = h5py.File

    def replace_then_open(name, *args, **kwargs):
        os.replace(replacement, path)
        return open_h5(name, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", replace_then_open)

    with pytest.raises(ValueError, match="changed while being read"):
        require_declared_location_clones(
            _base(2), path, consumer=_CONSUMER, expected_sha256=read_as
        )


def test_the_preflight_base_load_refuses_a_base_without_its_highest_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_h5(tmp_path, "3")
    base = _base(3)
    loaded = {"frame": _without_copy(base, 2)}
    monkeypatch.setattr(
        preflight_module, "identify_us_multispine_pool_manifest", lambda path: None
    )
    monkeypatch.setattr(l0_refit_export, "load_us_frame", lambda path: loaded["frame"])

    with pytest.raises(ValueError, match="declares 3 location copies"):
        preflight_module._load_preflight_base(path, allow_gate_failed_base_pool=False)

    loaded["frame"] = base
    frame, receipt, pool_h5 = preflight_module._load_preflight_base(
        path, allow_gate_failed_base_pool=False
    )
    assert frame is base
    assert receipt is None
    assert pool_h5 is None


def test_the_release_build_checks_its_base_before_the_tail_check() -> None:
    """The call binds the digest of the bytes read and precedes the tail check."""

    path = _TEST_PATHS.repository / "tools/build_us_fiscal_refresh_release.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (main,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    ]
    (index,) = [
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.If)
        and ast.unparse(node.body[0]).startswith("base_frame = _load_frame(")
    ]
    branch, tail_check = main.body[index : index + 2]

    assert ast.unparse(branch.test) == "pool_frame is None"
    assert [ast.unparse(statement) for statement in branch.body] == [
        "base_frame = _load_frame(base_h5, expected_sha256=base_dataset_sha256)",
        "require_declared_location_clones(base_frame, base_h5, "
        "consumer='US fiscal refresh release builder base H5', "
        "expected_sha256=base_dataset_sha256)",
    ]
    assert ast.unparse(tail_check) == (
        "capital_gains_tail_presence = _shadow_tail_survival("
        "'us_national_capital_gains_tail_presence', base_frame, base_frame)"
    )
