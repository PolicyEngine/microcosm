"""Explain how a rebuild differs from the pinned income-year 2022 and 2023 files.

    uv run python experiments/us-asec-processed-source-builder/scripts/characterize_older_pins.py \\
        --year 2022 --rebuilt /tmp/census_cps_2022.h5 --pinned <pinned census_cps_2022.h5> \\
        --receipt experiments/us-asec-processed-source-builder/receipts/characterize_2022.json

The pinned 2022 and 2023 files predate loader commit ``40314a75`` (#824): they
were written with an older person column list and Census's own tax units. A
rebuild follows ``40314a75`` and so differs by design. This script checks, and
records, that the difference is confined to that:

* ``family``, ``household`` and ``spm_unit`` are equal (the tool's comparison);
* both stores hold the same five keys and no node outside their frames, and
  in the ``person`` and ``tax_unit`` frames, which differ by design, no
  repeated column label and no node besides the frame's axes and blocks;
* every person column the pinned file carries is equal, except ``TAX_ID``;
* the rebuild's ``CENSUS_TAX_ID`` equals the pinned ``TAX_ID``;
* the pinned ``person`` columns keep their order in the rebuild, and the
  rebuild's extra columns are listed;
* the pinned ``tax_unit`` table equals the pre-#824 loader's rule, applied to
  the pinned person table: ``person[TAX_UNIT_COLUMNS].groupby(TAX_ID).sum()``
  with the ``TAX_ID`` index copied into a column;
* the rebuild has the pin's five tables and no other, and its person
  columns are exactly the builder's: every requested column (the file's own,
  or an optional one zero-filled) and ``CENSUS_TAX_ID``;
* the rebuild's own tax units are sound. Re-running the construction on the
  rebuilt person table, with Census's ``TAX_ID`` restored, reproduces its
  ``TAX_ID`` (as int64) and its whole ``tax_unit`` table. That table lists
  exactly those ids (1 to K, ascending), and each unit lies in one
  household.

The receipt must be a new file: the script refuses an existing path (a
symlink included) and one that is the rebuilt or pinned store, compared with
``names_one_file``, and writes it with an exclusive create.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.asec_processed_source import (
    ASEC_PROCESSED_TABLE_KEYS,
    PERSON_COLUMNS,
    TAX_UNIT_COLUMNS,
    compare_asec_processed_stores,
    construct_asec_tax_units,
    names_one_file,
    read_asec_processed_store,
    spm_unit_columns_for_year,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _refuse_receipt(receipt: Path, inputs: dict[str, Path]) -> None:
    """Refuse a receipt path that is one of ``inputs`` or already exists
    (a symlink included, even one whose target is missing)."""

    for label, path in inputs.items():
        if names_one_file(receipt, path):
            raise SystemExit(f"error: --receipt {receipt} is the {label}.")
    if os.path.lexists(receipt) or receipt.resolve().exists():
        raise SystemExit(f"error: --receipt {receipt} exists; write a new file.")


def _write_receipt(receipt: Path, text: str) -> None:
    """Write the receipt as a new file: an exclusive create, so a file that
    appeared after the checks, or a symlink, is never replaced."""

    receipt.parent.mkdir(parents=True, exist_ok=True)
    try:
        with receipt.open("x", encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError as error:
        raise SystemExit(
            f"error: --receipt {receipt} exists; write a new file."
        ) from error


def _unit_members(tax_id: pd.Series) -> pd.Series:
    """Each row's tax-unit members, as a frozenset of row positions."""

    positions = pd.Series(range(len(tax_id)), index=tax_id.index)
    members = positions.groupby(tax_id.to_numpy()).agg(frozenset)
    return pd.Series(members.loc[tax_id.to_numpy()].to_numpy(), index=tax_id.index)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    parser.add_argument("--pinned", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    for name in ("rebuilt", "pinned", "receipt"):
        setattr(args, name, getattr(args, name).expanduser())
    inputs = {"rebuilt store": args.rebuilt, "pinned store": args.pinned}
    _refuse_receipt(args.receipt, inputs)

    rebuilt = read_asec_processed_store(args.rebuilt)
    pinned = read_asec_processed_store(args.pinned)
    comparison = compare_asec_processed_stores(args.rebuilt, args.pinned)

    new, old = rebuilt["person"], pinned["person"]
    shared = [column for column in old.columns if column != "TAX_ID"]
    unequal_shared = [
        column for column in shared if not new[column].equals(old[column])
    ]
    legacy_tax_unit = old[list(TAX_UNIT_COLUMNS)].groupby(old["TAX_ID"]).sum()
    legacy_tax_unit["TAX_ID"] = legacy_tax_unit.index
    try:
        pd.testing.assert_frame_equal(
            legacy_tax_unit, pinned["tax_unit"], check_exact=True
        )
        legacy_rule_holds = True
    except AssertionError:
        legacy_rule_holds = False

    reconstructed, reconstructed_table, _ = construct_asec_tax_units(
        new.drop(columns=["TAX_ID"]).assign(TAX_ID=new["CENSUS_TAX_ID"]), args.year
    )
    rebuilt_ids = new["TAX_ID"].to_numpy()
    try:
        pd.testing.assert_frame_equal(
            rebuilt["tax_unit"], reconstructed_table, check_exact=True
        )
        tax_unit_table_reconstructs = True
    except AssertionError:
        tax_unit_table_reconstructs = False
    builder_person_columns = {
        *PERSON_COLUMNS,
        *spm_unit_columns_for_year(args.year),
        *TAX_UNIT_COLUMNS,
        "CENSUS_TAX_ID",
    }
    rebuilt_units = {
        "store_keys_are_the_five_tables": sorted(rebuilt)
        == sorted(pinned)
        == sorted(ASEC_PROCESSED_TABLE_KEYS),
        "person_columns_are_exactly_the_builder_columns": len(new.columns)
        == len(set(new.columns))
        and set(new.columns) == builder_person_columns,
        "reconstruction_equals_rebuilt_tax_id": new["TAX_ID"].dtype == np.dtype("int64")
        and bool(np.array_equal(reconstructed, rebuilt_ids)),
        "tax_unit_table_equals_reconstruction": tax_unit_table_reconstructs,
        "tax_unit_table_lists_person_ids": rebuilt["tax_unit"]["TAX_ID"].tolist()
        == list(range(1, int(rebuilt_ids.max()) + 1))
        == sorted(set(rebuilt_ids.tolist())),
        "units_within_one_household": bool(
            (new["PH_SEQ"].groupby(rebuilt_ids).nunique() == 1).all()
        ),
    }

    hdf5 = {key: table["hdf5"] for key, table in comparison["tables"].items()}
    structure = {
        "store_keys_equal": not comparison["keys_only_candidate"]
        and not comparison["keys_only_reference"],
        "nodes_outside_frames": comparison["nodes_outside_frames"],
        "differing_frames": {
            key: {
                "duplicate_labels": hdf5[key]["duplicate_labels"],
                "unexpected_nodes": hdf5[key]["unexpected_nodes"],
            }
            for key in ("person", "tax_unit")
            if key in hdf5
        },
    }
    structure["sound"] = bool(
        structure["store_keys_equal"]
        and not any(structure["nodes_outside_frames"].values())
        and len(structure["differing_frames"]) == 2
        and not any(
            side
            for frame in structure["differing_frames"].values()
            for report in frame.values()
            for side in report.values()
        )
    )

    receipt = {
        "income_year": args.year,
        "pinned_sha256": _sha256(args.pinned),
        "rebuilt_sha256": _sha256(args.rebuilt),
        "tables_equal": {
            key: table["equal"] for key, table in comparison["tables"].items()
        },
        "store_structure": structure,
        "person": {
            "rows": [int(len(new)), int(len(old))],
            "pinned_columns": int(len(old.columns)),
            "rebuilt_columns": int(len(new.columns)),
            "pinned_columns_other_than_tax_id_equal": not unequal_shared,
            "unequal_pinned_columns_other_than_tax_id": unequal_shared,
            "census_tax_id_equals_pinned_tax_id": bool(
                new["CENSUS_TAX_ID"].equals(old["TAX_ID"])
            ),
            "pinned_column_order_kept": [
                c for c in new.columns if c in set(old.columns)
            ]
            == list(old.columns),
            "rebuilt_only_columns": [
                c for c in new.columns if c not in set(old.columns)
            ],
            # Constructed units against Census's: people whose unit members
            # differ.
            "persons_whose_tax_unit_members_differ": int(
                (_unit_members(new["TAX_ID"]) != _unit_members(old["TAX_ID"])).sum()
            ),
            "tax_units": [int(new["TAX_ID"].nunique()), int(old["TAX_ID"].nunique())],
        },
        "tax_unit": {
            "pinned_shape": list(pinned["tax_unit"].shape),
            "rebuilt_shape": list(rebuilt["tax_unit"].shape),
            "pinned_equals_pre_824_rule_on_pinned_person": legacy_rule_holds,
            "rebuilt": rebuilt_units,
        },
    }
    receipt["explained"] = bool(
        receipt["tables_equal"].get("family")
        and receipt["tables_equal"].get("household")
        and receipt["tables_equal"].get("spm_unit")
        and receipt["person"]["pinned_columns_other_than_tax_id_equal"]
        and receipt["person"]["census_tax_id_equals_pinned_tax_id"]
        and receipt["person"]["pinned_column_order_kept"]
        and legacy_rule_holds
        and all(rebuilt_units.values())
        and structure["sound"]
    )
    _refuse_receipt(args.receipt, inputs)
    _write_receipt(args.receipt, json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt, indent=1))
    return 0 if receipt["explained"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
