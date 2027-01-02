"""Raw inputs checked against Chronicle registrations (microcosm#1524)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from microcosm.build.pinned_inputs import (
    licence_of,
    manifest_files,
    registration,
    sha256_of_file,
    verify_pinned_file,
)

_MANIFEST = """\
source_id: example
package_id: example-package-2026
license: Open Government Licence v3.0
license_url: https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
attribution: 'Source: an example publisher.'
registration_kind: raw_only
files:
  2026:
    filename: data.csv
    source_url: https://example.org/data.csv
    sha256: {sha}
    size_bytes: {size}
    storage:
      local: false
      r2:
        key: raw/example/data.csv
  2025:
    filename: older.csv
    sha256: {sha}
    size_bytes: {size}
"""


def _write(tmp_path: Path, payload: bytes = b"a,b\n1,2\n") -> tuple[Path, Path]:
    data = tmp_path / "data.csv"
    data.write_bytes(payload)
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        _MANIFEST.format(sha=hashlib.sha256(payload).hexdigest(), size=len(payload)),
        encoding="utf-8",
    )
    return data, manifest


def test_manifest_files_keys_the_entries_by_text(tmp_path: Path) -> None:
    _, path = _write(tmp_path)
    manifest, files = manifest_files(path)
    assert manifest["package_id"] == "example-package-2026"
    assert set(files) == {"2025", "2026"}
    assert files["2026"]["filename"] == "data.csv"


def test_manifest_files_refuses_a_manifest_without_files(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text("package_id: x\nfiles: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="declares no files"):
        manifest_files(path)


def test_unique_keys_refuses_a_key_given_twice(tmp_path: Path) -> None:
    """By default YAML's safe loader keeps a repeated key's last value, as
    before; with unique_keys the manifest is refused, at any depth."""
    path = tmp_path / "manifest.yaml"
    path.write_text(
        "package_id: x\nfiles:\n  data:\n    filename: a.csv\n"
        "  data:\n    filename: b.csv\n",
        encoding="utf-8",
    )
    _, files = manifest_files(path)
    assert files == {"data": {"filename": "b.csv"}}
    with pytest.raises(ValueError, match="'data' given twice"):
        manifest_files(path, unique_keys=True)
    path.write_text(
        "package_id: x\npackage_id: y\nfiles:\n  data:\n    filename: a.csv\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="'package_id' given twice"):
        manifest_files(path, unique_keys=True)
    path.write_text("package_id: x\nfiles:\n  data:\n    filename: a.csv\n")
    manifest, files = manifest_files(path, unique_keys=True)
    assert (manifest["package_id"], files) == ("x", {"data": {"filename": "a.csv"}})
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a YAML mapping"):
        manifest_files(path, unique_keys=True)


def test_unique_keys_refuses_entries_that_collapse_to_one(tmp_path: Path) -> None:
    """A file entry written as a list of pairs, or two file keys with one
    spelling as text, would read as one entry with the last value; by
    default they still do, and with unique_keys they are refused."""
    path = tmp_path / "manifest.yaml"
    path.write_text(
        "package_id: x\nfiles:\n  data:\n"
        "    - [filename, a.csv]\n    - [filename, b.csv]\n",
        encoding="utf-8",
    )
    assert manifest_files(path)[1] == {"data": {"filename": "b.csv"}}
    with pytest.raises(ValueError, match="'data' is not a mapping"):
        manifest_files(path, unique_keys=True)
    path.write_text(
        "package_id: x\nfiles:\n  2026:\n    filename: a.csv\n"
        "  '2026':\n    filename: b.csv\n",
        encoding="utf-8",
    )
    assert manifest_files(path)[1] == {"2026": {"filename": "b.csv"}}
    with pytest.raises(ValueError, match="'2026' given twice"):
        manifest_files(path, unique_keys=True)


def test_unique_keys_refuses_merge_keys_and_unreadable_yaml(tmp_path: Path) -> None:
    """A merge key lets a later key override a merged value without
    repeating a key, so unique_keys refuses it; YAML the loader cannot read
    is refused with the manifest's path, like every other refusal."""
    path = tmp_path / "manifest.yaml"
    path.write_text(
        "package_id: x\nbase: &base\n  filename: a.csv\nfiles:\n  data:\n"
        "    <<: *base\n    filename: b.csv\n",
        encoding="utf-8",
    )
    assert manifest_files(path)[1] == {"data": {"filename": "b.csv"}}
    with pytest.raises(ValueError, match="merge key << not allowed"):
        manifest_files(path, unique_keys=True)
    path.write_text("package_id: x\nfiles: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"manifest\.yaml: "):
        manifest_files(path, unique_keys=True)


def test_verify_pinned_file_records_the_pin(tmp_path: Path) -> None:
    data, path = _write(tmp_path)
    _, files = manifest_files(path)
    record = verify_pinned_file(data, files["2026"])
    assert record == {
        "filename": "data.csv",
        "sha256": sha256_of_file(data),
        "size_bytes": data.stat().st_size,
        "source_url": "https://example.org/data.csv",
        "r2_key": "raw/example/data.csv",
    }
    # Without storage or a URL, both read as empty text.
    assert verify_pinned_file(data, files["2025"])["r2_key"] == ""


def test_verify_pinned_file_refuses_other_bytes(tmp_path: Path) -> None:
    data, path = _write(tmp_path)
    _, files = manifest_files(path)
    data.write_bytes(b"a,b\n1,3\n")  # same size, other bytes
    with pytest.raises(ValueError, match="sha256 differs"):
        verify_pinned_file(data, files["2026"])
    # Development runs may skip the digest, never the size.
    assert verify_pinned_file(data, files["2026"], skip=True)["filename"] == "data.csv"
    data.write_bytes(b"a,b\n")
    with pytest.raises(ValueError, match="size"):
        verify_pinned_file(data, files["2026"], skip=True)


def test_verify_pinned_file_refuses_a_link(tmp_path: Path) -> None:
    data, path = _write(tmp_path)
    _, files = manifest_files(path)
    link = tmp_path / "link.csv"
    link.symlink_to(data)
    with pytest.raises(ValueError, match="regular local file"):
        verify_pinned_file(link, files["2026"])
    with pytest.raises(ValueError, match="regular local file"):
        verify_pinned_file(tmp_path / "absent.csv", files["2026"])


def _pinned_tab(tmp_path: Path, text: str, name: str = "survey.tab") -> tuple:
    """A file written with ``text`` and an entry pinning its bytes, without a
    file name, as a stage's survey tab artifact may be."""
    tab = tmp_path / name
    tab.write_text(text, encoding="utf-8")
    payload = tab.read_bytes()
    return tab, {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def test_verify_pinned_file_records_the_files_own_name_without_one(
    tmp_path: Path,
) -> None:
    tab, entry = _pinned_tab(tmp_path, "a\tb\n1\t2\n")
    record = verify_pinned_file(tab, entry)
    assert record["filename"] == "survey.tab"
    assert record["size_bytes"] == tab.stat().st_size


def test_read_pinned_columns_reads_the_named_columns_as_text_in_blocks(
    tmp_path: Path,
) -> None:
    """A column whose values turn from numbers to text in a later block of
    rows reads, each block's values join in row order, and nothing is
    converted: every value is the file's own text, and a blank is missing."""
    from microcosm.build import pinned_inputs

    rows = 2_500
    lines = ["ID\tAmount\tUnused\tFlag"]
    for row in range(rows):
        amount = "007" if row == 0 else "" if row == 7 else f"{row}.50"
        if row == rows - 1:
            amount = "x"
        lines.append(f"{row}\t{amount}\tjunk{row}\t{'True' if row % 2 else 'False'}")
    tab, entry = _pinned_tab(tmp_path, "\n".join(lines) + "\n")

    table = pinned_inputs.read_pinned_columns(
        tab, entry, ("flag", "id", "AMOUNT"), block_rows=1_000
    )

    # The header's names, in the file's order.
    assert list(table.columns) == ["ID", "Amount", "Flag"]
    assert len(table) == rows
    assert isinstance(table.index, pd.RangeIndex)
    for column in table.columns:
        assert pd.api.types.is_string_dtype(table[column]), column
    assert table["ID"].iloc[-1] == str(rows - 1)
    assert table["Amount"].iloc[0] == "007"
    assert pd.isna(table["Amount"].iloc[7])
    assert table["Amount"].iloc[-1] == "x"
    assert table["Flag"].iloc[1] == "True"
    one_pass = pd.read_csv(tab, sep="\t", usecols=["ID", "Amount", "Flag"], dtype=str)
    pd.testing.assert_frame_equal(table, one_pass)


def test_read_pinned_columns_reads_another_separator(tmp_path: Path) -> None:
    from microcosm.build import pinned_inputs

    tab, entry = _pinned_tab(tmp_path, "A,B\n1,2\n3,4\n", name="survey.csv")
    table = pinned_inputs.read_pinned_columns(tab, entry, ["b"], separator=",")
    assert table["B"].tolist() == ["2", "4"]


def test_read_pinned_columns_refuses_missing_and_repeated_names(
    tmp_path: Path,
) -> None:
    """A name is matched without regard to case, so the header may give it
    once only, in any case; a name the header lacks is refused, naming it."""
    from microcosm.build import pinned_inputs

    tab, entry = _pinned_tab(tmp_path, "Age\tAGE\tSex\tSex\tWeight\n1\t2\t1\t2\t3\n")

    assert pinned_inputs.read_pinned_columns(tab, entry, ["weight"])[
        "Weight"
    ].tolist() == ["3"]
    with pytest.raises(ValueError, match=r"duplicate column\(s\).*\['age'\]"):
        pinned_inputs.read_pinned_columns(tab, entry, ["age", "weight"])
    # Two names pandas would rename (Sex, Sex.1) are refused too.
    with pytest.raises(ValueError, match=r"duplicate column\(s\).*\['sex'\]"):
        pinned_inputs.read_pinned_columns(tab, entry, ["SEX"])
    with pytest.raises(ValueError, match=r"missing required column\(s\): \['income'\]"):
        pinned_inputs.read_pinned_columns(tab, entry, ["weight", "income"])
    with pytest.raises(ValueError, match="needs at least one column name"):
        pinned_inputs.read_pinned_columns(tab, entry, [])


def test_read_pinned_columns_refuses_a_first_row_with_more_fields_than_names(
    tmp_path: Path,
) -> None:
    """A first row of data with more fields than the header has names (every
    row ending in a tab, say) would have pandas read its first field as a row
    label and shift each column, so the file is refused, naming it. A later
    row's extra field is left out, as the old selective read left it out."""
    from microcosm.build import pinned_inputs

    trailing_tabs, trailing_entry = _pinned_tab(
        tmp_path, "A\tB\tC\n1\t2\t3\t\n4\t5\t6\t\n", name="trailing.tab"
    )
    with pytest.raises(
        ValueError,
        match=r"trailing\.tab: its first row of data has 4 fields, "
        r"but its header has 3 names",
    ):
        pinned_inputs.read_pinned_columns(trailing_tabs, trailing_entry, ["a", "c"])

    later_extra, later_entry = _pinned_tab(
        tmp_path, "A\tB\tC\n1\t2\t3\n4\t5\t6\t7\n", name="later.tab"
    )
    table = pinned_inputs.read_pinned_columns(later_extra, later_entry, ["a", "c"])
    assert table.to_dict("list") == {"A": ["1", "4"], "C": ["3", "6"]}


def test_read_pinned_columns_checks_the_pin_first(tmp_path: Path) -> None:
    from microcosm.build import pinned_inputs

    tab, entry = _pinned_tab(tmp_path, "A\tB\n1\t2\n")
    with pytest.raises(ValueError, match="sha256 differs from the registered pin"):
        pinned_inputs.read_pinned_columns(tab, {**entry, "sha256": "f" * 64}, ["a"])
    with pytest.raises(ValueError, match="differs from the registered 1"):
        pinned_inputs.read_pinned_columns(tab, {**entry, "size_bytes": 1}, ["a"])
    link = tmp_path / "link.tab"
    link.symlink_to(tab)
    with pytest.raises(ValueError, match="regular local file"):
        pinned_inputs.read_pinned_columns(link, entry, ["a"])


def test_registration_orders_the_files(tmp_path: Path) -> None:
    _, path = _write(tmp_path)
    manifest, files = manifest_files(path)
    record = registration(manifest, {"2026": {"a": 1}, "2025": {"b": 2}})
    assert record["chronicle_package_id"] == "example-package-2026"
    assert record["registration_kind"] == "raw_only"
    assert list(record["files"]) == ["2025", "2026"]
    assert registration({}, {})["registration_kind"] == "committed"


def test_licence_of_quotes_the_manifest(tmp_path: Path) -> None:
    _, path = _write(tmp_path)
    manifest, _ = manifest_files(path)
    assert licence_of(manifest) == {
        "package_id": "example-package-2026",
        "license": "Open Government Licence v3.0",
        "license_url": (
            "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
        ),
        "attribution": "Source: an example publisher.",
        "license_source": "manifest",
    }
    with pytest.raises(ValueError, match="no licence"):
        licence_of({"package_id": "x"})
    with pytest.raises(ValueError, match="package_id"):
        licence_of({"license": "MIT"})


def test_a_declared_licence_fills_only_a_manifest_that_states_none() -> None:
    declared = {"license": "Open Government Licence v3.0", "attribution": "Ours."}
    assert licence_of({"package_id": "x"}, declared=declared) == {
        "package_id": "x",
        "license": "Open Government Licence v3.0",
        "attribution": "Ours.",
        "license_source": "declared",
    }
    # The manifest's own words win over a declaration.
    stated = {"package_id": "x", "license": "MIT"}
    assert licence_of(stated, declared=declared) == {
        "package_id": "x",
        "license": "MIT",
        "license_source": "manifest",
    }
    with pytest.raises(ValueError, match="but no licence"):
        licence_of({"package_id": "x", "attribution": "Theirs."}, declared=declared)
    with pytest.raises(ValueError, match="declared for x"):
        licence_of({"package_id": "x"}, declared={"attribution": "Ours."})
