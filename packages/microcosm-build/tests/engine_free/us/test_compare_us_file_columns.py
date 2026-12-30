"""Invented populations only."""

import json

import numpy as np
import pandas as pd
import pytest

from tools.compare_us_file_columns import main


def population():
    row = np.arange(48)
    ids = row + 7348291
    household = pd.DataFrame(
        {
            "household_id": ids,
            "household_weight": np.where(row < 24, 1000.0, 2000.0),
            "household_support_clone_index": row % 2,
        }
    )
    person = pd.DataFrame(
        {
            "person_household_id": ids,
            "person_tax_unit_id": row + 100,
            "income": np.repeat([1000.0, -1000.0, 0.0, np.nan], 12),
            "flag": row < 24,
            "label": "private892761",
        }
    )
    units = pd.DataFrame(
        {"tax_unit_id": row + 100, "gain": np.where(row < 24, 1000, 0)}
    )
    return {
        "household": household.iloc[::-1].copy(),
        "person": person,
        "tax_unit": units,
    }


def write(path, tables, fmt="table"):
    with pd.HDFStore(path, mode="w") as store:
        for name, frame in tables.items():
            store.put(name, frame, format=fmt)


def run(tmp_path, first, second, *options, fmt="table"):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    write(a, first, fmt)
    write(b, second, fmt)
    out = tmp_path / "out.json"
    md = tmp_path / "out.md"
    assert (
        main(
            [
                str(a),
                str(b),
                "--json-out",
                str(out),
                "--markdown-out",
                str(md),
                *options,
            ]
        )
        == 0
    )
    return json.loads(out.read_text()), md.read_text()


def test_offsetting_changes(tmp_path):
    a, b = population(), population()
    b["person"]["income"] *= 0.5
    b["household"] = b["household"].sort_index()
    report, md = run(tmp_path, a, b)
    income = report["columns"]["person.income"]["all"]
    assert income["first"]["net_total"] == income["second"]["net_total"] == 0
    assert income["first"]["positive_total"] == 12_000_000
    assert income["first"]["negative_total"] == -12_000_000
    assert (
        income["ratios"]["positive_total"] == income["ratios"]["negative_total"] == 0.5
    )
    assert income["ratios"]["net_total"] is None
    assert (
        income["first"]["blank_weighted"] == income["first"]["zero_weighted"] == 24000
    )
    assert income["first"]["positive_top10_pct"] == 83.3
    assert income["first"]["negative_top1_pct"] == 8.3
    assert income["first"]["positive_records"] == 0
    assert "positive_total changed" in md and "negative_total changed" in md
    assert "person.label" in report["first"]["omitted"]
    assert "person.label" not in report["columns"]


@pytest.mark.parametrize("fmt", ["table", "fixed"])
def test_memberships_and_halves(tmp_path, fmt):
    a, b = population(), population()
    b["tax_unit"] = b["tax_unit"].iloc[::-1]
    b["household"]["household_support_channel"] = np.where(
        b["household"].pop("household_support_clone_index"), "puf_tax_detail", "asec"
    )
    a["household"]["household_support_clone_index"] *= 2
    report, _ = run(tmp_path, a, b, fmt=fmt)
    for group, total in [("all", 24000), ("asec", 12000), ("puf_tax_detail", 12000)]:
        for label in ("first", "second"):
            assert (
                report["columns"]["person.flag"][group][label]["positive_weighted"]
                == total
            )
            assert (
                report["columns"]["tax_unit.gain"][group][label]["positive_total"]
                == total * 1000
            )


def test_subset_and_missing_columns(tmp_path):
    a, b = population(), population()
    del b["tax_unit"]
    del b["person"]["flag"]
    del b["household"]["household_support_clone_index"]
    b["person"] = b["person"].iloc[1:]
    b["household"] = b["household"].iloc[:-1]
    report, md = run(tmp_path, a, b)
    assert report["first"]["only_tables"] == ["tax_unit"]
    assert "person.flag" in report["first"]["only_columns"]
    assert "No halves available" in md and not report["second"]["halves"]
    income = report["columns"]["person.income"]
    assert "second" not in income["asec"]
    assert income["all"]["ratios"]["positive_records"] == 0.917


def test_concentration_and_loss(tmp_path):
    a, b = population(), population()
    b["person"].loc[0, "income"] = 99887766
    b["person"].loc[12:23, "income"] = 0
    report, md = run(tmp_path, a, b, "--largest-share", "0.9")
    reasons = next(
        x["reasons"]
        for x in report["to look at"]
        if x["column"] == "person.income" and x["group"] == "all"
    )
    assert "second positive concentration" in reasons
    assert "first positive concentration" not in reasons
    assert "lost all negative holders" in reasons
    assert "99887766" not in md + json.dumps(report)


def test_disclosure(tmp_path, capfd):
    a = population()
    a["person"].loc[0:2, "income"] = 0
    a["person"].loc[3, "income"] = 98765431
    a["household"].loc[3, "household_weight"] = 873651
    report, md = run(tmp_path, a, population())
    income = report["columns"]["person.income"]["all"]
    for key in (
        "positive_total",
        "positive_top1_pct",
        "positive_top10_pct",
        "positive_weighted",
        "net_total",
    ):
        assert income["first"][key] == "fewer than ten"
    assert income["ratios"]["positive_total"] is None
    assert "fewer than ten" in md
    output = md + json.dumps(report) + "".join(capfd.readouterr())
    for private in ("98765431", "7348291", "873651", "private892761"):
        assert private not in output


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("duplicate", "duplicate household number"),
        ("blank", "household weight"),
        ("negative", "household weight"),
        ("person", "missing table link"),
        ("tax_unit", "missing table link"),
        ("damaged", "unreadable"),
        ("input", "unreadable"),
        ("output", "produce"),
        ("argument", "Invalid"),
    ],
)
def test_safe_errors(tmp_path, capfd, fault, reason):
    a = population()
    path = tmp_path / "7348291.h5"
    out = tmp_path / "873651.json"
    if fault == "duplicate":
        a["household"].loc[1, "household_id"] = 7348291
    elif fault in ("blank", "negative"):
        a["household"].loc[1, "household_weight"] = (
            np.nan if fault == "blank" else -873651
        )
    elif fault == "person":
        a["person"].loc[1, "person_household_id"] = 98765431
    elif fault == "tax_unit":
        a["tax_unit"].loc[1, "tax_unit_id"] = 98765431
    elif fault == "output":
        out = out / "missing.json"
    write(path, a)
    if fault == "damaged":
        with pd.HDFStore(path, mode="a") as store:
            store._handle.remove_node("/person/table")
    if fault == "input":
        path = tmp_path / "98765431.h5"
    args = [str(path), str(path), "--json-out", str(out)]
    if fault == "argument":
        with pytest.raises(SystemExit) as error:
            main([*args, "--total-change", "private892761"])
        assert error.value.code == 2
    else:
        assert main(args) == 2
    output = "".join(capfd.readouterr())
    assert reason in output
    if fault in ("person", "tax_unit", "damaged"):
        assert ("person" if fault == "damaged" else fault) in output
    for private in ("98765431", "7348291", "873651", "private892761"):
        assert private not in output
    assert not out.exists()


def test_rounding_and_exact_cutoffs(tmp_path):
    a, b = population(), population()
    for file, n in ((a, 2000), (b, 1800)):
        file["person"] = pd.DataFrame(
            {
                "person_household_id": np.full(n, 7348291),
                "value": np.arange(1, n + 1),
            }
        )
        del file["tax_unit"]
    report, _ = run(tmp_path, a, b, "--total-change", "0.2")
    value = report["columns"]["person.value"]["all"]
    assert value["first"]["distinct_nonzero"] == 2000
    assert value["second"]["positive_records"] == 2000
    assert value["second"]["positive_total"] == 1_621_000_000
    assert value["ratios"]["distinct_nonzero"] == 0.9
    assert value["ratios"]["positive_weighted"] == 0.9
    assert value["second"]["negative_total"] == "fewer than ten"
    assert not any(item["column"] == "person.value" for item in report["to look at"])


def test_conflicting_membership_and_output_guard(tmp_path, capfd):
    path = tmp_path / "7348291.h5"
    a = population()
    a["person"].loc[1, "person_tax_unit_id"] = 100
    a["tax_unit"] = a["tax_unit"].drop(1)
    write(path, a)
    for output, message in [
        (path, "overlaps"),
        (tmp_path / "report.json", "unit spans households"),
    ]:
        assert main([str(path), str(path), "--json-out", str(output)]) == 2
        error = "".join(capfd.readouterr())
        assert message in error and "7348291" not in error


def test_a_smaller_file_with_the_same_totals_has_nothing_to_look_at(tmp_path):
    a, b = population(), population()
    row = np.arange(96)
    for file, rows in ((a, row), (b, row[::2])):
        ids = rows + 7348291
        file["household"] = pd.DataFrame(
            {"household_id": ids, "household_weight": 1000.0 * (96 // len(rows))}
        )
        file["person"] = pd.DataFrame(
            {
                "person_id": ids + 5,
                "person_household_id": ids,
                "income": np.where(rows < 48, 1000.0, -1000.0),
            }
        )
        del file["tax_unit"]
    report, _ = run(tmp_path, a, b)
    income = report["columns"]["person.income"]["all"]
    assert income["ratios"]["positive_records"] == 0.5
    assert income["ratios"]["positive_weighted"] == 1.0
    assert income["ratios"]["negative_total"] == 1.0
    assert report["to look at"] == []
    assert "person.person_id" in report["first"]["omitted"]
    assert "household.household_weight" in report["first"]["omitted"]
    assert list(report["columns"]) == ["person.income"]
