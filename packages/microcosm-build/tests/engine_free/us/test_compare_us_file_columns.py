"""Invented populations only."""

import json

import numpy as np
import pandas as pd
import pytest

from tools import compare_us_file_columns as comparison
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
    assert income["first"]["positive_records"] == "rounds to zero"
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
    assert value["second"]["negative_total"] == "no such record"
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


def test_twenty_weighted_cuts(tmp_path):
    rng = np.random.default_rng(731)
    homes = np.arange(20_000)
    size = 2 + homes % 5
    weight = 1 + size / 10
    owner = np.repeat(homes, size)
    rows = np.arange(len(owner))
    rank = rows - np.repeat(size.cumsum() - size, size)
    rare = np.zeros(len(rows))
    rare[rng.choice(rows, len(rows) // 500, replace=False)] = 5000
    first = {
        "household": pd.DataFrame(
            {
                "household_id": homes,
                "household_weight": weight,
                "household_support_clone_index": homes % 2,
            }
        ),
        "person": pd.DataFrame(
            {
                "person_household_id": owner,
                "income": rng.lognormal(10, 0.9, len(rows)),
                "balance": np.select([rank == 0, rank == 1], [100.0, -98.0]),
                "rare": rare,
                "flag": rng.random(len(rows)) < 0.5,
                "code": rng.integers(1, 13, len(rows)),
                "label": rng.choice(["east", "west"], len(rows)),
                "age": rng.integers(1, 91, len(rows)),
                "sample_weight": weight[owner],
            }
        ),
    }

    def alerts(cut, frame):
        report, _ = run(tmp_path, first, {"household": cut, "person": frame})
        return {item["column"] for item in report["to look at"]}

    clean = 0
    for seed in range(20):
        keep = np.random.default_rng(seed).choice(
            homes, 8000, replace=False, p=weight / weight.sum()
        )
        cut = first["household"].loc[keep].copy()
        totals = np.bincount(size, weights=weight)
        cut["household_weight"] = (totals / np.maximum(1, np.bincount(size[keep])))[
            size[keep]
        ]
        people = first["person"].loc[np.isin(owner, keep)]
        found = alerts(cut, people)
        print(seed, sorted(found))
        clean += not (found - {"person.rare"})
        for column in ("flag", "income", "code", "balance", "sample_weight", "age"):
            bad = people.copy()
            if column == "flag":
                bad[column] = bad[column].astype(float)
            elif column == "income":
                bad.loc[bad.index[0], column] = np.nan
            elif column == "code":
                bad.loc[bad[column] == 12, column] = 1
            elif column == "balance":
                bad.loc[bad[column] > 0, column] = 96.0
            elif column == "sample_weight":
                bad[column] = 0.0
            else:
                bad.loc[bad.person_household_id % 2 == 1, column] = 0
            assert f"person.{column}" in alerts(cut, bad), (seed, column)
        # Extra nonholders leave both signed holder counts unchanged.
        expanded = pd.concat([people, people[people.balance == 0]], ignore_index=True)
        assert "person.balance" in alerts(cut, expanded), seed
    assert clean >= 19


def homes(n, weight=1, **fields):
    return {
        "household": pd.DataFrame(
            {"household_id": np.arange(n), "household_weight": float(weight), **fields}
        )
    }


def reasons(report, name):
    return [
        reason
        for item in report["to look at"]
        if item["column"] == name
        for reason in item["reasons"]
    ]


@pytest.mark.parametrize(
    "n,old,new,limit,expected",
    [
        (16, 1 / 48, 1 / 16, 0.05, False),
        (50, 0.02, 0.05, 0.05, False),
        (50, 0.02, 0.051, 0.05, True),
        (20, 0.03, 0.10, 0.05, False),
        (20, 0.03, 0.101, 0.05, True),
        (50, 0.08, 0.16, 0.05, False),
        (50, 0.08, 0.161, 0.05, True),
    ],
)
def test_concentration_limits(tmp_path, n, old, new, limit, expected):
    def amounts(count, fraction):
        # Integer totals avoid a summation error at exact cutoffs.
        values = np.full(count, round((1 - fraction) * 48000))
        values[0] = round(fraction * 48000 * (count - 1))
        return values

    a = homes(3 * n, x=amounts(3 * n, old))
    b = homes(n, 3, x=amounts(n, new))
    report, _ = run(tmp_path, a, b, "--largest-share", str(limit))
    found = "second positive concentration" in reasons(report, "household.x")
    assert found == expected
    if old > limit and not expected:
        assert report["concentrated in both files"][0]["column"] == "household.x"


def test_types(tmp_path):
    a = homes(100, flag=True, code=1, width=np.int32(1))
    b = homes(50, 2, flag=1.0, code="one", width=np.int64(1))
    report, md = run(tmp_path, a, b)
    assert report["types"]["household.width"] == ["int32", "int64"]
    assert not reasons(report, "household.width")
    for name in ("flag", "code"):
        assert "type changed" in reasons(report, f"household.{name}")
    assert "bool → float64" in md


def test_blanks(tmp_path):
    a = homes(200, x=np.repeat([1.0, 0.0], 100), other_id=np.arange(200.0))
    b = homes(100, 2, x=np.repeat([1.0, 0.0, np.nan], [50, 40, 10]), other_id=1.0)
    for frame in (a, b):
        frame["household"].loc[:1, "other_id"] = np.nan
    report, _ = run(tmp_path, a, b)
    assert "blank share changed (%)" in reasons(report, "household.x")
    assert not reasons(report, "household.other_id")
    report, _ = run(tmp_path, a, b, "--blank-change", "0.009")
    assert reasons(report, "household.other_id")


def test_values(tmp_path):
    a = homes(1000, text=np.repeat(["stay", "gone", "rare"], [601, 200, 199]), x=False)
    b = homes(500, 2, text="stay", x=np.arange(500) == 0)
    report, md = run(tmp_path, a, b)
    assert "value 2 gone (%)" in reasons(report, "household.text")
    assert "value 1 share changed (%)" in reasons(report, "household.text")
    assert "value 2 new (%)" in reasons(report, "household.x")
    assert "1 rare values gone" in md
    assert "stay" not in md + json.dumps(report)


def test_holder_share(tmp_path):
    a, b = homes(100), homes(50, 2)
    a["person"] = pd.DataFrame(
        {
            "household_id": np.r_[np.arange(100), np.repeat(np.arange(50, 100), 2)],
            "x": np.arange(200) < 100,
        }
    )
    b["person"] = a["person"].iloc[:50]
    report, _ = run(tmp_path, a, b)
    assert "weighted records changed" in reasons(report, "person")
    assert "positive_share_pct changed" in reasons(report, "person.x")
    assert report["columns"]["person.x"]["all"]["first"]["positive_share_pct"] == 50


@pytest.mark.parametrize("invalid", [np.nan, 1.0])
def test_identifiers(tmp_path, invalid, capfd):
    a = homes(50, extra_weight=1, other_id=3)
    b = homes(50, extra_weight=0, other_id=0)
    report, _ = run(tmp_path, a, b)
    for name in ("extra_weight", "other_id"):
        assert "all zero" in reasons(report, f"household.{name}")
    a["person"] = pd.DataFrame({"household_id": [0, 1], "person_id": [1.0, invalid]})
    path = tmp_path / "invalid.h5"
    write(path, a)
    assert main([str(path), str(path), "--json-out", str(tmp_path / "bad.json")]) == 2
    assert "person number" in capfd.readouterr().err


def test_paired_suppression(tmp_path):
    a = homes(501, 1000, household_support_clone_index=np.arange(501) == 500, x=5000)
    b = homes(501, 1000, household_support_clone_index=np.arange(501) == 500, x=5000)
    b["household"].loc[500, "x"] = 0
    report, md = run(tmp_path, a, b)
    groups = report["columns"]["household.x"]
    assert groups["all"]["first"]["positive_weighted"] == 501000
    for group in ("asec", "puf_tax_detail"):
        row = groups[group]
        section = md.split(f"## household.x ({group})")[1].split("##")[0]
        for key in ("positive_weighted", "positive_total", "positive_records"):
            # Neither rendering supplies the subtrahend or a usable ratio.
            assert row["first"][key] == "fewer than ten"
            assert row["ratios"][key] is None
            line = next(s for s in section.splitlines() if s.startswith(f"| {key} |"))
            assert line.split("|")[2].strip() == "fewer than ten"
            assert not line.split("|")[4].strip()
    assert "too few records to say" in md
    assert "lost all positive" not in md + json.dumps(report)


def test_net_change(tmp_path):
    def signed(positive, negative):
        return homes(200, 10000, x=np.repeat([positive, -negative], 100))

    a = signed(100, 98)
    report, _ = run(tmp_path, a, signed(96, 98))
    assert "net_total changed" in reasons(report, "household.x")
    report, _ = run(tmp_path, signed(100, 95), signed(94, 95))
    assert "positive_total changed" in reasons(report, "household.x")
    assert "net_total changed" in reasons(report, "household.x")


def test_byte_batches(tmp_path, monkeypatch):
    calls = []
    original = comparison.read

    def observe(store, entity, columns):
        calls.append(tuple(columns))
        return original(store, entity, columns)

    monkeypatch.setattr(comparison, "read", observe)
    a = homes(100, x=1.0, y=2.0, z=3.0)
    run(tmp_path, a, a, "--batch-bytes", "1600", fmt="fixed")
    assert calls.count(("x", "y")) == calls.count(("z",)) == 2
    assert list(comparison.batches(a["household"][["x"]], 100, 1)) == [["x"]]


def test_report_guide(tmp_path):
    report, md = run(tmp_path, homes(100, x=1), homes(100, x=0))
    assert report["limits"]["batch bytes"] == 256_000_000
    assert report["limits"]["side and net total change"] == 0.05
    for term in ("no such record", "rounds to zero", "fewer than ten", "unrounded"):
        assert term in md and term in " ".join(report["guide"])
    assert md.index("weighted records") < md.index("## to look at")
    assert md.index("## concentrated in both files") < md.index("## Changed types")
    assert "positive_total changed — rounds to zero → no such record" in md


def test_equal_third(tmp_path):
    a = homes(48, amount=700)
    b = {"household": a["household"].iloc[::3].copy()}
    b["household"]["household_weight"] *= 3
    report, _ = run(tmp_path, a, b)
    assert report["to look at"] == []


def test_rare_code_only(tmp_path):
    a = homes(100000, code=np.repeat([1, 2], [99988, 12]))
    b = homes(50000, 2, code=1)
    report, _ = run(tmp_path, a, b)
    assert report["rare losses"] == {"household.code": "1 rare values gone"}
    assert report["to look at"] == []


def test_value_boundaries(tmp_path):
    def codes(n):
        return homes(1000, text=np.repeat(["a", "b"], [n, 1000 - n]))

    for before, after in ((50, 60), (200, 220)):
        report, _ = run(tmp_path, codes(before), codes(after))
        assert not reasons(report, "household.text")
        report, _ = run(tmp_path, codes(before), codes(after + 1))
        assert reasons(report, "household.text")


def test_new_values_above_cutoff(tmp_path):
    a = homes(200, code=np.arange(200) % 100)
    b = homes(200, code=np.arange(200) % 101)
    report, _ = run(tmp_path, a, b)
    assert "value 101 new (%)" in reasons(report, "household.code")
