"""UK firm PAYE RTI check by SIC section (tier 2, step 6b): a report after the solve."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_paye_rti_check import UK_FIRM_PAYE_RTI_GROUPS
from microcosm.build.uk_runtime.firm_rti_section_check import (
    UK_FIRM_RTI_FRAME_SECTIONS,
    UK_FIRM_RTI_SECTION_COLUMNS,
    UK_FIRM_RTI_SECTION_FILE,
    UK_FIRM_RTI_SECTION_GROUPS,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

ROOT = paths_for("microcosm-build").tests.parents[2]
FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
PAYBILL = FIXTURES / "firm_paybill_2024"
ANCHORS = FIXTURES / "firm_paybill_anchor_2024"
RTI_SECTION = FIXTURES / "firm_rti_section_2024_25"
KEY = "uk_firm_paye_rti_check"
CSV_SHA256 = "bf7d432d5f1cfa6bfe27b385ca646ffb2e529b81746570c29312adc9503ee8f7"
RTI_XLSX_SHA256 = "8aafec63ce93a6a8b299c438faf4ce54a535d9ed331c2e2dc30106b8c163748c"


class _Paper:
    """Test rules: the paper formula."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        liability = 0.20 * (
            firms["firm_turnover"].to_numpy(np.float64)
            - firms["firm_input_costs"].to_numpy(np.float64)
        )
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=liability,
            provenance={"rules": "paper test double"},
        )


def _build(path, **kwargs):
    rules = _Paper()
    config = UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
    ).with_vintage("2024-25")
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=path,
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        **kwargs,
    )


def _close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1.0)


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("rti_section")
    ref = _build(root / "ref", paybill_anchor_dir=ANCHORS, paye_rti_check=True)
    step = _build(
        root / "step",
        paybill_anchor_dir=ANCHORS,
        paye_rti_check=True,
        rti_section_dir=RTI_SECTION,
    )
    return ref, step


def _extractor():
    spec = importlib.util.spec_from_file_location(
        "extract_uk_firm_rti_section", ROOT / "tools" / "extract_uk_firm_rti_section.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_default_build_never_enters_the_check(tmp_path, monkeypatch, pair) -> None:
    # R1: default and 6a-only receipts carry neither key; the helpers never run.
    import microcosm.build.uk_runtime.firm_build as firm_build

    def _refuse(*args, **kwargs):
        raise AssertionError("a step-6b helper ran without rti_section_dir")

    monkeypatch.setattr(firm_build, "check_uk_firm_rti_section_check", _refuse)
    monkeypatch.setattr(firm_build, "uk_firm_rti_section_record", _refuse)
    default = _build(tmp_path / "default")["receipt"]
    assert KEY not in default and "rti_section_check" not in default["inputs"]
    ref = pair[0]["receipt"]
    assert "by_section" not in ref[KEY]
    assert "rti_section_check" not in ref["inputs"]
    assert not any("rti" in key for key in ref["config"])


def _broken(tmp_path, name, edit):
    directory = tmp_path / name
    shutil.copytree(RTI_SECTION, directory)
    path = directory / UK_FIRM_RTI_SECTION_FILE
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    edit(rows, path)
    return directory


def test_the_directory_refuses_what_it_cannot_take(tmp_path) -> None:
    # R2: errors raise before generation.
    with pytest.raises(ValueError, match="rti_section_dir needs paye_rti_check"):
        _build(tmp_path / "a", paybill_anchor_dir=ANCHORS, rti_section_dir=RTI_SECTION)
    empty = tmp_path / "empty"
    empty.mkdir()
    cases = {
        "has no paye_rti_section.csv": empty,
        "lacks columns": _broken(
            tmp_path,
            "columns",
            lambda r, p: r.drop(columns="pay_basis").to_csv(p, index=False),
        ),
        "repeats sections": _broken(
            tmp_path,
            "duplicate",
            lambda r, p: pd.concat([r, r.iloc[[2]]]).to_csv(p, index=False),
        ),
        r"has no row for sections \['K'\]": _broken(
            tmp_path,
            "missing",
            lambda r, p: r[r["sic_section"] != "K"].to_csv(p, index=False),
        ),
        "non-positive": _broken(
            tmp_path,
            "zero",
            lambda r, p: r.assign(
                payrolled_employees=np.where(
                    r["sic_section"] == "C", "0", r["payrolled_employees"]
                )
            ).to_csv(p, index=False),
        ),
        "needs one pay_basis": _broken(
            tmp_path,
            "basis",
            lambda r, p: r.assign(
                pay_basis=np.where(r["sic_section"] == "A", "formed", r["pay_basis"])
            ).to_csv(p, index=False),
        ),
    }
    for message, directory in cases.items():
        with pytest.raises(ValueError, match=message):
            _build(
                tmp_path / "x",
                paybill_anchor_dir=ANCHORS,
                paye_rti_check=True,
                rti_section_dir=directory,
            )


def test_nothing_else_moves(pair) -> None:
    # R3: same firm table; receipts differ only in the two new keys.
    ref, step = pair
    pd.testing.assert_frame_equal(ref["table"], step["table"])
    stripped = copy.deepcopy(step["receipt"])
    del stripped[KEY]["by_section"]
    del stripped["inputs"]["rti_section_check"]
    assert stripped == ref["receipt"]
    assert step["receipt"]["inputs"]["rti_section_check"] == {
        UK_FIRM_RTI_SECTION_FILE: CSV_SHA256
    }


def test_the_record_adds_up(pair) -> None:
    # R4: identities to 1e-9.
    receipt, table = pair[1]["receipt"], pair[1]["table"]
    record = receipt[KEY]
    by_section = record["by_section"]
    assert by_section["status"] == "assumed" and by_section["role"] == "check"
    assert by_section["targets"] == "none" and by_section["pay_basis"] == "published"
    sections = by_section["sections"]
    assert list(sections) == list(UK_FIRM_RTI_FRAME_SECTIONS)
    assert list(by_section["rti_only"]) == ["T-U"]
    totals = by_section["totals"]
    assert totals["frame"]["outside_sections_a_to_s"]["weighted_firms"] == 0.0
    national = record["national"]
    pairs = {
        "weighted_employees": national["totals"]["weighted_employees"],
        "weighted_employees_less_proprietors": national["totals"][
            "weighted_employees_less_proprietors"
        ],
        "weighted_paybill_gbp": national["totals"]["weighted_paybill_gbp"],
    }
    groups_6a = national["groups"]
    for key, total in pairs.items():
        whole = [s["frame"]["whole_table"][key] for s in sections.values()]
        assert _close(sum(whole), total), key
        assert _close(totals["frame"]["whole_table"][key], total), key
        framed = sum(s["frame"]["in_frame_only"][key] for s in sections.values())
        assert _close(
            framed, sum(groups_6a[g][key] for g in UK_FIRM_PAYE_RTI_GROUPS[:3])
        ), key
        for reading, group in (
            ("in_frame_statuses_5_6", "in_frame_statuses_5_6"),
            ("in_frame_status_7", "in_frame_status_7"),
        ):
            got = sum(s["frame"][reading][key] for s in sections.values())
            assert _close(got, groups_6a[group][key]), (key, reading)
        grouped = sum(
            g["frame"]["whole_table"][key] for g in by_section["groups"].values()
        )
        assert _close(grouped, total), key
    assert list(by_section["groups"]) == list(UK_FIRM_RTI_SECTION_GROUPS)
    members = [s for m in UK_FIRM_RTI_SECTION_GROUPS.values() for s in m]
    assert sorted(members) == sorted(UK_FIRM_RTI_FRAME_SECTIONS)

    rti = pd.read_csv(RTI_SECTION / UK_FIRM_RTI_SECTION_FILE, keep_default_na=False)
    assert _close(
        float(rti["payrolled_employees"].sum()),
        totals["fixture"]["payrolled_employees"],
    )
    assert _close(
        float(rti["aggregate_pay_gbp"].sum()), totals["fixture"]["aggregate_pay_gbp"]
    )
    anchors = record["anchors"]
    for s, entry in sections.items():
        whole, r = entry["frame"]["whole_table"], entry["rti"]
        ratios = entry["ratios"]["whole_table"]
        assert _close(
            ratios["employees_over_rti"],
            whole["weighted_employees"] / r["payrolled_employees"],
        ), s
        assert _close(
            ratios["paybill_over_rti"],
            whole["weighted_paybill_gbp"] / r["aggregate_pay_gbp"],
        ), s
    gap_employees = sum(
        e["gap_share_of_national"]["employees"] for e in sections.values()
    )
    gap_employees += sum(
        o["employees_share_of_national"] for o in by_section["rti_only"].values()
    )
    assert _close(
        gap_employees,
        (totals["fixture"]["payrolled_employees"] - pairs["weighted_employees"])
        / anchors["paye_rti_payrolled_employees"],
    )
    gap_pay = sum(e["gap_share_of_national"]["pay"] for e in sections.values())
    gap_pay += sum(o["pay_share_of_national"] for o in by_section["rti_only"].values())
    assert _close(
        gap_pay,
        (totals["fixture"]["aggregate_pay_gbp"] - pairs["weighted_paybill_gbp"])
        / anchors["paye_rti_aggregate_pay"],
    )
    # The section's frame weight equals the table's.
    weight = table["firm_weight"].to_numpy(np.float64)
    section = table["firm_sic_section"].to_numpy().astype(str)
    assert _close(
        sections["C"]["frame"]["whole_table"]["weighted_firms"],
        float(weight[section == "C"].sum()),
    )


def test_the_files_are_pinned() -> None:
    # R5: the CSV pin; the xlsx pin equals tier 1's; the extractor's constants.
    assert sha256_file(RTI_SECTION / UK_FIRM_RTI_SECTION_FILE) == CSV_SHA256
    provenance = json.loads((RTI_SECTION / "provenance.json").read_text())
    tier1 = json.loads((ANCHORS / "provenance.json").read_text())
    assert provenance["kind"] == "uk_firm_rti_section_fixture"
    assert provenance["source"]["sha256"] == RTI_XLSX_SHA256
    assert tier1["sources"]["rti"]["sha256"] == RTI_XLSX_SHA256
    assert provenance["source"]["size_bytes"] == tier1["sources"]["rti"]["size_bytes"]
    assert provenance["files"][UK_FIRM_RTI_SECTION_FILE]["sha256"] == CSV_SHA256
    extractor = _extractor()
    spec = importlib.util.spec_from_file_location(
        "extract_uk_firm_paybill_anchor",
        ROOT / "tools" / "extract_uk_firm_paybill_anchor.py",
    )
    anchor_tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(anchor_tool)
    assert extractor.RTI_SHA256 == anchor_tool.RTI_SHA256 == RTI_XLSX_SHA256
    assert extractor.TAX_YEAR == anchor_tool.TAX_YEAR


def test_the_committed_csv_passes_the_extraction_checks() -> None:
    # R6: E2 and E3 recomputed; E1 and E4 read from the provenance.
    with (RTI_SECTION / UK_FIRM_RTI_SECTION_FILE).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == UK_FIRM_RTI_SECTION_COLUMNS
    sections = [row["sic_section"] for row in rows]
    for letter in UK_FIRM_RTI_FRAME_SECTIONS:
        assert sections.count(letter) == 1, letter
    with (ANCHORS / "paybill_anchors.csv").open(newline="") as handle:
        anchors = {row["anchor"]: float(row["value"]) for row in csv.DictReader(handle)}
    employees = sum(float(row["payrolled_employees"]) for row in rows)
    pay = sum(float(row["aggregate_pay_gbp"]) for row in rows)
    assert abs(employees / anchors["paye_rti_payrolled_employees"] - 1) <= 0.002
    assert abs(pay / anchors["paye_rti_aggregate_pay"] - 1) <= 0.002
    assert {row["pay_basis"] for row in rows} == {"published"}
    checks = json.loads((RTI_SECTION / "provenance.json").read_text())[
        "extraction_checks"
    ]
    assert all(checks[name]["passed"] for name in ("E1", "E2", "E3", "E4"))
    assert checks["E1"]["sections"] == list(UK_FIRM_RTI_FRAME_SECTIONS)
    assert len(checks["E1"]["months"]) == 12
