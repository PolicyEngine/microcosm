"""Legal status counts by industry group and employment band (tier 2 step T3).

Conditions R1-R6 of the T3 pre-registration (notes folder,
``tier2-T3-legal-status-preregistration.md``; Opus, standing in for Fable).
R7 is checked by the fit tool.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
from microcosm.build.uk_runtime.firm_attributes import (
    UKFirmAttributeSourceData,
    read_uk_firm_attribute_source_data,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_legal_status_counts import (
    UK_FIRM_LEGAL_STATUS_COUNTS_SEED_TAG,
    relabel_uk_firm_legal_status_counts,
    uk_firm_legal_status_count_targets,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
KEY = "uk_firm_legal_status_counts"
STATUSES = range(1, 8)

# --- R2: the hand table --------------------------------------------------------
#
# Table 12 by hand: groups "01-03" and "45", bands "0-4" and "5+". All seven
# statuses appear in every cell (zeros allowed), as the reader requires.
#   A (01-03, 0-4): s1 50, s2 50.            Rows: s1 w2, s2 w2. At target.
#   B (01-03, 5+):  s1 0, s2 10, s3 30, s4 40, s5 20. Ten rows of weight 1:
#                   s1 x3, s2 x3, s3 x1, s4 x1, s5 x2. M = 10, so
#                   t = (0, 1, 3, 4, 2): surplus s1 +3 (t = 0, rows present),
#                   s2 +2; deficit s3 -2, s4 -3; s5 at target.
#   C (45, 0-4):    s1 1, s2 99. Rows: s1 w10, s2 w10. M = 20, t1 = 0.2, under
#                   half a row's weight: the s1 row leaves for s2.
#   D (45, 5+):     s3 100. One in-frame row s3 w5 (at target), one row out
#                   of frame (s1 w7) and one in frame with zero turnover
#                   (s2 w3): neither is in scope and neither changes.
HAND_SHARES = {
    ("01-03", "0-4"): {1: 50, 2: 50},
    ("01-03", "5+"): {2: 10, 3: 30, 4: 40, 5: 20},
    ("45", "0-4"): {1: 1, 2: 99},
    ("45", "5+"): {3: 100},
}


def _hand_source(shares=HAND_SHARES) -> UKFirmAttributeSourceData:
    fixture = read_uk_firm_attribute_source_data(ATTRIBUTES)
    rows = [
        {
            "industry_group": group,
            "legal_status": s,
            "employment_band": band,
            "enterprises": float(cell.get(s, 0)),
        }
        for (group, band), cell in shares.items()
        for s in STATUSES
    ]
    return UKFirmAttributeSourceData(
        region_turnover=fixture.region_turnover,
        legal_status_turnover=fixture.legal_status_turnover,
        legal_status_employment=pd.DataFrame(rows),
    )


def _hand_frame() -> pd.DataFrame:
    # (sic, employment, status, weight, in_frame, turnover)
    spec = [
        (1, 2, 1, 2.0, True, 50.0),  # A
        (2, 3, 2, 2.0, True, 50.0),  # A
        *[(1, 10, 1, 1.0, True, 100.0)] * 3,  # B s1
        *[(3, 12, 2, 1.0, True, 100.0)] * 3,  # B s2
        (2, 20, 3, 1.0, True, 100.0),  # B s3
        (1, 30, 4, 1.0, True, 100.0),  # B s4
        *[(3, 40, 5, 1.0, True, 100.0)] * 2,  # B s5
        (45, 1, 1, 10.0, True, 60.0),  # C s1
        (45, 4, 2, 10.0, True, 60.0),  # C s2
        (45, 9, 3, 5.0, True, 80.0),  # D s3
        (45, 9, 1, 7.0, False, 80.0),  # out of frame
        (45, 9, 2, 3.0, True, 0.0),  # zero turnover
    ]
    frame = pd.DataFrame(
        spec,
        columns=[
            "sic_code",
            "employment",
            "ons_legal_status",
            "firm_weight",
            "in_frame",
            "annual_turnover_k",
        ],
    )
    frame.insert(0, "firm_id", np.arange(100, 100 + len(frame), dtype=np.int64))
    frame["ons_region_code"] = "E12000007"
    return frame


def _cell(record, group, band):
    return next(
        c
        for c in record["cells"]
        if c["industry_group"] == group and c["employment_band"] == band
    )


def test_r2_hand_table_targets() -> None:
    targets = uk_firm_legal_status_count_targets(_hand_frame(), _hand_source())
    b = targets[(targets.industry_group == "01-03") & (targets.employment_band == "5+")]
    assert b["target"].tolist() == pytest.approx([0, 1, 3, 4, 2, 0, 0])
    assert b["current"].tolist() == pytest.approx([3, 3, 1, 1, 2, 0, 0])
    c = targets[(targets.industry_group == "45") & (targets.employment_band == "0-4")]
    assert c["target"].tolist()[:2] == pytest.approx([0.2, 19.8])
    d = targets[(targets.industry_group == "45") & (targets.employment_band == "5+")]
    # Out-of-frame and zero-turnover rows are outside the mass.
    assert d["mass"].iloc[0] == pytest.approx(5.0)


def test_r2_hand_table_relabel() -> None:
    frame = _hand_frame()
    out, record = relabel_uk_firm_legal_status_counts(frame, _hand_source(), seed=7)
    before = frame["ons_legal_status"].to_numpy()
    after = out["ons_legal_status"].to_numpy()
    changed = np.flatnonzero(before != after)
    # A: nothing moves.
    assert (after[:2] == before[:2]).all()
    assert _cell(record, "01-03", "0-4")["rows_relabelled"] == 0
    # B: all three s1 rows and two of three s2 rows leave; s3 gains 2, s4 3.
    b = _cell(record, "01-03", "5+")
    assert b["rows_relabelled"] == 5
    assert {k: v["after"] for k, v in b["statuses"].items()} == pytest.approx(
        {"1": 0, "2": 1, "3": 3, "4": 4, "5": 2, "6": 0, "7": 0}
    )
    assert set(b["moves"]) <= {"1->3", "1->4", "2->3", "2->4"}
    assert sum(m["rows"] for m in b["moves"].values()) == 5
    assert set(after[2:5]) <= {3, 4}
    assert (after[5:8] == 2).sum() == 1
    assert (after[8:12] == before[8:12]).all()  # s3, s4, s5 rows keep theirs
    # C: the s1 row (target 0.2, under half its weight) leaves for s2.
    assert after[12] == 2 and after[13] == 2
    c = _cell(record, "45", "0-4")
    assert c["moves"] == {"1->2": {"rows": 1, "weight": 10.0}}
    assert c["largest_miss"] == pytest.approx(0.2)
    # D and the out-of-scope rows: unchanged.
    assert (after[14:] == before[14:]).all()
    assert len(changed) == 6 and set(changed) <= {2, 3, 4, 5, 6, 7, 12}
    assert record["rows_relabelled"] == 6
    assert record["weight_relabelled"] == pytest.approx(15.0)
    assert record["scope"] == {"rows": 15, "weight": pytest.approx(39.0)}
    assert record["seed_tag"] == UK_FIRM_LEGAL_STATUS_COUNTS_SEED_TAG
    assert record["status"] == "assumed"
    assert record["targets"] == "none added" and record["weights"] == "unchanged"


def test_r2_the_exact_rows_for_a_fixed_seed() -> None:
    # The pool is the s1 rows then the first two s2 rows in permutation order;
    # midpoints 0.5, 1.5 go to s3 and 2.5, 3.5, 4.5 to s4.
    frame = _hand_frame()
    seed = 7
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, UK_FIRM_LEGAL_STATUS_COUNTS_SEED_TAG])
    )
    # Cells in order (01-03, 0-4), (01-03, 5+): one permutation each.
    rng.permutation(2)
    perm = np.arange(2, 12)[rng.permutation(10)]
    s1 = [i for i in perm if i in (2, 3, 4)]
    s2 = [i for i in perm if i in (5, 6, 7)][:2]
    pool = [i for i in perm if i in set(s1) | set(s2)]
    expected = frame["ons_legal_status"].to_numpy().copy()
    for j, row in enumerate(pool):
        expected[row] = 3 if j < 2 else 4
    expected[12] = 2
    out, _ = relabel_uk_firm_legal_status_counts(frame, _hand_source(), seed=seed)
    np.testing.assert_array_equal(out["ons_legal_status"].to_numpy(), expected)


# --- R3: identities ---------------------------------------------------------------


def _check_identities(frame, out, record, source) -> None:
    before = frame["ons_legal_status"].to_numpy()
    after = out["ons_legal_status"].to_numpy()
    scope = frame["in_frame"].to_numpy(bool) & (
        frame["annual_turnover_k"].to_numpy(float) > 0
    )
    changed = before != after
    assert not (changed & ~scope).any()
    pd.testing.assert_frame_equal(
        frame.drop(columns="ons_legal_status"), out.drop(columns="ons_legal_status")
    )
    targets = uk_firm_legal_status_count_targets(frame, source)
    sums = targets.groupby(["industry_group", "employment_band"]).agg(
        target=("target", "sum"), mass=("mass", "first")
    )
    np.testing.assert_allclose(sums["target"], sums["mass"], rtol=1e-12)
    for cell in record["cells"]:
        w = cell["largest_row_weight"]
        for k, row in cell["statuses"].items():
            assert abs(row["after"] - row["target"]) <= 2.0 * w + 1e-9, (cell, k)
        for move in cell["moves"]:
            old, new = move.split("->")
            assert old != new


def test_r3_identities_on_the_hand_table() -> None:
    frame = _hand_frame()
    source = _hand_source()
    out, record = relabel_uk_firm_legal_status_counts(frame, source, seed=3)
    _check_identities(frame, out, record, source)
    # The bound as derived (1.5 W), here exact or within one row.
    for cell in record["cells"]:
        assert cell["largest_miss"] <= 1.5 * cell["largest_row_weight"] + 1e-12


def test_r3_the_identity_case() -> None:
    # Every cell within half a row's weight of its targets: nothing moves.
    shares = {
        ("01-03", "0-4"): {1: 50, 2: 50},
        ("01-03", "5+"): {1: 30, 2: 30, 3: 10, 4: 10, 5: 20},
        ("45", "0-4"): {1: 50, 2: 50},
        ("45", "5+"): {3: 100},
    }
    frame = _hand_frame()
    source = _hand_source(shares)
    out, record = relabel_uk_firm_legal_status_counts(frame, source, seed=11)
    pd.testing.assert_frame_equal(frame, out)
    assert record["rows_relabelled"] == 0
    assert all(not c["moves"] for c in record["cells"])


def _random_cell(rng, n):
    frame = pd.DataFrame(
        {
            "firm_id": rng.permutation(np.arange(n, dtype=np.int64) * 3 + 1),
            "sic_code": rng.choice([1, 2, 3, 45], n),
            "employment": rng.choice([0, 3, 4, 5, 50, 300], n),
            "ons_legal_status": rng.integers(1, 8, n),
            "firm_weight": rng.gamma(0.7, 3.0, n) + 1e-3,
            "in_frame": rng.random(n) > 0.05,
            "annual_turnover_k": rng.choice([0.0, 10.0, 500.0], n, p=[0.03, 0.5, 0.47]),
        }
    )
    shares = {
        (g, b): {s: int(rng.integers(0, 50)) + (s == 1) for s in STATUSES}
        for g in ("01-03", "45")
        for b in ("0-4", "5+")
    }
    return frame, _hand_source(shares)


@pytest.mark.parametrize("case", range(25))
def test_r3_identities_on_random_frames(case) -> None:
    rng = np.random.default_rng(1000 + case)
    frame, source = _random_cell(rng, int(rng.integers(5, 400)))
    out, record = relabel_uk_firm_legal_status_counts(frame, source, seed=case)
    _check_identities(frame, out, record, source)


# --- R4: errors -------------------------------------------------------------------


def test_r4_a_scoped_row_with_no_group_raises() -> None:
    frame = _hand_frame()
    frame.loc[0, "sic_code"] = 47
    with pytest.raises(ValueError, match="no Table 12 group"):
        relabel_uk_firm_legal_status_counts(frame, _hand_source(), seed=1)
    # Out of scope, the same division is fine.
    frame.loc[0, "in_frame"] = False
    relabel_uk_firm_legal_status_counts(frame, _hand_source(), seed=1)


def test_r4_mass_with_no_table12_count_raises() -> None:
    shares = dict(HAND_SHARES)
    shares[("45", "5+")] = {}
    with pytest.raises(ValueError, match="no Table 12 count"):
        relabel_uk_firm_legal_status_counts(_hand_frame(), _hand_source(shares), seed=1)
    with pytest.raises(ValueError, match="no Table 12 count"):
        uk_firm_legal_status_count_targets(_hand_frame(), _hand_source(shares))


def test_r4_table12_absent_raises() -> None:
    fixture = read_uk_firm_attribute_source_data(ATTRIBUTES)
    source = UKFirmAttributeSourceData(
        region_turnover=fixture.region_turnover,
        legal_status_turnover=fixture.legal_status_turnover,
    )
    with pytest.raises(ValueError, match="Table 12"):
        relabel_uk_firm_legal_status_counts(_hand_frame(), source, seed=1)


def test_r4_table12_absent_with_the_flag_on_raises_in_the_build(tmp_path) -> None:
    attributes = tmp_path / "attributes"
    attributes.mkdir()
    for path in ATTRIBUTES.iterdir():
        if path.name != "ons_legal_status_employment.csv":
            (attributes / path.name).write_bytes(path.read_bytes())
    rules = _Paper()
    with pytest.raises(ValueError, match="legal_status_counts"):
        build_uk_firm_dataset(
            processed_dir=PROCESSED,
            attributes_dir=attributes,
            output_dir=tmp_path / "out",
            rules=rules,
            config=_config(rules),
            legal_status_counts=True,
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_r4_bad_weights_raise(bad) -> None:
    frame = _hand_frame()
    frame.loc[3, "firm_weight"] = bad
    with pytest.raises(ValueError, match="firm_weight"):
        relabel_uk_firm_legal_status_counts(frame, _hand_source(), seed=1)


@pytest.mark.parametrize("bad", [0, 8])
def test_r4_a_status_outside_one_to_seven_raises(bad) -> None:
    frame = _hand_frame()
    frame.loc[3, "ons_legal_status"] = bad
    with pytest.raises(ValueError, match="outside 1-7"):
        relabel_uk_firm_legal_status_counts(frame, _hand_source(), seed=1)


# --- R5: determinism --------------------------------------------------------------


def test_r5_determinism() -> None:
    rng = np.random.default_rng(99)
    frame, source = _random_cell(rng, 600)
    a, rec_a = relabel_uk_firm_legal_status_counts(frame, source, seed=5)
    b, _ = relabel_uk_firm_legal_status_counts(frame, source, seed=5)
    pd.testing.assert_frame_equal(a, b)
    c, rec_c = relabel_uk_firm_legal_status_counts(frame, source, seed=6)
    assert not a["ons_legal_status"].equals(c["ons_legal_status"])
    for cell_a, cell_c in zip(rec_a["cells"], rec_c["cells"], strict=True):
        assert cell_a["mass"] == cell_c["mass"]
        w = cell_a["largest_row_weight"]
        for k in cell_a["statuses"]:
            assert (
                abs(cell_a["statuses"][k]["after"] - cell_c["statuses"][k]["after"])
                <= 4.0 * w + 1e-9
            )
    # A shuffled frame gives the same statuses by firm id.
    shuffled = frame.sample(frac=1.0, random_state=3)
    d, _ = relabel_uk_firm_legal_status_counts(shuffled, source, seed=5)
    by_id_a = a.set_index("firm_id")["ons_legal_status"].sort_index()
    by_id_d = d.set_index("firm_id")["ons_legal_status"].sort_index()
    pd.testing.assert_series_equal(by_id_a, by_id_d)


def test_r5_source_firm_id_orders_rows_when_present() -> None:
    frame = _hand_frame()
    frame["source_firm_id"] = frame["firm_id"] + 1000
    frame["firm_id"] = frame["firm_id"].to_numpy()[::-1]
    a, _ = relabel_uk_firm_legal_status_counts(frame, _hand_source(), seed=7)
    expected, _ = relabel_uk_firm_legal_status_counts(
        _hand_frame(), _hand_source(), seed=7
    )
    np.testing.assert_array_equal(
        a["ons_legal_status"].to_numpy(), expected["ons_legal_status"].to_numpy()
    )


# --- R1 and R6: through the real build at test size ---------------------------------


class _Paper:
    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            ),
            provenance={"rules": "paper formula test double"},
        )


def _config(rules) -> UKFirmGenerationConfig:
    return UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
    ).with_vintage("2024-25")


# The T2 reference recipe (section 6), at test size.
RECIPE = {
    "paybill_dir": FIXTURES / "firm_paybill_2024",
    "employment_allowance": True,
    "public_sector_dir": FIXTURES / "firm_public_sector_2025",
    "profit_dir": FIXTURES / "firm_ct_2024",
    "rateable_value_dir": FIXTURES / "firm_rateable_value_2024",
    "pay_distribution_dir": FIXTURES / "firm_pay_distribution_2024",
    "bpe_dir": FIXTURES / "firm_bpe_2025",
    "bpe_mid_headcount": True,
    "out_of_frame_no_employees": True,
    "rd_tax_credits_dir": FIXTURES / "firm_rd_tax_credits_2024_25",
    "employment_allowance_takeup_dir": FIXTURES
    / "firm_employment_allowance_takeup_2024_25",
    "consumption_dir": FIXTURES / "firm_supply_use_2024",
    "paybill_anchor_dir": FIXTURES / "firm_paybill_anchor_2024",
    "sut_industry_dir": FIXTURES / "firm_sut_industry_2024",
    "sut_input_ratio": True,
}


def _build(tmp_path, name, **kwargs):
    rules = _Paper()
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=_config(rules),
        **RECIPE,
        **kwargs,
    )


def test_r1_the_default_never_enters_the_new_code(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("called on the default path")

    default = inspect.signature(build_uk_firm_dataset).parameters["legal_status_counts"]
    assert default.default is False
    monkeypatch.setattr(firm_build, "relabel_uk_firm_legal_status_counts", refuse)
    plain = _build(tmp_path, "plain")
    off = _build(tmp_path, "off", legal_status_counts=False)
    assert KEY not in off["receipt"]
    assert "legal_status_counts" not in off["receipt"]["config"]
    pd.testing.assert_frame_equal(plain["table"], off["table"])
    strip = ("output",)
    assert {k: v for k, v in plain["receipt"].items() if k not in strip} == {
        k: v for k, v in off["receipt"].items() if k not in strip
    }


IDENTICAL = (
    "firm_id",
    "firm_weight",
    "base_weight",
    "in_frame",
    "firm_turnover",
    "firm_input_costs",
    "firm_sic_section",
    "firm_sic_division",
    "data_vintage",
    "source_firm_id",
    "source_firm_key",
    "vat_scope",
    "vat_registered",
    "firm_standard_rated_supplies",
    "firm_exempt_supplies",
    "firm_vat_voluntarily_registered",
    "firm_input_vat",
    "ons_region_code",
    "firm_region",
    "firm_in_england",
    "firm_household_sales",
    "firm_intermediate_sales",
    "firm_other_final_sales",
)
LISTED = (
    "ons_legal_status",
    "firm_legal_form",
    "firm_is_public_body",
    "firm_is_charity",
    "firm_is_public_sector",
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_paybill",
    "firm_mean_pay",
    "firm_employees_below_secondary_threshold",
    "firm_paybill_below_secondary_threshold",
    "firm_claims_employment_allowance",
    "firm_employment_allowance_rule_claims",
    "firm_is_single_director_company",
    "firm_taxable_trading_profit",
    "firm_qualifying_rd_expenditure",
    "firm_is_sme",
    "firm_rateable_value",
)


def _differs(ref: pd.DataFrame, step: pd.DataFrame, column: str) -> np.ndarray:
    a, b = ref[column], step[column]
    same = (a == b).to_numpy() | (a.isna() & b.isna()).to_numpy()
    return ~same


def locus_violations(ref: pd.DataFrame, step: pd.DataFrame) -> dict[str, int]:
    """Rows that differ outside section 7's locus, per listed column."""

    status_ref = ref["ons_legal_status"].to_numpy()
    status_step = step["ons_legal_status"].to_numpy()
    frame = ref["in_frame"].to_numpy(bool)
    relabelled = status_ref != status_step
    d = {c: _differs(ref, step, c) for c in LISTED}
    public = np.isin(status_ref, (5, 6)) | np.isin(status_step, (5, 6))
    private_both = np.isin(status_ref, (1, 2, 3, 4)) & np.isin(
        status_step, (1, 2, 3, 4)
    )
    mid = (ref["ons_employment"].to_numpy() >= 5) & (
        ref["ons_employment"].to_numpy() <= 249
    )
    company_either = (status_ref == 1) | (status_step == 1)
    rule_either = ref["firm_employment_allowance_rule_claims"].to_numpy(bool) | step[
        "firm_employment_allowance_rule_claims"
    ].to_numpy(bool)
    loci = {
        "ons_legal_status": relabelled & frame,
        "firm_legal_form": relabelled,
        "firm_is_public_body": relabelled,
        "firm_is_charity": relabelled,
        "firm_is_public_sector": relabelled,
        "ons_employment": relabelled | (frame & public) | (frame & private_both & mid),
        "firm_employees": d["ons_employment"] | relabelled,
        "firm_employee_size_band": d["firm_employees"],
        "firm_paybill": d["firm_employees"],
        "firm_mean_pay": d["firm_employees"],
        "firm_employees_below_secondary_threshold": d["firm_employees"],
        "firm_paybill_below_secondary_threshold": d["firm_employees"],
        "firm_claims_employment_allowance": rule_either,
        "firm_employment_allowance_rule_claims": relabelled | d["ons_employment"],
        "firm_is_single_director_company": relabelled | d["ons_employment"],
        "firm_taxable_trading_profit": company_either,
        "firm_qualifying_rd_expenditure": company_either,
        "firm_is_sme": d["ons_employment"]
        | d["firm_employees"]
        | d["firm_qualifying_rd_expenditure"],
        "firm_rateable_value": ref["firm_in_england"].to_numpy(bool),
    }
    out = {c: int((d[c] & ~loci[c]).sum()) for c in LISTED}
    # Row 9 is exact: paybill differs on exactly the rows where employees do.
    out["firm_paybill (equal to employees)"] = int(
        (d["firm_paybill"] != d["firm_employees"]).sum()
    )
    return out


@pytest.fixture(scope="module")
def flag_builds(tmp_path_factory):
    root = tmp_path_factory.mktemp("t3")
    return _build(root, "off"), _build(root, "on", legal_status_counts=True)


def test_r6_the_receipt_carries_the_record(flag_builds) -> None:
    _, on = flag_builds
    record = on["receipt"][KEY]
    assert on["receipt"]["config"]["legal_status_counts"] is True
    assert record["hook"] == "after redraw_uk_firm_small_headcount"
    assert record["rows_relabelled"] > 0
    for cell in record["cells"]:
        w = cell["largest_row_weight"]
        for row in cell["statuses"].values():
            assert abs(row["after"] - row["target"]) <= 2.0 * w + 1e-6
    assert record["largest_miss_over_row_weight"] <= 2.0


def test_r6_the_identical_columns_and_the_column_set(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    assert list(ref.columns) == list(step.columns)
    assert ref.dtypes.equals(step.dtypes)
    assert set(ref.columns) == set(IDENTICAL) | set(LISTED)
    assert len(IDENTICAL) == 23 and len(LISTED) == 19
    for column in IDENTICAL:
        pd.testing.assert_series_equal(ref[column], step[column], check_exact=True)


def test_r6_the_loci(flag_builds) -> None:
    off, on = flag_builds
    violations = locus_violations(off["table"], on["table"])
    assert violations == dict.fromkeys(violations, 0)
    # The relabelled rows equal the record.
    relabelled = (
        off["table"]["ons_legal_status"].to_numpy()
        != on["table"]["ons_legal_status"].to_numpy()
    )
    assert int(relabelled.sum()) == on["receipt"][KEY]["rows_relabelled"]
    # Out-of-frame statuses and region identical.
    outside = ~off["table"]["in_frame"].to_numpy(bool)
    assert not relabelled[outside].any()


def test_r6_the_public_invariant(flag_builds) -> None:
    _, on = flag_builds
    table = on["table"]
    record = on["receipt"]["uk_firm_public_sector"]
    weight = table["firm_weight"].to_numpy(np.float64)
    employment = table["ons_employment"].to_numpy(np.float64)
    status = table["ons_legal_status"].to_numpy()
    for code, target in ((5, 4_020_000.0), (6, 1_977_000.0)):
        rows = status == code
        total = float((weight[rows] * employment[rows]).sum())
        assert abs(total - target) <= 0.5 * weight[rows].max(), code
    assert record is not None
