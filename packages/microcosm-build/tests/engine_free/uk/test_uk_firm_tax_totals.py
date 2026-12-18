"""UK firm tax totals record and rule doubles (tier 2, step T2): a check-only record."""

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
from microcosm.build.uk_runtime import firm_tax_doubles as doubles
from microcosm.build.uk_runtime import firm_vat_composition as vat_composition
from microcosm.build.uk_runtime.firm_build import (
    UK_FIRM_SECONDARY_THRESHOLD_GBP,
    build_uk_firm_dataset,
)
from microcosm.build.uk_runtime.firm_employment_allowance_takeup import (
    UK_FIRM_EA_LIABILITY_LIMIT_GBP,
    UK_FIRM_EA_PROXY_SECONDARY_RATE,
    UK_FIRM_EA_PROXY_SECONDARY_THRESHOLD_GBP,
)
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_profit import (
    UK_FIRM_PROFIT_CT_SCHEDULE,
    uk_corporation_tax_liability,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_tax_doubles import (
    UK_FIRM_TAX_DOUBLES_MAX_EMPLOYEES,
    UK_FIRM_TAX_DOUBLES_NOT_MODELLED,
    UK_FIRM_TAX_DOUBLES_OUTPUTS,
    UK_FIRM_TAX_DOUBLES_PARAMETERS,
    check_uk_firm_tax_doubles_inputs,
    uk_firm_tax_doubles,
)
from microcosm.build.uk_runtime.firm_tax_totals import (
    UK_FIRM_TAX_TOTALS_FILE,
    check_uk_firm_tax_totals,
    uk_firm_vat_turnover_band,
)
from microcosm.build.uk_runtime.firm_vat_liability_formula import (
    uk_firm_vat_mix_liability,
)
from test_support.paths import paths_for

ROOT = paths_for("microcosm-build").tests.parents[2]
FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
PAYBILL = FIXTURES / "firm_paybill_2024"
TAX_TOTALS = FIXTURES / "firm_tax_totals_2024_25"
PARITY = FIXTURES / "firm_tax_parity_2024"
KEY = "uk_firm_tax_totals"
#: Frozen before any policyengine-uk output existed; re-frozen with three rows
#: appended for pe-uk 32c8e0a37 (notes, 8 December); re-frozen for pe-uk
#: 14babd3d8 (step N0, 17 December) with the de minimis column and 14 edge
#: rows appended, its sha256 recorded before policyengine-uk evaluated them;
#: re-frozen the same day with 6 R&D credit rounding rows appended (Fable's
#: second N0 ruling), again recorded before evaluation.
PARITY_INPUTS_SHA256 = (
    "f9a62b60dcc571f40f0ffaf645810a9cb5be1cb86a640031628962e1ceec744e"
)
#: The R&D credit rows appended in step N0, and which of them pe-uk
#: 14babd3d8's float64 credit moves off the float32 product (all but the
#: control and the non-company row).
N0_CREDIT_ROWS = (
    "rd_credit_ct_moves",
    "rd_credit_mr_moves",
    "rd_credit_excess_moves",
    "rd_credit_augmented_band",
    "rd_credit_non_company",
    "rd_credit_control",
)
N0_CREDIT_ROWS_THAT_MOVE = N0_CREDIT_ROWS[:4]
#: The rows appended in step N0, which must be bit-equal (the prior-year rows
#: are ulp rows by the writer's kink rule, so they are checked here).
N0_EDGE_ROWS = (
    "dm_monthly_limit_exact",
    "dm_monthly_limit_plus_penny",
    "dm_monthly_limit_exact_90",
    "dm_half_exact",
    "dm_half_pass",
    "dm_flag_false",
    "dm_half_fail",
    "dm_simplified_exact",
    "dm_input_zero",
    "dm_input_negative",
    "prior_year_below_100000",
    "prior_year_at_100000",
    "prior_year_above_100000",
    "prior_year_differs_from_this_year",
)
PARITY_META = ("row_id", "family", "role", "edge", "note")
#: The doubles' multiplier is England's; pe-uk's on these rows is the
#: devolved one. Their rateable value is 0, so no tax differs. Decided before
#: any output existed.
DEVOLVED_MULTIPLIER_REGIONS = ("WALES", "SCOTLAND")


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


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("tax_totals")
    ref = _build(root / "ref")
    step = _build(root / "step", tax_totals_dir=TAX_TOTALS)
    return ref, step


def _written(result) -> pd.DataFrame:
    return pd.read_parquet(result["table_path"], engine="pyarrow")


def _close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1.0)


def _within(got, want, *, share=False) -> bool:
    """Per-row tolerance of the pre-registration, on the stored dtype."""
    got = np.asarray(got)
    if got.dtype == bool:
        return bool(np.all(got == np.asarray(want, dtype=bool)))
    want = np.asarray(want).astype(got.dtype).astype(np.float64)
    got = got.astype(np.float64)
    if share:
        return bool(np.all(np.abs(got - want) <= 1e-6))
    return bool(np.all(np.abs(got - want) <= np.maximum(1e-5 * np.abs(want), 0.01)))


def _row(**inputs) -> dict[str, np.ndarray]:
    return uk_firm_tax_doubles(pd.DataFrame([inputs]))


def _parity_inputs() -> pd.DataFrame:
    return pd.read_csv(PARITY / "parity_inputs.csv", keep_default_na=False)


# --- R1, R2, R3: the path is opt-in, refuses what it cannot take, moves nothing ---


def test_the_default_build_never_enters_the_record(tmp_path, monkeypatch, pair) -> None:
    # R1: no keys in a default receipt; the helpers never run.
    import microcosm.build.uk_runtime.firm_build as firm_build

    def _refuse(*args, **kwargs):
        raise AssertionError("a step-T2 helper ran without tax_totals_dir")

    monkeypatch.setattr(firm_build, "check_uk_firm_tax_totals", _refuse)
    monkeypatch.setattr(firm_build, "uk_firm_tax_totals_record", _refuse)
    default = _build(tmp_path / "default")["receipt"]
    assert KEY not in default and "tax_totals" not in default["inputs"]
    ref = pair[0]["receipt"]
    assert KEY not in ref and "tax_totals" not in ref["inputs"]
    assert not any("tax_totals" in key for key in ref["config"])


def _broken(tmp_path, name, edit):
    directory = tmp_path / name
    shutil.copytree(TAX_TOTALS, directory)
    path = directory / UK_FIRM_TAX_TOTALS_FILE
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    edit(rows, path)
    return directory


def test_the_directory_refuses_what_it_cannot_take(tmp_path) -> None:
    # R2: directory and file errors raise before generation.
    empty = tmp_path / "empty"
    empty.mkdir()
    cases = {
        f"has no {UK_FIRM_TAX_TOTALS_FILE}": empty,
        "is missing columns": _broken(
            tmp_path,
            "columns",
            lambda r, p: r.drop(columns="status").to_csv(p, index=False),
        ),
        "duplicated row": _broken(
            tmp_path,
            "duplicate",
            lambda r, p: pd.concat([r, r.iloc[[0]]]).to_csv(p, index=False),
        ),
        "unknown basis": _broken(
            tmp_path,
            "basis",
            lambda r, p: r.assign(
                basis=np.where(r.index == 0, "made_up_basis", r["basis"])
            ).to_csv(p, index=False),
        ),
        "more than one compare row": _broken(
            tmp_path,
            "compare",
            lambda r, p: r.assign(
                role=np.where(r["basis"] == "cash", "compare", r["role"])
            ).to_csv(p, index=False),
        ),
        "all eight VAT band rows or none": _broken(
            tmp_path,
            "bands",
            lambda r, p: r[
                r["basis"] != "hmrc_net_liability_band:Negative_or_Zero"
            ].to_csv(p, index=False),
        ),
    }
    for message, directory in cases.items():
        with pytest.raises(ValueError, match=message):
            _build(tmp_path / "x", tax_totals_dir=directory)
    with pytest.raises(ValueError, match="for tax year 2024-25"):
        check_uk_firm_tax_totals(tax_totals_dir=TAX_TOTALS, data_vintage="2023-24")


def test_the_doubles_refuse_inputs_they_do_not_model() -> None:
    # R2: one refusal per "not modelled" group, the region rule, the head
    # bound and a computed column.
    examples = {
        "vat": ("firm_uses_flat_rate_scheme", True),
        "nic_and_levy": ("firm_class_1a_benefits", 1_000.0),
        "rates": ("firm_months_empty", 3.0),
        "ct_and_surcharge": ("firm_losses_brought_forward", 50_000.0),
    }
    assert set(examples) == set(UK_FIRM_TAX_DOUBLES_NOT_MODELLED)
    for group, (column, value) in examples.items():
        assert column in UK_FIRM_TAX_DOUBLES_NOT_MODELLED[group]
        table = pd.DataFrame({"firm_paybill": [1.0, 2.0], column: [value, value]})
        with pytest.raises(ValueError, match=rf"do not model {column} \({group}\)"):
            uk_firm_tax_doubles(table)
    # A not-modelled column at its default passes.
    check_uk_firm_tax_doubles_inputs(
        pd.DataFrame({"firm_property_occupied": [True], "firm_n_properties": [1]})
    )
    with pytest.raises(ValueError, match="outside England"):
        uk_firm_tax_doubles(
            pd.DataFrame({"firm_region": ["WALES"], "firm_rateable_value": [10.0]})
        )
    # pe-uk (from 32c8e0a37) multiplies head counts in float64, so the only
    # bound is int32 storage itself.
    bound = UK_FIRM_TAX_DOUBLES_MAX_EMPLOYEES
    assert bound == 2**31 - 1
    uk_firm_tax_doubles(pd.DataFrame({"firm_employees": [235_988]}))
    with pytest.raises(ValueError, match="head counts as int32"):
        uk_firm_tax_doubles(pd.DataFrame({"firm_employees": [bound + 1]}))
    with pytest.raises(ValueError, match="head counts as int32"):
        uk_firm_tax_doubles(
            pd.DataFrame(
                {
                    "firm_employees": [1],
                    "firm_employees_below_secondary_threshold": [bound + 1],
                }
            )
        )
    with pytest.raises(ValueError, match="sets computed variables"):
        uk_firm_tax_doubles(pd.DataFrame({"corporation_tax": [1.0]}))
    # Step N0: inputs added after 32c8e0a37 are refused off their default and
    # pass at it, including defaults other than 0; the de minimis flag is
    # modelled, so False passes.
    for column, value in (
        ("firm_special_tax_site_paybill", 1_000.0),
        ("firm_special_tax_site", "ENGLAND_FREEPORT"),
        ("firm_n_local_authorities", 2),
        ("firm_sba_first_year_use_share", 0.5),
        ("firm_ring_fence_profits", 1_000.0),
        ("firm_flat_rate_category", "CATERING"),
    ):
        with pytest.raises(ValueError, match=rf"do not model {column} "):
            uk_firm_tax_doubles(pd.DataFrame({column: [value]}))
    check_uk_firm_tax_doubles_inputs(
        pd.DataFrame(
            {
                "firm_n_local_authorities": [1],
                "firm_sba_first_year_use_share": [1.0],
                "firm_retail_hospitality_leisure_cap_share": [1.0],
                "firm_special_tax_site": ["NONE"],
                "firm_creative_relief_type": ["NONE"],
                "firm_flat_rate_category": ["UNSET"],
                "firm_applies_partial_exemption_de_minimis": [False],
            }
        )
    )


def test_nothing_else_moves(pair) -> None:
    # R3: same firm table; receipts differ only in the two new keys.
    ref, step = pair
    pd.testing.assert_frame_equal(ref["table"], step["table"], check_exact=True)
    pd.testing.assert_frame_equal(_written(ref), _written(step), check_exact=True)
    stripped = copy.deepcopy(step["receipt"])
    del stripped[KEY]
    del stripped["inputs"]["tax_totals"]
    assert stripped == ref["receipt"]
    assert step["receipt"]["inputs"]["tax_totals"] == {
        UK_FIRM_TAX_TOTALS_FILE: sha256_file(TAX_TOTALS / UK_FIRM_TAX_TOTALS_FILE)
    }


# --- R4: identities ---------------------------------------------------------------


def _row_identities(out: dict[str, np.ndarray]) -> None:
    def f(name):
        return out[name].astype(np.float64)

    def same(a, b):
        assert np.all(np.abs(a - b) <= 1e-6 * np.maximum(np.abs(b), 1.0))

    same(
        f("firm_employer_ni"),
        f("firm_employer_ni_before_allowance") - f("employment_allowance"),
    )
    reliefs = (
        f("firm_small_business_rate_relief")
        + f("firm_charitable_rate_relief")
        + f("firm_retail_hospitality_leisure_rate_relief")
    )
    same(f("firm_business_rates_reliefs"), reliefs)
    same(
        f("firm_business_rates"),
        np.maximum(
            f("firm_gross_business_rates") - f("firm_business_rates_reliefs"), 0
        ),
    )
    same(
        f("corporation_tax"),
        np.maximum(
            f("corporation_tax_before_credits") - f("firm_rd_expenditure_credit"), 0
        ),
    )
    registered = out["firm_vat_registered"]
    same(f("firm_vat"), np.where(registered, f("firm_vat_liability_if_registered"), 0))


def test_the_record_adds_up(pair) -> None:
    # R4: row identities on the parity inputs and the test build; the
    # record's sections, ratios and weights recomputed.
    inputs = _parity_inputs().drop(columns=list(PARITY_META))
    _row_identities(uk_firm_tax_doubles(inputs))
    written = _written(pair[1])
    taxes = uk_firm_tax_doubles(written)
    _row_identities(taxes)

    record = pair[1]["receipt"][KEY]
    assert (record["status"], record["role"], record["targets"]) == (
        "assumed",
        "check",
        "none",
    )
    assert record["rules"]["policyengine_uk_commit"] == "14babd3d8"
    assert record["rules"]["period"] == 2024
    assert record["rules"]["parity_inputs_sha256"] == PARITY_INPUTS_SHA256
    assert record["rules"]["parity_outputs_sha256"] == sha256_file(
        PARITY / "parity_outputs.csv"
    )
    w = written["firm_weight"].to_numpy(np.float64)
    for key in (
        "firm_vat",
        "firm_employer_ni",
        "employment_allowance",
        "apprenticeship_levy",
        "corporation_tax",
        "bank_surcharge",
        "firm_business_rates",
    ):
        whole = float((taxes[key].astype(np.float64) * w).sum())
        entry = record["totals"][key]
        if entry["inputs_populated"]:
            assert _close(entry["value"], whole), key
        sections = sum(s[key] for s in record["by_section"].values())
        assert _close(sections, whole), key
    assert _close(
        sum(s["firms"] for s in record["by_section"].values()), float(w.sum())
    )
    assert _close(record["totals"]["firms_weighted"]["value"], float(w.sum()))
    band = uk_firm_vat_turnover_band(written["firm_turnover"].to_numpy(np.float64))
    by_band = record["components"]["vat"]["by_turnover_band"]
    assert len(by_band) == 8
    assert _close(
        sum(b["firm_vat"] for b in by_band), record["components"]["vat"]["vat"]
    )
    for i, b in enumerate(by_band):
        got = float((taxes["firm_vat"].astype(np.float64) * w)[band == i].sum())
        assert _close(b["firm_vat"], got), b["band"]
    for total, entries in record["against_official"].items():
        assert entries[0]["role"] == "compare", total
        for e in entries:
            if e["ratio"] is not None:
                assert _close(e["ratio"], e["model"] / e["official"]), (total, e)
            if e["status"] == "not_pinned":
                assert e["ratio"] is None and e["official"] is None
    base = written["base_weight"].to_numpy(np.float64)
    weights = record["weights"]
    assert weights["rows"] == len(written)
    assert _close(
        weights["kish_effective_sample_size"], w.sum() ** 2 / np.square(w).sum()
    )
    assert _close(weights["max_final_over_base"], float((w / base).max()))
    assert _close(weights["p99_final_over_base"], float(np.percentile(w / base, 99)))
    assert record["bases_sha256"] == sha256_file(TAX_TOTALS / UK_FIRM_TAX_TOTALS_FILE)


def test_the_vat_turnover_bands_follow_the_fixed_rule() -> None:
    # Section 6: turnover <= 0 is band 0; a firm on an edge goes to the band above.
    turnover = np.array(
        [-5.0, 0.0, 1.0, 89_999.0, 90_000.0, 150_000.0, 9_999_999.0, 10_000_000.0]
    )
    assert uk_firm_vat_turnover_band(turnover).tolist() == [0, 0, 1, 1, 2, 3, 6, 7]


# --- R5: pins ---------------------------------------------------------------------


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_files_are_pinned() -> None:
    # R5: the extractor reproduces the basis file; each source sha256 holds;
    # the parity inputs are the frozen file and the writer reproduces them.
    assert _tool("extract_uk_firm_tax_total_bases").main(["--check"]) == 0
    with (TAX_TOTALS / UK_FIRM_TAX_TOTALS_FILE).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["status"] == "not_pinned":
            assert row["source_fixture"] == row["value"] == "", row
            continue
        assert sha256_file(ROOT / row["source_fixture"]) == row["source_sha256"], row
    provenance = json.loads((TAX_TOTALS / "provenance.json").read_text())
    assert provenance[UK_FIRM_TAX_TOTALS_FILE]["sha256"] == sha256_file(
        TAX_TOTALS / UK_FIRM_TAX_TOTALS_FILE
    )
    assert sha256_file(PARITY / "parity_inputs.csv") == PARITY_INPUTS_SHA256
    assert _tool("make_uk_firm_tax_parity_inputs").main(["--check"]) == 0


# --- R6: layer 1, hand-computed rows ----------------------------------------------


def test_labour_kinks_by_hand() -> None:
    # Pay per head £9,100 (£175 x 52).
    for paybill, above in ((9_099.0, 0.0), (9_100.0, 0.0), (9_101.0, 1.0)):
        out = _row(firm_employees=1, firm_paybill=paybill)
        assert _within(out["firm_class_1_earnings_above_secondary_threshold"], above)
        assert _within(out["firm_employer_ni_before_allowance"], 0.138 * above)
    # NIC before EA either side of £5,000: EA takes all of it, then caps.
    out = _row(firm_employees=1, firm_paybill=9_100.0 + 36_000.0)
    assert _within(out["firm_employer_ni_before_allowance"], 0.138 * 36_000)
    assert _within(out["employment_allowance"], 0.138 * 36_000)
    assert _within(out["firm_employer_ni"], 0.0)
    out = _row(firm_employees=1, firm_paybill=9_100.0 + 37_000.0)
    assert _within(out["employment_allowance"], 5_000.0)
    assert _within(out["firm_employer_ni"], 0.138 * 37_000 - 5_000)
    # NIC before EA either side of £100,000: eligibility ends.
    out = _row(firm_employees=10, firm_paybill=91_000.0 + 724_000.0)
    assert _within(out["employment_allowance_eligible"], True)
    assert _within(out["employment_allowance"], 5_000.0)
    out = _row(firm_employees=10, firm_paybill=91_000.0 + 725_000.0)
    assert _within(out["firm_employer_ni_before_allowance"], 0.138 * 725_000)
    assert _within(out["employment_allowance_eligible"], False)
    assert _within(out["employment_allowance"], 0.0)
    # Public bodies lose EA unless charities; single-director companies lose it.
    base = {"firm_employees": 2, "firm_paybill": 60_000.0}
    assert _within(_row(**base, firm_is_public_body=True)["employment_allowance"], 0)
    assert _within(
        _row(**base, firm_is_public_body=True, firm_is_charity=True)[
            "employment_allowance"
        ],
        5_000.0,
    )
    assert _within(
        _row(**base, firm_is_single_director_company=True)["employment_allowance"], 0
    )
    # Below-threshold columns: pay below is capped at heads below x £9,100.
    out = _row(
        firm_employees=3,
        firm_employees_below_secondary_threshold=1,
        firm_paybill=50_000.0,
        firm_paybill_below_secondary_threshold=20_000.0,
    )
    assert _within(
        out["firm_class_1_earnings_above_secondary_threshold"],
        (50_000 - 9_100) - 2 * 9_100,
    )
    # Head counts above int32 range for heads x 9,100 (float64 in pe-uk from
    # 32c8e0a37).
    out = _row(firm_employees=235_988, firm_paybill=8_000_000_000.0)
    above = 8_000_000_000 - 235_988 * 9_100
    assert _within(out["firm_class_1_earnings_above_secondary_threshold"], above)
    assert _within(out["firm_employer_ni_before_allowance"], 0.138 * above)
    out = _row(
        firm_employees=500_000,
        firm_employees_below_secondary_threshold=400_000,
        firm_paybill=12_000_000_000.0,
        firm_paybill_below_secondary_threshold=5_000_000_000.0,
    )
    above = (12_000_000_000 - 400_000 * 9_100) - 100_000 * 9_100
    assert _within(out["firm_class_1_earnings_above_secondary_threshold"], above)
    # Levy either side of paybill £3,000,000.
    for paybill, levy in ((2_999_999.0, 0.0), (3_000_000.0, 0.0), (3_000_001.0, 0.005)):
        assert _within(_row(firm_paybill=paybill)["apprenticeship_levy"], levy)
    assert _within(_row(firm_paybill=10_000_000.0)["apprenticeship_levy"], 35_000.0)


def test_business_rates_kinks_by_hand() -> None:
    def rates(rv, **flags):
        return _row(firm_rateable_value=rv, **flags)

    # Full small business relief to £12,000.
    for rv in (11_999.0, 12_000.0):
        out = rates(rv)
        assert _within(out["firm_gross_business_rates"], 0.499 * rv)
        assert _within(out["firm_small_business_rate_relief"], 0.499 * rv)
        assert _within(out["firm_business_rates"], 0.0)
    # Taper: relief = gross x (1 - 1/E), E = round(3,000 / (RV - 12,000), 3).
    for rv, e in ((12_001.0, 3_000.0), (13_333.0, 2.251), (14_100.0, 1.429)):
        out = rates(rv)
        gross = 0.499 * rv
        assert _within(out["firm_small_business_rate_relief"], gross * (1 - 1 / e))
        assert _within(out["firm_business_rates"], gross / e)
    # E's rounding matters at 13,333: the unrounded taper is 57p away.
    unrounded = 0.499 * 13_333 * (1 - 1_333 / 3_000)
    assert abs(rates(13_333.0)["firm_small_business_rate_relief"][0] - unrounded) > 0.5
    for rv in (15_000.0, 15_001.0):
        out = rates(rv)
        assert _within(out["firm_small_business_rate_relief"], 0.0)
        assert _within(out["firm_business_rates"], 0.499 * rv)
    # The small multiplier stops at £51,000; the high-value one equals standard.
    for rv, multiplier in (
        (50_999.0, 0.499),
        (51_000.0, 0.546),
        (51_001.0, 0.546),
        (499_999.0, 0.546),
        (500_000.0, 0.546),
        (500_001.0, 0.546),
    ):
        out = rates(rv)
        assert _within(out["firm_business_rates_multiplier"], multiplier), rv
        assert _within(out["firm_gross_business_rates"], multiplier * rv), rv
    # Charities: 80% (RV under £51,000, so the small multiplier). Retail,
    # hospitality and leisure: 75%, capped at £110,000.
    out = rates(20_000.0, firm_is_charity=True)
    assert _within(out["firm_charitable_rate_relief"], 0.8 * 0.499 * 20_000)
    assert _within(out["firm_business_rates"], 0.2 * 0.499 * 20_000)
    out = rates(100_000.0, firm_is_rhl_property=True)
    assert _within(out["firm_retail_hospitality_leisure_rate_relief"], 0.75 * 54_600)
    out = rates(2_000_000.0, firm_is_rhl_property=True)
    assert _within(out["firm_retail_hospitality_leisure_rate_relief"], 110_000.0)
    assert _within(out["firm_business_rates"], 0.546 * 2_000_000 - 110_000)
    # Outside England nothing is charged.
    assert _within(rates(20_000.0, firm_in_england=False)["firm_business_rates"], 0)


def test_corporation_tax_kinks_by_hand() -> None:
    def ct(profit, **more):
        return _row(firm_taxable_trading_profit=profit, **more)

    for profit, tax in (
        (49_999.0, 0.19 * 49_999),
        (50_000.0, 0.19 * 50_000),
        (50_001.0, 0.25 * 50_001 - 0.015 * (250_000 - 50_001)),
        (249_999.0, 0.25 * 249_999 - 0.015 * 1),
        (250_000.0, 0.25 * 250_000),
        (250_001.0, 0.25 * 250_001),
        (-10_000.0, 0.0),
    ):
        out = ct(profit)
        assert _within(out["corporation_tax"], tax), profit
        assert _within(out["firm_rdec_excess_payable"], 0.0), profit
    # The credit exceeds the tax; the excess is capped at credit x (1 - 19%).
    out = ct(-10_000.0, firm_qualifying_rd_expenditure=100_000.0)
    assert _within(out["firm_rd_expenditure_credit"], 20_000.0)
    assert _within(out["firm_taxable_profit"], 10_000.0)
    assert _within(out["corporation_tax"], 0.0)
    assert _within(out["firm_rdec_excess_payable"], 20_000 * 0.81)
    out = ct(1_000.0, firm_qualifying_rd_expenditure=100_000.0)
    assert _within(out["firm_rdec_excess_payable"], 20_000 - 0.19 * 21_000)
    # Non-companies pay none.
    out = ct(500_000.0, firm_legal_form="SOLE_PROPRIETOR")
    assert _within(out["corporation_tax"], 0.0)
    # Bank surcharge at the float32 neighbours of £100m and at £100m.
    for profit, surcharge in (
        (99_999_992.0, 0.0),
        (100_000_000.0, 0.0),
        (100_000_008.0, 0.03 * 8),
        (500_000_000.0, 0.03 * 400_000_000),
    ):
        out = ct(profit, firm_is_bank=True)
        assert _within(out["bank_surcharge"], surcharge), profit
        assert _within(out["corporation_tax"], 0.25 * profit), profit
    assert _within(ct(500_000_000.0)["bank_surcharge"], 0.0)


def test_vat_kinks_by_hand() -> None:
    for taxable, registered in ((89_999.0, False), (90_000.0, False), (90_001.0, True)):
        out = _row(firm_standard_rated_supplies=taxable)
        assert _within(out["firm_vat_registered"], registered)
        assert _within(out["firm_vat"], 0.2 * taxable if registered else 0.0)
    out = _row(
        firm_standard_rated_supplies=50_000.0, firm_vat_voluntarily_registered=True
    )
    assert _within(out["firm_vat"], 10_000.0)
    # Recovery share rounded up to a whole percent (the de minimis tests,
    # which this firm meets, switched off: pe-uk 14babd3d8 applies them by
    # default) ...
    out = _row(
        firm_standard_rated_supplies=61_234.0,
        firm_exempt_supplies=38_766.0,
        firm_input_vat=10_000.0,
        firm_vat_voluntarily_registered=True,
        firm_applies_partial_exemption_de_minimis=False,
    )
    assert _within(out["firm_partial_exemption_recovery_share"], 0.62, share=True)
    assert _within(out["firm_vat"], 0.2 * 61_234 - 0.62 * 10_000)
    # ... and an exact whole percent stays put ...
    out = _row(
        firm_standard_rated_supplies=60_000.0,
        firm_exempt_supplies=40_000.0,
        firm_input_vat=10_000.0,
    )
    assert _within(out["firm_partial_exemption_recovery_share"], 0.60, share=True)
    # ... and to 1/10,000 when input VAT exceeds £400,000 a month.
    out = _row(
        firm_standard_rated_supplies=61_234_000.0,
        firm_exempt_supplies=38_766_000.0,
        firm_input_vat=6_000_000.0,
    )
    assert _within(out["firm_partial_exemption_recovery_share"], 0.6124, share=True)
    assert _within(out["firm_vat"], 0.2 * 61_234_000 - 0.6124 * 6_000_000)
    # Reduced and zero rates; no supplies recovers in full.
    out = _row(
        firm_standard_rated_supplies=100_000.0,
        firm_reduced_rated_supplies=40_000.0,
        firm_zero_rated_supplies=60_000.0,
        firm_input_vat=5_000.0,
    )
    assert _within(out["firm_vat_taxable_turnover"], 200_000.0)
    assert _within(out["firm_vat"], 20_000 + 2_000 - 5_000)
    out = _row(firm_input_vat=1_000.0, firm_vat_voluntarily_registered=True)
    assert _within(out["firm_partial_exemption_recovery_share"], 1.0, share=True)
    assert _within(out["firm_vat"], -1_000.0)


def test_vat_de_minimis_by_hand() -> None:
    # Step N0 (pe-uk 14babd3d8): regs 106 and 105A over the year, inclusive.
    def recoverable(**inputs):
        return _row(firm_vat_voluntarily_registered=True, **inputs)[
            "firm_recoverable_input_vat"
        ]

    # 84% share: exempt input VAT 16% x 46,875 = 7,500 passes reg 106 ...
    split = {
        "firm_standard_rated_supplies": 100_000.0,
        "firm_exempt_supplies": 20_000.0,
    }
    assert _within(recoverable(**split, firm_input_vat=46_875.0), 46_875.0)
    # ... and 7,504 does not: the standard method recovers 84%.
    assert _within(recoverable(**split, firm_input_vat=46_900.0), 0.84 * 46_900)
    # Exactly half of input VAT passes; 51% does not (reg 105A fails too).
    half = {
        "firm_standard_rated_supplies": 100_000.0,
        "firm_exempt_supplies": 100_000.0,
    }
    assert _within(recoverable(**half, firm_input_vat=13_999.46), 13_999.46)
    over = {"firm_standard_rated_supplies": 98_000.0, "firm_exempt_supplies": 102_000.0}
    assert _within(recoverable(**over, firm_input_vat=13_999.46), 0.49 * 13_999.46)
    # The flag False keeps the standard method; no test at input VAT <= 0.
    assert _within(
        recoverable(
            **half,
            firm_input_vat=13_999.46,
            firm_applies_partial_exemption_de_minimis=False,
        ),
        0.5 * 13_999.46,
    )
    assert _within(recoverable(**half, firm_input_vat=-1_000.0), -500.0)
    # A wholly exempt firm fails both tests; a wholly taxable one recovers all
    # by its share alone.
    exempt = {"firm_exempt_supplies": 100_000.0, "firm_input_vat": 1_000.0}
    assert _within(recoverable(**exempt), 0.0)
    taxable = {"firm_standard_rated_supplies": 100_000.0, "firm_input_vat": 1_000.0}
    assert _within(recoverable(**taxable), 1_000.0)


# --- R7: layer 2, the committed policyengine-uk fixture ---------------------------


def _parity_outputs() -> tuple[pd.DataFrame, dict]:
    table = pd.read_csv(PARITY / "parity_outputs.csv", dtype=str, keep_default_na=False)
    parameters = json.loads((PARITY / "parity_parameters.json").read_text())
    return table, parameters


def test_the_doubles_equal_policyengine_uk_on_the_fixture() -> None:
    expected, _ = _parity_outputs()
    inputs = _parity_inputs()
    assert expected["row_id"].tolist() == inputs["row_id"].tolist()
    got = uk_firm_tax_doubles(inputs.drop(columns=list(PARITY_META)))
    assert set(expected.columns) == {"row_id", *UK_FIRM_TAX_DOUBLES_OUTPUTS}
    ulp = inputs["role"].to_numpy() == "ulp"
    devolved = inputs["firm_region"].isin(DEVOLVED_MULTIPLIER_REGIONS).to_numpy()
    misses, not_bit_equal, ulp_residuals = [], {}, {}
    for name in UK_FIRM_TAX_DOUBLES_OUTPUTS:
        mine = got[name]
        if mine.dtype == bool:
            theirs = expected[name].map({"True": True, "False": False}).to_numpy()
            ok = mine == theirs
            exact = ok
        else:
            theirs = expected[name].astype(np.float64).to_numpy()
            residual = np.abs(mine.astype(np.float64) - theirs)
            if name == "firm_partial_exemption_recovery_share":
                ok = residual <= 1e-6
            else:
                ok = residual <= np.maximum(1e-5 * np.abs(theirs), 0.01)
            exact = mine.astype(np.float64) == theirs
            if ulp.any():
                ulp_residuals[name] = float(residual[ulp].max())
        skip = ulp | (devolved if name == "firm_business_rates_multiplier" else False)
        bad = inputs["row_id"].to_numpy()[~ok & ~skip]
        misses += [(name, row) for row in bad]
        not_bit_equal[name] = int((~exact & ~skip).sum())
    # Reported, not conditions: bit-equality and the ulp rows' residuals.
    print("not bit-equal by output:", {k: v for k, v in not_bit_equal.items() if v})
    print("ulp row residuals:", {k: v for k, v in ulp_residuals.items() if v})
    assert not misses, misses[:20]


def test_the_n0_edge_rows_are_bit_equal() -> None:
    # Step N0: the appended de minimis and prior-year rows, ulp rows
    # included, equal policyengine-uk 14babd3d8 bit for bit, and Employment
    # Allowance eligibility flips exactly at 100,000.
    expected, _ = _parity_outputs()
    inputs = _parity_inputs()
    rows = inputs["edge"].isin(N0_EDGE_ROWS).to_numpy()
    assert sorted(inputs.loc[rows, "edge"]) == sorted(N0_EDGE_ROWS)
    got = uk_firm_tax_doubles(inputs.drop(columns=list(PARITY_META)))
    for name in UK_FIRM_TAX_DOUBLES_OUTPUTS:
        mine = got[name][rows]
        if mine.dtype == bool:
            theirs = expected.loc[rows, name].map({"True": True, "False": False})
            assert (mine == theirs.to_numpy()).all(), name
        else:
            theirs = expected.loc[rows, name].astype(np.float64).to_numpy()
            assert (mine.astype(np.float64) == theirs).all(), name
    by_edge = dict(zip(inputs["edge"], range(len(inputs)), strict=False))
    eligible = got["employment_allowance_eligible"]
    prior = got["firm_prior_year_secondary_class_1_liabilities"]
    assert prior[by_edge["prior_year_at_100000"]] == np.float32(100_000)
    assert eligible[by_edge["prior_year_below_100000"]]
    assert not eligible[by_edge["prior_year_at_100000"]]
    assert not eligible[by_edge["prior_year_above_100000"]]
    i = by_edge["prior_year_differs_from_this_year"]
    assert prior[i] != got["firm_employer_ni_before_allowance"][i]


def test_the_n0_credit_rows_are_bit_equal_and_test_the_rounding() -> None:
    # Fable's second N0 ruling: on the credit rows the doubles equal
    # policyengine-uk 14babd3d8 bit for bit, and on the rows meant to move the
    # float32 product (32c8e0a37's path) differs from the stored credit.
    expected, _ = _parity_outputs()
    inputs = _parity_inputs()
    rows = inputs["edge"].isin(N0_CREDIT_ROWS).to_numpy()
    assert sorted(inputs.loc[rows, "edge"]) == sorted(N0_CREDIT_ROWS)
    got = uk_firm_tax_doubles(inputs.drop(columns=list(PARITY_META)))
    for name in UK_FIRM_TAX_DOUBLES_OUTPUTS:
        mine = got[name][rows]
        if mine.dtype == bool:
            theirs = expected.loc[rows, name].map({"True": True, "False": False})
            assert (mine == theirs.to_numpy()).all(), name
        else:
            theirs = expected.loc[rows, name].astype(np.float64).to_numpy()
            assert (mine.astype(np.float64) == theirs).all(), name
    rd = inputs["firm_qualifying_rd_expenditure"].to_numpy(np.float32)
    float32_credit = np.multiply(np.float32(0.2), rd, dtype=np.float32)
    stored = expected["firm_rd_expenditure_credit"].astype(np.float32).to_numpy()
    by_edge = dict(zip(inputs["edge"], range(len(inputs)), strict=False))
    for edge in N0_CREDIT_ROWS_THAT_MOVE:
        i = by_edge[edge]
        assert float32_credit[i] != stored[i], edge
    assert (
        float32_credit[by_edge["rd_credit_control"]]
        == stored[by_edge["rd_credit_control"]]
    )
    assert stored[by_edge["rd_credit_non_company"]] == 0


def test_the_doubles_constants_equal_policyengine_uk_parameters() -> None:
    _, parameters = _parity_outputs()
    assert set(parameters) == set(UK_FIRM_TAX_DOUBLES_PARAMETERS)
    for name, value in UK_FIRM_TAX_DOUBLES_PARAMETERS.items():
        entry = parameters[name]
        assert entry["value"] == value, name
        # The Python type decides float32 arithmetic; a mismatch is S1.
        assert entry["type"] == f"builtins.{type(value).__name__}", name
    provenance = json.loads((PARITY / "provenance.json").read_text())
    assert provenance["policyengine_uk"]["commit"].startswith("14babd3d8")
    assert provenance["inputs"]["sha256"] == PARITY_INPUTS_SHA256
    assert provenance["parity_outputs.csv"]["sha256"] == sha256_file(
        PARITY / "parity_outputs.csv"
    )
    assert provenance["parity_parameters.json"]["sha256"] == sha256_file(
        PARITY / "parity_parameters.json"
    )


# --- R8, R9: the copied constants and the solve-side doubles ----------------------


def test_the_copied_constants_equal_the_doubles() -> None:
    # R8: constants copied elsewhere in microcosm equal the doubles'.
    threshold = doubles.NIC_SECONDARY_THRESHOLD_WEEKLY * doubles.WEEKS_IN_YEAR
    assert UK_FIRM_SECONDARY_THRESHOLD_GBP == threshold
    assert UK_FIRM_EA_PROXY_SECONDARY_THRESHOLD_GBP == threshold
    assert UK_FIRM_EA_PROXY_SECONDARY_RATE == doubles.NIC_SECONDARY_RATE
    assert UK_FIRM_EA_LIABILITY_LIMIT_GBP == doubles.EA_PRIOR_YEAR_LIMIT
    schedule = UK_FIRM_PROFIT_CT_SCHEDULE
    assert schedule.main_rate == doubles.CT_MAIN_RATE
    assert schedule.small_profits_rate == doubles.CT_SMALL_PROFITS_RATE
    assert schedule.marginal_relief_fraction == doubles.CT_MARGINAL_RELIEF_FRACTION
    assert schedule.lower_limit == doubles.CT_LOWER_LIMIT
    assert schedule.upper_limit == doubles.CT_UPPER_LIMIT
    assert vat_composition.UK_FIRM_VAT_STANDARD_RATE == doubles.VAT_STANDARD_RATE
    assert vat_composition.UK_FIRM_VAT_REDUCED_RATE == doubles.VAT_REDUCED_RATE


def test_the_ct_double_equals_the_profit_schedule_without_rd() -> None:
    # R8: with no R&D, the CT double equals uk_corporation_tax_liability.
    profit = np.concatenate(
        [
            np.array([-1e6, 0.0, 1.0, 49_999.0, 50_000.0, 50_001.0, 150_000.0]),
            np.array([249_999.0, 250_000.0, 250_001.0, 1e6, 1e8, 2.5e9]),
            np.geomspace(10.0, 3e9, 400),
        ]
    )
    got = uk_firm_tax_doubles(pd.DataFrame({"firm_taxable_trading_profit": profit}))
    stored = profit.astype(np.float32).astype(np.float64)
    assert _within(got["corporation_tax"], uk_corporation_tax_liability(stored))


def test_the_vat_double_equals_the_solve_side_double(pair) -> None:
    # R9: on a wholly standard-rated table (no reduced or zero-rated supplies),
    # the VAT double's liability if registered equals uk_firm_vat_mix_liability.
    table = _written(pair[1])
    for column in ("firm_reduced_rated_supplies", "firm_zero_rated_supplies"):
        if column in table.columns:
            assert (table[column] == 0).all(), column
    table = table.assign(firm_reduced_rated_supplies=0.0, firm_zero_rated_supplies=0.0)
    solve = uk_firm_vat_mix_liability(table)
    got = uk_firm_tax_doubles(table)
    mine = got["firm_vat_liability_if_registered"].astype(np.float64)
    scale = got["firm_output_vat"].astype(np.float64) + table[
        "firm_input_vat"
    ].to_numpy(np.float64)
    tolerance = np.maximum.reduce(
        [1e-5 * np.abs(solve), 3e-7 * np.abs(scale), np.full(len(solve), 0.01)]
    )
    assert len(table) > 1_000
    assert (table["firm_standard_rated_supplies"] > 0).sum() > 1_000
    assert np.all(np.abs(mine - solve) <= tolerance)


def test_the_de_minimis_tests_move_no_build(pair) -> None:
    # Step N0, ruling 1e: on the test builds' written tables, the doubles give
    # the same VAT with the de minimis flag True (policyengine-uk's default,
    # which the table leaves) and False, because no firm is partly exempt.
    for result in pair:
        table = _written(result)
        assert "firm_applies_partial_exemption_de_minimis" not in table.columns
        standard = table["firm_standard_rated_supplies"].to_numpy(np.float64)
        exempt = table["firm_exempt_supplies"].to_numpy(np.float64)
        assert not np.any((standard > 0) & (exempt > 0))
        for column in ("firm_reduced_rated_supplies", "firm_zero_rated_supplies"):
            if column in table.columns:
                assert not np.any(
                    (table[column].to_numpy(np.float64) > 0) & (exempt > 0)
                )
        on = uk_firm_tax_doubles(table)
        off = uk_firm_tax_doubles(
            table.assign(firm_applies_partial_exemption_de_minimis=False)
        )
        for name in (
            "firm_recoverable_input_vat",
            "firm_vat_liability_if_registered",
            "firm_vat",
        ):
            assert np.array_equal(on[name], off[name]), name
