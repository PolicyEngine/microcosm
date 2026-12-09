"""Tier 2 step T6: private 250+ headcount (``firm_headcount_250_plus.py``).

The rule is tested on synthetic frames only: no test reads a T6 value from
data. The flag is tested through the real build at test size. R7 (the
allowed list and the AST checks) is run by the report tool; its tests are at
the end of this file.
"""

from __future__ import annotations

import ast
import difflib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
import microcosm.build.uk_runtime.firm_headcount_250_plus as t6
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_headcount import (
    UKFirmBPESource,
    _geometric_pmf,
    _in_frame,
    read_uk_firm_bpe_source,
    remap_uk_firm_large_headcount,
    uk_firm_employee_size_bands,
    uk_firm_employees,
)
from microcosm.build.uk_runtime.firm_headcount_250_plus import (
    UK_FIRM_T6_250_499_EMPLOYEES,
    UK_FIRM_T6_250_499_SALT,
    UK_FIRM_T6_EMPLOYEE_RESIDUAL_LIMIT,
    UKFirmHeadcount250PlusStopError,
    apply_uk_firm_headcount_250_plus,
    geometric_pmf,
    uk_firm_headcount_250_plus_assignment,
    uk_firm_t6_bpe_figures,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
BPE_DIR = FIXTURES / "firm_bpe_2025"
KEY = "uk_firm_headcount_250_plus"


def _bpe() -> UKFirmBPESource:
    return read_uk_firm_bpe_source(BPE_DIR)


def _random(seed: int, n: int = 3_000, s_weight: float = 9_000.0) -> pd.DataFrame:
    """A synthetic frame whose S (in-frame statuses 1-4 at 250+) weighs
    ``s_weight``; employment up to 2,000, as the generator caps it."""

    rng = np.random.default_rng(seed)
    large = rng.random(n) < 0.4
    employment = np.where(large, rng.integers(250, 2_001, n), rng.integers(0, 250, n))
    status = rng.choice(
        [1, 2, 3, 4, 5, 6, 7], n, p=[0.76, 0.03, 0.04, 0.05, 0.04, 0.04, 0.04]
    )
    in_frame = rng.random(n) < 0.97
    weight = rng.uniform(0.3, 6.0, n)
    s = np.isin(status, [1, 2, 3, 4]) & (employment >= 250) & in_frame
    weight = weight * s_weight / weight[s].sum()
    ids = rng.permutation(np.arange(10, 10 + n))
    return pd.DataFrame(
        {
            "firm_id": ids,
            "source_firm_id": ids,
            "employment": employment.astype(np.int64),
            "ons_legal_status": status.astype(np.int64),
            "firm_weight": weight,
            "in_frame": in_frame,
        }
    )


def _s(frame: pd.DataFrame) -> np.ndarray:
    return (
        frame["ons_legal_status"].isin([1, 2, 3, 4]).to_numpy()
        & (frame["employment"].to_numpy() >= 250)
        & frame["in_frame"].to_numpy(bool)
    )


@pytest.fixture(scope="module")
def bpe() -> UKFirmBPESource:
    return _bpe()


# --- the rule on synthetic frames -------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_rule_identities_on_random_frames(seed, bpe) -> None:
    frame = _random(seed)
    new, record = uk_firm_headcount_250_plus_assignment(frame, bpe, seed=42)
    old = frame["employment"].to_numpy()
    s = _s(frame)
    w = frame["firm_weight"].to_numpy()
    status = frame["ons_legal_status"].to_numpy()
    # Nothing outside S moves; S stays at 250+ employment.
    np.testing.assert_array_equal(new[~s], old[~s])
    assert np.all(new[s] >= 250)
    employees = uk_firm_employees(status, new)
    # R's employees are in [250, 499] and total BPE's 1,487k within the residual.
    remapped = remap_uk_firm_large_headcount(frame, bpe, seed=42)[
        "employment"
    ].to_numpy()
    r_mask = s & (remapped <= 499)
    assert r_mask.sum() == record["r_rows"]
    assert np.all((employees[r_mask] >= 250) & (employees[r_mask] <= 499))
    total = float(np.dot(w[r_mask], employees[r_mask]))
    assert total == pytest.approx(record["r_employees"], rel=1e-12)
    assert (
        0.0
        <= total - UK_FIRM_T6_250_499_EMPLOYEES
        <= UK_FIRM_T6_EMPLOYEE_RESIDUAL_LIMIT
    )
    assert record["r_employee_residual"] == pytest.approx(
        total - UK_FIRM_T6_250_499_EMPLOYEES, abs=1e-6
    )
    # The top blocks are step 5's remap, bit for bit.
    top = s & ~r_mask
    np.testing.assert_array_equal(new[top], remapped[top])
    assert record["r_weight"] == pytest.approx(float(w[r_mask].sum()), rel=1e-12)
    assert record["p_weight"] == pytest.approx(float(w[s].sum()), rel=1e-12)
    assert record["clipped"] is False
    assert record["monotone_on_path"] is True
    assert record["weights"] == "unchanged"
    json.dumps(record)


def test_rule_is_independent_of_row_order(bpe) -> None:
    frame = _random(3)
    a, ra = uk_firm_headcount_250_plus_assignment(frame, bpe, seed=42)
    perm = np.random.default_rng(9).permutation(len(frame))
    shuffled = frame.iloc[perm].reset_index(drop=True)
    b, rb = uk_firm_headcount_250_plus_assignment(shuffled, bpe, seed=42)
    np.testing.assert_array_equal(b, a[perm])
    assert ra["mu_star"] == rb["mu_star"]
    assert ra["r_employees"] == pytest.approx(rb["r_employees"], rel=1e-12)


def test_rule_ties_are_keyed_on_firm_id(bpe) -> None:
    """Rows of equal pre-step employment are ordered by the keyed uniform."""

    frame = _random(4)
    s = _s(frame)
    remapped = remap_uk_firm_large_headcount(frame, bpe, seed=42)["employment"]
    r_mask = s & (remapped.to_numpy() <= 499)
    # Give every R row the same employment, so only the tie-break orders them.
    frame.loc[r_mask, "employment"] = 300
    new, _ = uk_firm_headcount_250_plus_assignment(frame, bpe, seed=42)
    # Re-run the large remap on the edited frame to find R again.
    remapped = remap_uk_firm_large_headcount(frame, bpe, seed=42)["employment"]
    r_mask = s & (remapped.to_numpy() <= 499)
    rows = np.flatnonzero(r_mask)
    ids = frame["firm_id"].to_numpy()[rows]
    status = frame["ons_legal_status"].to_numpy()[rows]
    ties = t6.stable_identity_uniforms(
        t6.integer_record_keys(ids, label=UK_FIRM_T6_250_499_SALT),
        seed=42,
        salt=UK_FIRM_T6_250_499_SALT,
    )
    employees = uk_firm_employees(status, new[rows])
    order = np.argsort(ties, kind="stable")
    assert np.all(np.diff(employees[order]) >= 0)


def test_rule_seed_changes_only_the_keyed_ties(bpe) -> None:
    frame = _random(5)
    a, ra = uk_firm_headcount_250_plus_assignment(frame, bpe, seed=42)
    b, rb = uk_firm_headcount_250_plus_assignment(frame, bpe, seed=43)
    s = _s(frame)
    np.testing.assert_array_equal(a[~s], b[~s])
    assert ra["seed"] == 42 and rb["seed"] == 43


def test_pmf_equals_step_5s_private_pmf() -> None:
    for ratio in (0.9, 0.97, 0.99, 0.999, 1.0, 1.001, 1.01, 1.05, 1.2):
        np.testing.assert_array_equal(
            geometric_pmf(250, 499, ratio), _geometric_pmf(250, 499, ratio)
        )


def test_in_frame_equals_step_5s_private_test() -> None:
    frame = _random(1)
    np.testing.assert_array_equal(t6._in_frame(frame), _in_frame(frame))
    bare = frame.drop(columns="in_frame")
    np.testing.assert_array_equal(t6._in_frame(bare), _in_frame(bare))


def test_employee_total_is_monotone_in_mu(bpe) -> None:
    rng = np.random.default_rng(0)
    w = rng.uniform(0.3, 6.0, 800)
    w = w * 4_500 / w.sum()
    upper = np.cumsum(w)
    quantile = (upper - 0.5 * w) / upper[-1]
    totals = [
        float(np.dot(w, t6._employees_at(mu, quantile)[0]))
        for mu in np.linspace(250.5, 498.5, 60)
    ]
    assert all(b >= a for a, b in zip(totals, totals[1:], strict=False))


def test_employment_adds_the_assumed_proprietors(bpe) -> None:
    frame = _random(6)
    new, _ = uk_firm_headcount_250_plus_assignment(frame, bpe, seed=42)
    s = _s(frame)
    remapped = remap_uk_firm_large_headcount(frame, bpe, seed=42)["employment"]
    r_mask = s & (remapped.to_numpy() <= 499)
    status = frame["ons_legal_status"].to_numpy()
    owners = np.select([status == 2, status == 3], [1, 2], 0)
    employees = uk_firm_employees(status, new)
    np.testing.assert_array_equal(new[r_mask], employees[r_mask] + owners[r_mask])


@pytest.mark.parametrize(("s_weight", "code"), [(4_100.0, "S3"), (10_100.0, "S3")])
def test_feasibility_stops_on_both_sides(bpe, s_weight, code) -> None:
    """W_R = S's weight less the top blocks' 4,045: below 2,980 or above
    5,948 stops."""

    frame = _random(2, s_weight=s_weight)
    with pytest.raises(UKFirmHeadcount250PlusStopError) as caught:
        uk_firm_headcount_250_plus_assignment(frame, bpe, seed=42)
    assert caught.value.code == code


def test_source_check_stops_on_a_changed_bpe_figure(bpe) -> None:
    sizes = bpe.size_bands.copy()
    row = (
        (sizes["table"] == "Table 1")
        & (sizes["sector"] == "private_sector")
        & (sizes["size_band"] == "250 to 499")
    )
    sizes.loc[row, "employees_thousand"] = 1_488.0
    edited = UKFirmBPESource(bpe.legal_status, sizes, bpe.sha256)
    with pytest.raises(UKFirmHeadcount250PlusStopError) as caught:
        uk_firm_t6_bpe_figures(edited)
    assert caught.value.code == "S6"


def test_bpe_figures_are_the_preregistered_ones(bpe) -> None:
    figures = uk_firm_t6_bpe_figures(bpe)
    assert figures == {
        "250_499_employees": 1_487_000.0,
        "250_499_businesses": 4_290.0,
        "1000_plus_businesses": 1_970.0,
        "500_999_businesses": 2_075.0,
        "1000_plus_employees": 8_307_000.0,
    }


def test_status_3_rows_at_250_are_counted_as_edge_rows(bpe) -> None:
    frame = _random(7)
    rows = np.flatnonzero(frame["ons_legal_status"].to_numpy() == 1)[:3]
    frame.loc[rows, ["ons_legal_status", "employment", "in_frame"]] = [3, 251, True]
    new, record = uk_firm_headcount_250_plus_assignment(frame, bpe, seed=42)
    status = frame["ons_legal_status"].to_numpy()
    before = uk_firm_employees(status, frame["employment"].to_numpy())
    after = uk_firm_employees(status, new)
    s = _s(frame)
    edge = s & (before < 250) & (after >= 250)
    assert record["edge_200_249_rows"] == int(edge.sum()) >= 1


def test_outside_s_rows_never_move(bpe) -> None:
    frame = _random(8)
    frame.loc[frame.index[:200], "in_frame"] = False
    new, _ = uk_firm_headcount_250_plus_assignment(frame, bpe, seed=42)
    keep = ~_s(frame)
    np.testing.assert_array_equal(new[keep], frame["employment"].to_numpy()[keep])


def test_apply_changes_only_employment_and_keeps_its_dtype(bpe) -> None:
    frame = _random(9).astype({"employment": np.int32})
    out, record = apply_uk_firm_headcount_250_plus(frame, bpe, seed=42)
    assert out["employment"].dtype == np.int32
    pd.testing.assert_frame_equal(
        out.drop(columns="employment"), frame.drop(columns="employment")
    )
    assert record["moved_rows"] == int((out["employment"] != frame["employment"]).sum())


def test_record_fields(bpe) -> None:
    _, record = uk_firm_headcount_250_plus_assignment(_random(10), bpe, seed=42)
    for field in (
        "status",
        "role",
        "base",
        "route",
        "ea_cost",
        "seed",
        "salt",
        "bpe_sha256",
        "p_rows",
        "p_weight",
        "top_1000_rows",
        "top_1000_weight",
        "top_1000_employees",
        "top_500_rows",
        "top_500_weight",
        "top_500_employees",
        "top_block_edge_rows",
        "top_block_edge_weight",
        "r_rows",
        "r_weight",
        "r_count_residual",
        "r_employees",
        "r_employee_residual",
        "mu_star",
        "ratio",
        "clipped",
        "moved_rows",
        "moved_weight",
        "delta_employees",
        "edge_200_249_rows",
        "edge_200_249_weight",
        "outside_s_rows",
        "weights",
    ):
        assert field in record, field
    assert record["base"] == "includes a post hoc step (T5-ph, after T5's S3)"
    assert record["route"] == "(c), employee-total form"
    assert record["r_count_residual"] == pytest.approx(record["r_weight"] - 4_290.0)


def test_module_imports_no_private_name() -> None:
    import ast

    tree = ast.parse(inspect.getsource(t6))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert not alias.name.startswith("_"), alias.name


# --- the flag through the real build at test size ---------------------------------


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


# T5-ph's step recipe at test size (T4a's recipe plus pay by size, post hoc).
RECIPE = {
    "paybill_dir": FIXTURES / "firm_paybill_2024",
    "employment_allowance": True,
    "public_sector_dir": FIXTURES / "firm_public_sector_2025",
    "public_headcount_by_industry_dir": FIXTURES / "firm_public_sector_industry_2025",
    "profit_dir": FIXTURES / "firm_ct_2024",
    "rateable_value_dir": FIXTURES / "firm_rateable_value_2024",
    "pay_distribution_dir": FIXTURES / "firm_pay_distribution_2024",
    "bpe_dir": BPE_DIR,
    "bpe_mid_headcount": True,
    "out_of_frame_no_employees": True,
    "rd_tax_credits_dir": FIXTURES / "firm_rd_tax_credits_2024_25",
    "employment_allowance_takeup_dir": FIXTURES
    / "firm_employment_allowance_takeup_2024_25",
    "consumption_dir": FIXTURES / "firm_supply_use_2024",
    "paybill_anchor_dir": FIXTURES / "firm_paybill_anchor_2024",
    "sut_industry_dir": FIXTURES / "firm_sut_industry_2024",
    "sut_input_ratio": True,
    "legal_status_counts": True,
    "pay_by_size_dir": FIXTURES / "firm_pay_by_size_2015",
    "pay_by_size_post_hoc": True,
}


def _build(tmp_path, name, **kwargs):
    rules = _Paper()
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=_config(rules),
        **{**RECIPE, **kwargs},
    )


def test_r1_the_default_never_enters_the_new_code(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("called on the default path")

    parameter = inspect.signature(build_uk_firm_dataset).parameters[
        "headcount_250_plus"
    ]
    assert parameter.default is False
    monkeypatch.setattr(firm_build, "apply_uk_firm_headcount_250_plus", refuse)
    plain = _build(tmp_path, "plain")
    off = _build(tmp_path, "off", headcount_250_plus=False)
    for receipt in (plain["receipt"], off["receipt"]):
        assert KEY not in receipt
        assert "headcount_250_plus" not in receipt["config"]
    pd.testing.assert_frame_equal(plain["table"], off["table"])
    strip = ("output",)
    assert {k: v for k, v in plain["receipt"].items() if k not in strip} == {
        k: v for k, v in off["receipt"].items() if k not in strip
    }


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"bpe_mid_headcount": False}, "needs bpe_dir and bpe_mid_headcount"),
        ({"bpe_large_headcount": True}, "cannot be combined"),
        ({"headcount_coverage": True}, "cannot be combined"),
        ({"bpe_turnover": True}, "cannot be combined"),
    ],
)
def test_r1_flag_dependencies(tmp_path, monkeypatch, change, match) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the generator ran")

    monkeypatch.setattr(firm_build, "generate_uk_firm_population", refuse)
    with pytest.raises(ValueError, match=match):
        _build(tmp_path, "x", headcount_250_plus=True, **change)


def test_r1_flag_refuses_a_large_employment_mean(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        firm_build,
        "generate_uk_firm_population",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("the generator ran")),
    )
    rules = _Paper()
    with pytest.raises(ValueError, match="cannot be combined"):
        build_uk_firm_dataset(
            processed_dir=PROCESSED,
            attributes_dir=ATTRIBUTES,
            output_dir=tmp_path / "m",
            rules=rules,
            config=UKFirmGenerationConfig(
                seed=42,
                n_iterations=20,
                sample_window_fraction=0.02,
                sample_tail_fraction=0.005,
                firm_rules=rules,
                large_employment_mean=1_500.0,
            ).with_vintage("2024-25"),
            **{**RECIPE, "headcount_250_plus": True},
        )


def test_r1_flag_needs_bpe_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        firm_build,
        "generate_uk_firm_population",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("the generator ran")),
    )
    with pytest.raises(ValueError):
        _build(
            tmp_path,
            "n",
            headcount_250_plus=True,
            bpe_dir=None,
            bpe_mid_headcount=False,
            out_of_frame_no_employees=False,
            employment_allowance_takeup_dir=None,
        )


# The columns the flag may move (pre-registration section 9).
ALLOWED = {
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_paybill",
    "firm_mean_pay",
    "firm_employees_below_secondary_threshold",
    "firm_paybill_below_secondary_threshold",
    "firm_is_sme",
    "firm_rateable_value",
    "firm_qualifying_rd_expenditure",
    "firm_claims_employment_allowance",
}


def _differs(ref: pd.DataFrame, step: pd.DataFrame, column: str) -> np.ndarray:
    a, b = ref[column], step[column]
    return ~((a == b).to_numpy() | (a.isna() & b.isna()).to_numpy())


@pytest.fixture(scope="module")
def flag_builds(tmp_path_factory):
    root = tmp_path_factory.mktemp("t6")
    try:
        on = _build(root, "on", headcount_250_plus=True)
    except UKFirmHeadcount250PlusStopError as stop:
        pytest.skip(f"test-size frame is infeasible for T6 ({stop.code})")
    return _build(root, "off"), on


def test_r6_the_receipt_carries_the_record(flag_builds) -> None:
    off, on = flag_builds
    assert on["receipt"]["config"]["headcount_250_plus"] is True
    record = on["receipt"][KEY]
    assert record["status"] == "assumed"
    assert record["clipped"] is False
    assert KEY not in off["receipt"]
    assert "headcount_250_plus" not in off["receipt"]["config"]
    json.dumps(record)


def test_r6_only_listed_columns_move_and_weights_hold(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    assert list(ref.columns) == list(step.columns)
    np.testing.assert_array_equal(ref["firm_id"], step["firm_id"])
    np.testing.assert_array_equal(ref["firm_weight"], step["firm_weight"])
    moved = {c for c in ref.columns if _differs(ref, step, c).any()}
    assert moved <= ALLOWED, moved - ALLOWED
    assert "ons_employment" in moved


def test_r6_employment_moves_only_in_s(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    s = (
        ref["ons_legal_status"].isin([1, 2, 3, 4]).to_numpy()
        & (ref["ons_employment"].to_numpy() >= 250)
        & ref["in_frame"].to_numpy(bool)
    )
    changed = _differs(ref, step, "ons_employment")
    assert not (changed & ~s).any()
    assert np.all(step["ons_employment"].to_numpy()[s] >= 250)


def test_r6_public_rows_keep_paybill(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    u = ref["ons_legal_status"].isin([5, 6]).to_numpy()
    for column in ("firm_paybill", "firm_employees", "ons_employment"):
        np.testing.assert_array_equal(
            ref[column].to_numpy()[u], step[column].to_numpy()[u]
        )


# --- the report tool (R7, outcomes, ranges, loci, naming, stops) ------------------

REPOSITORY = PATHS.repository
TOOL_NAME = "report_uk_firm_headcount_250_plus"


def _tool():
    if TOOL_NAME in sys.modules:
        return sys.modules[TOOL_NAME]
    spec = importlib.util.spec_from_file_location(
        TOOL_NAME, REPOSITORY / "tools" / f"{TOOL_NAME}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _safe_argv(tmp_path: Path, *extra: str) -> list[str]:
    """Temporary paths for every path argument (never the real builds)."""

    for name in ("t5ph", "t6", "out", "notes"):
        (tmp_path / name).mkdir(exist_ok=True)
    return [
        "--t5ph-builds",
        str(tmp_path / "t5ph"),
        "--t6-builds",
        str(tmp_path / "t6"),
        "--out",
        str(tmp_path / "out"),
        "--notes",
        str(tmp_path / "notes"),
        "--expected",
        str(tmp_path / "out" / "expected.json"),
        "--t5ph-results",
        str(tmp_path / "t5ph-results.json"),
        *extra,
    ]


# --- R7 on synthetic diffs ---------------------------------------------------------------

BASE_BUILD = '''"""Module."""

import numpy as np


def build_uk_firm_dataset(
    x,
    *,
    bpe_dir=None,
    pay_by_size_post_hoc: bool = False,
):
    """Build.

    More.
    """
    firms = x
    y = np.asarray(firms) + 1
    table = y
    return table


def helper(a):
    return a
'''

GOOD_BUILD = '''"""Module."""

import numpy as np
from microcosm.build.uk_runtime.firm_headcount_250_plus import (
    apply_uk_firm_headcount_250_plus,
)


def build_uk_firm_dataset(
    x,
    *,
    bpe_dir=None,
    pay_by_size_post_hoc: bool = False,
    headcount_250_plus: bool = False,
):
    """Build.

    More.

    ``headcount_250_plus`` applies T6.
    """
    if headcount_250_plus and bpe_dir is None:
        raise ValueError("needs bpe_dir")
    firms = x
    if headcount_250_plus:
        firms, record = apply_uk_firm_headcount_250_plus(firms, None, seed=1)
    y = np.asarray(firms) + 1
    table = y
    return table


def helper(a):
    return a
'''

GOOD_MODULE = """from __future__ import annotations

from microcosm.build.uk_runtime.firm_headcount import remap_uk_firm_large_headcount


def _in_frame(x):
    return x.__class__
"""


def _udiff(a: str, b: str) -> str:
    return "\n".join(
        difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
    )


class _FakeGit:
    """``git`` and the working-tree reader over in-memory files."""

    def __init__(self, changed, untracked=(), base=None, work=None):
        tool = _tool()
        self.changed, self.untracked = list(changed), list(untracked)
        self.base = {tool.FIRM_BUILD: BASE_BUILD, tool.BUILD_CLI: "a\nb\n"}
        self.work = {
            tool.FIRM_BUILD: GOOD_BUILD,
            tool.BUILD_CLI: "a\nb\nc\n",
            tool.NEW_MODULE: GOOD_MODULE,
        }
        self.base.update(base or {})
        self.work.update(work or {})

    def __call__(self, *args):
        if args[:2] == ("diff", "--name-only"):
            return "" if "--cached" in args else "\n".join(self.changed)
        if args[0] == "ls-files":
            return "\n".join(self.untracked)
        if args[0] == "show":
            path = args[1].split(":", 1)[1]
            return self.base.get(path, f"same {path}")
        if args[:2] == ("diff", "-U0"):
            path = args[-1]
            return _udiff(self.base.get(path, ""), self.work.get(path, ""))
        raise AssertionError(args)

    def read(self, path: str) -> str:
        return self.work.get(path, f"same {path}")


def _changed():
    tool = _tool()
    return [tool.FIRM_BUILD, tool.BUILD_CLI, tool.TOOL]


def test_r7_passes_on_guarded_insertions_only() -> None:
    tool = _tool()
    fake = _FakeGit(_changed(), untracked=[tool.NEW_MODULE, tool.NEW_TEST])
    got = tool.r7(fake, fake.read)
    assert got["holds"], got
    assert got["firm_build.py AST"]["guarded statements removed per function"] == {
        "build_uk_firm_dataset": 2
    }


def test_r7_fails_on_a_path_outside_the_allowed_list() -> None:
    tool = _tool()
    fake = _FakeGit([*_changed(), "packages/microcosm-build/src/x.py"])
    got = tool.r7(fake, fake.read)
    assert not got["holds"]
    assert got["outside_allowed"] == ["packages/microcosm-build/src/x.py"]


def test_r7_fails_when_a_protected_file_differs() -> None:
    tool = _tool()
    path = tool.PROTECTED[0]
    fake = _FakeGit(_changed(), work={path: "edited"})
    got = tool.r7(fake, fake.read)
    assert not got["holds"]
    assert got["protected byte-identical"] == [path]


def test_r7_fails_on_a_removed_line() -> None:
    tool = _tool()
    fake = _FakeGit(_changed(), work={tool.BUILD_CLI: "a\nc\n"})
    got = tool.r7(fake, fake.read)
    assert not got["holds"]
    assert got["insert-only files remove no line"] == {tool.BUILD_CLI: ["b"]}


def test_removed_lines_reads_only_minus_lines() -> None:
    tool = _tool()
    diff = _udiff("a\nb\nc\n", "a\nB\nc\nd\n")
    assert tool.removed_lines(diff) == ["b"]
    hunks = tool.parse_hunks(diff)
    assert sum(len(h["added"]) for h in hunks) == 2


UNGUARDED = GOOD_BUILD.replace(
    "    y = np.asarray(firms) + 1\n",
    "    firms = firms\n    y = np.asarray(firms) + 1\n",
)
OR_GUARD = GOOD_BUILD.replace(
    "if headcount_250_plus:\n", "if headcount_250_plus or bpe_dir:\n"
)
NOT_GUARD = GOOD_BUILD.replace(
    "if headcount_250_plus:\n", "if not headcount_250_plus:\n"
)
SECOND_GUARD = GOOD_BUILD.replace(
    "if headcount_250_plus:\n", "if bpe_dir and headcount_250_plus:\n"
)
ELSE_GUARD = GOOD_BUILD.replace(
    "        firms, record = apply_uk_firm_headcount_250_plus(firms, None, seed=1)\n",
    "        firms, record = apply_uk_firm_headcount_250_plus(firms, None, seed=1)\n"
    "    else:\n        record = None\n",
)
CHANGED_HELPER = GOOD_BUILD.replace("    return a\n", "    return a + 0\n")
NESTED_GUARD = GOOD_BUILD.replace(
    "    return a\n", "    if headcount_250_plus:\n        a = 1\n    return a\n"
)
TWO_IMPORTS = GOOD_BUILD.replace(
    "import numpy as np\n",
    "import numpy as np\nimport json\n",
)


@pytest.mark.parametrize(
    "work",
    [
        UNGUARDED,
        OR_GUARD,
        NOT_GUARD,
        SECOND_GUARD,
        ELSE_GUARD,
        CHANGED_HELPER,
        TWO_IMPORTS,
    ],
    ids=["unguarded", "or", "not", "flag-second", "else", "helper", "other-import"],
)
def test_r7_ast_fails_on_anything_but_a_guarded_insertion(work) -> None:
    tool = _tool()
    got = tool.firm_build_ast(BASE_BUILD, work)
    assert not got["holds"], got


def test_r7_ast_fails_on_a_guard_in_a_function_without_the_flag() -> None:
    tool = _tool()
    got = tool.firm_build_ast(BASE_BUILD, NESTED_GUARD)
    assert not got["holds"]
    assert got["guarded statements removed per function"].get("helper") == 1


def test_r7_ast_fails_without_the_new_import() -> None:
    tool = _tool()
    work = GOOD_BUILD.replace(
        "from microcosm.build.uk_runtime.firm_headcount_250_plus import (\n"
        "    apply_uk_firm_headcount_250_plus,\n)\n",
        "",
    )
    got = tool.firm_build_ast(BASE_BUILD, work)
    assert not got["holds"]
    assert any("imports of the new module" in d for d in got["detail"])


def test_r7_wired_through_fails_on_an_unguarded_statement() -> None:
    tool = _tool()
    fake = _FakeGit(_changed(), work={tool.FIRM_BUILD: UNGUARDED})
    got = tool.r7(fake, fake.read)
    assert not got["holds"]
    assert not got["firm_build.py AST"]["holds"]


@pytest.mark.parametrize(
    "source",
    [
        "from microcosm.build.uk_runtime.firm_headcount import _in_frame\n",
        "from microcosm.build.uk_runtime._private import thing\n",
        "import microcosm.build.uk_runtime.firm_headcount as h\nh._x(1)\n",
        "from microcosm.build.uk_runtime import firm_headcount\n"
        "firm_headcount._proprietors\n",
    ],
    ids=["name", "module", "alias-attribute", "module-attribute"],
)
def test_private_imports_are_caught(source) -> None:
    tool = _tool()
    assert tool.private_imports(source)


def test_private_imports_pass_dunders_and_local_private_names() -> None:
    tool = _tool()
    assert tool.private_imports(GOOD_MODULE) == []


def test_r7_fails_on_a_private_import_in_the_new_module() -> None:
    tool = _tool()
    bad = GOOD_MODULE + "from microcosm.build.uk_runtime.firm_headcount import _x\n"
    fake = _FakeGit(_changed(), work={tool.NEW_MODULE: bad})
    got = tool.r7(fake, fake.read)
    assert not got["holds"]
    assert got["new module imports no private name"] == [
        "microcosm.build.uk_runtime.firm_headcount._x"
    ]


def test_strip_function_drops_the_parameter_and_its_default() -> None:
    tool = _tool()
    fn = tool._find_function(ast.parse(GOOD_BUILD), "build_uk_firm_dataset")
    stripped, removed = tool.strip_function(fn)
    assert removed == 2
    names = [a.arg for a in stripped.args.kwonlyargs]
    assert "headcount_250_plus" not in names
    assert len(stripped.args.kw_defaults) == len(names)


# --- S8: the downstream readers ----------------------------------------------------------

S8_SOURCE = """
def build_uk_firm_dataset(headcount_250_plus=False):
    firms = 1
    if headcount_250_plus:
        firms, record = apply(firms)
    {calls}
    table = to_policyengine_uk_firm_table(firms)
    return table
"""


def test_s8_holds_on_exactly_the_pinned_calls() -> None:
    tool = _tool()
    calls = "\n    ".join(f"{name}(firms)" for name in sorted(tool.S8_CALLS))
    assert tool.s8_readers(S8_SOURCE.format(calls=calls))["holds"]


def test_s8_stops_on_a_new_reader() -> None:
    tool = _tool()
    calls = "\n    ".join(f"{name}(firms)" for name in sorted(tool.S8_CALLS))
    got = tool.s8_readers(S8_SOURCE.format(calls=calls + "\n    new_reader(firms)"))
    assert not got["holds"]
    assert got["new readers"] == ["new_reader"]


def test_s8_holds_on_the_working_firm_build() -> None:
    # Reads source text only (no build, no data).
    tool = _tool()
    source = (REPOSITORY / tool.FIRM_BUILD).read_text()
    assert tool.s8_readers(source)["holds"]


# --- section 12: the outcome ------------------------------------------------------------


def _line(passes: bool) -> dict:
    return {"rule": "r", "ref": 1.0, "step": 1.0, "margin": 0.1, "passes": passes}


def _lines(**fails) -> dict:
    tool = _tool()
    names = [f"T1 {b}" for b in tool.UK_FIRM_HEADCOUNT_COVERAGE_BANDS]
    names += ["T2", "T3 (G-ASHE)", "W6a", "W6b", "W6c"]
    return {n: _line(n not in fails.get("names", ())) for n in names}


def test_outcome_passes_when_every_line_passes() -> None:
    tool = _tool()
    result, failed = tool.outcome({42: _lines(), 43: _lines(), 44: _lines()})
    assert (result, failed) == ("passes", [])
    status = tool.status_text(result, failed)
    assert status.startswith("T6 passes (post hoc labelled step; base includes T5-ph)")
    assert tool.BASE_LABEL in status


def test_outcome_t3_dominates_other_failures() -> None:
    tool = _tool()
    result, failed = tool.outcome(
        {42: _lines(names=("T2",)), 43: _lines(names=("T3 (G-ASHE)",)), 44: _lines()}
    )
    assert result == "fails (T3)"
    assert failed == ["T2", "T3"]
    assert tool.status_text(result, failed).startswith("T6 fails (T3")


def test_outcome_another_line_fails() -> None:
    tool = _tool()
    result, failed = tool.outcome({42: _lines(names=("W6b",)), 43: _lines()})
    assert (result, failed) == ("fails", ["W6b"])
    assert tool.status_text(result, failed).startswith("T6 fails (W6b)")


def test_t1_bands_group_together() -> None:
    tool = _tool()
    result, failed = tool.outcome({42: _lines(names=("T1 250-499", "T1 1000+"))})
    assert (result, failed) == ("fails", ["T1"])


def test_not_run_and_not_judged_texts() -> None:
    tool = _tool()
    assert tool.not_run_text("S5").startswith("T6 not run (S5)")
    assert tool.not_judged_text(["P4"]).startswith("T6 not judged (P4)")
    assert tool.BASE_LABEL in tool.not_run_text("S1")


def test_seeds_disagree_is_reported() -> None:
    tool = _tool()
    got = tool.seeds_disagree({42: _lines(names=("W6a",)), 43: _lines()})
    assert got == ["seeds disagree on W6a: {42: False, 43: True}"]


# --- section 11 ranges and section 15 unexpected ----------------------------------------


def _figures(**override) -> dict:
    tool = _tool()
    f = {name: (lo + hi) / 2 for name, (lo, hi) in tool.FIGURE_RANGES.items()}
    f.update({k: v for k, v in override.items() if k in tool.FIGURE_RANGES})
    f["_stated"] = {
        "EA cost (ref, step, step - ref)": [5.8e9, 5.7e9, override.get("ea", -1e8)],
        "EA claimants step / ref - 1": override.get("claimants", -0.001),
        "CT (ref, step, step - ref)": [88e9, 88e9, override.get("ct", 1e8)],
        "VAT (ref, step, step - ref)": [1.0, 1.0, override.get("vat", 0.0)],
    }
    return f


def test_every_range_is_daggered() -> None:
    tool = _tool()
    assert all(name.endswith("†") for name in tool.FIGURE_RANGES)


def test_ranges_and_no_unexpected_inside() -> None:
    tool = _tool()
    f = _figures()
    rows = tool.range_rows(42, f)
    assert all(r["in_range"] for r in rows)
    assert tool.unexpected_items(42, f, rows) == []


def test_range_edges_are_inclusive() -> None:
    tool = _tool()
    f = _figures(**{"EA cost (£) †": 5.55e9, "levy (£) †": 4.1e9})
    assert all(r["in_range"] for r in tool.range_rows(42, f))


def test_any_figure_outside_its_range_is_unexpected() -> None:
    tool = _tool()
    f = _figures(**{"1-9 full-cap share †": 0.80})
    rows = tool.range_rows(42, f)
    items = tool.unexpected_items(42, f, rows)
    assert items == ["seed 42: 1-9 full-cap share † = 0.8 outside [0.7, 0.79]"] or (
        len(items) == 1 and "1-9 full-cap share" in items[0]
    )


def test_a_missing_or_nan_figure_is_out_of_range() -> None:
    tool = _tool()
    f = _figures(**{"EA cost (£) †": float("nan")})
    f["levy (£) †"] = None
    rows = {r["figure"]: r["in_range"] for r in tool.range_rows(42, f)}
    assert not rows["EA cost (£) †"] and not rows["levy (£) †"]


@pytest.mark.parametrize(
    "override, text",
    [
        ({"ea": 1.0}, "EA cost up"),
        ({"claimants": 0.011}, "EA claimants moved"),
        ({"claimants": -0.011}, "EA claimants moved"),
        ({"ct": -0.6e9}, "CT moved more than £0.5bn"),
        ({"vat": 1e-6}, "VAT moved"),
    ],
)
def test_section_15_items(override, text) -> None:
    tool = _tool()
    f = _figures(**override)
    items = tool.unexpected_items(42, f, tool.range_rows(42, f))
    assert any(text in i for i in items), items


def test_claimants_at_exactly_one_percent_are_expected() -> None:
    tool = _tool()
    f = _figures(claimants=0.01)
    assert tool.unexpected_items(42, f, tool.range_rows(42, f)) == []


# --- section 9's loci on a synthetic frame ----------------------------------------------


def _frame() -> pd.DataFrame:
    status = np.array([1, 1, 2, 1, 5, 7, 3, 1])
    employment = np.array([300, 40, 260, 5, 900, 20, 249, 1200])
    employees = np.asarray(uk_firm_employees(status, employment)).astype(np.int64)
    pay = employees * 30_000.0
    return pd.DataFrame(
        {
            "firm_id": np.arange(1, 9, dtype=np.int64),
            "firm_weight": np.full(8, 2.0),
            "in_frame": np.ones(8, dtype=bool),
            "ons_legal_status": status,
            "ons_employment": employment.astype(np.int64),
            "firm_employees": employees,
            "firm_employee_size_band": np.asarray(
                uk_firm_employee_size_bands(employees)
            ).astype(str),
            "firm_paybill": pay,
            "firm_mean_pay": np.where(employees > 0, 30_000.0, 0.0),
            "firm_employees_below_secondary_threshold": employees // 10,
            "firm_paybill_below_secondary_threshold": pay / 20,
            "firm_is_sme": employees < 250,
            "firm_rateable_value": np.arange(8, dtype=float) * 1_000.0,
            "firm_qualifying_rd_expenditure": np.zeros(8),
            "firm_claims_employment_allowance": employees < 250,
            "firm_sic_section": np.array(["C", "C", "G", "G", "O", "C", "C", "G"]),
            "firm_turnover": np.full(8, 1e6),
            "firm_in_england": np.array([1, 1, 1, 0, 1, 1, 1, 1], dtype=bool),
            "firm_vat": np.full(8, 10.0),
        }
    )


@pytest.fixture
def groups(monkeypatch):
    tool = _tool()
    monkeypatch.setattr(
        tool,
        "uk_firm_pay_by_size_groups",
        lambda table, source: table["firm_sic_section"].astype(str).to_numpy(),
    )
    return tool


def _move(ref: pd.DataFrame, row: int, employment: int) -> pd.DataFrame:
    step = ref.copy()
    step.loc[row, "ons_employment"] = employment
    e = np.asarray(
        uk_firm_employees(
            step["ons_legal_status"].to_numpy(), step["ons_employment"].to_numpy()
        )
    ).astype(np.int64)
    step["firm_employees"] = e
    step["firm_employee_size_band"] = np.asarray(uk_firm_employee_size_bands(e)).astype(
        str
    )
    step.loc[row, "firm_paybill"] = e[row] * 30_000.0
    return step


def _loci(tool, ref, step):
    none = np.zeros(len(ref), dtype=bool)
    return tool.locus_violations(ref, step, {"paybill": None}, none, none)


def test_s_is_in_frame_statuses_1_to_4_at_250_plus(groups) -> None:
    tool = groups
    assert tool.s_mask(_frame()).tolist() == [
        True,
        False,
        True,
        False,
        False,
        False,
        False,
        True,
    ]


def test_loci_hold_on_a_move_inside_s(groups) -> None:
    tool = groups
    ref = _frame()
    step = _move(ref, 0, 420)
    # K rows in the same pay group (C) may move paybill.
    step.loc[1, "firm_paybill"] *= 1.01
    step["firm_mean_pay"] = tool.t5._mean_pay(
        step["firm_paybill"].to_numpy(), step["firm_employees"].to_numpy()
    )
    got = _loci(tool, ref, step)
    assert got["holds"], got


def test_loci_catch_paybill_in_a_group_without_a_changed_s_row(groups) -> None:
    tool = groups
    ref = _frame()
    step = _move(ref, 0, 420)
    step.loc[3, "firm_paybill"] *= 1.01  # group G, no changed S row
    step["firm_mean_pay"] = tool.t5._mean_pay(
        step["firm_paybill"].to_numpy(), step["firm_employees"].to_numpy()
    )
    got = _loci(tool, ref, step)
    assert not got["holds"]
    assert got["outside"]["firm_paybill"] == 1


def test_loci_catch_a_u_row(groups) -> None:
    tool = groups
    ref = _frame()
    step = _move(ref, 0, 420)
    step.loc[4, "firm_claims_employment_allowance"] = True
    got = _loci(tool, ref, step)
    assert not got["holds"]
    assert not got["exact"][
        "no U row differs in any column but firm_rateable_value (S10)"
    ]


def test_loci_catch_an_unlisted_column(groups) -> None:
    tool = groups
    ref = _frame()
    step = _move(ref, 0, 420)
    step.loc[0, "firm_vat"] = 11.0
    got = _loci(tool, ref, step)
    assert not got["holds"]
    assert got["unlisted columns differing"] == {"firm_vat": 1}


def test_loci_catch_employment_outside_s(groups) -> None:
    tool = groups
    ref = _frame()
    step = _move(ref, 6, 251)  # 249, status 3: not in S
    got = _loci(tool, ref, step)
    assert not got["holds"]
    assert got["outside"]["ons_employment"] == 1


def test_loci_catch_rv_below_the_lowest_s_employment(groups) -> None:
    tool = groups
    ref = _frame()
    step = _move(ref, 0, 420)
    step.loc[1, "firm_rateable_value"], step.loc[2, "firm_rateable_value"] = (
        ref.loc[2, "firm_rateable_value"],
        ref.loc[1, "firm_rateable_value"],
    )
    got = _loci(tool, ref, step)
    assert not got["holds"]
    assert got["outside"]["firm_rateable_value"] == 1


def test_loci_catch_a_stale_size_band(groups) -> None:
    tool = groups
    ref = _frame()
    step = _move(ref, 0, 600)
    step.loc[0, "firm_employee_size_band"] = ref.loc[0, "firm_employee_size_band"]
    got = _loci(tool, ref, step)
    assert not got["exact"]["firm_employee_size_band follows firm_employees (step)"]


# --- the reproduction's column comparison -----------------------------------------------


def test_compare_columns_exact_and_relative() -> None:
    tool = _tool()
    theirs = pd.DataFrame(
        {
            "firm_id": [1, 2, 3],
            "f": [1.0, 0.0, 2.0],
            "i": np.array([1, 2, 3], dtype=np.int64),
            "b": [True, False, True],
            "s": ["a", "b", "c"],
        }
    )
    mine = theirs.copy()
    mine.loc[0, "f"] = 1.0 + 5e-10
    got = tool.compare_columns(mine, theirs, ("f", "i", "b", "s"))
    assert all(v["holds"] for v in got.values()), got
    assert got["f"]["rows differing"] == 1
    mine.loc[1, "f"] = 1e-300  # a zero must equal a zero
    mine.loc[2, "i"] = 4
    mine.loc[0, "b"] = False
    mine.loc[2, "s"] = "d"
    got = tool.compare_columns(mine, theirs, ("f", "i", "b", "s"))
    assert not any(v["holds"] for v in got.values()), got
    assert got["i"]["first differing firm_id"] == [3]


def test_compare_columns_reports_a_missing_column() -> None:
    tool = _tool()
    frame = pd.DataFrame({"firm_id": [1], "x": [1.0]})
    assert not tool.compare_columns(frame, frame, ("y",))["y"]["holds"]


# --- G-ASHE and G-BPE naming, labels, constants -----------------------------------------


def test_guard_names_and_labels() -> None:
    tool = _tool()
    assert "G-ASHE" in tool.GUARD_NAMES and "G-BPE" in tool.GUARD_NAMES
    assert tool.GBPE_FIELD in tool.GUARD_NAMES
    assert tool.BASE_LABEL == "base includes a post hoc step (T5-ph, after T5's S3)"
    assert tool.IN_SAMPLE_LABEL.endswith("EA cost is a check, not in-sample.")
    assert tool.ASHE_DENOMINATOR == 1_006_633_116_100.0


def test_t3_is_read_on_g_ashe_and_no_line_is_a_bare_guard() -> None:
    tool = _tool()
    band = {"employees_ratio": 1.0, "model_employees": 1.0, "model_businesses": 1.0}
    cov = {
        "by_band": {b: band for b in tool.UK_FIRM_HEADCOUNT_COVERAGE_BANDS},
        "totals": {"employees_ratio": 1.0},
    }
    tax = {
        "totals": {"corporation_tax": {"value": 87.945e9}},
        "components": {"rates": {"gross": 35.44e9}, "ea": {"claimants": 1_223_000.0}},
    }
    off = {
        "corporation_tax": 87.945e9,
        "nndr3_gross": 35.44e9,
        "claimants": 1_223_000.0,
    }
    lines = tool.t_lines(cov, cov, tax, tax, 0.98, 1.26, off)
    assert "T3 (G-ASHE)" in lines
    assert not lines["T3 (G-ASHE)"]["passes"]
    assert not any(n.lower() == "guard" for n in lines)
    assert lines["W6a"]["passes"] and lines["W6b"]["passes"] and lines["W6c"]["passes"]
    assert tool.outcome({42: lines})[0] == "fails (T3)"


def test_g_ashe_is_whole_frame_weighted_paybill_over_the_exact_denominator() -> None:
    tool = _tool()
    frame = _frame()
    want = (frame["firm_weight"] * frame["firm_paybill"]).sum() / 1_006_633_116_100.0
    assert tool.g_ashe(frame) == pytest.approx(want, rel=1e-15)


# --- stops and exit codes ---------------------------------------------------------------


@pytest.fixture
def stage0(monkeypatch):
    tool = _tool()
    monkeypatch.setattr(tool, "clean_tree", lambda: (True, "", "c0ffee"))
    monkeypatch.setattr(tool, "r7", lambda *a, **k: {"holds": True})
    monkeypatch.setattr(tool, "s8_readers", lambda source: {"holds": True})
    monkeypatch.setattr(tool, "read_sources", lambda: {"sha256": {}, "constants": {}})
    monkeypatch.setattr(
        tool, "load_results", lambda path: {"taxes": {"42": {"step": {}}}}
    )
    monkeypatch.setattr(
        tool, "load_pinned", lambda seed, builds: (pd.DataFrame(), {"inputs": {}}, {})
    )
    monkeypatch.setattr(tool, "bpe_pins", lambda receipts=None: {"holds": True})
    monkeypatch.setattr(
        tool, "reproduce", lambda *a: ({"holds": True, "failing": []}, None, {})
    )
    return tool


@pytest.mark.parametrize("code", ["S2", "S3", "S4", "S7", "P6"])
def test_stage0_stops_exit_2_not_run(
    stage0, monkeypatch, tmp_path, capsys, code
) -> None:
    tool = stage0

    def stop(*a, **k):
        raise tool.StopError(code, "synthetic")

    monkeypatch.setattr(tool, "stage0_seed", stop)
    assert tool.main(_safe_argv(tmp_path, "--stage0", "--seeds", "42")) == 2
    assert f"T6 not run ({code})" in capsys.readouterr().out
    assert not any((tmp_path / "out").iterdir())
    assert not any((tmp_path / "notes").iterdir())


def test_stage0_s5_on_a_failed_reproduction(
    stage0, monkeypatch, tmp_path, capsys
) -> None:
    tool = stage0
    monkeypatch.setattr(
        tool,
        "reproduce",
        lambda *a: ({"holds": False, "failing": ["firm_rv"]}, None, {}),
    )
    assert tool.main(_safe_argv(tmp_path, "--stage0", "--seeds", "42")) == 2
    assert "T6 not run (S5)" in capsys.readouterr().out


def test_stage0_s8(stage0, monkeypatch, tmp_path, capsys) -> None:
    tool = stage0
    monkeypatch.setattr(tool, "s8_readers", lambda source: {"holds": False})
    assert tool.main(_safe_argv(tmp_path, "--stage0")) == 2
    assert "T6 not run (S8)" in capsys.readouterr().out


@pytest.mark.parametrize("code", ["S1", "S6"])
def test_stage0_s1_s6(stage0, monkeypatch, tmp_path, capsys, code) -> None:
    tool = stage0

    def stop(*a, **k):
        raise tool.StopError(code, "synthetic")

    monkeypatch.setattr(tool, "read_sources" if code == "S6" else "load_results", stop)
    assert tool.main(_safe_argv(tmp_path, "--stage0")) == 2
    assert f"T6 not run ({code})" in capsys.readouterr().out


def test_stage0_refuses_a_dirty_tree(stage0, monkeypatch, tmp_path) -> None:
    tool = stage0
    monkeypatch.setattr(tool, "clean_tree", lambda: (False, " M x", "c0ffee"))
    assert tool.main(_safe_argv(tmp_path, "--stage0")) == 2


def test_an_unexpected_error_exits_1(stage0, monkeypatch, tmp_path, capsys) -> None:
    tool = stage0

    def boom():
        raise RuntimeError("synthetic")

    monkeypatch.setattr(tool, "read_sources", boom)
    assert tool.main(_safe_argv(tmp_path, "--stage0")) == 1
    assert "stop (error)" in capsys.readouterr().err


def test_bad_mode_choices_exit_2(tmp_path) -> None:
    tool = _tool()
    assert tool.main(_safe_argv(tmp_path)) == 2
    assert tool.main(_safe_argv(tmp_path, "--stage0", "--report-only")) == 2


def test_reproduce_only_never_reaches_t6_and_runs_on_a_dirty_tree(
    stage0, monkeypatch, tmp_path
) -> None:
    tool = stage0
    import microcosm.build.uk_runtime.firm_headcount_250_plus as module

    def forbidden(*a, **k):
        raise AssertionError("T6 called in --reproduce-only")

    monkeypatch.setattr(tool, "apply_t6", forbidden)
    monkeypatch.setattr(module, "uk_firm_headcount_250_plus_assignment", forbidden)
    monkeypatch.setattr(module, "apply_uk_firm_headcount_250_plus", forbidden)
    monkeypatch.setattr(tool, "stage0_seed", forbidden)
    monkeypatch.setattr(tool, "clean_tree", lambda: (False, " M x", "c0ffee"))
    monkeypatch.setattr(tool, "render_reproduce", lambda out: "ok\n")
    argv = _safe_argv(tmp_path, "--reproduce-only", "--seeds", "42")
    assert tool.main(argv) == 0
    assert (tmp_path / "out" / "reproduce.json").is_file()
    assert not any((tmp_path / "notes").iterdir())


def test_reproduce_only_exits_2_on_a_failed_column(
    stage0, monkeypatch, tmp_path
) -> None:
    tool = stage0
    monkeypatch.setattr(
        tool, "reproduce", lambda *a: ({"holds": False, "failing": ["x"]}, None, {})
    )
    monkeypatch.setattr(tool, "render_reproduce", lambda out: "ok\n")
    argv = _safe_argv(tmp_path, "--reproduce-only", "--seeds", "42")
    assert tool.main(argv) == 2


def test_report_r7_failure_is_not_run(monkeypatch, tmp_path, capsys) -> None:
    tool = _tool()
    monkeypatch.setattr(tool, "clean_tree", lambda: (True, "", "c0ffee"))
    monkeypatch.setattr(tool, "r7", lambda *a, **k: {"holds": False, "x": 1})
    assert tool.main(_safe_argv(tmp_path, "--report-only")) == 2
    out = capsys.readouterr().out
    assert "T6 not run (R7)" in out
    assert tool.IN_SAMPLE_LABEL in out and tool.BASE_LABEL in out


def test_p11_reads_the_summary_verdict(tmp_path) -> None:
    tool = _tool()
    (tmp_path / "t6-check").mkdir()
    summary = tmp_path / "t6-check" / "SUMMARY.md"
    summary.write_text("# x\n\n**Verdict: P11 holds on every seed (42, 43, 44).**\n")
    assert tool.read_summary(tmp_path)["holds"]
    summary.write_text("**Verdict: P11 fails on seed 43.**\n")
    assert not tool.read_summary(tmp_path)["holds"]
    assert not tool.read_summary(tmp_path / "missing")["present"]


# --- the T6 module is reached only through apply_t6 ------------------------------------


def test_the_t6_module_is_referenced_only_inside_apply_t6() -> None:
    tool = _tool()
    tree = ast.parse(Path(tool.__file__).read_text())
    holders = []
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if isinstance(node, ast.ImportFrom) and any(
                    "firm_headcount_250_plus" in (a.name or "") for a in node.names
                ):
                    holders.append(fn.name)
    top = [
        n
        for n in tree.body
        if isinstance(n, ast.ImportFrom)
        and "firm_headcount_250_plus" in (n.module or "")
    ]
    assert holders == ["apply_t6"] and not top


# --- a sealed stage 0 exits 0 even with the expected G-ASHE above 1.25 ------------------


def test_a_sealed_stage0_exits_0_with_g_ashe_above_the_line(
    stage0, monkeypatch, tmp_path, capsys
) -> None:
    tool = stage0
    frame = _frame()
    lines = _lines(names=("T3 (G-ASHE)",))
    lines["T3 (G-ASHE)"]["step"] = 1.30
    monkeypatch.setattr(
        tool,
        "stage0_seed",
        lambda *a: {
            "_expected": frame,
            "unexpected (sealed)": [],
            "expected lines (not a verdict)": lines,
        },
    )
    monkeypatch.setattr(tool, "render_stage0", lambda out: "sealed\n")
    assert tool.main(_safe_argv(tmp_path, "--stage0", "--seeds", "42")) == 0
    assert (tmp_path / "out" / "expected.json").is_file()
    notes = sorted(p.name for p in (tmp_path / "notes").iterdir())
    assert notes == [
        "tier2-T6-expected.json",
        "tier2-T6-expected_rows_seed42.parquet",
        "tier2-T6-stage0.md",
    ]
    assert (
        "expected.json sha256"
        in (tmp_path / "notes" / "tier2-T6-stage0.md").read_text()
    )
    rows = pd.read_parquet(tmp_path / "out" / "expected_rows_seed42.parquet")
    assert list(rows.columns) == ["firm_id", *tool.LISTED_COLUMNS]


# --- the record comparison ---------------------------------------------------------------


def test_record_mismatch_allows_only_rd_status_and_method_extra() -> None:
    tool = _tool()
    mine = {"a": 1.0, "n": 3}
    assert tool.record_mismatch(
        tool.RD_KEY, mine, {**mine, "status": "s", "method": "m"}
    )
    assert tool.record_mismatch(tool.RD_KEY, mine, {**mine, "x": 1}) is not True
    assert tool.record_mismatch(tool.T5_KEY, mine, {**mine, "status": "s"}) is not True
    assert tool.record_mismatch(tool.T5_KEY, mine, {"a": 1.0 + 1e-12, "n": 3}) is True
    assert tool.record_mismatch(tool.T5_KEY, mine, {"a": 1.0, "n": 4}) is not True


def test_help_exits_0(capsys) -> None:
    assert _tool().main(["--help"]) == 0
