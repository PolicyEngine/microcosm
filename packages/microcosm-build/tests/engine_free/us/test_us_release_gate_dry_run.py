"""The US release dry run (``--dry-run-gates-report``).

Invariants pinned here, each for every input the strategies reach:

1. **Reflexivity.** A column's base-weight class is always one of the classes
   the certainty model allows. So a failure the release would record at base
   weights is never reported PASS.
2. **Exactness (differential).** With zero margins, every column allows
   exactly its base class. The dry run's register verdicts then equal the
   release tool's own tail gate and register mismatch at the same weights:
   same refused columns, same classes.
3. **Envelope soundness.** Any calibrated share inside
   ``[share - fall, share + rise]`` lands in a class the model allows.
4. **Margin monotonicity.** Widening any margin only adds classes. A certain
   verdict under wider margins is the same verdict under narrower ones.
5. **Register diff.** A register equal to the over-threshold set passes. Any
   added column fails with the release's class for it: ``stale`` if checked
   and at or under the threshold, ``unused`` if dense, thin, absent,
   non-numeric or not a QRF output. Any removed concentrated column fails as
   ``unwaived``.
6. **Exit lattice.** 1 iff some check FAILs, else 2 iff some check is
   AT-RISK, else 0.

The route A run 310842b986d7 numbers below are measured, not invented. See
``experiments/us-release-dry-run-margin-evidence.md``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

from microcosm.build.gates import (
    GateResult,
    default_valued_columns_gate,
    input_column_coverage_gate,
    input_mass_parity_gate,
    parity_gate,
)
from microcosm.build.us_runtime import release_gate_dry_run as dry
from microcosm.build.us_runtime.input_mass import UsLine32Carriers
from microcosm.build.us_runtime.release_gate_preflight import PreflightReport
from microcosm.build.us_runtime.spm_composition import CheckResult
from microcosm.calibrate.registry import TargetSpec
from microcosm.frame import Frame, WeightKind, Weights
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
_MAX_TOP_SHARE = 0.75
_SPARSE_MAX = 0.05
_MIN_CARRIERS = 500
_TOP_K = 100


def _load_tool(name: str):
    path = _TEST_PATHS.repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load_tool("build_us_fiscal_refresh_release")


# ---------------------------------------------------------------------------
# The release's verdict on one column
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tail_class", "in_register", "allow", "verdict"),
    [
        ("over", True, False, "used"),
        ("at_or_under", True, False, "stale"),
        ("thin", True, False, "unused"),
        ("dense", True, False, "unused"),
        ("absent", True, False, "unused"),
        ("non_numeric", True, False, "unused"),
        ("not_qrf_output", True, False, "unused"),
        ("over", False, False, "unwaived"),
        ("over", False, True, "waived"),
        ("at_or_under", True, True, "stale"),
        ("thin", True, True, "unused"),
        ("at_or_under", False, False, "ok"),
        ("dense", False, False, "ok"),
        ("thin", False, False, "ok"),
    ],
)
def test_tail_register_verdict_is_the_release_classification(
    tail_class, in_register, allow, verdict
) -> None:
    assert (
        dry.tail_register_verdict(
            tail_class, in_register=in_register, allow_concentration=allow
        )
        == verdict
    )
    # Under --evidence-release an owner converts only the gate's own line: a
    # concentrated column without an entry. The register mismatch (stale,
    # unused) is refused whatever the owners say, and the allow flag wins.
    owned = dry.tail_register_verdict(
        tail_class,
        in_register=in_register,
        allow_concentration=allow,
        evidence_owned=True,
    )
    assert owned == ("owned" if verdict == "unwaived" else verdict)


def test_tail_register_verdict_refuses_an_unknown_class() -> None:
    with pytest.raises(ValueError, match="Unknown QRF tail class"):
        dry.tail_register_verdict("sparse", in_register=True)


def test_dry_run_margins_validate() -> None:
    assert dry.DryRunMargins().to_dict()["evidence"] == dry.MARGIN_EVIDENCE
    for bad in (
        {"tail_share_rise": -0.1},
        {"mass_drift": float("nan")},
        {"support_nonzero_share": True},
        {"support_carrier_retention": 0.0},
        {"support_carrier_retention": 1.5},
    ):
        with pytest.raises(ValueError, match="dry-run margin"):
            dry.DryRunMargins(**bad)
    exact = dry.DryRunMargins.exact()
    assert exact.tail_share_rise == exact.tail_share_fall == 0.0
    assert exact.l0_tail_share_rise == exact.l0_tail_share_fall == 0.0
    assert exact.support_carrier_retention == 1.0
    with pytest.raises(ValueError, match="l0_tail_share_rise"):
        dry.DryRunMargins(l0_tail_share_rise=-1.0)
    margins = dry.DryRunMargins(support_carrier_retention=0.25)
    assert margins.keeps_a_record(4) and not margins.keeps_a_record(3)


# ---------------------------------------------------------------------------
# Certainty model properties (Hypothesis)
# ---------------------------------------------------------------------------


def _release_class(
    *,
    nonzero_share: float,
    carriers: int,
    share: float,
) -> str:
    """The release's class for a numeric, present QRF output, from its numbers
    (``_qrf_tail_concentration_gate`` then ``tail_concentration_gate``)."""

    if nonzero_share > _SPARSE_MAX:
        return "dense"
    if carriers < _MIN_CARRIERS:
        return "thin"
    return "over" if share > _MAX_TOP_SHARE else "at_or_under"


def _hypothesis():
    hypothesis = pytest.importorskip("hypothesis")
    strategies = pytest.importorskip("hypothesis.strategies")
    return hypothesis, strategies


def _margins_strategy(st):
    unit = st.floats(min_value=0.0, max_value=0.6, allow_nan=False)
    return st.builds(
        dry.DryRunMargins,
        tail_share_rise=unit,
        tail_share_fall=unit,
        mass_drift=unit,
        support_nonzero_share=st.floats(min_value=0.0, max_value=0.1),
        support_carrier_retention=st.floats(min_value=0.01, max_value=1.0),
        l0_tail_share_rise=st.floats(min_value=0.0, max_value=1.0),
        l0_tail_share_fall=st.floats(min_value=0.0, max_value=1.0),
    )


def _measurements_strategy(st):
    return st.fixed_dictionaries(
        {
            "nonzero_share": st.floats(min_value=0.0, max_value=0.2),
            "carriers": st.integers(min_value=0, max_value=5_000),
            "share": st.floats(min_value=0.0, max_value=1.0),
            "support_fixed": st.booleans(),
        }
    )


def _possible(base_class, measured, margins):
    return dry.possible_tail_classes(
        base_class,
        top_share=measured["share"],
        nonzero_share=measured["nonzero_share"],
        carriers=measured["carriers"],
        support_fixed=measured["support_fixed"],
        margins=margins,
        max_top_share=_MAX_TOP_SHARE,
        sparse_nonzero_share_max=_SPARSE_MAX,
        min_nonzero_records=_MIN_CARRIERS,
    )


def test_base_class_is_always_possible_and_exact_margins_pin_it() -> None:
    """Invariants 1 and 2 on the pure model."""

    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=400, deadline=None)
    @hypothesis.given(
        measured=_measurements_strategy(st),
        margins=_margins_strategy(st),
        structural=st.sampled_from([None, "absent", "non_numeric", "not_qrf_output"]),
    )
    def check(measured, margins, structural):
        base = structural or _release_class(
            nonzero_share=measured["nonzero_share"],
            carriers=measured["carriers"],
            share=measured["share"],
        )
        assert base in _possible(base, measured, margins)
        assert _possible(base, measured, dry.DryRunMargins.exact()) == {base}

    check()


def test_share_envelope_is_sound() -> None:
    """Invariant 3: every calibrated share the margins admit is covered."""

    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=400, deadline=None)
    @hypothesis.given(
        share=st.floats(min_value=0.0, max_value=1.0),
        rise=st.floats(min_value=0.0, max_value=0.6),
        fall=st.floats(min_value=0.0, max_value=0.6),
        position=st.floats(min_value=0.0, max_value=1.0),
    )
    def check(share, rise, fall, position):
        calibrated = (share - fall) + position * (rise + fall)
        released = "over" if calibrated > _MAX_TOP_SHARE else "at_or_under"
        assert released in dry.tail_share_classes(
            share, max_top_share=_MAX_TOP_SHARE, rise_margin=rise, fall_margin=fall
        )

    check()


def test_widening_margins_only_adds_classes() -> None:
    """Invariant 4: possible classes are monotone in every margin."""

    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=400, deadline=None)
    @hypothesis.given(
        measured=_measurements_strategy(st),
        narrow=_margins_strategy(st),
        widen=st.tuples(
            st.floats(min_value=0.0, max_value=0.3),
            st.floats(min_value=0.0, max_value=0.3),
            st.floats(min_value=0.0, max_value=0.05),
            st.floats(min_value=0.0, max_value=1.0),
        ),
        in_register=st.booleans(),
    )
    def check(measured, narrow, widen, in_register):
        wide = dry.DryRunMargins(
            tail_share_rise=narrow.tail_share_rise + widen[0],
            tail_share_fall=narrow.tail_share_fall + widen[1],
            mass_drift=narrow.mass_drift,
            support_nonzero_share=narrow.support_nonzero_share + widen[2],
            support_carrier_retention=max(
                0.01, narrow.support_carrier_retention * widen[3]
            ),
            l0_tail_share_rise=narrow.l0_tail_share_rise + widen[0],
            l0_tail_share_fall=narrow.l0_tail_share_fall + widen[1],
        )
        base = _release_class(
            nonzero_share=measured["nonzero_share"],
            carriers=measured["carriers"],
            share=measured["share"],
        )
        assert _possible(base, measured, narrow) <= _possible(base, measured, wide)
        rows = [
            dry.classify_tail_column(
                "column",
                base_class=base,
                in_register=in_register,
                allow_concentration=False,
                top_share=measured["share"],
                nonzero_share=measured["nonzero_share"],
                carriers=measured["carriers"],
                support_fixed=measured["support_fixed"],
                margins=margins,
                max_top_share=_MAX_TOP_SHARE,
                sparse_nonzero_share_max=_SPARSE_MAX,
                min_nonzero_records=_MIN_CARRIERS,
            )
            for margins in (narrow, wide)
        ]
        if rows[1].certain:
            assert rows[0].certain
            assert rows[0].possible_verdicts == rows[1].possible_verdicts
        if rows[1].status == "FAIL":
            assert rows[0].status == "FAIL"
        if rows[1].status == "PASS":
            assert rows[0].status == "PASS"

    check()


def test_thin_structural_and_fixed_support_classes_never_widen() -> None:
    wide = dry.DryRunMargins(
        tail_share_rise=1.0,
        tail_share_fall=1.0,
        support_nonzero_share=1.0,
        support_carrier_retention=0.01,
    )
    for base in ("absent", "non_numeric", "not_qrf_output", "thin"):
        for support_fixed in (True, False):
            assert dry.possible_tail_classes(
                base,
                top_share=None,
                nonzero_share=0.01,
                carriers=10,
                support_fixed=support_fixed,
                margins=wide,
                max_top_share=_MAX_TOP_SHARE,
                sparse_nonzero_share_max=_SPARSE_MAX,
                min_nonzero_records=_MIN_CARRIERS,
            ) == {base}
    # Full-pool path: dense stays dense, whatever the margins.
    assert dry.possible_tail_classes(
        "dense",
        top_share=None,
        nonzero_share=0.051,
        carriers=10_000,
        support_fixed=True,
        margins=wide,
        max_top_share=_MAX_TOP_SHARE,
        sparse_nonzero_share_max=_SPARSE_MAX,
        min_nonzero_records=_MIN_CARRIERS,
    ) == {"dense"}


def test_l0_support_widens_near_the_cuts_only() -> None:
    margins = dry.DryRunMargins()
    common = dict(
        support_fixed=False,
        margins=margins,
        max_top_share=_MAX_TOP_SHARE,
        sparse_nonzero_share_max=_SPARSE_MAX,
        min_nonzero_records=_MIN_CARRIERS,
    )
    # Clearly dense: stays dense even on the L0 path.
    assert dry.possible_tail_classes(
        "dense", top_share=None, nonzero_share=0.30, carriers=50_000, **common
    ) == {"dense"}
    # Just dense: may turn sparse, with an unknown share.
    assert dry.possible_tail_classes(
        "dense", top_share=None, nonzero_share=0.06, carriers=50_000, **common
    ) == {"dense", "over", "at_or_under"}
    # A checked column with few carriers may lose enough to go thin.
    assert "thin" in dry.possible_tail_classes(
        "at_or_under", top_share=0.2, nonzero_share=0.01, carriers=900, **common
    )
    assert "thin" not in dry.possible_tail_classes(
        "at_or_under", top_share=0.2, nonzero_share=0.01, carriers=5_000, **common
    )
    with pytest.raises(ValueError, match="needs its top share"):
        dry.possible_tail_classes(
            "over", top_share=None, nonzero_share=0.01, carriers=900, **common
        )


def test_l0_share_verdicts_are_never_certain_by_default() -> None:
    """The review's scenario: base share 0.35, 5,000 carriers, on L0.

    The full-pool tail margins were measured on dense runs only, so on the L0
    path the default admits any share: a stale-looking register entry is
    AT-RISK, never a certain "remove the entry" that the release could then
    refuse as unwaived.
    """

    hypothesis, st = _hypothesis()
    common = dict(
        support_fixed=False,
        max_top_share=_MAX_TOP_SHARE,
        sparse_nonzero_share_max=_SPARSE_MAX,
        min_nonzero_records=_MIN_CARRIERS,
    )
    row = dry.classify_tail_column(
        "entry",
        base_class="at_or_under",
        in_register=True,
        allow_concentration=False,
        top_share=0.35,
        nonzero_share=0.01,
        carriers=5_000,
        margins=dry.DryRunMargins(),
        **common,
    )
    assert row.possible_verdicts == {"stale", "used"}
    assert row.status == "AT_RISK"

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(
        share=st.floats(min_value=0.0, max_value=1.0),
        in_register=st.booleans(),
    )
    def check(share, in_register):
        base = "over" if share > _MAX_TOP_SHARE else "at_or_under"
        possible = dry.possible_tail_classes(
            base,
            top_share=share,
            nonzero_share=0.01,
            carriers=50_000,
            margins=dry.DryRunMargins(),
            **common,
        )
        assert {"over", "at_or_under"} <= possible

    check()


# ---------------------------------------------------------------------------
# Route A run 310842b986d7: the failure this dry run exists for
# ---------------------------------------------------------------------------

#: Top-100 weighted-mass share and carriers at base weights, and the share the
#: release recorded at calibrated weights, for every column its tail gate
#: checked. Measured with the release's own ``tail_concentration_gate`` (base
#: shares) and read from its ``qrf_tail_concentration.json`` (calibrated).
_ROUTE_A_SHARES: dict[str, tuple[float, int, float]] = {
    "alimony_expense": (0.4452, 883, 0.7223),
    "alimony_income": (0.4742, 888, 0.7737),
    "charitable_non_cash_donations": (0.4777, 45170, 0.6065),
    "domestic_production_ald": (0.7725, 1322, 0.7907),
    "educator_expense": (0.0472, 10470, 0.1445),
    "estate_income": (0.7101, 2510, 0.8152),
    "farm_operations_income": (0.3441, 7292, 0.5725),
    "farm_rent_income": (0.5008, 2090, 0.7605),
    "health_savings_account_ald": (0.1822, 2838, 0.3511),
    "long_term_capital_gains_on_collectibles": (0.8035, 1137, 0.9289),
    "miscellaneous_income": (0.4970, 9738, 0.6271),
    "non_sch_d_capital_gains": (0.2257, 10337, 0.5005),
    "partnership_income": (0.4260, 14580, 0.3933),
    "partnership_self_employment_net_earnings": (0.3471, 5884, 0.4133),
    "qualified_bdc_income": (0.5492, 5359, 0.6927),
    "qualified_reit_and_ptp_income": (0.4243, 35077, 0.6204),
    "qualified_tuition_expenses": (0.1457, 2509, 0.3656),
    "rental_income": (0.1884, 40598, 0.2687),
    "salt_refund_income": (0.2401, 36086, 0.3415),
    "self_employed_pension_contributions_desired": (0.1279, 6859, 0.2277),
    "self_employment_income_before_lsr": (0.1174, 37282, 0.1293),
    "social_security_dependents": (0.0324, 22617, 0.1005),
    "social_security_disability": (0.0267, 33276, 0.0933),
    "social_security_survivors": (0.0370, 23370, 0.1188),
    "sstb_self_employment_income_before_lsr": (0.3302, 11767, 0.5460),
    "sstb_unadjusted_basis_qualified_property": (0.5924, 5437, 0.6931),
    "student_loan_interest": (0.0291, 19561, 0.1000),
    "tax_exempt_interest_income": (0.3167, 16600, 0.4592),
    "taxable_ira_distributions": (0.0639, 40665, 0.1411),
    "unadjusted_basis_qualified_property": (0.3240, 24804, 0.3938),
    "unrecaptured_section_1250_gain": (0.5190, 6309, 0.6919),
    "w2_wages_from_qualified_business": (0.7335, 1559, 0.8082),
}
_ROUTE_A_THIN = {
    "casualty_loss": 142,
    "farm_income": 469,
    "investment_income_elected_form_4952": 409,
    "s_corp_income": 0,
    "sstb_w2_wages_from_qualified_business": 496,
}
#: The register the failed run carried (route A d177, 2026-09-24).
_ROUTE_A_D177_REGISTER = {
    column: "waived under d177"
    for column in (
        "farm_income",
        "long_term_capital_gains_on_collectibles",
        "qualified_bdc_income",
        "farm_rent_income",
        "alimony_expense",
        "alimony_income",
    )
}


def test_default_margins_cover_every_measured_route_a_shift() -> None:
    """The default envelope covers all 32 base-to-calibrated shifts measured."""

    margins = dry.DryRunMargins()
    for column, (base, _carriers, calibrated) in _ROUTE_A_SHARES.items():
        released = "over" if calibrated > _MAX_TOP_SHARE else "at_or_under"
        assert released in dry.tail_share_classes(
            base,
            max_top_share=_MAX_TOP_SHARE,
            rise_margin=margins.tail_share_rise,
            fall_margin=margins.tail_share_fall,
        ), column


def _route_a_surface_and_gate(register):
    checked = sorted({*_ROUTE_A_SHARES, *_ROUTE_A_THIN})
    top_share = {c: v[0] for c, v in _ROUTE_A_SHARES.items()}
    used = {c: register[c] for c in register if top_share.get(c, 0) > 0.75}
    stale = sorted(c for c in register if c in top_share and top_share[c] <= 0.75)
    surface = {
        "checked_sparse_columns": checked,
        "dense_columns": ["taxable_interest_income"],
        "absent_columns": [],
        "non_numeric_columns": [],
        "sparse_nonzero_share_max": _SPARSE_MAX,
        "nonzero_shares": {c: 0.01 for c in checked},
    }
    gate_details = {
        "top_k": _TOP_K,
        "max_top_share": _MAX_TOP_SHARE,
        "min_nonzero_records": _MIN_CARRIERS,
        "top_share": top_share,
        "carrier_counts": {c: v[1] for c, v in _ROUTE_A_SHARES.items()},
        "thin_columns": dict(_ROUTE_A_THIN),
        "reviewed_exclusions": used,
        "stale_exclusions": stale,
    }
    return surface, gate_details, [*checked, "taxable_interest_income"]


def test_route_a_d177_register_is_refused_before_the_solve() -> None:
    """The 2026-09-26 failure, graded at the base weights the dry run sees.

    That run refused four unwaived columns, two stale entries and one unused
    entry after 13,707 s. At base weights, with the default margins:

    * ``farm_income`` is thin (469 carriers), a certain unused entry, so the
      dry run exits 1.
    * Every other failing column is AT-RISK: none of them is ever reported
      PASS.
    * ``long_term_capital_gains_on_collectibles`` (0.8035) is a certainly
      used entry.
    """

    surface, gate_details, outputs = _route_a_surface_and_gate(_ROUTE_A_D177_REGISTER)
    check = dry.qrf_tail_register_check(
        qrf_outputs=outputs,
        register=_ROUTE_A_D177_REGISTER,
        surface=surface,
        gate_details=gate_details,
        release_lines_at_base_weights=[],
        support_fixed=True,
        margins=dry.DryRunMargins(),
        allow_concentration=False,
        register_source={"path": "qrf_tail_exclusions_routea_d177.json"},
    )
    rows = {row["column"]: row for row in check.rows}
    assert check.status == "FAIL"
    assert [line.split(":", 1)[0] for line in check.failures] == ["farm_income"]
    assert rows["farm_income"]["possible_verdicts"] == ["unused"]
    released_failures = {
        "bond_assets",  # staged inside the release; not in these base numbers
        "domestic_production_ald",
        "estate_income",
        "w2_wages_from_qualified_business",
        "alimony_expense",
        "qualified_bdc_income",
        "farm_income",
    }
    for column in released_failures - {"bond_assets", "farm_income"}:
        assert rows[column]["status"] == "AT_RISK", column
    assert rows["long_term_capital_gains_on_collectibles"]["status"] == "PASS"
    assert rows["long_term_capital_gains_on_collectibles"]["certain"] is True
    assert PreflightReport(checks=(check,)).exit_code == 1


def test_route_a_d450_register_has_no_certain_refusal() -> None:
    """The retry's register (d450, minus the release-staged bond_assets): no
    certain refusal at base weights, so the dry run exits 2, not 1."""

    register = {
        column: "waived under d450"
        for column in (
            "alimony_income",
            "domestic_production_ald",
            "estate_income",
            "farm_rent_income",
            "long_term_capital_gains_on_collectibles",
            "w2_wages_from_qualified_business",
        )
    }
    surface, gate_details, outputs = _route_a_surface_and_gate(register)
    check = dry.qrf_tail_register_check(
        qrf_outputs=outputs,
        register=register,
        surface=surface,
        gate_details=gate_details,
        release_lines_at_base_weights=[],
        support_fixed=True,
        margins=dry.DryRunMargins(),
        allow_concentration=False,
        register_source={},
    )
    assert check.failures == ()
    assert check.status == "AT_RISK"


# ---------------------------------------------------------------------------
# Differential: the release tool's own tail gate on real frames
# ---------------------------------------------------------------------------

_N = 12_000
_OVER = ("estate_income", "farm_income")
_UNDER = ("alimony_income", "alimony_expense")
_THIN = ("casualty_loss",)
_DENSE = ("taxable_interest_income",)
_BOOLEAN = ("business_is_sstb",)
_ABSENT = ("short_term_capital_gains",)
_NOT_QRF = ("not_a_qrf_output",)


def _concentrated(offset: int) -> np.ndarray:
    # 550 carriers (4.6% of records, sparse); the top 100 hold ~98% of the mass.
    values = np.zeros(_N)
    values[offset : offset + 100] = 594_484.0
    values[offset + 100 : offset + 550] = 2_979.0
    return values


def _dispersed(offset: int) -> np.ndarray:
    # 550 equal carriers: top-100 share 100/550.
    values = np.zeros(_N)
    values[offset : offset + 550] = 2_979.0
    return values


def _tail_frame(builder) -> Frame:
    ids = np.arange(1, _N + 1, dtype="int64")
    person = {
        "person_id": ids,
        "person_household_id": ids,
        "person_tax_unit_id": ids,
        "person_spm_unit_id": ids,
        "person_family_id": ids,
        "person_marital_unit_id": ids,
    }
    for index, column in enumerate(_OVER):
        person[column] = _concentrated(600 * index)
    for index, column in enumerate(_UNDER):
        person[column] = _dispersed(3_000 + 600 * index)
    thin = np.zeros(_N)
    thin[:200] = 1_000.0
    person["casualty_loss"] = thin
    dense = np.zeros(_N)
    dense[: _N // 2] = 1_000.0
    person["taxable_interest_income"] = dense
    person["business_is_sstb"] = np.zeros(_N, dtype=bool)
    return Frame(
        {
            "person": pd.DataFrame(person),
            "household": pd.DataFrame({"household_id": ids}),
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        builder.US_SCHEMA,
        {"household": Weights(values=np.ones(_N), kind=WeightKind.DESIGN)},
    )


@pytest.fixture(scope="module")
def tail_frame(builder) -> Frame:
    return _tail_frame(builder)


def _release_and_dry_run(builder, frame, register, *, allow, margins, support_fixed):
    gate, surface = builder._qrf_tail_concentration_gate(
        frame, reviewed_exclusions=register
    )
    mismatch = builder._qrf_tail_register_mismatch(register, gate)
    gate_lines, register_lines = builder._qrf_tail_gate_lines(
        gate, mismatch, allow_concentration=allow
    )
    check = dry.qrf_tail_register_check(
        qrf_outputs=sorted(builder._qrf_imputed_source_outputs()),
        register=register,
        surface=surface,
        gate_details=gate.details,
        release_lines_at_base_weights=[*gate_lines, *register_lines],
        support_fixed=support_fixed,
        margins=margins,
        allow_concentration=allow,
        register_source={},
    )
    return gate, mismatch, gate_lines, register_lines, check


def test_the_fixture_frame_has_every_tail_class(builder, tail_frame) -> None:
    gate, surface = builder._qrf_tail_concentration_gate(tail_frame)
    assert set(_OVER) <= {
        c for c, s in gate.details["top_share"].items() if s > _MAX_TOP_SHARE
    }
    assert set(_UNDER) <= {
        c for c, s in gate.details["top_share"].items() if s <= _MAX_TOP_SHARE
    }
    assert set(_THIN) <= set(gate.details["thin_columns"])
    assert set(_DENSE) <= set(surface["dense_columns"])
    assert set(_BOOLEAN) <= set(surface["non_numeric_columns"])
    assert set(_ABSENT) <= set(surface["absent_columns"])
    # The surface now records the numbers behind the dense/sparse split.
    assert surface["nonzero_shares"]["taxable_interest_income"] == 0.5
    assert surface["nonzero_records"]["estate_income"] == 550


def test_register_equal_to_the_concentrated_set_passes(builder, tail_frame) -> None:
    register = {column: "reviewed" for column in _OVER}
    for margins in (dry.DryRunMargins.exact(), dry.DryRunMargins()):
        gate, mismatch, gate_lines, register_lines, check = _release_and_dry_run(
            builder,
            tail_frame,
            register,
            allow=False,
            margins=margins,
            support_fixed=True,
        )
        assert gate.passed and mismatch == {"stale": [], "unused": []}
        assert gate_lines == [] and register_lines == []
        assert check.status == "PASS", check.at_risks
        assert check.failures == ()


def test_register_diff_matches_the_release_for_every_perturbation(
    builder, tail_frame
) -> None:
    """Invariants 2 and 5 against the release tool's own functions."""

    hypothesis, st = _hypothesis()
    others = (*_THIN, *_DENSE, *_BOOLEAN, *_ABSENT, *_NOT_QRF)

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(
        removed=st.sets(st.sampled_from(_OVER)),
        stale=st.sets(st.sampled_from(_UNDER)),
        unused=st.sets(st.sampled_from(others)),
        allow=st.booleans(),
    )
    def check(removed, stale, unused, allow):
        register = {
            column: "reviewed" for column in (set(_OVER) - removed) | stale | unused
        }
        gate, mismatch, gate_lines, register_lines, exact = _release_and_dry_run(
            builder,
            tail_frame,
            register,
            allow=allow,
            margins=dry.DryRunMargins.exact(),
            support_fixed=True,
        )
        # The release's own classification.
        assert set(mismatch["stale"]) == stale
        assert set(mismatch["unused"]) == unused
        unwaived = {
            column
            for column in _OVER
            if any(line.startswith(f"{column}:") for line in gate.failures)
        }
        assert unwaived == removed
        refuses = bool(gate_lines or register_lines)
        assert refuses == bool((removed and not allow) or stale or unused)
        # The dry run at zero margins is that classification, row for row.
        rows = {row["column"]: row for row in exact.rows}
        failing = {c for c, row in rows.items() if row["status"] == "FAIL"}
        expected = stale | unused | (set() if allow else removed)
        assert failing == expected
        assert all(rows[c]["possible_verdicts"] == ["stale"] for c in stale)
        assert all(rows[c]["possible_verdicts"] == ["unused"] for c in unused)
        for column in removed:
            assert rows[column]["possible_verdicts"] == (
                ["waived"] if allow else ["unwaived"]
            )
        assert exact.at_risks == ()
        assert (exact.status == "FAIL") == refuses
        # Default margins: never PASS a release failure, never certify one
        # the release would not refuse.
        _, _, _, _, default = _release_and_dry_run(
            builder,
            tail_frame,
            register,
            allow=allow,
            margins=dry.DryRunMargins(),
            support_fixed=True,
        )
        default_rows = {row["column"]: row for row in default.rows}
        for column in expected:
            assert default_rows[column]["status"] in {"FAIL", "AT_RISK"}
        assert {
            c for c, row in default_rows.items() if row["status"] == "FAIL"
        } <= expected

    check()


_SINGLE_RECORD_ROW_KEYS = (
    "top_1_share_at_base_weights",
    "top_1_weight_at_base_weights",
)


def _register_check(builder, surface, gate, register, *, allow, margins):
    mismatch = builder._qrf_tail_register_mismatch(register, gate)
    gate_lines, register_lines = builder._qrf_tail_gate_lines(
        gate, mismatch, allow_concentration=allow
    )
    return dry.qrf_tail_register_check(
        qrf_outputs=sorted(builder._qrf_imputed_source_outputs()),
        register=register,
        surface=surface,
        gate_details=gate.details,
        release_lines_at_base_weights=[*gate_lines, *register_lines],
        support_fixed=True,
        margins=margins,
        allow_concentration=allow,
        register_source={},
    )


def test_rows_carry_the_single_record_measurements(builder, tail_frame) -> None:
    register = {column: "reviewed" for column in _OVER}
    gate, surface = builder._qrf_tail_concentration_gate(
        tail_frame, reviewed_exclusions=register
    )

    check = _register_check(
        builder, surface, gate, register, allow=False, margins=dry.DryRunMargins()
    )

    measured = surface["single_record_concentration"]["columns"]
    rows = {row["column"]: row for row in check.rows}
    for column, row in rows.items():
        if column in measured:
            assert (
                row["top_1_share_at_base_weights"] == (measured[column]["top_1_share"])
            )
            assert (
                row["top_1_weight_at_base_weights"]
                == (measured[column]["top_1_weight"])
            )
        else:
            assert row["top_1_share_at_base_weights"] is None
            assert row["top_1_weight_at_base_weights"] is None
    # 100 records of $594,484 and 450 of $2,979, all of weight 1.
    assert rows["estate_income"]["top_1_share_at_base_weights"] == pytest.approx(
        594_484.0 / (100 * 594_484.0 + 450 * 2_979.0)
    )
    assert set(_BOOLEAN) | set(_ABSENT) <= {
        column for column in rows if column not in measured
    }


def test_single_record_measurements_never_move_a_dry_run_verdict(
    builder, tail_frame
) -> None:
    """Reported only: any values in the block, or no block at all (a release
    built before it existed), give the same verdicts, lines and details; the
    rows differ only in the two reported fields."""

    hypothesis, st = _hypothesis()
    gate_base, surface = builder._qrf_tail_concentration_gate(tail_frame)
    columns = sorted(surface["single_record_concentration"]["columns"])
    share = st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0))
    weight = st.one_of(st.none(), st.floats(min_value=0.0, max_value=1e6))

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(
        replacement=st.one_of(
            st.none(),
            st.fixed_dictionaries(
                {
                    column: st.fixed_dictionaries(
                        {
                            "carriers": st.integers(0, 10_000),
                            "top_1_share": share,
                            "top_1_weight": weight,
                            "top_k_share": share,
                        }
                    )
                    for column in columns
                }
            ),
        ),
        register=st.sets(st.sampled_from((*_OVER, *_UNDER, *_THIN))),
        allow=st.booleans(),
        exact=st.booleans(),
    )
    def check(replacement, register, allow, exact):
        entries = {column: "reviewed" for column in register}
        gate, original = builder._qrf_tail_concentration_gate(
            tail_frame, reviewed_exclusions=entries
        )
        changed = dict(original)
        if replacement is None:
            del changed["single_record_concentration"]
        else:
            changed["single_record_concentration"] = {
                "top_k": 100,
                "columns": replacement,
                "unmeasured": {},
            }
        margins = dry.DryRunMargins.exact() if exact else dry.DryRunMargins()

        before = _register_check(
            builder, original, gate, entries, allow=allow, margins=margins
        )
        after = _register_check(
            builder, changed, gate, entries, allow=allow, margins=margins
        )

        assert after.status == before.status
        assert after.summary == before.summary
        assert after.failures == before.failures
        assert after.at_risks == before.at_risks
        assert after.details == before.details

        def without(rows):
            return [
                {k: v for k, v in row.items() if k not in _SINGLE_RECORD_ROW_KEYS}
                for row in rows
            ]

        assert without(after.rows) == without(before.rows)
        if replacement is None:
            assert all(
                row[key] is None
                for row in after.rows
                for key in _SINGLE_RECORD_ROW_KEYS
            )

    assert gate_base.details["top_share"]
    check()


def test_a_surface_that_misplaces_an_output_is_refused() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        dry.base_tail_classes(
            qrf_outputs=["estate_income"],
            register={},
            surface={
                "absent_columns": ["estate_income"],
                "non_numeric_columns": [],
                "dense_columns": ["estate_income"],
                "checked_sparse_columns": [],
            },
            gate_details={"max_top_share": 0.75, "top_share": {}, "thin_columns": {}},
        )


# ---------------------------------------------------------------------------
# Export input-mass register
# ---------------------------------------------------------------------------


def _mass_check(candidate, reference, shares, exclusions, **overrides):
    kwargs = dict(
        relative_tolerance=0.5,
        minimum_reference_total=1e9,
    )
    gate = input_mass_parity_gate(
        candidate,
        reference,
        reviewed_exclusions=exclusions,
        **kwargs,
    )
    return gate, dry.export_input_mass_check(
        gate_failures=gate.failures,
        gate_details=gate.details,
        candidate_totals=candidate,
        reference_totals=reference,
        candidate_nonzero_shares=shares,
        reviewed_exclusions=exclusions,
        margin=overrides.get("margin", 0.1),
        allow_drift=overrides.get("allow_drift", False),
        reference_is_candidate=overrides.get("reference_is_candidate", False),
        reference_label="reference.h5",
        **kwargs,
    )


def test_export_input_mass_classifies_each_column() -> None:
    reference = {
        "absent": 5e9,
        "zeroed": 5e9,
        "cancelled": 5e9,
        "far": 5e9,
        "edge": 5e9,
        "fine": 5e9,
        "excluded_used": 5e9,
        "excluded_floor": 1e8,
    }
    candidate = {
        "zeroed": 0.0,
        "cancelled": 0.0,
        "far": 1e9,
        "edge": 7.3e9,
        "fine": 5.1e9,
        "excluded_used": 4.9e9,
        "excluded_floor": 0.0,
    }
    shares = {name: 0.2 for name in candidate} | {"zeroed": 0.0}
    exclusions = {
        "excluded_used": "reviewed",
        "excluded_floor": "reviewed",
        "excluded_unused": "reviewed",
    }
    gate, check = _mass_check(candidate, reference, shares, exclusions)
    rows = {row["column"]: row for row in check.rows}
    assert {name: rows[name]["status"] for name in rows if "status" in rows[name]} == {
        "absent": "FAIL",
        "zeroed": "FAIL",
        "cancelled": "AT_RISK",
        "far": "AT_RISK",
        "edge": "AT_RISK",
        "fine": "PASS",
    }
    assert {name: rows[name]["register_class"] for name in exclusions} == {
        "excluded_used": "used",
        "excluded_floor": "below_reference_floor",
        "excluded_unused": "unused",
    }
    assert rows["excluded_used"]["in_band_without_exclusion_at_base_weights"]
    assert gate.details["unused_reviewed_exclusions"] == ["excluded_unused"]
    assert check.status == "FAIL"
    assert [line.split(":", 1)[0] for line in check.failures] == ["absent", "zeroed"]
    # Only structural refusals are certain; every other verdict, PASS
    # included, is not certified at base weights.
    assert {
        name: rows[name]["certain"] for name in rows if "certain" in rows[name]
    } == {
        "absent": True,
        "zeroed": True,
        "cancelled": False,
        "far": False,
        "edge": False,
        "fine": False,
    }
    assert "not certified" in check.summary

    _, waived = _mass_check(candidate, reference, shares, exclusions, allow_drift=True)
    assert waived.status == "PASS" and waived.failures == ()

    _, skipped = _mass_check(
        candidate, candidate, shares, exclusions, reference_is_candidate=True
    )
    assert skipped.status == "SKIPPED"
    assert skipped.details["reason"] == "reference_is_the_staged_frame"


def test_export_input_mass_never_passes_a_release_failure() -> None:
    """Soundness against the release's own gate over random totals."""

    hypothesis, st = _hypothesis()
    names = [f"c{index}" for index in range(8)]
    total = st.one_of(
        st.just(0.0),
        st.floats(min_value=-5e10, max_value=5e10, allow_nan=False),
    )

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(
        reference=st.dictionaries(st.sampled_from(names), total, min_size=1),
        candidate=st.dictionaries(st.sampled_from(names), total),
        cancelled=st.sets(st.sampled_from(names)),
        excluded=st.sets(st.sampled_from([*names, "gone"])),
        margin=st.floats(min_value=0.0, max_value=0.5),
    )
    def check(reference, candidate, cancelled, excluded, margin):
        shares = {
            name: (0.1 if value != 0.0 or name in cancelled else 0.0)
            for name, value in candidate.items()
        }
        exclusions = {name: "reviewed" for name in excluded}
        gate, result = _mass_check(
            candidate, reference, shares, exclusions, margin=margin
        )
        failed = {line.split(":", 1)[0] for line in gate.failures}
        rows = {row["column"]: row for row in result.rows if not row["in_register"]}
        for name in failed:
            assert rows[name]["status"] in {"FAIL", "AT_RISK"}
        for name, row in rows.items():
            if row["status"] == "FAIL":
                assert name in failed
                assert name not in candidate or shares[name] == 0.0
        register_rows = [row for row in result.rows if row["in_register"]]
        assert sorted(row["column"] for row in register_rows) == sorted(exclusions)
        assert (
            sorted(
                row["column"]
                for row in register_rows
                if row["register_class"] == "unused"
            )
            == gate.details["unused_reviewed_exclusions"]
        )

    check()


# ---------------------------------------------------------------------------
# Registers the release grades on the staged frame itself
# ---------------------------------------------------------------------------


def test_degenerate_register_rows_follow_the_gate() -> None:
    register = {"stuck": "tracked", "fixed": "tracked", "gone": "tracked"}
    gate = default_valued_columns_gate(
        {
            "stuck": np.zeros(4),
            "fixed": np.array([0.0, 1.0, 0.0, 2.0]),
            "new_default": np.zeros(4),
        },
        {"stuck": 0.0, "fixed": 0.0, "new_default": 0.0},
        reviewed_exclusions=register,
    )
    check = dry.degenerate_input_register_check(
        gate_passed=gate.passed,
        gate_details=gate.details,
        register=register,
        release_lines=[f"Degenerate input signal failed: {f}" for f in gate.failures],
    )
    rows = {row["column"]: row["register_class"] for row in check.rows}
    assert rows == {
        "stuck": "used",
        "fixed": "stale",
        "gone": "dormant",
        "new_default": "degenerate",
    }
    assert check.status == "FAIL" and len(check.failures) == 2


def test_ecps_register_rows_follow_the_gate_and_the_waiver() -> None:
    gate = parity_gate(
        {"a": 0.0, "b": 0.3, "c": 0.0},
        {"a": 0.5, "b": 0.4, "c": 0.2, "d": 0.0},
        known_gaps=("b", "c", "d"),
    )
    details = {
        **dict(gate.details),
        "known_gaps": {name: {"reason": "r", "issue": "#1"} for name in "bcd"},
    }
    check = dry.ecps_parity_register_check(
        gate_passed=gate.passed,
        gate_details=details,
        release_lines=[f"eCPS parity failed: {f}" for f in gate.failures],
        waived=False,
    )
    classes = {row["layer"]: row["register_class"] for row in check.rows}
    assert classes == {"b": "stale", "c": "used", "d": "dormant"}
    assert check.status == "FAIL"
    waived = dry.ecps_parity_register_check(
        gate_passed=gate.passed,
        gate_details=details,
        release_lines=["x"],
        waived=True,
    )
    assert waived.status == "PASS" and waived.failures == ()


def test_input_coverage_is_certain_on_full_pool_and_stale_is_at_risk_on_l0() -> None:
    gate = input_column_coverage_gate(
        ["present", "excused"],
        required_columns=["present", "missing"],
        degenerate_columns=[],
        no_observed_columns=[],
        reviewed_exclusions={"excused": "tracked"},
    )
    full = dry.input_coverage_register_check(
        gate_passed=gate.passed,
        gate_failures=gate.failures,
        gate_details=gate.details,
        support_fixed=True,
        waived=False,
    )
    assert full.status == "FAIL" and len(full.failures) == 2
    with pytest.raises(ValueError, match="signal counts"):
        dry.input_coverage_register_check(
            gate_passed=gate.passed,
            gate_failures=gate.failures,
            gate_details=gate.details,
            support_fixed=False,
            waived=False,
        )
    l0 = dry.input_coverage_register_check(
        gate_passed=gate.passed,
        gate_failures=gate.failures,
        gate_details=gate.details,
        support_fixed=False,
        waived=False,
        signal_counts={"present": 1_000},
        margins=dry.DryRunMargins(),
    )
    assert len(l0.failures) == 1 and l0.failures[0].startswith("missing:")
    assert len(l0.at_risks) == 1 and "L0 path" in l0.at_risks[0]


def test_l0_input_coverage_pass_is_at_risk_when_a_selection_can_empty_it() -> None:
    """Review finding 3: a staged PASS the L0 export re-grade can flip."""

    gate = input_column_coverage_gate(
        ["sparse", "broad"],
        required_columns=["sparse", "broad"],
        degenerate_columns=[],
        no_observed_columns=[],
    )
    assert gate.passed
    margins = dry.DryRunMargins(support_carrier_retention=0.25)
    kwargs = dict(
        gate_passed=True,
        gate_failures=(),
        gate_details=gate.details,
        waived=False,
        signal_counts={"sparse": 3, "broad": 4},
        margins=margins,
    )
    l0 = dry.input_coverage_register_check(support_fixed=False, **kwargs)
    assert l0.status == "AT_RISK"
    assert [line.split(":", 1)[0] for line in l0.at_risks] == ["sparse"]
    assert l0.details["l0_fragile_required_columns"] == {"sparse": 3}
    full = dry.input_coverage_register_check(support_fixed=True, **kwargs)
    assert full.status == "PASS"


def test_non_default_counts_agree_with_the_degenerate_gate() -> None:
    """Differential: a zero count is exactly the gate's degenerate class."""

    hypothesis, st = _hypothesis()
    from microcosm.build.gates import (
        default_valued_columns_gate,
        non_default_record_count,
        observed_value_counts,
    )

    column = st.one_of(
        st.lists(st.sampled_from([0.0, 1.0, float("nan"), 2.5]), min_size=1),
        st.lists(st.booleans(), min_size=1),
        st.lists(st.sampled_from([0, 1, 7]), min_size=1),
    )

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(values=column, default=st.sampled_from([0.0, 1, True, False]))
    def check(values, default):
        array = np.asarray(values)
        gate = default_valued_columns_gate({"c": array}, {"c": default})
        degenerate = "c" in gate.details["default_valued_columns"]
        count = non_default_record_count(array, default)
        assert (count == 0) == degenerate
        observed = observed_value_counts(array)
        assert sum(n for _, n in observed) == int(
            np.sum(~pd.isna(array)) if array.dtype.kind == "f" else array.size
        )

    check()


def test_input_coverage_signal_counts_match_the_gate(builder, tail_frame) -> None:
    from microcosm.build.us_runtime.release_input_coverage import (
        us_release_input_coverage_gate,
        us_release_input_coverage_signal_counts,
    )

    class Engine:
        @staticmethod
        def default_values(names):
            return {name: 0.0 for name in names}

    manifest = SimpleNamespace(
        required_columns=frozenset({"casualty_loss", "estate_income", "absent"}),
        reviewed_exclusions={},
    )
    counts = us_release_input_coverage_signal_counts(
        tail_frame, Engine(), manifest=manifest
    )
    assert counts == {"casualty_loss": 200, "estate_income": 550}
    gate = us_release_input_coverage_gate(tail_frame, Engine(), manifest=manifest)
    assert gate.details["missing"] == ["absent"]
    assert gate.details["degenerate_required"] == []


def test_export_signal_regrades_bound_the_l0_selection() -> None:
    margins = dry.DryRunMargins(support_carrier_retention=0.25)
    reported = {
        "vintages": {
            "asec/2023": {
                "rows": 9_000,
                "enforced": True,
                "reporter_counts": {"has_esi": 3, "has_medicaid": 400},
            },
            "asec/2021": {
                "rows": 40,
                "enforced": False,
                "reporter_counts": {"has_esi": 1},
            },
        }
    }
    health = {
        "takes_up_aca_if_eligible": [(True, 90_000), (False, 2)],
        "selected_marketplace_plan_benchmark_ratio": [(1.0, 5_000), (0.9, 800)],
    }
    full = dry.export_signal_regrades_check(
        health_value_counts=health,
        reported_coverage_details=reported,
        support_fixed=True,
        margins=margins,
    )
    assert full.status == "PASS" and full.at_risks == ()
    l0 = dry.export_signal_regrades_check(
        health_value_counts=health,
        reported_coverage_details=reported,
        support_fixed=False,
        margins=margins,
    )
    assert l0.status == "AT_RISK"
    assert sorted(line.split(":", 1)[0] for line in l0.at_risks) == [
        "health_input_signal/takes_up_aca_if_eligible",
        "reported_coverage_vintage_signal/asec/2023/has_esi",
    ]


def test_zero_support_on_l0_is_bounded() -> None:
    check = CheckResult(
        name="zero_support_preview",
        status="PASS",
        summary="0 zero-support",
        rows=(
            {
                "target": "thin",
                "checkable": True,
                "support_records": 2,
                "verdict": "supported",
            },
            {
                "target": "broad",
                "checkable": True,
                "support_records": 400,
                "verdict": "supported",
            },
            {
                "target": "derived",
                "checkable": False,
                "verdict": "not_statically_checkable",
            },
        ),
    )
    margins = dry.DryRunMargins(support_carrier_retention=0.25)
    assert (
        dry.bound_zero_support_on_l0(check, support_fixed=True, margins=margins)
        is check
    )
    l0 = dry.bound_zero_support_on_l0(check, support_fixed=False, margins=margins)
    assert l0.status == "AT_RISK"
    assert [line.split(":", 1)[0] for line in l0.at_risks] == ["thin"]


def test_evidence_ownership_converts_only_fully_owned_checks() -> None:
    failing = CheckResult(
        name="spm_composition",
        status="FAIL",
        summary="units",
        failures=("SPM measurement composition failed (export frame): 3 units",),
    )
    patterns = {"SPM measurement composition failed": "PolicyEngine/microcosm#1"}

    def owner_of(line):
        return next((o for p, o in patterns.items() if p in line), None)

    owned = dry.apply_evidence_ownership(
        failing, release_lines=failing.failures, owner_of=owner_of
    )
    assert owned.status == "AT_RISK"
    assert owned.at_risks[0].startswith("OWNED (PolicyEngine/microcosm#1")
    assert PreflightReport(checks=(owned,)).exit_code == 2
    mixed = dry.apply_evidence_ownership(
        failing,
        release_lines=[*failing.failures, "Stored model inputs failed: x"],
        owner_of=owner_of,
    )
    assert mixed.status == "FAIL"
    assert mixed.details["evidence_unowned_release_lines"] == [
        "Stored model inputs failed: x"
    ]
    passing = CheckResult(name="x", status="PASS", summary="")
    assert (
        dry.apply_evidence_ownership(passing, release_lines=["a"], owner_of=owner_of)
        is passing
    )


def test_unloadable_register_is_a_certain_failure_and_crashes_are_not_refusals() -> (
    None
):
    check = dry.qrf_tail_register_unloadable_check(
        {"path": "missing.json", "sha256": None}, FileNotFoundError("missing.json")
    )
    assert check.status == "FAIL" and check.name == "qrf_tail_register"
    assert "terminal gates" in check.failures[0]
    # Under --evidence-release the release refuses it only without other
    # terminal failures; with them, an owner ships the evaluation-error line.
    evidence = dry.qrf_tail_register_unloadable_check(
        {"path": "missing.json"},
        FileNotFoundError("missing.json"),
        evidence_owner="PolicyEngine/microcosm#481",
    )
    assert evidence.status == "AT_RISK" and evidence.failures == ()
    assert "PolicyEngine/microcosm#481" in evidence.at_risks[0]
    report = dry.post_stop_error_report(RuntimeError("boom"), inputs={})
    assert report.exit_code == 1
    (only,) = report.checks
    assert only.name == "dry_run_evaluation_error"
    assert "certifies nothing" in only.summary


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def test_exit_lattice_matches_the_preflight_report() -> None:
    """Invariant 6, as a differential against PreflightReport."""

    hypothesis, st = _hypothesis()
    status = st.sampled_from(["PASS", "FAIL", "AT_RISK", "SKIPPED"])

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(statuses=st.lists(status, max_size=8))
    def check(statuses):
        checks = tuple(
            CheckResult(name=f"c{i}", status=s, summary="")
            for i, s in enumerate(statuses)
        )
        report = dry.ReleaseDryRunReport(checks=checks, inputs={})
        expected = 1 if "FAIL" in statuses else 2 if "AT_RISK" in statuses else 0
        assert report.exit_code == expected
        assert report.exit_code == PreflightReport(checks=checks).exit_code
        assert report.to_dict()["exit_code"] == expected

    check()


def test_refusal_report_is_a_certain_failure() -> None:
    report = dry.pre_solve_refusal_report(
        RuntimeError("Release gates failed: Pregnancy signal failed: band"),
        inputs={"git_dirty": False},
    )
    assert report.exit_code == 1
    (check,) = report.checks
    assert check.name == "pre_solve_refusal"
    assert "Pregnancy signal failed" in check.failures[0]
    assert "US release dry run" in report.human_table()


def test_not_previewable_lists_every_solve_dependent_gate() -> None:
    check = dry.not_previewable_check()
    assert check.status == "SKIPPED"
    gates = {row["gate"] for row in check.rows}
    assert {
        "critical_target_fit",
        "calibration_loss",
        "ssi_take_up_delivery",
        "reform_coverage_smoke",
        "exact_k_puf_capital_gains_tail",
        "export_input_mass_nonzero_columns",
    } <= gates


# ---------------------------------------------------------------------------
# Release-tool glue
# ---------------------------------------------------------------------------


def test_pre_solve_lines_are_the_head_of_the_release_gate_failures(builder) -> None:
    """Differential: the extracted helper is the release's own prefix."""

    hypothesis, st = _hypothesis()
    names = (
        "target_profile_gate",
        "base_population_gate",
        "health_input_gate",
        "immigration_gate",
        "hours_worked_gate",
        "snap_take_up_gate",
        "eligibility_inputs_gate",
        "pregnancy_gate",
        "reported_coverage_vintage_gate",
        "snap_discretionary_exemption_gate",
        "input_mass_reference_gate",
        "degenerate_input_gate",
        "ecps_parity_gate",
    )
    empty_result = SimpleNamespace(
        diagnostics=(),
        skipped=(),
        initial_loss=2.0,
        final_loss=1.0,
        problem=SimpleNamespace(targets=()),
    )

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(failing=st.sets(st.sampled_from(names)))
    def check(failing):
        gates = {
            name: GateResult(
                name=name,
                passed=name not in failing,
                failures=(f"{name} fixture failure",) if name in failing else (),
            )
            for name in names
        }
        head = builder._pre_solve_gate_failures(**gates)
        assert len(head) == len(failing)
        everything = builder._release_gate_failures(
            empty_result, {"dropped_target_names": []}, **gates
        )
        assert everything[: len(head)] == head

    check()


def test_is_release_refusal(builder) -> None:
    assert builder._is_release_refusal(ValueError("x"))
    assert builder._is_release_refusal(SystemExit("Refusing to build"))
    assert not builder._is_release_refusal(SystemExit(2))
    assert not builder._is_release_refusal(SystemExit(None))
    assert not builder._is_release_refusal(KeyboardInterrupt())


def test_dry_run_margin_flags(builder, tmp_path) -> None:
    base = ["--ledger-facts", "facts.jsonl", "--out", str(tmp_path / "out")]
    assert builder._parse_args(base).dry_run_margins is None
    args = builder._parse_args(
        [
            *base,
            "--dry-run-gates-report",
            str(tmp_path / "r.json"),
            "--dry-run-tail-share-rise-margin",
            "0.2",
        ]
    )
    assert args.dry_run_margins == dry.DryRunMargins(tail_share_rise=0.2)
    with pytest.raises(SystemExit):
        builder._parse_args([*base, "--dry-run-mass-drift-margin", "0.2"])
    with pytest.raises(SystemExit):
        builder._parse_args(
            [
                *base,
                "--dry-run-gates-report",
                "r.json",
                "--dry-run-support-carrier-retention",
                "2",
            ]
        )


def test_checkpoint_status_reads_only_the_identity(builder, tmp_path) -> None:
    assert builder._dry_run_checkpoint_status(None, "abc") == {"enabled": False}
    path = tmp_path / "target_frame_checkpoint.h5"
    assert builder._dry_run_checkpoint_status(path, "abc")["exists"] is False
    with h5py.File(path, "w") as h5:
        h5.attrs["identity_sha256"] = "abc"
    assert builder._dry_run_checkpoint_status(path, "abc")["identity_matches"]
    assert not builder._dry_run_checkpoint_status(path, "def")["identity_matches"]


def _release_dry_run_checks(builder, tail_frame, monkeypatch, *extra_args):
    """The stop point's check assembly, on a real frame.

    Engine-backed pieces (input defaults, input coverage) are stubbed because
    the engine-free lane installs no policyengine-us. Everything else is the
    release tool's own code.
    """

    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ("estate_income",))
    monkeypatch.setattr(builder, "PolicyEngineUSEngine", lambda: None)
    monkeypatch.setattr(
        builder,
        "us_release_input_coverage_gate",
        lambda frame, engine: GateResult(name="us_release_input_coverage", passed=True),
    )
    args = builder._parse_args(
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "unused-out",
            "--dense-default-dataset",
            "--dry-run-gates-report",
            "r.json",
            *extra_args,
        ]
    )
    early = ["Retirement-distribution signal failed: fixture early failure"]
    failing_pregnancy = GateResult(
        name="pregnancy", passed=False, failures=("band fixture",)
    )
    checks = builder._release_dry_run_checks(
        args,
        margins=dry.DryRunMargins(),
        support_fixed=True,
        base_frame=tail_frame,
        target_specs=[
            TargetSpec(
                name="estate_amount",
                entity="person",
                measure="estate_income",
                value=1e9,
                source="fixture",
            )
        ],
        early_terminal_gate_failures=early,
        pre_solve_gates={"pregnancy_gate": failing_pregnancy},
        input_mass_reference_gate=None,
        degenerate_input_gate=GateResult(
            name="degenerate_input_signal",
            passed=True,
            details={
                "reviewed_exclusions": {},
                "stale_exclusions": [],
                "dormant_exclusions": sorted(
                    builder.US_DEGENERATE_INPUT_REVIEWED_EXCLUSIONS
                ),
                "default_valued_columns": {},
            },
        ),
        ecps_parity_gate=GateResult(name="parity", passed=True),
    )
    return early, checks


def test_release_dry_run_checks_run_the_release_gates(
    builder, tail_frame, monkeypatch
) -> None:
    early, checks = _release_dry_run_checks(builder, tail_frame, monkeypatch)
    by_name = {check.name: check for check in checks}
    assert list(by_name) == [
        "pre_solve_battery",
        "qrf_tail_register",
        "export_input_mass",
        "degenerate_input_register",
        "ecps_parity_register",
        "input_coverage_register",
        "export_signal_regrades",
        "stored_inputs",
        "spm_composition",
        "zero_support_preview",
        "not_previewable",
    ]
    assert by_name["pre_solve_battery"].failures == (
        early[0],
        "Pregnancy signal failed: band fixture",
    )
    tail = by_name["qrf_tail_register"]
    # No register: the concentrated columns are certain unwaived refusals,
    # exactly the columns the release gate names.
    gate, _ = builder._qrf_tail_concentration_gate(tail_frame)
    named = {line.split(":", 1)[0] for line in gate.failures}
    assert {line.split(":", 1)[0] for line in tail.failures} == named == set(_OVER)
    assert by_name["export_input_mass"].status == "SKIPPED"
    assert by_name["degenerate_input_register"].status == "PASS"
    # The fixture frame has no SPM units, which the release refuses by name.
    assert by_name["spm_composition"].status == "FAIL"
    assert by_name["zero_support_preview"].status == "PASS"
    assert all(
        not check.details.get("evaluation_error")
        for check in checks
        if check.name != "stored_inputs"
    )


def test_release_dry_run_reads_line_32_as_the_gate_does(
    builder, tail_frame, monkeypatch
) -> None:
    """The preview raises if it reads partnership_income alone here.

    A reference built before microcosm#1261 holds partnership and S corporation
    income together in partnership_income, so the gate counts both candidate
    columns against it.
    """
    reference = SimpleNamespace(label="reference")
    monkeypatch.setattr(builder, "load_us_frame", lambda path: reference)

    def carriers(candidate, reference_frame):
        # The gate and the preview read carriers from the frames whose totals
        # they compare.
        assert candidate is tail_frame
        assert reference_frame is reference
        return UsLine32Carriers(
            candidate_partnership_income=True, reference_s_corp_income=False
        )

    monkeypatch.setattr(builder, "us_line_32_carriers", carriers)
    monkeypatch.setattr(
        builder,
        "us_input_mass_totals",
        lambda frame, columns=None: (
            {"partnership_income": 8.5e11, "s_corp_income": 0.0}
            if frame is reference
            else {"partnership_income": 3.9e11, "s_corp_income": 6.6e11}
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_nonzero_shares",
        lambda frame, columns=None: {"partnership_income": 0.02, "s_corp_income": 0.02},
    )
    _, checks = _release_dry_run_checks(
        builder,
        tail_frame,
        monkeypatch,
        "--export-input-mass-reference-h5",
        "populace_us_2024.h5",
    )
    check = {item.name: item for item in checks}["export_input_mass"]
    assert not check.details.get("evaluation_error")
    row = {row["column"]: row for row in check.rows}["partnership_income"]
    assert row["mass_at_base_weights"] == pytest.approx(1.05e12)
    assert row["verdict"] == "in_band"


def test_release_dry_run_checks_evidence_tier_missing_register_and_l0(
    builder, tail_frame, monkeypatch, tmp_path
) -> None:
    """The same assembly under --evidence-release, then on the L0 path.

    * Evidence tier: the standing owner owns the concentrated columns' gate
      lines, so they are OWNED (AT-RISK), not refusals, while the SPM refusal,
      which no standing owner matches, still refuses.
    * An exception list that does not load is a certain qrf_tail_register
      failure (the release reads it only at its terminal gates) and leaves
      every other check graded.
    * On the L0 path the input-coverage bound reads the signal counts.
    """

    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ("estate_income",))
    monkeypatch.setattr(builder, "PolicyEngineUSEngine", lambda: None)
    monkeypatch.setattr(
        builder,
        "us_release_input_coverage_gate",
        lambda frame, engine: GateResult(name="us_release_input_coverage", passed=True),
    )
    monkeypatch.setattr(
        builder,
        "us_release_input_coverage_signal_counts",
        lambda frame, engine: {"estate_income": 550, "casualty_loss": 3},
    )
    args = builder._parse_args(
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "unused-out",
            "--dense-default-dataset",
            "--dry-run-gates-report",
            "r.json",
        ]
    )
    common = dict(
        margins=dry.DryRunMargins(),
        base_frame=tail_frame,
        target_specs=[],
        early_terminal_gate_failures=[],
        pre_solve_gates={},
        input_mass_reference_gate=None,
        degenerate_input_gate=GateResult(name="degenerate_input_signal", passed=True),
        ecps_parity_gate=GateResult(name="parity", passed=True),
    )

    args.evidence_release = True
    evidence = {
        check.name: check
        for check in builder._release_dry_run_checks(
            args,
            support_fixed=True,
            evidence_owner_patterns=builder.US_EVIDENCE_FAILURE_OWNERS,
            **common,
        )
    }
    tail = evidence["qrf_tail_register"]
    assert tail.status == "AT_RISK" and tail.failures == ()
    owned = {
        row["column"] for row in tail.rows if row["possible_verdicts"] == ["owned"]
    }
    assert owned == set(_OVER)
    assert set(tail.details["evidence_owners"]) >= set(_OVER)
    assert evidence["spm_composition"].status == "FAIL"
    assert evidence["spm_composition"].details["evidence_unowned_release_lines"]

    args.evidence_release = False

    def unreadable_tail_list():
        raise ValueError("missing-list-sentinel: exclusion register must be an object")

    monkeypatch.setattr(builder, "_qrf_tail_exception_list", unreadable_tail_list)
    l0 = {
        check.name: check
        for check in builder._release_dry_run_checks(
            args, support_fixed=False, **common
        )
    }
    missing = l0["qrf_tail_register"]
    assert missing.status == "FAIL" and "terminal gates" in missing.failures[0]
    assert "missing-list-sentinel" in missing.failures[0]
    # The fix it asks for is the committed layout, not the old per-run one.
    assert "approval receipt" in missing.failures[0]
    assert "column -> non-empty reason" not in missing.failures[0]
    assert missing.details["register"]["path"] == (
        "us/qrf_tail_concentration_reviewed_exclusions.json"
    )
    assert l0["input_coverage_register"].status == "AT_RISK"
    assert [
        line.split(":", 1)[0] for line in l0["input_coverage_register"].at_risks
    ] == ["casualty_loss"]
    assert len(l0) == 11


def _qrf_tail_test_list(tmp_path, exclusions):
    from microcosm.build.us_runtime.qrf_tail_exception_list import (
        load_qrf_tail_exception_list,
    )

    list_path = tmp_path / "qrf_tail_concentration_reviewed_exclusions.json"
    list_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "description": "A test exception list.",
                "exclusions": {
                    column: {
                        "reason": reason,
                        "approved_by": "reviewer-handle",
                        "adjudication": "PolicyEngine/microcosm#481",
                        "approved_on": approved_on,
                        "expires_on": expires_on,
                    }
                    for column, (reason, approved_on, expires_on) in exclusions.items()
                },
            }
        )
    )
    return load_qrf_tail_exception_list(list_path)


def test_a_sample_dry_run_fails_on_an_expired_qrf_tail_receipt(
    builder, tail_frame, monkeypatch, tmp_path
) -> None:
    """A receipt's dates do not change with the household count, so a sample
    build fails on an expired entry as a full build does. Its dry run keeps
    every line, as for any recorded check, and fails on the receipt line
    alone (review round 1 of tracker task 7b · 11)."""

    expired_list = _qrf_tail_test_list(
        tmp_path, {"estate_income": ("lapsed", "2025-01-01", "2025-06-30")}
    )
    monkeypatch.setattr(builder, "_qrf_tail_exception_list", lambda: expired_list)
    checks = _sample_dry_run_checks(
        builder, tail_frame, monkeypatch, sample={"households": 3000}
    )
    tail = {check.name: check for check in checks}["qrf_tail_register"]

    assert tail.status == "FAIL"
    [receipt_line] = tail.details["sample_build"]["enforced_failures"]
    assert receipt_line.startswith(builder.US_QRF_TAIL_RECEIPT_PREFIX)
    assert "estate_income (expires_on 2025-06-30" in receipt_line
    assert receipt_line in tail.failures
    assert len(tail.failures) > 1
    assert tail.details["sample_build"]["graded_status"] == "FAIL"
    assert PreflightReport(checks=tuple(checks)).exit_code == 1


def test_dry_run_reports_receipts_the_release_may_find_otherwise_as_at_risk(
    builder, tail_frame, monkeypatch, tmp_path
) -> None:
    """The release reads the list after its solve, on the dry run's day or
    later, so an entry not yet in force, or one expiring soon, is at risk
    rather than certain, and the report names the day it read the list on
    (review round 1 of tracker task 7b · 11)."""

    today = datetime.now(UTC).date()
    exception_list = _qrf_tail_test_list(
        tmp_path,
        {
            "estate_income": (
                "expiring soon",
                (today - timedelta(days=30)).isoformat(),
                (today + timedelta(days=2)).isoformat(),
            ),
            "farm_income": (
                "concentrated, approved ahead",
                (today + timedelta(days=3)).isoformat(),
                (today + timedelta(days=400)).isoformat(),
            ),
        },
    )
    monkeypatch.setattr(builder, "_qrf_tail_exception_list", lambda: exception_list)
    checks = _sample_dry_run_checks(builder, tail_frame, monkeypatch, sample=None)
    tail = {check.name: check for check in checks}["qrf_tail_register"]

    assert not any(
        line.startswith(builder.US_QRF_TAIL_RECEIPT_PREFIX) for line in tail.failures
    )
    # farm_income is concentrated: the release passes it once its entry is in
    # force, so its concentration is at risk, not certain (review round 2).
    assert not any("farm_income" in line for line in tail.failures)
    assert tail.status == "AT_RISK"
    receipt_risks = [
        line
        for line in tail.at_risks
        if line.startswith(
            ("estate_income: exception receipt", "farm_income: exception receipt")
        )
    ]
    assert len(receipt_risks) == 2
    assert any("expires on" in line for line in receipt_risks)
    assert any("in force from" in line for line in receipt_risks)
    assert tail.details["register"]["evaluated_on"] == today.isoformat()


def _qrf_tail_list_with_a_pending_entry_on_a_column_not_concentrated(tmp_path):
    """estate_income and farm_income are concentrated in ``tail_frame`` and
    in force; alimony_income is under the threshold and its entry comes into
    force in 3 days, within the 7 days the release reads the list in."""

    today = datetime.now(UTC).date()
    in_force = (
        (today - timedelta(days=30)).isoformat(),
        (today + timedelta(days=400)).isoformat(),
    )
    return _qrf_tail_test_list(
        tmp_path,
        {
            "estate_income": ("concentrated", *in_force),
            "farm_income": ("concentrated", *in_force),
            "alimony_income": (
                "approved ahead",
                (today + timedelta(days=3)).isoformat(),
                (today + timedelta(days=400)).isoformat(),
            ),
        },
    )


def test_dry_run_fails_for_certain_on_a_pending_entry_for_a_column_not_concentrated(
    builder, tail_frame, monkeypatch, tmp_path
) -> None:
    """Before its approved_on the release fails on the receipt; from then on
    the entry is in force for a column under the threshold, which fails as
    stale. Either way the release fails, so the dry run's failure is certain
    (review round 2 of tracker task 7b · 11)."""

    exception_list = _qrf_tail_list_with_a_pending_entry_on_a_column_not_concentrated(
        tmp_path
    )
    monkeypatch.setattr(builder, "_qrf_tail_exception_list", lambda: exception_list)
    checks = _sample_dry_run_checks(builder, tail_frame, monkeypatch, sample=None)
    tail = {check.name: check for check in checks}["qrf_tail_register"]

    assert tail.status == "FAIL"
    [pending_line] = tail.failures
    assert pending_line.startswith("alimony_income: exception receipt")
    assert "in force from" in pending_line
    assert "fails as well" in pending_line
    assert not any("alimony_income" in line for line in tail.at_risks)


def test_a_sample_dry_run_reports_a_pending_entry_as_at_risk(
    builder, tail_frame, monkeypatch, tmp_path
) -> None:
    """A sample build records the register mismatch as information, so once
    a pending entry is in force the sample passes: only the receipt counts,
    and it is at risk (review round 2 of tracker task 7b · 11)."""

    exception_list = _qrf_tail_list_with_a_pending_entry_on_a_column_not_concentrated(
        tmp_path
    )
    monkeypatch.setattr(builder, "_qrf_tail_exception_list", lambda: exception_list)
    checks = _sample_dry_run_checks(
        builder, tail_frame, monkeypatch, sample={"households": 3000}
    )
    tail = {check.name: check for check in checks}["qrf_tail_register"]

    assert tail.status == "AT_RISK"
    assert tail.details["sample_build"]["enforced_failures"] == []
    [pending_line] = tail.details["sample_build"]["enforced_at_risks"]
    assert pending_line.startswith("alimony_income: exception receipt")
    assert PreflightReport(checks=tuple(checks)).exit_code == 2


def test_dry_run_fails_for_certain_on_an_entry_not_in_force_within_the_horizon(
    builder, tail_frame, monkeypatch, tmp_path
) -> None:
    """An entry approved more than 7 days ahead is still out of force when
    the release reads the list, so the release's receipt line is certain,
    on a full build and on a sample, and the concentrated column stays
    unwaived (review round 3 of tracker task 7b · 11)."""

    today = datetime.now(UTC).date()
    exception_list = _qrf_tail_test_list(
        tmp_path,
        {
            "estate_income": (
                "concentrated",
                (today - timedelta(days=30)).isoformat(),
                (today + timedelta(days=400)).isoformat(),
            ),
            "farm_income": (
                "approved a month ahead",
                (today + timedelta(days=30)).isoformat(),
                (today + timedelta(days=400)).isoformat(),
            ),
        },
    )
    monkeypatch.setattr(builder, "_qrf_tail_exception_list", lambda: exception_list)

    full = {
        check.name: check
        for check in _sample_dry_run_checks(
            builder, tail_frame, monkeypatch, sample=None
        )
    }["qrf_tail_register"]
    sampled = {
        check.name: check
        for check in _sample_dry_run_checks(
            builder, tail_frame, monkeypatch, sample={"households": 3000}
        )
    }["qrf_tail_register"]

    assert full.status == "FAIL"
    [receipt_line] = [
        line
        for line in full.failures
        if line.startswith(builder.US_QRF_TAIL_RECEIPT_PREFIX)
    ]
    assert "farm_income (approved_on" in receipt_line
    assert any(
        line.startswith("farm_income") and "unwaived" in line for line in full.failures
    )
    assert not any("farm_income" in line for line in full.at_risks)
    assert sampled.status == "FAIL"
    assert sampled.details["sample_build"]["enforced_failures"] == [receipt_line]
    assert sampled.details["sample_build"]["enforced_at_risks"] == []


def test_dry_run_fails_on_a_qrf_tail_receipt_out_of_force(
    builder, tail_frame, monkeypatch, tmp_path
) -> None:
    """The release fails an expired exception receipt at its terminal gates,
    whether or not its column is still concentrated (microcosm#1585 item 11),
    so the dry run grades that line as a certain failure."""
    from microcosm.build.us_runtime.qrf_tail_exception_list import (
        load_qrf_tail_exception_list,
    )

    list_path = tmp_path / "qrf_tail_concentration_reviewed_exclusions.json"
    list_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "description": "A test exception list.",
                "exclusions": {
                    "estate_income": {
                        "reason": "lapsed decision",
                        "approved_by": "reviewer-handle",
                        "adjudication": "PolicyEngine/microcosm#481",
                        "approved_on": "2025-01-01",
                        "expires_on": "2025-06-30",
                    }
                },
            }
        )
    )
    expired_list = load_qrf_tail_exception_list(list_path)
    monkeypatch.setattr(builder, "_qrf_tail_exception_list", lambda: expired_list)
    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ("estate_income",))
    monkeypatch.setattr(builder, "PolicyEngineUSEngine", lambda: None)
    monkeypatch.setattr(
        builder,
        "us_release_input_coverage_gate",
        lambda frame, engine: GateResult(name="us_release_input_coverage", passed=True),
    )
    monkeypatch.setattr(
        builder,
        "us_release_input_coverage_signal_counts",
        lambda frame, engine: {"estate_income": 550},
    )
    args = builder._parse_args(
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "unused-out",
            "--dense-default-dataset",
            "--dry-run-gates-report",
            "r.json",
        ]
    )

    checks = {
        check.name: check
        for check in builder._release_dry_run_checks(
            args,
            margins=dry.DryRunMargins(),
            base_frame=tail_frame,
            target_specs=[],
            early_terminal_gate_failures=[],
            pre_solve_gates={},
            input_mass_reference_gate=None,
            degenerate_input_gate=GateResult(
                name="degenerate_input_signal", passed=True
            ),
            ecps_parity_gate=GateResult(name="parity", passed=True),
            support_fixed=True,
        )
    }

    tail = checks["qrf_tail_register"]
    assert tail.status == "FAIL"
    [receipt_line] = [
        line
        for line in tail.failures
        if line.startswith(builder.US_QRF_TAIL_RECEIPT_PREFIX)
    ]
    assert "estate_income (expires_on 2025-06-30" in receipt_line
    assert receipt_line in tail.details["release_lines_at_base_weights"]


def test_evidence_tier_never_owns_a_refusal_made_before_the_solve(
    builder, tail_frame, monkeypatch
) -> None:
    """Round-2 review finding 1.

    With no earlier terminal failure on record, the release raises at a failing
    degenerate-input (or input-mass-reference, eCPS) gate before the solve,
    outside the evidence batch. An owner pattern for that line must not turn
    the certain refusal into OWNED. With an earlier failure on record, the
    release batches it and the owner does convert it.
    """

    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ("estate_income",))
    monkeypatch.setattr(builder, "PolicyEngineUSEngine", lambda: None)
    monkeypatch.setattr(
        builder,
        "us_release_input_coverage_gate",
        lambda frame, engine: GateResult(name="us_release_input_coverage", passed=True),
    )
    args = builder._parse_args(
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "unused-out",
            "--dense-default-dataset",
            "--dry-run-gates-report",
            "r.json",
        ]
    )
    args.evidence_release = True
    owners = (
        ("Degenerate input signal failed:", "PolicyEngine/microcosm#9"),
        ("Retirement-distribution signal failed:", "PolicyEngine/microcosm#8"),
        *builder.US_EVIDENCE_FAILURE_OWNERS,
    )
    failing = GateResult(
        name="degenerate_input_signal",
        passed=False,
        failures=("keogh_distributions: every value equals the default",),
        details={
            "reviewed_exclusions": {},
            "stale_exclusions": [],
            "dormant_exclusions": sorted(
                builder.US_DEGENERATE_INPUT_REVIEWED_EXCLUSIONS
            ),
            "default_valued_columns": {"keogh_distributions": 0.0},
        },
    )

    def grade(early):
        return {
            check.name: check
            for check in builder._release_dry_run_checks(
                args,
                margins=dry.DryRunMargins(),
                support_fixed=True,
                base_frame=tail_frame,
                target_specs=[],
                early_terminal_gate_failures=early,
                pre_solve_gates={},
                input_mass_reference_gate=None,
                degenerate_input_gate=failing,
                ecps_parity_gate=GateResult(name="parity", passed=True),
                evidence_owner_patterns=owners,
            )
        }

    clean = grade([])["degenerate_input_register"]
    assert clean.status == "FAIL"
    assert "before the solve" in clean.details["evidence_ownership"]
    batched = grade(["Retirement-distribution signal failed: fixture"])
    assert batched["degenerate_input_register"].status == "AT_RISK"
    assert (
        batched["degenerate_input_register"]
        .at_risks[0]
        .startswith("OWNED (PolicyEngine/microcosm#9")
    )


# ---------------------------------------------------------------------------
# tools/dry_run_us_release_gates.py
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wrapper():
    return _load_tool("dry_run_us_release_gates")


def test_wrapper_reads_a_supervisor_config(wrapper) -> None:
    config = {
        "argv": [
            "/venv/bin/python",
            "-B",
            "tools/build_us_fiscal_refresh_release.py",
            "--base-h5",
            "old.h5",
            "--release-id=old-release",
            "--dense-default-dataset",
        ],
        "cwd": "/somewhere",
    }
    release_argv = wrapper.release_argv_from_config(config)
    assert release_argv == [
        "--base-h5",
        "old.h5",
        "--release-id=old-release",
        "--dense-default-dataset",
    ]
    # The release reads the committed QRF tail exception list, so the
    # wrapper no longer offers a per-run file to replace.
    assert "--qrf-tail-concentration-exclusions" not in dict(wrapper._OVERRIDABLE_FLAGS)
    argv = wrapper.build_release_argv(
        release_argv,
        json_out=Path("gates.json"),
        overrides={
            "--base-h5": "new.h5",
            "--release-id": "new-release",
        },
        margins={"--dry-run-tail-share-rise-margin": "0.3"},
    )
    assert argv == [
        "--dense-default-dataset",
        "--base-h5",
        "new.h5",
        "--release-id",
        "new-release",
        "--dry-run-tail-share-rise-margin",
        "0.3",
        "--dry-run-gates-report",
        "gates.json",
    ]


def test_wrapper_refuses_foreign_configs(wrapper) -> None:
    with pytest.raises(ValueError, match="never names"):
        wrapper.release_argv_from_config(["python", "tools/other.py", "--x"])
    with pytest.raises(ValueError, match="JSON list"):
        wrapper.release_argv_from_config({"argv": "--base-h5 x"})
    with pytest.raises(ValueError, match="already carry"):
        wrapper.build_release_argv(
            ["--dry-run-gates-report", "x.json"],
            json_out=Path("y.json"),
            overrides={},
            margins={},
        )


def test_the_dry_run_copies_the_releases_resource_options_into_their_variables(
    wrapper, monkeypatch, tmp_path
) -> None:
    """The release checks, right after parsing, that ``--max-cores`` and
    ``--memory-budget`` reached ``MICROCOSM_MAX_CORES`` and
    ``MICROCOSM_MEMORY_BUDGET`` (tracker task 1.8 · 1). Run in this process,
    it never ran its own start-up step, so the dry run copies them before the
    release tool loads; otherwise Route A's dry-run stage refuses an argv the
    release accepts."""

    seen = []
    report = tmp_path / "g.json"

    class FakeRelease:
        __file__ = "tools/build_us_fiscal_refresh_release.py"

        @staticmethod
        def main(argv):
            seen.append(
                (
                    os.environ.get("MICROCOSM_MAX_CORES"),
                    os.environ.get("MICROCOSM_MEMORY_BUDGET"),
                )
            )
            Path(argv[argv.index("--dry-run-gates-report") + 1]).write_text("{}")
            raise SystemExit(0)

    import microcosm.build.us_runtime.release_gate_preflight as preflight

    monkeypatch.setattr(preflight, "_release_tool_module", lambda: FakeRelease)
    # Blank reads as unset, and the cap fills blank thread variables; either
    # way monkeypatch puts each variable back afterwards.
    for name in (
        "MICROCOSM_MAX_CORES",
        "MICROCOSM_MEMORY_BUDGET",
        "MICROCOSM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        monkeypatch.setenv(name, "")
    release = ["--base-h5", "b.h5", "--max-cores", "3", "--memory-budget=0.5"]
    assert wrapper.main(["--json-out", str(report), "--", *release]) == 0
    assert seen == [("3", "0.5")]
    # A value the release would refuse stops the dry run before it loads it,
    # with the exit for "no report" (64), never AT-RISK's 2, and without a
    # stale report left for Route A to read (review round 2).
    report.write_text("stale")
    assert (
        wrapper.main(
            ["--json-out", str(report), "--", "--base-h5", "b.h5", "--max-cores", "x"]
        )
        == 64
    )
    assert not report.exists()
    monkeypatch.setenv("MICROCOSM_MAX_CORES", "4")
    assert (
        wrapper.main(
            ["--json-out", str(report), "--", "--base-h5", "b.h5", "--max-cores", "3"]
        )
        == 64
    )
    assert len(seen) == 1


def test_the_dry_run_holds_its_own_libraries_to_a_cap_that_binds(
    wrapper, monkeypatch, tmp_path
) -> None:
    """The dry run loads numpy before the release tool, so it sets the thread
    variables itself first, as the release command does, under a cap below
    the CPU count; without one it sets none, as before (review round 2)."""

    seen = []
    report = tmp_path / "g.json"

    class FakeRelease:
        __file__ = "tools/build_us_fiscal_refresh_release.py"

        @staticmethod
        def main(argv):
            seen.append(os.environ.get("OMP_NUM_THREADS"))
            Path(argv[argv.index("--dry-run-gates-report") + 1]).write_text("{}")
            raise SystemExit(0)

    import microcosm.build.us_runtime.release_gate_preflight as preflight

    monkeypatch.setattr(preflight, "_release_tool_module", lambda: FakeRelease)
    monkeypatch.setattr(os, "cpu_count", lambda: 10)

    def run(cap: tuple[str, ...], thread_setting: str = "") -> None:
        """One dry run, starting as a fresh process would: every variable
        blank (blank reads as unset; monkeypatch puts each back afterwards)."""
        for name in (
            "MICROCOSM_MAX_CORES",
            "MICROCOSM_MEMORY_BUDGET",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "LOKY_MAX_CPU_COUNT",
        ):
            monkeypatch.setenv(name, "")
        monkeypatch.setenv("MICROCOSM_THREADS", thread_setting)
        release = ["--base-h5", "b.h5", *cap]
        assert wrapper.main(["--json-out", str(report), "--", *release]) == 0

    run(())
    run(("--max-cores", "64"))
    run(("--max-cores", "2"))
    # A thread setting with a cap that binds nothing is applied when the
    # release tool loads, as without the cap, not before numpy (review
    # round 3).
    run(("--max-cores", "64"), thread_setting="4")
    assert seen == ["", "", "2", ""]


def test_wrapper_runs_the_release_dry_run(wrapper, monkeypatch, tmp_path) -> None:
    calls = []
    report = tmp_path / "g.json"

    class FakeRelease:
        __file__ = "tools/build_us_fiscal_refresh_release.py"

        @staticmethod
        def main(argv):
            calls.append(list(argv))
            if "--bad" in argv:
                raise SystemExit(2)  # argparse: no report written
            Path(argv[argv.index("--dry-run-gates-report") + 1]).write_text("{}")
            raise SystemExit(2)  # the report's AT-RISK exit

    import microcosm.build.us_runtime.release_gate_preflight as preflight

    monkeypatch.setattr(preflight, "_release_tool_module", lambda: FakeRelease)
    config = tmp_path / "release-config.json"
    config.write_text(json.dumps(["--base-h5", "a.h5", "--out", "o"]))
    report.write_text("stale")
    code = wrapper.main(["--release-config", str(config), "--json-out", str(report)])
    assert code == 2
    assert report.read_text() == "{}"
    assert calls == [
        ["--base-h5", "a.h5", "--out", "o", "--dry-run-gates-report", str(report)]
    ]
    code = wrapper.main(["--json-out", str(report), "--", "--base-h5", "b.h5"])
    assert code == 2 and calls[-1][:2] == ["--base-h5", "b.h5"]
    # An argparse refusal writes no report: a distinct exit, never AT-RISK's 2.
    code = wrapper.main(["--json-out", str(report), "--", "--bad"])
    assert code == 64 and not report.exists()
    with pytest.raises(SystemExit):
        wrapper.main(["--json-out", str(report)])


# ---------------------------------------------------------------------------
# A dry run of a sample build (--sample-receipt)
# ---------------------------------------------------------------------------

#: The dry run's check groups that grade only checks a sample build records as
#: information (US_SAMPLE_INFORMATIONAL_CHECKS).
_SAMPLE_RECORDED_GROUPS = (
    "qrf_tail_register",
    "export_input_mass",
    "degenerate_input_register",
    "ecps_parity_register",
    "input_coverage_register",
    "zero_support_preview",
)


def _sample_dry_run_checks(
    builder,
    tail_frame,
    monkeypatch,
    *extra_args,
    sample,
    early=(),
    pre_solve_gates=None,
):
    """The stop point's check assembly with every recorded check failing.

    The SPM-composition and stored-input checks are stubbed clean, so a
    failure left in the report comes from the gates passed in.
    """

    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ("estate_income",))
    monkeypatch.setattr(builder, "PolicyEngineUSEngine", lambda: None)
    monkeypatch.setattr(
        builder,
        "us_release_input_coverage_gate",
        lambda frame, engine: GateResult(
            name="us_release_input_coverage",
            passed=False,
            failures=("estate_income: coverage fixture",),
        ),
    )
    monkeypatch.setattr(
        builder, "_spm_composition_gate_failures", lambda frame, stage: ([], {})
    )
    monkeypatch.setattr(
        builder, "_stored_input_gate_failures", lambda frame, stage: ([], {})
    )
    args = builder._parse_args(
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "unused-out",
            "--dense-default-dataset",
            "--dry-run-gates-report",
            "r.json",
            *extra_args,
        ]
    )
    args.sample = sample
    return builder._release_dry_run_checks(
        args,
        margins=dry.DryRunMargins(),
        support_fixed=True,
        base_frame=tail_frame,
        target_specs=[
            TargetSpec(
                name="estate_amount",
                entity="person",
                measure="estate_income",
                value=1e9,
                source="fixture",
            )
        ],
        early_terminal_gate_failures=list(early),
        pre_solve_gates={
            "reported_coverage_vintage_gate": GateResult(
                name="reported_coverage_vintage",
                passed=False,
                failures=("vintage fixture",),
                details={"vintages": {}},
            ),
            **(pre_solve_gates or {}),
        },
        input_mass_reference_gate=GateResult(
            name="input_mass_reference", passed=False, failures=("mass fixture",)
        ),
        degenerate_input_gate=GateResult(
            name="degenerate_input_signal",
            passed=False,
            failures=("degenerate fixture",),
            details={
                "reviewed_exclusions": {},
                "stale_exclusions": [],
                "dormant_exclusions": sorted(
                    builder.US_DEGENERATE_INPUT_REVIEWED_EXCLUSIONS
                ),
                "default_valued_columns": {},
            },
        ),
        ecps_parity_gate=GateResult(
            name="parity", passed=False, failures=("parity fixture",)
        ),
    )


def test_a_sample_dry_run_sets_aside_the_checks_a_sample_build_records(
    builder, tail_frame, monkeypatch
) -> None:
    """A sample build records 35 checks as information instead of failing on
    them; its dry run still grades them and keeps every verdict and line, but
    marks them SKIPPED, so its exit code reflects only the checks that fail a
    sample build."""

    full = {
        check.name: check
        for check in _sample_dry_run_checks(
            builder, tail_frame, monkeypatch, sample=None
        )
    }
    sampled_checks = _sample_dry_run_checks(
        builder, tail_frame, monkeypatch, sample={"households": 3000}
    )
    sampled = {check.name: check for check in sampled_checks}

    assert PreflightReport(checks=tuple(full.values())).exit_code == 1
    assert PreflightReport(checks=tuple(sampled_checks)).exit_code == 0
    for name in _SAMPLE_RECORDED_GROUPS:
        assert sampled[name].status == "SKIPPED", name
        assert sampled[name].failures == full[name].failures, name
        assert sampled[name].at_risks == full[name].at_risks, name
        assert sampled[name].details["sample_build"]["graded_status"] == (
            full[name].status
        ), name
    for name in ("stored_inputs", "spm_composition", "not_previewable"):
        assert sampled[name] == full[name], name
    # The pre-solve group mixes the two: the reported-coverage vintage and
    # input-mass reference lines move to a group of their own.
    assert full["pre_solve_battery"].status == "FAIL"
    assert sampled["pre_solve_battery"].status == "PASS"
    recorded_pre_solve = sampled["pre_solve_battery_recorded_on_sample"]
    assert recorded_pre_solve.status == "SKIPPED"
    assert recorded_pre_solve.failures == full["pre_solve_battery"].failures
    assert recorded_pre_solve.details["sample_build"]["graded_status"] == "FAIL"
    assert sampled["export_signal_regrades"].status == "PASS"
    assert sampled["export_signal_regrades_recorded_on_sample"].status == "SKIPPED"


def test_a_sample_dry_run_fails_on_the_checks_a_sample_build_fails_on(
    builder, tail_frame, monkeypatch
) -> None:
    """Every check outside the recorded 35 counts in a sample build's dry run
    as in a full build's."""

    # An early failure of a check a sample build enforces (hours worked is
    # not among the recorded 35).
    early = ["Hours-worked signal failed: fixture early failure"]
    checks = _sample_dry_run_checks(
        builder,
        tail_frame,
        monkeypatch,
        sample={"households": 3000},
        early=early,
        pre_solve_gates={
            "pregnancy_gate": GateResult(
                name="pregnancy", passed=False, failures=("band fixture",)
            )
        },
    )
    by_name = {check.name: check for check in checks}

    assert PreflightReport(checks=tuple(checks)).exit_code == 1
    assert by_name["pre_solve_battery"].status == "FAIL"
    assert by_name["pre_solve_battery"].failures == (
        early[0],
        "Pregnancy signal failed: band fixture",
    )


def test_a_sample_dry_run_report_names_the_sample_and_its_recorded_checks(
    builder, monkeypatch
) -> None:
    """The report's inputs name the sample, and the checks the build recorded
    before the dry run's stop point with their verdicts and lines."""

    monkeypatch.setattr(builder, "_ACTIVE_DRY_RUN", None)
    args = builder._parse_args(
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "unused-out",
            "--dry-run-gates-report",
            "r.json",
        ]
    )
    recorded = builder._SampleInformationalChecks(enabled=True)
    recorded.fails(
        "us_national_qbi_inputs",
        GateResult(name="qbi_inputs", passed=False, failures=("qbi fixture",)),
    )
    args.sample = {"households": 3000, "fraction": 0.05}
    dry_run = builder._ReleaseDryRun.start(args, [])
    dry_run.sample_checks = recorded

    inputs = dry_run.inputs()

    assert "sample" in inputs
    sample = inputs["sample"]
    assert sample["households"] == 3000
    assert sample["fraction"] == 0.05
    qbi = sample["informational_checks"]["checks"]["us_national_qbi_inputs"]
    assert qbi["passed"] is False
    assert qbi["failures"] == ["qbi fixture"]
    args.sample = None
    full = builder._ReleaseDryRun.start(args, [])
    full.sample_checks = builder._SampleInformationalChecks(enabled=False)
    assert "sample" not in full.inputs()


def test_a_sample_dry_run_fails_on_a_qrf_tail_register_it_cannot_read(
    builder, tail_frame, monkeypatch, tmp_path
) -> None:
    """A sample build records the QRF tail check's verdict, but an exception
    list it cannot read fails it after the solve, as on a full build, so its
    dry run does not set that failure aside."""

    def unreadable_tail_list():
        raise ValueError("exclusion register must be a JSON object.")

    monkeypatch.setattr(builder, "_qrf_tail_exception_list", unreadable_tail_list)
    checks = _sample_dry_run_checks(
        builder,
        tail_frame,
        monkeypatch,
        sample={"households": 3000},
    )
    tail = {check.name: check for check in checks}["qrf_tail_register"]

    assert tail.status == "FAIL"
    assert "sample_build" not in tail.details
    assert PreflightReport(checks=tuple(checks)).exit_code == 1
