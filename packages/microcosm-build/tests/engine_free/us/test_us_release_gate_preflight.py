"""Release-gate preflight checks (microcosm#432/#434 defect classes).

Every fixture is a tiny synthetic US-schema frame plus synthetic target/probe
material — no policyengine-us, no large H5 — so the suite runs in CI's base
environment. Each check's PASS and FAIL/AT-RISK paths are exercised, including
the two live Build M classes:

- the ``keogh_distributions`` class (a probe leaf with pool support but zero
  selected support), and
- the ``rental_income`` parity class (a column whose pool mass at base weights
  is below its reference band).

Each failure-path test asserts the specific verdict, so deleting a check's logic
(making it pass vacuously) breaks the corresponding test.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.h5_io as h5_io
import microcosm.build.us_runtime.release_gate_preflight as preflight_module
from microcosm.build.input_mass_policy import TermCarriers
from microcosm.build.us_runtime.congressional_district_vintage import (
    default_congressional_district_vintage_crosswalk_path,
    load_congressional_district_vintage_crosswalk,
)
from microcosm.build.us_runtime.h5_io import AuthenticatedPoolH5
from microcosm.build.us_runtime.input_mass_reference import (
    US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP,
    US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE,
)
from microcosm.build.us_runtime.release_gate_preflight import (
    MAX_REPORTED_SPM_UNITS_HARD_CAP,
    PreflightReport,
    check_export_mass_parity_risk,
    check_selection_carryover,
    check_smoke_probe_support,
    check_spm_composition,
    check_zero_support_preview,
    selected_household_ids,
)
from microcosm.build.us_runtime.release_input_coverage import ReformCoverageProbe
from microcosm.build.us_runtime.warm_start_selection import (
    DEFAULT_SELECTION_JOIN_KEY,
    SelectionSource,
)
from microcosm.calibrate.registry import TargetSpec
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_preflight_cli():
    root = _TEST_PATHS.repository
    path = root / "tools" / "preflight_us_release_gates.py"
    spec = importlib.util.spec_from_file_location("preflight_us_release_gates", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_gate_failed_release_manifest(
    path: Path,
    *,
    older_receipt_keys: dict[str, object] | None = None,
) -> tuple[list[dict[str, str]], str]:
    """A release manifest whose base-pool receipt carries a red pool verdict.

    ``older_receipt_keys`` adds keys to the receipt, as a release made before
    2.1 · 4 recorded the build's opt-in.
    """
    failure_messages = [
        "asec incidence differs",
        "puf_tax_detail incidence differs",
    ]
    failures = [
        {"gate": "us_by_origin_battery", "message": message}
        for message in failure_messages
    ]
    gates_sha256 = "2" * 64
    verdict = {
        "passed": False,
        "gates": {
            "us_by_origin_battery": {
                "passed": False,
                "failures": failure_messages,
                "details": {"fixture": True},
            }
        },
    }
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "build": {
                    "base_pool": {
                        "artifact_kind": "populace_us_multispine_input_pool",
                        "status": "gate_failed",
                        "simulation_ready": False,
                        "manifest_sha256": "a" * 64,
                        "publication_run_id": "fixture-publication",
                        "pool_h5_sha256": "1" * 64,
                        "pool_h5_size_bytes": 123,
                        **(older_receipt_keys or {}),
                        "agreement_gate_reference": {
                            "passed": False,
                            "battery_status": "red",
                            "gates_json_sha256": gates_sha256,
                            "failure_count": len(failures),
                            "failures": failures,
                            "verdict": verdict,
                        },
                    }
                },
            }
        )
    )
    return failures, gates_sha256


def _frame(households: list[dict[str, object]]) -> Frame:
    """A minimal US frame from household specs (one person per household)."""
    prows, hrows, spm_rows, mu_rows = [], [], [], []
    tu_rows, fam_rows = [], []
    pid = 1
    for hh in households:
        hid = int(hh["hid"])
        prows.append(
            {
                "person_id": pid,
                "person_household_id": hid,
                "person_tax_unit_id": hid,
                "person_spm_unit_id": hid,
                "person_family_id": hid,
                "person_marital_unit_id": pid,
                "source_year": int(hh["syear"]),
                "source_household_id": int(hh["shh"]),
                "source_person_id": f"{hh['syear']}{int(hh['shh']):04d}{pid:02d}",
                "person_support_channel": str(hh["chan"]),
                "person_support_clone_index": int(hh["clone"]),
                "keogh_distributions": float(hh.get("keogh", 0.0)),
                "farm_operations_income": float(hh.get("farm", 0.0)),
            }
        )
        hrows.append(
            {
                "household_id": hid,
                "household_support_channel": str(hh["chan"]),
                "household_support_clone_index": int(hh["clone"]),
                "state_return_count": float(hh.get("state_returns", 0.0)),
            }
        )
        spm_rows.append(
            {
                "spm_unit_id": hid,
                "spm_unit_energy_subsidy": float(hh.get("energy", 0.0)),
            }
        )
        tax_unit = {"tax_unit_id": hid}
        if any("tail_donor_id" in candidate for candidate in households):
            tax_unit["puf_capital_gains_tail_manifest_version"] = 4
            prows[-1].update(
                tax_unit_role_input="HEAD",
                charitable_cash_donations=0.0,
                charitable_non_cash_donations=0.0,
            )
            tax_unit["puf_capital_gains_tail_transfer_applied"] = "tail_donor_id" in hh
            tax_unit["puf_capital_gains_tail_donor_source_id"] = int(
                hh.get("tail_donor_id", -1)
            )
        tu_rows.append(tax_unit)
        fam_rows.append({"family_id": hid})
        mu_rows.append({"marital_unit_id": pid})
        pid += 1
    weights = np.array([float(hh.get("w", 100.0)) for hh in households])
    return Frame(
        {
            "person": pd.DataFrame(prows),
            "household": pd.DataFrame(hrows),
            "tax_unit": pd.DataFrame(tu_rows),
            "spm_unit": pd.DataFrame(spm_rows),
            "family": pd.DataFrame(fam_rows),
            "marital_unit": pd.DataFrame(mu_rows),
        },
        US_SCHEMA,
        {"household": Weights(weights, WeightKind.CALIBRATED)},
    )


def _selection(picks: list[tuple]) -> SelectionSource:
    return SelectionSource(
        join_key=DEFAULT_SELECTION_JOIN_KEY,
        identities=[list(p) for p in picks],
        provenance={"kind": "test"},
    )


def _probe(
    *,
    leaf: str,
    expected_sign: str = "positive",
    probe_id: str = "probe",
) -> ReformCoverageProbe:
    return ReformCoverageProbe(
        id=probe_id,
        name=probe_id,
        parameter_changes={},
        neutralized_variable=leaf,
        budget_measure="income_tax",
        binding_inputs=(leaf,),
        min_abs_effect=1e6,
        reason="synthetic",
        issue="PolicyEngine/microcosm#test",
        expected_sign=expected_sign,
    )


_POOL = [
    {"hid": 1, "syear": 2024, "shh": 11, "chan": "asec", "clone": 0, "keogh": 500.0},
    {"hid": 2, "syear": 2024, "shh": 22, "chan": "asec", "clone": 0, "keogh": 0.0},
    {"hid": 3, "syear": 2023, "shh": 11, "chan": "puf", "clone": 1, "keogh": 700.0},
    {"hid": 4, "syear": 2023, "shh": 44, "chan": "asec", "clone": 0, "keogh": 0.0},
]


# ---------------------------------------------------------------------------
# Check 1: selection carryover
# ---------------------------------------------------------------------------


def test__selection_carryover__maps_cleanly__passes() -> None:
    base = _frame(_POOL)
    source = _selection([(2024, 11, "asec", 0), (2023, 11, "puf", 1)])

    result, mask = check_selection_carryover(
        base,
        source,
        require_capital_gains_tail=False,
    )

    assert result.status == "PASS"
    assert result.details["n_selected"] == 2
    assert result.details["n_unmapped"] == 0
    assert mask.tolist() == [True, False, True, False]


def test__selection_carryover__unmapped_identity__fails() -> None:
    base = _frame(_POOL)
    # (2024, 99, ...) is not in the base pool.
    source = _selection([(2024, 11, "asec", 0), (2024, 99, "asec", 0)])

    result, mask = check_selection_carryover(
        base,
        source,
        require_capital_gains_tail=False,
    )

    assert result.status == "FAIL"
    assert mask is None
    assert result.failures and "unmapped" in result.failures[0].lower()


def test__selection_carryover__base_without_cg_tail__fails() -> None:
    base = _frame(_POOL)
    source = _selection([(2024, 11, "asec", 0), (2023, 11, "puf", 1)])

    result, mask = check_selection_carryover(base, source)

    assert result.status == "FAIL"
    assert mask is None
    assert "Rebuild the base" in result.failures[0]


def test__selection_carryover__stale_source_drops_cg_tail__fails() -> None:
    pool = [
        {
            "hid": 1,
            "syear": 2024,
            "shh": 11,
            "chan": "puf_tax_detail",
            "clone": 1,
        },
        {
            "hid": 2,
            "syear": 2024,
            "shh": 11,
            "chan": "puf_tax_detail",
            "clone": 2,
            "tail_donor_id": 9001,
        },
    ]
    base = _frame(pool)
    source = _selection([(2024, 11, "puf_tax_detail", 1)])

    result, mask = check_selection_carryover(base, source)

    assert result.status == "FAIL"
    assert mask is None
    assert "Regenerate the selection-source manifest" in result.failures[0]


def test__selection_carryover__complete_cg_tail_source__passes() -> None:
    pool = [
        {
            "hid": 1,
            "syear": 2024,
            "shh": 11,
            "chan": "puf_tax_detail",
            "clone": 1,
        },
        {
            "hid": 2,
            "syear": 2024,
            "shh": 11,
            "chan": "puf_tax_detail",
            "clone": 2,
            "tail_donor_id": 9001,
        },
    ]
    base = _frame(pool)
    source = _selection(
        [
            (2024, 11, "puf_tax_detail", 1),
            (2024, 11, "puf_tax_detail", 2),
        ]
    )

    result, mask = check_selection_carryover(base, source)

    assert result.status == "PASS"
    assert mask.tolist() == [True, True]
    tail = result.details["puf_capital_gains_tail_retention"]
    assert tail["passed"]
    assert tail["selected_tail_record_count"] == 1


# ---------------------------------------------------------------------------
# Check 2: zero-support preview
# ---------------------------------------------------------------------------


def _select_frame(base: Frame, source: SelectionSource) -> Frame:
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    hh_ids = selected_household_ids(base, mask)
    person_hh = base.table("person")["person_household_id"].to_numpy()
    return base.select(np.isin(person_hh, hh_ids))


def test__zero_support_preview__direct_column_target_supported__passes() -> None:
    pool = [
        {**hh, "state_returns": 1.0 if hh["hid"] in (1, 3) else 0.0} for hh in _POOL
    ]
    base = _frame(pool)
    source = _selection([(2024, 11, "asec", 0), (2023, 11, "puf", 1)])
    selected = _select_frame(base, source)

    spec = TargetSpec(
        name="state_returns_total",
        entity="household",
        value=100.0,
        measure="state_return_count",
        source="synthetic",
    )
    result = check_zero_support_preview(selected, [spec])

    assert result.status == "PASS"
    (row,) = [r for r in result.rows if r["target"].startswith("state_returns_total")]
    assert row["checkable"] is True
    assert row["support_records"] == 2
    assert row["verdict"] == "supported"


def test__zero_support_preview__positive_target_zero_support__fails() -> None:
    # Households 1 and 3 carry the state return indicator; select only #2 and #4.
    pool = [
        {**hh, "state_returns": 1.0 if hh["hid"] in (1, 3) else 0.0} for hh in _POOL
    ]
    base = _frame(pool)
    source = _selection([(2024, 22, "asec", 0), (2023, 44, "asec", 0)])
    selected = _select_frame(base, source)

    spec = TargetSpec(
        name="state_returns_total",
        entity="household",
        value=100.0,
        measure="state_return_count",
        source="synthetic",
    )
    result = check_zero_support_preview(selected, [spec])

    assert result.status == "FAIL"
    assert result.details["zero_support"] == 1
    assert result.failures and "structural zero" in result.failures[0]


def test__zero_support_preview__derived_measure__not_statically_checkable() -> None:
    pool = [{**hh, "state_returns": 1.0} for hh in _POOL]
    base = _frame(pool)
    source = _selection([(2024, 11, "asec", 0)])
    selected = _select_frame(base, source)

    specs = [
        TargetSpec(
            name="state_returns_total",
            entity="household",
            value=100.0,
            measure="state_return_count",
            source="synthetic",
        ),
        TargetSpec(
            name="income_tax_total",
            entity="household",
            value=5000.0,
            measure="income_tax",  # engine-derived: not a base column
            source="synthetic",
        ),
    ]
    result = check_zero_support_preview(selected, specs)

    assert result.status == "PASS"  # the derived one does not fail
    assert result.details["not_statically_checkable"] == 1
    derived = [r for r in result.rows if r["target"].startswith("income_tax_total")]
    assert derived and derived[0]["verdict"] == "not_statically_checkable"


# ---------------------------------------------------------------------------
# Check 3: export-mass parity risk
# ---------------------------------------------------------------------------


def _risk(pool, reference, *, receipts=()):
    """The export check run on the pool against a current-build record."""

    from datetime import date

    from microcosm.build.input_mass_policy import TermCarriers
    from microcosm.build.us_runtime.input_mass_reference import (
        USInputMassReference,
        USReviewedExclusion,
        us_current_build_input_mass_parity_gate,
        us_export_input_mass_policy,
    )

    record = USInputMassReference(
        totals=reference,
        filename="microcosm_us_2024.h5",
        revision="populace-us-2024-current",
        sha256="a" * 64,
        vintage="2024",
        label="microcosm-us-2024-national@populace-us-2024-current",
        carriers={name: 1 for name in reference},
    )
    receipt = USReviewedExclusion(
        reason="documented drift",
        approved_by="juaristi22",
        adjudication="microcosm#2088 test",
        approved_on="2026-12-01",
        expires_on="2027-06-01",
    )
    gate = us_current_build_input_mass_parity_gate(
        pool,
        record,
        term_carriers=TermCarriers(candidate={}, reference={}),
        policy=us_export_input_mass_policy({name: receipt for name in receipts}),
        candidate_name="base_pool_at_base_weights",
        now=date(2026, 12, 15),
    )
    return check_export_mass_parity_risk(gate, pool, reference)


def test__export_mass_parity_risk__in_band__passes() -> None:
    reference = {"colA": 100e9, "colB": 200e9}
    pool = {"colA": 90e9, "colB": 220e9}  # both in band

    result = _risk(pool, reference)

    assert result.status == "PASS"
    assert result.details["in_band"] == 2
    assert result.details["out_of_band_at_base_weights"] == 0


@pytest.mark.parametrize(
    ("factor", "column_class"),
    [
        # The rental_income class: the pool keeps half of what the drop
        # limit lets it keep.
        ((1.0 - US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP) / 2.0, "excess_drop"),
        # A rise past the band.
        (1.0 + 1.1 * US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE, "out_of_band"),
    ],
)
def test__export_mass_parity_risk__pool_failing_the_declared_values__at_risk(
    factor, column_class
) -> None:
    reference = {"rental_like": 400e9}
    pool = {"rental_like": 400e9 * factor}

    result = _risk(pool, reference)

    assert result.status == "AT_RISK"
    (row,) = result.rows
    assert row["verdict"] == "out_of_band_at_base_weights"
    assert row["class"] == column_class
    assert row["drift"] == pytest.approx(factor - 1.0)
    assert result.at_risks and "fails the export check" in result.at_risks[0]


def test__export_mass_parity_risk__reviewed_exclusion__reported_not_at_risk() -> None:
    reference = {"rental_income": 400e9}
    pool = {"rental_income": 90e9}  # out of band, but excluded

    result = _risk(pool, reference, receipts=("rental_income",))

    assert result.status == "PASS"
    (row,) = result.rows
    assert row["verdict"] == "excluded"
    assert result.details["excluded"] == 1


def test__export_mass_parity_risk__below_minimum_reference_total__skipped() -> None:
    reference = {"tiny": 5e8}  # below the 1e9 floor
    pool = {"tiny": 0.0}

    result = _risk(pool, reference)

    assert result.status == "PASS"
    (row,) = result.rows
    assert row["verdict"] == "below_reference_floor"


# ---------------------------------------------------------------------------
# Check 4: smoke-probe support audit
# ---------------------------------------------------------------------------


def test__smoke_probe_support__leaf_supported__passes() -> None:
    base = _frame(_POOL)
    source = _selection([(2024, 11, "asec", 0), (2023, 11, "puf", 1)])
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    selected = selected_household_ids(base, mask)

    # keogh carriers are households 1 and 3; both selected -> supported.
    result = check_smoke_probe_support(
        base,
        selected,
        [_probe(leaf="keogh_distributions", probe_id="keogh")],
        min_selected_records=1,
    )

    assert result.status == "PASS"
    (row,) = [r for r in result.rows if r["leaf"] == "keogh_distributions"]
    assert row["pool_support"] == 2
    assert row["selected_support"] == 2
    assert row["verdict"] == "supported"


def test__smoke_probe_support__pool_support_zero_selected__fails() -> None:
    # The keogh/#434 class: carriers (hh 1, 3) exist in the pool but the
    # selection (#2, #4) includes none of them.
    base = _frame(_POOL)
    source = _selection([(2024, 22, "asec", 0), (2023, 44, "asec", 0)])
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    selected = selected_household_ids(base, mask)

    result = check_smoke_probe_support(
        base,
        selected,
        [_probe(leaf="keogh_distributions", probe_id="keogh")],
    )

    assert result.status == "FAIL"
    (row,) = [r for r in result.rows if r["leaf"] == "keogh_distributions"]
    assert row["pool_support"] == 2
    assert row["selected_support"] == 0
    assert row["verdict"] == "structural_zero_in_selection"
    assert result.failures and "0 in" in result.failures[0]


def test__smoke_probe_support__thin_selection__at_risk() -> None:
    base = _frame(_POOL)
    # Select only household 1 (one keogh carrier of two).
    source = _selection([(2024, 11, "asec", 0)])
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    selected = selected_household_ids(base, mask)

    result = check_smoke_probe_support(
        base,
        selected,
        [_probe(leaf="keogh_distributions", probe_id="keogh")],
        min_selected_records=5,
    )

    assert result.status == "AT_RISK"
    (row,) = [r for r in result.rows if r["leaf"] == "keogh_distributions"]
    assert row["verdict"] == "thin_selection"


def test__smoke_probe_support__signed_net_contradicts_expected_sign__at_risk() -> None:
    # The farm/#432 class: a materially-signed leaf whose net weighted sign is
    # positive while the probe declares expected_sign="negative".
    pool = [
        {"hid": 1, "syear": 2024, "shh": 11, "chan": "asec", "clone": 0, "farm": 900.0},
        {"hid": 2, "syear": 2024, "shh": 22, "chan": "asec", "clone": 0, "farm": 800.0},
        {"hid": 3, "syear": 2023, "shh": 11, "chan": "puf", "clone": 1, "farm": -600.0},
        {"hid": 4, "syear": 2023, "shh": 44, "chan": "puf", "clone": 1, "farm": -400.0},
    ]
    base = _frame(pool)
    source = _selection(
        [(2024, 11, "asec", 0), (2024, 22, "asec", 0), (2023, 11, "puf", 1)]
    )
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    selected = selected_household_ids(base, mask)

    result = check_smoke_probe_support(
        base,
        selected,
        [
            _probe(
                leaf="farm_operations_income", expected_sign="negative", probe_id="farm"
            )
        ],
        min_selected_records=1,
    )

    assert result.status == "AT_RISK"
    (row,) = [r for r in result.rows if r["leaf"] == "farm_operations_income"]
    assert row["pool_net"] > 0
    assert row["expected_sign"] == "negative"
    assert row["verdict"] == "sign_structure_contradicts_probe"
    assert result.at_risks and "contradicts" in result.at_risks[0]


def test__smoke_probe_support__either_sign_probe__no_sign_flag() -> None:
    # The same materially-signed net-positive pool as the contradiction test,
    # but the probe declares expected_sign="either" (microcosm#437: direction
    # is a frame property, not coverage) — no sign flag, PASS.
    pool = [
        {"hid": 1, "syear": 2024, "shh": 11, "chan": "asec", "clone": 0, "farm": 900.0},
        {"hid": 2, "syear": 2024, "shh": 22, "chan": "asec", "clone": 0, "farm": 800.0},
        {"hid": 3, "syear": 2023, "shh": 11, "chan": "puf", "clone": 1, "farm": -600.0},
        {"hid": 4, "syear": 2023, "shh": 44, "chan": "puf", "clone": 1, "farm": -400.0},
    ]
    base = _frame(pool)
    source = _selection(
        [(2024, 11, "asec", 0), (2024, 22, "asec", 0), (2023, 11, "puf", 1)]
    )
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    selected = selected_household_ids(base, mask)

    result = check_smoke_probe_support(
        base,
        selected,
        [
            _probe(
                leaf="farm_operations_income", expected_sign="either", probe_id="farm"
            )
        ],
        min_selected_records=1,
    )

    assert result.status == "PASS"
    assert not result.at_risks
    (row,) = [r for r in result.rows if r["leaf"] == "farm_operations_income"]
    assert row["pool_net"] > 0
    assert row["expected_sign"] == "either"
    assert row["verdict"] == "supported"


def test__smoke_probe_support__one_signed_leaf__no_false_sign_flag() -> None:
    # A one-signed (all-positive) leaf with expected_sign="negative" must NOT be
    # flagged for a sign contradiction — only genuinely-signed columns are.
    base = _frame(_POOL)  # keogh_distributions is all-positive
    source = _selection([(2024, 11, "asec", 0), (2023, 11, "puf", 1)])
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    selected = selected_household_ids(base, mask)

    result = check_smoke_probe_support(
        base,
        selected,
        [
            _probe(
                leaf="keogh_distributions", expected_sign="negative", probe_id="keogh"
            )
        ],
        min_selected_records=1,
    )

    assert result.status == "PASS"
    (row,) = [r for r in result.rows if r["leaf"] == "keogh_distributions"]
    assert row["pool_negative_leg"] == 0.0
    assert row["verdict"] == "supported"


def test__smoke_probe_support__leaf_absent_from_base__reported_not_failed() -> None:
    base = _frame(_POOL)
    source = _selection([(2024, 11, "asec", 0)])
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    selected = selected_household_ids(base, mask)

    result = check_smoke_probe_support(
        base,
        selected,
        [_probe(leaf="bank_account_assets", probe_id="ssi")],
    )

    assert result.status == "PASS"
    (row,) = [r for r in result.rows if r["leaf"] == "bank_account_assets"]
    assert row["verdict"] == "absent_from_base_pool"


def test__smoke_probe_support__group_entity_leaf_linkage() -> None:
    # An spm_unit-level leaf must map to households through the persons.
    pool = [
        {
            "hid": 1,
            "syear": 2024,
            "shh": 11,
            "chan": "asec",
            "clone": 0,
            "energy": 50.0,
        },
        {
            "hid": 2,
            "syear": 2024,
            "shh": 22,
            "chan": "asec",
            "clone": 0,
            "energy": 70.0,
        },
    ]
    base = _frame(pool)
    source = _selection([(2024, 11, "asec", 0)])  # household 1 only
    mask, _ = source.base_selection_mask(base, mode="frozen_support")
    selected = selected_household_ids(base, mask)

    result = check_smoke_probe_support(
        base,
        selected,
        [_probe(leaf="spm_unit_energy_subsidy", probe_id="energy")],
        min_selected_records=1,
    )

    (row,) = [r for r in result.rows if r["leaf"] == "spm_unit_energy_subsidy"]
    assert row["entity"] == "spm_unit"
    assert row["pool_support"] == 2
    assert row["selected_support"] == 1  # only spm_unit of household 1


# ---------------------------------------------------------------------------
# Report semantics
# ---------------------------------------------------------------------------


def test__report__exit_code_and_status_precedence() -> None:
    from microcosm.build.us_runtime.release_gate_preflight import CheckResult

    clean = PreflightReport(checks=(CheckResult(name="a", status="PASS", summary=""),))
    assert clean.exit_code == 0 and clean.status == "PASS"

    at_risk = PreflightReport(
        checks=(
            CheckResult(name="a", status="PASS", summary=""),
            CheckResult(name="b", status="AT_RISK", summary="", at_risks=("x",)),
        )
    )
    assert at_risk.exit_code == 2 and at_risk.status == "AT_RISK"

    fail = PreflightReport(
        checks=(
            CheckResult(name="a", status="AT_RISK", summary="", at_risks=("x",)),
            CheckResult(name="b", status="FAIL", summary="", failures=("y",)),
        )
    )
    assert fail.exit_code == 1 and fail.status == "FAIL"


def test__report__to_dict_is_json_ready() -> None:
    from microcosm.build.us_runtime.release_gate_preflight import CheckResult

    report = PreflightReport(
        checks=(
            CheckResult(
                name="a",
                status="FAIL",
                summary="s",
                failures=("f",),
                rows=({"k": 1},),
            ),
        ),
        inputs={"base_h5": "x"},
    )
    payload = report.to_dict()
    assert json.loads(json.dumps(payload))["exit_code"] == 1
    assert payload["checks"][0]["rows"] == [{"k": 1}]


def test__report__carried_red_pool_is_prominent_but_non_blocking(tmp_path) -> None:
    release_manifest = tmp_path / "release_manifest.json"
    failures, gates_sha256 = _write_gate_failed_release_manifest(release_manifest)
    base_pool = json.loads(release_manifest.read_text())["build"]["base_pool"]
    report = PreflightReport(checks=(), base_pool=base_pool)

    rendered = report.human_table()
    assert report.status == "PASS"
    assert report.exit_code == 0
    assert "BASE POOL BATTERY: RED — 2 FAILURES" in rendered
    assert "Human publication decision required" in rendered
    assert f"Gates JSON SHA-256: {gates_sha256}" in rendered
    assert all(
        f"[{failure['gate']}] {failure['message']}" in rendered for failure in failures
    )
    assert report.to_dict()["base_pool"] == base_pool


@pytest.mark.parametrize(
    (
        "checks_mode",
        "status",
        "simulation_ready",
        "passed",
        "rejected",
    ),
    (
        ("enforce", "simulation_ready", True, True, False),
        ("report", "simulation_ready", True, True, False),
        ("report", "gate_failed", False, False, False),
        ("enforce", "gate_failed", False, False, True),
    ),
)
def test__preflight_base__passes_the_checks_mode_to_the_release_loader(
    monkeypatch,
    tmp_path,
    checks_mode,
    status,
    simulation_ready,
    passed,
    rejected,
) -> None:
    base_h5 = tmp_path / "pool.h5"
    base_h5.write_bytes(b"authenticated pool")
    manifest_path = base_h5.with_suffix(".manifest.json")
    failures = [] if passed else ["fixture battery failure"]
    manifest = {
        "status": status,
        "simulation_ready": simulation_ready,
        "agreement_gate": {
            "passed": passed,
            "gates": {
                "us_by_origin_battery": {
                    "passed": passed,
                    "failures": failures,
                }
            },
        },
        "agreement_diagnostics": {"sha256": "2" * 64},
    }
    identity = AuthenticatedPoolH5(
        path=base_h5.resolve(),
        sha256="1" * 64,
        size_bytes=base_h5.stat().st_size,
        publication_run_id="fixture-publication",
        manifest_sha256="a" * 64,
        # The release receipt re-derives this from the manifest it is handed;
        # a fake identity has to bind the same payload.
        manifest_payload_sha256=h5_io._canonical_json_sha256(manifest),
    )
    frame = _frame(_POOL)
    monkeypatch.setattr(
        preflight_module,
        "identify_us_multispine_pool_manifest",
        lambda path: manifest_path,
    )

    def selected(path, *, checks_mode):
        assert path == manifest_path
        assert checks_mode == expected_mode
        return frame, manifest, identity

    expected_mode = checks_mode

    monkeypatch.setattr(
        preflight_module,
        "load_authenticated_us_multispine_pool_for_release",
        selected,
    )

    if rejected:
        # The loader stand-in hands over the red pool; the receipt refuses it.
        with pytest.raises(ValueError, match="doesn't enforce its checks"):
            preflight_module._load_preflight_base(base_h5, checks_mode=checks_mode)
        return

    loaded, receipt, loaded_manifest_path = preflight_module._load_preflight_base(
        base_h5, checks_mode=checks_mode
    )

    assert loaded is frame
    assert loaded_manifest_path == manifest_path
    assert receipt["status"] == status
    assert receipt["agreement_gate_reference"]["failure_count"] == len(failures)


def test__preflight_base__refuses_actual_red_sidecar_under_checks_enforce(
    monkeypatch, tmp_path
) -> None:
    import microcosm.build.us_runtime.l0_refit_export as l0_refit_export

    base_h5 = tmp_path / "pool.h5"
    base_h5.write_bytes(b"pool identity comes from its sibling manifest")
    manifest_path = base_h5.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "artifact_kind": "populace_us_multispine_pool_manifest",
                "status": "gate_failed",
                "simulation_ready": False,
            }
        )
    )
    monkeypatch.setattr(
        l0_refit_export,
        "load_us_frame",
        lambda path: pytest.fail("red pool reached the generic H5 loader"),
    )

    with pytest.raises(ValueError, match="not simulation-ready"):
        preflight_module._load_preflight_base(
            base_h5,
            checks_mode="enforce",
        )


def test__cli__denied_pool_is_refused_under_checks_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cli = _load_preflight_cli()
    base_h5 = tmp_path / "pool.h5"
    base_h5.write_bytes(b"pool identity comes from its sibling manifest")
    manifest_path = base_h5.with_suffix(".manifest.json")
    run_id = "denied-preflight-publication"
    manifest_path.write_text(
        json.dumps(
            {
                "artifact_kind": h5_io.US_MULTISPINE_POOL_MANIFEST_ARTIFACT_KIND,
                "status": "gate_failed",
                "simulation_ready": False,
                "publication_run_id": run_id,
            }
        ),
        encoding="utf-8",
    )
    reason = "fixture pool is excluded from release preflight"
    reference = "microcosm#856; preflight-fixture-plan-gate"
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            run_id: h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256="1" * 64,
                content_identity_sha256="2" * 64,
                release_id="fixture-preflight-release",
                reason=reason,
                reference=reference,
            )
        },
        raising=False,
    )

    with pytest.raises(ValueError) as error:
        cli.main(
            [
                "--base-h5",
                str(base_h5),
                "--selection-source-manifest",
                str(tmp_path / "unused-selection.json"),
                "--checks",
                "report",
            ]
        )

    message = str(error.value)
    assert run_id in message
    assert reason in message
    assert reference in message


def test__preflight_base__refuses_denied_pool_bytes_on_generic_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A denied pool stripped of its sidecar and metadata is still its bytes."""
    import hashlib

    from microcosm.build.us_runtime import release_gate_preflight

    base_h5 = tmp_path / "stripped.h5"
    base_h5.write_bytes(b"not a real h5; identity comes from the bytes alone")
    denied_h5 = hashlib.sha256(base_h5.read_bytes()).hexdigest()
    monkeypatch.setattr(
        h5_io,
        "DENIED_POOL_PUBLICATIONS",
        {
            "stripped-denied-publication": h5_io.DeniedPoolPublication(
                manifest_sha256="0" * 64,
                pool_h5_sha256=denied_h5,
                content_identity_sha256="2" * 64,
                release_id="fixture-stripped-release",
                reason="fixture bytes are excluded from preflight",
                reference="microcosm#856; stripped-preflight-plan-gate",
            )
        },
        raising=False,
    )
    with pytest.raises(ValueError) as error:
        release_gate_preflight._load_preflight_base(base_h5, checks_mode="enforce")
    message = str(error.value)
    assert "generic base-H5 path" in message
    assert "stripped-denied-publication" in message
    assert "even without pool identity metadata" in message


def test__preflight_base__refuses_bare_stamped_pool_before_generic_load(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    import microcosm.build.us_runtime.l0_refit_export as l0_refit_export

    base_h5 = tmp_path / "pool.h5"
    with pd.HDFStore(base_h5, mode="w") as store:
        store.put(
            "_populace_staging_metadata",
            pd.Series(
                [
                    json.dumps(
                        {
                            "artifact_kind": "populace_us_multispine_input_pool",
                            "household_weight_kind": "importance",
                            "publication_run_id": "fixture-publication",
                        }
                    )
                ]
            ),
            format="table",
        )
    monkeypatch.setattr(
        l0_refit_export,
        "load_us_frame",
        lambda path: pytest.fail("bare pool reached the generic H5 loader"),
    )

    with pytest.raises(ValueError, match="pool.manifest.json is not readable"):
        preflight_module._load_preflight_base(
            base_h5,
            checks_mode="enforce",
        )


def test__cli__release_manifest_does_not_replace_required_static_inputs(
    monkeypatch, tmp_path, capsys
) -> None:
    cli = _load_preflight_cli()
    release_manifest = tmp_path / "release_manifest.json"
    _write_gate_failed_release_manifest(release_manifest)
    monkeypatch.setattr(
        cli,
        "run_preflight",
        lambda **kwargs: pytest.fail("argument validation reached static checks"),
    )

    with pytest.raises(SystemExit) as error:
        cli.main(["--release-manifest", str(release_manifest)])

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "--base-h5" in stderr
    assert "--selection-source-manifest" in stderr


def test__cli__passes_the_export_input_mass_reference_record(
    monkeypatch, tmp_path
) -> None:
    """The parity-risk check reads the run's current-build record, which the
    resolver wrote from the build releases.json named (microcosm#2088). A
    sample or failed build is never current, so the CLI checks no build
    folder; it passes the record to the preflight as given."""
    cli = _load_preflight_cli()
    record = tmp_path / "reference" / "reference.json"
    reached: list[dict[str, object]] = []

    def run_preflight(**kwargs):
        reached.append(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_preflight", run_preflight)
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--new-lineage",
                "--export-input-mass-reference-record",
                str(record),
            ]
        )
    assert error.value.code == 0
    (arguments,) = reached
    assert arguments["export_input_mass_reference_record"] == record
    assert "relative_tolerance" not in arguments


@pytest.mark.parametrize(
    ("static_status", "expected_exit"),
    (("PASS", 0), ("AT_RISK", 2), ("FAIL", 1)),
)
def test__cli__carried_red_battery_does_not_change_existing_preflight_exit(
    monkeypatch,
    tmp_path,
    capsys,
    static_status,
    expected_exit,
) -> None:
    from microcosm.build.us_runtime.release_gate_preflight import CheckResult

    cli = _load_preflight_cli()
    release_manifest = tmp_path / "release_manifest.json"
    failures, gates_sha256 = _write_gate_failed_release_manifest(release_manifest)
    base_pool = json.loads(release_manifest.read_text())["build"]["base_pool"]
    json_out = tmp_path / "preflight.json"
    report = PreflightReport(
        checks=(
            CheckResult(
                name="existing_check",
                status=static_status,
                summary="existing check controls the exit",
                failures=("fixture failure",) if static_status == "FAIL" else (),
                at_risks=("fixture risk",) if static_status == "AT_RISK" else (),
            ),
        ),
        base_pool=base_pool,
    )
    captured: dict[str, object] = {}

    def fake_run_preflight(**kwargs):
        captured.update(kwargs)
        return report

    monkeypatch.setattr(cli, "run_preflight", fake_run_preflight)

    exit_code = cli.main(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--selection-source-manifest",
            str(tmp_path / "selection.json"),
            "--checks",
            "report",
            "--release-manifest",
            str(release_manifest),
            "--json-out",
            str(json_out),
        ]
    )

    output = capsys.readouterr().out
    payload = json.loads(json_out.read_text())
    assert exit_code == report.exit_code == expected_exit
    assert output.startswith("=" * 72)
    assert "CARRIED BASE-POOL AGREEMENT BATTERY: RED — 2 FAILURES" in output
    assert "opt-in" not in output
    assert f"Pool gates JSON SHA-256: {gates_sha256}" in output
    assert "Publication decision: HUMAN REVIEW REQUIRED" in output
    assert "does not alter the preflight exit code" in output
    assert all(
        f"FAILURE [{failure['gate']}]: {failure['message']}" in output
        for failure in failures
    )
    assert output.rstrip().endswith(
        "CARRIED RED BATTERY: HUMAN REVIEW REQUIRED; automated preflight exit "
        f"remains {expected_exit}."
    )
    assert payload["exit_code"] == expected_exit
    assert payload["carried_base_pool_agreement_battery"]["affects_exit_code"] is False
    assert payload["carried_base_pool_agreement_battery"]["failures"] == failures
    assert (
        payload["carried_base_pool_agreement_battery"]["agreement_gate_reference"][
            "verdict"
        ]["passed"]
        is False
    )
    carried = payload["carried_base_pool_agreement_battery"]
    assert not any(key.startswith("allow_") for key in carried)
    assert "flag" not in carried
    assert captured["checks"] == "report"


@pytest.mark.parametrize(
    "mismatch",
    (
        "generic_base",
        "manifest_sha256",
        "pool_h5_sha256",
        "pool_h5_size_bytes",
        "publication_run_id",
        "gates_json_sha256",
        "verdict",
    ),
)
def test__cli__release_manifest_must_match_authenticated_base_pool(
    monkeypatch,
    tmp_path,
    mismatch,
) -> None:
    cli = _load_preflight_cli()
    release_manifest = tmp_path / "release_manifest.json"
    _write_gate_failed_release_manifest(release_manifest)
    authenticated = json.loads(
        json.dumps(json.loads(release_manifest.read_text())["build"]["base_pool"])
    )
    if mismatch == "generic_base":
        authenticated = None
    elif mismatch == "pool_h5_size_bytes":
        authenticated[mismatch] += 1
    elif mismatch == "gates_json_sha256":
        authenticated["agreement_gate_reference"][mismatch] = "3" * 64
    elif mismatch == "verdict":
        authenticated["agreement_gate_reference"]["verdict"]["gates"][
            "us_by_origin_battery"
        ]["details"] = {"fixture": "different"}
    else:
        authenticated[mismatch] = "different-authenticated-value"
    report = PreflightReport(checks=(), base_pool=authenticated)
    monkeypatch.setattr(cli, "run_preflight", lambda **kwargs: report)

    with pytest.raises(ValueError, match="does not exactly match"):
        cli.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--selection-source-manifest",
                str(tmp_path / "selection.json"),
                "--checks",
                "report",
                "--release-manifest",
                str(release_manifest),
            ]
        )


def test__cli__refuses_the_removed_gate_failed_pool_option(tmp_path, capsys) -> None:
    """--allow-gate-failed-base-pool went in 2.1 · 4: --checks report reads
    a pool whose own checks failed instead."""
    cli = _load_preflight_cli()

    with pytest.raises(SystemExit) as refused:
        cli.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--selection-source-manifest",
                str(tmp_path / "selection.json"),
                "--allow-gate-failed-base-pool",
            ]
        )

    assert refused.value.code == 2
    error = capsys.readouterr().err
    assert "unrecognized arguments: --allow-gate-failed-base-pool" in error


def test__cli__a_release_manifest_made_before_the_option_went_still_matches(
    monkeypatch, tmp_path, capsys
) -> None:
    """A release built before 2.1 · 4 records the build's opt-in in its pool
    receipt. This preflight's receipt no longer has that key, and the two
    still match, and the red verdict is still carried."""
    cli = _load_preflight_cli()
    release_manifest = tmp_path / "release_manifest.json"
    failures, _ = _write_gate_failed_release_manifest(
        release_manifest,
        older_receipt_keys={"allow_gate_failed_base_pool": True},
    )
    recorded = json.loads(release_manifest.read_text())["build"]["base_pool"]
    authenticated = {
        key: value
        for key, value in recorded.items()
        if key != "allow_gate_failed_base_pool"
    }
    report = PreflightReport(checks=(), base_pool=authenticated)
    monkeypatch.setattr(cli, "run_preflight", lambda **kwargs: report)

    exit_code = cli.main(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--selection-source-manifest",
            str(tmp_path / "selection.json"),
            "--checks",
            "report",
            "--release-manifest",
            str(release_manifest),
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "CARRIED BASE-POOL AGREEMENT BATTERY: RED — 2 FAILURES" in output
    assert all(failure["message"] in output for failure in failures)

    # The key is left out of the comparison only; any other difference
    # still refuses.
    authenticated["publication_run_id"] = "another-publication"
    with pytest.raises(ValueError, match="does not exactly match"):
        cli.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--selection-source-manifest",
                str(tmp_path / "selection.json"),
                "--checks",
                "report",
                "--release-manifest",
                str(release_manifest),
            ]
        )


@pytest.mark.parametrize("new_lineage", (False, True))
def test__run_preflight__checks_skip_grades_every_check_skipped_and_loads_nothing(
    monkeypatch, tmp_path, new_lineage
) -> None:
    def refuse_to_load(*args, **kwargs):
        raise AssertionError("a run that skips its checks loaded its base")

    monkeypatch.setattr(preflight_module, "_load_preflight_base", refuse_to_load)

    report = preflight_module.run_preflight(
        base_h5=tmp_path / "base.h5",
        new_lineage=new_lineage,
        selection_source_manifest=(
            None if new_lineage else tmp_path / "selection.json"
        ),
        checks="skip",
    )

    assert report.exit_code == 0
    assert report.base_pool is None
    assert [check.name for check in report.checks] == [
        "selection_carryover",
        *(("capital_gains_tail_presence",) if new_lineage else ()),
        "zero_support_preview",
        "export_mass_parity_risk",
        "smoke_probe_support",
        "spm_composition",
    ]
    assert {check.status for check in report.checks} == {"SKIPPED"}
    assert {check.details["reason"] for check in report.checks} == {
        preflight_module.CHECKS_SKIPPED_REASON
    }
    assert report.to_dict()["inputs"]["checks"] == "skip"
    with pytest.raises(ValueError, match="checks must be one of"):
        preflight_module.run_preflight(
            base_h5=tmp_path / "base.h5", new_lineage=True, checks="waive"
        )


def test__load_ledger_target_specs__hands_fact_rows_to_the_compiler(
    monkeypatch, tmp_path
) -> None:
    """Regression: the loader passed the LedgerConsumerArtifact wrapper itself
    to the registry compiler, so every ``--ledger-facts`` preflight crashed
    with "'LedgerConsumerArtifact' object is not iterable" before the
    zero-support preview could run. The compiler must receive the artifact's
    fact ROWS with aging on (the release tool's --age-targets default; the
    real feed's cross-period dollar facts fail the period contract un-aged),
    and the facts-sha pin must reach the artifact loader."""
    import hashlib
    import json
    from types import SimpleNamespace

    import microcosm.build.us_runtime.fiscal_targets as fiscal_targets
    from microcosm.build.us_runtime.release_gate_preflight import (
        _load_ledger_target_specs,
    )

    fact_row = {"aggregate_fact_key": "ledger.aggregate_fact.v2:abc123"}
    feed = tmp_path / "consumer_facts.jsonl"
    feed.write_text(json.dumps(fact_row) + "\n")
    feed_sha = hashlib.sha256(feed.read_bytes()).hexdigest()

    expected_specs = (
        TargetSpec(
            name="ledger.aggregate_fact.v2:abc123",
            entity="household",
            value=1.0,
            measure="income",
            source="ledger",
        ),
        TargetSpec(
            name="irs_soi.ty2023.table_1_4.all.self_employed_pension_contribution_ald",
            entity="household",
            value=1.0,
            measure="pension",
            source="irs",
        ),
    )
    captured: dict[str, object] = {}

    def fake_compile(
        facts,
        *,
        target_period,
        congressional_district_vintage_crosswalk,
        age_targets,
        allow_unaged_dollar_targets,
        student_loan_targets,
        attainment_targets,
    ):
        assert not allow_unaged_dollar_targets
        assert not student_loan_targets
        assert not attainment_targets
        captured["facts"] = facts
        captured["target_period"] = target_period
        captured["crosswalk"] = congressional_district_vintage_crosswalk
        captured["age_targets"] = age_targets
        return SimpleNamespace(specs=expected_specs)

    monkeypatch.setattr(
        fiscal_targets, "compile_us_fiscal_target_registry", fake_compile
    )

    crosswalk_path = default_congressional_district_vintage_crosswalk_path()
    specs = _load_ledger_target_specs(
        feed,
        target_period=2024,
        ledger_facts_sha256=feed_sha,
        congressional_district_vintage_crosswalk=crosswalk_path,
    )

    assert captured["facts"] == (fact_row,)
    assert captured["target_period"] == 2024
    assert captured["age_targets"] is True
    # The compiler gets the loaded crosswalk, as the release tool passes it.
    pd.testing.assert_frame_equal(
        captured["crosswalk"],
        load_congressional_district_vintage_crosswalk(crosswalk_path),
    )
    assert specs == expected_specs


@pytest.mark.parametrize("period", (2024, 2023))
def test_preflight_needs_the_pension_target_for_2024_only(
    monkeypatch, tmp_path, period
) -> None:
    import hashlib
    from types import SimpleNamespace

    import microcosm.build.us_runtime.fiscal_targets as fiscal_targets
    from microcosm.build.us_runtime.release_gate_preflight import (
        _load_ledger_target_specs,
    )

    feed = tmp_path / "consumer_facts.jsonl"
    feed.write_text('{"aggregate_fact_key": "ledger.aggregate_fact.v2:abc123"}\n')
    specs = (
        TargetSpec(
            name="ledger.aggregate_fact.v2:abc123",
            entity="household",
            value=1.0,
            measure="income",
            source="ledger",
        ),
    )
    monkeypatch.setattr(
        fiscal_targets,
        "compile_us_fiscal_target_registry",
        lambda facts, **options: SimpleNamespace(specs=specs),
    )

    def load():
        return _load_ledger_target_specs(
            feed,
            target_period=period,
            ledger_facts_sha256=hashlib.sha256(feed.read_bytes()).hexdigest(),
            congressional_district_vintage_crosswalk=(
                default_congressional_district_vintage_crosswalk_path()
            ),
        )

    if period == 2024:
        with pytest.raises(ValueError, match="all-returns pension deduction for 2024"):
            load()
    else:
        assert load() == specs


def test__run_preflight__compiles_through_the_release_tools_default_crosswalk(
    monkeypatch, tmp_path
) -> None:
    """Regression (route A, 2026-09-23): the preview compiled the feed with no
    congressional-district vintage crosswalk while the release tool always
    translates through the packaged one, so the pinned c5e5bf8 feed (TY2023
    SOI still lists West Virginia's three pre-2022 districts) raised in the
    CD hierarchy rule before any check ran. The preview must resolve the
    release tool's default, pass it to the compiler and record it."""

    captured: dict[str, object] = {}

    def fake_load(path, *, target_period, ledger_facts_sha256, **kwargs):
        captured.update(kwargs)
        return ()

    monkeypatch.setattr(
        preflight_module,
        "_load_preflight_base",
        lambda path, *, checks_mode: (
            _new_lineage_frame(),
            None,
            None,
        ),
    )
    monkeypatch.setattr(preflight_module, "_load_ledger_target_specs", fake_load)

    report = preflight_module.run_preflight(
        base_h5=tmp_path / "base.h5",
        new_lineage=True,
        ledger_facts=tmp_path / "consumer_facts.jsonl",
    )

    default = default_congressional_district_vintage_crosswalk_path()
    assert captured["congressional_district_vintage_crosswalk"] == default
    recorded = report.to_dict()["inputs"]["congressional_district_vintage_crosswalk"]
    assert recorded == {
        "path": str(default),
        "sha256": hashlib.sha256(default.read_bytes()).hexdigest(),
    }


def test__run_preflight__an_explicit_crosswalk_replaces_the_default(
    monkeypatch, tmp_path
) -> None:
    replacement = tmp_path / "crosswalk.csv"
    replacement.write_bytes(
        default_congressional_district_vintage_crosswalk_path().read_bytes()
    )
    captured: dict[str, object] = {}

    def fake_load(path, *, target_period, ledger_facts_sha256, **kwargs):
        captured.update(kwargs)
        return ()

    monkeypatch.setattr(
        preflight_module,
        "_load_preflight_base",
        lambda path, *, checks_mode: (
            _new_lineage_frame(),
            None,
            None,
        ),
    )
    monkeypatch.setattr(preflight_module, "_load_ledger_target_specs", fake_load)

    report = preflight_module.run_preflight(
        base_h5=tmp_path / "base.h5",
        new_lineage=True,
        ledger_facts=tmp_path / "consumer_facts.jsonl",
        congressional_district_vintage_crosswalk=replacement,
    )

    assert captured["congressional_district_vintage_crosswalk"] == replacement
    assert report.to_dict()["inputs"]["congressional_district_vintage_crosswalk"][
        "path"
    ] == str(replacement)


def test__run_preflight__records_no_crosswalk_without_a_feed(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        preflight_module,
        "_load_preflight_base",
        lambda path, *, checks_mode: (
            _new_lineage_frame(),
            None,
            None,
        ),
    )

    report = preflight_module.run_preflight(
        base_h5=tmp_path / "base.h5", new_lineage=True
    )

    assert "congressional_district_vintage_crosswalk" not in report.to_dict()["inputs"]


def test__cli__passes_the_crosswalk_option_through(monkeypatch, tmp_path) -> None:
    tool = _load_preflight_cli()
    replacement = tmp_path / "crosswalk.csv"
    captured: dict[str, object] = {}

    def fake_run_preflight(**kwargs):
        captured.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(tool, "run_preflight", fake_run_preflight)
    with pytest.raises(SystemExit):
        tool.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--new-lineage",
                "--congressional-district-vintage-crosswalk",
                str(replacement),
            ]
        )
    assert captured["congressional_district_vintage_crosswalk"] == replacement

    captured.clear()
    with pytest.raises(SystemExit):
        tool.main(["--base-h5", str(tmp_path / "base.h5"), "--new-lineage"])
    assert captured["congressional_district_vintage_crosswalk"] is None


def test__load_ledger_target_specs__compiles_the_pinned_feed() -> None:
    """On the real pinned feed: the preview compiles the release tool's
    surface (the West Virginia CD hierarchy case included). The feed is a
    164 MB public aggregate export no CI lane carries, so this runs only when
    ``MICROCOSM_US_CHRONICLE_FACTS`` points at it."""

    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip(
            "set MICROCOSM_US_CHRONICLE_FACTS to the pinned consumer-facts feed"
        )
    specs = preflight_module._load_ledger_target_specs(
        Path(feed),
        target_period=2024,
        ledger_facts_sha256=None,
        congressional_district_vintage_crosswalk=(
            default_congressional_district_vintage_crosswalk_path()
        ),
    )
    # The district file lists West Virginia's districts of its own plan (the
    # 118th since the feed moved to tax year 2023, microcosm#1760), and the
    # crosswalk gives the two of the current plan. Since Chronicle 13294b93
    # the district file has no state row of its own (the ``wv_total`` row of
    # the feeds before), so the state row is Historic Table 2's.
    measure = "net_capital_gains_returns"
    districts = {
        spec.name.split(".current_cd.")[1].split(".")[0]
        for spec in specs
        if ".current_cd.54" in spec.name and f".{measure}." in spec.name
    }
    assert districts == {"5401", "5402"}, (
        "West Virginia's district rows must compile on the current plan"
    )
    assert any(spec.name.endswith(f".state_broad.wv.all.{measure}") for spec in specs)


# ---------------------------------------------------------------------------
# Check 5: SPM measurement composition
# ---------------------------------------------------------------------------
#
# The behavioural equivalence with the installed engine lives in
# ``test_us_spm_composition_engine.py`` (``requires_us``). These pin the check's
# own contract — role resolution, the graded scope, the reported rows — on
# synthetic frames, with no policyengine-us.


_SPM_ROLE_COLUMNS = (
    "is_spm_independent_minor_role",
    "is_household_head",
    "is_household_spouse",
)


def _spm_frame(people: list[dict]) -> Frame:
    """A US frame from ``{hid, spm, age, **role columns}`` specs.

    Only the role columns some spec mentions are materialized: the engine's
    fallback turns on a column being *present*, not on its values, so a test
    that silently added all three could never exercise the absent-column path.
    """
    rows = []
    for index, person in enumerate(people, start=1):
        hid = int(person["hid"])
        row = {
            "person_id": index,
            "person_household_id": hid,
            "person_tax_unit_id": hid,
            "person_spm_unit_id": int(person["spm"]),
            "person_family_id": hid,
            "person_marital_unit_id": index,
            "age": person["age"],
        }
        for column in _SPM_ROLE_COLUMNS:
            if any(column in candidate for candidate in people):
                row[column] = person.get(column, False)
        rows.append(row)
    person_table = pd.DataFrame(rows)
    household_ids = sorted({int(person["hid"]) for person in people})
    spm_ids = sorted({int(person["spm"]) for person in people})
    return Frame(
        {
            "person": person_table,
            "household": pd.DataFrame({"household_id": household_ids}),
            "tax_unit": pd.DataFrame({"tax_unit_id": household_ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": spm_ids}),
            "family": pd.DataFrame({"family_id": household_ids}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": person_table["person_marital_unit_id"].tolist()}
            ),
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.full(len(household_ids), 100.0), WeightKind.CALIBRATED
            )
        },
    )


_MINOR_ONLY_POOL = [
    {"hid": 1, "spm": 1, "age": 40.0},
    {"hid": 1, "spm": 1, "age": 8.0},
    {"hid": 2, "spm": 2, "age": 16.0},
    {"hid": 2, "spm": 2, "age": 8.0},
]


def test__spm_composition__minor_only_unit__fails_and_names_the_unit() -> None:
    result = check_spm_composition(_spm_frame(_MINOR_ONLY_POOL))

    assert result.status == "FAIL"
    assert result.details["n_units"] == 2
    assert result.details["n_units_without_classified_adult"] == 1
    assert result.details["n_units_without_member_aged_18_or_over"] == 1
    assert result.details["role_source"] == "unclassified"
    assert [row["spm_unit_id"] for row in result.rows] == [2]
    # Bands, never exact ages: the rows travel to preflight stdout and
    # ``--json-out``, and 15/18 are the only thresholds the rule turns on.
    assert result.rows[0]["member_age_bands"] == ["15_to_17", "under_15"]
    assert "member_ages" not in result.rows[0]
    assert result.rows[0]["n_members"] == 2
    assert "SPM_COMPOSITION_REQUIRED" in result.summary
    assert any("Remedy:" in failure for failure in result.failures)


def test__spm_composition__every_unit_has_an_adult__passes() -> None:
    result = check_spm_composition(
        _spm_frame(
            [
                {"hid": 1, "spm": 1, "age": 40.0},
                {"hid": 2, "spm": 2, "age": 18.0},
            ]
        )
    )

    assert result.status == "PASS"
    assert result.details["n_units_without_classified_adult"] == 0
    assert result.rows == ()


def test__spm_composition__source_role_rescues_a_fifteen_year_old() -> None:
    result = check_spm_composition(
        _spm_frame(
            [
                {
                    "hid": 1,
                    "spm": 1,
                    "age": 40.0,
                    "is_spm_independent_minor_role": False,
                },
                {
                    "hid": 2,
                    "spm": 2,
                    "age": 15.0,
                    "is_spm_independent_minor_role": True,
                },
            ]
        )
    )

    assert result.status == "PASS"
    assert result.details["role_source"] == "source_column"
    assert result.details["role_column_present"] is True


def test__spm_composition__role_below_fifteen_is_not_an_adult() -> None:
    """The role only lifts 15-to-17-year-olds; a 14-year-old stays a child."""
    result = check_spm_composition(
        _spm_frame(
            [
                {
                    "hid": 1,
                    "spm": 1,
                    "age": 14.0,
                    "is_spm_independent_minor_role": True,
                },
            ]
        )
    )

    assert result.status == "FAIL"
    assert result.rows[0]["member_independence_roles"] == [True]


def test__spm_composition__head_spouse_fallback_is_used_when_no_role_column() -> None:
    result = check_spm_composition(
        _spm_frame(
            [
                {"hid": 1, "spm": 1, "age": 16.0, "is_household_head": True},
                {"hid": 2, "spm": 2, "age": 16.0, "is_household_spouse": True},
            ]
        )
    )

    assert result.status == "PASS"
    assert result.details["role_source"] == "household_structure_fallback"
    assert result.details["fallback_columns_present"] == [
        "is_household_head",
        "is_household_spouse",
    ]


def test__spm_composition__a_supplied_role_overrides_the_head_fallback() -> None:
    """``policyengine_us.spm.DATASET_SOURCE_INPUTS``: an observed False stands.

    A frame carrying both must read the source column, never OR the two
    together — otherwise a producer's measured "not independent" would be
    overwritten by a household-structure guess and this check would pass where
    the engine refuses.
    """
    result = check_spm_composition(
        _spm_frame(
            [
                {
                    "hid": 1,
                    "spm": 1,
                    "age": 16.0,
                    "is_household_head": True,
                    "is_spm_independent_minor_role": False,
                },
            ]
        )
    )

    assert result.status == "FAIL"
    assert result.details["role_source"] == "source_column"


def test__spm_composition__only_one_fallback_column_present_still_counts() -> None:
    """``is_household_spouse`` has no formula, so an absent column is False.

    Microcosm's own relationship-input stage emits ``is_household_head`` and
    never ``is_household_spouse``
    (``relationship_inputs.US_RELATIONSHIP_INPUTS_OUTPUT_COLUMNS``), so
    head-only is the shape a real base actually has.
    """
    result = check_spm_composition(
        _spm_frame([{"hid": 1, "spm": 1, "age": 16.0, "is_household_head": True}])
    )

    assert result.status == "PASS"
    assert result.details["fallback_columns_present"] == ["is_household_head"]


def test__spm_composition__grades_the_selected_frame_and_reports_the_pool() -> None:
    """A pool unit the selection drops never reaches the engine.

    The L0/refit export calls ``base_frame.select``, so the exported population
    is a strict subset of the pool. Grading the pool would refuse a run whose
    selection had already dropped every offender.
    """
    base = _spm_frame(_MINOR_ONLY_POOL)
    # Keep household 1 only: the minor-only unit is not selected.
    selected = base.select(base.table("person")["person_household_id"].to_numpy() == 1)

    result = check_spm_composition(base, selected)

    assert result.status == "PASS"
    assert result.details["graded_scope"] == "selected pool"
    assert result.details["n_units_without_classified_adult"] == 0
    # The pool's defect is still reported, because a later selection may keep it.
    assert result.details["base_pool_n_units_without_classified_adult"] == 1
    assert result.details["base_pool_n_units"] == 2


def test__spm_composition__selected_frame_keeping_the_offender_still_fails() -> None:
    base = _spm_frame(_MINOR_ONLY_POOL)
    selected = base.select(base.table("person")["person_household_id"].to_numpy() == 2)

    result = check_spm_composition(base, selected)

    assert result.status == "FAIL"
    assert result.details["graded_scope"] == "selected pool"
    assert result.details["base_pool_n_units_without_classified_adult"] == 1


def test__spm_composition__caps_the_named_units_but_reports_the_full_count() -> None:
    pool = [{"hid": index, "spm": index, "age": 10.0} for index in range(1, 8)]

    result = check_spm_composition(_spm_frame(pool), max_reported=3)

    assert result.status == "FAIL"
    assert result.details["n_units_without_classified_adult"] == 7
    assert len(result.rows) == 3
    assert result.details["n_units_reported"] == 3
    assert "(+4 more)" in result.failures[0]


def test__spm_composition__missing_age_column_is_reported_not_guessed() -> None:
    frame = _spm_frame([{"hid": 1, "spm": 1, "age": 40.0}])
    person = frame.table("person").drop(columns=["age"])
    stripped = Frame(
        {
            entity: (person if entity == "person" else frame.table(entity))
            for entity in frame.entities
        },
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )

    with pytest.raises(ValueError, match="no 'age' column"):
        check_spm_composition(stripped)


def test__spm_composition__missing_role_values_are_counted_not_silently_false() -> None:
    frame = _spm_frame(
        [
            {"hid": 1, "spm": 1, "age": 16.0, "is_spm_independent_minor_role": True},
            {"hid": 2, "spm": 2, "age": 16.0, "is_spm_independent_minor_role": None},
        ]
    )

    result = check_spm_composition(frame)

    assert result.status == "FAIL"
    assert result.details["role_missing_values_read_as_false"] == 1
    assert [row["spm_unit_id"] for row in result.rows] == [2]


def test__cli__forwards_the_spm_unit_report_cap_to_run_preflight(
    monkeypatch, tmp_path
) -> None:
    """``--max-reported-spm-units`` reaches ``run_preflight``; omitting it does not.

    Passing the flag's ``None`` through would override the module default with
    ``None`` and break the cap, so the CLI must omit the key entirely instead.
    """
    cli = _load_preflight_cli()
    captured: dict[str, object] = {}

    def fake_run_preflight(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return PreflightReport(checks=())

    monkeypatch.setattr(cli, "run_preflight", fake_run_preflight)
    argv = [
        "--base-h5",
        str(tmp_path / "base.h5"),
        "--selection-source-manifest",
        str(tmp_path / "selection.json"),
    ]

    assert cli.main(argv) == 0
    assert "max_reported_spm_units" not in captured

    assert cli.main([*argv, "--max-reported-spm-units", "3"]) == 0
    assert captured["max_reported_spm_units"] == 3


# ---------------------------------------------------------------------------
# Check 5: reported-row hygiene, the join guard, and the documented equivalences
# ---------------------------------------------------------------------------
#
# ``Frame.__init__`` validates that a group table's ids are exactly the distinct
# values of its membership column (``microcosm.frame.bundle._validate_linkage``),
# so a constructed frame can carry neither an unmatchable membership value nor a
# unit with no member rows. The one route into either state is the in-place
# mutation ``Frame.revalidate``'s docstring exists for: ``Frame.table`` returns
# the stored table rather than a copy. These tests take exactly that route, so
# they exercise the states the check documents without pretending a validated
# frame could reach them on its own.


def _mutate_person_table(frame: Frame, mutate) -> Frame:
    """Apply ``mutate`` to ``frame``'s stored person table, in place."""
    mutate(frame._tables["person"])
    return frame


def test__spm_composition__report_cap_is_clamped_to_the_hard_cap() -> None:
    """An operator asking for 10,000 rows gets the hard cap, not 10,000."""
    pool = [{"hid": index, "spm": index, "age": 10.0} for index in range(1, 121)]

    result = check_spm_composition(_spm_frame(pool), max_reported=10_000)

    assert result.status == "FAIL"
    assert result.details["n_units_without_classified_adult"] == 120
    assert len(result.rows) == MAX_REPORTED_SPM_UNITS_HARD_CAP
    assert result.details["max_reported_units"] == MAX_REPORTED_SPM_UNITS_HARD_CAP
    assert result.details["n_units_reported"] == MAX_REPORTED_SPM_UNITS_HARD_CAP
    assert f"(+{120 - MAX_REPORTED_SPM_UNITS_HARD_CAP} more)" in result.failures[0]


def test__spm_composition__negative_report_cap_names_none_not_all_but_the_last() -> (
    None
):
    """A negative cap reaching a bare ``[:max_reported]`` slice would mean
    "every offending unit except the last |N|" — the opposite of a cap."""
    pool = [{"hid": index, "spm": index, "age": 10.0} for index in range(1, 6)]

    result = check_spm_composition(_spm_frame(pool), max_reported=-2)

    assert result.status == "FAIL"
    assert result.details["n_units_without_classified_adult"] == 5
    assert result.rows == ()
    assert result.details["max_reported_units"] == 0
    # The count an operator acts on is never capped, and the line stays readable.
    assert "5 spm_unit(s) have no member aged 18 or over" in result.failures[0]
    assert "no spm_unit_id named (report cap 0)" in result.failures[0]


def test__spm_composition__membership_matching_no_unit_id_cannot_be_evaluated() -> None:
    """A join that does not join must SKIP, not report 100% offending.

    ``_sum_by_unit`` joins by index label, so membership values of a dtype the
    unit ids will not match (``bytes`` against ``str`` off an H5 is the
    realistic case) drop every person and leave every unit reading zero adults
    — a loud false refusal indistinguishable from a catastrophic real defect.
    """
    frame = _mutate_person_table(
        _spm_frame([{"hid": 1, "spm": 1, "age": 40.0}]),
        lambda person: person.__setitem__(
            "person_spm_unit_id", person["person_spm_unit_id"].astype(str)
        ),
    )

    with pytest.raises(ValueError, match="cannot be evaluated"):
        check_spm_composition(frame)


def test__spm_composition__join_guard_raises_what_run_preflight_skips_on() -> None:
    """The guard's ``ValueError`` is the type check 5's caller turns into SKIPPED."""
    import inspect

    source = inspect.getsource(preflight_module.run_preflight)
    block = source[source.index("# Check 5: SPM measurement composition") :]
    assert "except ValueError as exc:" in block
    assert 'status="SKIPPED"' in block


def test__spm_composition__unit_with_no_member_rows_is_offending() -> None:
    """``unit.sum`` over no members is 0, and the engine refuses 0 just the same."""
    frame = _mutate_person_table(
        _spm_frame(
            [
                {"hid": 1, "spm": 1, "age": 40.0},
                {"hid": 2, "spm": 2, "age": 40.0},
            ]
        ),
        lambda person: person.drop(index=[1], inplace=True),
    )

    result = check_spm_composition(frame)

    assert result.status == "FAIL"
    assert result.details["n_units"] == 2
    assert result.details["n_units_without_classified_adult"] == 1
    assert [row["spm_unit_id"] for row in result.rows] == [2]
    assert result.rows[0]["n_members"] == 0
    assert result.rows[0]["member_age_bands"] == []


def test__spm_composition__a_nan_age_is_never_an_adult() -> None:
    """NaN satisfies neither ``>= 18`` nor ``>= 15``, exactly as in the engine's
    comparison, so a unit whose only age is unreadable has no classified adult."""
    result = check_spm_composition(
        _spm_frame(
            [
                {"hid": 1, "spm": 1, "age": 40.0},
                {"hid": 2, "spm": 2, "age": float("nan")},
            ]
        )
    )

    assert result.status == "FAIL"
    assert result.details["ages_unreadable_as_numbers"] == 1
    assert [row["spm_unit_id"] for row in result.rows] == [2]
    assert result.rows[0]["member_age_bands"] == ["unknown"]


@pytest.mark.parametrize(
    ("stored_true", "stored_false", "dtype"),
    [(1, 0, "int64"), (1.0, 0.0, "float64")],
)
def test__spm_composition__role_column_stored_as_a_number_reads_as_bool(
    stored_true, stored_false, dtype
) -> None:
    """policyengine-core casts the role input with ``astype(bool)``.

    A dataset that carries the role as 0/1 — int or float, as an H5 round-trip
    can leave it — must classify identically to one carrying True/False, or the
    check passes on a frame the engine refuses (or the reverse).
    """
    frame = _spm_frame(
        [
            {
                "hid": 1,
                "spm": 1,
                "age": 16.0,
                "is_spm_independent_minor_role": stored_true,
            },
            {
                "hid": 2,
                "spm": 2,
                "age": 16.0,
                "is_spm_independent_minor_role": stored_false,
            },
        ]
    )
    assert str(frame.table("person")["is_spm_independent_minor_role"].dtype) == dtype

    result = check_spm_composition(frame)

    assert result.status == "FAIL"
    assert result.details["role_source"] == "source_column"
    # Only the 0/False person's unit is offending; the 1/True 16-year-old is an
    # adult by the role, exactly as a True would have been.
    assert [row["spm_unit_id"] for row in result.rows] == [2]
    assert result.rows[0]["member_independence_roles"] == [False]


def test__cli__rejects_a_negative_spm_unit_report_cap(capsys) -> None:
    """argparse refuses the flag rather than quietly repairing it."""
    cli = _load_preflight_cli()

    with pytest.raises(SystemExit) as exit_info:
        cli._parser().parse_args(["--max-reported-spm-units", "-5"])

    assert exit_info.value.code == 2
    assert "must be zero or more" in capsys.readouterr().err


def test__cli__spm_unit_report_cap_help_documents_bands_and_the_hard_cap() -> None:
    cli = _load_preflight_cli()
    action = next(
        action
        for action in cli._parser()._actions
        if action.dest == "max_reported_spm_units"
    )

    assert "age bands" in action.help
    assert str(MAX_REPORTED_SPM_UNITS_HARD_CAP) in action.help


# ---------------------------------------------------------------------------
# New lineage: a release built on a fresh base with no selection source
# ---------------------------------------------------------------------------
#
# ``--new-lineage`` skips only the selection-carryover check, records why, keeps
# that check's base-level refusal (the materialized PUF capital-gains own-tail),
# and runs every other check unchanged on the whole base. The default still
# requires a selection-source manifest, and the two are refused together.

_NEW_LINEAGE_POOL = [
    {
        "hid": 1,
        "syear": 2024,
        "shh": 11,
        "chan": "asec",
        "clone": 0,
        "keogh": 500.0,
        "state_returns": 1.0,
    },
    {
        "hid": 2,
        "syear": 2024,
        "shh": 22,
        "chan": "asec",
        "clone": 0,
        "keogh": 0.0,
        "state_returns": 0.0,
    },
    {
        "hid": 3,
        "syear": 2023,
        "shh": 11,
        "chan": "puf_tax_detail",
        "clone": 1,
        "keogh": 700.0,
        "state_returns": 1.0,
        "tail_donor_id": 9001,
    },
    {
        "hid": 4,
        "syear": 2023,
        "shh": 44,
        "chan": "asec",
        "clone": 0,
        "keogh": 0.0,
        "state_returns": 0.0,
    },
]


def _new_lineage_frame(pool: list[dict[str, object]] | None = None) -> Frame:
    """The pool with an adult age per person, so the SPM check can evaluate."""
    frame = _frame(pool if pool is not None else _NEW_LINEAGE_POOL)
    return _mutate_person_table(
        frame,
        lambda person: person.__setitem__("age", np.full(len(person), 40.0)),
    )


def _whole_pool_selection(pool: list[dict[str, object]]) -> SelectionSource:
    return _selection(
        [(hh["syear"], hh["shh"], hh["chan"], hh["clone"]) for hh in pool]
    )


def _run_synthetic_preflight(
    monkeypatch,
    tmp_path,
    *,
    frame: Frame,
    reference_totals: dict[str, float] | None = None,
    reference_carriers: dict[str, int] | None = None,
    **mode,
):
    """``run_preflight`` over a synthetic base, with every optional input given.

    The base loader and the Ledger target compiler are replaced by fixtures.
    The export check's reference is a current-build record: the base's own,
    as the resolver writes one, unless ``reference_totals`` gives its totals.
    So each of checks 2-5 has what it needs to run.
    """
    from microcosm.build.us_runtime.input_mass_reference import (
        us_input_mass_reference_payload,
    )

    monkeypatch.setattr(
        preflight_module,
        "_load_preflight_base",
        lambda path, *, checks_mode: (frame, None, None),
    )
    spec = TargetSpec(
        name="state_returns_total",
        entity="household",
        value=100.0,
        measure="state_return_count",
        source="synthetic",
    )
    monkeypatch.setattr(
        preflight_module,
        "_load_ledger_target_specs",
        lambda path, *, target_period, ledger_facts_sha256, **kwargs: (spec,),
    )
    record = us_input_mass_reference_payload(
        frame,
        columns=("keogh_distributions",),
        build="populace-us-2024-current",
        filename="microcosm_us_2024.h5",
        sha256="a" * 64,
        vintage="2024",
    )
    if reference_totals is not None:
        record["totals"] = dict(reference_totals)
        record["carriers"] = dict(reference_carriers or {})
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(record))
    return preflight_module.run_preflight(
        base_h5=tmp_path / "base.h5",
        export_input_mass_reference_record=path,
        ledger_facts=tmp_path / "consumer_facts.jsonl",
        probes=(_probe(leaf="keogh_distributions"),),
        engine_input_variables=("keogh_distributions",),
        export_mass_reviewed_exclusions={},
        **mode,
    )


def _line_32_preflight_check(monkeypatch, tmp_path, *, reference_s_corp_income):
    """The preflight's mass check on line 32 totals rounded from an 11/03 export.

    The reference's ``s_corp_income`` total is zero either way; its record's
    carriers say whether a reference record holds an amount, as records that
    cancel do.
    """
    base = _new_lineage_frame()
    monkeypatch.setattr(
        preflight_module,
        "us_input_mass_totals",
        lambda frame, columns=None: {
            "partnership_income": 3.9e11,
            "s_corp_income": 6.6e11,
        },
    )
    measured = preflight_module.us_term_carriers

    def carriers(candidate, reference):
        # The candidate's carriers come from the frame whose totals the check
        # compares, the reference's from the record.
        assert candidate is base
        held = measured(candidate, reference)
        return TermCarriers(
            candidate={**held.candidate, "partnership_income": True},
            reference=held.reference,
        )

    monkeypatch.setattr(preflight_module, "us_term_carriers", carriers)
    report = _run_synthetic_preflight(
        monkeypatch,
        tmp_path,
        frame=base,
        reference_totals={"partnership_income": 8.5e11, "s_corp_income": 0.0},
        reference_carriers={
            "partnership_income": 3,
            "s_corp_income": int(reference_s_corp_income),
        },
        new_lineage=True,
    )
    return next(c for c in report.checks if c.name == "export_mass_parity_risk")


def test__run_preflight__reads_line_32_on_the_reference_terms(
    monkeypatch, tmp_path
) -> None:
    check = _line_32_preflight_check(
        monkeypatch, tmp_path, reference_s_corp_income=False
    )

    assert check.status == "PASS"
    row = next(r for r in check.rows if r["column"] == "partnership_income")
    assert row["pool_mass_at_base_weights"] == pytest.approx(1.05e12)
    assert row["verdict"] == "in_band"
    # The row's mass measures both columns, so the details say so, as the
    # gate's do.
    assert check.details["partnership_income_counts"] == [
        "partnership_income",
        "s_corp_income",
    ]


def test__run_preflight__reads_capital_gains_as_their_sum_on_both_sides(
    monkeypatch, tmp_path
) -> None:
    """The preflight compares long-term gains as long-term plus short-term gains,
    as the gate does (microcosm#2088). Totals from the 5% sample of the build at
    74701b1a3 at base weights and its 1 July 2026 reference."""
    base = _new_lineage_frame()
    long, short = "long_term_capital_gains_before_response", "short_term_capital_gains"
    monkeypatch.setattr(
        preflight_module,
        "us_input_mass_totals",
        lambda frame, columns=None: {long: 1306.2e9, short: -13.6e9},
    )
    report = _run_synthetic_preflight(
        monkeypatch,
        tmp_path,
        frame=base,
        reference_totals={long: 864.4e9, short: 118.1e9},
        reference_carriers={long: 3, short: 3},
        new_lineage=True,
    )
    check = next(c for c in report.checks if c.name == "export_mass_parity_risk")

    row = next(r for r in check.rows if r["column"] == long)
    assert row["pool_mass_at_base_weights"] == pytest.approx(1292.6e9)
    assert row["reference_mass"] == pytest.approx(982.5e9)
    assert row["verdict"] == "in_band"
    # The short-term column is graded only inside the sum, so it has no row
    # of its own (María's ruling of 16 December 2026).
    assert short not in {r["column"] for r in check.rows}
    assert check.details[f"{long}_counts"] == [long, short]


def test__run_preflight__compares_each_line_32_column_against_a_split_reference(
    monkeypatch, tmp_path
) -> None:
    check = _line_32_preflight_check(
        monkeypatch, tmp_path, reference_s_corp_income=True
    )

    # Partnership income is graded alone: its own mass, not both columns'.
    row = next(r for r in check.rows if r["column"] == "partnership_income")
    assert row["pool_mass_at_base_weights"] == pytest.approx(3.9e11)
    assert row["drift"] == pytest.approx(3.9e11 / 8.5e11 - 1.0)
    assert "partnership_income_counts" not in check.details


def test__run_preflight__new_lineage_skips_only_carryover_and_records_why(
    monkeypatch, tmp_path
) -> None:
    report = _run_synthetic_preflight(
        monkeypatch, tmp_path, frame=_new_lineage_frame(), new_lineage=True
    )

    by_name = {check.name: check for check in report.checks}
    assert [check.name for check in report.checks] == [
        "selection_carryover",
        "capital_gains_tail_presence",
        "zero_support_preview",
        "export_mass_parity_risk",
        "smoke_probe_support",
        "spm_composition",
    ]
    carryover = by_name["selection_carryover"]
    assert carryover.status == "SKIPPED"
    assert carryover.details["reason"] == "new_lineage"
    assert "no prior selection to carry over" in carryover.details["explanation"]
    assert "no prior selection to carry over" in carryover.summary
    assert carryover.details["retained_as"]["check"] == "capital_gains_tail_presence"
    # Every other check ran: nothing but the carryover is SKIPPED.
    assert [check.name for check in report.checks if check.status == "SKIPPED"] == [
        "selection_carryover"
    ]
    assert by_name["capital_gains_tail_presence"].status == "PASS"
    assert by_name["capital_gains_tail_presence"].details["base_tail_record_count"] == 1
    # The skip is recorded in the report itself, JSON and human form alike.
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["inputs"]["new_lineage"] is True
    assert payload["inputs"]["graded_population"] == "base_pool"
    assert payload["inputs"]["selection_source_manifest"] is None
    assert payload["checks"][0]["details"]["reason"] == "new_lineage"
    rendered = report.human_table()
    assert "Lineage: NEW (no selection source)" in rendered
    assert "[SKIPPED] selection_carryover" in rendered
    # SKIPPED never drives the exit code; the thin keogh support (2 carriers)
    # is the only verdict above PASS, exactly as in the default run below.
    assert report.exit_code == 2


def test__run_preflight__new_lineage_grades_other_checks_as_a_whole_pool_selection(
    monkeypatch, tmp_path
) -> None:
    """Checks 2-4 in the new mode are the default checks on a whole-pool support.

    A no-selection release calibrates the whole base, so the only difference
    from the default run with a selection naming every household is check 1
    itself (and check 5's graded-scope label).
    """
    new = _run_synthetic_preflight(
        monkeypatch, tmp_path, frame=_new_lineage_frame(), new_lineage=True
    )
    monkeypatch.setattr(
        preflight_module,
        "load_selection_source_from_manifest",
        lambda path: _whole_pool_selection(_NEW_LINEAGE_POOL),
    )
    default = _run_synthetic_preflight(
        monkeypatch,
        tmp_path,
        frame=_new_lineage_frame(),
        selection_source_manifest=tmp_path / "selection.json",
    )

    new_checks = {check.name: check for check in new.checks}
    default_checks = {check.name: check for check in default.checks}
    assert default_checks["selection_carryover"].status == "PASS"
    assert "capital_gains_tail_presence" not in default_checks
    for name in (
        "zero_support_preview",
        "export_mass_parity_risk",
        "smoke_probe_support",
    ):
        assert new_checks[name].to_dict() == default_checks[name].to_dict()
    assert (
        new_checks["spm_composition"].status == default_checks["spm_composition"].status
    )
    assert new_checks["spm_composition"].details["graded_scope"] == "base pool"
    assert new.exit_code == default.exit_code
    # The default report carries no new-lineage marker at all.
    assert "new_lineage" not in default.inputs
    assert "Lineage: NEW" not in default.human_table()


def test__run_preflight__new_lineage_keeps_the_base_tail_refusal(
    monkeypatch, tmp_path
) -> None:
    """Skipping check 1 does not drop its base-level refusal with it."""
    pool = [
        {key: value for key, value in hh.items() if key != "tail_donor_id"}
        for hh in _NEW_LINEAGE_POOL
    ]
    report = _run_synthetic_preflight(
        monkeypatch, tmp_path, frame=_new_lineage_frame(pool), new_lineage=True
    )

    by_name = {check.name: check for check in report.checks}
    assert by_name["selection_carryover"].status == "SKIPPED"
    assert by_name["capital_gains_tail_presence"].status == "FAIL"
    assert "Rebuild the base" in by_name["capital_gains_tail_presence"].failures[0]
    assert report.exit_code == 1


@pytest.mark.parametrize(
    ("mode", "message"),
    (
        ({}, "selection_source_manifest is required"),
        (
            {"new_lineage": True, "selection_source_manifest": "selection.json"},
            "mutually exclusive",
        ),
    ),
)
def test__run_preflight__requires_exactly_one_of_manifest_and_new_lineage(
    monkeypatch, tmp_path, mode, message
) -> None:
    monkeypatch.setattr(
        preflight_module,
        "_load_preflight_base",
        lambda *args, **kwargs: pytest.fail("mode validation reached the base load"),
    )

    with pytest.raises(ValueError, match=message):
        preflight_module.run_preflight(base_h5=tmp_path / "base.h5", **mode)


def test__capital_gains_tail_presence__base_without_tail__fails() -> None:
    result = preflight_module.check_capital_gains_tail_presence(_frame(_POOL))

    assert result.status == "FAIL"
    assert "Rebuild the base" in result.failures[0]


def test__capital_gains_tail_presence__base_with_tail__passes() -> None:
    result = preflight_module.check_capital_gains_tail_presence(_new_lineage_frame())

    assert result.status == "PASS"
    assert result.details["status"] == "retained"
    assert result.details["base_tail_record_count"] == 1


def test__cli__default_still_requires_the_selection_source_manifest(
    monkeypatch, tmp_path, capsys
) -> None:
    cli = _load_preflight_cli()
    monkeypatch.setattr(
        cli,
        "run_preflight",
        lambda **kwargs: pytest.fail("a manifest-less default run reached checks"),
    )

    with pytest.raises(SystemExit) as error:
        cli.main(["--base-h5", str(tmp_path / "base.h5")])

    assert error.value.code == 2
    assert (
        "the following arguments are required: --selection-source-manifest"
        in capsys.readouterr().err
    )


def test__cli__new_lineage_abbreviation_does_not_lift_the_manifest_requirement(
    monkeypatch, tmp_path, capsys
) -> None:
    """Only the literal flag opts in; an argparse prefix of it fails closed."""
    cli = _load_preflight_cli()
    monkeypatch.setattr(
        cli,
        "run_preflight",
        lambda **kwargs: pytest.fail("an abbreviated opt-in reached checks"),
    )

    with pytest.raises(SystemExit) as error:
        cli.main(["--base-h5", str(tmp_path / "base.h5"), "--new-lin"])

    assert error.value.code == 2
    assert "--selection-source-manifest" in capsys.readouterr().err


def test__cli__new_lineage_with_selection_source_manifest_is_refused(
    monkeypatch, tmp_path, capsys
) -> None:
    cli = _load_preflight_cli()
    monkeypatch.setattr(
        cli,
        "run_preflight",
        lambda **kwargs: pytest.fail("both options together reached checks"),
    )

    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--selection-source-manifest",
                str(tmp_path / "selection.json"),
                "--new-lineage",
            ]
        )

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "--new-lineage: not allowed with argument --selection-source-manifest" in (
        stderr
    )


def test__cli__forwards_new_lineage_without_a_manifest(monkeypatch, tmp_path) -> None:
    cli = _load_preflight_cli()
    captured: dict[str, object] = {}

    def fake_run_preflight(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return PreflightReport(checks=())

    monkeypatch.setattr(cli, "run_preflight", fake_run_preflight)

    assert cli.main(["--base-h5", str(tmp_path / "base.h5"), "--new-lineage"]) == 0
    assert captured["new_lineage"] is True
    assert captured["selection_source_manifest"] is None

    manifest = tmp_path / "selection.json"
    assert (
        cli.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--selection-source-manifest",
                str(manifest),
            ]
        )
        == 0
    )
    assert captured["new_lineage"] is False
    assert captured["selection_source_manifest"] == manifest


@pytest.mark.parametrize(
    ("selection_source", "accepted"),
    (
        ({"enabled": False}, True),
        (
            {
                "mode": "frozen_support",
                "n_source": 57240,
                "n_selected": 57240,
                "n_unmapped": 0,
            },
            False,
        ),
        (None, False),
    ),
)
def test__cli__new_lineage_release_manifest_must_record_no_selection_source(
    monkeypatch, tmp_path, selection_source, accepted
) -> None:
    """A release that carried a frozen selection is not a new lineage."""
    cli = _load_preflight_cli()
    release_manifest = tmp_path / "release_manifest.json"
    build: dict[str, object] = {"build_id": "fixture-release"}
    if selection_source is not None:
        build["selection_source"] = selection_source
    release_manifest.write_text(json.dumps({"schema_version": 1, "build": build}))
    reached: list[bool] = []

    def fake_run_preflight(**kwargs):
        reached.append(True)
        return PreflightReport(checks=())

    monkeypatch.setattr(cli, "run_preflight", fake_run_preflight)
    argv = [
        "--base-h5",
        str(tmp_path / "base.h5"),
        "--new-lineage",
        "--release-manifest",
        str(release_manifest),
    ]

    if accepted:
        assert cli.main(argv) == 0
        assert reached == [True]
        return
    with pytest.raises(ValueError, match="not a new lineage"):
        cli.main(argv)
    assert reached == []


def _as_build_folder_release_manifest(path: Path, **details: object) -> dict:
    """Rewrite a tagged release manifest the way the US builders' last step
    does (microcosm#1570): the release and the build as strings, and the
    build object's fields, plus ``details``, at the top level."""
    tagged = json.loads(path.read_text())
    build_details = {
        key: value for key, value in tagged.pop("build").items() if key != "build_id"
    }
    manifest = {
        **tagged,
        "release": "microcosm-us-2024-national",
        "build": "populace-us-2024-fixture",
        **build_details,
        **details,
    }
    path.write_text(json.dumps(manifest))
    return manifest


def test__cli__reads_a_build_folder_release_manifest_at_its_top_level(
    tmp_path,
) -> None:
    """A release manifest in the build-folder layout records the build's
    details at its top level, where ``build`` is the build's ID: the
    base-pool receipt and the selection source are read there."""
    cli = _load_preflight_cli()
    release_manifest = tmp_path / "release_manifest.json"
    _write_gate_failed_release_manifest(release_manifest)
    tagged_base_pool = json.loads(release_manifest.read_text())["build"]["base_pool"]
    manifest = _as_build_folder_release_manifest(
        release_manifest, selection_source={"enabled": False}
    )

    assert cli._load_release_base_pool_receipt(release_manifest) == tagged_base_pool
    assert cli._carried_base_pool_battery(
        manifest["base_pool"], path=release_manifest
    ) == cli._carried_base_pool_battery(tagged_base_pool, path=release_manifest)
    cli._require_release_without_selection_source(release_manifest)

    manifest["selection_source"] = {"mode": "frozen_support", "n_source": 57240}
    release_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not a new lineage"):
        cli._require_release_without_selection_source(release_manifest)

    del manifest["base_pool"]
    release_manifest.write_text(json.dumps(manifest))
    assert cli._load_release_base_pool_receipt(release_manifest) is None


def test__cli__a_release_manifest_without_build_details_is_refused(
    tmp_path,
) -> None:
    """Neither a build object nor a build ID: nothing says how the build
    was made, so the release manifest is refused."""
    cli = _load_preflight_cli()
    release_manifest = tmp_path / "release_manifest.json"
    release_manifest.write_text(json.dumps({"schema_version": 1}))

    with pytest.raises(ValueError, match="no build details"):
        cli._load_release_base_pool_receipt(release_manifest)
    with pytest.raises(ValueError, match="no build details"):
        cli._require_release_without_selection_source(release_manifest)


def test_preflight_counts_are_distinct_from_exit_codes() -> None:
    from microcosm.build.us_runtime.release_gate_preflight import CheckResult

    report = PreflightReport(
        checks=tuple(
            CheckResult(name=name, status=status, summary="")
            for name, status in (
                ("selection_carryover", "PASS"),
                ("zero_support_preview", "PASS"),
                ("export_mass_parity_risk", "AT_RISK"),
                ("smoke_probe_support", "PASS"),
            )
        )
    )
    table = report.human_table()
    assert "Checks: PASS=3, FAIL=0, AT-RISK=1, SKIPPED=0" in table
    assert "Exit codes: FAIL=1, AT-RISK=2, clean=0" in table
    assert report.exit_code == 2


@pytest.mark.parametrize(
    "stage", ["--scf-education-debt", "--cps-educational-attainment"]
)
def test_release_target_options_reach_preflight(stage, monkeypatch, tmp_path):
    from types import SimpleNamespace

    import microcosm.build.us_runtime.fiscal_targets as fiscal

    tool = _load_preflight_cli()
    feed = tmp_path / "facts.jsonl"
    feed.write_text('{"aggregate_fact_key":"ledger.aggregate_fact.v2:abc"}\n')
    crosswalk = tmp_path / "districts.csv"
    default = default_congressional_district_vintage_crosswalk_path()
    crosswalk.write_bytes(default.read_bytes())
    captured = {}

    def compile_targets(facts, **options):
        captured.update(options)
        return SimpleNamespace(specs=())

    monkeypatch.setattr(fiscal, "compile_us_fiscal_target_registry", compile_targets)
    monkeypatch.setattr(
        preflight_module,
        "_load_preflight_base",
        lambda path, *, checks_mode: (_new_lineage_frame(), None, None),
    )
    output = tmp_path / "report.json"
    tool.main(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--new-lineage",
            "--ledger-facts",
            str(feed),
            "--target-period",
            "2025",
            "--congressional-district-vintage-crosswalk",
            str(crosswalk),
            "--no-age-targets",
            "--allow-unaged-dollar-targets",
            stage,
            "--json-out",
            str(output),
        ]
    )
    inputs = json.loads(output.read_text())["inputs"]
    assert inputs["congressional_district_vintage_crosswalk"] == {
        "path": str(crosswalk),
        "sha256": hashlib.sha256(crosswalk.read_bytes()).hexdigest(),
    }
    pd.testing.assert_frame_equal(
        captured.pop("congressional_district_vintage_crosswalk"),
        load_congressional_district_vintage_crosswalk(crosswalk),
    )
    assert captured.pop("target_period") == 2025
    assert captured == inputs["target_options"]
    assert captured == {
        "age_targets": False,
        "allow_unaged_dollar_targets": True,
        "student_loan_targets": stage == "--scf-education-debt",
        "attainment_targets": stage == "--cps-educational-attainment",
    }


def test_preflight_keeps_release_support_exclusions(monkeypatch, tmp_path):
    import microcosm.build.us_runtime.fiscal_targets as fiscal
    from test_support.microcosm_build.us_fiscal_targets import (
        _dynamic_ledger_fact,
        packaged_reference_facts,
    )

    ids = [
        f"hhs_acf_tanf.fy2024.cash_assistance.{state}."
        "basic_assistance_excluding_relative_foster_care_and_adoption_guardianship.all_funds"
        for state in ("ar", "ca")
    ]
    facts = packaged_reference_facts()
    for record, state, fips in zip(ids, ("ar", "ca"), ("05", "06"), strict=True):
        facts.append(
            _dynamic_ledger_fact(
                source_record_id=record,
                source_name="hhs_acf_tanf",
                measure_id="all_funds",
                value=100,
                geography_level="state",
                geography_id=f"0400000US{fips}",
                groupby_value_id=state,
            )
        )
    feed = tmp_path / "facts.jsonl"
    feed.write_text("".join(json.dumps(row) + "\n" for row in facts))
    # This synthetic feed has no IRS pension table.
    monkeypatch.setattr(
        fiscal, "require_national_pension_deduction", lambda specs: None
    )
    specs = preflight_module._load_ledger_target_specs(
        feed,
        target_period=2024,
        ledger_facts_sha256=None,
        congressional_district_vintage_crosswalk=default_congressional_district_vintage_crosswalk_path(),
        target_options=fiscal.USReleaseTargetOptions(
            age_targets=False, allow_unaged_dollar_targets=True
        ),
    )
    compiled = {spec.metadata["ledger_source_record_id"] for spec in specs}
    assert ids[0] not in compiled
    assert ids[1] in compiled
