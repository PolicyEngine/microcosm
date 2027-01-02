"""Unit tests for the CPS ASEC pension source sidecar and public/private split."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.cps_carried import (
    CPS_CARRIED_PERSON_INPUTS,
    TAXABLE_PENSION_FRACTION,
    derive_us_cps_carried_inputs,
)
from microcosm.build.us_runtime.education_assistance_source import (
    ASEC_EDUCATION_ASSISTANCE_ARCHIVES,
    AsecEducationArchive,
)
from microcosm.build.us_runtime.pension_source import (
    ASEC_PENSION_AUDIT_PINS,
    ASEC_PENSION_PUBLIC_CODES,
    AsecPensionAudit,
    fill_asec_pension_source,
    load_asec_pension_sources,
    split_asec_pensions_public_private,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_TAX_DETAIL_CLONE_INDEX,
    PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS,
    _reconcile_puf_pension_components,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.paths import paths_for


def _minimal_us_frame(person: pd.DataFrame) -> Frame:
    n = len(person)
    p = person.copy()
    defaults = {
        "person_id": np.arange(1, n + 1, dtype=np.int64),
        "person_household_id": np.ones(n, dtype=np.int64),
        "person_tax_unit_id": np.ones(n, dtype=np.int64),
        "person_spm_unit_id": np.ones(n, dtype=np.int64),
        "person_family_id": np.ones(n, dtype=np.int64),
        "person_marital_unit_id": np.ones(n, dtype=np.int64),
        "A_AGE": np.full(n, 68, dtype=np.int64),
        "A_SEX": np.ones(n, dtype=np.int64),
        "SPM_SNAPSUB": np.zeros(n, dtype=np.float64),
        "PAW_VAL": np.zeros(n, dtype=np.float64),
        "WICYN": np.full(n, 2, dtype=np.int64),
        "OI_VAL": np.zeros(n, dtype=np.float64),
        "OI_OFF": np.zeros(n, dtype=np.int64),
    }
    for col, val in defaults.items():
        if col not in p.columns:
            p[col] = val
    household = pd.DataFrame({"household_id": [1]})
    tax_unit = pd.DataFrame({"tax_unit_id": [1]})
    spm_unit = pd.DataFrame({"spm_unit_id": [1]})
    family = pd.DataFrame({"family_id": [1]})
    marital_unit = pd.DataFrame({"marital_unit_id": [1]})
    return Frame(
        {
            "person": p,
            "household": household,
            "tax_unit": tax_unit,
            "spm_unit": spm_unit,
            "family": family,
            "marital_unit": marital_unit,
        },
        US_SCHEMA,
        {"household": Weights(np.array([100.0]), WeightKind.DESIGN)},
    )


def _synthetic_pension_sidecar(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.attrs["source_audit"] = {2024: {"rows": len(df)}}
    return df


def test_split_exact_public_private_with_pen_vals() -> None:
    person = pd.DataFrame(
        {
            # 1: private company only (code 1) + annuity
            # 2: state government public only (code 4)
            # 3: mixed federal (code 3) + company (code 1)
            # 4: military (code 6) + Railroad Retirement (code 7)
            "PNSN_VAL": [20_000.0, 30_000.0, 50_000.0, 40_000.0],
            "ANN_VAL": [5_000.0, 0.0, 2_000.0, 0.0],
            "PEN_SC1": [1, 4, 3, 6],
            "PEN_SC2": [0, 0, 1, 7],
            "PEN_VAL1": [20_000.0, 30_000.0, 35_000.0, 25_000.0],
            "PEN_VAL2": [0.0, 0.0, 15_000.0, 15_000.0],
        }
    )
    private, public = split_asec_pensions_public_private(person)
    np.testing.assert_allclose(private, [25_000.0, 0.0, 17_000.0, 0.0])
    np.testing.assert_allclose(public, [0.0, 30_000.0, 35_000.0, 40_000.0])


def test_split_unambiguous_codes_without_pen_vals() -> None:
    person = pd.DataFrame(
        {
            "PNSN_VAL": [10_000.0, 25_000.0, 15_000.0],
            "ANN_VAL": [1_000.0, 500.0, 0.0],
            "PEN_SC1": [1, 4, 3],
            "PEN_SC2": [2, 0, 6],  # both private; single public; both public
        }
    )
    private, public = split_asec_pensions_public_private(person)
    np.testing.assert_allclose(private, [11_000.0, 500.0, 0.0])
    np.testing.assert_allclose(public, [0.0, 25_000.0, 15_000.0])


def test_split_mixed_codes_without_pen_vals_or_sidecar_fails_closed() -> None:
    person = pd.DataFrame(
        {
            "PNSN_VAL": [50_000.0],
            "ANN_VAL": [0.0],
            "PEN_SC1": [3],  # public (federal)
            "PEN_SC2": [1],  # private (company)
        }
    )
    with pytest.raises(ValueError, match="mixed public\\+private"):
        split_asec_pensions_public_private(person)


def test_split_mixed_codes_with_sidecar_succeeds() -> None:
    perid = "0000000000000000000001"
    person = pd.DataFrame(
        {
            "source_year": [2024],
            "PERIDNUM": [perid],
            "PH_SEQ": [10],
            "P_SEQ": [1],
            "A_LINENO": [1],
            "PNSN_VAL": [50_000.0],
            "ANN_VAL": [1_000.0],
            "PEN_SC1": [3],
            "PEN_SC2": [1],
        }
    )
    sidecar = _synthetic_pension_sidecar(
        [
            {
                "source_year": 2024,
                "PH_SEQ": 10,
                "P_SEQ": 1,
                "A_LINENO": 1,
                "PERIDNUM": perid,
                "PNSN_VAL": 50_000.0,
                "PEN_SC1": 3,
                "PEN_SC2": 1,
                "PEN_VAL1": 32_000.0,
                "PEN_VAL2": 18_000.0,
            }
        ]
    )
    private, public = split_asec_pensions_public_private(person, pension_source=sidecar)
    np.testing.assert_allclose(private, [19_000.0])
    np.testing.assert_allclose(public, [32_000.0])


def test_derive_us_cps_carried_populates_all_four_pension_leaves() -> None:
    assert "taxable_public_pension_income" in CPS_CARRIED_PERSON_INPUTS
    assert "tax_exempt_public_pension_income" in CPS_CARRIED_PERSON_INPUTS
    person = pd.DataFrame(
        {
            "PNSN_VAL": [10_000.0, 20_000.0],
            "ANN_VAL": [1_000.0, 0.0],
            "PEN_SC1": [1, 4],
            "PEN_SC2": [0, 0],
            "PEN_VAL1": [10_000.0, 20_000.0],
            "PEN_VAL2": [0.0, 0.0],
        }
    )
    derived = derive_us_cps_carried_inputs(_minimal_us_frame(person)).table("person")
    np.testing.assert_allclose(
        derived["taxable_private_pension_income"],
        [11_000.0 * TAXABLE_PENSION_FRACTION, 0.0],
    )
    np.testing.assert_allclose(
        derived["tax_exempt_private_pension_income"],
        [11_000.0 * (1.0 - TAXABLE_PENSION_FRACTION), 0.0],
    )
    np.testing.assert_allclose(
        derived["taxable_public_pension_income"],
        [0.0, 20_000.0 * TAXABLE_PENSION_FRACTION],
    )
    np.testing.assert_allclose(
        derived["tax_exempt_public_pension_income"],
        [0.0, 20_000.0 * (1.0 - TAXABLE_PENSION_FRACTION)],
    )


def test_fill_asec_pension_source_rejects_identity_mismatch() -> None:
    perid = "0000000000000000000002"
    person = pd.DataFrame(
        {
            "source_year": [2024],
            "PERIDNUM": [perid],
            "PH_SEQ": [10],
            "PNSN_VAL": [10_000.0],
            "PEN_SC1": [4],
            "PEN_SC2": [0],
        }
    )
    bad_sidecar = _synthetic_pension_sidecar(
        [
            {
                "source_year": 2024,
                "PH_SEQ": 10,
                "P_SEQ": 1,
                "A_LINENO": 1,
                "PERIDNUM": perid,
                "PNSN_VAL": 10_000.0,
                "PEN_SC1": 1,  # mismatch vs frame PEN_SC1=4
                "PEN_SC2": 0,
                "PEN_VAL1": 10_000.0,
                "PEN_VAL2": 0.0,
            }
        ]
    )
    with pytest.raises(ValueError, match="redundant identity mismatch"):
        fill_asec_pension_source(person, bad_sidecar)


def test_load_asec_pension_sources_validates_pinned_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_text = (
        b"PH_SEQ,P_SEQ,A_LINENO,PERIDNUM,A_FNLWGT,PNSN_VAL,PEN_SC1,PEN_SC2,PEN_VAL1,PEN_VAL2\n"
        b"1,1,1,0000000000000000000001,100.0,20000,1,0,20000,0\n"
        b"2,1,1,0000000000000000000002,100.0,35000,4,1,25000,10000\n"
    )
    zip_path = tmp_path / "asecpub_test.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pppub_test.csv", csv_text)
        crc = f"{zf.getinfo('pppub_test.csv').CRC:08x}"
    archive_pin = AsecEducationArchive(
        survey_year=2099,
        income_year=2098,
        zip_url="https://example.invalid/test.zip",
        zip_size_bytes=zip_path.stat().st_size,
        zip_sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),
        member="pppub_test.csv",
        member_size_bytes=len(csv_text),
        member_crc32=crc,
        member_sha256=hashlib.sha256(csv_text).hexdigest(),
        rows=2,
        positive_rows=0,
        weighted_positive_share=0.0,
        weighted_total=0.0,
    )
    audit_pin = AsecPensionAudit(
        income_year=2098,
        rows=2,
        pnsn_positive_rows=2,
        val2_positive_rows=1,
        public_positive_rows=1,
        private_positive_rows=2,
        sum_val1=45_000,
        sum_val2=10_000,
    )
    monkeypatch.setitem(ASEC_EDUCATION_ASSISTANCE_ARCHIVES, 2098, archive_pin)
    monkeypatch.setitem(ASEC_PENSION_AUDIT_PINS, 2098, audit_pin)
    loaded = load_asec_pension_sources({2098: zip_path}, income_years=(2098,))
    assert len(loaded) == 2
    assert loaded["PEN_VAL1"].tolist() == [20_000.0, 25_000.0]
    assert loaded["PEN_VAL2"].tolist() == [0.0, 10_000.0]
    assert ASEC_PENSION_PUBLIC_CODES == frozenset({3, 4, 5, 6, 7})


def test_reconcile_puf_pension_components_preserves_asec_shares_and_total() -> None:
    predictions = pd.DataFrame(
        {
            "taxable_private_pension_income": [40_000.0, 60_000.0, 20_000.0],
            "taxable_public_pension_income": [0.0, 0.0, 0.0],
        }
    )
    person = pd.DataFrame(
        {
            "person_tax_unit_id": [101, 102, 103],
            "person_support_clone_index": [
                PUF_TAX_DETAIL_CLONE_INDEX,
                PUF_TAX_DETAIL_CLONE_INDEX,
                PUF_TAX_DETAIL_CLONE_INDEX,
            ],
            # TU 101: 25% private / 75% public; TU 102: 100% public; TU 103: 0 basis -> aggregate fallback (10k/50k = 20% priv, 80% pub)
            "taxable_private_pension_income": [10_000.0, 0.0, 0.0],
            "taxable_public_pension_income": [30_000.0, 10_000.0, 0.0],
        }
    )
    _reconcile_puf_pension_components(
        predictions,
        person,
        person_clone_index="person_support_clone_index",
        tax_unit_ids=np.array([101, 102, 103]),
        requested_components=PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS,
    )
    np.testing.assert_allclose(
        predictions["taxable_private_pension_income"], [10_000.0, 0.0, 4_000.0]
    )
    np.testing.assert_allclose(
        predictions["taxable_public_pension_income"], [30_000.0, 60_000.0, 16_000.0]
    )


def test_reconcile_puf_pension_components_uses_weighted_fallback_share() -> None:
    predictions = pd.DataFrame(
        {
            "taxable_private_pension_income": [20_000.0, 20_000.0, 100_000.0],
            "taxable_public_pension_income": [0.0, 0.0, 0.0],
        }
    )
    person = pd.DataFrame(
        {
            "person_tax_unit_id": [101, 102, 103],
            "person_support_clone_index": [
                PUF_TAX_DETAIL_CLONE_INDEX,
                PUF_TAX_DETAIL_CLONE_INDEX,
                PUF_TAX_DETAIL_CLONE_INDEX,
            ],
            # Unweighted: 50% private / 50% public.
            # Weighted (weights 1 and 3): 10k / (10k + 30k) = 25% private, 75% public.
            "taxable_private_pension_income": [10_000.0, 0.0, 0.0],
            "taxable_public_pension_income": [0.0, 10_000.0, 0.0],
        }
    )
    _reconcile_puf_pension_components(
        predictions,
        person,
        person_clone_index="person_support_clone_index",
        tax_unit_ids=np.array([101, 102, 103]),
        requested_components=PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS,
        person_weights=np.array([1.0, 3.0, 2.0]),
    )
    np.testing.assert_allclose(
        predictions["taxable_private_pension_income"], [20_000.0, 0.0, 25_000.0]
    )
    np.testing.assert_allclose(
        predictions["taxable_public_pension_income"], [0.0, 20_000.0, 75_000.0]
    )


def test_us_input_mass_gate_aggregates_public_and_private_pensions_against_pre_split_reference() -> (
    None
):
    from microcosm.build.us_runtime.input_mass import (
        US_TAX_EXEMPT_PENSION_COLUMNS,
        US_TAXABLE_PENSION_COLUMNS,
        us_input_mass_parity_gate,
        us_input_mass_totals,
        us_line_32_carriers,
    )
    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    def _pension_frame(
        *,
        taxable_priv: list[float],
        taxable_pub: list[float] | None,
        exempt_priv: list[float],
        exempt_pub: list[float] | None,
    ) -> Frame:
        ids = np.arange(1, len(taxable_priv) + 1, dtype=np.int64)
        person: dict[str, object] = {"person_id": ids}
        for entity in US_SCHEMA.group_entities:
            person[US_SCHEMA.membership_column(entity)] = ids
        person["taxable_private_pension_income"] = np.asarray(
            taxable_priv, dtype=np.float64
        )
        if taxable_pub is not None:
            person["taxable_public_pension_income"] = np.asarray(
                taxable_pub, dtype=np.float64
            )
        person["tax_exempt_private_pension_income"] = np.asarray(
            exempt_priv, dtype=np.float64
        )
        if exempt_pub is not None:
            person["tax_exempt_public_pension_income"] = np.asarray(
                exempt_pub, dtype=np.float64
            )
        tables = {"person": pd.DataFrame(person)}
        for entity in US_SCHEMA.group_entities:
            tables[entity] = pd.DataFrame({US_SCHEMA.id_column(entity): ids})
        weights = Weights(np.ones(len(ids), dtype=np.float64), WeightKind.DESIGN)
        return Frame(tables, US_SCHEMA, {"household": weights})

    # Pre-#1068 reference holds all $100B taxable / $10B tax-exempt in private leaves.
    pre_split_ref = _pension_frame(
        taxable_priv=[100e9],
        taxable_pub=None,
        exempt_priv=[10e9],
        exempt_pub=None,
    )
    # Post-#1068 candidate splits 42% private / 58% public (private alone drops -58%).
    post_split = _pension_frame(
        taxable_priv=[42e9],
        taxable_pub=[58e9],
        exempt_priv=[4.2e9],
        exempt_pub=[5.8e9],
    )
    gate = us_input_mass_parity_gate(
        us_input_mass_totals(post_split),
        us_input_mass_totals(pre_split_ref),
        carriers=us_line_32_carriers(post_split, pre_split_ref),
        relative_tolerance=0.5,
        minimum_reference_total=1e9,
    )
    assert gate.passed, gate.failures
    assert gate.details["taxable_private_pension_income_counts"] == list(
        US_TAXABLE_PENSION_COLUMNS
    )
    assert gate.details["tax_exempt_private_pension_income_counts"] == list(
        US_TAX_EXEMPT_PENSION_COLUMNS
    )

    # Once the reference carries public pensions, each leaf is compared individually.
    split_ref = _pension_frame(
        taxable_priv=[80e9],
        taxable_pub=[20e9],
        exempt_priv=[8e9],
        exempt_pub=[2e9],
    )
    split_gate = us_input_mass_parity_gate(
        us_input_mass_totals(post_split),
        us_input_mass_totals(split_ref),
        carriers=us_line_32_carriers(post_split, split_ref),
        relative_tolerance=0.5,
        minimum_reference_total=1e9,
    )
    assert not split_gate.passed
    assert "taxable_private_pension_income_counts" not in split_gate.details

    # Losing private pensions entirely is refused even if public pensions match total mass.
    lost_private = _pension_frame(
        taxable_priv=[0.0],
        taxable_pub=[100e9],
        exempt_priv=[0.0],
        exempt_pub=[10e9],
    )
    lost_gate = us_input_mass_parity_gate(
        us_input_mass_totals(lost_private),
        us_input_mass_totals(pre_split_ref),
        carriers=us_line_32_carriers(lost_private, pre_split_ref),
        relative_tolerance=0.5,
        minimum_reference_total=1e9,
    )
    assert not lost_gate.passed


def test_derive_us_cps_carried_migrates_pre_split_leaves_without_double_counting() -> (
    None
):
    person = pd.DataFrame(
        {
            "PNSN_VAL": [20_000.0, 10_000.0],
            "ANN_VAL": [0.0, 0.0],
            "PEN_SC1": [4, 1],  # state-government public; company private
            "PEN_SC2": [0, 0],
            "taxable_private_pension_income": [
                20_000.0 * TAXABLE_PENSION_FRACTION,
                10_000.0 * TAXABLE_PENSION_FRACTION,
            ],
            "tax_exempt_private_pension_income": [
                20_000.0 * (1.0 - TAXABLE_PENSION_FRACTION),
                10_000.0 * (1.0 - TAXABLE_PENSION_FRACTION),
            ],
        }
    )
    derived = derive_us_cps_carried_inputs(_minimal_us_frame(person)).table("person")
    total = (
        derived["taxable_private_pension_income"]
        + derived["tax_exempt_private_pension_income"]
        + derived["taxable_public_pension_income"]
        + derived["tax_exempt_public_pension_income"]
    )
    np.testing.assert_allclose(total, [20_000.0, 10_000.0])
    np.testing.assert_allclose(
        derived["taxable_private_pension_income"],
        [0.0, 10_000.0 * TAXABLE_PENSION_FRACTION],
    )
    np.testing.assert_allclose(
        derived["taxable_public_pension_income"],
        [20_000.0 * TAXABLE_PENSION_FRACTION, 0.0],
    )

    # Complete split frame is idempotent on re-entry.
    reentered = derive_us_cps_carried_inputs(_minimal_us_frame(derived)).table("person")
    for col in (
        "taxable_private_pension_income",
        "tax_exempt_private_pension_income",
        "taxable_public_pension_income",
        "tax_exempt_public_pension_income",
    ):
        np.testing.assert_allclose(reentered[col], derived[col])


def test_derive_us_cps_carried_rejects_partial_pension_leaves_without_raw_source() -> (
    None
):
    person = pd.DataFrame(
        {
            "taxable_private_pension_income": [11_800.0],
            "tax_exempt_private_pension_income": [8_200.0],
        }
    )
    with pytest.raises(ValueError, match="Incompatible partial pension leaves"):
        derive_us_cps_carried_inputs(_minimal_us_frame(person))

    # ANN_VAL alone is not a complete raw pension basis and must not zero out
    # pre-split private pension leaves.
    annuity_only = person.assign(ANN_VAL=[0.0])
    with pytest.raises(ValueError, match="Incompatible partial pension leaves"):
        derive_us_cps_carried_inputs(_minimal_us_frame(annuity_only))

    # Missing/NaN raw pension columns must likewise refuse rather than zero out
    # pre-split private pension leaves.
    nan_pnsn = person.assign(PNSN_VAL=[np.nan])
    with pytest.raises(ValueError, match="Incompatible partial pension leaves"):
        derive_us_cps_carried_inputs(_minimal_us_frame(nan_pnsn))

    nan_pen_vals = person.assign(PEN_VAL1=[np.nan], PEN_VAL2=[np.nan])
    with pytest.raises(ValueError, match="Incompatible partial pension leaves"):
        derive_us_cps_carried_inputs(_minimal_us_frame(nan_pen_vals))

    nat_pnsn = person.assign(PNSN_VAL=[pd.NaT])
    with pytest.raises(ValueError, match="Incompatible partial pension leaves"):
        derive_us_cps_carried_inputs(_minimal_us_frame(nat_pnsn))


def test_split_with_empty_sidecar_allows_unambiguous_and_rejects_mixed() -> None:
    empty_sidecar = pd.DataFrame()
    unambiguous = pd.DataFrame(
        {
            "PNSN_VAL": [20_000.0],
            "ANN_VAL": [0.0],
            "PEN_SC1": [4],  # state-government public
            "PEN_SC2": [0],
        }
    )
    private, public = split_asec_pensions_public_private(
        unambiguous, pension_source=empty_sidecar
    )
    np.testing.assert_allclose(private, [0.0])
    np.testing.assert_allclose(public, [20_000.0])

    mixed = pd.DataFrame(
        {
            "PNSN_VAL": [50_000.0],
            "ANN_VAL": [0.0],
            "PEN_SC1": [3],
            "PEN_SC2": [1],
        }
    )
    with pytest.raises(ValueError, match="mixed public\\+private"):
        split_asec_pensions_public_private(mixed, pension_source=empty_sidecar)


def test_split_with_pen_vals_requires_both_source_code_columns() -> None:
    person = pd.DataFrame(
        {
            "PNSN_VAL": [30_000.0],
            "PEN_SC1": [4],
            "PEN_VAL1": [20_000.0],
            "PEN_VAL2": [10_000.0],
        }
    )
    with pytest.raises(ValueError, match="without both PEN_SC1 and PEN_SC2"):
        split_asec_pensions_public_private(person)


def test_split_rejects_invalid_source_codes_and_large_total_dollar_mismatch() -> None:
    bad_code = pd.DataFrame(
        {
            "PNSN_VAL": [20_000.0],
            "PEN_SC1": [9],
            "PEN_SC2": [0],
            "PEN_VAL1": [20_000.0],
            "PEN_VAL2": [0.0],
        }
    )
    with pytest.raises(ValueError, match="invalid PEN_SC1"):
        split_asec_pensions_public_private(bad_code)

    one_dollar_mismatch = pd.DataFrame(
        {
            "PNSN_VAL": [200_001.0],
            "PEN_SC1": [4],
            "PEN_SC2": [0],
            "PEN_VAL1": [200_000.0],
            "PEN_VAL2": [0.0],
        }
    )
    with pytest.raises(ValueError, match="must equal PNSN_VAL"):
        split_asec_pensions_public_private(one_dollar_mismatch)

    complex_code = pd.DataFrame(
        {
            "PNSN_VAL": [20_000.0],
            "PEN_SC1": [4 + 1j],
            "PEN_SC2": [0],
            "PEN_VAL1": [20_000.0],
            "PEN_VAL2": [0.0],
        }
    )
    with pytest.raises(ValueError, match="non-integer PEN_SC1"):
        split_asec_pensions_public_private(complex_code)

    # Sidecar path must also reject complex/bool source codes before conversion.
    perid = "0000000000000000000009"
    person_without_codes = pd.DataFrame(
        {
            "source_year": [2024],
            "PERIDNUM": [perid],
            "PH_SEQ": [10],
            "P_SEQ": [1],
            "A_LINENO": [1],
            "PNSN_VAL": [20_000.0],
        }
    )
    bad_sidecar = _synthetic_pension_sidecar(
        [
            {
                "source_year": 2024,
                "PH_SEQ": 10,
                "P_SEQ": 1,
                "A_LINENO": 1,
                "PERIDNUM": perid,
                "PNSN_VAL": 20_000.0,
                "PEN_SC1": 4 + 1j,
                "PEN_SC2": 0,
                "PEN_VAL1": 20_000.0,
                "PEN_VAL2": 0.0,
            }
        ]
    )
    with pytest.raises(ValueError, match="non-integer PEN_SC1"):
        fill_asec_pension_source(person_without_codes, bad_sidecar)

    # Also when PEN_SC1/PEN_SC2 already exist on person, sidecar validation runs
    # before identity comparison without emitting ComplexWarning.
    person_with_codes = person_without_codes.assign(PEN_SC1=[4], PEN_SC2=[0])
    with pytest.raises(ValueError, match="non-integer PEN_SC1"):
        fill_asec_pension_source(person_with_codes, bad_sidecar)


def test_federal_subset_preserves_original_pension_bytes() -> None:
    # Each source appears in both positions, including mixed public sources,
    # mixed public/private pensions, and a double federal pension.
    first = np.array([3, 4, 5, 6, 7, 1, 3, 3])
    second = np.array([4, 3, 6, 7, 5, 3, 1, 3])
    val1 = np.arange(101.0, 109.0)
    val2 = np.arange(301.0, 309.0)
    annuity = np.arange(8.0)
    raw = pd.DataFrame(
        dict(
            PEN_SC1=first,
            PEN_SC2=second,
            PEN_VAL1=val1,
            PEN_VAL2=val2,
            PNSN_VAL=val1 + val2,
            ANN_VAL=annuity,
        )
    )
    result = derive_us_cps_carried_inputs(_minimal_us_frame(raw)).table("person")
    # Reproduce the pre-2173 formulas independently, including addition order.
    pub1 = np.isin(first, [3, 4, 5, 6, 7])
    pub2 = np.isin(second, [3, 4, 5, 6, 7])
    public = np.where(pub1, val1, 0.0) + np.where(pub2, val2, 0.0)
    private = np.where(~pub1, val1, 0.0) + np.where(~pub2, val2, 0.0) + annuity
    for source, gross in (("public", public), ("private", private)):
        for kind, fraction in (
            ("taxable", TAXABLE_PENSION_FRACTION),
            ("tax_exempt", 1 - TAXABLE_PENSION_FRACTION),
        ):
            column = f"{kind}_{source}_pension_income"
            assert result[column].to_numpy().tobytes() == (gross * fraction).tobytes()

    leaf = "taxable_federal_pension_income"
    assert leaf in CPS_CARRIED_PERSON_INPUTS
    assert {
        "csrs_retirement_pay",
        "military_retirement_pay",
        "railroad_benefits",
    }.isdisjoint(result.columns)
    expected = np.array([101, 302, 0, 0, 0, 306, 107, 416]) * TAXABLE_PENSION_FRACTION
    np.testing.assert_array_equal(result[leaf], expected)
    # A four-leaf checkpoint needs only the new subset on re-entry.
    legacy = result.drop(columns=leaf)
    restored = derive_us_cps_carried_inputs(_minimal_us_frame(legacy)).table("person")
    np.testing.assert_array_equal(restored[leaf], expected)
    pd.testing.assert_frame_equal(restored[legacy.columns], legacy, check_exact=True)


def test_mixed_public_sources_require_dollars_for_federal_subset() -> None:
    raw = pd.DataFrame({"PEN_SC1": [4], "PEN_SC2": [3], "PNSN_VAL": [1000.0]})
    incomplete = raw.assign(PEN_VAL1=1000.0, PEN_VAL2=np.nan)
    blank = raw.assign(PEN_VAL1=1000.0, PEN_VAL2="")
    for frame in (raw, incomplete, blank):
        with pytest.raises(ValueError, match="PEN_VAL1/PEN_VAL2"):
            derive_us_cps_carried_inputs(_minimal_us_frame(frame))


def test_missing_private_slot_keeps_federal_equal_to_public() -> None:
    raw = pd.DataFrame(
        {
            "PEN_SC1": [3, 3],
            "PEN_SC2": [1, 4],
            "PNSN_VAL": [100.0, 0.0],
            "PEN_VAL1": [100.0, np.nan],
            "PEN_VAL2": [np.nan, np.nan],
        }
    )
    person = derive_us_cps_carried_inputs(_minimal_us_frame(raw)).table("person")
    np.testing.assert_array_equal(person["taxable_public_pension_income"], [59, 0])
    np.testing.assert_array_equal(person["taxable_federal_pension_income"], [59, 0])


def test_reentry_uses_existing_public_when_only_federal_is_public() -> None:
    legacy = pd.DataFrame(
        {
            "PEN_SC1": [3, 3, 1, 0, 4, np.nan],
            "PEN_SC2": [1, 0, 3, 3, 5, np.nan],
            "taxable_public_pension_income": [101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
            "tax_exempt_public_pension_income": 20.0,
            "taxable_private_pension_income": 30.0,
            "tax_exempt_private_pension_income": 40.0,
        }
    )
    for frame in (legacy, legacy.assign(PNSN_VAL=1000.0)):
        result = derive_us_cps_carried_inputs(_minimal_us_frame(frame)).table("person")
        pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)
        np.testing.assert_array_equal(
            result["taxable_federal_pension_income"], [101, 102, 103, 104, 0, 0]
        )
    no_codes = legacy.drop(columns=["PEN_SC1", "PEN_SC2"])
    result = derive_us_cps_carried_inputs(_minimal_us_frame(no_codes)).table("person")
    np.testing.assert_array_equal(result["taxable_federal_pension_income"], np.zeros(6))
    for bad_code in ("bad", 9):
        invalid = legacy.assign(PEN_SC1=bad_code)
        with pytest.raises(ValueError, match="invalid PEN_SC1"):
            derive_us_cps_carried_inputs(_minimal_us_frame(invalid))


def test_reentry_with_another_public_source_requires_slot_dollars() -> None:
    legacy = pd.DataFrame(
        {
            "source_year": [2024],
            "PERIDNUM": ["1".zfill(22)],
            "PEN_SC1": [3],
            "PEN_SC2": [4],
            "taxable_public_pension_income": [590.0],
            "tax_exempt_public_pension_income": [410.0],
            "taxable_private_pension_income": [0.0],
            "tax_exempt_private_pension_income": [0.0],
        }
    )
    empty = legacy.assign(PEN_VAL1=np.nan, PEN_VAL2=np.nan)
    for frame in (legacy, empty):
        with pytest.raises(ValueError, match="PEN_VAL1/PEN_VAL2 or pension_source"):
            derive_us_cps_carried_inputs(_minimal_us_frame(frame))

    measured = legacy.assign(PEN_VAL1=400.0, PEN_VAL2=600.0)
    sidecar = measured.assign(PH_SEQ=1, P_SEQ=1, A_LINENO=1, PNSN_VAL=1000.0)
    for frame, source in ((measured, None), (legacy, sidecar), (empty, sidecar)):
        result = derive_us_cps_carried_inputs(
            _minimal_us_frame(frame), pension_source=source
        ).table("person")
        pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)
        assert result["taxable_federal_pension_income"].item() == 236.0


def test_federal_subset_uses_the_same_restored_slots() -> None:
    raw = pd.DataFrame(
        {
            "source_year": [2024],
            "PERIDNUM": ["1".zfill(22)],
            "PEN_SC1": [3],
            "PEN_SC2": [4],
            "PNSN_VAL": [1000.0],
        }
    )
    sidecar = raw.assign(PH_SEQ=1, P_SEQ=1, A_LINENO=1, PEN_VAL1=400.0, PEN_VAL2=600.0)
    person = derive_us_cps_carried_inputs(
        _minimal_us_frame(raw), pension_source=sidecar
    ).table("person")
    assert person["taxable_federal_pension_income"].item() == 236.0
    assert person["taxable_public_pension_income"].item() == 590.0


def test_unambiguous_federal_sources_and_missing_codes() -> None:
    raw = pd.DataFrame(
        {
            "PEN_SC1": [3, 3, 4, 3],
            "PEN_SC2": [0, 3, 5, 4],
            "PNSN_VAL": [100, 200, 300, 0],
        }
    )
    person = derive_us_cps_carried_inputs(_minimal_us_frame(raw)).table("person")
    np.testing.assert_array_equal(
        person["taxable_federal_pension_income"], [59, 118, 0, 0]
    )
    minimal = _minimal_us_frame(raw[["PNSN_VAL"]])
    person = derive_us_cps_carried_inputs(minimal).table("person")
    np.testing.assert_array_equal(person["taxable_federal_pension_income"], np.zeros(4))


def test_split_rejects_public_second_slot_without_first_code_or_dollars() -> None:
    raw = pd.DataFrame({"PEN_SC2": [3], "PNSN_VAL": [100]})
    for person in (raw, raw.assign(PEN_SC1=0)):
        with pytest.raises(ValueError, match=r"mixed public\+private"):
            split_asec_pensions_public_private(person)
        with pytest.raises(ValueError, match=r"mixed public\+private"):
            derive_us_cps_carried_inputs(_minimal_us_frame(person))


def test_federal_pension_is_excluded_from_income_and_predictors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from microcosm.build.us_runtime import (
        acs_transfer,
        housing_inputs,
        input_mass,
        puf_support,
        scf_auto_loans,
        scf_education_debt,
        scf_wealth,
        sipp_financial_assets,
    )

    leaf = "taxable_federal_pension_income"
    for columns in (
        *acs_transfer._DONOR_COMBINED_COMPONENTS.values(),
        acs_transfer.ACS_PERSON_TRANSFER_PREDICTORS,
        acs_transfer.ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS,
        acs_transfer.ACS_GROUP_TRANSFER_PREDICTORS,
        housing_inputs.US_HOUSING_REQUIRED_PERSON_SOURCE_COLUMNS,
        *input_mass.US_PENSION_SPLIT_PAIRS,
        puf_support.PUF_TAX_DETAIL_DEFAULT_PREDICTORS,
        puf_support.PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS,
        scf_auto_loans._RECIPIENT_SS_PENSION_COLUMNS,
        scf_education_debt._RECIPIENT_HOUSEHOLD_INCOME_COLUMNS,
        scf_education_debt._RECIPIENT_SS_PENSION_COLUMNS,
        scf_wealth._RECIPIENT_SS_PENSION_COLUMNS,
        sipp_financial_assets._RECIPIENT_PENSION_COLUMNS,
    ):
        assert leaf not in columns

    monkeypatch.syspath_prepend(str(paths_for("microcosm-build").repository / "tools"))
    import us_acs_local_county_surface as county

    person = pd.DataFrame(
        {
            "is_household_head": [True],
            "age": [67],
            "is_female": [False],
            "social_security_retirement": [0.0],
            **{column: [0.0] for column in county.EARNINGS_COLUMNS},
            "taxable_public_pension_income": [800.0],
            leaf: [200.0],
        }
    )
    frame = _minimal_us_frame(person)
    frame = frame.replace_tables(
        household=frame.table("household").assign(
            state_fips=18, tenure_type="RENTED", household_spine=county.DONOR_SPINE
        )
    )
    heads, _, _ = housing_inputs._recipient_head_features(frame)
    assert heads["pension_income"].item() == 800.0
    puf_support._add_predictor_aliases(person, ("taxable_pension_income",))
    assert person["taxable_pension_income"].item() == 800.0
    measures, _ = county.household_validation_measures(frame)
    assert measures["household_income_approx"].item() == 800.0
