"""SIPP/SCF-blended financial assets and SCF-anchored household net worth.

Without this stage the published dataset stores none of the liquid-asset
input columns SSI's resource test reads, so each silently takes the
engine's 0 default: ``bank_account_assets``, ``stock_assets``, and
``bond_assets`` are absent, ``ssi_countable_resources`` (which sums exactly
these three per ``gov.ssa.ssi.eligibility.resources.countable``) computes 0
for every record, ``meets_ssi_resource_test`` is universally true, and every
SSI resource-limit reform silently scores $0. That is the failure of
microcosm issues #356/#368 (the dropped-column counterpart of #278's zeroed
input bases).

The three person columns are the SSI countable-resource leaves in
PolicyEngine-US (``bank_account_assets`` / ``stock_assets`` / ``bond_assets``).
Microcosm issue #374 restores the retired enhanced-CPS source blend: each
recipient household makes one seeded 50/50 source draw, then receives its full
three-leaf vector from either the Federal Reserve Survey of Consumer Finances
2022 or Census SIPP 2023. Leaves are never mixed within a household. SIPP
restores the realistic low liquid-asset mass absent from the SCF-only stage.

The SCF side uses the public summary extract (``rscfp2022.dta``) and the
regime-gated weighted QRF (``microcosm.fit.QRF``). Its targets follow archived
commit ``42ed5d45`` (``utils/asset_imputation.py``) with certificates of deposit
and savings bonds added.

- ``bank_account_assets`` ← SCF ``liq`` (checking, savings, money-market and
  call accounts) + ``cds`` (certificates of deposit), both in 2022 dollars.
  SIPP's ``TVAL_BANK`` covers checking, savings and money-market accounts
  and already includes certificates of deposit: Census's 2023 SIPP schema
  lists ``TJSCDVAL``, ``TJOCDVAL`` and ``TOCDVAL`` in its sum. The manifest lists
  ``scf_certificates_of_deposit`` separately, but no stage builds it. Adding
  it to the bank draw would count certificates twice.
- ``stock_assets`` ← SCF ``stocks`` + ``nmmf`` (directly held stock and
  non-money-market mutual funds, including bond funds).
- ``bond_assets`` ← SCF ``bond`` (directly held tax-exempt, mortgage-backed,
  U.S. government and agency, and corporate and foreign bonds) + ``savbnd``
  (U.S. savings bonds, X3902). SIPP's ``TVAL_BOND`` already includes savings
  bonds in government securities. SCF records face values, which can differ
  from redemption values. The archive kept savings bonds in a separate
  net-worth component. Here they enter just this one liquid-asset leaf, so
  never add ``scf_savings_bonds``, which the manifest declares and no stage
  builds, to ``bond_assets``: that would count them twice.

The SCF QRFs share eight predictors: age, sex, race, marriage, own children,
employment income, interest/dividend income, and Social Security/pension
income. SCF-side values are ``age``, ``hhsex``, ``racecl5``, ``married``,
``kids``, ``wageinc``, ``intdivinc``, and ``ssretinc``; ``wgt`` is the survey
weight. Missing-data sentinels (-1, -7, -8, -9) become 0 at the source boundary.
The financial-asset QRF adds one income predictor (microcosm#1712):
business, farm and rental income (SCF ``bussefarminc``: Schedule C, E and F
income). Without it a family whose wage, interest and pension income is low but
whose business or rental income is not looks poor to the model, and the SCF half drew more liquid wealth for low-income families
than the SCF itself reports. Net worth keeps the shared eight.

The SIPP side is the SHA-pinned ``pu2023.csv`` artifact and December
(``MONTHCODE == 12``) person records. It maps the three leaves directly from
``TVAL_BANK`` / ``TVAL_STMF`` / ``TVAL_BOND``. Its predictor mapping matches
the *final* asset QRF at ``42ed5d45``: employment, interest, dividend, rental,
Social Security, retirement, non-SSI income, age, sex, marriage, under-18
count, under-6 count, and household size. That is the reviewed 13-field mapping,
not the later ten-field shorthand quoted in #374. The pinned 2023 bytes plus
the final 13-field transform are intentional: the archived commit had already
changed its default file to ``pu2024.csv``, while #374 explicitly names the
earlier 2023 donor. See :mod:`microcosm.build.us_runtime.sipp_financial_assets`
for the exact annualization, target-quality masks, and target-balanced cap.

Grain is one three-leaf draw per household, carried by the CPS reference person;
every other member receives $0 from either source. This is the explicit #374
contract and fixes a literal archive asymmetry: archived
``combine_sipp_and_scf_financial_assets`` zeroed non-reference SCF values but
left person-level SIPP predictions in place. Microcosm applies the requested
reference-person carry to both sources. The selector consumes the build seed
and period; the archive instead used an unseeded stable hash of period and
household id. Using the stage seed is likewise an explicit #374 requirement.

Pre-blend measured baseline (retained for comparison): the microcosm #368
acceptance probe (seed 0, PolicyEngine-US 1.764.6) overlaid the former SCF-only
stage onto the Build H dense frame. ``ssi_countable_resources`` became nonzero
for 40.3% of people versus 42.5% in the dense-native reference, and the 2026
$10k/$20k reform scored +$9.7B versus the dense-native +$1.6B. Those figures
predate this #374 SIPP blend. Two effects explained the gap:

1. The probe overlays assets onto a frame whose weights were already calibrated
   with *no* assets, so the SSI caseload was absorbed by the weight solve;
   #356 requires the asset restore to ship with an SSI-target refit. Post-hoc
   asset overlays on microcosm are documented to land at baseline 3.0-4.0M and a
   $10k/$20k delta of +$9-26B (#356) — this probe's +$9.7B sits in that band.
   The stage itself runs in-build *before* calibration (the correct location),
   so a full certified rebuild re-solves the weights with assets present.
2. The probe used the former SCF-only draw, assigning more liquid wealth to the
   SSI-marginal population than the SIPP+SCF construction now shipped here.

The nonzero *incidence* already matches the dense-native reference (40.3% vs
42.5%); the gap is amount and calibration, not the grain.

Household ``net_worth`` stays exactly as before: a signed QRF draw from SCF
``networth``. At ``42ed5d45`` the blended leaves entered an internal component
reconciliation, but they were protected while SCF-only components were adjusted
until the signed sum equaled the direct ``scf_net_worth`` anchor. Microcosm does
not manufacture those construction-only components, so retaining the direct
SCF anchor preserves the archive's observable result. Indebted households may
have negative net worth; it is never clipped.

Healing behavior: a frame already carrying all three person columns, the blend
audit, and household net worth with signal passes through untouched. Supplying
a SIPP donor to an old SCF-only frame (no audit) redraws the three leaves, and
so does an audit that names another SCF predictor set or an older record
version; a constant asset or net-worth surface is likewise healed. Net worth
with signal is kept when only the leaves are redrawn.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_manifest import SourceStageSpec, load_source_manifest
from microcosm.build.us_runtime.eligibility_inputs import _own_children_in_household
from microcosm.build.us_runtime.sipp_financial_assets import (
    SIPP_2023_FINANCIAL_ASSET_DONOR_REPOSITORY_ID_PARTS,
    SIPP_2023_FINANCIAL_ASSET_DONOR_REPOSITORY_TYPE,
    SIPP_2023_FINANCIAL_ASSET_DONOR_REVISION,
    SIPP_2023_FINANCIAL_ASSET_DONOR_SHA256,
    SIPP_2023_FINANCIAL_ASSET_DONOR_SIZE_BYTES,
    SIPP_FINANCIAL_ASSET_MODEL_PREDICTORS,
    SIPP_FINANCIAL_ASSET_SOURCE_COLUMNS,
    SIPP_FINANCIAL_ASSET_TARGET_ALLOCATION_COLUMNS,
    SIPP_FINANCIAL_ASSET_TARGET_SOURCE_COLUMNS,
    household_head_carrier_mask,
    impute_us_sipp_financial_assets,
    recipient_household_snap_reported,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256",
    "SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR",
    "SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS",
    "SCF_2022_SUMMARY_EXTRACT_MEMBER",
    "SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256",
    "SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256",
    "SCF_2022_SUMMARY_EXTRACT_READ_ATTR",
    "SCF_2022_SUMMARY_EXTRACT_URL",
    "SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256",
    "SCF_FINANCIAL_ASSET_INCOME_PREDICTORS",
    "SCF_FINANCIAL_ASSET_PREDICTORS",
    "SCF_FINANCIAL_ASSET_TARGET_COMPONENTS",
    "SCF_NET_WORTH_TARGET_COMPONENTS",
    "SCF_WEALTH_PREDICTORS",
    "FINANCIAL_ASSET_BLEND_AUDIT_KEY",
    "FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY",
    "US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS",
    "US_SCF_NET_WORTH_OUTPUT_COLUMNS",
    "US_SCF_WEALTH_NONCONSTANT_HOUSEHOLD_COLUMNS",
    "US_SCF_WEALTH_NONCONSTANT_PERSON_COLUMNS",
    "US_SCF_WEALTH_STAGE_NAME",
    "financial_asset_source_is_scf",
    "fetch_scf_2022_summary_extract",
    "impute_us_sipp_scf_financial_assets",
    "impute_us_scf_financial_assets",
    "impute_us_scf_net_worth",
    "load_scf_2022_financial_asset_donor",
    "read_scf_2022_summary_extract",
    "require_pinned_scf_2022_summary_extract",
    "us_scf_wealth_signal_gate",
    "us_scf_wealth_stage_spec",
    "us_scf_wealth_summary",
    "with_us_scf_wealth_inputs",
]

US_SCF_WEALTH_STAGE_NAME = "scf_wealth"

#: One household chooses one source for its complete three-leaf vector.
FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY = 0.5
#: DataFrame ``attrs`` key carrying scalar diagnostics for the seeded blend.
FINANCIAL_ASSET_BLEND_AUDIT_KEY = "sipp_scf_financial_asset_blend"
#: Version of the blend audit record. Version 2: the SCF draw counts a head's
#: own children within the frame's household rather than within ``PH_SEQ``,
#: which repeats on the cloned frame (a PUF support clone shares its source's).
#: A carried draw from an earlier version used the overcounted predictor, so it
#: is redrawn. The audit covers the three asset leaves only. Version 3:
#: households reporting SNAP always take the SIPP draw (#1712), and the record
#: counts them. That change and version 2's were each first written as version
#: 2 on separate branches, so a version 2 record can lack either one; it is
#: redrawn. Version 4 counts SCF certificates of deposit and savings bonds
#: and carries both draws on the declared head. Older draws can differ even
#: with identical predictors.
#: Net worth reads the same head's predictors, but the audit doesn't cover it:
#: a frame carrying an older audit keeps its net worth.
#: Version 5 binds the source assignment and liquid holdings to each member.
_FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION = 5

#: The Federal Reserve SCF 2022 public summary extract (SAS/Stata ``.dta``
#: inside a zip). The stage is fit on this fixed-vintage public file; the
#: source is declared in ``source_stages.json`` and ``US_DONORS`` with the
#: same citation.
SCF_2022_SUMMARY_EXTRACT_URL = (
    "https://www.federalreserve.gov/econres/files/scfp2022s.zip"
)
#: The Stata member inside the zip.
SCF_2022_SUMMARY_EXTRACT_MEMBER = "rscfp2022.dta"
#: SHA-256 of the downloaded zip and its extracted Stata member. The extract is
#: a fixed public artifact, so the build pins both digests and refuses any
#: payload that does not match — a silently reissued vintage cannot slip in
#: (the ``build_us_block_ladder_artifact._sha256`` provenance convention).
#: The Federal Reserve replaced the file on 2026-10-09, when it published the
#: 2025 SCF: the extract it serves states every dollar value in 2025 dollars,
#: and the original 2022-dollar file is no longer served (microcosm#1368). It
#: reissued the file again on 2026-11-18 (Last-Modified 15:38:13 GMT). These
#: pins are that reissue, checked against the Federal Reserve download on
#: 2026-11-30 (3,668,441-byte zip, 34,487,960-byte member). Compared through
#: :func:`read_scf_2022_summary_extract` with the original 2022-dollar member
#: on the 16 columns the wealth and auto-loan loaders read then: the same 22,975
#: rows in the same (y1, yy1) order; the weight and the five demographic
#: columns equal; and the eight dollar columns, converted back to 2022
#: dollars, within 3.5e-16 relative of the original wherever the original is
#: nonzero, with weighted totals within 1.8e-16 relative. Neither file holds a
#: sentinel code in those 16 columns.
SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256 = (
    "474753142e74a474a93a46de2a3ffa3c11ba716fef6467006fe2413f31d23e79"
)
SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256 = (
    "ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a"
)
#: The member this module pinned on 2026-11-17, before that reissue, from the
#: 3,715,841-byte zip ``d4e139c6…`` (microcosm#1368 records that zip, served
#: with Last-Modified 2026-10-09). It also states dollars in 2025 dollars, so
#: a copy passed explicitly (``--scf-summary-extract``) is converted the same
#: way. The default fetch does not return it: it caches the reissue in a
#: folder of its own and leaves any copy of this member where it is. A release
#: build that fetches refuses it, and so does Route A's input check.
SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256 = (
    "6ff73d5206ed9344a955ba66f8edee2d9f74297188f03e823346413cfacfc4e0"
)
#: The original 2022-dollar member (pinned 2026-07-09, served until
#: 2026-10-09). A file with this digest is already in 2022 dollars and is read
#: as it is.
SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256 = (
    "6b8dd2d935a76ed225ddebc80fb2db22a467f0c80d9a1acaa67b4584aa4bafd1"
)
#: The republished extract's dollar values are the 2022 values times the
#: Fed's CPI-U-RS ratio for 2025 over 2022 (4789 / 4376), as its tables apply
#: it; dividing by the same ratio restores 2022 dollars (microcosm#1368).
SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR = 4789 / 4376
#: The extract's dollar columns that Microcosm reads: the asset and net-worth
#: targets and the four income predictors. Every other column read (weight,
#: age, sex, race, marital status, children, implicate keys) is not dollars.
SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS: tuple[str, ...] = (
    "liq",
    "cds",
    "stocks",
    "nmmf",
    "bond",
    "savbnd",
    "networth",
    "wageinc",
    "intdivinc",
    "ssretinc",
    "bussefarminc",
)
#: ``DataFrame.attrs`` key recording which extract was read and how.
SCF_2022_SUMMARY_EXTRACT_READ_ATTR = "scf_2022_summary_extract"
#: Federal Reserve econres rejects the default urllib user-agent (HTTP 403), so
#: the fetch presents a browser user-agent.
_SCF_HTTP_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

#: The PolicyEngine-facing person input columns this stage produces — the
#: three SSI countable-resource leaves (a real subset of the ``scf_wealth``
#: manifest stage's declared outputs).
US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS: tuple[str, ...] = (
    "bank_account_assets",
    "stock_assets",
    "bond_assets",
)

#: The signed household-grain PolicyEngine input restored from SCF networth.
US_SCF_NET_WORTH_OUTPUT_COLUMNS: tuple[str, ...] = ("net_worth",)

#: Release gates require these person columns to carry signal (≥2 values).
US_SCF_WEALTH_NONCONSTANT_PERSON_COLUMNS: tuple[str, ...] = (
    US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
)
US_SCF_WEALTH_NONCONSTANT_HOUSEHOLD_COLUMNS: tuple[str, ...] = (
    US_SCF_NET_WORTH_OUTPUT_COLUMNS
)

#: Each liquid-asset leaf sums disjoint SCF summary-extract components.
SCF_FINANCIAL_ASSET_TARGET_COMPONENTS: dict[str, tuple[str, ...]] = {
    "bank_account_assets": ("liq", "cds"),
    "stock_assets": ("stocks", "nmmf"),
    "bond_assets": ("bond", "savbnd"),
}
SCF_NET_WORTH_TARGET_COMPONENTS: dict[str, tuple[str, ...]] = {
    "net_worth": ("networth",),
}

#: The predictor columns the imputation conditions on, in the manifest's
#: declared order.
SCF_WEALTH_PREDICTORS: tuple[str, ...] = (
    "age",
    "is_female",
    "cps_race",
    "is_married",
    "own_children_in_household",
    "employment_income",
    "interest_dividend_income",
    "social_security_pension_income",
)

#: The income predictor the financial-asset QRF adds to the shared eight
#: (microcosm#1712). ``business_farm_rental_income`` is SCF ``bussefarminc``
#: (X5704 + X5714: Schedule C and F income plus Schedule E rent, royalty,
#: partnership, S-corp and trust income), signed. Capital gains and the SCF's
#: ``transfothinc`` items (X5716 unemployment and workers' compensation, X5718
#: child support and alimony, X5720 TANF, SNAP and SSI, and X5724 other
#: sources) stay out, so no means-tested benefit amount enters the draw.
SCF_FINANCIAL_ASSET_INCOME_PREDICTORS: tuple[str, ...] = (
    "business_farm_rental_income",
)
#: The financial-asset QRF's predictors, in the manifest's declared order.
SCF_FINANCIAL_ASSET_PREDICTORS: tuple[str, ...] = (
    *SCF_WEALTH_PREDICTORS,
    *SCF_FINANCIAL_ASSET_INCOME_PREDICTORS,
)

#: SCF summary-extract missing-data sentinels (manifest ``replace_sentinels``).
_SCF_SENTINELS: tuple[int, ...] = (-1, -7, -8, -9)

#: The Fed's macro moves 2021 income to 2022 dollars by CPI-U-RS 4315 / 3992
#: (bulletin.macro.txt, 2022 ``CPILAG``). Dividing a 2022-dollar income value
#: by it restores the survey's own units.
SCF_2022_INCOME_LAG_FACTOR = 4315 / 3992
#: Public-file codes in X5704 and X5714 (2022 codebook): -1 is "Nothing", and
#: -9 is a negative value masked because total income X5729 is negative (-2,
#: "negative value inferred", does not occur in 2022). The macro sets
#: ``BUSSEFARMINC = X5704 + X5714`` without decoding them and then adjusts
#: for inflation, so an exact-value sentinel check never matches. In survey
#: units the code-only sums are -1 and -2 (nothing) and -9, -10 and -18 (a
#: masked loss, with or without a "nothing" code).
_SCF_BUSINESS_NOTHING_SUMS: tuple[float, ...] = (-1.0, -2.0)
_SCF_BUSINESS_MASKED_LOSS_SUMS: tuple[float, ...] = (-9.0, -10.0, -18.0)
#: A masked loss keeps its sign at the smallest size, so it ranks just below
#: zero; the code's $10-$19 carries no information about its size (2022 $).
SCF_MASKED_BUSINESS_LOSS = -1.0


def _decode_scf_business_farm_rental_income(values: pd.Series) -> np.ndarray:
    """Decode ``bussefarminc`` codes in 2022 dollars.

    A "nothing" code becomes 0 and a masked loss becomes
    ``SCF_MASKED_BUSINESS_LOSS``. Two limits come from decoding the aggregate
    rather than X5704 and X5714 separately. A code beside a reported amount
    stays in the sum, shifting it by at most $19 (the pinned extract has 172
    such rows, at most $9.73 in 2022 dollars). A genuine reported sum of
    exactly -1, -2, -9, -10 or -18 survey dollars would decode as a code; the
    pinned extract has none.
    """

    dollars = (
        pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    )
    survey = dollars / SCF_2022_INCOME_LAG_FACTOR

    def _is_code(codes: tuple[float, ...]) -> np.ndarray:
        return np.isin(np.round(survey, 3), codes) & (
            np.abs(survey - np.round(survey)) < 1e-3
        )

    decoded = dollars.copy()
    decoded[_is_code(_SCF_BUSINESS_NOTHING_SUMS)] = 0.0
    decoded[_is_code(_SCF_BUSINESS_MASKED_LOSS_SUMS)] = SCF_MASKED_BUSINESS_LOSS
    return decoded


#: SCF ``racecl5`` -> ``cps_race`` code (retired ``datasets/scf/scf.py``:
#: 1 White, 2 Black, 3 Hispanic, 4 Asian, 5 -> 7 Other).
_SCF_RACECL5_TO_CPS_RACE: dict[int, int] = {1: 1, 2: 2, 3: 3, 4: 4, 5: 7}

_DEFAULT_N_ESTIMATORS = 100
_BANK_LOW_TAIL_THRESHOLD = 2_000.0

#: The donor weight column name handed to the QRF DataFrame fit (kept
#: distinct from every predictor/target name so it is never read as a
#: feature).
_DONOR_WEIGHT_COLUMN = "scf_weight"

#: Raw SCF summary-extract columns used to construct the shared eight-feature
#: donor surface.  The auto-loan family reads the full SCF for its targets but
#: deliberately reuses this summary-extract predictor construction so its QRF
#: conditions on the same concepts as the retired pipeline and the SSI-assets
#: stage.
_SCF_SUMMARY_PREDICTOR_SOURCE_COLUMNS: tuple[str, ...] = (
    "wgt",
    "age",
    "hhsex",
    "racecl5",
    "married",
    "kids",
    "wageinc",
    "intdivinc",
    "ssretinc",
)

_PERSON_WEIGHT_COLUMN = "person_weight"
_HOUSEHOLD_ID_COLUMN = "person_household_id"


def us_scf_wealth_stage_spec() -> SourceStageSpec:
    """Load the packaged ``scf_wealth`` source-stage manifest entry.

    The policy-facing produced columns must be a subset of the stage's declared
    outputs, so the manifest stays the single source declaration (survey,
    citation, sentinel policy) this runtime implements.
    """

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    stage_map = manifest.stage_map()
    if US_SCF_WEALTH_STAGE_NAME not in stage_map:
        raise ValueError(
            f"US source manifest declares no {US_SCF_WEALTH_STAGE_NAME!r} stage."
        )
    spec = stage_map[US_SCF_WEALTH_STAGE_NAME]
    declared = set(spec.outputs)
    required_outputs = (
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
    )
    missing = [column for column in required_outputs if column not in declared]
    if missing:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest stage does not declare "
            f"output(s) {missing}; the runtime and manifest have drifted."
        )
    sipp_artifacts = [
        artifact
        for artifact in spec.artifacts
        if artifact.get("member") == "pu2023.csv"
    ]
    if len(sipp_artifacts) != 1:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest must declare exactly one "
            "pu2023.csv artifact."
        )
    sipp_artifact = sipp_artifacts[0]
    expected_pin = {
        "revision": SIPP_2023_FINANCIAL_ASSET_DONOR_REVISION,
        "sha256": SIPP_2023_FINANCIAL_ASSET_DONOR_SHA256,
        "size_bytes": SIPP_2023_FINANCIAL_ASSET_DONOR_SIZE_BYTES,
    }
    pin_drift = {
        key: (sipp_artifact.get(key), expected)
        for key, expected in expected_pin.items()
        if sipp_artifact.get(key) != expected
    }
    if pin_drift:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP artifact pin drift: {pin_drift}."
        )
    repository = sipp_artifact.get("repository")
    if not isinstance(repository, Mapping):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP artifact repository is missing."
        )
    name_parts = repository.get("name_parts", ())
    if not isinstance(name_parts, list) or not all(
        isinstance(part, str) for part in name_parts
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP repository name parts are invalid."
        )
    declared_repo_id = f"{repository.get('owner', '')}/{''.join(name_parts)}"
    expected_repo_id = "".join(SIPP_2023_FINANCIAL_ASSET_DONOR_REPOSITORY_ID_PARTS)
    if (
        repository.get("provider") != "huggingface_hub"
        or declared_repo_id != expected_repo_id
        or repository.get("repo_type")
        != SIPP_2023_FINANCIAL_ASSET_DONOR_REPOSITORY_TYPE
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP repository declaration has drifted."
        )
    sipp_reads = [
        operation
        for operation in spec.operations
        if operation.kind == "read_table"
        and operation.parameters.get("table") == "sipp_2023_person"
    ]
    if len(sipp_reads) != 1:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest must declare exactly one "
            "SIPP person-table read."
        )
    sipp_read = sipp_reads[0].parameters
    declared_source_columns = tuple(sipp_read.get("source_columns", ()))
    if len(declared_source_columns) != len(set(declared_source_columns)) or set(
        declared_source_columns
    ) != set(SIPP_FINANCIAL_ASSET_SOURCE_COLUMNS):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP source columns have drifted."
        )
    declared_allocation_columns = {
        target: tuple(columns)
        for target, columns in sipp_read.get(
            "target_allocation_status_columns", {}
        ).items()
    }
    if (
        sipp_read.get("delimiter") != "|"
        or sipp_read.get("month_column") != "MONTHCODE"
        or sipp_read.get("month") != 12
        or sipp_read.get("weight") != "WPFINWGT"
        or sipp_read.get("targets") != SIPP_FINANCIAL_ASSET_TARGET_SOURCE_COLUMNS
        or sipp_read.get("allocation_status_observed_values") != [0, 1, 9]
        or declared_allocation_columns != SIPP_FINANCIAL_ASSET_TARGET_ALLOCATION_COLUMNS
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP read/mask declaration has drifted."
        )
    sipp_fits = [
        operation
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
        and operation.parameters.get("donor") == "sipp_2023_person"
    ]
    if len(sipp_fits) != 1:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest must declare exactly one "
            "SIPP financial-asset QRF."
        )
    sipp_fit = sipp_fits[0].parameters
    if tuple(sipp_fit.get("predictors", ())) != SIPP_FINANCIAL_ASSET_MODEL_PREDICTORS:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP predictor mapping has drifted."
        )
    if sipp_fit.get("targets") != SIPP_FINANCIAL_ASSET_TARGET_SOURCE_COLUMNS:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SIPP target mapping has drifted."
        )
    scf_fits = [
        operation
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
        and operation.parameters.get("donor") == "scf_2022_summary_extract"
    ]
    scf_asset_fits = [
        operation
        for operation in scf_fits
        if "financial_asset_targets" in operation.parameters
    ]
    scf_net_worth_fits = [
        operation
        for operation in scf_fits
        if "net_worth_target" in operation.parameters
    ]
    if len(scf_fits) != 2 or len(scf_asset_fits) != 1 or len(scf_net_worth_fits) != 1:
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} manifest must declare one SCF "
            "financial-asset QRF and one SCF net-worth QRF."
        )
    scf_asset_fit = scf_asset_fits[0].parameters
    if (
        tuple(scf_asset_fit.get("predictors", ())) != SCF_FINANCIAL_ASSET_PREDICTORS
        or tuple(scf_asset_fit.get("financial_asset_targets", ()))
        != US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SCF financial-asset predictor mapping "
            "has drifted."
        )
    if tuple(scf_net_worth_fits[0].parameters.get("predictors", ())) != (
        SCF_WEALTH_PREDICTORS
    ):
        raise ValueError(
            f"{US_SCF_WEALTH_STAGE_NAME!r} SCF net-worth predictor mapping has drifted."
        )
    blends = [
        operation
        for operation in spec.operations
        if operation.kind == "derive"
        and operation.parameters.get("method") == "seeded_household_source_block_blend"
    ]
    if len(blends) != 1 or blends[0].parameters.get("scf_probability") != (
        FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY
    ):
        raise ValueError(f"{US_SCF_WEALTH_STAGE_NAME!r} 50/50 block blend has drifted.")
    return spec


def _replace_sentinels(values: pd.Series) -> pd.Series:
    """Replace SCF missing-data sentinels with 0 (manifest boundary rule)."""

    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.mask(numeric.isin(_SCF_SENTINELS), 0.0).fillna(0.0)


def _scf_summary_predictor_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the common SCF predictor/weight table from summary-extract rows.

    The function keeps row order and row count unchanged.  Callers that join a
    second SCF artifact (the auto-loan port) can therefore align the returned
    predictors through the summary extract's ``(y1, yy1)`` keys before applying
    the positive-weight filter.
    """

    missing = sorted(set(_SCF_SUMMARY_PREDICTOR_SOURCE_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(
            f"SCF 2022 summary extract missing required column(s): {missing}."
        )

    donor = pd.DataFrame(index=raw.index)
    donor["age"] = _replace_sentinels(raw["age"]).to_numpy(dtype=np.float64)
    donor["is_female"] = (pd.to_numeric(raw["hhsex"], errors="coerce") == 2).to_numpy(
        dtype=np.float64
    )
    donor["cps_race"] = (
        pd.to_numeric(raw["racecl5"], errors="coerce")
        .map(_SCF_RACECL5_TO_CPS_RACE)
        .fillna(7)
        .to_numpy(dtype=np.float64)
    )
    donor["is_married"] = (
        pd.to_numeric(raw["married"], errors="coerce") == 1
    ).to_numpy(dtype=np.float64)
    donor["own_children_in_household"] = np.maximum(
        _replace_sentinels(raw["kids"]).to_numpy(dtype=np.float64), 0.0
    )
    donor["employment_income"] = _replace_sentinels(raw["wageinc"]).to_numpy(
        dtype=np.float64
    )
    donor["interest_dividend_income"] = _replace_sentinels(raw["intdivinc"]).to_numpy(
        dtype=np.float64
    )
    donor["social_security_pension_income"] = _replace_sentinels(
        raw["ssretinc"]
    ).to_numpy(dtype=np.float64)
    weight = pd.to_numeric(raw["wgt"], errors="coerce").fillna(0.0)
    donor[_DONOR_WEIGHT_COLUMN] = np.maximum(weight.to_numpy(dtype=np.float64), 0.0)
    return donor.loc[:, [*SCF_WEALTH_PREDICTORS, _DONOR_WEIGHT_COLUMN]]


def _sha256_hexdigest(payload: bytes) -> str:
    """SHA-256 hex digest of a byte payload."""

    import hashlib

    return hashlib.sha256(payload).hexdigest()


def fetch_scf_2022_summary_extract(
    cache_dir: str | Path | None = None,
    *,
    expected_member_sha256: str | None = SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256,
    expected_zip_sha256: str | None = SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256,
) -> Path:
    """Download, verify, and cache the SCF 2022 public summary extract.

    The extract is a fixed public artifact (a single Stata file in a zip), so
    the build pins its SHA-256 and refuses any payload that does not match.
    Only the member is cached, not the zip, in a folder named for the
    member's SHA-256: ``<cache_dir>/<SHA-256>/rscfp2022.dta``. A member the
    Federal Reserve reissues therefore lands in a folder of its own, beside
    the copy of the one before it.

    - A cache folder that is a symbolic link, a file or anything else but a
      folder is refused before any download (:func:`_check_cache_root`).
      Symbolic links in the folders above it are followed.
    - A cached copy is returned without a network call when its digest
      matches ``expected_member_sha256`` and the lookup can open it as a
      regular file, reaching it from the cache folder down without following
      a symbolic link (:func:`_cached_scf_member`). Any other copy counts as
      missing.
    - Otherwise the zip is downloaded, and both it and its member are checked
      against their pins. A download that fails either check raises before
      the fetch creates any folder or file in the cache. A verified member is
      written by :func:`_install_scf_member`.

    The cache is a convenience, not the build's protection: the release
    builder checks the file it is given with
    :func:`require_pinned_scf_2022_summary_extract`, and each loader parses
    the bytes it hashed. The provisioning helper the release builder calls;
    unit tests inject a donor table directly and never hit the network.

    Args:
        cache_dir: The cache's root folder: missing, or a folder this process
            can read (a cache hit needs only that; a download also writes in
            it). Defaults to ``~/.cache/microcosm/scf``.
        expected_member_sha256: Pinned SHA-256 of ``rscfp2022.dta``, checked
            on a cache hit and on a download. ``None`` skips the member check:
            no cached copy can then be matched, so the zip is always
            downloaded, and its member is cached under its own SHA-256.
        expected_zip_sha256: Pinned SHA-256 of the downloaded zip. ``None``
            skips the zip check.

    Returns:
        The path to the cached, sha-verified ``rscfp2022.dta``.

    Raises:
        ValueError: If a freshly downloaded payload does not match its pin.
        OSError: If the cache folder is not a folder (before any download),
            or if reading the cache or writing to it fails.
    """

    import io
    import urllib.request
    import zipfile

    root = (
        Path(cache_dir)
        if cache_dir is not None
        else Path.home() / ".cache" / "microcosm" / "scf"
    )
    _check_cache_root(root)
    if expected_member_sha256 is not None:
        cached = _cached_scf_member(
            root, SCF_2022_SUMMARY_EXTRACT_MEMBER, expected_member_sha256
        )
        if cached is not None:
            return cached

    request = urllib.request.Request(
        SCF_2022_SUMMARY_EXTRACT_URL,
        headers={"User-Agent": _SCF_HTTP_USER_AGENT},
    )
    with urllib.request.urlopen(request) as response:  # noqa: S310
        payload = response.read()
    if expected_zip_sha256 is not None:
        digest = _sha256_hexdigest(payload)
        if digest != expected_zip_sha256:
            raise ValueError(
                "SCF 2022 summary-extract zip failed sha-256 verification: "
                f"expected {expected_zip_sha256}, got {digest}."
            )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open(SCF_2022_SUMMARY_EXTRACT_MEMBER) as member:
            member_bytes = member.read()
    if expected_member_sha256 is not None:
        digest = _sha256_hexdigest(member_bytes)
        if digest != expected_member_sha256:
            raise ValueError(
                f"SCF 2022 summary-extract member "
                f"{SCF_2022_SUMMARY_EXTRACT_MEMBER!r} failed sha-256 "
                f"verification: expected {expected_member_sha256}, got {digest}."
            )
    return _install_scf_member(root, SCF_2022_SUMMARY_EXTRACT_MEMBER, member_bytes)


def _check_cache_root(root: Path) -> None:
    """Refuse a cache root that is there but is not a folder.

    The fetches call this before they look up or download, so a cache folder
    that is a symbolic link, a dangling link or a file fails at once rather
    than after a download. It decides on ``os.lstat``: a missing ``root``
    passes, and so does a folder; a symbolic link in the folders above
    ``root`` is followed. This check is only an earlier error. The install
    opens ``root`` without following a link whatever this check found
    (:func:`_install_scf_member`), and that open is what keeps a write out
    of a link's target. A missing ``root`` that cannot be created, such as
    one under a dangling link or under a folder this process cannot write,
    passes here and fails at the install, after a download.

    Raises:
        OSError: If ``root`` is there and is not a folder (the install's
            "not a plain folder" message), or the error ``os.lstat`` gives
            for any reason other than a missing ``root``, such as a file or
            an unsearchable folder above it.
    """

    import errno
    import os
    import stat

    try:
        mode = os.lstat(root).st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        raise _not_a_plain_folder(errno.ENOTDIR, root)


def _cached_scf_member(root: Path, member: str, digest: str) -> Path | None:
    """The cache's copy of ``member`` whose SHA-256 is ``digest``, if it has one.

    Symbolic links in the folders above ``root`` are followed. From ``root``
    down, the lookup follows no link: it opens ``root``, then each folder and
    file below it, without following a symbolic link at that name, and reads
    each file through the handle it opened, so a link put in place after a
    check cannot redirect the read. Each place is read and hashed again
    rather than trusted by its name:

    1. ``<root>/<digest>/<member>``, where :func:`_install_scf_member` writes.
       If that folder is a plain folder, the member a regular file, and its
       bytes match, that path is returned.
    2. ``<root>/<member>``, where earlier versions of the SCF 2022 fetches
       cached the member. If it is a regular file whose bytes match, the
       bytes are installed in the folder of step 1 by
       :func:`_install_scf_member` and that path is returned, so a fetch that
       finds the member returns the same path whichever place held it. This
       file itself is read, not written.

    A ``root`` that is missing, a symbolic link or a file holds no copy, and
    so does a place the lookup cannot open. The returned path was checked
    when it was read and can name other bytes later; a caller that parses it
    checks its bytes again, as the release builder does.

    Returns:
        The path in ``<root>/<digest>/``, or ``None`` if the lookup can open
        no regular file with these bytes in either place.

    Raises:
        OSError: If a file opens but cannot be checked or read
            (:func:`_read_cache_file`), or if step 2 finds a match but cannot
            install it (:func:`_install_scf_member` raises), for example
            because of a symbolic link or a file at ``<root>/<digest>``, a
            folder at the member's path, or a folder it must create or write
            that does not allow it.
    """

    import os

    try:
        root_handle = _open_cache_folder(root)
    except OSError:
        return None
    try:
        try:
            folder_handle = _open_cache_folder(digest, root_handle)
        except OSError:
            folder_handle = None
        if folder_handle is not None:
            try:
                folder_bytes = _read_cache_file(member, folder_handle)
            finally:
                os.close(folder_handle)
            if folder_bytes is not None and _sha256_hexdigest(folder_bytes) == digest:
                return root / digest / member
        earlier_bytes = _read_cache_file(member, root_handle)
    finally:
        os.close(root_handle)
    if earlier_bytes is not None and _sha256_hexdigest(earlier_bytes) == digest:
        return _install_scf_member(root, member, earlier_bytes)
    return None


def _open_cache_folder(name: str | Path, parent_handle: int | None = None) -> int:
    """Open a cache folder without following a symbolic link at ``name``.

    ``name`` is opened relative to ``parent_handle`` when one is given.
    Links in the folders above ``name`` are followed. The folder is opened
    for reading, so a cache folder must be readable, not only searchable: a
    folder this process may search but not read is one it cannot open.

    Returns:
        A read-only handle on the folder; the caller closes it.

    Raises:
        OSError: If ``name`` is missing, a symbolic link or not a folder, or
            cannot be opened.
    """

    import os

    return os.open(
        name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_handle
    )


def _read_cache_file(name: str, folder_handle: int) -> bytes | None:
    """The bytes of ``name`` in an open cache folder, if it is a regular file.

    The file is opened relative to the folder, without following a symbolic
    link and without waiting on a named pipe, checked to be a regular file,
    and read through that handle.

    Returns:
        The file's bytes, or ``None`` if ``name`` is missing, a symbolic
        link, anything other than a regular file, or cannot be opened.

    Raises:
        OSError: If the file opens but cannot be checked or read (for
            example an I/O error); such a copy is not treated as missing.
    """

    import os
    import stat

    try:
        handle = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder_handle
        )
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(handle).st_mode):
            return None
        with os.fdopen(handle, "rb", closefd=False) as stream:
            return stream.read()
    finally:
        os.close(handle)


def _install_scf_member(root: Path, member: str, member_bytes: bytes) -> Path:
    """Write member bytes to ``<root>/<their SHA-256>/<member>``.

    Symbolic links in the folders above ``root`` are followed, and those
    folders are created if missing. From ``root`` down, the install follows
    no link. ``root`` and then ``<root>/<SHA-256>`` are each
    created if missing and opened without following a symbolic link, the
    second relative to the first, so a link or a file at either name makes
    the install fail before it writes a file. The bytes go to a new
    temporary file created in the opened folder
    (``.<member>.<random>.partial``), are flushed to disk, and then take the
    member's name in one ``os.replace``, so a reader of that path sees a
    complete file. The create, the replace and the clean-up all name paths
    relative to the opened folder, so none of them can be redirected by a
    link put in place later. The path names its bytes, so an earlier file
    there, whole or not, is replaced by a correct one; a folder there makes
    the replace fail. Apart from ``<root>/<SHA-256>``, the temporary file and
    the member, nothing in ``root`` is created or written. If the write or
    the replace fails, the temporary file is removed and the error
    propagates.

    Returns:
        The member's path, ``<root>/<SHA-256>/<member>``.

    Raises:
        OSError: If ``root`` or ``<root>/<SHA-256>`` is a symbolic link or a
            file (the message says so), if creating or opening either fails
            for another reason (that error, unchanged), if creating a
            missing folder above ``root`` fails (a dangling link there gives
            :class:`FileExistsError`), or if the write or the replace fails.
    """

    import os
    import secrets

    digest = _sha256_hexdigest(member_bytes)
    root.parent.mkdir(parents=True, exist_ok=True)
    root_handle = _make_cache_folder(root, None, root)
    try:
        folder_handle = _make_cache_folder(digest, root_handle, root / digest)
    finally:
        os.close(root_handle)
    target = root / digest / member
    temporary = f".{member}.{secrets.token_hex(8)}.partial"
    try:
        handle = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=folder_handle,
        )
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(member_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(
                temporary,
                member,
                src_dir_fd=folder_handle,
                dst_dir_fd=folder_handle,
            )
        except BaseException:
            try:
                os.unlink(temporary, dir_fd=folder_handle)
            except FileNotFoundError:
                pass
            raise
    finally:
        os.close(folder_handle)
    return target


def _make_cache_folder(name: str | Path, parent_handle: int | None, shown: Path) -> int:
    """Create a cache folder if it is missing, then open it without following a link.

    ``name`` is created and opened relative to ``parent_handle`` when one is
    given (:func:`_open_cache_folder`). A symbolic link at ``name`` is not
    followed.

    Returns:
        A read-only handle on the folder; the caller closes it.

    Raises:
        OSError: If a symbolic link or a file is at ``name`` (a message that
            names ``shown`` and says so), or the original error if creating
            or opening the folder fails for any other reason.
    """

    import errno
    import os

    try:
        os.mkdir(name, dir_fd=parent_handle)
    except FileExistsError:
        pass
    try:
        return _open_cache_folder(name, parent_handle)
    except OSError as error:
        # macOS and current Linux give ENOTDIR for a link at ``name`` under
        # O_DIRECTORY | O_NOFOLLOW; older Linux kernels give ELOOP.
        if error.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise
        raise _not_a_plain_folder(error.errno, shown) from error


def _not_a_plain_folder(error_number: int, shown: Path) -> OSError:
    """The error for a cache folder whose place holds a link or a file."""

    return OSError(
        error_number,
        f"SCF cache folder {str(shown)!r} is not a plain folder (a symbolic "
        "link or a file is in its place); no file was written",
    )


def _read_stata_payload(
    payload: bytes, path: str | Path, **kwargs: object
) -> pd.DataFrame:
    """Parse Stata bytes read from ``path``, decompressing as the name implies.

    Parsing the bytes already hashed, rather than reopening ``path``, ties the
    parse to the digest; the compression pandas would infer from ``path``
    (``.dta.gz``, ``.zip`` and the like) is passed explicitly, because a
    buffer has no name to infer it from.
    """

    import io

    from pandas.io.common import infer_compression

    return pd.read_stata(
        io.BytesIO(payload),
        compression=infer_compression(str(path), "infer"),
        **kwargs,
    )


_SCF_2022_SUMMARY_EXTRACT_CONVERTED = "2025_dollars_converted_to_2022_dollars"
_SCF_2022_SUMMARY_EXTRACT_ORIGINAL = "2022_dollars"
_SCF_2022_SUMMARY_EXTRACT_UNPINNED = "unpinned_file_read_as_is"


def _scf_2022_summary_extract_read_case(digest: str) -> str:
    """Which read case a summary-extract member's SHA-256 selects.

    The pins are looked up when called, not bound at import, so a test can
    substitute one.
    """

    if digest in (
        SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256,
        SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256,
    ):
        return _SCF_2022_SUMMARY_EXTRACT_CONVERTED
    if digest == SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256:
        return _SCF_2022_SUMMARY_EXTRACT_ORIGINAL
    return _SCF_2022_SUMMARY_EXTRACT_UNPINNED


def read_scf_2022_summary_extract(
    path: str | Path, *, expected_member_sha256: str | None = None
) -> pd.DataFrame:
    """Read the SCF 2022 summary extract with its dollar columns in 2022 dollars.

    The file is identified by its SHA-256. The pinned reissue
    (:data:`SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256`) and the member pinned
    before it (:data:`SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256`) state
    dollars in 2025 dollars, so each of
    :data:`SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS` is divided by
    :data:`SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR`; a missing-data sentinel
    code keeps its value. The original 2022-dollar extract
    (:data:`SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256`) and any other
    file, such as a test fixture, are read as they are, so no file is converted
    twice. A release build refuses any other file first, with
    :func:`require_pinned_scf_2022_summary_extract`, and passes the digest it
    accepted as ``expected_member_sha256``. The file is read once, the digest
    is taken from those bytes, and a buffer whose digest differs from
    ``expected_member_sha256`` is refused, so the bytes parsed are always
    bytes with the accepted digest.
    ``attrs[SCF_2022_SUMMARY_EXTRACT_READ_ATTR]`` records the digest and which
    case applied.

    Raises:
        ValueError: If ``expected_member_sha256`` is given and the bytes read
            have another digest.
    """

    payload = Path(path).read_bytes()
    digest = _sha256_hexdigest(payload)
    if expected_member_sha256 is not None and digest != expected_member_sha256:
        raise ValueError(
            f"SCF 2022 summary extract {str(path)!r} has SHA-256 {digest}, not "
            f"the {expected_member_sha256} checked before this read."
        )
    raw = _read_stata_payload(payload, path, convert_categoricals=False)
    dollars = _scf_2022_summary_extract_read_case(digest)
    if dollars == _SCF_2022_SUMMARY_EXTRACT_CONVERTED:
        for column in SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS:
            if column not in raw.columns:
                continue
            values = pd.to_numeric(raw[column], errors="coerce")
            raw[column] = values.where(
                values.isin(_SCF_SENTINELS),
                values / SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR,
            )
    raw.attrs[SCF_2022_SUMMARY_EXTRACT_READ_ATTR] = {
        "member_sha256": digest,
        "dollars": dollars,
    }
    return raw


def require_pinned_scf_2022_summary_extract(
    path: str | Path, *, require_current: bool = False
) -> str:
    """Refuse a summary-extract member whose SHA-256 no pin names.

    :func:`read_scf_2022_summary_extract` reads such a file as it stands, so
    test fixtures load; a release build must not, because a file the Federal
    Reserve reissues again could state its dollars another way. The release
    builder calls this on the resolved path, the fetched file or the one
    ``--scf-summary-extract`` names, before any stage reads it, and passes the
    returned digest to each loader so that each read is of these bytes.

    Args:
        path: The summary-extract member (``rscfp2022.dta``).
        require_current: Accept only the current reissue
            (:data:`SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256`). The builder sets
            it when it fetched the file, since the fetch verified that member;
            an explicit ``--scf-summary-extract`` may name any pinned member.

    Returns:
        The member's SHA-256, one of the pinned members.

    Raises:
        ValueError: If the file is none of the pinned members, or
            ``require_current`` is set and it is not the current reissue.
    """

    digest = _sha256_hexdigest(Path(path).read_bytes())
    case = _scf_2022_summary_extract_read_case(digest)
    if case == _SCF_2022_SUMMARY_EXTRACT_UNPINNED:
        raise ValueError(
            f"SCF 2022 summary extract {str(path)!r} has SHA-256 {digest}, "
            "which is none of the pinned members: the reissue "
            f"{SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256}, the member pinned "
            f"before it {SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256}, or "
            f"the original {SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256}."
        )
    if require_current and digest != SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256:
        raise ValueError(
            f"SCF 2022 summary extract {str(path)!r} has SHA-256 {digest}, not "
            f"the reissue {SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256} the fetch "
            "verified."
        )
    return digest


def _scf_financial_asset_targets(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean sentinels per component and floor each leaf after summing."""

    targets = pd.DataFrame(index=raw.index)
    for output, components in SCF_FINANCIAL_ASSET_TARGET_COMPONENTS.items():
        total = np.zeros(len(raw), dtype=np.float64)
        for component in components:
            total += _replace_sentinels(raw[component]).to_numpy(dtype=np.float64)
        targets[output] = np.maximum(total, 0.0)
    return targets


def load_scf_2022_financial_asset_donor(
    path: str | Path, *, expected_member_sha256: str | None = None
) -> pd.DataFrame:
    """Read the SCF 2022 summary extract into a financial-asset donor table.

    Args:
        path: Path to the Federal Reserve SCF 2022 public summary extract
            (``rscfp2022.dta``, from
            ``https://www.federalreserve.gov/econres/files/scfp2022s.zip``).
        expected_member_sha256: The digest the caller checked; the read is
            refused if the bytes read differ
            (:func:`read_scf_2022_summary_extract`).

    Returns:
        A household-grain donor DataFrame carrying the three liquid-asset
        targets, signed ``net_worth``, the nine financial-asset predictor
        columns (the shared eight among them), and the donor weight column
        (``scf_weight``).

    Raises:
        ValueError: If the extract is missing a required source column.
    """

    raw = read_scf_2022_summary_extract(
        path, expected_member_sha256=expected_member_sha256
    )
    required = {
        *SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS,
        *_SCF_SUMMARY_PREDICTOR_SOURCE_COLUMNS,
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(
            f"SCF 2022 summary extract missing required column(s): {missing}."
        )

    donor = _scf_financial_asset_targets(raw)
    # SCF networth is already the complete signed balance-sheet aggregate.
    # Preserve negative values: they are indebted-household source signal, not
    # missing-value sentinels.
    donor["net_worth"] = pd.to_numeric(raw["networth"], errors="coerce").fillna(0.0)
    predictors = _scf_summary_predictor_table(raw)
    for column in (*SCF_WEALTH_PREDICTORS, _DONOR_WEIGHT_COLUMN):
        donor[column] = predictors[column].to_numpy(dtype=np.float64)
    # Business, farm and rental income is signed: losses are source signal.
    # Public-file codes are decoded first (see _SCF_BUSINESS_NOTHING_SUMS).
    donor["business_farm_rental_income"] = _decode_scf_business_farm_rental_income(
        raw["bussefarminc"]
    )
    return donor.loc[donor[_DONOR_WEIGHT_COLUMN] > 0].reset_index(drop=True)


def _recipient_cps_race(person: pd.DataFrame) -> np.ndarray:
    """Map raw CPS race/Hispanic-origin onto the SCF ``cps_race`` coding."""

    race = pd.to_numeric(person["PRDTRACE"], errors="coerce").fillna(0)
    hispanic = pd.to_numeric(person["PRDTHSP"], errors="coerce").fillna(0)
    result = np.full(len(person), 7.0, dtype=np.float64)  # Other
    result[(race == 1).to_numpy()] = 1.0  # White
    result[(race == 2).to_numpy()] = 2.0  # Black
    result[(race == 4).to_numpy()] = 4.0  # Asian
    result[(hispanic > 0).to_numpy()] = 3.0  # Hispanic overrides race
    return result


def _sum_present(person: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """Sum the numeric columns that are present, treating absence as 0."""

    total = np.zeros(len(person), dtype=np.float64)
    for column in columns:
        if column in person.columns:
            total = total + pd.to_numeric(person[column], errors="coerce").fillna(
                0.0
            ).to_numpy(dtype=np.float64)
    return total


#: Person income components summed into each SCF income predictor, matching
#: the SCF summary extract's household income aggregates on the recipient's
#: own (person-grain) income.
_RECIPIENT_INTEREST_DIVIDEND_COLUMNS = (
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
)
_RECIPIENT_SS_PENSION_COLUMNS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
)
#: SCF ``bussefarminc`` counterpart, by the IRS lines the SCF questions name.
#: X5704 is Form 1040 Schedule 1 lines 3 and 6: Schedule C (non-SSTB and SSTB
#: self-employment, which are disjoint leaves) and Schedule F farm operations.
#: X5714 is line 5, Schedule E: rents and royalties, partnership and S-corp
#: income, estates and trusts, and farm rent. ``passive_partnership_s_corp_income``
#: and ``partnership_self_employment_net_earnings`` classify income already in
#: these leaves, and ``farm_income`` is Schedule J averaging, so none is added.
#: On ACS rows ``acs_self_employment_identity_gate`` requires all of ``SEMP``
#: to sit on one Schedule C leaf and none on farm operations, so farm income is
#: counted once on either spine. ASEC rows carry only Schedule C, F and rent:
#: partnership, S-corp, SSTB, estate and farm-rent leaves come from PUF
#: records, and ASEC survivor payments from estates and trusts (``SUR_SC1`` or
#: ``SUR_SC2`` == 8, amounts ``SUR_VAL1`` and ``SUR_VAL2``) are not carried at
#: all.
_RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS = (
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
    "farm_operations_income",
    "rental_income",
    "partnership_income",
    "s_corp_income",
    "estate_income",
    "farm_rent_income",
)

#: Raw/derived recipient person columns the predictor construction reads.
US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "age",
    "is_female",
    "PRDTRACE",
    "PRDTHSP",
    "A_MARITL",
    "PEPAR1",
    "PEPAR2",
    "PH_SEQ",
    "A_LINENO",
    "employment_income_before_lsr",
    _HOUSEHOLD_ID_COLUMN,
)


def _household_head_mask(person: pd.DataFrame) -> np.ndarray:
    """Use the same reference person for SCF draws, SIPP draws and the audit."""

    return household_head_carrier_mask(person)


def _household_head_predictor_table(person: pd.DataFrame) -> pd.DataFrame:
    """Build the person-grain predictor table the QRF draws from.

    One row per person: the person's own demographics and their own
    (person-level) income components. The retired pipeline predicted the SCF
    model onto the CPS *person* frame using each person's own characteristics
    and then kept only the reference person's draw (the head-carry applied to
    the output, not the predictors). Conditioning on the applicant's own
    income — not a household total — is what keeps a low-income head who
    happens to live with a higher earner from being assigned that earner's
    asset profile and wrongly failing the SSI resource test.
    """

    missing = [
        column
        for column in US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS
        if column not in person.columns
    ]
    if missing:
        raise ValueError(
            f"US SCF-wealth imputation requires recipient person column(s): {missing}."
        )

    features = pd.DataFrame(index=person.index)
    features["age"] = pd.to_numeric(person["age"], errors="coerce").fillna(0.0)
    features["is_female"] = (
        person["is_female"].astype(float)
        if person["is_female"].dtype != object
        else pd.to_numeric(person["is_female"], errors="coerce").fillna(0.0)
    )
    features["cps_race"] = _recipient_cps_race(person)
    features["is_married"] = (
        pd.to_numeric(person["A_MARITL"], errors="coerce").isin([1, 2, 3])
    ).to_numpy(dtype=np.float64)
    # Keyed on the frame's household: this runs on the assembled, cloned
    # frame, where PH_SEQ repeats (a support clone keeps its source's PH_SEQ
    # and line numbers; pooled ASEC and ACS rows can share one).
    features["own_children_in_household"] = _own_children_in_household(
        person, household_column=_HOUSEHOLD_ID_COLUMN
    )
    features["employment_income"] = np.maximum(
        pd.to_numeric(person["employment_income_before_lsr"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64),
        0.0,
    )
    features["interest_dividend_income"] = _sum_present(
        person, _RECIPIENT_INTEREST_DIVIDEND_COLUMNS
    )
    features["social_security_pension_income"] = _sum_present(
        person, _RECIPIENT_SS_PENSION_COLUMNS
    )
    features["business_farm_rental_income"] = _sum_present(
        person, _RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS
    )
    return features.loc[:, list(SCF_FINANCIAL_ASSET_PREDICTORS)]


def _draw_us_scf_targets(
    person: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    predictors: tuple[str, ...],
    targets: tuple[str, ...],
    seed: int,
    n_estimators: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Draw SCF household targets for one reference person per household."""

    from microcosm.fit import QRF

    donor_missing = [
        column
        for column in (*predictors, *targets, _DONOR_WEIGHT_COLUMN)
        if column not in donor.columns
    ]
    if donor_missing:
        raise ValueError(f"SCF donor table missing column(s): {donor_missing}.")

    fit_frame = donor.loc[
        :,
        [*predictors, *targets, _DONOR_WEIGHT_COLUMN],
    ].copy()
    for column in (*predictors, *targets):
        fit_frame[column] = pd.to_numeric(fit_frame[column], errors="coerce")
        if not np.isfinite(fit_frame[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"SCF donor column {column!r} contains nonfinite values.")

    fitted = QRF(n_estimators=int(n_estimators), seed=int(seed)).fit(
        fit_frame,
        predictors=list(predictors),
        targets=list(targets),
        weights=_DONOR_WEIGHT_COLUMN,
    )
    head_mask = _household_head_mask(person)
    head_features = _household_head_predictor_table(person).loc[
        head_mask, list(predictors)
    ]
    return fitted.predict(head_features), head_mask


def impute_us_scf_financial_assets(
    person: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    seed: int,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> pd.DataFrame:
    """Impute the three SSI financial-asset columns onto a person table.

    Fits the regime-gated weighted QRF on the SCF donor (weighted by the
    donor's survey weight), draws one liquid-wealth vector per household from
    the household head's characteristics, and carries it onto the head; every
    other household member takes $0 (the head-carry grain the module
    docstring documents).

    Args:
        person: The recipient person table (must carry the source columns in
            ``US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS``).
        donor: An SCF financial-asset donor table (as from
            :func:`load_scf_2022_financial_asset_donor`).
        seed: Imputation seed (drives the QRF fit and the draw).
        n_estimators: Forest size per target.

    Returns:
        A DataFrame indexed like ``person`` with the three output columns,
        each non-negative float64 and zero off the household heads.
    """

    drawn, head_mask = _draw_us_scf_targets(
        person,
        donor,
        predictors=SCF_FINANCIAL_ASSET_PREDICTORS,
        targets=US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        seed=seed,
        n_estimators=n_estimators,
    )
    result = pd.DataFrame(index=person.index)
    head_positions = np.flatnonzero(head_mask)
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        values = np.zeros(len(person), dtype=np.float64)
        values[head_positions] = np.maximum(
            np.asarray(drawn[column], dtype=np.float64), 0.0
        )
        result[column] = values
    return result


def financial_asset_source_is_scf(
    household_ids: pd.Series | np.ndarray,
    *,
    seed: int,
    time_period: int,
    scf_probability: float = FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
    sipp_required: np.ndarray | None = None,
) -> np.ndarray:
    """Draw one reproducible financial-asset source per household.

    Household ids are sorted before drawing, so reordering people does not
    change a household's source.  The build seed and period feed a dedicated
    #374 seed stream; the returned mask is therefore independent of either
    source model's QRF draw stream.

    ``sipp_required``, aligned with ``household_ids``, marks households that
    always take the SIPP vector: those reporting SNAP, because only the SIPP
    model conditions on receipt and the SCF summary extract records none
    (#1712). Every household still takes its draw, so the others keep the
    source they would have had without the override.
    """

    probability = float(scf_probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("scf_probability must lie in [0, 1].")
    numeric_ids = pd.to_numeric(pd.Series(household_ids), errors="coerce")
    ids = numeric_ids.to_numpy()
    if numeric_ids.isna().any() or not np.isfinite(ids).all():
        raise ValueError("Financial-asset source selection requires household ids.")
    unique_ids = np.unique(ids)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), int(time_period), 374])
    )
    source_by_household = pd.Series(
        rng.random(len(unique_ids)) < probability,
        index=unique_ids,
    )
    selected = source_by_household.reindex(ids)
    if selected.isna().any():  # pragma: no cover - guarded by the same id vector.
        raise ValueError("Financial-asset source selection failed to map a household.")
    source_is_scf = selected.to_numpy(dtype=bool)
    if sipp_required is None:
        return source_is_scf
    required = np.asarray(sipp_required, dtype=bool)
    if required.shape != source_is_scf.shape:
        raise ValueError(
            "sipp_required must align with household_ids: "
            f"{required.shape} against {source_is_scf.shape}."
        )
    return source_is_scf & ~required


def impute_us_sipp_scf_financial_assets(
    person: pd.DataFrame,
    scf_donor: pd.DataFrame,
    sipp_donor: pd.DataFrame,
    *,
    seed: int,
    time_period: int,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> pd.DataFrame:
    """Blend complete SIPP or SCF leaf vectors at recipient-household grain.

    Both source models first produce their own reference-person-carried
    vectors.  A single seeded household mask then chooses all three columns
    from one of those vectors.  Scalar diagnostics in
    :data:`FINANCIAL_ASSET_BLEND_AUDIT_KEY` let the release gate compare the
    shipped blend with its parallel SCF-only draw without persisting a
    policy-facing source-indicator column.
    """

    scf = impute_us_scf_financial_assets(
        person,
        scf_donor,
        seed=int(seed),
        n_estimators=int(n_estimators),
    )
    sipp = impute_us_sipp_financial_assets(
        person,
        sipp_donor,
        seed=int(seed),
        n_estimators=int(n_estimators),
    )
    head_mask = _household_head_mask(person)
    head_positions = np.flatnonzero(head_mask)
    head_household_ids = person.loc[head_mask, _HOUSEHOLD_ID_COLUMN]
    head_snap_reported = recipient_household_snap_reported(person)[head_mask].astype(
        bool
    )
    head_source_is_scf = financial_asset_source_is_scf(
        head_household_ids,
        seed=int(seed),
        time_period=int(time_period),
        sipp_required=head_snap_reported,
    )
    source_is_scf = np.zeros(len(person), dtype=bool)
    source_is_scf[head_positions] = head_source_is_scf

    result = pd.DataFrame(index=person.index)
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        result[column] = np.where(
            source_is_scf,
            scf[column].to_numpy(dtype=np.float64),
            sipp[column].to_numpy(dtype=np.float64),
        )

    scf_head_bank = scf.loc[head_mask, "bank_account_assets"].to_numpy(dtype=np.float64)
    result.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = _blend_audit(
        person,
        result,
        seed,
        time_period,
        head_mask,
        head_snap_reported,
        head_source_is_scf,
        float(np.mean(scf_head_bank <= _BANK_LOW_TAIL_THRESHOLD))
        if len(scf_head_bank)
        else float("nan"),
    )
    return result


def _blend_audit(
    person: pd.DataFrame,
    assets: pd.DataFrame,
    seed: int,
    time_period: int,
    head_mask: np.ndarray,
    head_snap_reported: np.ndarray,
    head_source_is_scf: np.ndarray,
    scf_only_low_tail: float | None,
) -> dict[str, object]:
    """Bind the diagnostics and the complete assignment independently of row order."""
    blended_head_bank = assets.loc[head_mask, "bank_account_assets"].to_numpy(
        dtype=np.float64
    )
    selected_scf_bank = blended_head_bank[head_source_is_scf]
    selected_sipp_bank = blended_head_bank[~head_source_is_scf]

    def _median_or_nan(values: np.ndarray) -> float:
        return float(np.median(values)) if len(values) else float("nan")

    household_count = len(head_source_is_scf)
    scf_count = int(np.count_nonzero(head_source_is_scf))
    sipp_count = household_count - scf_count
    audit = {
        "schema_version": _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
        "seed": int(seed),
        "time_period": int(time_period),
        "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
        "scf_predictors": list(SCF_FINANCIAL_ASSET_PREDICTORS),
        "snap_reported_household_count": int(np.count_nonzero(head_snap_reported)),
        "household_count": household_count,
        "scf_household_count": scf_count,
        "sipp_household_count": sipp_count,
        "scf_household_share": (
            float(scf_count / household_count) if household_count else float("nan")
        ),
        "scf_share_among_households_not_reporting_snap": (
            float(scf_count / (household_count - int(head_snap_reported.sum())))
            if household_count > int(head_snap_reported.sum())
            else float("nan")
        ),
        "bank_low_tail_threshold": _BANK_LOW_TAIL_THRESHOLD,
        "scf_only_bank_low_tail_share": scf_only_low_tail,
        "blended_bank_low_tail_share": (
            float(np.mean(blended_head_bank <= _BANK_LOW_TAIL_THRESHOLD))
            if household_count
            else float("nan")
        ),
        "scf_selected_bank_median": _median_or_nan(selected_scf_bank),
        "sipp_selected_bank_median": _median_or_nan(selected_sipp_bank),
    }
    # Hash each member together with their household and holdings. Only the
    # carrier has a source, but an edit to a non-carrier must also invalidate it.
    rows = person[[_HOUSEHOLD_ID_COLUMN, "person_id"]].copy()
    rows["carrier"] = head_mask
    rows["snap"] = False
    rows.loc[head_mask, "snap"] = head_snap_reported
    rows["scf"] = False
    rows.loc[head_mask, "scf"] = head_source_is_scf
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        rows[column] = assets[column].to_numpy(dtype=np.float64)
    hashes = pd.util.hash_pandas_object(rows, index=False).to_numpy(dtype="<u8")
    audit["assignment_sha256"] = _sha256_hexdigest(
        json.dumps(audit, sort_keys=True).encode() + np.sort(hashes).tobytes()
    )
    return audit


def impute_us_scf_net_worth(
    person: pd.DataFrame,
    household: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    seed: int,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> pd.Series:
    """Impute signed SCF net worth and align it to household-table order.

    The retired source imputer treats SCF ``networth`` as a direct QRF anchor,
    predicts at person grain, and keeps one reference-person value for each
    household. Its internal component reconciliation is constructed to equal
    this anchor. This port persists that policy-facing household result without
    exposing the construction-only ``scf_*`` components.
    """

    if "household_id" not in household:
        raise ValueError("US SCF net-worth imputation requires household_id.")
    drawn, head_mask = _draw_us_scf_targets(
        person,
        donor,
        predictors=SCF_WEALTH_PREDICTORS,
        targets=US_SCF_NET_WORTH_OUTPUT_COLUMNS,
        seed=seed,
        n_estimators=n_estimators,
    )
    reference_household_ids = person.loc[head_mask, _HOUSEHOLD_ID_COLUMN].to_numpy()
    if pd.Series(reference_household_ids).duplicated().any():
        raise ValueError(
            "US SCF net-worth imputation produced duplicate reference households."
        )
    values = pd.to_numeric(drawn["net_worth"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(values).all():
        raise ValueError("US SCF net-worth predictions contain nonfinite values.")
    by_household = pd.Series(values, index=reference_household_ids)
    household_ids = household["household_id"].to_numpy()
    aligned = by_household.reindex(household_ids)
    if aligned.isna().any():
        missing = household_ids[aligned.isna().to_numpy()][:5].tolist()
        raise ValueError(
            f"US SCF net-worth imputation does not cover household id(s) {missing}."
        )
    return pd.Series(
        aligned.to_numpy(dtype=np.float64),
        index=household.index,
        name="net_worth",
    )


def _financial_assets_carry_signal(person: pd.DataFrame) -> bool:
    """Whether the persisted financial-asset surface is trustworthy as-is.

    Nonfinite values mark a corrupted surface and force re-imputation. The
    engine-default check is JOINT across the three leaves: a surface where
    every leaf is constant (the all-zero engine default) must be re-imputed,
    but a single legitimately constant leaf must not force a redraw. Most
    SCF households hold neither direct bonds nor savings bonds, so a small
    frame can legitimately draw an all-zero bond column. A
    per-leaf nonconstancy test made pass-through platform-dependent (the
    #510 CI failure) and would silently redraw small production chunks;
    flattened cross-leaf uniqueness would accept three DISTINCT constant
    leaves, so the check requires at least one genuinely nonconstant leaf.
    """

    any_nonconstant = False
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        values = pd.to_numeric(person[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if len(values) != len(person) or not np.isfinite(values).all():
            return False
        if np.unique(values).size >= 2:
            any_nonconstant = True
    return any_nonconstant


def _net_worth_carries_signal(household: pd.DataFrame) -> bool:
    """Whether persisted household net worth is finite and nonconstant."""

    if "net_worth" not in household:
        return False
    values = pd.to_numeric(household["net_worth"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    return (
        len(values) == len(household)
        and bool(np.isfinite(values).all())
        and np.unique(values).size > 1
        and bool((values != 0).any())
    )


def _current_blend_audit(
    person: pd.DataFrame,
    seed: int,
    time_period: int,
    scf_only_low_tail: float | None,
) -> dict[str, object]:
    head = _household_head_mask(person)
    snap = recipient_household_snap_reported(person)[head].astype(bool)
    source = financial_asset_source_is_scf(
        person.loc[head, _HOUSEHOLD_ID_COLUMN],
        seed=seed,
        time_period=time_period,
        sipp_required=snap,
    )
    return _blend_audit(
        person, person, seed, time_period, head, snap, source, scf_only_low_tail
    )


def _blend_audit_matches(
    person: pd.DataFrame,
    *,
    seed: int,
    time_period: int,
) -> bool:
    audit = person.attrs.get(FINANCIAL_ASSET_BLEND_AUDIT_KEY)
    if not isinstance(audit, Mapping):
        return False
    try:
        # The parallel SCF-only draw is unavailable at replay. Its recorded
        # low tail is covered by the digest. All other fields are reproducible.
        baseline = audit["scf_only_bank_low_tail_share"]
        if baseline is not None and (
            type(baseline) is not float or not 0 <= baseline <= 1
        ):
            return False
        expected = _current_blend_audit(person, seed, time_period, baseline)
        # Compare scalar types too, allowing matching NaNs for empty selections.
        return json.dumps(dict(audit), sort_keys=True) == json.dumps(
            expected, sort_keys=True
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


@fragmentation_warnings_silenced()
def with_us_scf_wealth_inputs(
    frame: Frame,
    *,
    seed: int,
    time_period: int,
    scf_donor: pd.DataFrame,
    sipp_donor: pd.DataFrame | None = None,
) -> Frame:
    """Impute blended financial assets and SCF-anchored household net worth.

    A frame already carrying all three person outputs and household net worth
    with nonconstant signal passes through untouched (idempotent). When a SIPP
    donor is supplied, the frame must also carry the matching blend audit;
    this makes a former SCF-only checkpoint heal into the #374 blend. Missing
    or default-valued surfaces are independently healed, so an existing asset
    draw is not replaced merely because net worth is new.

    Args:
        frame: A US-schema frame whose person table carries the recipient
            source columns.
        seed: Build-wide imputation seed.
        time_period: The dataset's time period, used with ``seed`` for the
            household source selector.
        scf_donor: The SCF financial-asset donor table (from
            :func:`load_scf_2022_financial_asset_donor`).
        sipp_donor: Optional SIPP financial-asset donor table. Supplying it
            enables the seeded 50/50 SIPP/SCF blend; omitting it preserves the
            historical SCF-only behavior for existing callers.

    Returns:
        A new frame whose person table carries all three asset columns and
        whose household table carries signed ``net_worth``.

    Raises:
        ValueError: If the frame is not US-schema.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US SCF-wealth inputs require the US schema.")
    # Load (and validate) the manifest stage for provenance even when the
    # imputation is skipped, so a manifest/runtime drift fails loudly.
    us_scf_wealth_stage_spec()
    person = frame.table("person")
    household = frame.table("household")
    have_all_assets = all(
        column in person.columns for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
    )
    blend_requested = sipp_donor is not None
    blend_carries_signal = not blend_requested or _blend_audit_matches(
        person,
        seed=int(seed),
        time_period=int(time_period),
    )
    assets_carry_signal = (
        have_all_assets
        and _financial_assets_carry_signal(person)
        and blend_carries_signal
    )
    net_worth_carries_signal = _net_worth_carries_signal(household)
    if assets_carry_signal and net_worth_carries_signal:
        return frame

    tables = {
        entity: copy_for_pandas_writes(frame.table(entity)) for entity in frame.entities
    }
    if not assets_carry_signal:
        if sipp_donor is None:
            imputed_assets = impute_us_scf_financial_assets(
                person,
                scf_donor,
                seed=int(seed),
            )
        else:
            imputed_assets = impute_us_sipp_scf_financial_assets(
                person,
                scf_donor,
                sipp_donor,
                seed=int(seed),
                time_period=int(time_period),
            )
        for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
            tables["person"][column] = imputed_assets[column].to_numpy(dtype=np.float64)
        if FINANCIAL_ASSET_BLEND_AUDIT_KEY in imputed_assets.attrs:
            audit = dict(imputed_assets.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
            if "assignment_sha256" not in audit:
                # Bind fresh draws even when the producer only supplies settings.
                audit = _current_blend_audit(
                    tables["person"],
                    seed,
                    time_period,
                    audit.get("scf_only_bank_low_tail_share"),
                )
            tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = audit
        else:
            tables["person"].attrs.pop(FINANCIAL_ASSET_BLEND_AUDIT_KEY, None)
    if not net_worth_carries_signal:
        tables["household"]["net_worth"] = impute_us_scf_net_worth(
            person,
            household,
            scf_donor,
            seed=int(seed),
        ).to_numpy(dtype=np.float64)
    return frame.replace_tables(**tables)


def us_scf_wealth_summary(
    frame: Frame,
    *,
    bank_nonzero_share_band: tuple[float, float],
    bond_nonzero_share_band: tuple[float, float],
    net_worth_negative_share_band: tuple[float, float],
    net_worth_nonzero_share_band: tuple[float, float],
    net_worth_positive_share_band: tuple[float, float],
    stock_nonzero_share_band: tuple[float, float],
) -> dict[str, object]:
    """Weighted financial-asset and net-worth diagnostics."""

    person = frame.table("person")
    household = frame.table("household")
    blend_audit = person.attrs.get(FINANCIAL_ASSET_BLEND_AUDIT_KEY)
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    total_weight = float(weights.sum())
    household_weights = np.asarray(
        frame.resolve_weights("household").values, dtype=np.float64
    )
    total_household_weight = float(household_weights.sum())

    def _nonzero_share(column: str) -> float:
        values = pd.to_numeric(person[column], errors="coerce").fillna(0.0).to_numpy()
        positive = values > 0
        return (
            float(weights[positive].sum()) / total_weight if total_weight > 0 else 0.0
        )

    def _mean_positive(column: str) -> float:
        values = pd.to_numeric(person[column], errors="coerce").fillna(0.0).to_numpy()
        positive = values > 0
        positive_weight = float(weights[positive].sum())
        return (
            float(np.average(values[positive], weights=weights[positive]))
            if positive_weight > 0
            else 0.0
        )

    unique_counts = {
        column: int(pd.to_numeric(person[column], errors="coerce").dropna().nunique())
        for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
        if column in person.columns
    }
    net_worth = (
        pd.to_numeric(household["net_worth"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if "net_worth" in household
        else np.asarray([], dtype=np.float64)
    )
    finite_net_worth = np.isfinite(net_worth)

    def _net_worth_share(mask: np.ndarray) -> float:
        return (
            float(household_weights[mask].sum()) / total_household_weight
            if total_household_weight > 0 and len(mask) == len(household_weights)
            else 0.0
        )

    return {
        "bank_account_assets_nonzero_share": _nonzero_share("bank_account_assets")
        if "bank_account_assets" in person.columns
        else 0.0,
        "stock_assets_nonzero_share": _nonzero_share("stock_assets")
        if "stock_assets" in person.columns
        else 0.0,
        "bond_assets_nonzero_share": _nonzero_share("bond_assets")
        if "bond_assets" in person.columns
        else 0.0,
        "bank_account_assets_mean_positive": _mean_positive("bank_account_assets")
        if "bank_account_assets" in person.columns
        else 0.0,
        "bank_nonzero_share_band": list(bank_nonzero_share_band),
        "stock_nonzero_share_band": list(stock_nonzero_share_band),
        "bond_nonzero_share_band": list(bond_nonzero_share_band),
        "unique_counts": unique_counts,
        "net_worth_unique_count": int(
            pd.to_numeric(household["net_worth"], errors="coerce").dropna().nunique()
        )
        if "net_worth" in household
        else 0,
        "net_worth_nonfinite": int(np.count_nonzero(~np.isfinite(net_worth))),
        "net_worth_nonzero_share": _net_worth_share(
            finite_net_worth & (net_worth != 0)
        ),
        "net_worth_positive_share": _net_worth_share(
            finite_net_worth & (net_worth > 0)
        ),
        "net_worth_negative_share": _net_worth_share(
            finite_net_worth & (net_worth < 0)
        ),
        "net_worth_weighted_total": float(
            np.sum(np.where(finite_net_worth, net_worth, 0.0) * household_weights)
        )
        if len(net_worth) == len(household_weights)
        else 0.0,
        "net_worth_nonzero_share_band": list(net_worth_nonzero_share_band),
        "net_worth_positive_share_band": list(net_worth_positive_share_band),
        "net_worth_negative_share_band": list(net_worth_negative_share_band),
        "financial_asset_blend": (
            dict(blend_audit) if isinstance(blend_audit, Mapping) else None
        ),
    }


# The gate takes ``bank_nonzero_share_band``, ``stock_nonzero_share_band`` and
# ``bond_nonzero_share_band`` from its entry in us/checks.json.
# These bands check weighted person shares. The historical eCPS reference
# gives unweighted record shares (bank 0.54, stock 0.16, bond 0.03). SCF
# certificates of deposit and savings bonds can raise the bank and bond
# shares respectively.
#
# The gate takes ``net_worth_nonzero_share_band``,
# ``net_worth_positive_share_band`` and ``net_worth_negative_share_band`` from
# its entry in us/checks.json.
# Household net worth is nearly always nonzero and legitimately signed. The
# pinned eCPS nonzero share is 0.997241; the SHA-pinned SCF donor is 0.996678
# nonzero, 0.921249 positive, and 0.075429 negative by survey weight.
def us_scf_wealth_signal_gate(
    frame: Frame,
    *,
    require_sipp_blend: bool = False,
    bank_nonzero_share_band: tuple[float, float],
    bond_nonzero_share_band: tuple[float, float],
    net_worth_negative_share_band: tuple[float, float],
    net_worth_nonzero_share_band: tuple[float, float],
    net_worth_positive_share_band: tuple[float, float],
    scf_source_share_band: tuple[float, float],
    stock_nonzero_share_band: tuple[float, float],
) -> GateResult:
    """Require financial assets and net worth to carry plausible distributions.

    Fails when a column is missing or constant, or when a weighted
    nonzero-share leaves its plausibility band — each of which reproduces
    the everyone-has-$0-resources failure of microcosm #356 (SSI resource-test
    reforms silently score $0).
    """

    person = frame.table("person")
    missing = [
        column
        for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
        if column not in person.columns
    ]
    missing_household = [
        column
        for column in US_SCF_NET_WORTH_OUTPUT_COLUMNS
        if column not in frame.table("household")
    ]
    if missing or missing_household:
        return GateResult(
            name="scf_wealth_signal",
            passed=False,
            failures=(
                f"person columns missing: {missing}; household columns missing: "
                f"{missing_household}.",
            ),
            details={
                "missing_person": missing,
                "missing_household": missing_household,
            },
        )

    summary = us_scf_wealth_summary(
        frame,
        bank_nonzero_share_band=bank_nonzero_share_band,
        bond_nonzero_share_band=bond_nonzero_share_band,
        net_worth_negative_share_band=net_worth_negative_share_band,
        net_worth_nonzero_share_band=net_worth_nonzero_share_band,
        net_worth_positive_share_band=net_worth_positive_share_band,
        stock_nonzero_share_band=stock_nonzero_share_band,
    )
    failures: list[str] = []
    for column, count in summary["unique_counts"].items():
        if count < 2:
            failures.append(
                f"{column}: constant column (one observed value) — the "
                "financial-asset surface carries no signal."
            )
    for share_key, band, label in (
        ("bank_account_assets_nonzero_share", bank_nonzero_share_band, "bank"),
        ("stock_assets_nonzero_share", stock_nonzero_share_band, "stock"),
        ("bond_assets_nonzero_share", bond_nonzero_share_band, "bond"),
    ):
        share = float(summary[share_key])
        low, high = band
        if not (low <= share <= high):
            failures.append(
                f"{label} nonzero share {share:.3f} outside plausibility band "
                f"[{low}, {high}]."
            )
    if int(summary["net_worth_nonfinite"]):
        failures.append(
            f"net_worth: {summary['net_worth_nonfinite']} nonfinite value(s)."
        )
    if int(summary["net_worth_unique_count"]) < 2:
        failures.append("net_worth: constant column carries no signal.")
    for share_key, band, label in (
        (
            "net_worth_nonzero_share",
            net_worth_nonzero_share_band,
            "nonzero",
        ),
        (
            "net_worth_positive_share",
            net_worth_positive_share_band,
            "positive",
        ),
        (
            "net_worth_negative_share",
            net_worth_negative_share_band,
            "negative",
        ),
    ):
        share = float(summary[share_key])
        low, high = band
        if not low <= share <= high:
            failures.append(
                f"net_worth {label} share {share:.3f} outside plausibility "
                f"band [{low}, {high}]."
            )
    if require_sipp_blend:
        audit = summary["financial_asset_blend"]
        if not isinstance(audit, Mapping):
            failures.append(
                "SIPP/SCF blend audit is missing; assets may still be SCF-only."
            )
        elif (
            type(audit.get("seed")) is not int
            or type(audit.get("time_period")) is not int
            or type(audit.get("scf_only_bank_low_tail_share")) is not float
        ):
            failures.append(
                "SIPP/SCF blend audit lacks valid settings or SCF baseline."
            )
        else:
            if not _blend_audit_matches(
                person, seed=audit["seed"], time_period=audit["time_period"]
            ):
                failures.append(
                    "SIPP/SCF blend audit does not match current holdings or assignment."
                )
                try:
                    audit_expected = _current_blend_audit(
                        person,
                        audit["seed"],
                        audit["time_period"],
                        audit["scf_only_bank_low_tail_share"],
                    )
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    failures.append(f"SIPP/SCF blend audit cannot be verified: {error}")
                    return GateResult(
                        name="scf_wealth_signal",
                        passed=False,
                        failures=tuple(failures),
                        details=summary,
                    )
                for key in (
                    "household_count",
                    "scf_household_count",
                    "sipp_household_count",
                ):
                    if (
                        type(audit.get(key)) is not int
                        or audit[key] != audit_expected[key]
                    ):
                        failures.append(
                            "SIPP/SCF blend audit source counts do not match "
                            "the seeded household selector."
                        )
                        break
                audit = audit_expected
            household_count = audit["household_count"]
            scf_count = audit["scf_household_count"]
            sipp_count = audit["sipp_household_count"]
            if household_count <= 0 or scf_count <= 0 or sipp_count <= 0:
                failures.append(
                    "SIPP/SCF blend did not select both sources: "
                    f"households={household_count}, SCF={scf_count}, "
                    f"SIPP={sipp_count}."
                )
            # SNAP-reporting households always take SIPP (#1712), so the
            # seeded 50/50 draw is tested on the households free to take
            # either source.
            scf_share = audit["scf_share_among_households_not_reporting_snap"]
            low, high = scf_source_share_band
            if not np.isfinite(scf_share) or not low <= scf_share <= high:
                failures.append(
                    f"SCF source share {scf_share:.3f} among households not "
                    f"reporting SNAP is outside the seeded blend band [{low}, {high}]."
                )
            if scf_count > 0 and sipp_count > 0:
                actual_scf_median = audit["scf_selected_bank_median"]
                actual_sipp_median = audit["sipp_selected_bank_median"]
                if actual_sipp_median >= actual_scf_median:
                    failures.append(
                        "SIPP-selected household bank median is not below the "
                        f"SCF-selected median: SIPP=${actual_sipp_median:,.2f}, "
                        f"SCF=${actual_scf_median:,.2f}."
                    )
            scf_only_low_tail = audit["scf_only_bank_low_tail_share"]
            actual_blended_low_tail = audit["blended_bank_low_tail_share"]
            if (
                not np.isfinite(scf_only_low_tail)
                or not np.isfinite(actual_blended_low_tail)
                or actual_blended_low_tail <= scf_only_low_tail
            ):
                failures.append(
                    "Blended bank-asset low-tail share did not increase over "
                    f"SCF-only at ${_BANK_LOW_TAIL_THRESHOLD:,.0f}: "
                    f"blend={actual_blended_low_tail:.3f}, "
                    f"SCF-only={scf_only_low_tail:.3f}."
                )
    return GateResult(
        name="scf_wealth_signal",
        passed=not failures,
        failures=tuple(failures),
        details=summary,
    )
