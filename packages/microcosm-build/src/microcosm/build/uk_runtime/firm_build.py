"""A local UK firm build: generated firms to a policyengine-uk table on disk.

``build_uk_firm_dataset`` runs the experimental firm pipeline end to end:

1. ``read_uk_firm_source_data`` reads the processed ONS/HMRC tables;
2. ``generate_uk_firm_population`` draws and calibrates the firms, with VAT
   liability from the ``rules`` it is given;
3. ``assign_uk_firm_attributes`` draws ONS region and legal status;
4. with a ``paybill_dir``, ``assign_uk_firm_paybill`` sets ``firm_paybill``
   to employees times the ONS ASHE section mean annual gross pay;
   with ``employment_allowance``, ``assign_uk_firm_employment_allowance``
   sets the assumed Employment Allowance flags;
5. ``to_policyengine_uk_firm_table`` exports policyengine-uk firm columns;
6. ``validate_uk_firm_table`` checks the table.

It writes ``uk_firms.parquet``, ``uk_firms.receipt.json`` and
``uk_firms.calibration_diagnostics.json`` to the output directory, with the
consumption shares when they are asked for, and nothing else: there is no
publication, staging or upload path. The diagnostics are the solve's, in the
shared schema; the receipt does not mention them.
The receipt holds the sha256 of each input file the generator read, keyed by
its role (``inputs.processed``), which ``validation`` scores are in-sample
fits and which are held out (``validation_basis``), the rule
period with a note on how it treats mid-year changes, the years the source
data describe (``data_years``, which can lag the rule period: the frame's
sources for a checked vintage, then one entry per input group read, from
``UK_FIRM_INPUT_DATA_YEARS``), the
configuration's JSON-safe fields, the output's hash and shape, the
calibration's accuracy figures, the attribute fallback counts and the
provenance the rules reported; with a ``paybill_dir``, also the paybill CSV's
hash (``inputs.paybill``), the paybill fallback counts, the weighted
paybill, its in-frame split (``uk_firm_paybill_in_frame``) and its status
(``uk_firm_paybill``). Without one, the receipt has no paybill key at all.
With ``employment_allowance``, it also holds the flags' status, method and
weighted counts of firms where each flag is true (``uk_firm_employment_allowance``).
It holds no timestamp, hostname or absolute path, so two builds from the same inputs write the same receipt.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.firms import FIRM_ENTITY, firm_frame, replace_firm_table
from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_abs_check import (
    read_uk_firm_abs_check_source,
    uk_firm_abs_check_record,
)
from microcosm.build.uk_runtime.firm_attributes import (
    UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE,
    UK_FIRM_LEGAL_STATUS_TURNOVER_FILE,
    UK_FIRM_REGION_TURNOVER_FILE,
    assign_uk_firm_attributes,
    read_uk_firm_attribute_source_data,
    uk_firm_attribute_fallback_counts,
)
from microcosm.build.uk_runtime.firm_consumption import (
    UK_FIRM_CONSUMPTION_COLUMNS,
    UK_FIRM_CONSUMPTION_METHOD,
    UK_FIRM_CONSUMPTION_STATUS,
    check_uk_table3_consumer_trends,
    read_uk_firm_supply_use_source,
    uk_firm_consumption_sales,
    uk_firm_division_coicop_shares,
    uk_firm_household_sales_by_coicop,
    uk_household_purchases_supply_decomposition,
)
from microcosm.build.uk_runtime.firm_diagnostics import (
    UK_FIRM_DIAGNOSTICS_FILE,
    write_uk_firm_calibration_diagnostics,
)
from microcosm.build.uk_runtime.firm_employment_allowance import (
    UK_FIRM_EMPLOYMENT_ALLOWANCE_COLUMNS,
    UK_FIRM_EMPLOYMENT_ALLOWANCE_METHOD,
    UK_FIRM_EMPLOYMENT_ALLOWANCE_STATUS,
    assign_uk_firm_employment_allowance,
)
from microcosm.build.uk_runtime.firm_employment_allowance_takeup import (
    UK_FIRM_EA_TAKEUP_METHOD,
    UK_FIRM_EA_TAKEUP_STATUS,
    assign_uk_firm_employment_allowance_takeup,
    read_uk_firm_employment_allowance_takeup,
    uk_firm_employment_allowance_takeup_held_out,
)
from microcosm.build.uk_runtime.firm_generation import (
    HMRC_BAND_COLUMNS,
    UKFirmGenerationConfig,
    UKFirmSourceData,
    generate_uk_firm_population,
    read_uk_firm_source_data,
    uk_firm_target_values,
)
from microcosm.build.uk_runtime.firm_headcount import (
    UK_FIRM_HEADCOUNT_METHOD,
    UK_FIRM_HEADCOUNT_STATUS,
    UK_FIRM_LARGE_HEADCOUNT_METHOD,
    UK_FIRM_MID_HEADCOUNT_METHOD,
    read_uk_firm_bpe_source,
    redraw_uk_firm_small_headcount,
    remap_uk_firm_large_headcount,
    remap_uk_firm_mid_headcount,
    uk_firm_bpe_size_band_reconciliation,
    uk_firm_employees,
    uk_firm_small_headcount_diagnostics,
)
from microcosm.build.uk_runtime.firm_headcount_turnover_pairing import (
    apply_uk_firm_headcount_turnover_pairing,
)
from microcosm.build.uk_runtime.firm_large_firm_stratum import (
    UK_FIRM_LARGE_FIRM_STRATUM_KEYS,
    UKFirmLargeFirmStratum,
    UKFirmLargeFirmStratumInputs,
    build_uk_firm_large_firm_stratum,
    hold_uk_firm_large_firm_stratum_public_staff,
    net_uk_firm_large_firm_stratum_rd_credit,
    read_uk_firm_bpe_large_source,
    uk_firm_large_firm_government_band_means,
    uk_firm_large_firm_stratum_final_stop,
    uk_firm_large_firm_stratum_input_checks,
    uk_firm_large_firm_stratum_stops,
)
from microcosm.build.uk_runtime.firm_legal_status_counts import (
    relabel_uk_firm_legal_status_counts,
)
from microcosm.build.uk_runtime.firm_light_sample import write_uk_firm_light_sample
from microcosm.build.uk_runtime.firm_pay_by_size import (
    apply_uk_firm_pay_by_size,
    read_uk_firm_pay_by_size_source,
)
from microcosm.build.uk_runtime.firm_pay_distribution import (
    UK_FIRM_PAY_DISTRIBUTION_METHOD,
    UK_FIRM_PAY_DISTRIBUTION_STATUS,
    assign_uk_firm_pay_below_secondary_threshold,
    read_uk_firm_pay_distribution_source,
)
from microcosm.build.uk_runtime.firm_paybill import (
    UK_FIRM_PAYBILL_METHOD,
    UK_FIRM_PAYBILL_STATUS,
    UK_FIRM_PAYBILL_TAX_YEAR,
    assign_uk_firm_paybill,
    read_uk_firm_paybill_source,
    uk_firm_paybill_fallback_counts,
)
from microcosm.build.uk_runtime.firm_paybill_anchor import (
    read_uk_firm_paybill_anchors,
    uk_firm_paybill_anchor_ratios,
)
from microcosm.build.uk_runtime.firm_paye_rti_check import (
    check_uk_firm_paye_rti_check,
    uk_firm_paye_rti_check_record,
)
from microcosm.build.uk_runtime.firm_profit import (
    UK_FIRM_PROFIT_METHOD,
    UK_FIRM_PROFIT_STATUS,
    assign_uk_firm_taxable_profit,
    read_uk_firm_profit_source,
    uk_firm_profit_diagnostics,
)
from microcosm.build.uk_runtime.firm_public_headcount_by_industry import (
    UKFirmPublicIndustrySource,
    read_uk_firm_public_industry_source,
    rescale_uk_firm_public_headcount_by_industry,
    uk_firm_public_industry_class_targets,
)
from microcosm.build.uk_runtime.firm_public_sector import (
    UK_FIRM_PUBLIC_SECTOR_STATUS,
    read_uk_firm_public_sector_source,
    scale_uk_firm_public_sector_employment,
    uk_firm_public_sector_diagnostics,
)
from microcosm.build.uk_runtime.firm_rateable_value import (
    UK_FIRM_RATEABLE_VALUE_METHOD,
    UK_FIRM_RATEABLE_VALUE_STATUS,
    assign_uk_firm_rateable_value,
    read_uk_firm_rateable_value_source,
)
from microcosm.build.uk_runtime.firm_rd_tax_credits import (
    UK_FIRM_RD_METHOD,
    UK_FIRM_RD_STATUS,
    draw_uk_firm_rd_tax_credits,
    read_uk_firm_rd_source,
)
from microcosm.build.uk_runtime.firm_rti_section_check import (
    check_uk_firm_rti_section_check,
    uk_firm_rti_section_record,
)
from microcosm.build.uk_runtime.firm_rules import (
    UK_FIRM_DATA_YEARS_BY_VINTAGE,
    UK_FIRM_RULE_PERIOD_NOTE,
    UKFirmRuleOutputs,
    UKFirmRules,
    data_years_for_vintage,
    rule_period_for_vintage,
)
from microcosm.build.uk_runtime.firm_sut_ratio import (
    read_uk_firm_sut_source,
    uk_firm_sut_input_ratio_fit,
)
from microcosm.build.uk_runtime.firm_table import (
    UK_FIRM_EA_RULE_CLAIMS_COLUMN,
    UK_FIRM_ENGLISH_REGION_CODES,
    to_policyengine_uk_firm_table,
    uk_firm_sic_sections,
    validate_uk_firm_table,
)
from microcosm.build.uk_runtime.firm_tax_totals import (
    check_uk_firm_tax_totals,
    uk_firm_tax_totals_record,
)
from microcosm.build.uk_runtime.firm_vat_composition import (
    UK_FIRM_VAT_COMPOSITION_STATUS,
    add_uk_firm_vat_composition_columns,
    read_uk_firm_vat_composition_source,
    uk_firm_vat_relief_checks,
    uk_firm_vat_section_shares,
)
from microcosm.frame.weights import WeightKind

#: policyengine-uk's 2024-25 annual secondary threshold: £175 a week
#: (``gov.hmrc.national_insurance.class_1.employer_scale``, bracket 1) times
#: 52.
UK_FIRM_SECONDARY_THRESHOLD_GBP = 175.0 * 52

#: Version of the ``uk_firms.receipt.json`` layout.
UK_FIRM_BUILD_RECEIPT_SCHEMA_VERSION = 1
UK_FIRM_TABLE_FILE = "uk_firms.parquet"
#: T10p-3's label that does not hold on the stratum, and its replacement (step
#: RBP, rbp-seal.md section 6).
UK_FIRM_STRATUM_PAIRING_LABEL_REPLACED = "does not fix the 1,000+ firms"
UK_FIRM_STRATUM_PAIRING_LABEL_REPLACEMENT = (
    "does not touch bodies of 250 or more staff; about a third of the private "
    "ones still pay more than their turnover"
)
#: Labels step RBP adds to T10p-3's (rbp-seal.md section 6).
UK_FIRM_STRATUM_PAIRING_LABELS = (
    "re-base of T10p-3 on the large-firm stratum; the rule is unchanged",
    "post hoc: the paper case was seen on seeds 42, 43 and 44 before the lines "
    "were set",
    "the strength 0.955 has no independent evidence",
)
#: The rule text ``rd_credit_netting`` writes into its receipt record.
UK_FIRM_RD_CREDIT_NETTING_RULE = (
    "with rd_credit_netting on, right after the R&D draw, "
    "firm_taxable_trading_profit becomes max(T - 0.2 x "
    "firm_qualifying_rd_expenditure, 0) on every row (RDX, rdx-seal.md "
    "section 2; RB2's rule)"
)
UK_FIRM_RECEIPT_FILE = "uk_firms.receipt.json"
#: With consumption_dir: the SIC division x COICOP division shares of
#: household sales, written beside the table for the consumption match.
UK_FIRM_DIVISION_COICOP_SHARES_FILE = "uk_firm_division_coicop_shares.csv"

#: The years each input group's source describes, recorded in the receipt's
#: ``data_years`` beside the frame's and apart from ``rule_period``. A key
#: appears only when its group's source is read. Each value is the source's
#: own reference period, from its fixture provenance; the build reads the
#: 2024-25 fixtures only.
UK_FIRM_INPUT_DATA_YEARS: Mapping[str, str] = MappingProxyType(
    {
        # ONS UK Business 2025 Tables 8, 12 and 13: the 2025 frame, whose
        # turnover bands are mostly from VAT returns for 2023-24 (note 4).
        "ons_attributes": "2025 frame (turnover mostly 2023-24)",
        # ONS ASHE 2025 Table 4.7a: the tax year ending 5 April 2025.
        "ashe_paybill": "2024-25",
        "ashe_pay_distribution": "2024-25",
        # ONS public sector employment, headcount at March 2025.
        "ons_public_sector_employment": "Mar 2025",
        # DBT Business Population Estimates 2025: start of 2025.
        "dbt_bpe": "start of 2025",
        # HMRC Employment Allowance take-up statistics, tax year 2024-25.
        "hmrc_employment_allowance_takeup": "2024-25",
        # HMRC Corporation Tax statistics 2026, Tables 9A/9B: FY 2024-25.
        "hmrc_ct_statistics": "2024-25",
        # HMRC R&D Tax Credits statistics, September 2026: 2024-25 provisional.
        "hmrc_rd_statistics": "2024-25",
        # VOA non-domestic rating stock at 31 March 2026, 2023 rating lists.
        "voa_rating_list": "31 Mar 2026 (2023 list)",
        # ONS Supply and Use Tables, Blue Book 2026: calendar year 2024.
        "ons_supply_use": "2024",
        # ONS Annual Business Survey 2024 results (VAT composition, section G).
        "ons_abs": "2024",
        # ONS D.11 wages and salaries, calendar 2024; PAYE RTI, 2024-25.
        "paybill_anchor": "2024 (D.11); 2024-25 (PAYE RTI)",
    }
)


def _input_data_years(groups: Mapping[str, bool]) -> dict[str, str]:
    """``UK_FIRM_INPUT_DATA_YEARS`` entries of the groups switched on."""

    unknown = sorted(set(groups) - set(UK_FIRM_INPUT_DATA_YEARS))
    if unknown:
        raise ValueError(f"No UK firm data year for input groups {unknown}.")
    return {key: UK_FIRM_INPUT_DATA_YEARS[key] for key, on in groups.items() if on}


def _frame_data_years(data_vintage: str) -> dict[str, str | None]:
    """The frame's data years, with explicit nulls for an unchecked vintage."""

    years = data_years_for_vintage(data_vintage)
    if years is None:
        return dict.fromkeys(UK_FIRM_DATA_YEARS_BY_VINTAGE["2024-25"])
    return years


def _attribute_input_hashes(directory: Path) -> dict[str, dict[str, str]]:
    """The attribute tables the reader opens, keyed by role, with sha256s.

    Table 15 (region × legal status) sits in the same fixture but is held
    out and never read, so it is not hashed; the legal status × employment
    table is optional and hashed only when present.
    """

    roles = {
        "region_turnover": UK_FIRM_REGION_TURNOVER_FILE,
        "legal_status_turnover": UK_FIRM_LEGAL_STATUS_TURNOVER_FILE,
        "legal_status_employment": UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE,
    }
    return {
        role: {"file": name, "sha256": _sha256(directory / name)}
        for role, name in roles.items()
        if (directory / name).is_file()
    }


#: Configuration fields holding rule objects, which the receipt leaves out.
_RULE_CONFIG_FIELDS = frozenset({"firm_rules", "vat_rule_evaluator"})


@dataclass
class _RecordingRules:
    """``UKFirmRules`` that passes every call through and keeps its provenance."""

    rules: UKFirmRules
    provenance: list[dict[str, str]] = field(default_factory=list)

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        outputs = self.rules.evaluate(firms, period=period)
        self.provenance.append(
            {str(key): str(value) for key, value in outputs.provenance.items()}
        )
        return outputs


class _FirmPopulation:
    """The solved firms on a root firm ``Frame`` with their calibrated weights.

    The attribute steps take and return tables. :meth:`update` puts each
    step's table back on the frame, which refuses a step that changed the
    rows, their order or a weight, and returns the table the next step reads.
    """

    def __init__(self, firms: pd.DataFrame) -> None:
        self.frame = firm_frame(
            firms,
            firms["firm_weight"].to_numpy(np.float64),
            kind=WeightKind.CALIBRATED,
        )

    def update(self, firms: pd.DataFrame) -> pd.DataFrame:
        self.frame = replace_firm_table(self.frame, firms, weight_column="firm_weight")
        return self.frame.table(FIRM_ENTITY)


def build_uk_firm_dataset(
    *,
    processed_dir: str | Path,
    attributes_dir: str | Path,
    output_dir: str | Path,
    rules: UKFirmRules,
    config: UKFirmGenerationConfig,
    paybill_dir: str | Path | None = None,
    employment_allowance: bool = False,
    public_sector_dir: str | Path | None = None,
    profit_dir: str | Path | None = None,
    rateable_value_dir: str | Path | None = None,
    pay_distribution_dir: str | Path | None = None,
    bpe_dir: str | Path | None = None,
    employment_allowance_takeup_dir: str | Path | None = None,
    consumption_dir: str | Path | None = None,
    vat_composition_dir: str | Path | None = None,
    paybill_anchor_dir: str | Path | None = None,
    bpe_mid_headcount: bool = False,
    out_of_frame_no_employees: bool = False,
    bpe_turnover: bool = False,
    bpe_large_headcount: bool = False,
    rd_tax_credits_dir: str | Path | None = None,
    sut_industry_dir: str | Path | None = None,
    sut_input_ratio: bool = False,
    legal_status_counts: bool = False,
    abs_check_dir: str | Path | None = None,
    paye_rti_check: bool = False,
    rti_section_dir: str | Path | None = None,
    tax_totals_dir: str | Path | None = None,
    public_headcount_by_industry_dir: str | Path | None = None,
    pay_by_size_dir: str | Path | None = None,
    pay_by_size_post_hoc: bool = False,
    light_sample_rows: int | None = None,
    light_sample_seed: int | None = None,
    large_firm_stratum: bool = False,
    large_firm_stratum_dir: str | Path | None = None,
    large_firm_stratum_spread: float | None = None,
    rd_credit_netting: bool = False,
    headcount_turnover_pairing: bool = False,
) -> dict[str, Any]:
    """Build the UK firm table and its receipt into ``output_dir``.

    ``config`` is run with ``firm_rules`` set to ``rules`` (wrapped so the
    receipt can record the provenance it reports); a ``config`` that already
    carries other firm rules raises ``ValueError``. ``paybill_dir``, when
    given, holds the ONS ASHE section pay CSV
    (``tests/fixtures/uk/firm_paybill_2024``) and adds ``firm_paybill`` to
    the table; without it the table and receipt are as before. The paybill
    table is for tax year ``UK_FIRM_PAYBILL_TAX_YEAR``; a ``paybill_dir``
    with any other ``config.data_vintage`` raises ``ValueError``.
    ``employment_allowance`` adds the assumed Employment Allowance flags
    (``firm_employment_allowance.py``); they read no random numbers.
    ``public_sector_dir`` (``tests/fixtures/uk/firm_public_sector_2025``)
    scales the headcount of central government and local authority rows to
    ONS public sector employment before the paybill is set;
    ``profit_dir`` (``tests/fixtures/uk/firm_ct_2024``) adds the assumed
    ``firm_taxable_trading_profit``; ``rateable_value_dir``
    (``tests/fixtures/uk/firm_rateable_value_2024``) the assumed
    ``firm_rateable_value``. Each is opt-in, reads its own fixed-seed
    generator if any, and leaves the table and receipt unchanged when
    omitted. ``pay_distribution_dir``
    (``tests/fixtures/uk/firm_pay_distribution_2024``), which needs a
    ``paybill_dir``, adds the assumed count and pay of employees at or below
    the secondary threshold (``UK_FIRM_SECONDARY_THRESHOLD_GBP``).
    ``bpe_dir`` (``tests/fixtures/uk/firm_bpe_2025``), which needs a
    ``paybill_dir``, redraws headcount inside the ONS 0-4 employment band by
    legal status from DBT Business Population Estimates 2025 Table 3
    (``firm_headcount.py``) before the public sector rescale, and switches on
    the labour link group: ``firm_employees`` becomes employment less the
    assumed working proprietors, and the paybill and pay split are set on
    employees. ``employment_allowance_takeup_dir``
    (``tests/fixtures/uk/firm_employment_allowance_takeup_2024_25``), which
    needs ``bpe_dir`` and ``employment_allowance``, draws each rule claimant's
    claim at HMRC's 2024-25 take-up by employee size band
    (``firm_employment_allowance_takeup.py``). ``consumption_dir``
    (``tests/fixtures/uk/firm_supply_use_2024``) splits turnover into
    household, intermediate and other final sales by SIC division from the
    ONS Supply and Use Tables 2024 (``firm_consumption.py``).
    ``bpe_mid_headcount`` (needs ``bpe_dir``) remaps headcount inside the
    ONS bands 5-9 to 100-249 to BPE 2025 Table 1 shapes by weighted rank;
    ``out_of_frame_no_employees`` (needs ``bpe_dir``) gives the rows outside
    the ONS frame no headcount, an assumption with no published pin.
    ``bpe_turnover`` (needs ``bpe_dir``) runs the generator with the BPE
    turnover fix (``UKFirmGenerationConfig.bpe_turnover``): an open-band
    turnover tail pinned to BPE 2025 and employment re-paired with turnover.
    ``bpe_large_headcount`` (needs ``bpe_dir``) remaps 250+ headcounts to
    BPE 2025 Table 1's large rows. ``rd_tax_credits_dir``
    (``tests/fixtures/uk/firm_rd_tax_credits_2024_25``) adds the assumed
    ``firm_qualifying_rd_expenditure`` and ``firm_is_sme`` from HMRC R&D tax
    credit statistics (``firm_rd_tax_credits.py``). ``sut_input_ratio``
    (needs ``sut_industry_dir``, ``tests/fixtures/uk/firm_sut_industry_2024``)
    runs the generator with input ratios re-centred per SIC section on the
    ONS Supply and Use Tables 2024 (``UKFirmGenerationConfig.sut_input_ratio``,
    ``firm_sut_ratio.py``); the receipt records each section's shift, its
    input ratio on the kept rows at base weights (before the solve) and at
    solved weights, and the solved ratio's signed drift from its target.
    ``legal_status_counts`` (tier 2 step T3, ``firm_legal_status_counts.py``;
    opt-in; needs Table 12 in ``attributes_dir``) post-stratifies the drawn
    legal status after the solve, within each Table 12 industry group x
    employment band cell at the final weights, in frame, by relabelling the
    fewest rows; it runs after the small-headcount redraw (after the attribute
    draw without ``bpe_dir``, untested), so the remaps, the public-sector
    scaling and every later draw read the new statuses. It moves no weight
    and adds no target. The receipt's ``uk_firm_legal_status_counts`` records
    each cell's targets and moves. Only the T2 reference recipe plus this
    flag has been built at fit size.
    ``abs_check_dir`` (tier 2 step 4, ``firm_abs_check.py``) reads the
    pinned ABS 2024 table before the build (so a bad file fails fast), uses
    it only after the solve, and records the frame against it
    in ``uk_firm_abs_check``; it is a check and changes no weight or column.
    ``paye_rti_check`` (needs ``paybill_anchor_dir`` and Table 12 in
    ``attributes_dir``; tier 2 step 6a, ``firm_paye_rti_check.py``) adds the
    report-only ``uk_firm_paye_rti_check``: weighted paybill and headcount
    against the paybill anchors in four groups, and in-frame firm counts by
    ONS employment band and legal status group against ONS Table 12. It runs
    after the solve and changes no weight or column.
    ``rti_section_dir`` (needs ``paye_rti_check``; tier 2 step 6b,
    ``firm_rti_section_check.py``) holds ONS/HMRC PAYE RTI payrolled
    employees and pay by SIC section
    (``tests/fixtures/uk/firm_rti_section_2024_25``) and adds the
    report-only ``by_section`` to ``uk_firm_paye_rti_check``. It runs after
    the solve and changes no weight or column.
    ``tax_totals_dir`` (tier 2 step T2, ``firm_tax_totals.py``) holds the
    official tax figures on stated bases
    (``tests/fixtures/uk/firm_tax_totals_2024_25``) and adds the check-only
    ``uk_firm_tax_totals``: the seven firm taxes under the rule doubles of
    ``firm_tax_doubles.py`` on the written table, their components, taxes by
    section, totals against the official figures and the weight baselines.
    It runs after the table is written and changes no weight or column.
    ``public_headcount_by_industry_dir`` (needs ``public_sector_dir``; tier 2
    step T4a, ``firm_public_headcount_by_industry.py``; opt-in) holds ONS
    Public sector employment Table 2 and Table 1 March 2025 headcounts
    (``tests/fixtures/uk/firm_public_sector_industry_2025``). Right after the
    one-factor public sector rescale, it re-spreads the status 5 and 6
    headcounts over status x industry class (O, P, Q, other) so each class
    holds Table 2's level (other is the pins' residual; public corporations
    are assumed outside O, P and Q) while both Table 1 pins hold. It moves no
    weight or status and adds no target. The receipt's
    ``uk_firm_public_headcount_by_industry`` records the fit; the one-factor
    record ``uk_firm_public_sector`` is unchanged. Only T3's reference
    recipe plus this flag has been built at fit size.
    ``pay_by_size_dir`` (needs ``paybill_dir``; tier 2 step T5,
    ``firm_pay_by_size.py``; opt-in) holds ASHE 2003-2015 mean weekly pay by
    employer size band (``tests/fixtures/uk/firm_pay_by_size_2015``). Right
    after the section-mean paybill is assigned, each non-public row with
    employees (statuses 1-4 and 7) has its paybill multiplied by its size
    band's 2011-2015 relativity, renormalised within its pay-level group so
    the group's non-public weighted paybill is unchanged. Statuses 5 and 6
    are untouched; no row, weight, status or headcount changes. The
    receipt's ``uk_firm_pay_by_size`` records the factors; ``uk_firm_paybill``
    still describes the section-mean paybill before them.
    ``pay_by_size_post_hoc`` (needs ``pay_by_size_dir``; T5-ph, post hoc,
    after the pre-registered T5's stop S3) reads the fixture with E4 as a
    report rather than a stop; the receipt and the record say so.
    ``light_sample_rows`` and ``light_sample_seed`` (given together;
    ``firm_light_sample.py``; opt-in) draw that many firms from the written
    table, last of all, and write ``uk_firms_light.parquet`` and its own
    receipt beside it. The firm table and its receipt are the same with or
    without them.
    ``large_firm_stratum`` (the re-baseline, ``firm_large_firm_stratum.py``;
    opt-in, off by default) draws every ONS Table 12 body of 250+ staff as a
    record at weight 1 from published cells, with no seed, before the solve
    (``UKFirmGenerationConfig`` is unchanged). It needs
    ``large_firm_stratum_dir`` (BPE 2025 Tables 2, 5 and 6 at 250+,
    ``tests/fixtures/uk/firm_bpe_large_2025``), ``large_firm_stratum_spread``
    (the spread of log turnover per head; no default), ``bpe_dir``,
    ``sut_industry_dir``, ``public_sector_dir``,
    ``public_headcount_by_industry_dir`` and Table 12 in ``attributes_dir``;
    it is refused with ``bpe_turnover``, ``bpe_large_headcount``, the light
    sample and every option outside T5-ph's recipe (``abs_check_dir``,
    ``paye_rti_check``, ``rti_section_dir``, ``tax_totals_dir``,
    ``vat_composition_dir``, and the config's ``bpe_turnover``,
    ``large_employment_mean`` and ``calibrate_vat_liability_sector``). The
    rest is drawn and solved to the targets the stratum leaves
    (``generate_uk_firm_population``'s ``large_firm_stratum``); validation
    and ``target_diagnostics`` score stratum plus rest against the full
    targets. The region draw, the profit rank and the attribute fallback
    counts read full turnover; status stays Table 12's; T3 runs on the other
    rows only; after the public rescale and T4a, the 250/249 hold
    (``hold_uk_firm_large_firm_stratum_public_staff``) runs, prints the jobs
    it moves and each class factor, and stops outside its bounds; a final
    stop checks the stratum's weight, status and staff band. ``firm_turnover``
    stays the VAT base (at most 50 million pounds) and the table gains
    ``firm_turnover_outside_vat_base``. The receipt gains
    ``uk_firm_large_firm_stratum``; without the option nothing changes.
    ``rd_credit_netting`` (step RDX; opt-in, off by default) nets the R&D
    credit out of profit right after the R&D draw: on every row
    ``firm_taxable_trading_profit`` becomes ``max(T - 0.2 x
    firm_qualifying_rd_expenditure, 0)``, the large-firm stratum's rule. It
    needs ``profit_dir`` and ``rd_tax_credits_dir`` and is refused with
    ``large_firm_stratum``, which already nets the credit. It is not refused
    with other options, but only T5-ph's recipe was judged. The receipt
    gains ``uk_firm_rd_credit_netting`` and ``config.rd_credit_netting``;
    without the option nothing changes.
    ``headcount_turnover_pairing`` (step RBP; opt-in, off by default; T10p-3's
    rule, ``firm_headcount_turnover_pairing.py``, unchanged) gives the
    headcounts of in-frame private firms outside the large-firm stratum to
    firms in the order of their turnover, with noise, inside each SIC division
    and legal status, right after the stratum's 250/249 hold and before
    employees and pay. It needs ``large_firm_stratum``, ``bpe_dir``,
    ``bpe_mid_headcount`` and ``legal_status_counts``; ``bpe_turnover`` and
    ``bpe_large_headcount`` are refused by the stratum's own check. Stratum rows, weights,
    turnover and statuses do not change. The receipt gains
    ``uk_firm_headcount_turnover_pairing`` and
    ``config.headcount_turnover_pairing``; without the option nothing changes.
    Returns ``table`` (the
    validated policyengine-uk firm table), ``receipt`` (the dict written as
    JSON), ``result`` (the ``UKFirmGenerationResult``), ``table_path`` and
    ``receipt_path``, and with a light sample ``light_sample``
    (``write_uk_firm_light_sample``'s result).
    """

    if config.firm_rules is not None and config.firm_rules is not rules:
        raise ValueError(
            "config.firm_rules differs from rules; pass the rules once, as rules."
        )
    if paybill_dir is not None and config.data_vintage != UK_FIRM_PAYBILL_TAX_YEAR:
        raise ValueError(
            f"The UK firm paybill table is for tax year {UK_FIRM_PAYBILL_TAX_YEAR}; "
            f"config.data_vintage is {config.data_vintage}."
        )
    if not large_firm_stratum and (
        large_firm_stratum_dir is not None or large_firm_stratum_spread is not None
    ):
        raise ValueError(
            "large_firm_stratum_dir and large_firm_stratum_spread need "
            "large_firm_stratum."
        )
    if large_firm_stratum:
        _check_large_firm_stratum_options(
            config,
            attributes_dir,
            large_firm_stratum_dir=large_firm_stratum_dir,
            large_firm_stratum_spread=large_firm_stratum_spread,
            bpe_dir=bpe_dir,
            sut_industry_dir=sut_industry_dir,
            public_sector_dir=public_sector_dir,
            public_headcount_by_industry_dir=public_headcount_by_industry_dir,
            bpe_turnover=bpe_turnover,
            bpe_large_headcount=bpe_large_headcount,
            light_sample_rows=light_sample_rows,
            abs_check_dir=abs_check_dir,
            paye_rti_check=paye_rti_check,
            rti_section_dir=rti_section_dir,
            tax_totals_dir=tax_totals_dir,
            vat_composition_dir=vat_composition_dir,
        )
    if headcount_turnover_pairing:
        if not large_firm_stratum:
            raise ValueError("headcount_turnover_pairing needs large_firm_stratum.")
        if bpe_dir is None or not bpe_mid_headcount or not legal_status_counts:
            raise ValueError(
                "headcount_turnover_pairing needs bpe_dir, bpe_mid_headcount and "
                "legal_status_counts."
            )
        # bpe_turnover and bpe_large_headcount are refused by
        # _check_large_firm_stratum_options above.
    if rd_credit_netting:
        if large_firm_stratum:
            raise ValueError(
                "rd_credit_netting is refused with large_firm_stratum, which "
                "already nets the R&D credit out of profit."
            )
        if profit_dir is None or rd_tax_credits_dir is None:
            raise ValueError(
                "rd_credit_netting needs profit_dir and rd_tax_credits_dir."
            )
    for name, directory in (
        ("public_sector_dir", public_sector_dir),
        ("profit_dir", profit_dir),
        ("rateable_value_dir", rateable_value_dir),
        ("pay_distribution_dir", pay_distribution_dir),
        ("bpe_dir", bpe_dir),
        ("employment_allowance_takeup_dir", employment_allowance_takeup_dir),
        ("consumption_dir", consumption_dir),
        ("vat_composition_dir", vat_composition_dir),
        ("abs_check_dir", abs_check_dir),
        ("paybill_anchor_dir", paybill_anchor_dir),
        ("rd_tax_credits_dir", rd_tax_credits_dir),
        ("rti_section_dir", rti_section_dir),
        ("tax_totals_dir", tax_totals_dir),
        ("public_headcount_by_industry_dir", public_headcount_by_industry_dir),
        ("pay_by_size_dir", pay_by_size_dir),
    ):
        if directory is not None and config.data_vintage != "2024-25":
            raise ValueError(
                f"The UK firm {name} source is for tax year 2024-25; "
                f"config.data_vintage is {config.data_vintage}."
            )
    if pay_distribution_dir is not None and paybill_dir is None:
        raise ValueError("pay_distribution_dir needs paybill_dir.")
    if public_headcount_by_industry_dir is not None and public_sector_dir is None:
        raise ValueError("public_headcount_by_industry_dir needs public_sector_dir.")
    if pay_by_size_dir is not None and paybill_dir is None:
        raise ValueError("pay_by_size_dir needs paybill_dir.")
    if pay_by_size_post_hoc and pay_by_size_dir is None:
        raise ValueError("pay_by_size_post_hoc needs pay_by_size_dir.")
    if (light_sample_rows is None) != (light_sample_seed is None):
        raise ValueError("light_sample_rows and light_sample_seed go together.")
    if light_sample_rows is not None:
        unset = [
            name
            for name, given in (
                ("paybill_dir", paybill_dir),
                ("pay_distribution_dir", pay_distribution_dir),
                ("profit_dir", profit_dir),
                ("rateable_value_dir", rateable_value_dir),
                ("rd_tax_credits_dir", rd_tax_credits_dir),
                ("bpe_dir", bpe_dir),
                ("employment_allowance", employment_allowance or None),
            )
            if given is None
        ]
        if unset:
            raise ValueError(f"light_sample_rows needs {', '.join(unset)}.")
    if paye_rti_check:
        check_uk_firm_paye_rti_check(
            paybill_anchor_dir=paybill_anchor_dir, attributes_dir=attributes_dir
        )
    tax_totals_source = (
        check_uk_firm_tax_totals(
            tax_totals_dir=tax_totals_dir, data_vintage=config.data_vintage
        )
        if tax_totals_dir is not None
        else None
    )
    rti_section_source = (
        check_uk_firm_rti_section_check(
            rti_section_dir=rti_section_dir, paye_rti_check=paye_rti_check
        )
        if rti_section_dir is not None
        else None
    )
    if sut_input_ratio != (sut_industry_dir is not None):
        raise ValueError("sut_input_ratio and sut_industry_dir go together.")
    if vat_composition_dir is not None and consumption_dir is None:
        raise ValueError("vat_composition_dir needs consumption_dir.")
    if paybill_anchor_dir is not None and paybill_dir is None:
        raise ValueError("paybill_anchor_dir needs paybill_dir.")
    if bpe_dir is not None and paybill_dir is None:
        raise ValueError("bpe_dir needs paybill_dir.")
    if (
        bpe_mid_headcount
        or out_of_frame_no_employees
        or bpe_turnover
        or bpe_large_headcount
    ) and bpe_dir is None:
        raise ValueError(
            "bpe_mid_headcount, out_of_frame_no_employees, bpe_turnover and "
            "bpe_large_headcount need bpe_dir."
        )
    if (
        legal_status_counts
        and not (Path(attributes_dir) / UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE).is_file()
    ):
        raise ValueError(
            "legal_status_counts needs Table 12 "
            f"({UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE}) in attributes_dir."
        )
    if employment_allowance_takeup_dir is not None and (
        bpe_dir is None or not employment_allowance
    ):
        raise ValueError(
            "employment_allowance_takeup_dir needs bpe_dir and employment_allowance."
        )
    processed = Path(processed_dir)
    attributes = Path(attributes_dir)
    output = Path(output_dir)

    recorder = _RecordingRules(rules)
    run_config = dataclasses.replace(config, firm_rules=recorder)
    # Read before the build so a bad file fails fast; nothing below reads it
    # until the receipt.
    abs_source = (
        None if abs_check_dir is None else read_uk_firm_abs_check_source(abs_check_dir)
    )
    public_industry_source = None
    if public_headcount_by_industry_dir is not None:
        public_industry_source = read_uk_firm_public_industry_source(
            public_headcount_by_industry_dir,
            read_uk_firm_public_sector_source(public_sector_dir),
        )
    pay_by_size_source = None
    if pay_by_size_dir is not None:
        pay_by_size_source = read_uk_firm_pay_by_size_source(
            pay_by_size_dir, post_hoc_t5ph=pay_by_size_post_hoc
        )
    sut_source = None
    if sut_input_ratio:
        sut_source = read_uk_firm_sut_source(sut_industry_dir)
        run_config = dataclasses.replace(run_config, sut_input_ratio=sut_source)
    if bpe_turnover:
        run_config = dataclasses.replace(
            run_config, bpe_turnover=read_uk_firm_bpe_source(bpe_dir)
        )
    source = read_uk_firm_source_data(processed, input_files=run_config.input_files)
    stratum = None
    if large_firm_stratum:
        stratum = _large_firm_stratum(
            processed=processed,
            input_files=run_config.input_files,
            attributes=attributes,
            source=source,
            config=run_config,
            stratum_dir=Path(large_firm_stratum_dir),
            spread=float(large_firm_stratum_spread),
            bpe_dir=bpe_dir,
            sut_source=sut_source,
            public_sector_dir=public_sector_dir,
            public_industry_source=public_industry_source,
        )
        result = generate_uk_firm_population(
            source, run_config, large_firm_stratum=stratum["stratum"]
        )
    else:
        result = generate_uk_firm_population(source, run_config)
    if not recorder.provenance:
        raise RuntimeError("The UK firm rules were never evaluated.")

    attribute_source = read_uk_firm_attribute_source_data(attributes)
    population = _FirmPopulation(result.firms)
    if stratum is None:
        firms = population.update(
            assign_uk_firm_attributes(
                result.firms, attribute_source, seed=result.config.seed
            )
        )
    else:
        stratum_ids = np.asarray(result.large_firm_stratum["firm_ids"], np.int64)
        is_stratum = _stratum_rows(result.firms, stratum_ids)
        # The region draw reads full turnover (its table has a 50 million
        # pound band); a stratum record keeps its Table 12 status.
        drawn = assign_uk_firm_attributes(
            _full_turnover(result.firms), attribute_source, seed=result.config.seed
        )
        status = drawn["ons_legal_status"].to_numpy().copy()
        status[is_stratum] = result.large_firm_stratum["ons_legal_status"]
        firms = population.update(
            drawn.assign(
                annual_turnover_k=result.firms["annual_turnover_k"],
                ons_legal_status=status.astype(drawn["ons_legal_status"].dtype),
            )
        )
    bpe_source = None
    headcount = None
    if bpe_dir is not None:
        bpe_source = read_uk_firm_bpe_source(bpe_dir)
        redrawn = redraw_uk_firm_small_headcount(
            firms, bpe_source, seed=result.config.seed
        )
        headcount = uk_firm_small_headcount_diagnostics(firms, redrawn, bpe_source)
        firms = population.update(redrawn)
    legal_status_counts_record = None
    if legal_status_counts and stratum is None:
        firms, legal_status_counts_record = relabel_uk_firm_legal_status_counts(
            firms, attribute_source, seed=result.config.seed
        )
        firms = population.update(firms)
    elif legal_status_counts:
        # T3 runs on the other rows only; the stratum's rows come last.
        is_stratum = _stratum_rows(firms, stratum_ids)
        relabelled, legal_status_counts_record = relabel_uk_firm_legal_status_counts(
            firms[~is_stratum], attribute_source, seed=result.config.seed
        )
        legal_status_counts_record["large_firm_stratum"] = (
            "run on the rows outside the stratum only"
        )
        firms = population.update(pd.concat([relabelled, firms[is_stratum]]))
    out_of_frame_employment = None
    if out_of_frame_no_employees:
        outside = ~firms["in_frame"].to_numpy(bool)
        out_of_frame_employment = float(
            (firms["firm_weight"].to_numpy(np.float64) * firms["employment"])[
                outside
            ].sum()
        )
        employment = firms["employment"].to_numpy().copy()
        employment[outside] = 0
        firms = population.update(firms.assign(employment=employment))
    mid_headcount = None
    if bpe_mid_headcount:
        remapped = remap_uk_firm_mid_headcount(
            firms, bpe_source, seed=result.config.seed
        )
        mid_headcount = _mid_headcount_record(firms, remapped)
        firms = population.update(remapped)
    large_headcount = None
    if bpe_large_headcount:
        remapped = remap_uk_firm_large_headcount(
            firms, bpe_source, seed=result.config.seed
        )
        large_headcount = _mid_headcount_record(firms, remapped)
        large_headcount["method"] = UK_FIRM_LARGE_HEADCOUNT_METHOD
        firms = population.update(remapped)
    public_sector = None
    if public_sector_dir is not None:
        public_sector_source = read_uk_firm_public_sector_source(public_sector_dir)
        public_sector = uk_firm_public_sector_diagnostics(firms, public_sector_source)
        before_public_rescale = firms
        firms = population.update(
            scale_uk_firm_public_sector_employment(firms, public_sector_source)
        )
    public_industry_record = None
    if public_industry_source is not None:
        firms, public_industry_record = rescale_uk_firm_public_headcount_by_industry(
            before_public_rescale, firms, public_sector_source, public_industry_source
        )
        firms = population.update(firms)
    stratum_hold = None
    if stratum is not None:
        firms, public_industry_record, stratum_hold = (
            hold_uk_firm_large_firm_stratum_public_staff(
                firms, stratum_ids, public_industry_record
            )
        )
        firms = population.update(firms)
        print(
            f"large-firm stratum hold: {stratum_hold['jobs_moved']:.0f} jobs moved; "
            "class factors "
            + ", ".join(
                f"{key} {value:.4f}"
                for key, value in stratum_hold["class_factors"].items()
            ),
            file=sys.stderr,
            flush=True,
        )
    headcount_turnover_pairing_record = None
    if headcount_turnover_pairing:
        firms, headcount_turnover_pairing_record = _pair_outside_stratum(
            firms,
            stratum_ids,
            industry_groups=attribute_source.legal_status_employment["industry_group"],
            seed=result.config.seed,
        )
        firms = population.update(firms)
    # The rows the paybill and pay split read: with bpe_dir their headcount
    # is employees (employment less the assumed working proprietors).
    pay_rows = firms
    if bpe_source is not None:
        firms = population.update(
            firms.assign(
                employees=uk_firm_employees(
                    firms["ons_legal_status"].to_numpy(), firms["employment"].to_numpy()
                )
            )
        )
        pay_rows = firms.assign(employment=firms["employees"])
    paybill_source = None
    if paybill_dir is not None:
        paybill_source = read_uk_firm_paybill_source(paybill_dir)
        firms = population.update(
            firms.assign(firm_paybill=assign_uk_firm_paybill(pay_rows, paybill_source))
        )
    pay_by_size_record = None
    if pay_by_size_source is not None:
        firms, pay_by_size_record = apply_uk_firm_pay_by_size(
            firms, pay_rows, paybill_source, pay_by_size_source
        )
        firms = population.update(firms)
    pay_distribution_source = None
    if pay_distribution_dir is not None:
        pay_distribution_source = read_uk_firm_pay_distribution_source(
            pay_distribution_dir
        )
        firms = population.update(
            firms.assign(
                **assign_uk_firm_pay_below_secondary_threshold(
                    pay_rows.assign(firm_paybill=firms["firm_paybill"]),
                    pay_distribution_source,
                    threshold_gbp=UK_FIRM_SECONDARY_THRESHOLD_GBP,
                )
            )
        )
    if employment_allowance:
        firms = population.update(assign_uk_firm_employment_allowance(firms))
    profit_source = None
    if profit_dir is not None:
        profit_source = read_uk_firm_profit_source(profit_dir)
        firms = population.update(
            firms.assign(
                firm_taxable_trading_profit=assign_uk_firm_taxable_profit(
                    firms if stratum is None else _full_turnover(firms),
                    profit_source,
                )
            )
        )
    rd_source = None
    rd_draw = None
    if rd_tax_credits_dir is not None:
        rd_source = read_uk_firm_rd_source(rd_tax_credits_dir)
        rd_draw = draw_uk_firm_rd_tax_credits(firms, rd_source, seed=result.config.seed)
        firms = population.update(
            firms.assign(
                firm_qualifying_rd_expenditure=rd_draw.qualifying_rd_expenditure,
                firm_is_sme=rd_draw.is_sme,
            )
        )
    stratum_rd_netting = None
    if stratum is not None and profit_source is not None and rd_source is not None:
        # RB2: the R&D credit netted out of profit, inside the option only.
        netted_profit, stratum_rd_netting = net_uk_firm_large_firm_stratum_rd_credit(
            firms
        )
        firms = population.update(
            firms.assign(firm_taxable_trading_profit=netted_profit)
        )
    rd_credit_netting_record = None
    if rd_credit_netting:
        # RDX: the same netting, for the base without the stratum.
        netted_profit, netting = net_uk_firm_large_firm_stratum_rd_credit(firms)
        rd_credit_netting_record = {
            **netting,
            "rule": UK_FIRM_RD_CREDIT_NETTING_RULE,
        }
        firms = population.update(
            firms.assign(firm_taxable_trading_profit=netted_profit)
        )
    rateable_value_source = None
    if rateable_value_dir is not None:
        rateable_value_source = read_uk_firm_rateable_value_source(rateable_value_dir)
        in_england = firms.assign(
            firm_in_england=firms["ons_region_code"].isin(
                list(UK_FIRM_ENGLISH_REGION_CODES)
            )
        )
        firms = population.update(
            firms.assign(
                firm_rateable_value=assign_uk_firm_rateable_value(
                    in_england, rateable_value_source
                )
            )
        )
    if bpe_source is not None or consumption_dir is not None:
        firms = population.update(
            firms.assign(
                firm_sic_division=pd.to_numeric(firms["sic_code"])
                .to_numpy()
                .astype(np.int64)
            )
        )
    consumption_source = None
    consumption = None
    consumption_check = None
    if consumption_dir is not None:
        consumption_source = read_uk_firm_supply_use_source(consumption_dir)
        # Source consistency (Table 3 totals equal Consumer Trends), checked
        # before anything is written.
        consumption_check = check_uk_table3_consumer_trends(consumption_source)
        consumption = uk_firm_consumption_sales(
            firms["sic_code"].to_numpy(),
            firms["annual_turnover_k"].to_numpy(np.float64) * 1_000.0,
            consumption_source,
        )
        firms = population.update(
            firms.assign(
                **{
                    column: consumption.columns[column].to_numpy(np.float64)
                    for column in UK_FIRM_CONSUMPTION_COLUMNS
                }
            )
        )
    vat_source = None
    vat_shares = None
    if vat_composition_dir is not None:
        vat_source = read_uk_firm_vat_composition_source(
            vat_composition_dir, consumption_dir
        )
        vat_shares = uk_firm_vat_section_shares(vat_source)
        firms = population.update(
            add_uk_firm_vat_composition_columns(
                firms.assign(firm_sic_section=uk_firm_sic_sections(firms["sic_code"])),
                vat_shares,
            ).drop(columns="firm_sic_section")
        )
    takeup_source = None
    takeup = None
    if employment_allowance_takeup_dir is not None:
        takeup_source = read_uk_firm_employment_allowance_takeup(
            employment_allowance_takeup_dir
        )
        rule_table = to_policyengine_uk_firm_table(
            firms, threshold_k=float(result.config.vat_threshold)
        )
        drawn, takeup_diagnostics = assign_uk_firm_employment_allowance_takeup(
            rule_table, takeup_source, seed=result.config.seed
        )
        claims = pd.Series(
            drawn["firm_claims_employment_allowance"].to_numpy(bool),
            index=drawn["firm_id"].to_numpy(),
        )
        takeup = {
            **takeup_diagnostics,
            "held_out": uk_firm_employment_allowance_takeup_held_out(
                drawn,
                drawn["firm_claims_employment_allowance"].to_numpy(bool),
                takeup_source,
            ),
        }
        drawn_claims = claims.reindex(firms["firm_id"].to_numpy())
        if drawn_claims.isna().any():
            raise RuntimeError("The take-up draw missed some UK firm ids.")
        firms = population.update(
            firms.assign(
                **{
                    UK_FIRM_EA_RULE_CLAIMS_COLUMN: firms[
                        "firm_claims_employment_allowance"
                    ].to_numpy(bool),
                    "firm_claims_employment_allowance": drawn_claims.to_numpy(bool),
                }
            )
        )
    stratum_final_stop = None
    if stratum is not None:
        stratum_final_stop = uk_firm_large_firm_stratum_final_stop(
            firms, stratum["stratum"], stratum_ids
        )
    table = to_policyengine_uk_firm_table(
        firms, threshold_k=float(result.config.vat_threshold)
    )
    validate_uk_firm_table(table)

    output.mkdir(parents=True, exist_ok=True)
    table_path = output / UK_FIRM_TABLE_FILE
    table.to_parquet(table_path, index=False, engine="pyarrow")
    written = pd.read_parquet(table_path, engine="pyarrow")
    validate_uk_firm_table(written)

    fallback = uk_firm_attribute_fallback_counts(
        firms if stratum is None else _full_turnover(firms), attribute_source
    )
    validation = result.validation
    receipt: dict[str, Any] = {
        "schema_version": UK_FIRM_BUILD_RECEIPT_SCHEMA_VERSION,
        "data_vintage": result.config.data_vintage,
        "seed": int(result.config.seed),
        "rule_period": rule_period_for_vintage(result.config.data_vintage),
        "rule_period_note": UK_FIRM_RULE_PERIOD_NOTE,
        "data_years": {
            **_frame_data_years(result.config.data_vintage),
            **_input_data_years(
                {
                    "ons_attributes": True,
                    "ashe_paybill": paybill_dir is not None,
                    "ashe_pay_distribution": pay_distribution_dir is not None,
                    "ons_public_sector_employment": public_sector_dir is not None,
                    "dbt_bpe": bpe_dir is not None,
                    "hmrc_employment_allowance_takeup": (
                        employment_allowance_takeup_dir is not None
                    ),
                    "hmrc_ct_statistics": profit_dir is not None,
                    "hmrc_rd_statistics": rd_tax_credits_dir is not None,
                    "voa_rating_list": rateable_value_dir is not None,
                    "ons_supply_use": consumption_dir is not None,
                    "ons_abs": (
                        vat_composition_dir is not None or abs_check_dir is not None
                    ),
                    "paybill_anchor": paybill_anchor_dir is not None,
                }
            ),
        },
        "config": _config_record(result.config),
        "inputs": {
            "processed": {
                role: {"file": name, "sha256": _sha256(processed / name)}
                for role, name in sorted(run_config.input_files.items())
            },
            "attributes": _attribute_input_hashes(attributes),
        },
        "output": {
            "file": UK_FIRM_TABLE_FILE,
            "sha256": _sha256(table_path),
            "rows": len(table),
            "columns": [str(column) for column in table.columns],
            "weighted_firms": float(table["firm_weight"].sum()),
        },
        "validation": {
            **{
                key: float(value)
                for key, value in dataclasses.asdict(validation).items()
            },
            "overall": float(validation.overall),
        },
        "validation_basis": _validation_basis(result.config),
        "calibration": {
            "initial_loss": float(result.calibration.initial_loss),
            "final_loss": float(result.calibration.final_loss),
        },
        "target_diagnostics": _records(result.target_diagnostics),
        "uk_firm_attribute_fallback_counts": _records(fallback),
        "rules_provenance": recorder.provenance,
    }
    if paybill_source is not None:
        receipt["inputs"]["paybill"] = {paybill_source.file: paybill_source.sha256}
        receipt["output"]["weighted_paybill_gbp"] = float(
            (table["firm_weight"] * table["firm_paybill"]).sum()
        )
        receipt["uk_firm_paybill_fallback_counts"] = _records(
            uk_firm_paybill_fallback_counts(table, paybill_source)
        )
        in_frame = table["in_frame"].to_numpy(bool)
        weight = table["firm_weight"].to_numpy(np.float64)
        receipt["uk_firm_paybill_in_frame"] = [
            {
                "in_frame": flag,
                "weighted_employees": float(
                    (weight * table["firm_employees"].to_numpy(np.float64))[
                        in_frame == flag
                    ].sum()
                ),
                "weighted_paybill_gbp": float(
                    (weight * table["firm_paybill"].to_numpy(np.float64))[
                        in_frame == flag
                    ].sum()
                ),
            }
            for flag in (True, False)
        ]
        receipt["uk_firm_paybill"] = {
            "status": UK_FIRM_PAYBILL_STATUS,
            "method": UK_FIRM_PAYBILL_METHOD,
            "tax_year": UK_FIRM_PAYBILL_TAX_YEAR,
        }
    if employment_allowance:
        weight = table["firm_weight"].to_numpy(np.float64)
        receipt["uk_firm_employment_allowance"] = {
            "status": UK_FIRM_EMPLOYMENT_ALLOWANCE_STATUS,
            "method": UK_FIRM_EMPLOYMENT_ALLOWANCE_METHOD,
            "weighted_firms_where_true": {
                column: float(weight[table[column].to_numpy(bool)].sum())
                for column in UK_FIRM_EMPLOYMENT_ALLOWANCE_COLUMNS
            },
        }
    weight = table["firm_weight"].to_numpy(np.float64)
    if public_sector is not None:
        receipt["inputs"]["public_sector"] = {
            public_sector_source.file: public_sector_source.sha256
        }
        receipt["uk_firm_public_sector"] = {
            "status": UK_FIRM_PUBLIC_SECTOR_STATUS,
            **public_sector,
        }
    if pay_distribution_source is not None:
        receipt["inputs"]["pay_distribution"] = {
            pay_distribution_source.file: pay_distribution_source.sha256
        }
        receipt["uk_firm_pay_distribution"] = {
            "status": UK_FIRM_PAY_DISTRIBUTION_STATUS,
            "method": UK_FIRM_PAY_DISTRIBUTION_METHOD,
            "threshold_gbp": UK_FIRM_SECONDARY_THRESHOLD_GBP,
            "weighted_employees_below": float(
                (weight * table["firm_employees_below_secondary_threshold"]).sum()
            ),
            "weighted_paybill_below_gbp": float(
                (weight * table["firm_paybill_below_secondary_threshold"]).sum()
            ),
        }
    if profit_source is not None:
        receipt["inputs"]["profit"] = {profit_source.file: profit_source.sha256}
        receipt["uk_firm_profit"] = {
            "status": UK_FIRM_PROFIT_STATUS,
            "method": UK_FIRM_PROFIT_METHOD,
            "weighted_profit_gbp": float(
                (weight * table["firm_taxable_trading_profit"]).sum()
            ),
            "bands": _records(
                uk_firm_profit_diagnostics(
                    firms if stratum is None else _full_turnover(firms),
                    profit_source,
                )
            ),
        }
    if bpe_source is not None:
        receipt["inputs"]["bpe"] = dict(bpe_source.sha256)
        receipt["uk_firm_headcount"] = {
            "status": UK_FIRM_HEADCOUNT_STATUS,
            "method": UK_FIRM_HEADCOUNT_METHOD,
            "small_band_redraw": _records(headcount),
            # Report-only: paybill over BPE 2025 whole-economy employees times
            # ASHE's all-employee mean pay. ASHE annual jobs (the usual
            # check's base) cover only jobs held a full year.
            "paybill_vs_bpe_employees_x_ashe_mean": float(
                (weight * table["firm_paybill"]).sum()
                / (
                    _bpe_whole_economy_employees(bpe_source)
                    * paybill_source.all_employees_mean
                )
            ),
            "weighted_employees": float((weight * table["firm_employees"]).sum()),
            "weighted_ons_employment": float((weight * table["ons_employment"]).sum()),
            "bpe_reconciliation": _records(
                uk_firm_bpe_size_band_reconciliation(
                    table.assign(employment=table["ons_employment"]), bpe_source
                )
            ),
        }
    if bpe_source is not None:
        # Opt-in switches appear only when set.
        for key, value in (
            ("mid_band_remap", mid_headcount),
            ("large_band_remap", large_headcount),
            ("bpe_turnover", result.bpe_turnover),
            ("out_of_frame_employment_removed", out_of_frame_employment),
        ):
            if value is not None:
                receipt["uk_firm_headcount"][key] = value
    if consumption_source is not None:
        receipt["inputs"]["consumption"] = dict(consumption_source.sha256)
        receipt["uk_firm_consumption"] = {
            "status": UK_FIRM_CONSUMPTION_STATUS,
            "method": UK_FIRM_CONSUMPTION_METHOD,
            "fallback_counts": dict(consumption.fallback_counts),
            "weighted_sales_gbp": {
                column: float((weight * table[column]).sum())
                for column in UK_FIRM_CONSUMPTION_COLUMNS
            },
            "table3_consumer_trends": _records(consumption_check.reset_index()),
            "division_coicop_shares_file": UK_FIRM_DIVISION_COICOP_SHARES_FILE,
            # Diagnostic only: Table 2 household purchases split by source
            # of supply (pounds million), a supply-proportionality
            # assumption, never a target.
            "household_purchases_by_supply_gbp_million": {
                column: float(value)
                for column, value in uk_household_purchases_supply_decomposition(
                    consumption_source
                )
                .sum()
                .items()
            },
            "household_sales_by_coicop": _records(
                uk_firm_household_sales_by_coicop(
                    table["firm_sic_division"].to_numpy(),
                    table["firm_household_sales"].to_numpy(np.float64),
                    weight,
                    consumption_source,
                ).reset_index()
            ),
        }
    if vat_source is not None:
        receipt["inputs"]["vat_composition"] = dict(vat_source.sha256)
        receipt["uk_firm_vat_composition"] = {
            "status": UK_FIRM_VAT_COMPOSITION_STATUS,
            "mode": "columns_only",
            "method": (
                "SIC section shares of standard-, reduced-, zero-rated and "
                "exempt supplies, export share, input VAT rate and input ratio "
                "from the ONS Supply and Use Tables 2024 read through the VAT "
                "Act 1994 schedules (firm_vat_composition.py); attached as "
                "Microcosm-only columns; no policyengine-uk input changes"
            ),
            "section_shares": _records(vat_shares.reset_index()),
            # Checks only: modelled relief bases against HMRC tax relief
            # statistics (January 2026) cost / rate; never targets.
            "relief_checks": _records(
                uk_firm_vat_relief_checks(vat_source)
                .rename_axis("relief")
                .reset_index()
            ),
        }
    if paybill_anchor_dir is not None:
        anchors = read_uk_firm_paybill_anchors(paybill_anchor_dir)
        receipt["inputs"]["paybill_anchor"] = {"paybill_anchors.csv": anchors.sha256}
        receipt["uk_firm_paybill_anchor"] = uk_firm_paybill_anchor_ratios(
            table["firm_paybill"].to_numpy(np.float64),
            table["firm_employees"].to_numpy(np.float64),
            weight,
            anchors,
        )
        if paye_rti_check:
            rti_record = uk_firm_paye_rti_check_record(
                table,
                anchors,
                paybill_anchor_dir=paybill_anchor_dir,
                attributes_dir=attributes_dir,
            )
            receipt["inputs"]["paye_rti_check"] = dict(rti_record["files_sha256"])
            if rti_section_source is not None:
                rti_record["by_section"] = uk_firm_rti_section_record(
                    table, anchors, rti_section_source
                )
                receipt["inputs"]["rti_section_check"] = dict(
                    rti_record["by_section"]["file_sha256"]
                )
            receipt["uk_firm_paye_rti_check"] = rti_record
    if takeup_source is not None:
        receipt["inputs"]["employment_allowance_takeup"] = dict(takeup_source.sha256)
        receipt["uk_firm_employment_allowance_takeup"] = {
            "status": UK_FIRM_EA_TAKEUP_STATUS,
            "method": UK_FIRM_EA_TAKEUP_METHOD,
            **takeup,
        }
    if rd_source is not None:
        receipt["inputs"]["rd_tax_credits"] = dict(rd_source.sha256)
        receipt["uk_firm_rd_tax_credits"] = {
            "status": UK_FIRM_RD_STATUS,
            "method": UK_FIRM_RD_METHOD,
            "weighted_expenditure_gbp": float(
                (weight * table["firm_qualifying_rd_expenditure"]).sum()
            ),
            **dict(rd_draw.diagnostics),
        }
    if rateable_value_source is not None:
        receipt["inputs"]["rateable_value"] = {
            rateable_value_source.file: rateable_value_source.sha256
        }
        receipt["uk_firm_rateable_value"] = {
            "status": UK_FIRM_RATEABLE_VALUE_STATUS,
            "method": UK_FIRM_RATEABLE_VALUE_METHOD,
            "weighted_rateable_value_gbp": float(
                (weight * table["firm_rateable_value"]).sum()
            ),
        }
    if legal_status_counts_record is not None:
        receipt["config"]["legal_status_counts"] = True
        receipt["uk_firm_legal_status_counts"] = legal_status_counts_record
    if public_industry_record is not None:
        receipt["config"]["public_headcount_by_industry"] = True
        receipt["inputs"]["public_sector_by_industry"] = {
            public_industry_source.file: public_industry_source.sha256
        }
        receipt["uk_firm_public_headcount_by_industry"] = public_industry_record
    if pay_by_size_record is not None:
        receipt["config"]["pay_by_size"] = True
        if pay_by_size_post_hoc:
            receipt["config"]["pay_by_size_post_hoc"] = True
        receipt["inputs"]["pay_by_size"] = {
            pay_by_size_source.file: pay_by_size_source.sha256
        }
        receipt["uk_firm_pay_by_size"] = pay_by_size_record
    if sut_source is not None:
        receipt["inputs"]["sut_industry"] = dict(sut_source.sha256)
        solved = result.firms
        fit = uk_firm_sut_input_ratio_fit(
            solved["annual_turnover_k"].to_numpy(np.float64),
            solved["annual_input_k"].to_numpy(np.float64),
            solved["firm_weight"].to_numpy(np.float64),
            uk_firm_sic_sections(solved["sic_code"]),
            sut_source,
        )
        base_fit = uk_firm_sut_input_ratio_fit(
            solved["annual_turnover_k"].to_numpy(np.float64),
            solved["annual_input_k"].to_numpy(np.float64),
            solved["base_weight"].to_numpy(np.float64),
            uk_firm_sic_sections(solved["sic_code"]),
            sut_source,
        ).set_index("section")["model_input_ratio"]
        fit["base_weight_input_ratio"] = fit["section"].map(base_fit)
        fit["signed_drift"] = fit["model_input_ratio"] - fit["target_input_ratio"]
        receipt["uk_firm_sut_input_ratio"] = {
            **dict(result.sut_input_ratio or {}),
            "solved_fit": _records(fit),
        }
    if abs_source is not None:
        receipt["inputs"]["abs_check"] = {abs_source.file: abs_source.sha256}
        solved = result.firms
        receipt["uk_firm_abs_check"] = uk_firm_abs_check_record(
            turnover_k=solved["annual_turnover_k"].to_numpy(np.float64),
            inputs_k=solved["annual_input_k"].to_numpy(np.float64),
            final_weight=solved["firm_weight"].to_numpy(np.float64),
            base_weight=solved["base_weight"].to_numpy(np.float64),
            sic_code=solved["sic_code"],
            source=abs_source,
            sut_target_input_ratio=(
                None if sut_source is None else sut_source.target_input_ratio
            ),
        )
    if consumption_source is not None:
        uk_firm_division_coicop_shares(consumption_source).to_csv(
            output / UK_FIRM_DIVISION_COICOP_SHARES_FILE, float_format="%.12g"
        )
    if tax_totals_source is not None:
        receipt["inputs"]["tax_totals"] = {
            tax_totals_source.file: tax_totals_source.sha256
        }
        receipt["uk_firm_tax_totals"] = uk_firm_tax_totals_record(
            written, tax_totals_source
        )
    if stratum is not None:
        receipt["config"]["large_firm_stratum"] = True
        receipt["config"]["large_firm_stratum_spread"] = float(
            large_firm_stratum_spread
        )
        receipt["inputs"]["bpe_large"] = {
            stratum["source"].file: stratum["source"].sha256
        }
        receipt["uk_firm_large_firm_stratum"] = _large_firm_stratum_record(
            stratum,
            result.large_firm_stratum,
            hold=stratum_hold,
            final_stop=stratum_final_stop,
            table=table,
        )
        if stratum_rd_netting is not None:
            receipt["uk_firm_large_firm_stratum_rd_netting"] = stratum_rd_netting
    if headcount_turnover_pairing_record is not None:
        receipt["config"]["headcount_turnover_pairing"] = True
        receipt["uk_firm_headcount_turnover_pairing"] = (
            headcount_turnover_pairing_record
        )
    if rd_credit_netting_record is not None:
        receipt["config"]["rd_credit_netting"] = True
        receipt["uk_firm_rd_credit_netting"] = rd_credit_netting_record
    receipt = _json_safe(receipt)
    receipt_path = output / UK_FIRM_RECEIPT_FILE
    receipt_path.write_text(
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    diagnostics_path = write_uk_firm_calibration_diagnostics(
        result.calibration_diagnostics, output / UK_FIRM_DIAGNOSTICS_FILE
    )
    built = {
        "table": table,
        "receipt": receipt,
        "result": result,
        "table_path": table_path,
        "receipt_path": receipt_path,
        "diagnostics_path": diagnostics_path,
    }
    if light_sample_rows is not None:
        built["light_sample"] = write_uk_firm_light_sample(
            table_path, output, rows=light_sample_rows, seed=light_sample_seed
        )
    return built


#: Options outside T5-ph's recipe, refused with ``large_firm_stratum``.
_LARGE_FIRM_STRATUM_REFUSED = (
    "bpe_turnover",
    "bpe_large_headcount",
    "light_sample_rows",
    "abs_check_dir",
    "paye_rti_check",
    "rti_section_dir",
    "tax_totals_dir",
    "vat_composition_dir",
)


def _check_large_firm_stratum_options(
    config: UKFirmGenerationConfig,
    attributes_dir: str | Path,
    *,
    large_firm_stratum_dir: str | Path | None,
    large_firm_stratum_spread: float | None,
    bpe_dir: str | Path | None,
    sut_industry_dir: str | Path | None,
    public_sector_dir: str | Path | None,
    public_headcount_by_industry_dir: str | Path | None,
    **options: Any,
) -> None:
    """Raise ``ValueError`` unless ``large_firm_stratum`` can run as set."""

    refused = [
        name
        for name in _LARGE_FIRM_STRATUM_REFUSED
        if options[name] not in (None, False)
    ]
    refused += [
        f"config.{name}"
        for name, on in (
            ("bpe_turnover", config.bpe_turnover is not None),
            ("large_employment_mean", config.large_employment_mean is not None),
            ("calibrate_vat_liability_sector", config.calibrate_vat_liability_sector),
        )
        if on
    ]
    if refused:
        raise ValueError(f"large_firm_stratum is refused with {', '.join(refused)}.")
    missing = [
        name
        for name, given in (
            ("large_firm_stratum_dir", large_firm_stratum_dir),
            ("large_firm_stratum_spread", large_firm_stratum_spread),
            ("bpe_dir", bpe_dir),
            ("sut_industry_dir", sut_industry_dir),
            ("public_sector_dir", public_sector_dir),
            ("public_headcount_by_industry_dir", public_headcount_by_industry_dir),
        )
        if given is None
    ]
    if missing:
        raise ValueError(f"large_firm_stratum needs {', '.join(missing)}.")
    spread = float(large_firm_stratum_spread)
    if not math.isfinite(spread) or spread <= 0:
        raise ValueError("large_firm_stratum_spread must be finite and positive.")
    if config.data_vintage != "2024-25":
        raise ValueError(
            "The UK firm large-firm stratum sources are for tax year 2024-25; "
            f"config.data_vintage is {config.data_vintage}."
        )
    for name in (
        UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE,
        UK_FIRM_LEGAL_STATUS_TURNOVER_FILE,
    ):
        if not (Path(attributes_dir) / name).is_file():
            raise ValueError(f"large_firm_stratum needs {name} in attributes_dir.")


def _large_firm_stratum(
    *,
    processed: Path,
    input_files: Mapping[str, str],
    attributes: Path,
    source: UKFirmSourceData,
    config: UKFirmGenerationConfig,
    stratum_dir: Path,
    spread: float,
    bpe_dir: str | Path,
    sut_source: Any,
    public_sector_dir: str | Path,
    public_industry_source: UKFirmPublicIndustrySource,
) -> dict[str, Any]:
    """The stratum from the build's sources, with its stops and input checks."""

    def read(path: Path) -> pd.DataFrame:
        return pd.read_csv(path, dtype=str)

    bpe_large = read_uk_firm_bpe_large_source(stratum_dir)
    public = read_uk_firm_public_sector_source(public_sector_dir)
    hmrc = uk_firm_target_values(config, source)["hmrc_vat_population"]
    inputs = UKFirmLargeFirmStratumInputs(
        table12=read(attributes / UK_FIRM_LEGAL_STATUS_EMPLOYMENT_FILE),
        status_turnover=read(attributes / UK_FIRM_LEGAL_STATUS_TURNOVER_FILE),
        ons_turnover=read(processed / input_files["ons_turnover"]),
        ons_employment=read(processed / input_files["ons_employment"]),
        bpe_large=bpe_large.frame,
        hmrc_population_sector=read(processed / input_files["hmrc_population_sector"]),
        sut_input_ratio=dict(sut_source.target_input_ratio),
        hmrc_band_counts=tuple(float(hmrc[band]) for band in HMRC_BAND_COLUMNS),
        public_headcount={s: float(public.headcount[s]) for s in (5, 6)},
        public_class_targets=dict(
            uk_firm_public_industry_class_targets(public_industry_source, public)[
                "targets"
            ]
        ),
        government_band_means=uk_firm_large_firm_government_band_means(
            read_uk_firm_bpe_source(bpe_dir).size_bands
        ),
        vintage=config.data_vintage,
    )
    built = build_uk_firm_large_firm_stratum(inputs, spread=spread)
    return {
        "stratum": built,
        "source": bpe_large,
        "stops": uk_firm_large_firm_stratum_stops(built, inputs),
        "input_checks": uk_firm_large_firm_stratum_input_checks(built, inputs),
    }


def _pair_outside_stratum(
    firms: pd.DataFrame,
    stratum_ids: np.ndarray,
    *,
    industry_groups: pd.Series,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Step RBP: T10p-3's matching on the rows outside the large-firm stratum.

    The rows outside the stratum go to ``apply_uk_firm_headcount_turnover_pairing``
    in table order; only their ``employment`` is written back. Stratum rows and
    every other column are returned unchanged. The record is the module's, with
    T10p-3's 1,000+ label replaced and RBP's labels added.
    """

    rest = ~_stratum_rows(firms, stratum_ids)
    matched, record = apply_uk_firm_headcount_turnover_pairing(
        firms.loc[rest].reset_index(drop=True),
        industry_groups=industry_groups,
        seed=seed,
    )
    employment = firms["employment"].to_numpy().copy()
    employment[rest] = matched["employment"].to_numpy()
    record["labels"] = [
        UK_FIRM_STRATUM_PAIRING_LABEL_REPLACEMENT
        if label == UK_FIRM_STRATUM_PAIRING_LABEL_REPLACED
        else label
        for label in record["labels"]
    ] + list(UK_FIRM_STRATUM_PAIRING_LABELS)
    record["scope"] = "in-frame private rows outside the large-firm stratum"
    record["stratum_rows_left_out"] = int((~rest).sum())
    return firms.assign(employment=employment.astype(firms["employment"].dtype)), record


def _stratum_rows(firms: pd.DataFrame, stratum_ids: np.ndarray) -> np.ndarray:
    """The stratum's rows of ``firms``, which must be its last rows, in id order."""

    ids = firms["firm_id"].to_numpy(np.int64)
    n = len(stratum_ids)
    if n > len(ids) or not np.array_equal(ids[len(ids) - n :], stratum_ids):
        raise RuntimeError("The large-firm stratum's rows are not the table's last.")
    mask = np.zeros(len(ids), dtype=bool)
    mask[len(ids) - n :] = True
    return mask


def _full_turnover(firms: pd.DataFrame) -> pd.DataFrame:
    """``firms`` with ``annual_turnover_k`` the stratum's full turnover.

    The VAT base plus ``firm_turnover_outside_vat_base`` (0 outside the
    stratum), for the steps that read full turnover: the region draw, the
    profit rank and the attribute fallback counts.
    """

    turnover = firms["annual_turnover_k"].to_numpy(np.float64)
    outside = firms["firm_turnover_outside_vat_base"].to_numpy(np.float64)
    return firms.assign(annual_turnover_k=turnover + outside / 1_000.0)


def _large_firm_stratum_record(
    stratum: Mapping[str, Any],
    generation: Mapping[str, Any],
    *,
    hold: Mapping[str, Any],
    final_stop: Mapping[str, Any],
    table: pd.DataFrame,
) -> dict[str, Any]:
    built: UKFirmLargeFirmStratum = stratum["stratum"]
    rows = built.rows
    weight = table["firm_weight"].to_numpy(np.float64)
    outside = table["firm_turnover_outside_vat_base"].to_numpy(np.float64)
    return {
        "status": "assumed",
        "rule": "re-baseline part 1: every ONS Table 12 body of 250+ staff, weight 1",
        "spread": built.spread,
        "shuffle_keys": list(UK_FIRM_LARGE_FIRM_STRATUM_KEYS),
        "bodies": len(rows),
        "bodies_by_kind": {
            str(k): int(v) for k, v in rows["kind"].value_counts().sort_index().items()
        },
        "registered": int(rows["registered"].sum()),
        "firm_ids": [int(generation["firm_ids"][0]), int(generation["firm_ids"][-1])],
        "firm_turnover": (
            "the VAT base, at most 50 million pounds; the rest of full turnover "
            "is firm_turnover_outside_vat_base"
        ),
        "full_turnover_reads": ["region draw", "profit rank", "fallback counts"],
        "weighted_turnover_outside_vat_base_gbp": math.fsum(weight * outside),
        "registration_share": {
            str(k): float(v) for k, v in built.registration_share.items()
        },
        "moved_under_ons_cap": {
            str(k): int(v) for k, v in built.moved_under_cap.items()
        },
        "record": built.record,
        "stops": stratum["stops"],
        "input_checks": stratum["input_checks"],
        "target_parts": generation["parts"],
        "hmrc_band_counts_rest": [
            float(v) for v in generation["hmrc_band_counts_rest"]
        ],
        "leftover_targets": _records(generation["leftover_targets"]),
        "leftover_target_diagnostics": _records(
            generation["leftover_target_diagnostics"]
        ),
        "calibration": (
            "calibration losses and the diagnostics file are the leftover "
            "solve's; validation and target_diagnostics are stratum plus rest "
            "against the full targets"
        ),
        "hold": hold,
        "final_stop": final_stop,
    }


def _bpe_whole_economy_employees(source: Any) -> float:
    rows = source.size_bands
    row = rows[
        (rows["table"] == "Table 2")
        & (rows["sector"] == "whole_economy")
        & (rows["size_band"] == "All")
    ]
    return float(row["employees_thousand"].iloc[0]) * 1_000.0


def _mid_headcount_record(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
    weight = before["firm_weight"].to_numpy(np.float64)
    return {
        "method": UK_FIRM_MID_HEADCOUNT_METHOD,
        "weighted_employment_before": float(
            (weight * before["employment"].to_numpy(np.float64)).sum()
        ),
        "weighted_employment_after": float(
            (weight * after["employment"].to_numpy(np.float64)).sum()
        ),
        "weighted_rows_changed": float(
            weight[
                before["employment"].to_numpy() != after["employment"].to_numpy()
            ].sum()
        ),
    }


def _sha256(path: Path) -> str:
    return sha256_file(path)


#: Validation scores that measure the fit to a calibration target. They show
#: the solve converged, not that the data are right.
_IN_SAMPLE_VALIDATION = (
    "hmrc_bands",
    "ons_population",
    "employment",
    "sector",
    "vat_liability_band",
    "total_population",
    "overall",
)


def _validation_basis(config: UKFirmGenerationConfig) -> dict[str, list[str]]:
    """Which ``validation`` scores are in-sample fits and which are held out.

    Net VAT by sector is held out unless the run calibrates to it
    (``calibrate_vat_liability_sector``); every other score is a fit to a
    calibration target.
    """

    in_sample = list(_IN_SAMPLE_VALIDATION)
    held_out: list[str] = []
    if config.calibrate_vat_liability_sector:
        in_sample.append("vat_liability_sector")
    else:
        held_out.append("vat_liability_sector")
    return {"in_sample": in_sample, "held_out": held_out}


def _config_record(config: UKFirmGenerationConfig) -> dict[str, Any]:
    record = {}
    for item in dataclasses.fields(config):
        if item.name in _RULE_CONFIG_FIELDS:
            continue
        value = getattr(config, item.name)
        if item.name == "sut_input_ratio":
            # Opt-in: absent from the default receipt; the source's hashes
            # stand for it.
            if value is None:
                continue
            value = dict(value.sha256)
        if item.name == "bpe_turnover":
            # Opt-in: absent from the default receipt; the source's hashes
            # stand for it.
            if value is None:
                continue
            value = dict(value.sha256)
        if isinstance(value, Mapping):
            value = {str(key): str(entry) for key, entry in value.items()}
        record[item.name] = value
    record["thinned"] = config.thinned
    return record


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): value for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _json_safe(value: Any) -> Any:
    """``value`` with numpy scalars made native and non-finite floats None."""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(entry) for key, entry in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(entry) for entry in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"UK firm receipt value {value!r} is not JSON-safe.")
