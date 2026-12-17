"""Build the UK firm table locally (microcosm#1705).

Runs ``microcosm.build.uk_runtime.firm_build.build_uk_firm_dataset`` on the
processed ONS/HMRC tables in ``--processed-dir`` and the ONS attribute tables
in ``--attributes-dir`` (and, with ``--paybill-dir``, the ONS ASHE section
pay table that sets ``firm_paybill``), and writes ``uk_firms.parquet`` and
``uk_firms.receipt.json`` to ``--out-dir``. Nothing is published or uploaded.

``--rules`` picks the VAT rules and has no default:

- ``policyengine-uk`` runs policyengine-uk's firm entity
  (``PolicyEngineUKFirmRules``), which needs a policyengine-uk that includes
  PolicyEngine/policyengine-uk#2940 (the ``uk`` extra's release does not);
- ``axiom`` runs a compiled Axiom UK VAT RuleSpec artifact, named by
  ``--axiom-artifact``, through ``axiom-rules-engine``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRules

RULES_CHOICES = ("policyengine-uk", "axiom")
DEFAULT_DATA_VINTAGE = "2024-25"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--attributes-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--paybill-dir",
        type=Path,
        help=(
            "directory holding the ONS ASHE section pay CSV; sets firm_paybill "
            "(tax year 2024-25 only, so --vintage 2024-25; omit to leave it unset)"
        ),
    )
    parser.add_argument(
        "--employment-allowance-flags",
        action="store_true",
        help=(
            "set the assumed Employment Allowance flags "
            "(firm_claims_employment_allowance, firm_is_single_director_company) "
            "from ONS legal status and employment"
        ),
    )
    parser.add_argument(
        "--public-sector-dir",
        type=Path,
        help=(
            "directory holding the ONS public sector employment CSV; scales "
            "central government and local authority headcounts to it"
        ),
    )
    parser.add_argument(
        "--profit-dir",
        type=Path,
        help=(
            "directory holding the HMRC Corporation Tax liability bands; sets "
            "the assumed firm_taxable_trading_profit"
        ),
    )
    parser.add_argument(
        "--rateable-value-dir",
        type=Path,
        help=(
            "directory holding the VOA rateable value bands; sets the assumed "
            "firm_rateable_value"
        ),
    )
    parser.add_argument(
        "--pay-distribution-dir",
        type=Path,
        help=(
            "directory holding the ONS ASHE section pay percentiles; sets the "
            "assumed count and pay of employees at or below the secondary "
            "threshold (needs --paybill-dir)"
        ),
    )
    parser.add_argument(
        "--bpe-dir",
        type=Path,
        help=(
            "directory holding the DBT Business Population Estimates 2025 "
            "tables; redraws headcount inside the ONS 0-4 band by legal status "
            "and sets firm_employees to employment less assumed working "
            "proprietors, with the labour link columns (needs --paybill-dir)"
        ),
    )
    parser.add_argument(
        "--vat-composition-dir",
        type=Path,
        help=(
            "directory holding the VAT composition fixture; adds Microcosm-only "
            "SIC section shares of standard-, reduced-, zero-rated and exempt "
            "supplies (columns only; needs --consumption-dir)"
        ),
    )
    parser.add_argument(
        "--paybill-anchor-dir",
        type=Path,
        help=(
            "directory holding the ONS D.11 and PAYE RTI paybill anchors; "
            "reports paybill over each in the receipt (needs --paybill-dir)"
        ),
    )
    parser.add_argument(
        "--consumption-dir",
        type=Path,
        help=(
            "directory holding the ONS Supply and Use Tables 2024 extract; "
            "splits turnover into household, intermediate and other final "
            "sales by SIC division"
        ),
    )
    parser.add_argument(
        "--bpe-mid-headcount",
        action="store_true",
        help=(
            "remap headcount inside the ONS 5-9 to 100-249 bands to BPE 2025 "
            "Table 1 shapes (needs --bpe-dir)"
        ),
    )
    parser.add_argument(
        "--bpe-turnover",
        action="store_true",
        help=(
            "draw the open ONS turnover band on a tail pinned to BPE 2025 total "
            "turnover and re-pair employment with turnover (needs --bpe-dir)"
        ),
    )
    parser.add_argument(
        "--bpe-large-headcount",
        action="store_true",
        help="remap 250+ headcount to BPE 2025 Table 1 large rows (needs --bpe-dir)",
    )
    parser.add_argument(
        "--sut-industry-dir",
        type=Path,
        help=(
            "directory holding the ONS Supply and Use Tables 2024 industry "
            "accounts (tests/fixtures/uk/firm_sut_industry_2024); needs "
            "--sut-input-ratio"
        ),
    )
    parser.add_argument(
        "--sut-input-ratio",
        action="store_true",
        help=(
            "re-centre each SIC section's input ratio on the Supply and Use "
            "Tables (needs --sut-industry-dir)"
        ),
    )
    parser.add_argument(
        "--bpe-coverage-dir",
        type=Path,
        help=(
            "directory holding DBT BPE 2025 Table 5 (tests/fixtures/uk/"
            "firm_bpe_2025); needs --bpe-section-tail"
        ),
    )
    parser.add_argument(
        "--bpe-section-tail",
        action="store_true",
        help=(
            "give each pinned SIC section block's open turnover band a Pareto "
            "tail sized to BPE 2025 registered turnover (needs "
            "--bpe-coverage-dir; not with --bpe-turnover)"
        ),
    )
    parser.add_argument(
        "--vat-bands-exclude-o",
        choices=("top_band", "pro_rata"),
        help=(
            "take section O's net VAT refunds out of the calibrated HMRC "
            "net-VAT band targets by this rule (tier 2 step 3b)"
        ),
    )
    parser.add_argument(
        "--bpe-block-turnover-targets",
        action="store_true",
        help=(
            "add each pinned BPE block's registered turnover as a solve target "
            "(tier 2 step 3b; needs --bpe-section-tail)"
        ),
    )
    parser.add_argument(
        "--turnover-first",
        action="store_true",
        help=(
            "turnover-first targets: BPE block turnover targets on and the "
            "net-VAT band rows kept as checks at loss weight 0 (tier 2 step "
            "3c; needs --bpe-section-tail)"
        ),
    )
    parser.add_argument(
        "--vat-registration-by-sector",
        action="store_true",
        help=(
            "VAT registration propensity by turnover band and SIC division, "
            "raked to HMRC's traders by sector before the solve, and the "
            "registered flag drawn by band x division (tier 2 step T9a; opt-in)"
        ),
    )
    parser.add_argument(
        "--legal-status-counts",
        action="store_true",
        help=(
            "post-stratify the drawn legal status to ONS Table 12 within "
            "industry group x employment band at the final weights (tier 2 "
            "step T3; opt-in; needs Table 12 in --attributes-dir)"
        ),
    )
    parser.add_argument(
        "--headcount-coverage",
        action="store_true",
        help=(
            "BPE 2025 employee bands for private in-frame firms: turns the mid "
            "and large headcount remaps on and records the bands in the "
            "receipt (tier 2 step 5; needs --bpe-dir; runs after the solve)"
        ),
    )
    parser.add_argument(
        "--paye-rti-check",
        action="store_true",
        help=(
            "report paybill and headcount against the PAYE RTI and D.11 anchors "
            "in four groups, and in-frame firm counts by ONS band and legal "
            "status against ONS Table 12 (tier 2 step 6a; needs "
            "--paybill-anchor-dir; report only, runs after the solve)"
        ),
    )
    parser.add_argument(
        "--rti-section-dir",
        type=Path,
        default=None,
        help=(
            "directory with paye_rti_section.csv: report frame headcount and "
            "paybill against PAYE RTI by SIC section (tier 2 step 6b; needs "
            "--paye-rti-check; report only, runs after the solve)"
        ),
    )
    parser.add_argument(
        "--tax-totals-dir",
        type=Path,
        default=None,
        help=(
            "directory with tax_total_bases.csv: record the seven firm taxes "
            "under the rule doubles against official figures (tier 2 step T2; "
            "check only, runs after the table is written)"
        ),
    )
    parser.add_argument(
        "--public-headcount-by-industry-dir",
        type=Path,
        default=None,
        help=(
            "directory with ons_public_sector_employment_by_industry.csv: "
            "re-spread status 5 and 6 headcounts over industry class (O, P, Q, "
            "other) to ONS Table 2 levels, keeping both Table 1 pins (tier 2 "
            "step T4a; opt-in; needs --public-sector-dir)"
        ),
    )
    parser.add_argument(
        "--pay-by-size-dir",
        type=Path,
        default=None,
        help=(
            "directory with ashe_weekly_pay_by_employer_size.csv: scale each "
            "non-public row's paybill by its ASHE 2011-2015 size band "
            "relativity, holding each pay-level group's non-public paybill "
            "(tier 2 step T5; opt-in; needs --paybill-dir)"
        ),
    )
    parser.add_argument(
        "--pay-by-size-post-hoc",
        action="store_true",
        help=(
            "read the pay-by-size fixture with its window stability check (E4) "
            "as a report, not a stop (T5-ph, post hoc, after the pre-registered "
            "T5's stop S3; needs --pay-by-size-dir)"
        ),
    )
    parser.add_argument(
        "--headcount-turnover-pairing",
        action="store_true",
        help=(
            "give private firms' headcounts to firms in the order of their "
            "turnover, inside SIC division and legal status (T10p, post hoc; "
            "needs --bpe-dir, --bpe-mid-headcount and --legal-status-counts)"
        ),
    )
    parser.add_argument(
        "--profit-net-of-rd-credit",
        action="store_true",
        help=(
            "take the R&D expenditure credit off imputed trading profit, because "
            "HMRC's liability is before the credit and includes the tax on it "
            "(T10p, post hoc; needs --profit-dir and --rd-tax-credits-dir)"
        ),
    )
    parser.add_argument(
        "--split-large-records",
        action="store_true",
        help=(
            "split each in-frame record with 250+ firm_employees and weight w "
            "above 1.5 into floor(w + 0.5) copies of weight about 1, with "
            "split_parent_firm_id; no value or weighted total changes (tier 2 "
            "step H1, post hoc; opt-in; needs --headcount-turnover-pairing and "
            "refuses any argument outside the T10p-3 step recipe)"
        ),
    )
    parser.add_argument(
        "--abs-check-dir",
        type=Path,
        help=(
            "directory holding the pinned ABS 2024 table "
            "(tests/fixtures/uk/firm_vat_composition_2024); records the solved "
            "frame against it in the receipt (tier 2 step 4; a check, no "
            "weight or column changes)"
        ),
    )
    parser.add_argument(
        "--vat-mix-dir",
        type=Path,
        help=(
            "directory holding the VAT treatment table and SUT matrices "
            "(tests/fixtures/uk/firm_vat_composition_2024; its ABS file is not "
            "read); needs --vat-mix"
        ),
    )
    parser.add_argument(
        "--vat-mix",
        action="store_true",
        help=(
            "score the solve's VAT on each SIC section's VAT treatment mix from "
            "the Supply and Use Tables (needs --vat-mix-dir, --consumption-dir, "
            "--sut-industry-dir and --sut-input-ratio)"
        ),
    )
    parser.add_argument(
        "--rd-tax-credits-dir",
        type=Path,
        help=(
            "directory holding HMRC R&D tax credit statistics 2024-25; sets the "
            "assumed firm_qualifying_rd_expenditure and firm_is_sme"
        ),
    )
    parser.add_argument(
        "--out-of-frame-no-employees",
        action="store_true",
        help=(
            "give rows outside the ONS frame no headcount, an assumption "
            "(needs --bpe-dir)"
        ),
    )
    parser.add_argument(
        "--employment-allowance-takeup-dir",
        type=Path,
        help=(
            "directory holding HMRC Employment Allowance take-up 2024-25; "
            "draws claims at HMRC's take-up by employee size band (needs "
            "--bpe-dir and --employment-allowance-flags)"
        ),
    )
    parser.add_argument("--rules", choices=RULES_CHOICES, required=True)
    parser.add_argument(
        "--axiom-artifact",
        type=Path,
        help="compiled Axiom UK VAT RuleSpec artifact (with --rules axiom)",
    )
    parser.add_argument("--data-vintage", default=DEFAULT_DATA_VINTAGE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="thin the candidate draw as UKFirmGenerationConfig.fast does",
    )
    parser.add_argument("--n-iterations", type=int)
    args = parser.parse_args(argv)
    if args.rules == "axiom" and args.axiom_artifact is None:
        parser.error("--rules axiom needs --axiom-artifact")
    if args.rules != "axiom" and args.axiom_artifact is not None:
        parser.error("--axiom-artifact applies only with --rules axiom")
    return args


def _rules(args: argparse.Namespace) -> UKFirmRules:
    if args.rules == "axiom":
        from microcosm.build.uk_runtime.firm_generation import AxiomVATRuleEvaluator
        from microcosm.build.uk_runtime.firm_rules import LegacyVATEvaluatorRules

        return LegacyVATEvaluatorRules(
            AxiomVATRuleEvaluator(artifact_path=args.axiom_artifact)
        )
    from microcosm.build.uk_runtime.firm_policyengine_uk_rules import (
        PolicyEngineUKFirmRules,
    )

    return PolicyEngineUKFirmRules()


def _config(args: argparse.Namespace, rules: UKFirmRules) -> UKFirmGenerationConfig:
    overrides: dict[str, object] = {"seed": args.seed, "firm_rules": rules}
    if args.n_iterations is not None:
        overrides["n_iterations"] = args.n_iterations
    if args.fast:
        config = UKFirmGenerationConfig.fast(**overrides)
    else:
        config = UKFirmGenerationConfig(**overrides)
    return config.with_vintage(args.data_vintage)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    rules = _rules(args)
    built = build_uk_firm_dataset(
        processed_dir=args.processed_dir,
        attributes_dir=args.attributes_dir,
        output_dir=args.out_dir,
        rules=rules,
        config=_config(args, rules),
        paybill_dir=args.paybill_dir,
        employment_allowance=args.employment_allowance_flags,
        public_sector_dir=args.public_sector_dir,
        profit_dir=args.profit_dir,
        rateable_value_dir=args.rateable_value_dir,
        pay_distribution_dir=args.pay_distribution_dir,
        bpe_dir=args.bpe_dir,
        employment_allowance_takeup_dir=args.employment_allowance_takeup_dir,
        consumption_dir=args.consumption_dir,
        vat_composition_dir=args.vat_composition_dir,
        paybill_anchor_dir=args.paybill_anchor_dir,
        bpe_mid_headcount=args.bpe_mid_headcount,
        out_of_frame_no_employees=args.out_of_frame_no_employees,
        bpe_turnover=args.bpe_turnover,
        bpe_large_headcount=args.bpe_large_headcount,
        rd_tax_credits_dir=args.rd_tax_credits_dir,
        sut_industry_dir=args.sut_industry_dir,
        sut_input_ratio=args.sut_input_ratio,
        vat_mix_dir=args.vat_mix_dir,
        vat_mix=args.vat_mix,
        bpe_coverage_dir=args.bpe_coverage_dir,
        bpe_section_tail=args.bpe_section_tail,
        vat_bands_exclude_o=args.vat_bands_exclude_o,
        bpe_block_turnover_targets=args.bpe_block_turnover_targets,
        turnover_first=args.turnover_first,
        vat_registration_by_sector=args.vat_registration_by_sector,
        legal_status_counts=args.legal_status_counts,
        abs_check_dir=args.abs_check_dir,
        headcount_coverage=args.headcount_coverage,
        paye_rti_check=args.paye_rti_check,
        rti_section_dir=args.rti_section_dir,
        tax_totals_dir=args.tax_totals_dir,
        public_headcount_by_industry_dir=args.public_headcount_by_industry_dir,
        pay_by_size_dir=args.pay_by_size_dir,
        pay_by_size_post_hoc=args.pay_by_size_post_hoc,
        headcount_turnover_pairing=args.headcount_turnover_pairing,
        profit_net_of_rd_credit=args.profit_net_of_rd_credit,
        split_large_records=args.split_large_records,
    )
    receipt = built["receipt"]
    print(
        f"Wrote {receipt['output']['rows']} firm rows to {built['table_path']}"
        f"\nWrote the receipt to {built['receipt_path']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
