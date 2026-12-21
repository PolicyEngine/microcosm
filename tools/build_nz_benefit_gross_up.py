#!/usr/bin/env python3
"""Generate NZ's reusable benefit gross-up nodes and pre-calibration stages.

The packaged transport graph wires these stages to the pinned rules engine.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NZ = ROOT / "packages/microcosm-build/src/microcosm/build/nz"
PROGRAMMES = (
    "jobseeker_support",
    "sole_parent_support",
    "supported_living_payment",
)
DISCLOSURE = (
    "Annualised Schedule 1, before credits, 52-week benefit gross-up, "
    "each benefit inverted independently of other income."
)
NET_ROUNDING = (
    "MSD pays whole cents, so a money.minor_units@1 node rounds each weekly net "
    "payment half-even to cents before its gross-up, and each solve reads those "
    "cents with coefficient 0.52, which turns weekly cents into annual dollars "
    "over 52 weeks."
)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _owned(column, dtype="float64"):
    return {"entity": "person", "column": column, "dtype": dtype}


def _slice(columns):
    return {"entity": "person", "columns": columns}


def _selector(field):
    return {"binding": "income_tax_schedule_1", "field": field}


def _rates_selector(field):
    return {"binding": "main_benefits_rates", "field": field}


def _super_selector(field):
    return {"binding": "nz_super", "field": field}


def _credit_stage(binding, rulespec_url, *, derived=(), exclude=()):
    """Declare the amounts that can leave a calculation before calibration."""
    path = binding["rulespec_path"]
    stage = {
        "id": f"nz.precal.{binding['id']}",
        "rules_binding": binding["id"],
        "rulespec_path": path,
        "outputs": [
            {
                "entity": binding["entity"],
                "column": column,
                "purpose": "calibration_measure",
            }
            for column in binding["variables"]
            if column not in exclude
        ],
        "citation": (
            f"{rulespec_url}/{path} (SHA-256 {binding['sha256']}). {binding['notes']}"
        ),
    }
    if derived:
        stage["derived_outputs"] = [
            {"entity": entity, "column": column, "purpose": "calibration_measure"}
            for entity, column in derived
        ]
    return stage


def documents(nz=NZ):
    bindings_document = json.loads((nz / "axiom_rules_bindings.json").read_text())
    bindings = {row["id"]: row for row in bindings_document["bindings"]}
    rulespec = bindings_document["rulespec"]
    rulespec_url = (
        f"https://github.com/{rulespec['repository']}/blob/{rulespec['commit']}"
    )
    msd_url = json.loads((nz / "msd_benefit_rates_20260401.json").read_text())[
        "source"
    ]["url"]
    closure = json.loads((nz / "axiom_input_closure.json").read_text())
    scenarios = json.loads((nz / "scenarios.json").read_text())
    weeks = scenarios["gap_conventions"]["annualisation"]["weeks_per_year"]
    tax = bindings["income_tax_schedule_1"]
    nets = [f"{programme}_net_weekly_payment" for programme in PROGRAMMES]
    net_cents = [f"{column}_cents" for column in nets]
    gross = [f"{programme}_annual_gross" for programme in PROGRAMMES]
    cents = [f"{column}_cents" for column in gross]
    rate_inputs = [
        entry["input"]
        for entry in closure["entries"]
        if entry["rulespec_path"] == bindings["main_benefits_rates"]["rulespec_path"]
    ]
    nodes = [
        {
            "id": "nz.benefits.rates",
            "kernel": "simulate.rules_by_ref@1",
            "population": "nz.central",
            "structural": "none",
            "rules_binding": "main_benefits_rates",
            "inputs": [_slice(rate_inputs)],
            "outputs": [_owned(column) for column in nets],
            "params": {"variables": nets},
        }
    ]
    nodes.append(
        {
            "id": "nz.benefits.net_cents",
            "kernel": "money.minor_units@1",
            "population": "nz.central",
            "structural": "none",
            "inputs": [_slice(nets)],
            "outputs": [_owned(column, "int64") for column in net_cents],
            "params": {
                "engine_ref": _rates_selector("engine_ref"),
                "period": _rates_selector("period"),
                "declaration": _json(
                    {
                        "entity": "person",
                        "columns": [
                            {
                                "source_column": net,
                                "output_column": cents,
                                "quantum": "0.01",
                                "rounding": "half_even",
                            }
                            for net, cents in zip(nets, net_cents, strict=True)
                        ],
                    }
                ),
            },
        }
    )
    cents_coefficient = float(Fraction(weeks, 100))
    for programme, net, annual in zip(PROGRAMMES, net_cents, gross, strict=True):
        terms = [
            {
                "source_entity": "person",
                "source_column": net,
                "coefficient": cents_coefficient,
                "entity": "person",
                "column": annual,
            },
            {
                "variable": tax["variables"][0],
                "coefficient": 1,
                "entity": "person",
                "column": annual,
            },
            {"trial": True, "coefficient": -1, "entity": "person", "column": annual},
        ]
        nodes.append(
            {
                "id": f"nz.gross_up.{programme}",
                "kernel": "simulate.solve_zero@1",
                "population": "nz.central",
                "structural": "none",
                "inputs": [_slice([net])],
                "outputs": [_owned(annual)],
                "params": {
                    "engine_ref": _selector("engine_ref"),
                    "period": _selector("period"),
                    "variables": tax["variables"],
                    "input_overrides": "[]",
                    "output_coefficients": _json(terms),
                    "solve_input": _json(
                        {"entity": "person", "column": "taxable_income"}
                    ),
                    "bracket": [0, 1000000],
                    "tolerance": 0.0000001,
                    "iterations": 48,
                    "quantum": "0.01",
                    "tie_rule": "half_even",
                    "certificate_margin": "0.000001",
                    "quantized_residual_bound": "0.0050001",
                    "extra_evaluation_budget": 9,
                },
            }
        )
    minor_units = {
        "entity": "person",
        "columns": [
            {
                "source_column": annual,
                "output_column": minor,
                "quantum": "0.01",
                "rounding": "exact",
            }
            for annual, minor in zip(gross, cents, strict=True)
        ],
    }
    nzs_source = "nz_super_weekly_amount_before_tax"
    nzs_cents = f"{nzs_source}_cents"
    nodes.extend(
        [
            {
                "id": "nz.gross_up.annual_cents",
                "kernel": "money.minor_units@1",
                "population": "nz.central",
                "structural": "none",
                "inputs": [_slice(gross)],
                "outputs": [_owned(column, "int64") for column in cents],
                "params": {
                    "engine_ref": _selector("engine_ref"),
                    "period": _selector("period"),
                    "declaration": _json(minor_units),
                },
            },
            {
                "id": "nz.gross_up.super_cents",
                "kernel": "money.minor_units@1",
                "population": "nz.central",
                "structural": "none",
                "inputs": [_slice([nzs_source])],
                "outputs": [_owned(nzs_cents, "int64")],
                "params": {
                    # R2C-2: attribute the NZS cents to the nz_super S5 stage,
                    # as nz.benefits.net_cents attributes its cents.
                    "engine_ref": _super_selector("engine_ref"),
                    "period": _super_selector("period"),
                    "declaration": _json(
                        {
                            "entity": "person",
                            "columns": [
                                {
                                    "source_column": nzs_source,
                                    "output_column": nzs_cents,
                                    "quantum": "0.01",
                                    "rounding": "half_even",
                                    "source_tax_basis": "before_tax",
                                }
                            ],
                        }
                    ),
                },
            },
        ]
    )
    programmes = [*PROGRAMMES, "nz_super"]
    flags = [f"receives_{programme}" for programme in programmes]
    transfer_columns = [
        f"{programme}_annual_gross_transfer_cents" for programme in programmes
    ]
    transfer_nzd_columns = [
        f"{programme}_annual_gross_transfer_nzd" for programme in programmes
    ]
    transfers = {
        "entity": "person",
        "weeks_per_year": weeks,
        "exposure": {"central": 1, "convention": "full_year_stock_equivalent"},
        "transfers": [
            {
                "flag_column": flag,
                "source_column": source,
                "source_basis": "annual_gross_cents",
                "output_column": output,
                "unit_output_column": unit_output,
                "unit_scale": 100,
                "unit_exposure": "full_year_stock_equivalent",
            }
            for flag, source, output, unit_output in zip(
                flags[:3],
                cents,
                transfer_columns[:3],
                transfer_nzd_columns[:3],
                strict=True,
            )
        ]
        + [
            {
                "flag_column": flags[-1],
                "source_column": nzs_cents,
                "source_basis": "weekly_before_tax_cents",
                "source_tax_basis": "before_tax",
                "output_column": transfer_columns[-1],
                "unit_output_column": transfer_nzd_columns[-1],
                "unit_scale": 100,
                "unit_exposure": "full_year_stock_equivalent",
            }
        ],
    }
    nodes.append(
        {
            "id": "nz.benefits.annual_transfers",
            "kernel": "money.annual_transfers@1",
            "population": "nz.central",
            "structural": "none",
            "inputs": [_slice([*flags, *cents, nzs_cents])],
            "outputs": [
                *(_owned(column, "int64") for column in transfer_columns),
                *(_owned(column, "float64") for column in transfer_nzd_columns),
            ],
            "params": {"declaration": _json(transfers)},
        }
    )
    gross_up = {
        "schema_version": 1,
        "country": "nz",
        "generator": "tools/build_nz_benefit_gross_up.py",
        "status": "The central branch and each calibration variant run these reusable declarations after their own money normalization.",
        "disclosure": DISCLOSURE,
        "net_rounding": NET_ROUNDING,
        "monotonicity": "For the pinned Schedule 1, every marginal tax rate falls below one; 52*n + T(G) - G decreases or stays constant as each person's own G increases.",
        "authoritative_value": "money.minor_units@1 recovers annual integer cents exactly from certified float64 quantum multiples and preserves the bridge's float64 output contract.",
        "certificate_contract": "certificate_margin bounds the absolute difference between each computed residual and the exact residual of the declared terms at every evaluated point. Boundary residuals must exceed the margin in magnitude; ambiguous boundaries refuse, and the residual bound includes the margin. A zero margin asserts exact outputs and permits half-even ties.",
        "weekly_gross_reporting": {
            "source": "annual_gross_cents",
            "divisor": weeks,
            "tie_rule": "half_even",
            "reporting_only": True,
            "persist": False,
        },
        "nodes": nodes,
    }
    stages = {
        "schema_version": 1,
        "stages": [
            {
                "id": "nz.precal.main_benefit_rates",
                "rules_binding": "main_benefits_rates",
                "rulespec_path": bindings["main_benefits_rates"]["rulespec_path"],
                "outputs": [
                    {
                        "entity": "person",
                        "column": column,
                        "purpose": "calibration_measure",
                    }
                    for column in nets
                ],
                "derived_outputs": [
                    {
                        "entity": "person",
                        "column": column,
                        "purpose": "calibration_measure",
                    }
                    for column in net_cents
                ]
                + [
                    {
                        "entity": "family",
                        "column": "as_precal_cutout_weekly_amount",
                        "purpose": "calibration_measure",
                    },
                    {
                        "entity": "family",
                        "column": "as_precal_base_rate_weekly_amount",
                        "purpose": "calibration_measure",
                    },
                ],
                "citation": (
                    f"{rulespec_url}/{bindings['main_benefits_rates']['rulespec_path']} "
                    f"(SHA-256 {bindings['main_benefits_rates']['sha256']}); "
                    f"{msd_url}. The rates stage supplies after-tax payments after abatement, "
                    "and its cents node rounds them half-even to the whole cents MSD pays."
                ),
            },
            {
                "id": "nz.precal.benefit_gross_up",
                "rules_binding": "income_tax_schedule_1",
                "rulespec_path": tax["rulespec_path"],
                "outputs": [
                    {
                        "entity": "person",
                        "column": tax["variables"][0],
                        "purpose": "calibration_measure",
                    }
                ],
                "derived_outputs": [
                    {
                        "entity": "person",
                        "column": column,
                        "purpose": "calibration_measure",
                    }
                    for column in [*gross, *cents]
                ],
                "citation": (
                    f"{rulespec_url}/{tax['rulespec_path']} (SHA-256 {tax['sha256']}); "
                    f"{msd_url}. Each gross-up inverts annualised Schedule 1 before credits "
                    "over 52 weeks independently of other income and recovers authoritative annual cents."
                ),
            },
            {
                # R2C-2: every rules output the stand-in income measure reads
                # sits on the declared pre-calibration list; NZS joins it here.
                "id": "nz.precal.nz_super",
                "rules_binding": "nz_super",
                "rulespec_path": bindings["nz_super"]["rulespec_path"],
                "outputs": [
                    {
                        "entity": "person",
                        "column": "entitled_to_new_zealand_superannuation",
                        "purpose": "classification",
                    },
                    {
                        "entity": "person",
                        "column": nzs_source,
                        "purpose": "calibration_measure",
                    },
                ],
                "derived_outputs": [
                    {
                        "entity": "person",
                        "column": nzs_cents,
                        "purpose": "calibration_measure",
                    },
                    {
                        "entity": "family",
                        "column": "as_precal_base_rate_weekly_amount",
                        "purpose": "calibration_measure",
                    },
                ],
                "citation": (
                    f"{rulespec_url}/{bindings['nz_super']['rulespec_path']} "
                    f"(SHA-256 {bindings['nz_super']['sha256']}). The NZS stage "
                    "supplies eligibility for the receipt layer and the before-tax "
                    "weekly amount; its cents node rounds that amount half-even, "
                    "and the annual-transfers node feeds it to the stand-in income "
                    "measure."
                ),
            },
            _credit_stage(
                bindings["family_tax_credits_best_start"],
                rulespec_url,
                derived=[("family", "family_best_start_tax_credit")],
            ),
            _credit_stage(
                bindings["family_tax_credits"],
                rulespec_url,
                exclude=["family_tax_credit_prescribed_amount"],
                derived=[
                    ("family", "wff_total_entitlement_nzd"),
                    ("family", "as_precal_base_rate_weekly_amount"),
                ],
            ),
            _credit_stage(
                bindings["individual_credits"],
                rulespec_url,
                derived=[("person", "individual_income_tax_after_ietc")],
            ),
            _credit_stage(bindings["winter_energy_payment"], rulespec_url),
            {
                "id": "nz.precal.accommodation_supplement",
                "rules_binding": "accommodation_supplement",
                "rulespec_path": bindings["accommodation_supplement"]["rulespec_path"],
                "outputs": [],
                "derived_outputs": [
                    {
                        "entity": "family",
                        "column": "as_precal_rounded_weekly_payment",
                        "purpose": "calibration_measure",
                    },
                    {
                        "entity": "family",
                        "column": "as_precal_rounded_annual_payment",
                        "purpose": "calibration_measure",
                    },
                    {
                        "entity": "family",
                        "column": "as_precal_entitlement_requirements",
                        "purpose": "classification",
                    },
                ],
                "citation": (
                    f"{rulespec_url}/{bindings['accommodation_supplement']['rulespec_path']} "
                    f"(SHA-256 {bindings['accommodation_supplement']['sha256']}). "
                    "Evaluates statutory Accommodation Supplement entitlement upstream of "
                    "calibration using the reg 17 base rate (with NZ Superannuation before "
                    "tax for superannuitant units) and reg 18 non-beneficiary income cutout, "
                    "feeding the pre-calibration statutory entitlement indicator and annual amount."
                ),
            },
        ],
    }
    return {"benefit_gross_up.json": gross_up, "precalibration_stages.json": stages}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    for name, document in documents().items():
        path = NZ / name
        text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
        if args.check:
            if not path.exists() or path.read_text() != text:
                raise SystemExit(f"Generated resource is stale: {path}")
        else:
            path.write_text(text)
    print("NZ benefit gross-up resources match the generator.")


if __name__ == "__main__":
    main()
