#!/usr/bin/env python3
"""Generate Belgium's family-benefit transport graph.

Run it from the repository root: python -m tools.build_be_transport_graph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from calendar import month_name, monthrange
from copy import deepcopy
from datetime import date
from itertools import pairwise, product
from math import prod
from pathlib import Path

import pandas as pd

from microcosm.build.calibration_columns import prepare_calibration_columns
from microcosm.build.money_normalization import (
    check_money_factor,
    money_column_rosters,
    normalized_column_families,
    validate_money_normalization,
)
from microcosm.build.reference_factors import validate_factor_context
from microcosm.build.spec_engine import load_yaml12_file
from microcosm.build.transport.codecs import (
    DONOR_SOURCE_CODEC,
    FACTS_SOURCE_CODEC,
    RULESPEC_SOURCE_CODEC,
)
from microcosm.build.transport.compose import support_roster_slices
from microcosm.build.transport.ordered_take_up import _cell_masks
from microcosm.build.transport.reference_selection import selection_resources
from microcosm.build.transport.terminal_kernels import EXPORT_SOURCE_CODEC
from microcosm.frame.concepts import (
    CONCEPTS,
    MARITAL_STATUS_DOMAIN,
    SOURCE_HOUSEHOLD_ID_COLUMN,
    Unit,
    concept,
    concept_schema_sha256,
)
from microcosm.frame.transport import _ASEC_PROFILE_NAME
from microcosm.graph.canonical import canonical_json
from tools import generate_be_target_references as generator
from tools.build_be_additional_tax_rates import communal_rates, regional_rate
from tools.generate_be_target_references import (
    ALL_WOMEN_AGES,
    CHILDLESS_HOME,
    JOB_AGES,
    JOB_CONTRACT,
    JOB_EMPLOYEES_USE,
    JOB_QUARTERS,
    JOB_RESIDENTS_CONTRACT,
    JOB_RESIDENTS_USE,
    JOB_SEXES,
    LARGE,
    LEGAL_PENSIONS,
    LONE_HOME,
    MAIN_WORK_AGES,
    MAIN_WORK_CONTRACT,
    MAIN_WORK_RESIDENTS_CONTRACT,
    MAIN_WORK_RESIDENTS_USE,
    MAIN_WORK_USE,
    OLDER,
    ONEM_AREAS,
    OTHER_MOTHERS,
    PENSION_AIMS,
    PENSION_BAND_CONTRACT,
    PENSION_BAND_SEXES,
    PENSION_BAND_USE,
    PENSION_CONTRACT,
    PENSION_DECISION,
    PENSION_LIMITS,
    PENSION_RATE_USE,
    PENSION_RESIDENT_SET,
    PENSION_RESIDENT_STATUS,
    PENSION_RESIDENTS_CONTRACT,
    PENSION_STEP_STATUS,
    PENSION_TARGET_BANDS,
    PENSION_WAIT,
    PENSIONER_AGE_CLASS,
    PENSIONER_HOME,
    PENSIONER_HOMES,
    PENSIONER_MEASURE,
    PENSIONER_PERIOD,
    PENSIONER_RECORD_SET,
    PENSIONER_ROSTERS,
    PENSIONER_SEX,
    PENSIONER_SEXES,
    PENSIONER_STATUS,
    PENSIONERS_CONTRACT,
    POLICY_YEAR,
    SELF_BANDS_RESOURCE,
    SELF_INCOME_BANDS,
    SELF_INCOME_CONTRACT,
    SELF_INCOME_USE,
    SELF_ZERO_TOP,
    SEXES,
    TAX_HOLDOUT,
    TOTAL_TAX,
    UNEMPLOYMENT_LABELS,
    UNEMPLOYMENT_TARGET,
    UNEMPLOYMENT_USE,
    WOMEN_AGES,
    WOMEN_EMPLOYEES_CONTRACT,
    WOMEN_EMPLOYEES_USE,
    WOMEN_FIRST_AGE,
    WOMEN_LAST_AGE,
    WOMEN_RESIDENTS_CONTRACT,
    WOMEN_RESIDENTS_USE,
    WORK_TAX,
    YOUNG,
    check_self_rows,
    job_employees_name,
    job_residents_name,
    job_row_selectors,
    main_work_name,
    main_work_residents_name,
    pension_band_constants,
    pension_band_name,
    pension_cell_name,
    pension_groups,
    pension_map_bands,
    pension_residents_name,
    pension_row_pairs,
    pensioners_name,
    selector_digest,
    self_employment_bands_document,
    self_income_name,
    women_employees_name,
    women_groups,
    women_residents_name,
)

ROOT = Path(__file__).resolve().parents[1]
BE = ROOT / "packages/microcosm-build/src/microcosm/build/be"
MAPPING = (
    ROOT
    / "packages/microcosm-frame/src/microcosm/frame/adapters/axiom_concept_mappings/be.json"
)
ENTITIES = ("person", "household", "family_benefit_unit")
WEIGHT_ENTITY = "household"
UNIT_HEAD = "family_benefit_unit_head_person_id"
SUPPORT = "transport_atomic_geography_support"
ASSIGNMENT = "geography_assignment"
GEO_SYSTEM = "be-commune"
DONOR = "populace_us_donor"
FACTS = "be_chronicle_facts"
EXPORTED = "be_exported_dataset"
RULESPEC = "rulespec_be"
RULES_BINDINGS = "axiom_rules_bindings"
CLOSURE = "axiom_input_closure"
FAMILY_BENEFITS = "be.family_benefits"
TERMINAL = "be.terminal"
COHORT_CITATION = "BE-MC10 adopted (Max, 2026-12-07, d3517)"
FAMILY_BENEFIT_BINDING_COUNT = 11
FAMILY_BENEFIT_ENTRY_COUNT = 170
LGAF_SELECTOR = "belgium_lgaf_child_candidate"
BENEFIT_YEAR = "german_speaking_community_family_benefits_benefit_year"
# These modules declare no last day for their rules, so rule_dates may leave
# last_day null for them. Any other binding must give one.
RULES_WITHOUT_LAST_DAY = {
    "brussels_family_benefits_basic_amounts",
    "brussels_family_benefits_eligibility",
    "brussels_family_benefits_selected_amount",
    "brussels_family_benefits_social_supplements",
    "german_speaking_community_family_benefits_amounts",
    "german_speaking_community_family_benefits_eligibility",
    "flanders_family_benefits_amounts",
    "flanders_family_benefits_eligibility",
    "wallonia_family_benefits_amounts",
    "wallonia_family_benefits_eligibility",
    "belgium_lgaf_amounts",
}
CLOSURE_DTYPES = {"bool": "bool", "int": "int64", "float": "float64"}
PAY_SCENARIOS = ROOT / "tools/be_pay_scenarios.json"
RATES = "additional_tax_rates"
REGIONS = ("BE1", "BE2", "BE3")
NONFARM = ("person", "nonfarm_self_employment_income")
FARM = ("person", "farm_self_employment_income")
GROSS_INCOME = "belgium_self_employed_gross_professional_income"
PENSION_AGE = "belgium_self_employed_has_reached_pension_age"
RECEIPT = "belgium_self_employed_receives_retirement_or_survivor_pension"
SECONDARY = "belgium_self_employed_is_secondary_activity"
REGIONAL_RATE = "belgium_pit_self_employment_regional_additional_tax_rate"
COMMUNAL_RATE = "belgium_pit_self_employment_communal_additional_tax_rate"
REFERENCE_PAY = "belgium_worker_work_bonus_supplied_reference_annual_remuneration"
# The contribution rule's costs input, which be.work.contribution_costs solves for.
COSTS = "belgium_self_employed_professional_expenses"
CREDIT = "belgium_pit_article_289ter_low_activity_income_credit"
CREDIT_CONDITIONS = "belgium_pit_article_289ter_low_activity_credit_conditions_met"
# The tax module takes the credit as a supplied amount, under this name.
CREDIT_INPUT = (
    "belgium_pit_self_employment_supplied_low_activity_income_refundable_credit"
)
COSTS_NODE = "be.work.contribution_costs"
CREDIT_INCOME_NODE = "be.work.credit_income"
CREDIT_INPUT_NODE = "be.work.credit_input"
BEFORE_CORRECTIONS_NODE = "be.work.before_corrections"
# A labelled assumption. No legal basis found.
REFERENCE_DAYS = 260
# The pension step. Version 5 of the donor profile writes the two US columns. The
# 26 parked rows are the amount bands of all careers and both sexes, which nothing reads.
PENSION_PROFILE_VERSION, PENSION_PARKED_ROWS = 5, 26
PENSION_RECORD, PENSION_RANK = "us_pension_record", "us_pension_rank"
PENSION_CLASS, PENSION_FLAG = "pension_standin_class", "pension_standin"
PENSION_CLASS_USED = "pension_standin_class_used"
PENSION_DRAW, PENSION_ORDER = "pension_standin_draw", "pension_standin_order"
PENSION_ORDER_IS_US = "pension_order_is_us"
PENSION_STREAM = "be:legal_pensions:v1"
PENSION_ORDER_STREAM = "be:legal_pension_order:v1"
PENSION_CLASSES, PENSION_BARRED = [1, 2, 3, 11, 12, 13, 14, 15, 16], 99
PENSION_FIRST_AGE, PENSION_OLD_AGE = 60, 65
# From this age main self-employment counts as a job in the pension step's queue.
PENSION_MAIN_WORK_AGE = 62
# A US record that puts someone in the queue. "none" and "dependent" don't.
PENSION_RECORDS = ["retirement", "survivor", "no_reason"]
# The boundary: the only six pension columns that a later step may read. Computed
# pensions can replace the stand-in behind them. So nothing else may read any other
# column of the step, and no concept may have one of these names.
RECEIVES_PENSION = "receives_legal_pension"
PENSION_RECEIPT_SOURCE = "legal_pension_receipt_source"
PENSION_TYPE = "legal_pension_type"
PENSION_MONTHLY = "legal_pension_gross_monthly_cents"
PENSION_ANNUAL = "legal_pension_gross_annual_cents"
PENSION_AMOUNT_SOURCE = "legal_pension_amount_source"
# The pensioner income tax file. It has a fault, and the communal rate that the graph
# gives it is a workaround for that. merge_legal_pensions accepts no other file.
PENSIONER_FILE = "be/statutes/income_tax/individual/pensioner_pit_oracle_pipeline.yaml"
PENSIONER_SHA256 = "0ddb549dc8e9bdbd842be392002a976753874dd702550e70b7f51507dc2abd58"
WORK_TAX_FILE = "be/statutes/income_tax/individual/self_employed_oracle_pipeline.yaml"
PENSIONER_GROSS = "belgium_pit_pensioner_annual_gross_pension"
PENSIONER_LEGAL = "belgium_pit_pensioner_annual_legal_pension"
PENSIONER_AGE = "belgium_pit_pensioner_has_reached_legal_retirement_age"
PENSIONER_RATE = "belgium_pit_pensioner_communal_additional_tax_rate"
PENSIONER_SHARE = (
    "belgium_pit_pensioner_article_153_tax_share_attributable_to_pension_income"
)
PENSIONER_TAX_BEFORE = "belgium_pit_pensioner_tax_after_tax_free_amount"
PENSIONER_NET = "belgium_pit_pensioner_net_pension"
PENSIONER_TAXABLE = "belgium_pit_pensioner_taxable_income"
PENSIONER_TAX = "belgium_pit_pensioner_federal_and_local_tax_before_withholding"
HAS_PROFIT = "has_self_employment_income"
TOTAL_TAX_FILE = "income_tax_file"
PENSIONER_RUNS = (
    "be.rules.pensioner_tax_before_reductions",
    "be.rules.pensioner_tax",
)
SHARE_NODE, TOTAL_NODE = "be.pension_tax.share", "be.income_tax.total"
CLOSURE_EVIDENCE = "be.evidence.input_closure"
# The unemployment step's first node. Someone with a pension isn't in its pool.
UNEMPLOYMENT_POOL_NODE = "be.unemployment.pool"
PENSION_POOL_NODE = "be.pensions.pool"
# Each column of the pension step, and the only nodes that may read or rewrite it.
PENSION_READERS = {
    PENSION_RECORD: {"be.pensions.pool", "be.pensions.order", "be.pensions.receipt"},
    PENSION_RANK: {"be.pensions.order"},
    PENSION_DRAW: {"be.pensions.order"},
    PENSION_CLASS: {"be.pensions.choose"},
    PENSION_CLASS_USED: set(),
    PENSION_FLAG: {"be.pensions.order", "be.pensions.receipt"},
    PENSION_ORDER_IS_US: {"be.pensions.amount"},
    PENSION_ORDER: {"be.pensions.map", "be.pensions.amount"},
    RECEIVES_PENSION: {
        "be.pensions.amount",
        "be.work.flags",
        TOTAL_NODE,
        UNEMPLOYMENT_POOL_NODE,
    },
    PENSION_RECEIPT_SOURCE: {"be.pensions.amount"},
    PENSION_TYPE: {"be.pensions.amount"},
    PENSION_MONTHLY: set(),
    PENSION_ANNUAL: {"be.pension_tax.gross", "be.pension_tax.legal"},
    PENSION_AMOUNT_SOURCE: set(),
    "pension_tax_gross_cents": set(),
    "pension_tax_gross_sign_status": set(),
    "pension_tax_legal_cents": set(),
    "pension_tax_legal_sign_status": set(),
    PENSIONER_GROSS: {*PENSIONER_RUNS, CLOSURE_EVIDENCE},
    PENSIONER_LEGAL: {*PENSIONER_RUNS, CLOSURE_EVIDENCE},
    PENSIONER_SHARE: {PENSIONER_RUNS[1], CLOSURE_EVIDENCE},
    # These three aren't pensions. The tax can't be worked out without their readers.
    PENSIONER_AGE: {*PENSIONER_RUNS, CLOSURE_EVIDENCE},
    PENSIONER_RATE: {*PENSIONER_RUNS, CLOSURE_EVIDENCE},
    HAS_PROFIT: {TOTAL_NODE},
    # be.work.flags writes the pension flag again under this rules input's name, and
    # works the second activity out from it.
    **dict.fromkeys(
        (RECEIPT, SECONDARY),
        {
            "be.rules.self_employed_contributions",
            "be.rules.individual_income_tax",
            # The corrections run the same two rules again.
            COSTS_NODE,
            CREDIT_INCOME_NODE,
            BEFORE_CORRECTIONS_NODE,
            CLOSURE_EVIDENCE,
        },
    ),
}
# The two nodes that may read a rule's output, each with exactly the ones it reads.
NAMED_VARIABLE_READERS = {
    SHARE_NODE: {PENSIONER_TAX_BEFORE, PENSIONER_NET, PENSIONER_TAXABLE},
    TOTAL_NODE: {PENSIONER_TAX, WORK_TAX},
}
# What the graph's pending list says of pensions. The first line is for either switch.
PENSIONS_PENDING = (
    "Legal pensions are a stand-in ordered by US records, for test builds. "
    f"{PENSION_AIMS} {PENSION_LIMITS}"
)
PENSION_AMOUNTS_PENDING = "Their amounts and tax are off."
# The closure records a graph_node input's node, not its type.
GRAPH_NODE_DTYPES = {
    GROSS_INCOME: "float64",
    PENSION_AGE: "bool",
    RECEIPT: "bool",
    SECONDARY: "bool",
    REGIONAL_RATE: "float64",
    COMMUNAL_RATE: "float64",
    COSTS: "float64",
    CREDIT_INPUT: "float64",
    CREDIT_CONDITIONS: "bool",
    "belgium_pit_article_289ter_activity_income": "float64",
    "belgium_pit_article_289ter_net_professional_income": "float64",
    "belgium_pit_article_289ter_total_net_income": "float64",
    PENSIONER_GROSS: "float64",
    PENSIONER_LEGAL: "float64",
    PENSIONER_AGE: "bool",
    PENSIONER_RATE: "float64",
    PENSIONER_SHARE: "float64",
}
# These modules also have rules for couples, on Household. The engine lists their
# inputs, so the closure must hold them. No bound output reads them.
HOUSEHOLD_DEFAULT_PATHS = {WORK_TAX_FILE, PENSIONER_FILE}
# Only a comparison may read what a non-family binding computes. Refusing every
# other reader also stops a derived copy from reaching calibration or export.
OTHER_VARIABLE_READERS = {"takeup.compare@1"}
DIAGNOSTICS = "diagnostic_references"
# Each compared document and the node that reports on its active rows.
COMPARISON_NODES = {
    "holdout_references": "evidence.work_income_holdouts",
    DIAGNOSTICS: "evidence.work_income_diagnostics",
}
# The reference files a node that calibration waits for may take.
CALIBRATION_REFERENCES = ("mass_references", "precal_references", "target_references")
# Fields that only a reference document, a reference row or a fact selector has.
REFERENCE_FIELDS = {
    "target_references",
    "value_operands",
    "ledger_selector",
    "ledger_fact_key",
    "ledger_source_record_id",
    "aggregate_fact_key",
    "semantic_fact_key",
    "legacy_fact_key",
    "fact_key",
    "source_record_id",
    "record_set_id",
    "layout_record_set_id",
    "record_set_spec_id",
    "layout_record_set_spec_id",
}
# The operations whose reads reference_inventory.json lists in full.
INVENTORIED_OPERATIONS = {
    "identity",
    "sum",
    "rolled_forward_by_ratio",
    "linear_combination",
    "scaled_by_ratio",
}


def read(resource):
    return json.loads((BE / f"{resource}.json").read_text())


def policy_year():
    """Read the one year that sets every policy date in this graph.

    The bundle compiler's own loader reads it, so both see the same value.
    """
    bundle = load_yaml12_file(BE / "spec/bundle.yaml")
    year = bundle["dataset_run"]["target_period"]
    if type(year) is not int:
        raise ValueError(
            "spec/bundle.yaml dataset_run.target_period must be an integer year, "
            f"not {year!r}."
        )
    return year


def schemes(year):
    """Each regional scheme's program, region, community and age cut-off.

    Cut-offs use completed years on 1 January of the policy year. The Flemish
    article 210 §1 condition is treated as met and the Flemish and Walloon
    older cohorts are excluded, so those two cut-offs move with the year.
    Brussels and DG retain their older cohorts at reform amounts. At the pinned
    defaults their age/status gates reach age 24, consistent with BE-MC7.
    """
    return (
        ("flanders_family_benefits", "BE2", "dutch", year - 2019),
        ("brussels_family_benefits", "BE1", "brussels_bilingual", 25),
        ("wallonia_family_benefits", "BE3", "french", year - 2020),
        ("german_speaking_community_family_benefits", "BE3", "german", 25),
    )


def select(resource, encoding="json", *path):
    return {"resource": resource, "path": list(path), "encoding": encoding}


def document(name, resource):
    return {name: select(resource), f"{name}_sha256": select(resource, "sha256")}


def slice_(entity, columns):
    return {"entity": entity, "columns": list(columns)}


def owned(entity, column, dtype):
    return {"entity": entity, "column": column, "dtype": dtype}


def edge(name, producer, artifact=None):
    return {"name": name, "producer": f"be.{producer}", "artifact": artifact or name}


def node(id_, kernel, **kwargs):
    return {"id": f"be.{id_}", "kernel": kernel, **kwargs}


def boundary(name, base):
    return node(
        name,
        "transport.boundary@1",
        structural="filter",
        base=f"be.{base}",
        inputs=[slice_("person", ("age",))],
    )


def graph_geography_definition(assignment):
    """Give the household and person layers distinct Frame column names."""
    definition = deepcopy(assignment)
    for system in definition["systems"]:
        for layer in system["layers"]:
            layer["output"] = f"household_{layer['output']}"
    return canonical_json(definition).decode()


def geography_nodes(assignment, assigned, derived):
    geo_params = {
        "definition": graph_geography_definition(assignment),
        "stream": select(ASSIGNMENT, "value", "stream"),
    }
    support = [edge(GEO_SYSTEM, "geo.support", "support")]
    # Ostbelgien Kindergeld facts use statistical_scope/nis_2025. The
    # geography chain uses the Statbel commune population surface.
    return [
        node(
            "geo.support",
            "geography.support_from_facts@1",
            population="be.open",
            params={**document("definition", SUPPORT), "system": GEO_SYSTEM},
            artifact_inputs=[edge("surface", "facts.precal")],
        ),
        node(
            "geo.assign",
            "geography.assign_atomic@1",
            population="be.open",
            inputs=[slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,))],
            outputs=[owned("household", column, "string") for column in assigned],
            params=geo_params,
            artifact_inputs=support,
        ),
        node(
            "geo.derive",
            "geography.derive@1",
            population="be.open",
            inputs=[slice_("household", assigned)],
            outputs=[owned("household", column, "string") for column in derived],
            params=geo_params,
            artifact_inputs=support,
        ),
        node(
            "geo.person",
            "geography.person_location@1",
            population="be.open",
            inputs=[slice_("household", derived), slice_("person", ("age",))],
            outputs=[owned("person", column, "string") for column in derived.values()],
            params={"columns": canonical_json(derived).decode()},
        ),
        node(
            "geo.gate",
            "geography.gate@1",
            population="be.open",
            inputs=[slice_("household", (*assigned, *derived))],
            params=geo_params,
            artifact_inputs=support,
        ),
    ]


def calibration_nodes(unemployment=False):
    """Prepare, compile and fit the targets. ``unemployment``: is that step on?"""
    bindings = read("calibration_bindings")
    outputs = [
        owned(row["entity"], row["name"], "int64" if "constant" in row else "bool")
        for row in bindings["columns"]
    ]
    problem_inputs = {entity: [] for entity in ENTITIES}
    for output in outputs:
        problem_inputs[output["entity"]].append(output["column"])
    if unemployment:
        problem_inputs["person"].append(UNEMPLOYMENT_FLAG)
    problem_inputs["household"].append(SOURCE_HOUSEHOLD_ID_COLUMN)
    problem_inputs["family_benefit_unit"].append(UNIT_HEAD)
    return [
        node(
            "targets.prepare",
            "calibration.prepare@1",
            population="be.central",
            inputs=[
                slice_(entity, names)
                for entity, names in bindings["required_inputs"].items()
            ],
            outputs=outputs,
            params={
                "bindings": select("calibration_bindings"),
                **document("references", "target_references"),
            },
        ),
        node(
            "targets.compile",
            "targets.compile@1",
            population="be.central",
            sources=[FACTS],
            params={"country": "be", **document("references", "target_references")},
        ),
        node(
            "targets.problem",
            "targets.problem@1",
            population="be.central",
            inputs=[
                slice_(entity, names)
                for entity, names in problem_inputs.items()
                if names
            ],
            params={"entities": list(ENTITIES), "weight_entity": WEIGHT_ENTITY},
            artifact_inputs=[
                edge("surface", "targets.compile"),
                edge("preparation", "targets.prepare"),
            ],
        ),
        node(
            "calibrate",
            "calibrate.ordered_adam@1",
            structural="reweight",
            base="be.central",
            # Free mass is inferred from adopted BE-MC11 in METHOD-CARD-BE.md.
            # Its 0.025 mass-change limit presumes calibrated mass may move.
            mass="free",
            inputs=[slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,))],
            weights={"entity": WEIGHT_ENTITY, "to_kind": "calibrated", "mass": "free"},
            # Engineering settings, with a reason for each in the resource.
            # No method-card row specifies them.
            params={
                name: select("calibration_settings", "value", name)
                for name in (
                    "epochs",
                    "learning_rate",
                    "mass",
                    "max_weight_ratio",
                    "weight_anchor",
                )
            },
            artifact_inputs=[edge("problem", "targets.problem")],
        ),
    ]


def predicate(column, operator, value):
    return {"column": column, "operator": operator, "value": value}


def predicate_node(id_, domains, columns, *, citation=""):
    bindings = {
        "schema_version": 1,
        "required_inputs": {"person": list(domains)},
        "input_domains": {"person": domains},
        "columns": [
            {"entity": "person", "name": name, "predicates": conditions}
            for name, _, conditions in columns
        ],
    }
    # The existing predicate kernel requires a reference document to identify
    # its preparation artifact. These diagnostic columns prepare no targets.
    references = canonical_json({"target_references": []})
    return node(
        id_,
        "calibration.prepare@1",
        population=FAMILY_BENEFITS,
        inputs=[slice_("person", domains)],
        outputs=[owned("person", name, dtype) for name, dtype, _ in columns],
        params={
            "bindings": canonical_json(bindings).decode(),
            "references": references.decode(),
            "references_sha256": hashlib.sha256(references).hexdigest(),
        },
        citation=citation,
    )


def integer_sum_node(id_, output, components):
    """Use the exact integer accumulator for dimensionless indicator sums."""
    outputs = {
        "measure": output,
        "unit": f"{output}_as_float",
        "universe_status": f"{output}_sign_status",
    }
    declaration = canonical_json(
        {
            "entity": "person",
            "components": [
                {"column": column, "sign": sign} for column, sign in components
            ],
            "add_backs": [],
            "floor": 0,
            "scale": 1,
            "outputs": outputs,
        }
    )
    return node(
        id_,
        "measure.combine@1",
        description="The measure output holds the exact signed integer sum.",
        population=FAMILY_BENEFITS,
        inputs=[slice_("person", [column for column, _ in components])],
        outputs=[
            owned("person", output, "int64"),
            owned("person", outputs["unit"], "float64"),
            owned("person", outputs["universe_status"], "string"),
        ],
        params={
            "measure": declaration.decode(),
            "measure_sha256": hashlib.sha256(declaration).hexdigest(),
        },
    )


def family_benefit_geography_nodes(year):
    rows = schemes(year)
    domains = {
        "age": {"kind": "nonnegative_integer"},
        "region_nuts1": {"values": sorted({region for _, region, _, _ in rows})},
        "community_code": {"values": [community for _, _, community, _ in rows]},
    }
    regional = []
    for program, region, community, age_limit in rows:
        domicile = [
            predicate("region_nuts1", "eq", region),
            predicate("community_code", "eq", community),
        ]
        regional.append(
            (
                f"{program}_child_candidate",
                "bool",
                [*domicile, predicate("age", "lt", age_limit)],
            )
        )
    regional.append((LGAF_SELECTOR, "bool", [predicate("age", "lt", 0)]))

    return [
        predicate_node(
            "family_benefits.selectors", domains, regional, citation=COHORT_CITATION
        ),
    ]


def is_family_benefit_binding(binding):
    views = binding.get("views") or ()
    if len(views) > 1:
        raise ValueError(f"{binding['id']} must have at most one view.")
    return len(views) == 1 and views[0].get("logical_entity") == "Child"


def family_benefit_bindings(bindings):
    return [row for row in bindings["bindings"] if is_family_benefit_binding(row)]


def other_bindings(bindings):
    others = [row for row in bindings["bindings"] if not is_family_benefit_binding(row)]
    for row in others:
        if (
            row.get("entity") != "person"
            or row.get("engine_entity") != "Person"
            or "views" in row
        ):
            raise ValueError(f"{row['id']} must bind person to Person without views.")
    return others


def family_benefit_scope(bindings, closure):
    family = family_benefit_bindings(bindings)
    paths = [row["rulespec_path"] for row in family]
    entries = [entry for entry in closure["entries"] if entry["rulespec_path"] in paths]
    return family, paths, entries


def closure_dtypes_and_inputs(entries, mapping):
    """Each input's dtype and the raw concepts it reads.

    The graph holds one column per input name. Entries that share a name must
    therefore agree on class, encoding, dtype and default value.
    """
    mapping_bindings = {
        (row["module"], row["engine_entity"], row["engine_input"]): row
        for row in mapping["bindings"]
    }
    supplies = {}
    raw_inputs = {}
    for entry in entries:
        name = entry["input"]
        kind = (entry["class"], entry.get("encoded_by"))
        if kind == ("defaulted", None):
            encoding = entry["value"]
            dtype = CLOSURE_DTYPES[type(encoding).__name__]
        elif kind == ("encoded", "graph_node") and name in GRAPH_NODE_DTYPES:
            encoding = entry["node"]
            dtype = GRAPH_NODE_DTYPES[name]
        elif kind == ("encoded", "concept_binding"):
            binding = mapping_bindings[entry["rulespec_path"], entry["entity"], name]
            encoding = (binding["concepts"], binding["transform"])
            inputs = [concept(concept_id) for concept_id in binding["concepts"]]
            for item in inputs:
                raw_inputs.setdefault(item.entity, set()).add(item.name)
            transform = binding["transform"]["kind"]
            if transform == "identity":
                dtype = CLOSURE_DTYPES[inputs[0].dtype]
            elif transform == "predicate":
                dtype = "bool"
            elif transform in ("sum", "scale"):
                dtype = "float64"
            elif transform == "coresident_child_count":
                dtype = "int64"
            elif transform == "recode":
                (dtype,) = {
                    CLOSURE_DTYPES[type(value).__name__]
                    for _, value in binding["transform"]["pairs"]
                }
            else:
                raise ValueError(
                    f"Unsupported Belgian closure transform {transform!r}."
                )
        else:
            raise ValueError(f"Unsupported Belgian closure entry {entry}.")
        supply = (kind, encoding, dtype)
        if supplies.setdefault(name, supply) != supply:
            raise ValueError(
                f"Conflicting Belgian closure entries for {name}: "
                f"{supplies[name]} and {supply}."
            )
    return {name: dtype for name, (_, _, dtype) in supplies.items()}, raw_inputs


def family_benefit_rule_nodes(bindings, closure, mapping):
    family, paths, entries = family_benefit_scope(bindings, closure)
    types, raw_inputs = closure_dtypes_and_inputs(entries, mapping)
    # compose's graph_node check compares to the physical entity's name,
    # Person, and cannot identify Child roots carried by a binding-local view.
    yield node(
        "family_benefits.closure",
        "concepts.encode@1",
        population=FAMILY_BENEFITS,
        inputs=[
            slice_("person", sorted(raw_inputs["person"])),
            slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,)),
        ],
        outputs=[owned("person", name, dtype) for name, dtype in sorted(types.items())],
        params={
            **document("mapping", "concept_mapping"),
            **document("closure", CLOSURE),
            "rulespec_paths": paths,
        },
    )
    roots = {}
    for entry in entries:
        roots.setdefault(entry["rulespec_path"], []).append(entry["input"])
    for row in family:
        variables = row["variables"]
        (view,) = row["views"]
        yield node(
            f"rules.{row['id']}",
            "simulate.rules_by_ref@1",
            population=FAMILY_BENEFITS,
            sources=[RULESPEC],
            rules_binding=row["id"],
            inputs=[
                slice_(
                    "person",
                    [view["selector"]["column"], *sorted(roots[row["rulespec_path"]])],
                )
            ],
            # At engine 753ce7d9 both Money and Count outputs here are
            # Decimal graph outputs (see axiom_rules_bindings.views_note).
            outputs=[owned("person", name, "float64") for name in variables],
            params={"variables": variables},
        )


def takeup_nodes(receipts):
    programs = receipts["programs"]
    domains = {}
    indicators = []
    sums = []
    for program in programs:
        judgment = program["judgment_column"]
        count = judgment.removesuffix("_judgment")
        domains[count] = {"values": [0.0, 1.0]}
        positive = f"{judgment}_positive"
        negative = f"{judgment}_negative"
        indicators.extend(
            [
                (positive, "int64", [predicate(count, "eq", 1)]),
                (negative, "int64", [predicate(count, "eq", 0)]),
            ]
        )
        sums.append(
            integer_sum_node(
                f"takeup.{program['program']}.judgment",
                judgment,
                [(positive, 1), (negative, -1)],
            )
        )
    # Count 0 means false in these modules. The receipt kernel accepts
    # judgment -1 for false and refuses judgment 0 as undetermined.
    return [
        predicate_node("takeup.entitlement_counts", domains, indicators),
        *sums,
        node(
            "takeup.assign",
            "takeup.assign@1",
            population=FAMILY_BENEFITS,
            inputs=[
                slice_(
                    "person",
                    [
                        receipts["seed_column"],
                        *(program["judgment_column"] for program in programs),
                    ],
                )
            ],
            outputs=[
                owned("person", program["output"], "bool") for program in programs
            ],
            params={
                "receipt_contract": select("receipt_contract", "json", "receipts"),
                "receipt_contract_sha256": select("receipt_contract", "sha256"),
            },
            artifact_inputs=[edge("surface", "facts.precal")],
        ),
    ]


def terminal_nodes(population, year):
    fit = [
        edge("problem", "targets.problem"),
        edge("solution", "calibrate"),
        edge("result", "calibrate"),
    ]
    surface = edge("surface", "targets.compile")
    diagnostics = edge("diagnostics", "calibration.diagnostics")
    gate_report = edge("gate_report", "gates.terminal")
    frame = {"entities": list(ENTITIES), "weight_entity": WEIGHT_ENTITY}
    return [
        node(
            "calibration.diagnostics",
            "diagnostics.calibration@1",
            population="be.terminal",
            inputs=[slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,))],
            params={"weight_entity": WEIGHT_ENTITY},
            artifact_inputs=[*fit, surface],
        ),
        node(
            "gates.terminal",
            "gates.battery@1",
            population="be.terminal",
            inputs=population,
            params={
                **frame,
                "country": "be",
                **document("gates", "checks"),
                "phase": "build.end",
                "release_candidate": False,
            },
            artifact_inputs=[
                *fit,
                diagnostics,
                surface,
                edge("donor_artifact_receipt", "evidence.donor_receipt"),
                edge("axiom_input_closure", "evidence.input_closure"),
                edge("donor_ranges", "evidence.donor_ranges"),
                edge("donor_support_bounds", "evidence.support"),
                edge("fit_weight_records", "evidence.weights"),
            ],
        ),
        node(
            "export.prepare",
            "export.prepare@1",
            population="be.terminal",
            inputs=population,
            params={**frame, "time_period": year},
            artifact_inputs=[gate_report],
        ),
        node(
            "export.readback",
            "export.readback@1",
            population="be.terminal",
            sources=[EXPORTED],
            artifact_inputs=[edge("export_descriptor", "export.prepare")],
        ),
        node(
            "package",
            "transport.package@1",
            population="be.terminal",
            params={"bindings": {"prepared": "engine_refs"}},
            artifact_inputs=[
                edge("export_readback", "export.readback"),
                gate_report,
                diagnostics,
                surface,
            ],
        ),
    ]


def donor_pin_params():
    return {
        "donor_source": DONOR,
        "donor_sha256": select("transport_inputs", "value", "donor", "sha256"),
        "donor_size": select("transport_inputs", "value", "donor", "size_bytes"),
    }


def closure_evidence_inputs(bindings, closure):
    """Every closure input, on the table that holds it, and the selectors."""
    household = {
        entry["input"] for entry in closure["entries"] if entry["entity"] == "Household"
    }
    person = {entry["input"] for entry in closure["entries"]} - household
    slices = [slice_("person", sorted(person | set(bindings["selectors"])))]
    if household:
        slices.append(slice_("household", sorted(household)))
    return slices


def evidence_nodes(graph, money, bindings, closure, checks):
    # The composer derives this same roster from terminal and problem reads.
    spec = {
        "country": "be",
        "resources": {
            "checks": checks,
            "money_normalization": money,
            "transport_graph": graph,
        },
    }
    ranged = support_roster_slices(spec, {"copied"})
    roster = {"support_roster": {"prepared": "support_roster"}}
    return [
        node(
            "evidence.donor_receipt",
            "transport.donor_receipt@1",
            population="be.open",
            sources=[DONOR],
            params={
                **donor_pin_params(),
                "donor_locator": select(
                    "transport_inputs", "value", "donor", "locator"
                ),
                "donor_revision": select(
                    "transport_inputs", "value", "donor", "revision"
                ),
                **document("source_stages", "source_stages"),
            },
        ),
        node(
            "evidence.donor_ranges",
            "transport.donor_ranges@1",
            population="be.open",
            inputs=ranged,
            params=roster,
        ),
        node(
            "evidence.input_closure",
            "transport.input_closure@1",
            population=TERMINAL,
            inputs=closure_evidence_inputs(bindings, closure),
            params={
                **document("closure", CLOSURE),
                **document("mapping", "concept_mapping"),
                **document("bindings", RULES_BINDINGS),
                "engine_refs": {"prepared": "engine_refs"},
            },
        ),
        node(
            "evidence.weights",
            "transport.weights_audit@1",
            population="be.terminal",
            inputs=[
                slice_("person", ("age",)),
                slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,)),
                slice_("family_benefit_unit", (UNIT_HEAD,)),
            ],
            params={
                "weight_entity": WEIGHT_ENTITY,
                "unit_entities": {"prepared": "unit_entities"},
            },
            artifact_inputs=[
                edge("problem", "targets.problem"),
                edge("solution", "calibrate"),
                edge("result", "calibrate"),
            ],
        ),
        node(
            "evidence.support",
            "transport.support_bounds@1",
            population="be.terminal",
            inputs=ranged,
            params=roster,
            artifact_inputs=[edge("donor_ranges", "evidence.donor_ranges")],
        ),
    ]


MONEY = "money_normalization"
MONEY_HOLD_FIXED = "money_normalization_hold_fixed"
AGING = "reference_aging"
MONEY_NORMALIZER = "be.money.normalize"
# The only other nodes that may read amounts, each with the columns it may read.
# Every one must run on be.family_benefits, after calibration. The graph holds
# them because pay_step_released says so, and check_pay_nodes holds it to that.
# The comparison comes only with an active diagnostic row.
PAY = ("person", "employment_income")
PAY_COMPARISON = f"be.{COMPARISON_NODES[DIAGNOSTICS]}"
MONEY_READERS = {
    "be.earnings.map": {PAY},
    "be.earnings.cents": {PAY},
    "be.work.flags": {PAY, NONFARM, FARM},
    "be.encode.work": {PAY, NONFARM, FARM},
    PAY_COMPARISON: {PAY},
}
# Only the normalizer may read these from the population, so no node can copy them
# on to the export. US rental income in this donor is about three times its official
# total. The donor's extreme-gains records start at ordinary weights here, so the
# Belgian total of realized capital gains means nothing.
BARRED_MONEY = {("person", "rental_income"), ("person", "realized_capital_gains")}
# The job step decides who has a job before calibration. Its first node asks only
# whether pay and profit are above zero, so it isn't in MONEY_READERS:
# check_money_reads holds the whole node instead.
JOB_FLAGS_NODE = "be.jobs.flags"
JOB_FLAGS = {
    "has_us_pay": PAY,
    "has_us_nonfarm_profit": NONFARM,
    "has_us_farm_profit": FARM,
}
JOB_POOL, JOB_CLASS_COUNT, JOB_BARRED, JOB_FIRST_AGE = "us_work_class", 8, 9, 15
JOB_FLAG, JOB_CLASS = "has_belgian_job", "belgian_job_class"
JOB_DRAW, JOB_STREAM = "belgian_job_draw", "be:jobs:v0"
# The two control runs, which change only be.jobs.pool.
JOB_RUNS = ("merged_classes", "random_in_cell")
# What the graph's pending list says of pay and jobs while the step is on.
JOBS_PENDING = (
    "The export leaves out pay, contributions and income tax. Pay is mapped to RSZ's 2025 pay classes for people with a Belgian job and is zero for everyone else. Before calibration, one node reads whether pay and self-employment income are above zero, and no amount.",
    "Employees living in Belgium only: people who work across the border, staff of international bodies and students with a student contract have no Belgian job here.",
)

# Who is self-employed as main work. The step draws them before calibration, after a
# first job draw by household group for women of 25 to 49.
SELF_OFF, SELF_WHO, SELF_INCOME = "off", "who", "income"
# Reference rows switch the two draws on together.
# The generator names them, and its check_self_rows holds each to its own cell. The
# package holds them parked, so both draws stay off.

# The household counts, and each woman's group. The parent pointers decide nothing here.
COUNTS_AS_ADULT, COUNTS_AS_CHILD = "counts_as_adult", "counts_as_child"
HOME_ADULTS, HOME_CHILDREN = "household_adults", "household_children"
WOMEN_GROUP = "women_household_group"
NO_GROUP = 0
COUNTS_UNDER_SIX, HOME_UNDER_SIX = "counts_under_six", "household_under_six"
FIRST_GROUP = "first_job_group"
FIRST_ADULT_AGE = 18
# The first job draw. Its winners are class 1 of the second draw, and class 10 is barred.
FIRST_JOB_FLAG, FIRST_JOB_CLASS = "wins_first_job_draw", "first_job_draw_class"
FIRST_JOB_STREAM, JOB_ORDER = "be:jobs:women:v0", "second_job_draw_class"
JOB_ORDER_CLASS_COUNT, JOB_ORDER_BARRED = 9, 10
# The draw of main self-employment.
MAIN_WORK_POOL, MAIN_WORK_STREAM = "main_work_class", "be:self:v0"
MAIN_WORK_FLAG = "self_employed_main_work"
MAIN_WORK_CLASS = "self_employed_main_work_class"
MAIN_WORK_CLASSES, MAIN_WORK_BARRED, MAIN_WORK_FIRST_AGE = [1, 2, 3, 4], 5, 15
# Readers while only the work draw is on.
SELF_READERS = {
    COUNTS_AS_ADULT: set(),
    COUNTS_AS_CHILD: set(),
    HOME_ADULTS: set(),
    HOME_CHILDREN: set(),
    WOMEN_GROUP: {"be.jobs.choose_women", "be.jobs.order", "be.self.choose"},
    COUNTS_UNDER_SIX: set(),
    HOME_UNDER_SIX: set(),
    FIRST_GROUP: {"be.jobs.choose_women", "be.jobs.order"},
    FIRST_JOB_FLAG: {"be.jobs.order", "be.self.pool"},
    FIRST_JOB_CLASS: set(),
    JOB_ORDER: {"be.jobs.choose"},
    MAIN_WORK_POOL: {"be.self.choose"},
    MAIN_WORK_FLAG: {PENSION_POOL_NODE, UNEMPLOYMENT_POOL_NODE},
    MAIN_WORK_CLASS: set(),
}
# Income order keys and the mapped amounts before decoding recorded zeros.
SELF_BANDS_NAME = SELF_BANDS_RESOURCE.removesuffix(".json")
INCOME_STREAM = "be:self:income_order:v0"
INCOME_DRAW = "self_employment_income_draw"
MAIN_COMPONENT = "self_employment_main_component"
MAIN_ORDER, SIDE_ORDER = "self_employment_main_order", "self_employment_side_order"
SIDE_WORK_FLAG = "self_employed_side_work"
MAIN_MAP, SIDE_MAP = "self_employment_main_mapped", "self_employment_side_mapped"
NET_INCOME = "self_employment_net_income"
NET_CONTRIBUTION = "self_employment_contribution_on_net"
INCOME_COLUMNS = (
    INCOME_DRAW,
    MAIN_COMPONENT,
    MAIN_ORDER,
    SIDE_ORDER,
    SIDE_WORK_FLAG,
    MAIN_MAP,
    SIDE_MAP,
    NET_INCOME,
    NET_CONTRIBUTION,
)
PROFIT_CENTS = tuple(f"{name}_cents" for _, name in (NONFARM, FARM))
# Every integer between zero and twice the offset is exact in float64.
SIDE_OFFSET = 2**52
MINIMUM_DRAW = 5e-324
GROSS_NODE = "be.self.gross"
GROSS_PATHS = (
    "be/regulations/social_security/self_employed/contributions.yaml",
    WORK_TAX_FILE,
)
GROSS_ENTRIES = {
    SELF_OFF: {"class": "encoded", "encoded_by": "concept_binding"},
    SELF_INCOME: {
        "class": "encoded",
        "encoded_by": "graph_node",
        "node": GROSS_NODE,
        "reason": "The income map gives income after contributions. Add the contribution on that income once.",
    },
    SELF_WHO: {
        "class": "defaulted",
        "value": 0.0,
        "reason": (
            "A Belgian draw says who is self-employed, and nothing says yet what they "
            "earn. So the income rules get no self-employment from anybody, and US "
            "profits no longer reach them."
        ),
        "citation": "Royal Decree No. 38 of 27 July 1967, article 11 section 2",
        "new_default": True,
    },
}
GROSS_UNMAPPED = {
    "fact:person.farm_self_employment_income": (
        "While Belgium's own draw says who is self-employed, no rule reads US farm "
        f"profit. {GROSS_INCOME} takes a default of zero in both files that read it. "
        "Whether this profit is above zero still orders people in the draw."
    ),
    "fact:person.nonfarm_self_employment_income": (
        "While Belgium's own draw says who is self-employed, no rule reads US business "
        f"profit. {GROSS_INCOME} takes a default of zero in both files that read it. "
        "Whether this profit is above zero still orders people in the draw."
    ),
}
# The closure's own texts count its defaults: off, and with the two above.
GROSS_TEXTS = (
    (
        "description",
        "89 entries, 66 of them defaults",
        "89 entries, 68 of them defaults",
    ),
    ("status", "This closure holds 211 defaults", "This closure holds 213 defaults"),
    (
        "status",
        "set the 66 defaults of the four income modules",
        "set the 68 defaults of the four income modules",
    ),
)
MAIN_WORK_PENDING = (
    "Who is self-employed as main work is a Belgian draw, for test builds. It serves "
    "work and the pools of pensions and unemployment benefit only. The income rules get "
    "no self-employment: gross income is zero for everybody, and the build stops if an "
    "amount of it isn't. So totals of contributions and income tax mean nothing here."
)

# The unemployment step decides who receives unemployment benefit, after the jobs step
# and before calibration. Everybody in the pool has the same chance.
UNEMPLOYMENT_AGES = (18, 64)
IN_POOL, BARRED_FROM_POOL = (1, 2, 3), 4
UNEMPLOYMENT_POOL, UNEMPLOYMENT_REST = (
    "unemployment_pool_group",
    "unemployment_rest_group",
)
UNEMPLOYMENT_FLAG = "receives_unemployment_benefit"
JOBSEEKER_FLAG = "receives_unemployment_benefit_as_jobseeker"
OTHER_FLAG = "receives_unemployment_benefit_other"
# Each node of the step: the person columns it reads, and those it writes.
UNEMPLOYMENT_NODES = {
    "be.unemployment.pool": (
        {
            "age",
            "enrolled_full_time",
            JOB_FLAG,
            "labour_force_status",
            "usual_weekly_hours",
            "weeks_looking_for_work",
        },
        {UNEMPLOYMENT_POOL},
    ),
    "be.unemployment.jobseekers": (
        {"age", "region_nuts1", "sex", "take_up_seed", UNEMPLOYMENT_POOL},
        {JOBSEEKER_FLAG, "unemployment_jobseeker_class"},
    ),
    "be.unemployment.rest": (
        {JOBSEEKER_FLAG, UNEMPLOYMENT_POOL},
        {UNEMPLOYMENT_REST},
    ),
    "be.unemployment.others": (
        {"age", "take_up_seed", UNEMPLOYMENT_REST},
        {OTHER_FLAG, "unemployment_other_class"},
    ),
    "be.unemployment.receives": ({JOBSEEKER_FLAG, OTHER_FLAG}, {UNEMPLOYMENT_FLAG}),
}
UNEMPLOYMENT_PENDING = "Unemployment benefit is a true-or-false column for an average month of 2025. It has no amount, and the export leaves it out."


def money_node(money, resource=MONEY):
    """Convert every declared dollar column once, after calibration.

    The no-ageing run passes money_normalization_hold_fixed.json and its resource
    name in place of the packaged file. No packaged node reads that file.
    """
    declaration = validate_money_normalization(money)
    columns = declaration["columns"]
    suffix = declaration["cents_suffix"]
    pairs = [(entity, name) for entity, names in columns.items() for name in names]
    return node(
        MONEY_NORMALIZER.removeprefix("be."),
        "money.normalize@1",
        population=FAMILY_BENEFITS,
        sources=[FACTS],
        inputs=[slice_(entity, names) for entity, names in columns.items()],
        outputs=[
            *({**owned(*pair, "float64"), "rewrite": True} for pair in pairs),
            *(owned(entity, name + suffix, "int64") for entity, name in pairs),
        ],
        params={
            **document("declaration", resource),
            **document("factor_context", AGING),
            # Belgium declares no factor profile, so there is nothing to select.
            "profile_selection": "{}",
        },
    )


def money_cells(declaration):
    """Every column that holds money, and the cents made from it."""
    cells = set(money_column_rosters(declaration)) | {
        (item.entity, item.name) for item in CONCEPTS if item.unit is Unit.BASE_CURRENCY
    }
    # Scratch cents also carry donor money even though they are not concepts.
    return cells | {
        (entity, column + declaration["cents_suffix"]) for entity, column in cells
    }


def cells_read(row):
    """Every cell a node's kernel can see.

    A rewrite hands the kernel the column's old values, listed as an input or not.
    materialized_expand_outputs would do the same, so check_money_reads refuses it.
    """
    listed = [
        (item["entity"], column)
        for item in row.get("inputs", ())
        for column in item["columns"]
    ]
    rewritten = [
        (output["entity"], output["column"])
        for output in row.get("outputs", ())
        if output.get("rewrite")
    ]
    return list(dict.fromkeys([*listed, *rewritten]))


def check_money_reads(graph, declaration, money_columns, state=SELF_OFF):
    """Refuse any reader of money that isn't named, wherever it sits.

    be.jobs.flags runs before calibration and every other reader after it. So that
    one must be exactly its declared node, which writes no amount. The shared
    composition check exempts its kernel by name, so no other node may use it.
    Only the income order may read normalized profit while the draw is on.
    """
    suffix = declaration["cents_suffix"]
    readers = {
        MONEY_NORMALIZER: set(normalized_column_families(declaration)),
        JOB_FLAGS_NODE: set(JOB_FLAGS.values()),
        **MONEY_READERS,
    }
    if state != SELF_OFF:
        readers |= {
            name: readers[name] - {NONFARM, FARM}
            for name in ("be.work.flags", "be.encode.work")
        }
    if state == SELF_INCOME:
        readers["be.self.order"] = {("person", name) for name in PROFIT_CENTS}
    barred = {
        (entity, column + end)
        for entity, column in BARRED_MONEY
        for end in ("", suffix)
    }
    for row in graph["nodes"]:
        # It hands a kernel a column's values without an input or a rewrite.
        if "materialized_expand_outputs" in row.get("params", {}):
            raise ValueError(
                f"{row['id']} declares a materialized_expand_outputs parameter."
            )
        if row["kernel"] == "money.normalize@1" and row["id"] != MONEY_NORMALIZER:
            raise ValueError(
                f"{row['id']} normalizes money. Only {MONEY_NORMALIZER} may."
            )
        flags = row["id"] == JOB_FLAGS_NODE
        if flags and row != job_flags_node():
            raise ValueError(
                f"{JOB_FLAGS_NODE} reads money before calibration, so it must be "
                "exactly the job step's own node."
            )
        if row["kernel"] == "transport.positive_flags@1" and not flags:
            raise ValueError(
                f"{row['id']} runs transport.positive_flags@1. Only {JOB_FLAGS_NODE} "
                "may."
            )
        for cell in cells_read(row):
            if cell in barred and row["id"] != MONEY_NORMALIZER:
                raise ValueError(
                    f"{row['id']} reads barred money column {'.'.join(cell)}."
                )
            if cell in money_columns and cell not in readers.get(row["id"], ()):
                raise ValueError(f"{row['id']} reads money column {'.'.join(cell)}.")
        if (
            row["id"] in readers
            and not flags
            and row.get("population") != FAMILY_BENEFITS
        ):
            raise ValueError(f"{row['id']} may read money only on {FAMILY_BENEFITS}.")


def check_income_columns(graph, bindings, closure, mapping, state):
    """Hold each mapped column to its writers and its immediate readers."""
    rows = graph["nodes"]
    tax = any(row["id"] == TOTAL_NODE for row in rows)
    maps, gross = income_nodes(state, closure, tax)
    expected = [*self_nodes(state), *maps, *gross]
    protected = set(INCOME_COLUMNS)
    if state == SELF_INCOME:
        protected.add(GROSS_INCOME)
    ids = [row["id"] for row in rows]
    if state == SELF_INCOME and len(ids) != len(set(ids)):
        raise ValueError("The graph repeats a node name.")

    def writes(row):
        return any(item["column"] in protected for item in row.get("outputs", ()))

    if [row for row in rows if writes(row)] != [row for row in expected if writes(row)]:
        raise ValueError("The income columns must have exactly their declared writers.")
    readers = {name: set() for name in protected}
    for row in expected:
        for _, name in cells_read(row):
            if name in protected:
                readers[name].add(row["id"])
    if state == SELF_INCOME:
        readers[SIDE_WORK_FLAG].add("be.work.flags")
        rules = {
            row["id"]: row
            for row in work_rule_nodes(bindings, closure, mapping)
            if ("person", GROSS_INCOME) in cells_read(row)
        }
        if {row["id"]: row for row in rows if row["id"] in rules} != rules:
            raise ValueError(
                "The rules and corrections must read gross income exactly as declared."
            )
        readers[GROSS_INCOME] = {
            *rules,
            CLOSURE_EVIDENCE,
            f"be.{COMPARISON_NODES['holdout_references']}",
        }
        for row in rows:
            if row["id"] == CLOSURE_EVIDENCE and (
                row["kernel"] != "transport.input_closure@1"
                or row["inputs"] != closure_evidence_inputs(bindings, closure)
                or row.get("outputs")
            ):
                raise ValueError(
                    "The closure evidence must only read the declared inputs."
                )
            if row["id"] == f"be.{COMPARISON_NODES['holdout_references']}" and (
                row["kernel"] != "takeup.compare@1"
                or row.get("outputs")
                or row.get("population") != FAMILY_BENEFITS
            ):
                raise ValueError(
                    "The gross income holdout must only compare the declared inputs."
                )
        order = [row["id"] for row in maps] + [
            "be.work.flags",
            "be.encode.work",
            *[row["id"] for row in gross],
            COSTS_NODE,
        ]
        if [name for name in ids if name in order] != order:
            raise ValueError("The income nodes are missing or out of order.")
    for row in rows:
        for entity, name in cells_read(row):
            if name in protected and (
                entity != "person" or row["id"] not in readers[name]
            ):
                raise ValueError(f"{row['id']} must not read {name}.")


def check_money_inputs(
    graph, bindings, closure, mapping, money, runs=None, *, state=None
):
    """Refuse any other reader of the rules inputs that hold pay or profit.

    An encoder writes pay and profit again under the rules' own input names,
    which check_money_reads doesn't know. Only the rules that take them, the
    closure evidence and the comparisons may read those copies.
    """
    if state is None:
        state = (
            SELF_INCOME
            if any(entry.get("node") == GROSS_NODE for entry in closure["entries"])
            else SELF_OFF
        )
    check_income_columns(graph, bindings, closure, mapping, state)
    cells = money_cells(validate_money_normalization(money))
    concepts = {
        (row["module"], row["engine_entity"], row["engine_input"]): row["concepts"]
        for row in mapping["bindings"]
    }
    copies = set()
    for entry in closure["entries"]:
        if entry.get("encoded_by") != "concept_binding":
            continue
        key = entry["rulespec_path"], entry["entity"], entry["input"]
        sources = {(item.entity, item.name) for item in map(concept, concepts[key])}
        if sources & cells:
            table = "household" if entry["entity"] == "Household" else "person"
            copies.add((table, entry["input"]))
    readers = {
        "be.evidence.input_closure": "transport.input_closure@1",
        **{
            run["node"]: "simulate.rules_by_ref@1"
            for row in other_bindings(bindings)
            for run in binding_runs(row, runs)
        },
        **{f"be.{name}": "takeup.compare@1" for name in COMPARISON_NODES.values()},
        **CORRECTION_MONEY_READERS,
    }
    for row in graph["nodes"]:
        if readers.get(row["id"]) == row["kernel"]:
            continue
        if held := copies.intersection(cells_read(row)):
            raise ValueError(
                f"{row['id']} must not read {sorted(name for _, name in held)}: "
                "these rules inputs hold pay or profit."
            )


def calibration_ancestors(graph):
    """Each node that sets weights, and every node that runs before one.

    A node sets weights if it is the calibration endpoint, runs a ``calibrate``
    kernel or reweights a population under any kernel's name.
    A structural node waits for its base and for every node on it. Any other
    node waits for its population, for the artifacts it reads and for the nodes
    on that population that write a column it reads. A rewrite reads the column.
    """
    rows = {row["id"]: row for row in graph["nodes"]}

    def before(row):
        found = {item["producer"] for item in row.get("artifact_inputs", ())}
        version = row.get("base") or row.get("population")
        if version is None:
            return found
        reads = set(cells_read(row))
        for name, other in rows.items():
            writes = {
                (item["entity"], item["column"]) for item in other.get("outputs", ())
            }
            if other.get("population") == version and (
                row.get("base") or reads & writes
            ):
                found.add(name)
        return found | {version}

    waiting = {graph["endpoints"]["calibration"]} | {
        name
        for name, row in rows.items()
        if row["kernel"].startswith("calibrate.") or row.get("structural") == "reweight"
    }
    ancestors = set()
    while waiting:
        name = waiting.pop()
        ancestors.add(name)
        waiting |= before(rows[name]) - ancestors
    return ancestors


#: A Chronicle fact key, wherever it stands in a text.
FACT_KEY = re.compile(r"ledger\.\w+\.v\d+:[0-9a-f]+")


def from_json(value):
    """Parse JSON text until it is no longer JSON text."""
    while isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            break
    return value


def carries_compared_rows(value, resource, references, facts):
    """Whether a parameter selects a compared document or holds a row of it.

    A row is known by its name, its reference_set, its selector or any fact key
    that the inventory lists for it. Rows reach a node as JSON text, so text is
    parsed until it is no longer text.
    """
    value = from_json(value)
    if isinstance(value, str):
        return not facts.isdisjoint(FACT_KEY.findall(value))
    if isinstance(value, dict):
        rows = references["target_references"]
        if (
            str(value.get("resource")).removesuffix(".json") == resource
            or value.get("reference_set") == references["reference_set"]
            or value.get("name") in [row["name"] for row in rows]
            or value in [row["ledger_selector"] for row in rows]
        ):
            return True
        value = [*value, *value.values()]
    return isinstance(value, list | tuple) and any(
        carries_compared_rows(item, resource, references, facts) for item in value
    )


def carries_other_references(value):
    """Whether a parameter holds references that aren't a whole approved file."""
    value = from_json(value)
    if isinstance(value, dict):
        if "target_references" in value and canonical_json(value) in [
            canonical_json(read(resource)) for resource in CALIBRATION_REFERENCES
        ]:
            return False
        # An empty list or selector names no reference.
        if REFERENCE_FIELDS & {key for key, item in value.items() if item}:
            return True
        value = list(value.values())
    return isinstance(value, list | tuple) and any(
        carries_other_references(item) for item in value
    )


def selected_resources(value):
    """Each resource a parameter selects, wherever composition would load it."""
    if isinstance(value, dict) and "resource" in value:
        return {str(value["resource"]).removesuffix(".json")}
    if isinstance(value, list | tuple):
        return set().union(*map(selected_resources, value))
    return set()


def selects_part(value):
    """Whether a parameter selects a path inside an approved reference file."""
    if isinstance(value, dict) and "resource" in value:
        approved = selected_resources(value) & set(CALIBRATION_REFERENCES)
        return bool(approved and value.get("path"))
    return isinstance(value, list | tuple) and any(map(selects_part, value))


def fact_keys(entry):
    """Every fact and semantic key that one resolved_reads entry lists."""
    return {
        key
        for field in ("base_facts", "operand_facts", "semantic_facts")
        for fact in entry[field]
        for key in fact.values()
    }


def check_comparison_ancestry(graph, documents):
    """Keep the compared rows away from the weights they are compared with.

    The shared validate_transport_calibration_ancestry refuses a selection of
    holdout_references and a source named for holdouts. This also refuses
    embedded holdout rows, and does all of it for the diagnostic document.

    The shared compiler takes many names and selectors for one fact, so this
    doesn't try to list them. A node that calibration waits for may take
    references only from CALIBRATION_REFERENCES, by selecting the whole file or as
    content equal to it. Any other resource it selects is opened and must hold
    none. check_calibration_reads then checks what the approved files hold.

    The checks read plain JSON, which is all a graph file can hold. Composition
    takes any mapping, so a graph with another kind of object is refused.
    """
    try:
        graph = json.loads(json.dumps(graph))
    except TypeError as error:
        raise ValueError(f"The graph must be plain JSON: {error}.") from error
    reads = read("reference_inventory")["resolved_reads"]
    facts = {
        resource: set().union(
            *(
                fact_keys(entry)
                for entry in reads
                if entry["reference_set"] == references["reference_set"]
            )
        )
        for resource, references in documents.items()
    }
    ancestors = calibration_ancestors(graph)
    for row in graph["nodes"]:
        if row["id"] not in ancestors:
            continue
        if any("diagnostic" in source.lower() for source in row.get("sources", ())):
            raise ValueError(
                f"{row['id']} reads a diagnostic source, and calibration waits for it."
            )
        # Walk the dictionary itself: a parameter's own name can name a row.
        params = row.get("params") or {}
        opened = selected_resources(list(params.values())) - {
            *CALIBRATION_REFERENCES,
            *documents,
        }
        held = [params, *map(read, sorted(opened))]
        for resource, references in documents.items():
            if carries_compared_rows(held, resource, references, facts[resource]):
                raise ValueError(
                    f"{row['id']} selects or embeds {resource}.json, or a fact its "
                    "rows read, and calibration waits for it. Those rows are compared "
                    "with the calibrated model, so nothing that can move its weights "
                    "may hold them."
                )
        # A part could be a second document that check_calibration_reads never sees.
        if selects_part(list(params.values())):
            raise ValueError(
                f"{row['id']} selects part of an approved reference file, and "
                "calibration waits for it. It must select the whole file."
            )
        if carries_other_references(held):
            raise ValueError(
                f"{row['id']} holds references that aren't a whole approved file, "
                "and calibration waits for it. It may take references only from "
                f"{', '.join(f'{name}.json' for name in CALIBRATION_REFERENCES)}."
            )


def reviewed_reads(row, reference_set, entries):
    """The keys of the facts one reference row reads, from the reviewed inventory.

    The generator resolves each selector and operand in the pinned feed and lists
    every fact it finds, so equivalent selectors and rosters list the same facts.
    The entry holds only for the selector it was made from. mass_references has no
    entry, so its row must pin one aggregate fact key, which is all it can match.
    """
    name, selector = row["name"], row.get("ledger_selector") or {}
    operation = row.get("value_operation") or "identity"
    operands = row.get("value_operands") or []
    if row.get("ledger_fact_key") or row.get("ledger_source_record_id"):
        raise ValueError(f"{name} names a fact outside its selector.")
    if reference_set == "mass":
        key = selector.get("aggregate_fact_key")
        if not key or not isinstance(key, str) or operation != "identity" or operands:
            raise ValueError(f"{name} must read one fact, by its aggregate fact key.")
        return {key}
    entry = entries.get((reference_set, name))
    if entry is None or entry["selector_sha256"] != selector_digest(row):
        raise ValueError(
            f"{name} reads facts that reference_inventory.json doesn't list. "
            "Run tools/generate_be_target_references.py."
        )
    if (
        operation not in INVENTORIED_OPERATIONS
        # A linear combination reads nothing through its own selector.
        or bool(entry["base_facts"]) == (operation == "linear_combination")
        or any(
            operand.get("role") == "base"
            and operand.keys() - {"role", "expected_member_count"}
            for operand in operands
        )
    ):
        raise ValueError(
            f"{name} may read facts that its reference_inventory.json entry leaves "
            f"out, because of its operation {operation} or its base operand."
        )
    return fact_keys(entry)


def check_calibration_reads(documents, compared, inventory):
    """Refuse an approved file that reads or names a compared fact.

    ``documents`` are the approved files, ``compared`` the holdouts and
    diagnostics. A parked compared row counts, because activating it must not
    reveal that calibration has already read its fact. The inventory covers what
    an active row reads. No other text in the file may hold a compared key.
    """
    entries = {
        (entry["reference_set"], entry["name"]): entry
        for entry in inventory["resolved_reads"]
    }
    readers = {}
    for references in compared.values():
        for row in references["target_references"]:
            for key in reviewed_reads(row, references["reference_set"], entries):
                readers.setdefault(key, set()).add(row["name"])
    for references in documents:
        for row in active_rows(references):
            reads = reviewed_reads(row, references["reference_set"], entries)
            if shared := reads & readers.keys():
                names = sorted(set().union(*(readers[key] for key in shared)))
                raise ValueError(
                    f"{row['name']} runs before calibration and reads a fact that "
                    f"{names} compare with the calibrated model."
                )
        rest = {
            **references,
            "target_references": [
                {
                    key: value
                    for key, value in row.items()
                    if key not in ("ledger_selector", "value_operands")
                }
                for row in active_rows(references)
            ],
        }
        text = json.dumps(rest)
        if named := sorted(key for key in readers if key in text):
            raise ValueError(
                f"The {references['reference_set']} references name {named} outside "
                "a selector or operand. Those facts are compared with the "
                "calibrated model."
            )


def validate_money(graph, money, aging, year):
    """Refuse a factor profile, a factor for another year, or a changed node.

    check_policy_year has already compared the file's own year.
    """
    declaration = validate_money_normalization(money)
    if declaration["factor_profile"] is not None:
        raise ValueError(
            "Belgium's money factors must be named directly, not chosen through "
            "a factor profile."
        )
    selected = sorted(
        {
            entry["factor_id"]
            for entry in declaration["index_family_factors"].values()
            if "factor_id" in entry
        }
    )
    for factor_id, entry in validate_factor_context(aging, selected).items():
        check_money_factor(entry, declaration)
        slots = entry["declaration"]["target_schedule"]
        covered = (
            slots[0]["validation"]["period_coverage"]["start_date"],
            slots[-1]["validation"]["period_coverage"]["end_date"],
        )
        if covered != (f"{year}-01-01", f"{year}-12-31"):
            raise ValueError(f"Money factor {factor_id} doesn't cover {year}.")
    found = [row for row in graph["nodes"] if row["id"] == MONEY_NORMALIZER]
    if found != [money_node(money)]:
        raise ValueError(
            f"{MONEY_NORMALIZER} must run once with the packaged declaration "
            "and factor context."
        )


PAY_USE = "quantile_surface:wages"
PAY_ROWS = 5


def pay_step_released(references, selection):
    """True only when all five RSZ pay rows are active and none is exempt.

    The rows are the switch, so there is no flag to forget. They are active: Max
    decided pay on 2026-12-23 (d4552). test_be_decided_rows refuses active rows that
    no recorded decision names.
    """
    rows = [
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") == PAY_USE
    ]
    exempt = {
        row["name"]
        for row in selection_resources(selection).get(
            "precal_references", {"exempt": []}
        )["exempt"]
    }
    # Shared activation takes an empty status for a placeholder and a missing one
    # for active. This switch takes neither: each row must state its own.
    if unstated := [
        row["name"] for row in rows if not row["metadata"].get("activation_status")
    ]:
        raise ValueError(f"RSZ pay rows must state activation_status: {unstated}.")
    states = {
        (row["metadata"]["activation_status"] == "active", row["name"] in exempt)
        for row in rows
    }
    if len(rows) != PAY_ROWS or states not in ({(True, False)}, {(False, True)}):
        raise ValueError(
            "The five RSZ pay rows switch together: all active and selected, or "
            "all parked and exempt."
        )
    return states == {(True, False)}


def pay_nodes(released, jobs=False):
    """The pay map and its cents, or nothing while the pay rows are parked.

    With the job step on, the map pays exactly the people with a Belgian job. Someone
    without US pay takes a place by the job draw. It is between 0 and 1, so they rank
    below everybody with a dollar of pay or more.
    """
    if not released:
        return []
    entity, column = PAY
    flagged = {"flag_column": JOB_FLAG, "fill_column": JOB_DRAW} if jobs else {}
    cents = {
        "entity": entity,
        "columns": [
            {
                "source_column": column,
                "output_column": f"{column}_cents",
                "quantum": "0.01",
                "rounding": "half_even",
                "universe_output_column": f"{column}_universe_status",
            }
        ],
    }
    return [
        node(
            "earnings.map",
            "transport.quantile_map@3" if jobs else "transport.quantile_map@2",
            population=FAMILY_BENEFITS,
            inputs=[slice_(entity, (column, *flagged.values()))],
            outputs=[{**owned(entity, column, "float64"), "rewrite": True}],
            params={
                "entity": entity,
                "column": column,
                "bands": select("earnings_bands", "json", "map_bands"),
                "bands_sha256": select("earnings_bands", "sha256"),
                "interpolation": select("earnings_bands", "json", "tail"),
                **flagged,
            },
            artifact_inputs=[edge("surface", "facts.precal")],
        ),
        node(
            "earnings.cents",
            "money.minor_units@1",
            population=FAMILY_BENEFITS,
            inputs=[slice_(entity, (column,))],
            outputs=[
                owned(entity, f"{column}_cents", "int64"),
                owned(entity, f"{column}_universe_status", "string"),
            ],
            params={
                "declaration": canonical_json(cents).decode(),
                "measurement_id": "rsz_daily_wage_class_2025q1_v1",
            },
        ),
    ]


def check_pay_nodes(graph, released, compared):
    """The graph holds every pay reader when the rows release them, else none.

    The comparison also needs an active diagnostic row, which ``compared`` says.
    """
    found = [
        row["id"]
        for row in graph["nodes"]
        if row["id"] in MONEY_READERS
        or row["id"].startswith("be.earnings.")
        or any(
            (item["entity"], item["column"]) == PAY for item in row.get("outputs", ())
        )
    ]
    expected = [
        name
        for name in MONEY_READERS
        if released and (name != PAY_COMPARISON or compared)
    ]
    if found != expected:
        raise ValueError(
            f"Pay nodes {found} don't match the pay switch, which allows {expected}."
        )
    # A listed node could still write pay a second time.
    writers = [
        row["id"]
        for row in graph["nodes"]
        for item in row.get("outputs", ())
        if (item["entity"], item["column"]) == PAY
    ]
    if released and writers != ["be.earnings.map"]:
        raise ValueError(
            f"Only be.earnings.map may write {'.'.join(PAY)}, once. Found {writers}."
        )


def job_flags_node():
    """Whether US pay and each self-employment income are above zero, and no amount."""
    flags = {flag: column for flag, (_, column) in JOB_FLAGS.items()}
    return node(
        JOB_FLAGS_NODE.removeprefix("be."),
        "transport.positive_flags@1",
        population="be.central",
        inputs=[slice_("person", flags.values())],
        outputs=[owned("person", flag, "bool") for flag in flags],
        params={"entity": "person", "flags": canonical_json(flags).decode()},
    )


def job_pool_expression(run="main"):
    """Each person's work class, from US answers. The first test that holds decides.

    be.jobs.choose fills a cell in the order of codes 1 to 8 and never takes 9. Code 5
    comes before 6 because those people said that they have a job, which is what a
    count at the end of a quarter measures. A loss isn't above zero, so it bars nobody.

    ``merged_classes`` turns codes 1 to 4 into one class. ``random_in_cell`` bars only
    people under 15 and people with a self-employment profit, whatever their US work.
    """
    if run not in ("main", *JOB_RUNS):
        raise ValueError(f"Unknown job run {run!r}.")

    def says(status):
        return ["eq", ["column", "labour_force_status"], status]

    pay, nonfarm, farm = (["column", flag] for flag in JOB_FLAGS)
    age, student = ["column", "age"], ["column", "enrolled_full_time"]
    hours = ["column", "usual_weekly_hours"]
    weeks_looking = ["column", "weeks_looking_for_work"]
    # The kernel has no "less than".
    under_15 = ["le", age, JOB_FIRST_AGE - 1]
    if run == "random_in_cell":
        return ["where", ["or", under_15, nonfarm, farm], JOB_BARRED, 1]
    out_of_reach = ["or", nonfarm, farm, ["ge", age, 65], student]
    out_of_reach += [says("disabled"), says("retired")]
    tests = [
        (under_15, JOB_BARRED),
        (["and", pay, ["or", student, ["le", hours, 0]]], 4),
        (["and", pay, says("employed"), ["le", weeks_looking, 0]], 1),
        (["and", pay, says("employed")], 2),
        (pay, 3),
        # From here on, nobody has US pay.
        (out_of_reach, JOB_BARRED),
        (["gt", hours, 0], 6),
        (says("employed"), 5),
        (says("unemployed"), 7),
        (says("other_inactive"), 8),
    ]
    expression = JOB_BARRED
    for test, code in reversed(tests):
        merged = run == "merged_classes" and code <= 4
        expression = ["where", test, 1 if merged else code, expression]
    return expression


def job_pool_node(run="main"):
    """The work class. Every run reads the same columns, used or not."""
    return person_columns_node(
        "jobs.pool",
        (
            "age",
            "enrolled_full_time",
            "usual_weekly_hours",
            "labour_force_status",
            "weeks_looking_for_work",
            *JOB_FLAGS,
        ),
        [(JOB_POOL, "int64", job_pool_expression(run))],
        population="be.central",
    )


def job_cells():
    """The 72 cells, each with the rows that give its rate."""
    return [
        {
            "name": f"{region.lower()}__{sex}__{age}",
            "predicates": [
                predicate("region_nuts1", "eq", region),
                predicate("sex", "eq", sex),
                predicate("age", "ge", lower),
                *([] if upper is None else [predicate("age", "lt", upper)]),
            ],
            "numerator": [
                job_employees_name(region, sex, age, quarter)
                for quarter in JOB_QUARTERS
            ],
            "denominator": [job_residents_name(region, sex, age)],
        }
        for region in REGIONS
        for sex in JOB_SEXES
        for age, _, lower, upper, _ in JOB_AGES
    ]


def job_assignment(state=SELF_OFF):
    """The job draw. After a first draw, its classes are be.jobs.order's own."""
    column, count, barred = (
        (JOB_POOL, JOB_CLASS_COUNT, JOB_BARRED)
        if state == SELF_OFF
        else (JOB_ORDER, JOB_ORDER_CLASS_COUNT, JOB_ORDER_BARRED)
    )
    return {
        "seed_column": "take_up_seed",
        "seed": 0,
        "stream": JOB_STREAM,
        "class_column": column,
        "classes": list(range(1, count + 1)),
        "barred_class": barred,
        "input_domains": {
            "age": {"kind": "nonnegative_integer"},
            "region_nuts1": {"values": list(REGIONS)},
            "sex": {"values": ["female", "male"]},
        },
        "eligible": [predicate("age", "ge", JOB_FIRST_AGE)],
        "cells": job_cells(),
        "mode": "ordered",
        "outputs": {"flag": JOB_FLAG, "class": JOB_CLASS, "draw": JOB_DRAW},
    }


def job_choice_node(state=SELF_OFF):
    """Who has a Belgian job: each cell's rate times its people, in class order."""
    declared = job_assignment(state)
    assignment = canonical_json(declared)
    return node(
        "jobs.choose",
        "takeup.assign_ordered@1",
        population="be.central",
        inputs=[
            slice_(
                "person",
                (
                    "take_up_seed",
                    "age",
                    "sex",
                    "region_nuts1",
                    declared["class_column"],
                ),
            )
        ],
        outputs=[
            owned("person", JOB_FLAG, "bool"),
            owned("person", JOB_CLASS, "int64"),
            owned("person", JOB_DRAW, "float64"),
        ],
        params={
            "assignment": assignment.decode(),
            "assignment_sha256": hashlib.sha256(assignment).hexdigest(),
        },
        artifact_inputs=[edge("surface", "facts.precal")],
    )


def jobs_nodes(jobs, state=SELF_OFF, run="main"):
    """The three nodes of the job step, or nothing while it is off.

    ``state`` adds the three nodes of the first draw, between the pool and the choice.
    ``run`` is a control run's pool.
    """
    if not jobs:
        return []
    first = [] if state == SELF_OFF else first_job_nodes()
    return [job_flags_node(), job_pool_node(run), *first, job_choice_node(state)]


def first_group_column():
    """Only the split rule needs an age cut inside a group."""
    return FIRST_GROUP if generator.SPLIT_MOTHERS else WOMEN_GROUP


def women_group_code(childless, alone, young, large, choose):
    """Use the same group codes in the graph's expressions and on a finished table."""
    codes = {
        (group.home, child): group.code
        for group in women_groups()
        for child in group.children or (None,)
    }

    def mother(home):
        small = codes[home, YOUNG]
        if not generator.SPLIT_MOTHERS:
            return small
        if small != codes[home, LARGE]:
            small = choose(large, codes[home, LARGE], small)
        return choose(young, small, codes[home, OLDER])

    return choose(
        childless,
        codes[CHILDLESS_HOME, None],
        choose(alone, mother(LONE_HOME), mother(OTHER_MOTHERS)),
    )


def first_draw_groups():
    return [group for group in women_groups() if group.first]


def _first_group_expression(age):
    """Zero bars a woman from the first draw and leaves her in the second."""
    result = NO_GROUP
    for group in reversed(first_draw_groups()):
        inside = [
            "and",
            ["eq", ["column", WOMEN_GROUP], group.code],
            ["ge", age, group.first[0]],
            ["le", age, group.first[-1] - 1],
        ]
        result = ["where", inside, group.code, result]
    return result


def household_groups_node():
    """Each household's adults and children, and each woman's group.

    A child is anyone under 18 in the home, and an adult anyone else. A mother here is
    a woman of 25 to 49 who lives with a child, whoever its parents are. She is a lone
    mother if she is the only adult.
    """
    age = ["column", "age"]
    adult = ["ge", age, FIRST_ADULT_AGE]
    woman = [
        "and",
        ["eq", ["column", "sex"], "female"],
        ["ge", age, WOMEN_FIRST_AGE],
        ["le", age, WOMEN_LAST_AGE],
    ]
    childless = ["eq", ["broadcast", HOME_CHILDREN], 0]
    alone = ["eq", ["broadcast", HOME_ADULTS], 1]
    group = women_group_code(
        childless,
        alone,
        ["gt", ["broadcast", HOME_UNDER_SIX], 0],
        ["ge", ["broadcast", HOME_CHILDREN], 3],
        lambda *args: ["where", *args],
    )
    columns = [
        ("person", COUNTS_AS_ADULT, ["where", adult, 1, 0]),
        ("person", COUNTS_AS_CHILD, ["where", adult, 0, 1]),
        ("household", HOME_ADULTS, ["sum", COUNTS_AS_ADULT]),
        ("household", HOME_CHILDREN, ["sum", COUNTS_AS_CHILD]),
    ]
    if generator.SPLIT_MOTHERS:
        columns += [
            ("person", COUNTS_UNDER_SIX, ["where", ["le", age, 5], 1, 0]),
            ("household", HOME_UNDER_SIX, ["sum", COUNTS_UNDER_SIX]),
        ]
    columns.append(("person", WOMEN_GROUP, ["where", woman, group, NO_GROUP]))
    if generator.SPLIT_MOTHERS:
        columns.append(("person", FIRST_GROUP, _first_group_expression(age)))
    declaration = {
        "columns": [
            {"entity": entity, "column": name, "expression": expression}
            for entity, name, expression in columns
        ]
    }
    return node(
        "jobs.family",
        "transport.group_columns@1",
        population="be.central",
        inputs=[
            slice_("person", ("age", "sex")),
            slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,)),
        ],
        outputs=[owned(entity, name, "int64") for entity, name, _ in columns],
        params={
            "group": "household",
            "declaration": canonical_json(declaration).decode(),
        },
    )


def _women_bands(edges):
    """Each cell's name, age predicates and the rows it pools."""
    for lower, upper in pairwise(edges):
        name = f"{lower}_{upper - 1}"
        bounds = (
            []
            if name == ALL_WOMEN_AGES
            else [predicate("age", "ge", lower), predicate("age", "lt", upper)]
        )
        ages = [
            age for age, start, end in WOMEN_AGES if lower <= start and end <= upper
        ]
        yield name, bounds, ages


def women_job_cells():
    """Four quarters per age give the sum of annual counts over all residents."""
    return [
        {
            "name": f"{region.lower()}__{group.name}__{band}",
            "predicates": [
                predicate("region_nuts1", "eq", region),
                predicate(first_group_column(), "eq", group.code),
                *bounds,
            ],
            "numerator": [
                women_employees_name(region, group.name, age, quarter)
                for age in ages
                for quarter in JOB_QUARTERS
            ],
            "denominator": [
                women_residents_name(region, group.name, age) for age in ages
            ],
        }
        for region in REGIONS
        for group in first_draw_groups()
        for band, bounds, ages in _women_bands(group.first)
    ]


def first_job_assignment():
    """All and only the women with a first-draw rate."""
    column = first_group_column()
    groups = [group.code for group in first_draw_groups()]
    return {
        "seed_column": "take_up_seed",
        "seed": 0,
        "stream": FIRST_JOB_STREAM,
        "class_column": JOB_POOL,
        "classes": list(range(1, JOB_CLASS_COUNT + 1)),
        "barred_class": JOB_BARRED,
        "input_domains": {
            "age": {"kind": "nonnegative_integer"},
            "region_nuts1": {"values": list(REGIONS)},
            column: {"values": [NO_GROUP, *(group.code for group in women_groups())]},
        },
        "eligible": [predicate(column, "in", groups)],
        "cells": women_job_cells(),
        "mode": "ordered",
        "outputs": {"flag": FIRST_JOB_FLAG, "class": FIRST_JOB_CLASS},
    }


def ordered_draw_node(id_, declared):
    """One draw before calibration that writes a flag and a class."""
    assignment = canonical_json(declared)
    reads = [
        declared["seed_column"],
        *declared["input_domains"],
        declared["class_column"],
    ]
    return node(
        id_,
        "takeup.assign_ordered@1",
        population="be.central",
        inputs=[slice_("person", sorted(reads))],
        outputs=[
            owned("person", declared["outputs"]["flag"], "bool"),
            owned("person", declared["outputs"]["class"], "int64"),
        ],
        params={
            "assignment": assignment.decode(),
            "assignment_sha256": hashlib.sha256(assignment).hexdigest(),
        },
        artifact_inputs=[edge("surface", "facts.precal")],
    )


def job_order_expression():
    """The second draw's classes: first the winners, then everybody in the old order.

    A loser of the first draw is barred. The old barred class 9 becomes 10.
    """
    group = ["column", first_group_column()]
    drawn_before = ["or", *(["eq", group, g.code] for g in first_draw_groups())]
    # The kernel subtracts but doesn't add.
    later = ["subtract", ["column", JOB_POOL], -1]
    return [
        "where",
        ["column", FIRST_JOB_FLAG],
        1,
        ["where", drawn_before, JOB_ORDER_BARRED, later],
    ]


def first_job_nodes():
    """The household groups, the first draw and the second draw's order.

    Before any build with the split on, run report_be_jobs.mothers_aims on
    starting weights. A non-finite main_work_class means a winner lost her job.
    """
    return [
        household_groups_node(),
        ordered_draw_node("jobs.choose_women", first_job_assignment()),
        person_columns_node(
            "jobs.order",
            (FIRST_JOB_FLAG, first_group_column(), JOB_POOL),
            [(JOB_ORDER, "int64", job_order_expression())],
            population="be.central",
        ),
    ]


def stop_where(test):
    """Zero, but for someone who passes ``test`` a value that stops the build.

    The kernel can't refuse by name, but it refuses an infinite result.
    """
    return ["subtract", *(["where", test, x, 0.0] for x in (-1.7e308, 1.7e308))]


def main_work_pool_expression():
    """Each person's class in the draw of main self-employment. The first test decides.

    1 has a US farm or business profit above zero, whatever the other one is. 2 has US
    pay, was employed at the interview and doesn't study full-time. 3 has other US
    pay. 4 has no US pay but one of the original work classes 5 to 8. A Belgian job or
    an age under 18 bars someone first. A loss alone doesn't put anybody in class 1.

    A non-finite main_work_class stops the build when a first-draw winner loses
    her job. Run report_be_jobs.mothers_aims on starting weights before any build
    with the split on, to identify a shortage before the second draw.
    """
    pay, nonfarm, farm = (["column", flag] for flag in JOB_FLAGS)
    job, us_class = ["column", JOB_FLAG], ["column", JOB_POOL]
    employed = ["eq", ["column", "labour_force_status"], "employed"]
    tests = [
        (["or", job, ["le", ["column", "age"], FIRST_ADULT_AGE - 1]], MAIN_WORK_BARRED),
        (["or", nonfarm, farm], 1),
        (["and", pay, employed, ["eq", ["column", "enrolled_full_time"], False]], 2),
        (pay, 3),
        (["and", ["ge", us_class, 5], ["le", us_class, 8]], 4),
    ]
    expression = MAIN_WORK_BARRED
    for test, code in reversed(tests):
        expression = ["where", test, code, expression]
    lost = ["and", ["column", FIRST_JOB_FLAG], ["eq", job, False]]
    return ["where", lost, stop_where(lost), expression]


def main_work_cells():
    """Split the draws, sharing the same rows within each kind of home."""

    def cell(region, group, age, *predicates, home=None, bands=None):
        home, bands = home or group, bands or [age]
        return {
            "name": f"{region.lower()}__{group}__{age}",
            "predicates": [predicate("region_nuts1", "eq", region), *predicates],
            "numerator": [main_work_name(region, home, band) for band in bands],
            "denominator": [
                main_work_residents_name(region, home, band) for band in bands
            ],
        }

    def between(lower, upper):
        first = predicate("age", "ge", lower)
        return [first] if upper is None else [first, predicate("age", "lt", upper)]

    grouped = {age for age, _, _ in WOMEN_AGES}
    # Keep the original order of the pooled rows.
    order = (CHILDLESS_HOME, OTHER_MOTHERS, LONE_HOME)
    groups = sorted(women_groups(), key=lambda item: order.index(item.home))
    cells = []
    for region in REGIONS:
        for group, sex in (("men", "male"), ("women", "female")):
            cells += [
                cell(region, group, age, predicate("sex", "eq", sex), *between(*ages))
                for age, *ages in MAIN_WORK_AGES
                if sex == "male" or age not in grouped
            ]
        for group in groups:
            for band, bounds, ages in _women_bands(group.main):
                cells.append(
                    cell(
                        region,
                        group.name,
                        band,
                        predicate(WOMEN_GROUP, "eq", group.code),
                        *bounds,
                        home=group.home,
                        bands=[ALL_WOMEN_AGES] if group.home == LONE_HOME else ages,
                    )
                )
    return cells


def main_work_assignment():
    """The draw of main self-employment.

    A cell from 15 to 24 holds everybody of that age, because its rate does. The class
    bars those under 18.
    """
    return {
        "seed_column": "take_up_seed",
        "seed": 0,
        "stream": MAIN_WORK_STREAM,
        "class_column": MAIN_WORK_POOL,
        "classes": MAIN_WORK_CLASSES,
        "barred_class": MAIN_WORK_BARRED,
        "input_domains": {
            "age": {"kind": "nonnegative_integer"},
            "region_nuts1": {"values": list(REGIONS)},
            "sex": {"values": ["female", "male"]},
            WOMEN_GROUP: {
                "values": [NO_GROUP, *(group.code for group in women_groups())]
            },
        },
        "eligible": [predicate("age", "ge", MAIN_WORK_FIRST_AGE)],
        "cells": main_work_cells(),
        "mode": "ordered",
        "outputs": {"flag": MAIN_WORK_FLAG, "class": MAIN_WORK_CLASS},
    }


def self_nodes(state):
    """The main work draw and, with incomes, an independent rank draw."""
    if state == SELF_OFF:
        return []
    pool = [(MAIN_WORK_POOL, "int64", main_work_pool_expression())]
    if state == SELF_INCOME:
        pool.extend((name, "float64", 0.0) for name in (MAIN_MAP, SIDE_MAP))
    nodes = [
        person_columns_node(
            "self.pool",
            (
                "age",
                "enrolled_full_time",
                "labour_force_status",
                *JOB_FLAGS,
                JOB_POOL,
                JOB_FLAG,
                FIRST_JOB_FLAG,
            ),
            pool,
            population="be.central",
        ),
        ordered_draw_node("self.choose", main_work_assignment()),
    ]
    if state == SELF_INCOME:
        nodes.append(
            node(
                "self.draw",
                "takeup.draw@1",
                population="be.central",
                inputs=[slice_("person", ("take_up_seed",))],
                outputs=[owned("person", INCOME_DRAW, "float64")],
                params={
                    "seed_column": "take_up_seed",
                    "stream": INCOME_STREAM,
                    "seed": 0,
                    "output": INCOME_DRAW,
                },
            )
        )
    return nodes


def check_first_draw_jobs(person, receipt=None):
    """Refuse a person table where a winner of the first job draw has no job.

    On a table stopped before be.self.pool, pass be.jobs.choose's receipt to
    distinguish a shortage in class 1 from a fault in the table.
    """
    missing = [name for name in (FIRST_JOB_FLAG, JOB_FLAG) if name not in person]
    if missing:
        raise ValueError(f"The table doesn't hold {missing}.")
    if any(person[name].dtype.kind != "b" for name in (FIRST_JOB_FLAG, JOB_FLAG)):
        raise ValueError(f"{FIRST_JOB_FLAG} and {JOB_FLAG} must be true or false.")
    lost = person[FIRST_JOB_FLAG] & ~person[JOB_FLAG]
    if not lost.any():
        return
    if not generator.SPLIT_MOTHERS:
        raise ValueError(
            "Someone won the first job draw and has no Belgian job. The second draw "
            "must give every winner a job, so this is a fault: stop."
        )
    assignment = job_assignment(SELF_WHO)
    eligible, masks = _cell_masks(person.loc[lost], assignment)
    short = {
        row["cell"]
        for row in (receipt or {}).get("cells", [])
        for item in row["classes"]
        if item["class"] == 1 and item["available"] > item["taken"]
    }
    problems = []
    for cell, mask in zip(assignment["cells"], masks, strict=True):
        if mask.any():
            name = cell["name"]
            problems.append(f"{name}: {'shortage' if name in short else 'fault'}")
    if not eligible.all():
        problems.append("outside the job cells: fault")
    raise ValueError(
        "Someone won the first job draw and has no Belgian job. " + ", ".join(problems)
    )


def _step_rows(references, selection, uses, contracts, expected, what):
    """The rows of one switch: None without any, else whether all of them are on."""
    rows = [
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") in uses
        or row["metadata"].get("contract_target_id") in contracts
        or row["name"] in expected
    ]
    if not rows:
        return None
    if unstated := [
        row["name"] for row in rows if not row["metadata"].get("activation_status")
    ]:
        raise ValueError(
            f"Self-employment rows must state activation_status: {unstated}."
        )
    exempt = {
        row["name"]
        for row in selection_resources(selection).get(
            "precal_references", {"exempt": []}
        )["exempt"]
    }
    names = [row["name"] for row in rows]
    states = {
        (row["metadata"]["activation_status"], row["name"] in exempt) for row in rows
    }
    released = states == {("active", False)}
    parked = len(states) == 1 and all(
        status != "active" and held for status, held in states
    )
    if sorted(names) != sorted(expected) or not (released or parked):
        raise ValueError(
            f"The {len(expected)} {what} rows switch together: all active and "
            "selected, or all parked under one status and exempt. Found "
            f"{len(rows)} rows, with (status, exempt) {sorted(states)}. Names on one "
            f"side only: {sorted(set(names).symmetric_difference(expected))[:3]}."
        )
    return released


def main_work_rows(references, selection):
    """None while the package holds no work row, else whether all are on."""
    return _step_rows(
        references,
        selection,
        (
            WOMEN_EMPLOYEES_USE,
            WOMEN_RESIDENTS_USE,
            MAIN_WORK_USE,
            MAIN_WORK_RESIDENTS_USE,
        ),
        (
            WOMEN_EMPLOYEES_CONTRACT,
            WOMEN_RESIDENTS_CONTRACT,
            MAIN_WORK_CONTRACT,
            MAIN_WORK_RESIDENTS_CONTRACT,
        ),
        {
            name
            for cell in (*women_job_cells(), *main_work_cells())
            for name in (*cell["numerator"], *cell["denominator"])
        },
        "main-work",
    )


def self_employment_state(references, selection):
    """The selected rows switch on work first, then income."""
    who = main_work_rows(references, selection)
    income = _step_rows(
        references,
        selection,
        (SELF_INCOME_USE,),
        (SELF_INCOME_CONTRACT,),
        [
            self_income_name(activity, band)
            for activity, bands in SELF_INCOME_BANDS.items()
            for band in range(1, bands + 1)
        ],
        "self-employment income",
    )
    if income:
        if not who:
            raise ValueError("The self-employment income rows need the main work draw.")
        return SELF_INCOME
    return SELF_WHO if who else SELF_OFF


def set_gross_income(state, closure, mapping):
    """The closure and the mapping with self-employment income as ``state`` wants it.

    Both files that read gross income change together, whatever state they were in, so
    switching the step off gives the first bytes back. The mapping always starts from
    the shared file, which holds both bindings. While the step is on, they move to
    ``unmapped`` in this copy only.
    """
    if state not in GROSS_ENTRIES:
        raise ValueError(f"No closure is declared for self-employment state {state!r}.")
    closure, mapping = deepcopy((closure, mapping))
    entries = [row for row in closure["entries"] if row["input"] == GROSS_INCOME]
    if state != SELF_OFF and sorted(row["rulespec_path"] for row in entries) != sorted(
        GROSS_PATHS
    ):
        raise ValueError(f"{CLOSURE}.json must close {GROSS_INCOME} once in each file.")
    for entry in entries:
        kept = {key: entry[key] for key in ("rulespec_path", "entity", "input")}
        entry.clear()
        entry.update(kept | GROSS_ENTRIES[state])
    for field, off, who in GROSS_TEXTS:
        before, after = (off, who) if state == SELF_WHO else (who, off)
        closure[field] = closure[field].replace(before, after)
    if state != SELF_OFF:
        mapping["bindings"] = [
            row for row in mapping["bindings"] if row["engine_input"] != GROSS_INCOME
        ]
        unmapped = (
            GROSS_UNMAPPED
            if state == SELF_WHO
            else dict.fromkeys(
                GROSS_UNMAPPED,
                "The work draws use positive profit flags. Signed cents order the income maps. The rules read Belgian gross income.",
            )
        )
        mapping["unmapped"] = dict(sorted({**mapping["unmapped"], **unmapped}.items()))
    return closure, mapping


def check_self_employment_state(
    graph, bindings, closure, mapping, references, selection
):
    """Refuse a graph that mixes two states of the self-employment step.

    The selected rows say which state is right. The job and self-employment nodes, the
    work flags, the encoder, the closure and the mapping must all be that state's own.
    A sensitivity run or a control run replaces nodes, so each checks its graph again.
    """
    state = self_employment_state(references, selection)
    rows = graph["nodes"]
    ids = {row["id"] for row in rows}
    income = state == SELF_INCOME
    maps, gross = income_nodes(state, closure, TOTAL_NODE in ids)

    def refuse(what):
        raise ValueError(f"The self-employment step's state is {state!r}, but {what}.")

    found = [
        row
        for row in rows
        if row["id"].startswith(("be.jobs.", "be.self."))
        or any(item["column"] in SELF_READERS for item in row.get("outputs", ()))
    ]
    # With the step on, a graph without a job choice is refused here.
    jobs = state != SELF_OFF or "be.jobs.choose" in ids
    if found not in [
        [*jobs_nodes(jobs, state, run), *self_nodes(state), *maps, *gross]
        for run in ("main", *JOB_RUNS)
    ]:
        refuse(
            f"the job and self-employment nodes are {[row['id'] for row in found]}, "
            "or one of them isn't that state's own"
        )
    readers = dict(SELF_READERS)
    if income:
        readers[MAIN_WORK_FLAG] = readers[MAIN_WORK_FLAG] | {
            "be.self.order",
            "be.self.map",
            "be.work.flags",
        }
    for row in rows:
        for _, column in cells_read(row):
            if column in readers and row["id"] not in readers[column]:
                refuse(f"{row['id']} reads {column}")
    for pool in rows:
        if pool["id"] in (PENSION_POOL_NODE, UNEMPLOYMENT_POOL_NODE) and (
            ("person", MAIN_WORK_FLAG) in cells_read(pool)
        ) != (state != SELF_OFF):
            refuse(f"{pool['id']} belongs to another state")
    stops = [row for row in rows if row["id"] == NO_SELF_EMPLOYMENT_NODE]
    if stops != no_self_employment_nodes(state):
        refuse(f"{NO_SELF_EMPLOYMENT_NODE} belongs to another state")

    if set_gross_income(state, closure, mapping) != (closure, mapping):
        refuse(f"the closure or the mapping of {GROSS_INCOME} belongs to another state")
    bound_in = sorted(
        row["module"]
        for row in mapping["bindings"]
        if row["engine_input"] == GROSS_INCOME
    )
    if bound_in != (sorted(GROSS_PATHS) if state == SELF_OFF else []):
        refuse(f"the mapping binds {GROSS_INCOME} in {bound_in}")

    flags = [row for row in rows if row["id"] == "be.work.flags"]
    encoders = [row for row in rows if row["id"] == "be.encode.work"]
    if state == SELF_OFF and not flags and not encoders:
        return  # Pay is off, so no income rule runs.
    pensions, tax = "be.pensions.receipt" in ids, TOTAL_NODE in ids
    receipts = ["all_past_pension_age", "none", *(["boundary"] if pensions else [])]
    if flags not in [
        [work_flags_node(policy_year(), receipt, tax, pensions=pensions, state=state)]
        for receipt in receipts
    ]:
        refuse("be.work.flags isn't that state's own")
    if encoders != [encode_work_node(bindings, closure, mapping)]:
        refuse("be.encode.work isn't that state's own")
    writers = [
        row["id"]
        for row in rows
        for item in row.get("outputs", ())
        if item["column"] == GROSS_INCOME
    ]
    if writers != [GROSS_NODE if income else "be.encode.work"]:
        refuse(f"{GROSS_INCOME} comes from {writers}")
    check_income_columns(graph, bindings, closure, mapping, state)
    if income:
        check_pension_reads(graph, state, closure)
    if state == SELF_OFF:
        return
    # No other node may take US profit, map an income or draw an order of incomes.
    suffix = read(MONEY)["cents_suffix"]
    profits = {name + end for _, name in (NONFARM, FARM) for end in ("", suffix)}
    maps, draws = ("be.earnings.map", "be.pensions.map"), ("be.pensions.draw",)
    if income:
        maps += ("be.self.map", "be.self.side_map")
        draws += ("be.self.draw",)
    for row in rows:
        name, kernel = row["id"], row["kernel"]
        held = sorted(profits.intersection(column for _, column in cells_read(row)))
        if (
            held
            and name not in (MONEY_NORMALIZER, JOB_FLAGS_NODE)
            and not (income and name == "be.self.order")
        ):
            refuse(f"{name} reads {held}")
        if kernel.startswith("transport.quantile_map@") and name not in maps:
            refuse(f"{name} maps another income")
        if kernel == "takeup.draw@1" and name not in draws:
            refuse(f"{name} draws another number")


def jobs_step_released(references, selection):
    """True only when all 360 job rows are active and none is exempt.

    The rows are the switch, so there is no flag to forget. The package holds them
    parked and exempt. This is the only guard on their status: the shared activation
    check doesn't see the names in a cell's numerator and denominator.
    """
    rows = [
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") in (JOB_EMPLOYEES_USE, JOB_RESIDENTS_USE)
        or row["metadata"].get("contract_target_id")
        in (JOB_CONTRACT, JOB_RESIDENTS_CONTRACT)
    ]
    if not rows:
        return False
    if unstated := [
        row["name"] for row in rows if not row["metadata"].get("activation_status")
    ]:
        raise ValueError(f"Job rows must state activation_status: {unstated}.")
    exempt = {
        row["name"]
        for row in selection_resources(selection).get(
            "precal_references", {"exempt": []}
        )["exempt"]
    }
    names = [row["name"] for row in rows]
    expected = [
        name
        for cell in job_cells()
        for name in (*cell["numerator"], *cell["denominator"])
    ]
    states = {
        (row["metadata"]["activation_status"], row["name"] in exempt) for row in rows
    }
    released = states == {("active", False)}
    parked = len(states) == 1 and all(
        status != "active" and held for status, held in states
    )
    if sorted(names) != sorted(expected) or not (released or parked):
        raise ValueError(
            f"The {len(expected)} job rows switch together: all active and selected, or "
            f"all parked under one status and exempt. Found {len(rows)} rows, with "
            f"(status, exempt) {sorted(states)}. Names on one side only: "
            f"{sorted(set(names).symmetric_difference(expected))[:3]}."
        )
    return released


def check_job_profile(profile):
    """Refuse a donor profile that doesn't stage weeks looking for work.

    Version 4 of the profile stages them, with labour force status. The step takes a
    zero as "none, or not asked".
    """
    if profile["choices"].get("weeks_looking_not_asked") != "read_zero":
        raise ValueError(
            "The job step reads weeks looking for work, so donor_profile.json must "
            "choose weeks_looking_not_asked: read_zero."
        )


def check_job_rows(references):
    """Refuse a job row that doesn't read its own cell, whole and once.

    The kernel compares only units, and ONSS's count of posts has the same unit as its
    count of employees. Nothing else would stop a row from reading posts, another
    sex's employees or a region with a district missing.
    """
    rows = {row["name"]: row for row in references["target_references"]}
    for name, expected in job_row_selectors().items():
        row = rows[name]
        selector = {
            field: value
            for field, value in row["ledger_selector"].items()
            if field not in ("record_set_id", "aggregate_fact_key")
        }
        members = prod(
            len(value)
            for value in expected["dimension_values"].values()
            if isinstance(value, list)
        )
        reads = {"value_operation": "sum", "expected_member_count": members}
        wrong = sorted(
            field
            for field in {*selector, *expected}
            if selector.get(field) != expected.get(field)
        ) + sorted(
            field
            for field in ("value_operation", "expected_member_count", "value_operands")
            if row.get(field) != (reads.get(field) if members > 1 else None)
        )
        if wrong:
            raise ValueError(
                f"{name} doesn't read its own cell. It differs in {wrong}."
            )


def check_jobs_nodes(graph, jobs, receipts, state=SELF_OFF, closure=None):
    """The graph holds the three job nodes when the step is on, else none.

    ``state`` adds the first draw's three nodes and the two of main self-employment.
    The pay map follows the job switch. And every draw needs a stream of its own:
    two draws on one stream use the same numbers, and shared code doesn't stop it.
    """
    columns = {*JOB_FLAGS, JOB_POOL, JOB_FLAG, JOB_CLASS, JOB_DRAW, *SELF_READERS}
    found = [
        row
        for row in graph["nodes"]
        if row["id"].startswith(("be.jobs.", "be.self."))
        or any(item["column"] in columns for item in row.get("outputs", ()))
    ]
    tax = any(row["id"] == TOTAL_NODE for row in graph["nodes"])
    maps, gross = income_nodes(state, closure, tax)
    expected = [*jobs_nodes(jobs, state), *self_nodes(state), *maps, *gross]
    if found != expected:
        raise ValueError(
            f"The nodes named be.jobs. or be.self., or writing the job step's columns, "
            f"are {[row['id'] for row in found]}. They must be exactly the step's own: "
            f"{[row['id'] for row in expected]}."
        )
    version = f"transport.quantile_map@{3 if jobs else 2}"
    for row in graph["nodes"]:
        kernel = row["kernel"]
        # check_pension_nodes holds the pension map to its own version.
        if row["id"] == "be.pensions.map":
            continue
        if kernel.startswith("transport.quantile_map@") and kernel != version:
            raise ValueError(
                f"{row['id']} runs {kernel}. While the job step is "
                f"{'on' if jobs else 'off'}, the pay map must run {version}."
            )
    streams = [program["program"] for program in receipts["programs"]] + [
        from_json(row["params"]["assignment"])["stream"]
        for row in graph["nodes"]
        if row["kernel"] == "takeup.assign_ordered@1"
    ]
    streams += [
        row["params"]["stream"]
        for row in graph["nodes"]
        if row["kernel"] == "takeup.draw@1"
    ]
    if shared := sorted({name for name in streams if streams.count(name) > 1}):
        raise ValueError(f"Every draw needs a stream of its own. Several use {shared}.")


def legal_pensions():
    """The pension step's constants and declarations, which wait outside the package."""
    return json.loads(LEGAL_PENSIONS.read_text())


def _switch_rows(references, selection, use, contracts):
    """The rows of one switch, and their (status, exempt) pairs. Each states a status."""
    rows = [
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") == use
        or row["metadata"].get("contract_target_id") in contracts
        or row["name"].partition("__")[0] in contracts
    ]
    if unstated := [
        row["name"] for row in rows if not row["metadata"].get("activation_status")
    ]:
        raise ValueError(f"Pension rows must state activation_status: {unstated}.")
    exempt = {
        row["name"]
        for row in selection_resources(selection).get(
            "precal_references", {"exempt": []}
        )["exempt"]
    }
    return rows, {
        (row["metadata"]["activation_status"], row["name"] in exempt) for row in rows
    }


def _rows_released(rows, states, expected, what):
    """Whether exactly the expected rows are all on. A mix, or other rows, raise."""
    names = [row["name"] for row in rows]
    released = states == {("active", False)}
    parked = all(status != "active" and held for status, held in states)
    if sorted(names) != sorted(expected) or not (released or parked):
        raise ValueError(
            f"The {len(expected)} pension {what} rows switch together: all active and "
            f"selected, or all parked and exempt. Found {len(rows)} rows, with "
            f"(status, exempt) {sorted(states)}. Names on one side only: "
            f"{sorted(set(names).symmetric_difference(expected))[:3]}."
        )
    return released


def pension_receipt_released(references, selection):
    """The complete set of rate rows switches together. No rows means off."""
    rows, states = _switch_rows(
        references,
        selection,
        PENSION_RATE_USE,
        (PENSIONERS_CONTRACT, PENSION_RESIDENTS_CONTRACT),
    )
    if not rows:
        return False
    expected = [
        name
        for cell in pension_cells()
        for name in (*cell["numerator"], *cell["denominator"])
    ]
    released = _rows_released(rows, states, expected, "rate")
    if not released:
        exemptions = {
            item["name"]: item
            for item in selection_resources(selection)["precal_references"]["exempt"]
        }
        for row in rows:
            meta = row["metadata"]
            held = exemptions[row["name"]]
            if (
                meta["activation_status"] != PENSION_STEP_STATUS
                or meta.get("method_card_status") != PENSION_DECISION
                or held["activation_status"] != PENSION_STEP_STATUS
                or held["reason"] != meta.get("parking_reason")
            ):
                raise ValueError(f"{row['name']} must be parked with its own reason.")
    return released


def _is_number(value):
    return type(value) in (int, float)


def pension_amounts_released(
    references, selection, receipt, parked, *, require_holiday_pay=True
):
    """True only when all 98 band rows are active, with everything that they need.

    Today's 26 parked rows are off. Only a test may pass ``require_holiday_pay=False``:
    without holiday pay, the year's taxed pension is too low.
    """
    rows, states = _switch_rows(
        references, selection, PENSION_BAND_USE, (PENSION_BAND_CONTRACT,)
    )
    today = {row["metadata"].get("contract_target_id") for row in rows} == {
        PENSION_CONTRACT
    }
    if not rows or (
        today
        and len(rows) == PENSION_PARKED_ROWS
        and all(status != "active" and held for status, held in states)
    ):
        return False
    expected = [
        pension_band_name(sex, index)
        for sex in PENSION_BAND_SEXES
        for index in range(PENSION_TARGET_BANDS)
    ]
    if not _rows_released(rows, states, expected, "band"):
        return False
    if not receipt:
        raise ValueError(
            "Pension amounts need the step that says who receives one: its rate "
            "rows must be active too."
        )
    constants = parked["constants"]
    sexes = set(PENSION_BAND_SEXES)
    missing = [
        name
        for name in ("removed_share", "civil_service_stretch")
        if set(constants[name]["values"]) != sexes
        or not all(map(_is_number, constants[name]["values"].values()))
    ]
    if not _is_number(constants["tail_exponent"]["value"]):
        missing.append("tail_exponent")
    factor = constants["january_to_year"]["value"]
    if not isinstance(factor, str) or not re.fullmatch(
        r"0*[1-9][0-9]*(\.[0-9]+)?", factor
    ):
        missing.append("january_to_year")
    if any(
        not isinstance(constants["groups"][stage], list)
        for stage in ("receipt", "amount")
    ):
        missing.append("groups")
    if missing:
        raise ValueError(f"Pension amounts wait for {LEGAL_PENSIONS.name}: {missing}.")
    for row in rows:
        (sex,) = (
            sex
            for sex in PENSION_BAND_SEXES
            if row["name"].startswith(f"{PENSION_BAND_CONTRACT}__{sex}_")
        )
        made_with = row["metadata"].get("made_with")
        if made_with != pension_band_constants(
            constants["removed_share"]["values"][sex],
            constants["civil_service_stretch"]["values"][sex],
            constants["tail_exponent"]["value"],
        ):
            raise ValueError(
                f"{row['name']} was made with other constants than those in "
                f"{LEGAL_PENSIONS.name}. Generate the band rows again."
            )
    if require_holiday_pay:
        if constants["holiday_pay_2025"]["value"] is None:
            raise ValueError(
                "Pension amounts wait for holiday_pay_2025: the 2025 holiday pay has "
                "no sourced figure yet."
            )
        raise ValueError("No node adds holiday pay to the taxed pension yet.")
    return True


def check_pension_profile(profile):
    """Refuse a donor profile that writes no US pension record or rank."""
    name, version = profile.get("profile"), profile.get("version")
    if name != _ASEC_PROFILE_NAME:
        raise ValueError(
            f"The pension step needs donor profile {_ASEC_PROFILE_NAME!r}, "
            f"got {name!r}."
        )
    if type(version) is not int or version != PENSION_PROFILE_VERSION:
        raise ValueError(
            f"The pension step reads {PENSION_RECORD} and {PENSION_RANK}, which only "
            f"donor profile version {PENSION_PROFILE_VERSION} writes. "
            f"donor_profile.json is version {version!r}."
        )


def _has_record():
    record = ["column", PENSION_RECORD]
    return ["or", *(["eq", record, value] for value in PENSION_RECORDS)]


def pension_pool_expression(main_work=False):
    """Each person's place in the queue. The first test that holds decides.

    be.pensions.choose fills a cell in the order of the codes and never takes 99. From
    65 nobody is barred, and class 2 holds everyone without a record, at work or not.
    A record that isn't one of the five gives code 0, which be.pensions.choose refuses.
    ``main_work`` is on while Belgium's own draw says who is self-employed. That counts
    as a job here from 62 on.
    """
    age, record = ["column", "age"], ["column", PENSION_RECORD]
    job = ["column", JOB_FLAG]
    if main_work:
        old_enough = ["ge", age, PENSION_MAIN_WORK_AGE]
        job = ["or", job, ["and", ["column", MAIN_WORK_FLAG], old_enough]]

    def says(status):
        return ["eq", ["column", "labour_force_status"], status]

    def where(*tests):
        """Nested tests. Nobody known reaches the last branch."""
        expression = 0
        for test, code in reversed(tests):
            expression = ["where", test, code, expression]
        return expression

    has_record, no_record = _has_record(), ["eq", record, "none"]
    barred = [
        "or",
        says("disabled"),
        ["eq", record, "dependent"],
        # These may be disability benefits: US retirement starts at 62.
        ["and", ["eq", record, "no_reason"], ["le", age, 61]],
    ]
    # The kernel has no "less than" and no "not".
    return [
        "where",
        ["le", age, PENSION_FIRST_AGE - 1],
        0,
        [
            "where",
            ["ge", age, PENSION_OLD_AGE],
            where((has_record, 1), (no_record, 2), (["eq", record, "dependent"], 3)),
            [
                "where",
                barred,
                PENSION_BARRED,
                [
                    "where",
                    job,
                    where((has_record, 15), (no_record, 16)),
                    [
                        "where",
                        says("employed"),
                        where((has_record, 13), (no_record, 14)),
                        where((has_record, 11), (no_record, 12)),
                    ],
                ],
            ],
        ],
    ]


def pension_cells():
    """Pool never married women from 65 across regions, separately in each band."""
    cells = []
    for sex, (band, _, lower, upper), group in pension_groups():
        for place in ("belgium",) if group.national else REGIONS:
            regions = REGIONS if group.national else (place,)
            predicates = []
            if not group.national:
                predicates.append(predicate("region_nuts1", "eq", place))
            predicates.extend(
                [predicate("sex", "eq", sex), predicate("age", "ge", lower)]
            )
            if upper is not None:
                predicates.append(predicate("age", "lt", upper))
            if group.name:
                predicates.append(predicate("legal_marital_status", "in", group.values))
            cells.append(
                {
                    "name": pension_cell_name(place, sex, band, group.name),
                    "predicates": predicates,
                    "numerator": [
                        pensioners_name(region, sex, band, group.name)
                        for region in regions
                    ],
                    "denominator": [
                        pension_residents_name(region, sex, band, group.name)
                        for region in regions
                    ],
                }
            )
    return cells


def pension_assignment():
    return {
        "seed_column": "take_up_seed",
        "seed": 0,
        "stream": PENSION_STREAM,
        "class_column": PENSION_CLASS,
        "classes": PENSION_CLASSES,
        "barred_class": PENSION_BARRED,
        "input_domains": {
            "age": {"kind": "nonnegative_integer"},
            "region_nuts1": {"values": list(REGIONS)},
            "sex": {"values": ["female", "male"]},
            "legal_marital_status": {"values": list(MARITAL_STATUS_DOMAIN)},
        },
        "eligible": [predicate("age", "ge", PENSION_FIRST_AGE)],
        "cells": pension_cells(),
        "mode": "ordered",
        "outputs": {"flag": PENSION_FLAG, "class": PENSION_CLASS_USED},
    }


def pension_boundary_node(id_, declaration, reads, dtypes, *, population):
    """One stage of the boundary, with whatever its groups supply."""
    text = canonical_json(declaration)
    supplied = {
        column
        for group in declaration["groups"]
        for column in (group["member_column"], *group["supplies"].values())
    }
    return node(
        id_,
        "pensions.boundary@1",
        population=population,
        inputs=[slice_("person", sorted({*reads, *supplied}))],
        outputs=[
            {
                **owned("person", name, dtypes[name]),
                # Only a group of the amount stage may change the type.
                **(
                    {"rewrite": True}
                    if declaration["stage"] == "amount" and name == PENSION_TYPE
                    else {}
                ),
            }
            for name in declaration["outputs"]
        ],
        params={
            "declaration": text.decode(),
            "declaration_sha256": hashlib.sha256(text).hexdigest(),
        },
    )


def pension_receipt_nodes(parked, main_work=False):
    """Who receives a pension, on be.central. No node here holds an amount."""
    assignment = canonical_json(pension_assignment())
    flag, record = ["column", PENSION_FLAG], ["column", PENSION_RECORD]
    rank, draw = ["column", PENSION_RANK], ["column", PENSION_DRAW]
    # A rank outside 0 to 1, which would pass everyone placed by the draw, stops the
    # build.
    outside = ["or", ["gt", rank, 1], ["gt", 0, rank]]
    return [
        person_columns_node(
            "pensions.pool",
            (
                "age",
                PENSION_RECORD,
                "labour_force_status",
                JOB_FLAG,
                *([MAIN_WORK_FLAG] if main_work else []),
            ),
            [(PENSION_CLASS, "int64", pension_pool_expression(main_work))],
            population="be.central",
        ),
        node(
            "pensions.choose",
            "takeup.assign_ordered@1",
            population="be.central",
            inputs=[
                slice_(
                    "person",
                    (
                        "age",
                        "sex",
                        "region_nuts1",
                        "legal_marital_status",
                        "take_up_seed",
                        PENSION_CLASS,
                    ),
                )
            ],
            outputs=[
                owned("person", PENSION_FLAG, "bool"),
                owned("person", PENSION_CLASS_USED, "int64"),
            ],
            params={
                "assignment": assignment.decode(),
                "assignment_sha256": hashlib.sha256(assignment).hexdigest(),
            },
            artifact_inputs=[edge("surface", "facts.precal")],
        ),
        # The chosen people all have low numbers in the choice's own draw.
        node(
            "pensions.draw",
            "takeup.draw@1",
            population="be.central",
            inputs=[slice_("person", ("take_up_seed",))],
            outputs=[owned("person", PENSION_DRAW, "float64")],
            params={
                "seed_column": "take_up_seed",
                "stream": PENSION_ORDER_STREAM,
                "seed": 0,
                "output": PENSION_DRAW,
            },
        ),
        # A place above zero for everyone chosen: the map leaves a zero at zero.
        person_columns_node(
            "pensions.order",
            (PENSION_FLAG, PENSION_RECORD, PENSION_RANK, PENSION_DRAW),
            [
                (
                    PENSION_ORDER_IS_US,
                    "bool",
                    ["and", flag, _has_record(), ["gt", rank, 0]],
                ),
                (
                    PENSION_ORDER,
                    "float64",
                    [
                        "where",
                        outside,
                        stop_where(outside),
                        [
                            "where",
                            flag,
                            [
                                "where",
                                ["column", PENSION_ORDER_IS_US],
                                rank,
                                ["where", ["gt", draw, 0], draw, 1e-12],
                            ],
                            0.0,
                        ],
                    ],
                ),
            ],
            population="be.central",
        ),
        pension_boundary_node(
            "pensions.receipt",
            {
                "stage": "receipt",
                "flag": PENSION_FLAG,
                "record": PENSION_RECORD,
                "record_values": PENSION_RECORDS,
                "age": "age",
                "minimum_age": PENSION_FIRST_AGE,
                "groups": parked["constants"]["groups"]["receipt"],
                "outputs": [RECEIVES_PENSION, PENSION_RECEIPT_SOURCE, PENSION_TYPE],
            },
            (PENSION_FLAG, record[1], "age"),
            {
                RECEIVES_PENSION: "bool",
                PENSION_RECEIPT_SOURCE: "string",
                PENSION_TYPE: "string",
            },
            population="be.central",
        ),
    ]


def pension_amount_nodes(parked):
    """Euros a month from the bands, cents, and the year's pension that the tax reads.

    The map is version 1: only that one takes bands by sex and a literal exponent.
    """
    constants = parked["constants"]
    bands = canonical_json(pension_map_bands())
    groups = constants["groups"]["amount"]
    typed = any(PENSION_TYPE in group["supplies"] for group in groups)
    return [
        node(
            "pensions.map",
            "transport.quantile_map@1",
            population=FAMILY_BENEFITS,
            inputs=[slice_("person", (PENSION_ORDER, "sex"))],
            outputs=[{**owned("person", PENSION_ORDER, "float64"), "rewrite": True}],
            params={
                "entity": "person",
                "column": PENSION_ORDER,
                "component_column": "sex",
                "bands": bands.decode(),
                "bands_sha256": hashlib.sha256(bands).hexdigest(),
                "interpolation": canonical_json(
                    {"method": "pareto", "alpha": constants["tail_exponent"]["value"]}
                ).decode(),
            },
            artifact_inputs=[edge("surface", "facts.precal")],
        ),
        pension_boundary_node(
            "pensions.amount",
            {
                "stage": "amount",
                "monthly_euros": PENSION_ORDER,
                "order_is_us": PENSION_ORDER_IS_US,
                "annual_factor": constants["january_to_year"]["value"],
                "groups": groups,
                "outputs": [
                    PENSION_MONTHLY,
                    PENSION_ANNUAL,
                    PENSION_AMOUNT_SOURCE,
                    *([PENSION_TYPE] if typed else []),
                ],
            },
            (
                PENSION_ORDER,
                PENSION_ORDER_IS_US,
                RECEIVES_PENSION,
                PENSION_RECEIPT_SOURCE,
                PENSION_TYPE,
                "age",
            ),
            {
                PENSION_MONTHLY: "int64",
                PENSION_ANNUAL: "int64",
                PENSION_AMOUNT_SOURCE: "string",
                PENSION_TYPE: "string",
            },
            population=FAMILY_BENEFITS,
        ),
        *(
            pension_euros_node(name, output)
            for name, output in (("gross", PENSIONER_GROSS), ("legal", PENSIONER_LEGAL))
        ),
    ]


def pension_euros_node(name, output):
    """The year's pension in euros, under a rules input's name."""
    outputs = {
        "measure": f"pension_tax_{name}_cents",
        "unit": output,
        "universe_status": f"pension_tax_{name}_sign_status",
    }
    declaration = canonical_json(
        {
            "entity": "person",
            "components": [{"column": PENSION_ANNUAL, "sign": 1}],
            "add_backs": [],
            "floor": 0,
            "scale": 100,
            "outputs": outputs,
        }
    )
    return node(
        f"pension_tax.{name}",
        "measure.combine@1",
        population=FAMILY_BENEFITS,
        inputs=[slice_("person", (PENSION_ANNUAL,))],
        outputs=[
            owned("person", outputs["measure"], "int64"),
            owned("person", output, "float64"),
            owned("person", outputs["universe_status"], "string"),
        ],
        params={
            "measure": declaration.decode(),
            "measure_sha256": hashlib.sha256(declaration).hexdigest(),
        },
    )


def pension_share_node(credits=True):
    """The part of the tax before reductions that falls on the pension.

    Article 153 caps the pension's reductions at that part. The run
    pension_credits_off sets it to 0 for everyone, so nobody gets a reduction.
    """
    reads = (PENSIONER_TAX_BEFORE, PENSIONER_NET, PENSIONER_TAXABLE)
    if not credits:
        return person_columns_node(
            "pension_tax.share", reads, [(PENSIONER_SHARE, "float64", 0.0)]
        )
    return node(
        "pension_tax.share",
        "measure.prorate@1",
        population=FAMILY_BENEFITS,
        inputs=[slice_("person", reads)],
        outputs=[owned("person", PENSIONER_SHARE, "float64")],
        params={
            "entity": "person",
            "amount": PENSIONER_TAX_BEFORE,
            "numerator": PENSIONER_NET,
            "denominator": PENSIONER_TAXABLE,
            "output": PENSIONER_SHARE,
        },
    )


def income_tax_total_node():
    """One income tax for each person, and the rules file that it comes from.

    Both files tax pay, so their totals are never added. The pensioner file knows no
    profit, and the other file no pension. Someone with both gets the larger total,
    so one euro of profit can't take away the tax on a pension.
    """
    pension, profit = ["column", RECEIVES_PENSION], ["column", HAS_PROFIT]
    ours, theirs = ["column", PENSIONER_TAX], ["column", WORK_TAX]
    # The kernel's own "max" works across a group.
    larger = ["ge", ours, theirs]
    return person_columns_node(
        "income_tax.total",
        (RECEIVES_PENSION, HAS_PROFIT, PENSIONER_TAX, WORK_TAX),
        [
            (
                TOTAL_TAX,
                "float64",
                [
                    "where",
                    pension,
                    ["where", profit, ["where", larger, ours, theirs], ours],
                    theirs,
                ],
            ),
            (
                TOTAL_TAX_FILE,
                "string",
                [
                    "where",
                    pension,
                    ["where", profit, ["where", larger, "P", "S"], "P"],
                    "S",
                ],
            ),
        ],
    )


def pension_nodes(receipt, amounts, parked=None, main_work=False):
    """The step's own nodes, or none. Who comes before calibration, amounts after it."""
    if not receipt:
        return []
    parked = legal_pensions() if parked is None else parked
    return [
        *pension_receipt_nodes(parked, main_work),
        *(
            [
                *pension_amount_nodes(parked),
                pension_share_node(),
                income_tax_total_node(),
            ]
            if amounts
            else []
        ),
    ]


def check_pension_nodes(
    graph, receipt, amounts, parked=None, main_work=False, *, state=SELF_OFF
):
    """The graph holds exactly the step's own nodes when it is on, else none."""
    expected = pension_nodes(receipt, amounts, parked, main_work)
    written = {
        *PENSION_READERS,
        TOTAL_TAX,
        TOTAL_TAX_FILE,
    } - {PENSIONER_AGE, PENSIONER_RATE, HAS_PROFIT, RECEIPT, SECONDARY}
    found = [
        row
        for row in graph["nodes"]
        if row["id"].startswith(("be.pensions.", "be.pension_tax.", "be.income_tax."))
        or any(item["column"] in written for item in row.get("outputs", ()))
    ]
    if found != expected:
        raise ValueError(
            "The nodes named for the pension step or writing its columns are "
            f"{[row['id'] for row in found]}. They must be exactly the step's own: "
            f"{[row['id'] for row in expected]}."
        )
    # Three more columns come from the work nodes, and only while tax is on.
    for column, writer in (
        (PENSIONER_AGE, "be.work.flags"),
        (HAS_PROFIT, GROSS_NODE if state == SELF_INCOME else "be.work.flags"),
        (PENSIONER_RATE, "be.work.rates"),
    ):
        writers = [
            row["id"]
            for row in graph["nodes"]
            for item in row.get("outputs", ())
            if item["column"] == column
        ]
        if writers != ([writer] if amounts else []):
            raise ValueError(
                f"{column} must come from {writer} while pension tax is on, and from "
                f"no node while it is off. Found {writers}."
            )


def check_pension_reads(graph, state=SELF_OFF, closure=None):
    """Refuse any reader of a pension column that PENSION_READERS doesn't name."""
    contribution = contribution_on_net_node(closure) if state == SELF_INCOME else None
    if contribution and [
        row for row in graph["nodes"] if row["id"] == contribution["id"]
    ] != [contribution]:
        raise ValueError(
            "Only the pinned be.self.contribution may read the pension selectors."
        )
    for row in graph["nodes"]:
        for entity, column in cells_read(row):
            if entity != "person" or column not in PENSION_READERS:
                continue
            if column in (RECEIPT, SECONDARY) and row == contribution:
                continue
            if row["id"] not in PENSION_READERS[column]:
                raise ValueError(
                    f"{row['id']} must not read or rewrite {column}. Only "
                    f"{sorted(PENSION_READERS[column])} may."
                )


def pension_row_selectors():
    """What each rate row must read, by name.

    PensionStat's source name and concept come from the feed, as fact keys do.
    """

    def roster(values):
        return sorted(values) if len(values) > 1 else values[0]

    selectors = {}
    for region, sex, (band, classes, *_), group in pension_row_pairs():
        values = {
            PENSIONER_SEX: PENSIONER_SEXES[sex],
            PENSIONER_HOME: PENSIONER_HOMES[region],
            PENSIONER_AGE_CLASS: roster(classes),
            **{name: roster(labels) for name, labels in PENSIONER_ROSTERS.items()},
            PENSIONER_STATUS: roster(group.labels),
        }
        selectors[pensioners_name(region, sex, band, group.name)] = {
            "record_set_id": PENSIONER_RECORD_SET,
            "source_measure_id": PENSIONER_MEASURE,
            "entity_name": "person",
            "period_type": PENSIONER_PERIOD["type"],
            "period_value": PENSIONER_PERIOD["value"],
            "geography_level": "nuts1",
            "geography_id": region,
            "geography_vintage": "NUTS_2024",
            "dimensions": sorted(values),
            "dimension_values": values,
        }
        values = {
            "person.age_band": band,
            "person.sex": sex,
            PENSION_RESIDENT_STATUS: roster(group.codes),
        }
        selectors[pension_residents_name(region, sex, band, group.name)] = {
            "record_set_id": (
                [PENSION_RESIDENT_SET] if len(group.codes) > 1 else PENSION_RESIDENT_SET
            ),
            "source_name": "statbel_population_structure",
            "source_measure_id": "people",
            "source_concept": "statbel.population_structure.population",
            "entity_name": "person",
            "period_type": "calendar_year",
            "period_value": POLICY_YEAR,
            "geography_level": "nuts1",
            "geography_id": region,
            "geography_vintage": "NUTS_2024",
            "dimensions": sorted(values),
            "dimension_values": values,
        }
    return selectors


def check_pension_rows(references, inventory):
    """Refuse a rate row that doesn't read its own cell, whole and once.

    A pensioner row's rosters name every combination, published or not. So its count
    of members must be the number of facts that the reviewed inventory lists.
    """
    rows = {row["name"]: row for row in references["target_references"]}
    selectors = pension_row_selectors()
    if rows.keys().isdisjoint(selectors):
        return
    listed = {
        entry["name"]: entry
        for entry in inventory["resolved_reads"]
        if entry["reference_set"] == references["reference_set"]
    }
    for name, expected in selectors.items():
        if name not in rows:
            raise ValueError(f"Missing pension row {name}.")
        row = rows[name]
        # What the feed alone can say is left out, as in job_row_selectors.
        unsaid = {
            "aggregate_fact_key",
            "record_set_id",
            "source_name",
            "source_concept",
        }
        selector = {
            field: value
            for field, value in row["ledger_selector"].items()
            if field not in unsaid - expected.keys()
        }
        counted = name.startswith(PENSIONERS_CONTRACT)
        entry = listed.get(name, {})
        facts = entry.get("base_facts", [])
        members = len(facts)
        if not counted:
            codes = expected["dimension_values"][PENSION_RESIDENT_STATUS]
            members = len(codes) if isinstance(codes, list) else 1
        reads = (
            {"value_operation": "sum", "expected_member_count": members}
            if members > 1
            else {}
        )
        wrong = sorted(
            field
            for field in {*selector, *expected}
            if canonical_json(selector.get(field))
            != canonical_json(expected.get(field))
        ) + sorted(
            field
            for field in ("value_operation", "expected_member_count", "value_operands")
            if row.get(field) != reads.get(field)
        )
        meta = row["metadata"]
        if (
            meta.get("precal_use") != PENSION_RATE_USE
            or meta.get("contract_target_id") != name.partition("__")[0]
        ):
            wrong.append("metadata")
        if (
            not members
            or members != len(facts)
            or entry.get("selector_sha256") != selector_digest(row)
        ):
            wrong.append("inventory")
        key = row["ledger_selector"].get("aggregate_fact_key")
        if not counted and members == 1:
            if facts != [{"aggregate_fact_key": key}]:
                wrong.append("aggregate_fact_key")
        elif key is not None:
            wrong.append("aggregate_fact_key")
        if wrong:
            raise ValueError(
                f"{name} doesn't read its own cell. It differs in {wrong}."
            )


def merge_pension_receipt(parked, closure):
    """The closure with the texts that are true once the step says who has a pension."""
    closure = deepcopy(closure)
    reasons = parked["texts"]["receipt"]["reasons"]
    for name, reason in reasons.items():
        # The pensioner file has its own reasons for two of these inputs.
        entries = [
            entry
            for entry in closure["entries"]
            if entry["input"] == name and entry["rulespec_path"] != PENSIONER_FILE
        ]
        if not entries:
            raise ValueError(
                f"{LEGAL_PENSIONS.name} rewords {name}, which no file has."
            )
        for entry in entries:
            entry["reason"] = reason
    return closure


def pension_openings(parked, bindings, closure):
    """The texts that introduce the pensioner file before the other modules."""
    texts = parked["texts"]["amounts"]
    for name, held in (("bindings", bindings), ("closure", closure)):
        for path, opening in texts[name].items():
            *parents, key = path.split(".")
            holder = held
            for parent in parents:
                holder = holder[parent]
            yield holder, key, opening


def formula_owned_export(checks):
    (check,) = (row for row in checks["checks"] if row["id"] == "formula_owned_export")
    return check["parameters"]


def refuse_pension_merge(parked, bindings, closure, checks, receipt):
    """The mapping is regenerated from the shared file. These files need restoring."""
    reasons = parked["texts"]["receipt"]["reasons"]
    if not receipt and any(
        entry.get("reason") == reasons.get(entry["input"], ())
        for entry in closure["entries"]
    ):
        raise ValueError(
            f"The pension step is off, but {CLOSURE}.json still describes it."
        )
    variables = {name for row in parked["bindings"] for name in row["variables"]}
    if (
        any(row["id"] in parked["runs"] for row in bindings["bindings"])
        or PENSIONER_FILE in closure["rulespec_paths"]
        or any(row["rulespec_path"] == PENSIONER_FILE for row in closure["entries"])
        or variables.intersection(formula_owned_export(checks)["formula_owned_columns"])
        or any(
            opening in holder[key]
            for holder, key, opening in pension_openings(parked, bindings, closure)
        )
    ):
        raise ValueError(
            "The pension tax is off. Restore the bindings, closure and checks from "
            "before the switch."
        )


def merge_legal_pensions(parked, bindings, closure, mapping, checks):
    """The four documents with the pensioner tax added, as copies.

    It accepts one version of the pensioner file, because the graph works around a
    fault in it.
    """
    bindings, closure, mapping, checks = deepcopy((bindings, closure, mapping, checks))
    hashes = [row["sha256"] for row in parked["bindings"]] + [
        *parked["rulespec_paths"].values()
    ]
    if set(parked["rulespec_paths"]) != {PENSIONER_FILE} or set(hashes) != {
        PENSIONER_SHA256
    }:
        raise ValueError(
            f"{LEGAL_PENSIONS.name} must bind {PENSIONER_FILE} at {PENSIONER_SHA256}. "
            f"The graph gives that file (1 + regional rate) x (1 + communal rate) - 1 "
            "as its communal rate. This is a workaround: the file adds no regional "
            "tax. A corrected file would count the regional tax twice."
        )

    def add(rows, additions, key):
        keys = {key(row) for row in additions}
        present = [row for row in rows if key(row) in keys]
        if not present:
            rows.extend(deepcopy(additions))
        elif canonical_json(present) != canonical_json(additions):
            raise ValueError(
                f"{LEGAL_PENSIONS.name} repeats packaged entries, but the content "
                f"differs: {sorted(keys)}."
            )

    add(bindings["bindings"], parked["bindings"], lambda row: row["id"])
    paths = closure["rulespec_paths"]
    if paths.setdefault(PENSIONER_FILE, PENSIONER_SHA256) != PENSIONER_SHA256:
        raise ValueError(f"The packaged hash for {PENSIONER_FILE} differs.")
    add(closure["entries"], parked["entries"], lambda row: row["rulespec_path"])

    def bound(row):
        return row["module"], row["engine_entity"], row["engine_input"]

    removed = set(map(bound, parked["mapping_removals"]))
    present = set(map(bound, mapping["bindings"]))
    if present.intersection(map(bound, parked["mapping_bindings"])):
        if present & removed:
            raise ValueError(
                f"{LEGAL_PENSIONS.name} repeats packaged entries in the mapping."
            )
    elif missing := sorted(removed - present):
        raise ValueError(
            f"{LEGAL_PENSIONS.name} removes mapping bindings that aren't there: "
            f"{missing}."
        )
    mapping["bindings"] = [
        row for row in mapping["bindings"] if bound(row) not in removed
    ]
    add(mapping["bindings"], parked["mapping_bindings"], bound)
    for holder, key, opening in pension_openings(parked, bindings, closure):
        if not holder[key].startswith(opening):
            holder[key] = f"{opening} {holder[key]}"
    formula_owned_export(checks)["formula_owned_columns"] = sorted(
        {name for row in bindings["bindings"] for name in row["variables"]}
    )
    return bindings, closure, mapping, checks


def unemployment_pool_expression(pensions=False, main_work=False):
    """Who can be chosen, from answers about work. Code 4 is barred.

    1 worked and looked for work, 2 has no work and is 25 or over, 3 has no work, is
    under 25 and was looking at the interview. Weeks looking are 0 for "none" and for
    "not asked". ``pensions`` and ``main_work`` bar the people that those steps chose.
    """
    age, status = ["column", "age"], ["column", "labour_force_status"]
    hours, weeks = (
        ["column", "usual_weekly_hours"],
        ["column", "weeks_looking_for_work"],
    )
    first, last = UNEMPLOYMENT_AGES
    may_be_chosen = [
        "and",
        ["ge", age, first],
        ["le", age, last],
        ["eq", ["column", "enrolled_full_time"], False],
        ["eq", ["column", JOB_FLAG], False],
    ]
    if pensions:
        # Belgium doesn't pay both benefits to one person.
        may_be_chosen.append(["eq", ["column", RECEIVES_PENSION], False])
    if main_work:
        # Someone who mainly works for themselves is at work here.
        may_be_chosen.append(["eq", ["column", MAIN_WORK_FLAG], False])
    no_work, adult = ["eq", hours, 0], ["ge", age, 25]
    # The kernel has no "not".
    not_retired = ["where", ["eq", status, "retired"], False, True]
    not_adult = ["where", adult, False, True]
    groups = (
        ["and", may_be_chosen, ["gt", hours, 0], ["gt", weeks, 0]],
        ["and", may_be_chosen, no_work, adult, not_retired],
        ["and", may_be_chosen, no_work, not_adult, ["eq", status, "unemployed"]],
    )
    expression = BARRED_FROM_POOL
    for code, test in reversed(list(zip(IN_POOL, groups, strict=True))):
        expression = ["where", test, code, expression]
    return expression


def unemployment_assignment(program):
    """One of the step's two draws: who is paid as a jobseeker, or for the rest.

    A cell holds everybody of 18 to 64, barred or not, because its rate does.
    """
    if program not in ("jobseekers", "other_payments"):
        raise ValueError(f"Unknown unemployment program {program!r}.")
    ages = [
        predicate("age", "ge", UNEMPLOYMENT_AGES[0]),
        predicate("age", "lt", UNEMPLOYMENT_AGES[1] + 1),
    ]
    domains = {"age": {"kind": "nonnegative_integer"}}
    people = {
        (region, sex): f"statbel_people_18_64_for_{program}__{region.lower()}__{sex}"
        for region, sex in product(REGIONS, SEXES)
    }
    if program == "jobseekers":
        domains |= {
            "region_nuts1": {"values": list(REGIONS)},
            "sex": {"values": list(SEXES)},
        }
        cells = [
            {
                "name": f"{region.lower()}_{sex}",
                "predicates": [
                    predicate("region_nuts1", "eq", region),
                    predicate("sex", "eq", sex),
                    *ages,
                ],
                "numerator": [
                    f"onem_jobseekers_by_area_sex__{area}__{sex}"
                    for area, (model_region, *_) in ONEM_AREAS.items()
                    if model_region == region.lower()
                ],
                "denominator": [residents],
            }
            for (region, sex), residents in people.items()
        ]
        group, flag, chosen_class = (
            UNEMPLOYMENT_POOL,
            JOBSEEKER_FLAG,
            "unemployment_jobseeker_class",
        )
    else:
        cells = [
            {
                "name": "be",
                "predicates": ages,
                "numerator": ["onem_other_payments"],
                "denominator": list(people.values()),
            }
        ]
        group, flag, chosen_class = (
            UNEMPLOYMENT_REST,
            OTHER_FLAG,
            "unemployment_other_class",
        )
    return {
        "seed_column": "take_up_seed",
        "seed": 0,
        # A stream of its own. On one stream, both draws would use the same numbers.
        "stream": f"be:unemployment:{program}:v0",
        "class_column": group,
        "classes": list(IN_POOL),
        "barred_class": BARRED_FROM_POOL,
        "input_domains": domains,
        "eligible": ages,
        "cells": cells,
        # Everybody in the pool has the same chance. "ordered" is another rule.
        "mode": "control",
        "outputs": {"flag": flag, "class": chosen_class},
    }


def unemployment_draw_node(id_, program):
    return ordered_draw_node(id_, unemployment_assignment(program))


def unemployment_nodes(released, pensions=False, main_work=False):
    """The five nodes of the unemployment step, or nothing while it is off."""
    if not released:
        return []

    def columns(id_, output, dtype, expression, extra=()):
        reads, _ = UNEMPLOYMENT_NODES[f"be.{id_}"]
        return person_columns_node(
            id_,
            {*reads, *extra},
            [(output, dtype, expression)],
            population="be.central",
        )

    chosen, other = ["column", JOBSEEKER_FLAG], ["column", OTHER_FLAG]
    return [
        columns(
            "unemployment.pool",
            UNEMPLOYMENT_POOL,
            "int64",
            unemployment_pool_expression(pensions, main_work),
            [
                *([RECEIVES_PENSION] if pensions else []),
                *([MAIN_WORK_FLAG] if main_work else []),
            ],
        ),
        unemployment_draw_node("unemployment.jobseekers", "jobseekers"),
        columns(
            "unemployment.rest",
            UNEMPLOYMENT_REST,
            "int64",
            ["where", chosen, BARRED_FROM_POOL, ["column", UNEMPLOYMENT_POOL]],
        ),
        unemployment_draw_node("unemployment.others", "other_payments"),
        columns(
            "unemployment.receives", UNEMPLOYMENT_FLAG, "bool", ["or", chosen, other]
        ),
    ]


def unemployment_step_released(precal, targets, selection):
    """True only when the 21 rate rows and ONEM's 2025 target are active.

    The rows are the switch, so there is no flag to forget. The package holds them all
    parked and exempt. Any mix is refused. So is a target that counts anything but the
    step's flag, over everybody.
    """
    rows = [
        row
        for row in precal["target_references"]
        if row["metadata"].get("precal_use") == UNEMPLOYMENT_USE
        or row["metadata"].get("contract_target_id") in UNEMPLOYMENT_LABELS
    ]
    target = [
        row
        for row in targets["target_references"]
        if row["name"] == UNEMPLOYMENT_TARGET
    ]
    if unstated := [
        row["name"]
        for row in (*rows, *target)
        if not row["metadata"].get("activation_status")
    ]:
        raise ValueError(f"Unemployment rows must state activation_status: {unstated}.")
    resources = selection_resources(selection)

    def states(found, resource):
        """Whether each row is active, and whether it is exempt."""
        listed = resources.get(resource, {"exempt": []})["exempt"]
        exempt = {row["name"] for row in listed}
        return {
            (row["metadata"]["activation_status"] == "active", row["name"] in exempt)
            for row in found
        }

    on, off = {(True, False)}, {(False, True)}
    fitted = states(target, "target_references")
    if not rows:
        if any(active for active, _ in fitted):
            raise ValueError(
                f"{UNEMPLOYMENT_TARGET} is active without the unemployment step's "
                "rate rows."
            )
        return False
    names = [row["name"] for row in rows]
    expected = {
        name
        for program in ("jobseekers", "other_payments")
        for cell in unemployment_assignment(program)["cells"]
        for name in (*cell["numerator"], *cell["denominator"])
    }
    rates = states(rows, "precal_references")
    if (
        sorted(names) == sorted(expected)
        and len(target) == 1
        and rates == fitted
        and rates in (on, off)
        and (rates == off or target[0]["period"] == POLICY_YEAR)
    ):
        if rates == off:
            return False
        # Otherwise calibration would fit another column, or only some recipients.
        measure, where = target[0]["measure"], target[0].get("filter")
        if measure != UNEMPLOYMENT_FLAG or where is not None:
            raise ValueError(
                f"{UNEMPLOYMENT_TARGET} must count {UNEMPLOYMENT_FLAG} without a "
                f"filter. It counts {measure} with the filter {where}."
            )
        return True
    raise ValueError(
        f"The {len(expected)} unemployment rate rows and {UNEMPLOYMENT_TARGET} for "
        f"{POLICY_YEAR} switch together: all active and selected, or all parked and "
        f"exempt. Found {len(rows)} rate rows and {len(target)} target rows, with "
        f"(active, exempt) {sorted(rates)} and {sorted(fitted)}. Names on one side "
        f"only: {sorted(set(names).symmetric_difference(expected))[:3]}."
    )


def check_unemployment_nodes(graph, released, state=SELF_OFF):
    """The graph holds exactly the step's five nodes, or none while it is off.

    While ``state`` says who is self-employed, the pool must bar those people. So it
    reads that flag, runs after the draw and holds exactly the declared expression.
    check_jobs_nodes already compares the streams of all draws.
    """
    found = [row for row in graph["nodes"] if row["id"].startswith("be.unemployment.")]
    names = [row["id"] for row in found]
    expected = list(UNEMPLOYMENT_NODES) if released else []
    if names != expected:
        raise ValueError(
            f"The nodes named be.unemployment. are {names}. They must be exactly "
            f"{expected}, in that order."
        )
    before = calibration_ancestors(graph)
    order = [row["id"] for row in graph["nodes"]]

    def writers(column):
        return [
            row["id"]
            for row in graph["nodes"]
            if row.get("population") == "be.central"
            and any(item["column"] == column for item in row.get("outputs", ()))
        ]

    pension, main_work = writers(RECEIVES_PENSION), state != SELF_OFF
    for row in found:
        name = row["id"]
        if row.get("population") != "be.central" or name not in before:
            raise ValueError(f"{name} must run on be.central, before calibration.")
        reads = {column for entity, column in cells_read(row) if entity == "person"}
        wanted, _ = UNEMPLOYMENT_NODES[name]
        if name == "be.unemployment.pool" and pension:
            if any(order.index(writer) > order.index(name) for writer in pension):
                raise ValueError(f"{name} must run after {pension}.")
            wanted = {*wanted, RECEIVES_PENSION}
        if name == "be.unemployment.pool" and main_work:
            draw = writers(MAIN_WORK_FLAG)
            if len(draw) != 1 or order.index(draw[0]) > order.index(name):
                raise ValueError(
                    f"{name} must run after the one draw of main self-employment. "
                    f"Found {draw}."
                )
            wanted = {*wanted, MAIN_WORK_FLAG}
        if reads != wanted:
            raise ValueError(
                f"{name} must read exactly {sorted(wanted)}. It differs in "
                f"{sorted(reads ^ wanted)}."
            )
    columns = {
        ("person", column)
        for _, writes in UNEMPLOYMENT_NODES.values()
        for column in writes
    }
    for row in graph["nodes"]:
        own = UNEMPLOYMENT_NODES.get(row["id"], (set(), set()))[1]
        writes = {(item["entity"], item["column"]) for item in row.get("outputs", ())}
        if wrong := (writes & columns) - {("person", column) for column in own}:
            raise ValueError(
                f"{row['id']} writes {sorted(wrong)}, which only the unemployment "
                "step's own node may write."
            )
        reads = set(cells_read(row)) & columns
        if reads and row["id"] not in {*UNEMPLOYMENT_NODES, "be.targets.problem"}:
            raise ValueError(
                f"{row['id']} reads {sorted(reads)}. Outside the unemployment step, "
                "only be.targets.problem may."
            )
    if found != unemployment_nodes(
        released, pensions=bool(pension), main_work=main_work
    ):
        raise ValueError("The unemployment nodes must match the step's declarations.")


def pay_row_facts(references):
    """The five pay rows without their labels: what each one counts."""
    return [
        {key: value for key, value in row.items() if key not in ("metadata", "notes")}
        for row in references["target_references"]
        if row["metadata"].get("precal_use") == PAY_USE
    ]


#: What a pay row's metadata says about its decision, not about its facts.
PAY_DECISION = ("activation_status", "method_card_status", "parking_reason")


def apply_pay_run(name, references, selection, scenarios):
    """One pay run's precal references and band file, under the same switch.

    It starts from the packaged pay rows, the main run's, so no run builds on
    another run's classes. A run's rows take their decision labels and notes from
    the main rows. Five runs change the rows' selectors, so test_be_decided_rows
    still wants a decision for each of those. Returns copies; its arguments don't
    change.
    """
    if not pay_step_released(references, selection):
        raise ValueError(f"Pay run {name!r} is refused while the pay switch is off.")
    if name not in scenarios["runs"]:
        raise ValueError(f"Unknown pay run {name!r}.")
    if pay_row_facts(references) != pay_row_facts(read("precal_references")):
        raise ValueError(f"Pay run {name!r} must start from the main run's pay rows.")
    run = scenarios["runs"][name]
    references = deepcopy(references)
    if run["class_rows"] != "main":
        changed = {
            row["name"]: deepcopy(row)
            for row in scenarios["class_rows"][run["class_rows"]]
        }
        rows = references["target_references"]
        found = [
            row["name"] for row in rows if row["metadata"].get("precal_use") == PAY_USE
        ]
        if list(changed) != found:
            raise ValueError(f"Pay run {name!r} doesn't carry the five pay rows.")
        for index, row in enumerate(rows):
            if row["name"] in changed:
                made = rows[index] = changed[row["name"]]
                pairs = [(made, row, "notes")] + [
                    (made["metadata"], row["metadata"], key) for key in PAY_DECISION
                ]
                for changes, main, key in pairs:
                    changes.pop(key, None)
                    if key in main:
                        changes[key] = main[key]
    bands = deepcopy({"map_bands": run["map_bands"], "tail": run["tail"]})
    return references, bands


def pension_age_threshold(year):
    """The lowest age on 1 January that has reached the legal pension age.

    Federal Pensions Service: 65 if born before 1960, 66 from 1960 to 1963, 67
    from 1964. Someone aged `age` on 1 January of `year` was born in
    `year - age - 1`, unless that day is their birthday.
    """

    def pension_age(birth_year):
        return 65 if birth_year < 1960 else 66 if birth_year < 1964 else 67

    return next(age for age in range(65, 68) if age >= pension_age(year - age - 1))


def person_columns_node(id_, columns, outputs, *, population=FAMILY_BENEFITS):
    """Person columns from others. The kernel also needs a group table to check."""
    declaration = {
        "columns": [
            {"entity": "person", "column": name, "expression": expression}
            for name, _, expression in outputs
        ]
    }
    return node(
        id_,
        "transport.group_columns@1",
        population=population,
        inputs=[
            slice_("person", sorted(columns)),
            slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,)),
        ],
        outputs=[owned("person", name, dtype) for name, dtype, _ in outputs],
        params={
            "group": "household",
            "declaration": canonical_json(declaration).decode(),
        },
    )


def income_order_node():
    """Use signed cents for side work and for main workers with positive sums."""
    main, job, draw = (
        ["column", name] for name in (MAIN_WORK_FLAG, JOB_FLAG, INCOME_DRAW)
    )
    first, second = (["column", name] for name in PROFIT_CENTS)
    total = ["subtract", first, ["subtract", 0, second]]
    side = [
        "and",
        job,
        ["or", *(["eq", ["eq", part, 0], False] for part in (first, second))],
    ]
    # Check each operand as well as the sum so int64 overflow cannot pass.
    invalid = [
        "or",
        ["and", main, ["or", job, ["le", ["column", "age"], FIRST_ADULT_AGE - 1]]],
        *(["gt", part, SIDE_OFFSET] for part in (first, second, total)),
        *(["gt", -SIDE_OFFSET, part] for part in (first, second)),
        ["le", total, -SIDE_OFFSET],
    ]
    positive = ["gt", total, 0]
    random = ["where", ["eq", draw, 0], MINIMUM_DRAW, draw]
    shifted = ["subtract", total, -SIDE_OFFSET]
    return person_columns_node(
        "self.order",
        (MAIN_WORK_FLAG, JOB_FLAG, "age", INCOME_DRAW, *PROFIT_CENTS),
        [
            (MAIN_COMPONENT, "int64", ["where", main, ["where", positive, 1, 2], 0]),
            (
                MAIN_ORDER,
                "float64",
                ["where", main, ["where", positive, total, random], 0.0],
            ),
            (SIDE_WORK_FLAG, "bool", side),
            (
                SIDE_ORDER,
                "float64",
                ["where", invalid, stop_where(invalid), ["where", side, shifted, 0.0]],
            ),
        ],
    )


def income_map_node(activity):
    """Rank each main component separately and all side workers together."""
    main = activity == "main"
    column, flag, key = (
        (MAIN_MAP, MAIN_WORK_FLAG, MAIN_ORDER)
        if main
        else (SIDE_MAP, SIDE_WORK_FLAG, SIDE_ORDER)
    )
    path = ("activities", activity)
    return node(
        "self.map" if main else "self.side_map",
        "transport.quantile_map@3",
        population=FAMILY_BENEFITS,
        inputs=[
            slice_("person", [column, flag, key, *([MAIN_COMPONENT] if main else [])])
        ],
        outputs=[{**owned("person", column, "float64"), "rewrite": True}],
        params={
            "entity": "person",
            "column": column,
            "flag_column": flag,
            "fill_column": key,
            "bands": select(SELF_BANDS_NAME, "json", *path, "map_bands"),
            "bands_sha256": select(SELF_BANDS_NAME, "sha256"),
            "interpolation": select(SELF_BANDS_NAME, "json", *path, "tail"),
            **(
                {"component_column": MAIN_COMPONENT}
                if main
                else {"first_band_below": SIDE_OFFSET}
            ),
        },
        artifact_inputs=[edge("surface", "facts.precal")],
    )


def net_income_node():
    """Decode the zero band on both disjoint maps."""
    main, side = ["column", MAIN_MAP], ["column", SIDE_MAP]
    amount = ["where", ["gt", main, 0], main, side]
    return person_columns_node(
        "self.net",
        (MAIN_MAP, SIDE_MAP),
        [
            (
                NET_INCOME,
                "float64",
                ["where", ["le", amount, float(SELF_ZERO_TOP)], 0.0, amount],
            )
        ],
    )


def contribution_on_net_node(closure):
    """Charge the pinned rule on mapped net income with no further deduction."""
    if closure is None:
        closure = read(CLOSURE)
    inputs = person_inputs(closure, SELF_EMPLOYED_PATH) - {COSTS, GROSS_INCOME}
    return node(
        "self.contribution",
        "simulate.counterfactual@1",
        population=FAMILY_BENEFITS,
        sources=[RULESPEC],
        inputs=[slice_("person", sorted(inputs | {NET_INCOME}))],
        outputs=[owned("person", NET_CONTRIBUTION, "float64")],
        params={
            **bound(CONTRIBUTION_RULE),
            "variables": [SELF_EMPLOYED],
            "input_overrides": [
                {
                    "entity": "person",
                    "column": GROSS_INCOME,
                    "source_entity": "person",
                    "source_column": NET_INCOME,
                },
                *zeros(COSTS),
            ],
            "output_coefficients": person_terms({NET_CONTRIBUTION: SELF_EMPLOYED}),
        },
    )


def gross_income_node(tax):
    """Add back the contribution once and refuse any charge on a side loss."""
    net, charge, key = (
        ["column", name] for name in (NET_INCOME, NET_CONTRIBUTION, SIDE_ORDER)
    )
    loss = ["and", ["gt", key, 0], ["gt", SIDE_OFFSET, key]]
    invalid = ["and", loss, ["eq", ["and", ["eq", net, 0], ["eq", charge, 0]], False]]
    gross = ["subtract", net, ["subtract", 0.0, charge]]
    outputs = [
        (GROSS_INCOME, "float64", ["where", invalid, stop_where(invalid), gross])
    ]
    if tax:
        outputs.append((HAS_PROFIT, "bool", ["gt", ["column", GROSS_INCOME], 0]))
    return person_columns_node(
        "self.gross", (NET_INCOME, NET_CONTRIBUTION, SIDE_ORDER), outputs
    )


def income_nodes(state, closure, tax):
    """The maps before work flags and the gross calculation after encoding."""
    if state != SELF_INCOME:
        return [], []
    return [
        income_order_node(),
        income_map_node("main"),
        income_map_node("side"),
        net_income_node(),
    ], [contribution_on_net_node(closure), gross_income_node(tax)]


def inactive_flags_node(year, receipt, tax, *, income=False, pensions=False):
    """Use the inactive tariff unless an activity or pension selects another."""
    reached, pay = ["column", PENSION_AGE], ["column", PAY[1]]
    receipts = {
        "all_past_pension_age": reached,
        "none": False,
        "boundary": ["column", RECEIVES_PENSION],
    }
    pensioner = ["and", reached, ["column", RECEIPT]]
    secondary, credit = True, False
    reads = ["age", PAY[1], *([RECEIVES_PENSION] if receipt == "boundary" else [])]
    if income:
        main, side = ["column", MAIN_WORK_FLAG], ["column", SIDE_WORK_FLAG]
        reads += [MAIN_WORK_FLAG, SIDE_WORK_FLAG]
        if pensions and receipt != "boundary":
            reads.append(RECEIVES_PENSION)
        secondary = ["or", side, ["eq", main, False]]
        credit = [
            "and",
            main,
            ["ge", ["column", "age"], FIRST_ADULT_AGE],
            ["eq", reached, False],
            *(
                [["eq", ["column", RECEIVES_PENSION], False]]
                if pensions or receipt == "boundary"
                else []
            ),
        ]
    outputs = [
        (PENSION_AGE, "bool", ["ge", ["column", "age"], pension_age_threshold(year)]),
        (RECEIPT, "bool", receipts[receipt]),
        (SECONDARY, "bool", ["where", pensioner, False, secondary]),
        ("people_with_pay", "int64", ["where", ["gt", pay, 0], 1, 0]),
        (CREDIT_CONDITIONS, "bool", credit),
    ]
    if tax:
        outputs.append((PENSIONER_AGE, "bool", reached))
        if not income:
            outputs.append((HAS_PROFIT, "bool", False))
    return person_columns_node("work.flags", reads, outputs)


def work_flags_node(
    year,
    receipt="all_past_pension_age",
    tax=False,
    *,
    pensions=False,
    state=SELF_OFF,
):
    """Pension age, who has a pension, a second activity, pay and the credit.

    With the pension step on, ``boundary`` is the main case: a pension is the step's
    own flag. In the comparison runs, ``pensions`` keeps that flag for the credit
    even when the contribution rules use a different assumption about receipt.
    ``tax`` adds the two flags that the tax on pensions reads.

    One flag says who can get the credit for low self-employment income. The
    activity must be the main one: article 289ter leaves out a secondary activity.
    Pensions count in total net income, and the credit's three incomes leave them
    out. So nobody past pension age gets it, and nobody younger whom the pension
    step gives a pension. The donor puts profits on some children, and Belgium
    requires self-employed people to be adults.

    With the draw on, only the activity flags can select the main tariff.
    """
    if state != SELF_OFF:
        return inactive_flags_node(
            year, receipt, tax, income=state == SELF_INCOME, pensions=pensions
        )
    reached = ["column", PENSION_AGE]
    pay = ["column", PAY[1]]
    # The kernel subtracts but doesn't add.
    income = ["subtract", ["column", NONFARM[1]], ["subtract", 0, ["column", FARM[1]]]]
    nothing = ["and", *(["eq", ["column", name], 0] for _, name in (NONFARM, FARM))]
    pensions = pensions or receipt == "boundary"
    return person_columns_node(
        "work.flags",
        (
            "age",
            PAY[1],
            NONFARM[1],
            FARM[1],
            *([RECEIVES_PENSION] if pensions else []),
        ),
        [
            (
                PENSION_AGE,
                "bool",
                ["ge", ["column", "age"], pension_age_threshold(year)],
            ),
            (
                RECEIPT,
                "bool",
                {
                    "all_past_pension_age": reached,
                    "none": False,
                    "boundary": ["column", RECEIVES_PENSION],
                }[receipt],
            ),
            (
                SECONDARY,
                "bool",
                [
                    "where",
                    ["and", reached, ["column", RECEIPT]],
                    False,
                    ["or", ["le", income, 0], ["gt", pay, 0]],
                ],
            ),
            ("people_with_pay", "int64", ["where", ["gt", pay, 0], 1, 0]),
            (
                CREDIT_CONDITIONS,
                "bool",
                [
                    "where",
                    [
                        "or",
                        reached,
                        ["le", ["column", "age"], 17],
                        ["column", SECONDARY],
                        *([["column", RECEIVES_PENSION]] if pensions else []),
                    ],
                    False,
                    True,
                ],
            ),
            *(
                [
                    (PENSIONER_AGE, "bool", reached),
                    # A loss counts too. The kernel has no "not".
                    (HAS_PROFIT, "bool", ["eq", nothing, False]),
                ]
                if tax
                else []
            ),
        ],
    )


def rate_nodes(rates, year, tax=False):
    """One band per distinct communal rate and per region, then the two rates.

    ``tax`` adds the combined rate that the pensioner tax file is given as its communal
    rate. That file adds no regional tax and takes communal tax on the State's part
    alone, while the law takes it on State plus regional tax. This is a workaround:
    see merge_legal_pensions.
    """
    communal = communal_rates(rates, year)
    by_rate = {}
    for nis, rate in communal.items():
        by_rate.setdefault(rate, []).append(nis)
    bands = {
        "commune_nis": [
            (f"communal_rate_band_{index:02}", rate, sorted(codes))
            for index, (rate, codes) in enumerate(sorted(by_rate.items()))
        ],
        "region_nuts1": [
            (
                f"regional_rate_band_{region.lower()}",
                regional_rate(rates, region, year),
                [region],
            )
            for region in REGIONS
        ],
    }

    # Each band's rate and its conditions. The first two sets test one column each.
    conditions = {
        source: [(name, [predicate(source, "in", codes)]) for name, _, codes in rows]
        for source, rows in bands.items()
    }
    if tax:
        by_region = {}
        for region in REGIONS:
            by_region.setdefault(regional_rate(rates, region, year), []).append(region)
        pairs = list(product(sorted(by_region), sorted(by_rate)))
        bands["combined"] = [
            (
                f"combined_rate_band_{index:02}",
                (1 + regional) * (1 + municipal) - 1,
                None,
            )
            for index, (regional, municipal) in enumerate(pairs)
        ]
        conditions["combined"] = [
            (
                name,
                [
                    predicate("region_nuts1", "in", by_region[regional]),
                    predicate("commune_nis", "in", sorted(by_rate[municipal])),
                ],
            )
            for (name, *_), (regional, municipal) in zip(
                bands["combined"], pairs, strict=True
            )
        ]

    def rate_expression(source):
        # The bands partition the codes, and the bands node refuses any other
        # code, so nobody reaches the last branch.
        expression = 0.0
        for name, rate, _ in reversed(bands[source]):
            expression = ["where", ["column", name], float(rate), expression]
        return expression

    return [
        predicate_node(
            "work.rate_bands",
            {
                "commune_nis": {"values": sorted(communal)},
                "region_nuts1": {"values": sorted(REGIONS)},
            },
            [
                (name, "bool", tests)
                for rows in conditions.values()
                for name, tests in rows
            ],
        ),
        person_columns_node(
            "work.rates",
            [name for rows in bands.values() for name, _, _ in rows],
            [
                (COMMUNAL_RATE, "float64", rate_expression("commune_nis")),
                (REGIONAL_RATE, "float64", rate_expression("region_nuts1")),
                *(
                    [(PENSIONER_RATE, "float64", rate_expression("combined"))]
                    if tax
                    else []
                ),
            ],
        ),
    ]


CONTRIBUTION_RULE = "self_employed_contributions"
CREDIT_RULE = "low_income_credit"
TAX_RULE = "individual_income_tax"
SELF_EMPLOYED_PATH = "be/regulations/social_security/self_employed/contributions.yaml"
TAX_PATH = WORK_TAX_FILE
CREDIT_PATH = "be/statutes/income_tax/individual/tax_reductions_and_credits.yaml"
SELF_EMPLOYED = "belgium_self_employed_selected_annual_social_contribution"
FINAL_TAX = WORK_TAX
# The rule files that the corrections were checked against.
#
# The contribution rule charges contributions on income before contributions, and
# be.work.contribution_costs corrects that. To remove the correction once the rule
# is fixed: the pin moves, the guard below refuses, and somebody checks the new
# rule. Then delete be.work.contribution_costs, put the two costs entries in the
# closure back to a default of 0, and drop the old contributions from
# be.work.before_corrections and from the report. If the tax rule starts to read
# the credit itself, delete be.work.credit_input in the same way.
CORRECTED_RULES = {
    SELF_EMPLOYED_PATH: "e1202f3d1950a7423a8388e99e6ca605472e133bfff9c677743a5a003f4edcc7",
    TAX_PATH: "81014c8b30ea63a8c291c95f04aa50d9e49b5745b75baca447d1bef4fb506117",
    CREDIT_PATH: "3e4e9f3819cc146a96cb1ba8e62856ff044c8e67e5fdbdccf2c97acf85d77e7d",
}
# A search range in euros, not a rule. The solver refuses if the answer lies above it.
COSTS_RANGE = (0, 32_768)
COSTS_TOLERANCE = 0.001
COSTS_HALVINGS = 25  # 32,768 / 2**25 is below the tolerance
# The report's columns. No node may read them.
CONTRIBUTION_BEFORE = "self_employed_contribution_before_corrections"
TAX_BEFORE = "income_tax_before_corrections"
TAX_BEFORE_CREDIT = "income_tax_before_low_income_credit"
# What be.work.credit_income writes, and the tax module's variable behind each.
CREDIT_INCOME = {
    "belgium_pit_article_289ter_activity_income": "belgium_pit_self_employment_net_professional_income",
    "belgium_pit_article_289ter_net_professional_income": "belgium_pit_self_employment_current_period_worker_and_self_employment_professional_income",
    "belgium_pit_article_289ter_total_net_income": "belgium_pit_self_employment_combined_worker_and_self_employment_taxable_income",
    TAX_BEFORE_CREDIT: FINAL_TAX,
}
# While a Belgian draw says who is self-employed and nothing says what they earn, none of
# these may be anything but zero for anybody: gross income, the costs that stand for the
# contribution, the contribution after and before that correction, the income that the
# credit reads, the credit, and the credit that the tax takes off.
NO_SELF_EMPLOYMENT_NODE = "be.work.no_self_employment"
SELF_EMPLOYMENT_AMOUNTS = (
    GROSS_INCOME,
    COSTS,
    SELF_EMPLOYED,
    CONTRIBUTION_BEFORE,
    next(iter(CREDIT_INCOME)),
    CREDIT,
    CREDIT_INPUT,
)
# The corrections read pay and profit under the rules' names.
CORRECTION_MONEY_READERS = {
    COSTS_NODE: "simulate.solve_zero@1",
    CREDIT_INCOME_NODE: "simulate.counterfactual@1",
    BEFORE_CORRECTIONS_NODE: "simulate.counterfactual@1",
}


def person_inputs(closure, path):
    """One rule file's inputs on Person."""
    return {
        entry["input"]
        for entry in closure["entries"]
        if entry["rulespec_path"] == path and entry["entity"] == "Person"
    }


def bound(binding):
    """The parameters that run a rule through its one binding."""
    return {
        field: {"binding": binding, "field": field}
        for field in ("engine_ref", "period")
    }


def person_terms(outputs, **selector):
    """Counterfactual terms that rename an engine variable to a person column."""
    return [
        {
            "variable": variable,
            "coefficient": 1,
            "entity": "person",
            "column": column,
            **selector,
        }
        for column, variable in outputs.items()
    ]


def zeros(*columns):
    """Overrides that set person inputs to zero."""
    return [{"entity": "person", "column": name, "value": 0.0} for name in columns]


def contribution_costs_node(closure):
    """Costs that equal the contributions they lead to, person by person.

    The law charges contributions on income after contributions. The rule charges
    them on income before, so they enter through its costs input, which the tax
    module's copy of the rule reads too. The solver needs a residual that never
    rises with the costs. Contributions less costs falls: higher costs lower the
    base, and the rule never charges more on a lower base.

    Just above the threshold for a secondary activity or a pensioner, no costs equal
    their contributions. The solver keeps the upper end of its range there, which
    puts the base just under the threshold, so the rule charges nothing.
    """
    target = {"entity": "person", "column": COSTS}
    terms = [
        {"variable": SELF_EMPLOYED, "coefficient": 1, **target},
        {"trial": True, "coefficient": -1, **target},
    ]
    return node(
        COSTS_NODE.removeprefix("be."),
        "simulate.solve_zero@1",
        population=FAMILY_BENEFITS,
        sources=[RULESPEC],
        inputs=[
            slice_(
                "person", sorted(person_inputs(closure, SELF_EMPLOYED_PATH) - {COSTS})
            )
        ],
        outputs=[owned("person", COSTS, "float64")],
        # The composer writes no JSON for this kernel, so the node writes its own.
        params={
            **bound(CONTRIBUTION_RULE),
            "variables": [SELF_EMPLOYED],
            "input_overrides": "[]",
            "output_coefficients": canonical_json(terms).decode(),
            "solve_input": canonical_json(target).decode(),
            "bracket": list(COSTS_RANGE),
            "tolerance": COSTS_TOLERANCE,
            "iterations": COSTS_HALVINGS,
        },
    )


def credit_income_node(closure):
    """The three incomes that the credit reads, and the tax without the credit.

    Net income doesn't depend on the credit, so one run of the tax module with the
    credit at zero gives it.
    """
    return node(
        CREDIT_INCOME_NODE.removeprefix("be."),
        "simulate.counterfactual@1",
        population=FAMILY_BENEFITS,
        sources=[RULESPEC],
        inputs=[
            slice_("person", sorted(person_inputs(closure, TAX_PATH) - {CREDIT_INPUT}))
        ],
        outputs=[owned("person", column, "float64") for column in CREDIT_INCOME],
        params={
            **bound(TAX_RULE),
            "variables": list(CREDIT_INCOME.values()),
            "input_overrides": zeros(CREDIT_INPUT),
            "output_coefficients": person_terms(CREDIT_INCOME),
        },
    )


def credit_input_node():
    """The credit, under the name that the tax module reads."""
    return person_columns_node(
        CREDIT_INPUT_NODE.removeprefix("be."),
        (CREDIT,),
        [(CREDIT_INPUT, "float64", ["column", CREDIT])],
    )


def before_corrections_node(closure):
    """Contributions and tax as they were before both corrections, for the report."""
    contribution = bound(CONTRIBUTION_RULE)
    return node(
        BEFORE_CORRECTIONS_NODE.removeprefix("be."),
        "simulate.counterfactual@1",
        population=FAMILY_BENEFITS,
        sources=[RULESPEC],
        # The contribution module's inputs are all among the tax module's.
        inputs=[
            slice_(
                "person",
                sorted(person_inputs(closure, TAX_PATH) - {COSTS, CREDIT_INPUT}),
            )
        ],
        outputs=[
            owned("person", TAX_BEFORE, "float64"),
            owned("person", CONTRIBUTION_BEFORE, "float64"),
        ],
        params={
            **bound(TAX_RULE),
            "variables": [FINAL_TAX],
            "input_overrides": zeros(COSTS, CREDIT_INPUT),
            "components": [
                {
                    **contribution,
                    "variables": [SELF_EMPLOYED],
                    "input_overrides": zeros(COSTS),
                }
            ],
            "output_coefficients": [
                *person_terms({TAX_BEFORE: FINAL_TAX}),
                *person_terms(
                    {CONTRIBUTION_BEFORE: SELF_EMPLOYED},
                    engine_ref=contribution["engine_ref"],
                ),
            ],
        },
    )


def no_self_employment_nodes(state):
    """The node that stops a build with an amount of self-employment, or none.

    It is there only while a Belgian draw says who is self-employed and no step says
    what they earn. It reads every person, also those who weigh nothing. be.terminal
    waits for it, so the battery, the export and the package never see such a build.
    A missing amount stops it, too. Its column holds zeros, and nothing reads it.
    """
    if state != SELF_WHO:
        return []
    nothing = ["and", *(["eq", ["column", x], 0] for x in SELF_EMPLOYMENT_AMOUNTS)]
    return [
        person_columns_node(
            NO_SELF_EMPLOYMENT_NODE.removeprefix("be."),
            SELF_EMPLOYMENT_AMOUNTS,
            [
                (
                    "self_employment_amount_is_not_zero",
                    "int64",
                    stop_where(["eq", nothing, False]),
                )
            ],
        )
    ]


def check_correction_nodes(graph, released, bindings, closure):
    """Hold both corrections to the rules they were checked against, and to
    themselves.

    A fixed contribution rule would take contributions off twice, and nobody would
    notice. So a changed rule file is refused, and so is a missing or changed node,
    a second writer of its columns, and any reader that isn't named here.
    """
    pinned = {row["rulespec_path"]: row.get("sha256") for row in bindings["bindings"]}
    if released and (missing := sorted(CORRECTED_RULES.keys() - pinned.keys())):
        raise ValueError(f"Pay is on, but no binding names {missing}.")
    for path, digest in CORRECTED_RULES.items():
        if pinned.get(path, digest) != digest:
            raise ValueError(
                f"{path}: The rule has changed. Check whether it now takes "
                "contributions off its own base, or reads the credit itself, before "
                f"you keep {COSTS_NODE} or {CREDIT_INPUT_NODE}."
            )
    made = (
        [
            contribution_costs_node(closure),
            credit_income_node(closure),
            credit_input_node(),
            before_corrections_node(closure),
        ]
        if released
        else []
    )
    names = {COSTS_NODE, CREDIT_INCOME_NODE, CREDIT_INPUT_NODE, BEFORE_CORRECTIONS_NODE}
    found = [row for row in graph["nodes"] if row["id"] in names]
    if found != made:
        raise ValueError(
            "The correction nodes must be exactly what the builder makes: "
            f"{[row['id'] for row in made]}. Found {[row['id'] for row in found]}."
        )
    evidence = "be.evidence.input_closure"
    tax = f"be.rules.{TAX_RULE}"
    readers = {
        COSTS: {f"be.rules.{CONTRIBUTION_RULE}", tax, CREDIT_INCOME_NODE, evidence},
        **{
            # The pensioner tax file asks for them too, and none of its results needs them.
            name: {f"be.rules.{CREDIT_RULE}", *PENSIONER_RUNS, evidence}
            for name in CREDIT_INCOME
            if name != TAX_BEFORE_CREDIT
        },
        CREDIT: {CREDIT_INPUT_NODE},
        CREDIT_INPUT: {tax, evidence},
        CONTRIBUTION_BEFORE: set(),
        TAX_BEFORE: set(),
        TAX_BEFORE_CREDIT: set(),
    }
    # check_self_employment_state says when this node may be there, and holds it whole.
    for name in readers.keys() & set(SELF_EMPLOYMENT_AMOUNTS):
        readers[name] |= {NO_SELF_EMPLOYMENT_NODE}
    writers = {CREDIT: f"be.rules.{CREDIT_RULE}"} | {
        output["column"]: row["id"] for row in made for output in row["outputs"]
    }
    for row in graph["nodes"]:
        for output in row.get("outputs", ()):
            name = output["column"]
            if name in readers and row["id"] != writers.get(name):
                raise ValueError(f"{row['id']} must not write {name}.")
        for _, name in cells_read(row):
            if name in readers and row["id"] not in readers[name]:
                raise ValueError(
                    f"{row['id']} must not read {name}: it holds pay or profit in "
                    "another form."
                )


def binding_runs(binding, runs):
    """The nodes that run a binding: its own one, or those that ``runs`` lists."""
    return (runs or {}).get(binding["id"]) or [
        {
            "node": f"be.rules.{binding['id']}",
            "variables": binding["variables"],
            "left_out_inputs": [],
        }
    ]


def encode_work_node(bindings, closure, mapping):
    """Write every input of the income modules that no graph node supplies."""
    paths = [row["rulespec_path"] for row in other_bindings(bindings)]
    entries = [row for row in closure["entries"] if row["rulespec_path"] in paths]
    types, raw_inputs = closure_dtypes_and_inputs(entries, mapping)
    encoded = {
        (entry["entity"].lower(), entry["input"])
        for entry in entries
        if entry.get("encoded_by") != "graph_node"
    }
    return node(
        "encode.work",
        "concepts.encode@1",
        population=FAMILY_BENEFITS,
        inputs=[
            slice_("person", sorted(raw_inputs["person"])),
            slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,)),
        ],
        outputs=[
            owned(entity, name, types[name])
            for entity, name in sorted(encoded, key=lambda item: item[::-1])
        ],
        params={
            **document("mapping", "concept_mapping"),
            **document("closure", CLOSURE),
            "rulespec_paths": paths,
        },
    )


def work_rule_nodes(bindings, closure, mapping, runs=None):
    """Encode every input no graph node supplies, then run each income module.

    The solver runs before the rules that read its costs. The tax rule runs last,
    because it takes the credit, and the credit needs net income from a first run.

    ``runs`` lists the nodes of a binding that more than one node runs. A binding that
    it doesn't name has one node.
    """
    others = other_bindings(bindings)
    before = {
        CREDIT_RULE: [credit_income_node(closure)],
        TAX_RULE: [credit_input_node()],
    }
    nodes = [
        encode_work_node(bindings, closure, mapping),
        contribution_costs_node(closure),
    ]
    for row in sorted(others, key=lambda row: row["id"] == TAX_RULE):
        nodes += before.get(row["id"], [])
        inputs = person_inputs(closure, row["rulespec_path"])
        nodes += [
            node(
                run["node"].removeprefix("be."),
                "simulate.rules_by_ref@1",
                population=FAMILY_BENEFITS,
                sources=[RULESPEC],
                rules_binding=row["id"],
                inputs=[slice_("person", sorted(inputs - {*run["left_out_inputs"]}))],
                outputs=[owned("person", name, "float64") for name in run["variables"]],
                params={"variables": run["variables"]},
            )
            for run in binding_runs(row, runs)
        ]
    return [*nodes, before_corrections_node(closure)]


# Why a run's reference pay isn't the main run's. Each follows the run's formula.
RUN_REFERENCE_PAY = {
    "known_pay_days": (
        "235.7 is the average paid days, premiums included, of workers with known "
        "pay. 260 is the main run's assumption. It gives everyone the average work "
        "time, so it misses part-time work."
    ),
    "uneven_work_time": (
        "256.1 is the paid days, premiums included, of a full worker in this run. "
        "Half-time workers keep the same ratio, so their reference pay is too low. "
        "260 is the main run's assumption."
    ),
    "reference_pay_251": (
        "224.1 is the main run's average paid days, premiums included. 251 replaces "
        "the main run's 260, which has no legal basis that we found. It gives "
        "everyone the average work time, so it misses part-time work."
    ),
}
# Why a run's annual factor isn't the main run's. Each ends before its rounding.
RUN_FACTOR_BASIS = {
    "known_pay_days": (
        "The main run's paid days and premiums, over the 3,923,849.5 workers with "
        "known pay instead of all 4,126,003, give 235.657. Everyone with known pay "
        "is assumed to work the average year."
    ),
    "uneven_work_time": (
        "Average paid time is 0.75 + 0.25 / 2 = 0.875 of a full worker's, so the "
        "main run's 224.1113 becomes 224.1113 / 0.875 = 256.127 for full workers."
    ),
}


def run_reference_pay(name, mapping, factor, days=REFERENCE_DAYS):
    """The mapping for one run. A run that changes reference pay says so."""
    mapping = reference_pay_mapping(mapping, factor, days)
    if name in RUN_REFERENCE_PAY:
        for row in mapping["bindings"]:
            if row["engine_input"] == REFERENCE_PAY:
                row["note"] = (
                    f"Pay for a full-time year in the {name} run: pay x {days} / "
                    f"{factor}. {RUN_REFERENCE_PAY[name]}"
                )
    return mapping


def unaged_pending(lines, year):
    """The graph's pending list for the no-ageing run, which keeps 2024 values."""
    aged, unaged = f"are normalized to {year} euros", "are in euros at 2024 values"
    if sum(aged in line for line in lines) != 1:
        raise ValueError(f"Exactly one pending line must say that amounts {aged}.")
    return [line.replace(aged, unaged) for line in lines]


def run_references(name, references, change):
    """Say on a run's reference file what its pay rows now hold."""
    rows = [
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") == PAY_USE
    ]
    allowed = references["allowed_value_operations"]
    references["allowed_value_operations"] = allowed + sorted(
        {row.get("value_operation", "identity") for row in rows} - set(allowed)
    )
    references["description"] = (
        f"Sensitivity run {name}. {change}. No recorded decision approves this run's "
        "pay rows yet, whatever their labels say. The rest of this text describes the "
        f"main run's file: {references['description']}"
    )
    if name == "q4_classes":
        labels = references["hierarchy"]["target_labels"]
        for contract in {row["metadata"]["contract_target_id"] for row in rows}:
            labels[contract] = labels[contract].replace("31 March", "31 December")
    return references


def check_run_state(made, changed, selection):
    """A run's changed documents, after a check of the whole self-employment state.

    ``made`` are the main run's documents. What neither holds is the package's.
    """
    held = {**made, **changed}

    def current(resource):
        name = f"{resource}.json"
        return held[name] if name in held else read(resource)

    check_self_employment_state(
        *(
            current(name)
            for name in (
                "transport_graph",
                RULES_BINDINGS,
                CLOSURE,
                "concept_mapping",
                "precal_references",
            )
        ),
        selection,
    )
    return changed


def run_documents(name):
    """The documents one sensitivity run changes, as copies. The package keeps none.

    Each run makes one declared change and should keep the main run's weights.
    be.facts.precal does run before calibration, and five runs change the file it
    reads. But the only rows they change are the five pay rows. Two nodes read that
    file's facts before calibration: geography support, which resolves only the
    commune rows, and be.jobs.choose while the job step is on, which resolves only
    the job rows. With the pension step on there is a third, be.pensions.choose, which
    resolves only the pension rate rows. The unemployment step's two draws read its
    own rows in the same way.

    Two runs need the pension step. receipt_by_age gives everyone past pension age a
    pension for the contribution rules, as the main run does while the step is off.
    pension_credits_off takes the tax reductions of pensions away.

    Every run keeps the state of the self-employment step, and checks that it did.
    """
    references, selection = read("precal_references"), read("reference_selection")
    if not pay_step_released(references, selection):
        raise ValueError(f"Run {name!r} is refused while the pay switch is off.")
    made = documents()
    graph, mapping = made["transport_graph.json"], made["concept_mapping.json"]
    bands = read("earnings_bands")
    ids = {row["id"] for row in graph["nodes"]}
    tax = SHARE_NODE in ids
    pensions = "be.pensions.receipt" in ids
    needs = {"receipt_by_age": "be.pensions.receipt", "pension_credits_off": SHARE_NODE}
    if name in needs and needs[name] not in ids:
        raise ValueError(f"Run {name!r} is refused while {needs[name]} is off.")
    state = self_employment_state(references, selection)
    replaced = {
        "no_ageing": lambda: money_node(read(MONEY_HOLD_FIXED), MONEY_HOLD_FIXED),
        "no_pension_receipt": lambda: work_flags_node(
            policy_year(), "none", tax, pensions=pensions, state=state
        ),
        "receipt_by_age": lambda: work_flags_node(
            policy_year(), "all_past_pension_age", tax, pensions=pensions, state=state
        ),
        "pension_credits_off": lambda: pension_share_node(credits=False),
    }
    if name in replaced:
        changed = replaced[name]()
        graph["nodes"] = [
            changed if row["id"] == changed["id"] else row for row in graph["nodes"]
        ]
        if name == "no_ageing":
            graph["pending_outputs"] = unaged_pending(
                graph["pending_outputs"], policy_year()
            )
        return check_run_state(made, {"transport_graph.json": graph}, selection)
    if name == "reference_pay_251":
        mapping = run_reference_pay(name, mapping, bands["annual_factor"], 251)
        return check_run_state(made, {"concept_mapping.json": mapping}, selection)
    scenarios = json.loads(PAY_SCENARIOS.read_text())
    references, shape = apply_pay_run(name, references, selection, scenarios)
    run = scenarios["runs"][name]
    factor = run["annual_factor"]
    bands.update(shape)
    if factor != bands["annual_factor"]:
        bands["annual_factor"] = factor
        bands["annual_factor_basis"] = f"{run['change']}. {RUN_FACTOR_BASIS[name]}"
    if run["class_rows"] != "main":
        references = run_references(name, references, run["change"])
    result = {
        "precal_references.json": references,
        "earnings_bands.json": bands,
        "concept_mapping.json": run_reference_pay(name, mapping, factor),
    }
    if name == "q4_classes":
        bands["source_period"] = "2025-Q4"
        (cents,) = (row for row in graph["nodes"] if row["id"] == "be.earnings.cents")
        cents["params"]["measurement_id"] = "rsz_daily_wage_class_2025q4_v1"
        result["transport_graph.json"] = graph
    return check_run_state(made, result, selection)


def job_run_documents(name):
    """The graph of one control run of the job step, as a copy.

    Only be.jobs.pool differs, so both runs keep the main run's stream, cells and
    numbers. They change who has a job, which no run of run_documents does, so they
    aren't among those. While the unemployment step is off, both controls keep the
    main run's weights. With it on, who has a job affects who can get unemployment
    benefit. Calibration fits the recipient count, so the weights can change.
    """
    selection = read("reference_selection")
    if not jobs_step_released(read("precal_references"), selection):
        raise ValueError(f"Job run {name!r} is refused while the job step is off.")
    if name not in JOB_RUNS:
        raise ValueError(f"Unknown job run {name!r}.")
    made, pool = documents(), job_pool_node(name)
    graph = made["transport_graph.json"]
    graph["nodes"] = [
        pool if row["id"] == pool["id"] else row for row in graph["nodes"]
    ]
    return check_run_state(made, {"transport_graph.json": graph}, selection)


def active_rows(references):
    """The rows that count as active, a missing or empty status included.

    That is as in the shared compiler; the shared activation check refuses an
    empty one.
    """
    return [
        row
        for row in references["target_references"]
        if (row["metadata"].get("activation_status") or "active") == "active"
    ]


def comparison_nodes(documents, selection):
    """Compare each role's active rows. A node with no active row isn't built.

    takeup.compare@1 compiles every row it gets and refuses an exempt one, so
    each node carries its active rows, not the whole document.
    """
    nodes = []
    exemptions = selection_resources(selection)
    for resource, references in documents.items():
        rows = active_rows(references)
        exempt = {
            row["name"] for row in exemptions.get(resource, {"exempt": []})["exempt"]
        }
        if both := sorted(exempt.intersection(row["name"] for row in rows)):
            raise ValueError(f"{resource} rows are active and exempt: {both}.")
        if other := [row["name"] for row in rows if row["entity"] != "person"]:
            raise ValueError(
                f"{resource} rows must measure a person column, because the graph "
                f"writes no other compared one: {other}."
            )
        if not rows:
            continue
        compared = {
            "country": references["country"],
            "schema_version": references["schema_version"],
            "hierarchy": references["hierarchy"],
            "target_references": rows,
        }
        nodes.append(
            node(
                COMPARISON_NODES[resource],
                "takeup.compare@1",
                population=FAMILY_BENEFITS,
                sources=[FACTS],
                inputs=[
                    slice_("person", sorted({row["measure"] for row in rows})),
                    slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,)),
                ],
                params={
                    "country": "be",
                    "references": canonical_json(compared).decode(),
                    "references_sha256": select(resource, "sha256"),
                    "entities": ["person", WEIGHT_ENTITY],
                    "weight_entity": WEIGHT_ENTITY,
                },
            )
        )
    return nodes


def reference_pay_mapping(mapping, annual_factor, days=REFERENCE_DAYS):
    """A copy whose reference pay is pay x days / annual_factor, for one run."""
    mapping = deepcopy(mapping)
    for row in mapping["bindings"]:
        if row["engine_input"] == REFERENCE_PAY:
            row["transform"] = {"kind": "scale", "factor": days / float(annual_factor)}
    return mapping


def validate_work_income(bindings, mapping, annual_factor, year):
    """Refuse missing rules, another year, or a factor the pay map doesn't use."""
    others = other_bindings(bindings)
    if not others:
        raise ValueError("The pay switch is on, but no income binding is declared.")
    if late := [row["id"] for row in others if row["period"] != str(year)]:
        raise ValueError(f"Income bindings must run for {year}: {late}.")
    if mapping != reference_pay_mapping(mapping, annual_factor):
        raise ValueError(
            f"Reference pay must be pay x {REFERENCE_DAYS} / {annual_factor}, "
            "the pay map's own factor."
        )


def validate_rules(graph, assignment, money, state=SELF_OFF):
    create = next(row for row in graph["nodes"] if row["id"] == "be.create")
    if create["params"].get("weight_initialization") != "uniform_source_household":
        raise ValueError("be.create must initialize uniform source-household weights.")

    declaration = validate_money_normalization(money)
    check_money_reads(graph, declaration, money_cells(declaration), state)
    for row in graph["nodes"]:
        if "reference_resolution" in row.get("params", {}):
            raise ValueError(f"{row['id']} declares a reference_resolution parameter.")

    (support,) = (
        row
        for row in graph["nodes"]
        if row["kernel"] == "geography.support_from_facts@1"
    )
    (system,) = assignment["systems"]
    expected = edge(system["id"], "geo.support", "support")
    if (
        support["params"]["system"] != system["id"]
        or support["id"] != expected["producer"]
    ):
        raise ValueError(
            "Geography support and assignment must declare one matching system id."
        )
    definition = graph_geography_definition(assignment)
    geographic_columns = set()
    for row in graph["nodes"]:
        if row["kernel"] in {
            "geography.assign_atomic@1",
            "geography.derive@1",
            "geography.gate@1",
        }:
            if (
                row.get("artifact_inputs") != [expected]
                or row["params"]["definition"] != definition
            ):
                raise ValueError(
                    f"{row['id']} must use the matching geography assignment and support artifact."
                )
        if row["kernel"] in {"geography.derive@1", "geography.person_location@1"}:
            for output in row["outputs"]:
                column = output["column"]
                if column in geographic_columns:
                    raise ValueError(
                        f"Geography would write duplicate Frame column {column}."
                    )
                geographic_columns.add(column)


def family_period(bindings, year):
    """Return the label and bounds of the one month all family bindings name.

    The bindings declare the month. The year only limits which months they may
    name, because a scheme's rules can start partway through it.
    """
    family = family_benefit_bindings(bindings)
    labels = sorted({str(row.get("period")) for row in family})
    months = {f"{year}-{month:02}": month_name[month] for month in range(1, 13)}
    if len(labels) != 1 or labels[0] not in months:
        raise ValueError(
            f"Family benefits must name one calendar month in {year}. Found {labels}."
        )
    (label,) = labels
    period = calendar_period(label)
    if bindings.get("periods", {}).get(label) != period:
        raise ValueError(
            f"Family benefits must use the {months[label]} {year} calendar month."
        )
    return label, period


def validate_family_benefits(graph, bindings, closure, receipts, year=None):
    year = policy_year() if year is None else year
    by_id = {row["id"]: row for row in graph["nodes"]}
    if (
        by_id[FAMILY_BENEFITS]["base"] != "be.calibrate"
        or by_id[TERMINAL]["base"] != FAMILY_BENEFITS
    ):
        raise ValueError(
            "All family-benefit rules must run after calibration and before the battery."
        )
    label, _ = family_period(bindings, year)
    family, paths, entries = family_benefit_scope(bindings, closure)
    ids = {row["id"] for row in family}
    rules = [
        row
        for row in graph["nodes"]
        if row["kernel"] == "simulate.rules_by_ref@1"
        and row.get("rules_binding") in ids
    ]
    run = sorted((row["id"], row["rules_binding"]) for row in rules)
    expected = sorted((f"be.rules.{row['id']}", row["id"]) for row in family)
    if len(family) != FAMILY_BENEFIT_BINDING_COUNT or run != expected:
        raise ValueError("The graph must run all eleven family-benefit bindings once.")
    encoded = by_id["be.family_benefits.closure"]
    evidence = by_id["be.evidence.input_closure"]
    encoder_names = {output["column"] for output in encoded["outputs"]}
    selectors = set(bindings["selectors"])
    if (
        len(entries) != FAMILY_BENEFIT_ENTRY_COUNT
        or encoded["kernel"] != "concepts.encode@1"
        or encoded["population"] != FAMILY_BENEFITS
        or encoded["params"]
        != {
            **document("mapping", "concept_mapping"),
            **document("closure", CLOSURE),
            "rulespec_paths": paths,
        }
        or encoded["inputs"]
        != [
            slice_("person", ("age", "education_enrollment")),
            slice_("household", (SOURCE_HOUSEHOLD_ID_COLUMN,)),
        ]
        or encoder_names != {entry["input"] for entry in entries}
        or evidence["kernel"] != "transport.input_closure@1"
        or evidence["population"] != TERMINAL
        or evidence["params"]
        != {
            **document("closure", CLOSURE),
            **document("mapping", "concept_mapping"),
            **document("bindings", RULES_BINDINGS),
            "engine_refs": {"prepared": "engine_refs"},
        }
        or evidence["inputs"] != closure_evidence_inputs(bindings, closure)
    ):
        raise ValueError(
            "The family-benefit encoder and evidence must cover all "
            f"{FAMILY_BENEFIT_ENTRY_COUNT} roots."
        )
    producers = {}
    for row in graph["nodes"]:
        for output in row.get("outputs", ()):
            if output["column"] in selectors:
                producers.setdefault(output["column"], []).append(output)
    if len(selectors) != 5 or producers != {
        name: [owned("person", name, "bool")] for name in selectors
    }:
        raise ValueError("The graph must own each family-benefit selector once.")
    by_path = {}
    for entry in entries:
        by_path.setdefault(entry["rulespec_path"], set()).add(entry["input"])
    for binding in family:
        row = by_id[f"be.rules.{binding['id']}"]
        (view,) = binding["views"]
        expected = by_path[binding["rulespec_path"]] | {view["selector"]["column"]}
        if (
            binding["period"] != label
            or row["population"] != FAMILY_BENEFITS
            or row["sources"] != [RULESPEC]
            or row["params"] != {"variables": binding["variables"]}
            or row["inputs"]
            != [
                slice_(
                    "person",
                    [
                        view["selector"]["column"],
                        *sorted(expected - {view["selector"]["column"]}),
                    ],
                )
            ]
            or {output["column"] for output in row["outputs"]}
            != set(binding["variables"])
            or any(
                output["entity"] != "person" or output["dtype"] != "float64"
                for output in row["outputs"]
            )
        ):
            raise ValueError(
                f"{row['id']} must use its Child roots, selector and "
                f"{month_name[int(label[-2:])]} binding."
            )

    takeup = by_id["be.takeup.assign"]
    outputs = {item["output"] for item in receipts["programs"]}
    counts = {
        name
        for binding in family
        if binding["role"] == "entitlement_and_payable_amount"
        for name, outside in binding["views"][0]["outside"].items()
        if type(outside) is int
    }
    judgments = {f"{name}_judgment" for name in counts}
    if (
        len(counts) != 4
        or {item["judgment_column"] for item in receipts["programs"]} != judgments
        or receipts["seed_column"] != "take_up_seed"
        or takeup["kernel"] != "takeup.assign@1"
        or takeup["population"] != FAMILY_BENEFITS
        or takeup["params"]
        != {
            "receipt_contract": select("receipt_contract", "json", "receipts"),
            "receipt_contract_sha256": select("receipt_contract", "sha256"),
        }
        or takeup["artifact_inputs"] != [edge("surface", "facts.precal")]
        or takeup["outputs"]
        != [
            owned("person", program["output"], "bool")
            for program in receipts["programs"]
        ]
        or takeup["inputs"]
        != [
            slice_(
                "person",
                [
                    receipts["seed_column"],
                    *(program["judgment_column"] for program in receipts["programs"]),
                ],
            )
        ]
    ):
        raise ValueError(
            "Take-up must use the four determined judgments, CREATE seed and pre-calibration surface."
        )
    battery = by_id["be.gates.terminal"]
    if (
        edge("axiom_input_closure", "evidence.input_closure")
        not in battery["artifact_inputs"]
    ):
        raise ValueError("The battery must read the closure evidence.")
    for row in (battery, by_id["be.export.prepare"]):
        person = {
            name
            for item in row["inputs"]
            if item["entity"] == "person"
            for name in item["columns"]
        }
        if not outputs <= person:
            raise ValueError(f"{row['id']} must read every receipt flag.")
    amounts = {
        name
        for binding in family
        for name, outside in binding["views"][0]["outside"].items()
        if type(outside) is float
    }
    for row in graph["nodes"]:
        for item in row.get("inputs", ()):
            if item["entity"] == "person" and amounts.intersection(item["columns"]):
                raise ValueError(
                    f"{row['id']} must not slice a simulated money amount."
                )


def validate_closure(graph, bindings, closure, mapping):
    """Check the closure across all paths, whichever binding reads each one."""
    bound = {}
    for row in bindings["bindings"]:
        entity = "Child" if is_family_benefit_binding(row) else "Person"
        bound.setdefault(row["rulespec_path"], set()).add(entity)
    closed = {}
    for entry in closure["entries"]:
        closed.setdefault(entry["rulespec_path"], set()).add(entry["entity"])
    wrong = sorted(
        path
        for path in bound.keys() | closed.keys()
        if len(bound.get(path, ())) != 1
        or bound[path] | ({"Household"} if path in HOUSEHOLD_DEFAULT_PATHS else set())
        != closed.get(path)
    )
    if wrong:
        raise ValueError(
            "Each closure path must belong to family-benefit bindings and close "
            f"Child inputs, or to other bindings and close Person inputs: {wrong}."
        )
    types, _ = closure_dtypes_and_inputs(closure["entries"], mapping)
    household = {
        entry["input"] for entry in closure["entries"] if entry["entity"] == "Household"
    }
    for row in graph["nodes"]:
        for output in row.get("outputs", ()):
            name = output.get("column")
            if (
                output.get("entity") == ("household" if name in household else "person")
                and name in types
                and output.get("dtype") != types[name]
            ):
                raise ValueError(
                    f"{row['id']} must write closure input {name} as {types[name]}."
                )


def calendar_period(label):
    """The month or year a YYYY-MM or YYYY label names, or None for any other."""
    if not isinstance(label, str) or not re.fullmatch(
        r"[1-9][0-9]{3}(-(0[1-9]|1[0-2]))?", label
    ):
        return None
    year, _, month = label.partition("-")
    first, last = (int(month), int(month)) if month else (1, 12)
    return {
        "kind": "calendar_month" if month else "calendar_year",
        "start": f"{year}-{first:02}-01",
        "end": f"{year}-{last:02}-{monthrange(int(year), last)[1]}",
    }


def check_binding_runs(binding, listed, inputs):
    """Refuse runs that don't split the binding's variables, or leave an input open.

    A left-out input is one that a later run reads, because it comes from this run.
    """
    name = binding["id"]
    nodes = [run["node"] for run in listed]
    variables = [variable for run in listed for variable in run["variables"]]
    if len(set(nodes)) != len(nodes) or not all(run["variables"] for run in listed):
        raise ValueError(f"{name} must list each run once, with variables: {nodes}.")
    if sorted(variables) != sorted(binding["variables"]):
        odd = sorted(
            variable
            for variable in {*variables, *binding["variables"]}
            if variables.count(variable) != 1 or variable not in binding["variables"]
        )
        raise ValueError(
            f"{name}'s runs must split its variables, each in exactly one run: {odd}."
        )
    for index, run in enumerate(listed):
        for left_out in run["left_out_inputs"]:
            if left_out not in inputs:
                raise ValueError(
                    f"{run['node']} leaves out {left_out}, which the closure doesn't "
                    "hold."
                )
            if not any(
                left_out not in later["left_out_inputs"]
                for later in listed[index + 1 :]
            ):
                raise ValueError(
                    f"{run['node']} leaves out {left_out}, and no later run reads it."
                )


def validate_other_bindings(graph, bindings, closure, runs=None):
    """Hold each income binding to its nodes, its inputs and the readers it may have.

    ``runs`` lists the nodes of a binding that runs more than once. Every other binding
    must run exactly once.
    """
    others = other_bindings(bindings)
    if unknown := sorted(set(runs or {}) - {binding["id"] for binding in others}):
        raise ValueError(f"Runs are listed for bindings that aren't there: {unknown}.")
    ids = {binding["id"] for binding in bindings["bindings"]}
    if len(ids) != len(bindings["bindings"]):
        raise ValueError("Belgian rules bindings must have unique ids.")

    def cell(entry):
        table = "household" if entry["entity"] == "Household" else "person"
        return table, entry["input"]

    paths = {}
    namers = {}
    for entry in closure["entries"]:
        paths.setdefault(cell(entry), set()).add(entry["rulespec_path"])
        named = entry.get("node") if entry.get("encoded_by") == "graph_node" else None
        namers.setdefault(cell(entry), set()).add(named)
    rules = {}
    suppliers = {}
    for row in graph["nodes"]:
        if row["kernel"] == "simulate.rules_by_ref@1":
            binding_id = row.get("rules_binding")
            if binding_id not in ids:
                raise ValueError(f"{row['id']} names unknown binding {binding_id!r}.")
            rules.setdefault(binding_id, []).append(row)
        # An encoder can skip an absent concept. Only declared graph outputs
        # tell us which inputs an encoder or another operation supplies.
        for output in row.get("outputs", ()):
            place = output.get("entity"), output.get("column")
            suppliers.setdefault(place, []).append((row, output))

    for binding in others:
        binding_id = binding["id"]
        label = binding.get("period")
        periods = bindings.get("periods", {})
        expected = calendar_period(label)
        if expected is None or periods.get(label) != expected:
            raise ValueError(
                f"{binding_id} must use a declared calendar period whose kind and "
                "bounds match its label."
            )
        listed = binding_runs(binding, runs)
        matches = {row["id"]: row for row in rules.get(binding_id, [])}
        expected_ids = [run["node"] for run in listed]
        if sorted(row["id"] for row in rules.get(binding_id, [])) != sorted(
            expected_ids
        ):
            raise ValueError(
                f"{binding_id} must run exactly once as {' and once as '.join(expected_ids)}."
            )
        closed = sorted(
            cell(entry)
            for entry in closure["entries"]
            if entry["rulespec_path"] == binding["rulespec_path"]
        )
        inputs = [name for table, name in closed if table == "person"]
        check_binding_runs(binding, listed, inputs)
        for run in listed:
            row, variables = matches[run["node"]], run["variables"]
            if (
                row.get("population") != FAMILY_BENEFITS
                or row.get("sources") != [RULESPEC]
                or row.get("params") != {"variables": variables}
            ):
                raise ValueError(
                    f"{row['id']} must use {FAMILY_BENEFITS}, {RULESPEC} and its bound variables."
                )
            read = [name for name in inputs if name not in run["left_out_inputs"]]
            if row.get("inputs") != [slice_("person", read)]:
                raise ValueError(
                    f"{row['id']} must read its sorted person closure inputs."
                )
            if row.get("outputs") != [
                owned("person", name, "float64") for name in variables
            ]:
                raise ValueError(
                    f"{row['id']} must output exactly its bound variables as person float64 columns."
                )
            for name in variables:
                producers = [
                    producer["id"] for producer, _ in suppliers["person", name]
                ]
                if producers != [row["id"]]:
                    raise ValueError(
                        f"{row['id']} must be the only producer of {name}. Found {producers}."
                    )
        # The rules read only the person inputs, but the closure evidence reads
        # the household defaults too, so each of those also needs its encoder.
        for place in closed:
            _, name = place
            found = suppliers.get(place, [])
            if len(found) != 1 or any(
                supplier["id"] in matches
                or supplier.get("population") != FAMILY_BENEFITS
                or output.get("rewrite", False)
                or output.get("ownership", "produced") != "produced"
                for supplier, output in found
            ):
                node_ids = [supplier["id"] for supplier, _ in found]
                raise ValueError(
                    f"{binding_id} input {name} needs exactly one supplier on "
                    f"{FAMILY_BENEFITS} without a rewrite. Found {node_ids}."
                )
            # validate_closure makes every entry for this name agree, so the
            # encoder may supply it from any path that closes it.
            ((supplier, _),) = found
            encodes = supplier["kernel"] == "concepts.encode@1"
            # A default or a binding is the encoder's to write. Another node
            # may write an input only when the closure says that it does.
            if namers[place] != {None if encodes else supplier["id"]}:
                raise ValueError(
                    f"{binding_id} input {name} comes from {supplier['id']}. Its "
                    "closure entry must be encoded_by graph_node and name that node, "
                    "or an encoder must write it."
                )
            if encodes and paths[place].isdisjoint(
                supplier["params"].get("rulespec_paths", ())
            ):
                raise ValueError(
                    f"{binding_id} input {name} needs {supplier['id']} to encode one "
                    f"of {sorted(paths[place])}."
                )

    variables = {name for binding in others for name in binding["variables"]}
    # The total is a rule's output under another name.
    variables |= {TOTAL_TAX, TOTAL_TAX_FILE}
    for row in graph["nodes"]:
        if row["kernel"] in OTHER_VARIABLE_READERS:
            continue
        # One copies the credit to the tax module's input, and nothing else. The other
        # writes zeros or stops the build.
        if row in (credit_input_node(), *no_self_employment_nodes(SELF_WHO)):
            continue
        forbidden = variables.intersection(name for _, name in cells_read(row))
        if forbidden and forbidden != NAMED_VARIABLE_READERS.get(row["id"]):
            raise ValueError(f"{row['id']} must not read {sorted(forbidden)}.")


def check_family_benefit_geography(graph, year=None):
    """Evaluate each scheme's cohort boundary over small assigned slices."""
    scheme_rows = schemes(policy_year() if year is None else year)
    examples = []
    for program, region, community, age_limit in scheme_rows:
        # Age 0 shows a selector that admits only the youngest children.
        examples += [
            (region, community, 0, program),
            (region, community, age_limit - 1, program),
            (region, community, age_limit, None),
        ]
    # BE3 has no Dutch-language scheme. This child is under the Flemish cut-off,
    # so only the region condition keeps the Flemish selector from admitting them.
    flemish_age_limit = scheme_rows[0][3]
    examples.append(("BE3", "dutch", flemish_age_limit - 1, None))
    table = pd.DataFrame(
        [row[:3] for row in examples],
        columns=["region_nuts1", "community_code", "age"],
    )
    (row,) = (
        row for row in graph["nodes"] if row["id"] == "be.family_benefits.selectors"
    )
    table = prepare_calibration_columns(
        {"person": table}, json.loads(row["params"]["bindings"])
    )["person"]
    expected_programs = [example[3] for example in examples]
    for program, *_ in scheme_rows:
        if table[f"{program}_child_candidate"].tolist() != [
            item == program for item in expected_programs
        ]:
            raise ValueError(f"Incorrect geography or cohort cut-off for {program}.")
    if table[LGAF_SELECTOR].any():
        raise ValueError("LGAF must admit nobody.")


def check_policy_year(year, money, targets, bindings, closure):
    """Refuse unless every file that states the policy year states this one.

    One error names each file that doesn't, so a change of year shows all the
    work at once.
    """
    problems = []
    if money["target_period"] != year:
        problems.append(
            f"money_normalization.json has target_period {money['target_period']!r}."
        )
    stale = [
        row["name"]
        for row in targets["target_references"]
        # Reference selection reads a missing or empty status as active.
        if row["metadata"].get("activation_status") in (None, "", "active")
        and row["period"] != year
    ]
    if stale:
        problems.append(
            f"target_references.json has {len(stale)} active rows for another "
            f"period, the first being {stale[0]}."
        )
    try:
        family_period(bindings, year)
    except ValueError as error:
        problems.append(f"{RULES_BINDINGS}.json: {error}")
    benefit_years = [
        entry.get("value")
        for entry in closure["entries"]
        if entry["input"] == BENEFIT_YEAR
    ]
    if benefit_years != [year, year]:
        problems.append(f"{CLOSURE}.json has {BENEFIT_YEAR} values {benefit_years}.")
    if problems:
        raise ValueError(
            f"These files don't match the policy year {year}: {' '.join(problems)}"
        )


def _day(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def check_rule_dates(bindings):
    """Refuse a binding that runs on a day its rules don't cover.

    Each binding's ``rule_dates`` holds the first and last day all its rules
    apply, read by hand from the pinned module.
    """
    failures = []
    for binding in bindings["bindings"]:
        name = binding["id"]
        period = bindings["periods"][binding["period"]]
        dates = binding.get("rule_dates") or {}
        first, last = dates.get("first_day"), dates.get("last_day")
        first_day = _day(first)
        if last is None and name in RULES_WITHOUT_LAST_DAY:
            last_day = date.max
        else:
            last_day = _day(last)
        if (
            first_day is None
            or last_day is None
            or not dates.get("basis")
            or _day(period["start"]) < first_day
            or _day(period["end"]) > last_day
        ):
            failures.append(
                f"{name} runs {period['start']} to {period['end']}, but its "
                f"rule_dates give first_day {first} and last_day {last}."
            )
    if failures:
        raise ValueError(
            "Each binding must run within rule dates that state a basis: "
            + " ".join(failures)
        )


MAPPED_INCOME_NOTES = {
    CONTRIBUTION_RULE: (
        "The work draw sets main activity. Employees with either signed component "
        "nonzero have side activity. The pensioner tariff takes precedence. "
        "The gross amount adds the contribution on mapped net income once."
    ),
    CREDIT_RULE: (
        "The article 289ter credit requires main activity, adulthood, age below "
        "pension age and no pension. The calculation omits other income and "
        "the special cases for public workers and helping spouses."
    ),
}


def describe_mapped_income(bindings):
    """Describe the switched-on suppliers in the generated copies."""
    for binding in bindings["bindings"]:
        if binding["id"] in MAPPED_INCOME_NOTES:
            binding["notes"] = MAPPED_INCOME_NOTES[binding["id"]]


def refuse_mapped_income_notes(bindings):
    """Nothing writes the old notes back when the income step goes off again."""
    if stale := [
        binding["id"]
        for binding in bindings["bindings"]
        if binding.get("notes") == MAPPED_INCOME_NOTES.get(binding["id"], ())
    ]:
        raise ValueError(
            f"The income step is off, but {RULES_BINDINGS}.json still describes it at "
            f"{stale}. Take that file's notes from before the switch."
        )


def documents():
    year = policy_year()
    assignment = read(ASSIGNMENT)
    bindings = read(RULES_BINDINGS)
    closure = read(CLOSURE)
    mapping = json.loads(MAPPING.read_text())
    receipts = read("receipt_contract")["receipts"]
    money = read("money_normalization")
    # Check the year before anything uses it, so the error names every file.
    check_policy_year(year, money, read("target_references"), bindings, closure)
    precal, selection = read("precal_references"), read("reference_selection")
    released = pay_step_released(precal, selection)
    jobs = jobs_step_released(precal, selection)
    if jobs:
        if not released:
            raise ValueError(
                "The job step needs the pay step, which writes everyone's pay."
            )
        check_job_profile(read("donor_profile"))
        check_job_rows(precal)
    unemployment = unemployment_step_released(
        precal, read("target_references"), selection
    )
    if unemployment:
        if not jobs:
            raise ValueError(
                "The unemployment step needs the job step: nobody with a Belgian job "
                "is chosen."
            )
        check_job_profile(read("donor_profile"))
    state = self_employment_state(precal, selection)
    # Parked rows too: turning them on must not be the first time that anyone looks.
    check_self_rows(precal)
    if (
        state == SELF_INCOME
        and read(SELF_BANDS_NAME) != self_employment_bands_document()
    ):
        raise ValueError(
            "The self-employment bands differ from the reviewed edges and tails."
        )
    if state != SELF_OFF and not jobs:
        raise ValueError(
            "The self-employment step needs the job step: it first draws who has a "
            "Belgian job."
        )
    compared = {resource: read(resource) for resource in COMPARISON_NODES}
    parked, merged, runs = legal_pensions(), {}, {}
    packaged = closure
    closure, mapping = set_gross_income(state, closure, mapping)
    # main() writes over the closure that it reads. So the closure is returned as long
    # as the work rows are there, on or parked, and whenever this changed it.
    if main_work_rows(precal, selection) is not None or closure != packaged:
        merged[f"{CLOSURE}.json"] = closure
    receipt = pension_receipt_released(precal, selection)
    check_pension_rows(precal, read("reference_inventory"))
    amounts = pension_amounts_released(precal, selection, receipt, parked)
    if receipt:
        if not (released and jobs):
            raise ValueError(
                "The pension step needs the pay step and the job step: it reads who "
                "has a Belgian job."
            )
        check_pension_profile(read("donor_profile"))
        closure = merge_pension_receipt(parked, closure)
        merged[f"{CLOSURE}.json"] = closure
    checks = read("checks")
    if amounts:
        bindings, closure, mapping, checks = merge_legal_pensions(
            parked, bindings, closure, mapping, checks
        )
        runs = parked["runs"]
        merged |= {
            f"{RULES_BINDINGS}.json": bindings,
            f"{CLOSURE}.json": closure,
            "checks.json": checks,
        }
    else:
        refuse_pension_merge(parked, bindings, closure, checks, receipt)
    (tax,) = (
        row
        for row in compared["holdout_references"]["target_references"]
        if row["name"] == TAX_HOLDOUT
    )
    measure = TOTAL_TAX if amounts else WORK_TAX
    if tax["measure"] != measure:
        raise ValueError(
            f"{TAX_HOLDOUT} must measure {measure}. Run tools/generate_be_target_references.py."
        )
    if state == SELF_INCOME:
        describe_mapped_income(bindings)
        merged[f"{RULES_BINDINGS}.json"] = bindings
    else:
        refuse_mapped_income_notes(bindings)
    pensions = pension_nodes(receipt, amounts, parked, state != SELF_OFF)
    work = []
    if not released:
        for resource, references in compared.items():
            if names := [row["name"] for row in active_rows(references)]:
                raise ValueError(
                    f"{resource} rows are active while the pay switch is off: {names}."
                )
    else:
        validate_work_income(
            bindings, mapping, read("earnings_bands")["annual_factor"], year
        )
        after = [row for row in pensions if row["population"] == FAMILY_BENEFITS]
        rules = work_rule_nodes(bindings, closure, mapping, runs)
        maps, gross = income_nodes(state, closure, amounts)
        # The encoder supplies the contribution rule's remaining inputs.
        rules[1:1] = gross
        if amounts:
            # The share sits between the two runs of the pensioner file.
            *after, share, total = after
            second = [row["id"] for row in rules].index(PENSIONER_RUNS[1])
            rules = [*rules[:second], share, *rules[second:], total]
        work = [
            *after,
            *maps,
            work_flags_node(
                year,
                "boundary" if receipt else "all_past_pension_age",
                amounts,
                state=state,
            ),
            *rate_nodes(read(RATES), year, amounts),
            *rules,
            *no_self_employment_nodes(state),
            *comparison_nodes(compared, read("reference_selection")),
        ]
    assigned = list(assignment["outputs"].values())
    derived = {
        f"household_{layer['output']}": layer["output"]
        for layer in assignment["systems"][0]["layers"]
    }
    population = [
        slice_(
            "person",
            (
                "age",
                "sex",
                *derived.values(),
                *(program["output"] for program in receipts["programs"]),
            ),
        ),
        slice_(
            "household",
            (SOURCE_HOUSEHOLD_ID_COLUMN, *assigned, *derived),
        ),
        slice_("family_benefit_unit", (UNIT_HEAD,)),
    ]
    graph = {
        "schema_version": 1,
        "country": "be",
        "description": "Belgium's diagnostic family-benefit transport graph. Ostbelgien Kindergeld facts use statistical_scope/nis_2025; geography support uses the Statbel commune population references.",
        "sources": [
            {"name": name, "codec": codec}
            for name, codec in (
                (DONOR, DONOR_SOURCE_CODEC),
                (FACTS, FACTS_SOURCE_CODEC),
                (RULESPEC, RULESPEC_SOURCE_CODEC),
                (EXPORTED, EXPORT_SOURCE_CODEC),
            )
        ],
        "nodes": [
            node(
                "create",
                "transport.create@2",
                structural="create",
                sources=[DONOR, FACTS],
                citation="PolicyEngine/microcosm#1918 implements the design-weight remedy for BE-MC6, adopted by Max, 2026-12-07, d3517.",
                params={
                    **donor_pin_params(),
                    "facts_source": FACTS,
                    "donor_pin_sha256": select("source_stages", "sha256"),
                    "donor_profile": select("donor_profile"),
                    **document("unit_rule", "unit_declarations"),
                    **document("mass_reference", "mass_references"),
                    "country": "be",
                    "concept_schema_sha256": concept_schema_sha256(),
                    "seed_stream": "be:takeup:v0",
                    "weight_initialization": "uniform_source_household",
                },
            ),
            boundary("open", "create"),
            node(
                "facts.precal",
                "targets.compile@1",
                population="be.open",
                sources=[FACTS],
                params={"country": "be", **document("references", "precal_references")},
            ),
            *geography_nodes(assignment, assigned, derived),
            boundary("central", "open"),
            *jobs_nodes(jobs, state),
            *self_nodes(state),
            # Jobs, then pensions, then unemployment: nobody with a Belgian job or a
            # state pension, or who mainly works for themselves, may be chosen for
            # unemployment benefit.
            *(row for row in pensions if row["population"] == "be.central"),
            *unemployment_nodes(
                unemployment, pensions=receipt, main_work=state != SELF_OFF
            ),
            *calibration_nodes(unemployment=unemployment),
            boundary("family_benefits", "calibrate"),
            *family_benefit_geography_nodes(year),
            *family_benefit_rule_nodes(bindings, closure, mapping),
            *takeup_nodes(receipts),
            money_node(money),
            *pay_nodes(released, jobs),
            *work,
            # A boundary waits for all nodes on its base population, including
            # amount-only rules whose outputs the battery and export omit.
            boundary("terminal", "family_benefits"),
            *terminal_nodes(population, year),
        ],
        "endpoints": {
            "geography": "be.geo.gate",
            "calibration": "be.calibrate",
            "terminal": ["be.export.prepare", "be.package"],
        },
        "pending_outputs": [
            "Family benefits remain diagnostic at nominal reform amounts. The Flemish and Walloon older cohorts are excluded. Brussels and German-speaking older children stay in at reform amounts. BE-MC10 was adopted by Max, 2026-12-07, d3517.",
            f"The export projects no money columns. Self-employment, capital, private pension, housing and asset amounts are normalized to {year} euros inside the build only.",
            *(
                JOBS_PENDING
                if jobs
                else [
                    "The export leaves out pay, contributions and income tax. Pay is mapped to RSZ's 2025 pay classes, and only nodes after calibration read it."
                    if released
                    else "Pay is off: its rows are parked. It stays in raw US dollars, and no node reads or exports it."
                ]
            ),
            " ".join(
                [PENSIONS_PENDING, *([] if amounts else [PENSION_AMOUNTS_PENDING])]
            )
            if receipt
            else PENSION_WAIT,
            *([UNEMPLOYMENT_PENDING] if unemployment else []),
            *([MAIN_WORK_PENDING] if state == SELF_WHO else []),
            *(
                [
                    "The income maps use the Belgian work draw and calibrated weights. The export leaves self-employment out."
                ]
                if state == SELF_INCOME
                else []
            ),
        ],
    }
    battery = next(row for row in graph["nodes"] if row["id"] == "be.gates.terminal")
    index = graph["nodes"].index(battery)
    graph["nodes"][index:index] = evidence_nodes(
        graph, money, bindings, closure, checks
    )
    validate_rules(graph, assignment, money, state)
    validate_money(graph, money, read(AGING), year)
    check_pay_nodes(graph, released, bool(active_rows(compared[DIAGNOSTICS])))
    check_correction_nodes(graph, released, bindings, closure)
    check_jobs_nodes(graph, jobs, receipts, state, closure)
    check_pension_nodes(graph, receipt, amounts, parked, state != SELF_OFF, state=state)
    check_pension_reads(graph, state, closure)
    check_unemployment_nodes(graph, unemployment, state)
    check_comparison_ancestry(graph, compared)
    check_calibration_reads(
        [read(resource) for resource in CALIBRATION_REFERENCES],
        compared,
        read("reference_inventory"),
    )
    validate_closure(graph, bindings, closure, mapping)
    validate_family_benefits(graph, bindings, closure, receipts, year)
    validate_other_bindings(graph, bindings, closure, runs)
    check_money_inputs(graph, bindings, closure, mapping, money, runs, state=state)
    check_rule_dates(bindings)
    check_self_employment_state(graph, bindings, closure, mapping, precal, selection)
    return {
        "transport_graph.json": graph,
        "concept_mapping.json": mapping,
        **merged,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check graph rules and generated bytes."
    )
    args = parser.parse_args(argv)
    for name, value in documents().items():
        target = BE / name
        rendered = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        if args.check:
            if not target.is_file() or target.read_text() != rendered:
                raise SystemExit(f"Generated resource is stale: {target}")
            if name == "transport_graph.json":
                check_family_benefit_geography(value)
        else:
            target.write_text(rendered)
    print("Belgium transport graph resources match the generator.")


if __name__ == "__main__":
    main()
