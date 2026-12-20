#!/usr/bin/env python3
"""Generate NZ transport declarations without reading donor records.

The graph maps P1 wages with ``transport.quantile_map@2`` on scaled band
edges and rent with ``transport.quantile_map@1`` on each region's Census
bands, and converts the d1982 liquid-asset stock with ``money.normalize@1``.
It wires the income-measurement evidence the terminal battery reads, names the
remaining gaps in ``pending_outputs`` and declares the executable wiring the
shared kernels support.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from decimal import Decimal
from fractions import Fraction
from functools import cache
from pathlib import Path

from microcosm.build.transport.codecs import (
    DONOR_SOURCE_CODEC,
    FACTS_SOURCE_CODEC,
    RULESPEC_SOURCE_CODEC,
)
from microcosm.build.transport.income_evidence_kernels import (
    IDENTITY_RECEIPTS_TYPE,
    NATIVE_BAND_REPORT_TYPE,
    OMISSION_REGISTER_TYPE,
)
from microcosm.build.transport.terminal_kernels import EXPORT_SOURCE_CODEC
from microcosm.frame import EntitySchema
from microcosm.frame.concept_mapping import UnitRole
from microcosm.frame.concepts import (
    CONCEPT_FRAME_SCHEMA,
    SOURCE_HOUSEHOLD_ID_COLUMN,
    TransportRule,
    concept,
    concept_schema_sha256,
)
from microcosm.frame.unit_construction import BenefitUnitRule

if __package__:
    from . import generate_nz_target_references as target_refs
else:  # Direct invocation or imported by build_nz_entitlement_graph.py.
    import generate_nz_target_references as target_refs

ROOT = Path(__file__).resolve().parents[1]
NZ = ROOT / "packages/microcosm-build/src/microcosm/build/nz"
ENTITIES = ("person", "household", "family")
ENTITLED_PAYMENT = "accommodation_supplement_entitled_weekly_payment"


def read(name):
    return json.loads((NZ / f"{name}.json").read_text())


def select(resource, encoding="json", *path):
    return {"resource": resource, "path": list(path), "encoding": encoding}


def document(name, resource):
    return {
        name: select(resource),
        f"{name}_sha256": select(resource, "sha256"),
    }


@cache
def unit_schema():
    rule = BenefitUnitRule.from_spec(read("benefit_unit_rule"))
    return rule, EntitySchema(
        group_entities=(*CONCEPT_FRAME_SCHEMA.group_entities, rule.entity)
    )


@cache
def automatic_columns():
    """Read the same auto-carried identity fields as CLI preparation."""
    _, schema = unit_schema()
    return {
        schema.person_entity: {
            schema.person_id_column,
            *(schema.membership_column(group) for group in schema.group_entities),
        },
        **{group: {schema.id_column(group)} for group in schema.group_entities},
    }


def slice_(entity, columns):
    rule, schema = unit_schema()
    names = list(
        dict.fromkeys(
            column for column in columns if column not in automatic_columns()[entity]
        )
    )
    if not names:
        if entity == schema.person_entity:
            names = [concept("fact:person.age").name]
        elif entity == rule.entity:
            names = [rule.head_column]
        else:
            names = [SOURCE_HOUSEHOLD_ID_COLUMN]
    return {"entity": entity, "columns": names}


def owned(entity, column, dtype=None, **kwargs):
    return {
        "entity": entity,
        "column": column,
        **({"dtype": dtype} if dtype else {}),
        **kwargs,
    }


def edge(name, producer, artifact=None):
    return {"name": name, "producer": producer, "artifact": artifact or name}


def node(id, kernel, **kwargs):
    return {"id": id, "kernel": kernel, **kwargs}


def artifact_output(name, kind):
    """A declared artifact output under the producing kernel's own type."""
    return {
        "name": name,
        "type": {"name": kind.name, "schema_version": kind.schema_version},
    }


def mapping_document():
    mapping = json.loads(
        (
            ROOT
            / "packages/microcosm-frame/src/microcosm/frame/adapters/axiom_concept_mappings/nz.json"
        ).read_text()
    )

    # The transport receipt layer owns keyed draws. Donation credits are
    # unreached, and the closure assumes no winter-payment opt-out.
    dropped_take_up_inputs = {
        "charitable_or_public_benefit_gift_refund_application_made",
        "winter_energy_payment_valid_election_not_to_receive_in_force",
    }
    found_take_up_inputs = {
        row["engine_input"]
        for row in mapping["bindings"]
        if row["transform"]["kind"] == "take_up_threshold"
        and row["engine_input"] in dropped_take_up_inputs
    }
    if found_take_up_inputs != dropped_take_up_inputs:
        raise ValueError(
            "Expected take_up_threshold bindings missing from axiom:nz mapping: "
            f"{sorted(dropped_take_up_inputs - found_take_up_inputs)!r}."
        )
    mapping["bindings"] = [
        row
        for row in mapping["bindings"]
        if not (
            row["transform"]["kind"] == "take_up_threshold"
            and row["engine_input"] in dropped_take_up_inputs
        )
    ]
    if not any(
        "fact:person.take_up_seed" in row["concepts"] for row in mapping["bindings"]
    ):
        mapping["unmapped"]["fact:person.take_up_seed"] = (
            "The transport receipt contract supplies take-up draws separately."
        )
    return mapping


def raw_slices():
    """Read maintained concepts and the unit builder's structural roster."""
    columns = {
        "person": [
            "person_id",
            "person_household_id",
            "person_family_id",
            "age",
            "sex",
            "partner_person_id",
            "parent_1_person_id",
            "parent_2_person_id",
            "usual_weekly_hours",
            "take_up_seed",
        ],
        "household": [
            "household_id",
            "reference_person_id",
            "source_household_id",
            "donor_support_stratum",
            "tenure",
            "rent",
            "mortgage_interest",
            "property_tax",
        ],
        "family": [
            "family_id",
            "family_household_id",
            "family_head_person_id",
            "family_source_household_id",
        ],
    }
    paths = set(read("axiom_input_closure")["rulespec_paths"])
    for binding in mapping_document()["bindings"]:
        if binding["module"] in paths:
            for id in binding["concepts"]:
                item = concept(id)
                if item.transport is not TransportRule.DROP:
                    columns[item.entity].append(item.name)
    return [slice_(entity, names) for entity, names in columns.items()]


def closure_inputs(binding, entity):
    bindings = {row["id"]: row for row in read("axiom_rules_bindings")["bindings"]}
    path = bindings[binding]["rulespec_path"]
    return [
        entry["input"]
        for entry in read("axiom_input_closure")["entries"]
        if entry["rulespec_path"] == path and entry["entity"] == entity
    ]


def closure_entry_dtype(entry, mapping):
    """Derive the graph dtype from the encoder's declared operation.

    Defaults follow apply_defaults; mapping and state values follow _apply,
    _group_values and _state_values in frame/concept_mapping.py. Refuse an
    unreviewed transform rather than inventing a narrower output type.
    """
    if entry["class"] == "defaulted":
        dtype = {bool: "bool", int: "int64", float: "float64"}.get(type(entry["value"]))
        if dtype is None:
            raise ValueError(f"Unsupported default dtype for {entry['input']!r}.")
        return dtype
    if entry.get("encoded_by") == "state_binding":
        dtype = "bool"
        group_rule = entry["state_binding"]["group_rule"]
    elif entry.get("encoded_by") == "concept_binding":
        matches = [
            binding
            for binding in mapping["bindings"]
            if binding["module"] == entry["rulespec_path"]
            and binding["engine_entity"] == entry["entity"]
            and binding["engine_input"] == entry["input"]
        ]
        if len(matches) != 1:
            raise ValueError(f"Input {entry['input']!r} needs one concept binding.")
        binding = matches[0]
        transform = binding["transform"]["kind"]
        if transform == "identity":
            dtype = {
                "bool": "bool",
                "int": "int64",
                "float": "float64",
                "str": "string",
            }[concept(binding["concepts"][0]).dtype]
        elif transform in {
            "coresident_adult",
            "predicate",
            "relationship_role",
            "positive",
            "take_up_threshold",
            "unit_composition",
        }:
            dtype = "bool"
        elif transform == "coresident_child_count":
            dtype = "int64"
        elif transform in {
            "share",
            "sum",
            "scaled_sum",
            "signed_part",
            "product",
            "allocate_to_reference_person",
            "scale",
            "fraction",
        }:
            dtype = "float64"
        else:
            raise ValueError(
                f"Input {entry['input']!r} has unsupported transform {transform!r}."
            )
        group_rule = binding.get("group_rule")
    else:
        raise ValueError(f"Input {entry['input']!r} has no encoder-owned dtype.")
    if group_rule == "any_member":
        return "bool"
    if group_rule == "sum_over_members":
        if dtype in {"bool", "int64"}:
            return "int64"
        if dtype != "float64":
            raise ValueError(f"Input {entry['input']!r} cannot sum {dtype} values.")
    elif group_rule == "allocate_to_reference_unit":
        return "float64"
    elif group_rule not in {None, "reference_member", "household_value"}:
        raise ValueError(
            f"Input {entry['input']!r} has unsupported group rule {group_rule!r}."
        )
    return dtype


def encoder_outputs(paths, entity):
    """Declare every closure-owned input with its exact portable output dtype."""
    mapping = mapping_document()
    dtypes = {}
    for entry in read("axiom_input_closure")["entries"]:
        if (
            entry["rulespec_path"] in paths
            and entry["entity"] == entity
            and entry.get("encoded_by") != "graph_node"
        ):
            name = entry["input"]
            dtype = closure_entry_dtype(entry, mapping)
            if name in dtypes and dtypes[name] != dtype:
                raise ValueError(f"Input {name!r} has conflicting encoder dtypes.")
            dtypes[name] = dtype
    frame_entity = {"Person": "person", "Family": "family"}[entity]
    return [owned(frame_entity, name, dtype) for name, dtype in sorted(dtypes.items())]


WAGE_TABLE = "ird_wage_salary_national_ty2026"
WAGE_REFERENCE = "ird_wage_salary_people_by_band__{}"
P1_FACTOR = "p1_ty2026_to_ty2027_{}"
AGING_PROFILES = ("low", "central", "high")
#: R2C-9: central anchors on the ten $50,000 bands from $500,000 plus the
#: open top (rows 231-241); VPT re-anchors at $300,000 (rows 227-241).
TAIL_ANCHORS = {"central": 500_000, "vpt": 300_000}
TAIL_BRACKET = ["1.00000095367431640625", "64"]
TAIL_ITERATIONS = 64
WAGE_MEASUREMENT_ID = "ird_wage_salary_ty2027_v1"
WAGE_CENTS_OUTPUT = "employment_income_cents"
WAGE_UNIVERSE_OUTPUT = "employment_income_universe_status"


def income_cents_node(
    id, population, entity, source, cents, universe, measurement, *, include_zero=False
):
    """Provide the measured income and its universe to interval preparation."""
    return node(
        id,
        "money.minor_units@1",
        population=population,
        inputs=[slice_(entity, [source])],
        outputs=[owned(entity, cents, "int64"), owned(entity, universe, "string")],
        params={
            "declaration": _canonical(
                {
                    "entity": entity,
                    "columns": [
                        {
                            "source_column": source,
                            "output_column": cents,
                            "universe_output_column": universe,
                            "quantum": "0.01",
                            "rounding": "half_even",
                            **({"include_zero": True} if include_zero else {}),
                        }
                    ],
                }
            ),
            "measurement_id": measurement,
        },
    )


def _sha256_json(document):
    """SHA-256 of canonical JSON (sorted keys, no whitespace)."""
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def scaled_edge(cut_cents, factor):
    """cut_cents × factor / 100 dollars, exact in Fraction, rounded once."""
    return float(Fraction(cut_cents) * factor / 100)


def earnings_bands_document(intervals=None, aging=None):
    """Scale each wage cut by each profile's P1 factor (design 80, section 2).

    Reads the wage interval table and the P1 factors; writes, for each
    ``aging_index`` profile, the bare band list ``transport.quantile_map@2``
    reads, plus the two declared open-top tails.
    """
    intervals = read("reference_intervals") if intervals is None else intervals
    aging = read("reference_aging") if aging is None else aging
    (table,) = [row for row in intervals["tables"] if row["id"] == WAGE_TABLE]
    factors = {entry["receipt"]["factor_id"]: entry for entry in aging["factors"]}
    cuts = [table["first_lower_cut_cents"]] + [
        band["upper_cent"] for band in table["bands"]
    ]
    profiles = {}
    for profile in AGING_PROFILES:
        entry = factors[P1_FACTOR.format(profile)]
        operational = entry["operational_factor"]
        factor = Fraction(operational["numerator"], operational["denominator"])
        edges = [None if cut is None else scaled_edge(cut, factor) for cut in cuts]
        profiles[profile] = {
            "factor_id": P1_FACTOR.format(profile),
            "operational_factor": operational,
            "factor_receipt_sha256": entry["receipt"]["receipt_sha256"],
            "map_bands": {
                "bands": [
                    {
                        "lower": edges[index],
                        "upper": edges[index + 1],
                        "reference": WAGE_REFERENCE.format(band["id"]),
                    }
                    for index, band in enumerate(table["bands"])
                ]
            },
        }
    tails = {}
    for name, anchor in TAIL_ANCHORS.items():
        start = next(
            index
            for index, cut in enumerate(cuts)
            if cut is not None and cut == anchor * 100
        )
        tails[name] = {
            "method": "pareto",
            "estimator": {
                "id": "grouped_pareto_mle@1",
                "anchor_references": [
                    WAGE_REFERENCE.format(band["id"]) for band in table["bands"][start:]
                ],
                "bracket": list(TAIL_BRACKET),
                "iterations": TAIL_ITERATIONS,
            },
        }
    return {
        "schema_version": 1,
        "country": "nz",
        "generator": "tools/build_nz_transport_graph.py",
        "description": (
            "Effective TY2027 wage band edges in dollars for transport.quantile_map@2. "
            "Each edge is the wage table's TY2026 cut in cents times the selected "
            "profile's P1 factor over 100, computed exactly and rounded once to "
            "binary64. Band counts stay the TY2026 IRD facts the references pin: "
            "scaling the edges, not the mapped values, keeps one producer of "
            "person.employment_income (design 80, section 2). The generator's "
            "--check recomputes every edge from reference_intervals.json and "
            "reference_aging.json."
        ),
        "interval_table_id": WAGE_TABLE,
        "interval_table_sha256": _sha256_json(table),
        "profiles": profiles,
        "tails": tails,
        "tail_disclosure": (
            "R2C-9: the central tail fits grouped_pareto_mle@1 to the ten $50,000 "
            "bands from $500,000 plus the open top; VPT re-anchors at $300,000 over "
            "all fourteen $50,000 bands plus the top. The two-point closed form is a "
            "G8-x diagnostic and is not declared here."
        ),
    }


def validate_earnings_bands(document, intervals=None, aging=None):
    """Refuse any edge, factor or table identity the sources don't reproduce.

    Recomputes every profile's edges as cut_cents × P1 factor / 100 from the
    wage interval table and reference_aging.json, and compares the factor
    receipts and the table digest. Returns nothing; raises on the first
    difference, naming it.
    """
    expected = earnings_bands_document(intervals, aging)
    if document.get("interval_table_sha256") != expected["interval_table_sha256"]:
        raise ValueError("earnings_bands.json names a stale wage interval table")
    for profile, want in expected["profiles"].items():
        have = document.get("profiles", {}).get(profile)
        if have is None:
            raise ValueError(f"earnings_bands.json lacks profile {profile!r}")
        for field in ("factor_id", "operational_factor", "factor_receipt_sha256"):
            if have.get(field) != want[field]:
                raise ValueError(
                    f"earnings_bands.json profile {profile!r} has a stale {field}"
                )
        if have.get("map_bands") != want["map_bands"]:
            raise ValueError(
                f"earnings_bands.json profile {profile!r} edges differ from "
                "cut × factor"
            )
    if document.get("tails") != expected["tails"]:
        raise ValueError("earnings_bands.json tails differ from the declared anchors")


def earnings_nodes(population, prefix, profile="central", tail="central"):
    """The P1 wage map and its cents node, upstream of the person encoder."""
    return [
        node(
            f"{prefix}.earnings.map",
            "transport.quantile_map@2",
            population=population,
            inputs=[slice_("person", ["employment_income"])],
            outputs=[owned("person", "employment_income", "float64", rewrite=True)],
            params={
                "entity": "person",
                "column": "employment_income",
                "bands": select(
                    "earnings_bands", "json", "profiles", profile, "map_bands"
                ),
                "bands_sha256": select("earnings_bands", "sha256"),
                "interpolation": select("earnings_bands", "json", "tails", tail),
            },
            artifact_inputs=[edge("surface", "nz.facts.precal")],
        ),
        income_cents_node(
            f"{prefix}.earnings.cents",
            population,
            "person",
            "employment_income",
            WAGE_CENTS_OUTPUT,
            WAGE_UNIVERSE_OUTPUT,
            WAGE_MEASUREMENT_ID,
        ),
    ]


def rent_nodes(population, prefix):
    """The regional Census 2023 rent map (G8-x0 B), upstream of every rent reader.

    Ranks run within each household region, so Auckland's rents take
    Auckland's bands. The kernel keeps zero rent at zero and ranks positive
    rents only, so owners stay at zero.
    """
    return [
        node(
            f"{prefix}.rent.map",
            "transport.quantile_map@1",
            population=population,
            inputs=[slice_("household", ["rent", "household_region_code"])],
            outputs=[owned("household", "rent", "float64", rewrite=True)],
            params={
                "entity": "household",
                "column": "rent",
                "component_column": "household_region_code",
                "bands": select("rent_bands", "json", "map_bands"),
                "bands_sha256": select("rent_bands", "sha256"),
                "interpolation": select("rent_bands", "json", "interpolation"),
            },
            artifact_inputs=[edge("surface", "nz.facts.precal")],
        ),
    ]


MEASUREMENT_ID = "ird_taxable_income_ty2027_v1"
#: The IRD taxable-income tables nz.evidence.native_bands reports against: the
#: 237 published native bands, and the 12 coarse bands the fit targets.
NATIVE_INCOME_TABLE = "ird_taxable_income_national_ty2024"
COARSE_INCOME_TABLE = "ird_taxable_income_standin_ty2024"
MEASURE_OUTPUTS = {
    "measure": "ird_taxable_income_proxy_cents",
    "unit": "ird_taxable_income_proxy_nzd",
    "universe_status": "ird_taxable_income_proxy_universe_status",
}
#: Design 80, section 3: the stand-in's components, all int64 cents columns.
MARKET_COMPONENTS = (
    "employment_income_cents",
    "nonfarm_self_employment_income_cents",
    "farm_self_employment_income_cents",
    "interest_income_cents",
    "dividend_income_cents",
    "rental_income_cents",
)
TRANSFER_COMPONENTS = (
    "jobseeker_support_annual_gross_transfer_cents",
    "sole_parent_support_annual_gross_transfer_cents",
    "supported_living_payment_annual_gross_transfer_cents",
    "nz_super_annual_gross_transfer_cents",
)
TRANSFER_NZD_COLUMNS = (
    "jobseeker_support_annual_gross_transfer_nzd",
    "sole_parent_support_annual_gross_transfer_nzd",
    "supported_living_payment_annual_gross_transfer_nzd",
    "nz_super_annual_gross_transfer_nzd",
)
TAX_SCHEDULE_1_OUTPUT = "individual_income_tax_before_credits"


def measure_declaration(components):
    """C's measure.combine@1 declaration: R2C-10's floor 0 and scale 100."""
    return {
        "entity": "person",
        "components": [{"column": column, "sign": 1} for column in components],
        "add_backs": ["rental_income_cents"],
        "floor": 0,
        "scale": 100,
        "outputs": dict(MEASURE_OUTPUTS),
    }


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def income_measurements_document():
    """The stand-in measure, its VSI sibling and the published omission register."""
    measures = {}
    for name, components, description in (
        (
            "central",
            (*MARKET_COMPONENTS, *TRANSFER_COMPONENTS),
            "Design 80 section 3: P1-mapped wages, signed self-employment, "
            "interest, dividends, rental profit with losses added back "
            "(max(0, r)), and the annual gross JS, SPS, SLP and NZS transfers.",
        ),
        (
            "vsi",
            MARKET_COMPONENTS,
            "VSI stress test: the central measure without the four transfer "
            "addends, with the same flags, payments and entitlement rules.",
        ),
    ):
        declaration = measure_declaration(components)
        measures[name] = {
            "description": description,
            "declaration": declaration,
            "declaration_sha256": hashlib.sha256(
                _canonical(declaration).encode()
            ).hexdigest(),
        }
    unknown = "unknown"
    return {
        "schema_version": 1,
        "country": "nz",
        "generator": "tools/build_nz_transport_graph.py",
        "measurement_id": MEASUREMENT_ID,
        "description": (
            "The d1952 stand-in income measure: a person-level, annual, TY2027 "
            "NZD statistical measure computed by measure.combine@1 in integer "
            "cents. It is not IRD taxable income. Universe: included at x > 0, "
            "excluded at x <= 0, unresolved on any null component (R2C-14). The "
            "unit column is max(0, x)/100 (R2C-10)."
        ),
        "measures": measures,
        "identity_receipts": {
            "description": (
                "R2C-29: the exact identities transport.income_identity@1 checks "
                "on every record of the central measure in each run, in Python "
                "integers with its own arithmetic. It refuses at the first record "
                "where one fails and names the identity and the record. It also "
                "reports each add-back column's total, which follows from "
                "component_sum and carries no identity of its own."
            ),
            "identities": [
                {"id": identity, "statement": statement}
                for identity, statement in (
                    (
                        "component_sum",
                        "On each record with every component present, the measure "
                        "equals the sum of each component times its sign plus each "
                        "add-back column's max(0, -signed value). A record with any "
                        "null component carries a null measure.",
                    ),
                    (
                        "unit_rule",
                        "Each resolved record's unit equals max(floor, measure) / "
                        "scale as the correctly rounded float64, bit for bit. A "
                        "record with any null component carries a NaN unit.",
                    ),
                    (
                        "universe_partition",
                        "A record's universe status reads unresolved when any "
                        "component is null, included when the measure exceeds zero "
                        "and excluded otherwise.",
                    ),
                    (
                        "int64_range",
                        "Each resolved record's exact component sum fits in a "
                        "signed 64-bit integer.",
                    ),
                )
            ],
        },
        "omission_register": {
            "description": (
                "Items IRD taxable income contains that the stand-in omits. A size "
                "appears only where a repo resource or a cited public source gives "
                "one; design 80's percentages are the proposal's claims and carry "
                "no source here, so every size reads unknown. Unknown is not zero."
            ),
            "items": [
                {"item": item, "size": unknown, "reason": reason}
                for item, reason in (
                    (
                        "private_pension_income",
                        "The taxable share of private pensions is unknown.",
                    ),
                    ("realized_capital_gains", "NZ taxes few realised gains."),
                    (
                        "veterans_pension",
                        "Receipt is unsupported under H4 (receipt_contract.json); "
                        "the VP rows stay parked.",
                    ),
                    ("youth_and_young_parent_payment", "No program binding."),
                    ("acc_weekly_compensation", "No ACC producer."),
                    ("student_allowances", "No student-allowance producer."),
                    ("paid_parental_leave", "No PPL producer."),
                    ("trust_income", "No trust producer; may overlap other items."),
                    ("overseas_income", "No overseas-income producer."),
                    ("look_through_company_income", "No LTC producer."),
                    (
                        "partnership_and_maori_authority_allocations",
                        "No allocation producer.",
                    ),
                    ("taxable_property_disposals", "No disposal producer."),
                    (
                        "deductions_and_losses_beyond_those_netted",
                        "Only self-employment losses and the rental add-back are "
                        "netted.",
                    ),
                )
            ],
        },
        "review_triggers": {
            "description": (
                "R2C-3: VSI escalation triggers are review triggers, not gates. When "
                "one fires the hub writes a ruling before any release claim. No gate "
                "kind computes them yet, so G8-x reports them."
            ),
            "scenario": "VSI",
            "triggers": [
                {
                    "measure": "accommodation_supplement_recipients",
                    "relative_change_above": "0.10",
                },
                {
                    "measure": "accommodation_supplement_expenditure",
                    "relative_change_above": "0.10",
                },
                {
                    "measure": "central_weighted_positive_population_crossing_floor",
                    "share_above": "0.05",
                },
            ],
        },
        "diagnostics": {
            "wage_earner_count": {
                "ruling": "R2C-8",
                "status": "diagnostic only; G8-x reports it",
                "comparison": (
                    "the sum of the 235 IRD P1 wage counts against the model's "
                    "weighted persons with positive employment_income, before and "
                    "after the fit"
                ),
            }
        },
    }


def measure_components(measure="central"):
    """The declared measure's component columns, in declaration order."""
    return [
        row["column"]
        for row in income_measurements_document()["measures"][measure]["declaration"][
            "components"
        ]
    ]


def measure_params(measure="central"):
    """The declaration, its digest and the measurement id, as the stand-in binds them."""
    return {
        "measure": select(
            "income_measurements", "json", "measures", measure, "declaration"
        ),
        "measure_sha256": select(
            "income_measurements",
            "value",
            "measures",
            measure,
            "declaration_sha256",
        ),
        "measurement_id": MEASUREMENT_ID,
    }


def measurement_selection():
    """The id ``income_measurements`` defines, as a reader's ``measurement``.

    R2C-1's proof reads a producer's ``measurement_id`` as a literal string in
    the declared rows (``compose._measurement_declaration``) and refuses any
    other value, so the stand-in keeps the literal, and the declarations test
    pins it to this resource's id. A reader's ``measurement`` sits outside that
    proof, so the readers select the id and move with the resource.
    """
    return select("income_measurements", "value", "measurement_id")


def reader_params(measure="central"):
    """measure_params for a node that reads the measure, under ``measurement``.

    R2C-1's proof counts every node upstream of a calibration that declares
    ``measurement_id`` as that measurement's producer, so only the stand-in
    declares it.
    """
    params = measure_params(measure)
    return {
        "measure": params["measure"],
        "measure_sha256": params["measure_sha256"],
        "measurement": measurement_selection(),
    }


def standin_node(population, prefix, measure="central"):
    """nz.income.standin: C's measure.combine@1, the measurement's only producer."""
    return node(
        f"{prefix}.income.standin",
        "measure.combine@1",
        population=population,
        inputs=[slice_("person", measure_components(measure))],
        outputs=[
            owned("person", MEASURE_OUTPUTS["measure"], "Int64"),
            owned("person", MEASURE_OUTPUTS["unit"], "float64"),
            owned("person", MEASURE_OUTPUTS["universe_status"], "string"),
        ],
        params=measure_params(measure),
    )


def tax_schedule_1_node(population, prefix):
    """Evaluate Schedule 1 personal income tax on the stand-in income measure."""
    return node(
        f"{prefix}.tax.schedule_1",
        "simulate.counterfactual@1",
        population=population,
        sources=["rulespec_nz"],
        inputs=[slice_("person", [MEASURE_OUTPUTS["unit"]])],
        outputs=[owned("person", TAX_SCHEDULE_1_OUTPUT, "float64")],
        params={
            "engine_ref": {"binding": "income_tax_schedule_1", "field": "engine_ref"},
            "period": {"binding": "income_tax_schedule_1", "field": "period"},
            "variables": [TAX_SCHEDULE_1_OUTPUT],
            "input_overrides": _canonical(
                [
                    {
                        "entity": "person",
                        "column": "taxable_income",
                        "source_entity": "person",
                        "source_column": MEASURE_OUTPUTS["unit"],
                    }
                ]
            ),
            "output_coefficients": _canonical(
                [
                    {
                        "variable": TAX_SCHEDULE_1_OUTPUT,
                        "coefficient": 1,
                        "entity": "person",
                        "column": TAX_SCHEDULE_1_OUTPUT,
                    }
                ]
            ),
        },
    )


IETC = "independent_earner_tax_credit"
AFTER_IETC = target_refs.IRD_STANDIN_TAX_MEASURE
WEP = "winter_energy_payment_amount_per_winter_period"
BEST_START = "best_start_tax_credit"
# Frame flattens columns across entities, so the aggregate has a distinct name.
FAMILY_BEST_START = "family_best_start_tax_credit"
WFF_TOTAL = "wff_total_entitlement_nzd"
WFF_CREDITS = {
    "ftc": "family_tax_credit_after_abatement",
    "iwtc": "in_work_or_child_tax_credit_after_abatement",
    "bstc": FAMILY_BEST_START,
    "mftc": "minimum_family_tax_credit",
    "wff": WFF_TOTAL,
}
# Published WFF take-up parameters for non-benefit families:
# - McLeod & Wilson (2022) [M5] find 75-85% WFF take-up among non-benefit
#   families (80% midpoint) and ~100% among MSD main-benefit recipients
#   (~87% overall).
# - MSD's Best Start evaluation finds ~97% take-up for Best Start.
WFF_NON_BENEFIT_CORE_TAKE_UP = 0.80
WFF_NON_BENEFIT_BEST_START_TAKE_UP = 0.97
WFF_PAID_CREDITS = {
    "ftc": "family_tax_credit_paid",
    "iwtc": "in_work_tax_credit_paid",
    "bstc": "best_start_tax_credit_paid",
    "mftc": "minimum_family_tax_credit_paid",
}
WFF_PAID_TARGET_COLUMNS = (
    WFF_PAID_CREDITS["ftc"],
    WFF_PAID_CREDITS["iwtc"],
    WFF_PAID_CREDITS["bstc"],
)
AS_BINDING = "accommodation_supplement"
AS_PAYMENT = "accommodation_supplement_rounded_weekly_payment"
AS_JUDGMENT = "accommodation_supplement_non_rate_entitlement_requirements"
# Published Accommodation Supplement take-up parameters (MSD 2022 NZ Income
# Support Survey, Findings Pack 7 [M6], pp. 14-15):
# - Overall self-reported take-up among potentially eligible families is 43.9%.
# - MSD main-benefit families: self-reported receipt ~74% (95% CI ~64-84%);
#   0.85 sits at the upper CI accounting for survey under-reporting of AS paid
#   bundled with a main benefit (Pack 7 p. 13).
# - Non-main-benefit families (working-age non-beneficiaries and
#   superannuitants): 0.26 matches Pack 7 p. 15 (~26%, 95% CI ~21-32%), and
#   prevents over-assigning AS to superannuitants in the absence of the
#   unmodelled Schedule 5 superannuitant income cutoff.
AS_MAIN_BENEFIT_TAKE_UP = 0.85
AS_NON_MAIN_BENEFIT_TAKE_UP = 0.26
AS_PAID_TARGET_COLUMNS = (
    "accommodation_supplement_paid_indicator",
    "accommodation_supplement_paid_annual",
)
_AS_BRIDGE_COLUMN_RENAMES = {
    "accommodation_supplement_bridge_has_dependent_child": "as_precal_has_dependent_child",
    "accommodation_supplement_bridge_single_without_dependent_child": "as_precal_single_without_dependent_child",
    "accommodation_supplement_bridge_single_non_superannuitant": "as_precal_single_non_superannuitant",
    "accommodation_supplement_bridge_partnered_non_superannuitant": "as_precal_partnered_non_superannuitant",
    "accommodation_supplement_bridge_single_superannuitant": "as_precal_single_superannuitant",
    "accommodation_supplement_bridge_partnered_superannuitant": "as_precal_partnered_superannuitant",
    "accommodation_supplement_bridge_sole_parent_gross_rate": "as_precal_sole_parent_gross_rate",
}


def group_columns(id, population, person, family, columns):
    """Declare the ordered inputs to a rules call or classifications of its outputs."""
    return node(
        id,
        "transport.group_columns@1",
        population=population,
        inputs=[slice_("person", person), slice_("family", family)],
        outputs=[owned(entity, name, dtype) for entity, name, dtype, _ in columns],
        params={
            "group": "family",
            "declaration": _canonical(
                {
                    "columns": [
                        {"entity": entity, "column": name, "expression": expression}
                        for entity, name, _, expression in columns
                    ]
                }
            ),
        },
    )


def col(name):
    return ["column", name]


def wff_prep(population, prefix):
    """Annual family income and eligibility proxies from the assigned receipts."""
    main_benefits = [f"receives_{program}" for program in target_refs.PROGRAMS]
    children = col("n_dependent_children")
    has_children = col("has_dependent_children")
    adult = col("is_family_adult")
    # Per IRD guidance, working NZ Super recipients may receive IWTC and MFTC;
    # only main-benefit receipt excludes a family here (Student Allowance is
    # unmodelled).
    no_benefit = ["eq", col("family_has_main_benefit"), False]
    hours = col("family_full_time_hours")
    income = col(target_refs.WFF_INCOME_COLUMN)
    full_time = col("minimum_family_full_time_earner")
    return group_columns(
        f"{prefix}.wff.prep",
        population,
        [
            MEASURE_OUTPUTS["unit"],
            TAX_SCHEDULE_1_OUTPUT,
            "age",
            "family_role",
            "usual_weekly_hours",
            "acc_earnings_for_earners_levy",
            "take_up_seed",
            *main_benefits,
        ],
        ["n_dependent_children", "is_sole_parent", "is_partnered"],
        [
            (
                "person",
                "wff_head_take_up_seed",
                "float64",
                [
                    "where",
                    ["eq", col("family_role"), UnitRole.HEAD.value],
                    col("take_up_seed"),
                    0.0,
                ],
            ),
            (
                "family",
                "family_take_up_seed",
                "float64",
                ["sum", "wff_head_take_up_seed"],
            ),
            (
                "person",
                "receives_any_main_benefit",
                "bool",
                ["or", *map(col, main_benefits)],
            ),
            (
                "person",
                "is_family_adult",
                "bool",
                [
                    "or",
                    ["eq", col("family_role"), UnitRole.HEAD.value],
                    ["eq", col("family_role"), UnitRole.PARTNER.value],
                ],
            ),
            *(
                ("person", name, "float64", ["where", adult, col(source), 0.0])
                for name, source in (
                    ("wff_adult_income", MEASURE_OUTPUTS["unit"]),
                    ("wff_adult_hours", "usual_weekly_hours"),
                    ("wff_adult_tax", TAX_SCHEDULE_1_OUTPUT),
                )
            ),
            (
                "person",
                "wff_adult_has_earnings",
                "bool",
                ["and", adult, ["gt", col("acc_earnings_for_earners_levy"), 0]],
            ),
            (
                "person",
                "wff_adult_has_main_benefit",
                "bool",
                ["and", adult, col("receives_any_main_benefit")],
            ),
            (
                "family",
                target_refs.WFF_INCOME_COLUMN,
                "float64",
                ["sum", "wff_adult_income"],
            ),
            (
                "family",
                "family_has_main_benefit",
                "bool",
                ["max", "wff_adult_has_main_benefit"],
            ),
            (
                "family",
                "family_has_earnings",
                "bool",
                ["max", "wff_adult_has_earnings"],
            ),
            (
                "family",
                "family_full_time_hours",
                "float64",
                ["sum", "wff_adult_hours"],
            ),
            (
                "family",
                "family_income_tax_before_credits",
                "float64",
                ["sum", "wff_adult_tax"],
            ),
            ("family", "has_dependent_children", "bool", ["ge", children, 1]),
            (
                "family",
                "family_tax_credit_eldest_dependent_child_care_units",
                "int64",
                ["where", has_children, 1, 0],
            ),
            (
                "family",
                "family_tax_credit_subsequent_dependent_child_care_units",
                "int64",
                ["where", has_children, ["subtract", children, 1], 0],
            ),
            (
                "family",
                "entitled_to_in_work_tax_credit",
                "bool",
                ["and", has_children, col("family_has_earnings"), no_benefit],
            ),
            (
                "family",
                "wff_family_scheme_income_for_relationship_period",
                "float64",
                income,
            ),
            (
                "family",
                "minimum_family_full_time_earner",
                "bool",
                [
                    "and",
                    has_children,
                    no_benefit,
                    [
                        "or",
                        ["and", col("is_sole_parent"), ["ge", hours, 20]],
                        ["and", col("is_partnered"), ["ge", hours, 30]],
                    ],
                ],
            ),
            (
                "family",
                "minimum_family_full_time_earner_weeks",
                "int64",
                ["where", full_time, 52, 0],
            ),
            (
                "family",
                "minimum_family_tax_credit_weekly_periods",
                "int64",
                col("minimum_family_full_time_earner_weeks"),
            ),
            (
                "family",
                "minimum_family_scheme_income_attributable_to_full_time_weeks",
                "float64",
                ["where", full_time, income, 0],
            ),
            (
                "family",
                "minimum_family_adjusted_income_tax_liability",
                "float64",
                col("family_income_tax_before_credits"),
            ),
            ("person", "is_best_start_child", "bool", ["le", col("age"), 2]),
            ("person", "best_start_entitlement_days", "int64", 365),
            ("person", "best_start_child_care_fraction", "float64", 1.0),
            (
                "person",
                "best_start_family_scheme_income_for_relationship_period",
                "float64",
                ["broadcast", target_refs.WFF_INCOME_COLUMN],
            ),
            ("person", "best_start_abatement_days", "int64", 365),
        ],
    )


def wff_flags(population, prefix):
    """Apply deterministic WFF take-up, derive paid amounts, and flag receipt."""
    columns = [
        (
            "family",
            "claims_wff_core",
            "bool",
            [
                "or",
                col("family_has_main_benefit"),
                ["gt", WFF_NON_BENEFIT_CORE_TAKE_UP, col("family_take_up_seed")],
            ],
        ),
        (
            "family",
            "claims_wff_best_start",
            "bool",
            [
                "or",
                col("family_has_main_benefit"),
                [
                    "gt",
                    WFF_NON_BENEFIT_BEST_START_TAKE_UP,
                    col("family_take_up_seed"),
                ],
            ],
        ),
        (
            "family",
            WFF_PAID_CREDITS["ftc"],
            "float64",
            ["where", col("claims_wff_core"), col(WFF_CREDITS["ftc"]), 0.0],
        ),
        (
            "family",
            WFF_PAID_CREDITS["iwtc"],
            "float64",
            ["where", col("claims_wff_core"), col(WFF_CREDITS["iwtc"]), 0.0],
        ),
        (
            "family",
            WFF_PAID_CREDITS["bstc"],
            "float64",
            ["where", col("claims_wff_best_start"), col(WFF_CREDITS["bstc"]), 0.0],
        ),
        (
            "family",
            WFF_PAID_CREDITS["mftc"],
            "float64",
            ["where", col("claims_wff_core"), col(WFF_CREDITS["mftc"]), 0.0],
        ),
        *(
            ("family", f"receives_{credit}", "bool", ["gt", col(paid), 0])
            for credit, paid in WFF_PAID_CREDITS.items()
        ),
        (
            "family",
            "receives_wff",
            "bool",
            ["or", *(col(f"receives_{credit}") for credit in WFF_PAID_CREDITS)],
        ),
        (
            "person",
            "wff_supported_child",
            "bool",
            [
                "and",
                ["eq", col("family_role"), UnitRole.DEPENDENT_CHILD.value],
                ["broadcast", "receives_wff"],
            ],
        ),
    ]
    for name, (source, lower, upper) in target_refs.wff_child_filters().items():
        bounds = []
        if lower is not None:
            bounds.append(["gt", col(source), lower])
        if upper is not None:
            bounds.append(["le", col(source), upper])
        columns.append(
            (
                "family",
                name,
                "bool",
                bounds[0] if len(bounds) == 1 else ["and", *bounds],
            )
        )
    return group_columns(
        f"{prefix}.wff.flags",
        population,
        ["family_role"],
        [
            *(WFF_CREDITS[credit] for credit in WFF_PAID_CREDITS),
            "family_has_main_benefit",
            "family_take_up_seed",
            "n_dependent_children",
        ],
        columns,
    )


def component(binding, variables, overrides):
    return {
        "engine_ref": {"binding": binding, "field": "engine_ref"},
        "period": {"binding": binding, "field": "period"},
        "variables": variables,
        "input_overrides": overrides,
    }


def override(column, source, entity="person"):
    return {
        "entity": "person",
        "column": column,
        "source_entity": entity,
        "source_column": source,
    }


def counterfactual(id, population, primary, inputs, terms):
    outputs = dict.fromkeys((term["entity"], term["column"]) for term in terms)
    return node(
        id,
        "simulate.counterfactual@1",
        population=population,
        sources=["rulespec_nz"],
        inputs=inputs,
        outputs=[owned(entity, column, "float64") for entity, column in outputs],
        params={
            **primary,
            "output_coefficients": terms,
        },
    )


def term(entity, variable, column=None, coefficient=1, **kwargs):
    return {
        "variable": variable,
        "coefficient": coefficient,
        "entity": entity,
        "column": column or variable,
        **kwargs,
    }


def source_term(entity, source, column):
    return {
        "source_entity": entity,
        "source_column": source,
        "entity": entity,
        "column": column,
        "coefficient": 1,
    }


def wff_nodes(population, prefix, bindings):
    path = bindings["family_tax_credits"]["rulespec_path"]
    yield node(
        f"{prefix}.wff.encode",
        "concepts.encode_groups@1",
        population=population,
        inputs=raw_slices(),
        outputs=encoder_outputs([path], "Family"),
        params={
            **document("mapping", "concept_mapping"),
            **document("closure", "axiom_input_closure"),
            **document("unit_rule", "benefit_unit_rule"),
            "engine_entity": "Family",
            "rulespec_paths": [path],
        },
    )
    yield wff_prep(population, prefix)
    child = "family_tax_credits_best_start"
    yield counterfactual(
        f"{prefix}.wff.best_start",
        population,
        component(child, [BEST_START], []),
        [slice_("person", ["is_best_start_child", *closure_inputs(child, "Child")])],
        [
            term("person", BEST_START),
            term("family", BEST_START, FAMILY_BEST_START, aggregation="sum"),
        ],
    )
    # Reg 17 continues to request only the prescribed amount on the AS branch.
    family = "family_tax_credits"
    abating = "abating_wff_tax_credit"
    variables = [WFF_CREDITS["ftc"], WFF_CREDITS["iwtc"], abating, WFF_CREDITS["mftc"]]
    yield counterfactual(
        f"{prefix}.wff.calc",
        population,
        component(family, variables, []),
        [
            slice_("person", ["age"]),
            slice_("family", [*closure_inputs(family, "Family"), FAMILY_BEST_START]),
        ],
        [
            *(term("family", variable) for variable in variables),
            term("family", abating, WFF_TOTAL),
            term("family", WFF_CREDITS["mftc"], WFF_TOTAL),
            source_term("family", FAMILY_BEST_START, WFF_TOTAL),
        ],
    )
    yield wff_flags(population, prefix)


def credit_and_winter_nodes(population, prefix):
    """Use WFF in the IETC status test and pay at most one couple winter rate."""
    receipts = ["receives_any_main_benefit", "receives_nz_super"]
    income = MEASURE_OUTPUTS["unit"]
    credits = "individual_credits"
    ietc = component(
        credits,
        [IETC],
        [
            override(f"{IETC}_net_income", income),
            override(f"{IETC}_receives_main_benefit", receipts[0]),
            override(f"{IETC}_receives_new_zealand_superannuation", receipts[1]),
            override(
                f"{IETC}_entitled_to_or_receives_wff_tax_credit",
                "receives_wff",
                "family",
            ),
            override(
                f"{IETC}_partner_entitled_to_and_receives_wff_tax_credit",
                "receives_wff",
                "family",
            ),
        ],
    )
    defaults = set(closure_inputs(credits, "Person")) - {
        row["column"] for row in ietc["input_overrides"]
    }
    yield counterfactual(
        f"{prefix}.tax.after_ietc",
        population,
        ietc,
        [
            slice_(
                "person", [income, TAX_SCHEDULE_1_OUTPUT, *receipts, *sorted(defaults)]
            ),
            slice_("family", ["receives_wff"]),
        ],
        [
            term("person", IETC),
            source_term("person", TAX_SCHEDULE_1_OUTPUT, AFTER_IETC),
            term("person", IETC, AFTER_IETC, -1),
        ],
    )

    yield group_columns(
        f"{prefix}.wep.prep",
        population,
        ["family_role", "is_family_adult", *receipts],
        ["is_partnered", "is_single", "has_dependent_children"],
        [
            (
                "person",
                "qualifying_benefit_payable",
                "bool",
                ["or", *map(col, receipts)],
            ),
            (
                "person",
                "qualifying_wep_head",
                "bool",
                [
                    "and",
                    ["eq", col("family_role"), UnitRole.HEAD.value],
                    col("qualifying_benefit_payable"),
                ],
            ),
            (
                "family",
                "head_qualifies_for_wep",
                "bool",
                ["max", "qualifying_wep_head"],
            ),
            (
                "person",
                "partner_already_paid",
                "bool",
                [
                    "and",
                    ["eq", col("family_role"), UnitRole.PARTNER.value],
                    ["broadcast", "head_qualifies_for_wep"],
                ],
            ),
            (
                "person",
                "wep_single_rate",
                "bool",
                [
                    "or",
                    ["broadcast", "is_single"],
                    ["eq", col("is_family_adult"), False],
                ],
            ),
            (
                "person",
                "wep_has_dependent_children",
                "bool",
                [
                    "and",
                    ["broadcast", "has_dependent_children"],
                    col("is_family_adult"),
                ],
            ),
        ],
    )
    winter = "winter_energy_payment"
    overrides = [
        override(f"{winter}_receiving_main_benefit", receipts[0]),
        override(f"{winter}_receiving_new_zealand_superannuation", receipts[1]),
        override(f"{winter}_qualifying_benefit_payable", "qualifying_benefit_payable"),
        override(
            f"{winter}_partnered_rate_and_partner_determined_entitled",
            "partner_already_paid",
        ),
        override(f"{winter}_single", "wep_single_rate"),
        override(f"{winter}_has_dependent_children", "wep_has_dependent_children"),
    ]
    defaults = set(closure_inputs(winter, "Person")) - {
        row["column"] for row in overrides
    }
    yield counterfactual(
        f"{prefix}.wep.calc",
        population,
        component(winter, [WEP], overrides),
        [
            slice_(
                "person",
                [
                    *receipts,
                    "qualifying_benefit_payable",
                    "partner_already_paid",
                    "wep_single_rate",
                    "wep_has_dependent_children",
                    *sorted(defaults),
                ],
            ),
        ],
        [term("person", WEP)],
    )


def _as_bridge_unit(attribute):
    entity, _, column = attribute.partition(".")
    return entity, _AS_BRIDGE_COLUMN_RENAMES.get(column, column)


def _as_bridge_mask(row):
    entity, column = _as_bridge_unit(row["unit_attribute"])
    return {"entity": entity, "column": column, "equals": row["equals"]}


def _as_bridge_overrides(rows, entity="person"):
    result = []
    for row in rows:
        item = {"entity": entity, "column": row["variable"]}
        if "unit_attribute" in row:
            source_entity, column = _as_bridge_unit(row["unit_attribute"])
            item.update(source_entity=source_entity, source_column=column)
        else:
            item["value"] = row["value"]
        if "mask" in row:
            item["mask"] = _as_bridge_mask(row["mask"])
        result.append(item)
    return result


def _as_bridge_term(row, target, primary, bindings):
    if "source" in row:
        entity, column = _as_bridge_unit(row["source"])
        return {
            "source_entity": entity,
            "source_column": column,
            "coefficient": float(Fraction(row["coefficient"]))
            if isinstance(row["coefficient"], str)
            else row["coefficient"],
            "entity": "family",
            "column": target,
        }
    item = {
        "variable": row["variable"],
        "coefficient": float(Fraction(row["coefficient"]))
        if isinstance(row["coefficient"], str)
        else row["coefficient"],
        "entity": "family",
        "column": target,
    }
    if row["binding"] != primary:
        item["engine_ref"] = {"binding": row["binding"], "field": "engine_ref"}
    if bindings[row["binding"]]["entity"] == "person":
        item["aggregation"] = row["aggregation"]
    if "mask" in row:
        item["mask"] = _as_bridge_mask(row["mask"])
    return item


def as_precal_nodes(population, prefix, bindings):
    """Evaluate central Accommodation Supplement + beneficiary-stratified take-up upstream of calibration."""
    bridge = read("as_rate_bridge")
    rate_inputs = closure_inputs("main_benefits_rates", "Person")
    super_inputs = closure_inputs("nz_super", "Person")
    as_encoded_inputs = [
        entry["input"]
        for entry in read("axiom_input_closure")["entries"]
        if entry["rulespec_path"] == bindings[AS_BINDING]["rulespec_path"]
        and entry.get("encoded_by") != "graph_node"
    ]
    yield as_encoder(population, f"{prefix}.as")
    yield group_columns(
        f"{prefix}.as.prep",
        population,
        ["receives_nz_super"],
        ["n_dependent_children", "is_single", "is_partnered"],
        [
            (
                "family",
                "family_has_nz_super",
                "bool",
                ["max", "receives_nz_super"],
            ),
            (
                "family",
                "as_precal_has_dependent_child",
                "bool",
                ["ge", col("n_dependent_children"), 1],
            ),
            (
                "family",
                "as_precal_single_without_dependent_child",
                "bool",
                ["and", col("is_single"), ["eq", col("n_dependent_children"), 0]],
            ),
            (
                "family",
                "as_precal_single_non_superannuitant",
                "bool",
                [
                    "and",
                    ["eq", col("is_partnered"), False],
                    ["eq", col("family_has_nz_super"), False],
                ],
            ),
            (
                "family",
                "as_precal_partnered_non_superannuitant",
                "bool",
                [
                    "and",
                    col("is_partnered"),
                    ["eq", col("family_has_nz_super"), False],
                ],
            ),
            (
                "family",
                "as_precal_single_superannuitant",
                "bool",
                ["and", ["eq", col("is_partnered"), False], col("family_has_nz_super")],
            ),
            (
                "family",
                "as_precal_partnered_superannuitant",
                "bool",
                ["and", col("is_partnered"), col("family_has_nz_super")],
            ),
        ],
    )

    bridge_family_base = [
        "n_dependent_children",
        "is_partnered",
        "is_single",
        "is_sole_parent",
        "youngest_dependent_child_age",
        "as_precal_has_dependent_child",
        "as_precal_single_without_dependent_child",
    ]
    reg18 = bridge["outputs"][1]
    gross = reg18["gross_rate"]
    gross_column = _AS_BRIDGE_COLUMN_RENAMES[gross["column"]]
    gross_term = {
        "variable": gross["variable"],
        "coefficient": gross["coefficient"],
        "entity": "family",
        "column": gross_column,
        "aggregation": gross["aggregation"],
        "mask": _as_bridge_mask(gross["mask"]),
    }
    yield node(
        f"{prefix}.as.sole_parent_gross_rate",
        gross["kernel"],
        population=population,
        sources=["rulespec_nz"],
        inputs=[slice_("person", rate_inputs), slice_("family", bridge_family_base)],
        outputs=[owned("family", gross_column, "float64")],
        params={
            **component(
                gross["binding"],
                [gross["variable"]],
                _as_bridge_overrides(gross["input_overrides"]),
            ),
            "output_coefficients": [gross_term],
            "resource_sha256": select("as_rate_bridge", "sha256"),
        },
    )

    solve = reg18["solve"]
    cutout_column = "as_precal_cutout_weekly_amount"
    solve_terms = [
        _as_bridge_term(row, cutout_column, solve["binding"], bindings)
        for row in solve["terms"]
    ]
    yield node(
        f"{prefix}.as.cutout",
        reg18["kernel"],
        population=population,
        sources=["rulespec_nz"],
        inputs=[
            slice_("person", rate_inputs),
            slice_("family", [*bridge_family_base, gross_column]),
        ],
        outputs=[owned("family", cutout_column, "float64")],
        params={
            "engine_ref": {"binding": solve["binding"], "field": "engine_ref"},
            "period": {"binding": solve["binding"], "field": "period"},
            "variables": list(
                dict.fromkeys(
                    row["variable"]
                    for row in solve_terms
                    if "variable" in row and "engine_ref" not in row
                )
            ),
            "input_overrides": _canonical(
                _as_bridge_overrides(solve["input_overrides"])
            ),
            "output_coefficients": _canonical(solve_terms),
            "solve_input": _canonical(solve["solve_input"]),
            "bracket": solve["bracket"],
            "tolerance": solve["tolerance"],
            "iterations": solve["iterations"],
            "resource_sha256": select("as_rate_bridge", "sha256"),
        },
    )

    # Statutory reg 17(2)(b)-(e) base rate (includes NZ Super before tax for
    # superannuitant units so calibrated AS reflects NZ's ~50k superannuitant
    # recipients alongside main beneficiaries and working non-beneficiaries).
    reg17 = bridge["outputs"][0]
    s5_decl = bridge["superannuitant_units"]["s5_base_rate"]
    base_column = "as_precal_base_rate_weekly_amount"
    s5_components = []
    for comp in s5_decl["components"]:
        comp_name = comp["binding"]
        s5_components.append(
            component(
                comp_name,
                list(
                    dict.fromkeys(
                        row["variable"]
                        for row in s5_decl["terms"]
                        if row["binding"] == comp_name
                    )
                ),
                _as_bridge_overrides(
                    comp["input_overrides"], bindings[comp_name]["entity"]
                ),
            )
        )
    s5_terms = [
        _as_bridge_term(row, base_column, s5_decl["primary_binding"], bindings)
        for row in s5_decl["terms"]
    ]
    s5_masks = [
        "as_precal_single_non_superannuitant",
        "as_precal_partnered_non_superannuitant",
        "as_precal_single_superannuitant",
        "as_precal_partnered_superannuitant",
    ]
    yield node(
        f"{prefix}.as.base_rate",
        s5_decl["kernel"],
        population=population,
        sources=["rulespec_nz"],
        inputs=[
            slice_("person", [*rate_inputs, *super_inputs]),
            slice_("family", [*bridge_family_base, *s5_masks]),
        ],
        outputs=[owned("family", base_column, "float64")],
        params={
            **component(
                s5_decl["primary_binding"],
                list(
                    dict.fromkeys(
                        row["variable"]
                        for row in s5_terms
                        if "variable" in row and "engine_ref" not in row
                    )
                ),
                _as_bridge_overrides(reg17["input_overrides"]),
            ),
            "components": s5_components,
            "output_coefficients": s5_terms,
            "resource_sha256": select("as_rate_bridge", "sha256"),
        },
    )

    as_calc_overrides = [
        {
            "entity": "family",
            "column": "accommodation_supplement_base_rate_weekly_amount",
            "source_entity": "family",
            "source_column": base_column,
        },
        {
            "entity": "family",
            "column": "accommodation_supplement_non_beneficiary_income_cutout_weekly_amount",
            "source_entity": "family",
            "source_column": cutout_column,
        },
    ]
    yield counterfactual(
        f"{prefix}.as.calc",
        population,
        component(AS_BINDING, [AS_PAYMENT, AS_JUDGMENT], as_calc_overrides),
        [
            slice_("person", ["age"]),
            slice_("family", [*as_encoded_inputs, base_column, cutout_column]),
        ],
        [
            term("family", AS_PAYMENT, "as_precal_rounded_weekly_payment", 1),
            term("family", AS_PAYMENT, "as_precal_rounded_annual_payment", 52),
            term("family", AS_JUDGMENT, "as_precal_entitlement_requirements", 1),
        ],
    )

    yield group_columns(
        f"{prefix}.as.flags",
        population,
        ["age"],
        [
            "as_precal_rounded_weekly_payment",
            "as_precal_rounded_annual_payment",
            "as_precal_entitlement_requirements",
            "family_has_main_benefit",
            "family_take_up_seed",
        ],
        [
            (
                "family",
                "as_precal_positive_entitlement",
                "bool",
                [
                    "and",
                    ["gt", col("as_precal_rounded_weekly_payment"), 0],
                    ["eq", col("as_precal_entitlement_requirements"), 1.0],
                ],
            ),
            (
                "family",
                "accommodation_supplement_entitled_precal_weekly",
                "float64",
                [
                    "where",
                    col("as_precal_positive_entitlement"),
                    col("as_precal_rounded_weekly_payment"),
                    0.0,
                ],
            ),
            (
                "family",
                "claims_accommodation_supplement",
                "bool",
                [
                    "or",
                    [
                        "and",
                        col("family_has_main_benefit"),
                        ["gt", AS_MAIN_BENEFIT_TAKE_UP, col("family_take_up_seed")],
                    ],
                    [
                        "and",
                        ["eq", col("family_has_main_benefit"), False],
                        [
                            "gt",
                            AS_NON_MAIN_BENEFIT_TAKE_UP,
                            col("family_take_up_seed"),
                        ],
                    ],
                ],
            ),
            (
                "family",
                "accommodation_supplement_paid_weekly",
                "float64",
                [
                    "where",
                    col("claims_accommodation_supplement"),
                    col("accommodation_supplement_entitled_precal_weekly"),
                    0.0,
                ],
            ),
            (
                "family",
                "accommodation_supplement_paid_annual",
                "float64",
                [
                    "where",
                    [
                        "and",
                        col("as_precal_positive_entitlement"),
                        col("claims_accommodation_supplement"),
                    ],
                    col("as_precal_rounded_annual_payment"),
                    0.0,
                ],
            ),
            (
                "family",
                "accommodation_supplement_paid_indicator",
                "float64",
                [
                    "where",
                    ["gt", col("accommodation_supplement_paid_weekly"), 0.0],
                    1.0,
                    0.0,
                ],
            ),
        ],
    )


def calibration_nodes(
    population="nz.central",
    prefix="nz",
    money_resource="money_normalization",
    earnings_profile="central",
    earnings_tail="central",
    measure="central",
    exposure=None,
):
    """Build one complete money/engine/receipt/calibration branch."""
    resources = read("money_normalization")
    normalized = resources["columns"]
    central = read("scenarios")["central_knobs"]
    bindings = {row["id"]: row for row in read("axiom_rules_bindings")["bindings"]}
    paths = [
        bindings[name]["rulespec_path"]
        for name in (
            "main_benefits_entitlement",
            "main_benefits_rates",
            "nz_super",
            "individual_credits",
            "acc_earners_levy",
            "winter_energy_payment",
        )
    ]
    rows = [
        node(
            f"{prefix}.money.normalize",
            "money.normalize@1",
            population=population,
            sources=["nz_chronicle_facts"],
            inputs=[slice_(entity, names) for entity, names in normalized.items()],
            outputs=[
                owned(entity, column, "float64", rewrite=True)
                for entity, names in normalized.items()
                for column in names
            ]
            + [
                owned(entity, f"{column}{resources['cents_suffix']}", "int64")
                for entity, names in normalized.items()
                for column in names
            ],
            params={
                **document("declaration", money_resource),
                **document("factor_context", "reference_aging"),
                "profile_selection": json.dumps(
                    central, sort_keys=True, separators=(",", ":")
                ),
            },
        ),
        *earnings_nodes(population, prefix, earnings_profile, earnings_tail),
        *rent_nodes(population, prefix),
        node(
            f"{prefix}.encode.person",
            "concepts.encode@1",
            population=population,
            inputs=raw_slices()[:2],
            outputs=encoder_outputs(paths, "Person"),
            params={
                **document("mapping", "concept_mapping"),
                **document("closure", "axiom_input_closure"),
                "rulespec_paths": paths,
            },
        ),
    ]
    for suffix, binding in (
        ("benefits.entitlement", "main_benefits_entitlement"),
        ("benefits.super", "nz_super"),
        ("acc.earners_levy", "acc_earners_levy"),
    ):
        variables = bindings[binding]["variables"]
        rows.append(
            node(
                f"{prefix}.{suffix}",
                "simulate.rules_by_ref@1",
                population=population,
                sources=["rulespec_nz"],
                rules_binding=binding,
                inputs=[slice_("person", closure_inputs(binding, "Person"))],
                outputs=[
                    owned(
                        "person",
                        column,
                        "int64" if column.startswith("entitled_") else "float64",
                    )
                    for column in variables
                ],
                params={"variables": variables},
            )
        )
    gross = copy.deepcopy(read("benefit_gross_up")["nodes"])
    for row in gross:
        row["id"] = row["id"].replace("nz.", f"{prefix}.", 1)
        row["population"] = population
    rows.extend(gross[:-1])
    receipt = read("receipt_contract")["receipts"]
    receipt_inputs = [receipt["seed_column"], "age"]
    for program in receipt["programs"]:
        receipt_inputs.extend(program["judgment_columns"])
        receipt_inputs.append(program["payment_column"])
    rows.append(
        node(
            f"{prefix}.takeup.assign",
            "takeup.assign@1",
            population=population,
            inputs=[
                slice_(
                    entity, [*names, *(receipt_inputs if entity == "person" else [])]
                )
                for entity, names in read("calibration_bindings")[
                    "required_inputs"
                ].items()
            ],
            outputs=[
                owned("person", program["output"], "bool")
                for program in receipt["programs"]
            ],
            params={
                "receipt_contract": select("receipt_contract", "json", "receipts"),
                "receipt_contract_sha256": select("receipt_contract", "sha256"),
            },
            artifact_inputs=[edge("surface", "nz.facts.precal")],
        )
    )
    annual = gross[-1]
    if exposure is not None:
        # R2C-7: the knob is a number; the kernel reads exact decimal text.
        declaration = json.loads(annual["params"]["declaration"])
        declaration["exposure"]["central"] = str(Decimal(repr(exposure)))
        annual["params"]["declaration"] = _canonical(declaration)
    rows.append(annual)
    rows.append(standin_node(population, prefix, measure))
    rows.append(tax_schedule_1_node(population, prefix))
    rows.extend(wff_nodes(population, prefix, bindings))
    rows.extend(credit_and_winter_nodes(population, prefix))
    rows.extend(as_precal_nodes(population, prefix, bindings))
    prep = read("calibration_bindings")
    required = {
        entity: list(names) for entity, names in prep["required_inputs"].items()
    }
    for program in receipt["programs"]:
        required["person"].append(program["output"])
    outputs = [
        owned(
            entry["entity"],
            entry["name"],
            "int64"
            if "constant" in entry or entry in prep.get("roster_counts", ())
            else "bool",
        )
        for entry in [*prep["columns"], *prep.get("roster_counts", ())]
    ]
    for entry in prep.get("census_family_counts", ()):
        for column_name in entry["outputs"].values():
            outputs.append(owned(entry["entity"], column_name, "int64"))
    # Preparation and the problem must see the same measured interval inputs.
    # These are downstream of receipt assignment, unlike required_inputs.
    interval_ids = {
        entry[key]["table"]
        for entry in prep["columns"]
        for key in ("interval", "interval_bands")
        if key in entry
    }
    interval_inputs = [
        (table["entity"], [table["income_column"], table["universe_column"]])
        for table in read("reference_intervals")["tables"]
        if table["id"] in interval_ids
    ]
    for entity, columns in interval_inputs:
        required[entity].extend(columns)
    rows.append(
        node(
            f"{prefix}.targets.prepare",
            "calibration.prepare@1",
            population=population,
            inputs=[slice_(entity, names) for entity, names in required.items()],
            outputs=outputs,
            params={
                "bindings": select("calibration_bindings"),
                **document("references", "target_references"),
            },
        )
    )
    rows.append(
        node(
            f"{prefix}.targets.compile",
            "targets.compile@1",
            population=population,
            sources=["nz_chronicle_facts"],
            params={"country": "nz", **document("references", "target_references")},
        )
    )
    problem_inputs = {entity: [] for entity in ENTITIES}
    for output in outputs:
        problem_inputs[output["entity"]].append(output["column"])
    problem_inputs["person"].extend(
        program["output"] for program in receipt["programs"]
    )
    for entity, columns in interval_inputs:
        problem_inputs[entity].extend(columns)
    if interval_inputs:
        problem_inputs["household"].append(SOURCE_HOUSEHOLD_ID_COLUMN)
        problem_inputs["person"].extend(
            [MEASURE_OUTPUTS["unit"], AFTER_IETC, "employment_income"]
        )
    # These payments depend on assigned receipts. Only the problem consumes
    # them, keeping the receipt assignment inputs independent.
    problem_inputs["person"].extend(
        [*TRANSFER_NZD_COLUMNS, WEP, "receives_any_main_benefit"]
    )
    problem_inputs["family"].extend([*WFF_PAID_TARGET_COLUMNS, *AS_PAID_TARGET_COLUMNS])
    rows.append(
        node(
            f"{prefix}.targets.problem",
            "targets.problem@1",
            population=population,
            inputs=[slice_(entity, names) for entity, names in problem_inputs.items()],
            params={"entities": list(ENTITIES), "weight_entity": "household"},
            artifact_inputs=[
                edge("surface", f"{prefix}.targets.compile"),
                edge("preparation", f"{prefix}.targets.prepare"),
            ],
        )
    )
    rows.append(
        node(
            f"{prefix}.calibrate",
            "calibrate.ordered_adam@1",
            structural="reweight",
            base=population,
            mass="free",
            inputs=[slice_("household", ["household_id"])],
            weights={"entity": "household", "to_kind": "calibrated", "mass": "free"},
            params={
                name: select("calibration_settings", "value", name)
                for name in (
                    "epochs",
                    "learning_rate",
                    "mass",
                    "max_weight_ratio",
                    "weight_anchor",
                    "l2_lambda",
                    "l2_basis",
                )
                if name in read("calibration_settings")
            },
            artifact_inputs=[edge("problem", f"{prefix}.targets.problem")],
        )
    )
    return rows


def as_encoder(population="nz.as", prefix="nz.as"):
    bindings = {row["id"]: row for row in read("axiom_rules_bindings")["bindings"]}
    path = bindings["accommodation_supplement"]["rulespec_path"]
    outputs = encoder_outputs([path], "Family")
    inputs = raw_slices()
    inputs[0]["columns"].extend(
        program["output"]
        for program in read("receipt_contract")["receipts"]["programs"]
    )
    inputs[1]["columns"].extend(["as_area", "as_area_alt"])
    return node(
        f"{prefix}.inputs",
        "concepts.encode_groups@1",
        population=population,
        inputs=inputs,
        outputs=outputs,
        params={
            **document("mapping", "concept_mapping"),
            **document("closure", "axiom_input_closure"),
            **document("unit_rule", "benefit_unit_rule"),
            "engine_entity": "Family",
            "rulespec_paths": [path],
            "knobs": select("as_encoding"),
            "scenario_sha256": select("as_encoding", "sha256"),
        },
    )


def documents():
    mapping = mapping_document()
    normal = read("money_normalization")
    hold = copy.deepcopy(normal)
    hold["description"] = (
        "The hold-fixed sensitivity converts the same donor columns to NZD and holds every index family fixed at factor one. It uses the central reference-aging profile."
    )
    hold["status"] = (
        "The VHF scenario selects this sibling declaration in its own normalization node."
    )
    # A family already at identity keeps its own reason: d1982's liquid-asset
    # disclosure reads the same in the hold-fixed sibling.
    hold["index_family_factors"] = {
        name: entry
        if entry.get("identity") is True
        else {
            "identity": True,
            "reason": "The declared hold-fixed sensitivity holds this donor index family at factor one.",
        }
        for name, entry in normal["index_family_factors"].items()
    }
    support_definition = copy.deepcopy(read("atomic_geography_support"))
    modal = {
        row["ta_code"]: str(row["modal_area"])
        for row in read("as_area_crosswalk")["rows"]
    }
    support_definition["columns"]["as_area_alt"] = {
        "kind": "code",
        "source": "as_area_crosswalk.json modal_area",
        "vintage": "ta_2025",
        "relation": "best_fit",
    }
    for row in support_definition["rows"]:
        row["codes"]["as_area_alt"] = modal[row["codes"]["ta_code"]]
    assignment = {
        "version": 1,
        "identity": ["household_id"],
        "stream": ["sha256-u53-v1", "nz-joint-geography", 0, 21],
        "outputs": {
            "area": "nz_atomic_area",
            "system": "nz_area_system",
            "basis": "nz_area_basis",
        },
        "systems": [
            {
                "id": "nz-joint",
                "level": "ta_region_as_area",
                "code_system": "stats_nz_joint_ta_regc_as",
                "vintage": "ta2026_regc2025_au2017",
                "source": "nz_chronicle_facts",
                "selector": {},
                "constraints": [],
                "observed_area": None,
                "stages": [{"level": "area", "weight": "population"}],
                # Each layer carries the labels of the support column it reads;
                # the shared binder refuses a layer whose labels differ.
                "layers": [
                    {
                        "input": input_,
                        "output": output,
                        **{
                            key: support_definition["columns"][input_][key]
                            for key in ("vintage", "relation", "source")
                        },
                    }
                    for input_, output in (
                        ("ta_code", "ta_code"),
                        ("region_code", "household_region_code"),
                        ("as_area", "as_area"),
                        ("as_area_alt", "as_area_alt"),
                    )
                ],
            }
        ],
    }
    rule = document("unit_rule", "benefit_unit_rule")
    rows = [
        node(
            "nz.create",
            "transport.create@1",
            structural="create",
            sources=["populace_us_donor", "nz_chronicle_facts"],
            params={
                "donor_source": "populace_us_donor",
                "facts_source": "nz_chronicle_facts",
                "donor_sha256": select("transport_inputs", "value", "donor", "sha256"),
                "donor_size": select(
                    "transport_inputs", "value", "donor", "size_bytes"
                ),
                "donor_pin_sha256": select("source_stages", "sha256"),
                "donor_profile": select("donor_profile"),
                **rule,
                **document("mass_reference", "mass_references"),
                "country": "nz",
                "concept_schema_sha256": concept_schema_sha256(),
                "seed_stream": "nz:takeup:v0",
                "weight_initialization": "uniform_source_household",
            },
        ),
        node(
            "nz.open",
            "transport.boundary@1",
            structural="filter",
            base="nz.create",
            inputs=[slice_("person", ["age"])],
        ),
        node(
            "nz.facts.precal",
            "targets.compile@1",
            population="nz.open",
            sources=["nz_chronicle_facts"],
            params={"country": "nz", **document("references", "precal_references")},
        ),
        node(
            "nz.geo.support",
            "geography.support_from_facts@1",
            population="nz.open",
            params={
                "definition": select("transport_atomic_geography_support"),
                "definition_sha256": select(
                    "transport_atomic_geography_support", "sha256"
                ),
                "system": "nz-joint",
            },
            artifact_inputs=[edge("surface", "nz.facts.precal")],
        ),
    ]
    geo_params = {
        "definition": select("geography_assignment"),
        "stream": select("geography_assignment", "value", "stream"),
    }
    support = [edge("nz-joint", "nz.geo.support", "support")]
    assigned = list(assignment["outputs"].values())
    derived = [layer["output"] for layer in assignment["systems"][0]["layers"]]
    rows.extend(
        [
            node(
                "nz.geo.assign",
                "geography.assign_atomic@1",
                population="nz.open",
                inputs=[slice_("household", ["household_id"])],
                outputs=[owned("household", column, "string") for column in assigned],
                params=geo_params,
                artifact_inputs=support,
            ),
            node(
                "nz.geo.derive",
                "geography.derive@1",
                population="nz.open",
                inputs=[slice_("household", assigned)],
                outputs=[owned("household", column, "string") for column in derived],
                params=geo_params,
                artifact_inputs=support,
            ),
            node(
                "nz.geo.person",
                "geography.person_location@1",
                population="nz.open",
                inputs=[
                    slice_("household", ["household_region_code", "ta_code"]),
                    slice_("person", ["person_id", "person_household_id"]),
                ],
                outputs=[
                    owned("person", "region_code", "string"),
                    owned("person", "person_ta_code", "string"),
                ],
                params={
                    "columns": json.dumps(
                        {
                            "household_region_code": "region_code",
                            "ta_code": "person_ta_code",
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                },
            ),
            node(
                "nz.geo.gate",
                "geography.gate@1",
                population="nz.open",
                inputs=[slice_("household", [*assigned, *derived])],
                params=geo_params,
                artifact_inputs=support,
            ),
            node(
                "nz.units.attributes",
                "transport.unit_attributes@1",
                population="nz.open",
                inputs=[
                    slice_(
                        "person",
                        [
                            "person_id",
                            "person_household_id",
                            "person_family_id",
                            "age",
                            "partner_person_id",
                            "parent_1_person_id",
                            "parent_2_person_id",
                            "usual_weekly_hours",
                        ],
                    ),
                    slice_("household", ["household_id", "reference_person_id"]),
                    slice_(
                        "family",
                        ["family_id", "family_household_id", "family_head_person_id"],
                    ),
                ],
                outputs=[
                    owned("person", "family_role", "string"),
                    owned("family", "family_type", "string"),
                    owned("family", "n_dependent_children", "int64"),
                    owned("family", "is_sole_parent", "bool"),
                    owned("family", "is_partnered", "bool"),
                    owned("family", "is_single", "bool"),
                    owned("family", "n_adults", "int64"),
                    owned("family", "youngest_dependent_child_age", "Int64"),
                    owned("household", "n_family_units", "int64"),
                ],
                params=rule,
            ),
            node(
                "nz.central",
                "transport.boundary@1",
                structural="filter",
                base="nz.open",
                inputs=[slice_("person", ["age"])],
            ),
        ]
    )
    rows.extend(calibration_nodes())
    rows.extend(
        [
            node(
                "nz.as",
                "transport.boundary@1",
                structural="filter",
                base="nz.calibrate",
                inputs=[slice_("person", ["age"])],
            ),
            node(
                "nz.terminal",
                "transport.boundary@1",
                structural="filter",
                base="nz.as",
                inputs=[slice_("person", ["age"])],
            ),
        ]
    )
    export = read("export_contract")
    roster = {entity: [] for entity in ENTITIES}
    for entity, names in export["_schema"]["structural_columns"].items():
        roster[entity].extend(names)
    roster["person"].extend(["age", "sex"])
    roster["household"].extend(
        [
            "source_household_id",
            "donor_support_stratum",
            "household_region_code",
            "tenure",
            "rent",
            "mortgage_interest",
            "property_tax",
        ]
    )
    roster["family"].append("family_source_household_id")
    for row in rows:
        if row["kernel"] in {
            "money.normalize@1",
            "transport.quantile_map@2",
            "concepts.encode@1",
            "concepts.encode_groups@1",
            "takeup.assign@1",
        }:
            # R2C-6: the wage map's rewrite joins the roster beside the
            # normalized donor money, so the support gate range-checks it.
            for output in row.get("outputs", ()):
                if row["kernel"] not in {
                    "money.normalize@1",
                    "transport.quantile_map@2",
                } or output.get("rewrite"):
                    roster[output["entity"]].append(output["column"])
    roster = {
        entity: sorted(set(names) - automatic_columns()[entity])
        for entity, names in roster.items()
    }
    export["optional"] = sorted(
        set(export["optional"])
        | {name for names in roster.values() for name in names}
        - set(export["required"])
    )
    # The entitlement graph's gated payment is a formula output like the
    # engine's own; the closed export never carries it.
    export["formula_owned_excluded"] = sorted(
        {
            variable
            for binding in read("axiom_rules_bindings")["bindings"]
            for variable in binding["variables"]
        }
        | {ENTITLED_PAYMENT}
    )
    gates = read("gates")
    (formula_gate,) = (
        row for row in gates["gates"] if row["gate"] == "formula_owned_export"
    )
    formula_gate["parameters"]["formula_owned_columns"] = export[
        "formula_owned_excluded"
    ]
    export["entity_slices"] = {"export": roster, "gates": roster}
    export["_description"] = (
        "The graph enforces this closed entity-qualified roster at composition. The export and terminal gate slices retain replay inputs and assigned receipt flags and exclude formula outputs, scratch cents and reporting state. Frame projection supplies structural identifiers and memberships automatically."
    )
    export["_slice_requirement"] = (
        "The graph selects export_contract for opt-in composition validation and declares its exact export and terminal gate slices."
    )
    population = [slice_(entity, names) for entity, names in roster.items()]
    rows.extend(
        [
            node(
                "nz.calibration.diagnostics",
                "diagnostics.calibration@1",
                population="nz.terminal",
                inputs=[slice_("household", ["household_id"])],
                params={"weight_entity": "household"},
                artifact_inputs=[
                    edge("problem", "nz.targets.problem"),
                    edge("solution", "nz.calibrate"),
                    edge("result", "nz.calibrate"),
                    edge("surface", "nz.targets.compile"),
                ],
            ),
            node(
                "nz.gates.terminal",
                "gates.battery@1",
                population="nz.terminal",
                inputs=population,
                params={
                    "country": "nz",
                    **document("gates", "gates"),
                    "phase": "terminal",
                    "release_candidate": False,
                    "entities": list(ENTITIES),
                    "weight_entity": "household",
                },
                artifact_inputs=[
                    edge("problem", "nz.targets.problem"),
                    edge("solution", "nz.calibrate"),
                    edge("diagnostics", "nz.calibration.diagnostics"),
                    edge("surface", "nz.targets.compile"),
                ],
            ),
            node(
                "nz.export.prepare",
                "export.prepare@1",
                population="nz.terminal",
                inputs=population,
                params={
                    "entities": list(ENTITIES),
                    "weight_entity": "household",
                    "time_period": select(
                        "export_contract", "value", "_period", "dataset_time_period"
                    ),
                    "bindings": select("export_replay_bindings"),
                },
                artifact_inputs=[edge("gate_report", "nz.gates.terminal")],
            ),
            node(
                "nz.export.readback",
                "export.readback@1",
                population="nz.terminal",
                sources=["nz_exported_dataset"],
                artifact_inputs=[edge("export_descriptor", "nz.export.prepare")],
            ),
            node(
                "nz.package",
                "transport.package@1",
                population="nz.terminal",
                params={"bindings": {"prepared": "engine_refs"}},
                artifact_inputs=[
                    edge("export_readback", "nz.export.readback"),
                    edge("gate_report", "nz.gates.terminal"),
                    edge("diagnostics", "nz.calibration.diagnostics"),
                    edge("surface", "nz.targets.compile"),
                ],
            ),
        ]
    )
    graph = {
        "schema_version": 1,
        "country": "nz",
        "description": "The NZ transport declaration names its pending outputs. The graph makes no estimate or publication claim.",
        "export_contract": "export_contract",
        "sources": [
            {"name": name, "codec": codec}
            for name, codec in (
                ("populace_us_donor", DONOR_SOURCE_CODEC),
                ("nz_chronicle_facts", FACTS_SOURCE_CODEC),
                ("nz_holdout_facts", FACTS_SOURCE_CODEC),
                ("rulespec_nz", RULESPEC_SOURCE_CODEC),
                ("nz_exported_dataset", EXPORT_SOURCE_CODEC),
            )
        ],
        "nodes": rows,
        "endpoints": {
            "geography": "nz.geo.gate",
            "calibration": "nz.calibrate",
            "terminal": ["nz.export.prepare", "nz.package"],
        },
        "pending_outputs": [
            # G8-x0: both money producers exist; these two gaps remain, and
            # the CLI copies this list into every build status.
            "An all-household New Zealand liquid-asset distribution (C2): S0's asset test reads d1982's frozen donor stock, so it stays an unpublishable diagnostic beside S1",
            "The C1 rent ageing ruling: the Census 2023 rent bands hold 2023 levels",
        ],
    }
    add_evidence(graph)
    return {
        "export_replay_bindings.json": {
            "export_contract_sha256": hashlib.sha256(
                (json.dumps(export, indent=2, ensure_ascii=False) + "\n").encode()
            ).hexdigest(),
            "axiom_input_closure_sha256": hashlib.sha256(
                (NZ / "axiom_input_closure.json").read_bytes()
            ).hexdigest(),
        },
        "as_encoding.json": {
            "rent_allocation": "reference_unit",
            "asset_test": True,
            "area_column": "as_area",
            "rent_factor": 1,
        },
        "transport_inputs.json": {
            "donor": read("source_stages")["stages"][0]["artifacts"][0]
        },
        "transport_atomic_geography_support.json": support_definition,
        "concept_mapping.json": mapping,
        "geography_assignment.json": assignment,
        "money_normalization_hold_fixed.json": hold,
        "export_contract.json": export,
        "gates.json": gates,
        "transport_graph.json": graph,
        "earnings_bands.json": earnings_bands_document(),
        "income_measurements.json": income_measurements_document(),
    }


def closure_slices():
    """The frame columns the closure producer reads.

    The closure's concept, state and default entries feed their entities'
    columns, and every declared relation input's physical column and role
    column feed the person slice, along with binding-local view selectors.
    """
    from microcosm.build.transport.evidence_contract import binding_relation_inputs

    bindings = read("axiom_rules_bindings")
    names = bindings["entity_names"]
    to_frame = {engine: frame for frame, engine in names.items()}
    columns = {}
    for entry in read("axiom_input_closure")["entries"]:
        if entry.get("encoded_by") == "graph_node":
            continue
        columns.setdefault(to_frame[entry["entity"]], []).append(entry["input"])
    for row in bindings["bindings"]:
        for view in row.get("views", []):
            columns.setdefault("person", []).append(view["selector"]["column"])
        for item in binding_relation_inputs(row):
            for column in (item.column, item.role_column):
                if column is not None:
                    columns.setdefault("person", []).append(column)
    return [
        slice_(entity, sorted(set(names))) for entity, names in sorted(columns.items())
    ]


def add_evidence(graph):
    """Declare the eight release-evidence producers and the battery's edges.

    The support producers slice the columns the composed roster names, read
    from this graph with the packaged resources.
    """
    from microcosm.build.transport import compose

    spec = copy.deepcopy(compose.load_transport_spec("nz"))
    spec["resources"]["transport_graph"] = copy.deepcopy(graph)
    ranged = compose.support_roster_slices(spec, {"copied", "normalized", "currency"})
    bounded = compose.support_roster_slices(
        spec, {"copied", "normalized", "currency", "quantile_mapped"}
    )
    rows = graph["nodes"]
    money = next(
        row
        for row in rows
        if row["kernel"] == "money.normalize@1"
        and row.get("population") == "nz.central"
    )
    roster = {"prepared": "support_roster"}
    evidence = [
        node(
            "nz.evidence.donor_receipt",
            "transport.donor_receipt@1",
            population="nz.open",
            sources=["populace_us_donor"],
            params={
                "donor_source": "populace_us_donor",
                "donor_sha256": select("transport_inputs", "value", "donor", "sha256"),
                "donor_size": select(
                    "transport_inputs", "value", "donor", "size_bytes"
                ),
                "donor_locator": select(
                    "transport_inputs", "value", "donor", "locator"
                ),
                "donor_revision": select(
                    "transport_inputs", "value", "donor", "revision"
                ),
                "source_stages": select("source_stages"),
                "source_stages_sha256": select("source_stages", "sha256"),
            },
        ),
        node(
            "nz.evidence.donor_ranges",
            "transport.donor_ranges@1",
            population="nz.open",
            inputs=[slice_(item["entity"], item["columns"]) for item in ranged],
            params={"support_roster": roster},
        ),
        node(
            "nz.evidence.input_closure",
            "transport.input_closure@1",
            population="nz.terminal",
            inputs=closure_slices(),
            params={
                **document("closure", "axiom_input_closure"),
                **document("mapping", "concept_mapping"),
                **document("bindings", "axiom_rules_bindings"),
                "engine_refs": {"prepared": "engine_refs"},
            },
        ),
        node(
            "nz.evidence.weights",
            "transport.weights_audit@1",
            population="nz.terminal",
            inputs=[
                slice_("person", ["age"]),
                slice_("household", [SOURCE_HOUSEHOLD_ID_COLUMN]),
                slice_(unit_schema()[0].entity, []),
            ],
            params={
                "weight_entity": "household",
                "unit_entities": {"prepared": "unit_entities"},
            },
            artifact_inputs=[
                edge("problem", "nz.targets.problem"),
                edge("solution", "nz.calibrate"),
                edge("result", "nz.calibrate"),
            ],
        ),
        node(
            "nz.evidence.support",
            "transport.support_bounds@1",
            population="nz.terminal",
            sources=list(money["sources"]),
            inputs=[slice_(item["entity"], item["columns"]) for item in bounded],
            params={
                "support_roster": roster,
                **{
                    name: money["params"][name]
                    for name in (
                        "declaration",
                        "declaration_sha256",
                        "factor_context",
                        "factor_context_sha256",
                        "profile_selection",
                    )
                },
            },
            artifact_inputs=[edge("donor_ranges", "nz.evidence.donor_ranges")],
        ),
        # R2C-29: measurement_prefit's three income aliases, each from the
        # node that recomputes it from this run's columns. All three sit at
        # nz.terminal, after the fit, so their params and kernel sources stay
        # out of nz.calibrate's key. The stand-in's columns reach nz.terminal
        # unchanged.
        node(
            "nz.evidence.income_identity",
            "transport.income_identity@1",
            population="nz.terminal",
            inputs=[
                slice_("person", [*measure_components(), *MEASURE_OUTPUTS.values()])
            ],
            params={
                **reader_params(),
                "identities": select(
                    "income_measurements", "json", "identity_receipts"
                ),
            },
            artifact_outputs=[
                artifact_output("identity_receipts", IDENTITY_RECEIPTS_TYPE)
            ],
        ),
        node(
            "nz.evidence.omission_register",
            "transport.omission_register@1",
            population="nz.terminal",
            inputs=[
                slice_("person", [*measure_components(), MEASURE_OUTPUTS["measure"]])
            ],
            params={
                "register": select("income_measurements", "json", "omission_register"),
                "income_measurements_sha256": select("income_measurements", "sha256"),
                **reader_params(),
                "weight_entity": "household",
            },
            artifact_inputs=[
                edge("problem", "nz.targets.problem"),
                edge("solution", "nz.calibrate"),
            ],
            artifact_outputs=[
                artifact_output("omission_register", OMISSION_REGISTER_TYPE)
            ],
        ),
        node(
            "nz.evidence.native_bands",
            "transport.native_band_report@1",
            population="nz.terminal",
            sources=["nz_chronicle_facts"],
            inputs=[
                slice_(
                    "person",
                    [MEASURE_OUTPUTS["measure"], MEASURE_OUTPUTS["universe_status"]],
                ),
                slice_("household", [SOURCE_HOUSEHOLD_ID_COLUMN]),
            ],
            params={
                "native_table": NATIVE_INCOME_TABLE,
                "coarse_table": COARSE_INCOME_TABLE,
                "references": select("target_references"),
                **document("diagnostic_references", "income_diagnostic_references"),
                "chronicle_feed_pin": select("chronicle_feed"),
                "weight_entity": "household",
                "measurement": measurement_selection(),
            },
            artifact_inputs=[
                edge("preparation", "nz.targets.prepare"),
                edge("problem", "nz.targets.problem"),
                edge("solution", "nz.calibrate"),
            ],
            artifact_outputs=[
                artifact_output("native_band_report", NATIVE_BAND_REPORT_TYPE)
            ],
        ),
    ]
    battery = next(row for row in rows if row["id"] == "nz.gates.terminal")
    rows[rows.index(battery) : rows.index(battery)] = evidence
    battery["artifact_inputs"] += [
        edge("result", "nz.calibrate"),
        edge("donor_artifact_receipt", "nz.evidence.donor_receipt"),
        edge("axiom_input_closure", "nz.evidence.input_closure"),
        edge("donor_ranges", "nz.evidence.donor_ranges"),
        edge("donor_support_bounds", "nz.evidence.support"),
        edge("fit_weight_records", "nz.evidence.weights"),
        edge("identity_receipts", "nz.evidence.income_identity"),
        edge("omission_register", "nz.evidence.omission_register"),
        edge("native_band_report", "nz.evidence.native_bands"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        validate_earnings_bands(read("earnings_bands"))
    for name, value in documents().items():
        target = NZ / name
        rendered = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        if args.check:
            if not target.exists() or target.read_text() != rendered:
                raise SystemExit(f"Generated resource is stale: {target}")
        else:
            target.write_text(rendered)
    print("NZ transport graph resources match the generator.")


if __name__ == "__main__":
    main()
