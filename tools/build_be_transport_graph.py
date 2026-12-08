#!/usr/bin/env python3
"""Generate Belgium's inactive transport graph without running any kernels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from microcosm.build.money_normalization import (
    money_column_rosters,
    validate_money_normalization,
)
from microcosm.build.transport.codecs import (
    DONOR_SOURCE_CODEC,
    FACTS_SOURCE_CODEC,
    RULESPEC_SOURCE_CODEC,
)
from microcosm.build.transport.compose import support_roster_slices
from microcosm.build.transport.terminal_kernels import EXPORT_SOURCE_CODEC
from microcosm.frame.concepts import (
    CONCEPTS,
    SOURCE_HOUSEHOLD_ID_COLUMN,
    Unit,
    concept_schema_sha256,
)
from microcosm.graph.canonical import canonical_json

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


def read(resource):
    return json.loads((BE / f"{resource}.json").read_text())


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


def geography_nodes(assigned, derived):
    geo_params = {
        "definition": select(ASSIGNMENT),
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
            outputs=[owned("person", column, "string") for column in derived],
            params={
                "columns": canonical_json(
                    {column: column for column in derived}
                ).decode()
            },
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


def calibration_nodes():
    bindings = read("calibration_bindings")
    outputs = [
        owned(row["entity"], row["name"], "int64" if "constant" in row else "bool")
        for row in bindings["columns"]
    ]
    problem_inputs = {entity: [] for entity in ENTITIES}
    for output in outputs:
        problem_inputs[output["entity"]].append(output["column"])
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
            # No method-card row states epochs or learning_rate. Set both before
            # calibration and make the solver's mass match the weight transition.
            params={},
            artifact_inputs=[edge("problem", "targets.problem")],
        ),
    ]


def terminal_nodes(population):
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
                **document("gates", "gates"),
                "phase": "terminal",
                "release_candidate": False,
            },
            artifact_inputs=[
                *fit,
                diagnostics,
                surface,
                edge("donor_artifact_receipt", "evidence.donor_receipt"),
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
            params={**frame, "time_period": 2026},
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


def evidence_nodes(graph, money):
    # The composer derives this same roster from terminal and problem reads.
    spec = {
        "country": "be",
        "resources": {
            "gates": read("gates"),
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


def validate_rules(graph, assignment, money):
    declaration = validate_money_normalization(money)
    money_columns = set(money_column_rosters(declaration)) | {
        (item.entity, item.name) for item in CONCEPTS if item.unit is Unit.BASE_CURRENCY
    }
    # Scratch cents also carry donor money even though they are not concepts.
    money_columns |= {
        (entity, column + declaration["cents_suffix"])
        for entity, column in money_columns
    }
    for row in graph["nodes"]:
        for item in row.get("inputs", ()):
            for column in item["columns"]:
                if (item["entity"], column) in money_columns:
                    raise ValueError(
                        f"{row['id']} reads money column {item['entity']}.{column}."
                    )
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
    for row in graph["nodes"]:
        if row["kernel"] in {
            "geography.assign_atomic@1",
            "geography.derive@1",
            "geography.gate@1",
        }:
            if row.get("artifact_inputs") != [expected] or row["params"][
                "definition"
            ] != select(ASSIGNMENT):
                raise ValueError(
                    f"{row['id']} must use the matching geography assignment and support artifact."
                )


def documents():
    assignment = read(ASSIGNMENT)
    assigned = list(assignment["outputs"].values())
    derived = [layer["output"] for layer in assignment["systems"][0]["layers"]]
    population = [
        slice_("person", ("age", "sex", *derived)),
        slice_(
            "household",
            (SOURCE_HOUSEHOLD_ID_COLUMN, *assigned, *derived),
        ),
        slice_("family_benefit_unit", (UNIT_HEAD,)),
    ]
    graph = {
        "schema_version": 1,
        "country": "be",
        "description": "Belgium's inactive transport skeleton. Ostbelgien Kindergeld facts use statistical_scope/nis_2025; geography support uses the Statbel commune population references.",
        "sources": [
            {"name": name, "codec": codec}
            for name, codec in (
                (DONOR, DONOR_SOURCE_CODEC),
                (FACTS, FACTS_SOURCE_CODEC),
                ("rulespec_be", RULESPEC_SOURCE_CODEC),
                (EXPORTED, EXPORT_SOURCE_CODEC),
            )
        ],
        "nodes": [
            node(
                "create",
                "transport.create@2",
                structural="create",
                sources=[DONOR, FACTS],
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
            *geography_nodes(assigned, derived),
            boundary("central", "open"),
            *calibration_nodes(),
            boundary("terminal", "calibrate"),
            *terminal_nodes(population),
        ],
        "endpoints": {
            "geography": "be.geo.gate",
            "calibration": "be.calibrate",
            "terminal": ["be.export.prepare", "be.package"],
        },
        "pending_outputs": [
            "No Belgian method-card row states ordered Adam epochs or learning_rate. These settings stay unset and must be set before any calibration run, with the solver's mass parameter set to the weight transition's free.",
            "Family-benefit routing awaits an integer community encoder and family-benefit rules, selectors and receipts.",
            "The export projects no money columns while Belgian money methods remain pending.",
        ],
    }
    money = read("money_normalization")
    battery = next(row for row in graph["nodes"] if row["id"] == "be.gates.terminal")
    index = graph["nodes"].index(battery)
    graph["nodes"][index:index] = evidence_nodes(graph, money)
    validate_rules(graph, assignment, money)
    return {
        "transport_graph.json": graph,
        "concept_mapping.json": json.loads(MAPPING.read_text()),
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
        else:
            target.write_text(rendered)
    print("Belgium transport graph resources match the generator.")


if __name__ == "__main__":
    main()
