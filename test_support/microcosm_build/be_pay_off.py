"""Belgium's package as it stood before pay was switched on, in memory only.

The packaged rows switch pay, contributions, income tax and their comparisons on.
Some of the builder's rules hold only while they are off, and nothing on disk
shows that state. ``turn_pay_off`` undoes the switch in copies.

Parking the pay rows alone isn't enough: the builder would refuse the active
compared rows, then the income bindings that no node runs.

``packaged_without_steps`` takes the job, unemployment, self-employment and pension rate
rows out as well. The tests switch a step on by adding its rows, and the package may hold them
already.
"""

from __future__ import annotations

import copy
import json

from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

PARKED_PAY = "requires_wage_map"
PARKED_COMPARISON = "requires_holdout_measure"


def _park(references, selection, resource, chosen, status):
    """Park the chosen rows and exempt each one under the same status."""

    exempt = selection["resources"].setdefault(resource, {"exempt": []})["exempt"]
    listed = {row["name"] for row in exempt}
    for row in references["target_references"]:
        if not chosen(row):
            continue
        row["metadata"]["activation_status"] = status
        if row["name"] not in listed:
            exempt.append(
                {
                    "name": row["name"],
                    "activation_status": status,
                    "reason": "parked in a test",
                }
            )


def packaged_without_steps():
    """The packaged documents without the rows of the four later steps, as copies.

    The package may hold the rows already, parked or active, or none of them. The
    unemployment target stays as it is in ``target_references``: this is right only
    while it is parked.
    """

    contracts = {
        *generator.JOB_LABELS,
        *generator.UNEMPLOYMENT_LABELS,
        *generator.SELF_LABELS,
        *generator.PENSION_STEP_LABELS,
    }
    references = builder.read("precal_references")
    ours = {
        row["name"]
        for row in references["target_references"]
        if row["metadata"]["contract_target_id"] in contracts
    }
    rows = [row for row in references["target_references"] if row["name"] not in ours]
    labels = {
        name: label
        for name, label in references["hierarchy"]["target_labels"].items()
        if name not in contracts
    }
    description = references["description"]
    # The sentence names 306 rows or 531, by the rule for mothers.
    for rows_named in (306, 531):
        sentence = generator._WORK_SENTENCE.format(rows=rows_named)
        description = description.replace(sentence, "")
    for sentence in (generator.PENSION_AIMS, generator.PENSION_LIMITS):
        description = description.replace(f" {sentence}", "")
    references |= {
        "description": description.replace(generator.JOB_SENTENCE, "").replace(
            generator.UNEMPLOYMENT_SENTENCE, generator.IDENTITY_SENTENCE
        ),
        "allowed_value_operations": ["identity", "sum"],
        "hierarchy": generator._hierarchy(rows, labels),
        "target_references": rows,
    }
    inventory = builder.read("reference_inventory")
    inventory.pop("self_employment", None)
    inventory["resolved_reads"] = [
        entry for entry in inventory["resolved_reads"] if entry["name"] not in ours
    ]
    selection = builder.read("reference_selection")
    held = selection["resources"]["precal_references"]
    held["exempt"] = [entry for entry in held["exempt"] if entry["name"] not in ours]
    profile = builder.read("donor_profile")
    profile["version"] = 2
    profile["choices"].pop("weeks_looking_not_asked", None)
    return {
        "precal_references": references,
        "reference_inventory": inventory,
        "reference_selection": selection,
        "donor_profile": profile,
    }


def pay_off_documents():
    """The packaged documents with the switch undone, keyed by stem.

    The later steps need pay, so their rows are taken out too.

    ``mapping`` is the frame's concept mapping, which the builder reads from
    ``builder.MAPPING`` rather than from the package.
    """

    documents = packaged_without_steps()
    selection = documents["reference_selection"]
    for resource in ("precal_references", *builder.COMPARISON_NODES):
        if resource not in documents:
            documents[resource] = builder.read(resource)
        references = documents[resource]
        if resource == "precal_references":
            _park(
                references,
                selection,
                resource,
                lambda row: row["metadata"].get("precal_use") == builder.PAY_USE,
                PARKED_PAY,
            )
        else:
            active = {row["name"] for row in builder.active_rows(references)}
            _park(
                references,
                selection,
                resource,
                lambda row, active=active: row["name"] in active,
                PARKED_COMPARISON,
            )

    bindings = documents[builder.RULES_BINDINGS] = builder.read(builder.RULES_BINDINGS)
    income = builder.other_bindings(bindings)
    ids = {row["id"] for row in income}
    paths = {row["rulespec_path"] for row in income}
    bindings["bindings"] = [row for row in bindings["bindings"] if row["id"] not in ids]
    for label in {row["period"] for row in income}:
        del bindings["periods"][label]

    closure = documents[builder.CLOSURE] = builder.read(builder.CLOSURE)
    for path in paths:
        del closure["rulespec_paths"][path]
    closure["entries"] = [
        row for row in closure["entries"] if row["rulespec_path"] not in paths
    ]

    checks = documents["checks"] = builder.read("checks")
    (barred,) = (row for row in checks["checks"] if row["id"] == "formula_owned_export")
    barred["parameters"]["formula_owned_columns"] = sorted(
        name for row in bindings["bindings"] for name in row["variables"]
    )

    mapping = json.loads(builder.MAPPING.read_text())
    mapping["bindings"] = [
        row
        for row in mapping["bindings"]
        if row["engine_input"] != builder.REFERENCE_PAY
    ]
    return {**documents, "mapping": mapping}


def serve(monkeypatch, tmp_path, documents):
    """Make the builder read these documents. Later changes to them count too."""

    read = builder.read
    monkeypatch.setattr(
        builder,
        "read",
        lambda name: (
            copy.deepcopy(documents[name]) if name in documents else read(name)
        ),
    )
    if "mapping" in documents:
        path = tmp_path / "be_mapping.json"
        path.write_text(json.dumps(documents["mapping"]))
        monkeypatch.setattr(builder, "MAPPING", path)
    return documents


def turn_pay_off(monkeypatch, tmp_path):
    """Undo the switch for every document the builder reads, and return them."""

    return serve(monkeypatch, tmp_path, pay_off_documents())
