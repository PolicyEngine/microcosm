"""The one place where Belgium's graph may hold the rows it is compared with.

A held-out figure may not be read until the weights are fixed. Each node in
``COMPARED_FILES`` runs ``takeup.compare@1``, carries active rows of its file as
text and names the file's digest. ``test_be_decided_rows`` and
``test_be_target_references`` refuse both anywhere else, and take their exception
from ``permitted_comparisons``.
"""

from __future__ import annotations

import copy
import functools
from unittest import mock

from microcosm.build.transport.compose import load_transport_spec
from tools import build_be_transport_graph as builder

# Kept by hand, not read from the builder, so another comparison needs an edit
# here too.
COMPARED_FILES = {
    "be.evidence.work_income_holdouts": "holdout_references",
    "be.evidence.work_income_diagnostics": "diagnostic_references",
}
_COPIED_FIELDS = ("country", "schema_version", "hierarchy")


def _runs_on_fixed_weights(graph, node):
    """Whether a node reads calibrated weights and no calibration waits for it."""

    bases = {row["id"]: row.get("base") for row in graph["nodes"]}
    fit = graph["endpoints"]["calibration"]
    # The endpoint is only a name: the node must also set weights.
    fitted = {
        row["id"] for row in graph["nodes"] if row.get("structural") == "reweight"
    }
    if fit not in fitted:
        return False
    version, seen = node.get("population"), set()
    while version != fit:
        if version is None or version in seen:
            return False
        seen.add(version)
        version = bases.get(version)
    return node["id"] not in builder.calibration_ancestors(graph)


def _holds_only_its_rows(node, resource, document):
    """Whether a node carries active rows of its own file, unchanged and once each."""

    params = node.get("params") or {}
    carried = builder.from_json(params.get("references"))
    if not isinstance(carried, dict):
        return False
    active = builder.active_rows(document)
    rows = carried.get("target_references")
    return (
        carried.keys() == {*_COPIED_FIELDS, "target_references"}
        and all(carried[field] == document[field] for field in _COPIED_FIELDS)
        and isinstance(rows, list)
        and rows != []
        and all(row in active for row in rows)
        and len({row["name"] for row in rows}) == len(rows)
        and params.get("references_sha256") == builder.select(resource, "sha256")
    )


def permitted_comparisons(spec):
    """The ids of the nodes that may hold compared rows, in a spec keyed by stem.

    Only their ``references`` and ``references_sha256`` parameters are excepted.
    """

    resources = spec["resources"]
    graph = resources["transport_graph"]
    ids = [node["id"] for node in graph["nodes"]]
    return {
        node["id"]
        for node in graph["nodes"]
        if node["id"] in COMPARED_FILES
        and ids.count(node["id"]) == 1
        and node["kernel"] == "takeup.compare@1"
        and _runs_on_fixed_weights(graph, node)
        and _holds_only_its_rows(
            node,
            COMPARED_FILES[node["id"]],
            resources[COMPARED_FILES[node["id"]]],
        )
    }


@functools.cache
def _switched_on():
    spec = load_transport_spec("be")
    resources = spec["resources"]
    active = {
        row["name"]
        for row in resources["precal_references"]["target_references"]
        if row["metadata"].get("precal_use") == builder.PAY_USE
    }
    # The builder compares only rows that measure a person column.
    active |= {
        row["name"]
        for resource in COMPARED_FILES.values()
        for row in resources[resource]["target_references"]
        if row["entity"] == "person"
    }
    files = ("precal_references", *COMPARED_FILES.values())
    for resource in files:
        for row in resources[resource]["target_references"]:
            if row["name"] in active:
                row["metadata"]["activation_status"] = "active"
    for declaration in resources["reference_selection"]["resources"].values():
        declaration["exempt"] = [
            row for row in declaration["exempt"] if row["name"] not in active
        ]
    read = builder.read
    changed = {name: resources[name] for name in (*files, "reference_selection")}
    with mock.patch.object(
        builder,
        "read",
        lambda name: copy.deepcopy(changed[name]) if name in changed else read(name),
    ):
        made = builder.documents()
    for name, document in made.items():
        resources[name.removesuffix(".json")] = document
    return spec


def switched_on_spec():
    """The package with the pay rows and both comparisons on, in memory only.

    It holds whether the package itself has them on or off. Use it to read the
    declarations: it keeps the package's own resource hashes, so it can't compose.
    """

    return copy.deepcopy(_switched_on())
