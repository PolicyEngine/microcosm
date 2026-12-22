#!/usr/bin/env python
"""Report Belgium's donor money by donor half, with the #2105 check.

Runs the Belgian graph as far as ``be.money.normalize`` (or resumes a stored
run) and writes each money column's weighted total, positive and negative
parts, and people with an amount, split by ``donor_support_stratum``. It then
gives the share held by children and by likely dependents. Report-only: it
binds nothing, reads no Belgian total, and belongs in the run tree. ``--output``
must be a new file outside every input and graph store.

    uv run python tools/report_be_money.py --out <run> \\
        --source NAME=PATH ... --output <run>/be-money.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

NODE = "be.money.normalize"
STRATUM = "donor_support_stratum"
PAY = "employment_income"
PEOPLE_LABEL = (
    "The US donor puts some tax-return income on children and other dependents "
    "(microcosm#2105) and holds too much self-employment income."
)
RENTAL_LABEL = (
    "US rental income in this donor is about three times its official total. Don't use."
)
PAY_LABEL = "Raw US dollars. Nothing converts, maps or exports it."
DEPENDENT_BASIS = (
    "The donor carries no dependent flag. Likely dependents are people with a "
    "parent in the household who are under 19, or under 24 and in full-time "
    "education."
)

# The fixed names a transport build writes under --out. It also writes
# checkpoint-*.json, and one be.* file for each node artifact.
BUILD_FILES = {
    "build-status.json",
    "calibration-diagnostics.json",
    "evidence-index.json",
    "explorer.html",
    "export-descriptor.json",
    "graph.json",
    "manifest.json",
}
BUILD_PREFIXES = ("be.", "checkpoint-")


def _amounts(values, weights):
    total = values * weights
    return {
        "total": float(total.sum()),
        "positive": float(total[values > 0].sum()),
        "negative": float(total[values < 0].sum()),
        "weighted_count_nonzero": float(weights[values != 0].sum()),
    }


def money_report(person, household, weights, columns):
    """Totals by donor half, and who holds them.

    ``weights`` are the household weights, in ``household`` order; a person has
    their household's weight.
    """
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(household):
        raise ValueError("Household weights must match the household table.")
    index = household.set_index("household_id")
    if not index.index.is_unique or index[STRATUM].isna().any():
        raise ValueError("Each household needs one id and one donor stratum.")
    place = index.index.get_indexer(person["person_household_id"])
    if (place < 0).any():
        raise ValueError("Every person must belong to a household.")
    strata = {
        "household": index[STRATUM].to_numpy(dtype=object),
        "person": index[STRATUM].to_numpy(dtype=object)[place],
    }
    tables = {"household": household, "person": person}
    unit_weights = {"household": weights, "person": weights[place]}
    age = person["age"].to_numpy()
    parent = person[["parent_1_person_id", "parent_2_person_id"]].notna().any(axis=1)
    student = person["enrolled_full_time"].fillna(False).to_numpy(dtype=bool)
    held_by = {
        "under_18": age < 18,
        "likely_dependents": parent.to_numpy() & ((age < 19) | ((age < 24) & student)),
    }
    halves = sorted(set(strata["household"]))
    # A copied household keeps its survey original's source_household_id.
    copies = household.groupby("source_household_id")[STRATUM].nunique()
    result = {}
    for entity, names in columns.items():
        for name in names:
            values = tables[entity][name].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{entity}.{name} holds a missing amount.")
            weight = unit_weights[entity]
            row = {
                "all": _amounts(values, weight),
                "by_donor_stratum": {
                    half: _amounts(
                        values[strata[entity] == half], weight[strata[entity] == half]
                    )
                    for half in halves
                },
            }
            if entity == "person":
                row["held_by"] = {
                    group: {
                        half: _amounts(
                            values[mask & (strata["person"] == half)],
                            weight[mask & (strata["person"] == half)],
                        )
                        for half in halves
                    }
                    for group, mask in held_by.items()
                }
            if name == "rental_income":
                row["label"] = RENTAL_LABEL
            if name == PAY:
                row["label"] = PAY_LABEL
            result[f"{entity}.{name}"] = row
    return {
        "schema_version": 1,
        "label": PEOPLE_LABEL,
        "dependent_basis": DEPENDENT_BASIS,
        "households_by_donor_stratum": {
            half: float(weights[strata["household"] == half].sum()) for half in halves
        },
        "source_households": len(copies),
        "source_households_in_every_stratum": int((copies == len(halves)).sum()),
        "columns": result,
    }


def frame_report(frame, columns):
    """The report on a built frame: every declared money column, and pay."""
    return money_report(
        frame.table("person"),
        frame.table("household"),
        frame.weights_for("household").values,
        {**columns, "person": [PAY, *columns["person"]]},
    )


def _within(path, root):
    """Whether path is root or lies inside it, under any spelling of root."""
    return path.is_relative_to(root) or (
        root.exists()
        and any(
            place.exists() and place.samefile(root) for place in (path, *path.parents)
        )
    )


def report_destination(output, run, sources):
    """The resolved report path, refused where it could replace other evidence.

    ``run`` and the paths in ``sources`` are already resolved.
    """
    from microcosm.build.transport.cli import _STORE, EXPORT_FILENAME

    if output.is_symlink():
        raise ValueError(f"--output is a link: {output}.")
    report = output.resolve()
    if report.exists():
        raise ValueError(f"--output already exists: {report}.")
    if run.is_relative_to(report):
        raise ValueError(f"--output is a directory of the run: {report}.")
    for name, path in sources.items():
        if _within(report, path):
            raise ValueError(f"--output overlaps the input of source {name!r}: {path}.")
    # Some file systems ignore case, so another spelling can name the same file.
    if _STORE in (part.casefold() for part in report.parts):
        raise ValueError(f"--output is inside a graph store: {report}.")
    name = report.name.casefold()
    if name in {*BUILD_FILES, EXPORT_FILENAME} or name.startswith(BUILD_PREFIXES):
        raise ValueError(f"--output has the name of a build output: {report.name}.")
    return report


def write_report(report, destination):
    """Write the report through a temporary file, unless its path is now taken."""
    from microcosm.build.artifact_files import materialize_bytes

    if os.path.lexists(destination):
        raise ValueError(f"--output appeared during the run: {destination}.")
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    materialize_bytes(rendered.encode(), destination)


def main(argv=None):
    from microcosm.build.transport.cli import (
        _check_disjoint,
        _contained_store_root,
        _run,
        _source_argument,
        prepare_transport_build,
        through,
    )
    from microcosm.build.transport.compose import load_transport_spec
    from microcosm.graph import compile_graph
    from microcosm.graph.store import ContentStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=_source_argument, action="append", default=[])
    parser.add_argument("--resume", choices=("auto", "require"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    names = [name for name, _ in args.source]
    if len(names) != len(set(names)):
        parser.error("--source names a source more than once.")
    run = args.out.resolve()
    sources = {name: path.resolve() for name, path in args.source}
    _check_disjoint(run, sources)
    root = _contained_store_root(run)
    destination = report_destination(args.output, run, sources)
    spec = load_transport_spec("be")
    prepared = prepare_transport_build(
        spec,
        sources=sources,
        inventory_store=root,
        resume=args.resume,
    )
    graph = through(prepared.graph, NODE)
    version = compile_graph(graph).versions[NODE]
    manifest = _run(
        graph,
        prepared.registry,
        prepared.sources,
        ContentStore(root, codecs=prepared.registry.codecs),
        args.resume,
        retain_populations=(version,),
    )
    report = frame_report(
        manifest.population(version),
        spec["resources"]["money_normalization"]["columns"],
    )
    report["spec_resource_hashes"] = dict(spec["resource_hashes"])
    write_report(report, destination)
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
