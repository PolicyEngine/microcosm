"""``takeup.assign_ordered@1``: choose people cell by cell, in a declared order.

The kernel writes a boolean person flag. Each declared cell gets a rate from
the compiled reference surface, and the kernel takes that share of the cell's
weighted people: class 1 first, then class 2, and so on. Within a class it
orders people by a keyed random number.

The ``assignment`` parameter is one canonical JSON object:

``seed_column``, ``seed``, ``stream``
    A person's random number is ``derive_take_up_draws`` of their
    ``seed_column`` value under a key made of ``stream`` and the integer
    ``seed``. CREATE's ``take_up_seed`` comes from the surveyed source person,
    so every copy of one person gets the same number. Exact ties, which copies
    always are, take ``keyed_tie_order``'s order on ``person_id``.
``class_column``, ``classes``, ``barred_class``
    An integer column, the classes in fill order (strictly ascending, from 1
    or above) and the class that is never chosen (``null`` for none).
``input_domains``
    The domain of every column a predicate reads, as ``calibration.prepare@1``
    declares them (``{"age": {"kind": "nonnegative_integer"}}``).
``eligible``
    Predicates naming who may be chosen, or ``null`` for everyone.
``cells``
    Rows of ``name``, ``predicates``, ``numerator`` and ``denominator``. The
    cells must hold each eligible person exactly once and nobody else. The two
    lists name surface references.
``mode``
    ``ordered``, or ``control``, which ignores the classes and draws at random
    inside each cell. Barred people stay barred in both.
``outputs``
    The ``flag`` and ``class`` columns, and optionally a ``draw`` column.

A cell's rate is the mean of its numerator rows over the mean of its
denominator rows. The number wanted is that rate times the weighted number of
people in the cell, barred people included. People are indivisible, so the
kernel takes the run of people, from the front of the order, whose weight is
nearest the number wanted. That is within half of one person's weight. On a
tie, up to rounding, it takes the shorter run, so a person of zero weight at
the end of a run is left out. If the people who are not barred weigh less than the
number wanted, the node stops.

The ``class`` output is the class of each eligible person and 0 for everyone
else, in both modes; with the flag it says which class each chosen person came
from.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from microcosm.build import calibration_predicates as calibration_predicates_module
from microcosm.build import stochastic_assignment as stochastic_assignment_module
from microcosm.build.calibration_predicates import (
    predicate_mask,
    validate_calibration_inputs,
)
from microcosm.build.stochastic_assignment import keyed_tie_order
from microcosm.frame import concepts as concepts_module
from microcosm.frame.concepts import derive_take_up_draws
from microcosm.graph import (
    Capabilities,
    Determinism,
    KernelContext,
    KernelRegistry,
    KernelResult,
    Numeric,
    SeedSource,
    source_hash,
)

from . import artifact_types, column_kernels, graph_inputs, target_kernels
from . import receipt_contract as receipt_contract_module
from .artifact_types import TARGET_SURFACE_TYPE
from .column_kernels import _ColumnKernel, _columns, _document, _whole_tables
from .graph_inputs import require_params
from .receipt_contract import RECEIPT_RELATIVE_TOLERANCE, receipt_draw_key
from .target_kernels import decode_target_surface

__all__ = [
    "ASSIGN_ORDERED_REF",
    "TAKEUP_ASSIGN_ORDERED",
    "TakeupAssignOrderedKernel",
    "assign_ordered",
    "cell_rate",
    "register_ordered_take_up_kernel",
    "validate_ordered_assignment",
]

ASSIGN_ORDERED_REF = "takeup.assign_ordered@1"
_MODES = ("ordered", "control")
_FIELDS = frozenset(
    {
        "seed_column",
        "seed",
        "stream",
        "class_column",
        "classes",
        "barred_class",
        "input_domains",
        "eligible",
        "cells",
        "mode",
        "outputs",
    }
)
_CELL_FIELDS = frozenset({"name", "predicates", "numerator", "denominator"})


def _refuse(message: str) -> ValueError:
    return ValueError(f"{ASSIGN_ORDERED_REF} {message}")


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise _refuse(f"{name} must be non-empty text.")
    return value


def _reference_list(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise _refuse(f"{name} must be a non-empty list of references.")
    names = [_text(item, name) for item in value]
    repeated = sorted({item for item in names if names.count(item) > 1})
    if repeated:
        raise _refuse(f"{name} lists duplicate rows {repeated}.")
    return names


def validate_ordered_assignment(assignment: Mapping[str, object]) -> None:
    """Check everything in the declaration that needs no person or surface."""

    if set(assignment) != _FIELDS:
        raise _refuse(f"assignment declares exactly {sorted(_FIELDS)}.")
    for name in ("seed_column", "stream", "class_column"):
        _text(assignment[name], name)
    if type(assignment["seed"]) is not int:
        raise _refuse("seed must be an integer.")
    if assignment["mode"] not in _MODES:
        raise _refuse(f"mode must be one of {list(_MODES)}.")
    classes, barred = assignment["classes"], assignment["barred_class"]
    if (
        not isinstance(classes, list)
        or not classes
        or any(type(code) is not int or code < 1 for code in classes)
        or any(b <= a for a, b in zip(classes, classes[1:], strict=False))
    ):
        raise _refuse("classes must be ascending integers from 1 or above.")
    if barred is not None and (
        type(barred) is not int or barred < 1 or barred in classes
    ):
        raise _refuse("barred_class must be null or a separate positive integer.")
    if (
        not isinstance(assignment["input_domains"], dict)
        or not (assignment["input_domains"])
    ):
        raise _refuse("input_domains must declare every predicate column.")
    cells = assignment["cells"]
    if not isinstance(cells, list) or not cells:
        raise _refuse("cells must be a non-empty list.")
    names = []
    for cell in cells:
        if not isinstance(cell, dict) or set(cell) != _CELL_FIELDS:
            raise _refuse(f"a cell declares exactly {sorted(_CELL_FIELDS)}.")
        names.append(_text(cell["name"], "cell name"))
        for side in ("numerator", "denominator"):
            _reference_list(cell[side], f"cell {cell['name']!r} {side}")
    if len(set(names)) != len(names):
        raise _refuse("cell names must be distinct.")
    outputs = assignment["outputs"]
    if (
        not isinstance(outputs, dict)
        or not {"flag", "class"} <= set(outputs)
        or set(outputs) - {"flag", "class", "draw"}
    ):
        raise _refuse("outputs declare flag, class and optionally draw.")
    columns = [_text(value, "output column") for value in outputs.values()]
    if len(set(columns)) != len(columns):
        raise _refuse("output columns must be distinct.")


def _mean(rows: Sequence[object], names: Sequence[str], label: str):
    """The mean of the named surface rows, and their one unit."""

    values, units = [], set()
    for name in names:
        matches = [row for row in rows if row.name == name]
        if not matches:
            raise _refuse(f"{label} row {name!r} is missing from the surface.")
        if len(matches) > 1:
            raise _refuse(f"{label} row {name!r} is a duplicate in the surface.")
        (row,) = matches
        value = float(row.value)
        if not math.isfinite(value):
            raise _refuse(f"{label} row {name!r} is not finite.")
        if value < 0:
            raise _refuse(f"{label} row {name!r} is negative.")
        if row.entity != "person":
            raise _refuse(f"{label} row {name!r} does not count persons.")
        unit = row.metadata.get("ledger_measure_unit")
        if not isinstance(unit, str) or not unit:
            raise _refuse(f"{label} row {name!r} states no unit.")
        values.append(value)
        units.add(unit)
    if len(units) != 1:
        raise _refuse(f"{label} rows have different units {sorted(units)}.")
    return math.fsum(values) / len(values), units.pop()


def cell_rate(cell: Mapping[str, object], rows: Sequence[object]) -> float:
    """Mean of the numerator rows over mean of the denominator rows."""

    label = f"cell {cell['name']!r}"
    top, top_unit = _mean(rows, cell["numerator"], f"{label} numerator")
    bottom, bottom_unit = _mean(rows, cell["denominator"], f"{label} denominator")
    if top_unit != bottom_unit:
        raise _refuse(
            f"{label} divides {top_unit!r} rows by {bottom_unit!r} rows: "
            "different units."
        )
    if bottom <= 0:
        raise _refuse(f"{label} has a zero denominator.")
    rate = top / bottom
    if not rate <= 1:
        raise _refuse(f"{label} has a rate above 1: {rate!r}.")
    return rate


def _cell_masks(
    person: pd.DataFrame, assignment: Mapping[str, object]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Who is eligible, and each cell's members, through the shared predicates."""

    domains = assignment["input_domains"]
    declared = [(cell["name"], cell["predicates"]) for cell in assignment["cells"]]
    validate_calibration_inputs(
        {"person": person},
        {
            "schema_version": 1,
            "required_inputs": {"person": sorted(domains)},
            "input_domains": {"person": domains},
            "columns": [name for name, _ in declared],
        },
    )

    def mask(name, predicates):
        return predicate_mask(
            person, predicates, entity="person", name=name, validated_inputs=domains
        )

    eligible = (
        np.ones(len(person), dtype=bool)
        if assignment["eligible"] is None
        else mask("eligible", assignment["eligible"])
    )
    members = [mask(name, predicates) for name, predicates in declared]
    covered = np.sum(members, axis=0)
    for problem, count in (
        ("no cell", int(np.count_nonzero(eligible & (covered == 0)))),
        ("more than one cell", int(np.count_nonzero(eligible & (covered > 1)))),
    ):
        if count:
            raise _refuse(f"{count} eligible person rows are in {problem}.")
    outside = int(np.count_nonzero(~eligible & (covered > 0)))
    if outside:
        raise _refuse(f"cells hold {outside} person rows that are not eligible.")
    return eligible, members


def _person_classes(
    person: pd.DataFrame, assignment: Mapping[str, object], eligible: np.ndarray
) -> np.ndarray:
    name = assignment["class_column"]
    if name not in person:
        raise _refuse(f"cannot read the class column {name!r}.")
    column = person[name]
    if not pd.api.types.is_integer_dtype(column.dtype) or column[eligible].isna().any():
        raise _refuse(f"needs an integer class in {name!r} for every eligible person.")
    codes = np.zeros(len(person), dtype=np.int64)
    codes[eligible] = column[eligible].to_numpy(dtype=np.int64)
    known = {*assignment["classes"], assignment["barred_class"]} - {None}
    unknown = sorted(set(np.unique(codes[eligible]).tolist()) - known)
    if unknown:
        raise _refuse(f"found undeclared classes {unknown} in {name!r}.")
    return codes


def _nearest_run(weights: np.ndarray, wanted: float) -> int:
    """How many people, from the front, weigh nearest ``wanted`` together."""

    totals = np.concatenate([[0], np.cumsum(weights)])
    # argmin returns the first minimum, so a tie takes the shorter run, unless
    # rounding moved ``wanted`` off the tie.
    return int(np.argmin(np.abs(totals - wanted)))


def assign_ordered(
    person: pd.DataFrame,
    assignment: Mapping[str, object],
    *,
    weights: np.ndarray,
    rows: Sequence[object],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fill every cell in class order and return the columns and the receipt.

    ``rows`` are the surface's compiled targets. The result depends on each
    person's id, seed, class, predicate inputs and weight, not on row order.
    """

    validate_ordered_assignment(assignment)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        weights.shape != (len(person),)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise _refuse("weights must be aligned, finite and non-negative.")
    outputs = assignment["outputs"]
    existing = sorted(set(outputs.values()) & set(person.columns))
    if existing:
        raise _refuse(f"outputs already exist: {existing}.")
    if assignment["seed_column"] not in person:
        raise _refuse(f"cannot read the seed column {assignment['seed_column']!r}.")
    # Every rate is checked before any person is chosen.
    rates = [cell_rate(cell, rows) for cell in assignment["cells"]]
    eligible, members = _cell_masks(person, assignment)
    codes = _person_classes(person, assignment, eligible)
    seed, stream = assignment["seed"], assignment["stream"]
    draws = derive_take_up_draws(
        person[assignment["seed_column"]].to_numpy(),
        receipt_draw_key(stream, str(seed)),
    )
    order = keyed_tie_order(
        draws, person["person_id"].to_numpy(), seed=seed, salt=stream
    )
    ordered = assignment["mode"] == "ordered"
    if ordered:
        # A stable sort keeps the keyed order inside each class.
        order = order[np.argsort(codes[order], kind="stable")]
    barred = eligible & (codes == (assignment["barred_class"] or 0))
    chosen = np.zeros(len(person), dtype=bool)

    def mass(mask: np.ndarray) -> float:
        return math.fsum(weights[mask].tolist())

    audit = []
    for cell, rate, member in zip(assignment["cells"], rates, members, strict=True):
        people = mass(member)
        wanted = rate * people
        candidates = order[(member & ~barred)[order]]
        available = math.fsum(weights[candidates].tolist())
        shortfall = wanted - available
        # Rounding alone must not stop a cell that wants exactly everyone.
        if shortfall > RECEIPT_RELATIVE_TOLERANCE * people:
            raise _refuse(
                f"cell {cell['name']!r} runs out of people: it wants {wanted!r}, "
                f"has {available!r} who are not barred, and is short by "
                f"{shortfall!r}."
            )
        chosen[candidates[: _nearest_run(weights[candidates], wanted)]] = True
        audit.append(
            {
                "cell": cell["name"],
                "rate": rate,
                "numerator": list(cell["numerator"]),
                "denominator": list(cell["denominator"]),
                "people": people,
                "wanted": wanted,
                "got": mass(member & chosen),
                "classes": [
                    {
                        "class": code,
                        "available": mass(member & (codes == code)),
                        "taken": mass(member & chosen & (codes == code)),
                        "rows_available": int((member & (codes == code)).sum()),
                        "rows_taken": int((member & chosen & (codes == code)).sum()),
                    }
                    for code in assignment["classes"]
                ],
                "barred": mass(member & barred),
                "rows_barred": int((member & barred).sum()),
            }
        )
    table = person.loc[:, ["person_id"]].copy()
    table[outputs["flag"]] = chosen
    table[outputs["class"]] = codes
    if "draw" in outputs:
        table[outputs["draw"]] = draws
    return table, {
        "mode": assignment["mode"],
        "seed": seed,
        "stream": stream,
        "cells": audit,
    }


class TakeupAssignOrderedKernel(_ColumnKernel):
    """``takeup.assign_ordered@1``: quota by cell, order by class then draw."""

    ref = ASSIGN_ORDERED_REF
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        numeric=Numeric.BITWISE,
        seed_source=SeedSource.KEYED,
        dependencies=("numpy", "pandas", "scipy"),
    )

    def implementation_hash(self) -> str:
        return source_hash(
            type(self),
            artifact_types,
            column_kernels,
            graph_inputs,
            receipt_contract_module,
            calibration_predicates_module,
            stochastic_assignment_module,
            concepts_module,
            target_kernels,
            *target_kernels._COMPILE_MODULES,
            dependencies=self.capabilities.dependencies,
        )

    def run(self, context: KernelContext) -> KernelResult:
        require_params(
            context,
            self.ref,
            required=frozenset({"assignment", "assignment_sha256"}),
        )
        assignment = _document(context, self.ref, "assignment")
        validate_ordered_assignment(assignment)
        person = _whole_tables(
            context, self.ref, ("person",), artifact_aliases=frozenset({"surface"})
        )["person"]
        artifact = context.artifacts.get("surface")
        if artifact is None or artifact.type != TARGET_SURFACE_TYPE:
            raise _refuse("reads the typed target surface under alias 'surface'.")
        if "person" not in context.weights:
            raise _refuse("needs person weights.")
        if {(item.entity, item.column) for item in context.node.outputs} != {
            ("person", name) for name in assignment["outputs"].values()
        }:
            raise _refuse("must own exactly the assignment's outputs.")
        table, receipt = assign_ordered(
            person,
            assignment,
            weights=context.weights["person"].values,
            rows=decode_target_surface(artifact.payload).registry.specs,
        )
        return KernelResult(
            columns=_columns(context, self.ref, {"person": table}), receipt=receipt
        )


TAKEUP_ASSIGN_ORDERED = TakeupAssignOrderedKernel()


def register_ordered_take_up_kernel(registry: KernelRegistry) -> KernelRegistry:
    """Register ``takeup.assign_ordered@1`` explicitly and idempotently."""
    registry.register(TAKEUP_ASSIGN_ORDERED)
    return registry
