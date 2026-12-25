"""Three small kernels for a pension that surveyed records only stand in for.

``takeup.draw@1``
    One keyed random number per person: ``derive_take_up_draws`` of the
    ``seed_column`` under a key made of ``stream`` and the integer ``seed``, as
    ``takeup.assign_ordered@1`` derives its own. A step that chooses people by
    one draw needs another to rank them: the people it chose all have low draws.

``measure.prorate@1``
    ``amount * numerator / denominator``, and 0 where the denominator is 0 or
    less. The numerator is part of the denominator, so one above it refuses,
    but for rounding.

``pensions.boundary@1``
    Writes and checks six columns, the only ones a later step may read:
    ``receives_legal_pension``, ``legal_pension_receipt_source``,
    ``legal_pension_type``, ``legal_pension_gross_monthly_cents``,
    ``legal_pension_gross_annual_cents`` and ``legal_pension_amount_source``.
    The ``declaration`` is one of two stages. ``receipt`` writes the first
    three. ``amount`` reads them, and writes the other three.

    ``groups`` are people whose pension is computed another way. A group's row
    is ``{name, member_column, supplies}``, where ``supplies`` maps a boundary
    column to the input column that holds the computed value. The receipt stage's
    groups supply the flag, and the amount stage's both cents columns. Either
    may add the type. A member's stand-in values are replaced, and the stage's
    source becomes ``computed``, or ``none`` for a member without a pension.

Messages name columns and row counts, never an amount or a person. Receipts hold
row counts only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from fractions import Fraction

import numpy as np
import pandas as pd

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
)

from . import column_kernels
from . import receipt_contract as receipt_contract_module
from .column_kernels import _ColumnKernel, _columns, _document, _whole_tables
from .graph_inputs import require_params, string_param
from .receipt_contract import receipt_draw_key

__all__ = [
    "MEASURE_PRORATE",
    "MEASURE_PRORATE_REF",
    "PENSIONS_BOUNDARY",
    "PENSIONS_BOUNDARY_REF",
    "PENSION_TYPES",
    "TAKEUP_DRAW",
    "TAKEUP_DRAW_REF",
    "MeasureProrateKernel",
    "PensionsBoundaryKernel",
    "TakeupDrawKernel",
    "register_pension_kernels",
]

TAKEUP_DRAW_REF = "takeup.draw@1"
MEASURE_PRORATE_REF = "measure.prorate@1"
PENSIONS_BOUNDARY_REF = "pensions.boundary@1"

FLAG = "receives_legal_pension"
RECEIPT_SOURCE = "legal_pension_receipt_source"
TYPE = "legal_pension_type"
MONTHLY = "legal_pension_gross_monthly_cents"
ANNUAL = "legal_pension_gross_annual_cents"
AMOUNT_SOURCE = "legal_pension_amount_source"
AGE = "age"

NONE = "none"
COMPUTED = "computed"
US_RECORD = "us_record"
RATE_FILL = "belgian_rate_fill"
US_ORDER = "belgian_bands_us_order"
RANDOM_ORDER = "belgian_bands_random_order"
NOT_KNOWN = "not_known"
PENSION_TYPES = (NONE, "retirement", "survivor", "retirement_and_survivor", NOT_KNOWN)
#: A stand-in pension exists only from this age.
MINIMUM_AGE = 60
#: How far a numerator may pass its denominator by rounding alone.
PART_TOLERANCE = 1 / 10**9

_DTYPES = {
    FLAG: {"bool"},
    RECEIPT_SOURCE: {"string"},
    TYPE: {"string"},
    MONTHLY: {"int64"},
    ANNUAL: {"int64"},
    AMOUNT_SOURCE: {"string"},
}
_FIELDS = {
    "receipt": {
        "stage",
        "flag",
        "record",
        "record_values",
        "age",
        "minimum_age",
        "groups",
        "outputs",
    },
    "amount": {
        "stage",
        "monthly_euros",
        "order_is_us",
        "annual_factor",
        "groups",
        "outputs",
    },
}
_WRITES = {
    "receipt": (FLAG, RECEIPT_SOURCE, TYPE),
    "amount": (MONTHLY, ANNUAL, AMOUNT_SOURCE),
}
_SUPPLIES = {"receipt": {FLAG}, "amount": {MONTHLY, ANNUAL}}


def _reads_exactly(context: KernelContext, ref: str, entity: str, names) -> None:
    read = {
        (item.entity, column) for item in context.node.inputs for column in item.columns
    }
    if read != {(entity, name) for name in names}:
        raise ValueError(f"{ref} reads exactly {sorted(names)} on {entity}.")


def _writes_new(context: KernelContext, ref: str, entity: str, table, dtypes) -> None:
    """The node owns exactly ``dtypes``' columns, all new."""

    outputs = context.node.outputs
    if {(item.entity, item.column) for item in outputs} != {
        (entity, name) for name in dtypes
    }:
        raise ValueError(f"{ref} must own exactly {sorted(dtypes)} on {entity}.")
    if any(
        item.rewrite or item.column in table or item.dtype not in dtypes[item.column]
        for item in outputs
    ):
        raise ValueError(f"{ref} writes only new columns of their own type.")


def _numbers(values: pd.Series, ref: str, name: str) -> np.ndarray:
    """``values`` as finite floats, refusing by column name and row count."""

    if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise ValueError(f"{ref} needs numbers in {name}.")
    missing = int(values.isna().sum())
    if missing:
        raise ValueError(f"{ref} found {missing} missing values in {name}.")
    numbers = values.to_numpy(dtype=np.float64)
    bad = int(np.count_nonzero(~np.isfinite(numbers)))
    if bad:
        raise ValueError(f"{ref} found {bad} non-finite values in {name}.")
    return numbers


def _not_negative(values: pd.Series, ref: str, name: str) -> np.ndarray:
    numbers = _numbers(values, ref, name)
    bad = int(np.count_nonzero(numbers < 0))
    if bad:
        raise ValueError(f"{ref} found {bad} negative values in {name}.")
    return numbers


def _booleans(values: pd.Series, ref: str, name: str) -> np.ndarray:
    missing = int(values.isna().sum())
    if missing:
        raise ValueError(f"{ref} found {missing} missing values in {name}.")
    if not values.map(lambda value: isinstance(value, bool | np.bool_)).all():
        raise ValueError(f"{ref} needs true-or-false values in {name}.")
    return values.to_numpy(dtype=bool)


def _texts(values: pd.Series, ref: str, name: str) -> np.ndarray:
    missing = int(values.isna().sum())
    if missing:
        raise ValueError(f"{ref} found {missing} missing values in {name}.")
    if not values.map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"{ref} needs text in {name}.")
    return values.to_numpy(dtype=object)


class TakeupDrawKernel(_ColumnKernel):
    """``takeup.draw@1``: one keyed number on [0, 1) for each person."""

    ref = TAKEUP_DRAW_REF
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        numeric=Numeric.BITWISE,
        seed_source=SeedSource.KEYED,
        dependencies=("numpy", "pandas", "scipy"),
    )
    _modules = (column_kernels, receipt_contract_module, concepts_module)

    def run(self, context: KernelContext) -> KernelResult:
        require_params(
            context,
            self.ref,
            required=frozenset({"seed_column", "stream", "seed", "output"}),
        )
        seed_column = string_param(context, self.ref, "seed_column")
        stream = string_param(context, self.ref, "stream")
        output = string_param(context, self.ref, "output")
        seed = context.params["seed"]
        if type(seed) is not int:
            raise TypeError(f"{self.ref} parameter 'seed' must be an integer.")
        person = _whole_tables(context, self.ref, ("person",))["person"]
        _reads_exactly(context, self.ref, "person", {seed_column})
        _writes_new(context, self.ref, "person", person, {output: {"float64"}})
        seeds = _numbers(person[seed_column], self.ref, seed_column)
        table = person.loc[:, ["person_id"]].copy()
        table[output] = derive_take_up_draws(seeds, receipt_draw_key(stream, str(seed)))
        return KernelResult(
            columns=_columns(context, self.ref, {"person": table}),
            receipt={"stream": stream, "seed": seed, "rows": len(table)},
        )


class MeasureProrateKernel(_ColumnKernel):
    """``measure.prorate@1``: the part of an amount that goes with a part."""

    ref = MEASURE_PRORATE_REF
    _modules = (column_kernels,)

    def run(self, context: KernelContext) -> KernelResult:
        names = ("entity", "amount", "numerator", "denominator", "output")
        require_params(context, self.ref, required=frozenset(names))
        entity, amount, numerator, denominator, output = (
            string_param(context, self.ref, name) for name in names
        )
        table = _whole_tables(context, self.ref, (entity,))[entity]
        if len({amount, numerator, denominator}) != 3:
            raise ValueError(f"{self.ref} needs three different columns.")
        _reads_exactly(context, self.ref, entity, {amount, numerator, denominator})
        _writes_new(context, self.ref, entity, table, {output: {"float64"}})
        whole = _not_negative(table[amount], self.ref, amount)
        part = _not_negative(table[numerator], self.ref, numerator)
        total = _numbers(table[denominator], self.ref, denominator)
        positive = total > 0
        over = int(np.count_nonzero(positive & (part - total > PART_TOLERANCE * total)))
        if over:
            raise ValueError(
                f"{self.ref} found {over} rows whose {numerator} is above "
                f"their {denominator}."
            )
        values = np.zeros(len(table), dtype=np.float64)
        values[positive] = whole[positive] * part[positive] / total[positive]
        bad = int(np.count_nonzero(~np.isfinite(values)))
        if bad:
            raise ValueError(f"{self.ref} got {bad} non-finite values for {output}.")
        result = table.loc[:, [f"{entity}_id"]].copy()
        result[output] = values
        return KernelResult(
            columns=_columns(context, self.ref, {entity: result}),
            receipt={
                "entity": entity,
                "output": output,
                "rows": len(result),
                "rows_without_denominator": int(np.count_nonzero(~positive)),
            },
        )


def _boundary_error(message: str) -> ValueError:
    return ValueError(f"{PENSIONS_BOUNDARY_REF} {message}")


def _column_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise _boundary_error(f"{field} must name a column.")
    return value


def _check_declaration(declaration: Mapping[str, object]) -> str:
    """Check everything that needs no person, and return the stage."""

    stage = declaration.get("stage")
    if not isinstance(stage, str) or stage not in _FIELDS:
        raise _boundary_error("stage must be receipt or amount.")
    if set(declaration) != _FIELDS[stage]:
        raise _boundary_error(
            f"{stage} stage declares exactly {sorted(_FIELDS[stage])}."
        )
    groups = declaration["groups"]
    if not isinstance(groups, list):
        raise _boundary_error("groups must be a list.")
    names = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {
            "name",
            "member_column",
            "supplies",
        }:
            raise _boundary_error("a group declares name, member_column and supplies.")
        names.append(_column_name(group["name"], "a group's name"))
        _column_name(group["member_column"], "member_column")
        supplies = group["supplies"]
        if not isinstance(supplies, dict) or set(supplies) - {TYPE} != _SUPPLIES[stage]:
            raise _boundary_error(
                f"{stage} group {group['name']!r} supplies exactly "
                f"{sorted(_SUPPLIES[stage])}, and may add {TYPE}."
            )
        columns = [_column_name(value, "supplies") for value in supplies.values()]
        if len({*columns, group["member_column"]}) != len(columns) + 1:
            raise _boundary_error(
                f"group {group['name']!r} reads one column for two things."
            )
    if len(set(names)) != len(names):
        raise _boundary_error("group names must be distinct.")
    if stage == "receipt":
        for field in ("flag", "record", "age"):
            _column_name(declaration[field], field)
        if (
            type(declaration["minimum_age"]) is not int
            or declaration["minimum_age"] != MINIMUM_AGE
        ):
            raise _boundary_error(f"minimum_age must be {MINIMUM_AGE}.")
        values = declaration["record_values"]
        if (
            not isinstance(values, list)
            or not values
            or any(not isinstance(value, str) or not value for value in values)
            or len(set(values)) != len(values)
        ):
            raise _boundary_error("record_values must be distinct labels.")
    else:
        for field in ("monthly_euros", "order_is_us"):
            _column_name(declaration[field], field)
        _annual_factor(declaration)
    if declaration["outputs"] != list(_stage_writes(declaration)):
        raise _boundary_error(
            f"{stage} outputs are {list(_stage_writes(declaration))}, in this order."
        )
    return stage


def _annual_factor(declaration: Mapping[str, object]) -> Fraction:
    text = declaration["annual_factor"]
    # Fraction and Decimal both read more spellings than a plain decimal.
    if not isinstance(text, str) or not re.fullmatch(r"[0-9]+(\.[0-9]+)?", text):
        raise _boundary_error("annual_factor must be a positive decimal in text.")
    factor = Fraction(text)
    if factor == 0:
        raise _boundary_error("annual_factor must be a positive decimal in text.")
    return factor


def _stage_writes(declaration: Mapping[str, object]) -> tuple[str, ...]:
    """The stage's columns. A group of the amount stage may also change the type."""

    writes = _WRITES[declaration["stage"]]
    if declaration["stage"] == "amount" and any(
        TYPE in group["supplies"] for group in declaration["groups"]
    ):
        writes = (*writes, TYPE)
    return writes


def _stage_reads(declaration: Mapping[str, object]) -> set[str]:
    if declaration["stage"] == "receipt":
        reads = {declaration["flag"], declaration["record"], declaration["age"]}
    else:
        reads = {
            declaration["monthly_euros"],
            declaration["order_is_us"],
            FLAG,
            RECEIPT_SOURCE,
            TYPE,
            AGE,
        }
    for group in declaration["groups"]:
        reads |= {group["member_column"], *group["supplies"].values()}
    return reads


def _members(person: pd.DataFrame, groups) -> tuple[np.ndarray, list[np.ndarray]]:
    """Everyone in a group, and each group's own members."""

    masks = [
        _booleans(person[group["member_column"]], PENSIONS_BOUNDARY_REF, name)
        for group in groups
        for name in (group["member_column"],)
    ]
    counts = np.sum(masks, axis=0) if masks else np.zeros(len(person), dtype=int)
    shared = int(np.count_nonzero(counts > 1))
    if shared:
        raise _boundary_error(f"found {shared} rows that are in two groups.")
    return counts > 0, masks


def _supplied_cents(values: pd.Series, name: str) -> np.ndarray:
    """Whole, non-negative cents that never pass through a rounded float."""

    if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise _boundary_error(f"needs numbers in {name}.")
    missing = int(values.isna().sum())
    if missing:
        raise _boundary_error(f"found {missing} members with no value in {name}.")
    cents = values.tolist()
    bad = sum(not (0 <= value < 2**63 and value == int(value)) for value in cents)
    if bad:
        raise _boundary_error(f"found {bad} values in {name} that are not whole cents.")
    return np.array([int(value) for value in cents], dtype=np.int64)


def _check_labels(labels: np.ndarray, has: np.ndarray, name: str, allowed) -> None:
    unknown = int(sum(label not in allowed for label in labels))
    if unknown:
        raise _boundary_error(f"found {unknown} rows with an unknown label in {name}.")
    wrong = int(np.count_nonzero((labels == NONE) == has))
    if wrong:
        raise _boundary_error(f"found {wrong} rows where {name} disagrees with {FLAG}.")


def _check_stand_in_age(stand_in: np.ndarray, age: np.ndarray, name: str) -> None:
    young = int(np.count_nonzero(stand_in & (age < MINIMUM_AGE)))
    if young:
        raise _boundary_error(
            f"found {young} rows under {MINIMUM_AGE} with a stand-in {name}."
        )


def _replace_types(person, groups, masks, types: np.ndarray) -> None:
    for group, mask in zip(groups, masks, strict=True):
        if TYPE in group["supplies"]:
            name = group["supplies"][TYPE]
            types[mask] = _texts(person[name][mask], PENSIONS_BOUNDARY_REF, name)


def _receipt_stage(person: pd.DataFrame, declaration) -> dict[str, np.ndarray]:
    ref, groups = PENSIONS_BOUNDARY_REF, declaration["groups"]
    has = _booleans(person[declaration["flag"]], ref, declaration["flag"]).copy()
    records = _texts(person[declaration["record"]], ref, declaration["record"])
    age = _numbers(person[declaration["age"]], ref, declaration["age"])
    computed, masks = _members(person, groups)
    for group, mask in zip(groups, masks, strict=True):
        name = group["supplies"][FLAG]
        has[mask] = _booleans(person[name][mask], ref, name)
    source = np.where(np.isin(records, declaration["record_values"]), US_RECORD, "")
    source = source.astype(object)
    source[source == ""] = RATE_FILL
    source[computed] = COMPUTED
    source[~has] = NONE
    types = np.where(has, NOT_KNOWN, NONE).astype(object)
    _replace_types(person, groups, masks, types)
    _check_labels(source, has, RECEIPT_SOURCE, {NONE, US_RECORD, RATE_FILL, COMPUTED})
    _check_labels(types, has, TYPE, PENSION_TYPES)
    _check_stand_in_age(
        np.isin(source, [US_RECORD, RATE_FILL]), age, "pension in " + RECEIPT_SOURCE
    )
    return {FLAG: has, RECEIPT_SOURCE: source, TYPE: types}


def _amount_stage(person: pd.DataFrame, declaration) -> dict[str, np.ndarray]:
    ref, groups = PENSIONS_BOUNDARY_REF, declaration["groups"]
    has = _booleans(person[FLAG], ref, FLAG)
    receipt = _texts(person[RECEIPT_SOURCE], ref, RECEIPT_SOURCE)
    types = _texts(person[TYPE], ref, TYPE).copy()
    age = _numbers(person[AGE], ref, AGE)
    computed, masks = _members(person, groups)
    euros_name = declaration["monthly_euros"]
    euros = _not_negative(person[euros_name], ref, euros_name)
    us_order = _booleans(
        person[declaration["order_is_us"]], ref, declaration["order_is_us"]
    )
    # Before rounding: a trace of money under half a cent is a disagreement too.
    stray = int(np.count_nonzero(~computed & ~has & (euros > 0)))
    if stray:
        raise _boundary_error(
            f"found {stray} rows with an amount in {euros_name} and no pension."
        )
    factor = _annual_factor(declaration)
    # The year in cents must fit in an int64, with room for rounding.
    large = int(np.count_nonzero(~computed & (euros * 100 * float(factor) >= 2**62)))
    if large:
        raise _boundary_error(
            f"found {large} rows too large for cents in {euros_name}."
        )
    monthly = np.zeros(len(person), dtype=np.int64)
    annual = np.zeros(len(person), dtype=np.int64)
    # Fraction rounds exact halves to even; a float product would lose them.
    for row in np.flatnonzero(~computed & has):
        cents = round(Fraction(float(euros[row])) * 100)
        monthly[row] = cents
        annual[row] = round(cents * factor)
    for group, mask in zip(groups, masks, strict=True):
        for column, values in ((MONTHLY, monthly), (ANNUAL, annual)):
            name = group["supplies"][column]
            values[mask] = _supplied_cents(person[name][mask], name)
    source = np.where(us_order, US_ORDER, RANDOM_ORDER).astype(object)
    source[computed] = COMPUTED
    source[~has] = NONE
    _replace_types(person, groups, masks, types)
    for problem, wrong in (
        (f"{FLAG} disagrees with {MONTHLY}", has != (monthly > 0)),
        (
            f"only one of {MONTHLY} and {ANNUAL} is above zero",
            (monthly > 0) != (annual > 0),
        ),
        (
            f"{RECEIPT_SOURCE} is computed and the amount is a stand-in",
            (receipt == COMPUTED) & (source != COMPUTED) & has,
        ),
    ):
        count = int(np.count_nonzero(wrong))
        if count:
            raise _boundary_error(f"found {count} rows where {problem}.")
    _check_labels(receipt, has, RECEIPT_SOURCE, {NONE, US_RECORD, RATE_FILL, COMPUTED})
    _check_labels(types, has, TYPE, PENSION_TYPES)
    _check_labels(source, has, AMOUNT_SOURCE, {NONE, US_ORDER, RANDOM_ORDER, COMPUTED})
    # The amount may be computed and the receipt still a stand-in, so both count.
    for labels, stand_ins, name in (
        (source, [US_ORDER, RANDOM_ORDER], "amount in " + AMOUNT_SOURCE),
        (receipt, [US_RECORD, RATE_FILL], "pension in " + RECEIPT_SOURCE),
    ):
        _check_stand_in_age(np.isin(labels, stand_ins), age, name)
    return {MONTHLY: monthly, ANNUAL: annual, AMOUNT_SOURCE: source, TYPE: types}


class PensionsBoundaryKernel(_ColumnKernel):
    """``pensions.boundary@1``: the six columns a pension crosses over in."""

    ref = PENSIONS_BOUNDARY_REF
    _modules = (column_kernels,)

    def run(self, context: KernelContext) -> KernelResult:
        require_params(
            context,
            self.ref,
            required=frozenset({"declaration", "declaration_sha256"}),
        )
        declaration = _document(context, self.ref, "declaration")
        stage = _check_declaration(declaration)
        person = _whole_tables(context, self.ref, ("person",))["person"]
        _reads_exactly(context, self.ref, "person", _stage_reads(declaration))
        writes = _stage_writes(declaration)
        outputs = context.node.outputs
        if [(item.entity, item.column) for item in outputs] != [
            ("person", name) for name in writes
        ]:
            raise _boundary_error(f"must own exactly {list(writes)}, in this order.")
        for item in outputs:
            # Only the amount stage's type exists already.
            rewrite = stage == "amount" and item.column == TYPE
            if (
                item.rewrite is not rewrite
                or (item.column in person) is not rewrite
                or item.dtype not in _DTYPES[item.column]
            ):
                raise _boundary_error(
                    f"writes {item.column} as {sorted(_DTYPES[item.column])[0]}, "
                    f"{'rewritten' if rewrite else 'new'}."
                )
        values = (_receipt_stage if stage == "receipt" else _amount_stage)(
            person, declaration
        )
        table = person.loc[:, ["person_id"]].copy()
        for name in writes:
            table[name] = values[name]
        source = values[RECEIPT_SOURCE if stage == "receipt" else AMOUNT_SOURCE]

        def counts(labels):
            names, rows = np.unique(labels.astype(str), return_counts=True)
            return dict(zip(names.tolist(), rows.tolist(), strict=True))

        return KernelResult(
            columns=_columns(context, self.ref, {"person": table}),
            receipt={
                "stage": stage,
                "rows": len(table),
                "rows_by_source": counts(source),
                "rows_by_type": counts(values[TYPE]),
            },
        )


TAKEUP_DRAW = TakeupDrawKernel()
MEASURE_PRORATE = MeasureProrateKernel()
PENSIONS_BOUNDARY = PensionsBoundaryKernel()


def register_pension_kernels(registry: KernelRegistry) -> KernelRegistry:
    """Register the three pension kernels explicitly and idempotently."""

    for kernel in (TAKEUP_DRAW, MEASURE_PRORATE, PENSIONS_BOUNDARY):
        registry.register(kernel)
    return registry
