"""``transport.positive_flags@1``: is a declared amount above zero?

The kernel reads one entity's declared amount columns and writes one boolean
column for each. It never writes an amount, never names one in a message and
never records one in its receipt, which holds row counts only. A missing or
non-finite amount refuses.

``compose._money_producer_gaps`` exempts this kernel by name, so it may read a
donor money column before that column's producer. Whether an amount is above
zero does not depend on its currency or price year. (Normalization rounds to
cents, so a positive amount under half a cent is true here and zero there.)
The exemption covers the whole node, so the kernel holds its node to the
columns it declares: each input slice names declared amount columns only, and
every output is a new boolean column. Composition checks the outputs before the
build; the kernel checks both when it runs.

The ``flags`` parameter is one canonical JSON object, ``{flag column: amount
column}``, for the entity the ``entity`` parameter names.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.graph import KernelContext, KernelRegistry, KernelResult

from . import column_kernels
from .column_kernels import _ColumnKernel, _columns, _whole_tables
from .graph_inputs import canonical_document_param, require_params, string_param

__all__ = [
    "POSITIVE_FLAGS_REF",
    "TRANSPORT_POSITIVE_FLAGS",
    "TransportPositiveFlagsKernel",
    "register_positive_flags_kernel",
]

POSITIVE_FLAGS_REF = "transport.positive_flags@1"


def _is_positive(values: pd.Series, name: str) -> np.ndarray:
    """``values > 0``, refusing by column name and never by value."""

    if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise ValueError(f"{POSITIVE_FLAGS_REF} needs numeric amounts in {name}.")
    if values.isna().any():
        raise ValueError(f"{POSITIVE_FLAGS_REF} found a missing amount in {name}.")
    amounts = values.to_numpy(dtype=np.float64)
    if not np.isfinite(amounts).all():
        raise ValueError(f"{POSITIVE_FLAGS_REF} found a non-finite amount in {name}.")
    return amounts > 0


class TransportPositiveFlagsKernel(_ColumnKernel):
    """``transport.positive_flags@1``: booleans only, never an amount."""

    ref = POSITIVE_FLAGS_REF
    _modules = (column_kernels,)

    def run(self, context: KernelContext) -> KernelResult:
        require_params(context, self.ref, required=frozenset({"entity", "flags"}))
        entity = string_param(context, self.ref, "entity")
        flags = canonical_document_param(context, self.ref, "flags")
        if not flags or any(
            not isinstance(name, str) or not name for name in flags.values()
        ):
            raise ValueError(f"{self.ref} flags name one amount column for each flag.")
        table = _whole_tables(context, self.ref, (entity,))[entity]
        # The money check exempts the whole node, so the node may read
        # nothing beyond the amounts it declares.
        read = {
            (item.entity, column)
            for item in context.node.inputs
            for column in item.columns
        }
        if read != {(entity, name) for name in flags.values()}:
            raise ValueError(
                f"{self.ref} reads exactly its declared {entity} amount columns."
            )
        if {(item.entity, item.column) for item in context.node.outputs} != {
            (entity, flag) for flag in flags
        }:
            raise ValueError(f"{self.ref} must own exactly its declared flags.")
        if any(
            item.rewrite or item.dtype not in {None, "bool", "boolean"}
            for item in context.node.outputs
        ):
            raise ValueError(f"{self.ref} writes only new true-or-false columns.")
        existing = sorted(set(flags) & set(table.columns))
        if existing:
            raise ValueError(f"{self.ref} flags already exist: {existing}.")
        result = table.loc[:, [f"{entity}_id"]].copy()
        for flag, name in flags.items():
            result[flag] = _is_positive(table[name], f"{entity}.{name}")
        return KernelResult(
            columns=_columns(context, self.ref, {entity: result}),
            receipt={
                "entity": entity,
                "flags": {
                    flag: {
                        "amount_column": name,
                        "rows": len(result),
                        "rows_true": int(result[flag].sum()),
                    }
                    for flag, name in flags.items()
                },
            },
        )


TRANSPORT_POSITIVE_FLAGS = TransportPositiveFlagsKernel()


def register_positive_flags_kernel(registry: KernelRegistry) -> KernelRegistry:
    """Register ``transport.positive_flags@1`` explicitly and idempotently."""
    registry.register(TRANSPORT_POSITIVE_FLAGS)
    return registry
