"""``transport.quantile_map@3``: ``@2`` for the people a flag names.

The kernel reads two more columns than ``@2``. ``flag_column`` is true for the
people who must end with an amount. ``fill_column`` gives a flagged person who
has no amount (exactly zero) a place in the order. Before the map:

- a person who is not flagged gets zero, whatever amount they had;
- a flagged person with no amount gets their fill value, which must be finite
  and above zero;
- a flagged person with an amount keeps it.

``@2``'s own ``run`` then maps the prepared column, so no second fit or
interpolation exists. A fill value is only a place in the order: the mapped
amount comes from the bands. Afterwards the kernel refuses if a flagged person
ends at or below zero or anyone else ends above zero.

When the flag is true for exactly the people with a positive amount, the
prepared column is the input column, and the output is ``@2``'s byte for byte.
A negative amount would break that (``@2`` maps it, the flag would erase it),
so it refuses, as does a missing or non-finite one.
"""

from __future__ import annotations

from dataclasses import replace
from math import fsum

import numpy as np
import pandas as pd

import microcosm.build.tail_estimators as tail_estimators_module
import microcosm.frame.transport as transport_module
from microcosm.graph import (
    KernelBase,
    KernelContext,
    KernelRegistry,
    KernelResult,
    source_hash,
)

from . import graph_inputs, population_kernels, quantile_kernels, target_kernels
from .graph_inputs import canonical_document_param, require_params, string_param
from .population_kernels import _whole_rows
from .quantile_kernels import TRANSPORT_QUANTILE_MAP_V2

__all__ = [
    "QUANTILE_MAP_V3_REF",
    "TRANSPORT_QUANTILE_MAP_V3",
    "TransportQuantileMapV3Kernel",
    "flagged_amounts",
    "register_flagged_quantile_kernels",
]

QUANTILE_MAP_V3_REF = "transport.quantile_map@3"


def _amounts(values: pd.Series, name: str) -> np.ndarray:
    if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise ValueError(f"{QUANTILE_MAP_V3_REF} needs numeric values in {name!r}.")
    return values.to_numpy(dtype=np.float64, na_value=np.nan)


def flagged_amounts(
    amounts: np.ndarray, flag: np.ndarray, fill: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The column ``@2`` ranks, and the rows it filled and the rows it zeroed."""

    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError(
            f"{QUANTILE_MAP_V3_REF} needs finite, non-negative amounts for everyone."
        )
    filled = flag & (amounts == 0)
    zeroed = ~flag & (amounts != 0)
    if not np.isfinite(fill[filled]).all() or (fill[filled] <= 0).any():
        raise ValueError(
            f"{QUANTILE_MAP_V3_REF} needs a finite fill value above zero for every "
            "flagged person with no amount."
        )
    prepared = amounts.copy()
    prepared[filled] = fill[filled]
    prepared[zeroed] = 0
    return prepared, filled, zeroed


class TransportQuantileMapV3Kernel(KernelBase):
    """``transport.quantile_map@3``: ``@2`` with a flag and a fill column."""

    ref = QUANTILE_MAP_V3_REF
    capabilities = TRANSPORT_QUANTILE_MAP_V2.capabilities

    def implementation_hash(self) -> str:
        return source_hash(
            type(self),
            quantile_kernels,
            tail_estimators_module,
            population_kernels,
            graph_inputs,
            target_kernels,
            transport_module,
            *target_kernels._COMPILE_MODULES,
            dependencies=self.capabilities.dependencies,
        )

    def run(self, context: KernelContext) -> KernelResult:
        added = frozenset({"flag_column", "fill_column"})
        require_params(
            context,
            self.ref,
            required=added
            | {"entity", "column", "bands", "interpolation", "bands_sha256"},
            optional=frozenset(
                {"component_column", "aggregate_entity", "first_band_below"}
            ),
        )
        _whole_rows(context, self.ref)
        entity = string_param(context, self.ref, "entity")
        column = string_param(context, self.ref, "column")
        flag_column = string_param(context, self.ref, "flag_column")
        fill_column = string_param(context, self.ref, "fill_column")
        names = (column, flag_column, fill_column)
        if len(set(names)) != len(names):
            raise ValueError(
                f"{self.ref} needs three different amount, flag and fill columns."
            )
        if entity not in context.tables:
            raise ValueError(f"{self.ref} needs the {entity!r} table.")
        table = context.tables[entity]
        missing = sorted(set(names) - set(table.columns))
        if missing:
            raise ValueError(f"{self.ref} cannot read {entity} columns {missing}.")
        flag = table[flag_column]
        if str(flag.dtype) not in {"bool", "boolean"} or flag.isna().any():
            raise ValueError(f"{self.ref} needs a true or false flag for everyone.")
        flag = flag.to_numpy(dtype=bool)
        prepared, filled, zeroed = flagged_amounts(
            _amounts(table[column], column),
            flag,
            _amounts(table[fill_column], fill_column),
        )
        if "first_band_below" in context.params:
            self._check_first_band(context, entity, flag, prepared)
            added |= {"first_band_below"}
        result = TRANSPORT_QUANTILE_MAP_V2.run(
            replace(
                context,
                params={
                    name: value
                    for name, value in context.params.items()
                    if name not in added
                },
                tables={**context.tables, entity: table.assign(**{column: prepared})},
            )
        )
        mapped = result.columns[entity, column].to_numpy()
        if not (mapped[flag] > 0).all():
            raise ValueError(f"{self.ref} left a flagged person without an amount.")
        if (mapped[~flag] > 0).any():
            raise ValueError(f"{self.ref} gave an amount to a person not flagged.")
        return replace(
            result,
            receipt={
                **result.receipt,
                "flagged": {
                    "rows": len(flag),
                    "rows_flagged": int(flag.sum()),
                    "rows_filled": int(filled.sum()),
                    "rows_zeroed": int(zeroed.sum()),
                },
            },
        )

    def _check_first_band(self, context, entity, flag, prepared):
        """Check the full weight below a key before assigning midpoint ranks."""
        limit = context.params["first_band_below"]
        if (
            type(limit) not in (float, int)
            or not np.isfinite(limit)
            or limit <= 0
            or "component_column" in context.params
            or "aggregate_entity" in context.params
        ):
            raise ValueError(
                "first_band_below needs a positive key and a single distribution."
            )
        document = canonical_document_param(context, self.ref, "bands")
        surface = context.artifacts.get("surface")
        if (
            set(document) != {"bands"}
            or surface is None
            or surface.type != target_kernels.TARGET_SURFACE_TYPE
        ):
            raise ValueError(
                "first_band_below needs one band list and a target surface."
            )
        bands = population_kernels._surface_bands(
            document, target_kernels.decode_target_surface(surface.payload), unit=entity
        )
        weights = context.weights[entity].values
        total = fsum(weights[flag])
        if (
            total
            and fsum(weights[flag & (prepared < limit)]) / total > bands[0]["share"]
        ):
            raise ValueError(
                "The weight below the key exceeds the first band's capacity."
            )


TRANSPORT_QUANTILE_MAP_V3 = TransportQuantileMapV3Kernel()


def register_flagged_quantile_kernels(registry: KernelRegistry) -> KernelRegistry:
    """Register ``transport.quantile_map@3`` explicitly and idempotently."""
    registry.register(TRANSPORT_QUANTILE_MAP_V3)
    return registry
