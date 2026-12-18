"""The seam between a firm build and a rule engine.

A firm build does not compute taxes itself. It hands a firm table to a rule
engine (a country model, or a cross-check) and reads back named per-firm
outputs, keyed by firm id. The seam is the same for every country:

- a :class:`FirmRules` implementation's ``evaluate(firms, *, period)``
  returns :class:`FirmRuleOutputs`;
- :func:`align_rule_outputs` puts the outputs back in the build's row order,
  refusing a missing, repeated or unrequested firm id, and any id that a
  conversion to a signed 64-bit integer would change;
- :func:`weighted_totals` sums a per-firm output table by firm weight.

What the table's columns mean, which outputs are read and what ``period``
stands for are the country's business.

``microcosm.frame.rules.RulesEngine`` is the household-side counterpart. It
materializes variables onto a ``Frame``. :class:`FirmRulesEngine` wraps a
:class:`FirmRules` in that protocol over a root firm ``Frame``
(``EntitySchema.root("firm")``), for materializing only: no rules engine has a
firm entity to write a dataset to yet, so it refuses to export. Firm builds
still call the array-level seam (``evaluate`` and :func:`align_rule_outputs`);
the adapter adds a ``Frame`` route over the same rules, and does not replace
the array route (microcosm#2090, step B1).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

import numpy as np
import pandas as pd

from microcosm.frame import EntitySchema, Frame
from microcosm.frame.rules import ExportContract
from microcosm.frame.schema import VariableMetadata

from ._arrays import whole_ids

__all__ = [
    "FirmRuleOutputs",
    "FirmRules",
    "FirmRulesEngine",
    "align_rule_outputs",
    "weighted_totals",
]


@dataclass(frozen=True)
class FirmRuleOutputs:
    """Named per-firm rule results, keyed by ``firm_id``.

    ``firm_id`` holds integers of any type within the signed 64-bit range and
    is stored as int64. ``values`` maps each output's name to a float64 array
    aligned with ``firm_id``; every value must be finite. ``provenance`` names
    the rules that produced them.
    """

    firm_id: np.ndarray
    values: Mapping[str, np.ndarray]
    provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        firm_id = np.asarray(self.firm_id)
        if firm_id.ndim != 1 or not np.issubdtype(firm_id.dtype, np.integer):
            raise ValueError("firm rule outputs need a 1-D integer firm_id")
        if not self.values:
            raise ValueError("firm rule outputs need at least one named output")
        values: dict[str, np.ndarray] = {}
        for name, raw in self.values.items():
            name = str(name)
            if not name or name == "firm_id":
                raise ValueError(f"firm rule output name {name!r} is not allowed")
            array = np.asarray(raw, dtype=np.float64)
            if array.shape != firm_id.shape:
                raise ValueError(
                    f"firm rule output {name} has shape {array.shape} for "
                    f"{firm_id.shape[0]} firm ids"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"firm rule output {name} must be finite")
            values[name] = array
        object.__setattr__(self, "firm_id", whole_ids("firm_id", firm_id))
        object.__setattr__(self, "values", MappingProxyType(values))
        object.__setattr__(
            self,
            "provenance",
            MappingProxyType({str(k): str(v) for k, v in self.provenance.items()}),
        )


class FirmRules(Protocol):
    """Evaluate rules for a firm table in ``period``."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> FirmRuleOutputs:
        """Return named per-firm outputs keyed by ``firm_id``."""


def align_rule_outputs(
    outputs: FirmRuleOutputs,
    firm_id: np.ndarray | pd.Series,
) -> dict[str, np.ndarray]:
    """Every output of ``outputs``, in the order of ``firm_id``.

    Raises ``ValueError`` when a requested id is not a whole number within the
    signed 64-bit range, when either side repeats a firm id, when a requested
    firm has no output, or when the outputs hold a firm not requested.
    """

    requested = pd.Index(whole_ids("requested firm_id", firm_id))
    produced = pd.Index(outputs.firm_id)
    if not requested.is_unique:
        raise ValueError("requested firm ids repeat")
    if not produced.is_unique:
        raise ValueError("firm rule outputs repeat a firm id")
    positions = produced.get_indexer(requested)
    missing = requested[positions < 0]
    if len(missing):
        raise ValueError(
            f"firm rule outputs miss {len(missing)} firm ids, "
            f"e.g. {missing[:5].tolist()}"
        )
    extra = produced[~produced.isin(requested)]
    if len(extra):
        raise ValueError(
            f"firm rule outputs hold {len(extra)} unrequested firm ids, "
            f"e.g. {extra[:5].tolist()}"
        )
    return {name: values[positions] for name, values in outputs.values.items()}


def weighted_totals(
    table: pd.DataFrame,
    *,
    weight_column: str = "firm_weight",
    id_column: str = "firm_id",
) -> dict[str, float]:
    """``sum(value * weight)`` for every column but the id and weight columns.

    Each total stands alone; the caller decides which ones add up.
    """

    if weight_column not in table.columns:
        raise ValueError(f"firm output table misses column {weight_column}")
    weight = table[weight_column].to_numpy(np.float64)
    return {
        str(column): float(np.dot(table[column].to_numpy(np.float64), weight))
        for column in table.columns
        if column not in (id_column, weight_column)
    }


_NO_FIRM_EXPORT = (
    "FirmRulesEngine is materialize-only: no rules engine has a firm entity "
    "to write a dataset to yet, so it has no export contract and writes no "
    "dataset (microcosm#2090, release step; policyengine-uk#2939)."
)


@dataclass(frozen=True)
class FirmRulesEngine:
    """A :class:`FirmRules` as a materialize-only ``RulesEngine`` on a firm ``Frame``.

    Materialize-only, not a full ``RulesEngine``: :meth:`export_contract` and
    :meth:`write_dataset` raise ``NotImplementedError``, so it cannot pass the
    shared rules-engine contract suite and is kept out of it. An empty export
    contract would say "everything passes", which is false.

    ``FirmRules`` declares neither its inputs nor its outputs, so they are
    declared here: ``inputs`` are the firm-table columns the rules read, and
    ``outputs`` the names :meth:`materialize` may return. Every output is a
    float per firm per year (``FirmRuleOutputs`` stores float64).

    Attributes:
        rules: The firm rules.
        country: The dataset country the rules serve.
        inputs: Firm-table columns the rules read.
        outputs: Output names the rules produce.
        entity: The root entity of the frames it accepts.
    """

    rules: FirmRules
    country: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    entity: str = "firm"
    _schema: EntitySchema = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.country, str) or not self.country:
            raise ValueError("FirmRulesEngine needs a non-empty country.")
        inputs = tuple(sorted({str(name) for name in self.inputs}))
        outputs = tuple(str(name) for name in self.outputs)
        if not outputs:
            raise ValueError("FirmRulesEngine needs at least one declared output.")
        if len(set(outputs)) != len(outputs):
            raise ValueError(f"FirmRulesEngine outputs repeat: {list(outputs)}.")
        overlap = sorted(set(inputs) & set(outputs))
        if overlap:
            raise ValueError(
                f"FirmRulesEngine names are both input and output: {overlap}."
            )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "_schema", EntitySchema.root(self.entity))

    def variable_metadata(self, name: str) -> VariableMetadata:
        """A declared output's metadata: on the firm, a float, per year."""

        if name not in self.outputs:
            raise ValueError(
                f"FirmRulesEngine declares no output {name!r}; "
                f"outputs: {list(self.outputs)}."
            )
        return VariableMetadata(
            name=name, entity=self.entity, dtype="float", period="year"
        )

    def variables(self) -> Sequence[str]:
        """The declared inputs, sorted and unique; outputs are not inputs."""

        return self.inputs

    def entity_schema(self) -> EntitySchema:
        """``EntitySchema.root(entity)``."""

        return self._schema

    def materialize(
        self,
        bundle: Frame,
        variables: Sequence[str],
        period: int | str,
    ) -> Mapping[str, np.ndarray]:
        """Evaluate the rules on ``bundle``'s firm table for ``period``.

        The rules see a copy of the firm table. Their outputs are aligned to
        the table's ``{entity}_id`` order with :func:`align_rule_outputs`, and
        only ``variables`` are returned.

        Raises:
            ValueError: If ``bundle`` is not a root frame of ``entity``; if a
                variable is repeated, not a declared output, or not produced
                by the rules; or if ``period`` is not an integer.
        """

        if bundle.schema != self._schema:
            raise ValueError(
                f"FirmRulesEngine materializes onto EntitySchema.root({self.entity!r}) "
                f"frames only, not {bundle.schema!r}."
            )
        if isinstance(variables, str):
            raise ValueError(
                f"FirmRulesEngine variables must be a sequence of names, "
                f"not the string {variables!r}."
            )
        names = [str(name) for name in variables]
        if len(set(names)) != len(names):
            raise ValueError(f"FirmRulesEngine variables repeat: {names}.")
        unknown = [name for name in names if name not in self.outputs]
        if unknown:
            raise ValueError(
                f"FirmRulesEngine declares no output {unknown}; "
                f"outputs: {list(self.outputs)}."
            )
        if isinstance(period, bool) or not isinstance(period, (int, np.integer)):
            raise ValueError(
                f"FirmRulesEngine needs an integer period, got {period!r}."
            )
        # The ids come from the frame, before the rules run: rules that sort
        # or relabel their copy must not change the order the outputs take.
        frame_table = bundle.table(self.entity)
        ids = frame_table[self._schema.person_id_column].to_numpy(copy=True)
        outputs = self.rules.evaluate(frame_table.copy(deep=True), period=int(period))
        aligned = align_rule_outputs(outputs, ids)
        missing = [name for name in names if name not in aligned]
        if missing:
            raise ValueError(
                f"FirmRulesEngine: the rules produced no {missing}; "
                f"they produced {sorted(aligned)}."
            )
        return {name: aligned[name] for name in names}

    def export_contract(self) -> ExportContract:
        """Refused: see the class docstring."""

        raise NotImplementedError(_NO_FIRM_EXPORT)

    def write_dataset(
        self,
        bundle: Frame,
        path: str | Path,
        period: int | str,
    ) -> None:
        """Refused: see the class docstring."""

        raise NotImplementedError(_NO_FIRM_EXPORT)
