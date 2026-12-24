"""UK national target materialisation helpers.

The in-process ``UKNationalCalibrationStage`` retired when the national
release role moved onto the shared executable graph
(:mod:`.graph_national`: the register materialises inside
``uk.full.national_problem`` and the shared calibration nodes solve it).
What stays is the frame adapter with its prepared-frame/restore lifecycle,
the measure-input injection pair, the canonical mass reason and the scoring
route that materialises a register onto a frame without solving.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from microcosm.build.target_materialization import (
    MeasureResolution,
)
from microcosm.build.target_materialization import (
    drop_injected_measure_inputs as shared_drop_injected_measure_inputs,
)
from microcosm.build.target_materialization import (
    inject_measure_inputs as shared_inject_measure_inputs,
)
from microcosm.build.uk_runtime.ledger_targets import (
    UKFrameTargetAdapter,
    materialize_uk_ledger_targets,
)
from microcosm.calibrate import (
    TargetRegistry,
)
from microcosm.frame import Frame, Weights
from microcosm.frame.table_copies import copy_table

__all__ = [
    "CalibrationFrameAdapter",
    "drop_injected_measure_inputs",
    "inject_measure_inputs",
    "national_calibration_mass_reason",
    "prepare_uk_target_frame",
]


def national_calibration_mass_reason(bound_families: Sequence[str]) -> str:
    """The mass-record reason a national doctrine calibration declares."""

    families = sorted({str(name) for name in bound_families})
    if not families or any(not name.strip() for name in families):
        raise ValueError("bound_families must name at least one target family.")
    return (
        "National doctrine calibration to bound target family(ies) "
        f"{', '.join(families)}; total household mass moved with the targets."
    )


def inject_measure_inputs(
    adapter: UKFrameTargetAdapter,
    measure_inputs: Mapping[tuple[str, str], np.ndarray],
) -> None:
    """Inject resolved inputs; a stored variable's value goes under its
    reserved engine-period name (microcosm#1324), as the resolver's probes do."""

    shared_inject_measure_inputs(adapter, measure_inputs)


def drop_injected_measure_inputs(
    adapter: UKFrameTargetAdapter,
    measure_inputs: Mapping[tuple[str, str], np.ndarray],
    original_columns: Mapping[str, set[str]],
) -> None:
    shared_drop_injected_measure_inputs(adapter, measure_inputs, original_columns)


class CalibrationFrameAdapter(UKFrameTargetAdapter):
    """The shared UK adapter plus the prepared-frame/restore lifecycle.

    Prepared measure columns are scratch state: they exist for constraint
    compilation only, and ``restore`` returns the frame the adapter was given
    under the calibrated weights, so the staged frame survives the HDFStore
    writer (slash-named scratch columns crash it).

    The working tables share the given frame's columns, and the restored
    frame shares them too, so the adapter holds no copy of the frame's tables;
    only the prepared frame copies them, once.
    """

    def prepared_frame(self) -> Frame:
        """The frame with the working tables, its measures included.

        Each table is copied once, in the block layout a deep copy gives, as
        the ``Frame`` constructor's copy gave it: the constraint matrix's sums
        of products over the measured columns then read the same layout, and
        give the same last digit.

        Raises:
            SharedColumnChangedError: If a raw write changed a column of the
                given frame that the copies replace.
        """

        tables = {**self.tables, **self.link_tables}
        return self.frame.replace_tables(
            **{name: copy_table(table) for name, table in tables.items()}
        )

    def restore(self, calibrated: Frame) -> Frame:
        """The frame the adapter was given, under ``calibrated``'s weights.

        Its tables are the given frame's, without the measures; the weights,
        the mass log and the metadata are ``calibrated``'s. The schema and the
        strata are the given frame's, which ``calibrated`` got them from. The
        restored tables share their columns with the adapter's working tables,
        so a raw write into one would reach the other: the shared columns are
        compared with the digests recorded when the adapter was built before
        the frame is returned.

        Raises:
            SharedColumnChangedError: If a raw write changed a column the
                restored frame shares.
        """

        restored = self.frame.replace_tables(
            weights={
                entity: Weights(
                    calibrated.weights_for(entity).values,
                    calibrated.weights_for(entity).kind,
                )
                for entity in calibrated.weighted_entities
            },
            mass_log=calibrated.mass_log,
            metadata=calibrated.metadata,
        )
        restored.check_shared_columns()
        return restored


def prepare_uk_target_frame(
    frame: Frame,
    registry: TargetRegistry,
    *,
    period: int | str,
    resolution: MeasureResolution | None,
    band_edge_registry: TargetRegistry | None = None,
) -> tuple[Frame, Mapping[str, Any] | None]:
    """Materialize a registry's measures onto a frame, for scoring.

    The inject-materialize part of the route the calibration stage takes,
    without the solve: scoring a UK register against a raw exported H5 cannot
    work, because every packaged reference binds a slash-named prepared
    measure that calibration deliberately strips before export. A skipped
    target refuses rather than quietly shrinking the surface both sides are
    compared on.

    ``resolution`` holds the measures the caller resolved for ``registry``
    with the same ``band_edge_registry``
    (:func:`~microcosm.build.target_materialization.resolve_target_measures`),
    or None to score raw columns. The caller resolves them first, so that it
    can release its engine simulations before the columns are prepared.

    ``band_edge_registry`` carries the full compiled contract register when
    ``registry`` is a pruned scoring surface, so banded fan-out edges come
    from the compiled roster exactly as they do in the calibration stage
    (#803) — a pruned surface must never redraw its own band edges. Injected
    measure-input columns are dropped after materialization, mirroring the
    stage: cross-grain measures (a person-grain and a household-grain target
    sharing one measure name since the region fan-out) would otherwise
    violate the prepared frame's global-column-uniqueness rule.
    """

    adapter = CalibrationFrameAdapter(frame)
    original_columns = {
        entity: set(table.columns) for entity, table in adapter.tables.items()
    }
    if resolution is not None:
        inject_measure_inputs(adapter, resolution.measure_inputs)
    materialized = materialize_uk_ledger_targets(
        adapter, registry, period=period, band_edge_registry=band_edge_registry
    )
    if materialized.skipped:
        raise RuntimeError(
            "target measures did not materialize for scoring: "
            f"{[skip.__dict__ for skip in materialized.skipped]}."
        )
    if resolution is not None:
        drop_injected_measure_inputs(
            adapter, resolution.measure_inputs, original_columns
        )
    return adapter.prepared_frame(), (
        None if resolution is None else dict(resolution.receipt)
    )


# Compatibility aliases for the established internal call sites.
_CalibrationFrameAdapter = CalibrationFrameAdapter
_inject_measure_inputs = inject_measure_inputs
_drop_injected_measure_inputs = drop_injected_measure_inputs
