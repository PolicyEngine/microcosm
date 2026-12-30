"""Private, in-memory Medicaid evaluation after take-up assignment (#2035)."""

from __future__ import annotations

from contextlib import redirect_stdout
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.household_batches import (
    INPUT_PASS_POPULATION_AGGREGATE_REMEDY,
    checked_batch_engine,
    household_batch_plan,
    run_input_batches_here,
)
from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_ELIGIBILITY_COLUMN,
    US_MEDICAID_TAKE_UP_VARIABLE,
)
from microcosm.frame import US_SCHEMA, Frame

if __package__:
    from tools import build_us_fiscal_refresh_release as fiscal
else:  # Direct execution of a builder puts tools/ on the import path.
    import build_us_fiscal_refresh_release as fiscal

_WORK = "The post-assignment Medicaid pass"
_OUTPUTS = (US_MEDICAID_ELIGIBILITY_COLUMN, "medicaid_enrolled")


def _batch(
    view: Frame, *, batch: int, batches: int, refuse_population_aggregates: bool
):
    ids = view.person["person_id"].to_numpy()
    with checked_batch_engine(
        fiscal._input_batch_engine(view),
        refuse_population_aggregates=refuse_population_aggregates,
        batch=batch,
        batches=batches,
        work=_WORK,
        remedy=INPUT_PASS_POPULATION_AGGREGATE_REMEDY,
    ) as engine:
        values = []
        for name in _OUTPUTS:
            raw = fiscal._calculate_array(engine, name, map_to="person")
            if (
                raw.shape != (len(ids),)
                or raw.dtype.kind not in "biuf"
                or not np.isin(raw, (0, 1)).all()
            ):
                raise ValueError(f"Expected one binary {name} result per person.")
            values.append(raw.copy())
    return ids, *values


def evaluate_assigned_medicaid(
    frame: Frame,
    *,
    route: Literal["national", "acs"],
    batch_size: int,
    summary_path: Path | None = None,
    summary: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw eligibility and enrollment in the assigned frame's person order.

    Pass the whole national frame or the ACS pool before calibration. Bound
    each serial batch by household count. ACS needs the staging summary for
    reviewed null fills. Keep both arrays private and in memory.
    """
    if route not in ("national", "acs") or frame.schema != US_SCHEMA:
        raise ValueError("Expected a national or ACS US frame.")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must count a positive number of households.")

    person = frame.person
    ids = pd.Index(person["person_id"])
    if (
        ids.hasnans
        or not ids.is_unique
        or ids.inferred_type not in ("integer", "string")
        or (
            ids.inferred_type == "string"
            and person["person_id"].str.strip().eq("").any()
        )
    ):
        raise ValueError("Expected a unique person_id for every person.")
    flag = US_MEDICAID_TAKE_UP_VARIABLE
    if flag not in person or not person[flag].isin([0, 1]).all():
        raise ValueError("Expected a binary Medicaid assignment for every person.")

    view = frame
    if route == "acs":
        if summary_path is None:
            raise ValueError("ACS evaluation needs the staging summary_path.")
        if __package__:
            from tools import build_us_acs_local_release as acs
        else:
            import build_us_acs_local_release as acs

        # The serial pre-pass prints fill counts.
        with redirect_stdout(None):
            view = acs._prepass_view_contract(
                view, summary_path=summary_path, summary=summary
            )
        if flag not in view.person or not view.person[flag].equals(person[flag]):
            raise ValueError("ACS preparation changed the Medicaid assignment.")
    if any(name in view.table(entity) for entity in view.entities for name in _OUTPUTS):
        raise ValueError("Cannot evaluate Medicaid with stored engine outputs.")

    plan = household_batch_plan(
        view,
        batch_size,
        refuse_population_aggregates=True if route == "acs" else None,
        work=_WORK,
    )
    seen = np.zeros(len(ids), dtype=bool)
    outputs = []

    def place(result):
        keys, *values = result
        keys = pd.Index(keys)
        positions = ids.get_indexer(keys)
        if (
            keys.inferred_type != ids.inferred_type
            or (positions < 0).any()
            or not keys.is_unique
            or seen[positions].any()
        ):
            raise ValueError("Unexpected or repeated person_id in Medicaid batch.")
        if not outputs:
            outputs.extend(np.empty(len(ids), dtype=raw.dtype) for raw in values)
        for output, raw in zip(outputs, values, strict=True):
            output[positions] = raw
        seen[positions] = True

    run_input_batches_here(view, plan, _batch, place)
    if not seen.all():
        raise ValueError("Missing person_id in Medicaid batches.")
    return outputs[0], outputs[1]
