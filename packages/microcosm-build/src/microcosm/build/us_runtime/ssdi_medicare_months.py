"""Infer the Medicare disability waiting-period threshold from ASEC reports."""

from __future__ import annotations

from importlib.resources import files

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import (
    SourceOperationSpec,
    SourceStageSpec,
    load_source_manifest,
)
from microcosm.build.source_runtime import SourceRuntimeContext, SourceRuntimeError
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    has_assembled_support_metadata,
    support_gate_source_channel_series,
)
from microcosm.frame import US_SCHEMA, Frame

__all__ = [
    "US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS",
    "US_SSDI_MEDICARE_MONTHS_STAGE_NAME",
    "derive_us_ssdi_medicare_months_from_manifest",
    "us_ssdi_medicare_months_stage_spec",
    "with_us_ssdi_medicare_months",
]

US_SSDI_MEDICARE_MONTHS_STAGE_NAME = "ssdi_medicare_months"
US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS = (
    "months_receiving_social_security_disability",
)
_OUTPUT = US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS[0]
_WAITING_MONTHS = 24
# Modeling assumption. Disabled adult child's benefits can start at 18
# (20 CFR 404.350(a)(5)). Medicare begins in month 25 of entitlement
# (42 CFR 406.12(d)(1)), making 20 the earliest age by that route. A worker's
# own disability benefit can start earlier, but work credits and the usual
# five-month wait before the 24 months make Medicare before 20 possible but rare.
_MINIMUM_AGE = 20
# The survey reports some disability benefits as retirement, including for people
# under 62, who can't draw retirement benefits. Reclassifying those benefits
# (microcosm#1213, #1214) would raise the count below.


def us_ssdi_medicare_months_stage_spec() -> SourceStageSpec:
    """Check the packaged person stage against the national derivation."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    spec = manifest.stage_map().get(US_SSDI_MEDICARE_MONTHS_STAGE_NAME)
    if (
        spec is None
        or spec.grain != "person"
        or spec.outputs != US_SSDI_MEDICARE_MONTHS_OUTPUT_COLUMNS
        or [(op.kind, dict(op.parameters)) for op in spec.operations]
        != [
            ("read_table", {"table": "person"}),
            ("derive_ssdi_medicare_months", {}),
        ]
    ):
        raise ValueError("US SSDI Medicare months source-stage contract drifted.")
    return spec


def _asec_medicare_reports(
    person: pd.DataFrame,
) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """Capture only direct ASEC Medicare reports, including on support copies."""

    required = {"age", "SS_VAL", "social_security_disability", "MCARE"}
    missing = sorted(required.difference(person.columns))
    if missing:
        raise ValueError(f"SSDI Medicare months missing person columns {missing}.")

    # Assembly preserves the physical channel on every copy. In the legacy
    # ASEC-only base both validated roles (asec and puf_tax_detail) carry ASEC.
    channels = support_gate_source_channel_series(person, entity="person")
    asec = (
        channels.eq(BASE_ASEC_SUPPORT_CHANNEL).to_numpy()
        if has_assembled_support_metadata(person, entity="person")
        else np.ones(len(person), dtype=bool)
    )
    codes = pd.to_numeric(person["MCARE"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    if not np.isin(codes[asec], (0, 1, 2)).all():
        raise ValueError("MCARE must be 0, 1 or 2 on ASEC rows and their copies.")
    return channels, asec, asec & (codes == 1)


def _derive_months(
    person: pd.DataFrame,
) -> tuple[np.ndarray, pd.Series, np.ndarray, np.ndarray]:
    channels, asec, medicare = _asec_medicare_reports(person)

    def finite(column: str, *, missing: float = np.nan) -> np.ndarray:
        values = pd.to_numeric(person[column], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        values = np.where(person[column].isna(), missing, values)
        if not np.isfinite(values[asec]).all():
            raise ValueError(f"{column} must be finite on ASEC rows and their copies.")
        return values

    age = finite("age")
    ssdi = finite("social_security_disability")
    # A missing SS_VAL is no report, as in cps_carried and puf_support. Text that
    # isn't a number still raises.
    reported = finite("SS_VAL", missing=0.0) > 0
    candidate = medicare & (age < 65) & (ssdi > 0)
    old_enough = age >= _MINIMUM_AGE
    # A small sample can hold nobody who qualifies, so all zeros is a valid result
    # here. The release input coverage check fails a full build with no 24.
    assigned = candidate & old_enough & reported
    return (
        np.where(assigned, _WAITING_MONTHS, 0),
        channels,
        candidate & old_enough & ~reported,
        candidate & ~old_enough & reported,
    )


def derive_us_ssdi_medicare_months_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    _context: SourceRuntimeContext,
) -> pd.DataFrame:
    """Apply the same row-level rule to a manifest person table."""

    if operation.kind != "derive_ssdi_medicare_months" or operation.parameters:
        raise SourceRuntimeError(
            "Unexpected SSDI Medicare months operation or parameters."
        )
    if frame is None:
        raise SourceRuntimeError("SSDI Medicare months requires a person table.")
    months, _, _, _ = _derive_months(frame)
    return frame.assign(**{_OUTPUT: months})


def with_us_ssdi_medicare_months(frame: Frame) -> tuple[Frame, dict[str, object]]:
    """Recompute the threshold on final benefits and report person-weighted totals."""

    if frame.schema != US_SCHEMA:
        raise ValueError("SSDI Medicare months requires the US schema.")
    us_ssdi_medicare_months_stage_spec()
    months, channels, no_report, below_floor = _derive_months(frame.table("person"))
    assigned = months == _WAITING_MONTHS
    weights = frame.resolve_weights("person").values

    def counts(mask: np.ndarray) -> dict[str, int | float]:
        return {"records": int(mask.sum()), "weighted": float(weights[mask].sum())}

    diagnostics = {
        "assigned": counts(assigned),
        "by_support_channel": {
            channel: counts(assigned & channels.eq(channel).to_numpy())
            for channel in sorted(channels.unique())
        },
        "no_reported_social_security_weighted": float(weights[no_report].sum()),
        "excluded_by_age_floor": counts(below_floor),
    }
    return frame.with_columns("person", **{_OUTPUT: months}), diagnostics
