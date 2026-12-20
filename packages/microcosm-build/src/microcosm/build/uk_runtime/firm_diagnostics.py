"""The UK firm solve's calibration diagnostics, in the shared schema.

:func:`uk_firm_diagnostics_payload` renders the solve as the document household
builds publish, and :func:`write_uk_firm_calibration_diagnostics` writes it
beside the firm table (microcosm#2090). No field is new. The schema requires a
``uk_diagnostics`` block of every UK document, and that block was designed for
households, so this module fills it for firms:

- ``weights`` summarizes the solved firm weights;
- ``zero_weight_rows_by_stratum`` has one stratum, whether a firm is on the ONS
  frame;
- ``target_pass_rates_by_geography_level`` counts every target as ``country``,
  because all of them are UK totals;
- ``target_observation_basis`` is empty.

The file describes the solve's rows and float64 matrix. The receipt's target
diagnostics read the float32 matrix, so the last digits can differ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.diagnostics import (
    uk_hierarchy_label_choices,
    uk_weight_summary,
    uk_zero_weight_strata,
)
from microcosm.calibrate.diagnostics import diagnostics_payload
from microcosm.calibrate.registry import TargetRegistry
from microcosm.calibrate.solve import CalibrationResult
from microcosm.diagnostics import (
    UK_DIAGNOSTICS_SCHEMA_VERSION,
    UK_TARGET_GEOGRAPHY_LEVELS,
    CalibrationDiagnosticsV8,
    write_calibration_diagnostics,
)

__all__ = [
    "UK_FIRM_DIAGNOSTICS_FILE",
    "uk_firm_diagnostics_payload",
    "write_uk_firm_calibration_diagnostics",
]

UK_FIRM_DIAGNOSTICS_FILE = "uk_firms.calibration_diagnostics.json"
#: The relative error within which a target passes, as in household diagnostics.
_PASS_RELATIVE_ERROR = 0.10


def uk_firm_diagnostics_payload(
    solved: CalibrationResult, registry: TargetRegistry, *, in_frame: np.ndarray
) -> dict[str, Any]:
    """The solve as a schema 8 document, not yet validated.

    ``in_frame`` says which of the solve's firms are on the ONS frame.
    """

    payload = diagnostics_payload(solved, target_registry=registry)
    payload["uk_diagnostics"] = {
        "schema_version": UK_DIAGNOSTICS_SCHEMA_VERSION,
        "weights": uk_weight_summary(solved.weights),
        "zero_weight_rows_by_stratum": uk_zero_weight_strata(
            pd.DataFrame({"in_frame": np.asarray(in_frame, dtype=bool)}),
            solved.weights,
            stratum_columns=("in_frame",),
        ),
        "target_pass_rates_by_geography_level": _pass_rates(payload["targets"]),
        "target_observation_basis": {},
    }
    return payload


def write_uk_firm_calibration_diagnostics(
    payload: Mapping[str, Any], path: str | Path
) -> Path:
    """Validate ``payload``, write it as schema 9 and return the path.

    Raises:
        ValueError: If the document is not valid.
        RuntimeError: If the shared writer fails. It only returns the failure,
            and a firm build has no other sign that the file is missing.
    """

    outcome = write_calibration_diagnostics(
        CalibrationDiagnosticsV8.model_validate(payload),
        Path(path),
        label_choices=uk_hierarchy_label_choices(),
    )
    if outcome.status != "available":
        raise RuntimeError(
            "UK firm calibration diagnostics were not written "
            f"[{outcome.error_code}]: {outcome.message}"
        )
    return outcome.path


def _pass_rates(targets: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every target under ``country``; a target with no error does not pass."""

    errors = [row["relative_error"] for row in targets]
    within = sum(e is not None and abs(e) <= _PASS_RELATIVE_ERROR for e in errors)
    return [
        {
            "geography_level": level,
            "n_targets": len(errors) if level == "country" else 0,
            "n_scored": len(errors) if level == "country" else 0,
            "n_skipped": 0,
            "n_within_10pct": within if level == "country" else 0,
            "pass_rate": within / len(errors) if level == "country" else None,
        }
        for level in UK_TARGET_GEOGRAPHY_LEVELS
    ]
