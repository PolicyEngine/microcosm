"""ASEC relationship-input restoration, including the PERRP partner flag."""

# ruff: noqa: F401

from __future__ import annotations

import importlib.util
import json
from importlib.metadata import version
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime import (
    US_DONORS,
    US_PUF_SUPPORT_STAGE_NAME,
    US_RELATIONSHIP_INPUTS_NONCONSTANT_PERSON_COLUMNS,
    US_RELATIONSHIP_INPUTS_OUTPUT_COLUMNS,
    US_RELATIONSHIP_INPUTS_REQUIRED_SOURCE_COLUMNS,
    US_RELATIONSHIP_INPUTS_STAGE_NAME,
    US_STAGE_NAMES,
    derive_us_relationship_inputs_from_manifest,
    load_release_input_coverage_manifest,
    us_relationship_inputs_signal_gate,
    us_relationship_inputs_stage_spec,
    us_relationship_inputs_summary,
    us_release_reform_coverage_probes,
    with_us_relationship_inputs,
)
from microcosm.build.us_runtime.l0_refit_export import (
    US_RELEASE_REQUIRED_PERSON_SOURCE_COLUMNS,
)
from microcosm.build.us_runtime.release_input_coverage import (
    RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS,
)
from microcosm.build.us_runtime.source_runtime import us_source_operation_handlers
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_declared_thresholds import at_declared_thresholds
from test_support.paths import paths_for

# The battery calls these at the thresholds us/checks.json declares.
us_relationship_inputs_signal_gate = at_declared_thresholds(
    us_relationship_inputs_signal_gate, "us_national_relationship_inputs"
)
us_relationship_inputs_summary = at_declared_thresholds(
    us_relationship_inputs_summary, "us_national_relationship_inputs"
)

_TEST_PATHS = paths_for("microcosm-build")

ROOT = _TEST_PATHS.repository

_HEAD = "is_household_head"
_SEPARATED = "is_separated"
_SURVIVING = "is_surviving_spouse"
_UNMARRIED_PARTNER = "is_unmarried_partner_of_household_head"
_OUTPUTS = (_HEAD, _SEPARATED, _SURVIVING, _UNMARRIED_PARTNER)


def _person(rows: list[dict[str, object]]) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        record: dict[str, object] = {
            "person_id": index + 1,
            "PH_SEQ": 100 + index,
            "P_SEQ": 1,
            "A_MARITL": 7,
        }
        record.update(row)
        # PERRP defaults to a reference person (40) on the P_SEQ == 1 row and
        # a child (48) elsewhere, so only rows that name a code are partners.
        record.setdefault("PERRP", 40 if record["P_SEQ"] == 1 else 48)
        records.append(record)
    return pd.DataFrame(records)


def _frame(rows: list[dict[str, object]], weights: list[float] | None = None) -> Frame:
    person = _person(rows)
    household_ids, person_household_ids = np.unique(
        person["PH_SEQ"].to_numpy(dtype=np.int64), return_inverse=True
    )
    person_household_ids = household_ids[person_household_ids]
    person["person_household_id"] = person_household_ids
    person["person_tax_unit_id"] = person_household_ids + 1_000
    person["person_spm_unit_id"] = person_household_ids + 2_000
    person["person_family_id"] = person_household_ids + 3_000
    person["person_marital_unit_id"] = np.arange(len(person)) + 4_000
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": household_ids}),
        "tax_unit": pd.DataFrame({"tax_unit_id": household_ids + 1_000}),
        "spm_unit": pd.DataFrame({"spm_unit_id": household_ids + 2_000}),
        "family": pd.DataFrame({"family_id": household_ids + 3_000}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.arange(len(person)) + 4_000}
        ),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray(weights or [1.0] * len(household_ids), dtype=np.float64),
                WeightKind.DESIGN,
            )
        },
    )


def _operation():
    return next(
        operation
        for operation in us_relationship_inputs_stage_spec().operations
        if operation.kind == "derive_relationship_inputs"
    )


__all__ = [name for name in globals() if not name.startswith("__")]
