"""The US export input-mass check's reference record and receipts.

The export check compares the export with the current build of the US
national line (PolicyEngine/microcosm#2088) on the shared rule. Its reference
is a record of that build: the weighted totals of the engine input columns
and, per column, the records that hold a nonzero amount. Its receipts are the
packaged register, keyed to the build each receipt was earned on. The rules
are held as properties: the record's totals are the frame's, each carrier
count counts the records the totals read, the split terms read the candidate
at its weights and the reference at any weight, and a receipt applies only to
its own build.
"""

from __future__ import annotations

import json
import math
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from microcosm.build.us_runtime.input_mass import us_input_mass_totals
from microcosm.build.us_runtime.input_mass_reference import (
    US_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
    US_INPUT_MASS_REFERENCE_KIND,
    US_INPUT_MASS_STRUCTURAL_COLUMNS,
    load_us_input_mass_exclusion_register,
    load_us_input_mass_reference,
    us_input_mass_carriers,
    us_input_mass_reference_label,
    us_input_mass_reference_payload,
    us_input_mass_reviewed_exclusions,
    us_term_carriers,
    us_totals_on_terms,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

BUILD = "populace-us-2024-spm-20260915"
LABEL = f"microcosm-us-2024-national@{BUILD}"

# Amounts that are zero, cancel in pairs or go missing, and weights that
# include zero.
_amount = st.sampled_from([0.0, 1.0, -1.0, 2.5, -2.5, 3e9, -3e9, math.nan])
_weight = st.sampled_from([0.0, 0.5, 1.0, 2.0])


def _frame(columns: dict[str, list[float]], weights: list[float]) -> Frame:
    """A US frame of one-person households holding ``columns`` on the person."""
    ids = np.arange(1, len(weights) + 1, dtype=np.int64)
    person: dict[str, object] = {"person_id": ids}
    for entity in US_SCHEMA.group_entities:
        person[US_SCHEMA.membership_column(entity)] = ids
    for column, values in columns.items():
        person[column] = np.asarray(values, dtype=np.float64)
    tables = {"person": pd.DataFrame(person)}
    for entity in US_SCHEMA.group_entities:
        tables[entity] = pd.DataFrame({US_SCHEMA.id_column(entity): ids})
    household = Weights(np.asarray(weights, dtype=np.float64), WeightKind.DESIGN)
    return Frame(tables, US_SCHEMA, {"household": household})


@st.composite
def _frames(draw):
    size = draw(st.integers(min_value=1, max_value=5))
    amounts = st.lists(_amount, min_size=size, max_size=size)
    columns = {
        "partnership_income": draw(amounts),
        "s_corp_income": draw(amounts),
    }
    # A frame refuses weights that are all zero.
    weights = draw(st.lists(_weight, min_size=size, max_size=size).filter(any))
    return columns, weights


def _held(values: list[float]) -> list[bool]:
    return [not math.isnan(value) and value != 0.0 for value in values]


def _record_from_payload(payload):
    """The loader's reading of a payload, through a file as a run reads it."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "reference.json"
        path.write_text(json.dumps(payload))
        return load_us_input_mass_reference(path)


@given(_frames())
def test_the_record_holds_the_frames_totals_and_counts_their_records(
    drawn,
) -> None:
    """The record is the frame's totals, labelled with its build, and per
    column the records holding a nonzero amount at any weight; the loader
    reads back what the writer wrote."""
    columns, weights = drawn
    frame = _frame(columns, weights)
    payload = us_input_mass_reference_payload(
        frame,
        columns=tuple(columns),
        build=BUILD,
        filename="microcosm_us_2024.h5",
        sha256="a" * 64,
        vintage="2024",
    )
    record = _record_from_payload(payload)

    assert payload["kind"] == US_INPUT_MASS_REFERENCE_KIND
    assert record.label == LABEL == us_input_mass_reference_label(BUILD)
    assert dict(record.totals) == us_input_mass_totals(frame, columns=tuple(columns))
    assert dict(record.carriers) == {
        column: sum(_held(values)) for column, values in columns.items()
    }
    assert dict(record.carriers) == us_input_mass_carriers(
        frame, columns=tuple(columns)
    )


@given(_frames())
def test_split_carriers_read_the_candidate_at_weight_and_the_reference_at_any(
    drawn,
) -> None:
    """A candidate column counts only records under a nonzero weight: the
    check guards the mass the weighted build keeps. A reference split column
    counts every record of the build, so one record shows the build carries
    the split."""
    columns, weights = drawn
    frame = _frame(columns, weights)
    record = _record_from_payload(
        us_input_mass_reference_payload(
            frame,
            columns=tuple(columns),
            build=BUILD,
            filename="microcosm_us_2024.h5",
            sha256="a" * 64,
            vintage="2024",
        )
    )

    carriers = us_term_carriers(frame, record)

    held_under_weight = any(
        held and weight != 0.0
        for held, weight in zip(
            _held(columns["partnership_income"]), weights, strict=True
        )
    )
    assert carriers.candidate["partnership_income"] is held_under_weight
    assert carriers.reference["s_corp_income"] is any(_held(columns["s_corp_income"]))
    # The pension split columns are not in this frame or this record: not
    # measured, so the split rule reads them as not held.
    assert set(carriers.candidate) == {"partnership_income"}
    assert set(carriers.reference) == {"s_corp_income"}


def test_the_structural_columns_leave_both_sides() -> None:
    """Codes stored as numbers are no mass: the check drops them from the
    candidate and the record before it compares (the shared structural rule)."""
    totals = {"state_fips": 2.4e9, "congressional_district_geoid": 3.1e11}
    record = _record_from_payload(
        {
            "schema_version": 2,
            "kind": US_INPUT_MASS_REFERENCE_KIND,
            "label": LABEL,
            "identity": {
                "filename": "microcosm_us_2024.h5",
                "revision": BUILD,
                "sha256": "a" * 64,
                "vintage": "2024",
            },
            "totals": {**totals, "estate_income": 4.6e10},
            "carriers": {"state_fips": 9, "congressional_district_geoid": 9},
        }
    )
    carriers = us_term_carriers(_frame({}, [1.0]), record)
    candidate, reference = us_totals_on_terms(
        {**totals, "estate_income": 5.0e10}, record, term_carriers=carriers
    )
    assert set(US_INPUT_MASS_STRUCTURAL_COLUMNS) == set(totals)
    assert candidate == {"estate_income": 5.0e10}
    assert reference == {"estate_income": 4.6e10}


def _receipt(**changes) -> dict[str, object]:
    today = date.today()
    return {
        "reason": "measured on this build and adjudicated",
        "approved_by": "juaristi22",
        "adjudication": "PolicyEngine/microcosm#2088 fixed example",
        "approved_on": (today - timedelta(days=1)).isoformat(),
        "expires_on": (today + timedelta(days=180)).isoformat(),
        **changes,
    }


def test_a_receipt_applies_only_to_the_build_it_was_earned_on(tmp_path) -> None:
    """The register keys each receipt to the reference build it was earned
    on: another build reads none of them, and a promotion leaves them unread
    until the register drops them."""
    register = tmp_path / US_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
    register.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "description": "fixture",
                "references": {
                    LABEL: {"miscellaneous_income": _receipt()},
                    "microcosm-us-2024-national@populace-us-2024-older": {
                        "farm_income": _receipt()
                    },
                },
            }
        )
    )

    receipts = us_input_mass_reviewed_exclusions(LABEL, source=register)
    assert set(receipts) == {"miscellaneous_income"}
    assert (
        us_input_mass_reviewed_exclusions(
            "microcosm-us-2024-national@populace-us-2024-newer", source=register
        )
        == {}
    )


def test_a_receipt_names_only_the_national_line(tmp_path) -> None:
    register = tmp_path / US_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
    register.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "description": "fixture",
                "references": {
                    LABEL: {"farm_income": _receipt(release_lines=["local"])}
                },
            }
        )
    )
    with pytest.raises(ValueError, match="national"):
        load_us_input_mass_exclusion_register(register)


def test_the_packaged_register_loads() -> None:
    """The packaged register reads strictly, and each of its references is a
    build of the US national line."""
    register = load_us_input_mass_exclusion_register()
    assert all(
        reference.startswith("microcosm-us-2024-national@") for reference in register
    )
