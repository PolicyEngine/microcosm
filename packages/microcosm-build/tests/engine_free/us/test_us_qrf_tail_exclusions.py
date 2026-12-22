"""The committed list of reviewed QRF tail-concentration exceptions (2.1 · 4).

The national tool's QRF tail-concentration check lets a sparse QRF-imputed
column stay concentrated only with a receipt in
``microcosm/build/us/qrf_tail_reviewed_exclusions.json``, keyed by the
SHA-256 of the base dataset the receipt was measured on. The list replaces
the per-run file that ``--qrf-tail-concentration-exclusions`` passed.
"""

from __future__ import annotations

import functools
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.qrf_tail_exclusions import (
    US_QRF_TAIL_EXCLUSION_REGISTER_PATH,
    load_us_qrf_tail_exclusion_register,
    us_qrf_tail_reviewed_exclusions,
)
from microcosm.frame import Frame, WeightKind
from test_support.microcosm_build.us_fiscal_refresh_builder import (
    load_builder_module,
)
from test_support.paths import paths_for

_BASE = "a" * 64
_OTHER_BASE = "b" * 64
_COLUMN = "non_sch_d_capital_gains"
_TODAY = date(2026, 12, 22)


def _receipt(**changes: str) -> dict[str, str]:
    receipt = {
        "reason": "A test receipt for a concentrated column.",
        "approved_by": "reviewer",
        "adjudication": "test fixture",
        "approved_on": "2026-01-01",
        "expires_on": "2099-01-01",
    }
    receipt.update(changes)
    return receipt


def _write_list(tmp_path: Path, references: dict[str, dict[str, dict]]) -> Path:
    source = tmp_path / "qrf_tail_reviewed_exclusions.json"
    source.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "description": "A test list of QRF tail-concentration receipts.",
                "references": references,
            }
        ),
        encoding="utf-8",
    )
    return source


def _concentrated_frame(builder) -> Frame:
    """12,000 person records with 500 carriers of ``non_sch_d_capital_gains``;
    the top 100 carry the repeated $594,484 donor ceiling, about 98% of the
    weighted mass, so the column fails the concentration check."""

    record_count = 12_000
    values = np.zeros(record_count)
    values[:100] = 594_484.0
    values[100:500] = 2_979.0
    ids = np.arange(1, record_count + 1, dtype="int64")
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
            _COLUMN: values,
        }
    )
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": ids}),
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.ones(record_count), kind=WeightKind.DESIGN
            )
        },
    )


def _builder_reading(source: Path, monkeypatch):
    """The national tool, with its QRF check reading ``source`` as the list."""

    builder = load_builder_module()
    monkeypatch.setattr(
        builder,
        "us_qrf_tail_reviewed_exclusions",
        functools.partial(us_qrf_tail_reviewed_exclusions, source=source),
    )
    return builder


def test_the_committed_list_loads_and_is_empty() -> None:
    committed = paths_for("microcosm-build").repository / (
        US_QRF_TAIL_EXCLUSION_REGISTER_PATH
    )
    payload = json.loads(committed.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 3
    assert payload["references"] == {}
    assert payload["description"].strip()
    assert load_us_qrf_tail_exclusion_register() == {}
    exclusions = us_qrf_tail_reviewed_exclusions(_BASE, now=_TODAY)
    assert dict(exclusions.reasons) == {}
    assert exclusions.failures() == []
    record = exclusions.record()
    assert record["file"] == US_QRF_TAIL_EXCLUSION_REGISTER_PATH
    assert record["sha256"] == hashlib.sha256(committed.read_bytes()).hexdigest()
    assert record["base_dataset_sha256"] == _BASE
    assert record["receipts"] == {}


def test_receipts_of_another_base_are_dormant(tmp_path, monkeypatch) -> None:
    source = _write_list(tmp_path, {_BASE: {_COLUMN: _receipt()}})

    other = us_qrf_tail_reviewed_exclusions(_OTHER_BASE, now=_TODAY, source=source)
    own = us_qrf_tail_reviewed_exclusions(_BASE, now=_TODAY, source=source)

    assert dict(other.reasons) == {}
    assert other.failures() == []
    assert other.record()["receipts"] == {}
    assert dict(own.reasons) == {_COLUMN: _receipt()["reason"]}
    assert own.record()["receipts"] == {_COLUMN: _receipt()}

    builder = _builder_reading(source, monkeypatch)
    frame = _concentrated_frame(builder)
    gate_other, surface_other = builder._qrf_tail_concentration_check(
        frame, base_dataset_sha256=_OTHER_BASE
    )
    gate_own, surface_own = builder._qrf_tail_concentration_check(
        frame, base_dataset_sha256=_BASE
    )

    assert not gate_other.passed
    assert any(_COLUMN in line for line in gate_other.failures)
    assert surface_other["reviewed_exclusions"] == {}
    assert gate_own.passed, gate_own.failures
    assert surface_own["reviewed_exclusions"] == {_COLUMN: _receipt()["reason"]}
    assert surface_own["reviewed_exclusion_list"]["base_dataset_sha256"] == _BASE


def test_an_expired_receipt_fails_the_check(tmp_path, monkeypatch) -> None:
    source = _write_list(
        tmp_path,
        {_BASE: {_COLUMN: _receipt(approved_on="2020-01-01", expires_on="2020-06-30")}},
    )

    exclusions = us_qrf_tail_reviewed_exclusions(_BASE, now=_TODAY, source=source)

    assert dict(exclusions.reasons) == {}
    assert exclusions.expired == (_COLUMN,)
    [expired_line] = exclusions.failures()
    assert f"{_COLUMN} expired 2020-06-30" in expired_line

    builder = _builder_reading(source, monkeypatch)
    gate, surface = builder._qrf_tail_concentration_check(
        _concentrated_frame(builder), base_dataset_sha256=_BASE
    )

    assert not gate.passed
    assert expired_line in gate.failures
    assert any(
        _COLUMN in line and line != expired_line for line in gate.failures
    ), "the column the receipt no longer covers fails too"
    assert surface["reviewed_exclusion_list"]["expired"] == [_COLUMN]


def test_a_premature_receipt_fails_the_check(tmp_path, monkeypatch) -> None:
    source = _write_list(
        tmp_path,
        {_BASE: {_COLUMN: _receipt(approved_on="2099-01-01", expires_on="2099-06-30")}},
    )

    exclusions = us_qrf_tail_reviewed_exclusions(_BASE, now=_TODAY, source=source)

    assert dict(exclusions.reasons) == {}
    assert exclusions.premature == (_COLUMN,)
    [premature_line] = exclusions.failures()
    assert f"{_COLUMN} takes force 2099-01-01" in premature_line

    builder = _builder_reading(source, monkeypatch)
    gate, _ = builder._qrf_tail_concentration_check(
        _concentrated_frame(builder), base_dataset_sha256=_BASE
    )

    assert not gate.passed
    assert premature_line in gate.failures
