"""Synthetic aggregate targets for the optional US post-export audit."""

import json
import logging
import sys
import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tools import us_export_audit_shadow as shadow


def _compare(fitted, reopened):
    return shadow.compare_export_targets(
        fitted, reopened, relative_tolerance=5e-4, absolute_tolerance=1_000_000
    )


@pytest.mark.parametrize("value", [1, 1_000_000, -1])
def test_floor_accepts_collapse(value):
    [row] = _compare([("count", value)], [("count", "household", 0)])
    assert row == {
        "name": "count",
        "entity": "household",
        "fitted": value,
        "reopened": 0,
        "absolute_difference": abs(value),
        "relative_difference": 1,
        "audit_passed": True,
        "shadow_passed": False,
        "collapse": True,
    }


def test_totals_match_by_name_in_either_order():
    fitted = [("money", 4_000_000_000), ("signed", -2)]
    reopened = [("signed", "person", 1), ("money", "tax_unit", 4_001_500_000)]
    rows = _compare(fitted, reopened)
    assert rows == _compare(reversed(fitted), reversed(reopened))
    money, signed = rows
    assert money["name"] == "money" and money["entity"] == "tax_unit"
    assert money["audit_passed"] and money["shadow_passed"]
    assert not money["collapse"]
    assert signed["collapse"] and not signed["shadow_passed"]
    assert signed["relative_difference"] == 1.5


@pytest.mark.parametrize("observed", [0, 1, -1])
def test_zero_fit_requires_exact_match(observed):
    [row] = _compare([("zero", 0)], [("zero", "person", observed)])
    assert row["relative_difference"] is None
    assert row["shadow_passed"] == (observed == 0)
    assert not row["collapse"]


@pytest.mark.parametrize(
    ("fitted", "reopened"),
    [
        ([], []),
        ([("a", 1)] * 2, [("a", "person", 1)]),
        ([("a", 1)], [("a", "person", 1)] * 2),
        ([("a", 1)], []),
        ([], [("a", "person", 1)]),
        ([("a", 1)], [("b", "person", 1)]),
        ([("", 1)], [("", "person", 1)]),
    ],
)
def test_refuses_incomplete_or_ambiguous_rows(fitted, reopened):
    with pytest.raises(ValueError, match="Missing"):
        _compare(fitted, reopened)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_refuses_nonfinite_values_on_either_side(bad):
    with pytest.raises(ValueError, match="Nonfinite"):
        _compare([("a", bad)], [("a", "person", 0)])
    with pytest.raises(ValueError, match="Nonfinite"):
        _compare([("a", 0)], [("a", "person", bad)])


@given(st.integers(-(10**12), 10**12), st.integers(-(10**7), 10**7))
def test_shadow_can_only_tighten_the_audit(fit, delta):
    [row] = _compare([("a", fit)], [("a", "person", fit + delta)])
    assert not row["shadow_passed"] or row["audit_passed"]
    assert row["collapse"] == (fit != 0 and fit * (fit + delta) <= 0)


@pytest.fixture
def audit(monkeypatch, tmp_path, caplog):
    from tools import build_us_fiscal_refresh_release as builder

    caplog.set_level(logging.INFO, logger="microcosm.us.export_audit")
    target = SimpleNamespace(row_name="count", entity="household")
    registry = SimpleNamespace(to_target_set=lambda: (target,))
    materialize = Mock(return_value=(object(), object(), registry, {}))
    monkeypatch.setattr(builder, "_load_frame", lambda path: object())
    monkeypatch.setattr(builder, "_materialize_target_frame_and_rows", materialize)
    monkeypatch.setattr(builder, "_exported_target_values", lambda *args: (0.0,))

    def run(fitted):
        result = SimpleNamespace(
            diagnostics=(SimpleNamespace(name="count", final_estimate=fitted),)
        )
        try:
            return builder._assert_export_matches_calibration(
                tmp_path / "synthetic.h5", result, ()
            )
        finally:
            materialize.assert_called_once()
            assert not list(tmp_path.iterdir())

    return run


_FAILURE = (
    "Post-export sanity failed: count exported value 0 differs from "
    "calibration final estimate 2e+06 by more than 1e+06"
)


@pytest.mark.parametrize("fitted", [1, 1_000_000, 2_000_000])
def test_record_matches_gate_even_when_audit_raises(audit, caplog, fitted):
    if fitted == 2_000_000:
        with pytest.raises(RuntimeError) as failure:
            audit(fitted)
        assert str(failure.value) == _FAILURE
    else:
        assert audit(fitted) is None
    [row] = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "microcosm.us.export_audit"
    ]
    assert row["audit_passed"] == (fitted != 2_000_000)
    assert row["collapse"] and not row["shadow_passed"]


@pytest.mark.parametrize("fitted", [1, 2_000_000])
@pytest.mark.parametrize("fault", ["import", "helper", "sink", "warning"])
def test_diagnostic_failure_preserves_outcome(audit, monkeypatch, fitted, fault):
    def fail(*args, **kwargs):
        if fault == "warning":
            warnings.warn("synthetic warning", stacklevel=2)
        raise OSError("synthetic failure")

    broken = Mock(side_effect=fail)
    if fault == "import":
        monkeypatch.setitem(sys.modules, "tools.us_export_audit_shadow", None)
        monkeypatch.setitem(sys.modules, "us_export_audit_shadow", None)
    elif fault == "helper":
        monkeypatch.setattr(shadow, "compare_export_targets", broken)
    else:
        monkeypatch.setattr(shadow._LOGGER, "info", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if fitted == 1:
            assert audit(fitted) is None
        else:
            with pytest.raises(RuntimeError) as failure:
                audit(fitted)
            assert str(failure.value) == _FAILURE
    if fault != "import":
        broken.assert_called_once()
