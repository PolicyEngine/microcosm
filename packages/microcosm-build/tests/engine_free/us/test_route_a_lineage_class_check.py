"""The d1712 stage-001 lineage check accepts only the 9/30 float-rounding class."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from test_support.microcosm_build.us_modal_stage_plan_tool import ROOT


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location(
        "route_a_lineage_class_check", ROOT / "tools/route_a/lineage_class_check.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _tables(rent, *, other=(1.0, 2.0), ages=(30, 40, 50), index=(1, 2, 3)):
    return {
        "person": pd.DataFrame(
            {"pre_subsidy_rent": np.asarray(rent, dtype=float), "age": list(ages)},
            index=pd.Index(list(index), name="person_id"),
        ),
        "household": pd.DataFrame(
            {"other": np.asarray(other, dtype=float)},
            index=pd.Index([1, 2], name="household_id"),
        ),
    }


def _run(check, monkeypatch, tmp_path, local, modal):
    paths = {tmp_path / "local.h5": local, tmp_path / "modal.h5": modal}
    for path in paths:
        path.write_bytes(path.name.encode())
    monkeypatch.setattr(check, "tables", lambda path: paths[Path(path)])
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["check", *(str(p) for p in paths), str(out)])
    return check.main(), json.loads(out.read_text())


def test_identical_frames_pass_with_no_differences(check, monkeypatch, tmp_path):
    rc, verdict = _run(
        check,
        monkeypatch,
        tmp_path,
        _tables([100.0, 0.0, 250.5]),
        _tables([100.0, 0.0, 250.5]),
    )
    assert rc == 0
    assert verdict["inside_accepted_class"] is True
    assert verdict["differences"] == []


def test_ulp_difference_in_the_9_30_column_is_inside_the_class(
    check, monkeypatch, tmp_path
):
    modal = [100.0, 0.0, 250.5 * (1 + 4e-16)]
    rc, verdict = _run(
        check, monkeypatch, tmp_path, _tables([100.0, 0.0, 250.5]), _tables(modal)
    )
    assert rc == 0
    [difference] = verdict["differences"]
    assert (difference["table"], difference["column"]) == ("person", "pre_subsidy_rent")
    assert difference["rows_differ"] == 1
    assert difference["max_rel"] <= check.REL_TOL


@pytest.mark.parametrize(
    ("local", "modal", "problem"),
    [
        # Within tolerance, but not the 9/30 column: stops for Max.
        (
            _tables([1.0, 2.0, 3.0]),
            _tables([1.0, 2.0, 3.0], other=(1.0, 2.0 * (1 + 4e-16))),
            "not the 9/30 column",
        ),
        # Above 1e-12 relative in the accepted column.
        (_tables([1.0, 2.0, 3.0]), _tables([1.0, 2.0, 3.001]), "difference above"),
        # A non-float column that differs.
        (
            _tables([1.0, 2.0, 3.0]),
            _tables([1.0, 2.0, 3.0], ages=(30, 40, 51)),
            "non-float column differs",
        ),
        # NaN positions that differ.
        (_tables([1.0, np.nan, 3.0]), _tables([1.0, 2.0, 3.0]), "NaN positions differ"),
        # A shape change.
        (
            _tables([1.0, 2.0, 3.0]),
            _tables([1.0, 2.0], ages=(30, 40), index=(1, 2)),
            "shape",
        ),
        # The same shape on a different index.
        (
            _tables([1.0, 2.0, 3.0]),
            _tables([1.0, 2.0, 3.0], index=(1, 2, 4)),
            "index differs",
        ),
    ],
)
def test_anything_outside_the_class_fails(
    check, monkeypatch, tmp_path, local, modal, problem
):
    rc, verdict = _run(check, monkeypatch, tmp_path, local, modal)
    assert rc == 1
    assert verdict["inside_accepted_class"] is False
    assert any(problem in entry for entry in verdict["problems"])


def test_each_value_within_tolerance_but_the_total_beyond_it_fails(
    check, monkeypatch, tmp_path
):
    # Every value moves by at most 5e-13 relative, but signed values cancel,
    # so the column total moves by about 5e-7 relative.
    local = _tables([1e6, -999999.0, 0.0])
    modal = _tables([1e6 * (1 + 5e-13), -999999.0, 0.0])
    rc, verdict = _run(check, monkeypatch, tmp_path, local, modal)
    assert rc == 1
    [difference] = verdict["differences"]
    assert difference["max_rel"] <= check.REL_TOL < difference["sum_rel_diff"]
    assert any("difference above" in entry for entry in verdict["problems"])


def test_a_dtype_change_fails(check, monkeypatch, tmp_path):
    modal = _tables([1.0, 2.0, 3.0])
    modal["person"]["age"] = modal["person"]["age"].astype(float)
    rc, verdict = _run(check, monkeypatch, tmp_path, _tables([1.0, 2.0, 3.0]), modal)
    assert rc == 1
    assert any("dtype" in entry for entry in verdict["problems"])


def test_a_renamed_column_fails(check, monkeypatch, tmp_path):
    # Same shape, different names (an extra column is caught as a shape change).
    modal = _tables([1.0, 2.0, 3.0])
    modal["person"] = modal["person"].rename(columns={"age": "age_years"})
    rc, verdict = _run(check, monkeypatch, tmp_path, _tables([1.0, 2.0, 3.0]), modal)
    assert rc == 1
    assert any("column names or order" in entry for entry in verdict["problems"])


def test_nans_at_the_same_positions_with_an_ulp_difference_pass(
    check, monkeypatch, tmp_path
):
    local = _tables([1.0, np.nan, 3.0])
    modal = _tables([1.0, np.nan, 3.0 * (1 + 4e-16)])
    rc, verdict = _run(check, monkeypatch, tmp_path, local, modal)
    assert rc == 0
    [difference] = verdict["differences"]
    assert difference["rows_differ"] == 1


def test_a_missing_table_fails(check, monkeypatch, tmp_path):
    modal = _tables([1.0, 2.0, 3.0])
    del modal["household"]
    rc, verdict = _run(check, monkeypatch, tmp_path, _tables([1.0, 2.0, 3.0]), modal)
    assert rc == 1
    assert any("table sets differ" in entry for entry in verdict["problems"])


_RENTS = st.lists(
    st.floats(min_value=0.0, max_value=1e7, allow_nan=False), min_size=1, max_size=40
)


@settings(max_examples=60, deadline=None)
@given(rents=_RENTS, data=st.data())
def test_property_nonnegative_rents_within_1e13_are_inside(check, rents, data):
    # Rent is non-negative, so per-value perturbations of at most 1e-13
    # relative keep the total within 1e-12 relative too.
    eps = data.draw(
        st.lists(
            st.floats(min_value=-1e-13, max_value=1e-13),
            min_size=len(rents),
            max_size=len(rents),
        )
    )
    local = pd.Series(rents, dtype=float)
    modal = pd.Series(
        [r * (1 + e) for r, e in zip(rents, eps, strict=True)], dtype=float
    )
    entry = check.compare_column("person", "pre_subsidy_rent", local, modal)
    assert entry is None or "problem" not in entry


@settings(max_examples=60, deadline=None)
@given(rents=_RENTS, data=st.data())
def test_property_any_value_moved_by_1e9_is_outside(check, rents, data):
    position = data.draw(st.integers(min_value=0, max_value=len(rents) - 1))
    local = pd.Series(rents, dtype=float)
    moved = list(rents)
    moved[position] = rents[position] * (1 + 1e-9) + 1.0
    entry = check.compare_column(
        "person", "pre_subsidy_rent", local, pd.Series(moved, dtype=float)
    )
    assert entry is not None and "problem" in entry


@given(exponent=st.integers(-1022, 950))
def test_rent_total_survives_cancellation(check, exponent):
    unit = 2.0**exponent
    large = unit * 2**60
    local = pd.Series([large, unit, -large, -unit])
    modal = local.copy()
    modal.iloc[1] = np.nextafter(unit, np.inf)
    entry = check.compare_column("person", "pre_subsidy_rent", local, modal)
    assert entry["max_rel"] <= check.REL_TOL
    assert entry["sum_local"] == 0
    assert entry["sum_modal"] == modal.iloc[1] - unit
    assert entry["sum_rel_diff"] == 1
    assert "problem" in entry


@given(exponent=st.integers(-1022, 1023))
def test_balanced_rent_changes_with_zero_totals_pass(check, exponent):
    value = 2.0**exponent
    moved = np.nextafter(value, np.inf)
    entry = check.compare_column(
        "person",
        "pre_subsidy_rent",
        pd.Series([value, -value]),
        pd.Series([moved, -moved]),
    )
    assert entry["sum_rel_diff"] == 0
    assert "problem" not in entry


@pytest.mark.parametrize("prefix", [[np.inf], [-np.inf, np.inf], [1e308, 1e308]])
def test_uncomputable_total_stops_only_differing_rents(check, prefix):
    local = pd.Series([*prefix, 1.0])
    modal = pd.Series([*prefix, np.nextafter(1.0, np.inf)])
    assert check.compare_column("person", "pre_subsidy_rent", local, local) is None
    entry = check.compare_column("person", "pre_subsidy_rent", local, modal)
    assert "total" in entry["problem"]


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("change", ["name", "dtype", "neither"])
def test_index_metadata(check, monkeypatch, tmp_path, multi, change):
    local = _tables([1, 2, 3])
    modal = _tables([1, 2, 3])
    index = local["person"].index
    other = index
    if change == "name":
        other = index.rename("renamed")
    if change == "dtype":
        other = index.astype(float)
    if multi:
        index = pd.MultiIndex.from_arrays([[0, 0, 1], index])
        other = pd.MultiIndex.from_arrays([[0, 0, 1], other])
    local["person"].index = index
    modal["person"].index = other
    rc, verdict = _run(check, monkeypatch, tmp_path, local, modal)
    assert rc == int(change != "neither")
    if rc:
        assert "index differs" in verdict["problems"][0]


def test_one_step_esi_change_still_stops(check, monkeypatch, tmp_path):
    local = _tables([1, 2, 3])
    modal = _tables([1, 2, 3])
    column = "employer_sponsored_insurance_premiums"
    local["person"][column] = 1.0
    modal["person"][column] = np.nextafter(1.0, np.inf)
    rc, verdict = _run(check, monkeypatch, tmp_path, local, modal)
    assert rc == 1
    assert "not the 9/30 column" in verdict["problems"][0]


def test_subnormal_rent_total_has_no_denominator_floor(check):
    value = np.finfo(float).tiny
    local = pd.Series([value, -value])
    modal = pd.Series([np.nextafter(value, np.inf), -value])
    entry = check.compare_column("person", "pre_subsidy_rent", local, modal)
    assert entry["sum_rel_diff"] == 1
    assert "problem" in entry
