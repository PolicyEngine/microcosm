"""What a weight vector does to each congressional district, and the fit of
every target row by family, level and role.

Both are report-only evidence in the release tool's calibration summary
(``weight_origin`` and ``fit_by_family_level_role``), computed from the lean
frame's household columns, a weight vector and the target matrix. Every
measure is computed here on small fabricated frames (seeded random weights,
districts, spines and source ids; no real data) and checked against a
row-by-row computation written in this file:

1. By district: the rows, Kish ESS over distinct source households, the share
   of the weight on the 5 heaviest rows and on the heaviest 1% of rows, the
   fewest rows holding half the weight, and the donor rows' share.
2. Across districts: the lowest, 10th percentile and median district ESS, and
   the districts under each reported threshold, over rows and over distinct
   households.
3. The fit table: one cell for each (family, geography level, role) the
   records carry, whatever their roles, with the held-out scoring's error
   summary at each weight vector.
4. The district ESS gate checks its floors on ESS over distinct households
   too, report only: without that report the entry, its verdict, its failure
   lines and its limitation are what they were.
"""

from __future__ import annotations

import importlib.util
import json
import math
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microcosm.build.area_support import effective_sample_size_by_group
from microcosm.build.target_holdouts import error_summary
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_tool_module():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_acs_local_release_district_weights", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_TOOL = _load_tool_module()
_CD = _TOOL.cd_surface
_GATE = _TOOL.district_ess_collapse_gate
_LIMITATION = _TOOL.district_ess_collapse_limitation
_DISTINCT = _CD.DISTINCT_ESS_BY_DISTRICT
ACS = "acs_2024_1yr"
DONOR = "asec_puf"
SEEDS = range(10)
#: A district of three rows: fewer than the 5 heaviest rows reported.
SMALL_DISTRICT = 5001


# ---------------------------------------------------------------------------
# Fabricated frames and the row-by-row computations
# ---------------------------------------------------------------------------


def _households(seed: int, n: int = 1200) -> SimpleNamespace:
    """A fabricated household table and two weight vectors.

    Source ids are drawn from few values, so many rows are copies of one
    source household, in one district and across districts, and ACS and
    donor ids collide (the spine tells them apart).
    """

    rng = np.random.default_rng(seed)
    district = rng.choice(np.asarray([101, 102, 601, 602, 603, 3601, 4801]), size=n)
    district[-3:] = SMALL_DISTRICT
    spine = np.where(rng.random(n) < 0.35, DONOR, ACS).astype(object)
    source = rng.integers(0, n // 3, size=n)
    design = rng.lognormal(0.0, 0.6, size=n)
    calibrated = design * rng.lognormal(0.0, 1.4, size=n)
    calibrated[rng.random(n) < 0.05] = 0.0
    calibrated[-3:] = rng.uniform(1.0, 2.0, size=3)
    return SimpleNamespace(
        district=district,
        spine=spine,
        source=source,
        design=design,
        calibrated=calibrated,
    )


def _rows_of(district) -> dict[str, list[int]]:
    rows: dict[str, list[int]] = defaultdict(list)
    for row, code in enumerate(np.asarray(district).tolist()):
        rows[str(code)].append(row)
    return dict(sorted(rows.items()))


def _kish(values) -> float:
    values = [float(value) for value in values]
    total = math.fsum(values)
    squares = math.fsum(value * value for value in values)
    return total * total / squares if squares > 0 else 0.0


def _heaviest(weights, rows) -> list[float]:
    return sorted((float(weights[row]) for row in rows), reverse=True)


def _top_share(weights, rows, k: int) -> float:
    ordered = _heaviest(weights, rows)
    total = math.fsum(ordered)
    return math.fsum(ordered[:k]) / total if total > 0 else 0.0


def _rows_holding(weights, rows, share: float) -> int:
    ordered = _heaviest(weights, rows)
    # One running sum, heaviest first, for the total and the count alike.
    total = 0.0
    for value in ordered:
        total += value
    running = 0.0
    for count, value in enumerate(ordered, start=1):
        running += value
        if total > 0 and running >= share * total:
            return count
    return 0


def _has_source(value) -> bool:
    return not (isinstance(value, float) and math.isnan(value))


def _distinct_ess(weights, rows, spine, source) -> float:
    pooled: dict[tuple, float] = defaultdict(float)
    for row in rows:
        if _has_source(source[row]):
            pooled[(str(spine[row]), source[row])] += float(weights[row])
    return _kish(pooled.values())


def _donor_share(weights, rows, spine) -> float:
    total = math.fsum(float(weights[row]) for row in rows)
    donor = math.fsum(float(weights[row]) for row in rows if spine[row] == DONOR)
    return donor / total if total > 0 else 0.0


def _sparse_matrix(rng, shape: tuple[int, int], density: float) -> sparse.csr_array:
    """A random float32 CSR target matrix, as a checkpoint stores it."""

    dense = rng.random(shape) * (rng.random(shape) < density)
    return sparse.csr_array(dense.astype(np.float32))


def _assert_close_maps(actual: dict, expected: dict, rtol: float = 1e-10) -> None:
    assert list(actual) == list(expected)
    np.testing.assert_allclose(
        list(actual.values()), list(expected.values()), rtol=rtol, atol=0.0
    )


# ---------------------------------------------------------------------------
# 1. By district
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_district_measures_match_a_row_by_row_computation(seed) -> None:
    frame = _households(seed)
    rows = _rows_of(frame.district)
    for weights in (frame.design, frame.calibrated):
        measures = _CD.district_weight_measures(
            weights, frame.district, spine=frame.spine, source_id=frame.source
        )
        assert measures["rows_by_district"] == {
            code: len(held) for code, held in rows.items()
        }
        _assert_close_maps(
            measures["top_5_rows_weight_share_by_district"],
            {code: _top_share(weights, held, 5) for code, held in rows.items()},
        )
        _assert_close_maps(
            measures["top_1pct_weight_share_by_district"],
            {
                code: _top_share(weights, held, max(1, math.ceil(0.01 * len(held))))
                for code, held in rows.items()
            },
        )
        assert measures["rows_holding_half_weight_by_district"] == {
            code: _rows_holding(weights, held, 0.5) for code, held in rows.items()
        }
        _assert_close_maps(
            measures[_DISTINCT],
            {
                code: _distinct_ess(weights, held, frame.spine, frame.source)
                for code, held in rows.items()
            },
        )
        _assert_close_maps(
            measures["donor_weight_share_by_district"],
            {
                code: _donor_share(weights, held, frame.spine)
                for code, held in rows.items()
            },
        )
        assert measures["donor_spine"] == DONOR
        # A district of 5 rows or fewer has all its weight on its 5 heaviest.
        assert (
            measures["top_5_rows_weight_share_by_district"][str(SMALL_DISTRICT)] == 1.0
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_district_summary_counts_districts_under_each_threshold(seed) -> None:
    frame = _households(seed)
    rows = _rows_of(frame.district)
    measures = _CD.district_weight_measures(
        frame.design, frame.district, spine=frame.spine, source_id=frame.source
    )
    summary = measures["district_effective_sample_size_summary"]
    assert summary["thresholds"] == [100, 150, 200]
    for label, by_district in (
        ("rows", {code: _kish(frame.design[held]) for code, held in rows.items()}),
        (
            "distinct_households",
            {
                code: _distinct_ess(frame.design, held, frame.spine, frame.source)
                for code, held in rows.items()
            },
        ),
    ):
        values = np.asarray(list(by_district.values()))
        assert summary[label]["n"] == len(rows)
        assert summary[label]["lowest"] == pytest.approx(values.min(), rel=1e-10)
        assert summary[label]["p10"] == pytest.approx(
            np.quantile(values, 0.1), rel=1e-10
        )
        assert summary[label]["median"] == pytest.approx(np.median(values), rel=1e-10)
        assert summary[label]["p90"] == pytest.approx(
            np.quantile(values, 0.9), rel=1e-10
        )
        assert summary[label]["highest"] == pytest.approx(values.max(), rel=1e-10)
        for threshold in (100, 150, 200):
            assert summary[label][f"under_{threshold}"] == int(
                (values < threshold).sum()
            )


def test_ess_floor_summary_counts_strictly_under_each_threshold() -> None:
    by_area = {"a": 99.5, "b": 100.0, "c": 149.0, "d": 150.0, "e": 260.0}
    values = list(by_area.values())
    summary = _CD.ess_floor_summary(by_area, thresholds=(100, 150, 200, 99.75))
    assert summary == {
        "n": 5,
        "lowest": 99.5,
        "p10": pytest.approx(np.quantile(values, 0.1)),
        "median": 149.0,
        "p90": pytest.approx(np.quantile(values, 0.9)),
        "highest": 260.0,
        "under_100": 1,
        "under_150": 3,
        "under_200": 4,
        "under_99.75": 1,
    }
    # The key is the threshold as given, so a float threshold keeps its form.
    assert "under_100.0" in _CD.ess_floor_summary(by_area, thresholds=(100.0,))
    # With no thresholds it is the distribution alone, as for shares.
    assert list(_CD.ess_floor_summary(by_area, thresholds=())) == [
        "n",
        "lowest",
        "p10",
        "median",
        "p90",
        "highest",
    ]
    assert _CD.ess_floor_summary({}) == {"n": 0}


def test_every_map_has_its_distribution_and_survives_json() -> None:
    frame = _households(0)
    measures = _CD.district_weight_measures(
        frame.calibrated, frame.district, spine=frame.spine, source_id=frame.source
    )
    for name, values in measures.items():
        if name.endswith("_by_district") and name != "rows_by_district":
            distribution = measures[f"{name}_distribution"]
            assert distribution["n"] == len(values)
            assert distribution["min"] == min(values.values())
            assert distribution["max"] == max(values.values())
    assert json.loads(json.dumps(measures)) == measures


def test_without_spine_or_source_ids_only_row_measures_are_reported() -> None:
    frame = _households(1)
    rows_only = _CD.district_weight_measures(frame.design, frame.district)
    assert set(rows_only) == {
        "rows_by_district",
        "top_5_rows_weight_share_by_district",
        "top_5_rows_weight_share_by_district_distribution",
        "top_1pct_weight_share_by_district",
        "top_1pct_weight_share_by_district_distribution",
        "rows_holding_half_weight_by_district",
        "rows_holding_half_weight_by_district_distribution",
        "district_effective_sample_size_summary",
    }
    assert set(rows_only["district_effective_sample_size_summary"]) == {
        "thresholds",
        "rows",
    }
    spine_only = _CD.district_weight_measures(
        frame.design, frame.district, spine=frame.spine
    )
    assert "donor_weight_share_by_district" in spine_only
    assert _DISTINCT not in spine_only
    other_donor = _CD.district_weight_measures(
        frame.design, frame.district, spine=frame.spine, donor_spine=ACS
    )
    assert other_donor["donor_spine"] == ACS
    for code, share in other_donor["donor_weight_share_by_district"].items():
        assert share == pytest.approx(
            1.0 - spine_only["donor_weight_share_by_district"][code], abs=1e-12
        )


def test_a_district_with_no_weight_holds_nothing() -> None:
    weights = np.asarray([0.0, 0.0, 3.0, 1.0])
    district = np.asarray([7, 7, 8, 8])
    spine = np.asarray([DONOR, ACS, DONOR, ACS], dtype=object)
    measures = _CD.district_weight_measures(
        weights, district, spine=spine, source_id=np.arange(4)
    )
    assert measures["top_5_rows_weight_share_by_district"] == {"7": 0.0, "8": 1.0}
    assert measures["top_1pct_weight_share_by_district"] == {"7": 0.0, "8": 0.75}
    assert measures["rows_holding_half_weight_by_district"] == {"7": 0, "8": 1}
    assert measures["donor_weight_share_by_district"] == {"7": 0.0, "8": 0.75}
    assert measures[_DISTINCT]["7"] == 0.0
    assert measures[_DISTINCT]["8"] == pytest.approx(16.0 / 10.0)


def test_copies_of_one_source_household_count_once_in_each_district() -> None:
    # Rows 0 and 1 are copies of ACS household 5 in district 1; row 2 is a
    # copy of it in district 2; row 3 is donor household 5, another
    # household; row 4 has no source id.
    weights = np.asarray([1.0, 3.0, 2.0, 2.0, 9.0])
    district = np.asarray([1, 1, 2, 2, 1])
    spine = np.asarray([ACS, ACS, ACS, DONOR, ACS], dtype=object)
    source = np.asarray([5.0, 5.0, 5.0, 5.0, np.nan])
    by_district = _CD.distinct_household_ess_by_group(weights, district, spine, source)
    assert by_district == {"1": 1.0, "2": 2.0}
    # No source id anywhere: no distinct household, ESS 0, the district kept.
    assert _CD.distinct_household_ess_by_group(
        weights, district, spine, np.full(5, np.nan)
    ) == {"1": 0.0, "2": 0.0}
    assert (
        _CD.distinct_household_ess_by_group(
            np.empty(0), np.empty(0), np.empty(0), np.empty(0)
        )
        == {}
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_distinct_household_ess_is_row_ess_without_copies_and_at_most_it_with(
    seed,
) -> None:
    frame = _households(seed)
    by_rows = effective_sample_size_by_group(frame.calibrated, frame.district)
    unique = _CD.distinct_household_ess_by_group(
        frame.calibrated, frame.district, frame.spine, np.arange(len(frame.spine))
    )
    _assert_close_maps(unique, by_rows, rtol=1e-12)
    pooled = _CD.distinct_household_ess_by_group(
        frame.calibrated, frame.district, frame.spine, frame.source
    )
    assert list(pooled) == list(by_rows)
    for code, ess in pooled.items():
        assert ess <= by_rows[code] * (1.0 + 1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_district_measures_are_the_same_under_a_permutation_of_rows(seed) -> None:
    frame = _households(seed)
    order = np.random.default_rng(seed + 100).permutation(len(frame.district))
    kept = _CD.district_weight_measures(
        frame.calibrated, frame.district, spine=frame.spine, source_id=frame.source
    )
    shuffled = _CD.district_weight_measures(
        frame.calibrated[order],
        frame.district[order],
        spine=frame.spine[order],
        source_id=frame.source[order],
    )
    assert kept["rows_by_district"] == shuffled["rows_by_district"]
    assert (
        kept["rows_holding_half_weight_by_district"]
        == shuffled["rows_holding_half_weight_by_district"]
    )
    for name in (
        "top_5_rows_weight_share_by_district",
        "top_1pct_weight_share_by_district",
        "donor_weight_share_by_district",
        _DISTINCT,
    ):
        _assert_close_maps(kept[name], shuffled[name])


@pytest.mark.parametrize("bad", (-1.0, float("nan"), float("inf")))
def test_district_measures_refuse_a_negative_nan_or_infinite_weight(bad) -> None:
    weights = np.asarray([1.0, bad, 2.0])
    district = np.asarray([1, 1, 2])
    for measure in (
        lambda: _CD.top_rows_weight_share_by_group(weights, district),
        lambda: _CD.top_fraction_weight_share_by_group(weights, district),
        lambda: _CD.rows_holding_weight_share_by_group(weights, district),
        lambda: _CD.weight_share_by_group(weights, district, [True, False, True]),
        lambda: _CD.distinct_household_ess_by_group(
            weights, district, [ACS] * 3, [1, 2, 3]
        ),
        lambda: _CD.district_weight_measures(weights, district),
    ):
        with pytest.raises(ValueError, match="finite, non-negative"):
            measure()


def test_district_measures_refuse_misaligned_columns_and_bad_parameters() -> None:
    weights = np.ones(4)
    with pytest.raises(ValueError, match="do not align"):
        _CD.top_rows_weight_share_by_group(weights, [1, 2, 3])
    with pytest.raises(ValueError, match="do not align"):
        _CD.weight_share_by_group(weights, [1, 1, 2, 2], [True, False])
    with pytest.raises(ValueError, match="do not align"):
        _CD.distinct_household_ess_by_group(weights, [1, 1, 2, 2], [ACS] * 4, [1])
    with pytest.raises(ValueError, match="one-dimensional"):
        _CD.rows_holding_weight_share_by_group(np.ones((2, 2)), [1, 2])
    for rows in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="rows must be a positive integer"):
            _CD.top_rows_weight_share_by_group(weights, [1, 1, 2, 2], rows)
    for fraction in (0.0, 1.5):
        with pytest.raises(ValueError, match="fraction must be in"):
            _CD.top_fraction_weight_share_by_group(weights, [1, 1, 2, 2], fraction)
    for share in (0.0, 1.01):
        with pytest.raises(ValueError, match="share must be in"):
            _CD.rows_holding_weight_share_by_group(weights, [1, 1, 2, 2], share)


# ---------------------------------------------------------------------------
# The weight summary the calibration summary records
# ---------------------------------------------------------------------------


def test_weight_origin_summary_carries_the_district_measures() -> None:
    frame = _households(2)
    source = frame.source.astype(np.float64)
    source[:4] = np.nan
    summary = _CD.weight_origin_summary(
        frame.calibrated, spine=frame.spine, source_id=source, district=frame.district
    )
    measures = _CD.district_weight_measures(
        frame.calibrated, frame.district, spine=frame.spine, source_id=source
    )
    assert {name: summary[name] for name in measures} == measures
    assert summary["distinct_key"] == ["household_spine", "household_source_id"]
    assert summary["rows_without_source_id"] == 4
    # The gate's per-district maps over rows and over distinct households
    # cover the same districts, and the summary's figures are theirs.
    assert list(summary[_DISTINCT]) == list(
        summary["effective_sample_size_by_district"]
    )
    assert summary["district_effective_sample_size_summary"][
        "rows"
    ] == _CD.ess_floor_summary(summary["effective_sample_size_by_district"])
    assert json.loads(json.dumps(summary)) == summary
    without_district = _CD.weight_origin_summary(
        frame.calibrated, spine=frame.spine, source_id=source
    )
    assert not set(measures) & set(without_district)


# ---------------------------------------------------------------------------
# 3. The fit table
# ---------------------------------------------------------------------------


FAMILIES = ("soi_agi", "acs_households", "snap_participants")
LEVELS = ("national", "state", "congressional_district")
#: Three roles, one of which the calibrator never trains on and the targets
#: PR may add; the table keys by whatever roles the records carry.
ROLES = ("train", "holdout", "scored_only")


def _fit_records(seed: int, n: int = 240, role_field: str = "role"):
    rng = np.random.default_rng(seed)
    records = [
        {
            "family": str(rng.choice(FAMILIES)),
            "geography_level": str(rng.choice(LEVELS)),
            role_field: str(rng.choice(ROLES)),
            "value": float(rng.choice((0.4, 25.0, 3e4, -80.0))),
        }
        for _ in range(n)
    ]
    targets = np.asarray([record["value"] for record in records])
    design = targets * (1.0 + rng.normal(0.0, 0.3, size=n)) + rng.normal(0, 0.5, n)
    calibrated = targets * (1.0 + rng.normal(0.0, 0.06, size=n))
    return records, targets, {"design": design, "calibrated": calibrated}


@pytest.mark.parametrize("seed", SEEDS)
def test_fit_table_has_a_cell_for_each_family_level_and_role(seed) -> None:
    records, targets, estimates = _fit_records(seed)
    table = _CD.fit_by_family_level_role(records, targets, estimates, cap=1.0)
    cells: dict[tuple, list[int]] = defaultdict(list)
    for row, record in enumerate(records):
        cells[(record["family"], record["geography_level"], record["role"])].append(row)
    assert [
        (cell["family"], cell["geography_level"], cell["role"])
        for cell in table["cells"]
    ] == sorted(cells)
    for cell in table["cells"]:
        rows = cells[(cell["family"], cell["geography_level"], cell["role"])]
        assert cell["rows"] == len(rows)
        for label, values in estimates.items():
            assert cell[label] == error_summary(values[rows], targets[rows], cap=1.0)
            errors = [
                abs(values[row] - targets[row]) / max(abs(targets[row]), 1.0)
                for row in rows
            ]
            assert cell[label]["fraction_within_10pct"] == pytest.approx(
                sum(error <= 0.10 for error in errors) / len(errors)
            )
            assert cell[label]["mean_abs_rel_error"] == pytest.approx(
                math.fsum(errors) / len(errors)
            )
    assert table["report_only"] is True
    assert table["role_field"] == "role"
    assert table["target_loss_cap"] == 1.0
    assert table["rows_by_role"] == dict(
        sorted(Counter(record["role"] for record in records).items())
    )
    assert {cell["role"] for cell in table["cells"]} <= set(ROLES)
    assert json.loads(json.dumps(table)) == table


def test_fit_table_reads_the_role_field_it_is_given() -> None:
    records, targets, estimates = _fit_records(3, role_field="harness_role")
    table = _CD.fit_by_family_level_role(
        records, targets, estimates, cap=2.0, role_field="harness_role"
    )
    assert table["role_field"] == "harness_role"
    assert {cell["role"] for cell in table["cells"]} == set(ROLES)
    assert sum(cell["rows"] for cell in table["cells"]) == len(records)
    assert sum(table["rows_by_role"].values()) == len(records)
    # Records without the field fall in one cell per family and level.
    unrolled = _CD.fit_by_family_level_role(records, targets, estimates, cap=2.0)
    assert {cell["role"] for cell in unrolled["cells"]} == {None}
    assert unrolled["rows_by_role"] == {"None": len(records)}


def test_fit_table_refuses_misaligned_targets_or_estimates() -> None:
    records, targets, estimates = _fit_records(4, n=12)
    with pytest.raises(ValueError, match="targets do not align"):
        _CD.fit_by_family_level_role(records, targets[:-1], estimates, cap=1.0)
    with pytest.raises(ValueError, match="calibrated estimates do not align"):
        _CD.fit_by_family_level_role(
            records,
            targets,
            {"design": estimates["design"], "calibrated": targets[:-1]},
            cap=1.0,
        )
    empty = _CD.fit_by_family_level_role([], np.empty(0), {"design": []}, cap=1.0)
    assert empty["cells"] == [] and empty["rows_by_role"] == {}


@pytest.mark.parametrize("seed", SEEDS)
def test_row_estimates_are_the_matrix_product_in_any_chunking(seed) -> None:
    rng = np.random.default_rng(seed)
    matrix = _sparse_matrix(rng, (23, 40), 0.3)
    weights = rng.lognormal(0.0, 1.0, size=40)
    whole = _CD.row_estimates(matrix, weights)
    assert whole.dtype == np.float64
    np.testing.assert_allclose(
        whole, matrix.toarray().astype(np.float64) @ weights, rtol=1e-12
    )
    for chunk_rows in (1, 4, 22, 23, 24):
        np.testing.assert_array_equal(
            _CD.row_estimates(matrix, weights, chunk_rows=chunk_rows), whole
        )
    assert _CD.row_estimates(matrix[:0], weights).shape == (0,)


# ---------------------------------------------------------------------------
# The calibration summary's evidence
# ---------------------------------------------------------------------------


def _evidence_inputs(seed: int) -> dict:
    """``calibration_evidence``'s inputs on a fabricated frame: train rows at
    three levels and held-out state rows, so no district or county holdout is
    scored."""

    frame = _households(seed, n=300)
    households = pd.DataFrame(
        {
            "household_spine": frame.spine,
            "household_source_id": frame.source,
            "state_fips": frame.district // 100,
            "congressional_district_geoid": frame.district,
        }
    )
    rng = np.random.default_rng(seed)
    matrix = _sparse_matrix(rng, (30, 300), 0.2)
    design = matrix.toarray().astype(np.float64) @ frame.design
    roles = [
        {
            "name": f"target_{row}",
            "family": FAMILIES[row % 3],
            "geography_level": LEVELS[row % 3],
            "role": "holdout" if row % 7 == 0 and row % 3 == 1 else "train",
            "value": float(design[row] * rng.uniform(0.8, 1.2)),
        }
        for row in range(30)
    ]
    return {
        "frame": SimpleNamespace(table=lambda entity: households),
        "roles": roles,
        "matrix": matrix,
        "design_weights": frame.design,
        "weights": frame.calibrated,
        "target_loss_cap": 1.0,
    }


def test_calibration_evidence_records_the_fit_table_and_district_measures() -> None:
    inputs = _evidence_inputs(5)
    evidence = _TOOL.calibration_evidence(**inputs)
    roles, matrix = inputs["roles"], inputs["matrix"]
    targets = np.asarray([record["value"] for record in roles])
    dense = matrix.toarray().astype(np.float64)
    table = evidence["fit_by_family_level_role"]
    assert sum(cell["rows"] for cell in table["cells"]) == len(roles)
    assert table["rows_by_role"] == dict(
        sorted(Counter(record["role"] for record in roles).items())
    )
    for cell in table["cells"]:
        rows = [
            row
            for row, record in enumerate(roles)
            if (record["family"], record["geography_level"], record["role"])
            == (cell["family"], cell["geography_level"], cell["role"])
        ]
        for label, weights in (
            ("design", inputs["design_weights"]),
            ("calibrated", inputs["weights"]),
        ):
            assert cell[label] == pytest.approx(
                error_summary((dense @ weights)[rows], targets[rows], cap=1.0),
                rel=1e-9,
            )
    for half in ("design", "calibrated"):
        summary = evidence["weight_origin"][half]
        assert _DISTINCT in summary
        assert "top_5_rows_weight_share_by_district" in summary
        assert "district_effective_sample_size_summary" in summary
    # Recomputed from the same checkpoint and weights, the evidence is the
    # same JSON, as calibrate's resume shortcut requires of it.
    again = _TOOL.calibration_evidence(**_evidence_inputs(5))
    assert json.dumps(again, sort_keys=True) == json.dumps(evidence, sort_keys=True)


# ---------------------------------------------------------------------------
# 4. The district ESS gate's report over distinct households
# ---------------------------------------------------------------------------


def _weight_origin(frame) -> dict:
    columns = {
        "spine": frame.spine,
        "source_id": frame.source,
        "district": frame.district,
    }
    return {
        "design": _CD.weight_origin_summary(frame.design, **columns),
        "calibrated": _CD.weight_origin_summary(frame.calibrated, **columns),
    }


def _without_distinct(origin: dict) -> dict:
    return {
        half: {name: value for name, value in summary.items() if name != _DISTINCT}
        for half, summary in origin.items()
    }


FLOORS = ((0.0, 0.0), (0.3, 0.0), (0.0, 20.0), (0.5, 40.0), (1.0, 200.0))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("blocking", (False, True))
def test_gate_reports_distinct_household_floors_and_changes_nothing_else(
    seed, blocking
) -> None:
    frame = _households(seed)
    origin = _weight_origin(frame)
    rows = _rows_of(frame.district)
    design = {
        code: _distinct_ess(frame.design, held, frame.spine, frame.source)
        for code, held in rows.items()
    }
    calibrated = {
        code: _distinct_ess(frame.calibrated, held, frame.spine, frame.source)
        for code, held in rows.items()
    }
    for relative_floor, absolute_floor in FLOORS:
        floors = {
            "relative_floor": relative_floor,
            "absolute_floor": absolute_floor,
            "blocking": blocking,
        }
        entry = _GATE(origin, **floors)
        without = _GATE(_without_distinct(origin), **floors)
        assert "distinct_households" not in without
        report = entry.pop("distinct_households")
        assert entry == without
        assert _TOOL.district_ess_collapse_failures(
            entry
        ) == _TOOL.district_ess_collapse_failures(without)
        assert report["report_only"] is True
        assert report["n_districts"] == len(rows)
        assert {row["district"] for row in report["collapsed"]} == {
            code
            for code in rows
            if relative_floor > 0 and calibrated[code] < relative_floor * design[code]
        }
        assert {row["district"] for row in report["below_floor"]} == {
            code
            for code in rows
            if absolute_floor > 0 and calibrated[code] < absolute_floor
        }
        assert report["n_collapsed"] == len(report["collapsed"])
        assert report["n_below_floor"] == len(report["below_floor"])
        assert report["min_calibrated_ess"] == pytest.approx(
            min(calibrated.values()), rel=1e-10
        )
        assert report["min_ess_ratio"] == pytest.approx(
            min(calibrated[code] / design[code] for code in rows), rel=1e-10
        )


def test_gate_verdict_reads_rows_even_when_distinct_households_fail() -> None:
    frame = _households(6)
    origin = _weight_origin(frame)
    for half in origin.values():
        half[_DISTINCT] = {code: 0.5 for code in half[_DISTINCT]}
    entry = _GATE(origin, relative_floor=0.0, absolute_floor=1.0, blocking=True)
    assert entry["passed"] is True and entry["criteria_met"] is True
    report = entry["distinct_households"]
    assert report["n_below_floor"] == report["n_districts"]
    assert json.loads(json.dumps(entry)) == entry


def test_gate_says_when_distinct_household_ess_cannot_be_read() -> None:
    frame = _households(7)
    origin = _weight_origin(frame)
    del origin["calibrated"][_DISTINCT]
    report = _GATE(origin)["distinct_households"]
    assert report["report_only"] is True
    assert _DISTINCT in report["unavailable"]
    assert "n_collapsed" not in report

    origin = _weight_origin(frame)
    origin["calibrated"][_DISTINCT].pop(str(SMALL_DISTRICT))
    assert (
        "different districts" in (_GATE(origin)["distinct_households"]["unavailable"])
    )

    origin = _weight_origin(frame)
    origin["design"][_DISTINCT][str(SMALL_DISTRICT)] = float("nan")
    gate = _GATE(origin)
    assert _DISTINCT in gate["distinct_households"]["unavailable"]
    assert "could not be read" in _LIMITATION(gate)["reason"]

    # Rows evidence that cannot be read: the entry fails to evaluate, and
    # still reports what it read over distinct households.
    origin = _weight_origin(frame)
    del origin["design"]["effective_sample_size_by_district"]
    gate = _GATE(origin)
    assert gate["criteria_met"] is None
    assert gate["distinct_households"]["n_districts"] == len(_rows_of(frame.district))


@pytest.mark.parametrize("blocking", (False, True))
def test_limitation_states_the_distinct_household_report_before_the_mode(
    blocking,
) -> None:
    frame = _households(8)
    origin = _weight_origin(frame)
    for relative_floor, absolute_floor in FLOORS:
        floors = {
            "relative_floor": relative_floor,
            "absolute_floor": absolute_floor,
            "blocking": blocking,
        }
        entry = _GATE(origin, **floors)
        without = _GATE(_without_distinct(origin), **floors)
        reason = _LIMITATION(entry)["reason"]
        sentence = _TOOL._distinct_household_ess_sentence(entry)
        assert sentence.startswith(" Over distinct source households (report only)")
        assert reason.replace(sentence, "", 1) == _LIMITATION(without)["reason"]
        assert reason.index(sentence) < reason.index(" The gate is")
        report = entry["distinct_households"]
        n = report["n_districts"]
        if relative_floor > 0:
            assert f"{report['n_collapsed']} of {n}" in sentence
        if absolute_floor > 0:
            assert f"below {absolute_floor:g}: {report['n_below_floor']} of {n}" in (
                sentence
            )
        if not (relative_floor or absolute_floor):
            assert "no check is on" in sentence
        limitation = dict(_LIMITATION(entry))
        limitation.pop("reason")
        expected = dict(_LIMITATION(without))
        expected.pop("reason")
        assert limitation == expected
