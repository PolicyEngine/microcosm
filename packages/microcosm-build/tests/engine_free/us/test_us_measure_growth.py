"""Synthetic SOI targets through nesting, aging and the local role draw."""

import hashlib
import json
from dataclasses import asdict

import pytest

from microcosm.build.target_holdouts import ROLE_HOLDOUT, ROLE_SCORED_ONLY, ROLE_TRAIN
from microcosm.build.us_runtime.fiscal_targets import compile_us_fiscal_target_registry
from microcosm.build.us_runtime.measure_growth import MeasureGrowth, load_measure_growth
from test_support.microcosm_build.us_fiscal_targets import (
    _cbo_income_source_projection_fact,
    _dynamic_ledger_fact,
    _soi_congressional_district_fact,
    packaged_reference_facts,
)
from tools import build_us_acs_local_release as local

TOTALS = {"ctc_amount": 80, "ctc_claims": 95, "actc_amount": 120, "actc_claims": 90}


def _table():
    return {
        "measures": {
            key: {"line": key, "2023": 100, "2024": value}
            for key, value in TOTALS.items()
        }
    }


def _growth():
    return MeasureGrowth(json.dumps(_table()).encode())


def _compile(*, national_year=None, **options):
    facts = packaged_reference_facts()
    if national_year:
        facts.append(
            _dynamic_ledger_fact(
                source_record_id=f"irs_soi.ty{national_year}.historic_table_2.us.all.ctc_amount",
                source_name="irs_soi",
                measure_id="ctc_amount",
                value=500,
                period_value=national_year,
                dimensions={"income_range": "all", "filing_status": "all"},
            )
        )
    else:
        for measure in (*TOTALS, "adjusted_gross_income"):
            for key, level, geo, value in (
                ("hi_01", "congressional_district", "5001700US1501", 30),
                ("hi_02", "congressional_district", "5001700US1502", 70),
                ("hi_total", "state", "0400000US15", 100),
            ):
                facts.append(
                    _soi_congressional_district_fact(
                        measure,
                        value,
                        groupby_value_id=key,
                        geography_level=level,
                        geography_id=geo,
                    )
                )
    facts.extend(
        _cbo_income_source_projection_fact(year, "adjusted_gross_income", value=value)
        for year, value in [(2023, 100), (2024, 110)]
    )
    return compile_us_fiscal_target_registry(
        facts,
        age_targets=True,
        allow_unaged_dollar_targets=True,
        congressional_district_vintage_crosswalk=[
            {
                "source_geography_id": f"5001700US150{i}",
                "target_geography_id": f"5001900US150{i}",
                "weight": 1.0,
            }
            for i in (1, 2)
        ],
        **options,
    ).specs


@pytest.mark.parametrize(
    "year,digest",
    [
        (None, "96daef027b3d77cc48c2f65480d1652aa89421ccdf704e9244b12087cd840045"),
        (2023, "2aef34e5dd0c2ca4310d735cc13727cbbb2f4eb45c22f3d111ec07247f1707c4"),
    ],
)
def test_default_registry_bytes(year, digest):
    # Complete ordered specs at 2c8afd2, including metadata and adjustments.
    specs = _compile(national_year=year)
    data = json.dumps([asdict(s) for s in specs], sort_keys=True, default=str)
    assert hashlib.sha256(data.encode()).hexdigest() == digest


def test_growth_precedes_district_roles():
    specs = _compile(measure_growth=_growth())
    unchanged = {s.name: asdict(s) for s in _compile()}
    for spec in specs:
        if spec.metadata.get("source_measure_id") not in TOTALS:
            assert asdict(spec) == unchanged[spec.name]
    for measure, total in TOTALS.items():
        rows = [s for s in specs if s.metadata.get("source_measure_id") == measure]
        assert len(rows) == 3
        for row in rows:
            assert float(row.metadata["aging_factor"]) == pytest.approx(total / 100)
            assert row.metadata["aging_factor_source"] == (
                f"irs_soi.week47.2024_over_2023.{measure}"
            )
        records = [local.cd_surface.target_record(s) for s in rows]
        state = next(r for r in records if r["geography_level"] == "state")
        districts = [r for r in records if r is not state]
        assert state["value"] == pytest.approx(total)
        assert sum(r["value"] for r in districts) == pytest.approx(state["value"])
        expected = [0.3 * total, 0.7 * total]
        local.cd_surface.assign_target_roles(records, fraction=0)
        assert all(r["role"] == ROLE_TRAIN for r in records)
        assert sorted(r["value"] for r in districts) == pytest.approx(expected)
        # The draw holds whole state/concept units. Find a salt that holds this one.
        for seed in range(100):
            local.cd_surface.assign_target_roles(records, fraction=0.5, salt=str(seed))
            if all(r["role"] == ROLE_HOLDOUT for r in districts):
                break
        assert all(r["role"] == ROLE_HOLDOUT for r in districts)
        assert sorted(r["value"] for r in districts) == pytest.approx(expected)
        local.cd_surface.assign_scored_only_roles(records, {measure: ("test", ())})
        local.cd_surface.assign_target_roles(records, fraction=0)
        assert all(r["role"] == ROLE_SCORED_ONLY for r in districts)
        assert sorted(r["value"] for r in districts) == pytest.approx(expected)
        assert state["role"] == ROLE_TRAIN


@pytest.mark.parametrize("source,build", [(2022, 2024), (2023, 2025)])
def test_wrong_period(source, build):
    with pytest.raises(ValueError, match="requires 2023 to 2024"):
        _compile(national_year=source, target_period=build, measure_growth=_growth())


@pytest.mark.parametrize("bad", [0, -1, True, None, "10", 1.5])
def test_invalid_level(bad):
    table = _table()
    table["measures"]["ctc_claims"]["2024"] = bad
    with pytest.raises(ValueError, match="ctc_claims"):
        MeasureGrowth(json.dumps(table).encode())


def test_missing_year_wrong_year_and_duplicate():
    table = _table()
    row = table["measures"]["actc_amount"]
    del row["2023"]
    with pytest.raises(ValueError, match="2023"):
        MeasureGrowth(json.dumps(table).encode())
    row["2022"] = 10
    with pytest.raises(ValueError, match="2023"):
        MeasureGrowth(json.dumps(table).encode())
    with pytest.raises(ValueError, match="duplicate"):
        MeasureGrowth(b'{"measures":{"ctc_amount":{}, "ctc_amount":{}}}')


@pytest.mark.parametrize("enabled", [False, True])
def test_checkpoint_mismatch(enabled, monkeypatch):
    growth = load_measure_growth()
    assert growth.record()["factors"].keys() == TOTALS.keys()
    identity = {"soi_mode": "state_cd"}
    if not enabled:
        identity["measure_growth"] = growth.record()
    monkeypatch.setattr(local, "_load_json", lambda path: identity)
    args = local._parse_args(
        ["--staging-h5", "fake", "--checkpoint-dir", "fake", "--stage", "qa"]
        + ["--out-h5", "fake.h5"]
        + (["--measure-growth", "child-tax-credit"] if enabled else [])
    )
    with pytest.raises(SystemExit, match="--measure-growth"):
        local._verify_run_identity(args)


def test_reviewed_table_rejects_a_changed_positive_observation(monkeypatch):
    from unittest.mock import Mock

    from microcosm.build.us_runtime import measure_growth

    data = json.dumps(_table()).encode()
    resource = Mock()
    resource.joinpath.return_value.read_bytes.return_value = data
    monkeypatch.setattr(measure_growth, "files", lambda package: resource)
    monkeypatch.setattr(measure_growth, "_SHA256", hashlib.sha256(data).hexdigest())
    assert load_measure_growth().record()["sha256"] == hashlib.sha256(data).hexdigest()
    resource.joinpath.return_value.read_bytes.return_value = data.replace(b"95", b"96")
    with pytest.raises(ValueError, match="reviewed IRS data"):
        load_measure_growth()
