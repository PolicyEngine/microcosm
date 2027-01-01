"""The US local-area builds' stored-results comparison, on small build folders."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build.stored_target_comparison import (
    StoredBuild,
    StoredTarget,
    compare_stored_builds,
)
from microcosm.build.us_runtime import stored_builds
from microcosm.build.us_runtime import target_loss_weights as weighting
from microcosm.build.us_runtime.target_sets import us_target_set_declaration
from microcosm.calibrate import TargetSpec
from microcosm.calibrate.target_loss_rules import (
    single_cap_equivalent,
    target_loss_caps,
)
from test_support.microcosm_build.stored_build_fixtures import (
    US_CHECK_RESULTS_FILENAME,
    us_local_check_results,
)
from test_support.paths import paths_for

RELEASE = "microcosm-us-2024-local"
REFERENCE = "populace-us-2024-buildo-acs-local-aaaaaaa-20261017T000000Z"
CANDIDATE = "populace-us-2024-buildo-acs-local-bbbbbbbbb-20261205T000000Z"
STATES = {"01": ("al", "Alabama"), "02": ("ak", "Alaska")}


@lru_cache
def _tool():
    path = (
        paths_for("microcosm-build").repository
        / "tools"
        / "compare_us_local_area_builds.py"
    )
    spec = importlib.util.spec_from_file_location("compare_us_local_area_builds", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # The tool's dataclasses read their module from sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _row(name, family, target, estimate, metadata):
    return {
        "name": f"{name}@2024",
        "target_name": name,
        "period": 2024,
        "entity": "household",
        "filter": "",
        "registry": {"family": family},
        "metadata": metadata,
        "target": float(target),
        "final_estimate": float(estimate),
        "relative_error": (float(estimate) - float(target)) / float(target),
    }


def _soi(state, measure, target, estimate, *, unit="usd", year="ty2022"):
    abbreviation, label = STATES[state]
    name = f"irs_soi.{year}.historic_table_2.state_broad.{abbreviation}.all.{measure}"
    return _row(
        name,
        "irs_soi",
        target,
        estimate,
        {
            "ledger_geography_level": "state",
            "ledger_geography_name": label,
            "state_fips": state,
            "ledger_fact_key": f"fact:{name}",
            "ledger_measure_unit": unit,
            "measure_mode": "sum",
            "source_measure_id": measure,
            "ledger_layout_record_set_spec_id": "irs_soi.historic_table_2.state_broad",
        },
    )


def _population(name, target, estimate, level, **metadata):
    return _row(
        name,
        "census_population",
        target,
        estimate,
        {"geography_level": level, **metadata},
    )


def _shared_rows(estimate_scale):
    return [
        _soi("01", "adjusted_gross_income", 1000.0, 1000.0 * estimate_scale),
        _soi("01", "return_count", 400.0, 400.0, unit="count"),
        _soi("02", "adjusted_gross_income", 500.0, 500.0 * estimate_scale),
        _soi("02", "return_count", 300.0, 290.0, unit="count"),
        _population("pop_state_01", 5000.0, 5000.0, "state"),
        _population("pop_state_02", 700.0, 690.0, "state"),
        _population("pop_cd_0101", 2500.0, 2400.0, "congressional_district"),
        _population("pop_cd_0102", 2500.0, 2600.0, "congressional_district"),
        _population("pop_cd_0200", 700.0, 700.0, "congressional_district"),
    ]


def _reference_rows():
    return [
        *_shared_rows(1.02),
        _soi("01", "net_capital_gains_return_count", 240.0, 240.0, unit="count"),
        _soi("02", "band_100k_return_count", 30.0, 30.0, unit="count"),
    ]


def _candidate_rows():
    return [
        *_shared_rows(1.05),
        _soi("01", "net_capital_gains_return_count", 100.0, 100.0, unit="count"),
        _soi("02", "band_100k_return_count", 31.0, 31.0, unit="count", year="ty2023"),
        _population("pop_county_01001", 600.0, 610.0, "county", county_fips="01001"),
        _row(
            "acs_households_state_01",
            "acs_households",
            2000.0,
            1990.0,
            {"geography_level": "state", "state_fips": "01"},
        ),
    ]


def _real_spec(row):
    """The release's own spec class, built by hand from a fixture row."""

    return TargetSpec(
        name=row["target_name"],
        entity=row["entity"],
        value=row["target"],
        measure="fixture",
        filter=row["filter"],
        period=row["period"],
        source="fixture",
        family=row["registry"]["family"],
        metadata=row["metadata"],
    )


def _release_digest(rows, rule=None):
    """The digest the release's own code gives these rows, and its mapping."""

    specs = [_real_spec(row) for row in rows]
    mapping = weighting.us_acs_local_county_loss_row_mapping(specs)
    options = (
        {} if rule is None else {"rule": weighting.acs_local_target_weight_rule(rule)}
    )
    weights = weighting.target_loss_weights(specs, None, row_mapping=mapping, **options)
    names = [row["name"] for row in rows]
    return (
        weighting.target_loss_weights_sha256(names, weights),
        mapping.mapping_id,
        weights,
    )


def _write_build(
    root,
    build,
    rows,
    *,
    soi_mode,
    geographies,
    cap,
    engine,
    feed_sha256=None,
    ess=None,
    rule=None,
    county_cap=None,
    income_rows=None,
    income_cap=None,
    income_row=0,
    records_income_names=True,
    records_weights=True,
):
    folder = root / build
    folder.mkdir(parents=True)
    digest, mapping_id, weights = _release_digest(rows, rule=rule)
    scales = np.maximum(np.abs([row["target"] for row in rows]), 1.0)
    row_caps, income, income_stamp, listed = {}, {}, {}, []
    if income_rows is not None:
        # As the release tool records --net-income-scale-rows: the weight of a
        # listed row rises by the square root of its scale's rise, and the
        # digest is of the raised weights.
        listed = [i for i, row in enumerate(rows) if row["name"].startswith("irs_soi")]
        if income_rows == "rental":
            chosen = [income_row] if isinstance(income_row, int) else income_row
            listed = [listed[i] for i in chosen]
        weights = np.array(weights)
        weights[listed] *= np.sqrt(4.0 * scales[listed] / scales[listed])
        digest = weighting.target_loss_weights_sha256(
            [row["name"] for row in rows], weights
        )
        record = {
            rows[i]["target_name"]: {
                "scale": 4.0 * scales[i],
                "default_scale": scales[i],
            }
            for i in listed
        }
        scales[listed] *= 4.0
        if records_income_names:
            income = {"net_income_scale": {"rows": record}}
        stamp = {"rows": income_rows, "n_rows": len(listed), "cap": income_cap}
        income_stamp = {"net_income_scale": stamp}
    if county_cap is not None or income_cap not in (None, cap):
        # As the release tool stamps a run whose county or net income rows have
        # their own cap: the solver's one-cap equivalent of all of them, with
        # the declared caps beside it.
        specs = [_real_spec(row) for row in rows]
        by_level = {} if county_cap is None else {"county": county_cap}
        levels = [weighting.target_geography_level(spec) for spec in specs]
        caps = np.full(
            len(rows), target_loss_caps(cap, levels=levels, by_level=by_level)
        )
        if income_cap is not None:
            caps[listed] = income_cap
        equivalent = single_cap_equivalent(caps, weights=weights, scales=scales)
        row_caps = {
            "target_loss_caps": {
                "default": cap,
                "by_level": by_level,
                **equivalent.receipt(),
            }
        }
        cap, weights = equivalent.cap, equivalent.weights
    for row, weight in zip(rows, weights, strict=True):
        row["target_loss_weight"] = float(weight)
    target_loss = {
        "row_mapping": mapping_id,
        "weights_sha256": digest,
        "family_multipliers": {},
        **income_stamp,
    }
    if rule is not None:
        # As the release tool stamps a run that asks for another rule.
        target_loss["weighting"] = rule
        target_loss["rule"] = weighting.acs_local_target_weight_rule(rule).to_json()
    diagnostics = {
        "schema_version": 9,
        "build": {
            "soi_mode": soi_mode,
            "geographies": geographies,
            "families": "snap,medicaid,soi",
            "target_loss_cap": cap,
            **row_caps,
            **income,
        },
        "target_loss_basis": {"cap": cap},
        "final_loss": 0.01,
        "fraction_within_10pct": 0.9,
        "target_surface": {
            "n_records": 1000,
            "sha256": "1" * 64,
            "values_sha256": "2" * 64,
        },
        "targets": rows,
    }
    data = json.dumps(diagnostics).encode()
    (folder / "calibration_diagnostics.json").write_bytes(data)
    diagnostics_sha256 = hashlib.sha256(data).hexdigest()
    (folder / "build_manifest.json").write_text(
        json.dumps(
            {
                "build": build,
                "build_sha": build.split("-")[6],
                "runtime": {"policyengine_us": engine, "policyengine_core": "3.0.0"},
                "calibration": (
                    {"target_loss": target_loss} if records_weights else {}
                ),
            }
        )
    )
    (folder / "release_manifest.json").write_text(
        json.dumps(
            {
                "release": RELEASE,
                "build": build,
                "calibration_diagnostics": {"sha256": diagnostics_sha256},
                "artifacts": {
                    "calibration_diagnostics": {"sha256": diagnostics_sha256},
                    "microcosm_us_2024_acs_local": {"sha256": "3" * 64},
                },
            }
        )
    )
    if feed_sha256:
        (folder / "run_identity.json").write_text(
            json.dumps(
                {"feed": "/somewhere/consumer_facts.jsonl", "feed_sha256": feed_sha256}
            )
        )
    if ess:
        # The local part's district ESS outcome records the sizes at the design
        # and the calibrated weights; the comparison reads the calibrated ones.
        (folder / US_CHECK_RESULTS_FILENAME).write_text(
            json.dumps(us_local_check_results({"design": _ess(1.0), "calibrated": ess}))
        )
    return folder, diagnostics_sha256


def _ess(scale):
    return {
        "effective_sample_size_by_state": {"1": 50.0 * scale, "2": 40.0 * scale},
        "effective_sample_size_by_district": {
            "101": 10.0 * scale,
            "102": 12.0 * scale,
            "200": 30.0 * scale,
        },
    }


@pytest.fixture
def builds(tmp_path):
    reference, _ = _write_build(
        tmp_path,
        REFERENCE,
        _reference_rows(),
        soi_mode="state",
        geographies="state,cd",
        cap=1.0,
        engine="2.2.1",
        ess=_ess(1.0),
    )
    candidate, candidate_sha256 = _write_build(
        tmp_path,
        CANDIDATE,
        _candidate_rows(),
        soi_mode="state_county",
        geographies="state,cd,county",
        cap=10.0,
        engine="2.145.3",
        feed_sha256="4" * 64,
        ess=_ess(9.0),
    )
    summary = tmp_path / "calibration_summary.json"
    summary.write_text(
        json.dumps(
            {
                "calibration_diagnostics": {"sha256": candidate_sha256},
                "county_holdout": {
                    "baseline": "pro rata",
                    "targets": [
                        {
                            "name": "county_01003__irs_soi.ty2022.historic_table_2."
                            "state_broad.al.all.adjusted_gross_income",
                            "county_fips": "1003",
                            "target": 100.0,
                            "calibrated": 110.0,
                            "design": 130.0,
                            "pro_rata": 120.0,
                        }
                    ],
                },
            }
        )
    )
    releases = tmp_path / "releases.json"
    releases.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "default": None,
                "releases": {
                    RELEASE: {
                        "role": "local_area",
                        "current": REFERENCE,
                        "builds": {
                            REFERENCE: {
                                "published_at": "2026-10-18",
                                "withdrawn": False,
                            },
                            CANDIDATE: {
                                "published_at": "2026-12-07",
                                "withdrawn": False,
                            },
                        },
                    }
                },
            }
        )
    )
    return {
        "root": tmp_path,
        "reference": reference,
        "candidate": candidate,
        "summary": summary,
        "releases": releases,
    }


def _run(builds, *extra):
    out = builds["root"] / "out" / "scorecard"
    code = _tool().main(
        [
            "--candidate",
            str(builds["candidate"]),
            "--reference",
            str(builds["reference"]),
            "--candidate-calibration-summary",
            str(builds["summary"]),
            "--releases-json",
            str(builds["releases"]),
            "--out-prefix",
            str(out),
            *extra,
        ]
    )
    return code, out


def test_compares_the_shared_rows_and_lists_the_rest(builds):
    code, out = _run(builds, "--limit", "The candidate predates a fix.")
    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    markdown = out.with_name("scorecard.md").read_text()

    surface = payload["surface"]
    assert surface["compared"] == 9
    assert surface["left_out"]["by_reason"] == {"target_value_differs": 1}
    assert surface["only_in_candidate"]["count"] == 3
    assert surface["only_in_reference"]["count"] == 1
    comparison = payload["comparison"]
    assert comparison["decision"] == "owner_decides"
    assert set(comparison["by_level"]) == {"congressional_district", "state"}
    assert set(comparison["by_parent_area"]) == {"01", "02"}
    assert "01 Alabama" in markdown
    groups = comparison["by_family_and_group"]
    assert set(groups) == {
        "census_population|total_population",
        "irs_soi|adjusted_gross_income",
        "irs_soi|return_count",
    }
    assert sum(group["target_count"] for group in groups.values()) == 9
    assert sum(group["loss_contribution_delta"] for group in groups.values()) == (
        pytest.approx(comparison["weighted_loss"]["candidate_minus_reference"])
    )
    blocking = comparison["blocking_subset"]
    assert blocking["declaration"]["mode"] == "state_county"
    assert blocking["compared_by_clause"] == {
        "compiled:population_cd": 3,
        "compiled:population_state": 2,
        "compiled:soi": 4,
    }
    assert blocking["not_comparable"] == {
        "left_out": 1,
        "only_in_candidate": 3,
        "only_in_reference": 1,
    }
    weighting_record = payload["yardstick"]["weighting"]
    assert weighting_record["row_mapping"] == "us_acs_local.v1"
    assert weighting_record["same_weights_from_reference_rows"] is True
    assert payload["yardstick"]["loss_cap"] == 10.0
    assert payload["yardstick"]["sensitivity_loss_caps"] == [1.0]
    identity = payload["identity_comparison"]
    assert identity["shared_targets_with_different_values"] == 1
    assert identity["shared_targets_set_aside_for_identity"] == 0
    assert identity["fields"]["policyengine_us"]["same"] is False
    assert identity["fields"]["feed_sha256"]["same"] is None
    candidate_identity = payload["artifacts"]["candidate"]["identity"]
    assert candidate_identity["feed"] == "consumer_facts.jsonl"
    assert candidate_identity["dataset_sha256"] == "3" * 64
    assert payload["run_metadata"]["release_record"]["reference_is_current"] is True
    clause_rows = payload["run_metadata"]["blocking_clause_rows"]
    assert clause_rows["candidate"]["compiled:acs_households"] == 1
    assert clause_rows["candidate"]["compiled:population_county"] == 1
    assert clause_rows["reference"]["compiled:soi"] == 6
    assert "outside" not in clause_rows["candidate"]
    assert "outside" not in clause_rows["reference"]
    assert clause_rows["declared_without_rows"] == [
        "compiled:snap",
        "compiled:medicaid",
        "compiled:age",
        "compiled:aca",
        "compiled:ssa",
        "compiled:county_soi",
    ]
    # The fixture's population totals are the ladder's, stored without a role.
    assert payload["run_metadata"]["population_totals_without_role"] == {
        "candidate": 6,
        "reference": 5,
    }
    assert "tested as `population_total`: reference 5, candidate 6" in markdown
    limits = "\n".join(payload["limits"])
    for expected in (
        "different engines",
        "reference build records no feed digest",
        "no rows at level county",
        "population totals only",
        "different loss caps",
        "The candidate predates a fix.",
    ):
        assert expected in limits


def test_rebuilt_specs_give_each_build_its_own_recorded_weights(builds):
    code, out = _run(builds)
    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())

    own = payload["run_metadata"]["own_weights"]
    assert own["reference"]["reproduced"] is True
    assert own["reference"]["row_mapping"] == "us_acs_local.v1"
    assert own["reference"]["rule"] == weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE
    assert own["reference"]["rule_recorded"] is False
    assert own["candidate"]["reproduced"] is True
    assert own["candidate"]["row_mapping"] == "us_acs_local_county.v2"


def test_a_build_run_under_another_weight_rule_is_checked_under_it(tmp_path):
    rule = "level_family_equal_sqrt_count"
    rows = _candidate_rows()
    assert _release_digest(rows, rule=rule)[0] != _release_digest(rows)[0]
    reference, _ = _write_build(
        tmp_path,
        REFERENCE,
        _reference_rows(),
        soi_mode="state",
        geographies="state,cd",
        cap=1.0,
        engine="2.2.1",
    )
    candidate, _ = _write_build(
        tmp_path,
        CANDIDATE,
        rows,
        soi_mode="state_county",
        geographies="state,cd,county",
        cap=10.0,
        engine="2.145.3",
        rule=rule,
    )
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(candidate), "--reference", str(reference)]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    own = payload["run_metadata"]["own_weights"]
    assert own["candidate"]["rule"] == rule
    assert own["candidate"]["rule_recorded"] is True
    assert own["candidate"]["reproduced"] is True
    markdown = out.with_name("scorecard.md").read_text()
    assert f"under the weight rule it recorded, `{rule}`: digest reproduced: True" in (
        markdown
    )
    assert own["reference"]["reproduced"] is True
    # The yardstick stays the release's own rule for both builds.
    assert payload["yardstick"]["weighting"]["rule"] != rule


def test_a_build_that_records_no_loss_cap_is_compared(tmp_path):
    reference, _ = _write_build(
        tmp_path,
        REFERENCE,
        _reference_rows(),
        soi_mode="state",
        geographies="state,cd",
        cap=1.0,
        engine="2.2.1",
    )
    candidate, _ = _write_build(
        tmp_path,
        CANDIDATE,
        _candidate_rows(),
        soi_mode="state_county",
        geographies="state,cd,county",
        cap=None,
        engine="2.145.3",
    )
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(candidate), "--reference", str(reference)]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    assert payload["yardstick"]["loss_cap"] == 10.0
    assert payload["yardstick"]["sensitivity_loss_caps"] == [1.0]
    assert any(
        "different loss caps (reference 1, candidate not recorded)" in limit
        for limit in payload["limits"]
    )
    # An unrecorded cap says nothing about caps by level, so they are not "same".
    fields = payload["identity_comparison"]["fields"]
    assert fields["own_loss_caps_by_level"]["same"] is None
    markdown = out.with_name("scorecard.md").read_text()
    assert (
        "own_loss_caps_by_level: not recorded by both (reference `none`, "
        "candidate `not recorded`)" in markdown
    )


def test_a_build_with_its_own_county_cap_is_read_under_its_declared_caps(tmp_path):
    reference, _ = _write_build(
        tmp_path,
        REFERENCE,
        _candidate_rows(),
        soi_mode="state_county",
        geographies="state,cd,county",
        cap=10.0,
        engine="2.145.3",
    )
    candidate, _ = _write_build(
        tmp_path,
        CANDIDATE,
        _candidate_rows(),
        soi_mode="state_county",
        geographies="state,cd,county",
        cap=1.0,
        county_cap=10.0,
        engine="2.145.3",
    )
    stored = json.loads((candidate / "calibration_diagnostics.json").read_text())
    solver_cap = stored["target_loss_basis"]["cap"]
    assert 1.0 < solver_cap < 10.0
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(candidate), "--reference", str(reference)]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    # The caps the build declared, not the solver's equivalent of them.
    assert payload["yardstick"]["sensitivity_loss_caps"] == [1.0]
    identity = payload["artifacts"]["candidate"]["identity"]
    assert identity["own_loss_cap"] == 1.0
    assert identity["own_loss_caps_by_level"] == {"county": 10.0}
    fields = payload["identity_comparison"]["fields"]
    assert fields["own_loss_cap"]["same"] is False
    assert fields["own_loss_caps_by_level"]["same"] is False
    # The two builds share their row mapping, so only the caps are named.
    assert any(
        "different loss caps (reference 10, candidate 1 (10 for county rows)), so"
        in limit
        for limit in payload["limits"]
    )
    # The weights each row stores are the solver's equivalent ones.
    own = payload["run_metadata"]["own_weights"]
    assert own["candidate"]["reproduced"] is True
    assert own["candidate"]["max_abs_difference_from_stored_row_weights"] is None
    assert own["reference"]["max_abs_difference_from_stored_row_weights"] == 0.0


@pytest.mark.parametrize(
    ("income_cap", "sensitivity"), [(10.0, [1.0]), (3.0, [1.0, 3.0]), (1.0, [1.0])]
)
def test_a_build_with_net_income_scales_is_read_under_what_it_recorded(
    tmp_path, income_cap, sensitivity
):
    """A first solve and one with ``--net-income-scale-rows`` beside it: the
    digest is recomputed with the raised weights, and the limits name the
    listed rows' scale and, where it is another, their cap."""

    common = {"soi_mode": "state_county", "geographies": "state,cd,county", "cap": 1.0}
    reference, _ = _write_build(
        tmp_path, REFERENCE, _candidate_rows(), engine="2.145.3", **common
    )
    candidate, _ = _write_build(
        tmp_path,
        CANDIDATE,
        _candidate_rows(),
        engine="2.145.3",
        income_rows="rental",
        income_cap=income_cap,
        **common,
    )
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(candidate), "--reference", str(reference)]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    assert payload["yardstick"]["sensitivity_loss_caps"] == sensitivity
    own = payload["run_metadata"]["own_weights"]
    assert own["candidate"]["reproduced"] is True
    assert own["candidate"]["net_income_scale_rows"] == "rental"
    assert "net_income_scale_rows" not in own["reference"]
    difference = own["candidate"]["max_abs_difference_from_stored_row_weights"]
    limit = next(text for text in payload["limits"] if "own recorded losses" in text)
    assert "for no rows in the reference, for 1 state rental rows in" in limit
    if income_cap != 1.0:
        assert (
            f"loss caps (reference 1, candidate 1 ({income_cap:g} for 1 state "
            "rental rows))"
        ) in limit
        assert difference is None
    else:
        assert "loss caps" not in limit
        assert difference == 0.0
    markdown = out.with_name("scorecard.md").read_text()
    assert "higher weights of its `--net-income-scale-rows rental`" in markdown


def test_two_builds_that_list_other_net_incomes_have_other_caps(tmp_path):
    """The same two caps, one held by the rental rows alone and one by every
    listed net income, in builds whose county rows have a cap of their own."""

    common = {"soi_mode": "state_county", "geographies": "state,cd,county", "cap": 1.0}
    common |= {"engine": "2.145.3", "income_cap": 3.0, "county_cap": 5.0}
    folders = [
        _write_build(tmp_path, build, _candidate_rows(), income_rows=rows, **common)[0]
        for build, rows in ((REFERENCE, "rental"), (CANDIDATE, "net_income"))
    ]
    listed = sum(row["name"].startswith("irs_soi") for row in _candidate_rows())
    assert listed > 1
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(folders[1]), "--reference", str(folders[0])]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    own = payload["run_metadata"]["own_weights"]
    assert own["reference"]["reproduced"] is own["candidate"]["reproduced"] is True
    assert payload["yardstick"]["sensitivity_loss_caps"] == [1.0, 3.0, 5.0]
    limit = next(text for text in payload["limits"] if "own recorded losses" in text)
    assert (
        "loss caps (reference 1 (5 for county rows, 3 for 1 state rental rows), "
        f"candidate 1 (5 for county rows, 3 for {listed} state net income rows))"
    ) in limit
    assert f"for {listed} state net income rows in the candidate" in limit


@pytest.mark.parametrize(
    ("reference_run", "candidate_run", "expected"),
    [
        (
            {"income_cap": 3.0},
            {"income_cap": 4.0},
            "different loss caps (reference 1 (3 for 1 state rental rows), "
            "candidate 1 (4 for 1 state rental rows)), so",
        ),
        (
            {"income_cap": 3.0},
            {"income_cap": 3.0, "income_row": 1},
            "different loss scales and caps (both list 1 state rental rows, but "
            "not the same ones), so",
        ),
        (
            {},
            {"income_row": 1},
            "different loss scales (both list 1 state rental rows, but not the "
            "same ones), so",
        ),
        (
            # Only the middle one differs, in the list's order and by name.
            {"income_row": (2, 0, 5)},
            {"income_row": (2, 1, 5)},
            "different loss scales (both list 3 state rental rows, but not the "
            "same ones), so",
        ),
        (
            # Only the last one by name differs.
            {"income_row": (2, 0, 5)},
            {"income_row": (2, 0, 4)},
            "different loss scales (both list 3 state rental rows, but not the "
            "same ones), so",
        ),
        ({"income_row": (0, 1)}, {"income_row": (1, 0)}, None),
        ({"income_cap": 3.0}, {"income_cap": 3.0}, None),
        ({}, {}, None),
    ],
)
def test_two_rental_builds_differ_by_their_cap_or_by_the_rows_they_list(
    tmp_path, reference_run, candidate_run, expected
):
    common = {"soi_mode": "state_county", "geographies": "state,cd,county", "cap": 1.0}
    common |= {"engine": "2.145.3", "income_rows": "rental"}
    folders = [
        _write_build(tmp_path, build, _candidate_rows(), **common, **run)[0]
        for build, run in ((REFERENCE, reference_run), (CANDIDATE, candidate_run))
    ]
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(folders[1]), "--reference", str(folders[0])]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    own = payload["run_metadata"]["own_weights"]
    assert own["reference"]["reproduced"] is own["candidate"]["reproduced"] is True
    limits = [text for text in payload["limits"] if "own recorded losses" in text]
    if expected is None:
        assert not limits
    else:
        [limit] = limits
        assert expected in limit


@pytest.mark.parametrize("names_rows", [(False, True), (True, False)])
def test_a_build_that_names_no_listed_rows_is_not_said_to_list_others(
    tmp_path, names_rows
):
    """The stamp alone, without the rows' names: the count is all there is."""

    common = {"soi_mode": "state_county", "geographies": "state,cd,county", "cap": 1.0}
    common |= {"engine": "2.145.3", "income_rows": "rental", "income_cap": 3.0}
    folders = [
        _write_build(
            tmp_path, build, _candidate_rows(), records_income_names=named, **common
        )[0]
        for build, named in zip((REFERENCE, CANDIDATE), names_rows, strict=True)
    ]
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(folders[1]), "--reference", str(folders[0])]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    assert not [text for text in payload["limits"] if "own recorded losses" in text]


def test_names_without_the_manifests_option_are_no_difference():
    """Two manifests without the option, and diagnostics that name other rows."""

    def build(name, stamp):
        diagnostics = {"build": {"net_income_scale": {"rows": {name: {}}}}}
        return SimpleNamespace(diagnostics=diagnostics, net_income_scale=stamp)

    stamp = {"rows": "rental", "n_rows": 1, "cap": None}
    assert not stored_builds._other_net_income_rows(build("a", None), build("b", None))
    assert not stored_builds._other_net_income_rows(build("a", stamp), build("b", None))
    assert stored_builds._other_net_income_rows(build("a", stamp), build("b", stamp))
    assert not stored_builds._other_net_income_rows(
        build("a", stamp), build("a", stamp)
    )


def test_a_build_that_records_no_weights_digest_has_nothing_to_reproduce(tmp_path):
    reference, _ = _write_build(
        tmp_path,
        REFERENCE,
        _reference_rows(),
        soi_mode="state",
        geographies="state,cd",
        cap=1.0,
        engine="2.2.1",
        records_weights=False,
    )
    candidate, _ = _write_build(
        tmp_path,
        CANDIDATE,
        _candidate_rows(),
        soi_mode="state_county",
        geographies="state,cd,county",
        cap=10.0,
        engine="2.145.3",
    )
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(candidate), "--reference", str(reference)]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    own = payload["run_metadata"]["own_weights"]
    assert own["reference"]["recorded_weights_sha256"] is None
    assert own["reference"]["reproduced"] is None
    assert own["candidate"]["reproduced"] is True
    identity = payload["artifacts"]["reference"]["identity"]
    assert identity["own_weights_reproduced"] is None
    markdown = out.with_name("scorecard.md").read_text()
    assert "the build recorded no digest to compare with" in markdown
    assert "digest reproduced: False" not in markdown
    assert any(
        "row mappings (reference not recorded, candidate us_acs_local_county.v2)"
        in limit
        for limit in payload["limits"]
    )


def test_a_county_cap_equal_to_the_other_rows_cap_is_one_cap(tmp_path):
    reference, _ = _write_build(
        tmp_path,
        REFERENCE,
        _candidate_rows(),
        soi_mode="state_county",
        geographies="state,cd,county",
        cap=10.0,
        engine="2.145.3",
    )
    # The release tool records the declared caps under this scope, equal or not.
    candidate, _ = _write_build(
        tmp_path,
        CANDIDATE,
        _candidate_rows(),
        soi_mode="state_county",
        geographies="state,cd,county",
        cap=10.0,
        county_cap=10.0,
        engine="2.145.3",
    )
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(candidate), "--reference", str(reference)]
        + ["--out-prefix", str(out)]
    )

    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())
    assert payload["yardstick"]["sensitivity_loss_caps"] == []
    fields = payload["identity_comparison"]["fields"]
    assert fields["own_loss_caps_by_level"]["same"] is True
    assert not any("calibrated under different" in limit for limit in payload["limits"])
    own = payload["run_metadata"]["own_weights"]
    assert own["candidate"]["max_abs_difference_from_stored_row_weights"] == 0.0
    markdown = out.with_name("scorecard.md").read_text()
    assert (
        "own_loss_caps_by_level: same (reference `none`, candidate `none`)" in markdown
    )


def test_area_reports_use_zero_padded_codes_and_the_paired_summary(builds):
    code, out = _run(builds)
    assert code == 0
    payload = json.loads(out.with_name("scorecard.json").read_text())

    for side in ("candidate", "reference"):
        source = payload["effective_sample_size"][side]["source"]
        assert US_CHECK_RESULTS_FILENAME in source
        assert "us_local_district_ess_collapse" in source
    ess = payload["effective_sample_size"]["comparison"]
    assert ess["comparable"] is True
    assert ess["by_level"]["congressional_district"]["areas_in_both"] == 3
    assert ess["by_level"]["state"]["candidate_higher_count"] == 2
    held_out = payload["held_out"]["candidate"]
    assert held_out["n_targets"] == 1
    assert held_out["by_parent_area"]["01"]["n_targets"] == 1
    assert set(held_out["by_family"]) == {"irs_soi"}
    assert held_out["calibrated_beats_baseline_share"] == 1.0
    assert payload["held_out"]["comparison"]["comparable"] is False


def test_refuses_diagnostics_the_release_manifest_does_not_record(builds, capsys):
    path = builds["candidate"] / "calibration_diagnostics.json"
    path.write_bytes(path.read_bytes() + b"\n")

    code, _ = _run(builds)

    assert code == 2
    assert "release manifest" in capsys.readouterr().err


def test_refuses_a_checkpoint_summary_of_another_build(builds, capsys):
    summary = json.loads(builds["summary"].read_text())
    summary["calibration_diagnostics"]["sha256"] = "0" * 64
    builds["summary"].write_text(json.dumps(summary))

    code, _ = _run(builds)

    assert code == 2
    assert "not this build's checkpoint summary" in capsys.readouterr().err


def test_refuses_a_withdrawn_build(builds, capsys):
    record = json.loads(builds["releases"].read_text())
    record["releases"][RELEASE]["builds"][CANDIDATE]["withdrawn"] = True
    builds["releases"].write_text(json.dumps(record))

    code, _ = _run(builds)

    assert code == 2
    assert "withdrawn" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("soi_mode", "extra", "named"),
    [
        ("totals", [], "the candidate's recorded --soi-mode"),
        (
            "state_county",
            ["--blocking-mode", "county_state"],
            "named on the command line",
        ),
    ],
    ids=["a-mode-main-no-longer-declares", "a-mistyped-blocking-mode"],
)
def test_refuses_a_blocking_mode_the_spec_does_not_declare(
    tmp_path, capsys, soi_mode, extra, named
):
    reference, _ = _write_build(
        tmp_path,
        REFERENCE,
        _reference_rows(),
        soi_mode="state",
        geographies="state,cd",
        cap=1.0,
        engine="2.2.1",
    )
    candidate, _ = _write_build(
        tmp_path,
        CANDIDATE,
        _candidate_rows(),
        soi_mode=soi_mode,
        geographies="state,cd,county",
        cap=10.0,
        engine="2.145.3",
    )
    out = tmp_path / "out" / "scorecard"

    code = _tool().main(
        ["--candidate", str(candidate), "--reference", str(reference)]
        + ["--out-prefix", str(out), *extra]
    )

    assert code == 2
    error = capsys.readouterr().err
    assert "is not declared" in error
    assert named in error
    # The refusal names the modes the spec declares.
    assert "'state_county'" in error
    assert not out.with_name("scorecard.json").exists()


def test_compiled_rows_the_mode_leaves_out_are_outside_the_blocking_subset():
    tool = _tool()
    membership = tool.BlockingMembership(
        us_target_set_declaration("local", "state_county")
    )

    def clause(row):
        return membership.clause_of(tool.target_spec(row))

    vintage_2024 = _row(
        "census_pep.v2024.al.age_0_4",
        "census_population",
        10.0,
        10.0,
        {
            "ledger_geography_level": "state",
            "state_fips": "01",
            "ledger_fact_key": "fact",
            "ledger_layout_record_set_spec_id": "census_pep.v2024.state_five_year_groups",
        },
    )
    district_soi = _soi("01", "adjusted_gross_income", 1.0, 1.0)
    district_soi["metadata"]["ledger_layout_record_set_spec_id"] = (
        "irs_soi.congressional_district_agi"
    )

    assert clause(vintage_2024) is None
    assert clause(district_soi) is None
    assert clause(_soi("01", "adjusted_gross_income", 1.0, 1.0)) == "compiled:soi"


def test_population_totals_stored_without_a_role_are_kept_as_totals():
    tool = _tool()
    membership = tool.BlockingMembership(
        us_target_set_declaration("local", "state_county")
    )

    def clause(row):
        return membership.clause_of(tool.target_spec(row))

    # The ladder's totals of a build made before the clauses tested the role.
    assert clause(_population("pop_state_01", 1.0, 1.0, "state")) == (
        "compiled:population_state"
    )
    assert clause(_population("pop_cd_0101", 1.0, 1.0, "congressional_district")) == (
        "compiled:population_cd"
    )
    assert clause(
        _population("pop_county_01001", 1.0, 1.0, "county", county_fips="01001")
    ) == ("compiled:population_county")
    # A row that records its role is tested as stored.
    assert clause(
        _population("pop_state_01", 1.0, 1.0, "state", target_role="population_total")
    ) == ("compiled:population_state")
    assert (
        clause(
            _population("pop_state_01", 1.0, 1.0, "state", target_role="population_age")
        )
        is None
    )
    # Only the ladder's unmarked totals are read as totals: not a compiled row,
    # and not a row the ladder did not name.
    assert clause(
        _population("pop_state_01", 1.0, 1.0, "state", ledger_fact_key="f")
    ) is (None)
    assert clause(_population("census_population_al", 1.0, 1.0, "state")) is None
    # The reading is for the clauses alone: the stored spec keeps no role.
    unmarked = tool.target_spec(_population("pop_state_01", 1.0, 1.0, "state"))
    assert tool.declared_reading(unmarked).metadata["target_role"] == "population_total"
    assert "target_role" not in unmarked.metadata


def test_refuses_a_mode_that_declares_built_rows():
    tool = _tool()
    declaration = SimpleNamespace(
        product="local",
        mode="older",
        built=(SimpleNamespace(built_id="population"),),
        compiled=(),
    )

    with pytest.raises(tool.ComparisonInputError, match="declares built rows"):
        tool.BlockingMembership(declaration)


def test_rows_set_aside_for_their_identity_are_counted_by_their_values():
    def row(name, target, *, level="state", area="01"):
        return StoredTarget(
            name=name,
            period=2024,
            family="irs_soi",
            level=level,
            area=area,
            parent_area="01",
            target=float(target),
            estimate=float(target),
            blocking_clause="compiled:soi",
        )

    candidate = [
        row("kept", 5),
        row("changed", 6),
        row("moved", 7, level="county", area="01001"),
        row("moved_and_changed", 8, level="county", area="01003"),
    ]
    reference = [
        row("kept", 5),
        row("changed", 9),
        row("moved", 7),
        row("moved_and_changed", 10),
    ]
    payload = compare_stored_builds(
        StoredBuild("candidate-build", tuple(candidate)),
        StoredBuild("reference-build", tuple(reference)),
        weigh=lambda rows: np.ones(len(rows)),
        weighting={"name": "equal weights"},
        loss_cap=10.0,
        blocking_subset={"mode": "test"},
    )

    comparison = _tool().identity_comparison({}, {}, payload)

    assert comparison["shared_target_names"] == 4
    assert comparison["shared_targets_with_different_values"] == 2
    assert comparison["shared_targets_with_equal_values"] == 2
    assert comparison["shared_targets_set_aside_for_identity"] == 2
    assert comparison["target_values_match"] is False


def test_the_yardstick_cap_is_the_local_releases_county_cap():
    source = (
        paths_for("microcosm-build").repository
        / "tools"
        / "build_us_acs_local_release.py"
    ).read_text()
    caps = [
        node.value.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "COUNTY_TARGET_LOSS_CAP"
            for target in node.targets
        )
    ]
    assert caps == [_tool().DEFAULT_LOSS_CAP]


def test_frozen_metadata_keeps_equal_values_equal():
    tool = _tool()
    row = _soi("01", "adjusted_gross_income", 1.0, 1.0)
    row["metadata"]["hierarchy_child_ids"] = ["a", "b"]
    row["metadata"]["nested"] = {"b": [1], "a": 2}
    first, second = tool.target_spec(row), tool.target_spec(json.loads(json.dumps(row)))

    assert first.metadata == second.metadata
    assert hash(tuple(sorted(first.metadata.items()))) == hash(
        tuple(sorted(second.metadata.items()))
    )
    assert np.isclose(first.value, 1.0)
