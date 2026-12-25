"""The US releases' stored-build readers: each one's weights, cap and target set."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import sys
from functools import lru_cache

import numpy as np
import pytest

from microcosm.build.stored_target_comparison import (
    StoredComparisonInputs,
    compare_stored_builds,
)
from microcosm.build.us_runtime import stored_builds
from microcosm.build.us_runtime import target_loss_weights as weighting
from microcosm.build.us_runtime.target_sets import us_target_set_declaration
from microcosm.calibrate import TargetSpec
from test_support.microcosm_build.stored_build_fixtures import (
    US_CHECK_RESULTS_FILENAME,
    us_effective_sample_sizes,
    us_local_area_rows,
    us_national_rows,
    write_us_local_area_build,
    write_us_national_build,
)
from test_support.paths import paths_for

CURRENT = "populace-us-2024-buildo-acs-local-aaaaaaa-20261017T000000Z"
CANDIDATE = "populace-us-2024-buildo-acs-local-bbbbbbbbb-20261205T000000Z"
NATIONAL_CURRENT = "microcosm-us-2024-national-ccccccc-20261101T000000Z"
NATIONAL_CANDIDATE = "microcosm-us-2024-national-ddddddd-20261201T000000Z"
#: The fields of ``StoredComparisonInputs``: ``compare_stored_builds``'
#: arguments of those names, for one pair of builds.
INPUT_FIELDS = (
    "candidate",
    "reference",
    "weigh",
    "weighting",
    "loss_cap",
    "blocking_subset",
    "sensitivity_caps",
    "limits",
    "run_metadata",
)


def _compare(inputs):
    return compare_stored_builds(
        inputs.candidate,
        inputs.reference,
        weigh=inputs.weigh,
        weighting=inputs.weighting,
        loss_cap=inputs.loss_cap,
        blocking_subset=inputs.blocking_subset,
        sensitivity_caps=inputs.sensitivity_caps,
        limits=inputs.limits,
        run_metadata=inputs.run_metadata,
    )


def _local_pair(tmp_path, *, candidate_options=None, current_options=None):
    current = write_us_local_area_build(
        tmp_path,
        CURRENT,
        us_local_area_rows(0.02),
        effective_sample_size=us_effective_sample_sizes(1.0),
        **(current_options or {}),
    )
    candidate = write_us_local_area_build(
        tmp_path,
        CANDIDATE,
        us_local_area_rows(0.01),
        effective_sample_size=us_effective_sample_sizes(2.0),
        **(candidate_options or {}),
    )
    return candidate, current


def _national_pair(tmp_path, *, candidate_options=None, current_options=None):
    current = write_us_national_build(
        tmp_path,
        NATIONAL_CURRENT,
        us_national_rows(0.03),
        **(current_options or {}),
    )
    candidate = write_us_national_build(
        tmp_path,
        NATIONAL_CANDIDATE,
        us_national_rows(0.01),
        **(candidate_options or {}),
    )
    return candidate, current


def _specs(folder):
    rows = json.loads((folder / "calibration_diagnostics.json").read_text())["targets"]
    return [stored_builds.target_spec(row) for row in rows]


def _assigned_constant(path, name):
    source = (paths_for("microcosm-build").repository / path).read_text()
    return [
        node.value.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        )
    ]


@lru_cache
def _county_tool():
    """``tools/us_acs_local_county_surface.py`` alone, as the release imports it."""

    tools = str(paths_for("microcosm-build").repository / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return importlib.import_module("us_acs_local_county_surface")


def test_stored_comparison_inputs_holds_the_comparison_arguments(tmp_path):
    candidate, current = _local_pair(tmp_path)

    inputs = stored_builds.us_local_area_comparison_inputs(candidate, current)

    assert isinstance(inputs, StoredComparisonInputs)
    assert tuple(field.name for field in dataclasses.fields(inputs)) == INPUT_FIELDS
    with pytest.raises(dataclasses.FrozenInstanceError):
        inputs.loss_cap = 1.0  # type: ignore[misc]
    payload = _compare(inputs)
    assert payload["surface"]["compared"] == len(us_local_area_rows())
    assert payload["yardstick"]["loss_cap"] == stored_builds.DEFAULT_LOSS_CAP


def test_local_area_reader_weighs_both_builds_by_the_release_rule(tmp_path):
    candidate, current = _local_pair(tmp_path)

    inputs = stored_builds.us_local_area_comparison_inputs(candidate, current)
    weights = inputs.weigh(inputs.candidate.targets)

    specs = _specs(candidate)
    mapping = weighting.us_acs_local_county_loss_row_mapping(specs)
    expected = weighting.target_loss_weights(
        specs,
        None,
        row_mapping=mapping,
        rule=weighting.acs_local_target_weight_rule(
            weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE
        ),
    )
    np.testing.assert_array_equal(weights, expected)
    described = inputs.weighting()
    assert described["row_mapping"] == "us_acs_local_county.v2"
    assert described["family_multipliers"] == {}
    assert described["same_weights_from_reference_rows"] is True
    assert inputs.loss_cap == 10.0
    assert inputs.sensitivity_caps == ()


def test_local_area_reader_keeps_the_candidates_declared_local_mode(tmp_path):
    candidate, current = _local_pair(tmp_path)

    inputs = stored_builds.us_local_area_comparison_inputs(candidate, current)

    assert inputs.blocking_subset["product"] == "local"
    assert inputs.blocking_subset["mode"] == "state_county"
    clauses = {row.name: row.blocking_clause for row in inputs.candidate.targets}
    assert clauses == {
        **{name: "compiled:soi" for name in clauses if name.startswith("irs_soi.")},
        "pop_state_01": "compiled:population_state",
        "pop_state_02": "compiled:population_state",
        "pop_cd_0101": "compiled:population_cd",
        "pop_cd_0102": "compiled:population_cd",
        "pop_cd_0200": "compiled:population_cd",
        "pop_county_01001": "compiled:population_county",
        "pop_county_01003": "compiled:population_county",
    }
    levels = {row.name: (row.level, row.area) for row in inputs.candidate.targets}
    assert levels["pop_cd_0101"] == ("congressional_district", "0101")
    assert levels["pop_county_01003"] == ("county", "01003")
    assert inputs.run_metadata["blocking_mode"] == "state_county"
    assert inputs.run_metadata["release"] == "microcosm-us-2024-local"


def test_local_area_reader_reads_effective_sample_sizes_from_the_local_part(
    tmp_path,
):
    candidate, current = _local_pair(tmp_path)

    inputs = stored_builds.us_local_area_comparison_inputs(candidate, current)

    sizes = inputs.candidate.effective_sample_size
    assert sizes is not None
    calibrated = us_effective_sample_sizes(2.0)["calibrated"]
    assert sizes.by_level == {
        "state": calibrated["effective_sample_size_by_state"],
        "congressional_district": calibrated["effective_sample_size_by_district"],
    }
    assert US_CHECK_RESULTS_FILENAME in sizes.source
    assert "us_local_district_ess_collapse" in sizes.source
    assert inputs.reference.effective_sample_size.by_level["state"] == {
        "01": 60.0,
        "02": 45.0,
    }
    assert not any("effective sample size" in limit for limit in inputs.limits)


@pytest.mark.parametrize("beside_the_local_part", [True, False])
def test_local_area_reader_takes_the_local_part_of_a_results_file(
    tmp_path, beside_the_local_part
):
    """A build's check results file may hold several parts, as the one file a
    release will ship with every part does; the reader takes the district ESS
    outcome of the ``local`` part, and says why there is none when the file
    holds no ``local`` part."""

    candidate = write_us_local_area_build(
        tmp_path,
        CANDIDATE,
        us_local_area_rows(0.01),
        effective_sample_size=us_effective_sample_sizes(2.0),
    )
    current = write_us_local_area_build(tmp_path, CURRENT, us_local_area_rows(0.02))
    results_file = candidate / US_CHECK_RESULTS_FILENAME
    document = json.loads(results_file.read_text())
    (local_part,) = document["parts"]
    # Another part of the build, as a skipped run records it (no stages).
    other_part = {
        **local_part,
        "part": "national_release",
        "run": {**local_part["run"], "mode": "skip"},
        "stages": [],
    }
    document["parts"] = (
        [other_part, local_part] if beside_the_local_part else [other_part]
    )
    results_file.write_text(json.dumps(document))

    inputs = stored_builds.us_local_area_comparison_inputs(candidate, current)

    sizes = inputs.candidate.effective_sample_size
    if beside_the_local_part:
        assert sizes is not None
        calibrated = us_effective_sample_sizes(2.0)["calibrated"]
        assert sizes.by_level["state"] == calibrated["effective_sample_size_by_state"]
    else:
        assert sizes is None
        said = [limit for limit in inputs.limits if "effective sample size" in limit]
        assert any("no 'local' part" in limit for limit in said), said


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"local_check_results": False}, US_CHECK_RESULTS_FILENAME),
        ({"effective_sample_size": None}, "effective_sample_size"),
    ],
    ids=["no-local-part-file", "no-sizes-in-the-outcome"],
)
def test_local_area_reader_records_no_effective_sample_size_and_says_why(
    tmp_path, options, reason
):
    current = write_us_local_area_build(
        tmp_path, CURRENT, us_local_area_rows(0.02), **options
    )
    candidate = write_us_local_area_build(
        tmp_path,
        CANDIDATE,
        us_local_area_rows(0.01),
        effective_sample_size=us_effective_sample_sizes(2.0),
    )

    inputs = stored_builds.us_local_area_comparison_inputs(candidate, current)

    assert inputs.reference.effective_sample_size is None
    assert inputs.candidate.effective_sample_size is not None
    said = [limit for limit in inputs.limits if "effective sample size" in limit]
    assert len(said) == 1
    assert "reference" in said[0]
    assert reason in said[0]


def _change_digest(folder):
    path = folder / "calibration_diagnostics.json"
    path.write_bytes(path.read_bytes() + b"\n")


def _remove_build_manifest(folder):
    (folder / "build_manifest.json").unlink()


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_change_digest, "release manifest"),
        (_remove_build_manifest, "build_manifest.json"),
    ],
    ids=["digest-differs-from-the-manifest", "missing-file"],
)
def test_readers_refuse_a_build_they_cannot_read(tmp_path, damage, message):
    candidate, current = _local_pair(tmp_path / "local")
    national_candidate, national_current = _national_pair(tmp_path / "national")
    damage(candidate)
    damage(national_candidate)

    with pytest.raises(stored_builds.ComparisonInputError, match=message):
        stored_builds.us_local_area_comparison_inputs(candidate, current)
    with pytest.raises(stored_builds.ComparisonInputError, match=message):
        stored_builds.us_national_comparison_inputs(
            national_candidate, national_current
        )


def test_readers_refuse_another_release_and_one_build_twice(tmp_path):
    candidate, current = _local_pair(tmp_path / "local")
    national_candidate, national_current = _national_pair(tmp_path / "national")

    assert issubclass(stored_builds.ComparisonInputError, ValueError)
    with pytest.raises(stored_builds.ComparisonInputError, match="belongs to release"):
        stored_builds.us_local_area_comparison_inputs(national_candidate, current)
    with pytest.raises(stored_builds.ComparisonInputError, match="belongs to release"):
        stored_builds.us_national_comparison_inputs(candidate, national_current)
    with pytest.raises(stored_builds.ComparisonInputError, match="both"):
        stored_builds.us_local_area_comparison_inputs(candidate, candidate)
    with pytest.raises(stored_builds.ComparisonInputError, match="both"):
        stored_builds.us_national_comparison_inputs(
            national_candidate, national_candidate
        )


def test_national_reader_weighs_by_the_national_rule_with_no_multipliers(tmp_path):
    candidate, current = _national_pair(
        tmp_path,
        candidate_options={"family_multipliers": {"irs_soi": 2.0}},
    )

    inputs = stored_builds.us_national_comparison_inputs(candidate, current)
    weights = inputs.weigh(inputs.candidate.targets)

    expected = weighting.target_loss_weights(_specs(candidate))
    np.testing.assert_array_equal(weights, expected)
    described = inputs.weighting()
    assert described["row_mapping"] == "us_fiscal_ledger_metadata.v1"
    assert described["family_multipliers"] == {}
    assert described["same_weights_from_reference_rows"] is True
    identity = inputs.candidate.identity
    assert identity["target_loss_family_multipliers"] == {"irs_soi": 2.0}
    assert inputs.reference.identity["target_loss_family_multipliers"] is None
    assert any("family multipliers" in limit for limit in inputs.limits)


def test_national_reader_caps_at_the_national_tools_cap(tmp_path):
    candidate, current = _national_pair(tmp_path)

    inputs = stored_builds.us_national_comparison_inputs(candidate, current)

    assert inputs.loss_cap == stored_builds.US_NATIONAL_LOSS_CAP == 1.0
    assert inputs.sensitivity_caps == ()
    payload = _compare(inputs)
    assert payload["yardstick"]["loss_cap"] == 1.0


def test_the_national_cap_is_the_national_tools_cap():
    assert _assigned_constant(
        "tools/build_us_fiscal_refresh_release.py", "US_FISCAL_TARGET_LOSS_CAP"
    ) == [stored_builds.US_NATIONAL_LOSS_CAP]


def test_national_reader_keeps_the_candidates_target_surface_mode(tmp_path):
    current = write_us_national_build(
        tmp_path,
        NATIONAL_CURRENT,
        us_national_rows(0.03, district=True),
        target_surface_mode="full",
    )
    candidate = write_us_national_build(
        tmp_path, NATIONAL_CANDIDATE, us_national_rows(0.01)
    )

    inputs = stored_builds.us_national_comparison_inputs(candidate, current)

    assert inputs.blocking_subset["product"] == "national"
    assert inputs.blocking_subset["mode"] == "national_state"
    assert set(inputs.blocking_subset["predicates"]) == {"congressional_district"}
    reference = {row.name: row for row in inputs.reference.targets}
    district = reference[
        "irs_soi.ty2023.congressional_district.al.0101.adjusted_gross_income"
    ]
    assert district.blocking_clause is None
    assert district.level == "congressional_district"
    kept = [row for name, row in reference.items() if name != district.name]
    assert {row.blocking_clause for row in kept} == {"compiled:country_and_state"}
    assert {row.level for row in kept} == {"country", "state"}
    states = {row.area for row in kept if row.level == "state"}
    assert states == {"01", "02"}
    assert any("target surface" in limit for limit in inputs.limits)

    # A candidate that records no selection calibrated to every compiled row.
    full = stored_builds.us_national_comparison_inputs(current, candidate)
    assert full.blocking_subset["mode"] == "full"
    assert {row.blocking_clause for row in full.candidate.targets} == {
        "compiled:compiled"
    }


def test_blocking_membership_tests_an_excluding_clause_by_the_predicate_given():
    declaration = us_target_set_declaration("national", "national_state")
    district_row = stored_builds.target_spec(us_national_rows(district=True)[-1])
    state_row = stored_builds.target_spec(us_national_rows()[2])

    with pytest.raises(stored_builds.ComparisonInputError, match="excludes by"):
        stored_builds.BlockingMembership(declaration)
    membership = stored_builds.BlockingMembership(
        declaration,
        predicates={
            "congressional_district": stored_builds.is_congressional_district_row
        },
    )

    assert membership.clause_of(district_row) is None
    assert membership.clause_of(state_row) == "compiled:country_and_state"


def _county_specs():
    def spec(name, family, value, metadata):
        return TargetSpec(
            name=name,
            entity="household",
            value=value,
            measure="fixture",
            filter="",
            period=2024,
            source="fixture",
            family=family,
            metadata=metadata,
        )

    def soi(state, abbreviation, measure, value, unit):
        name = (
            f"irs_soi.ty2023.historic_table_2.state_broad.{abbreviation}.all.{measure}"
        )
        return spec(
            name,
            "irs_soi",
            value,
            {
                "ledger_geography_level": "state",
                "state_fips": state,
                "ledger_fact_key": f"fact:{name}",
                "ledger_measure_unit": unit,
                "measure_mode": "sum",
                "source_measure_id": measure,
                "ledger_layout_record_set_spec_id": (
                    "irs_soi.historic_table_2.state_broad"
                ),
            },
        )

    population = "census_population"
    return [
        soi("01", "al", "adjusted_gross_income", 1000.0, "usd"),
        soi("01", "al", "return_count", 400.0, "count"),
        soi("02", "ak", "adjusted_gross_income", 500.0, "usd"),
        soi("02", "ak", "return_count", 300.0, "count"),
        spec("pop_state_01", population, 5000.0, {"geography_level": "state"}),
        spec("pop_state_02", population, 700.0, {"geography_level": "state"}),
        spec(
            "pop_cd_0101",
            population,
            2500.0,
            {"geography_level": "congressional_district"},
        ),
        spec(
            "pop_cd_0102",
            population,
            2500.0,
            {"geography_level": "congressional_district"},
        ),
        spec(
            "pop_cd_0200",
            population,
            700.0,
            {"geography_level": "congressional_district"},
        ),
        spec(
            "pop_county_01001",
            population,
            600.0,
            {"geography_level": "county", "county_fips": "01001"},
        ),
        spec(
            "pop_county_01003",
            population,
            4400.0,
            {"geography_level": "county", "county_fips": "01003"},
        ),
        spec(
            "acs_households_state_01",
            "acs_households",
            2000.0,
            {"geography_level": "state", "state_fips": "01"},
        ),
        spec(
            "acs_households_county_01001",
            "acs_households",
            250.0,
            {
                "geography_level": "county",
                "county_fips": "01001",
                "cross_grain_parent": "acs_households_state_01",
            },
        ),
    ]


#: The county tool's weights for ``_county_specs()`` at ``main`` 57dd330f9,
#: before the county row mapping moved into ``target_loss_weights``.
_COUNTY_WEIGHTS_BEFORE_THE_MOVE = (
    "0x1.e75fd32e27da8p+1",
    "0x1.8a10e394e7b1ep-2",
    "0x1.58a02cd1d825ap+1",
    "0x1.554569a19fdc2p-2",
    "0x1.5c4ef36c58331p+0",
    "0x1.04a66fa2c1eddp-1",
    "0x1.ec951c7a219e5p-2",
    "0x1.ec951c7a219e5p-2",
    "0x1.04a66fa2c1eddp-1",
    "0x1.6078b6b1328a0p-2",
    "0x1.dd3fabfd037b5p-1",
    "0x1.b8944340c58d6p-1",
    "0x1.3789586c0816ep-2",
)


def test_county_row_mapping_keeps_its_id_and_weights_through_the_county_tool():
    specs = _county_specs()
    county = _county_tool()
    expected = [float.fromhex(value) for value in _COUNTY_WEIGHTS_BEFORE_THE_MOVE]

    mapping = weighting.us_acs_local_county_loss_row_mapping(specs)
    package_weights = weighting.target_loss_weights(specs, None, row_mapping=mapping)
    tool_weights = county.target_loss_weights(specs, None)

    assert mapping.mapping_id == "us_acs_local_county.v2"
    assert county.loss_row_mapping(specs).mapping_id == "us_acs_local_county.v2"
    assert [float(weight) for weight in package_weights] == expected
    assert [float(weight) for weight in tool_weights] == expected
    # Rows with no county and no ACS household row keep the local mapping.
    assert (
        weighting.us_acs_local_county_loss_row_mapping(specs[:9])
        is weighting.US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING
    )
