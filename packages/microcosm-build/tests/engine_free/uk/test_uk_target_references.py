"""Guarantees for the UK active-subset Ledger target references.

``uk/target_references.json`` is the typed activation surface derived from the
value-free UK national contract. Observed values remain in Ledger facts; this
resource only declares which country-level facts Microcosm activates for 2025.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from importlib import resources as importlib_resources
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.gates import (
    ledger_compile_parity_gate,
    ledger_compile_parity_signed_differences,
)
from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.ledger_targets import (
    LedgerTargetReference,
    compile_ledger_target_references,
    reference_fact_selectors,
    restamp_reference_period,
    selected_fact_filter,
)
from microcosm.build.target_reference_authoring import (
    TargetReferenceAuthoringConfig,
    author_target_references,
)
from microcosm.build.uk_runtime.chronicle_feed import (
    load_uk_chronicle_feed,
)
from microcosm.build.uk_runtime.local_target_census import _LEDGER_FACT_FEED_PIN
from microcosm.calibrate.geography_constants import (
    UK_REGION_TIER,
    UK_REGION_TIER_ENUM,
)
from microcosm.calibrate.matrix import build_constraint_matrix
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from test_support.paths import paths_for
from tools.build_uk_ledger_compile_parity_signed_differences import (
    RECEIPTS,
    _add_signed_rationale_notes,
    _compile_for_receipt,
    _fixture_for_receipt,
)
from tools.generate_uk_local_target_references import (
    LOCAL_GEOGRAPHY_LEVELS,
    SUPPORT_FLOOR_BOUND_FAMILIES,
    SUPPORT_FLOOR_DEFERRED_AREA_IDS,
    _area_signed_deferrals,
    _filter_contract_by_geography_levels,
    _support_floor_register_scope,
)
from tools.generate_uk_target_references import (
    POLICYENGINE_BINDING_KEYS,
    TARGET_ID_GEOGRAPHY_PINS,
    _annual_uc_award_band_token,
    _fanout_name,
    _geography_id_for_target,
    _geography_pins,
    _reference_metadata,
    _sum_target_ids,
    _value_operation_by_target_id,
)

_TEST_PATHS = paths_for("microcosm-build")

# The one pin of the national active reference count: the country spec and
# national calibration tests read it from the committed membership, or not at
# all, so a change to the target set moves this pin alone. How it is made up:
# microcosm#1418's company car base: + 5, HMRC's 2024-25 company car
# recipients and taxable value (Table 1) and recipients by fuel (Table 2C);
# microcosm#1418 PR C: + 13, SPI Table 3.7's other income by band, and + 16,
# SPI Table 3.10's self-employment bands from GBP 1 to GBP 10,000; its
# savings follow-up (microcosm#1428): + 8, Table 3.10's individuals with
# employment income over the same bands, and + 1, DWP's income-based
# Jobseeker's Allowance spending;
# microcosm#1418: + 3, HMRC's Income Tax on savings at each rate;
# microcosm#1069: + 24, HMRC's Income Tax payers of State Pension age and aged
# 65 and over in the twelve region-tier areas; microcosm#1095 (the bump after
# #1383): + 1, obr.domestic_rates compiles, pinned to the UK; + 5, HMRC's
# Child Benefit families in payment by number of children; microcosm#1359: + 5
# OBR excise receipts rows, measured at FY2024-25; microcosm#953: + 1,
# England's single adult council tax discount; microcosm#1095 (the next
# policyengine-uk bump): - 3, the OBR welfare-cap split and the England
# postgraduate repayments retire; childcare costing fixes: + 5, DfE funded
# childcare by single age (working parent 9-11 months and 1-3, universal
# nursery 3; the age-4 cells are signed out); item 6: + 11, the UK's ONS
# single years 3 to 6 and England's 0 to 6; microcosm#1278: + 3, the ONS
# single years 0, 1 and 2 for all persons; microcosm#1095: + 4, the two
# national 15_19 sex bands split into ages 15, 16-17 and 18-19;
# microcosm#1106: + 13 SPI property amounts; microcosm#1113: + 1 ONS 07.2.2
# household road fuel; PolicyEngine/chronicle#280 lane: 705 + 33 HMRC
# liabilities rows (Table 2.5, three measures by eleven bands) + 26 SPI
# savings-interest rows (two measures by thirteen bands) + 360 SPI Table 3.11
# region-tier rows (three measures by ten regional bands over twelve areas);
# microcosm#905: 424 - 18 country rows + 189 region-tier cells; microcosm#929:
# the 81 VOA region cells become 81 composed MHCLG cells and Wales gains ten
# country rows (bands A-I + total); microcosm#725/#467: 24 CGT age-band rows,
# 24 region-tier cells and 24 size-of-gain rows; microcosm#1014: 16 Table 4.1
# BADR/IR band rows and 12 Table 3 taxable-income margin rows; microcosm#1069:
# 60 State Pension rows (4 levels, 14 age-by-sex cells, 22 area cells, 20
# bands) less the OBR State Pension line, now a diagnostic, and the signed-out
# empty new State Pension £40-£60 band; 14 Pension Credit caseload rows (Great
# Britain total, six type-by-partner cells, six age bands, NI); the DWP
# employer contribution total, less the salary-sacrifice users total (the
# Table 3.8 rows and the DWP employee total left the fit); two Attendance
# Allowance and three pension-age Housing Benefit rows; the income-tax relief
# total on salary sacrifice in place of the amount row; microcosm#1095: Great
# Britain pension-age Housing Benefit spending, less OBR's NICs total and the
# all-rates salary-sacrifice relief, now diagnostics beside the bound rows
# they repeat; the two England-and-Wales PIP daily-living caseload rows are
# diagnostics too; microcosm#1123: the 12 nation household control cells and
# the 24 ITL Table 2.2 marginal-rate cells; microcosm#1106: the 13 SPI Table
# 3.7 net property-income amounts by total-income band, bound unscaled once
# the x1.9 exclusion retired; microcosm#1207: the 9 DfT BUS01a bus journey
# rows (London and the eight English regions outside London); microcosm#1095:
# less DWP's five-or-more-children UC count, a diagnostic beside the two-child
# limit rows; microcosm#1301: the 30 high-value homes region cells (three
# thresholds over England's regions and Wales), which the national line drops
# after the compile, less the North East and Wales rows over £2m, signed out
# below the small-cell floor; microcosm#1095 (#1422): the three OBR council
# tax nation rows, pinned to the UK, and SLC's three nation repayment rows in
# place of the devolved total; microcosm#1418: HMRC's five 2024-25 company
# car rows; microcosm#1426: HMRC's two High Income Child Benefit Charge rows,
# measured diagnostics; microcosm#1490: the APS's people in employment by SOC
# 2020 major group, nine groups over the twelve region-tier areas, and by
# sub-major group and sex, 50 UK rows; the November event data: PRIS 2026's
# Scottish landlords' receipts and expenses, measured diagnostics, and ONS's
# single years 16 to 24 by sex in place of the 16-17, 18-19 and 20-24 sex
# bands (eighteen rows for six); HMRC's Scottish NSND outturn and taxpayers
# (S4), measured diagnostics; and PR2's lane Q diagnostics: DWP's people on
# UC aged 16 to 24, 16 to 21 and 22 to 24 (Y4), 94 DWP PIP cases rows for
# England, Wales and the English regions (P3), and ONS's NEET people aged 16
# to 24 on a quarterly window (Y3), all held out of the solve;
# PolicyEngine/microcosm#1663: RTI's pay of employees aged 18 to 24 and
# England's PIP cases aged 16 to 24 at each component's enhanced rate, three
# checks held out of the solve, and DWP's young people with the UC health
# element in England and Wales (Table 28), bound; microcosm#1399: + 5, CenTax's
# parent cells of age-eligible 3- and 4-year-olds in England (its non-employee
# cell is a diagnostic, María's ruling of 2026-11-24); microcosm#1868: + 2,
# Scottish taxpayers' property income, count and amount, from the Scottish
# Government's published 2023-24 shares of SPI Table 3.11's Scottish totals;
# microcosm#1999: + 16, the same two totals split over eight merged SPI Table
# 3.7 income bands by the SPI 2023-24 Public Use Tape's shares
ACTIVE_REFERENCE_COUNT = 1737
REGION_TIER_LEVEL = {code: level for level, code in UK_REGION_TIER}


def test_local_generator_support_floor_scope_is_its_own_constants() -> None:
    area_ids, binding_families = _support_floor_register_scope()
    assert area_ids == SUPPORT_FLOOR_DEFERRED_AREA_IDS == ("E06000053", "E09000001")
    assert binding_families == SUPPORT_FLOOR_BOUND_FAMILIES
    assert binding_families == frozenset({"census_households"})


def test_local_generator_support_floor_constants_track_the_gate_register() -> None:
    # Option C (microcosm#1301): the generator's cell deferrals and the gate's
    # area exclusions live apart and are held in lockstep here. Every area
    # whose cells the generator defers must stay excused at the gate, or the
    # gate would fail an area the solve never fits; the bound families must
    # match the approvals the gate window-checks, so a register edit there
    # fails CI until the generator constant moves with it.
    from microcosm.build.uk_runtime.weighted_integrity import (
        load_uk_local_area_support_exclusion_register,
    )

    register = load_uk_local_area_support_exclusion_register(None)
    excused = {
        key.partition("/")[2]
        for key in register["exclusions"]
        if key.startswith("local_authority/")
    }
    assert set(SUPPORT_FLOOR_DEFERRED_AREA_IDS) <= excused
    assert SUPPORT_FLOOR_DEFERRED_AREA_IDS == tuple(
        sorted(set(SUPPORT_FLOOR_DEFERRED_AREA_IDS))
    )
    assert SUPPORT_FLOOR_BOUND_FAMILIES == frozenset(
        register["bound_despite_support_floor"]
    )


def test_local_generator_support_floor_deferrals_are_solve_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The area-support register is gate-only (microcosm#1301): signing an area
    # there, at either grain, or editing its other block must leave the
    # generator's signed deferrals, and so the local references, unchanged.
    import microcosm.build.uk_runtime.weighted_integrity as weighted_integrity
    import tools.generate_uk_local_target_references as generator

    contract = _filter_contract_by_geography_levels(
        _load_uk_resource("uk_population_targets.json"),
        allowed_levels=LOCAL_GEOGRAPHY_LEVELS,
    )
    crosswalk = _load_uk_resource("local_area_crosswalk.json")
    before = (
        _support_floor_register_scope(),
        _area_signed_deferrals(contract, crosswalk),
    )
    receipt = {
        "reason": "synthetic gate-only sign-off",
        "approved_by": "reviewer",
        "adjudication": "microcosm#1301",
        "approved_on": "2026-10-01",
        "expires_on": "2027-01-01",
        "release_lines": ["local"],
    }
    perturbed = {
        "schema_version": 3,
        "description": "synthetic perturbation",
        "exclusions": {
            "local_authority/S12000023": receipt,
            "local_authority/S12000027": receipt,
            "constituency/S14000051": receipt,
        },
        "bound_despite_support_floor": {},
    }
    real_reader = weighted_integrity._read_register_payload

    def _reader(source, *, resource):
        if source is None and resource == "local_area_support_exclusions.json":
            return perturbed, resource
        return real_reader(source, resource=resource)

    monkeypatch.setattr(weighted_integrity, "_read_register_payload", _reader)
    assert set(
        weighted_integrity.load_uk_local_area_support_exclusion_register(None)[
            "exclusions"
        ]
    ) == set(perturbed["exclusions"])
    after = (
        _support_floor_register_scope(),
        _area_signed_deferrals(contract, crosswalk),
    )
    assert after == before
    source = Path(generator.__file__).read_text(encoding="utf-8")
    assert "load_uk_local_area_support_exclusion_register" not in source


FIXTURE_REFERENCE_NAMES = {
    "obr.income_tax",
    "dwp.uc.two_child_limit.households_affected",
    "ons.population.uk_total",
    "hmrc/employment_income_income_band_12_570_to_15_000",
    "slc.repayments.england_plan_2",
    "obr.esa",
    "hmrc.cgt.gains_total",
    "hmrc.cgt.taxpayers_total",
    "dwp.uc.households",
    "dwp.uc.households_single_no_children",
}

FIXTURE_FEED_ROWS = (
    _TEST_PATHS.tests / "fixtures" / "uk_target_reference_feed_rows.jsonl"
)

STABLE_UK_FACT_FEED_NAME = ".codex-work/consumer_facts_uk.jsonl"


def _load_uk_resource(name: str) -> dict:
    return json.loads(
        importlib_resources.files("microcosm.build.uk").joinpath(name).read_text()
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("surface", ["national", "local"])
def test_committed_surfaces_regenerate_from_pinned_feed(
    tmp_path: Path, surface: str
) -> None:
    root = _TEST_PATHS.repository
    # Both surfaces regenerate from the one reviewed pin (uk/chronicle_feed.json);
    # the artifact location is the same untracked default or CHRONICLE_UK_FACTS.
    configured = os.environ.get("CHRONICLE_UK_FACTS")
    feed = Path(configured) if configured else root / STABLE_UK_FACT_FEED_NAME
    if not feed.exists():
        pytest.skip("pinned UK Chronicle consumer feed is not present")

    if feed.is_dir():
        artifact_path = feed
    else:
        default_manifest = root / ".codex-work/consumer_facts_uk_manifest.json"
        manifest = (
            default_manifest if not configured else feed.with_name("manifest.json")
        )
        if not manifest.is_file():
            pytest.skip("pinned UK Chronicle consumer manifest is not present")
        artifact_path = tmp_path / "consumer-artifact"
        artifact_path.mkdir()
        (artifact_path / "consumer_facts.jsonl").symlink_to(feed.resolve())
        (artifact_path / "manifest.json").symlink_to(manifest.resolve())

    pin = load_uk_chronicle_feed()
    facts_sha256, manifest_sha256 = pin.facts_sha256, pin.manifest_sha256
    expected_rows = pin.fact_row_count
    if surface == "local":
        # The local census restates the same pin; regeneration must agree.
        assert _LEDGER_FACT_FEED_PIN["facts_sha256"] == facts_sha256
        assert _LEDGER_FACT_FEED_PIN["manifest_sha256"] == manifest_sha256
        assert int(_LEDGER_FACT_FEED_PIN["fact_row_count"]) == expected_rows
    # The digests and the row count describe the whole file, so the check
    # holds no row; the generator below reads the file itself.
    artifact = load_ledger_consumer_artifact(
        artifact_path,
        expected_facts_sha256=facts_sha256,
        expected_manifest_sha256=manifest_sha256,
        keep_fact=lambda fact: False,
    )
    assert artifact.fact_row_count == expected_rows
    assert artifact.facts == ()
    facts_path = (
        artifact.path / "consumer_facts.jsonl"
        if artifact.path.is_dir()
        else artifact.path
    )

    package = root / "packages/microcosm-build/src/microcosm/build/uk"
    generated = tmp_path / "generated"
    generated.mkdir()
    prefix = "" if surface == "national" else "local_"
    references_name = f"{prefix}target_references.json"
    membership_name = f"{prefix}target_reference_membership.json"
    generator = f"generate_uk_{prefix}target_references.py"
    # This stable provenance label is independent of the artifact location;
    # the facts and manifest above must still match the shared pin.
    source_fact_feed = _load_uk_resource(membership_name)["source_fact_feed"]
    arguments = [
        sys.executable,
        str(root / "tools" / generator),
        "--contract",
        str(package / "uk_population_targets.json"),
        "--ledger-facts",
        str(facts_path),
        "--source-fact-feed",
        source_fact_feed,
        "--output",
        str(generated / references_name),
        "--membership-report",
        str(generated / membership_name),
    ]
    if surface == "local":
        arguments.extend(["--crosswalk", str(package / "local_area_crosswalk.json")])
    run = subprocess.run(arguments, cwd=root, capture_output=True, text=True)
    # The pre-build check reports only failing test names: carry the
    # generator's own error into the failure.
    assert run.returncode == 0, run.stderr
    for name in (references_name, membership_name):
        assert _sha256(generated / name) == _sha256(package / name), name
    # The generator read every row of the pinned file and kept only the rows
    # its selectors match.
    counts = dict(
        field.split("=")
        for line in run.stdout.splitlines()
        if line.startswith("fact_rows_read=")
        for field in line.split()
    )
    assert int(counts["fact_rows_read"]) == expected_rows
    assert 0 < int(counts["fact_rows_kept"]) < expected_rows


def _contract_targets_by_id() -> dict[str, dict]:
    contract = _load_uk_resource("uk_population_targets.json")
    return {target["target_id"]: target for target in contract["targets"]}


def _expected_reference_entity(target: dict) -> str:
    binding = target["bindings"]["policyengine"]
    return binding.get("from_entity") or binding.get("map_to") or "household"


def _fixture_feed_rows() -> list[dict]:
    return [json.loads(line) for line in FIXTURE_FEED_ROWS.read_text().splitlines()]


def test_uk_target_references_load_as_typed_non_empty_resource() -> None:
    spec = load_country_spec("uk")

    assert len(spec.target_references) == ACTIVE_REFERENCE_COUNT
    assert {reference.name for reference in spec.target_references}
    assert all(
        reference.hierarchy is not None and reference.hierarchy.target_label
        for reference in spec.target_references
    )


def membership_composition_member_count(target_id: str, cell: str) -> int:
    pins = _load_uk_resource("target_reference_membership.json")["geography_pins"]
    return int(pins[target_id]["geography_composition"][cell]["member_count"])


def test_uk_target_references_follow_contract_derivation_rules() -> None:
    resource = _load_uk_resource("target_references.json")
    targets_by_id = _contract_targets_by_id()
    names = [reference["name"] for reference in resource["target_references"]]

    assert resource["country"] == "uk"
    assert resource["schema_version"] == 2
    assert resource["allowed_value_operations"] == [
        "identity",
        "sum",
        "difference",
        "calendar_year_average",
        "latest_plateau",
        "count_x_mean",
        "calendar_year_window",
        "calendar_year_window_scaled_by_ratio",
        "linear_combination",
        "monthly_window_average",
        "monthly_window_count_x_mean",
        "monthly_window_sum_average",
        "quarterly_window_average",
        "rolled_forward_by_ratio",
        "scaled_by_ratio",
    ]
    assert len(names) == len(set(names))

    for reference in resource["target_references"]:
        contract_target_id = reference["metadata"]["contract_target_id"]
        target = targets_by_id[contract_target_id]
        binding = target["bindings"]["policyengine"]
        # A country row may compose its base from a lower grain (the NI
        # census households, microcosm#1123): it carries its geography but is
        # no fan-out cell.
        country_composed = list(target.get("geography_levels") or ()) == [
            "country"
        ] and bool(reference["metadata"].get("composed_from_level"))
        fanout_cell = (
            None if country_composed else reference["metadata"].get("geography_id")
        )

        for key, value in target["ledger_selector"].items():
            if key == "dimension_values":
                assert value.items() <= reference["ledger_selector"][key].items()
                continue
            assert reference["ledger_selector"][key] == value
        if fanout_cell:
            # Two-level (country + region) targets fan out over the region
            # tier: each cell pins the tier's level for its area and is named
            # and measured target_id@geography_id (microcosm#905).
            assert reference["name"] == f"{contract_target_id}@{fanout_cell}"
            assert sorted(target["geography_levels"]) == ["country", "region"]
            composed_from = reference["metadata"].get("composed_from_level")
            if composed_from:
                # A composed cell (microcosm#929) selects its member rows one
                # grain below and keeps the tier cell as its own geography.
                assert reference["ledger_selector"]["geography_level"] == composed_from
                assert isinstance(reference["ledger_selector"]["geography_id"], list)
                assert (
                    reference["metadata"]["geography_level"]
                    == (REGION_TIER_LEVEL[fanout_cell])
                )
            else:
                assert (
                    reference["ledger_selector"]["geography_level"]
                    == (REGION_TIER_LEVEL[fanout_cell])
                )
                assert reference["ledger_selector"]["geography_id"] == fanout_cell
        else:
            # Region-only contract targets (the DfT London bus rows) pin the
            # publisher's region-stamped fact; everything else pins a country.
            expected_level = (
                "region"
                if list(target.get("geography_levels") or ()) == ["region"]
                else "country"
            )
            assert reference["ledger_selector"]["geography_level"] == expected_level
            assert reference["ledger_selector"]["geography_id"]
        assert reference["entity"] == _expected_reference_entity(target)
        expected_measure = (
            binding["metric_name"]
            if reference["name"] == contract_target_id
            else reference["name"]
        )
        assert reference["measure"] == expected_measure
        assert reference["family"] == target["family"]
        assert reference["period"] == 2025
        expected_metadata = {
            "contract_target_id": contract_target_id,
            "measure_kind": "prepared_column",
        }
        observation_basis = target["measurement"].get("observation_basis")
        if observation_basis is not None:
            expected_metadata["observation_basis"] = observation_basis
        period_basis = target["measurement"].get("period_basis")
        if period_basis is not None:
            # A declared exception to the period convention rides the spec.
            expected_metadata["period_basis"] = period_basis
        source_months = target["measurement"].get("source_months")
        if source_months is not None:
            expected_metadata["uk_uc_expected_source_months"] = json.dumps(
                source_months, separators=(",", ":")
            )
        if "measurement_period" in binding:
            expected_metadata["measurement_period"] = str(binding["measurement_period"])
        if binding.get("require_matching_fact_period"):
            expected_metadata["source_period_policy"] = "exact_observation"
        if fanout_cell:
            if target.get("region_composition"):
                members = membership_composition_member_count(
                    contract_target_id, fanout_cell
                )
                expected_metadata.update(
                    {
                        "composed_from_level": "local_authority",
                        "composed_member_count": str(members),
                    }
                )
            expected_metadata.update(
                {
                    "geography_level": REGION_TIER_LEVEL[fanout_cell],
                    "geography_id": fanout_cell,
                    "geography_predicate": json.dumps(
                        {
                            "entity": "household",
                            "variable": "region",
                            "operator": "==",
                            "value": UK_REGION_TIER_ENUM[fanout_cell],
                            "reduce": "any",
                            "map_to": _expected_reference_entity(target),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "cross_grain_grain": "region",
                }
            )
        if country_composed:
            expected_metadata.update(
                {
                    "composed_from_level": "local_authority",
                    "geography_level": "country",
                    "geography_id": reference["ledger_selector"]["geography_id"],
                }
            )
        assert reference["metadata"] == expected_metadata
        category_id = target["category_id"]
        category = resource["hierarchy"]["categories"][category_id]
        provider_id = category["provider_id"]
        assert resource["hierarchy"]["target_categories"][contract_target_id] == (
            category_id
        )
        assert (
            resource["hierarchy"]["target_labels"][contract_target_id]
            == target["label"]
        )
        assert resource["hierarchy"]["providers"][provider_id]["label"]
        # The measure is a prepared column, so the pointed-to contract binding
        # must carry what the microcosm#622 materializer needs to prepare it.
        assert (
            binding.get("value_variable")
            or binding.get("value_expression")
            or binding.get("kind")
        ), contract_target_id


def test_chronicle_household_reference_surface_is_complete() -> None:
    resource = _load_uk_resource("local_target_references.json")
    household_references = [
        reference
        for reference in resource["target_references"]
        if reference["metadata"]["contract_target_id"] == "ons.census.households"
    ]

    assert len(household_references) == 1_011
    names = {reference["name"] for reference in household_references}
    assert "ons.census.households@E06000053" in names
    assert "ons.census.households@E09000001" in names
    assert not any(name.startswith("external:") for name in names)


#: The June 2026 BUS0415a release blended over policyengine-uk's model years,
#: as test_uk_bus_targets.py derives it (microcosm#1331). London's fares were
#: held, and DfT's unrounded March 2026 value lifts them a little.
_LONDON_FARE_FACTOR = (196.1 * 270 + 196.10649454164795 * 95) / 365 / 196.1
_OUTSIDE_LONDON_FARE_FACTOR = (
    210.5 * 86 + 213.6 * 92 + 214.3 * 92 + 217.95569364121366 * 95
) / (181.6 * 86 + 185.7 * 92 + 185.9 * 92 + 206.4 * 90 + 210.5 * 5)


def _calendar_2025_window(fy_2024: float, fy_2025: float) -> float:
    """R7's calendar-2025 window: three twelfths of FY2024-25 and nine twelfths
    of FY2025-26 (microcosm#1095)."""

    return 0.25 * fy_2024 + 0.75 * fy_2025


def test_childcare_and_bus_references_compile_with_declared_provenance() -> None:
    root = _TEST_PATHS.repository
    feed = root / STABLE_UK_FACT_FEED_NAME
    if not feed.is_file():
        pytest.skip("pinned UK Chronicle consumer feed is not present")

    references = [
        reference
        for reference in load_country_spec("uk").target_references
        if reference.family in {"hmrc_tfc", "dfe_funded_childcare", "dft_local_bus"}
    ]
    facts = load_ledger_consumer_artifact(
        feed,
        keep_fact=selected_fact_filter(
            [
                selector
                for reference in references
                for selector in reference_fact_selectors(reference)
            ]
        ),
    ).facts

    from microcosm.build.uk_runtime.ledger_targets import apply_declared_uk_uprating

    # Compile through the UK path: the generic compiler resolves the facts and
    # records each reference's declared uprating_index; the UK applier then
    # transports the two fare-receipt rows with BUS0415, so the values below
    # are the ones the membership, the parity receipts and the runtime carry.
    specs = {}
    for reference in references:
        registry = compile_ledger_target_references(facts, [reference], country="uk")
        (spec,) = apply_declared_uk_uprating(reference, registry).specs
        specs[spec.name] = spec
    membership = _load_uk_resource("target_reference_membership.json")
    for name in ("dft.bus_fare_receipts.england", "dft.bus_fare_receipts.london"):
        assert specs[name].metadata["uprating_index"] == "dft.local_bus_fares_index"
        (candidate,) = membership["targets"][name]["candidates"]
        assert specs[name].value == pytest.approx(candidate["resolved_value"])
    assert (
        specs["dft.bus_fare_receipts.england"].metadata["ledger_value_before_alignment"]
        == "3417388656.43538"
    )
    assert {name: spec.value for name, spec in specs.items()} == {
        "hmrc.tfc.government_top_up": pytest.approx(
            _calendar_2025_window(632_200_000, 599_800_000)
        ),
        "hmrc.tfc.children_with_used_accounts": 1_151_515.0,
        "dfe.funded_childcare.working_parent_children_2_to_4": 648_979.0,
        "dfe.funded_childcare.early_learning_2_year_olds": 85_629.0,
        "dfe.funded_childcare.universal_only_children": 362_581.0,
        "dfe.funded_childcare.working_parent_children_9_to_11_months": 30_679.0,
        "dfe.funded_childcare.working_parent_children_age_1": 210_825.0,
        "dfe.funded_childcare.working_parent_children_age_2": 260_238.0,
        "dfe.funded_childcare.working_parent_children_age_3": 278_490.0,
        "dfe.funded_childcare.universal_nursery_children_age_3": 535_209.0,
        "dft.bus_fare_receipts.england": pytest.approx(
            1_347_434_943.01459 * _LONDON_FARE_FACTOR
            + 2_069_953_713.42079 * _OUTSIDE_LONDON_FARE_FACTOR
        ),
        "dft.bus_net_support.england": 3_024_904_320.8399997,
        "dft.bus_fare_receipts.london": pytest.approx(
            1_347_434_943.01459 * _LONDON_FARE_FACTOR
        ),
        "dft.bus_net_support.london": 1_130_214_000.0,
        "scotgov.bus.passenger_revenue": 391_000_000.0,
        "scotgov.bus.government_support": 499_000_000.0,
        "welshgov.bus.public_support": 131_489_970.0,
        # Metro/Glider plus Ulsterbus in each year.
        "dfi_ni.bus.passenger_receipts": pytest.approx(
            _calendar_2025_window(49_600_000 + 100_500_000, 49_000_000 + 103_500_000)
        ),
        "nithc.public_transport_support": 111_700_000.0,
    }
    assert {
        name: spec.metadata["ledger_entity_name"] for name, spec in specs.items()
    } == {
        "hmrc.tfc.government_top_up": "government",
        "hmrc.tfc.children_with_used_accounts": "person",
        "dfe.funded_childcare.working_parent_children_2_to_4": "person",
        "dfe.funded_childcare.early_learning_2_year_olds": "person",
        "dfe.funded_childcare.universal_only_children": "person",
        **{name: "person" for name in DFE_SINGLE_AGE_IDS},
        "dft.bus_fare_receipts.england": "institutional_sector",
        "dft.bus_net_support.england": "institutional_sector",
        "dft.bus_fare_receipts.london": "institutional_sector",
        "dft.bus_net_support.london": "institutional_sector",
        "scotgov.bus.passenger_revenue": "institutional_sector",
        "scotgov.bus.government_support": "government",
        "welshgov.bus.public_support": "government",
        "dfi_ni.bus.passenger_receipts": "institutional_sector",
        "nithc.public_transport_support": "government",
    }
    assert {
        name: (
            spec.metadata["ledger_geography_level"],
            spec.metadata["ledger_geography_id"],
        )
        for name, spec in specs.items()
        if name.startswith("dft.")
    } == {
        "dft.bus_fare_receipts.england": ("country", "E92000001"),
        "dft.bus_net_support.england": ("country", "E92000001"),
        "dft.bus_fare_receipts.london": ("region", "E12000007"),
        "dft.bus_net_support.london": ("region", "E12000007"),
    }
    assert {
        name: (
            spec.metadata["ledger_geography_level"],
            spec.metadata["ledger_geography_id"],
        )
        for name, spec in specs.items()
        if name.split(".", 1)[0] in {"scotgov", "welshgov", "dfi_ni", "nithc"}
    } == {
        "scotgov.bus.passenger_revenue": ("country", "S92000003"),
        "scotgov.bus.government_support": ("country", "S92000003"),
        "welshgov.bus.public_support": ("country", "W92000004"),
        "dfi_ni.bus.passenger_receipts": ("country", "N92000002"),
        "nithc.public_transport_support": ("country", "N92000002"),
    }
    assert (
        specs["dfe.funded_childcare.universal_only_children"].metadata[
            "ledger_value_formula"
        ]
        == "minuend - subtrahend"
    )
    # The combined rows stay bound beside the singles, unaffected by the age-4
    # sign-out (María's ruling, 2026-10-21). On the facts the 2 to 4 row is the
    # bound working parent ages 2 and 3 plus DfE's signed-out age-4 cell, and
    # universal-only is the bound nursery age 3 plus the signed-out nursery
    # age-4 cell less the working parent ages 3 and 4 (DfE's published January
    # 2026 headline figures, the rows' observation period).
    working_parent_age_4, nursery_age_4 = 110_251.0, 216_113.0
    value = {name: spec.value for name, spec in specs.items()}
    prefix = "dfe.funded_childcare."
    assert value[prefix + "working_parent_children_2_to_4"] == (
        value[prefix + "working_parent_children_age_2"]
        + value[prefix + "working_parent_children_age_3"]
        + working_parent_age_4
    )
    assert value[prefix + "universal_only_children"] == (
        value[prefix + "universal_nursery_children_age_3"]
        + nursery_age_4
        - value[prefix + "working_parent_children_age_3"]
        - working_parent_age_4
    )


def test_dfe_extended_sum_refuses_the_suppressed_2024_member() -> None:
    root = _TEST_PATHS.repository
    feed = root / STABLE_UK_FACT_FEED_NAME
    if not feed.is_file():
        pytest.skip("pinned UK Chronicle consumer feed is not present")

    reference = next(
        reference
        for reference in load_country_spec("uk").target_references
        if reference.name == "dfe.funded_childcare.working_parent_children_2_to_4"
    )
    # Model year 2023 reads the January 2024 census, which has no working
    # parent "2 years" cell: restamping the row moves its observation period
    # with it (microcosm#1095 D5; the review of microcosm#1422).
    restamped = restamp_reference_period(reference, 2023)
    assert restamped.observation_period == "2024-01"
    facts = load_ledger_consumer_artifact(
        feed, keep_fact=selected_fact_filter(reference_fact_selectors(restamped))
    ).facts
    with pytest.raises(ValueError, match="expected 2 members.*resolved 1"):
        compile_ledger_target_references(facts, [restamped], country="uk")


def test_uk_target_references_bind_the_spi_net_property_amounts_unscaled() -> None:
    """The 13 SPI Table 3.7 net property-income amounts bind as published.

    microcosm#1106 retired the incumbent's x1.9 scaling: SPI net income from
    property is landlords' profit after allowable expenses and before
    residential finance costs, the concept ``property_income`` holds, so no
    value operation scales it. The only move is the declared uprating to the
    2025 calibration year.
    """

    target_id = "hmrc.spi.property_income.amount_by_total_income_band"
    contract = _load_uk_resource("uk_population_targets.json")
    resource = _load_uk_resource("target_references.json")
    references = [
        reference
        for reference in resource["target_references"]
        if reference["metadata"]["contract_target_id"] == target_id
    ]

    assert len(references) == 13
    assert all(
        reference["name"].startswith("hmrc/property_income_income_band_")
        for reference in references
    )
    assert {
        (
            reference["uprating_index"],
            reference["uprating_from_period"],
            reference["uprating_to_period"],
        )
        for reference in references
    } == {
        (
            # The band index the count rows' growth belongs with (microcosm#1145
            # review, María's ruling of 2026-10-11); dividends keep the flat index.
            "hmrc.itl_2026.total_income_growth_by_total_income_band",
            "2023",
            2025,
        )
    }
    assert target_id not in _value_operation_by_target_id(contract)
    membership = _load_uk_resource("target_reference_membership.json")
    assert membership["targets"][target_id]["status"] == "active"


def test_uk_target_references_do_not_emit_nan_uc_payment_bands() -> None:
    resource = _load_uk_resource("target_references.json")

    assert not [
        reference["name"]
        for reference in resource["target_references"]
        if "uc_payment_dist" in reference["name"] and "nan_to_nan" in reference["name"]
    ]


def test_uc_payment_fanout_excludes_source_only_unbounded_rows() -> None:
    assert _annual_uc_award_band_token("No payment") == ""
    assert _annual_uc_award_band_token("£1,500.01 or over") == ""
    assert _annual_uc_award_band_token("£2,500.01 or over") == ""


def test_ons_age_total_targets_pin_exact_age_dimension_set() -> None:
    references = {
        reference["name"]: reference
        for reference in _load_uk_resource("target_references.json")[
            "target_references"
        ]
    }

    assert references["ons.population.scotland_babies_under_1"]["ledger_selector"][
        "dimensions"
    ] == ["age"]
    assert references["ons.population.scotland_children_under_16"]["ledger_selector"][
        "dimensions"
    ] == ["age"]


def test_ons_single_year_age_references_pin_the_uk_and_england() -> None:
    """The single years 0 to 6 resolve at the UK and at England, one fact each.

    The UK rows take the default UK pin and England's rows the nation
    substring rule (their target ids name England), so each reads its own
    country row of the ONS estimate by single year of age (the childcare
    costing fixes, item 6; microcosm#1278).
    """

    pins = _geography_pins(_load_uk_resource("uk_population_targets.json"))
    references = {
        reference["name"]: reference
        for reference in _load_uk_resource("target_references.json")[
            "target_references"
        ]
    }
    for age in range(7):
        for target_id, geography_id in (
            (f"ons.population.age_{age}", "K02000001"),
            (f"ons.population.england_age_{age}", "E92000001"),
        ):
            assert pins[target_id] == {
                "geography_level": "country",
                "geography_id": geography_id,
            }
            reference = references[target_id]
            assert reference["ledger_selector"]["geography_id"] == geography_id
            assert reference["ledger_selector"]["dimension_values"] == {"age": [age]}
            assert reference["ledger_selector"]["dimensions"] == ["age"]
            assert reference["family"] == "ons_population"
            assert reference["entity"] == "person"
            assert reference["expected_member_count"] == 1


DFE_SINGLE_AGE_IDS = (
    "dfe.funded_childcare.working_parent_children_9_to_11_months",
    *(f"dfe.funded_childcare.working_parent_children_age_{age}" for age in (1, 2, 3)),
    "dfe.funded_childcare.universal_nursery_children_age_3",
)
DFE_SIGNED_OUT_AGE_4_IDS = (
    "dfe.funded_childcare.working_parent_children_age_4",
    "dfe.funded_childcare.universal_nursery_children_age_4",
    "dfe.funded_childcare.universal_reception_children_age_4",
)


def test_dfe_single_age_references_pin_england_at_the_january_2026_census() -> None:
    """The five DfE single-age rows resolve one England fact each.

    The ``dfe.`` prefix pins every DfE row to England (E92000001); each row
    selects one age cell of its census table at January 2026, its declared
    observation period, the spring term of model year 2025, so no uprating
    hold applies (microcosm#1095 D5). The age-4 cells are signed out, as the
    bound rows fix them, so they have no reference and no membership entry.
    """

    references = {
        reference["name"]: reference
        for reference in _load_uk_resource("target_references.json")[
            "target_references"
        ]
    }
    membership = _load_uk_resource("target_reference_membership.json")
    for target_id in DFE_SINGLE_AGE_IDS:
        reference = references[target_id]
        selector = reference["ledger_selector"]
        assert selector["geography_level"] == "country"
        assert selector["geography_id"] == "E92000001"
        assert reference["family"] == "dfe_funded_childcare"
        assert reference["entity"] == "person"
        assert reference["period"] == 2025
        assert reference["observation_period"] == "2026-01"
        assert "uprating_from_period" not in reference
        assert reference["metadata"]["observation_basis"] == "january_stock"
        assert membership["targets"][target_id]["status"] == "active"
        (candidate,) = membership["targets"][target_id]["candidates"]
        assert candidate["resolved_fact_period"] == "2026-01"
    for target_id in DFE_SIGNED_OUT_AGE_4_IDS:
        assert target_id not in references
        assert target_id not in membership["targets"]


UC_ELEMENT_TARGET_IDS = frozenset(
    {
        "dwp.uc.households_lcwra_element",
        "dwp.uc.households_carer_element",
        "dwp.uc.households_housing_element",
        "dwp.uc.households_housing_element_social_rented",
        "dwp.uc.households_housing_element_private_rented",
        "dwp.uc.households_childcare_element",
    }
)
#: Y4 of the November event-data plan: DWP's people on UC by age, every
#: regime (María's bands of 2026-11-08, so 16 to 17 is never shown alone).
UC_PEOPLE_BY_AGE_TARGET_IDS = frozenset(
    {
        "dwp.uc.people_aged_16_to_24",
        "dwp.uc.people_aged_16_to_21",
        "dwp.uc.people_aged_22_to_24",
    }
)
# B5 of the November event-data plan's PR3 (microcosm#1095): the bound age rows
# split into two conditionality groups, on the same months and operation.
UC_PEOPLE_BY_CONDITIONALITY_GROUP_TARGET_IDS = frozenset(
    {
        f"dwp.uc.people_aged_{ages}_{group}"
        for ages in ("16_to_21", "22_to_24")
        for group in ("no_work_requirements", "other_regimes")
    }
)
UC_OTHER_CONDITIONALITY_REGIMES = (
    "Searching for work",
    "Working - with requirements",
    "Working - no requirements",
    "Planning for work",
    "Preparing for work",
    "Unknown or missing regime",
)


def test_uc_composition_targets_pin_paid_cells_and_explicit_month_windows() -> None:
    contract = _load_uk_resource("uk_population_targets.json")
    targets = {target["target_id"]: target for target in contract["targets"]}
    sum_target_ids = _sum_target_ids(contract)
    operations = _value_operation_by_target_id(contract)
    # National rows only: the area rows' calendar-2025 windows (#1123) are
    # authored by the local generator.
    composition = {
        target_id: target
        for target_id, target in targets.items()
        if target["family"] == "dwp_universal_credit"
        and "dimension_values" in target["ledger_selector"]
        and set(target["geography_levels"]) <= {"country", "region"}
        # A fiscal-year DWP table, not a Stat-Xplore cube: checked below.
        and operations[target_id] != "calendar_year_window"
    }
    assert composition
    # DWP's young people with the UC health element (Table 28 of the Young
    # people and work interim report, PolicyEngine/chronicle#443): the
    # calendar-2025 window of two financial years, one measure per opening
    # year, with 2025-26 DWP's projection (part 3 of PolicyEngine/microcosm#1663).
    young_lcwra = "dwp.uc.people_aged_16_to_24_lcwra_element"
    assert {
        target_id
        for target_id, target in targets.items()
        if target["family"] == "dwp_universal_credit"
        and operations[target_id] == "calendar_year_window"
    } == {young_lcwra}
    young_selector = targets[young_lcwra]["ledger_selector"]
    assert young_selector["source_measure_id_by_opening_year"] == {
        "2024": "caseload_2024",
        "2025": "caseload_2025",
    }
    assert young_selector["dimension_values"] == {
        "age_band": "16_to_24",
        "health_and_disability_benefit": "uc_health_lcwra",
    }
    assert young_selector["geography_id"] == "K04000001"
    assert targets[young_lcwra]["assertion_policy"] == "allow_source_projection"
    assert young_lcwra not in sum_target_ids
    for target_id, target in composition.items():
        selector = target["ledger_selector"]
        pins = selector["dimension_values"]
        assert set(pins) <= set(selector["dimensions"])
        if target_id.startswith("dwp.uc.households_children_"):
            assert selector["dimensions"] == [
                "number_of_children",
                "payment_indicator",
                "child_entitlement",
            ]
            assert pins["payment_indicator"] == "Yes"
            assert pins["child_entitlement"] == "all"
            assert selector["source_measure_id"] == "total_benefit_units"
            assert operations[target_id] == "monthly_window_average"
            assert target["period_match_policy"] == "source_window"
        elif target_id == "dwp.uc.households" or target_id.startswith(
            ("dwp.uc.households_single_", "dwp.uc.households_couple_")
        ):
            assert selector["dimensions"] == [
                "family_type",
                "payment_indicator",
                "child_entitlement",
            ]
            assert pins["payment_indicator"] == "Yes"
            assert pins["child_entitlement"] == ["No", "Yes"]
            assert selector["source_measure_id"] == "benefit_units"
            assert operations[target_id] == "monthly_window_sum_average"
        elif target_id in UC_ELEMENT_TARGET_IDS:
            # #882 element rows: one paid-claim cell per month from the
            # chronicle#260 crosses (the childcare count is the ODS all-claims
            # series and carries no payment indicator), averaged over the
            # declared calendar-2025 window. The month list makes them sum
            # candidates like the ten broad rows; the declared operation
            # averages instead.
            if target_id != "dwp.uc.households_childcare_element":
                assert "payment_indicator" in selector["dimensions"]
                assert pins["payment_indicator"] == "Yes"
            assert selector["source_measure_id"] == "benefit_units"
            assert operations[target_id] == "monthly_window_average"
            assert target["period_match_policy"] == "source_window"
            assert target_id in sum_target_ids
            assert selector["period_value"] == [
                f"2025-{month:02d}" for month in range(1, 13)
            ]
            continue
        elif target_id in UC_PEOPLE_BY_AGE_TARGET_IDS:
            # People, not benefit units: the single years of age of every
            # regime, summed at the four quarterly points of 2025 and averaged.
            assert selector["dimensions"] == [
                "age_bands_and_single_year",
                "conditionality_regime",
            ]
            assert pins["conditionality_regime"] == "all"
            assert selector["source_measure_id"] == "people"
            assert operations[target_id] == "monthly_window_sum_average"
            assert target["period_match_policy"] == "source_window"
            assert target_id in sum_target_ids
            assert selector["period_value"] == [
                "2025-02",
                "2025-05",
                "2025-08",
                "2025-11",
            ]
            low, high = (
                int(age) for age in target_id.rsplit("_aged_", 1)[1].split("_to_")
            )
            # Chronicle's single years of age are integers, as the State
            # Pension rows by age read them.
            assert pins["age_bands_and_single_year"] == list(range(low, high + 1))
            continue
        elif target_id in UC_PEOPLE_BY_CONDITIONALITY_GROUP_TARGET_IDS:
            # B5: the age row's people in one of two conditionality groups;
            # DWP publishes no Great Britain cell of unknown regime at 16 or 17.
            low, _, high, group = target_id.removeprefix("dwp.uc.people_aged_").split(
                "_", 3
            )
            regimes = (
                ["No work requirements"]
                if group == "no_work_requirements"
                else list(UC_OTHER_CONDITIONALITY_REGIMES)
            )
            assert selector["dimensions"] == [
                "age_bands_and_single_year",
                "conditionality_regime",
            ]
            assert pins["conditionality_regime"] == (
                regimes[0] if len(regimes) == 1 else regimes
            )
            assert selector["source_measure_id"] == "people"
            assert operations[target_id] == "monthly_window_sum_average"
            assert target["period_match_policy"] == "source_window"
            assert target_id in sum_target_ids
            assert selector["period_value"] == [
                "2025-02",
                "2025-05",
                "2025-08",
                "2025-11",
            ]
            ages = range(int(low), int(high) + 1)
            assert pins["age_bands_and_single_year"] == list(ages)
            assert {
                (
                    operand["dimension_values"]["age_bands_and_single_year"],
                    operand["dimension_values"]["conditionality_regime"],
                )
                for operand in target["value_operands"]
            } == {
                (age, regime)
                for age in ages
                for regime in regimes
                if not (regime == "Unknown or missing regime" and age < 18)
            }
            continue
        else:
            # Merely naming a dimension set still does not request a sum.
            assert target_id not in sum_target_ids
            continue
        # The list of months makes these candidates for aggregation, but the
        # declared operation averages months rather than summing a year's stock.
        assert target_id in sum_target_ids
        assert selector["period_value"] == [
            f"2025-{month:02d}" for month in range(1, 13)
        ]


#: SLC's devolved repayments, one row per nation (microcosm#1095 R4).
DEVOLVED_SLC_REPAYMENT_IDS = (
    "slc.repayments.wales_total",
    "slc.repayments.scotland_total",
    "slc.repayments.northern_ireland_total",
)


def test_a_geography_the_selector_declares_wins_over_the_inferred_pin() -> None:
    """A wrong inferred pin reads as "no fact" (microcosm#1095 R8, R9)."""

    # The "slc." rule alone would pin Great Britain, where no devolved fact sits.
    declared = {
        "target_id": "slc.repayments.devolved_total",
        "geography_levels": ["country"],
        "ledger_selector": {"source_name": "slc", "geography_id": "W92000004"},
    }
    assert _geography_id_for_target(declared) == "W92000004"
    assert _geography_id_for_target({**declared, "ledger_selector": {}}) == (
        "K03000001"
    )

    # A one-by-one pin that disagrees with the selector is two declarations.
    clash = {
        "target_id": "obr.council_tax",
        "ledger_selector": {"source_name": "obr", "geography_id": "E92000001"},
    }
    with pytest.raises(ValueError, match="keep one declaration"):
        _geography_id_for_target(clash)


def test_prefix_geography_pins_carry_scotgov_and_england_scoped_slc_families() -> None:
    """Prefix pins carry the families the nation-substring rule cannot.

    Chronicle stamps Scottish Government facts S92000003, but the substring
    rule sees no "scotland" in "scotgov" or "scottish_child_payment" and used
    to pin the family to the UK, so it could never match. The SLC
    borrower-plan forecasts and the student-support publication are England
    publications (facts stamped E92000001) whose contract side is
    England-scoped too — the borrower bindings filter country == ENGLAND
    explicitly and the support model variables are England-gated by
    construction — while the GB default pin could never match.
    SLC's devolved repayments are one row per nation, each declaring its
    nation's geography in its selector (microcosm#1095 R4). The dwp.pip
    claimant counts of FOI2025/24990 are no targets: they are England-and-Wales
    diagnostics on obr.pip, pinned K04000001 in their own declarations
    (microcosm#1095). DWP's PIP cases (P3 of the November event-data plan) are
    held-out rows per country and English region, each declaring its own
    geography in its selector.
    """
    contract = _load_uk_resource("uk_population_targets.json")
    pins = _geography_pins(contract)
    scotgov_ids = {
        str(target["target_id"])
        for target in contract["targets"]
        if str(target["target_id"]).startswith("scotgov.")
        and set(target.get("geography_levels") or ()) <= {"country", "region"}
    }
    assert scotgov_ids == {
        f"scotgov.council_tax_stock.band_{band}" for band in "abcdefgh"
    } | {
        "scotgov.council_tax_stock.total",
        "scotgov.scottish_child_payment_spending",
        "scotgov.bus.passenger_revenue",
        "scotgov.bus.government_support",
        "scotgov.adp.caseload_scotland",
        "scotgov.carer_support_payment.in_payment_scotland",
    }
    # The council-area cells of the same publication are local-authority
    # targets (microcosm#929) and take their geography from the roster.
    assert {
        str(target["target_id"])
        for target in contract["targets"]
        if str(target["target_id"]).startswith("scotgov.council_tax_stock.by_area.")
    } == {f"scotgov.council_tax_stock.by_area.band_{band}" for band in "abcdefgh"}
    assert {pins[target_id]["geography_id"] for target_id in scotgov_ids} == {
        "S92000003"
    }

    england_slc_ids = {
        str(target["target_id"])
        for target in contract["targets"]
        if str(target["target_id"]).startswith(("slc.borrowers.", "slc.support."))
    }
    assert len(england_slc_ids) == 10
    assert {pins[target_id]["geography_id"] for target_id in england_slc_ids} == {
        "E92000001"
    }
    assert {
        target_id: pins[target_id]["geography_id"]
        for target_id in DEVOLVED_SLC_REPAYMENT_IDS
    } == {
        "slc.repayments.wales_total": "W92000004",
        "slc.repayments.scotland_total": "S92000003",
        "slc.repayments.northern_ireland_total": "N92000002",
    }
    regions = {
        "north_east": "E12000001",
        "north_west": "E12000002",
        "yorkshire": "E12000003",
        "east_midlands": "E12000004",
        "west_midlands": "E12000005",
        "east_of_england": "E12000006",
        "london": "E12000007",
        "south_east": "E12000008",
        "south_west": "E12000009",
    }
    nations = {"england": "E92000001", "wales": "W92000004"}

    def pip_area(target_id: str) -> str:
        rest = target_id.removeprefix("dwp.pip.cases_")
        area = next(
            name
            for name in sorted({**regions, **nations}, key=len, reverse=True)
            if rest == name or rest.startswith(f"{name}_")
        )
        return {**regions, **nations}[area]

    pip_ids = {target_id for target_id in pins if target_id.startswith("dwp.pip.")}
    # P3's 94 rows and B2's five broad England bands (microcosm#1095 PR3), and
    # England's 16 to 24 cases at each component's enhanced rate
    # (PolicyEngine/microcosm#1663).
    assert len(pip_ids) == 101
    assert all(target_id.startswith("dwp.pip.cases_") for target_id in pip_ids)
    assert {target_id: pins[target_id]["geography_id"] for target_id in pip_ids} == {
        target_id: pip_area(target_id) for target_id in pip_ids
    }

    def haystack(target: dict) -> str:
        selector = target.get("ledger_selector") or {}
        return " ".join(
            (
                str(target["target_id"]).lower(),
                str(selector.get("source_concept", "")).lower(),
                str(selector.get("source_measure_id", "")).lower(),
            )
        )

    # An exact-id pin overrides the substring rule: OBR's council tax row
    # sums England, Scotland and Wales and carries Chronicle's UK stamp
    # (microcosm#1095).
    substring_scotland = {
        str(target["target_id"])
        for target in contract["targets"]
        if "scotland" in haystack(target)
        and "northern" not in haystack(target)
        and "domestic_rates" not in haystack(target)
        and str(target["target_id"]) not in TARGET_ID_GEOGRAPHY_PINS
    }
    # The by_area council-tax cells carry the same prefix pin, but they sit on
    # the local surface, where the roster (not the pin) fixes the geography.
    national_target_ids = {
        str(target["target_id"])
        for target in contract["targets"]
        if set(target.get("geography_levels") or ()) <= {"country", "region"}
    }
    scotland_pinned = {
        target_id
        for target_id, pin in pins.items()
        if pin["geography_id"] == "S92000003" and target_id in national_target_ids
    }
    # HMRC's Scottish income tax outturn rows name Scotland in neither the id
    # nor the concept; their selectors declare S92000003, which wins over every
    # inferred pin (microcosm#1095 R8; S4 of the November event-data plan).
    declared_scotland = {
        "hmrc.scottish_income_tax.nsnd_outturn",
        "hmrc.scottish_income_tax.nsnd_taxpayers",
    }
    targets_by_id = {str(target["target_id"]): target for target in contract["targets"]}
    assert all(
        targets_by_id[target_id]["ledger_selector"]["geography_id"] == "S92000003"
        for target_id in declared_scotland
    )
    assert scotland_pinned == scotgov_ids | substring_scotland | declared_scotland

    membership = _load_uk_resource("target_reference_membership.json")
    for target_id in sorted(scotgov_ids):
        assert membership["geography_pins"][target_id]["geography_id"] == "S92000003"
        assert membership["targets"][target_id]["status"] == "active"
    for target_id in sorted(england_slc_ids):
        assert membership["geography_pins"][target_id]["geography_id"] == "E92000001"
        assert membership["targets"][target_id]["status"] == "active"
    for target_id in DEVOLVED_SLC_REPAYMENT_IDS:
        assert membership["targets"][target_id]["status"] == "active"
    for target_id in sorted(declared_scotland):
        assert membership["geography_pins"][target_id]["geography_id"] == "S92000003"
        assert membership["targets"][target_id]["status"] == "active"
    # P3's held-out PIP rows: every one active, on the geography its id names.
    membership_pip = {
        target_id
        for target_id in membership["targets"]
        if target_id.startswith("dwp.pip.")
    }
    assert membership_pip == pip_ids
    for target_id in sorted(membership_pip):
        assert membership["targets"][target_id]["status"] == "active"
        assert membership["geography_pins"][target_id]["geography_id"] == pip_area(
            target_id
        )


#: microcosm#1095 D3, María's ruling of 2026-10-29.
SCOTLAND_THREE_PLUS_RATIONALE = (
    "Kept out: Chronicle's Scotland household-composition cut counts "
    "couple households only, so binding it would fix part of the group and "
    "leave lone parents free, and the current selector reaches person-level "
    "ONS mid-year population age rows, not households with three or more "
    "children (María's ruling of 2026-10-29, microcosm#1095 D3)."
)


def test_uk_target_reference_membership_report_is_packaged() -> None:
    membership = _load_uk_resource("target_reference_membership.json")

    assert membership["target_period"] == 2025
    assert membership["active_reference_count"] == ACTIVE_REFERENCE_COUNT
    # obr.domestic_rates compiles once pinned to the UK (microcosm#1095), and
    # so do the three OBR council tax nation rows (D14e) and SLC's nation
    # repayment rows (R4), so no row is left without a fact.
    assert membership["status_counts"] == {
        "active": ACTIVE_REFERENCE_COUNT,
        "signed_excluded": 37,
    }
    assert membership["genuine_sum_residue"]
    assert membership["uprating_holds"]
    outcomes = membership["fanout_family_outcomes"]
    (cgt_outcome,) = [entry for entry in outcomes if entry["family"] == "hmrc_cgt"]
    # 24 age-band rows, 24 region-tier cells, 24 size-of-gain rows
    # (microcosm#725, #467), 16 Table 4.1 BADR/IR band rows and 12 Table 3
    # taxable-income margin rows (microcosm#1014).
    assert cgt_outcome["status"] == "active_with_row_level_signed_exclusions"
    assert cgt_outcome["active_reference_count"] == 102
    assert "scaled_by_ratio" in cgt_outcome["signed_rationale"]
    assert [entry for entry in outcomes if entry["family"] != "hmrc_cgt"] == [
        {
            "family": "hmrc_spi",
            "status": "active_strict_band_pins",
            "active_reference_count": 219,
            "signed_rationale": (
                "SPI income-band targets fan out by strict total-income-band "
                "dimension pins, and SPI Table 3.10's by self-employment band, "
                "its bands outside GBP 1 to GBP 10,000 signed out row by row "
                "(microcosm#1418). The 13 property-income amount rows bind the "
                "SPI Table 3.7 net concept unscaled: landlords' profit after "
                "allowable expenses and before residential finance costs, "
                "which is what policyengine-uk's property_income means. The "
                "incumbent's x1.9 scaling (uk-data#311, uk-data#230) set the "
                "Property Rental Income Statistics' receipts before expenses "
                "against this net amount, so it is retired; the receipts are "
                "constructed on property_rental_income by the "
                "property_components stage and PRIS stays a diagnostic "
                "(microcosm#1106, María's rulings of 2026-10-05 and "
                "2026-10-08)."
            ),
        },
        {
            "family": "hmrc_itl",
            "status": "active_calendar_year_window_anchors",
            "active_reference_count": 33,
            "signed_rationale": (
                "The three HMRC Income Tax liabilities statistics targets "
                "(Income Tax payers, total income and Income Tax liabilities "
                "by eleven total-income bands, Table 2.5, July 2026) fan out "
                "by strict total-income-band pins and bind at the calendar-"
                "2025 window of HMRC's 2024-25 and 2025-26 source projections "
                "(three twelfths and nine twelfths; PolicyEngine/chronicle#280 lane, "
                "María's ruling of 2026-09-22). They are the calibration-year "
                "anchors the SPI component bands lack; the OBR fiscal-year "
                "receipts row stays bound beside them."
            ),
        },
        {
            "family": "hmrc_itl_marginal_rate",
            "status": "active_region_tier_calendar_year_window",
            "active_reference_count": 24,
            "signed_rationale": (
                "The two HMRC Income Tax liabilities statistics targets for "
                "higher and additional rate Income Tax payers (Table 2.2, July "
                "2026) fan out over the twelve-area region tier (microcosm#905) "
                "and bind at the calendar-2025 window of HMRC's 2024-25 and "
                "2025-26 projections, measured on the engine's tax_band. Each "
                "region or nation row controls its higher rate area cells "
                "(microcosm#1123)."
            ),
        },
        {
            "family": "hmrc_itl_age",
            "status": "active_region_tier_calendar_year_window",
            "active_reference_count": 24,
            "signed_rationale": (
                "The two HMRC Income Tax liabilities statistics targets for "
                "Income Tax payers of State Pension age and aged 65 and over "
                "(Table 2.2, July 2026) fan out over the twelve-area region "
                "tier (microcosm#905) and bind at the calendar-2025 window of "
                "HMRC's 2024-25 and 2025-26 projections. Table 2.2 counts "
                "residents of a nation or region, as the frame does; Table "
                "2.1's United Kingdom row, which adds taxpayers abroad or of "
                "unknown region, opens the SPI State Pension rows' uprating "
                "instead of binding (microcosm#1069)."
            ),
        },
        {
            "family": "hmrc_spi_region",
            "status": "active_region_tier_fanout_uprated",
            "active_reference_count": 360,
            "signed_rationale": (
                "The thirty SPI 2023-24 Table 3.11 targets (Income Tax payers, "
                "total income and Income Tax liabilities by ten regional "
                "total-income bands) fan out over the twelve-area region tier "
                "(microcosm#905), one reference per area scoped by the "
                "household-region predicate, each row moved to the calendar-"
                "2025 calibration period by HMRC's own projected growth for "
                "the measure in the Table 2.5 band(s) the regional band spans "
                "(Income Tax liabilities statistics, July 2026; PolicyEngine/chronicle#280 "
                "lane). The publisher's regional bands stop at 200,000 and "
                "over, so that row takes the window over the 200k-500k, "
                "500k-1m, 1m-2m and 2m+ bands together."
            ),
        },
        {
            "family": "dwp_universal_credit",
            "status": "active_with_unmapped_vintage_residue_skipped",
            "active_reference_count": 100,
            "skipped_unmapped_fact_count": 8,
            "signed_rationale": (
                "UC payment-distribution targets fan out over family_type and "
                "monthly_award_amount_bands into incumbent-compatible "
                "annual-payment rows. The source-only 'No payment' and "
                "top-coded 'or over' facts are left out, and the skipped count "
                "is the generator's own (microcosm#1095); no active reference "
                "may use the legacy nan_to_nan band name."
            ),
        },
        {
            "family": "council_tax_stock",
            "status": "active_declared_rows",
            "active_reference_count": 101,
            "signed_rationale": (
                "MHCLG council taxbase (England), Welsh Government CT1 "
                "(Wales) and Scottish Government CTAXBASE (Scotland) "
                "council-tax stock bands are declared as explicit target rows "
                "per band plus total (England and Scotland A-H, Wales A-I). "
                "The Welsh and Scottish rows resolve with their country-level "
                "geography and band pin; the English rows fan out over the "
                "nine English regions of the region tier (microcosm#905), each "
                "cell composed as the linear combination of the billing-"
                "authority facts the crosswalk places in that region "
                "(microcosm#929). England's single adult discount is one "
                "national row, MHCLG Council Taxbase line 8 for all bands "
                "(microcosm#953)."
            ),
        },
        {
            "family": "ons_population",
            "status": "active_region_tier_fanout",
            "active_reference_count": 108,
            "signed_rationale": (
                "The nine ONS population-by-age-band targets fan out over the "
                "twelve-area region tier (nine English regions at Chronicle's "
                "region level, Wales, Scotland and Northern Ireland at country "
                "level), one reference per area, each scoped on the spine by "
                "a household-region predicate and placed at the region grain "
                "of the cross-grain rule (microcosm#905). The former single "
                "UK-wide row per band is retired: the tier sums to it within "
                "the same publication."
            ),
        },
        {
            "family": "high_value_homes",
            "status": "active_england_and_wales_region_tier_local_line_only",
            # Three thresholds over the nine English regions and Wales, less
            # the North East and Wales rows over £2m, signed out below the
            # small-cell floor (microcosm#1301).
            "active_reference_count": 28,
            "signed_rationale": (
                "The three high-value homes region targets (owner-occupied "
                "homes over £1m, £1.5m and £2m at April-2026 prices) fan out "
                "over the England-and-Wales part of the region tier, the nine "
                "English regions and Wales (area_scope: Price Paid covers "
                "neither Scotland nor Northern Ireland), and select the "
                "Microcosm-derived stock the constituency and local-authority "
                "cells bind, merged beside the feed from "
                "uk/high_value_home_stock_facts.json (microcosm#1240). Each row "
                "is the cross-grain control for its area cells. They bind on "
                "the local line only (calibration_lines): the national line "
                "and the release-cut certifier drop them after the compile "
                "(microcosm#1301). Since microcosm#1095 the national spine "
                "reads main_residence_value off the regions' Land Registry "
                "knots too, but binding the rows there would move the "
                "national registry and solve while the knots' tails still "
                "place more homes in the top bands than the derived stock "
                "(microcosm#1112)."
            ),
        },
        {
            "family": "dwp_state_pension",
            "status": "active_english_region_and_amount_band_fanout",
            # 18 English-region cells and 19 weekly amount bands: the empty new
            # State Pension £40-£60 band is signed out (microcosm#1069).
            "active_reference_count": 37,
            "signed_rationale": (
                "The State Pension recipients by type fan out over the nine "
                "English regions (Scotland and Wales are their own rows, since "
                "DWP publishes no Northern Ireland cell for a twelve-area tier) "
                "and over DWP's weekly amount bands, whose 'all' margin is a "
                "total row the detail measure pin leaves out; the empty new "
                "State Pension £40-£60 band is signed out (microcosm#1069)."
            ),
        },
    ]
    rationales = membership["signed_exclusion_rationales"]
    cgt_rows = [entry for entry in rationales if entry["family"] == "hmrc_cgt"]
    assert [(entry["target_id"], entry["row"]) for entry in cgt_rows] == [
        (
            "hmrc.cgt.badr_ir_qualifying_gains_by_band",
            "hmrc.cgt.badr_ir_qualifying_gains_by_band.individuals_total",
        ),
        (
            "hmrc.cgt.badr_ir_taxpayers_by_band",
            "hmrc.cgt.badr_ir_taxpayers_by_band.individuals_total",
        ),
        ("hmrc.cgt.gains_by_age_band", "hmrc.cgt.gains_by_age_band.age_0_to_15"),
        ("hmrc.cgt.gains_by_gain_band", "hmrc/capital_gains_band_0"),
        ("hmrc.cgt.tax_by_age_band", "hmrc.cgt.tax_by_age_band.age_0_to_15"),
        (
            "hmrc.cgt.taxpayers_by_age_band",
            "hmrc.cgt.taxpayers_by_age_band.age_0_to_15",
        ),
        ("hmrc.cgt.taxpayers_by_gain_band", "hmrc/cgt_taxpayers_band_0"),
    ]
    assert all(entry["status"] == "signed_excluded" for entry in cgt_rows)
    pension_rows = [
        entry for entry in rationales if entry["family"] == "dwp_state_pension"
    ]
    assert [(entry["target_id"], entry["row"]) for entry in pension_rows] == [
        (
            "dwp.state_pension.recipients_new_by_weekly_amount",
            "dwp.state_pension.recipients_new_by_weekly_amount."
            "40_00_to_under_60_00__new_state_pension",
        )
    ]
    assert "no record on the frame" in pension_rows[0]["signed_rationale"]
    assert [
        entry
        for entry in rationales
        if entry["family"] not in {"hmrc_cgt", "dwp_state_pension"}
    ] == [
        {
            "family": "ons_population",
            "target_id": "ons.population.scotland_households_3plus_children",
            "status": "signed_excluded",
            "signed_rationale": SCOTLAND_THREE_PLUS_RATIONALE,
        },
    ]
    assert membership["multi_fact_rationales"] == []


def test_uk_fixture_b_signed_differences_carry_ruled_rationales() -> None:
    differences = {
        row["name"]: row
        for row in _load_uk_resource(
            "ledger_compile_parity_incumbent_2025_signed_differences.json"
        )["differences"]
    }

    expected = {
        "hmrc.cgt.gains_total": ("calibration_drift", 119_258_000_000),
        "hmrc.cgt.taxpayers_total": ("calibration_drift", 551_000),
        "hmrc.cgt.liability_total": ("ledger_only", 22_503_000_000),
        "obr.capital_gains_tax": ("fixture_only", None),
    }
    for name, (kind, value) in expected.items():
        assert differences[name]["kind"] == kind
        assert differences[name].get("ledger_value") == value
        assert "FY2024-25" in differences[name]["reason"]
    assert "individuals-only" in differences["hmrc.cgt.gains_total"]["reason"]
    assert (
        "historical forecast/uprated" in differences["hmrc.cgt.gains_total"]["reason"]
    )
    assert differences["obr.capital_gains_tax"]["fixture_value"] == 21_801_546_197.09165
    council_tax = differences["obr.council_tax"]
    assert council_tax["kind"] == "calibration_drift"
    assert "row 15" in council_tax["reason"] and "row 19" in council_tax["reason"]
    national_insurance = differences["obr.ni"]
    assert national_insurance["kind"] == "fixture_only"
    assert "diagnostic provenance on obr.ni_employee" in national_insurance["reason"]
    for rate in ("standard", "enhanced"):
        caseload = differences[f"dwp.pip.daily_living_{rate}_claimants"]
        assert caseload["kind"] == "fixture_only"
        assert "diagnostic provenance on obr.pip" in caseload["reason"]
    five_or_more = differences["dwp.uc.households_children_5_or_more"]
    assert five_or_more["kind"] == "fixture_only"
    assert (
        "diagnostic provenance on dwp.uc.two_child_limit.households_5_children"
        in five_or_more["reason"]
    )
    assert "single-age-90 share" in differences["ons.population.female_85_89"]["reason"]
    assert "single-age-90 share" in differences["ons.population.male_85_89"]["reason"]
    assert (
        "ages 91+ unconstrained"
        in differences["ons.population.female_90_plus"]["reason"]
    )
    assert (
        "ages 91+ unconstrained" in differences["ons.population.male_90_plus"]["reason"]
    )


def test_uk_target_references_compile_from_real_staged_feed_rows() -> None:
    spec = load_country_spec("uk")
    references = [
        reference
        for reference in spec.target_references
        if reference.name in FIXTURE_REFERENCE_NAMES
    ]

    registry = compile_ledger_target_references(
        [
            json.loads(line)
            for line in FIXTURE_FEED_ROWS.read_text().splitlines()
            if line.strip()
        ],
        references,
        country="uk",
    )

    targets = {target.name: target for target in registry.specs}
    assert set(targets) == FIXTURE_REFERENCE_NAMES

    income_tax = targets["obr.income_tax"]
    # The calendar-2025 window of the FY2024-25 outturn in March 2026's EFO
    # (305.905bn) and the FY2025-26 outturn in October 2026's (329.338bn):
    # three twelfths and nine twelfths (PolicyEngine/chronicle#397).
    assert income_tax.value == pytest.approx(
        0.25 * 305_905_000_000 + 0.75 * 329_338_000_000
    )
    assert income_tax.period == 2025
    assert income_tax.metadata["ledger_assertion"] == "observation"
    assert income_tax.metadata["ledger_assertion_policy"] == ("allow_source_projection")

    tcl_households = targets["dwp.uc.two_child_limit.households_affected"]
    assert tcl_households.value == 469_780
    assert tcl_households.metadata["ledger_fact_period"] == "2025-04"

    # The staged rows predate mid-2025; the committed reference carries no
    # hold stamp since the pinned feed resolves it at 2025 (microcosm#1123).
    population = targets["ons.population.uk_total"]
    assert population.value == 69_281_437
    assert population.metadata["ledger_value_operation"] == "sum"
    assert "uprating_from_period" not in population.metadata

    spi_band = targets["hmrc/employment_income_income_band_12_570_to_15_000"]
    assert spi_band.value == 16_900_000_000
    assert (
        spi_band.metadata["contract_target_id"]
        == "hmrc.spi.employment_income.amount_by_total_income_band"
    )

    # The calendar-2025 window of SLC's full-time and part-time Plan 2 net
    # repayments, FY2024-25 and FY2025-26 (microcosm#1095 R7).
    slc_plan_2 = targets["slc.repayments.england_plan_2"]
    assert slc_plan_2.value == pytest.approx(
        0.25 * (2_683_104_312.0299997 + 95_149_049.60999998)
        + 0.75 * (3_128_518_409.2699995 + 105_861_504.03)
    )
    assert slc_plan_2.metadata["ledger_member_fact_count"] == "4"
    assert slc_plan_2.metadata["ledger_calendar_year_window_series"] == "2"

    assert targets["hmrc.cgt.gains_total"].value == 119_258_000_000
    assert targets["hmrc.cgt.taxpayers_total"].value == 551_000
    assert targets["hmrc.cgt.gains_total"].metadata["ledger_fact_period"] == "2024"

    caseload = targets["dwp.uc.households"]
    assert caseload.value == 6_197_311
    assert caseload.metadata["ledger_member_fact_count"] == "120"
    assert caseload.metadata["ledger_value_operation"] == "monthly_window_sum_average"
    assert caseload.metadata["ledger_source_month_count"] == "12"
    assert caseload.metadata["ledger_source_cell_count_per_month"] == "10"

    family_type = targets["dwp.uc.households_single_no_children"]
    assert family_type.value == pytest.approx(2_990_070.1666666665)
    assert family_type.metadata["ledger_member_fact_count"] == "24"
    assert (
        family_type.metadata["ledger_value_operation"] == "monthly_window_sum_average"
    )
    assert family_type.metadata["ledger_source_month_count"] == "12"
    assert family_type.metadata["ledger_source_cell_count_per_month"] == "2"


def test_paid_child_count_windows_remove_only_their_uprating_holds() -> None:
    """A complete 2025 mean needs no December-to-annual hold (#891 review)."""
    membership = _load_uk_resource("target_reference_membership.json")
    holds = {row["name"]: row for row in membership["uprating_holds"]}
    # The five-or-more count is a diagnostic since microcosm#1095.
    assert "dwp.uc.households_children_5_or_more" not in membership["targets"]
    for children in ("1", "2", "3", "4"):
        name = f"dwp.uc.households_children_{children}"
        assert name not in holds
        candidates = membership["targets"][name]["candidates"]
        assert len(candidates) == 1
        assert candidates[0]["status"] == "active"
        assert candidates[0]["matched_fact_count_in_source_window"] == 12
    # A genuinely older stock observation retains its independent hold.
    # (The ISC census of 16 January 2025, an in-year snapshot since #1123.)
    assert holds["isc.private_school_students"] == {
        "name": "isc.private_school_students",
        "from": "2025-01",
        "to": "2025",
    }


def test_uk_generator_averages_paid_monthly_sums_and_preserves_other_uc_operations() -> (
    None
):
    contract = _load_uk_resource("uk_population_targets.json")
    operations = _value_operation_by_target_id(contract)
    monthly_sum_ids = (
        {
            "dwp.uc.households",
            "dwp.uc.households_single_no_children",
            "dwp.uc.households_single_with_children",
            "dwp.uc.households_couple_no_children",
            "dwp.uc.households_couple_with_children",
        }
        | UC_PEOPLE_BY_AGE_TARGET_IDS
        | UC_PEOPLE_BY_CONDITIONALITY_GROUP_TARGET_IDS
    )
    monthly_average_ids = {
        f"dwp.uc.households_children_{children}" for children in ("1", "2", "3", "4")
    } | {
        # #882 element rows: paid-claim crosses on declared month windows.
        "dwp.uc.households_lcwra_element",
        "dwp.uc.households_carer_element",
        "dwp.uc.households_housing_element",
        "dwp.uc.households_housing_element_social_rented",
        "dwp.uc.households_housing_element_private_rented",
        "dwp.uc.households_childcare_element",
        "dwp.uc.households_with_deduction",
    }
    uc_target_ids = {
        target["target_id"]
        for target in contract["targets"]
        if target["family"] == "dwp_universal_credit"
        and set(target["geography_levels"]) <= {"country", "region"}
    }
    assert monthly_sum_ids < uc_target_ids
    assert {
        target_id
        for target_id in uc_target_ids
        if operations[target_id] == "monthly_window_sum_average"
    } == monthly_sum_ids
    assert {
        target_id
        for target_id in uc_target_ids
        if operations[target_id] == "monthly_window_average"
    } == monthly_average_ids
    # DWP's young people with the UC health element (Table 28): a fiscal-year
    # window the generator keeps (part 3 of PolicyEngine/microcosm#1663).
    calendar_window_ids = {"dwp.uc.people_aged_16_to_24_lcwra_element"}
    assert {
        target_id
        for target_id in uc_target_ids
        if operations[target_id] == "calendar_year_window"
    } == calendar_window_ids
    assert all(
        operations[target_id] == "calendar_year_average"
        for target_id in uc_target_ids
        - monthly_sum_ids
        - monthly_average_ids
        - calendar_window_ids
    )
    facts = _fixture_feed_rows()
    # Author the UC family alone: the fixture feed carries a 2023 SPI row whose
    # reference now declares an engine-index uprating, and the country's
    # appliers need the engine this test does not require.
    uc_contract = {
        **contract,
        "targets": [
            target
            for target in contract["targets"]
            if target["family"] == "dwp_universal_credit"
        ],
    }
    authored = author_target_references(
        uc_contract,
        facts,
        TargetReferenceAuthoringConfig(
            target_period=2025,
            geography_pins=_geography_pins(uc_contract),
            value_operation_by_target_id=operations,
            reference_metadata_by_target_id=_reference_metadata(uc_contract),
            binding_vocabulary=POLICYENGINE_BINDING_KEYS,
            source_fact_feed="uk_target_reference_feed_rows.jsonl",
        ),
    )
    references = {reference["name"]: reference for reference in authored.references}
    uc_reference = references["dwp.uc.households"]
    assert uc_reference["value_operation"] == "monthly_window_sum_average"
    assert uc_reference["period_match_policy"] == "source_window"
    assert len(uc_reference["value_operands"]) == 10
    assert (
        authored.membership_report["targets"]["dwp.uc.households"]["status"] == "active"
    )
    registry = compile_ledger_target_references(
        facts, [LedgerTargetReference(**uc_reference)], country="uk"
    )
    # Public DWP detail cells sum to 74,367,732 across the twelve months;
    # the reference is a mean monthly stock, including unknown family type.
    assert registry.specs[0].value == 74_367_732 / 12


def test_paid_uc_public_fixture_preserves_complete_source_cells_including_zeros() -> (
    None
):
    # Exact Chronicle ec7169b5 producer rows for the public Stat-Xplore response.
    source_sha256 = "f4fb46fefd66a20b8d6d12c051a224743b6754fee53e1cee0be5ead4d34de550"
    rows = [
        row
        for row in _fixture_feed_rows()
        if row["source"]["source_sha256"] == source_sha256
    ]
    assert len(rows) == 120
    assert {row["layout"]["table_record_kind"] for row in rows} == {"detail"}
    assert {row["dimensions"]["payment_indicator"] for row in rows} == {"Yes"}
    assert {row["period"]["value"] for row in rows} == {
        f"2025-{month:02d}" for month in range(1, 13)
    }
    assert (
        len(
            {
                (
                    row["period"]["value"],
                    row["dimensions"]["family_type"],
                    row["dimensions"]["child_entitlement"],
                )
                for row in rows
            }
        )
        == 120
    )
    assert sum(row["value"] for row in rows) == 74_367_732
    missing_zero = next(
        row
        for row in rows
        if row["dimensions"]["family_type"] == "Single, no children"
        and row["dimensions"]["child_entitlement"] == "Yes"
    )
    assert missing_zero["value"] == 0
    reference = next(
        reference
        for reference in load_country_spec("uk").target_references
        if reference.name == "dwp.uc.households_single_no_children"
    )
    incomplete = [
        row
        for row in _fixture_feed_rows()
        if row["aggregate_fact_key"] != missing_zero["aggregate_fact_key"]
    ]
    with pytest.raises(
        ValueError, match="requires exactly 24 selected facts.*resolved 23"
    ):
        compile_ledger_target_references(incomplete, [reference], country="uk")


def test_uk_target_references_constrain_a_frame_with_prepared_columns() -> None:
    """The full active subset compiles into constraint rows, end to end.

    Measures name prepared columns (the US prepared-indicator-column doctrine):
    the microcosm#622 materializer owns building them from the contract
    bindings, so this test hand-prepares one column per measure on the
    reference's entity table and proves the compiled registry constrains a
    household-weighted frame with zero skipped targets and exact row
    aggregates.
    """

    spec = load_country_spec("uk")
    references = [
        reference
        for reference in spec.target_references
        if reference.name in FIXTURE_REFERENCE_NAMES
    ]
    feed_rows = [
        json.loads(line)
        for line in FIXTURE_FEED_ROWS.read_text().splitlines()
        if line.strip()
    ]

    registry = compile_ledger_target_references(feed_rows, references, country="uk")
    assert len(registry.specs) == len(FIXTURE_REFERENCE_NAMES)

    n_households = 3
    weights = np.array([10.0, 20.0, 30.0])
    household_columns: dict[str, np.ndarray] = {}
    benunit_columns: dict[str, np.ndarray] = {}
    person_columns: dict[str, np.ndarray] = {}
    expected_aggregates: dict[str, float] = {}
    for index, compiled in enumerate(registry.specs):
        column = np.array([index + 1.0, 2.0 * (index + 1.0), 0.0])
        columns = {
            "person": person_columns,
            "benunit": benunit_columns,
            "household": household_columns,
        }[compiled.entity]
        columns[compiled.measure] = column
        expected_aggregates[f"{compiled.name}@{compiled.period}"] = float(
            (column * weights).sum()
        )

    household_ids = np.arange(n_households, dtype="int64")
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": household_ids,
                    "person_household_id": household_ids,
                    "person_benunit_id": household_ids,
                    **person_columns,
                }
            ),
            "benunit": pd.DataFrame({"benunit_id": household_ids, **benunit_columns}),
            "household": pd.DataFrame(
                {"household_id": household_ids, **household_columns}
            ),
        },
        EntitySchema(group_entities=("household", "benunit")),
        {"household": Weights(values=weights, kind=WeightKind.DESIGN)},
    )

    problem = build_constraint_matrix(frame, registry.to_target_set())

    assert problem.skipped == ()
    assert len(problem.names) == len(FIXTURE_REFERENCE_NAMES)
    achieved = problem.matrix @ problem.initial_weights.values
    for name, estimate in zip(problem.names, achieved, strict=True):
        assert estimate == expected_aggregates[name], name
    fact_values_by_name = {
        f"{compiled.name}@{compiled.period}": compiled.value
        for compiled in registry.specs
    }
    for name, target_value in zip(problem.names, problem.target_vector, strict=True):
        assert target_value == fact_values_by_name[name], name


def _real_uk_consumer_fact_rows() -> list[dict]:
    """Public rows copied from .codex-work/consumer_facts_uk.jsonl."""

    return [
        {
            "aggregate_fact_key": "ledger.aggregate_fact.v2:a36696207826083b6dd7e878",
            "aggregation": {"method": "sum"},
            "assertion": "observation",
            "concept_alignment": {
                "authority": "isc",
                "canonical_concept": "isc.pupils_at_member_schools",
                "relation": "source_label",
                "source_concept": "isc.pupils_at_member_schools",
            },
            "dimension_set_key": "ledger.dimension_set.v2:798fe9e6b99defdb40a97be3",
            "dimensions": {"school_membership": "isc"},
            "entity": {"name": "person", "role": "private_school_pupil"},
            "geography": {
                "id": "K02000001",
                "level": "country",
                "vintage": "current",
            },
            "layout": {
                "groupby_dimension": "isc.census_line",
                "groupby_value_id": "pupils_at_isc_schools",
                "measure_id": "pupils",
                "record_set_id": "isc.census_2023.pupils",
            },
            "legacy_fact_key": "ledger.fact.v1:6862b35fc66e993fd1b3a496",
            "lineage": {
                "source_record_id": (
                    "isc.census_2023.pupils.pupils_at_isc_schools.pupils"
                )
            },
            "observed_measure": {
                "source_concept": "isc.pupils_at_member_schools",
                "source_measure_id": "pupils",
                "source_name": "isc",
                "source_table": "ISC annual Census 2023",
                "unit": "count",
            },
            "period": {"type": "month", "value": "2023-01"},
            "semantic_fact_key": "ledger.semantic_fact.v2:dcdb6fab7a97e0d16f5332a0",
            "source": {
                "source_file": "isc_census_2023_final.pdf",
                "source_name": "isc",
                "source_table": "ISC annual Census 2023",
                "url": "https://www.isc.co.uk/media/9316/isc_census_2023_final.pdf",
                "vintage": "census_2023",
            },
            "universe_constraint_set_key": (
                "ledger.universe_constraint_set.v2:6128dc3fab81d86b2f1e7d92"
            ),
            "universe_constraints": {"domain": "independent_school_education"},
            "value": 554_243,
            "value_type": "integer",
        },
        {
            "aggregate_fact_key": "ledger.aggregate_fact.v2:2d8306be080946696b35e1ee",
            "aggregation": {"method": "sum"},
            "assertion": "observation",
            "concept_alignment": {
                "authority": "ons",
                "canonical_concept": "ons.household_interest_resources",
                "relation": "source_label",
                "source_concept": "ons.ukea_haxv",
            },
            "dimension_set_key": "ledger.dimension_set.v2:44136fa355b3678a1146ad16",
            "dimensions": {},
            "entity": {"name": "household", "role": "resident_household"},
            "geography": {
                "id": "K02000001",
                "level": "country",
                "vintage": "current",
            },
            "layout": {
                "groupby_dimension": "ons.ukea_series",
                "groupby_value_id": "haxv",
                "measure_id": "amount",
                "record_set_id": "ons.ukea_haxv.savings_interest.cy2023",
            },
            "legacy_fact_key": "ledger.fact.v1:26472d1cd1730a29a966ad7c",
            "lineage": {
                "source_record_id": "ons.ukea_haxv.savings_interest.cy2023.haxv.amount"
            },
            "observed_measure": {
                "source_concept": "ons.ukea_haxv",
                "source_measure_id": "amount",
                "source_name": "ons",
                "source_table": (
                    "UKEA time series HAXV: Households (S.14) interest (D.41) "
                    "resources, current price GBP million NSA"
                ),
                "unit": "gbp",
            },
            "period": {"type": "calendar_year", "value": 2023},
            "semantic_fact_key": "ledger.semantic_fact.v2:9ac263134990690ff4d4aeca",
            "source": {
                "source_file": "haxv.csv",
                "source_name": "ons",
                "source_table": (
                    "UKEA time series HAXV: Households (S.14) interest (D.41) "
                    "resources, current price GBP million NSA"
                ),
                "url": (
                    "https://www.ons.gov.uk/generator?format=csv&uri=/economy/"
                    "grossdomesticproductgdp/timeseries/haxv/ukea"
                ),
                "vintage": "ukea_2026_06_30",
            },
            "universe_constraint_set_key": (
                "ledger.universe_constraint_set.v2:fa6e32cc24b49ed112373325"
            ),
            "universe_constraints": {"domain": "national_accounts"},
            "value": 86_040_000_000,
            "value_type": "integer",
        },
    ]


def test_current_national_compile_parity_regenerates_and_passes_with_pinned_feed():
    """Membership generation alone does not exercise release compile parity."""
    from microcosm.build.uk_runtime.battery_bindings import (
        _load_ledger_compile_parity_fixture,
    )
    from microcosm.build.uk_runtime.ledger_targets import uk_fact_filter

    configured = os.environ.get("CHRONICLE_UK_FACTS")
    if not configured:
        pytest.skip("authenticated national Chronicle artifact is not configured")
    path = Path(configured)
    if path.is_file():
        path = path.parent
    pin = load_uk_chronicle_feed()
    # The national compiles read only the facts the national references and
    # their required diagnostics select, as the national build does (3.2 · 3).
    artifact = load_ledger_consumer_artifact(
        path,
        expected_facts_sha256=pin.facts_sha256,
        expected_manifest_sha256=pin.manifest_sha256,
        keep_fact=uk_fact_filter(national=True, local=False),
    )
    assert artifact.fact_row_count == pin.fact_row_count
    assert len(artifact.facts) < artifact.fact_row_count
    for spec in RECEIPTS:
        if spec.surface != "national":
            continue
        compilation = _compile_for_receipt(spec, artifact.facts)
        report = ledger_compile_parity_signed_differences(
            compilation.registry,
            _fixture_for_receipt(spec),
            unsupported=compilation.unsupported,
        )
        _add_signed_rationale_notes(report, fixture_resource=spec.fixture_resource)
        expected = _load_uk_resource(spec.output_resource)
        assert report == expected
        gate = ledger_compile_parity_gate(
            compilation.registry,
            _load_ledger_compile_parity_fixture(spec.fixture_resource),
            signed_differences=expected["differences"],
            # As the release-cut producer calls it: a reference the feed no
            # longer resolves is signed as ledger_absent, and the gate tells
            # it from a fixture-only row by the compile's own report.
            unsupported=compilation.unsupported,
        )
        assert gate.passed, gate.failures


@pytest.mark.parametrize(
    "mutation", ["old_gain_value", "missing_cash_sign", "missing_liability_sign"]
)
def test_public_cgt_parity_fixture_rejects_stale_values_and_unsigned_names(mutation):
    """Public rows catch this drift even where the full feed is unavailable."""
    names = {
        "hmrc.cgt.gains_total",
        "hmrc.cgt.taxpayers_total",
        "hmrc.cgt.liability_total",
        "obr.capital_gains_tax",
    }
    references = [
        r for r in load_country_spec("uk").target_references if r.name in names
    ]
    actual = compile_ledger_target_references(
        _fixture_feed_rows(), references, country="uk"
    )
    fixture = _load_uk_resource("registry_parity_fixture_2025.json")
    fixture["rows"] = [
        r for r in fixture["rows"] if r.get("contract_target_id") in names
    ]
    signed = [
        r
        for r in _load_uk_resource(
            "ledger_compile_parity_incumbent_2025_signed_differences.json"
        )["differences"]
        if r["name"] in names
    ]
    assert ledger_compile_parity_gate(actual, fixture, signed_differences=signed).passed
    if mutation == "old_gain_value":
        next(r for r in signed if r["name"] == "hmrc.cgt.gains_total")[
            "ledger_value"
        ] = 127_316_000_000
    else:
        omitted = (
            "obr.capital_gains_tax"
            if mutation == "missing_cash_sign"
            else "hmrc.cgt.liability_total"
        )
        signed = [r for r in signed if r["name"] != omitted]
    gate = ledger_compile_parity_gate(actual, fixture, signed_differences=signed)
    assert not gate.passed


def test_two_level_targets_fan_out_over_the_region_tier() -> None:
    resource = _load_uk_resource("target_references.json")
    membership = _load_uk_resource("target_reference_membership.json")
    contract = _load_uk_resource("uk_population_targets.json")
    two_level = [
        target["target_id"]
        for target in contract["targets"]
        if sorted(target.get("geography_levels") or ()) == ["country", "region"]
    ]
    # microcosm#1123 adds the LFS household estimates for England's regions
    # and ITL Table 2.2's higher and additional rate taxpayers; microcosm#1301
    # adds the three high-value homes region rows; microcosm#1069 adds Table
    # 2.2's taxpayers of State Pension age and aged 65 and over; microcosm#1490
    # adds the APS's people in employment by SOC 2020 major group.
    assert len(two_level) == 69
    ons = [target_id for target_id in two_level if target_id.startswith("ons.")]
    mhclg = [target_id for target_id in two_level if target_id.startswith("mhclg.")]
    hmrc = [target_id for target_id in two_level if target_id.startswith("hmrc.cgt.")]
    # SPI 2023-24 Table 3.11 by region: three measures by ten regional
    # total-income bands.
    spi_region = [
        target_id for target_id in two_level if target_id.startswith("hmrc.spi_region.")
    ]
    # The nine APS occupation rows (microcosm#1490) join the ten ONS ones.
    assert len(ons) == 19 and len(mhclg) == 9 and len(hmrc) == 2
    assert len(spi_region) == 30
    itl_table_2_2 = [
        target_id for target_id in two_level if target_id.startswith("hmrc.itl.")
    ]
    assert len(itl_table_2_2) == 4
    high_value_homes = [
        target_id
        for target_id in two_level
        if target_id.startswith("microcosm.high_value_homes.")
    ]
    assert len(high_value_homes) == 3
    by_contract: dict[str, list[dict]] = {}
    for reference in resource["target_references"]:
        by_contract.setdefault(reference["metadata"]["contract_target_id"], []).append(
            reference
        )
    tier_codes = [code for _, code in UK_REGION_TIER]
    english = [code for code in tier_codes if code.startswith("E12")]
    for target_id in two_level:
        rows = by_contract[target_id]
        cells = [row["metadata"]["geography_id"] for row in rows]
        # The North East and Wales rows over £2m sit below the local
        # small-cell floor and are signed out of the fan-out (microcosm#1301):
        # they stay in its roster and leave the references.
        signed_out = (
            {"E12000001", "W92000004"}
            if target_id == "microcosm.high_value_homes.over_2m_by_region"
            else set()
        )
        # The retired single country row is gone: every row is a tier cell.
        assert all("@" in row["name"] for row in rows), target_id
        # LFS household estimates cover England's regions only: their binding
        # pins the country, like the MHCLG dwelling stock.
        uk_wide = (
            target_id in ons
            or target_id in hmrc
            or target_id in spi_region
            or target_id in itl_table_2_2
        ) and target_id != "ons.households.english_regions"
        if target_id in high_value_homes:
            # Price Paid covers England and Wales only: area_scope keeps the
            # English regions and Wales at country level (microcosm#1301).
            assert cells == [
                code for code in [*english, "W92000004"] if code not in signed_out
            ], target_id
        else:
            assert cells == (tier_codes if uk_wide else english), target_id
        assert [row["measure"] for row in rows] == [row["name"] for row in rows]
        assert {row["metadata"]["cross_grain_grain"] for row in rows} == {"region"}
        for row in rows:
            predicate = json.loads(row["metadata"]["geography_predicate"])
            assert (
                predicate["value"]
                == UK_REGION_TIER_ENUM[row["metadata"]["geography_id"]]
            )
            assert predicate["map_to"] == row["entity"]
            if target_id in hmrc:
                # Table 5 cells are restated on the individuals basis by the
                # Table 1 share (microcosm#725).
                assert row["value_operation"] == "scaled_by_ratio"
                assert [o["role"] for o in row["value_operands"]] == [
                    "base",
                    "numerator",
                    "denominator",
                ]
            if target_id in spi_region:
                # One published regional row per cell, moved to the calibration
                # year by the declared Table 2.5 growth index.
                assert row.get("value_operation") in (None, "identity")
                assert row["uprating_index"].startswith("hmrc.itl_2026.")
                assert row["ledger_selector"]["dimension_values"]["sex"] == "all"
            if target_id in mhclg:
                # The English stock cells are composed from their authorities'
                # MHCLG taxbase rows (microcosm#929): the selector names the
                # member level and codes, the row keeps the region geography.
                assert row["metadata"]["composed_from_level"] == "local_authority"
                assert row["ledger_selector"]["geography_level"] == "local_authority"
                assert row["value_operation"] == "linear_combination"
                members = int(row["metadata"]["composed_member_count"])
                assert {
                    operand["expected_member_count"]
                    for operand in row["value_operands"]
                } == {members}
        pins = membership["geography_pins"][target_id]
        assert [
            cell["geography_id"]
            for cell in pins["geography_fanout"]
            if cell["geography_id"] not in signed_out
        ] == cells
        if target_id in mhclg:
            assert (
                sum(
                    cell["member_count"]
                    for cell in pins["geography_composition"].values()
                )
                == 296
            )
        candidates = membership["targets"][target_id]["candidates"]
        assert [
            entry["geography_id"] for entry in candidates if entry["status"] == "active"
        ] == cells
        assert {
            entry["signed_row"]["value"]
            for entry in candidates
            if entry["status"] == "signed_excluded"
        } == signed_out
        assert {entry["status"] for entry in candidates} == (
            {"active", "signed_excluded"} if signed_out else {"active"}
        )
    # 108 ONS + 81 MHCLG + 24 CGT + 360 SPI Table 3.11 region-tier rows,
    # 18 English-region State Pension cells (microcosm#1069), the 9 LFS
    # English-region household cells and 24 ITL Table 2.2 marginal-rate
    # cells (microcosm#1123), 28 high-value homes cells, three thresholds
    # over England's regions and Wales less the two signed out below the
    # small-cell floor (microcosm#1301), 24 ITL Table 2.2 cells of
    # taxpayers of State Pension age and aged 65 and over (microcosm#1069),
    # and 108 APS cells, nine SOC 2020 major groups over the twelve
    # region-tier areas (microcosm#1490).
    assert sum(len(by_contract[target_id]) for target_id in two_level) == 784
    # The twelve ONS cells of a band sum to the UK row of the same
    # publication (the 0-9 band: 7,364,365 at mid-2025, microcosm#1123).
    zero_to_nine = membership["targets"]["ons.population.age_0_9_by_region"]
    assert sum(entry["resolved_value"] for entry in zero_to_nine["candidates"]) == (
        7_364_365.0
    )


def _cgt_band_fact(value_id: str) -> dict:
    return {
        "dimensions": {"cgt_gain_band": value_id},
        "layout": {"groupby_dimension": "cgt_gain_band", "groupby_value_id": value_id},
    }


_CGT_BAND_TARGET = {
    "target_id": "hmrc.cgt.gains_by_gain_band",
    "bindings": {"policyengine": {"metric_name": "hmrc/capital_gains_band"}},
}
_CGT_BAND_INVERSE = {
    "hmrc.cgt.gains_by_gain_band": [
        "hmrc/capital_gains_band_50000",
        "hmrc/capital_gains_band_500000",
        "hmrc/capital_gains_band_5000000",
    ]
}


def test_cgt_band_fanout_names_match_incumbent_names_by_exact_suffix() -> None:
    # ``_band_50000`` is a substring of ``_band_500000``; only the exact
    # lower-edge suffix may claim an incumbent name.
    assert (
        _fanout_name(
            _CGT_BAND_TARGET, _cgt_band_fact("gain_50000_to_99999"), _CGT_BAND_INVERSE
        )
        == "hmrc/capital_gains_band_50000"
    )
    assert (
        _fanout_name(
            _CGT_BAND_TARGET, _cgt_band_fact("gain_500000_to_999999"), _CGT_BAND_INVERSE
        )
        == "hmrc/capital_gains_band_500000"
    )
    assert (
        _fanout_name(
            _CGT_BAND_TARGET, _cgt_band_fact("gain_5000000_plus"), _CGT_BAND_INVERSE
        )
        == "hmrc/capital_gains_band_5000000"
    )


def test_cgt_band_fanout_row_without_incumbent_name_takes_the_declared_form() -> None:
    fact = _cgt_band_fact("gain_3000_to_5999")
    # Without the naming rule the row has no name and would be dropped, as
    # every partially mapped family behaves today.
    assert _fanout_name(_CGT_BAND_TARGET, fact, _CGT_BAND_INVERSE) is None
    declared = {**_CGT_BAND_TARGET, "fanout_row_naming": "metric_name_band_lower"}
    assert _fanout_name(declared, fact, _CGT_BAND_INVERSE) == (
        "hmrc/capital_gains_band_3000"
    )
    # With no incumbent names at all the same form applies.
    assert _fanout_name(declared, fact, {}) == "hmrc/capital_gains_band_3000"


def test_dimension_value_fanout_naming_names_rows_by_their_sole_dimension() -> None:
    # HMRC CGT Table 3's all-gains margin: every row sits at layout value
    # all_gains and differs only in its taxable-income band (microcosm#1014).
    target = {
        "target_id": "hmrc.cgt.taxpayers_by_taxable_income_band",
        "fanout_row_naming": "dimension_value",
        "bindings": {
            "policyengine": {"metric_name": "hmrc/cgt_taxpayers_by_taxable_income_band"}
        },
    }

    def fact(dimensions):
        return {"dimensions": dimensions, "layout": {"groupby_value_id": "all_gains"}}

    assert _fanout_name(
        target, fact({"cgt_taxable_income_band": "income_125140_to_199999"}), {}
    ) == ("hmrc.cgt.taxpayers_by_taxable_income_band.income_125140_to_199999")
    # Without the rule every margin row would take the shared layout value.
    undeclared = {k: v for k, v in target.items() if k != "fanout_row_naming"}
    assert _fanout_name(
        undeclared, fact({"cgt_taxable_income_band": "income_0_to_37699"}), {}
    ) == ("hmrc.cgt.taxpayers_by_taxable_income_band.all_gains")
    for dimensions in (
        {},
        {"cgt_taxable_income_band": "income_0_to_37699", "taxpayer_type": "all"},
    ):
        with pytest.raises(ValueError, match="by their dimension value"):
            _fanout_name(target, fact(dimensions), {})


def test_cgt_band_fanout_naming_refuses_unrecognised_bands_and_rules() -> None:
    declared = {**_CGT_BAND_TARGET, "fanout_row_naming": "metric_name_band_lower"}
    with pytest.raises(ValueError, match="Unrecognised HMRC CGT gain band value"):
        _fanout_name(declared, _cgt_band_fact("band_3000"), _CGT_BAND_INVERSE)
    with pytest.raises(ValueError, match="Unsupported fanout_row_naming"):
        _fanout_name(
            {**_CGT_BAND_TARGET, "fanout_row_naming": "something_else"},
            _cgt_band_fact("gain_3000_to_5999"),
            _CGT_BAND_INVERSE,
        )
    with pytest.raises(ValueError, match="no recognised band dimension"):
        _fanout_name(
            declared,
            {"dimensions": {"age_band": "age_16_to_24"}, "layout": {}},
            _CGT_BAND_INVERSE,
        )


def test_every_reference_and_hold_names_its_contract_targets_uprating_index() -> None:
    """The contract is the regeneration source, so a reference may not carry an
    index its contract target does not declare: before microcosm#1123 the SPI
    employment, self-employment and private-pension amounts named the OBR
    indices in the contract and ITL band growth in the committed references
    (#1063), so a regeneration would have silently reverted #1063."""

    contract = {
        target["target_id"]: target
        for target in _load_uk_resource("uk_population_targets.json")["targets"]
    }
    references = _load_uk_resource("target_references.json")["target_references"]
    drift = sorted(
        (reference["name"], contract_index, reference.get("uprating_index"))
        for reference in references
        if (
            contract_index := contract[reference["metadata"]["contract_target_id"]].get(
                "uprating_index"
            )
        )
        != reference.get("uprating_index")
    )
    assert drift == []
    names_to_target = {
        reference["name"]: reference["metadata"]["contract_target_id"]
        for reference in references
    }
    membership = _load_uk_resource("target_reference_membership.json")
    held_drift = sorted(
        (hold["name"], hold.get("index"))
        for hold in membership["uprating_holds"]
        if hold.get("index") is not None
        and hold["index"]
        != contract[names_to_target[hold["name"]]].get("uprating_index")
    )
    assert held_drift == []


def test_contract_observation_periods_are_the_january_after_their_base() -> None:
    """The contract writes each observation period for
    UK_OBSERVATION_PERIOD_BASE: DfE's January census after that model year
    (microcosm#1095 D5). The base belongs to the contract, so it moves only
    with these periods, never with the period the references are authored at
    (the fourth review of microcosm#1422)."""
    from microcosm.build.uk_runtime.ledger_targets import UK_OBSERVATION_PERIOD_BASE

    contract = _load_uk_resource("uk_population_targets.json")
    periods = {
        target["target_id"]: target["observation_period"]
        for target in contract["targets"]
        if "observation_period" in target
    }
    assert periods
    assert set(periods.values()) == {f"{UK_OBSERVATION_PERIOD_BASE + 1}-01"}


@pytest.mark.parametrize("surface", ["national", "local"])
def test_committed_references_read_the_january_after_their_period(surface) -> None:
    """Each committed reference whose contract target declares an observation
    period reads the January after its own period, whatever period the
    generators authored at, and no other reference declares one. The
    references sit at the generators' default period, so a plain regeneration
    reproduces them (the third and fourth reviews of microcosm#1422)."""
    from microcosm.build.uk_runtime.ledger_targets import UK_TARGET_REFERENCE_PERIOD

    contract = {
        target["target_id"]: target
        for target in _load_uk_resource("uk_population_targets.json")["targets"]
    }
    spec = load_country_spec("uk")
    references = (
        spec.target_references
        if surface == "national"
        else spec.local_target_references
    )
    assert {reference.period for reference in references} == {
        UK_TARGET_REFERENCE_PERIOD
    }, "Regenerate at the generators' default --period, or move it with them."
    # D5's periods are untyped Januaries after an integer model year. A
    # fiscal or prefixed observation period, or a target period spelt as a
    # range ("2025-26"), needs its own expectation here (the fifth review of
    # microcosm#1422).
    wrong = [
        (reference.name, reference.observation_period)
        for reference in references
        if reference.observation_period
        != (
            f"{int(reference.period) + 1}-01"
            if "observation_period"
            in contract.get(reference.metadata.get("contract_target_id"), {})
            else None
        )
    ]
    assert wrong == []
