"""Tests for building the CD vintage crosswalks onto the 119th plan from Census sources."""

import pytest

from microcosm.build.us_runtime import (
    load_congressional_district_vintage_crosswalk,
    translate_congressional_district_facts_to_current_vintage,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    _BOTH_VINTAGE_AT_LARGE_STATE_FIPS,
    PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES,
    congressional_district_crosswalk_source_plan,
    congressional_district_plan_of_prefix,
    congressional_district_plan_prefix,
    congressional_district_plan_prefix_of_id,
    packaged_congressional_district_vintage_crosswalk_path,
    validate_packaged_congressional_district_vintage_crosswalk,
)
from microcosm.build.us_runtime.congressional_district_vintage_crosswalk import (
    CROSSWALK_BASIS_BLOCK_POPULATION,
    build_cd_vintage_crosswalk_rows,
    normalize_district_code,
    parse_baf_cd_layer,
    parse_national_cd_bef_districts,
)


def test_normalize_district_code_folds_delegate_and_at_large_to_00() -> None:
    assert normalize_district_code("00") == "00"
    assert normalize_district_code("07") == "07"
    assert normalize_district_code("7") == "07"
    assert normalize_district_code("52") == "52"
    assert normalize_district_code("98") == "00"  # DC non-voting delegate
    assert normalize_district_code("ZZ") is None  # water
    assert normalize_district_code("ZZZ") is None
    assert normalize_district_code("") is None


def test_normalize_district_code_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="expected a two-digit code"):
        normalize_district_code("XY")


def test_parse_baf_cd_layer_reads_blockid_district_and_drops_water() -> None:
    result = parse_baf_cd_layer(
        [
            "BLOCKID|DISTRICT\n",
            "080010078011000|06\n",
            "080010078011001|07\n",
            "080010078011002|ZZ\n",  # water: dropped
            "300010001001308|00\n",  # at-large
            "110010001011000|98\n",  # DC delegate -> 00
        ],
        label="BlockAssign_ST08_CO_CD.txt",
    )
    assert result == {
        80010078011000: "06",
        80010078011001: "07",
        300010001001308: "00",
        110010001011000: "00",
    }


def test_parse_baf_cd_layer_rejects_bad_header() -> None:
    with pytest.raises(ValueError, match="header must be 'BLOCKID\\|DISTRICT'"):
        parse_baf_cd_layer(["GEOID,CDFP\n", "080010078011000|06\n"], label="x")


def test_parse_baf_cd_layer_rejects_duplicate_block() -> None:
    with pytest.raises(ValueError, match="more than once"):
        parse_baf_cd_layer(
            [
                "BLOCKID|DISTRICT\n",
                "080010078011000|06\n",
                "080010078011000|07\n",
            ],
            label="x",
        )


def test_parse_national_cd_bef_districts_keeps_two_char_code() -> None:
    result = parse_national_cd_bef_districts(
        [
            "GEOID,CDFP\n",
            "080010078011000,08\n",
            "300010001001308,01\n",
            "110010001011000,98\n",  # delegate -> 00
            "360610001001001,ZZ\n",  # water dropped
        ]
    )
    assert result == {
        80010078011000: "08",
        300010001001308: "01",
        110010001011000: "00",
    }


def test_build_crosswalk_redistributes_by_population_and_conserves() -> None:
    # Two 2020 blocks whose OLD district is CO-07; one stays in new CO-07, the
    # other moves to the newly-carved CO-08. Weights are the block populations,
    # so old CO-07's population is redistributed, never invented.
    old_cd_by_block = {
        80010000000001: "07",
        80010000000002: "07",
        80010000000003: "01",
    }
    current_cd_by_block = {
        80010000000001: "07",
        80010000000002: "08",
        80010000000003: "01",
    }
    block_population = {
        80010000000001: 600,
        80010000000002: 400,
        80010000000003: 1000,
    }

    rows, diagnostics = build_cd_vintage_crosswalk_rows(
        old_cd_by_block=old_cd_by_block,
        current_cd_by_block=current_cd_by_block,
        block_population=block_population,
        source_prefix="5001700US",
    )

    by_pair = {
        (row["source_geography_id"], row["target_geography_id"]): row for row in rows
    }
    assert {pair: row["pair_population"] for pair, row in by_pair.items()} == {
        ("5001700US0807", "5001900US0807"): 600,
        ("5001700US0807", "5001900US0808"): 400,
        ("5001700US0801", "5001900US0801"): 1000,
    }
    # Weights are each pair's share of its old district's population.
    assert by_pair[("5001700US0807", "5001900US0807")]["weight"] == 0.6
    assert by_pair[("5001700US0807", "5001900US0808")]["weight"] == 0.4
    assert by_pair[("5001700US0801", "5001900US0801")]["weight"] == 1.0
    # Conservation: every populated block is assigned, so the old-district
    # population masses sum back to the total population.
    assert sum(row["pair_population"] for row in rows) == 2000
    assert diagnostics["basis"] == CROSSWALK_BASIS_BLOCK_POPULATION
    assert diagnostics["state_conservation"]["08"] == {
        "state_population": 2000,
        "assigned_population": 2000,
        "unmatched_population": 0,
    }


def test_build_crosswalk_reports_uncovered_population_without_inventing() -> None:
    # A populated block with no current-district assignment is reported as
    # unmatched, not mapped anywhere.
    rows, diagnostics = build_cd_vintage_crosswalk_rows(
        old_cd_by_block={300010000000001: "00", 300010000000002: "00"},
        current_cd_by_block={300010000000001: "01"},  # block 2 uncovered
        block_population={300010000000001: 500, 300010000000002: 250},
        source_prefix="5001700US",
    )
    assert [row["pair_population"] for row in rows] == [500]
    assert [row["weight"] for row in rows] == [1.0]
    assert diagnostics["unmatched_population_no_current_district"] == 250
    assert diagnostics["state_conservation"]["30"]["unmatched_population"] == 250


def test_build_crosswalk_splits_at_large_state_by_population() -> None:
    # Montana was at-large (117th district 00) and split into two 119th
    # districts. The split weight is the population share, and (because
    # districts are equal-population) it comes out near 50/50.
    old_cd_by_block = {300010000000001: "00", 300010000000002: "00"}
    current_cd_by_block = {300010000000001: "01", 300010000000002: "02"}
    block_population = {300010000000001: 542112, 300010000000002: 542113}

    rows, _ = build_cd_vintage_crosswalk_rows(
        old_cd_by_block=old_cd_by_block,
        current_cd_by_block=current_cd_by_block,
        block_population=block_population,
        source_prefix="5001700US",
    )
    by_target = {row["target_geography_id"]: row for row in rows}
    assert by_target["5001900US3001"]["pair_population"] == 542112
    assert by_target["5001900US3002"]["pair_population"] == 542113
    assert by_target["5001900US3001"]["weight"] == pytest.approx(0.5, abs=1e-6)
    assert by_target["5001900US3002"]["weight"] == pytest.approx(0.5, abs=1e-6)
    assert sum(row["weight"] for row in rows) == pytest.approx(1.0, abs=1e-12)
    assert all(row["source_geography_id"] == "5001700US3000" for row in rows)


def test_built_crosswalk_feeds_the_vintage_translator_and_conserves(tmp_path) -> None:
    # End-to-end: the rows this builder emits load through the crosswalk loader
    # and drive the fiscal translator, conserving the source fact's value.
    rows, _ = build_cd_vintage_crosswalk_rows(
        old_cd_by_block={
            80010000000001: "07",
            80010000000002: "07",
        },
        current_cd_by_block={
            80010000000001: "07",
            80010000000002: "08",
        },
        block_population={80010000000001: 600, 80010000000002: 400},
        source_prefix="5001700US",
    )
    path = tmp_path / "cd_xwalk.csv"
    import csv as _csv

    with path.open("w", newline="") as stream:
        writer = _csv.DictWriter(
            stream,
            fieldnames=[
                "source_geography_id",
                "target_geography_id",
                "pair_population",
                "weight",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    crosswalk = load_congressional_district_vintage_crosswalk(path)
    assert crosswalk["share"].tolist() == pytest.approx([0.6, 0.4])

    fact = {
        "lineage": {"source_record_id": "irs_soi.ty2023.co_07.adjusted_gross_income"},
        "value": 1000.0,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {
            "level": "congressional_district",
            "id": "5001700US0807",
            "vintage": "117th_congress",
        },
        "entity": {"name": "tax_unit"},
        "aggregation": {"method": "sum"},
        "dimensions": {"income_range": "all", "filing_status": "all"},
        "layout": {
            "record_set_id": "irs_soi.ty2023.congressional_district_2022.all_returns",
            "groupby_dimension": "irs_soi.congressional_district",
            "groupby_value_id": "co_07",
            "measure_id": "adjusted_gross_income",
            "source_row_id": "co_07",
        },
        "observed_measure": {
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "source_concept": "adjusted_gross_income",
            "unit": "usd",
        },
        "source": {"source_name": "irs_soi", "vintage": "tax_year_2023", "url": "x"},
    }
    translated = translate_congressional_district_facts_to_current_vintage(
        [fact], crosswalk
    )
    by_geo = {
        row["geography"]["id"]: row["value"]
        for row in translated
        if row["geography"]["level"] == "congressional_district"
    }
    assert by_geo["5001900US0807"] == pytest.approx(600.0)
    assert by_geo["5001900US0808"] == pytest.approx(400.0)
    # Redistribution conserves the source fact's value.
    assert sum(by_geo.values()) == pytest.approx(1000.0)


# --- Integration: the packaged Census-built default crosswalk ---------------

# The issue's shrinking-state districts (removed by 2020 apportionment) must
# appear only as sources, and the growing-state districts only as targets.
_OLD_ONLY_SOURCE_GEOIDS = (
    "5001700US0653",  # CA-53
    "5001700US1718",  # IL-18
    "5001700US2614",  # MI-14
    "5001700US3627",  # NY-27
    "5001700US3916",  # OH-16
    "5001700US4218",  # PA-18
    "5001700US5403",  # WV-03
)
_NEW_ONLY_TARGET_GEOIDS = (
    "5001900US0808",  # CO-08
    "5001900US1228",  # FL-28
    "5001900US3002",  # MT-02
    "5001900US3714",  # NC-14
    "5001900US4106",  # OR-06
    "5001900US4837",  # TX-37
    "5001900US4838",  # TX-38
)


def _packaged_crosswalk(source_plan: str):
    return load_congressional_district_vintage_crosswalk(
        packaged_congressional_district_vintage_crosswalk_path(source_plan)
    )


_PACKAGED_PLANS = pytest.mark.parametrize(
    "source_plan", sorted(PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES)
)


@pytest.mark.parametrize("number", range(100, 200))
def test_a_plan_and_its_prefix_name_each_other(number: int) -> None:
    prefix = f"500{number - 100:02d}00US"
    plan = congressional_district_plan_of_prefix(prefix)
    assert congressional_district_plan_prefix(plan) == prefix
    assert congressional_district_plan_prefix_of_id(f"{prefix}0601") == prefix


def test_plan_ids_and_prefixes_are_census_spellings() -> None:
    assert congressional_district_plan_prefix("117th_congress") == "5001700US"
    assert congressional_district_plan_prefix("118th_congress") == "5001800US"
    assert congressional_district_plan_prefix("121st_congress") == "5002100US"
    assert congressional_district_plan_of_prefix("5001900US") == "119th_congress"
    for plan in ("118st_congress", "118th", "congress_118", "18th_congress"):
        with pytest.raises(ValueError, match="Unknown congressional-district plan"):
            congressional_district_plan_prefix(plan)
    for geography_id in ("0400000US06", "5001900US061", "5001900USCA01", ""):
        assert congressional_district_plan_prefix_of_id(geography_id) is None


@_PACKAGED_PLANS
def test_packaged_crosswalk_covers_all_436_districts_on_each_side(
    source_plan: str,
) -> None:
    path = packaged_congressional_district_vintage_crosswalk_path(source_plan)
    assert path.exists()
    crosswalk = _packaged_crosswalk(source_plan)
    assert congressional_district_crosswalk_source_plan(crosswalk) == source_plan
    assert crosswalk["target_geography_id"].nunique() == 436
    assert crosswalk["source_geography_id"].nunique() == 436
    # Shares of every source district sum to 1 (the loader normalizes weights).
    per_source = crosswalk.groupby("source_geography_id")["share"].sum()
    assert per_source.min() == pytest.approx(1.0)
    assert per_source.max() == pytest.approx(1.0)


def test_117th_crosswalk_moves_apportionment_changed_districts_correctly() -> None:
    crosswalk = _packaged_crosswalk("117th_congress")
    sources = set(crosswalk["source_geography_id"])
    targets = set(crosswalk["target_geography_id"])
    # Removed 117th districts are sources, never current targets.
    for geoid in _OLD_ONLY_SOURCE_GEOIDS:
        assert geoid in sources, geoid
        assert geoid.replace("5001700US", "5001900US") not in targets, geoid
    # New 119th districts are populated targets.
    for geoid in _NEW_ONLY_TARGET_GEOIDS:
        assert geoid in targets, geoid


def test_117th_crosswalk_splits_montana_at_large_near_evenly() -> None:
    # Equal-population redistricting: at-large MT (117th) splits ~50/50.
    crosswalk = _packaged_crosswalk("117th_congress")
    mt = crosswalk[crosswalk["source_geography_id"] == "5001700US3000"]
    shares = dict(zip(mt["target_geography_id"], mt["share"], strict=True))
    assert set(shares) == {"5001900US3001", "5001900US3002"}
    assert shares["5001900US3001"] == pytest.approx(0.5, abs=0.02)
    assert shares["5001900US3002"] == pytest.approx(0.5, abs=0.02)


def test_117th_crosswalk_translates_a_realistic_soi_surface_and_conserves() -> None:
    # One real district (CA-53 -> current CA), one shrinking district split,
    # plus an at-large state fact routed through the state-total proxy. The
    # translated current-CD totals must equal the source totals exactly.
    facts = [
        _soi_cd_fact("adjusted_gross_income", 300.0, "5001700US0601", "ca_01"),
        _soi_cd_fact("adjusted_gross_income", 120.0, "5001700US0653", "ca_53"),
        _soi_state_fact("adjusted_gross_income", 90.0, "0400000US30", "mt_total"),
    ]
    crosswalk = _packaged_crosswalk("117th_congress")

    translated = translate_congressional_district_facts_to_current_vintage(
        facts, crosswalk
    )
    current = [
        row
        for row in translated
        if row["geography"]["level"] == "congressional_district"
        and str(row["geography"]["id"]).startswith("5001900US")
    ]
    # No stale old-vintage CD geoid survives.
    assert all(row["geography"]["id"].startswith("5001900US") for row in current)
    assert "5001900US0653" not in {row["geography"]["id"] for row in current}
    # Montana's state total is redistributed to its two current districts.
    mt = {
        row["geography"]["id"]: row["value"]
        for row in current
        if str(row["geography"]["id"]).startswith("5001900US30")
    }
    assert set(mt) == {"5001900US3001", "5001900US3002"}
    assert sum(mt.values()) == pytest.approx(90.0)
    # California AGI (both source districts) is conserved across current CA.
    ca_total = sum(
        row["value"]
        for row in current
        if str(row["geography"]["id"]).startswith("5001900US06")
    )
    assert ca_total == pytest.approx(420.0)


def _soi_cd_fact(measure_id, value, geography_id, source_row_id):
    record_set_id = "irs_soi.ty2023.congressional_district_2022.all_returns"
    return {
        "lineage": {
            "source_record_id": f"{record_set_id}.{source_row_id}.{measure_id}"
        },
        "value": value,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {
            "level": "congressional_district",
            "id": geography_id,
            "vintage": "117th_congress",
        },
        "entity": {"name": "tax_unit"},
        "aggregation": {"method": "sum"},
        "dimensions": {"income_range": "all", "filing_status": "all"},
        "layout": {
            "record_set_id": record_set_id,
            "groupby_dimension": "irs_soi.congressional_district",
            "groupby_value_id": source_row_id,
            "measure_id": measure_id,
            "source_row_id": source_row_id,
        },
        "observed_measure": {
            "source_name": "irs_soi",
            "source_measure_id": measure_id,
            "source_concept": measure_id,
            "unit": "usd",
        },
        "source": {"source_name": "irs_soi", "vintage": "tax_year_2023", "url": "x"},
    }


def _soi_state_fact(measure_id, value, geography_id, source_row_id):
    return {
        "lineage": {
            "source_record_id": f"irs_soi.ty2023.state_agi.{source_row_id}.{measure_id}"
        },
        "value": value,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {"level": "state", "id": geography_id, "vintage": "2020_census"},
        "entity": {"name": "tax_unit"},
        "aggregation": {"method": "sum"},
        "dimensions": {"income_range": "all", "filing_status": "all"},
        "layout": {
            "record_set_id": "irs_soi.ty2023.congressional_district_2022.all_returns",
            "groupby_dimension": "irs_soi.state",
            "groupby_value_id": source_row_id,
            "measure_id": measure_id,
            "source_row_id": source_row_id,
        },
        "observed_measure": {
            "source_name": "irs_soi",
            "source_measure_id": measure_id,
            "source_concept": measure_id,
            "unit": "usd",
        },
        "source": {"source_name": "irs_soi", "vintage": "tax_year_2023", "url": "x"},
    }


@_PACKAGED_PLANS
def test_packaged_crosswalk_weights_are_normalized_shares_of_population(
    source_plan: str,
) -> None:
    # The committed artifact's contract (microcosm#288 review): `weight` is the
    # pair's share of its source district's 2020 population — summing to 1 per
    # source in the RAW CSV, not merely after loader normalization — with the
    # population masses preserved alongside as `pair_population`.
    crosswalk = _packaged_crosswalk(source_plan)
    assert "pair_population" in crosswalk.columns
    assert (crosswalk["pair_population"] > 0).all()
    assert (crosswalk["weight"] > 0).all()
    assert (crosswalk["weight"] <= 1.0).all()
    per_source = crosswalk.groupby("source_geography_id")["weight"].sum()
    assert (per_source - 1.0).abs().max() < 1e-9
    population_share = crosswalk["pair_population"] / crosswalk.groupby(
        "source_geography_id"
    )["pair_population"].transform("sum")
    assert (crosswalk["weight"] - population_share).abs().max() < 1e-12


@_PACKAGED_PLANS
def test_packaged_crosswalk_keeps_both_vintage_at_large_identity_rows(
    source_plan: str,
) -> None:
    crosswalk = _packaged_crosswalk(source_plan)
    prefix = congressional_district_plan_prefix(source_plan)
    for state_fips in sorted(_BOTH_VINTAGE_AT_LARGE_STATE_FIPS):
        rows = crosswalk[crosswalk["source_geography_id"] == f"{prefix}{state_fips}00"]
        assert len(rows) == 1, state_fips
        assert rows.iloc[0]["target_geography_id"] == f"5001900US{state_fips}00"
        assert rows.iloc[0]["weight"] == 1.0


def test_loader_rejects_duplicate_source_target_pairs(tmp_path) -> None:
    path = tmp_path / "crosswalk.csv"
    path.write_text(
        "source_geography_id,target_geography_id,weight\n"
        "5001700US3000,5001900US3001,0.5\n"
        "5001700US3000,5001900US3001,0.5\n"
    )
    with pytest.raises(ValueError, match="duplicate source/target"):
        load_congressional_district_vintage_crosswalk(path)


def test_loader_rejects_weight_inconsistent_with_pair_population(tmp_path) -> None:
    path = tmp_path / "crosswalk.csv"
    path.write_text(
        "source_geography_id,target_geography_id,pair_population,weight\n"
        "5001700US3000,5001900US3001,600,0.5\n"
        "5001700US3000,5001900US3002,400,0.5\n"
    )
    with pytest.raises(ValueError, match="inconsistent with"):
        load_congressional_district_vintage_crosswalk(path)


def test_packaged_validator_requires_population_provenance_and_full_coverage() -> None:
    import pandas as pd

    without_population = pd.DataFrame(
        {
            "source_geography_id": ["5001700US3000"],
            "target_geography_id": ["5001900US3001"],
            "weight": [1.0],
            "share": [1.0],
        }
    )
    with pytest.raises(ValueError, match="pair_population"):
        validate_packaged_congressional_district_vintage_crosswalk(without_population)
    undersized = without_population.assign(pair_population=[600.0])
    with pytest.raises(ValueError, match="exactly 436 source districts"):
        validate_packaged_congressional_district_vintage_crosswalk(undersized)


# --- the packaged crosswalk is derived from the CD plan registry -------------

#: The General Assembly's official 2020-census populations of the 2019 North
#: Carolina congressional plan, the 117th Congress's districts (NCGA, 2020
#: deviation report, https://www.ncleg.gov/Files/GIS/Maps_Reports/
#: Decennial_ReCalc/2020/DeviationReports/2020_Deviation_Rpt_Cong.xlsx).
NCGA_2020_POPULATION_2019_PLAN = {
    "01": 687_507,
    "02": 912_226,
    "03": 745_810,
    "04": 877_475,
    "05": 747_588,
    "06": 807_200,
    "07": 823_916,
    "08": 821_133,
    "09": 786_276,
    "10": 776_331,
    "11": 782_246,
    "12": 899_859,
    "13": 771_821,
}


def _packaged_provenance(source_plan: str) -> dict:
    import json

    path = packaged_congressional_district_vintage_crosswalk_path(source_plan)
    return json.loads(
        path.with_name(path.name + ".provenance.json").read_text(encoding="utf-8")
    )


@_PACKAGED_PLANS
def test_packaged_crosswalk_is_built_from_the_pinned_registry(
    source_plan: str,
) -> None:
    import hashlib

    from microcosm.build.us_runtime.cd_plan_registry import (
        packaged_us_cd_plan_registry_provenance,
    )

    provenance = _packaged_provenance(source_plan)
    registry = packaged_us_cd_plan_registry_provenance()
    path = packaged_congressional_district_vintage_crosswalk_path(source_plan)
    assert (
        provenance["crosswalk_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert provenance["source_geography_vintage"] == source_plan
    assert provenance["target_geography_vintage"] == "119th_congress"
    source = provenance["sources"]["cd_plan_registry"]
    assert source["plans"] == [source_plan, "119th_congress"]
    # The pinned registry itself, or a registry of the two plans whose
    # sources and summaries the build checked against the pinned receipt.
    if source["sha256"] != registry["output_sha256"]:
        checked = source["checked_against_pinned_receipt"]
        assert checked["pinned_sha256"] == registry["output_sha256"]
        assert checked["plans"] == sorted([source_plan, "119th_congress"])
    # The crosswalk carries the registry's deviations of its source plan:
    # North Carolina for the 117th, none for the 118th.
    assert provenance["known_deviations"] == (
        registry["plan_sources"][source_plan].get("known_deviations", {})
    )
    assert set(provenance["known_deviations"]) == (
        {"37"} if source_plan == "117th_congress" else set()
    )


@_PACKAGED_PLANS
def test_packaged_crosswalk_splits_exactly_the_states_its_plan_redrew(
    source_plan: str,
) -> None:
    # A state maps one to one (same district, weight 1) exactly when the
    # registry gives its blocks the same district in both plans; the pinned
    # receipt lists the states that differ from the 119th plan.
    from microcosm.build.us_runtime.cd_plan_registry import (
        packaged_us_cd_plan_registry_provenance,
    )

    crosswalk = _packaged_crosswalk(source_plan)
    identity = (crosswalk["weight"] == 1.0) & (
        crosswalk["source_geography_id"].str[-4:]
        == crosswalk["target_geography_id"].str[-4:]
    )
    state = crosswalk["source_geography_id"].str[-4:-2]
    redrawn = sorted(set(state[~identity]))
    receipt = packaged_us_cd_plan_registry_provenance()
    assert redrawn == receipt["plans"][source_plan]["states_differing_from_primary"]


def test_packaged_crosswalks_give_each_current_district_one_population() -> None:
    # Every packaged crosswalk overlays its plan on the registry's one 119th
    # plan and one set of 2020 block populations, so each current district
    # has one population, whatever the source plan.
    populations = {
        plan: _packaged_crosswalk(plan)
        .groupby("target_geography_id")["pair_population"]
        .sum()
        .to_dict()
        for plan in PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES
    }
    first, *others = populations.values()
    assert len(first) == 436
    for other in others:
        assert other == first


@pytest.mark.parametrize(
    "fact_plan", ["117th_congress", "118th_congress", "120th_congress"]
)
@_PACKAGED_PLANS
def test_translation_takes_the_district_facts_of_the_crosswalks_plan_only(
    source_plan: str, fact_plan: str
) -> None:
    # One crosswalk, one source plan: a district fact on another plan is
    # refused with the plan to pass, and a current-plan fact passes through.
    crosswalk = _packaged_crosswalk(source_plan)
    prefix = congressional_district_plan_prefix(fact_plan)
    facts = [
        _soi_cd_fact("adjusted_gross_income", 300.0, f"{prefix}0601", "ca_01"),
        _soi_cd_fact("adjusted_gross_income", 50.0, "5001900US0602", "ca_02"),
    ]
    if fact_plan == source_plan:
        translated = translate_congressional_district_facts_to_current_vintage(
            facts, crosswalk
        )
        assert sum(row["value"] for row in translated) == pytest.approx(350.0)
        assert all(row["geography"]["id"].startswith("5001900US") for row in translated)
        return
    with pytest.raises(ValueError, match=f"on the {fact_plan} plan") as refusal:
        translate_congressional_district_facts_to_current_vintage(facts, crosswalk)
    assert f"maps the {source_plan} plan" in str(refusal.value)
    shipped = fact_plan in PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES
    assert ("The package ships it" in str(refusal.value)) == shipped


def test_a_crosswalk_of_two_source_plans_is_refused(tmp_path) -> None:
    path = tmp_path / "crosswalk.csv"
    path.write_text(
        "source_geography_id,target_geography_id,weight\n"
        "5001700US3000,5001900US3001,1\n"
        "5001800US3001,5001900US3001,1\n"
    )
    with pytest.raises(ValueError, match="must all be on one plan"):
        load_congressional_district_vintage_crosswalk(path)


def test_packaged_crosswalk_uses_north_carolinas_2019_plan_for_the_117th() -> None:
    # North Carolina's 117th districts are its 2019 plan. Their 2020
    # populations in the crosswalk must match the General Assembly's official
    # figures within 0.5% (the registry's build tolerance). The earlier
    # crosswalk, which read NC's 2016 plan from the 2020 BAF layer, missed
    # them by up to 7.55% (district 1), with 10 of 13 districts beyond 0.5%.
    frame = _packaged_crosswalk("117th_congress")
    source = frame["source_geography_id"].astype(str)
    north_carolina = frame[source.str.startswith("5001700US37")]
    totals = (
        north_carolina.groupby(north_carolina["source_geography_id"].str[-2:])[
            "pair_population"
        ]
        .sum()
        .to_dict()
    )
    assert sorted(totals) == sorted(NCGA_2020_POPULATION_2019_PLAN)
    for district, official in NCGA_2020_POPULATION_2019_PLAN.items():
        assert abs(totals[district] - official) <= 0.005 * official, district


@_PACKAGED_PLANS
def test_packaged_crosswalk_conserves_national_and_state_population(
    source_plan: str,
) -> None:
    # Runs without the registry NPZ: the packaged CSV alone must carry every
    # 2020 resident exactly once, never pair districts across state lines, and
    # agree with its build receipt and the registry's national total.
    from microcosm.build.us_runtime.cd_plan_registry import (
        packaged_us_cd_plan_registry_provenance,
    )

    frame = _packaged_crosswalk(source_plan)
    source_state = frame["source_geography_id"].astype(str).str[9:11]
    target_state = frame["target_geography_id"].astype(str).str[9:11]
    assert (source_state == target_state).all()

    by_state = {
        state: int(total)
        for state, total in frame.groupby(source_state)["pair_population"].sum().items()
    }
    conservation = _packaged_provenance(source_plan)["diagnostics"][
        "state_conservation"
    ]
    assert by_state == {
        state: int(row["state_population"]) for state, row in conservation.items()
    }
    assert all(int(row["unmatched_population"]) == 0 for row in conservation.values())
    assert len(by_state) == 51
    national = sum(by_state.values())
    assert national == packaged_us_cd_plan_registry_provenance()["population"]
    assert national == 331_449_281
    # 2020 Census resident populations (P.L. 94-171) for a few states.
    for state, population in {
        "01": 5_024_279,
        "02": 733_391,
        "06": 39_538_223,
        "36": 20_201_249,
        "48": 29_145_505,
    }.items():
        assert by_state[state] == population, state


@pytest.mark.skipif(
    not __import__("os").environ.get("MICROCOSM_US_CD_PLAN_REGISTRY"),
    reason="set MICROCOSM_US_CD_PLAN_REGISTRY to a built registry to rebuild",
)
def test_packaged_crosswalk_rebuilds_exactly_from_the_registry() -> None:
    import os

    from microcosm.build.us_runtime.cd_plan_registry import (
        load_pinned_us_cd_plan_registry,
    )

    registry = load_pinned_us_cd_plan_registry(
        os.environ["MICROCOSM_US_CD_PLAN_REGISTRY"]
    )
    blocks = registry.block_geoid.tolist()
    rows, _ = build_cd_vintage_crosswalk_rows(
        old_cd_by_block={
            b: f"{d % 100:02d}"
            for b, d in zip(
                blocks, registry.plans["117th_congress"].tolist(), strict=True
            )
        },
        current_cd_by_block={
            b: f"{d % 100:02d}"
            for b, d in zip(
                blocks, registry.plans["119th_congress"].tolist(), strict=True
            )
        },
        block_population=dict(zip(blocks, registry.population.tolist(), strict=True)),
        source_prefix="5001700US",
    )
    packaged = _packaged_crosswalk("117th_congress")
    rebuilt = {
        (row["source_geography_id"], row["target_geography_id"]): row["pair_population"]
        for row in rows
    }
    assert rebuilt == {
        (s, t): int(p)
        for s, t, p in zip(
            packaged["source_geography_id"],
            packaged["target_geography_id"],
            packaged["pair_population"],
            strict=True,
        )
    }
