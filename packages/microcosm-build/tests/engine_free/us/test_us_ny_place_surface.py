"""Invented state controls and 48 DTF inputs for the New York county groups."""

from dataclasses import replace

import pytest

from microcosm.build.cross_grain import PARENT_KEY
from microcosm.build.us_runtime.ny_place_shares import ny_place_share_surface
from microcosm.build.us_runtime.target_nesting import cell_members
from microcosm.calibrate import TargetSpec

_NYC = (36005, 36047, 36061, 36081, 36085)
_COUNTIES = dict.fromkeys(range(36001, 36124, 2), 100.0)


def _ny_band_parents():
    parents = []
    for lower, upper in ((200000, 500000), (500000, 1000000), (1000000, "inf")):
        for measure in ("return_count", "adjusted_gross_income"):
            name = f"ht2_ny_{lower}_{measure}"
            count = measure == "return_count"
            parents.append(
                TargetSpec(
                    name=name,
                    entity="household",
                    measure=name,
                    value=1000 if count else lower * 1200,
                    period=2024,
                    source="fixture state SOI",
                    family="irs_soi",
                    metadata={
                        "ledger_geography_level": "state",
                        "ledger_geography_id": "0400000US36",
                        "state_fips": "36",
                        "source_measure_id": measure,
                        "source_period": "2023",
                        "ledger_measure_unit": "count" if count else "usd",
                        "variable": "count" if count else measure,
                        "requires_state_agi_band_rebase": "true",
                        "agi_lower_bound": str(lower),
                        "agi_upper_bound": str(upper),
                        "filing_status": "All",
                    },
                )
            )
    return parents


def _ny_dtf_facts():
    bands = (
        "200000_to_249999",
        "250000_to_499999",
        "500000_to_999999",
        "1000000_and_over",
    )
    for index, band in enumerate(bands, 1):
        for measure, scale, step in (
            ("return_count", 1, 2),
            ("federal_adjusted_gross_income", 1_000_000, 3),
        ):
            boroughs = {f"0500000US{code}": index * step * scale for code in _NYC}
            for area, value in (
                ("0400000US36", (100 + 10 * index) * scale),
                *boroughs.items(),
            ):
                yield {
                    "schema_version": "chronicle.consumer_fact.v5",
                    "geography": {
                        "id": area,
                        "level": "state" if area == "0400000US36" else "county",
                        "vintage": "2024",
                    },
                    "layout": {
                        "record_set_id": (
                            "ny_dtf.ty2024.pit_summary_dataset_2.full_year_resident."
                            + band
                        )
                    },
                    "period": {"type": "tax_year", "value": 2024},
                    "observed_measure": {"source_measure_id": measure},
                    "value": value,
                }


def test_ny_place_shares_nest_distinct_measure_shares():
    parents = _ny_band_parents()
    surface = ny_place_share_surface(parents, _ny_dtf_facts(), {**_COUNTIES, 1001: 50})
    assert len(surface.specs) == 12
    shares = (30 / 230, 45 / 230, 30 / 130, 45 / 130, 40 / 140, 60 / 140)
    for i, (parent, share, block) in enumerate(
        zip(parents, shares, surface.receipt["blocks"], strict=True)
    ):
        city, rest = surface.specs[2 * i : 2 * i + 2]
        assert city.value == pytest.approx(parent.value * share)
        assert city.value + rest.value == pytest.approx(parent.value)
        assert block["parent"] == parent.name
        assert block["children"][0]["share"] == pytest.approx(share)
        assert set(cell_members(city.metadata)) == set(_NYC)
        assert set(cell_members(rest.metadata)) == set(_COUNTIES) - set(_NYC)
        for child in (city, rest):
            assert child.metadata[PARENT_KEY] == parent.name
            assert child.family == "ny_place_shares"
            assert "county_fips" not in child.metadata


@pytest.mark.parametrize("missing", [36001, 36005, 36123])
def test_ny_place_shares_refuse_wrong_counties(missing):
    counties = _COUNTIES.copy()
    counties[36125] = counties.pop(missing)
    with pytest.raises(ValueError, match="exact 62"):
        ny_place_share_surface(_ny_band_parents(), _ny_dtf_facts(), counties)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing borough", "Missing New York DTF county fact.*36005"),
        ("duplicate borough", "Duplicate New York DTF fact.*36005"),
        ("negative borough", "nonnegative integer"),
        ("suppressed borough", "cannot be suppressed"),
        ("wrong geography level", "invalid geography.*36005"),
        ("missing state", "Missing New York DTF state fact"),
        ("zero share", "must be in"),
        ("whole share", "must be in"),
        ("above one", "must be in"),
        ("missing parent", "has no state parent"),
        ("unmapped band", "No New York DTF band matches Historic Table 2"),
        ("duplicate parent", "Duplicate New York state parent"),
        ("wrong year", "TY2023"),
        ("short ladder", "exact 62"),
    ],
)
def test_ny_place_shares_refuse_an_incomplete_or_invalid_block(case, message):
    parents = _ny_band_parents()
    facts = list(_ny_dtf_facts())
    populations = _COUNTIES.copy()
    if case == "missing borough":
        del facts[1]
    elif case == "duplicate borough":
        facts.append(facts[1])
    elif case == "negative borough":
        facts[1]["value"] = -1
    elif case == "suppressed borough":
        facts[1]["value_type"] = "suppressed"
    elif case == "wrong geography level":
        facts[1]["geography"]["level"] = "state"
    elif case == "missing state":
        del facts[0]
    elif case == "zero share":
        for fact in facts[-5:]:
            fact["value"] = 0
    elif case in {"whole share", "above one"}:
        facts[-6]["value"] = sum(row["value"] for row in facts[-5:]) - (
            case == "above one"
        )
    elif case == "missing parent":
        parents.pop()
    elif case in {"unmapped band", "wrong year"}:
        key = "source_period" if case == "wrong year" else "agi_upper_bound"
        parents[0] = replace(
            parents[0], metadata={**parents[0].metadata, key: "300000"}
        )
    elif case == "duplicate parent":
        parents.append(replace(parents[0], name="second_parent"))
    elif case == "short ladder":
        del populations[36123]
    with pytest.raises(ValueError, match=message):
        ny_place_share_surface(parents, facts, populations)


def test_ny_place_share_materialization_preserves_parents_and_records_pin(
    tmp_path, monkeypatch
):
    import hashlib
    import json
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd
    from scipy import sparse

    from microcosm.build.us_runtime import ny_place_share_facts as source
    from test_support.microcosm_build.us_acs_local_release_tool import load_tool_module

    module = load_tool_module()
    county = module.county_surface
    path = tmp_path / "ny.jsonl"
    data = b"".join(json.dumps(row).encode() + b"\n" for row in _ny_dtf_facts())
    path.write_bytes(data)
    pin = replace(
        source.load_us_chronicle_ny_place_share_facts_pin(),
        facts_sha256=hashlib.sha256(data).hexdigest(),
        fact_row_count=48,
    )
    monkeypatch.setattr(
        source, "load_us_chronicle_ny_place_share_facts_pin", lambda: pin
    )
    monkeypatch.setattr(county, "county_validation_design", lambda *_: {})
    monkeypatch.setattr(county, "household_validation_measures", lambda _: ({}, {}))
    monkeypatch.setattr(county, "_write_validation_inputs", lambda *_: {})
    parents = _ny_band_parents()
    households = pd.DataFrame(
        {
            "state_fips": [36, 36],
            "county_fips_2023": [36005, 36001],
            "household_spine": ["asec_puf", "asec_puf"],
        }
    )
    frame = SimpleNamespace(table=lambda _: households)
    values = np.arange(1, 13, dtype=np.float32).reshape(6, 2)
    materialized = SimpleNamespace(
        compiled_specs=parents, matrix=sparse.csr_array(values)
    )
    populations = {"county": _COUNTIES}
    for enabled in (False, True):
        args = SimpleNamespace(
            checkpoint_dir=tmp_path,
            county_column="county_fips_2023",
            sample_fraction=0.01,
            allow_partial_geography=False,
            soi_mode="state_county",
            geographies="state,county",
            families="soi,ny_place_shares" if enabled else "soi",
            ny_place_share_facts=path if enabled else None,
            target_weight_rule="concept_budget",
        )
        surface = module.AdminSurface(
            SimpleNamespace(specs=parents),
            [],
            {},
            county_facts=SimpleNamespace(rows=[]),
            county_receipts={
                "soi": {},
                "households": {
                    "family": county.ACS_HOUSEHOLDS_FAMILY,
                    "source_measure_id": "households",
                    "new_state_targets": 0,
                    "county_targets": 0,
                },
            },
        )
        county.prepare_run(args, ["state", "county"], populations, surface=surface)
        specs, matrix = county.attach_surface(
            surface, materialized, frame, populations, args
        )
        assert specs[:6] == parents
        np.testing.assert_array_equal(matrix.toarray()[:6], values)
        identity = county.run_metadata(args, {"fraction": 0.1, "salt": "2057"})
        recipe = county.refresh_recipe("run", identity)
        assert ("--ny-place-share-facts" in recipe) == enabled
        county.check_place_share_checkpoint(args, identity)
        if not enabled:
            assert len(specs) == 6
            assert "ny_place_share_facts" not in identity
            continue
        assert identity["ny_place_share_facts"]["facts_sha256"] == pin.facts_sha256
        assert surface.soi_receipt["ny_place_shares"]["county_targets"] == 12
        assert len(specs) == 18
        children = matrix.toarray()[6:].reshape(6, 2, 2)
        np.testing.assert_array_equal(children.sum(axis=1), values)
        np.testing.assert_array_equal(children[:, 0, 0], values[:, 0])


@pytest.fixture
def county_surface():
    from test_support.microcosm_build.us_acs_local_release_tool import load_tool_module

    return load_tool_module().county_surface


@pytest.fixture
def place_records(county_surface):
    surface = ny_place_share_surface(_ny_band_parents(), _ny_dtf_facts(), _COUNTIES)
    return [
        dict(county_surface.target_record(spec), role=role)
        for spec, role in zip(surface.specs, ["train", "holdout"] * 6, strict=True)
    ]


def _county_cells(county_surface, records):
    import numpy as np
    import pandas as pd

    households = pd.DataFrame(
        {
            county_surface.COUNTY_COLUMN: list(_COUNTIES),
            "state_fips": 36,
            "household_spine": county_surface.ACS_SPINE,
            "household_source_id": list(_COUNTIES),
        }
    )
    # With zero estimates, every positive target has 100% relative error.
    return county_surface.reliability_report(
        households,
        records,
        np.zeros((len(records), len(households))),
        final_weights=np.ones(len(households)),
    )["counties"]


def test_place_shares_leave_all_county_cells_unchanged(county_surface, place_records):
    records = [
        {
            "name": f"local_{code}",
            "geography_level": "county",
            "county_fips": code,
            "family": "irs_soi",
            "role": "holdout",
            "value": 0,
        }
        for code in _COUNTIES
    ]
    baseline = _county_cells(county_surface, records)
    assert _county_cells(county_surface, records + place_records) == baseline


def test_other_combined_target_counts_for_each_member(county_surface):
    record = {
        "name": "combined",
        "geography_level": "county",
        county_surface.MEMBERS_KEY: "36005,36047",
        "family": "irs_soi",
        "role": "holdout",
        "value": 100,
    }
    cells = _county_cells(county_surface, [record])
    for code in ("36005", "36047"):
        assert cells[code]["holdout"]["n_targets"] == 1
        assert cells[code]["grade_error"] == 1
        assert cells[code]["grade_driver"] == "holdout:combined"


def test_place_share_alone_gives_no_county_grade_evidence(
    county_surface, place_records
):
    cells = _county_cells(county_surface, [place_records[1]])
    assert cells["36001"] == _county_cells(county_surface, [])["36001"]
    assert cells["36001"]["grade"] == "U"
