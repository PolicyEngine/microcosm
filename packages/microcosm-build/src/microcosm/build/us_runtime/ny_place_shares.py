"""Experimental New York Historic Table 2 split for the county surface.

Full-year residents' TY2024 New York AGI bands proxy TY2023 federal AGI
bands. Only the shares transfer. All Places includes suppressed non-city
cells, so the rest of the state is the complement of the five boroughs.
"""

import math
from dataclasses import replace

from microcosm.build.cross_grain import CrossGrainBridge, cross_grain_metadata
from microcosm.build.cross_grain_controls import RECONCILED, SurfaceRow
from microcosm.build.us_runtime.geography_ladder import US_NYC_COUNTY_FIPS
from microcosm.build.us_runtime.target_nesting import (
    COUNTY_PREFIX,
    NestedSurface,
    geography_id,
    run_pass,
)
from microcosm.calibrate import HierarchyGeography, HierarchyNode

NY_PLACE_SHARES_FAMILY = "ny_place_shares"
_PASS = "historic_table_2_ny_vs_dtf_places"
_STATE = "0400000US36"
_PREFIX = "ny_dtf.ty2024.pit_summary_dataset_2.full_year_resident."
_BANDS = {
    (200_000, 500_000): ("200000_to_249999", "250000_to_499999"),
    (500_000, 1_000_000): ("500000_to_999999",),
    (1_000_000, math.inf): ("1000000_and_over",),
}
_MEASURES = {
    "return_count": "return_count",
    "adjusted_gross_income": "federal_adjusted_gross_income",
}


def _dtf_values(facts):
    areas = {
        _STATE: "state",
        **{f"{COUNTY_PREFIX}{code}": "county" for code in US_NYC_COUNTY_FIPS},
    }
    required = {
        (_PREFIX + band, measure, area)
        for bands in _BANDS.values()
        for band in bands
        for measure in _MEASURES.values()
        for area in areas
    }
    values = {}
    for fact in facts:
        geography = fact["geography"]
        area = geography["id"]
        key = (
            fact["layout"]["record_set_id"],
            fact["observed_measure"]["source_measure_id"],
            area,
        )
        if key not in required:
            continue
        if geography["level"] != areas[area]:
            raise ValueError(f"New York DTF fact has an invalid geography for {key}.")
        if key in values:
            raise ValueError(f"Duplicate New York DTF fact for {key}.")
        value = fact.get("value")
        if (
            type(value) is not int
            or value < 0
            or fact.get("value_type") == "suppressed"
        ):
            raise ValueError(
                f"New York DTF fact for {key} requires a nonnegative integer "
                "value and cannot be suppressed."
            )
        values[key] = value
    if missing := required - values.keys():
        key = min(missing)
        raise ValueError(f"Missing New York DTF {areas[key[2]]} fact for {key}.")
    return values


def _band_parents(state_specs):
    parents = {}
    for spec in state_specs:
        metadata = spec.metadata
        measure = metadata.get("source_measure_id")
        if (
            spec.family != "irs_soi"
            or metadata.get("ledger_geography_level") != "state"
            or metadata.get("ledger_geography_id") != _STATE
            or metadata.get("requires_state_agi_band_rebase") != "true"
            or measure not in _MEASURES
        ):
            continue
        band = (float(metadata["agi_lower_bound"]), float(metadata["agi_upper_bound"]))
        if band[0] < 200_000:
            continue
        if str(metadata.get("source_period")) != "2023":
            raise ValueError("New York place shares require TY2023 state controls.")
        if band not in _BANDS:
            raise ValueError(f"No New York DTF band matches Historic Table 2 {band}.")
        if (band, measure) in parents:
            raise ValueError(f"Duplicate New York state parent for {band}, {measure}.")
        parents[band, measure] = spec
    return parents


def ny_place_share_surface(state_specs, facts, county_populations) -> NestedSurface:
    """Make two county groups under each of six existing New York controls."""

    city = set(map(int, US_NYC_COUNTY_FIPS))
    counties = {code for code in county_populations if code // 1000 == 36}
    if counties != set(range(36001, 36124, 2)):
        raise ValueError(
            "New York place shares require the exact 62 New York counties."
        )
    cells = (
        ("nyc", "New York City", city),
        ("rest_of_ny", "Rest of New York State", counties - city),
    )
    values = _dtf_values(facts)
    parents = _band_parents(state_specs)
    state_area = geography_id("state", _STATE)
    areas = tuple(geography_id("county", code) for code, _, _ in cells)
    expected, bridges, blocks, rows = {}, [], [], []
    for band, parts in _BANDS.items():
        record_sets = [_PREFIX + part for part in parts]
        for measure, dtf_measure in _MEASURES.items():
            parent = parents.get((band, measure))
            if parent is None:
                raise ValueError(
                    f"New York band {band} has no state parent for {measure}."
                )
            total = sum(values[key, dtf_measure, _STATE] for key in record_sets)
            city_value = sum(
                values[key, dtf_measure, f"{COUNTY_PREFIX}{county}"]
                for key in record_sets
                for county in US_NYC_COUNTY_FIPS
            )
            if not 0 < city_value < total:
                raise ValueError(
                    f"New York DTF NYC share for {band}, {dtf_measure} must be "
                    f"in (0, 1), got {city_value} / {total}."
                )
            lower_id = f"ny_dtf|{parent.name}"
            bridges.append(
                CrossGrainBridge(
                    bridge_id=f"{_PASS}:{lower_id}",
                    concept="irs_soi",
                    higher_target_ids=(parent.name,),
                    lower_side=lower_id,
                )
            )
            expected[lower_id] = {state_area: frozenset(areas)}
            rows.append(
                SurfaceRow("state", state_area, parent.name, float(parent.value))
            )
            raw_values = (city_value, total - city_value)
            blocks.append(
                (parent, dtf_measure, record_sets, total, raw_values, len(rows))
            )
            for area, raw in zip(areas, raw_values, strict=True):
                rows.append(SurfaceRow("county", area, lower_id, float(raw)))

    outcomes, operator_receipt = run_pass(
        _PASS,
        rows,
        bound_higher_targets=[parent.name for parent in parents.values()],
        legs=dict.fromkeys(areas, state_area),
        bridges=bridges,
        expected_members=expected,
    )
    specs, receipts = [], []
    for parent, measure, record_sets, total, raw_values, start in blocks:
        children = []
        for (code, label, members), raw, outcome in zip(
            cells, raw_values, outcomes[start : start + len(cells)], strict=True
        ):
            if outcome.status != RECONCILED:
                raise ValueError(f"Failed to reconcile {label} under {parent.name}.")
            name = f"{code}__{parent.name}"
            geoid = f"ny_dtf:{code}"
            metadata = {
                **parent.metadata,
                "ledger_geography_level": "county",
                "ledger_geography_id": geoid,
                "ledger_geography_vintage": "2024",
                "county_label": label,
                **cross_grain_metadata(
                    value_before=raw,
                    factor=outcome.factor,
                    control=outcome.control,
                    parent=parent.name,
                    members=sorted(map(str, members)),
                ),
            }
            hierarchy = parent.hierarchy
            if hierarchy is not None:
                hierarchy = replace(
                    hierarchy,
                    geography=HierarchyGeography(geoid, label, "county"),
                    target=HierarchyNode(name, f"{hierarchy.target.label}, {label}"),
                )
            specs.append(
                replace(
                    parent,
                    name=name,
                    measure=name,
                    value=outcome.value,
                    se=None,
                    family=NY_PLACE_SHARES_FAMILY,
                    metadata=metadata,
                    hierarchy=hierarchy,
                    source=f"{parent.source}; NY DTF 2024 place share",
                )
            )
            children.append(
                {
                    "name": name,
                    "share": raw / total,
                    "source_value": raw,
                    "target": outcome.value,
                }
            )
        receipts.append(
            {
                "parent": parent.name,
                "dtf_record_sets": record_sets,
                "dtf_measure": measure,
                "dtf_all_places": total,
                "children": children,
            }
        )
    return NestedSurface(
        tuple(specs),
        {
            "family": NY_PLACE_SHARES_FAMILY,
            "county_targets": len(specs),
            "blocks": receipts,
        },
        operator_receipt,
    )
