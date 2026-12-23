"""UK Ledger target-reference compilation and materialization helpers."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from importlib import resources as importlib_resources
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.country_spec import load_country_spec
from microcosm.build.cross_grain import (
    CrossGrainBridge,
    CrossGrainRule,
    apply_cross_grain_partitions,
    apply_cross_grain_reconciliation,
)
from microcosm.build.ledger_targets import (
    LedgerFactIndex,
    LedgerTargetReference,
    compile_ledger_target_references,
    reference_fact_selectors,
    restamp_reference_period,
    selected_fact_filter,
)
from microcosm.build.target_materialization import (
    ENGINE_PERIOD_COLUMN_PREFIX,
    TargetMaterializationResult,
    materialize_target_bindings,
)
from microcosm.build.uk_runtime.bus_fare_pricing import bus_journey_appliers
from microcosm.build.uk_runtime.cgt_calibration import (
    uk_cgt_annual_exempt_amount,
    uk_cgt_dated_measure_year,
)
from microcosm.build.uk_runtime.cross_grain_declarations import (
    assert_uk_cross_grain_coverage,
    load_uk_cross_grain_declarations,
    uk_cross_grain_bridges,
    uk_cross_grain_grain,
    uk_cross_grain_partitions,
    uk_fanout_sum_bridges,
)
from microcosm.build.uk_runtime.domestic_energy_targets import (
    domestic_energy_appliers,
)
from microcosm.build.uk_runtime.geography_ladder import UK_ENGLAND_WALES_REGION_CODES
from microcosm.build.uk_runtime.hmrc_company_car_statistics import (
    company_car_dated_benefit_year,
)
from microcosm.build.uk_runtime.hmrc_uprating import hmrc_uprating_appliers
from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows
from microcosm.build.uk_runtime.local_target_census import family_for_metric
from microcosm.build.uk_runtime.local_targets import (
    AREA_TYPE_TO_LEDGER_GEOGRAPHY_LEVEL,
    load_uk_local_geography_contract,
    metric_names,
)
from microcosm.build.uk_runtime.national_frame import UK_TIME_PERIOD_METADATA_KEY
from microcosm.build.uk_runtime.off_surface_cells import (
    uk_membership_bound_areas,
    uk_off_surface_frame_rows,
    uk_signed_cells_off_the_surface,
)
from microcosm.build.uk_runtime.scotland_brma_la_overlap import (
    load_uk_scotland_brma_la_overlap,
    scotland_brma_council_overlaps,
)
from microcosm.build.uk_runtime.target_sets import (
    OFF_CALIBRATION_LINE,
    uk_calibration_line_selection,
    uk_calibration_lines,
)
from microcosm.build.uk_runtime.tenure_drift import tenure_drift_appliers
from microcosm.build.uk_runtime.uc_source_periods import (
    validate_uc_source_month_coverage,
)
from microcosm.build.uk_runtime.uprating_holds import (
    uk_register_entry_is_signed,
    uk_value_before_uprating,
)
from microcosm.calibrate import TargetRegistry, TargetSpec
from microcosm.calibrate.geography_constants import (
    UK_REGION_TIER,
    UK_REGION_TIER_ENUM,
)
from microcosm.calibrate.target_sets import select_target_set
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)


@dataclass(frozen=True)
class UKLedgerTargetCompilation:
    """Compiled UK Ledger target registry and unsupported-reference report."""

    registry: TargetRegistry
    unsupported: tuple[dict[str, str], ...]


LOCAL_REGISTRY_PARITY_FIXTURE_RESOURCE = "local_registry_parity_fixture_2025.json"
UK_LOCAL_TARGET_REFERENCE_MEMBERSHIP_RESOURCE = "local_target_reference_membership.json"
UK_POPULATION_TARGETS_RESOURCE = "uk_population_targets.json"
UK_NATIONAL_TARGET_GEOGRAPHY_LEVELS = frozenset({"country", "region"})
_UK_LOCAL_FIXTURE_METRIC_ALIASES = {
    f"voa/council_tax/{band}": f"council_tax/band_{band.lower()}" for band in "ABCDEFGH"
}
UK_CENSUS_HOUSEHOLDS_TARGET_ID = "ons.census.households"
#: The census household partition member the meter share divides
#: (microcosm#1207): it takes the grain's census uprating as tenure does.
UK_GAS_CONNECTED_HOUSEHOLDS_TARGET_ID = "desnz.subnational.gas_connected_households"


#: Every region-tier code is a leg of its own; the national parents cover the
#: tier members they contain (microcosm#905).
UK_REGION_TIER_CODES: tuple[str, ...] = tuple(code for _, code in UK_REGION_TIER)
_UK_ENGLISH_REGION_CODES: tuple[str, ...] = tuple(
    code for level, code in UK_REGION_TIER if level == "region"
)
_UK_NATION_LEG_BY_PREFIX = {
    "W": "W92000004",
    "S": "S92000003",
    "N": "N92000002",
}


@functools.lru_cache(maxsize=1)
def _uk_crosswalk_region_by_area() -> Mapping[str, str]:
    """Area id -> region-tier code from the committed local-area crosswalk.

    Cached for the process (the resolver runs per surface row); a test that
    monkeypatches the crosswalk loader clears it with ``cache_clear()``.
    """

    mapping: dict[str, str] = {}
    levels = load_uk_local_area_crosswalk().get("levels") or {}
    for level, payload in levels.items():
        by_area = payload.get("region_code_by_area") if payload else None
        if not isinstance(by_area, Mapping) or not by_area:
            raise ValueError(
                f"UK local area crosswalk level {level!r} carries no "
                "region_code_by_area; regenerate it from the ladder "
                "(tools/generate_uk_local_area_crosswalk.py)."
            )
        for area_id, region in by_area.items():
            previous = mapping.setdefault(str(area_id), str(region))
            if previous != str(region):
                raise ValueError(
                    f"UK local area crosswalk maps {area_id!r} to both "
                    f"{previous!r} and {region!r}."
                )
    return MappingProxyType(mapping)


def uk_cross_grain_leg_of_area(
    area_region_codes: Mapping[str, str] | None = None,
) -> Callable[[str], str]:
    """Build the leg resolver for one run (microcosm#905).

    A region-tier code is its own leg. A Welsh, Scottish or Northern Irish
    area maps to its nation by GSS prefix: the tier does not subdivide the
    nations. An English constituency or authority resolves through
    ``area_region_codes`` — the run's ladder-derived membership when the
    caller has a ladder in hand, otherwise the committed crosswalk's — and an
    English code the mapping does not carry refuses rather than falling back
    to an ``England`` leg that no control covers.
    """

    def leg_of_area(area_code: str) -> str:
        code = str(area_code).strip()
        if not code:
            raise ValueError("UK cross-grain area code must not be blank.")
        if code in UK_REGION_TIER_CODES:
            return code
        prefix = code[0].upper()
        nation = _UK_NATION_LEG_BY_PREFIX.get(prefix)
        if nation is not None:
            return nation
        if prefix != "E":
            raise ValueError(
                f"Unknown UK area code prefix {prefix!r} for code {code!r}."
            )
        mapping = (
            _uk_crosswalk_region_by_area()
            if area_region_codes is None
            else area_region_codes
        )
        region = mapping.get(code)
        if region is None:
            source = (
                "the local-area crosswalk"
                if area_region_codes is None
                else "the run's ladder membership"
            )
            raise ValueError(
                f"UK cross-grain area code {code!r} is not in {source}, so it "
                "has no region-tier leg."
            )
        return str(region)

    return leg_of_area


#: The committed-crosswalk resolver: the standing rule's default, and the one
#: the leg licences derive from.
_uk_cross_grain_leg_of_area = uk_cross_grain_leg_of_area()

_UK_CROSS_GRAIN_DECLARATIONS = load_uk_cross_grain_declarations()
#: Country (UK, GB, England and Wales) > nation > region > the two local
#: grains (microcosm#1123): a nation row on England's code sits between the
#: UK row and the English regions; Wales, Scotland and Northern Ireland are
#: one leg each at whichever of the nation or region tier their family binds.
UK_CROSS_GRAIN_GRAIN_PRECEDENCE: tuple[str, ...] = tuple(
    _UK_CROSS_GRAIN_DECLARATIONS["grain_precedence"]
)
UK_CROSS_GRAIN_PARENT_GEOGRAPHY_LEGS: dict[str, tuple[str, ...]] = {
    **{code: (code,) for code in UK_REGION_TIER_CODES},
    "K02000001": UK_REGION_TIER_CODES,
    "K03000001": (*_UK_ENGLISH_REGION_CODES, "W92000004", "S92000003"),
    "K04000001": (*_UK_ENGLISH_REGION_CODES, "W92000004"),
    "E92000001": _UK_ENGLISH_REGION_CODES,
}
#: The bridges live in ``uk/cross_grain_declarations.json`` with their
#: reasons; the country-spec fingerprint covers the file.
UK_CROSS_GRAIN_BRIDGES = uk_cross_grain_bridges(_UK_CROSS_GRAIN_DECLARATIONS)
UK_CROSS_GRAIN_PARTITIONS = uk_cross_grain_partitions(_UK_CROSS_GRAIN_DECLARATIONS)
UK_FANOUT_SUM_BRIDGES = uk_fanout_sum_bridges(_UK_CROSS_GRAIN_DECLARATIONS)
UK_CROSS_GRAIN_RULE = CrossGrainRule(
    grain_precedence=UK_CROSS_GRAIN_GRAIN_PRECEDENCE,
    signature_fields=tuple(_UK_CROSS_GRAIN_DECLARATIONS["signature_fields"]),
    bridges=UK_CROSS_GRAIN_BRIDGES,
    leg_of_area=_uk_cross_grain_leg_of_area,
    parent_geography_legs=UK_CROSS_GRAIN_PARENT_GEOGRAPHY_LEGS,
    # Country, nation and region rows control the grains below them. With no
    # control-tier row in a group the operator keeps the standing
    # single-winner rule, so a local-only family still reconciles authorities
    # to constituencies over their legs, as it did before the region tier.
    control_grains=tuple(_UK_CROSS_GRAIN_DECLARATIONS["control_grains"]),
)


@functools.lru_cache(maxsize=1)
def uk_cross_grain_coverage_receipt() -> dict[str, Any]:
    """The enforced coverage check over the committed contract (#1123).

    Refuses an undeclared multi-grain overlap or local target without a
    control; the receipt lists the gaps the doctrine-exception ledger still
    tolerates.
    """

    return assert_uk_cross_grain_coverage(_uk_contract_targets(national_only=False))


#: The incumbent's regional row spellings: ``ons/<slug>_age_<lo>_<hi>`` uses
#: these slugs, ``voa/council_tax/<REGION>/<band>`` the spine's enum names.
_UK_INCUMBENT_REGION_SLUG_CODES: dict[str, str] = {
    "north_east": "E12000001",
    "north_west": "E12000002",
    "yorkshire_and_the_humber": "E12000003",
    "east_midlands": "E12000004",
    "west_midlands": "E12000005",
    "east": "E12000006",
    "london": "E12000007",
    "south_east": "E12000008",
    "south_west": "E12000009",
    "wales": "W92000004",
    "scotland": "S92000003",
    "northern_ireland": "N92000002",
}
_UK_INCUMBENT_REGION_ENUM_CODES: dict[str, str] = {
    enum: code for code, enum in UK_REGION_TIER_ENUM.items()
}


def align_uk_national_registry_parity_fixture(
    fixture: Mapping[str, Any],
) -> dict[str, Any]:
    """Align the incumbent's regional rows to the region-tier reference names.

    The incumbent measures ``ons/london_age_0_9`` and
    ``voa/council_tax/LONDON/A``; the region tier names the same cells
    ``ons.population.age_0_9_by_region@E12000007`` and
    ``voa.council_tax_stock.band_a@E12000007`` (microcosm#905). Renaming the
    fixture rows lets the compile-parity receipt compare values instead of
    recording 189 ``fixture_only`` rows against 189 ``ledger_only`` rows.
    Rows that are not regional cells pass through untouched.
    """

    rows: list[dict[str, Any]] = []
    for row in fixture.get("rows", ()):
        if not isinstance(row, Mapping):
            rows.append(row)
            continue
        updated = dict(row)
        aligned = _uk_region_tier_fixture_name(str(updated.get("name") or ""))
        if aligned is not None:
            updated["name"] = aligned
            updated["measure"] = aligned
            updated["contract_target_id"] = aligned.split("@", 1)[0]
        rows.append(updated)
    result = dict(fixture)
    result["rows"] = rows
    return result


def _uk_region_tier_fixture_name(name: str) -> str | None:
    if name.startswith("ons/") and "_age_" in name:
        slug, _, band = name.removeprefix("ons/").partition("_age_")
        code = _UK_INCUMBENT_REGION_SLUG_CODES.get(slug)
        lower, _, upper = band.partition("_")
        if code is None or not (lower.isdigit() and upper.isdigit()):
            return None
        return f"ons.population.age_{lower}_{upper}_by_region@{code}"
    if name.startswith("voa/council_tax/"):
        parts = name.removeprefix("voa/council_tax/").split("/")
        if len(parts) != 2:
            return None
        region, band = parts
        code = _UK_INCUMBENT_REGION_ENUM_CODES.get(region)
        if code is None:
            return None
        suffix = "total" if band == "total" else f"band_{band.lower()}"
        if band != "total" and band not in tuple("ABCDEFGH"):
            return None
        if code.startswith("E12"):
            # The English region cells are composed from the MHCLG taxbase
            # authority rows (microcosm#929); the incumbent's VOA rows are the
            # same concept on the valuation-list basis.
            return f"mhclg.council_tax_stock.{suffix}@{code}"
        if code == "W92000004":
            # Wales is one country row per band from the StatsWales CT1 return.
            return f"welshgov.council_tax_stock.{suffix}"
    return None


def align_uk_local_registry_parity_fixture(
    fixture: Mapping[str, Any],
) -> dict[str, Any]:
    """Align incumbent local metric names to the Microcosm contract ids.

    The incumbent fixture is extracted from the old runtime's metric columns
    (``hmrc/self_employment_income/amount@...``). The local Ledger registry is
    contract-named (``hmrc.self_employment_income.amount@...``). In-contract
    fixture rows are therefore renamed for comparison; out-of-contract metrics
    deliberately remain fixture-only so the signed receipt records the ruled
    exclusions.
    """

    # The contract is read and checked once for the whole fixture, not once
    # per row: the local fixture has tens of thousands of rows.
    metric_targets = _uk_local_metric_targets()
    rows: list[dict[str, Any]] = []
    for row in fixture.get("rows", ()):
        if not isinstance(row, Mapping):
            rows.append(row)
            continue
        updated = dict(row)
        metric = str(
            updated.get("metric") or str(updated.get("name", "")).split("@")[0]
        )
        contract_metric = _UK_LOCAL_FIXTURE_METRIC_ALIASES.get(metric, metric)
        name = str(updated.get("name", ""))
        geography_id = str(
            updated.get("geography_id")
            or (name.split("@", 1)[1] if "@" in name else "")
        )
        target_id = _uk_local_metric_target_id(
            contract_metric, geography_id, metric_targets=metric_targets
        )
        if target_id is not None:
            updated["name"] = f"{target_id}@{geography_id}"
            updated["contract_target_id"] = updated["name"]
            updated.setdefault("measure", metric)
        rows.append(updated)
    aligned = dict(fixture)
    aligned["rows"] = rows
    return aligned


def _uk_local_metric_targets() -> dict[str, tuple[tuple[str, tuple[str, ...]], ...]]:
    """Metric name -> the contract targets that measure it, with their scopes.

    One local metric is normally one contract target. Nation-scoped families
    (the council-tax stock by_area rows, microcosm#929: England, Wales and
    Scotland each bind their own return) share a metric name and split the
    roster by GSS code prefix (``area_scope``); such a metric maps to several
    targets whose prefixes must be disjoint, so any area names exactly one.
    """

    contract = load_uk_local_geography_contract()
    entries: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for target in contract.get("targets", ()):
        if not isinstance(target, Mapping):
            continue
        bindings = target.get("bindings")
        if not isinstance(bindings, Mapping):
            continue
        policyengine = bindings.get("policyengine")
        if not isinstance(policyengine, Mapping):
            continue
        metric_name = policyengine.get("metric_name")
        target_id = target.get("target_id")
        if not isinstance(metric_name, str) or not isinstance(target_id, str):
            continue
        scope = target.get("area_scope") or {}
        prefixes = tuple(
            str(prefix)
            for level_rule in scope.values()
            if isinstance(level_rule, Mapping)
            for prefix in level_rule.get("gss_prefixes", ())
        )
        if any(existing == target_id for existing, _ in entries.get(metric_name, ())):
            continue
        entries.setdefault(metric_name, []).append((target_id, prefixes))
    for metric_name, sharers in entries.items():
        if len(sharers) < 2:
            continue
        unscoped = [target_id for target_id, prefixes in sharers if not prefixes]
        if unscoped:
            raise ValueError(
                "UK local geography contract maps metric "
                f"{metric_name!r} to multiple target ids: "
                f"{[target_id for target_id, _ in sharers]!r}; a shared metric "
                "needs a disjoint area_scope on every sharer, "
                f"{unscoped!r} declare none."
            )
        for index, (_, prefixes) in enumerate(sharers):
            for _, other in sharers[index + 1 :]:
                if any(
                    left.startswith(right) or right.startswith(left)
                    for left in prefixes
                    for right in other
                ):
                    raise ValueError(
                        "UK local geography contract maps metric "
                        f"{metric_name!r} to targets whose area scopes overlap: "
                        f"{prefixes!r} and {other!r}."
                    )
    return {metric: tuple(sharers) for metric, sharers in entries.items()}


def _uk_local_metric_target_id(
    metric_name: str,
    area_id: str,
    *,
    metric_targets: Mapping[str, tuple[tuple[str, tuple[str, ...]], ...]] | None = None,
) -> str | None:
    """The contract target measuring ``metric_name`` for ``area_id``.

    ``metric_targets`` is :func:`_uk_local_metric_targets`, passed in by a
    caller that looks up many rows, since building it reads the contract.
    """

    if metric_targets is None:
        metric_targets = _uk_local_metric_targets()
    sharers = metric_targets.get(metric_name)
    if not sharers:
        return None
    if len(sharers) == 1 and not sharers[0][1]:
        return sharers[0][0]
    for target_id, prefixes in sharers:
        if any(area_id.startswith(prefix) for prefix in prefixes):
            return target_id
    return None


def _uk_local_metric_target_ids() -> dict[str, str | dict[str, str]]:
    """Metric name -> target id, or ``{gss_prefix: target_id}`` when scoped."""

    mapping: dict[str, str | dict[str, str]] = {}
    for metric_name, sharers in _uk_local_metric_targets().items():
        if len(sharers) == 1 and not sharers[0][1]:
            mapping[metric_name] = sharers[0][0]
        else:
            mapping[metric_name] = {
                prefix: target_id
                for target_id, prefixes in sharers
                for prefix in prefixes
            }
    return mapping


#: The target period the committed UK references are authored at: the
#: generators' default ``--period``.
UK_TARGET_REFERENCE_PERIOD = 2025

#: The model year the contract's observation periods are written for: the DfE
#: rows read January 2026, the spring term after model year 2025 (microcosm#1095
#: D5). It belongs to the contract, not to the references: authoring them at
#: another period moves their observation periods from it and leaves it alone,
#: and it moves only with the contract's own periods (the fourth review of
#: microcosm#1422).
UK_OBSERVATION_PERIOD_BASE = 2025


def compile_uk_target_registry(
    facts: Iterable[Mapping[str, Any]],
    *,
    target_period: int | str,
) -> UKLedgerTargetCompilation:
    """Compile packaged UK Ledger references against consumer fact rows."""

    fact_index = LedgerFactIndex.build(facts)
    spec = load_country_spec("uk")
    _assert_household_type_bindings_declared(_uk_contract_targets())
    compiled = []
    unsupported: list[dict[str, str]] = []
    for reference in spec.target_references:
        try:
            restamped = restamp_reference_period(reference, target_period)
        except ValueError as error:
            # An observation period that cannot move is a contract error, not
            # a fact gap: refuse the whole compile, naming the row (the third
            # review of microcosm#1422).
            raise ValueError(
                f"UK target reference {reference.name!r} cannot be restamped to "
                f"{target_period!r}: {error}"
            ) from error
        candidate_facts = fact_index.matching_any(reference_fact_selectors(restamped))
        if restamped.uprating_index is not None and (
            str(restamped.uprating_index) not in UK_UPRATING_APPLIERS
        ):
            # A declared index the runtime cannot apply is a contract error,
            # not a fact gap: refuse the whole compile rather than report it
            # as an unsupported row.
            apply_declared_uk_uprating(
                restamped, registry=TargetRegistry((), country="uk")
            )
        try:
            _assert_national_region_pin(restamped)
            registry = compile_ledger_target_references(
                _compile_input(fact_index, restamped, candidate_facts),
                [restamped],
                country="uk",
            )
            registry = _assert_region_facts_resolved_at_region(restamped, registry)
            registry = apply_declared_uk_uprating(restamped, registry)
            registry = validate_uc_source_month_coverage(
                restamped, registry, candidate_facts
            )
            if reference.name in UK_REQUIRED_TARGET_DIAGNOSTICS:
                diagnostic_metadata = _attached_diagnostic_metadata(
                    fact_index, reference.name
                )
                registry = TargetRegistry(
                    (
                        replace(row, metadata={**row.metadata, **diagnostic_metadata})
                        for row in registry.specs
                    ),
                    country="uk",
                )
        except ValueError as error:
            unsupported.append(
                {
                    "name": reference.name,
                    "period": target_period,
                    "reason": str(error),
                }
            )
        else:
            compiled.extend(registry.specs)
    return UKLedgerTargetCompilation(
        TargetRegistry(compiled, country="uk"),
        tuple(unsupported),
    )


#: DfT BUS05ai fare receipts are aligned from the publisher's April-to-March
#: year to the calibration year on policyengine-uk's own window (María's ruling
#: of 2026-10-21 on microcosm#1331, which replaced the calendar-year basis of
#: 2026-09-10): the engine's model year t runs from 6 April t to 5 April t+1
#: and day-weights the BUS0415a quarter-end index over it, each value in force
#: from the start of the quarter it ends (``gov.dft.bus.local_bus_fares_index``,
#: ``fiscal_year_blend``, PolicyEngine/policyengine-uk#2546). London and
#: England outside London move by their own series, and England's receipts are
#: their sum, as the engine prices each area by its own index. The contract
#: declares the index on the fare-receipt rows (``uprating_index``); net
#: support declares none and is never aligned. The index and the receipts are
#: read from the vendored resource ``dft_bus_value_anchors.json`` (hash-pinned
#: to the same Chronicle feed as the references), so the factor is
#: reproducible without the licensed feed.
UK_DFT_BUS_FARE_RECEIPTS_CONCEPT = "dft.local_bus_passenger_fare_receipts"
UK_DFT_BUS_FARES_INDEX_CONCEPT = "dft.local_bus_fares_index"
UK_DFT_BUS_FARES_INDEX_RESOURCE = "dft_bus_value_anchors.json"
UK_DFT_BUS_FARE_INDEX_BASIS = (
    "the BUS0415a quarter-end index, each value in force from the start of the "
    "quarter it ends, day-weighted over 6 April to 5 April of the calibration "
    "year over the same in the receipts' fiscal year (policyengine-uk's "
    "fiscal_year_blend); England's receipts move as London's and England "
    "outside London's, each by its own series"
)
UK_DFT_BUS_LONDON_ID = "E12000007"
UK_DFT_BUS_ENGLAND_OUTSIDE_LONDON_ID = "dft:england_outside_london"
UK_DFT_BUS_ENGLAND_ID = "E92000001"
#: The areas England's fare receipts are the sum of, each moved by its own series.
UK_DFT_BUS_ENGLAND_PARTS: tuple[str, ...] = (
    UK_DFT_BUS_LONDON_ID,
    UK_DFT_BUS_ENGLAND_OUTSIDE_LONDON_ID,
)
#: policyengine-uk's ``local_bus_fares_index`` area for each series the
#: receipts move by (the parity check reads the engine's ratio by these).
UK_ENGINE_BUS_INDEX_AREA_BY_SERIES: Mapping[str, str] = MappingProxyType(
    {
        UK_DFT_BUS_LONDON_ID: "LONDON",
        UK_DFT_BUS_ENGLAND_OUTSIDE_LONDON_ID: "ENGLAND_OUTSIDE_LONDON",
    }
)
#: How far London's and England outside London's receipts may sum from
#: England's before the split refuses (the vendored values are unrounded).
_UK_DFT_BUS_ENGLAND_SUM_TOLERANCE = 1e-9


def _vendored_fares_index_rows() -> list[Mapping[str, Any]]:
    """BUS0415 rows from the vendored resource, refused if it lags the feed pin."""

    return vendored_rows(
        UK_DFT_BUS_FARES_INDEX_RESOURCE,
        concept=UK_DFT_BUS_FARES_INDEX_CONCEPT,
        period_type="month",
    )


def _vendored_fare_receipt_rows(fiscal_start_year: int) -> list[Mapping[str, Any]]:
    """BUS05ai fare receipts for the fiscal year opening in April of a year."""

    return vendored_rows(
        UK_DFT_BUS_FARES_INDEX_RESOURCE,
        concept=UK_DFT_BUS_FARE_RECEIPTS_CONCEPT,
        fiscal_start=f"{int(fiscal_start_year):04d}-04-01",
    )


def _fare_receipts(rows: Iterable[Mapping[str, Any]], geography_id: str) -> float:
    values = {
        float(row["value"])
        for row in rows
        if isinstance(row.get("geography"), Mapping)
        and row["geography"].get("id") == geography_id
        and row.get("concept") == UK_DFT_BUS_FARE_RECEIPTS_CONCEPT
        and isinstance(row.get("value"), (int, float))
        and not isinstance(row.get("value"), bool)
    }
    if len(values) != 1:
        raise ValueError(
            f"BUS05ai fare receipts for {geography_id!r} must be one value, "
            f"found {sorted(values)}."
        )
    return values.pop()


def _quarter_start(month: str) -> date:
    """The first day of the quarter a quarter-end month (``YYYY-MM``) closes."""

    year, number = (int(part) for part in month.split("-"))
    if number not in (3, 6, 9, 12):
        raise ValueError(f"BUS0415 month {month!r} does not end a quarter.")
    return date(year, number - 2, 1)


def uk_bus_fares_index_fiscal_year_blend(
    series: Mapping[str, tuple[float, str]], year: int
) -> tuple[float, tuple[str, ...]]:
    """One BUS0415 series over policyengine-uk's model year ``year``.

    The day-weighted mean over 6 April ``year`` to 5 April ``year + 1`` of the
    value in force each day, where a quarter-end value is in force from the
    start of the quarter it closes until the next one: how the engine dates
    ``gov.dft.bus.local_bus_fares_index`` and blends it (``fiscal_year_blend``,
    PolicyEngine/policyengine-uk#2546). The last published value holds after
    its quarter, as the engine's does until its uprating adds a value. Returns
    the blend and the quarter-end months it read; refuses when no value is in
    force on 6 April.
    """

    start, end = date(int(year), 4, 6), date(int(year) + 1, 4, 6)
    dated = sorted(
        (_quarter_start(month), float(value), month)
        for month, (value, _record) in series.items()
    )
    if not dated or dated[0][0] > start:
        raise ValueError(
            f"BUS0415 series has no value in force on {start.isoformat()}."
        )
    boundaries = [start, *(when for when, _, _ in dated if start < when < end), end]
    total = 0.0
    months: list[str] = []
    for first, last in zip(boundaries, boundaries[1:], strict=False):
        _when, value, month = next(item for item in reversed(dated) if item[0] <= first)
        total += value * (last - first).days
        months.append(month)
    return total / (end - start).days, tuple(months)


def uk_bus_fare_alignment_factors(
    from_year: int,
    to_year: int,
    *,
    index_rows: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, float]:
    """The receipts' alignment factor by engine area, from one model year to another.

    The BUS0415 series the fare receipts move by, keyed by the engine's
    ``local_bus_fares_index`` area: what the parity check compares with the
    engine's own index ratio.
    """

    rows = list(index_rows) if index_rows is not None else _vendored_fares_index_rows()
    factors = {}
    for series_id, engine_area in UK_ENGINE_BUS_INDEX_AREA_BY_SERIES.items():
        series = _fares_index_series(rows, series_id)
        from_blend, _ = uk_bus_fares_index_fiscal_year_blend(series, from_year)
        to_blend, _ = uk_bus_fares_index_fiscal_year_blend(series, to_year)
        factors[engine_area] = to_blend / from_blend
    return factors


def _fares_index_series(
    rows: Iterable[Mapping[str, Any]], geography_id: str
) -> dict[str, tuple[float, str]]:
    """Month -> (index value, source record id) for one vendored BUS0415 series."""

    series: dict[str, tuple[float, str]] = {}
    for row in rows:
        if row.get("concept") != UK_DFT_BUS_FARES_INDEX_CONCEPT:
            continue
        geography = row.get("geography")
        if not isinstance(geography, Mapping) or geography.get("id") != geography_id:
            continue
        period = row.get("period")
        if not isinstance(period, Mapping) or period.get("type") != "month":
            continue
        month = str(period.get("value"))
        value = row.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        record_id = str(row.get("source_record_id") or "")
        if month in series and series[month][0] != float(value):
            raise ValueError(
                f"BUS0415 series {geography_id!r} carries two values for {month!r}."
            )
        series[month] = (float(value), record_id)
    return series


def align_dft_bus_fare_receipts_to_period(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    index_rows: Iterable[Mapping[str, Any]] | None = None,
    receipt_rows: Iterable[Mapping[str, Any]] | None = None,
) -> TargetRegistry:
    """Transport BUS05ai fare receipts to the reference period with BUS0415.

    Applies to references that declare ``uprating_index`` equal to the BUS0415
    concept; any other reference passes through untouched. The reference
    period is policyengine-uk's model year (6 April to 5 April), and each
    area moves by its own series blended over that window
    (:func:`uk_bus_fares_index_fiscal_year_blend`); England's receipts move as
    London's plus England outside London's. The generator and the runtime
    both call this on the compiled registry, so the committed membership, the
    parity receipts and the run manifest carry one value. The factor is
    declared on the spec's metadata with the index concept, each area's
    series, blends, months, source record ids and receipt share, and the
    pre-alignment value.
    """

    if reference.uprating_index != UK_DFT_BUS_FARES_INDEX_CONCEPT:
        return registry
    if str(reference.ledger_selector.get("source_concept") or "") != (
        UK_DFT_BUS_FARE_RECEIPTS_CONCEPT
    ):
        raise ValueError(
            f"UK reference {reference.name!r} declares the BUS0415 fares index on "
            f"concept {reference.ledger_selector.get('source_concept')!r}; the "
            f"index transports {UK_DFT_BUS_FARE_RECEIPTS_CONCEPT!r} only."
        )
    if reference.period is None or not str(reference.period).isdigit():
        raise ValueError(
            f"UK reference {reference.name!r}: BUS0415 alignment needs a "
            "model-year reference period."
        )
    target_period = int(str(reference.period))
    rows = list(index_rows) if index_rows is not None else _vendored_fares_index_rows()
    aligned = []
    for spec in registry.specs:
        geography_id = str(spec.metadata.get("ledger_geography_id") or "")
        fact_period = str(spec.metadata.get("ledger_fact_period") or "")
        if not geography_id or not fact_period.isdigit():
            raise ValueError(
                f"UK target {spec.name!r}: cannot align fare receipts without a "
                "resolved Ledger geography and fiscal start year."
            )
        start_year = int(fact_period)
        parts = (
            UK_DFT_BUS_ENGLAND_PARTS
            if geography_id == UK_DFT_BUS_ENGLAND_ID
            else (geography_id,)
        )
        areas: dict[str, dict[str, Any]] = {}
        record_ids: list[str] = []
        for part in parts:
            series = _fares_index_series(rows, part)
            try:
                from_blend, from_months = uk_bus_fares_index_fiscal_year_blend(
                    series, start_year
                )
                to_blend, to_months = uk_bus_fares_index_fiscal_year_blend(
                    series, target_period
                )
            except ValueError as error:
                raise ValueError(
                    f"UK target {spec.name!r}: BUS0415 series {part!r}: {error} "
                    "Refusing to align fare receipts."
                ) from error
            if from_blend <= 0 or to_blend <= 0:
                raise ValueError(
                    f"UK target {spec.name!r}: BUS0415 blends must be positive."
                )
            areas[part] = {
                "from_blend": from_blend,
                "to_blend": to_blend,
                "factor": to_blend / from_blend,
                "from_months": from_months,
                "to_months": to_months,
            }
            record_ids.extend(
                series[month][1] for month in dict.fromkeys((*from_months, *to_months))
            )
        if len(parts) == 1:
            areas[parts[0]]["receipts_share"] = 1.0
            factor = areas[parts[0]]["factor"]
        else:
            receipts = (
                list(receipt_rows)
                if receipt_rows is not None
                else _vendored_fare_receipt_rows(start_year)
            )
            values = {part: _fare_receipts(receipts, part) for part in parts}
            total = math.fsum(values.values())
            if not total > 0 or (
                abs(total / spec.value - 1.0) > _UK_DFT_BUS_ENGLAND_SUM_TOLERANCE
            ):
                raise ValueError(
                    f"UK target {spec.name!r}: London's and England outside "
                    "London's fare receipts do not sum to England's; refusing "
                    "to align them area by area."
                )
            for part in parts:
                areas[part]["receipts_share"] = values[part] / total
            factor = (
                math.fsum(values[part] * areas[part]["factor"] for part in parts)
                / total
            )
        metadata = {
            **spec.metadata,
            "uprating_index": UK_DFT_BUS_FARES_INDEX_CONCEPT,
            "uprating_index_basis": UK_DFT_BUS_FARE_INDEX_BASIS,
            "uprating_index_resource": UK_DFT_BUS_FARES_INDEX_RESOURCE,
            "uprating_index_series_geography_id": ",".join(parts),
            "uprating_index_areas": json.dumps(
                {
                    part: {
                        "from_blend": f"{area['from_blend']:.15g}",
                        "to_blend": f"{area['to_blend']:.15g}",
                        "factor": f"{area['factor']:.15g}",
                        "receipts_share": f"{area['receipts_share']:.15g}",
                        "from_months": list(area["from_months"]),
                        "to_months": list(area["to_months"]),
                    }
                    for part, area in areas.items()
                },
                sort_keys=True,
            ),
            "uprating_index_source_record_ids": ",".join(record_ids),
            "uprating_factor": f"{factor:.15g}",
            "ledger_value_before_alignment": f"{spec.value:.15g}",
            "uprating_adjudication": (
                "microcosm#1331 (María's ruling of 2026-10-21: policyengine-uk's "
                "April-to-March window, London and outside London apart)"
            ),
        }
        aligned.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(aligned, country="uk")


#: Every ``uprating_index`` a UK reference may declare, with the applier the
#: generator and the runtime share. A declared index outside this table is a
#: contract error, refused before compilation.
UK_UPRATING_APPLIERS: Mapping[str, Any] = {
    UK_DFT_BUS_FARES_INDEX_CONCEPT: align_dft_bus_fare_receipts_to_period,
    **hmrc_uprating_appliers(),
    **tenure_drift_appliers(),
    **domestic_energy_appliers(),
    **bus_journey_appliers(),
}


def apply_declared_uk_uprating(
    reference: LedgerTargetReference, registry: TargetRegistry
) -> TargetRegistry:
    """Apply the reference's declared ``uprating_index`` (identity when none)."""

    if reference.uprating_index is None:
        return registry
    applier = UK_UPRATING_APPLIERS.get(str(reference.uprating_index))
    if applier is None:
        raise ValueError(
            f"UK reference {reference.name!r} declares uprating_index "
            f"{reference.uprating_index!r}, which no UK applier implements "
            f"(known: {sorted(UK_UPRATING_APPLIERS)})."
        )
    return applier(reference, registry)


#: National references may pin a region only from the published English
#: region roster; the codes are the ladder's own (geography_ladder), so no
#: second register carries them.
UK_NATIONAL_REGION_ROSTER: frozenset[str] = frozenset(
    code for code in UK_ENGLAND_WALES_REGION_CODES if code.startswith("E12")
)


def _assert_national_region_pin(reference: LedgerTargetReference) -> None:
    """Refuse a region-pinned national reference outside the region roster."""

    selector = reference.ledger_selector
    level = str(selector.get("geography_level") or "")
    if level != "region":
        return
    geography_id = str(selector.get("geography_id") or "")
    if geography_id not in UK_NATIONAL_REGION_ROSTER:
        raise ValueError(
            f"UK national reference {reference.name!r} pins region "
            f"{geography_id!r}, which is not in the English region roster "
            f"{sorted(UK_NATIONAL_REGION_ROSTER)}."
        )


def _assert_region_facts_resolved_at_region(
    reference: LedgerTargetReference, registry: TargetRegistry
) -> TargetRegistry:
    """A region-pinned reference must resolve a region-stamped fact."""

    if str(reference.ledger_selector.get("geography_level") or "") != "region":
        return registry
    for spec in registry.specs:
        level = str(spec.metadata.get("ledger_geography_level") or "")
        geography_id = str(spec.metadata.get("ledger_geography_id") or "")
        if level != "region" or geography_id not in UK_NATIONAL_REGION_ROSTER:
            raise ValueError(
                f"UK national reference {reference.name!r} resolved a fact at "
                f"{level!r} {geography_id!r}; a region pin must resolve a "
                "region-stamped fact inside the roster."
            )
    return registry


#: Bound targets that carry publisher figures they replaced or sit beside, as
#: diagnostics compiled in isolation and never fitted. Each named declaration
#: in the contract's ``diagnostic_references`` must exist and attach to the
#: target that requires it; a missing or misdirected one refuses the target.
UK_REQUIRED_TARGET_DIAGNOSTICS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "hmrc.cgt.liability_total": ("obr.capital_gains_tax",),
        # microcosm#1069 R2, R4: the resident level is bound; OBR's forecast and
        # DWP's forecast-table lines are kept beside it.
        "dwp.state_pension.amount": (
            "obr.state_pension",
            "dwp.state_pension.forecast_expenditure",
            "dwp.state_pension.forecast_expenditure_paid_abroad",
        ),
        "dwp.state_pension.recipients": (
            "dwp.state_pension.forecast_caseload",
            "dwp.state_pension.forecast_caseload_paid_abroad",
        ),
        # microcosm#1069 c10: DWP pays Winter Fuel to everyone and HMRC recovers
        # it above GBP 35,000, where the engine withholds it; the recipient count
        # sits beside the bound OBR line until payment and recovery separate.
        "obr.winter_fuel_allowance": ("dwp.winter_fuel_payment.recipients",),
        # microcosm#1095 (María, 2026-10-09): OBR's cash NICs total sits beside
        # the accrued class rows it does not equal; the class rows are bound.
        "obr.ni_employee": ("obr.ni",),
        # microcosm#1095 (María, 2026-10-09): the three Table 6.1 rate bands
        # bind, and the Table 6.2 total sits beside the higher-rate band.
        "hmrc.salary_sacrifice.it_relief_higher_rate": (
            "hmrc.salary_sacrifice.it_relief_total",
        ),
        # microcosm#1095 (María, 2026-10-10): DWP's England-and-Wales daily
        # living caseload sits beside the bound spending line; fitting the two
        # rows breaks the weight-ratio fence.
        "obr.pip": (
            "dwp.pip.daily_living_standard_claimants",
            "dwp.pip.daily_living_enhanced_claimants",
        ),
        # microcosm#1095 (María, 2026-10-16): DWP's count of UC households
        # with five or more children carries the families outside the
        # two-child limit, which the frame cannot hold; it sits beside the
        # bound limit row of the same month.
        "dwp.uc.two_child_limit.households_5_children": (
            "dwp.uc.households_children_5_or_more",
        ),
    }
)
#: A diagnostic is one exactly dated publisher figure; a caseload snapshot is
#: dated by its month (microcosm#1095).
_DIAGNOSTIC_PERIOD_TYPES = frozenset(
    ("fiscal_year", "tax_year", "calendar_year", "month")
)
_DIAGNOSTIC_ASSERTION_POLICIES = MappingProxyType(
    {"source_projection": "allow_source_projection", "observation": "observed_only"}
)


def _compile_input(
    fact_index: LedgerFactIndex,
    reference: LedgerTargetReference,
    candidate_facts: tuple[Mapping[str, Any], ...],
) -> LedgerFactIndex | tuple[Mapping[str, Any], ...]:
    """The facts the compiler reads for one reference.

    The shared index, whose selector lookups give what a scan of the
    reference's selected facts gives. A reference that names a fact by
    identifier is looked up among its selected facts only, as before the
    index: the identifier lookup does not filter by selector.
    """

    if reference.ledger_fact_key or reference.ledger_source_record_id:
        return candidate_facts
    return fact_index


def _uk_population_targets_contract() -> dict[str, Any]:
    return json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath(UK_POPULATION_TARGETS_RESOURCE)
        .read_text(encoding="utf-8")
    )


def _attached_diagnostic_metadata(
    facts: LedgerFactIndex | Iterable[Mapping[str, Any]],
    target_name: str,
) -> dict[str, str]:
    """Every diagnostic ``target_name`` requires, compiled beside it."""

    contract = _uk_population_targets_contract()
    declarations = contract.get("diagnostic_references") or {}
    fact_index = (
        facts if isinstance(facts, LedgerFactIndex) else LedgerFactIndex.build(facts)
    )
    metadata: dict[str, str] = {}
    for key in UK_REQUIRED_TARGET_DIAGNOSTICS[target_name]:
        declaration = declarations.get(key)
        if declaration is None:
            raise ValueError(
                f"Invalid diagnostic declaration {key!r}: missing from the "
                f"contract, which {target_name!r} requires."
            )
        if declaration.get("attach_to_target") != target_name:
            raise ValueError(
                f"Invalid diagnostic declaration {key!r}: unexpected receiving "
                f"target {declaration.get('attach_to_target')!r}."
            )
        metadata.update(_diagnostic_reference_metadata(fact_index, key, declaration))
    return metadata


def _diagnostic_reference_metadata(
    fact_index: LedgerFactIndex,
    key: str,
    declaration: Mapping[str, Any],
) -> dict[str, str]:
    """Retain an original publisher figure without adding a row to fitting.

    The figure's period and exact Chronicle fact identity are consumer
    declarations, independent of the calibration period. The normal TargetSpec
    metadata path carries the receipt into both national and local registries,
    under the declaration's ``metadata_prefix``. Unavailable diagnostic data
    must not disable the independently observed target it sits beside; a
    malformed declaration is a compile error.
    """

    try:
        prefix = str(declaration["metadata_prefix"])
        unit = str(declaration["value_unit"])
        reference = LedgerTargetReference(**declaration["reference"])
        if not prefix.isidentifier() or not unit.isidentifier():
            raise ValueError("metadata_prefix and value_unit must be plain keys")
        if not reference.ledger_fact_key:
            raise ValueError("the publisher figure must have an exact fact pin")
        if (
            reference.name != key
            or reference.period_match_policy != "exact"
            or declaration["required_period_type"] not in _DIAGNOSTIC_PERIOD_TYPES
            or _DIAGNOSTIC_ASSERTION_POLICIES.get(declaration["required_assertion"])
            != reference.assertion_policy
        ):
            raise ValueError("expected an exactly dated publisher-figure declaration")
        receipt = {
            str(name): str(value)
            for name, value in (declaration.get("receipt_metadata") or {}).items()
        }
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid diagnostic declaration {key!r}: {error}") from error

    metadata = {f"{prefix}_role": "diagnostic_only_not_in_fit", **receipt}
    try:
        candidates = tuple(
            fact
            for fact in fact_index.matching_any(reference_fact_selectors(reference))
            if fact.get("aggregate_fact_key") == reference.ledger_fact_key
            and fact.get("period", {}).get("type")
            == declaration["required_period_type"]
            and fact.get("assertion") == declaration["required_assertion"]
        )
        (figure,) = compile_ledger_target_references(
            candidates, [reference], country="uk"
        ).specs
        if figure.metadata["ledger_fact_period"] != str(reference.period):
            raise ValueError("diagnostic period does not match its declaration")
    except ValueError as error:
        return {
            **metadata,
            f"{prefix}_status": "unavailable",
            f"{prefix}_unavailable_reason": str(error),
            f"{prefix}_expected_fact_key": reference.ledger_fact_key,
            f"{prefix}_expected_period": str(reference.period),
            f"{prefix}_expected_period_type": declaration["required_period_type"],
            f"{prefix}_expected_assertion": declaration["required_assertion"],
        }
    return {
        **metadata,
        f"{prefix}_status": "available",
        f"{prefix}_value_{unit}": str(figure.value),
        f"{prefix}_period": str(figure.period),
        f"{prefix}_source": figure.source,
        **{f"{prefix}_{name}": value for name, value in figure.metadata.items()},
    }


def _required_diagnostic_references() -> list[LedgerTargetReference]:
    """The references of the diagnostics the national targets require.

    A declaration that is missing or does not parse is left out: the compile
    refuses it, or marks the diagnostic unavailable, by name, whatever facts
    it is given.
    """

    declarations = _uk_population_targets_contract().get("diagnostic_references")
    references = []
    for keys in UK_REQUIRED_TARGET_DIAGNOSTICS.values():
        for key in keys:
            try:
                references.append(
                    LedgerTargetReference(**declarations[key]["reference"])
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
    return references


def uk_national_fact_selectors() -> tuple[dict[str, Any], ...]:
    """Every selector the national compile reads facts through.

    Each national reference's (:func:`reference_fact_selectors`: its own and
    its operands'), then each required diagnostic's. Selectors do not depend
    on the period a reference is restamped to, so one list serves every
    period the build compiles.
    """

    references = [
        *load_country_spec("uk").target_references,
        *_required_diagnostic_references(),
    ]
    return tuple(
        dict(selector)
        for reference in references
        for selector in reference_fact_selectors(reference)
    )


def uk_local_fact_selectors() -> tuple[dict[str, Any], ...]:
    """Every selector the local-area compile reads facts through."""

    return tuple(
        dict(selector)
        for reference in load_country_spec("uk").local_target_references
        for selector in reference_fact_selectors(reference)
    )


@functools.cache
def uk_fact_filter(
    *, national: bool, local: bool
) -> Callable[[Mapping[str, Any]], bool]:
    """The ``keep_fact`` a UK build hands the facts loader.

    True for a fact a selector of the lists asked for matches: the national
    list for a build that compiles national targets, the local-area list for
    one that compiles local-area targets. With the local-area list it also
    keeps the UK household total (:func:`is_uk_households_total_fact`), which
    the full build reads beside the local-area compile and no selector names.
    """

    if not national and not local:
        raise ValueError(
            "uk_fact_filter keeps the facts the national or local selector "
            "list selects; neither was asked for."
        )
    selected = selected_fact_filter(
        (
            *(uk_national_fact_selectors() if national else ()),
            *(uk_local_fact_selectors() if local else ()),
        )
    )
    if not local:
        return selected

    def keep_fact(fact: Mapping[str, Any]) -> bool:
        return selected(fact) or is_uk_households_total_fact(fact)

    return keep_fact


def load_uk_local_area_crosswalk() -> dict[str, Any]:
    """The committed local-area crosswalk (roster + vintages per level)."""

    return json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath("local_area_crosswalk.json")
        .read_text(encoding="utf-8")
    )


def load_uk_local_target_reference_membership() -> dict[str, Any]:
    """Load the committed local target membership and signed deferrals."""

    return json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath(UK_LOCAL_TARGET_REFERENCE_MEMBERSHIP_RESOURCE)
        .read_text(encoding="utf-8")
    )


UK_LOCAL_SMALL_CELL_RULE_RESOURCE = "local_small_cell_rule.json"


def uk_small_cell_rule_is_signed(rule: Mapping[str, Any]) -> bool:
    """A small-cell rule defers cells only once it is signed (#1123).

    Signed means an approver, an approval date and the status ``approved``:
    a proposed, rejected or withdrawn floor defers nothing.
    """

    return uk_register_entry_is_signed(rule)


def _uk_small_cell_rules() -> tuple[Mapping[str, Any], ...]:
    return tuple(
        json.loads(
            importlib_resources.files("microcosm.build.uk")
            .joinpath(UK_LOCAL_SMALL_CELL_RULE_RESOURCE)
            .read_text(encoding="utf-8")
        )["rules"]
    )


def uk_small_cell_deferred_cells(
    membership: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    """The cells the small-cell rule deferred, with their published values.

    A deferral keeps the value before any index; the surface grows it by its
    target's bound cells' own index before it joins the reconciliation.

    The joint surface adds them to the reconciliation frame only: they take
    their share of their leg's control and never reach the solve, so deferring
    a cell does not inflate its neighbours (microcosm#1123 item 7).
    ``area_has_bound_cells`` says whether the membership binds any cell for
    the area at that level (``uk_membership_bound_areas``).
    """

    rule_ids = {str(rule["rule_id"]) for rule in _uk_small_cell_rules()}
    bound_areas = uk_membership_bound_areas(membership)
    cells = []
    for target_id, target in sorted(membership.get("targets", {}).items()):
        for level, payload in sorted(target["geography_levels"].items()):
            for candidate in payload["candidates"]:
                if (
                    candidate.get("status") == "signed_deferred"
                    and candidate.get("signed_reason_id") in rule_ids
                    and candidate.get("deferred_value") is not None
                ):
                    cells.append(
                        {
                            "target_id": target_id,
                            "geography_level": level,
                            "geography_id": str(candidate["geography_id"]),
                            "value": float(candidate["deferred_value"]),
                            "area_has_bound_cells": (
                                str(level),
                                str(candidate["geography_id"]),
                            )
                            in bound_areas,
                        }
                    )
    return tuple(cells)


def uk_off_surface_cells(membership: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """The membership's signed cells that are off the surface (#1123).

    Every deferred or absent cell but the small-cell rule's own, which join
    the reconciliation frame through ``uk_small_cell_deferred_cells``.
    """

    return uk_signed_cells_off_the_surface(
        membership,
        rule_ids={str(rule["rule_id"]) for rule in _uk_small_cell_rules()},
    )


def assert_uk_local_deferrals_in_force(
    membership: Mapping[str, Any],
    evaluated_on: Any,
    *,
    rules: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Refuse a rule deferral nobody signed, or one past its expiry.

    Only a rule deferral carries ``expires_on``, so one that names no rule in
    the register (the rule was deleted after the references were generated)
    is refused with the unsigned ones.
    """

    from datetime import date

    register = _uk_small_cell_rules() if rules is None else rules
    unsigned_rule_ids = {
        str(rule["rule_id"])
        for rule in register
        if not uk_small_cell_rule_is_signed(rule)
    }
    rule_ids = {str(rule["rule_id"]) for rule in register}
    orphaned = sorted(
        f"{deferral['target_id']}@{deferral['geography_level']}"
        for deferral in membership.get("signed_deferrals", ())
        if deferral.get("expires_on") and deferral.get("reason_id") not in rule_ids
    )
    if orphaned:
        raise ValueError(
            f"UK local membership defers cells under a small-cell rule that is "
            f"not in uk/local_small_cell_rule.json: {orphaned}. Restore the rule "
            "or regenerate the local references (microcosm#1123)."
        )
    unsigned = sorted(
        f"{deferral['target_id']}@{deferral['geography_level']}"
        for deferral in membership.get("signed_deferrals", ())
        if deferral.get("reason_id") in unsigned_rule_ids
    )
    if unsigned:
        raise ValueError(
            f"UK local membership defers cells under an unsigned small-cell rule: "
            f"{unsigned}. A proposed rule defers nothing: sign it in "
            "uk/local_small_cell_rule.json or regenerate the local references "
            "(microcosm#1123)."
        )
    expired = sorted(
        f"{deferral['target_id']}@{deferral['geography_level']}"
        for deferral in membership.get("signed_deferrals", ())
        if deferral.get("expires_on")
        and date.fromisoformat(str(deferral["expires_on"])) < evaluated_on
    )
    if expired:
        raise ValueError(
            f"UK local signed deferrals expired before {evaluated_on}: {expired}. "
            "Renew the rule in uk/local_small_cell_rule.json and regenerate the "
            "local references (microcosm#1123)."
        )


def _uk_licensed_empty_legs_from_membership(
    membership: Mapping[str, Any],
    *,
    leg_of_area: Callable[[str], str] | None = None,
) -> dict[str, frozenset[str]]:
    """Derive wholly deferred target legs from committed membership rosters.

    ``leg_of_area`` is the resolver the surface reconciles with, so a licence
    is read on the same legs the run assigns; the default is the committed
    crosswalk's resolver, the standing rule's own.

    A leg is licensed empty for a target when every roster area the target
    could bind on that leg is signed deferred. A target with an ``area_scope``
    (microcosm#929: one nation's publication) can bind only the scoped areas,
    so a leg holding none of them is licensed outright and a leg holding some
    is licensed once those are all deferred.
    """

    resolve = _uk_cross_grain_leg_of_area if leg_of_area is None else leg_of_area

    def place(area_id: str) -> str | None:
        # Under the committed-crosswalk resolver an unplaceable roster area is
        # a register defect and refuses. Under a run's own resolver it is an
        # area the run's ladder does not carry, so it can sit on no surface
        # row and its licence is moot: skip it rather than refuse.
        try:
            return resolve(area_id)
        except ValueError:
            if leg_of_area is None:
                raise
            return None

    areas_by_level = membership.get("areas_by_geography_level")
    if not isinstance(areas_by_level, Mapping):
        raise ValueError(
            "UK local target membership must expose areas_by_geography_level."
        )
    roster_by_level_leg: dict[tuple[str, str], set[str]] = {}
    for geography_level, raw_area_ids in areas_by_level.items():
        if not isinstance(raw_area_ids, (list, tuple)):
            raise ValueError(
                f"UK local target membership roster {geography_level!r} must be a list."
            )
        for raw_area_id in raw_area_ids:
            area_id = str(raw_area_id).strip()
            if not area_id:
                raise ValueError(
                    "UK local target membership rosters must not contain blank "
                    "area ids."
                )
            leg = place(area_id)
            if leg is None:
                continue
            roster_by_level_leg.setdefault((str(geography_level), leg), set()).add(
                area_id
            )

    signed_deferrals = membership.get("signed_deferrals", ())
    if not isinstance(signed_deferrals, (list, tuple)):
        raise ValueError("UK local target membership signed_deferrals must be a list.")
    deferred_by_target_level_leg: dict[tuple[str, str, str], set[str]] = {}
    for deferral in signed_deferrals:
        if not isinstance(deferral, Mapping):
            raise ValueError(
                "UK local target membership signed deferrals must be mappings."
            )
        target_id = str(deferral.get("target_id", "")).strip()
        geography_level = str(deferral.get("geography_level", "")).strip()
        raw_area_ids = deferral.get("area_ids")
        if (
            not target_id
            or not geography_level
            or not isinstance(raw_area_ids, (list, tuple))
        ):
            raise ValueError(
                "UK local target membership signed deferrals must name a "
                "target_id, geography_level, and area_ids list."
            )
        for raw_area_id in raw_area_ids:
            area_id = str(raw_area_id).strip()
            leg = place(area_id)
            if leg is None:
                continue
            roster = roster_by_level_leg.get((geography_level, leg), set())
            if area_id not in roster:
                raise ValueError(
                    "UK local target membership signed deferral area "
                    f"{area_id!r} is absent from the {geography_level!r} roster."
                )
            deferred_by_target_level_leg.setdefault(
                (target_id, geography_level, leg), set()
            ).add(area_id)

    scope_by_target_level = _uk_area_scope_by_target_level(
        membership, roster_by_level_leg
    )
    licensed: dict[str, set[str]] = {}
    target_levels = {key[:2] for key in deferred_by_target_level_leg} | set(
        scope_by_target_level
    )
    for target_id, geography_level in sorted(target_levels):
        scope = scope_by_target_level.get((target_id, geography_level))
        for (level, leg), roster in roster_by_level_leg.items():
            if level != geography_level or not roster:
                continue
            bindable = roster if scope is None else roster & scope
            deferred = deferred_by_target_level_leg.get(
                (target_id, geography_level, leg), set()
            )
            if not bindable or deferred >= bindable:
                licensed.setdefault(target_id, set()).add(leg)
    return {
        target_id: frozenset(sorted(legs))
        for target_id, legs in sorted(licensed.items())
    }


def _uk_area_scope_by_target_level(
    membership: Mapping[str, Any],
    roster_by_level_leg: Mapping[tuple[str, str], set[str]],
) -> dict[tuple[str, str], set[str]]:
    """The membership's ``area_scope_by_target_id`` as (target, level) -> areas."""

    del roster_by_level_leg  # legs are read by the caller; validation is roster-wide

    raw_scopes = membership.get("area_scope_by_target_id", {})
    if not isinstance(raw_scopes, Mapping):
        raise ValueError(
            "UK local target membership area_scope_by_target_id must be a mapping."
        )
    # Validate scoped areas against the committed rosters, not the placed
    # ones: under a run's own resolver an area its ladder does not carry is
    # skipped above, and a scope naming it is not a register defect.
    roster_by_level: dict[str, set[str]] = {
        str(level): {str(area_id).strip() for area_id in area_ids}
        for level, area_ids in membership.get("areas_by_geography_level", {}).items()
    }
    scopes: dict[tuple[str, str], set[str]] = {}
    for raw_target_id, levels in raw_scopes.items():
        target_id = str(raw_target_id).strip()
        if not target_id or not isinstance(levels, Mapping):
            raise ValueError(
                "UK local target membership area scopes must map a target id to "
                "{geography_level: [area_id, ...]}."
            )
        for raw_level, raw_area_ids in levels.items():
            geography_level = str(raw_level).strip()
            if not geography_level or not isinstance(raw_area_ids, (list, tuple)):
                raise ValueError(
                    f"UK local target membership area scope for {target_id!r} "
                    "must list area ids per geography level."
                )
            area_ids = {str(area_id).strip() for area_id in raw_area_ids}
            unknown = area_ids - roster_by_level.get(geography_level, set())
            if "" in area_ids or unknown:
                raise ValueError(
                    f"UK local target membership area scope for {target_id!r} "
                    f"names areas absent from the {geography_level!r} roster: "
                    f"{sorted(unknown)[:5]}."
                )
            scopes[(target_id, geography_level)] = area_ids
    return scopes


def compile_uk_local_target_registry(
    facts: Iterable[Mapping[str, Any]],
    *,
    target_period: int | str,
    crosswalk: Mapping[str, Any],
) -> UKLedgerTargetCompilation:
    """Compile packaged UK local-area Ledger references against fact rows."""

    fact_index = LedgerFactIndex.build(facts)
    spec = load_country_spec("uk")
    rosters = _local_crosswalk_rosters(crosswalk)
    compiled = []
    unsupported: list[dict[str, str]] = []
    for reference in spec.local_target_references:
        try:
            restamped = restamp_reference_period(reference, target_period)
        except ValueError as error:
            # An observation period that cannot move is a contract error, not
            # a fact gap: refuse the whole compile, naming the row (the third
            # review of microcosm#1422).
            raise ValueError(
                f"UK local reference {reference.name!r} cannot be restamped to "
                f"{target_period!r}: {error}"
            ) from error
        _assert_local_reference_in_crosswalk(restamped, rosters)
        candidate_facts = fact_index.matching_any(reference_fact_selectors(restamped))
        _assert_local_fact_vintages(candidate_facts, restamped, rosters)
        if restamped.uprating_index is not None and (
            str(restamped.uprating_index) not in UK_UPRATING_APPLIERS
        ):
            raise ValueError(
                f"UK local reference {restamped.name!r} declares uprating_index "
                f"{restamped.uprating_index!r}, which no UK applier implements."
            )
        try:
            registry = compile_ledger_target_references(
                _compile_input(fact_index, restamped, candidate_facts),
                [restamped],
                country="uk",
            )
            registry = apply_declared_uk_uprating(restamped, registry)
        except ValueError as error:
            unsupported.append(
                {
                    "name": reference.name,
                    "period": target_period,
                    "reason": str(error),
                }
            )
        else:
            compiled.extend(registry.specs)
    return UKLedgerTargetCompilation(
        TargetRegistry(compiled, country="uk"),
        tuple(unsupported),
    )


def _assert_local_fact_vintages(
    facts: tuple[Mapping[str, Any], ...],
    reference: LedgerTargetReference,
    rosters: Mapping[str, Mapping[str, Any]],
) -> None:
    """Refuse a matched fact whose boundary vintage is not the declared one.

    The crosswalk declares the boundary vintage per level (per code prefix at
    local-authority level, where the nations publish on different frames).
    Before this check the declaration was interpolated into error text only;
    now a fact on the wrong boundary set fails the compile, by name, instead
    of binding a value across vintages (PR #795 review, closing note).
    """

    selector = reference.ledger_selector
    level = str(selector.get("geography_level") or "")
    expected = rosters.get(level, {}).get("expected_vintage", "")
    if not expected:
        # A level the crosswalk declares no vintage for cannot be proven onto
        # any boundary frame (re-review finding 3: the silent escapes are the
        # cases the gate most needs to catch).
        raise ValueError(
            f"UK local target reference {reference.name!r} is at level "
            f"{level!r}, which declares no expected boundary vintage in the "
            "crosswalk."
        )
    aliases = rosters.get(level, {}).get("aliases", {})
    for fact in facts:
        geography = fact.get("geography")
        if not isinstance(geography, Mapping):
            continue
        vintage = str(geography.get("vintage") or "")
        code = str(geography.get("id") or "")
        alias = aliases.get(code)
        if isinstance(expected, Mapping):
            wanted = expected.get(code[:1])
            if wanted is None:
                raise ValueError(
                    f"UK local target reference {reference.name!r} matched a "
                    f"fact at {code!r}, whose prefix has no declared boundary "
                    f"vintage in the crosswalk for level {level!r}."
                )
        else:
            wanted = expected
        accepted = (
            {str(wanted)} if isinstance(wanted, str) else {str(v) for v in wanted}
        )
        if alias is not None:
            # A recoded authority's fact is filed under the alias code: some
            # publishers stamp it with the alias vintage the crosswalk
            # declares (MHCLG's taxbase, lad_2025), others keep the roster
            # frame's label on the new code (PIPR, lad_2023). Both are the
            # same authority; the roster code stays the identity.
            _, alias_vintage = alias
            if alias_vintage:
                accepted = accepted | {alias_vintage}
        if not vintage:
            raise ValueError(
                f"UK local target reference {reference.name!r} matched a fact "
                f"at {code!r} that declares no boundary vintage; the gate "
                "exists to prove the frame, and an unstamped fact is the case "
                "it most needs to catch."
            )
        if vintage not in accepted:
            raise ValueError(
                f"UK local target reference {reference.name!r} matched a fact "
                f"at {code!r} with boundary vintage {vintage!r}; the crosswalk "
                f"accepts {sorted(accepted)} for level {level!r}."
            )


def _local_crosswalk_rosters(
    crosswalk: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    levels = crosswalk.get("levels")
    if not isinstance(levels, Mapping):
        raise ValueError("UK local area crosswalk must expose levels.")
    rosters: dict[str, dict[str, Any]] = {}
    for level, payload in levels.items():
        if not isinstance(payload, Mapping):
            raise ValueError(f"UK local area crosswalk level {level!r} is invalid.")
        area_ids = payload.get("area_ids")
        if not isinstance(area_ids, list) or not area_ids:
            raise ValueError(
                f"UK local area crosswalk level {level!r} must expose area_ids."
            )
        rosters[str(level)] = {
            "area_ids": frozenset(str(area_id) for area_id in area_ids),
            "expected_vintage": payload.get("expected_vintage", ""),
            # alias code -> (roster code, alias vintage): publisher recodings
            # the crosswalk declares (microcosm#929).
            "aliases": {
                str(code): (str(area_id), str(alias.get("alias_vintage") or ""))
                for area_id, alias in (payload.get("code_aliases") or {}).items()
                for code in alias.get("alias_codes", ())
            },
        }
    return rosters


def _assert_household_type_bindings_declared(
    contract: Mapping[str, Mapping[str, Any]],
) -> None:
    """Every ``ons_household_type`` condition names a declared frame value.

    The ten ONS household-composition rows bind on the frs_relationships
    stage's household column (microcosm#791), whose domain is Chronicle's
    ``ons.household_type`` value ids. A condition value outside that domain
    would match no household and surface only as a zero-support refusal deep
    in the solve; refusing at compile time names the row instead. The ten
    rows must also cover the domain exactly once, or the partition the
    census bridge reconciles against is no longer a partition.
    """

    from microcosm.build.uk_runtime.frs_relationships import (
        CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS,
    )

    domain = set(CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS)
    covered: dict[str, str] = {}
    for target_id, target in contract.items():
        binding = target.get("bindings", {}).get("policyengine", {})
        for field in ("filters", "household_conditions"):
            for predicate in binding.get(field, ()):
                if predicate.get("variable") != "ons_household_type":
                    continue
                value = predicate.get("value")
                if predicate.get("operator", "==") != "==" or value not in domain:
                    raise ValueError(
                        f"UK target {target_id!r} conditions on ons_household_type "
                        f"with {predicate!r}; the declared values are "
                        f"{sorted(domain)} under '=='."
                    )
                if target.get("family") == "ons_household_composition":
                    if value in covered:
                        raise ValueError(
                            f"UK targets {covered[value]!r} and {target_id!r} both "
                            f"bind ons_household_type == {value!r}."
                        )
                    covered[value] = target_id
    missing = domain - set(covered)
    if covered and missing:
        raise ValueError(
            "UK ons_household_composition rows leave declared household-type "
            f"value(s) unbound: {sorted(missing)}."
        )


def _assert_local_reference_in_crosswalk(
    reference: LedgerTargetReference,
    rosters: Mapping[str, Mapping[str, Any]],
) -> None:
    selector = reference.ledger_selector
    geography_level = str(selector.get("geography_level") or "")
    selected = selector.get("geography_id")
    # An aliased cell selects under the roster code and its alias code(s); the
    # roster code is the identity checked here.
    geography_id = (
        str(selected[0])
        if isinstance(selected, list) and selected
        else str(selected or "")
    )
    if not geography_level or not geography_id:
        raise ValueError(
            f"UK local target reference {reference.name!r} must pin "
            "geography_level and geography_id."
        )
    roster = rosters.get(geography_level)
    if roster is None:
        raise ValueError(
            f"UK local target reference {reference.name!r} uses unknown "
            f"geography level {geography_level!r}."
        )
    if geography_id not in roster["area_ids"]:
        raise ValueError(
            f"UK local target reference {reference.name!r} uses geography id "
            f"{geography_id!r} outside the {geography_level!r} roster for "
            f"expected vintage {roster['expected_vintage']!r}."
        )


def materialize_uk_ledger_targets(
    adapter: Any,
    registry: TargetRegistry,
    *,
    period: int | str,
    band_edge_registry: TargetRegistry | None = None,
) -> TargetMaterializationResult:
    """Materialize compiled UK Ledger target bindings on an adapter."""

    contract = _uk_contract_targets()
    return materialize_target_bindings(
        adapter,
        registry,
        contract,
        period=period,
        providers={
            "parameter_gated_threshold": _uk_parameter_gated_threshold,
            "baseline_flag_crosstab": _uk_baseline_flag_crosstab,
            "input_substitution_counterfactual": _uk_input_substitution,
        },
        band_edge_registry=band_edge_registry,
    )


#: Published-fact reductions rewritten to the internal reduction that carries
#: the same meaning on our frame. Facts keep the semantics of the source that
#: published them; translating those onto the model's own concepts is our job,
#: and a fact we cannot phrase internally gets translated and recorded, never
#: dropped.
#:
#: ``any_child_under`` (DWP Stat-Xplore, Scottish UC households with a child
#: under 1) names a dependent-child concept the model does not carry. There is
#: no ``is_child`` column because the model has no need of one: dependency is
#: derived from age where it is wanted. So "any child under N" is exactly "any
#: person aged under N" here, and the condition already supplies the age bound.
#: The rewrite is declared rather than aliased at the call site so it stays
#: greppable, testable, and visible in review.
UK_TRANSLATED_HOUSEHOLD_REDUCTIONS: Mapping[str, str] = {
    "any_child_under": "any",
}


class UKFrameTargetAdapter:
    """Frame-backed target materialization adapter for UK calibration stages.

    The working tables share the given frame's columns, so they accept writes
    through pandas only: a raw write into their memory reaches the given
    frame too. The adapter records the digests of the shared columns when it
    is built, so every frame sharing them then refuses such a write
    (``Frame.check_shared_columns``).
    """

    def __init__(self, frame: Frame):
        # replace_tables records the digests of the columns it starts sharing.
        self.frame = frame.replace_tables()
        # The working tables share the frame's columns: the measures and the
        # injected inputs are set through pandas, which writes to the working
        # table alone.
        self.tables = {
            entity: copy_for_pandas_writes(self.frame.table(entity))
            for entity in self.frame.entities
        }
        self.link_tables = {
            name: copy_for_pandas_writes(self.frame.link(name))
            for name in self.frame.links
        }
        # The columns the frame itself stores, and the period they hold
        # (microcosm#1324): a stored column is the frame's own year, so a
        # value read at another period goes to the measure provider.
        self.stored_columns = {
            entity: frozenset(table.columns) for entity, table in self.tables.items()
        }
        period = frame.metadata.get(UK_TIME_PERIOD_METADATA_KEY)
        self.frame_period = (
            str(period) if isinstance(period, str) and period.strip() else None
        )

    def has_column(self, entity: str, variable: str) -> bool:
        return variable in self.tables[entity]

    def value_period(self, entity: str, variable: str) -> str | None:
        """The period a value variable holds without the engine (microcosm#1324).

        A stored column holds the frame's own period, and a CGT calibration
        measure or a company car benefit dated by its name
        (``cgt_2024_gains``, ``company_car_benefit_2024``) is computed at that
        year. Any other value comes from the engine at the run's calibration
        period, so it holds no period of its own: None.
        """

        if variable in self.stored_columns.get(entity, ()):
            return self.frame_period
        year = uk_cgt_dated_measure_year(variable)
        if year is None:
            year = company_car_dated_benefit_year(variable)
        return None if year is None else str(year)

    def column_at(
        self,
        entity: str,
        variable: str,
        *,
        period: int | str,
        route_stored: bool,
    ) -> np.ndarray:
        """A value variable at ``period`` (microcosm#1324).

        The frame's own period reads the stored column. At any other period
        a stored column's injected engine-period value is read; before it is
        injected, ``route_stored`` reports the column missing, so the
        measure resolver computes it at that period. Without a provider
        (``route_stored`` false and nothing injected) the stored column is
        read as it is.
        """

        stored = variable in self.stored_columns.get(entity, ())
        if not stored or self.frame_period is None or str(period) == self.frame_period:
            return self.column(entity, variable)
        table = self.tables[entity]
        engine_period = ENGINE_PERIOD_COLUMN_PREFIX + variable
        if engine_period in table:
            return np.asarray(table[engine_period])
        if route_stored:
            raise KeyError(f"{entity}.{variable}")
        return self.column(entity, variable)

    def column(self, entity: str, variable: str) -> np.ndarray:
        table = self.tables[entity]
        count_variables = {
            "person_count",
            "household_count",
            "benunit_count",
            f"{entity}_count",
        }
        if variable in count_variables:
            return np.ones(len(table), dtype=float)
        if variable not in table:
            raise KeyError(f"{entity}.{variable}")
        return np.asarray(table[variable])

    def set_column(self, entity: str, variable: str, values: object) -> None:
        # The working table keeps the frame's blocks, which may be many.
        with fragmentation_warnings_silenced():
            self.tables[entity][variable] = np.asarray(values)

    def parameter(self, parameter: str, period: int | str) -> float:
        if parameter == "gov.hmrc.cgt.annual_exempt_amount":
            return uk_cgt_annual_exempt_amount(period)
        raise KeyError(parameter)

    def counterfactual_delta(
        self,
        binding: Mapping[str, Any],
        period: int | str,
    ) -> np.ndarray:
        del period
        from microcosm.build.target_materialization import counterfactual_column

        entity = str(binding.get("from_entity") or "person")
        metric_name = str(binding.get("metric_name") or "")
        # The measure resolver injects a resolved delta under the slash-free
        # counterfactual column (microcosm#1069 c11); a precomputed column
        # under the metric name itself is the legacy route.
        for name in (counterfactual_column(binding), metric_name):
            if name and name in self.tables[entity]:
                return np.asarray(self.tables[entity][name], dtype=float)
        raise ValueError(
            f"frame does not carry precomputed counterfactual delta {metric_name!r}"
        )

    def _household_ids_for(self, entity: str) -> Any:
        """The household each row of ``entity`` belongs to, row-aligned."""

        source = self.tables[entity]
        if entity == "household":
            return source["household_id"]
        if entity == "person":
            # People sit directly in a household; only group entities need the
            # membership lookup below, whose column would be the nonexistent
            # "person_person_id" here.
            return source["person_household_id"]
        people = self.tables["person"]
        entity_membership = f"person_{entity}_id"
        if entity_membership not in people:
            raise KeyError(entity_membership)
        group_to_household = (
            people[[entity_membership, "person_household_id"]]
            .drop_duplicates()
            .set_index(entity_membership)["person_household_id"]
        )
        if group_to_household.index.has_duplicates:
            raise ValueError(f"UK {entity} groups span multiple households.")
        return source[f"{entity}_id"].map(group_to_household)

    def entity_reduction(self, reduction: Mapping[str, Any]) -> np.ndarray:
        """Reduce a member-level variable to a household-grain value.

        The numeric sibling of :meth:`household_condition`: where that answers
        "does this household satisfy the predicate", this answers "what does
        this household's members sum to". A count target declared over a
        boolean member variable — the number of children, not whether the
        household has any — is only honest through this path; collapsing the
        boolean with ``any`` would publish an indicator against a count.
        """

        entity = str(reduction.get("entity") or "person")
        source = self.tables[entity]
        variable = str(reduction["variable"])
        if variable not in source:
            raise KeyError(f"{entity}.{variable}")
        household_ids = self._household_ids_for(entity)
        reduce = str(reduction.get("reduce") or "sum")
        values = source[variable]
        if reduce == "sum":
            aggregate = values.astype(float).groupby(household_ids).sum()
        elif reduce == "count":
            aggregate = values.groupby(household_ids).count()
        else:
            raise ValueError(f"Unsupported UK entity reduction {reduce!r}.")
        households = self.tables["household"]
        return np.asarray(
            households["household_id"].map(aggregate).fillna(0.0),
            dtype=float,
        )

    def household_condition(self, condition: Mapping[str, Any]) -> np.ndarray:
        """Evaluate a household predicate, optionally project it to its members.

        A benefit-unit target can share its dwelling's geography while keeping
        claimant/family filters at benefit-unit grain. ``map_to`` is explicit;
        legacy household conditions keep their household-aligned result.
        """
        entity = str(condition.get("entity") or "household")
        source = self.tables[entity]
        household_ids = self._household_ids_for(entity)

        published = str(condition["reduce"])
        reduce = UK_TRANSLATED_HOUSEHOLD_REDUCTIONS.get(published, published)
        variable = str(condition["variable"])
        if reduce == "any":
            matched = _compare_series(source[variable], condition)
            aggregate = matched.groupby(household_ids).any().astype(float)
            expected = {"operator": "==", "value": True}
        elif reduce == "sum":
            aggregate = source[variable].groupby(household_ids).sum()
            expected = condition
        elif reduce == "count":
            aggregate = source[variable].groupby(household_ids).count()
            expected = condition
        else:
            raise ValueError(
                f"Unsupported UK household reduction {published!r}."
                if published == reduce
                else f"Unsupported UK household reduction {published!r} "
                f"(translated to {reduce!r})."
            )

        households = self.tables["household"]
        ids = households["household_id"]
        matched = _compare_series(ids.map(aggregate).fillna(0.0), expected)
        map_to = str(condition.get("map_to") or "household")
        if map_to != "household":
            if map_to not in {"person", "benunit"}:
                raise ValueError(
                    f"Unsupported UK household condition map_to {map_to!r}."
                )
            matched = self._household_ids_for(map_to).map(
                pd.Series(matched.to_numpy(), index=ids)
            )
            if matched.isna().any():
                raise ValueError(
                    "UK household condition has unmatched household links."
                )
        return np.asarray(matched, dtype=bool)

    def to_frame(self) -> Frame:
        """The frame with the working tables, sharing every column they share."""

        return self.frame.replace_tables(**self.tables, **self.link_tables)


@lru_cache(maxsize=2)
def _uk_contract_targets(
    *,
    national_only: bool = True,
) -> dict[str, Mapping[str, Any]]:
    payload = (
        importlib_resources.files("microcosm.build.uk")
        .joinpath(UK_POPULATION_TARGETS_RESOURCE)
        .read_text()
    )
    contract = json.loads(payload)
    _warn_on_undeclared_geography(contract["targets"])
    return {
        target["target_id"]: target
        for target in contract["targets"]
        if not national_only
        or set(target.get("geography_levels") or ())
        <= UK_NATIONAL_TARGET_GEOGRAPHY_LEVELS
    }


#: The lines a UK contract target can bind on (microcosm#1301): the national
#: line (``load_uk_national_target_inputs``, the release-cut certifier) and the
#: local line (the full dense build, whose solve binds the national rows beside
#: the local surface). They are the modes of the ``calibration_line`` product
#: in ``uk/spec/target_sets.yaml`` (microcosm#1759).
UK_CALIBRATION_LINES: tuple[str, ...] = uk_calibration_lines()


def uk_contract_target_calibration_lines(target: Mapping[str, Any]) -> frozenset[str]:
    """The lines a contract target binds on.

    A target binds on every line unless it declares ``calibration_lines``: a
    non-empty list of distinct lines from :data:`UK_CALIBRATION_LINES`. The
    high-value homes region rows declare ``["local"]`` (microcosm#1301). Since
    microcosm#1095 the national spine reads ``main_residence_value`` off the
    regions' Land Registry knots too, but binding the rows there would move
    the national registry and solve while the knots' tails still place more
    homes in the top bands than the derived stock (microcosm#1112).
    """

    declared = target.get("calibration_lines")
    if declared is None:
        return frozenset(UK_CALIBRATION_LINES)
    target_id = target.get("target_id", "<unknown>")
    if isinstance(declared, (str, bytes)) or not isinstance(declared, Sequence):
        raise ValueError(
            f"UK target {target_id!r} calibration_lines must be a list of lines, "
            f"got {declared!r}."
        )
    lines = [str(line) for line in declared]
    if not lines or len(set(lines)) != len(lines):
        raise ValueError(
            f"UK target {target_id!r} calibration_lines must name at least one "
            f"line, each once; got {lines!r}."
        )
    unknown = sorted(set(lines) - set(UK_CALIBRATION_LINES))
    if unknown:
        raise ValueError(
            f"UK target {target_id!r} calibration_lines names unknown line(s) "
            f"{unknown!r}; the lines are {list(UK_CALIBRATION_LINES)!r}."
        )
    return frozenset(lines)


def uk_off_calibration_line_target_ids(line: str) -> frozenset[str]:
    """The contract targets whose ``calibration_lines`` leave ``line`` out.

    These are the ids that :data:`OFF_CALIBRATION_LINE` names for ``line``, a
    mode of the declared ``calibration_line`` product: the predicate is true
    for a reference whose ``contract_target_id`` is one of them.
    :func:`uk_registry_on_calibration_line` drops their references from the
    compiled registry, and the comparison of stored builds
    (``uk_runtime.stored_builds``) tests stored rows by the same ids.

    Raises:
        ValueError: If ``line`` is not one of :data:`UK_CALIBRATION_LINES`.
    """

    if line not in UK_CALIBRATION_LINES:
        raise ValueError(
            f"unknown UK calibration line {line!r}; the lines are "
            f"{list(UK_CALIBRATION_LINES)!r}."
        )
    return frozenset(
        target_id
        for target_id, target in _uk_contract_targets(national_only=False).items()
        if line not in uk_contract_target_calibration_lines(target)
    )


def uk_registry_on_calibration_line(
    registry: TargetRegistry, *, line: str
) -> tuple[TargetRegistry, dict[str, Any]]:
    """The compiled registry less the references ``line`` does not bind.

    Every committed reference compiles on every line, so the compile-parity
    registries stay complete; a line's solve surface drops the references
    whose contract target's ``calibration_lines`` leave ``line`` out, right
    after the compile and before reconciliation, the measure exclusions and the
    frozen-register check. A line no declaration narrows keeps its registry
    (the same object, so the same version). The receipt names the line, the
    all-lines registry version and count, and the dropped contract targets.

    The line is a mode of the declared ``calibration_line`` product
    (``uk/spec/target_sets.yaml``); its one clause keeps every reference but the
    ones :data:`OFF_CALIBRATION_LINE` names, which this function binds to the
    contract targets that leave ``line`` out (microcosm#1759).
    """

    off_line = uk_off_calibration_line_target_ids(line)

    def contract_target_id(spec: TargetSpec) -> str:
        return str(
            spec.metadata.get("contract_target_id") or spec.name.split("@", 1)[0]
        )

    kept = select_target_set(
        uk_calibration_line_selection(line),
        registry.specs,
        predicates={
            OFF_CALIBRATION_LINE: lambda spec: contract_target_id(spec) in off_line
        },
    ).specs
    on_line = {id(spec) for spec in kept}
    dropped = [spec for spec in registry.specs if id(spec) not in on_line]
    receipt: dict[str, Any] = {
        "line": line,
        "all_lines_registry_version": registry.version,
        "all_lines_reference_count": len(registry.specs),
        "dropped_reference_count": len(dropped),
        "dropped_target_ids": sorted({contract_target_id(spec) for spec in dropped}),
    }
    if not dropped:
        return registry, receipt
    return TargetRegistry(list(kept), country=registry.country), receipt


def _spec_geography(spec: TargetSpec) -> tuple[str, str]:
    """Resolve one compiled target's local or Ledger geography spelling."""

    metadata = spec.metadata

    def spelling(prefix: str, label: str) -> tuple[str, str] | None:
        level_key = f"{prefix}geography_level"
        id_key = f"{prefix}geography_id"
        if level_key not in metadata and id_key not in metadata:
            return None
        level = str(metadata.get(level_key) or "").strip()
        geography_id = str(metadata.get(id_key) or "").strip()
        if not level or not geography_id:
            raise ValueError(
                f"UK target {spec.name!r} has blank {label} geography "
                f"(level={level!r}, id={geography_id!r})."
            )
        return level, geography_id

    local = spelling("", "local")
    ledger = spelling("ledger_", "ledger")
    aliases = {
        code.strip()
        for code in str(metadata.get("geography_id_aliases") or "").split(",")
        if code.strip()
    }
    if (
        local is not None
        and ledger is not None
        and local != ledger
        and not (local[0] == ledger[0] and ledger[1] in aliases)
    ):
        raise ValueError(
            f"UK target {spec.name!r} geography spellings disagree: "
            f"local={local!r}, ledger={ledger!r}."
        )
    resolved = local or ledger
    if resolved is None:
        raise ValueError(
            f"UK target {spec.name!r} names no geography under either the "
            "local or Ledger metadata spelling."
        )

    level, geography_id = resolved
    if local is None or level in UK_NATIONAL_TARGET_GEOGRAPHY_LEVELS:
        contract_target_id = str(
            metadata.get("contract_target_id", spec.name.split("@", 1)[0])
        )
        contract = _uk_contract_targets(national_only=False).get(contract_target_id)
        if contract is None:
            raise ValueError(
                f"UK target {spec.name!r} references unknown contract target "
                f"{contract_target_id!r}."
            )
        declared_levels = tuple(
            str(value).strip()
            for value in contract.get("geography_levels") or ()
            if str(value).strip()
        )
        if level not in declared_levels:
            raise ValueError(
                f"UK target {spec.name!r} resolved national geography level "
                f"{level!r}, which disagrees with contract target "
                f"{contract_target_id!r} levels {list(declared_levels)!r}."
            )
    return level, geography_id


@functools.lru_cache(maxsize=1)
def uk_cross_grain_contract_signatures() -> Mapping[str, Mapping[str, Any]]:
    """The contract as the operator groups it (microcosm#1123).

    A target declared ``signature_incomplete`` (its binding's filters or
    groupby carry the population its measurement block leaves open) gets a
    measurement of its own, so it never exact-matches another target: the
    two-child-limit rows and the Scottish under-one UC row would otherwise share
    one signature, and with the nation grain the Scottish row would sit under
    the GB rows as if it were their part. Its relations are declared by hand.
    """

    incomplete = {
        str(target_id)
        for group in _UK_CROSS_GRAIN_DECLARATIONS.get("signature_incomplete", ())
        for target_id in group["targets"]
    }
    contract = _uk_contract_targets(national_only=False)
    signatures: dict[str, Mapping[str, Any]] = {}
    for target_id, target in contract.items():
        if target_id in incomplete:
            measurement = dict(target.get("measurement") or {})
            measurement["filters"] = [
                {"concept": "uk.target_identity", "equals": target_id}
            ]
            signatures[target_id] = {**target, "measurement": measurement}
        else:
            signatures[target_id] = target
    return MappingProxyType(signatures)


def apply_uk_cross_grain_reconciliation(
    local_frame: pd.DataFrame,
    bound_higher_targets: Iterable[str],
    *,
    reviewed_unbound_higher_targets: Mapping[str, Mapping[str, object]] | None = None,
    licensed_empty_legs: Mapping[str, frozenset[str]] | None = None,
    area_region_codes: Mapping[str, str] | None = None,
    extra_bridges: Sequence[CrossGrainBridge] = (),
    extra_signatures: Mapping[str, Mapping[str, Any]] | None = None,
    check_factor_bounds: bool = True,
    frame_only_positions: Iterable[int] = (),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the standing UK rule to a bound mixed-grain target surface.

    ``extra_bridges`` and ``extra_signatures`` carry the summed fan-out
    controls the joint surface adds for its declared fan-out sum bridges.
    ``check_factor_bounds=False`` records the bridges' factor bounds without
    refusing, for a pass the caller reruns with more rows.
    ``frame_only_positions`` names the rows that bind nothing (the small-cell
    rule's deferred cells), so a wholly deferred leg with no control above it
    is receipted rather than refused (microcosm#1301).

    Increment #762 may extend the grains in the UK rowwise solve only through
    this front door, so detection, reconciliation, and the manifest receipt
    cannot be bypassed.
    """

    leg_of_area = (
        _uk_cross_grain_leg_of_area
        if area_region_codes is None
        else uk_cross_grain_leg_of_area(area_region_codes)
    )
    licences = (
        _uk_licensed_empty_legs_from_membership(
            load_uk_local_target_reference_membership(), leg_of_area=leg_of_area
        )
        if licensed_empty_legs is None
        else licensed_empty_legs
    )
    rule = (
        UK_CROSS_GRAIN_RULE
        if area_region_codes is None
        else replace(UK_CROSS_GRAIN_RULE, leg_of_area=leg_of_area)
    )
    if extra_bridges:
        rule = replace(rule, bridges=(*rule.bridges, *extra_bridges))
    signatures = uk_cross_grain_contract_signatures()
    if extra_signatures:
        signatures = {**signatures, **extra_signatures}
    return apply_cross_grain_reconciliation(
        local_frame,
        bound_higher_targets,
        signatures,
        rule,
        reviewed_unbound_higher_targets=reviewed_unbound_higher_targets,
        licensed_empty_legs=licences,
        check_factor_bounds=check_factor_bounds,
        frame_only_positions=frame_only_positions,
    )


#: The Ledger concept the A15 Chronicle census-household uprating stands on:
#: ONS "Families and households in the UK", Table 5 all-households row, UK,
#: calendar year.
UK_LEDGER_HOUSEHOLDS_TOTAL_CONCEPT = "ons.households_total"
UK_LEDGER_HOUSEHOLDS_TOTAL_GEOGRAPHY = "K02000001"


def uk_ledger_households_total(
    facts: Iterable[Mapping[str, Any]],
    *,
    period: int | str,
) -> dict[str, Any]:
    """Select the published UK household total for ``period`` from the Ledger.

    Exactly one fact must carry the ``ons.households_total`` concept at the
    UK country geography for the calendar year ``period`` with no
    dimensions; zero or several fail closed by name, so an artifact that
    lacks the vintage cannot silently bind the census-vintage household rows.
    """

    target_period = int(period)
    matches = [
        fact
        for fact in facts
        if is_uk_households_total_fact(fact)
        and int(fact["period"]["value"]) == target_period
    ]
    if len(matches) != 1:
        raise ValueError(
            f"UK census household uprating needs exactly one Ledger fact for "
            f"{UK_LEDGER_HOUSEHOLDS_TOTAL_CONCEPT!r} at "
            f"{UK_LEDGER_HOUSEHOLDS_TOTAL_GEOGRAPHY} for calendar year "
            f"{target_period}; found {len(matches)}."
        )
    fact = matches[0]
    value = float(fact.get("value"))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"UK census household uprating reference must be a positive finite "
            f"count, got {fact.get('value')!r}."
        )
    lineage = fact.get("lineage")
    lineage = lineage if isinstance(lineage, Mapping) else {}
    return {
        "concept": UK_LEDGER_HOUSEHOLDS_TOTAL_CONCEPT,
        "geography_id": UK_LEDGER_HOUSEHOLDS_TOTAL_GEOGRAPHY,
        "period": target_period,
        "value": value,
        "semantic_fact_key": str(fact.get("semantic_fact_key", "")),
        "aggregate_fact_key": str(fact.get("aggregate_fact_key", "")),
        "source_record_id": str(lineage.get("source_record_id", "")),
    }


def is_uk_households_total_fact(fact: Mapping[str, Any]) -> bool:
    """Whether :func:`uk_ledger_households_total` selects ``fact`` at some period.

    The ``ons.households_total`` concept at the UK country geography, for a
    calendar year that reads as a whole number, with no dimensions: the test
    the total makes, for whichever year the fact is for. The UK loaders keep
    such a fact beside the local-area selection, which no selector names.
    """

    alignment = fact.get("concept_alignment")
    if not isinstance(alignment, Mapping):
        return False
    if alignment.get("canonical_concept") != UK_LEDGER_HOUSEHOLDS_TOTAL_CONCEPT:
        return False
    geography = fact.get("geography")
    if not isinstance(geography, Mapping) or geography.get("id") != (
        UK_LEDGER_HOUSEHOLDS_TOTAL_GEOGRAPHY
    ):
        return False
    fact_period = fact.get("period")
    if not isinstance(fact_period, Mapping):
        return False
    if fact_period.get("type") != "calendar_year":
        return False
    try:
        int(fact_period.get("value"))
    except (TypeError, ValueError):
        return False
    return not fact.get("dimensions")


#: The nations' official household estimates (microcosm#1123, decision
#: "nations win"): their sum is the UK household level the census household
#: cells are uprated to, before the nation and region bridge places it.
UK_NATION_HOUSEHOLD_CONTROL_TARGET_IDS = (
    "ons.households.english_regions",
    "welshgov.households.wales",
    "nrs.households.scotland",
    "nisra.households.northern_ireland",
)


def uk_nation_households_reference(
    national_registry: TargetRegistry,
    facts: Iterable[Mapping[str, Any]],
    *,
    period: int | str,
) -> dict[str, Any]:
    """The UK household level as the sum of the nations' official estimates.

    A15 uprated every census household cell by one UK factor onto the LFS UK
    total. Since #1123 the nations' own estimates win: the reference is their
    sum, read from the national register the solve binds, and the LFS UK
    total stays as a diagnostic with its gap recorded.
    """

    members: dict[str, float] = {}
    for spec in national_registry.specs:
        target_id = str(spec.metadata.get("contract_target_id", spec.name))
        if target_id in UK_NATION_HOUSEHOLD_CONTROL_TARGET_IDS:
            members[target_id] = members.get(target_id, 0.0) + float(spec.value)
    missing = sorted(set(UK_NATION_HOUSEHOLD_CONTROL_TARGET_IDS) - set(members))
    if missing:
        raise ValueError(
            f"UK census household uprating needs every nation household control; "
            f"the national register lacks {missing}."
        )
    value = math.fsum(members.values())
    lfs = uk_ledger_households_total(facts, period=period)
    return {
        "concept": "uk.nation_household_controls_sum",
        "geography_id": UK_LEDGER_HOUSEHOLDS_TOTAL_GEOGRAPHY,
        "period": int(period),
        "value": value,
        "members": dict(sorted(members.items())),
        "lfs_uk_total": lfs,
        "gap_to_lfs_uk_total": value - float(lfs["value"]),
        "relative_gap_to_lfs_uk_total": value / float(lfs["value"]) - 1.0,
    }


def uk_census_household_uprating(
    local_registry: TargetRegistry,
    households_reference: Mapping[str, Any],
    *,
    period: int | str,
) -> dict[str, Any]:
    """Derive per-grain factors from compiled Chronicle census households."""

    reference_value = float(households_reference["value"])
    if int(households_reference.get("period", period)) != int(period):
        raise ValueError(
            "UK census household uprating reference period "
            f"{households_reference.get('period')!r} is not the calibration "
            f"period {period!r}."
        )
    grouped: dict[str, list[TargetSpec]] = {}
    for spec in local_registry.specs:
        if not spec.name.startswith(f"{UK_CENSUS_HOUSEHOLDS_TARGET_ID}@"):
            continue
        level, _ = _spec_geography(spec)
        if level not in {"constituency", "local_authority"}:
            raise ValueError(
                f"UK census household target {spec.name!r} has unsupported "
                f"geography level {level!r}."
            )
        from_period = spec.metadata.get("uprating_from_period")
        to_period = spec.metadata.get("uprating_to_period")
        try:
            held_to_period = int(to_period) == int(period)
            int(from_period)
        except (TypeError, ValueError):
            held_to_period = False
        if not held_to_period:
            raise ValueError(
                f"UK census household target {spec.name!r} must carry an "
                f"identity hold to period {period!r}."
            )
        grouped.setdefault(level, []).append(spec)
    if set(grouped) != {"constituency", "local_authority"}:
        raise ValueError(
            "UK census household uprating requires compiled constituency and "
            "local_authority cells."
        )
    grains: dict[str, dict[str, Any]] = {}
    for level, specs in sorted(grouped.items()):
        total = math.fsum(float(spec.value) for spec in specs)
        if not np.isfinite(total) or total <= 0:
            raise ValueError(
                f"UK census household {level} total must be positive and finite."
            )
        factor = reference_value / total
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(
                f"UK census household {level} uprating factor is invalid: {factor!r}."
            )
        grains[level] = {
            "cells": len(specs),
            "census_households_total": total,
            "census_years": sorted(
                {int(spec.metadata["uprating_from_period"]) for spec in specs}
            ),
            "factor": factor,
        }
    return {
        "applied": True,
        "period": int(period),
        "reference": dict(households_reference),
        "grains": grains,
        "adjudication": (
            "microcosm#887 (per-grain Chronicle denominator supersedes #762 "
            "A15; A17 rule unchanged, factor moves from 1.0335759 to the "
            "LA-grain 1.0335595)"
        ),
    }


def uk_private_rent_mean_to_total(
    target_frame: pd.DataFrame,
    *,
    months: int | float = 12,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compose PIPR monthly price levels into annual private-rent totals.

    The rowwise calibration surface is linear in household weights, so each
    ``rent/private_rent`` price level is multiplied by the matching authority's
    bound ``tenure/private_rent`` household count and the months in a year.
    """

    if target_frame.empty or "metric" not in target_frame.columns:
        return target_frame.copy(deep=True), {
            "applied": False,
            "reason": "no private_rent rows on the surface",
        }
    rent_positions = np.flatnonzero(
        target_frame["metric"].astype(str).to_numpy() == "rent/private_rent"
    )
    if not len(rent_positions):
        return target_frame.copy(deep=True), {
            "applied": False,
            "reason": "no private_rent rows on the surface",
        }

    tenure_positions_by_area = {
        str(target_frame.iloc[position]["area_code"]): position
        for position in np.flatnonzero(
            target_frame["metric"].astype(str).to_numpy() == "tenure/private_rent"
        )
    }
    rent_areas = [
        str(target_frame.iloc[position]["area_code"]) for position in rent_positions
    ]
    missing_areas = sorted(set(rent_areas) - set(tenure_positions_by_area))
    if missing_areas:
        raise ValueError(
            "private-rent price levels have no tenure/private_rent row for "
            f"area(s) {missing_areas}."
        )

    def _positive_finite(value: Any) -> float | None:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if np.isfinite(numeric) and numeric > 0 else None

    invalid_mean_areas = sorted(
        {
            str(target_frame.iloc[position]["area_code"])
            for position in rent_positions
            if _positive_finite(target_frame.iloc[position]["value"]) is None
        }
    )
    if invalid_mean_areas:
        raise ValueError(
            "private-rent monthly mean must be positive and finite for area(s) "
            f"{invalid_mean_areas}."
        )
    invalid_tenure_areas = sorted(
        {
            area_code
            for area_code in rent_areas
            if _positive_finite(
                target_frame.iloc[tenure_positions_by_area[area_code]]["value"]
            )
            is None
        }
    )
    if invalid_tenure_areas:
        raise ValueError(
            "tenure/private_rent value must be positive and finite for area(s) "
            f"{invalid_tenure_areas}."
        )

    composed = target_frame.copy(deep=True)
    if "metadata" not in composed.columns:
        composed["metadata"] = None
    cells_detail: list[dict[str, Any]] = []
    for position, area_code in zip(rent_positions, rent_areas, strict=True):
        tenure_position = tenure_positions_by_area[area_code]
        mean = float(target_frame.iloc[position]["value"])
        renter_households = float(target_frame.iloc[tenure_position]["value"])
        total = float(months) * mean * renter_households
        existing_metadata = target_frame.iloc[position].get("metadata")
        metadata = (
            dict(existing_metadata) if isinstance(existing_metadata, Mapping) else {}
        )
        metadata.update(
            {
                "price_level_mean_monthly": mean,
                "renter_households": renter_households,
                "renter_households_target_name": str(
                    target_frame.iloc[tenure_position]["target_name"]
                ),
            }
        )
        composed.iat[int(position), composed.columns.get_loc("value")] = total
        composed.iat[int(position), composed.columns.get_loc("metadata")] = metadata
        cells_detail.append(
            {
                "area_code": area_code,
                "mean_monthly_rent": mean,
                "renter_households": renter_households,
                "total": total,
            }
        )
    return composed, {
        "applied": True,
        "months": months,
        "cells": len(cells_detail),
        "adjudication": "microcosm#355 (ruling 2026-09-08)",
        "reason": (
            "PIPR supplies monthly private-rent price levels while the bound "
            "metric is an annual weighted total; compose each mean with the "
            "same authority's private-renter household count, SPREE-drifted in "
            "England and reconciled to the nation household controls."
        ),
        "price_level_source": ("ons_pipr_private_rents calendar_year_average 2025"),
        "renter_count_source": (
            "ons.tenure.private_rent (SPREE-drifted in England, reconciled to "
            "the nation household controls)"
        ),
        "cells_detail": cells_detail,
    }


#: Scotland's PIPR rents: means over its 18 BRMAs (microcosm#1090, #1262).
UK_PRIVATE_RENT_BRMA_METRIC = "rent/private_rent_brma"


def uk_private_rent_brma_mean_to_total(
    target_frame: pd.DataFrame,
    *,
    months: int | float = 12,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compose Scotland's PIPR BRMA rent means into annual totals.

    A BRMA's private renters are no bound cell: the BRMAs overlap the
    councils. Each BRMA's count is the sum over councils of the council's
    share of the BRMA's private renters in Census 2022 (UV404 by output area,
    ``scotland_brma_la_overlap.json``) times the council's reconciled
    ``tenure/private_rent`` cell, so the counts add up to Scotland's
    reconciled private renters, and the row is ``months`` x the BRMA's mean
    x its count (microcosm#1090, #1262). A council without its tenure cell
    refuses: its renters would drop out of every BRMA it touches.
    """

    if target_frame.empty or "metric" not in target_frame.columns:
        return target_frame.copy(deep=True), {
            "applied": False,
            "reason": "no Scottish BRMA private-rent rows on the surface",
        }
    metrics = target_frame["metric"].astype(str).to_numpy()
    rent_positions = np.flatnonzero(metrics == UK_PRIVATE_RENT_BRMA_METRIC)
    if not len(rent_positions):
        return target_frame.copy(deep=True), {
            "applied": False,
            "reason": "no Scottish BRMA private-rent rows on the surface",
        }

    overlap = load_uk_scotland_brma_la_overlap()
    brma_by_code = {
        str(entry["pipr_area_code"]): str(brma)
        for brma, entry in overlap["brmas"].items()
    }
    tenure_by_council: dict[str, float] = {}
    for position in np.flatnonzero(metrics == "tenure/private_rent"):
        row = target_frame.iloc[position]
        if "area_type" in target_frame.columns and str(row["area_type"]) != "la":
            continue
        tenure_by_council[str(row["area_code"])] = float(row["value"])
    shares: dict[str, list[tuple[str, float]]] = {}
    for item in scotland_brma_council_overlaps("private_rented_households"):
        shares.setdefault(item.brma, []).append(
            (item.local_authority, item.share_of_council)
        )
    councils = sorted({council for pairs in shares.values() for council, _ in pairs})
    missing = [council for council in councils if council not in tenure_by_council]
    if missing:
        raise ValueError(
            "Scottish BRMA private-rent rows need every Scottish council's "
            f"tenure/private_rent row; missing {missing}."
        )
    invalid = [
        council
        for council in councils
        if not np.isfinite(tenure_by_council[council])
        or tenure_by_council[council] <= 0
    ]
    if invalid:
        raise ValueError(
            "tenure/private_rent value must be positive and finite for "
            f"council(s) {invalid}."
        )

    composed = target_frame.copy(deep=True)
    if "metadata" not in composed.columns:
        composed["metadata"] = None
    cells_detail: list[dict[str, Any]] = []
    for position in rent_positions:
        row = target_frame.iloc[position]
        area_code = str(row["area_code"])
        brma = brma_by_code.get(area_code)
        if brma is None:
            raise ValueError(
                f"Scottish BRMA private-rent row {area_code!r} is not one of the "
                "overlap's 18 BRMAs."
            )
        mean = float(row["value"])
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError(
                "private-rent monthly mean must be positive and finite for "
                f"BRMA {area_code!r}."
            )
        renter_households = math.fsum(
            share * tenure_by_council[council] for council, share in shares[brma]
        )
        total = float(months) * mean * renter_households
        existing_metadata = row.get("metadata")
        metadata = (
            dict(existing_metadata) if isinstance(existing_metadata, Mapping) else {}
        )
        metadata.update(
            {
                "price_level_mean_monthly": mean,
                "renter_households": renter_households,
                "renter_households_councils": len(shares[brma]),
                "renter_households_basis": (
                    "Census 2022 council shares of the BRMA's private renters "
                    "(scotland_brma_la_overlap.json) x the councils' reconciled "
                    "tenure/private_rent cells"
                ),
            }
        )
        composed.iat[int(position), composed.columns.get_loc("value")] = total
        composed.iat[int(position), composed.columns.get_loc("metadata")] = metadata
        cells_detail.append(
            {
                "area_code": area_code,
                "brma": brma,
                "mean_monthly_rent": mean,
                "renter_households": renter_households,
                "councils": len(shares[brma]),
                "total": total,
            }
        )
    return composed, {
        "applied": True,
        "months": months,
        "cells": len(cells_detail),
        "adjudication": "microcosm#1262 plan (María, 2026-10-16)",
        "reason": (
            "PIPR publishes Scotland's rents as monthly means over its 18 BRMAs, "
            "which overlap the councils; each BRMA's private renters are the "
            "councils' reconciled renters in the shares Census 2022 places them "
            "in the BRMA, and the bound metric is the annual total."
        ),
        "price_level_source": "ons_pipr_private_rents calendar_year_average 2025",
        "renter_count_source": (
            "ons.tenure.private_rent (councils) x scotland_brma_la_overlap.json"
        ),
        "councils": len(councils),
        "renter_households_total": math.fsum(
            tenure_by_council[council] for council in councils
        ),
        "cells_detail": cells_detail,
    }


def _is_census_vintage_hold(
    metadata: Mapping[str, Any],
    period: int | str,
    *,
    census_years: frozenset[int] | None = None,
) -> bool:
    """True for a compiled reference held from its grain's census vintage."""

    years = frozenset({2021, 2022}) if census_years is None else census_years
    from_period = metadata.get("uprating_from_period")
    to_period = metadata.get("uprating_to_period")
    if from_period is None or to_period is None:
        return False
    try:
        return int(from_period) in years and int(to_period) == int(period)
    except (TypeError, ValueError):
        return False


def uk_local_target_surface(
    local_registry: TargetRegistry,
    *,
    bound_national_target_ids: Iterable[str],
    period: int | str,
    reviewed_unbound_higher_targets: Mapping[str, Mapping[str, object]] | None = None,
    licensed_empty_legs: Mapping[str, frozenset[str]] | None = None,
    census_household_uprating: Mapping[str, Any] | None = None,
    area_region_codes: Mapping[str, str] | None = None,
    fanout_sum_controls: Mapping[str, Mapping[str, Any]] | None = None,
    deferred_cells: Sequence[Mapping[str, Any]] = (),
    off_surface_cells: Sequence[Mapping[str, Any]] = (),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble and reconcile the present-cell UK local target surface.

    ``census_household_uprating`` is the #887 per-grain receipt. Eligible
    census-household and tenure holds take their grain's factor.
    ``fanout_sum_controls`` is the national reconciliation's receipt of each
    declared fan-out's total over the full register (#1123): a surface that
    binds a fan-out sum bridge's area cells must carry it.
    ``deferred_cells`` are the small-cell rule's deferrals
    (``uk_small_cell_deferred_cells``): they always join the reconciliation
    frame. ``off_surface_cells`` are the membership's other signed cells
    that are not bound (``uk_off_surface_cells``): where a control moves
    their leg they join the frame, so the leg's bound cells do not take
    their share (``uk_runtime.off_surface_cells``). Under a run's own ladder
    (``area_region_codes``), a cell of either kind whose English area the
    ladder cannot place is left out and named in the receipt when the
    membership binds some cell for the area; otherwise it refuses.
    """

    if census_household_uprating is None:
        uprating_receipt: dict[str, Any] = {
            "applied": False,
            "grains": {},
            "reason": "no census household uprating receipt supplied.",
        }
    elif not census_household_uprating.get("applied"):
        uprating_receipt = dict(census_household_uprating)
        uprating_receipt["applied"] = False
        uprating_receipt.setdefault("grains", {})
    else:
        uprating_receipt = dict(census_household_uprating)
        grains = uprating_receipt.get("grains")
        if not isinstance(grains, Mapping):
            raise ValueError("census household uprating grains must be a mapping.")
        for level, grain in grains.items():
            factor = float(grain["factor"])
            if not np.isfinite(factor) or factor <= 0:
                raise ValueError(
                    f"census household {level} uprating factor is invalid: {factor!r}."
                )
    # microcosm#762 A17 (ruling 2026-09-03): census tenure cells share the
    # Chronicle census-household universe at the same grain. Identity-held
    # household and tenure cells take that grain's factor, preserving the
    # published tenure shares. A tenure cell compiled directly at the
    # calibration period carries no hold and is never touched.
    tenure_uprated: dict[str, int] = {}
    tenure_holds: list[dict[str, Any]] = []
    gas_connected_uprated: dict[str, int] = {}
    gas_connected_holds: list[dict[str, Any]] = []
    household_uprated: dict[str, int] = {}
    household_holds: list[dict[str, Any]] = []

    level_to_area_type = {
        level: area_type
        for area_type, level in AREA_TYPE_TO_LEDGER_GEOGRAPHY_LEVEL.items()
    }
    target_id_to_metric = {
        target_id: metric
        for metric, sharers in _uk_local_metric_targets().items()
        for target_id, _ in sharers
    }
    output_rows: list[dict[str, Any]] = []
    #: Each output row's value before any index or factor moved it.
    published_values: list[float] = []
    reconciliation_rows: list[dict[str, Any]] = []
    national_control_groups: dict[tuple[str, str], list[tuple[str, str, float]]] = {}
    for spec in local_registry.specs:
        geography_level, geography_id = _spec_geography(spec)
        contract_target_id = str(
            spec.metadata.get("contract_target_id", spec.name.split("@", 1)[0])
        )
        if geography_level in level_to_area_type:
            area_type = level_to_area_type[geography_level]
            metric = target_id_to_metric.get(contract_target_id)
            if metric is None:
                raise ValueError(
                    "UK local target surface cannot map contract target "
                    f"{contract_target_id!r} to a PolicyEngine metric."
                )
            allowed = set(metric_names(area_type))
            if metric not in allowed:
                raise ValueError(
                    f"UK local target surface metric {metric!r} is not declared "
                    f"for area_type {area_type!r}."
                )
            output_position = len(output_rows)
            value = float(spec.value)
            is_households = contract_target_id == UK_CENSUS_HOUSEHOLDS_TARGET_ID
            is_tenure = contract_target_id.startswith("ons.tenure.")
            # microcosm#1207: the gas-connected cells are census households
            # times a meter share, so they share the grain's factor.
            is_gas_connected = (
                contract_target_id == UK_GAS_CONNECTED_HOUSEHOLDS_TARGET_ID
            )
            if is_households or is_tenure or is_gas_connected:
                from_period = spec.metadata.get("uprating_from_period")
                to_period = spec.metadata.get("uprating_to_period")
                grain = uprating_receipt.get("grains", {}).get(geography_level)
                years = (
                    frozenset(grain.get("census_years", ())) if grain else frozenset()
                )
                attempted = from_period is not None or to_period is not None
                eligible = attempted and _is_census_vintage_hold(
                    spec.metadata, period, census_years=years
                )
                factor = float(grain["factor"]) if grain else 1.0
                applied = bool(
                    eligible and grain is not None and uprating_receipt.get("applied")
                )
                if is_households and uprating_receipt.get("applied") and not applied:
                    raise ValueError(
                        f"UK census household denominator {spec.name!r} is not "
                        f"eligible for its {geography_level} grain factor."
                    )
                if applied:
                    value *= factor
                    applied_by_vintage = (
                        household_uprated
                        if is_households
                        else gas_connected_uprated
                        if is_gas_connected
                        else tenure_uprated
                    )
                    applied_by_vintage[str(from_period)] = (
                        applied_by_vintage.get(str(from_period), 0) + 1
                    )
                    reason = "census_vintage_hold_uprated"
                elif not attempted:
                    reason = "no_identity_hold"
                elif grain is None:
                    reason = "missing_grain_uprating"
                elif not eligible:
                    reason = "hold_not_from_grain_census_vintage_or_wrong_period"
                else:
                    reason = "census_household_uprating_not_applied"
                hold_rows = (
                    household_holds
                    if is_households
                    else gas_connected_holds
                    if is_gas_connected
                    else tenure_holds
                )
                hold_rows.append(
                    {
                        "target_name": spec.name,
                        "geography_level": geography_level,
                        "from_period": from_period,
                        "to_period": to_period,
                        "attempted": attempted,
                        "eligible": eligible,
                        "applied": applied,
                        "skipped": not applied,
                        "reason": reason,
                    }
                )
            output_rows.append(
                {
                    "area_type": area_type,
                    "area_code": geography_id,
                    "metric": metric,
                    "value": value,
                    "target_name": spec.name,
                    "family": family_for_metric(metric),
                    "source_family": spec.family,
                    "source": spec.source,
                    "period": period,
                    "contract_target_id": contract_target_id,
                    "hierarchy": spec.hierarchy,
                }
            )
            published_values.append(uk_value_before_uprating(spec))
            reconciliation_rows.append(
                {
                    "grain": area_type,
                    "geography_id": geography_id,
                    "target_id": f"contract:{contract_target_id}",
                    "value": value,
                    "_output_position": output_position,
                }
            )
        elif geography_level in UK_NATIONAL_TARGET_GEOGRAPHY_LEVELS:
            value = float(spec.value)
            if not np.isfinite(value):
                raise ValueError(
                    f"UK national target cell {spec.name!r} has non-finite "
                    f"value {value!r}."
                )
            # A region-tier row declares the grain the cross-grain operator
            # places it at (``cross_grain_grain``): Chronicle stamps the
            # Welsh, Scottish and Northern Irish population at ``country``,
            # but on the surface those rows are the same ITL1 tier as the
            # nine English regions and must not outrank them (microcosm#905).
            # The selector and ledger metadata keep Chronicle's level.
            grain = uk_cross_grain_grain(spec.metadata, geography_level, geography_id)
            if grain not in UK_CROSS_GRAIN_GRAIN_PRECEDENCE:
                raise ValueError(
                    f"UK national target cell {spec.name!r} declares "
                    f"cross_grain_grain {grain!r}, which is not one of "
                    f"{UK_CROSS_GRAIN_GRAIN_PRECEDENCE}."
                )
            national_control_groups.setdefault(
                (contract_target_id, geography_id), []
            ).append((spec.name, grain, value))
        else:
            raise ValueError(
                f"UK target {spec.name!r} names unsupported geography_level "
                f"{geography_level!r}."
            )

    bridge_control_ids = {
        target_id
        for bridge in UK_CROSS_GRAIN_BRIDGES
        for target_id in bridge.higher_target_ids
    }
    fanout_target_ids = {
        target_id
        for (target_id, _), cells in national_control_groups.items()
        if len(cells) > 1 and target_id not in bridge_control_ids
    }
    fanout_targets_not_controls: list[dict[str, Any]] = []
    for (target_id, geography_id), cells in national_control_groups.items():
        cell_names = sorted(name for name, _, _ in cells)
        geography_levels = sorted({level for _, level, _ in cells})
        if len(geography_levels) != 1:
            raise ValueError(
                f"UK national target {target_id!r} at {geography_id!r} has "
                f"fan-out cells {cell_names} with mixed geography levels "
                f"{geography_levels}."
            )
        activated_sum = math.fsum(value for _, _, value in cells)
        if not math.isfinite(activated_sum):
            raise ValueError(
                f"UK national target {target_id!r} at {geography_id!r} has "
                f"fan-out cells {cell_names} with a non-finite summed total."
            )
        if target_id in bridge_control_ids and len(cells) > 1:
            raise ValueError(
                f"UK national target {target_id!r} is a cross-grain bridge control "
                f"but fans out into {len(cells)} cells {cell_names} at "
                f"{geography_id!r}; a bridge control must be one cell per geography."
            )
        if target_id in fanout_target_ids:
            if len(cells) == 1:
                # The target-id rule drops the target as a control at every
                # geography once it fans out at any; say so where it is a
                # single cell rather than dropping it silently.
                fanout_targets_not_controls.append(
                    {
                        "target_id": target_id,
                        "geography_id": geography_id,
                        "cells": 1,
                        "cell_names": cell_names,
                        "activated_sum": activated_sum,
                        "reason": (
                            "Single cell at this geography, but the target fans "
                            "out at another geography, so the target-id rule "
                            "drops it as a control everywhere."
                        ),
                    }
                )
            if len(cells) > 1:
                fanout_targets_not_controls.append(
                    {
                        "target_id": target_id,
                        "geography_id": geography_id,
                        "cells": len(cells),
                        "cell_names": cell_names,
                        "activated_sum": activated_sum,
                        "reason": (
                            "The activated cells are a band subset, so this "
                            "distribution is not a cross-grain control."
                        ),
                    }
                )
            continue
        reconciliation_rows.extend(
            {
                "grain": geography_level,
                "geography_id": geography_id,
                "target_id": f"contract:{target_id}",
                "value": value,
                "_output_position": None,
            }
            for _, geography_level, value in cells
        )

    bound_control_ids = tuple(
        str(target_id)
        for target_id in bound_national_target_ids
        if str(target_id) not in fanout_target_ids
    )

    fanout_bridges, fanout_signatures, fanout_rows = _uk_fanout_sum_controls(
        output_rows, fanout_sum_controls
    )
    reconciliation_rows.extend(fanout_rows)
    # Small-cell deferrals (#1123 item 7) take their share of their leg's
    # control in the reconciliation and are dropped from the output. Under a
    # run's own ladder a deferral is placed as an off-surface cell is below
    # (microcosm#1278): an area the ladder lacks but the membership binds
    # cells for marks a narrowed run, so the deferral is left out and named.
    run_leg_of_area = (
        None
        if area_region_codes is None
        else uk_cross_grain_leg_of_area(area_region_codes)
    )
    placed_deferrals = []
    deferrals_outside_the_ladder: set[str] = set()
    for cell in deferred_cells:
        if run_leg_of_area is not None:
            try:
                run_leg_of_area(str(cell["geography_id"]))
            except ValueError:
                if not cell.get("area_has_bound_cells"):
                    raise
                deferrals_outside_the_ladder.add(str(cell["geography_id"]))
                continue
        placed_deferrals.append(cell)
    # A deferral keeps its published value, before any index, so it is grown
    # by its target's bound cells' own index at its grain and takes its share
    # of the leg at the surface's period, as an off-surface cell does
    # (microcosm#1420: the pension income cells grow by ITL Table 2.5). A
    # target no index moves grows by exactly one.
    bound_growth: dict[tuple[str, str], list[float]] = {}
    for position, row in enumerate(output_rows):
        totals = bound_growth.setdefault(
            (str(row["contract_target_id"]), str(row["area_type"])), [0.0, 0.0]
        )
        totals[0] += float(row["value"])
        totals[1] += float(published_values[position])
    deferral_growth: dict[str, float] = {}
    for cell in placed_deferrals:
        grain = (
            "la"
            if cell["geography_level"] == "local_authority"
            else str(cell["geography_level"])
        )
        frame_total, published_total = bound_growth.get(
            (str(cell["target_id"]), grain), (0.0, 0.0)
        )
        growth = frame_total / published_total if published_total else 1.0
        if growth != 1.0:
            deferral_growth[f"{cell['target_id']}@{grain}"] = growth
        reconciliation_rows.append(
            {
                "grain": grain,
                "geography_id": str(cell["geography_id"]),
                "target_id": f"contract:{cell['target_id']}",
                "value": float(cell["value"]) * growth,
                "_output_position": None,
            }
        )
    bound_control_ids = (
        *bound_control_ids,
        *(bridge.higher_target_ids[0] for bridge in fanout_bridges),
    )

    def reconcile(
        *, check_factor_bounds: bool = True
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        frame = pd.DataFrame(
            reconciliation_rows,
            columns=["grain", "geography_id", "target_id", "value", "_output_position"],
        )
        raw = frame[["grain", "geography_id", "target_id", "value"]]
        # The area rows that bind nothing (deferred and off-surface cells): a
        # leg holding only deferred ones needs no control (microcosm#1301).
        frame_only = [
            position
            for position, row in enumerate(reconciliation_rows)
            if row["_output_position"] is None
            and row["grain"] in level_to_area_type.values()
        ]
        result, pass_receipt = apply_uk_cross_grain_reconciliation(
            raw,
            bound_control_ids,
            reviewed_unbound_higher_targets=reviewed_unbound_higher_targets,
            licensed_empty_legs=licensed_empty_legs,
            area_region_codes=area_region_codes,
            extra_bridges=fanout_bridges,
            extra_signatures=fanout_signatures,
            check_factor_bounds=check_factor_bounds,
            frame_only_positions=frame_only,
        )
        return frame, raw, result, pass_receipt

    coverage = uk_cross_grain_coverage_receipt()
    # A bridge's factor bound is a property of the whole frame, off-surface
    # cells included, so a surface that has them is bounded on its last pass
    # only (microcosm#1302 review).
    reconciliation, raw_surface, reconciled, receipt = reconcile(
        check_factor_bounds=not off_surface_cells
    )
    off_surface_rows: list[dict[str, Any]] = []
    off_surface_receipt: dict[str, Any] = {
        "deferred_with_value": [],
        "implied_absent": [],
        "rows_added": 0,
    }
    areas_outside_the_ladder: set[str] = set()
    if off_surface_cells:
        # The first pass names the legs a control moves; only there can a
        # cell that is off the surface leave its share on its neighbours.
        leg_of_area = (
            _uk_cross_grain_leg_of_area
            if area_region_codes is None
            else uk_cross_grain_leg_of_area(area_region_codes)
        )
        before = reconciliation["value"].to_numpy(dtype=np.float64)
        after = reconciled["value"].to_numpy(dtype=np.float64)
        bound_rows = []
        controlled_legs: set[tuple[str, str, str]] = set()
        frame_only_rows = []
        #: Census households by (grain, area): what an implied cell's share
        #: of its leg is bounded against.
        households: dict[tuple[str, str], float] = {}
        for position, row in enumerate(reconciliation_rows):
            if row["grain"] not in level_to_area_type.values():
                continue
            target_id = str(row["target_id"]).removeprefix("contract:")
            if target_id == UK_CENSUS_HOUSEHOLDS_TARGET_ID:
                households[(str(row["grain"]), str(row["geography_id"]))] = float(
                    row["value"]
                )
            if row["_output_position"] is None:
                frame_only_rows.append({**row, "target_id": target_id})
                continue
            bound_rows.append(
                {
                    "target_id": target_id,
                    "grain": row["grain"],
                    "geography_id": row["geography_id"],
                    "value": row["value"],
                    "published_value": published_values[row["_output_position"]],
                }
            )
            if before[position] != after[position]:
                controlled_legs.add(
                    (target_id, str(row["grain"]), leg_of_area(row["geography_id"]))
                )
        placed_cells = []
        for cell in off_surface_cells:
            # Under the committed crosswalk an area that cannot be placed is
            # a register defect and refuses. Under a run's own ladder it is
            # left out and named in the receipt only when the membership
            # binds some cell for it: a whole run then binds that cell, and
            # the frame refuses a bound cell its ladder cannot place, so a
            # run that reaches this point is a narrowed one (a sample or a
            # fixture). An area the membership binds nothing for has no such
            # guard: left out, its share would land on its neighbours again.
            area = str(cell["geography_id"])
            try:
                leg_of_area(area)
            except ValueError:
                if area_region_codes is None or not cell.get("area_has_bound_cells"):
                    raise
                areas_outside_the_ladder.add(area)
                continue
            placed_cells.append(cell)
            if (
                str(cell["target_id"]) == UK_CENSUS_HOUSEHOLDS_TARGET_ID
                and cell.get("value") is not None
            ):
                grain = level_to_area_type.get(str(cell["geography_level"]))
                households.setdefault((str(grain), area), float(cell["value"]))
        off_surface_rows, off_surface_receipt = uk_off_surface_frame_rows(
            bound_rows,
            placed_cells,
            leg_of_area=leg_of_area,
            controlled_legs=controlled_legs,
            frame_only_rows=frame_only_rows,
            share_reference=households or None,
        )
        reconciliation_rows.extend(off_surface_rows)
        reconciliation, raw_surface, reconciled, receipt = reconcile()
    receipt["off_surface_cells"] = {
        **off_surface_receipt,
        "areas_outside_the_ladder": sorted(areas_outside_the_ladder),
    }
    receipt["small_cell_deferrals"] = {
        "rows_added": len(placed_deferrals),
        "areas_outside_the_ladder": sorted(deferrals_outside_the_ladder),
        "grown_by_bound_index": dict(sorted(deferral_growth.items())),
    }
    receipt["fanout_sum_bridges"] = _assert_uk_fanout_sum_agreement(
        local_registry,
        fanout_sum_controls,
        off_surface_rows=off_surface_rows,
        deferred_cells=placed_deferrals,
    )
    # A share_of_parent member may be missing only where the membership signs
    # its cell off the surface and no control moves its leg; any other gap in
    # a partition refuses (microcosm#931).
    reconciled, partition_receipt = apply_cross_grain_partitions(
        raw_surface,
        reconciled,
        UK_CROSS_GRAIN_PARTITIONS,
        signed_absent=tuple(
            (str(cell["target_id"]), str(cell["geography_id"]))
            for cell in off_surface_cells
            if cell.get("reason_id") is not None
        ),
    )
    receipt["fanout_targets_not_controls"] = fanout_targets_not_controls
    receipt["partitions"] = partition_receipt
    receipt["coverage"] = coverage

    def cell_receipt(
        holds: list[dict[str, Any]],
        uprated: Mapping[str, int],
    ) -> dict[str, Any]:
        return {
            "applied": bool(uprated),
            "cells": int(sum(uprated.values())),
            "total_cells": len(holds),
            "attempted_cells": sum(row["attempted"] for row in holds),
            "eligible_cells": sum(row["eligible"] for row in holds),
            "skipped_cells": sum(row["skipped"] for row in holds),
            "holds": holds,
            "by_census_vintage": dict(sorted(uprated.items())),
        }

    uprating_receipt["household_cells"] = cell_receipt(
        household_holds, household_uprated
    )
    uprating_receipt["tenure_cells"] = {
        **cell_receipt(tenure_holds, tenure_uprated),
        "adjudication": "microcosm#762 (A17, ruling 2026-09-03)",
        "reason": (
            "Census tenure cells held to the calibration period take the "
            "corresponding Chronicle census-household grain factor so their "
            "published shares remain unchanged."
        ),
    }
    uprating_receipt["gas_connected_cells"] = {
        **cell_receipt(gas_connected_holds, gas_connected_uprated),
        "adjudication": "microcosm#1207 (plan approved 2026-10-14)",
        "reason": (
            "Gas-connected households are census households times a DESNZ "
            "meter share; held to the calibration period, they take the "
            "census-household grain factor so the share is unchanged."
        ),
    }
    receipt["census_household_uprating"] = uprating_receipt
    for position, value in enumerate(reconciled["value"].to_numpy(dtype=np.float64)):
        output_position = reconciliation.iloc[position]["_output_position"]
        if pd.notna(output_position):
            output_rows[int(output_position)]["value"] = float(value)
    surface, private_rent_receipt = uk_private_rent_mean_to_total(
        pd.DataFrame(output_rows)
    )
    receipt["private_rent_mean_to_total"] = private_rent_receipt
    surface, brma_receipt = uk_private_rent_brma_mean_to_total(surface)
    receipt["private_rent_brma_mean_to_total"] = brma_receipt
    return surface, receipt


def _uk_fanout_sum_controls(
    output_rows: Sequence[Mapping[str, Any]],
    fanout_sum_controls: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[
    tuple[CrossGrainBridge, ...],
    dict[str, Mapping[str, Any]],
    list[dict[str, Any]],
]:
    """Summed fan-out control rows for the area targets this surface binds.

    Each declared fan-out sum bridge whose area target has cells here adds one
    control row (the fan-out's total at its geography, a country-grain row)
    and a bridge from it to the area cells. The control's synthetic target id
    gets a signature of its own, so it groups only through its bridge.
    """

    present = {str(row["contract_target_id"]) for row in output_rows}
    bridges: list[CrossGrainBridge] = []
    signatures: dict[str, Mapping[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for fanout in UK_FANOUT_SUM_BRIDGES:
        if fanout.lower_target_id not in present:
            continue
        control = (fanout_sum_controls or {}).get(fanout.bridge_id)
        if control is None:
            raise ValueError(
                f"UK local surface binds {fanout.lower_target_id!r} but has no "
                f"summed control for fan-out sum bridge {fanout.bridge_id!r}; "
                "pass the national reconciliation's fanout_sum_controls "
                "(microcosm#1123)."
            )
        synthetic = fanout.control_target_id
        bridges.append(
            CrossGrainBridge(
                bridge_id=fanout.bridge_id,
                concept=f"fanout_sum:{fanout.higher_target_id}",
                higher_target_ids=(synthetic,),
                lower_side=f"contract:{fanout.lower_target_id}",
            )
        )
        signatures[synthetic] = {
            "measurement": {
                "filters": [{"concept": "uk.target_identity", "equals": synthetic}]
            }
        }
        rows.append(
            {
                "grain": "country",
                "geography_id": fanout.geography_id,
                "target_id": f"contract:{synthetic}",
                "value": float(control["control"]),
                "_output_position": None,
            }
        )
    return tuple(bridges), signatures, rows


def _assert_uk_fanout_sum_agreement(
    local_registry: TargetRegistry,
    fanout_sum_controls: Mapping[str, Mapping[str, Any]] | None,
    *,
    off_surface_rows: Sequence[Mapping[str, Any]] = (),
    deferred_cells: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Bound both parts of the factor a fan-out sum bridge applies, per grain.

    Read from the cells before any reconciliation. The single-winner rule
    reconciles the local-authority cells through the constituency cells
    first, so the bridge's own local-authority leg always shows a factor near
    one: gating the reconciliation receipt would never test that grain.

    The applied factor is the control over the cells' total as the surface
    binds them. It is the product of two factors, and each is refused past
    its declared bound at every grain the surface binds:

    * the source factor, the same ratio before either side's uprating index,
      at the cells' own period. It measures only whether the publisher's area
      tables and national bands agree (``max_factor_shift``).
    * the index factor, the applied factor over the source factor. It is the
      gap between the bands' band-by-band growth and the cells' all-ranges
      growth (``max_index_shift``), so a re-pinned index that widens the gap
      cannot move the area targets unseen.

    ``off_surface_rows`` are the reconciliation frame's rows for signed cells
    that are not bound (``uk_runtime.off_surface_cells``). The national bands
    cover those areas too, so each grain's totals count them: without them a
    grain that lacks a few authorities would read as a source disagreement.
    ``deferred_cells`` are the small-cell rule's deferrals the surface placed
    (``uk_small_cell_deferred_cells``), at their published values. The
    national bands cover them too, so each grain's totals count them, grown by
    the grain's bound cells' own index: they move the source factor only
    (microcosm#1420, the pension income cells HMRC counts under 5,500).
    """

    deferred: dict[tuple[str, str], list[float]] = {}
    for cell in deferred_cells:
        key = (str(cell["target_id"]), str(cell["geography_level"]))
        totals = deferred.setdefault(key, [0.0, 0])
        totals[0] += float(cell["value"])
        totals[1] += 1
    off_surface: dict[tuple[str, str], list[float]] = {}
    for row in off_surface_rows:
        level = AREA_TYPE_TO_LEDGER_GEOGRAPHY_LEVEL.get(str(row["grain"]))
        key = (str(row["target_id"]).removeprefix("contract:"), str(level))
        totals = off_surface.setdefault(key, [0.0, 0.0, 0])
        totals[0] += float(row["value"])
        totals[1] += float(row["published_value"])
        totals[2] += 1

    checked: list[dict[str, Any]] = []
    for bridge in UK_FANOUT_SUM_BRIDGES:
        by_level: dict[str, list[TargetSpec]] = {}
        for spec in local_registry.specs:
            if (
                str(spec.metadata.get("contract_target_id", spec.name.split("@", 1)[0]))
                == bridge.lower_target_id
            ):
                by_level.setdefault(_spec_geography(spec)[0], []).append(spec)
        if not by_level:
            continue
        control = (fanout_sum_controls or {}).get(bridge.bridge_id)
        if control is None:
            raise ValueError(
                f"UK local surface binds {bridge.lower_target_id!r} but has no "
                f"summed control for fan-out sum bridge {bridge.bridge_id!r}; "
                "pass the national reconciliation's fanout_sum_controls "
                "(microcosm#1123)."
            )
        control_value = float(control["control"])
        control_before = float(control["control_before_alignment"])
        for level, cells in sorted(by_level.items()):
            extra, extra_before, extra_cells = off_surface.get(
                (bridge.lower_target_id, level), (0.0, 0.0, 0)
            )
            bound_total = math.fsum(float(spec.value) for spec in cells)
            bound_before = math.fsum(uk_value_before_uprating(s) for s in cells)
            if bound_total <= 0.0 or bound_before <= 0.0:
                raise ValueError(
                    f"UK fan-out sum bridge {bridge.bridge_id!r} has a "
                    f"non-positive {level} cell total."
                )
            held, held_cells = deferred.get((bridge.lower_target_id, level), (0.0, 0))
            total = bound_total + extra + held * bound_total / bound_before
            total_before = bound_before + extra_before + held
            applied = control_value / total
            source = control_before / total_before
            lowest, highest = bridge.source_factor_bounds
            if not lowest <= source <= highest:
                raise ValueError(
                    f"UK fan-out sum bridge {bridge.bridge_id!r}: at source its "
                    f"{level} cells sum to the national bands by {source!r}, "
                    f"outside the declared [{lowest!r}, {highest!r}] "
                    f"(max_factor_shift {bridge.max_factor_shift!r}): the area "
                    "cells and the national bands no longer measure one "
                    "quantity (microcosm#1123)."
                )
            index = applied / source
            if abs(index - 1.0) > bridge.max_index_shift:
                raise ValueError(
                    f"UK fan-out sum bridge {bridge.bridge_id!r}: the national "
                    f"bands' uprating index and its {level} cells' index differ "
                    f"by {index!r}, beyond the declared "
                    f"{bridge.max_index_shift!r}, so the cells would take "
                    f"{applied!r}. Re-measure the gap and re-declare "
                    "max_index_shift, or uprate the two sides on one index "
                    "(microcosm#1123)."
                )
            checked.append(
                {
                    "bridge_id": bridge.bridge_id,
                    "geography_level": level,
                    "cells": len(cells),
                    "off_surface_cells": extra_cells,
                    "small_cell_deferrals": held_cells,
                    "control": control_value,
                    "control_before_alignment": control_before,
                    "cell_total": total,
                    "cell_total_before_alignment": total_before,
                    "applied_factor": applied,
                    "source_factor": source,
                    "index_factor": index,
                    "max_factor_shift": bridge.max_factor_shift,
                    "min_factor_shift": bridge.min_factor_shift,
                    "max_index_shift": bridge.max_index_shift,
                }
            )
    return checked


def _validate_uk_cross_grain_declarations() -> None:
    contract = _uk_contract_targets(national_only=False)
    matched_sides: dict[str, str] = {}
    unknown: list[str] = []
    for bridge in UK_CROSS_GRAIN_BRIDGES:
        for target_id in bridge.higher_target_ids:
            if target_id not in contract:
                unknown.append(target_id)
        if not bridge.lower_side.startswith("contract:"):
            raise ValueError(
                f"UK cross-grain bridge {bridge.bridge_id!r} lower side must "
                f"start with 'contract:', got {bridge.lower_side!r}."
            )
        lower_target_id = bridge.lower_side.removeprefix("contract:")
        if lower_target_id not in contract:
            unknown.append(lower_target_id)
        for side in (*bridge.higher_target_ids, bridge.lower_side):
            canonical = side.removeprefix("contract:")
            existing = matched_sides.get(canonical)
            if existing is not None:
                raise ValueError(
                    f"UK cross-grain target {canonical!r} is covered by both "
                    f"{existing!r} and {bridge.bridge_id!r}."
                )
            matched_sides[canonical] = bridge.bridge_id
    if unknown:
        raise ValueError(
            "UK cross-grain bridge target id(s) are absent from the committed "
            f"contract: {sorted(set(unknown))}."
        )


def _warn_on_undeclared_geography(targets) -> None:
    # Ruling on PR #795 review finding 3: an absent geography_levels reads as
    # national by doctrine (the empty set is a subset of the national levels),
    # and the contract test requires every committed target to declare the
    # field -- so this warning only ever fires on a hand-built contract, where
    # a silent default into the national surface is worth a loud note.
    undeclared = [
        str(target.get("target_id", "<unknown>"))
        for target in targets
        if not target.get("geography_levels")
    ]
    if undeclared:
        import warnings

        warnings.warn(
            "UK population contract target(s) declare no geography_levels and "
            f"default to the national surface: {undeclared[:5]}",
            stacklevel=3,
        )


def _uk_parameter_gated_threshold(
    adapter: Any,
    binding: Mapping[str, Any],
    period: int | str,
) -> np.ndarray:
    from microcosm.build.target_materialization import parameter_gated_threshold

    return parameter_gated_threshold(adapter, binding, period)


def _uk_baseline_flag_crosstab(
    adapter: Any,
    binding: Mapping[str, Any],
    period: int | str,
) -> np.ndarray:
    from microcosm.build.target_materialization import baseline_flag_crosstab

    return baseline_flag_crosstab(adapter, binding, period)


def _uk_input_substitution(
    adapter: Any,
    binding: Mapping[str, Any],
    period: int | str,
) -> np.ndarray:
    from microcosm.build.target_materialization import input_substitution_counterfactual

    return input_substitution_counterfactual(adapter, binding, period)


def _compare_series(
    values: pd.Series,
    condition: Mapping[str, Any],
) -> pd.Series:
    operator = condition.get("operator")
    if operator is None:
        operator, expected = "==", condition["equals"]
    else:
        expected = condition["value"]
    if operator == "in":
        return values.isin(expected)
    operations = {
        "==": values.eq,
        "!=": values.ne,
        ">": values.gt,
        ">=": values.ge,
        "<": values.lt,
        "<=": values.le,
    }
    if operator not in operations:
        raise ValueError(f"Unsupported UK target condition operator {operator!r}.")
    return operations[operator](expected)


_validate_uk_cross_grain_declarations()
