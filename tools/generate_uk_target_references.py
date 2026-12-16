#!/usr/bin/env python
"""Generate UK Ledger target references from the national contract.

This is an offline authoring tool. It consumes an already-exported Ledger
consumer fact JSONL feed and the committed Microcosm-derived facts resources
(uk/high_value_home_stock_facts.json and uk/centax_childcare_parent_facts.json);
it does not fetch data or contact Chronicle. Of the feed it keeps only the rows
that the contract's selectors match, so it never holds the whole feed.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.ledger_targets import (
    MONTHLY_WINDOW_OPERATIONS,
    selected_fact_filter,
)
from microcosm.build.target_reference_authoring import (
    TargetReferenceAuthoringConfig,
    author_target_references,
    authoring_fact_selectors,
    target_references_resource,
)
from microcosm.build.uk_runtime.centax_childcare_parents import (
    CENTAX_FACTS_RESOURCE,
    load_uk_centax_childcare_parent_facts,
)
from microcosm.build.uk_runtime.chronicle_feed import (
    require_uk_chronicle_feed_subset_row_contracts,
)
from microcosm.build.uk_runtime.high_value_homes import (
    load_uk_high_value_home_stock_facts,
)
from microcosm.build.uk_runtime.ledger_targets import (
    UK_OBSERVATION_PERIOD_BASE,
    UK_TARGET_REFERENCE_PERIOD,
    UK_UPRATING_APPLIERS,
)
from microcosm.build.uk_runtime.uc_source_periods import (
    SOURCE_MONTH_FAMILIES,
    uc_source_month_metadata,
)
from microcosm.calibrate.geography_constants import (
    UK_REGION_TIER,
    UK_REGION_TIER_ENUM,
)

UK_GEOGRAPHY_IDS = {
    "uk": "K02000001",
    "great_britain": "K03000001",
    "england_and_wales": "K04000001",
    "england": "E92000001",
    "scotland": "S92000003",
    "wales": "W92000004",
    "northern_ireland": "N92000002",
}

POLICYENGINE_BINDING_KEYS = frozenset(
    {
        "affected_flag_variable",
        "allocation",
        "band",
        "band_filter_dimension",
        "band_period_factor",
        "band_semantics",
        "band_upper_bound",
        "band_upper_bound_inclusive",
        "count_of",
        "filters",
        "folded_into",
        "from_entity",
        "gate_comparison",
        "gate_parameter",
        "gated_variable",
        "groupby_variable",
        "household_conditions",
        "kind",
        "map_to",
        "metric_name",
        "measurement_period",
        "notes",
        "output_delta",
        "output_variable",
        "reduce",
        "require_matching_fact_period",
        "source_lines",
        "threshold_price_base_year",
        "value_expression",
        "value_reduction",
        "value_variable",
        "zeroed_input",
    }
)


DESCRIPTION = (
    "UK active-subset Ledger target references for the FRS 2024-25 line. "
    "Rows are generated from the national rows in uk_population_targets.json: "
    "name is the contract "
    "target_id or an incumbent-compatible fan-out row name; ledger_selector "
    "is the contract selector plus geography pins; entity is from_entity, "
    "then map_to, then household; measure is the prepared-column metric name "
    "or fan-out row name; family is the contract family; period is the model "
    "and calibration year 2025, distinct from the FRS 2024-25 base period 2024. "
    "Observation windows are declared separately; metadata.measurement_period "
    "records observed-year exceptions. Observed values stay in Ledger facts "
    "and resolve through each reference's declared value operation. Deferred "
    "classes and geography-pin decisions are recorded in "
    "uk/target_reference_membership.json. metadata.measure_kind records that "
    "measures are prepared columns produced from the contract binding payload "
    "referenced by metadata.contract_target_id. Provider and category ownership "
    "come from the normalized hierarchy in the target contract."
)
NATIONAL_GEOGRAPHY_LEVELS = frozenset({"country", "region"})


def main() -> None:
    args = _parser().parse_args()
    contract = _filter_contract_by_geography_levels(
        json.loads(args.contract.read_text()),
        allowed_levels=NATIONAL_GEOGRAPHY_LEVELS,
    )
    _validate_amount_entity_pins(contract)
    config = TargetReferenceAuthoringConfig(
        target_period=args.period,
        observation_period_base=UK_OBSERVATION_PERIOD_BASE,
        geography_pins=_geography_pins(contract),
        geography_fanout_by_target_id=_geography_fanout(contract),
        geography_fanout_metadata=_geography_fanout_metadata,
        geography_composition_by_target_id=_geography_composition(contract),
        geography_composition_aliases=_geography_composition_aliases(),
        sum_target_ids=_sum_target_ids(contract),
        value_operation_by_target_id=_value_operation_by_target_id(contract),
        selector_pins_by_target_id=_selector_pins(contract),
        signed_exclusions_by_target_id=_signed_exclusions(contract),
        signed_row_exclusions_by_target_id=_signed_row_exclusions(contract),
        reference_metadata_by_target_id=_reference_metadata(contract),
        binding_vocabulary=POLICYENGINE_BINDING_KEYS,
        source_fact_feed=args.source_fact_feed or str(args.ledger_facts),
        uprating_appliers=UK_UPRATING_APPLIERS,
    )
    # The feed is several GB: keep only the rows the authoring can match, read
    # one at a time.
    artifact = load_ledger_consumer_artifact(
        args.ledger_facts,
        keep_fact=selected_fact_filter(authoring_fact_selectors(contract, config)),
    )
    # The rows of the pinned feed: each row contract, over every row read, must
    # be one the committed pin lists and chronicle_epoch declares.
    require_uk_chronicle_feed_subset_row_contracts(artifact.fact_schema_versions)
    facts = list(artifact.facts)
    # microcosm#1301: the high-value homes region rows select the
    # Microcosm-derived facts the local cells bind (microcosm#1240), carried in
    # the committed resource rather than the Chronicle feed. Their fan-out
    # refuses a missing cell, so the national surface always merges them.
    # CenTax's parent cells (microcosm#1399) select the second resource.
    derived = load_uk_high_value_home_stock_facts(args.derived_facts)
    centax = load_uk_centax_childcare_parent_facts(args.centax_facts)
    facts.extend(dict(row) for row in derived.rows)
    facts.extend(dict(row) for row in centax.rows)
    derived_resources = [
        {
            "resource": resource,
            "rows": len(loaded.rows),
            "rows_sha256": loaded.rows_sha256,
            "inputs_sha256": loaded.inputs_sha256,
        }
        for resource, loaded in (
            ("high_value_home_stock_facts.json", derived),
            (CENTAX_FACTS_RESOURCE, centax),
        )
    ]
    inverse_mapping = _registry_inverse(contract)
    # The facts each family's fan-out leaves unnamed, counted rather than
    # declared, so the membership report states what the feed carried.
    skipped_fanout: Counter[str] = Counter()

    def fanout_name(target: Mapping[str, Any], fact: Mapping[str, Any]) -> str | None:
        name = _fanout_name(target, fact, inverse_mapping)
        if not name:
            skipped_fanout[str(target["family"])] += 1
        return name

    # The fan-out naming reads the contract's registry parity
    # (`_registry_inverse`), so it is set after the feed's row contracts are
    # checked; the selectors above do not use it.
    config = replace(config, fanout_name=fanout_name)
    authored = author_target_references(contract, facts, config)
    _add_uk_membership_accounting(
        authored.membership_report,
        authored.references,
        skipped_fanout=skipped_fanout,
    )
    authored.membership_report["derived_fact_resources"] = derived_resources
    resource = target_references_resource(
        country="uk",
        description=DESCRIPTION,
        authored=authored,
        hierarchy=contract["hierarchy"],
    )
    args.output.write_text(json.dumps(resource, indent=2) + "\n")
    args.membership_report.write_text(
        json.dumps(authored.membership_report, indent=2) + "\n"
    )
    print(
        f"fact_rows_read={artifact.fact_row_count} fact_rows_kept={len(artifact.facts)}"
    )
    print(json.dumps(authored.membership_report["status_counts"], sort_keys=True))
    print(
        f"active_reference_count={authored.membership_report['active_reference_count']}"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--ledger-facts", type=Path, required=True)
    parser.add_argument(
        "--source-fact-feed",
        help="Stable display name recorded in the generated membership report.",
    )
    parser.add_argument("--period", type=int, default=UK_TARGET_REFERENCE_PERIOD)
    parser.add_argument(
        "--derived-facts",
        type=Path,
        default=None,
        help=(
            "Microcosm-derived facts resource merged beside the feed (default: the "
            "committed uk/high_value_home_stock_facts.json)."
        ),
    )
    parser.add_argument(
        "--centax-facts",
        type=Path,
        default=None,
        help=(
            "CenTax parent facts resource merged beside the feed (default: the "
            "committed uk/centax_childcare_parent_facts.json)."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--membership-report", type=Path, required=True)
    return parser


def _filter_contract_by_geography_levels(
    contract: Mapping[str, Any],
    *,
    allowed_levels: frozenset[str],
) -> dict[str, Any]:
    filtered = dict(contract)
    filtered["targets"] = [
        target
        for target in contract.get("targets", ())
        if set(target.get("geography_levels") or ()) <= allowed_levels
    ]
    return filtered


def _validate_amount_entity_pins(contract: Mapping[str, Any]) -> None:
    missing = [
        str(target["target_id"])
        for target in contract.get("targets", ())
        if str(target.get("measurement", {}).get("concept", "")).endswith(".amount")
        and not str(target.get("ledger_selector", {}).get("entity_name", ""))
    ]
    if missing:
        raise ValueError(
            "National amount targets must pin ledger_selector.entity_name: "
            f"{missing!r}."
        )


def _registry_inverse(contract: Mapping[str, Any]) -> dict[str, list[str]]:
    inverse: dict[str, list[str]] = {}
    for ancestor, target_id in contract["registry_parity"]["mapped"].items():
        inverse.setdefault(str(target_id), []).append(str(ancestor))
    return {key: sorted(value) for key, value in inverse.items()}


def _geography_pins(contract: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Pin every national contract target to a Ledger geography.

    A target whose only declared level is ``region`` (the DfT London bus
    rows) pins at region level with its E12 code, so it can match the
    region-stamped publisher fact instead of a country row that never
    exists. Every other national target pins at country level.
    """

    fanned_out = _geography_fanout(contract)
    pins: dict[str, dict[str, str]] = {}
    for target in contract.get("targets", ()):
        target_id = str(target["target_id"])
        if target_id in fanned_out:
            # A two-level target takes its geographies from the region tier
            # roster (microcosm#905); a single pin would collapse it back to
            # the country row the roster replaces.
            continue
        levels = tuple(str(level) for level in target.get("geography_levels") or ())
        level = "region" if levels == ("region",) else "country"
        pins[target_id] = {
            "geography_level": level,
            "geography_id": _geography_id_for_target(target),
        }
    return pins


#: The declared level set that fans out over the region tier instead of
#: pinning one country: a target that is published both nationally and by
#: region (ONS mid-year population by age band, VOA council-tax stock by band).
REGION_TIER_FANOUT_LEVELS = frozenset({"country", "region"})


def _geography_fanout(
    contract: Mapping[str, Any],
) -> dict[str, tuple[tuple[str, str], ...]]:
    """Region-tier cells for every two-level (country + region) target.

    The nine English regions are always in; the three nations join only when
    the binding does not already pin a country itself (the VOA stock bindings
    filter ``country == ENGLAND`` because the Welsh, Scottish and Northern
    Irish stocks are separate publications and contract families), so a
    nation cell is never a row the binding would measure as zero. A target
    that declares an ``area_scope`` keeps only the cells whose code starts
    with a prefix the scope gives for the cell's level (the high-value homes
    region rows: England's regions and Wales, the Price Paid coverage,
    microcosm#1301), so a nation its source never covers is not a cell.
    """

    fanout: dict[str, tuple[tuple[str, str], ...]] = {}
    for target in contract.get("targets", ()):
        levels = {str(level) for level in target.get("geography_levels") or ()}
        if levels != REGION_TIER_FANOUT_LEVELS:
            continue
        cells = [(level, code) for level, code in UK_REGION_TIER if level == "region"]
        if not _binding_pins_country(target["bindings"]["policyengine"]):
            cells.extend(
                (level, code) for level, code in UK_REGION_TIER if level == "country"
            )
        scope = _fanout_area_scope(target)
        if scope is not None:
            cells = [
                (level, code)
                for level, code in cells
                if code.startswith(scope.get(level, ()))
            ]
            if not cells:
                raise ValueError(
                    f"{target['target_id']}: area_scope {scope!r} leaves no "
                    "region-tier cell."
                )
        fanout[str(target["target_id"])] = tuple(cells)
    return fanout


def _fanout_area_scope(
    target: Mapping[str, Any],
) -> dict[str, tuple[str, ...]] | None:
    """A region-tier target's ``area_scope`` as level -> GSS prefixes, or None.

    Only the tier's own levels may be scoped, each with at least one prefix; a
    level the scope leaves out keeps none of its cells.
    """

    declaration = target.get("area_scope")
    if declaration is None:
        return None
    target_id = str(target["target_id"])
    if not isinstance(declaration, Mapping) or not declaration:
        raise ValueError(f"{target_id}: area_scope must be a non-empty mapping.")
    scope: dict[str, tuple[str, ...]] = {}
    for level, rule in declaration.items():
        if str(level) not in REGION_TIER_FANOUT_LEVELS:
            raise ValueError(
                f"{target_id}: area_scope names level {level!r}; a region-tier "
                f"target scopes only {sorted(REGION_TIER_FANOUT_LEVELS)}."
            )
        prefixes = tuple(
            str(prefix)
            for prefix in (
                rule.get("gss_prefixes", ()) if isinstance(rule, Mapping) else ()
            )
            if str(prefix)
        )
        if not prefixes:
            raise ValueError(
                f"{target_id}: area_scope for {level!r} declares no gss_prefixes."
            )
        scope[str(level)] = prefixes
    return scope


def _binding_pins_country(binding: Mapping[str, Any]) -> bool:
    predicates = [
        *binding.get("filters", ()),
        *binding.get("household_conditions", ()),
    ]
    return any(
        str(predicate.get("variable") or predicate.get("concept") or "") == "country"
        for predicate in predicates
        if isinstance(predicate, Mapping)
    )


def _geography_fanout_metadata(
    target: Mapping[str, Any],
    geography_level: str,
    geography_id: str,
    entity: str,
) -> dict[str, str]:
    """Scope one region-tier row to its area on the spine.

    The predicate compares the household's ``region`` enum (FRS ``gvtregno``
    through ``REGION_MAP``) with the tier code's enum name and projects the
    household match to the binding's own entity, the way the incumbent's
    ``compute_regional_age`` masks persons by their household's region. The
    ``cross_grain_grain`` stamp places every tier row, the three nation rows
    included, at the ``region`` grain of the cross-grain rule; Chronicle's
    ``country`` stamp on those three stays on the selector and the ledger
    metadata untouched.
    """

    del target, geography_level
    predicate = {
        "entity": "household",
        "variable": "region",
        "operator": "==",
        "value": UK_REGION_TIER_ENUM[geography_id],
        "reduce": "any",
        "map_to": entity,
    }
    return {
        "geography_predicate": json.dumps(
            predicate, sort_keys=True, separators=(",", ":")
        ),
        "cross_grain_grain": "region",
    }


def _local_area_crosswalk() -> dict[str, Any]:
    return json.loads(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath(
            "packages/microcosm-build/src/microcosm/build/uk/local_area_crosswalk.json"
        )
        .read_text()
    )


def _geography_composition_aliases() -> dict[str, dict[str, tuple[str, ...]]]:
    aliases: dict[str, dict[str, tuple[str, ...]]] = {}
    for level, payload in _local_area_crosswalk()["levels"].items():
        for area_id, alias in (payload.get("code_aliases") or {}).items():
            codes = tuple(str(code) for code in alias.get("alias_codes", ()))
            if codes:
                aliases.setdefault(str(level), {})[str(area_id)] = codes
    return aliases


def _geography_composition(
    contract: Mapping[str, Any],
) -> dict[str, dict[str, tuple[str, tuple[str, ...]]]]:
    """Region cells composed from the authorities the crosswalk places in them.

    A two-level target that declares ``region_composition`` binds no region
    fact of its own: the publisher prints the England row and the billing
    authorities (MHCLG Council Taxbase), so each English region cell is the
    signed combination of its authorities' rows, the consumer rollup Chronicle's
    doctrine leaves to the consumer (microcosm#929). Membership comes from the
    sha-pinned OA ladder through ``region_code_by_area`` in the local-area
    crosswalk, the same map the cross-grain legs read, so the cell's members
    are exactly the authorities the cross-grain rule reconciles beneath it.
    """

    composition: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {}
    crosswalk: Mapping[str, Any] | None = None
    for target in contract.get("targets", ()):
        declaration = target.get("region_composition")
        if declaration is None:
            continue
        levels = {str(level) for level in target.get("geography_levels") or ()}
        if levels != REGION_TIER_FANOUT_LEVELS:
            raise ValueError(
                f"{target['target_id']}: region_composition needs the two-level "
                "(country + region) declaration."
            )
        from_level = str(declaration.get("from_level") or "")
        if from_level != "local_authority":
            raise ValueError(
                f"{target['target_id']}: region_composition.from_level must be "
                f"'local_authority', got {from_level!r}."
            )
        if crosswalk is None:
            crosswalk = _local_area_crosswalk()
        level_payload = crosswalk["levels"][from_level]
        region_by_area = level_payload["region_code_by_area"]
        code_aliases = level_payload.get("code_aliases") or {}
        members: dict[str, list[str]] = {}
        for area_id, region_code in sorted(region_by_area.items()):
            if str(region_code).startswith("E12"):
                codes = members.setdefault(str(region_code), [])
                codes.append(str(area_id))
                # A recoded authority's facts carry the alias code; the member
                # count stays one per authority (the resolver takes the latest
                # period, where only one spelling has a row).
                codes.extend(
                    str(code)
                    for code in (code_aliases.get(str(area_id)) or {}).get(
                        "alias_codes", ()
                    )
                )
        cells = {
            code: (from_level, tuple(members[code]))
            for level, code in UK_REGION_TIER
            if level == "region"
        }
        missing = [code for code, (_, ids) in cells.items() if not ids]
        if missing:
            raise ValueError(
                f"{target['target_id']}: no {from_level} member for region(s) "
                f"{missing!r} in the crosswalk."
            )
        composition[str(target["target_id"])] = cells
    return composition


MHCLG_COUNCIL_TAX_STOCK_PREFIX = "mhclg.council_tax_stock."
WELSHGOV_COUNCIL_TAX_STOCK_PREFIX = "welshgov.council_tax_stock."
SCOTGOV_COUNCIL_TAX_STOCK_PREFIX = "scotgov.council_tax_stock."

# Target-id prefixes whose geography pins cannot come from the nation-substring
# rule below. Each entry is justified by the layer that fixes the geography:
# the Chronicle fact stamp, the contract binding, or the model variable's own
# country gate.
TARGET_PREFIX_GEOGRAPHY_PINS: tuple[tuple[str, str], ...] = (
    # Scottish Government statistics are Scotland-scoped and Chronicle stamps
    # them S92000003 (CTAXBASE chargeable dwellings, Scottish Budget
    # social-security lines); the substring rule sees no "scotland" in
    # "scotgov" or "scottish_child_payment" and would fall through to the UK
    # pin, which never matches a Scotland-stamped fact.
    ("scotgov.", "scotland"),
    # MHCLG's council taxbase return is England-only (facts stamped E92000001
    # and the 296 English billing authorities); the substring rule sees no
    # nation in "mhclg".
    ("mhclg.", "england"),
    # The SLC borrower-plan forecasts Chronicle carries are England-scoped
    # (facts stamped E92000001) and the contract bindings already filter
    # country == ENGLAND explicitly, so the GB default could never match.
    ("slc.borrowers.", "england"),
    # The SLC student-support publication is England-scoped (facts stamped
    # E92000001) and the bound model variables are England-gated by
    # construction (maintenance_loan_in_england_system,
    # parents_learning_allowance_eligible and adult_dependants_grant_eligible
    # all require country == ENGLAND). slc.repayments.* stays with the
    # substring rule: its england_* ids name their nation, and the Welsh,
    # Scottish and Northern Irish rows declare their nation's geography in
    # their selectors (microcosm#1095 R4).
    ("slc.support.", "england"),
    ("dfe.", "england"),
    # ORR rail industry finance is Great Britain (K03000001): NI Railways sits
    # outside the ORR series, and Chronicle stamps every ORR fact GB.
    ("orr.", "great_britain"),
    # Devolved bus publishers stamp their nation and name it in neither the
    # target id nor the concept.
    ("welshgov.", "wales"),
    ("nithc.", "northern_ireland"),
    ("dfi_ni.", "northern_ireland"),
    # Northern Ireland's State Pension and Pension Credit come from DfC, not
    # DWP (Chronicle stamps them N92000002); the substring rule sees no nation
    # in "dfc_ni" (microcosm#1069).
    ("dfc_ni.", "northern_ireland"),
    # Scotland replaced Winter Fuel Payment with its Pension Age Winter
    # Heating Payment from winter 2024-25, so DWP publishes the 2024-25 and
    # 2025-26 statistics for England and Wales (K04000001) only (microcosm#1069).
    ("dwp.winter_fuel_payment.", "england_and_wales"),
    # CenTax tabulates parents in England only, and the derived facts are
    # stamped E92000001 (microcosm#1399); the substring rule sees no nation.
    ("microcosm.centax_childcare_parents.", "england"),
)
# DfT BUS05i rows name their area in the selector; the geography follows the
# declared area, never a prefix, so a London or UK row can never be stamped
# England if it is activated. Sub-national DfT areas carry DfT's own ids.
DFT_BUS_AREA_GEOGRAPHY_IDS = {
    "england": UK_GEOGRAPHY_IDS["england"],
    "london": "E12000007",
    "england_outside_london": "dft:england_outside_london",
    "uk": UK_GEOGRAPHY_IDS["uk"],
    # microcosm#1207: BUS01a passenger journeys by English region.
    "north_east": "E12000001",
    "north_west": "E12000002",
    "yorkshire_and_the_humber": "E12000003",
    "east_midlands": "E12000004",
    "west_midlands": "E12000005",
    "east_of_england": "E12000006",
    "south_east": "E12000008",
    "south_west": "E12000009",
}


#: Target ids pinned one by one, where neither a prefix nor the substring rule
#: gives the geography the publisher's fact is stamped with.
TARGET_ID_GEOGRAPHY_PINS: Mapping[str, str] = {
    # OBR table 4.1 row 15 sums the England, Scotland and Wales council tax
    # rows; Chronicle stamps it K02000001, as the table is UK-wide, while the
    # substring rule would read "scotland" in its concept (microcosm#1095).
    # The binding scopes the model column to Great Britain.
    "obr.council_tax": "uk",
    # Table 4.1's Northern Ireland domestic rates row is stamped K02000001 too;
    # the substring rule would pin it to Northern Ireland, where no fact sits.
    # domestic_rates is zero outside Northern Ireland, so the UK total is
    # Northern Ireland's (microcosm#1095).
    "obr.domestic_rates": "uk",
    # Table 4.1's England, Scotland and Wales council tax rows are stamped
    # K02000001 too; the substring rule pinned them to their nations, where
    # no fact sits. Each binding scopes the model column to its nation, and
    # the three rows are held as measured diagnostics (microcosm#1095 D14e).
    "obr.council_tax_england": "uk",
    "obr.council_tax_scotland": "uk",
    "obr.council_tax_wales": "uk",
    # OBR table 4.9's DWP lines carry the geography DWP counts them over
    # (PolicyEngine/chronicle#357 item 4, from DWP's benefit expenditure and
    # caseload tables, Spring 2026): Great Britain for these eight, England and
    # Wales for the four below; values are unchanged (microcosm#1300).
    "obr.pension_credit": "great_britain",
    "obr.esa": "great_britain",
    "obr.jobseekers_allowance": "great_britain",
    "obr.housing_benefit": "great_britain",
    "obr.statutory_maternity_pay": "great_britain",
    "obr.universal_credit": "great_britain",
    "obr.universal_credit_in_cap": "great_britain",
    "obr.universal_credit_outside_cap": "great_britain",
    "obr.attendance_allowance": "england_and_wales",
    "obr.carers_allowance": "england_and_wales",
    "obr.pip": "england_and_wales",
    "obr.winter_fuel_allowance": "england_and_wales",
}


def _geography_id_for_target(target: Mapping[str, Any]) -> str:
    target_id = str(target["target_id"]).lower()
    # A geography the selector declares wins over every inferred pin
    # (microcosm#1095 R8): a wrong inference otherwise reads as "no fact".
    declared = (target.get("ledger_selector") or {}).get("geography_id")
    if declared is not None:
        pinned = TARGET_ID_GEOGRAPHY_PINS.get(target_id)
        if pinned is not None and UK_GEOGRAPHY_IDS[pinned] != str(declared):
            raise ValueError(
                f"{target_id}: its selector declares geography_id "
                f"{declared!r}, but TARGET_ID_GEOGRAPHY_PINS pins "
                f"{UK_GEOGRAPHY_IDS[pinned]!r}; keep one declaration."
            )
        return str(declared)
    if target_id in TARGET_ID_GEOGRAPHY_PINS:
        return UK_GEOGRAPHY_IDS[TARGET_ID_GEOGRAPHY_PINS[target_id]]
    if target_id.startswith("dft."):
        area = str(
            (target.get("ledger_selector") or {}).get("layout_groupby_value_id", "")
        )
        if area not in DFT_BUS_AREA_GEOGRAPHY_IDS:
            raise ValueError(
                f"{target_id}: DfT rows must declare layout_groupby_value_id in "
                f"{sorted(DFT_BUS_AREA_GEOGRAPHY_IDS)}, got {area!r}."
            )
        return DFT_BUS_AREA_GEOGRAPHY_IDS[area]
    for prefix, geography_key in TARGET_PREFIX_GEOGRAPHY_PINS:
        if target_id.startswith(prefix):
            return UK_GEOGRAPHY_IDS[geography_key]
    selector = target.get("ledger_selector") or {}
    concept = str(selector.get("source_concept", "")).lower()
    measure = str(selector.get("source_measure_id", "")).lower()
    haystack = " ".join((target_id, concept, measure))
    if "northern" in haystack or "domestic_rates" in haystack:
        return UK_GEOGRAPHY_IDS["northern_ireland"]
    if "scotland" in haystack:
        return UK_GEOGRAPHY_IDS["scotland"]
    if "wales" in haystack:
        return UK_GEOGRAPHY_IDS["wales"]
    if "england" in haystack or target_id.startswith("voa."):
        return UK_GEOGRAPHY_IDS["england"]
    if target_id.startswith("dwp.") or target_id.startswith("slc."):
        return UK_GEOGRAPHY_IDS["great_britain"]
    return UK_GEOGRAPHY_IDS["uk"]


def _sum_target_ids(contract: Mapping[str, Any]) -> frozenset[str]:
    target_ids: set[str] = set()
    for target in contract.get("targets", ()):
        selector = target["ledger_selector"]
        binding = target["bindings"]["policyengine"]
        if "value_expression" in binding:
            target_ids.add(str(target["target_id"]))
        if any(
            key not in {"any_of", "dimensions"} and isinstance(value, list)
            for key, value in selector.items()
        ):
            target_ids.add(str(target["target_id"]))
        dimension_values = selector.get("dimension_values")
        if isinstance(dimension_values, Mapping) and any(
            isinstance(value, list) for value in dimension_values.values()
        ):
            target_ids.add(str(target["target_id"]))
    return frozenset(target_ids)


def _value_operation_by_target_id(contract: Mapping[str, Any]) -> dict[str, str]:
    operations = {target_id: "sum" for target_id in _sum_target_ids(contract)}
    for target in contract.get("targets", ()):
        target_id = str(target["target_id"])
        declared = target.get("value_operation")
        if declared is not None:
            operations[target_id] = str(declared)
        # A UC row averages its monthly Stat-Xplore cells over the calendar
        # year unless it declares an explicit window: a monthly one, or the
        # calendar-2025 window of fiscal-year facts (DWP's young people with
        # the UC health element by financial year, PolicyEngine/microcosm#1663).
        if (
            target.get("family") == "dwp_universal_credit"
            and declared not in MONTHLY_WINDOW_OPERATIONS
            and declared != "calendar_year_window"
        ):
            operations[target_id] = "calendar_year_average"
    return operations


def _selector_pins(contract: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    pins: dict[str, dict[str, Any]] = {}
    for target in contract.get("targets", ()):
        selector = target["ledger_selector"]
        dimension_values = selector.get("dimension_values")
        if selector.get(
            "source_concept"
        ) == "ons.mid_year_population_estimate" and isinstance(
            dimension_values, Mapping
        ):
            pins[str(target["target_id"])] = {
                "dimensions": sorted(str(key) for key in dimension_values)
            }
    return pins


def _signed_exclusions(contract: Mapping[str, Any]) -> dict[str, str]:
    target_ids = {str(target["target_id"]) for target in contract.get("targets", ())}
    resource = json.loads(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath(
            "packages/microcosm-build/src/microcosm/build/uk/"
            "target_reference_signed_exclusions.json"
        )
        .read_text()
    )
    exclusions = {
        str(entry["target_id"]): str(entry["rationale"])
        for entry in resource["exclusions"]
        if "row" not in entry
    }
    return {
        target_id: rationale
        for target_id, rationale in exclusions.items()
        if target_id in target_ids
    }


def _signed_row_exclusions(
    contract: Mapping[str, Any],
) -> dict[str, dict[tuple[str, str], str]]:
    """Row-level sign-outs from the same register: one fan-out row of a target.

    An entry carrying ``row: {dimension, value}`` signs out the fan-out row
    whose selector pins that dimension value (the HMRC CGT age band 0-15,
    which the frame cannot carry; the size-of-gain band below the annual
    exempt amount), or, with ``dimension: geography_id``, one cell of a
    geography fan-out (the high-value homes region rows below the local
    small-cell floor, microcosm#1301), and leaves the target's other rows
    active.
    """

    target_ids = {str(target["target_id"]) for target in contract.get("targets", ())}
    resource = _signed_exclusion_register()
    rows: dict[str, dict[tuple[str, str], str]] = {}
    for entry in resource["exclusions"]:
        row = entry.get("row")
        if row is None:
            continue
        target_id = str(entry["target_id"])
        if target_id not in target_ids:
            continue
        if not isinstance(row, Mapping) or set(row) != {"dimension", "value"}:
            raise ValueError(
                f"Signed exclusion for {target_id!r} declares a malformed row "
                f"{row!r}; expected exactly dimension and value."
            )
        key = (str(row["dimension"]), json.dumps(row["value"], sort_keys=True))
        rows.setdefault(target_id, {})[key] = str(entry["rationale"])
    return rows


def _signed_exclusion_register() -> dict[str, Any]:
    return json.loads(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath(
            "packages/microcosm-build/src/microcosm/build/uk/"
            "target_reference_signed_exclusions.json"
        )
        .read_text()
    )


def _reference_metadata(contract: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    result = {}
    for target in contract.get("targets", ()):
        measurement = target.get("measurement", {})
        metadata = {}
        if measurement.get("observation_basis") is not None:
            metadata["observation_basis"] = str(measurement["observation_basis"])
        if measurement.get("period_basis") is not None:
            # A declared exception to the period convention (a fiscal-year
            # row held at its publication year) rides the spec as metadata,
            # not as prose alone.
            metadata["period_basis"] = str(measurement["period_basis"])
        binding = target.get("bindings", {}).get("policyengine", {})
        if binding.get("measurement_period") is not None:
            metadata["measurement_period"] = str(binding["measurement_period"])
        if binding.get("require_matching_fact_period"):
            metadata["source_period_policy"] = "exact_observation"
        if "source_months" in measurement:
            if target.get("family") not in SOURCE_MONTH_FAMILIES:
                raise ValueError(
                    "source_months is declared only by the UK DWP monthly families "
                    f"{sorted(SOURCE_MONTH_FAMILIES)}."
                )
            metadata.update(
                uc_source_month_metadata(
                    measurement["source_months"],
                    value_operation=str(
                        target.get("value_operation", "calendar_year_average")
                    ),
                )
            )
        operands = target.get("value_operands") or ()
        if (
            target.get("value_operation") == "rolled_forward_by_ratio"
            and operands
            and operands[0].get("geography_level")
        ):
            # A roll-forward whose base sits below the row (Northern
            # Ireland's districts' census cells for its nation row, #1123) is
            # a composed row: it declares its own geography for the hierarchy.
            metadata.update(
                {
                    "composed_from_level": str(operands[0]["geography_level"]),
                    "geography_level": "country",
                    "geography_id": _geography_id_for_target(target),
                }
            )
        if metadata:
            result[str(target["target_id"])] = metadata
    return result


#: Contract-level naming rule for fan-out rows whose publisher band carries
#: no incumbent registry name: the row takes ``<metric_name>_<lower edge>``,
#: the same form as the incumbent banded names, so a published band the
#: incumbent never carried is authored rather than silently dropped.
FANOUT_ROW_NAMING_METRIC_BAND_LOWER = "metric_name_band_lower"
#: Naming rule for a fan-out whose facts share one layout value but differ in
#: their single dimension (HMRC CGT Table 3's all-gains margin: every row sits
#: at layout value ``all_gains`` and differs only in its taxable-income band):
#: the row takes ``<target_id>.<dimension value>`` (microcosm#1014).
FANOUT_ROW_NAMING_DIMENSION_VALUE = "dimension_value"

_CGT_GAIN_BAND_VALUE = re.compile(r"^gain_(\d+)_(?:to_\d+|plus)$")


def _cgt_gain_band_lower(fact: Mapping[str, Any]) -> int | None:
    """Lower edge of an HMRC CGT size-of-gain band value id, if the fact has one."""

    dimensions = fact.get("dimensions") or {}
    if not isinstance(dimensions, Mapping):
        return None
    value = dimensions.get("cgt_gain_band")
    if not isinstance(value, str):
        return None
    match = _CGT_GAIN_BAND_VALUE.match(value)
    if match is None:
        raise ValueError(
            f"Unrecognised HMRC CGT gain band value {value!r}; expected "
            "gain_<lower>_to_<upper> or gain_<lower>_plus."
        )
    return int(match.group(1))


def _fanout_name(
    target: Mapping[str, Any],
    fact: Mapping[str, Any],
    inverse_mapping: Mapping[str, list[str]],
) -> str | None:
    target_id = str(target["target_id"])
    value_id = str(fact.get("layout", {}).get("groupby_value_id") or "")
    preferred_tokens, fallback_tokens = _dimension_tokens(fact)
    band_lower = _cgt_gain_band_lower(fact)
    candidates = inverse_mapping.get(target_id, ())
    if band_lower is not None:
        # Incumbent banded names end in the band's lower edge; a substring
        # match would let ``_band_50000`` claim ``_band_500000``.
        suffix = f"_band_{band_lower}"
        for candidate in candidates:
            if candidate.endswith(suffix):
                return candidate
        naming = target.get("fanout_row_naming")
        if naming == FANOUT_ROW_NAMING_METRIC_BAND_LOWER:
            metric_name = str(target["bindings"]["policyengine"]["metric_name"])
            return f"{metric_name}_{band_lower}"
        if naming is not None:
            raise ValueError(
                f"Unsupported fanout_row_naming {naming!r} on {target_id!r}."
            )
        return None if candidates else f"{target_id}.{value_id or 'detail'}"
    naming = target.get("fanout_row_naming")
    if naming == FANOUT_ROW_NAMING_DIMENSION_VALUE:
        dimensions = fact.get("dimensions") or {}
        values = (
            [str(value) for value in dimensions.values()]
            if isinstance(dimensions, Mapping)
            else []
        )
        if len(values) != 1:
            raise ValueError(
                f"{target_id!r} names fan-out rows by their dimension value, but "
                f"a fact carries {len(values)} dimensions."
            )
        return f"{target_id}.{values[0]}"
    if naming is not None:
        raise ValueError(
            f"{target_id!r} declares fanout_row_naming but its fact carries no "
            "recognised band dimension; the row would otherwise be dropped."
        )
    for candidate in candidates:
        if value_id and value_id not in _GEOGRAPHY_VALUE_IDS and value_id in candidate:
            return candidate
        if any(token in candidate for token in preferred_tokens):
            return candidate
    for candidate in candidates:
        if any(token in candidate for token in fallback_tokens):
            return candidate
    if len(candidates) == 1:
        return None
    if candidates:
        return None
    safe_value = value_id.replace("/", "_") or "detail"
    return f"{target_id}.{safe_value}"


def _dimension_tokens(fact: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    preferred: list[str] = []
    fallback: list[str] = []
    dimensions = fact.get("dimensions") or {}
    if not isinstance(dimensions, Mapping):
        return preferred, fallback
    for value in dimensions.values():
        if isinstance(value, int):
            token = _int_token(value)
            preferred.append(f"income_band_{token}_to")
            fallback.append(f"_{token}")
        elif isinstance(value, str) and value.isdigit():
            token = _int_token(int(value))
            preferred.append(f"income_band_{token}_to")
            fallback.append(f"_{token}")
        elif isinstance(value, str):
            annual_band = _annual_uc_award_band_token(value)
            if annual_band:
                preferred.append(annual_band)
                fallback.append(annual_band.removeprefix("annual_payment_"))
    return preferred, fallback


def _int_token(value: int) -> str:
    return f"{value:,}".replace(",", "_")


def _annual_uc_award_band_token(value: str) -> str:
    normalized = value.strip().lower()
    # "No payment" and the top-coded "or over" categories stay unbound: bound
    # to DWP's counts, the GBP 2,500.01 or over band left OBR's Universal
    # Credit total short (microcosm#1095 receipts).
    if normalized == "no payment" or "or over" in normalized:
        return ""
    if " to " not in normalized:
        return ""
    numbers = [
        float(number.replace(",", ""))
        for number in re.findall(r"[0-9][0-9,]*(?:\.[0-9]+)?", value)
    ]
    if len(numbers) != 2:
        return ""
    lower = int((numbers[0] // 100) * 100 * 12)
    upper = int(numbers[1] * 12)
    return f"annual_payment_{_int_token(lower)}_to_{_int_token(upper)}"


def _add_uk_membership_accounting(
    report: dict[str, Any],
    references: tuple[dict[str, Any], ...],
    *,
    skipped_fanout: Mapping[str, int],
) -> None:
    fanout_counts = Counter(
        reference["family"]
        for reference in references
        if reference["name"] != reference["metadata"]["contract_target_id"]
    )
    council_tax_count = sum(
        1
        for reference in references
        if reference["metadata"]["contract_target_id"].startswith(
            (
                MHCLG_COUNCIL_TAX_STOCK_PREFIX,
                WELSHGOV_COUNCIL_TAX_STOCK_PREFIX,
                SCOTGOV_COUNCIL_TAX_STOCK_PREFIX,
            )
        )
    )
    report["fanout_family_outcomes"] = [
        {
            "family": "hmrc_spi",
            "status": "active_strict_band_pins",
            "active_reference_count": fanout_counts.get("hmrc_spi", 0),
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
            "active_reference_count": fanout_counts.get("hmrc_itl", 0),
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
            "active_reference_count": fanout_counts.get("hmrc_itl_marginal_rate", 0),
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
            "active_reference_count": fanout_counts.get("hmrc_itl_age", 0),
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
            "active_reference_count": fanout_counts.get("hmrc_spi_region", 0),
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
            "active_reference_count": fanout_counts.get("dwp_universal_credit", 0),
            "skipped_unmapped_fact_count": int(
                skipped_fanout.get("dwp_universal_credit", 0)
            ),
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
            "active_reference_count": council_tax_count,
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
            "family": "hmrc_cgt",
            "status": "active_with_row_level_signed_exclusions",
            "active_reference_count": fanout_counts.get("hmrc_cgt", 0),
            "signed_rationale": (
                "The FY2024-25 individual CGT observations fan out five ways "
                "(microcosm#725, #467, #1014): Table 6 age bands as dimension "
                "rows (the 0-15 band and the all-ages total are signed out row "
                "by row), Table 5 country/region cells over the twelve-area "
                "region tier restated on the individuals basis by the Table 1 "
                "share through the scaled_by_ratio operation, Table 2.1a "
                "size-of-gain bands under the incumbent banded names (the "
                "0-2,999 band below the 2024 annual exempt amount is signed "
                "out), Table 4.1 Business Asset Disposal Relief and "
                "Investors' Relief claimants and qualifying gains by band of "
                "qualifying gain (the individuals total row, which restates "
                "the eight bands, is signed out), and Table 3's all-gains "
                "taxpayers and gains by taxable-income band, measured on the "
                "taxable income the engine's CGT formula stacks gains on and "
                "named by that band (the joint cells stay fenced). Chronicle's Table 2.1a package emits taxpayers and gains "
                "only, although the published sheet also carries an amounts-of-"
                "tax column, so liability binds nationally and by age band; a "
                "liability-by-size-of-gain family becomes possible once Chronicle "
                "emits that column."
            ),
        },
        {
            "family": "ons_population",
            "status": "active_region_tier_fanout",
            "active_reference_count": sum(
                1
                for reference in references
                if reference["metadata"]["contract_target_id"].startswith(
                    "ons.population."
                )
                and reference["metadata"]["contract_target_id"].endswith("_by_region")
            ),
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
            "active_reference_count": fanout_counts.get("high_value_homes", 0),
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
            "active_reference_count": fanout_counts.get("dwp_state_pension", 0),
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
    report["signed_exclusion_rationales"] = [
        {
            "family": "ons_population",
            "target_id": "ons.population.scotland_households_3plus_children",
            "status": "signed_excluded",
            "signed_rationale": report["targets"][
                "ons.population.scotland_households_3plus_children"
            ]["candidates"][0]["signed_rationale"],
        },
    ]
    row_families = (
        ("hmrc.cgt.", "hmrc_cgt"),
        ("dwp.state_pension.", "dwp_state_pension"),
    )
    for target_id, entry in sorted(report["targets"].items()):
        family = next(
            (
                name
                for prefix, name in row_families
                if str(target_id).startswith(prefix)
            ),
            None,
        )
        if family is None:
            continue
        for candidate in entry["candidates"]:
            if candidate.get("status") != "signed_excluded":
                continue
            report["signed_exclusion_rationales"].append(
                {
                    "family": family,
                    "target_id": target_id,
                    "row": candidate["name"],
                    "status": "signed_excluded",
                    "signed_rationale": candidate["signed_rationale"],
                }
            )
    report["multi_fact_rationales"] = []


_GEOGRAPHY_VALUE_IDS = frozenset(
    {
        "england",
        "great_britain",
        "northern_ireland",
        "scotland",
        "uk",
        "wales",
    }
)


if __name__ == "__main__":
    main()
