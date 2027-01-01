"""The US nesting declarations cover every family that two levels measure.

``us/cross_grain_declarations.json`` says, for each US family that two
geography levels measure, what ties the levels (microcosm#1760): a bridge
selector, a derived control, a same-measurement entry, a partition of a
control row, a relation that is not reconciled, a local route with no higher
control, or a known gap. These tests read it:

- the eight rows of the issue each have one entry, and each entry gives its
  reason;
- ``us_cross_grain_coverage_violations`` finds a family at a lower level that
  nothing covers, a role that two levels measure with no relation of its own,
  a declaration whose rows are gone, a partition with no member, a subset
  that is larger than its whole, and a whole that is not one positive row;
- on the pinned feed, the compiled registry has no violation but the stale
  relations of the SOI premium tax credit rows, which the newer CMS ACA rows
  supersede. That test runs only when ``MICROCOSM_US_CHRONICLE_FACTS`` names
  the pinned feed, because ``main`` has no committed list of the US families
  and levels.

The check is a test of the declaration. No build calls it and it refuses
nothing.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.us_runtime import cross_grain_declarations as declarations
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _declared():
    return declarations.load_us_cross_grain_declarations()


def test_each_row_of_the_issue_has_one_entry() -> None:
    declared = _declared()
    # The pass from the issue's list of rows that did not nest
    # (microcosm#1243) has no row number.
    passes = {
        entry["issue_row"]: section
        for section in ("bridge_selectors", "derived_controls", "same_measurement")
        for entry in declared[section]
        if "issue_row" in entry
    }
    assert [
        entry["bridge_id"]
        for entry in declared["derived_controls"]
        if "issue_row" not in entry
    ] == [declarations.NATIONAL_SOI]
    # Rows 1 and 2 are pairs of the national pass, with their bridges, and
    # row 3 is a partition of a state's all-returns row: all three run in the
    # one call over the SOI levels. Row 4 retired with the feed re-pin: the
    # district file has no state rows of its own there, and row 5 nests its
    # district rows on every surface that binds them. Rows 5 to 8 run on the
    # shared operator, in the same call. Row 8 is two bridge selectors since
    # decision 4: each state's Census total over the ladder's district rows,
    # and over its county rows.
    pairs = {
        pair["issue_row"]: "pairs"
        for entry in declared["derived_controls"]
        for pair in entry.get("pairs", ())
        if "issue_row" in pair
    }
    partitions = {entry["issue_row"]: "partitions" for entry in declared["partitions"]}
    assert not set(passes) & set(pairs) and not set(passes | pairs) & set(partitions)
    assert {**passes, **pairs, **partitions} == {
        1: "pairs",
        2: "pairs",
        3: "partitions",
        5: "bridge_selectors",
        6: "bridge_selectors",
        7: "derived_controls",
        8: "bridge_selectors",
    }


def test_each_entry_gives_a_reason() -> None:
    declared = _declared()
    ids = [entry["id"] for entry in declared["known_gaps"]]
    assert len(ids) == len(set(ids))
    for entry in declared["known_gaps"]:
        assert len(entry["reason"]) > 40
        assert all(re.fullmatch(r"microcosm#\d+", issue) for issue in entry["issues"])
    for section in (
        "bridge_selectors",
        "derived_controls",
        "same_measurement",
        "partitions",
    ):
        for entry in declared[section]:
            assert len(entry["reason"]) > 40
    for entry in (*declared["relations"], *declared["local_routes"].values()):
        assert len(entry["reason"]) > 40


def _spec(family: str, level: str | None, value: float = 1.0, **metadata):
    level_metadata = {} if level is None else {"ledger_geography_level": level}
    return SimpleNamespace(
        family=family, value=value, metadata={**level_metadata, **metadata}
    )


def _covered_specs() -> list:
    """Rows for each declared relation, local route, partition and gap, and
    for each role that a derived control names."""

    declared = _declared()
    grains = tuple(declared["grain_precedence"])
    specs = [_spec("irs_soi", "country"), _spec("bea", "country")]
    for relation in declared["relations"]:
        for target in relation["targets"]:
            family, role, level = declarations._relation_target(target, grains)
            if target == relation["part"]:
                # Two parts that sum to nine tenths of their whole.
                specs.append(_spec(family, level, 40.0, target_role=role))
                specs.append(_spec(family, level, 50.0, target_role=role))
            else:
                specs.append(_spec(family, level, 100.0, target_role=role))
    for target in declared["local_routes"]:
        specs.append(_spec(*declarations._route_target(target, grains)))
    for entry in declared["derived_controls"]:
        specs += [
            _spec(entry["family"], entry["lower_grain"], target_role=role)
            for role in entry.get("roles", ())
        ]
    # A member of each partition, as the one call names it.
    for entry in declared["partitions"]:
        specs.append(
            _spec(
                entry["family"],
                entry["grain"],
                cross_grain_control=f"{entry['partition_id']}#0",
            )
        )
    for entry in declared["known_gaps"]:
        # An entry that lists roles is about rows that carry them.
        specs += [
            _spec(entry["family"], level, **role)
            for level in entry["levels"]
            for role in (
                [{"target_role": name} for name in entry.get("roles", ())] or [{}]
            )
        ]
    return specs


def test_the_coverage_check_finds_each_kind_of_gap() -> None:
    covered = _covered_specs()
    assert declarations.us_cross_grain_coverage_violations(covered) == []

    # A family at a lower level that nothing covers.
    unrouted = [*covered, _spec("usda_wic", "state")]
    assert declarations.us_cross_grain_coverage_violations(unrouted) == [
        {
            "kind": "family_level_without_route",
            "family": "usda_wic",
            "level": "state",
            "where": "compiled specs",
        }
    ]
    # A relation whose rows are gone, at both of its levels.
    without_tanf = [spec for spec in covered if spec.family != "hhs_acf_tanf"]
    assert declarations.us_cross_grain_coverage_violations(without_tanf) == [
        {
            "kind": "stale_declaration",
            "family": "hhs_acf_tanf",
            "level": level,
            "where": f"hhs_acf_tanf.tanf_total@{level}",
        }
        for level in ("state", "country")
    ]
    # A relation and a local route whose rows are gone: the SSI payments of
    # the states under the US SSI total (a relation since the invariant check,
    # microcosm#1760), and the SSA state rows.
    without_ssa = [spec for spec in covered if spec.family != "ssa"]
    assert declarations.us_cross_grain_coverage_violations(without_ssa) == [
        {
            "kind": "stale_declaration",
            "family": "ssa",
            "level": level,
            "where": where,
        }
        for level, where in (
            ("state", "ssa.ssi_state_payments@state"),
            ("country", "ssa.ssi_total@country"),
            ("state", "ssa@state"),
        )
    ]
    # A partition with no member at its grain.
    unmarked = [spec for spec in covered if "cross_grain_control" not in spec.metadata]
    assert declarations.us_cross_grain_coverage_violations(unmarked) == [
        {
            "kind": "partition_without_members",
            "family": "irs_soi",
            "level": "state",
            "where": declarations.STATE_AGI_BANDS,
        }
    ]
    # Rows at the top level, and rows with no level, nest in nothing.
    top_only = [*covered, _spec("jct", "country"), _spec("x", None)]
    assert declarations.us_cross_grain_coverage_violations(top_only) == []


def test_a_subset_larger_than_its_whole_is_a_violation() -> None:
    covered = _covered_specs()

    def with_part(family: str, role: str, value: float) -> list:
        return [*covered, _spec(family, "state", value, target_role=role)]

    # SNAP declares no excess: 110 of 100 is beyond it.
    assert declarations.us_cross_grain_coverage_violations(
        with_part("usda_snap", "snap_total", 20.0)
    ) == [
        {
            "kind": "subset_exceeded",
            "family": "usda_snap",
            "level": "state",
            "where": "usda_snap.snap_total@state is 1.1 of its whole",
        }
    ]
    # Medicaid declares an excess of one percent.
    within = with_part("cms_medicaid", "medicaid_enrollment", 10.5)
    assert declarations.us_cross_grain_coverage_violations(within) == []
    beyond = with_part("cms_medicaid", "medicaid_enrollment", 11.5)
    (violation,) = declarations.us_cross_grain_coverage_violations(beyond)
    assert violation["kind"] == "subset_exceeded"
    assert violation["where"].startswith("cms_medicaid.medicaid_enrollment@state is ")


def test_a_role_at_two_levels_needs_a_relation_of_its_own() -> None:
    """A family is covered as a whole, so a new role in it must not pass unseen."""

    covered = _covered_specs()
    # A new role of a covered family, at state level and at the top level.
    two_levels = [
        *covered,
        _spec("usda_snap", "state", 5.0, target_role="snap_new_role"),
        _spec("usda_snap", "country", 9.0, target_role="snap_new_role"),
    ]
    assert declarations.us_cross_grain_coverage_violations(two_levels) == [
        {
            "kind": "role_at_two_levels_without_relation",
            "family": "usda_snap",
            "level": "state",
            "where": "usda_snap.snap_new_role",
        }
    ]
    # A derived control or a known gap can list the role: the national-to-state
    # pass lists this one (microcosm#1243).
    listed = [
        *covered,
        _spec("irs_soi", "country", 9.0, target_role="soi_fiscal_distribution"),
    ]
    assert declarations.us_cross_grain_coverage_violations(listed) == []
    # The rows of the two age gaps are there (the state age rows, and the
    # district age bands of microcosm#1731), and none carries the role that
    # they list.
    without_listed_role = [
        _spec(spec.family, spec.metadata["ledger_geography_level"])
        if spec.metadata.get("target_role") == "population_age"
        else spec
        for spec in covered
    ]
    assert declarations.us_cross_grain_coverage_violations(without_listed_role) == [
        {
            "kind": "stale_declaration",
            "family": "census_population",
            "level": level,
            "where": "population_age",
        }
        for level in ("state", "congressional_district")
    ]
    # A role at one level only measures nothing twice.
    one_level = [*covered, _spec("usda_snap", "state", 5.0, target_role="snap_other")]
    assert declarations.us_cross_grain_coverage_violations(one_level) == []


def test_a_subset_whole_must_be_one_positive_row() -> None:
    covered = _covered_specs()
    second_whole = [
        *covered,
        _spec("usda_snap", "country", 100.0, target_role="snap_total"),
    ]
    assert declarations.us_cross_grain_coverage_violations(second_whole) == [
        {
            "kind": "subset_whole_not_one_positive_row",
            "family": "usda_snap",
            "level": "country",
            "where": "usda_snap.snap_total@country holds 2 row(s)",
        }
    ]
    negative = [
        _spec(spec.family, "country", -100.0, **spec.metadata)
        if spec.family == "usda_snap"
        and spec.metadata.get("target_role") == "snap_total"
        and spec.metadata["ledger_geography_level"] == "country"
        else spec
        for spec in covered
    ]
    (violation,) = declarations.us_cross_grain_coverage_violations(negative)
    assert violation["kind"] == "subset_whole_not_one_positive_row"
    assert violation["where"] == "usda_snap.snap_total@country holds 1 row(s)"


def test_the_coverage_check_is_a_receipt_and_refuses_nothing() -> None:
    specs = [*_covered_specs(), _spec("usda_wic", "state")]
    receipt = declarations.us_cross_grain_coverage_receipt(specs)
    assert receipt["covered"] is False
    assert [violation["kind"] for violation in receipt["violations"]] == [
        "family_level_without_route"
    ]
    assert receipt["checked_specs"] == len(specs)
    assert receipt["declarations"] == "cross_grain_declarations.json"
    assert declarations.us_cross_grain_coverage_receipt(_covered_specs())["covered"]


def test_no_build_code_calls_the_coverage_check() -> None:
    """It is a test of the declaration, not a gate: nothing in a build runs it."""

    repository = _TEST_PATHS.repository
    callers = [
        path.relative_to(repository).as_posix()
        for root in (repository / "tools", repository / "packages")
        for path in root.rglob("*.py")
        if "/tests/" not in path.as_posix()
        and "us_cross_grain_coverage" in path.read_text(encoding="utf-8")
    ]
    assert callers == [
        "packages/microcosm-build/src/microcosm/build/us_runtime/"
        "cross_grain_declarations.py"
    ]


#: The relation sides whose rows no compile of the pinned feed holds. The CMS
#: 2024 ACA rows supersede the older SOI premium tax credit rows (of tax year
#: 2023 since the move of microcosm#1760), state and US: in the national
#: compile since microcosm#1905 (decision d3800), and in the ACS local compile
#: since microcosm#1720. The relations stay for a feed
#: whose CMS rows are not newer than the SOI rows, which keeps the SOI rows.
_SUPERSEDED_ON_THE_PINNED_FEED = (
    "irs_soi.aca_ptc_returns@state",
    "irs_soi.aca_ptc_returns@country",
    "irs_soi.aca_spending@state",
    "irs_soi.aca_spending@country",
)


def test_the_pinned_feeds_compiled_registry_is_covered() -> None:
    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip("set MICROCOSM_US_CHRONICLE_FACTS to the pinned feed")
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_acs_local_release_nesting_coverage", path
    )
    tool = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(tool)
    registry, _substitutions = tool._compiled_fiscal_registry(feed)

    # No violation: each family that the registry holds below the national
    # level is covered, no declaration names rows that are gone (but the
    # superseded SOI premium tax credit rows), each partition has members, and
    # no subset is larger than its whole.
    receipt = declarations.us_cross_grain_coverage_receipt(registry.specs)
    assert sorted(
        (violation["kind"], violation["where"]) for violation in receipt["violations"]
    ) == sorted(
        ("stale_declaration", target) for target in _SUPERSEDED_ON_THE_PINNED_FEED
    )
    assert receipt["checked_specs"] == len(registry.specs)
    # The relations read real rows: each side holds at least one.
    declared = _declared()
    grains = tuple(declared["grain_precedence"])
    for relation in declared["relations"]:
        for target in relation["targets"]:
            if target in _SUPERSEDED_ON_THE_PINNED_FEED:
                continue
            family, role, level = declarations._relation_target(target, grains)
            assert [
                row
                for row in registry.specs
                if row.family == family
                and row.metadata.get("ledger_geography_level") == level
                and row.metadata.get("target_role") == role
            ], target


def test_national_partition_coverage_follows_the_compiled_classes():
    off = [
        spec
        for spec in _covered_specs()
        if spec.metadata.get("cross_grain_control")
        != f"{declarations.NATIONAL_AGI_CLASSES}#0"
    ]
    assert declarations.us_cross_grain_coverage_violations(off) == []
    member = _spec("irs_soi", "country", requires_national_agi_class_rebase="true")
    on = [*off, member]
    assert declarations.us_cross_grain_coverage_violations(on) == [
        {
            "kind": "partition_without_members",
            "family": "irs_soi",
            "level": "country",
            "where": declarations.NATIONAL_AGI_CLASSES,
        }
    ]
    member.metadata["cross_grain_control"] = f"{declarations.NATIONAL_AGI_CLASSES}#0"
    assert declarations.us_cross_grain_coverage_violations(on) == []


def test_agi_partition_relation_needs_state_members_only_when_enabled():
    off = [
        spec for spec in _covered_specs() if "cross_grain_control" not in spec.metadata
    ]
    missing = declarations.us_cross_grain_coverage_violations(off)
    assert [item["kind"] for item in missing] == ["partition_without_members"]
    national = _spec(
        "irs_soi",
        "country",
        requires_national_agi_class_rebase="true",
        cross_grain_control=f"{declarations.NATIONAL_AGI_CLASSES}#0",
        source_measure_id="return_count",
    )
    assert declarations.us_cross_grain_coverage_violations([*off, national]) == [
        *missing,
        {
            "kind": "stale_declaration",
            "family": "irs_soi",
            "level": "state",
            "where": declarations.STATE_AGI_BANDS,
        },
    ]
