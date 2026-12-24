"""Belgium runs only the reference rows that a recorded decision names.

``tests/fixtures/be_decided_rows.json`` is a closed list kept by hand. Each
group cites one decision and holds the rows it covers, with their resource,
period, purpose and the digest of the facts they select. The generator neither
writes nor reads the list, because a list built from the rows it guards would
approve anything.

Invariants:

- Every active or unexempted reference row of the package is on the list, and
  every listed row is active, unexempted and equal to its entry in the fields
  compared here. This holds for each file as committed and for every profile
  view a run can select.
- No profile, selected or not, sets a field that says who decided a row.
- A metadata field this file doesn't know must equal the row's entry. The pay and
  compared rows have some, and the list holds them. The compiler merges a row's metadata over what it read
  from the fact, so a new field could misstate the fact, its place or the
  profile it needs.
- The packaged graph takes reference rows, and the filters that say whom each
  target counts, only from the whole files pinned in ``_GRAPH_READS``. A node
  that carries its own copy of a row is refused. The one exception is a
  comparison node after the fit, which carries active rows of its own compared
  file (``test_support/microcosm_build/be_comparisons.py``).
- The package has no entitlement graph. Composition would add that file's nodes
  to the packaged graph, and nobody has reviewed what rows they may hold.
- A resource may go by its file name or its stem, as in shared code.
- An unrelated activation gap doesn't silence the guard.
- Each group's record names the decision its status cites, and its decider.
- Permission under another resource, card row, status or target needs two edits:
  the list, and the groups and counts pinned here. Swapping a listed row for
  another with the same purpose needs only the first.

It reads the packaged graph, not nodes that a tool adds when it runs.

The guard can't show that a decision was made. CI sees neither the decision
queue nor the review files. It shows that each row matches a record that a
person can check against the decision itself.
"""

from __future__ import annotations

import collections
import copy
import datetime
import functools
import itertools
import json
import re
from pathlib import Path

import pytest

from microcosm.build.reference_profiles import REFERENCE_DOCUMENT_KEYS
from microcosm.build.transport.compose import (
    load_transport_spec,
    reference_profile_views,
    validate_transport_activation,
)
from microcosm.build.transport.entitlement import ENTITLEMENT_RESOURCE
from microcosm.build.transport.reference_selection import selection_resources
from microcosm.build.transport.target_kernels import parse_reference_document
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.be_comparisons import (
    COMPARED_FILES,
    permitted_comparisons,
    switched_on_spec,
)
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

_PATHS = paths_for("microcosm-build")
_SPEC = _PATHS.package / "src/microcosm/build/be"
_LIST = _PATHS.tests / "fixtures/be_decided_rows.json"
MESSAGE = (
    "Add a row only with a recorded decision that names it. Never add one to "
    "make this test pass."
)

# The fields that say who decided a row, its method or its policy year.
DECISION_FIELDS = ("method_card_row", "method_card_status", "policy_year_decision")
# Every top-level field of a row is part of its purpose except these. The first
# six are compared separately, metadata only where a check names the field. The
# last four are labels, which this guard doesn't compare. ``family`` isn't one:
# the 2% demography gate in ``checks.json`` picks its rows by family.
_OUTSIDE_PURPOSE = frozenset(
    {
        "name",
        "metadata",
        "ledger_selector",
        "value_operands",
        "period",
        "filter",
        "category_id",
        "hierarchy",
        "notes",
        "source",
    }
)
_PURPOSE_METADATA = (
    "contract_target_id",
    "reference_set",
    "target_role",
    "precal_use",
    "fact_aggregation",
    "fit_tolerance",
    # The compiler reads these to give a count to another place. No listed row
    # has one.
    "geography_level",
    "geography_id",
    "geography_id_aliases",
    "composed_from_level",
)

# Labels a listed row may carry. This guard doesn't compare their values.
_LABEL_METADATA = (
    "ageing",
    "criticality",
    "geography_vintage",
    "geography_vintage_authority",
    "measure_kind",
    "publisher",
    "source_snapshot",
    "target_period",
)
_KNOWN_METADATA = {
    "activation_status",
    *DECISION_FIELDS,
    *_PURPOSE_METADATA,
    *_LABEL_METADATA,
}
# The graph parameters that hold reference rows or target filters, and the file
# each must read whole. No other parameter may hold a row.
_FILTERS = "be.targets.prepare.bindings"
_GRAPH_READS = {
    _FILTERS: "calibration_bindings",
    "be.create.mass_reference": "mass_references",
    "be.facts.precal.references": "precal_references",
    "be.targets.prepare.references": "target_references",
    "be.targets.compile.references": "target_references",
}

POPULATION = "statbel_population_by_region_sex_age__be1__male__a0_17"
COMMUNE = "statbel_population_by_commune__nis11001"
MASS = "fpb_national_population_annual_average_2025"
PENSION = "sfpd_legal_pension_recipients_by_monthly_amount_band__0_01_to_125"
PAY = "rsz_employed_workers_by_daily_wage_class__lt100"
#: The five rows that are compared after calibration, with their file, card row and
#: family contract. Each has its own group, because each needs its own review.
COMPARED_ROWS = (
    ("holdout_references", "BE-MC5", "eurostat_d51a_c1_individual_income_tax"),
    ("holdout_references", "BE-MC3", "fpb_net_mixed_income"),
    ("diagnostic_references", "BE-MC5", "fpb_gross_wages_and_salaries"),
    ("diagnostic_references", "BE-MC5", "rsz_people_with_pay"),
    ("diagnostic_references", "BE-MC5", "rsz_pay"),
)
NEXT_YEAR_RECORD_SET = (
    "fpb.economic_outlook_2026_2031.cy2026.labour_market.levels.total_population"
)
NEXT_YEAR_KEY = "ledger.aggregate_fact.v2:c2050b1163ff8bbd91a78d6a"
STANDIN = "statbel_a1_standin_declarations__under_10k"


def _place(resource, name):
    return f"{resource}.{name}"


def _purpose(row):
    """What a row is for: its fields beyond the facts, period, filter and labels."""

    metadata = row.get("metadata", {})
    return {
        **{key: value for key, value in row.items() if key not in _OUTSIDE_PURPOSE},
        **{key: metadata[key] for key in _PURPOSE_METADATA if key in metadata},
    }


def _unknown_metadata(row):
    return {
        key: value
        for key, value in row.get("metadata", {}).items()
        if key not in _KNOWN_METADATA
    }


def _stem(name):
    return name.removesuffix(".json")


def _by_stem(spec):
    """Return the spec with each resource under its stem, as shared code reads it.

    When both spellings exist, shared code reads the stem.
    """

    resources = spec["resources"]
    file_names_first = sorted(resources, key=lambda name: not name.endswith(".json"))
    return {
        **spec,
        "resources": {_stem(name): resources[name] for name in file_names_first},
    }


def _has_rows(data):
    """Whether data holds reference rows at any depth, JSON text included."""

    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except ValueError:
            return False
        return isinstance(parsed, dict | list) and _has_rows(parsed)
    if isinstance(data, list | tuple):
        return any(map(_has_rows, data))
    return isinstance(data, dict) and (
        bool(data.get("target_references")) or any(map(_has_rows, data.values()))
    )


def _holds_rows(spec, value):
    """Whether a graph parameter carries reference rows, copied or selected.

    Only the graph itself can select a resource. Text that decodes to an object
    with a ``resource`` field is data, and so is what a selection returns.
    """

    if _has_rows(value):
        return True
    if isinstance(value, list | tuple):
        return any(_holds_rows(spec, item) for item in value)
    if not isinstance(value, dict):
        return False
    if "resource" not in value:
        return any(_holds_rows(spec, item) for item in value.values())
    if value.get("encoding") == "sha256":
        return False
    selected = spec["resources"].get(_stem(value["resource"]))
    for component in value.get("path", ()):
        selected = selected.get(component) if isinstance(selected, dict) else None
    return _has_rows(selected)


def _graph_problems(spec):
    """Name each graph parameter that strays from ``_GRAPH_READS``.

    A comparison node may also hold compared rows, once the weights are fixed.
    """

    params = {
        (node["id"], name): value
        for node in spec["resources"]["transport_graph"]["nodes"]
        for name, value in (node.get("params") or {}).items()
    }
    for place, resource in _GRAPH_READS.items():
        whole = {"resource": resource, "path": []}
        node_id, _, name = place.rpartition(".")
        if params.get((node_id, name)) != {**whole, "encoding": "json"}:
            yield place
        digest = params.get((node_id, f"{name}_sha256"))
        # The filters' node takes no digest of its file.
        if place != _FILTERS and digest != {**whole, "encoding": "sha256"}:
            yield f"{place}_sha256"
    # The filters' file is pinned too, but it holds no reference rows.
    row_files = {
        tuple(place.rsplit(".", 1)) for place in _GRAPH_READS if place != _FILTERS
    }
    row_files |= {(node_id, "references") for node_id in permitted_comparisons(spec)}
    for place, value in params.items():
        if place not in row_files and _holds_rows(spec, value):
            yield ".".join(place)
    if ENTITLEMENT_RESOURCE in spec["resources"]:
        yield ENTITLEMENT_RESOURCE


def _documents(spec):
    """Yield each reference file as committed, then every profile view."""

    resources = spec["resources"]
    for resource in sorted(resources):
        if "target_references" in resources[resource]:
            yield resource, resources[resource]
    if "reference_profiles" in resources:
        profiled = _stem(
            resources["reference_profiles"].get(
                "reference_resource", "target_references"
            )
        )
        for document, _, _ in reference_profile_views(spec):
            yield profiled, document


def _profile_decision_fields(spec):
    """Name each decision field any declared profile sets, selected or not.

    Shared code lets a profile replace these fields, so the test refuses it.
    """

    dimensions = spec["resources"].get("reference_profiles", {}).get("dimensions", {})
    for dimension, declaration in dimensions.items():
        for profile, choice in declaration.get("profiles", {}).items():
            for transformation in choice.get("transformations", ()):
                for field in DECISION_FIELDS:
                    if field in transformation.get("metadata", {}):
                        yield f"{dimension}.{profile}.{field}"


def _is_active(row):
    # Reference selection reads a missing or empty status as active.
    status = row.get("metadata", {}).get("activation_status")
    return status in (None, "", "active")


def _listed_row_problems(row, group, entry, *, exempt):
    """Yield each way a listed row differs from its entry."""

    metadata = row.get("metadata", {})
    if exempt:
        yield "exempt"
    if not _is_active(row):
        yield "inactive"
    if (metadata.get("method_card_status"), metadata.get("method_card_row")) != (
        group["status"],
        group["card_row"],
    ):
        yield "status"
    year_decision = group.get("policy_year_decision") or {}
    if metadata.get("policy_year_decision") != year_decision.get("id"):
        yield "policy_year"
    if generator.selector_digest(row) != entry["selector_sha256"]:
        yield "facts"
    periods = (row.get("period"), row.get("ledger_selector", {}).get("period_value"))
    if periods != (group["period"], group["period"]):
        yield "period"
    if _unknown_metadata(row) != entry.get("metadata", {}):
        yield "metadata"
    if _purpose(row) != group["purpose"] or row.get("filter") != entry.get("filter"):
        yield "purpose"


def undecided(spec, decided):
    """Return every ``(kind, place)`` where the package and the list disagree.

    It doesn't call ``validate_transport_activation``: a gap elsewhere in the
    package must not hide an undecided row.
    """

    names = collections.Counter(map(_stem, spec["resources"]))
    problems = {("two_spellings", name) for name, count in names.items() if count > 1}
    spec = _by_stem(spec)
    problems.update(
        ("profile_metadata", place) for place in _profile_decision_fields(spec)
    )
    problems.update(("graph", place) for place in _graph_problems(spec))
    listed = {}
    for group in decided["decisions"]:
        for entry in group["rows"]:
            key = (group["resource"], entry["name"])
            if key in listed:
                problems.add(("listed_twice", _place(*key)))
            listed[key] = (group, entry)
    resources = spec["resources"]
    exempt = {
        (resource, row["name"])
        for resource, declaration in (
            selection_resources(resources["reference_selection"])
            if "reference_selection" in resources
            else {}
        ).items()
        for row in declaration["exempt"]
    }
    read = set()
    for resource, document in _documents(spec):
        read.add(resource)
        names = collections.Counter(
            row["name"] for row in document["target_references"]
        )
        problems.update(
            ("repeated", _place(resource, name))
            for name, count in names.items()
            if count > 1
        )
        problems.update(
            ("missing", _place(*key))
            for key in listed
            if key[0] == resource and key[1] not in names
        )
        for row in document["target_references"]:
            key = (resource, row["name"])
            if key in listed:
                problems.update(
                    (kind, _place(*key))
                    for kind in _listed_row_problems(
                        row, *listed[key], exempt=key in exempt
                    )
                )
            elif _is_active(row) or key not in exempt:
                problems.add(("unlisted", _place(*key)))
    problems.update(("missing", _place(*key)) for key in listed if key[0] not in read)
    return sorted(problems)


def _is_text(value):
    return isinstance(value, str) and bool(value.strip())


def _is_date(value):
    try:
        return datetime.date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def record_problems(group):
    """Return the fields of a group's decision record that don't hold up."""

    ruling = re.fullmatch(r"adopted_(d[1-9][0-9]*)", group["status"])
    session = re.fullmatch(r"session_reviewed_pr([1-9][0-9]*)", group["status"])
    if not ruling and not session:
        return ["status"]
    decision, review = group["decision"], group["review"]
    checks = {
        "decision.words": _is_text(decision.get("words")),
        "decision.scope": _is_text(decision.get("scope")),
        "decision.decided_on": _is_date(decision.get("decided_on")),
    }
    if ruling:
        checks |= {
            "decision.id": decision.get("id") == ruling[1],
            "decision.decided_by": decision.get("decided_by") == "Max",
            "review": review is None,
        }
    else:
        review = review or {}
        rows = sorted(_place(group["resource"], row["name"]) for row in group["rows"])
        checks |= {
            "decision.id": decision.get("id") == f"microcosm#{session[1]}",
            "decision.decided_by": decision.get("decided_by") == "Belgium session",
            "review.file": _is_text(review.get("file")),
            "review.sha256": bool(
                re.fullmatch(r"[0-9a-f]{64}", str(review.get("sha256")))
            ),
            "review.verdict": review.get("verdict") == "APPROVE",
            "review.covers": sorted(review.get("covers", ())) == rows,
        }
    year = group.get("policy_year_decision")
    if year is not None:
        checks |= {
            "policy_year_decision.id": bool(
                re.fullmatch(r"d[1-9][0-9]*", str(year.get("id")))
            ),
            "policy_year_decision.decided_by": (
                year.get("decided_by") == "Belgium session"
            ),
            "policy_year_decision.delegated_by": year.get("delegated_by") == "Max",
            "policy_year_decision.words": _is_text(year.get("words")),
            "policy_year_decision.decided_on": _is_date(year.get("decided_on")),
            "policy_year_decision.policy_year": (
                year.get("policy_year") == group["period"]
            ),
        }
    return sorted(field for field, holds in checks.items() if not holds)


@functools.cache
def _packaged():
    return load_transport_spec(_SPEC), json.loads(_LIST.read_text())


@pytest.fixture
def spec():
    return copy.deepcopy(_packaged()[0])


@pytest.fixture
def decided():
    return copy.deepcopy(_packaged()[1])


def _rows(spec, resource):
    return spec["resources"][resource]["target_references"]


def _row(spec, resource, name):
    (row,) = (row for row in _rows(spec, resource) if row["name"] == name)
    return row


def _group(decided, resource, card_row=None):
    """The one group for a file, or for a file and a card row."""

    (group,) = (
        group
        for group in decided["decisions"]
        if group["resource"] == resource and card_row in (None, group["card_row"])
    )
    return group


def _exemptions(spec, resource):
    declared = spec["resources"]["reference_selection"]["resources"]
    return declared.setdefault(resource, {"exempt": []})["exempt"]


def _unexempt(spec, resource, name):
    exempt = _exemptions(spec, resource)
    exempt[:] = [row for row in exempt if row["name"] != name]


def _switch_on(spec, resource, name, status=None):
    """Activate a parked row, drop its exemption and optionally relabel it."""

    metadata = _row(spec, resource, name)["metadata"]
    assert metadata["activation_status"] != "active"
    metadata["activation_status"] = "active"
    del metadata["parking_reason"]
    if status is not None:
        metadata["method_card_status"] = status
    _unexempt(spec, resource, name)


def _exempt(spec, resource, name, activation_status):
    _row(spec, resource, name)["metadata"]["activation_status"] = activation_status
    _exemptions(spec, resource).append(
        {"name": name, "activation_status": activation_status, "reason": "test"}
    )


def _allocation_operands(row):
    """Schema-valid operands whose partition is exactly the row's own cells."""

    selector = row["ledger_selector"]
    pins = {
        key: value
        for key, value in selector.items()
        if key not in {"dimensions", "dimension_values", "aggregate_fact_key"}
    }
    dimensions = selector["dimensions"]
    rosters = [
        value if isinstance(value, list) else [value]
        for value in (selector["dimension_values"][name] for name in dimensions)
    ]
    members = [
        {
            **pins,
            "dimensions": list(dimensions),
            "dimension_values": dict(zip(dimensions, cell, strict=True)),
            "aggregate_fact_key": f"ledger.aggregate_fact.v2:{index:024x}",
        }
        for index, cell in enumerate(itertools.product(*rosters), start=1)
    ]
    return [
        {"role": "base", "expected_member_count": len(members)},
        {
            "role": "total",
            **pins,
            "dimensions": [],
            "dimension_values": {},
            "aggregate_fact_key": f"ledger.aggregate_fact.v2:{0:024x}",
        },
        {
            "role": "partition",
            "member_selectors": members,
            "allocation_member_keys": [
                member["aggregate_fact_key"] for member in members
            ],
        },
    ]


def _declare_profile(spec, name, *, selected_by, metadata=None):
    """Declare a ``probe`` profile that transforms one calibration row.

    ``selected_by`` is ``default``, ``scenario`` (a second scenario alone
    selects it) or ``None``.
    """

    resources = spec["resources"]
    row = _row(spec, "target_references", name)
    if row["metadata"]["activation_status"] != "active":
        # Shared code activates a row in this state once its profile applies.
        parked = "requires_reference_profile_resolution"
        row["metadata"].update(
            activation_status=parked, required_reference_profile="probe"
        )
        _unexempt(spec, "target_references", name)
        if selected_by != "default":
            _exempt(spec, "target_references", name, parked)
    transformation = {
        "operation": "allocated_residual_by_ratio",
        "reference_names": [name],
        "value_operands": _allocation_operands(row),
        "metadata": metadata or {},
    }
    resources["reference_profiles"]["dimensions"]["probe"] = {
        "default": "on" if selected_by == "default" else "off",
        "profiles": {
            "on": {"transformations": [transformation]},
            "off": {"transformations": []},
        },
    }
    if selected_by == "scenario":
        scenarios = resources["scenarios"]["scenarios"]
        scenarios.append({**scenarios[0], "id": "S1", "knobs": {"probe": "on"}})


def test_packaged_rows_are_the_decided_rows(spec, decided):
    assert undecided(spec, decided) == [], MESSAGE
    active = [
        _place(resource, row["name"])
        for resource, document in spec["resources"].items()
        for row in document.get("target_references", ())
        if row["metadata"]["activation_status"] == "active"
    ]
    assert len(active) == 594, MESSAGE


def _permissions(decided):
    # A list, so that a second group can't hide behind another with its key.
    return [
        (
            group["resource"],
            group["status"],
            group["card_row"],
            group["purpose"]["contract_target_id"],
            len(group["rows"]),
        )
        for group in decided["decisions"]
    ]


_PERMITTED = [
    (
        "target_references",
        "adopted_d3517",
        "BE-MC6",
        "statbel_population_by_region_sex_age",
        18,
    ),
    (
        "precal_references",
        "adopted_d1902",
        "BE-MC12",
        "statbel_population_by_commune",
        565,
    ),
    ("mass_references", "adopted_d1902", "BE-MC11", "national_population", 1),
    (
        "precal_references",
        "adopted_d4552",
        "BE-MC3",
        "rsz_employed_workers_by_daily_wage_class",
        5,
    ),
    *(
        (resource, "session_reviewed_pr2338", card_row, name, 1)
        for resource, card_row, name in COMPARED_ROWS
    ),
]


def test_permissions_are_pinned_here_too(decided):
    assert _permissions(decided) == _PERMITTED, MESSAGE


def test_swapped_permission_moves_the_pins(spec, decided):
    # The list alone can trade a commune row for a pension row and keep every
    # count per resource and status.
    _switch_on(spec, "precal_references", PENSION, "adopted_d1902")
    pension = _row(spec, "precal_references", PENSION)
    pension["metadata"]["method_card_row"] = "BE-MC12"
    _exempt(spec, "precal_references", COMMUNE, "parked_for_test")
    communes = _group(decided, "precal_references", "BE-MC12")
    communes["rows"] = [row for row in communes["rows"] if row["name"] != COMMUNE]
    entry = {
        "name": PENSION,
        "selector_sha256": generator.selector_digest(pension),
        "filter": pension.get("filter"),
        "metadata": _unknown_metadata(pension),
    }
    assert "band_upper_eur" in entry["metadata"]
    decided["decisions"].append(
        {
            **communes,
            "period": pension["period"],
            "purpose": _purpose(pension),
            "rows": [entry],
        }
    )
    assert undecided(spec, decided) == []
    assert _permissions(decided) != _PERMITTED


def test_packaged_records_hold_up(decided):
    assert [
        (group["resource"], group["decision"]["scope"], record_problems(group))
        for group in decided["decisions"]
    ] == [
        ("target_references", "BE-MC6", []),
        ("precal_references", "BE-MC12", []),
        ("mass_references", "BE-MC11", []),
        ("precal_references", "BE-MC3", []),
        *((resource, card_row, []) for resource, card_row, _ in COMPARED_ROWS),
    ]
    for group in decided["decisions"]:
        assert group["decision"]["scope"] == group["card_row"]
    # Only the population cells moved with the policy year.
    assert [
        (group.get("policy_year_decision") or {}).get("id")
        for group in decided["decisions"]
    ] == ["d4540", *[None] * 8]


def test_the_pay_record_is_max_decision_and_no_more(decided):
    """Max said two words. The limits come from the question, so they are a note."""

    group = _group(decided, "precal_references", "BE-MC3")
    decision = group["decision"]
    assert (decision["id"], decision["decided_by"], decision["decided_on"]) == (
        "d4552",
        "Max",
        "2026-12-23",
    )
    assert decision["words"] == "yes yes"
    assert decision["scope"] == group["card_row"] == "BE-MC3"
    assert "test builds only" in decision["note"]
    assert "average year" in decision["note"]


def test_listed_digests_match_the_facts_the_feed_resolved(spec, decided):
    reads = {
        (entry["reference_set"], entry["name"]): entry["selector_sha256"]
        for entry in spec["resources"]["reference_inventory"]["resolved_reads"]
    }
    # The inventory doesn't resolve the mass document.
    listed = {
        (group["purpose"]["reference_set"], row["name"]): row["selector_sha256"]
        for group in decided["decisions"]
        for row in group["rows"]
        if row["name"] != MASS
    }
    assert len(listed) == 593
    assert listed == {key: reads.get(key) for key in listed}


def test_generator_never_touches_the_list():
    assert "be_decided_rows" not in Path(generator.__file__).read_text()


def test_decision_without_its_step_is_refused(spec, decided):
    """Max decided d4553 too, but its step isn't built, so no entry names the rows."""

    _switch_on(spec, "precal_references", PENSION, "adopted_d4553")
    assert undecided(spec, decided) == [("unlisted", f"precal_references.{PENSION}")]


def test_pay_row_under_another_decision_is_refused(spec, decided):
    metadata = _row(spec, "precal_references", PAY)["metadata"]
    metadata["method_card_status"] = "adopted_d4553"
    assert undecided(spec, decided) == [("status", f"precal_references.{PAY}")]


def test_decision_for_another_row_is_refused(spec, decided):
    _switch_on(spec, "precal_references", PENSION, "adopted_d1902")
    assert undecided(spec, decided) == [("unlisted", f"precal_references.{PENSION}")]


@pytest.mark.parametrize(
    "status", ["adopted_by_session", "adopted_", "session_reviewed_pr0"]
)
def test_invented_status_is_refused(spec, decided, status):
    _switch_on(spec, "precal_references", PENSION, status)
    assert undecided(spec, decided) == [("unlisted", f"precal_references.{PENSION}")]


@pytest.mark.parametrize(
    ("resource", "name"),
    [
        ("target_references", "onem_complete_unemployment_recipients"),
        ("target_references", "fpb_unemployment_benefit_expenditure"),
        ("target_references", "fpb_grapa_expenditure"),
        ("holdout_references", "onss_worker_personal_contributions"),
        ("holdout_references", "nbb_household_gross_disposable_income"),
    ],
)
def test_undecided_row_switched_on_is_refused(spec, decided, resource, name):
    _switch_on(spec, resource, name)
    assert undecided(spec, decided) == [("unlisted", f"{resource}.{name}")]


@pytest.mark.parametrize("status", [None, ""], ids=["missing", "empty"])
def test_row_without_an_activation_status_counts_as_active(spec, decided, status):
    metadata = _row(spec, "precal_references", PENSION)["metadata"]
    del metadata["activation_status"]
    if status is not None:
        metadata["activation_status"] = status
    assert undecided(spec, decided) == [("unlisted", f"precal_references.{PENSION}")]


def test_unrelated_pull_request_is_refused(spec, decided):
    metadata = _row(spec, "target_references", POPULATION)["metadata"]
    metadata["method_card_status"] = "session_reviewed_pr2261"
    assert undecided(spec, decided) == [("status", f"target_references.{POPULATION}")]


@pytest.mark.parametrize("status", ["adopted_d1902", None], ids=["other", "missing"])
def test_status_must_equal_the_list(spec, decided, status):
    metadata = _row(spec, "target_references", POPULATION)["metadata"]
    del metadata["method_card_status"]
    if status is not None:
        metadata["method_card_status"] = status
    assert undecided(spec, decided) == [("status", f"target_references.{POPULATION}")]


def test_card_row_must_equal_the_list(spec, decided):
    metadata = _row(spec, "target_references", POPULATION)["metadata"]
    metadata["method_card_row"] = "BE-MC12"
    assert undecided(spec, decided) == [("status", f"target_references.{POPULATION}")]


def test_parked_row_without_its_exemption_is_refused(spec, decided):
    metadata = _row(spec, "precal_references", PENSION)["metadata"]
    assert metadata["activation_status"] != "active"
    _unexempt(spec, "precal_references", PENSION)
    assert undecided(spec, decided) == [("unlisted", f"precal_references.{PENSION}")]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ledger_fact_key", "ledger.fact.v2:0"),
        ("ledger_aggregate_fact_key", "ledger.aggregate_fact.v2:0"),
        ("ledger_geography_id", "BE3"),
        ("required_reference_profile", "probe"),
        ("a_field_nobody_has_added_yet", "x"),
    ],
)
def test_unknown_metadata_on_a_listed_row_is_refused(spec, decided, field, value):
    _row(spec, "target_references", POPULATION)["metadata"][field] = value
    assert undecided(spec, decided) == [("metadata", f"target_references.{POPULATION}")]


def test_extra_metadata_must_equal_the_list(spec, decided):
    metadata = _row(spec, "target_references", POPULATION)["metadata"]
    entry = _group(decided, "target_references")["rows"][0]
    assert entry["name"] == POPULATION
    metadata["band_upper_eur"], entry["metadata"] = "100", {"band_upper_eur": "100"}
    assert undecided(spec, decided) == []
    metadata["band_upper_eur"] = "200"
    assert undecided(spec, decided) == [("metadata", f"target_references.{POPULATION}")]


def _text_of(document):
    """The document as a graph parameter carries it."""

    return canonical_json(document).decode()


def _node(spec, node_id):
    nodes = spec["resources"]["transport_graph"]["nodes"]
    (node,) = (node for node in nodes if node["id"] == node_id)
    return node


def _node_params(spec, node_id):
    return _node(spec, node_id)["params"]


def _next_year_mass(spec):
    """The mass row for 2026, as CREATE accepts it (``test_be_create_inputs.py``)."""

    document = copy.deepcopy(spec["resources"]["mass_references"])
    (row,) = document["target_references"]
    row["period"] = row["ledger_selector"]["period_value"] = 2026
    row["ledger_selector"].update(
        record_set_id=NEXT_YEAR_RECORD_SET, aggregate_fact_key=NEXT_YEAR_KEY
    )
    row["assertion_policy"] = "allow_source_projection"
    # A graph selection drops the file-only fields, which the parser refuses.
    document = {
        key: value for key, value in document.items() if key in REFERENCE_DOCUMENT_KEYS
    }
    parse_reference_document(document, country="be")
    return document


def test_node_cannot_carry_its_own_mass_row(spec, decided):
    params = _node_params(spec, "be.create")
    params["mass_reference"] = _text_of(_next_year_mass(spec))
    assert undecided(spec, decided) == [("graph", "be.create.mass_reference")]


def test_node_cannot_carry_its_own_filters(spec, decided):
    """Swapping two filters gives each target the other's people."""

    bindings = copy.deepcopy(spec["resources"]["calibration_bindings"])
    first, second = [row for row in bindings["columns"] if "predicates" in row][:2]
    assert first["predicates"] != second["predicates"]
    first["predicates"], second["predicates"] = (
        second["predicates"],
        first["predicates"],
    )
    _node_params(spec, "be.targets.prepare")["bindings"] = _text_of(bindings)
    assert undecided(spec, decided) == [("graph", _FILTERS)]


def test_filter_file_cannot_hold_rows(spec, decided):
    bindings = spec["resources"]["calibration_bindings"]
    bindings["provenance"] = {"mass": _next_year_mass(spec)}
    assert undecided(spec, decided) == [("graph", _FILTERS)]


def test_entitlement_graph_is_refused_until_reviewed(spec, decided):
    spec["resources"][ENTITLEMENT_RESOURCE] = {"schema_version": 1, "nodes": []}
    assert undecided(spec, decided) == [("graph", ENTITLEMENT_RESOURCE)]
    _use_file_name(spec, ENTITLEMENT_RESOURCE)
    assert undecided(spec, decided) == [("graph", ENTITLEMENT_RESOURCE)]


def test_exemption_under_a_doubled_suffix_does_not_count(spec, decided):
    selection = spec["resources"]["reference_selection"]["resources"]
    exempt = selection["precal_references"]["exempt"]
    (moved,) = (row for row in exempt if row["name"] == PENSION)
    exempt.remove(moved)
    selection["precal_references.json.json"] = {"exempt": [moved]}
    assert undecided(spec, decided) == [("unlisted", f"precal_references.{PENSION}")]


def test_node_cannot_select_rows_nested_in_another_file(spec, decided):
    # No top-level ``target_references``, so the walk over files can't see it.
    spec["resources"]["variants"] = {"next_year": _next_year_mass(spec)}
    params = _node_params(spec, "be.create")
    params["mass_reference"] = {
        "resource": "variants",
        "path": ["next_year"],
        "encoding": "json",
    }
    assert undecided(spec, decided) == [("graph", "be.create.mass_reference")]


def test_node_cannot_select_another_listed_file(spec, decided):
    _node_params(spec, "be.targets.compile")["references"]["resource"] = (
        "precal_references"
    )
    assert undecided(spec, decided) == [("graph", "be.targets.compile.references")]


@pytest.mark.parametrize(
    "carry",
    [
        pytest.param(json.dumps, id="text"),
        pytest.param(lambda document: json.dumps({"a": [document]}), id="nested_text"),
        pytest.param(lambda document: [json.dumps(document)], id="listed_text"),
        pytest.param(
            lambda _: {"resource": "mass_references.json", "encoding": "json"},
            id="selection",
        ),
        pytest.param(
            lambda document: _text_of(
                {**document, "resource": "calibration_bindings", "encoding": "sha256"}
            ),
            id="text_with_a_resource_field",
        ),
    ],
)
def test_unpinned_node_cannot_read_rows(spec, decided, carry):
    params = _node_params(spec, "be.family_benefits.selectors")
    params["references"] = carry(spec["resources"]["mass_references"])
    assert undecided(spec, decided) == [
        ("graph", "be.family_benefits.selectors.references")
    ]


@pytest.fixture
def compared():
    """The package with pay and both comparisons on, in memory."""

    return switched_on_spec()


@pytest.fixture(params=["spec", "compared"])
def either(request):
    """The package as it is, then with the comparisons on."""

    return request.getfixturevalue(request.param)


def test_comparison_nodes_may_hold_their_active_rows(compared, decided):
    built = {f"be.{name}": file for file, name in builder.COMPARISON_NODES.items()}
    assert built == COMPARED_FILES
    for node_id in COMPARED_FILES:
        assert _has_rows(_node_params(compared, node_id)["references"])
    assert permitted_comparisons(compared) == set(COMPARED_FILES)
    assert list(_graph_problems(compared)) == []
    # The rows themselves still need their own entries on the list.
    assert {kind for kind, _ in undecided(compared, decided)} <= {"unlisted"}


@pytest.mark.parametrize(
    "carry",
    [
        pytest.param(lambda resource, _: builder.select(resource), id="selection"),
        pytest.param(lambda _, document: _text_of(document), id="text"),
        pytest.param(
            lambda _, document: _text_of(
                {"target_references": document["target_references"][:1]}
            ),
            id="one_row",
        ),
    ],
)
@pytest.mark.parametrize("resource", COMPARED_FILES.values())
@pytest.mark.parametrize("node_id", ["be.facts.precal", "be.calibrate"])
def test_calibration_node_cannot_hold_compared_rows(either, node_id, resource, carry):
    document = either["resources"][resource]
    _node_params(either, node_id)["compared"] = carry(resource, document)
    assert list(_graph_problems(either)) == [f"{node_id}.compared"]


@pytest.mark.parametrize("population", ["be.open", "be.central"])
@pytest.mark.parametrize("node_id", COMPARED_FILES)
def test_comparison_before_the_fit_is_refused(compared, node_id, population):
    _node(compared, node_id)["population"] = population
    assert permitted_comparisons(compared) == set(COMPARED_FILES) - {node_id}
    assert list(_graph_problems(compared)) == [f"{node_id}.references"]


@pytest.mark.parametrize("node_id", COMPARED_FILES)
def test_comparison_on_weights_nobody_fitted_is_refused(compared, node_id):
    """No calibration waits for it, but it doesn't read calibrated weights."""

    compared["resources"]["transport_graph"]["nodes"].append(
        builder.boundary("side", "open")
    )
    _node(compared, node_id)["population"] = "be.side"
    assert permitted_comparisons(compared) == set(COMPARED_FILES) - {node_id}
    assert list(_graph_problems(compared)) == [f"{node_id}.references"]


@pytest.mark.parametrize("node_id", COMPARED_FILES)
def test_an_endpoint_that_sets_no_weights_permits_nothing(compared, node_id):
    """Calling ``be.open`` the calibration doesn't make its weights fitted ones."""

    graph = compared["resources"]["transport_graph"]
    graph["nodes"].append(builder.boundary("side", "open"))
    graph["endpoints"]["calibration"] = "be.open"
    _node(compared, node_id)["population"] = "be.side"
    assert permitted_comparisons(compared) == set()


@pytest.mark.parametrize("node_id", COMPARED_FILES)
def test_two_comparisons_with_one_id_are_refused(compared, node_id):
    """The first copy runs before the fit, and the valid one must not hide it."""

    early = {**_node(compared, node_id), "population": "be.central"}
    compared["resources"]["transport_graph"]["nodes"].insert(0, early)
    assert permitted_comparisons(compared) == set(COMPARED_FILES) - {node_id}
    assert list(_graph_problems(compared)) == [f"{node_id}.references"]


@pytest.mark.parametrize("node_id", COMPARED_FILES)
def test_comparison_that_calibration_reads_is_refused(compared, node_id):
    """It sits after the fit, but its result goes into the problem to solve."""

    _node(compared, "be.targets.problem")["artifact_inputs"].append(
        builder.edge("comparison", node_id.removeprefix("be."))
    )
    assert list(_graph_problems(compared)) == [f"{node_id}.references"]


@pytest.mark.parametrize("kernel", ["calibrate.ordered_adam@1", "weights.tune@1"])
def test_comparison_before_a_second_fit_is_refused(compared, kernel):
    compared["resources"]["transport_graph"]["nodes"].append(
        builder.node(
            "toy.calibrate",
            kernel,
            structural="reweight",
            base=builder.FAMILY_BENEFITS,
        )
    )
    assert permitted_comparisons(compared) == set()
    assert set(_graph_problems(compared)) == {
        f"{node_id}.references" for node_id in COMPARED_FILES
    }


HOLDOUTS, DIAGNOSTICS = COMPARED_FILES


def _change_a_row(spec, node):
    carried = json.loads(node["params"]["references"])
    carried["target_references"][0]["period"] = 2024
    node["params"]["references"] = _text_of(carried)


def _change_the_country(spec, node):
    carried = json.loads(node["params"]["references"])
    node["params"]["references"] = _text_of({**carried, "country": "nz"})


def _add_a_parked_row(spec, node):
    carried = json.loads(node["params"]["references"])
    carried["target_references"].append(
        next(row for row in _rows(spec, "holdout_references") if not _is_active(row))
    )
    node["params"]["references"] = _text_of(carried)


def _repeat_a_row(spec, node):
    carried = json.loads(node["params"]["references"])
    carried["target_references"].append(carried["target_references"][0])
    node["params"]["references"] = _text_of(carried)


def _add_a_field(spec, node):
    carried = json.loads(node["params"]["references"])
    node["params"]["references"] = _text_of({**carried, "more": 1})


def _take_the_other_rows(spec, node):
    node["params"]["references"] = _node_params(spec, DIAGNOSTICS)["references"]


def _select_the_file(spec, node):
    node["params"]["references"] = builder.select("holdout_references")


def _name_another_digest(spec, node):
    node["params"]["references_sha256"] = builder.select("target_references", "sha256")


def _use_another_kernel(spec, node):
    node["kernel"] = "targets.compile@1"


def _use_another_name(spec, node):
    node["id"] = "be.evidence.other"


@pytest.mark.parametrize(
    "change",
    [
        _change_a_row,
        _change_the_country,
        _add_a_parked_row,
        _repeat_a_row,
        _add_a_field,
        _take_the_other_rows,
        _select_the_file,
        _name_another_digest,
        _use_another_kernel,
        _use_another_name,
    ],
)
def test_changed_comparison_node_is_refused(compared, change):
    node = _node(compared, HOLDOUTS)
    change(compared, node)
    assert list(_graph_problems(compared)) == [f"{node['id']}.references"]


@pytest.mark.parametrize("node_id", [HOLDOUTS, "be.gates.terminal"])
def test_no_other_place_after_the_fit_may_hold_compared_rows(compared, node_id):
    """Another node, and another parameter of a permitted node."""

    text = _node_params(compared, HOLDOUTS)["references"]
    _node_params(compared, node_id)["copy"] = text
    assert list(_graph_problems(compared)) == [f"{node_id}.copy"]


def test_a_dotted_parameter_name_cannot_borrow_the_exception(compared):
    """``be.evidence`` + ``x.references`` spells the same place as ``be.evidence.x``."""

    node_id, _, name = HOLDOUTS.rpartition(".")
    text = _node_params(compared, HOLDOUTS)["references"]
    other = {**_node(compared, HOLDOUTS), "id": node_id}
    other["params"] = {f"{name}.references": text}
    nodes = compared["resources"]["transport_graph"]["nodes"]
    for place in (0, len(nodes)):
        nodes.insert(place, other)
        assert list(_graph_problems(compared)) == [f"{HOLDOUTS}.references"]
        nodes.remove(other)


def test_graph_digest_must_name_the_same_file(spec, decided):
    _node_params(spec, "be.create")["mass_reference_sha256"] = "0" * 64
    assert undecided(spec, decided) == [("graph", "be.create.mass_reference_sha256")]


def test_pinned_read_cannot_disappear(spec, decided):
    del _node_params(spec, "be.create")["mass_reference"]
    assert undecided(spec, decided) == [("graph", "be.create.mass_reference")]


def _use_file_name(spec, stem):
    resources = spec["resources"]
    resources[f"{stem}.json"] = resources.pop(stem)


def test_file_names_read_like_stems(spec, decided):
    for stem in list(spec["resources"]):
        _use_file_name(spec, stem)
    assert undecided(spec, decided) == []


def test_two_spellings_of_a_file_are_refused(spec, decided):
    resources = spec["resources"]
    resources["mass_references.json"] = copy.deepcopy(resources["mass_references"])
    assert undecided(spec, decided) == [("two_spellings", "mass_references")]


def test_renamed_row_is_refused(spec, decided):
    _row(spec, "target_references", POPULATION)["name"] = f"{POPULATION}_v2"
    assert undecided(spec, decided) == [
        ("missing", f"target_references.{POPULATION}"),
        ("unlisted", f"target_references.{POPULATION}_v2"),
    ]


@pytest.mark.parametrize("destination", ["precal_references", "extra_references"])
def test_moved_row_is_refused(spec, decided, destination):
    row = _row(spec, "target_references", POPULATION)
    _rows(spec, "target_references").remove(row)
    spec["resources"].setdefault(destination, {"target_references": []})
    _rows(spec, destination).append(row)
    assert undecided(spec, decided) == [
        ("missing", f"target_references.{POPULATION}"),
        ("unlisted", f"{destination}.{POPULATION}"),
    ]


def test_copied_row_is_refused(spec, decided):
    row = _row(spec, "target_references", POPULATION)
    _rows(spec, "precal_references").append(copy.deepcopy(row))
    assert undecided(spec, decided) == [("unlisted", f"precal_references.{POPULATION}")]


def test_repeated_row_is_refused(spec, decided):
    row = _row(spec, "precal_references", COMMUNE)
    _rows(spec, "precal_references").append(copy.deepcopy(row))
    assert undecided(spec, decided) == [("repeated", f"precal_references.{COMMUNE}")]


def test_missing_document_is_refused(spec, decided):
    del spec["resources"]["mass_references"]
    assert undecided(spec, decided) == [("missing", f"mass_references.{MASS}")]


def test_swapped_facts_are_refused(spec, decided):
    first, second = _rows(spec, "target_references")[:2]
    first["ledger_selector"], second["ledger_selector"] = (
        second["ledger_selector"],
        first["ledger_selector"],
    )
    assert undecided(spec, decided) == sorted(
        ("facts", f"target_references.{row['name']}") for row in (first, second)
    )


def test_swapped_names_are_refused(spec, decided):
    first, second = _rows(spec, "target_references")[:2]
    first["name"], second["name"] = second["name"], first["name"]
    assert undecided(spec, decided) == sorted(
        (kind, f"target_references.{row['name']}")
        for kind in ("facts", "purpose")
        for row in (first, second)
    )


@pytest.mark.parametrize(
    ("on_row", "on_selector", "kinds"),
    [
        pytest.param(True, False, ["period"], id="row"),
        pytest.param(False, True, ["facts", "period"], id="selector"),
        pytest.param(True, True, ["facts", "period"], id="row_and_selector"),
    ],
)
def test_stale_period_is_refused(spec, decided, on_row, on_selector, kinds):
    row = _row(spec, "target_references", POPULATION)
    if on_row:
        row["period"] = 2024
    if on_selector:
        row["ledger_selector"]["period_value"] = 2024
    assert undecided(spec, decided) == [
        (kind, f"target_references.{POPULATION}") for kind in kinds
    ]


def test_other_fact_is_refused(spec, decided):
    row = _row(spec, "target_references", POPULATION)
    row["ledger_selector"]["aggregate_fact_key"] = (
        f"ledger.aggregate_fact.v2:{'0' * 24}"
    )
    assert undecided(spec, decided) == [("facts", f"target_references.{POPULATION}")]


@pytest.mark.parametrize(
    ("resource", "name", "fields", "metadata"),
    [
        pytest.param(
            "target_references",
            POPULATION,
            {"measure": "employment_income"},
            {},
            id="measure",
        ),
        pytest.param(
            "target_references", POPULATION, {"filter": "other"}, {}, id="filter"
        ),
        pytest.param(
            "target_references", POPULATION, {"family": "caseloads"}, {}, id="family"
        ),
        pytest.param(
            "target_references",
            POPULATION,
            {},
            {"fit_tolerance": "0.5"},
            id="tolerance",
        ),
        pytest.param(
            "precal_references",
            COMMUNE,
            {},
            {"precal_use": "quantile_surface:wages"},
            id="precal_use",
        ),
        # A field no listed row has is a mismatch when it appears.
        pytest.param(
            "precal_references",
            COMMUNE,
            {"observation_period": 2024},
            {},
            id="new_field",
        ),
        *(
            pytest.param("precal_references", COMMUNE, {}, {field: value}, id=field)
            for field, value in (
                ("geography_level", "commune"),
                ("geography_id", "11002"),
                ("geography_id_aliases", "11001"),
                ("composed_from_level", "commune"),
            )
        ),
    ],
)
def test_changed_purpose_is_refused(spec, decided, resource, name, fields, metadata):
    row = _row(spec, resource, name)
    row.update(fields)
    row["metadata"].update(metadata)
    assert undecided(spec, decided) == [("purpose", f"{resource}.{name}")]


@pytest.mark.parametrize(
    ("activation_status", "kinds"),
    [
        pytest.param("active", ["exempt"], id="active"),
        pytest.param("parked_for_test", ["exempt", "inactive"], id="parked"),
    ],
)
def test_exempt_row_is_refused(decided, activation_status, kinds):
    population = [
        ("target_references", row["name"])
        for row in _group(decided, "target_references")["rows"]
    ]
    assert len(population) == 18
    for rows in (population[:1], population, [("mass_references", MASS)]):
        spec = copy.deepcopy(_packaged()[0])
        for resource, name in rows:
            _exempt(spec, resource, name, activation_status)
        assert undecided(spec, decided) == sorted(
            (kind, _place(*row)) for kind in kinds for row in rows
        )


def test_parked_row_is_refused(spec, decided):
    metadata = _row(spec, "target_references", POPULATION)["metadata"]
    metadata["activation_status"] = "requires_d3517_ruling"
    assert undecided(spec, decided) == [("inactive", f"target_references.{POPULATION}")]


def test_unrelated_gap_does_not_silence_the_guard(spec, decided):
    _switch_on(spec, "precal_references", PENSION)
    spec["resources"]["axiom_rules_bindings"]["engine"]["commit"] = None
    with pytest.raises(ValueError, match="^Transport spec is not activated: "):
        validate_transport_activation(spec)
    assert undecided(spec, decided) == [("unlisted", f"precal_references.{PENSION}")]


_RELABEL = {"method_card_row": "BE-MC6", "method_card_status": "adopted_d3517"}
_RELABELLED = [
    ("profile_metadata", "probe.on.method_card_row"),
    ("profile_metadata", "probe.on.method_card_status"),
]


@pytest.mark.parametrize("selected_by", ["default", "scenario"])
def test_profile_cannot_relabel_a_row(spec, decided, selected_by):
    _declare_profile(spec, STANDIN, selected_by=selected_by, metadata=_RELABEL)
    assert undecided(spec, decided) == [
        *_RELABELLED,
        ("unlisted", f"target_references.{STANDIN}"),
    ]


def test_scenario_cannot_activate_an_undecided_row(spec, decided):
    _declare_profile(spec, STANDIN, selected_by="scenario")
    assert undecided(spec, decided) == [("unlisted", f"target_references.{STANDIN}")]


def test_default_profile_cannot_activate_an_undecided_row(spec, decided):
    # The file parks and exempts the row, so only the resolved view shows it.
    _declare_profile(spec, STANDIN, selected_by="default")
    parked = _row(spec, "target_references", STANDIN)["metadata"]["activation_status"]
    _exempt(spec, "target_references", STANDIN, parked)
    assert undecided(spec, decided) == [("unlisted", f"target_references.{STANDIN}")]


def test_profile_file_name_does_not_hide_a_profile(spec, decided):
    _declare_profile(spec, POPULATION, selected_by="default", metadata=_RELABEL)
    found = undecided(spec, decided)
    assert set(_RELABELLED) < set(found)
    assert ("facts", f"target_references.{POPULATION}") in found
    _use_file_name(spec, "reference_profiles")
    assert undecided(spec, decided) == found


def test_unselected_profile_cannot_set_a_status(spec, decided):
    _declare_profile(spec, STANDIN, selected_by=None, metadata=_RELABEL)
    assert undecided(spec, decided) == _RELABELLED


@pytest.mark.parametrize(
    ("metadata", "added"),
    [
        pytest.param(None, [], id="rewrite"),
        pytest.param(
            {"policy_year_decision": "d9999"},
            [
                ("policy_year", f"target_references.{POPULATION}"),
                ("profile_metadata", "probe.on.policy_year_decision"),
            ],
            id="rewrite_and_policy_year",
        ),
    ],
)
def test_profile_cannot_rewrite_a_decided_row(spec, decided, metadata, added):
    _declare_profile(spec, POPULATION, selected_by="default", metadata=metadata)
    assert undecided(spec, decided) == sorted(
        [
            ("facts", f"target_references.{POPULATION}"),
            ("metadata", f"target_references.{POPULATION}"),
            ("purpose", f"target_references.{POPULATION}"),
            *added,
        ]
    )


_YEAR_RECORD = {
    "id": "d4540",
    "decided_by": "Belgium session",
    "decided_on": "2026-12-22",
    "delegated_by": "Max",
    "words": "model year: your call",
    "policy_year": 2025,
}


@pytest.mark.parametrize(
    ("on_rows", "on_list", "agree"),
    [
        pytest.param("d4540", None, False, id="rows_only"),
        pytest.param(None, "d4540", False, id="list_only"),
        pytest.param("d9999", "d4540", False, id="ids_differ"),
        pytest.param("d4540", "d4540", True, id="agree"),
    ],
)
def test_policy_year_decision_must_match_the_list(
    spec, decided, on_rows, on_list, agree
):
    group = _group(decided, "target_references")
    names = [row["name"] for row in group["rows"]]
    assert len(names) == 18
    # The package and the list both name d4540, so each case sets both sides.
    for name in names:
        metadata = _row(spec, "target_references", name)["metadata"]
        assert metadata.pop("policy_year_decision") == "d4540"
        if on_rows is not None:
            metadata["policy_year_decision"] = on_rows
    assert group.pop("policy_year_decision")["id"] == "d4540"
    if on_list is not None:
        group["policy_year_decision"] = {**_YEAR_RECORD, "id": on_list}
    assert undecided(spec, decided) == (
        []
        if agree
        else sorted(("policy_year", f"target_references.{name}") for name in names)
    )


def test_list_errors_are_refused(spec, decided):
    rows = _group(decided, "target_references")["rows"]
    place = f"target_references.{POPULATION}"
    assert rows[0]["name"] == POPULATION
    digest = rows[0]["selector_sha256"]
    rows[0]["selector_sha256"] = "0" * 64
    assert undecided(spec, decided) == [("facts", place)]
    rows[0]["selector_sha256"] = digest
    rows.append(copy.deepcopy(rows[0]))
    assert undecided(spec, decided) == [("listed_twice", place)]


def test_record_must_match_its_card(decided):
    group = _group(decided, "target_references")
    assert record_problems(group) == []
    assert record_problems({**group, "status": "adopted_d1902"}) == ["decision.id"]
    assert record_problems(
        {
            **group,
            "status": "adopted_d4553",
            "decision": {
                "id": "d4553",
                "decided_by": "Max",
                "decided_on": None,
                "words": "",
                "scope": "BE-MC3",
            },
        }
    ) == ["decision.decided_on", "decision.words"]
    session = {**group["decision"], "decided_by": "Belgium session"}
    assert record_problems({**group, "decision": session}) == ["decision.decided_by"]
    assert record_problems({**group, "review": {"verdict": "APPROVE"}}) == ["review"]
    for status in ("adopted_by_session", "adopted_", "session_reviewed_pr0"):
        assert record_problems({**group, "status": status}) == ["status"]


def test_year_record_must_match_its_card(decided):
    group = {
        **_group(decided, "target_references"),
        "period": 2025,
        "policy_year_decision": _YEAR_RECORD,
    }
    assert record_problems(group) == []
    for field, value in (
        ("id", "microcosm#2300"),
        ("decided_by", "Max"),
        ("decided_on", "22 December 2026"),
        ("delegated_by", "Belgium session"),
        ("words", " "),
        ("policy_year", 2026),
    ):
        record = {**_YEAR_RECORD, field: value}
        assert record_problems({**group, "policy_year_decision": record}) == [
            f"policy_year_decision.{field}"
        ]


def test_session_record_needs_an_approving_review_of_its_rows(decided):
    rows = _group(decided, "target_references")
    covers = [f"target_references.{row['name']}" for row in rows["rows"]]
    decision = {
        "id": "microcosm#2300",
        "decided_by": "Belgium session",
        "decided_on": "2026-12-22",
        "words": "synthetic",
        "scope": "synthetic",
    }
    review = {
        "file": "review.md",
        "sha256": "a" * 64,
        "verdict": "APPROVE",
        "covers": covers,
    }
    group = {
        **rows,
        "status": "session_reviewed_pr2300",
        "decision": decision,
        "review": review,
    }
    assert record_problems(group) == []
    assert record_problems({**group, "status": "session_reviewed_pr2261"}) == [
        "decision.id"
    ]
    assert record_problems(
        {**group, "decision": {**decision, "decided_by": "Max"}}
    ) == ["decision.decided_by"]
    for field, value in (
        ("file", ""),
        ("sha256", "a" * 63),
        ("verdict", "REQUEST_CHANGES"),
        ("covers", covers[1:]),
    ):
        assert record_problems({**group, "review": {**review, field: value}}) == [
            f"review.{field}"
        ]
    assert record_problems({**group, "review": None}) == [
        "review.covers",
        "review.file",
        "review.sha256",
        "review.verdict",
    ]


def _pay_group(rows):
    """A made-up list entry for one run's five pay rows."""
    (period,) = {row["period"] for row in rows}
    return {
        "status": "adopted_d4552",
        "card_row": rows[0]["metadata"]["method_card_row"],
        "resource": "precal_references",
        "period": period,
        "purpose": _purpose(rows[0]),
        "decision": {
            "id": "d4552",
            "decided_by": "Max",
            "decided_on": "2026-12-31",
            "words": "invented for this test",
            "scope": "invented for this test",
        },
        "review": None,
        "rows": [
            {
                "name": row["name"],
                "selector_sha256": generator.selector_digest(row),
                "filter": row.get("filter"),
                "metadata": _unknown_metadata(row),
            }
            for row in rows
        ],
    }


def _pay_on(spec, run="main", noted=False):
    """Give the five packaged pay rows one run's class rows, in memory.

    The packaged notes go first. With ``noted``, every row but the first then gets a
    note of its own.
    """
    names = [
        row["name"]
        for row in _rows(spec, "precal_references")
        if row["metadata"].get("precal_use") == "quantile_surface:wages"
    ]
    for name in names:
        row = _row(spec, "precal_references", name)
        assert row["metadata"]["activation_status"] == "active"
        del row["notes"]
        if noted and name != names[0]:
            row["notes"] = f"An invented note for {name}."
    if run != "main":
        scenarios = json.loads(generator.PAY_SCENARIOS.read_text())
        document, _ = builder.apply_pay_run(
            run,
            spec["resources"]["precal_references"],
            spec["resources"]["reference_selection"],
            scenarios,
        )
        spec["resources"]["precal_references"] = document
    return [_row(spec, "precal_references", name) for name in names]


_PAY_SETS = [
    "main",
    "q4_classes",
    "unknown_low",
    "uneven_work_time",
    "residents_low",
    "residents_high",
]


@pytest.mark.parametrize("noted", [False, True])
@pytest.mark.parametrize("run", _PAY_SETS)
def test_a_runs_pay_rows_carry_the_main_rows_decision(spec, run, noted):
    rows = _pay_on(spec, run, noted)
    assert len(rows) == 5
    for row in rows:
        assert row["metadata"]["activation_status"] == "active"
        assert row["metadata"]["method_card_status"] == "adopted_d4552"
        assert "parking_reason" not in row["metadata"]
        if noted and row is not rows[0]:
            assert row["notes"] == f"An invented note for {row['name']}."
        else:
            assert "notes" not in row


@pytest.mark.parametrize("run", _PAY_SETS)
def test_each_pay_set_needs_its_own_list_entry(spec, decided, run):
    """The packaged list holds the main set, and only that one."""

    rows = _pay_on(spec, run)
    places = {f"precal_references.{row['name']}" for row in rows}
    found = [place for kind, place in undecided(spec, decided) if kind == "facts"]
    assert set(found) == (set() if run == "main" else places)
    main = _group(decided, "precal_references", "BE-MC3")
    group = _pay_group(rows)
    assert record_problems(group) == []
    if run == "main":
        # The made-up entry holds the same facts as the packaged one.
        assert [row["selector_sha256"] for row in group["rows"]] == [
            row["selector_sha256"] for row in main["rows"]
        ]
    decided["decisions"][decided["decisions"].index(main)] = group
    assert undecided(spec, decided) == []


@pytest.mark.parametrize("run", _PAY_SETS[1:])
def test_the_main_entry_doesnt_cover_a_pay_run(spec, decided, run):
    assert _group(decided, "precal_references", "BE-MC3")["status"] == "adopted_d4552"
    _pay_on(spec, run)
    assert "facts" in {kind for kind, _ in undecided(spec, decided)}
