"""Declared holdout facts stay out of calibration, for every country.

A ``holdout_references`` row tests the calibrated model against a fact it
never saw. Composition (``validate_transport_activation`` in
``microcosm.build.transport.compose``) refuses any row of another reference
document, mass included, whose ``measure`` equals a holdout row's measure on
any entity, and ``_precalibration_stages`` refuses a pre-calibration stage
output with a holdout's measure on any entity.

Invariants:

- Examples: a calibration row on the holdout's column, the same measure on
  another entity, a pre-calibration row, a mass row and a pre-calibration
  stage output on another entity each refuse with both rows named.
- No packaged spec (AM, BE, CA, NZ, UK, US) trips the guard, over every packaged
  reference document. The guard leaves each packaged activation outcome
  unchanged. Belgium and NZ pass activation. The others refuse, and each
  refusal names the missing ``axiom_rules_bindings.json``. Canada's also names
  its parked calibration rows. A separate test runs the stage guard on each
  country's real pre-calibration stages.
- Branches: the guard reads the mass document when no node selects it,
  counts a parked holdout as a holdout, and reads profile-selected views.
- A non-text ``measure`` on a non-holdout row raises no ``TypeError``;
  activation's outcome equals its outcome without the guard.
- Malformed holdout rows (a list, dict or missing measure, a missing entity,
  a row that is not an object) raise in neither guard. Activation's guard
  reports one gap for each row that is not an object with a text measure,
  and the stage guard skips that row; a row with no entity still holds out.
- I5, property: on random holdout rows, well formed or not, the stage guard
  and activation's guard hold out the same measures, neither raises, and
  activation reports exactly one gap per malformed row.
- Row-level holdouts stay: a spec that declares no ``holdout_references``
  rows composes whatever its rows measure.
- Property: on random reference documents drawn from a small pool of
  measures and entities, activation refuses for holdout separation exactly
  when a non-holdout row shares a measure with a holdout row.
- Differential: Belgium's package-test helper ``_separation_violations``
  (``test_be_target_references.py``) and the guard agree, on BE's packaged
  documents and on generated documents.
"""

from __future__ import annotations

import copy
import importlib.util
import re
import sys
from importlib.resources import files

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from microcosm.build.holdout import rotated_folds
from microcosm.build.transport import compose as compose_module
from microcosm.build.transport.compose import (
    compose_transport_graph,
    load_transport_spec,
    validate_transport_activation,
)
from test_support.microcosm_build.transport_composed import (
    PROGRAMS,
    make_composed_fixture,
)
from test_support.microcosm_build.transport_graph import reference_row
from test_support.paths import paths_for

PACKAGED_COUNTRIES = ("am", "be", "ca", "nz", "uk", "us")
SEPARATION = "holdout separation"
#: Belgium's reference sets and the documents that hold them.
BE_SETS = {
    "calibration": "target_references",
    "precal": "precal_references",
    "mass": "mass_references",
    "holdout": "holdout_references",
}
_BE_TEST = (
    paths_for("microcosm-build").package
    / "tests/engine_free/shared/test_be_target_references.py"
)


def _be_test_module():
    """Belgium's package test, imported by path so its helper is the original."""

    name = "_holdout_separation_be_reference"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _BE_TEST)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# Belgium's module defines its own ``@given`` tests. Importing it inside a
# running ``@given`` makes Hypothesis refuse the nesting, so import it before
# any test runs, whatever order pytest picks.
_be_test_module()


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The composed toy package, without unrelated gate binding identities."""
    from microcosm.build.transport import registry as registry_module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(registry_module, "register_gate_kernel", lambda *args: None)
        return make_composed_fixture(tmp_path_factory.mktemp("holdout-separation"))


def _rows(spec, resource):
    return spec["resources"][resource]["target_references"]


def _activation_error(spec):
    try:
        validate_transport_activation(spec)
    except ValueError as error:
        return str(error)
    return None


def _separation_gaps(message):
    if message is None:
        return []
    return [
        gap.strip()
        for gap in message.removeprefix("Transport spec is not activated: ")
        .removesuffix(".")
        .split("; ")
        if gap.strip().startswith(SEPARATION)
    ]


def test_toy_composes_with_its_holdout(toy):
    holdout = _rows(toy.spec, "holdout_references")
    assert [(row["entity"], row["measure"]) for row in holdout] == [
        ("person", "receives_main")
    ]
    assert len(compose_transport_graph(toy.spec, toy.config).nodes) == 27


@pytest.mark.parametrize(
    ("resource", "entity"),
    [
        ("target_references", "person"),
        ("target_references", "household"),
        ("precal_references", "person"),
        ("precal_references", "household"),
        ("mass_references", "person"),
        ("mass_references", "household"),
    ],
)
def test_row_measuring_a_holdout_refuses_naming_both_rows(toy, resource, entity):
    """The triage's reproductions, plus pre-calibration and mass variants."""

    spec = copy.deepcopy(toy.spec)
    _rows(spec, resource).append(
        reference_row("toy_leak", entity=entity, measure="receives_main")
    )
    with pytest.raises(ValueError) as refused:
        compose_transport_graph(spec, toy.config)
    assert _separation_gaps(str(refused.value)) == [
        f"{SEPARATION}: {resource}.toy_leak ({entity}, receives_main) measures "
        "the concept of holdout_references.toy_holdout_receipts "
        "(person, receives_main)"
    ]


def _family_stage(spec):
    binding = next(
        row
        for row in spec["resources"]["axiom_rules_bindings"]["bindings"]
        if row["id"] == "family_housing"
    )
    assert binding["entity"] == "family"
    assert "toy_family_weekly_amount" in PROGRAMS["family_housing"]["outputs"]
    spec["resources"]["precalibration_stages"] = {
        "schema_version": 1,
        "stages": [
            {
                "id": "toy.precal.family_housing",
                "rules_binding": "family_housing",
                "rulespec_path": binding["rulespec_path"],
                "outputs": [
                    {
                        "entity": "family",
                        "column": "toy_family_weekly_amount",
                        "purpose": "calibration_measure",
                    }
                ],
                "citation": "Synthetic pre-calibration method card.",
            }
        ],
    }
    return spec


@pytest.mark.parametrize("holdout_entity", ["family", "person", "household"])
def test_stage_output_measuring_a_holdout_refuses_on_any_entity(toy, holdout_entity):
    spec = _family_stage(copy.deepcopy(toy.spec))
    assert set(compose_module._precalibration_stages(spec)) == {"family_housing"}
    holdout = _rows(spec, "holdout_references")[0]
    holdout.update(entity=holdout_entity, measure="toy_family_weekly_amount")
    with pytest.raises(ValueError) as refused:
        compose_module._precalibration_stages(spec)
    assert str(refused.value) == (
        "precalibration_stages output is a holdout measure: stage "
        "'toy.precal.family_housing' output (family, toy_family_weekly_amount) "
        "measures the concept of holdout_references.toy_holdout_receipts "
        f"({holdout_entity}, toy_family_weekly_amount)."
    )


def _packaged_reference_documents(country):
    spec = load_transport_spec(country)
    return spec, [
        (name, document)
        for name, document in sorted(spec["resources"].items())
        if isinstance(document, dict) and "target_references" in document
    ]


def test_packaged_country_list_is_complete():
    root = files("microcosm.build")
    packaged = sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir()
        and any(child.name.endswith("references.json") for child in entry.iterdir())
    )
    assert packaged == list(PACKAGED_COUNTRIES)


@pytest.mark.parametrize("country", PACKAGED_COUNTRIES)
def test_packaged_reference_documents_pass_the_guard(country):
    """The triage's scan, over every packaged reference document."""

    spec, documents = _packaged_reference_documents(country)
    assert documents
    assert list(compose_module._holdout_separation_gaps(documents)) == []
    assert SEPARATION not in (_activation_error(spec) or "")
    declares = "holdout_references" in spec["resources"]
    assert declares == (country in {"be", "nz"})
    if declares:
        holdout = {row["measure"] for row in _rows(spec, "holdout_references")}
        others = {
            row["measure"]
            for name, document in documents
            if name != "holdout_references"
            for row in document["target_references"]
        }
        # NZ v1 lifted its v0 permanent AS holdout (empty holdout_references),
        # while BE retains its permanent holdout rows.
        if country == "be":
            assert holdout
        assert not holdout & others


@pytest.mark.parametrize("country", PACKAGED_COUNTRIES)
def test_packaged_activation_outcome_is_unchanged(country, monkeypatch):
    """The guard preserves each packaged spec's expected activation outcome.

    ``validate_transport_activation`` includes any guard gaps in its refusal.
    Each country succeeds or gives the same refusal with the guard patched out.
    """

    spec, _ = _packaged_reference_documents(country)
    guarded = _activation_error(spec)
    if country in {"be", "nz"}:
        assert guarded is None
    else:
        assert guarded is not None
        assert "axiom_rules_bindings.json" in guarded
    monkeypatch.setattr(
        compose_module, "_holdout_separation_gaps", lambda documents: iter(())
    )
    assert _activation_error(spec) == guarded
    assert _separation_gaps(guarded) == []


def test_canada_activation_refuses_on_its_parked_calibration_rows():
    """Canada's package loads, and the TRANSPORT preflight refuses it.

    ``load_transport_spec("ca")`` succeeds. ``validate_transport_activation``
    refuses, naming each parked calibration row, with no holdout-separation
    gap.
    """

    spec = load_transport_spec("ca")
    with pytest.raises(
        ValueError,
        match=(
            r"^Transport spec is not activated: .*"
            r"placeholder reference target_references\.ca22_"
        ),
    ) as refused:
        validate_transport_activation(spec)
    message = str(refused.value)
    gaps = (
        message.removeprefix("Transport spec is not activated: ")
        .removesuffix(".")
        .split("; ")
    )
    assert [gap for gap in gaps if gap.startswith("placeholder reference ")] == [
        f"placeholder reference target_references.{row['name']}"
        for row in _rows(spec, "target_references")
    ]
    assert _separation_gaps(message) == []


@pytest.mark.parametrize("country", PACKAGED_COUNTRIES)
def test_packaged_precalibration_stages_pass_the_stage_guard(country):
    """Each country's real stages pass the measure-keyed stage guard.

    Call ``_precalibration_stages`` directly to exercise the stage guard for
    every country. NZ is the one packaged spec with both stages and holdouts.
    """

    stages = compose_module._precalibration_stages(load_transport_spec(country))
    expected = {
        "accommodation_supplement",
        "income_tax_schedule_1",
        "main_benefits_rates",
        "nz_super",
        "family_tax_credits_best_start",
        "family_tax_credits",
        "individual_credits",
        "winter_energy_payment",
    }
    assert set(stages) == (expected if country == "nz" else set())


def test_nz_stage_output_on_a_holdout_measure_refuses_across_entities():
    """The control: an NZ ``person`` stage output against a ``family`` holdout.

    An entity-keyed stage guard lets this input through. Since NZ v1 lifted
    its v0 permanent AS holdout, plant a synthetic ``family`` holdout row on
    the NZ spec to exercise the cross-entity stage guard on NZ's real stages.
    """

    spec = copy.deepcopy(load_transport_spec("nz"))
    holdout = reference_row(
        "synthetic_nz_family_holdout",
        entity="family",
        measure="jobseeker_support_annual_gross",
    )
    _rows(spec, "holdout_references").append(holdout)
    with pytest.raises(ValueError) as refused:
        compose_module._precalibration_stages(spec)
    assert str(refused.value).startswith(
        "precalibration_stages output is a holdout measure: "
    )
    assert "(person, jobseeker_support_annual_gross)" in str(refused.value)
    assert f"holdout_references.{holdout['name']} (family, " in str(refused.value)


@pytest.mark.parametrize("measure", [["receives_main"], {"a": 1}], ids=["list", "dict"])
@pytest.mark.parametrize("resource", ["target_references", "precal_references"])
def test_non_text_measure_keeps_activation_outcome(toy, monkeypatch, resource, measure):
    """A list or dict ``measure`` raises no ``TypeError`` from the guard.

    On a non-holdout row the guard skips the row; activation's outcome
    equals its outcome without the guard. ``_activation_error`` catches only
    ``ValueError``, so a ``TypeError`` fails the test. A malformed holdout
    row is a gap of its own; ``test_activation_reports_a_malformed_holdout_row``
    covers it.
    """

    spec = copy.deepcopy(toy.spec)
    row = reference_row("toy_odd", entity="household", measure="receives_main")
    row["measure"] = copy.deepcopy(measure)
    _rows(spec, resource).append(row)
    guarded = _activation_error(spec)
    monkeypatch.setattr(
        compose_module, "_holdout_separation_gaps", lambda documents: iter(())
    )
    assert _activation_error(spec) == guarded
    assert _separation_gaps(guarded) == []


_FAMILY_AMOUNT = "toy_family_weekly_amount"
_ODD_CASES = ("list measure", "dict measure", "no measure", "no entity", "not a row")


def _odd_holdout(case, measure=_FAMILY_AMOUNT):
    """A malformed holdout row, as each case writes it."""

    if case == "not a row":
        return "toy_odd"
    row = reference_row("toy_odd", entity="household", measure=measure)
    if case == "list measure":
        row["measure"] = [measure]
    elif case == "dict measure":
        row["measure"] = {"a": 1}
    elif case == "no measure":
        del row["measure"]
    else:
        del row["entity"]
    return row


def _malformed_gap(name="toy_odd", index=1):
    return (
        f"{SEPARATION}: holdout_references.target_references[{index}] ({name}) "
        "is not an object with a text measure"
    )


@pytest.mark.parametrize("case", _ODD_CASES)
def test_stage_guard_reads_a_malformed_holdout_row_as_activation_does(toy, case):
    """The stage guard raised ``TypeError`` or ``KeyError`` on each of these.

    It now skips a row activation's guard reports, and still holds out a
    row with no entity.
    """

    spec = _family_stage(copy.deepcopy(toy.spec))
    _rows(spec, "holdout_references").append(_odd_holdout(case))
    if case != "no entity":
        assert set(compose_module._precalibration_stages(spec)) == {"family_housing"}
        return
    with pytest.raises(ValueError) as refused:
        compose_module._precalibration_stages(spec)
    assert str(refused.value) == (
        "precalibration_stages output is a holdout measure: stage "
        "'toy.precal.family_housing' output (family, toy_family_weekly_amount) "
        "measures the concept of holdout_references.toy_odd "
        "(?, toy_family_weekly_amount)."
    )


@pytest.mark.parametrize("case", _ODD_CASES)
def test_activation_reports_a_malformed_holdout_row(toy, case):
    """Activation's guard skipped each of these rows without a word."""

    spec = copy.deepcopy(toy.spec)
    _rows(spec, "holdout_references").append(_odd_holdout(case))
    views = [("holdout_references", spec["resources"]["holdout_references"])]
    gaps = list(compose_module._holdout_separation_gaps(views))
    if case == "no entity":
        # A text measure holds out with or without an entity, and no other
        # row measures it.
        assert gaps == []
        assert _activation_error(spec) is None
        return
    if case == "not a row":
        assert gaps == [_malformed_gap("?")]
        # Activation's row check refuses it before the guard runs.
        with pytest.raises(TypeError, match="holdout_references reference must be"):
            validate_transport_activation(spec)
        return
    assert gaps == [_malformed_gap()]
    assert _separation_gaps(_activation_error(spec)) == [_malformed_gap()]


def test_guard_names_a_malformed_holdout_row_once_across_views():
    """The guard names a malformed row once, however many views carry it."""

    document = {"target_references": [_odd_holdout("list measure")]}
    views = [("holdout_references", document)] * 2
    gaps = list(compose_module._holdout_separation_gaps(views))
    assert gaps == [_malformed_gap(index=0)]


_HELD = ("held_a", "held_b", "held_c")
_ODD_VALUES = (None, "", 7, ["held_a"], {"held_a": 1})
_MISSING = object()
_MALFORMED_GAP = re.compile(
    rf"{SEPARATION}: holdout_references\.target_references\[(\d+)\] \(.*\) "
    "is not an object with a text measure"
)


def _holds(row):
    """The oracle: an object whose measure is text holds that measure out."""

    return isinstance(row, dict) and row.get("measure") in _HELD


@st.composite
def _holdout_rows(draw):
    """Holdout rows on the measures ``_HELD``, well formed or not."""

    rows = []
    for index in range(draw(st.integers(0, 4))):
        if draw(st.integers(0, 3)) == 0:
            rows.append(draw(st.sampled_from(("toy_odd", 7, None, ["held_a"]))))
            continue
        row = reference_row(f"toy_held_{index}", entity="person", measure="held_a")
        for key, values in (("measure", _HELD), ("entity", _ENTITIES)):
            value = draw(st.sampled_from((*values, *_ODD_VALUES, _MISSING)))
            if value is _MISSING:
                del row[key]
            else:
                row[key] = value
        rows.append(row)
    return rows


def _stage_holds_out(spec, measure):
    """Whether the stage guard refuses a stage output named ``measure``."""

    stage = spec["resources"]["precalibration_stages"]["stages"][0]
    stage["derived_outputs"] = [
        {"entity": "family", "column": measure, "purpose": "calibration_measure"}
    ]
    try:
        compose_module._precalibration_stages(spec)
    except ValueError as error:
        assert str(error).startswith(
            "precalibration_stages output is a holdout measure: "
        )
        return True
    return False


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@example(rows=[_odd_holdout("list measure", "held_a")])
@example(rows=[_odd_holdout("dict measure", "held_a")])
@example(rows=[_odd_holdout("no measure", "held_a")])
@example(rows=[_odd_holdout("no entity", "held_a")])
@example(rows=[_odd_holdout("not a row", "held_a")])
@given(rows=_holdout_rows())
def test_i5_both_guards_hold_out_the_same_measures(toy, rows):
    spec = _family_stage(copy.deepcopy(toy.spec))
    spec["resources"]["holdout_references"]["target_references"] = rows
    malformed = [index for index, row in enumerate(rows) if not _holds(row)]
    for measure in _HELD:
        probe = reference_row("toy_probe", entity="person", measure=measure)
        views = [
            ("holdout_references", {"target_references": rows}),
            ("target_references", {"target_references": [probe]}),
        ]
        gaps = list(compose_module._holdout_separation_gaps(views))
        reported = [_MALFORMED_GAP.fullmatch(gap) for gap in gaps]
        assert sorted(int(m.group(1)) for m in reported if m) == malformed
        leaks = [gap for gap, m in zip(gaps, reported, strict=True) if not m]
        assert all(
            gap.startswith(f"{SEPARATION}: target_references.toy_probe ")
            for gap in leaks
        )
        held = [row for row in rows if _holds(row) and row["measure"] == measure]
        assert len(leaks) == len(held)
        assert _stage_holds_out(spec, measure) == bool(held)


def _leak_gap(resource, name="toy_leak", entity="household"):
    return [
        f"{SEPARATION}: {resource}.{name} ({entity}, receives_main) measures "
        "the concept of holdout_references.toy_holdout_receipts "
        "(person, receives_main)"
    ]


def test_unselected_mass_document_joins_the_guard(toy):
    """With no node selecting ``mass_references``, its rows still count."""

    spec = copy.deepcopy(toy.spec)
    params = spec["resources"]["transport_graph"]["nodes"][0]["params"]
    del params["mass_reference"], params["mass_reference_sha256"]
    _rows(spec, "mass_references").append(
        reference_row("toy_leak", entity="household", measure="receives_main")
    )
    assert _separation_gaps(_activation_error(spec)) == _leak_gap("mass_references")


def test_parked_holdout_still_guards(toy):
    """A ``pending`` holdout, exempted as activation asks, still holds out."""

    spec = copy.deepcopy(toy.spec)
    holdout = _rows(spec, "holdout_references")[0]
    holdout["metadata"]["activation_status"] = "pending"
    spec["resources"]["reference_selection"] = {
        "schema_version": 1,
        "resources": {
            "holdout_references": {
                "exempt": [
                    {
                        "name": holdout["name"],
                        "activation_status": "pending",
                        "reason": "Awaiting producer.",
                    }
                ]
            }
        },
    }
    assert _activation_error(spec) is None
    _rows(spec, "target_references").append(
        reference_row("toy_leak", entity="household", measure="receives_main")
    )
    assert _separation_gaps(_activation_error(spec)) == _leak_gap("target_references")


def test_profile_selected_views_reach_the_guard(toy, monkeypatch):
    """A selected view's rows reach the guard.

    No real reference profile can do this today: ``resolve_reference_profiles``
    keeps the base rows by name and its transformations never write
    ``measure``, so every measure a view holds already sits in the default
    view. This test pins one thing: views selected with a scenario's knobs
    reach the guard. It patches ``transport_resource`` so a selected view
    carries a row on the holdout's measure.
    """

    spec = copy.deepcopy(toy.spec)
    reader = {
        "id": "reader-case",
        "kernel": "targets.compile@1",
        "population": "open",
        "params": {
            "country": "xx",
            "references": {"resource": "target_references", "encoding": "json"},
            "references_sha256": {
                "resource": "target_references",
                "encoding": "sha256",
            },
        },
    }
    spec["resources"]["scenarios"]["scenarios"] = [
        {"id": "case", "tier": "calibration", "knobs": {}, "nodes": [reader]}
    ]
    spec["resources"]["entitlement_graph"] = {
        "schema_version": 1,
        "nodes": [],
        "variant_nodes": [],
        "scenario_gap": "gap-{scenario}",
        "variant_gap": "gap-{variant}",
    }
    assert _activation_error(spec) is None
    original = compose_module.transport_resource
    selected = []

    def with_view_leak(spec, name, *, profile_selection=None):
        document = original(spec, name, profile_selection=profile_selection)
        if profile_selection is None or compose_module._stem(name) != (
            "target_references"
        ):
            return document
        selected.append(name)
        leak = reference_row(
            "toy_view_leak", entity="household", measure="receives_main"
        )
        return {
            **document,
            "target_references": [*document["target_references"], leak],
        }

    monkeypatch.setattr(compose_module, "transport_resource", with_view_leak)
    assert _separation_gaps(_activation_error(spec)) == _leak_gap(
        "target_references", "toy_view_leak"
    )
    assert selected


def test_specs_without_holdout_references_keep_row_level_holdouts(toy):
    """The UK's rotated folds and the US's district blocks stay allowed.

    Neither country declares ``holdout_references``; each holds out rows of
    measures it calibrates elsewhere. A fold document under any other name,
    and an empty ``holdout_references``, leave every row free.
    """

    spec = copy.deepcopy(toy.spec)
    calibration = _rows(spec, "target_references")
    calibration.append(
        reference_row("toy_main_calibrated", entity="person", measure="receives_main")
    )
    rows = [
        reference_row(f"toy_fold_{index}", entity="person", measure="receives_main")
        for index in range(5)
    ]
    folds = rotated_folds(len(rows), n_folds=2)
    held = [rows[int(index)] for index in folds[0]]
    assert len(held) == 3
    spec["resources"]["holdout_fold_references"] = {
        **spec["resources"]["holdout_references"],
        "target_references": held,
    }
    spec["resources"]["holdout_references"]["target_references"] = []
    assert _separation_gaps(_activation_error(spec)) == []
    assert len(compose_transport_graph(spec, toy.config).nodes) == 27
    # The same rows under the declared name refuse.
    spec["resources"]["holdout_references"]["target_references"] = held
    assert len(_separation_gaps(_activation_error(spec))) == len(held)


_MEASURES = ("receives_main", "age", "person_count", "rent")
_ENTITIES = ("person", "household", "family")
_RESOURCES = (
    "target_references",
    "precal_references",
    "mass_references",
    "holdout_references",
)


@st.composite
def _documents(draw, resources=_RESOURCES):
    documents = {}
    index = 0
    for resource in resources:
        rows = []
        for _ in range(draw(st.integers(0, 3))):
            rows.append(
                reference_row(
                    f"toy_row_{index}",
                    entity=draw(st.sampled_from(_ENTITIES)),
                    measure=draw(st.sampled_from(_MEASURES)),
                )
            )
            index += 1
        documents[resource] = rows
    return documents


def _expected_gaps(documents):
    """An independent oracle: every (other row, holdout row) measure pair."""

    return sorted(
        (resource, row["name"], holdout["name"])
        for resource, rows in documents.items()
        if resource != "holdout_references"
        for row in rows
        for holdout in documents["holdout_references"]
        if row["measure"] == holdout["measure"]
    )


_GAP = re.compile(
    rf"{SEPARATION}: (\w+)\.(\w+) \(\w+, \w+\) measures the concept of "
    r"holdout_references\.(\w+) \(\w+, \w+\)"
)


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@example(
    documents={
        "target_references": [
            reference_row("toy_row_0", entity="household", measure="receives_main")
        ],
        "precal_references": [],
        "mass_references": [],
        "holdout_references": [
            reference_row("toy_row_1", entity="person", measure="receives_main")
        ],
    }
)
@given(documents=_documents())
def test_activation_refuses_exactly_on_a_shared_measure(toy, documents):
    spec = copy.deepcopy(toy.spec)
    for resource, rows in documents.items():
        spec["resources"][resource]["target_references"] = rows
    gaps = _separation_gaps(_activation_error(spec))
    found = sorted(_GAP.fullmatch(gap).groups() for gap in gaps)
    assert found == _expected_gaps(documents)


def _be_documents():
    spec = load_transport_spec("be")
    return {
        reference_set: copy.deepcopy(spec["resources"][resource])
        for reference_set, resource in BE_SETS.items()
    }


def _belgian_measures(documents):
    return sorted(
        {
            measure
            for kind, measure in _be_test_module()._separation_violations(documents)
            if kind == "holdout_measure"
        }
    )


_GAP_MEASURE = re.compile(rf"{SEPARATION}: \S+ \(\w+, (\w+)\) measures ")


def _guard_measures(documents):
    views = [(BE_SETS[name], document) for name, document in documents.items()]
    return sorted(
        {
            _GAP_MEASURE.match(gap).group(1)
            for gap in compose_module._holdout_separation_gaps(views)
        }
    )


def test_belgium_helper_and_guard_agree_on_packaged_documents():
    documents = _be_documents()
    assert all(documents[name]["target_references"] for name in BE_SETS)
    assert _belgian_measures(documents) == _guard_measures(documents) == []
    assert _be_test_module()._separation_violations(documents) == []


@settings(max_examples=60, deadline=None)
@given(documents=_documents(tuple(BE_SETS.values())))
def test_belgium_helper_and_guard_agree_on_generated_documents(documents):
    """Generated rows reuse one packaged BE row for every field but the key."""

    packaged = _be_documents()
    template = packaged["calibration"]["target_references"][0]
    generated = {}
    for reference_set, resource in BE_SETS.items():
        rows = []
        for row in documents[resource]:
            built = copy.deepcopy(template)
            built.update(name=row["name"], entity=row["entity"], measure=row["measure"])
            built["metadata"]["reference_set"] = reference_set
            rows.append(built)
        generated[reference_set] = {
            **packaged[reference_set],
            "target_references": rows,
        }
    assert _belgian_measures(generated) == _guard_measures(generated)


def test_belgium_helper_is_measure_keyed():
    """Pin the premise: Belgium's helper keys holdout separation on the measure."""

    source = _BE_TEST.read_text()
    assert 'measures.setdefault(row["measure"], set()).add(reference_set)' in source
