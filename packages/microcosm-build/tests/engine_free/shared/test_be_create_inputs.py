"""Belgium's CREATE inputs: the destination mass row and the donor pin.

Belgium's diagnostic family-benefit graph selects both files. Max adopted the mass
row's series and year and the gate's 0.025 mass-change limit under d1902
(METHOD-CARD-BE row BE-MC11).

The CREATE test runs ``transport.create@1`` itself on the synthetic donor, with
Belgium's mass row and a fixture of two of the pinned artifact's FPB T07
facts, so a later change to CREATE's own mass conditions reaches this file. The
feed test needs ``BE_CHRONICLE_ARTIFACT``, as the other Belgian feed audits do.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import shutil
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.ledger_targets import (
    LedgerFactIndex,
    fact_matches_selector,
    reference_fact_selectors,
)
from microcosm.build.reference_profiles import REFERENCE_DOCUMENT_KEYS
from microcosm.build.spec_engine import load_yaml12
from microcosm.build.transport.compose import (
    load_transport_spec,
    reference_profile_views,
    transport_resource,
    validate_transport_activation,
)
from microcosm.build.transport.population_kernels import TRANSPORT_CREATE
from microcosm.build.transport.target_kernels import (
    compile_target_surface,
    parse_reference_document,
)
from microcosm.graph import KernelContext
from test_support.microcosm_build.transport_graph import canonical_text
from test_support.microcosm_build.transport_population import (
    create_node,
    direct_population,
    write_population_sources,
)
from test_support.paths import paths_for
from tools import generate_be_target_references as generator

_PACKAGE = paths_for("microcosm-build").package
_BE = _PACKAGE / "src/microcosm/build/be"
_FIXTURE = _PACKAGE / "tests/fixtures/be_fpb_t07_total_population_2025_2026.jsonl"
_DEMOGRAPHY_FIXTURE = (
    _PACKAGE / "tests/fixtures/be_statbel_nuts1_age_sex_population_2025.jsonl.gz"
)
_NAME = "fpb_national_population_annual_average_2025"
_KEY_2025 = "ledger.aggregate_fact.v2:15de741846e5680835bafd2c"
_KEY_2026 = "ledger.aggregate_fact.v2:c2050b1163ff8bbd91a78d6a"
_RECORD_SET = (
    "fpb.economic_outlook_2026_2031.cy{year}.labour_market.levels.total_population"
)
_MASS_2025 = 11850400.0
_INPUTS = ("mass_references.json", "transport_inputs.json", "donor_profile.json")

MASS_DOCUMENT = {
    "country": "be",
    "reference_set": "mass",
    "description": (
        "CREATE scales design weights to the Federal Planning Bureau's 2025 "
        "annual-average population of Belgium (June 2026 Economic Outlook annex, "
        "table T07), used unaged as the 2025 destination mass. This unfiltered "
        "person count supplies mass, not a calibration row. METHOD-CARD-BE row "
        "BE-MC11 adopts the series and the year (ruled by Max 2026-11-28, d1902), "
        "with a 0.025 limit on the weights audit's mass change, which Belgium's "
        "gates declare with its graph."
    ),
    "target_references": [
        {
            "name": _NAME,
            "ledger_selector": {
                "source_name": "fpb_economic_outlook",
                "source_measure_id": "level_thousand",
                "source_concept": "fpb.economic_outlook_2026_2031.t07.total_population",
                "entity_name": "person",
                "period_type": "calendar_year",
                "period_value": 2025,
                "geography_level": "country",
                "geography_id": "BE",
                "geography_vintage": "current",
                "record_set_id": _RECORD_SET.format(year=2025),
                "dimensions": [],
                "aggregate_fact_key": _KEY_2025,
            },
            "entity": "person",
            "measure": "people",
            "period": 2025,
            "family": "demography",
            "assertion_policy": "observed_only",
            "metadata": {
                "contract_target_id": "national_population",
                "activation_status": "active",
                "criticality": "release_blocking",
                "measure_kind": "prepared_column",
                "publisher": "Federal Planning Bureau",
                "target_role": "pre_calibration",
                "reference_set": "mass",
                "method_card_row": "BE-MC11",
                "method_card_status": "adopted_d1902",
                "fact_aggregation": "time_mean",
                "ageing": (
                    "none: FPB's 2025 annual average is used unaged as the 2025 "
                    "destination mass"
                ),
                "source_snapshot": (
                    "2025 annual average; the annex states it in thousands (En "
                    "milliers (moyennes annuelles)) and Chronicle scales it to persons"
                ),
            },
            "hierarchy": {
                "provider": {"id": "fpb", "label": "Federal Planning Bureau"},
                "category": {
                    "id": "demography",
                    "label": "Demography",
                    "provider_id": "fpb",
                },
                "target_label": "Belgium annual-average population, 2025 (FPB)",
            },
            "period_match_policy": "exact",
        }
    ],
}


def _document(name):
    return json.loads((_BE / name).read_text())


def _node_view(document):
    """The trimmed document compose hands a node for a whole-file selection."""
    return {
        key: value for key, value in document.items() if key in REFERENCE_DOCUMENT_KEYS
    }


def _parsed_references(name):
    return parse_reference_document(_node_view(_document(name)), country="be")


def _sources(tmp_path, facts=None):
    """The synthetic donor, with the fixture (or edited facts) as the facts."""
    sources = write_population_sources(tmp_path / "sources")
    if facts is None:
        shutil.copyfile(_FIXTURE, sources.facts)
    else:
        sources.facts.write_text("".join(json.dumps(fact) + "\n" for fact in facts))
    return sources


def _run_create(tmp_path, document=None, facts=None, sources=None):
    """Run transport.create@1 with Belgium's mass row on the synthetic donor.

    With no document, the node gets the packaged file as compose would give
    it: the trimmed view and the digest of the file's own bytes.
    """
    if document is None:
        raw = (_BE / "mass_references.json").read_bytes()
        document = json.loads(raw)
    else:
        raw = json.dumps(document, indent=2).encode() + b"\n"
    sources = _sources(tmp_path, facts) if sources is None else sources
    node = create_node(sources)
    node = replace(
        node,
        params={
            **node.params,
            "country": "be",
            "mass_reference": canonical_text(_node_view(document)),
            "mass_reference_sha256": hashlib.sha256(raw).hexdigest(),
        },
    )
    context = KernelContext(
        node=node,
        tables={},
        weights={},
        strata=pd.Series([], dtype=object),
        params=node.params,
        rng=np.random.default_rng(0),
        sources={"donor": sources.donor, "facts": sources.facts},
    )
    return TRANSPORT_CREATE.run(context)


def _fixture_facts():
    return [json.loads(line) for line in _FIXTURE.read_text().splitlines()]


def _with_2026_key(document, *, policy):
    document = copy.deepcopy(document)
    row = document["target_references"][0]
    row["ledger_selector"].update(
        period_value=2026,
        record_set_id=_RECORD_SET.format(year=2026),
        aggregate_fact_key=_KEY_2026,
    )
    row["period"] = 2026
    row["assertion_policy"] = policy
    return document


def test_mass_document_is_the_declared_fpb_2025_row():
    raw = (_BE / "mass_references.json").read_bytes()
    assert json.loads(raw) == MASS_DOCUMENT
    # The file's bytes, line endings included, are exactly its own
    # serialization: CREATE's node key carries the digest of these bytes, so a
    # formatting-only edit would re-key CREATE.
    assert raw == json.dumps(MASS_DOCUMENT, indent=2).encode() + b"\n"


def test_fixture_is_the_recorded_pair_of_artifact_lines():
    provenance = json.loads(
        _FIXTURE.with_name(_FIXTURE.name + ".provenance.json").read_text()
    )
    raw = _FIXTURE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == provenance["output_sha256"]
    lines = raw.splitlines()
    assert [hashlib.sha256(line).hexdigest() for line in lines] == [
        entry["sha256"] for entry in provenance["lines"]
    ]
    facts = _fixture_facts()
    assert [
        (
            fact["period"]["value"],
            fact["assertion"],
            fact["value"],
            fact["aggregate_fact_key"],
        )
        for fact in facts
    ] == [
        (2025, "observation", 11850400, _KEY_2025),
        (2026, "source_projection", 11896000, _KEY_2026),
    ]
    assert {fact["observed_measure"]["unit"] for fact in facts} == {"count"}


def test_create_scales_design_weights_to_the_fpb_2025_mass(tmp_path):
    sources = _sources(tmp_path)
    result = _run_create(tmp_path, sources=sources)
    assert result.receipt["mass_reference"] == _NAME
    assert result.receipt["destination_mass"] == _MASS_2025
    assert result.frame.resolve_weights("person").values.sum() == pytest.approx(
        _MASS_2025, rel=1e-9
    )
    # One factor scales every design weight: the shared oracle scales the
    # donor's weights to the fixture's first fact, FPB 2025.
    expected, _ = direct_population(sources)
    np.testing.assert_array_equal(
        result.frame.weights_for("household").values,
        expected.weights_for("household").values,
    )


def test_create_reads_the_2026_projection_only_under_allow_source_projection(
    tmp_path,
):
    # The 2026 fact is in the fixture, so the refusal below comes from the
    # assertion policy, not from a missing fact.
    allowed = _with_2026_key(MASS_DOCUMENT, policy="allow_source_projection")
    assert (
        _run_create(tmp_path / "allowed", allowed).receipt["destination_mass"]
        == 11896000.0
    )
    observed = _with_2026_key(MASS_DOCUMENT, policy="observed_only")
    with pytest.raises(
        ValueError, match="did not match a Ledger fact at exact target period 2026"
    ):
        _run_create(tmp_path / "observed", observed)


def _household_selector(document):
    row = document["target_references"][0]
    row["entity"] = "household"
    row["ledger_selector"]["entity_name"] = "household"


def _filtered(document):
    document["target_references"][0]["filter"] = (
        "population_region_be1_male_age_0_17_indicator"
    )


def _extra_rows(count):
    def mutate(document):
        for index in range(count):
            extra = copy.deepcopy(document["target_references"][0])
            extra["name"] = f"{_NAME}_extra_{index}"
            document["target_references"].append(extra)

    return mutate


def _row_period_2026(document):
    document["target_references"][0]["period"] = 2026


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        # The selector names a household fact, which the fixture lacks, so the
        # Ledger refuses before CREATE sees a row.
        pytest.param(
            _household_selector,
            "did not match a Ledger fact",
            id="household_selector",
        ),
        pytest.param(_filtered, "unfiltered person count fact", id="filter"),
        pytest.param(
            _extra_rows(1),
            "exactly one destination population reference",
            id="two_rows",
        ),
        pytest.param(
            _extra_rows(2),
            "exactly one destination population reference",
            id="three_rows",
        ),
        pytest.param(_row_period_2026, "exact target period 2026", id="period_2026"),
    ],
)
def test_create_refuses_a_mass_row_that_is_not_one_unfiltered_person_count(
    tmp_path, mutate, message
):
    document = copy.deepcopy(MASS_DOCUMENT)
    mutate(document)
    with pytest.raises(ValueError, match=message):
        _run_create(tmp_path, document)


def test_create_refuses_a_household_count_the_ledger_resolves(tmp_path):
    """With a matching household fact, the refusal is CREATE's person check."""
    document = copy.deepcopy(MASS_DOCUMENT)
    _household_selector(document)
    facts = _fixture_facts()
    for fact in facts:
        fact["entity"]["name"] = "household"
    with pytest.raises(ValueError, match="unfiltered person count fact"):
        _run_create(tmp_path, document, facts=facts)


@pytest.mark.parametrize("unit", ["people", "persons", "eur"])
def test_create_refuses_a_fact_whose_unit_is_not_a_count(tmp_path, unit):
    facts = _fixture_facts()
    facts[0]["observed_measure"]["unit"] = unit
    with pytest.raises(ValueError, match="unfiltered person count fact"):
        _run_create(tmp_path, facts=facts)


def test_fpb_ageing_pair_ends_at_the_mass_fact():
    """The pair rolls 2023 counts to the 2025 fact that CREATE's mass row reads."""
    pair = next(
        entry
        for entry in _document("reference_inventory.json")["ageing_pairs"]
        if entry["id"] == "fpb_t07_total_population"
    )
    selector = MASS_DOCUMENT["target_references"][0]["ledger_selector"]
    numerator, denominator = pair["numerator_selector"], pair["denominator_selector"]
    same_series = ("source_name", "source_measure_id", "source_concept", "geography_id")
    for side in (numerator, denominator):
        assert {key: side[key] for key in same_series} == {
            key: selector[key] for key in same_series
        }
    assert numerator["period_value"] == selector["period_value"] == 2025
    assert numerator["aggregate_fact_key"] == selector["aggregate_fact_key"]
    assert denominator["period_value"] == 2023
    assert denominator["aggregate_fact_key"] != selector["aggregate_fact_key"]


def test_transport_inputs_donor_is_the_source_stage_pin():
    donor = _document("transport_inputs.json")["donor"]
    pinned = _document("source_stages.json")["stages"][0]["artifacts"][0]
    assert set(donor) == set(pinned)
    for key in sorted(set(pinned) - {"integrity_note"}):
        # Type too: 2594251268.0 equals 2594251268, but the donor reader wants an int.
        assert donor[key] == pinned[key], key
        assert type(donor[key]) is type(pinned[key]), key
    # CREATE and the donor receipt read these four values.
    assert donor["sha256"] == (
        "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864"
    )
    assert donor["size_bytes"] == 2594251268
    assert "source_stages.json" in donor["integrity_note"]


def test_create_selects_the_adopted_be_mc8_donor_profile():
    spec = load_transport_spec(_BE)
    (create,) = (
        node
        for node in transport_resource(spec, "transport_graph")["nodes"]
        if node["id"] == "be.create"
    )
    assert create["params"]["donor_profile"] == {
        "resource": "donor_profile",
        "path": [],
        "encoding": "json",
    }
    pinned = _document("source_stages.json")["stages"][0]["artifacts"][0]
    assert transport_resource(spec, "donor_profile") == {
        "format": "microcosm.donor-profile/1",
        "profile": "populace-us-cps-asec",
        "version": 2,
        "donor_sha256": pinned["sha256"],
        "choices": {
            "assisted_renter_tenure": "rented_public_authority",
            # BE-MC8 allows read_false for the earlier donor 48b9d479 only.
            "blank_full_time_study": "refuse",
            "housing_cost_contradicting_tenure": "tenure_wins",
            "school_enrollment_college": "tertiary",
            "school_enrollment_high_school": "upper_secondary",
            "school_enrollment_under_16": "assumed_universal_schooling",
        },
    }


@pytest.mark.parametrize("filename", _INPUTS)
def test_activation_requires_each_selected_create_input(filename):
    spec = load_transport_spec(_BE)
    assert validate_transport_activation(spec) is None

    del spec["resources"][Path(filename).stem]
    with pytest.raises(ValueError) as missing:
        validate_transport_activation(spec)
    assert str(missing.value) == f"Transport spec is missing resource {filename}."


# The rows whose ageing numerator is FPB's 2025 population, the mass fact too.
_POPULATION_AGED = {
    *(
        f"statbel_a1_standin_declarations__{band}"
        for band in (
            "under_10k",
            "10k_20k",
            "20k_30k",
            "30k_40k",
            "40k_50k",
            "50k_75k",
            "75k_100k",
            "100k_plus",
        )
    ),
    "statbel_b4_declarations__joint",
    "statbel_b4_declarations__individual",
}


@pytest.mark.parametrize(
    ("name", "aged"),
    [
        ("diagnostic_references.json", set()),
        ("holdout_references.json", set()),
        ("precal_references.json", set()),
        ("target_references.json", _POPULATION_AGED),
    ],
)
def test_other_belgian_rows_read_the_mass_fact_only_to_age_a_count(name, aged):
    """Only ten parked rows read the mass fact, each as its ageing numerator.

    The Ledger resolves a row first by its identifiers (``ledger_fact_key``,
    ``ledger_source_record_id``) against every key it indexes for a fact, and
    otherwise by its selectors. The packaged mass row selects the fixture's
    2025 fact. Ten parked rows also select it: eight A.1 rows and two B.4 rows
    roll a 2023 count to 2025 by FPB's 2025 population over its 2023 one. No
    identifier, base selector or denominator reaches it, and no row outside
    those ten does.

    Nodes receive compose's view of a file, in which a reference profile can
    rewrite a row's operation and operands, so the check covers the file, the
    default view and every scenario's view.
    """
    mass_fact = _fixture_facts()[0]
    index = LedgerFactIndex.build([mass_fact])
    assert index.lookup(_KEY_2025)
    (mass,) = _parsed_references("mass_references.json")
    assert any(
        fact_matches_selector(mass_fact, selector)
        for selector in reference_fact_selectors(mass)
    )
    spec = load_transport_spec(_BE)
    documents = [_document(name), transport_resource(spec, name)]
    profiled = _document("reference_profiles.json").get(
        "reference_resource", "target_references"
    )
    if Path(name).stem == Path(profiled).stem:
        documents.extend(view for view, _, _ in reference_profile_views(spec))
    rows = len(_document(name)["target_references"])
    for document in documents:
        references = parse_reference_document(_node_view(document), country="be")
        assert len(references) == rows > 0
        readers = set()
        for reference in references:
            for identifier in (
                reference.ledger_fact_key,
                reference.ledger_source_record_id,
            ):
                assert not (identifier and index.lookup(identifier)), reference.name
            selectors = reference_fact_selectors(reference)
            matches = [
                position
                for position, selector in enumerate(selectors)
                if fact_matches_selector(mass_fact, selector)
            ]
            if matches:
                # A rolled row's last two selectors are its ratio's numerator
                # and denominator.
                assert reference.value_operation == "rolled_forward_by_ratio"
                assert matches == [len(selectors) - 2], reference.name
                readers.add(reference.name)
        assert readers == aged
    parked = {
        row["name"]
        for row in _document(name)["target_references"]
        if row["metadata"]["activation_status"] != "active"
    }
    assert aged <= parked


@pytest.fixture(scope="module")
def artifact_path():
    path = os.environ.get("BE_CHRONICLE_ARTIFACT")
    if not path:
        pytest.skip("BE_CHRONICLE_ARTIFACT is unset; Belgian feed audit unavailable")
    return Path(path)


def test_support_contract_receipts_match_the_package_files():
    sources = load_yaml12(
        (_BE / "spec/sources.yaml").read_text(encoding="utf-8"),
        source="be/spec/sources.yaml",
    )
    contracts = {
        "be_populace_us_support_contract": "source_stages.json",
        "be_commune_spine_contract": "geography_spine.json",
    }
    rows = {row["id"]: row for row in sources["sources"]}
    assert rows.keys() == contracts.keys()
    for source_id, name in contracts.items():
        raw = (_BE / name).read_bytes()
        assert rows[source_id]["sha256"] == hashlib.sha256(raw).hexdigest(), name
        assert rows[source_id]["byte_size"] == len(raw), name


@pytest.fixture(scope="module")
def demography_fixture_provenance():
    sidecar = _DEMOGRAPHY_FIXTURE.with_name(
        _DEMOGRAPHY_FIXTURE.name + ".provenance.json"
    )
    return json.loads(sidecar.read_text(encoding="utf-8"))


def test_demography_fixture_matches_provenance(demography_fixture_provenance):
    provenance = demography_fixture_provenance
    raw = _DEMOGRAPHY_FIXTURE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == provenance["output_sha256"]
    lines = gzip.decompress(raw).splitlines()
    assert [hashlib.sha256(line).hexdigest() for line in lines] == [
        entry["sha256"] for entry in provenance["lines"]
    ]
    assert [entry["artifact_line"] for entry in provenance["lines"]] == list(
        range(83122, 83140)
    )
    feed = _document("chronicle_feed.json")
    assert provenance["source"]["facts_sha256"] == feed["facts_sha256"]


def test_demography_fixture_contains_pinned_artifact_lines(
    artifact_path, demography_fixture_provenance
):
    numbers = [
        entry["artifact_line"] for entry in demography_fixture_provenance["lines"]
    ]
    with (artifact_path / "consumer_facts.jsonl").open("rb") as facts:
        artifact_lines = b"".join(islice(facts, numbers[0] - 1, numbers[-1]))
    assert gzip.decompress(_DEMOGRAPHY_FIXTURE.read_bytes()) == artifact_lines


def test_feed_mass_row_resolves_to_the_generator_observed_fpb_level(artifact_path):
    # Each fixture line is the artifact's line at the number the provenance
    # file records, in the same order.
    provenance = json.loads(
        _FIXTURE.with_name(_FIXTURE.name + ".provenance.json").read_text()
    )
    numbers = [entry["artifact_line"] for entry in provenance["lines"]]
    # Strictly increasing, so no two entries collapse into one below.
    assert numbers == sorted(set(numbers))
    recorded = dict(
        zip(numbers, _FIXTURE.read_bytes().splitlines(), strict=True),
    )
    found = {}
    with (artifact_path / "consumer_facts.jsonl").open("rb") as facts:
        for number, line in enumerate(facts, start=1):
            if number in recorded:
                found[number] = line.rstrip(b"\n")
    assert found == recorded
    document = _document("mass_references.json")
    _, registry = compile_target_surface(
        artifact_path,
        _node_view(document),
        country="be",
        references_sha256=hashlib.sha256(
            (_BE / "mass_references.json").read_bytes()
        ).hexdigest(),
        feed_pin=_document("chronicle_feed.json"),
    )
    assert len(registry.specs) == 1
    spec = registry.specs[0]
    assert spec.entity == "person" and not spec.filter
    assert spec.metadata["ledger_measure_unit"] == "count"
    assert spec.metadata["ledger_assertion"] == "observation"
    population = generator.AGEING_PAIRS["fpb_t07_total_population"]
    assert spec.value == float(population["operands"][2025]) == _MASS_2025
