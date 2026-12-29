"""What donor profile version 5 must leave alone for New Zealand.

New Zealand reads its donor under profile version 1. Version 5, the two rank-only
US pension concepts and the transport rule ``rank_only`` are for another country's
graph. These tests hold five things: CREATE's output, the two quantile maps'
output, the graph's kernels, the refusal of a rules input bound to either concept,
and the refusal of ``rank_only`` evidence. No test opens a real donor.
"""

from __future__ import annotations

import copy
import json
import re
from hashlib import sha256

import pytest

import test_support.microcosm_build.transport_create_nz_baseline as nz_create_module
import test_support.microcosm_build.transport_nz_maps_baseline as nz_maps_module
from microcosm.build.transport import compose
from microcosm.build.transport.evidence_contract import EvidenceDocument
from microcosm.build.transport.gate_bindings import _support
from microcosm.frame.concept_mapping import ConceptMapping, StateBinding
from microcosm.frame.concepts import CONCEPTS, TransportRule, concept_schema_sha256
from microcosm.frame.transport import DONOR_PROFILE_CHOICES
from test_support.microcosm_build.transport_create_profiled_baseline import decode
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
CREATE_BASELINE = PATHS.tests / "fixtures/transport_create_nz_baseline"
MAPS_BASELINE = PATHS.tests / "fixtures/transport_nz_maps_baseline"
RECORD, RANK = "fact:person.us_pension_record", "fact:person.us_pension_rank"
CONCEPT_IDS = (RECORD, RANK)
RAW_ANSWERS = {
    "SS_VAL": [900, 400, 0, 300, 700, 50],
    "RESNSS1": [1, 3, 0, 2, 8, 6],
    "RESNSS2": [0, 0, 0, 0, 0, 0],
}
#: Relative tolerance of a mapped amount. The capture is from macOS on ARM. Linux
#: rounds the last bit of one rent another way. New Zealand's band tests allow the
#: same (test_nz_earnings_bands.py).
RELATIVE_TOLERANCE = 2.0**-49
RESERVED = (
    "person.us_pension_rank: lineage class 'rank_only' is reserved for the declared "
    "rank-only input (BE d1902); no producer implements it yet."
)


@pytest.fixture(scope="module", autouse=True)
def version_5():
    """ "Nothing changed" proves nothing in a tree without the change."""
    assert ("populace-us-cps-asec", 5) in DONOR_PROFILE_CHOICES
    assert set(CONCEPT_IDS) <= {item.id for item in CONCEPTS}


@pytest.fixture(scope="module")
def spec():
    return compose.load_transport_spec("nz")


# --- 1. CREATE --------------------------------------------------------------


@pytest.mark.parametrize("answers", ["valid", "refused_by_version_5"])
def test_create_writes_the_same_value_in_every_column(tmp_path, monkeypatch, answers):
    """The donor now also carries the raw Social Security answers. CREATE still
    gives the bytes frozen before version 4 existed: every column of every table,
    ``take_up_seed`` included, the weights, strata, metadata and receipt."""
    plain = nz_create_module.add_job_search_columns

    def with_answers(tables):
        plain(tables)
        for column, values in RAW_ANSWERS.items():
            tables["person"][column] = (
                values if answers == "valid" else [99.5, *values[1:]]
            )

    monkeypatch.setattr(nz_create_module, "add_job_search_columns", with_answers)
    actual, values = nz_create_module.nz_run(tmp_path)
    frozen = decode((CREATE_BASELINE / nz_create_module.FILE_NAME).read_bytes(), values)
    before, after = (
        {
            (entity, column["name"]): column
            for entity, table in json.loads(document)["frame"]["tables"]
            for column in table["columns"]
        }
        for document in (frozen, actual)
    )
    assert ("person", "take_up_seed") in before
    assert list(after) == list(before)
    assert [key for key in before if after[key] != before[key]] == []
    assert actual == frozen
    assert not {name for _, name in after} & {"us_pension_record", "us_pension_rank"}


# --- 2. The two quantile maps -----------------------------------------------


@pytest.fixture(scope="module")
def captured():
    """The values file. The capture module writes it on the base commit, together
    with its provenance file; a tree without both fails here."""
    return json.loads((MAPS_BASELINE / nz_maps_module.FILE_NAME).read_bytes())


@pytest.fixture(scope="module")
def replayed(captured):
    return nz_maps_module.outputs(captured["declarations"])


@pytest.mark.parametrize("node", nz_maps_module.NODES)
def test_both_quantile_maps_give_each_id_the_captured_value(captured, replayed, node):
    """On made-up people, households and counts, at the bands of the capture's own
    commit. Every id with its value, in order, and the receipt. The ids and the
    receipt are equal, and each value up to the rounding of its last bits."""
    actual, expected = (
        json.loads(json.dumps(item[node])) for item in (replayed, captured["outputs"])
    )
    assert actual["index"] == expected["index"]
    amounts, wanted = (
        [float.fromhex(value) for value in item["values"]]
        for item in (actual, expected)
    )
    assert amounts == pytest.approx(wanted, rel=RELATIVE_TOLERANCE, abs=0)
    assert {**actual, "values": None} == {**expected, "values": None}
    ids = expected["index"]["ids"]
    assert len(ids) == len(set(ids)) == len(expected["values"]) == nz_maps_module.SIZE
    # Consecutive ids would hide a value that went to its neighbour's row number.
    assert max(ids) - min(ids) > len(ids)
    assert (ids == sorted(ids)) is (expected["index"]["name"] == "household_id")


def test_the_capture_reaches_the_earnings_tail_and_ties_rent_in_every_region(captured):
    provenance = json.loads(
        (MAPS_BASELINE / nz_maps_module.PROVENANCE_NAME).read_text()
    )
    cases = nz_maps_module.check_cases(captured["declarations"], captured["outputs"])
    assert cases == provenance["cases"]
    assert cases["amounts_in_top_band"] >= 2
    assert cases["fewest_shared_rents"] >= 1


def test_a_value_on_another_id_is_seen(captured):
    """The comparison above is of ids and values: reversing the ids alone differs."""
    for node in nz_maps_module.NODES:
        expected = captured["outputs"][node]
        moved = copy.deepcopy(expected)
        moved["index"]["ids"].reverse()
        assert moved["values"] == expected["values"]
        assert moved != expected


def test_the_captured_maps_name_their_base_commit_and_digests():
    provenance = json.loads(
        (MAPS_BASELINE / nz_maps_module.PROVENANCE_NAME).read_text()
    )
    assert provenance["kind"] == "transport_nz_maps_baseline"
    assert re.fullmatch(r"[0-9a-f]{40}", provenance["base_commit"])
    assert re.fullmatch(r"20\d\d-\d\d-\d\d", provenance["captured"])
    assert set(provenance["environment"]) == {"python", "numpy", "pandas", "pyarrow"}
    for value in provenance["environment"].values():
        assert re.fullmatch(r"\d+(\.\d+)+\S*", value)
    capture = PATHS.repository / provenance["capture_module"]
    recorded = provenance["capture_module_sha256"]
    assert sha256(capture.read_bytes()).hexdigest() == recorded
    assert set(provenance["files"]) == {nz_maps_module.FILE_NAME}
    for name, value in provenance["files"].items():
        assert sha256((MAPS_BASELINE / name).read_bytes()).hexdigest() == value
    assert {path.name for path in MAPS_BASELINE.iterdir()} == {
        nz_maps_module.PROVENANCE_NAME,
        *provenance["files"],
    }


# --- 3. The graph -----------------------------------------------------------


def test_the_graph_has_neither_new_kernel_and_the_current_schema(spec):
    """A country that starts to use either kernel changes this test then."""
    nodes = compose.transport_resource(spec, "transport_graph")["nodes"]
    kernels = {node["kernel"] for node in nodes}
    assert not kernels & {"takeup.assign_ordered@1", "pensions.boundary@1"}
    (create,) = (node for node in nodes if node["id"] == "nz.create")
    assert create["params"]["concept_schema_sha256"] == concept_schema_sha256()
    profile = compose.transport_resource(spec, "donor_profile")
    assert profile["version"] == 1


def test_the_new_concepts_are_only_in_the_mappings_unmapped_list(spec):
    found = {
        name
        for name, document in spec["resources"].items()
        if "us_pension_r" in json.dumps(document)
    }
    assert found == {"concept_mapping"}
    mapping = copy.deepcopy(spec["resources"]["concept_mapping"])
    for concept_id in CONCEPT_IDS:
        assert mapping["unmapped"].pop(concept_id)
    assert "us_pension_r" not in json.dumps(mapping)


# --- 4. No rules input ------------------------------------------------------


def _bound_to(document, engine_input, concept_id, transform):
    """New Zealand's mapping with one of its own bindings bound to a concept."""
    document = copy.deepcopy(document)
    rows = [row for row in document["bindings"] if row["engine_input"] == engine_input]
    assert rows
    for row in rows:
        row["concepts"], row["transform"] = [concept_id], transform
    document["unmapped"].pop(concept_id, None)
    return document


def test_both_concepts_are_unmapped_with_a_reason(spec):
    mapping = ConceptMapping.from_dict(spec["resources"]["concept_mapping"])
    for concept_id in CONCEPT_IDS:
        assert "no input may be bound to it" in mapping.unmapped[concept_id]
        assert mapping.bindings_for(concept_id) == ()
    assert {
        item.id for item in CONCEPTS if item.transport is TransportRule.RANK_ONLY
    } == set(CONCEPT_IDS)


@pytest.mark.parametrize(
    ("engine_input", "concept_id", "transform", "ordinary"),
    [
        (
            "acc_employee_earnings_for_low_self_employed_formula",
            RANK,
            {"kind": "identity"},
            ("fact:person.private_pension_income", {"kind": "identity"}),
        ),
        (
            "sole_parent_spouse_or_partner_died",
            RECORD,
            {"kind": "predicate", "clauses": [[RECORD, ["survivor"]]]},
            (
                "fact:person.sex",
                {"kind": "predicate", "clauses": [["fact:person.sex", ["female"]]]},
            ),
        ),
    ],
)
def test_a_rules_input_bound_to_either_concept_is_refused(
    spec, engine_input, concept_id, transform, ordinary
):
    document = spec["resources"]["concept_mapping"]
    with pytest.raises(ValueError, match="kept only to choose and order people"):
        ConceptMapping.from_dict(
            _bound_to(document, engine_input, concept_id, transform)
        )
    # The same edit with an ordinary concept is a mapping.
    ConceptMapping.from_dict(_bound_to(document, engine_input, *ordinary))


@pytest.mark.parametrize("concept_id", CONCEPT_IDS)
def test_a_state_input_that_reads_either_column_is_refused(spec, concept_id):
    entries = spec["resources"]["axiom_input_closure"]["entries"]
    (entry,) = (
        row
        for row in entries
        if row["input"] == "accommodation_supplement_non_beneficiary"
    )
    binding = entry["state_binding"]
    assert StateBinding.from_dict(binding).columns == tuple(binding["columns"])
    column = concept_id.removeprefix("fact:")
    with pytest.raises(ValueError, match="kept only to choose and order people"):
        StateBinding.from_dict({**binding, "columns": [column]})


# --- 5. Rank-only evidence --------------------------------------------------


def test_the_support_roster_still_refuses_a_rank_only_declaration(spec):
    compose._support_roster(spec)
    declared = copy.deepcopy(spec)
    nodes = declared["resources"]["transport_graph"]["nodes"]
    (node,) = (row for row in nodes if row["id"] == "nz.earnings.map")
    node["params"]["rank_only"] = [{"entity": "person", "column": "us_pension_rank"}]
    with pytest.raises(ValueError) as refusal:
        compose._support_roster(declared)
    assert str(refusal.value) == RESERVED


def test_the_support_gate_still_fails_a_rank_only_row(spec):
    def failures(support_class):
        row = {
            "entity": "person",
            "column": "us_pension_rank",
            "class": support_class,
            "realized_min": 0.0,
            "realized_max": 0.5,
            "expected_min": 0.0,
            "expected_max": 1.0,
            "expected_categories": None,
            "records_outside": 0,
            "weighted_outside": 0.0,
            "sources": [],
            "reason": None,
        }
        result = _support(
            donor_support_bounds=EvidenceDocument(
                kind="transport_donor_support_bounds",
                sha256="0" * 64,
                document={"columns": [row], "structural_columns": []},
            ),
            graph_evidence={},
            frame=None,
            structural_columns=compose.support_structural_columns(spec),
        )
        assert not result.passed
        return result.failures

    # Without a graph around it the gate also misses the artifact's edge, so the
    # same row in an ordinary class shows that the reserved line is the row's own.
    assert RESERVED in failures("rank_only")
    assert RESERVED not in failures("copied")
