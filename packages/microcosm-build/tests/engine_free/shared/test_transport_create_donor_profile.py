"""CREATE's optional ``donor_profile``: unchanged without it, recorded with it.

The frozen baseline was captured at the base commit, before CREATE accepted
a profile: with no profile set, CREATE's frame and receipt and the donor
codec's frame keep those exact canonical bytes on the toy donors and the
composed toy graphs. With a profile, CREATE stages the profile's concepts,
records them in its receipt, and equals each oracle reading the donor through
the same parsed profile. A second frozen baseline, captured before a donor
profile version 3 existed, holds CREATE's frame and receipt under profile
versions 1 and 2 with both CREATE versions, and each run must keep those bytes.
Synthetic donors only.
"""

from __future__ import annotations

import json
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.transport.codecs as codecs_module
import microcosm.build.transport.population_kernels as population_kernels_module
import test_support.microcosm_build.transport_nz_toy as nz_toy_module
import test_support.microcosm_build.transport_population as population_module
from microcosm.build.transport.codecs import load_populace_us_h5
from microcosm.build.transport.population_kernels import (
    TRANSPORT_CREATE,
    TRANSPORT_CREATE_DECLARED,
)
from microcosm.frame.transport import (
    DONOR_PROFILE_FORMAT,
    parse_donor_profile,
    read_populace_us_donor,
)
from microcosm.frame.unit_construction import MultiUnitRule
from microcosm.graph import (
    ContentStore,
    Graph,
    Node,
    Owned,
    SourceRef,
    StructuralDelta,
    compile_graph,
    run_graph,
)
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.transport_create_baseline import (
    SCENARIOS,
    add_profile_columns,
    frame_document,
    run_create,
    scenario_bytes,
)
from test_support.microcosm_build.transport_create_profiled_baseline import (
    PAIRS as PROFILED_PAIRS,
)
from test_support.microcosm_build.transport_create_profiled_baseline import (
    decode,
    lineage_values,
    pair_run,
)
from test_support.microcosm_build.transport_graph import canonical_text
from test_support.microcosm_build.transport_population import (
    ENTITIES,
    UNIT_RULE,
    create_params,
    digest,
    direct_population,
    donor_pin,
    population_registry,
    write_population_sources,
)
from test_support.microcosm_frame.shared_source_literals import (
    country_or_digest_literals,
)
from test_support.paths import paths_for

BASELINE = paths_for("microcosm-build").tests / "fixtures/transport_create_baseline"
BASE_COMMIT = "7ff5a26bc203c91a6f259d6efb62001aec0405a0"
PROFILED_BASELINE = (
    paths_for("microcosm-build").tests / "fixtures/transport_create_profiled_baseline"
)
PROFILED_BASE_COMMIT = "c32b2aae16ebf1c54651f22b2089788736b7dcb0"
CHOICES = {
    "assisted_renter_tenure": "rented_public_authority",
    "blank_full_time_study": "read_false",
    "housing_cost_contradicting_tenure": "tenure_wins",
}
STAGED = {
    "person": {"legal_marital_status", "enrolled_full_time"},
    "household": {"tenure"},
}


SCHOOL_CHOICES = {
    "school_enrollment_college": "tertiary",
    "school_enrollment_high_school": "upper_secondary",
    "school_enrollment_under_16": "assumed_universal_schooling",
}


def _profile_text(donor, *, version=1, **choices) -> str:
    """The document as composition hands it to CREATE: canonical JSON text."""
    return canonical_json(
        {
            "format": DONOR_PROFILE_FORMAT,
            "profile": "populace-us-cps-asec",
            "version": version,
            "donor_sha256": donor_pin(donor)["sha256"],
            "choices": {
                **CHOICES,
                **(SCHOOL_CHOICES if version == 2 else {}),
                **choices,
            },
        }
    ).decode("utf-8")


def _sources(root, **kwargs):
    return write_population_sources(root, edit_tables=add_profile_columns, **kwargs)


def _paths(sources):
    return {"donor": sources.donor, "facts": sources.facts}


def _create_document(kernel, result) -> bytes:
    return canonical_json(
        {
            "kernel": kernel,
            "frame": frame_document(result.frame),
            "receipt": result.receipt,
        }
    )


# --- The frozen baseline ----------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_without_a_profile_create_and_the_codec_keep_the_frozen_base_bytes(
    tmp_path, scenario
):
    expected = (BASELINE / f"{scenario}.json").read_bytes()
    actual = scenario_bytes(tmp_path, scenario)
    if actual != expected:
        frozen, now = json.loads(expected), json.loads(actual)
        differ = [
            part
            for part in ("create", "codec")
            if canonical_json(frozen[part]) != canonical_json(now[part])
        ]
        pytest.fail(f"{scenario}: {differ} differ from the frozen base bytes.")


def test_the_frozen_baseline_names_its_base_commit_and_file_digests():
    provenance = json.loads((BASELINE / "provenance.json").read_text())
    assert provenance["base_commit"] == BASE_COMMIT
    # The recorded digest is the capture module in this tree, so an edit to
    # it must show again that it reproduces the files at the base commit.
    capture = paths_for("microcosm-build").repository / provenance["capture_module"]
    recorded = provenance["capture_module_sha256"]
    assert sha256(capture.read_bytes()).hexdigest() == recorded
    assert set(provenance["files"]) == {f"{name}.json" for name in SCENARIOS}
    for name, value in provenance["files"].items():
        assert sha256((BASELINE / name).read_bytes()).hexdigest() == value
    assert {path.name for path in BASELINE.iterdir()} == {
        "provenance.json",
        *provenance["files"],
    }


# --- The frozen profiled baseline: donor-profile versions 1 and 2 ------------


def _parts(document: dict) -> dict:
    receipt = document["create"]["receipt"]
    return {
        "kernel": document["create"]["kernel"],
        "frame": document["create"]["frame"],
        "receipt": {k: v for k, v in receipt.items() if k != "donor_profile"},
        "donor_profile": receipt["donor_profile"],
    }


@pytest.mark.parametrize("pair", tuple(PROFILED_PAIRS))
def test_a_profiled_create_keeps_the_frozen_version_1_and_2_bytes(tmp_path, pair):
    """Each CREATE version, with each donor-profile version, keeps the frame
    and receipt bytes captured at the base commit, before a version 3 existed,
    and its record carries no ``payer_zeros`` entry. The toy donor's HDF5
    bytes change with every write, so the record's donor and document digests
    are frozen as tokens and put back from this run's own donor file and
    document text; every other byte is compared as captured."""
    actual, values = pair_run(tmp_path, pair)
    expected = decode((PROFILED_BASELINE / f"{pair}.json").read_bytes(), values)
    frozen, now = _parts(json.loads(expected)), _parts(json.loads(actual))
    if actual != expected:
        differ = [
            part
            for part in frozen
            if canonical_json(frozen[part]) != canonical_json(now[part])
        ]
        pytest.fail(f"{pair}: {differ} differ from the frozen profiled bytes.")
    kernel, version = PROFILED_PAIRS[pair]
    record = now["donor_profile"]
    assert now["kernel"] == kernel
    assert (record["profile"], record["version"]) == ("populace-us-cps-asec", version)
    assert "payer_zeros" not in record


def test_the_frozen_profiled_baseline_names_its_base_commit_and_file_digests():
    provenance = json.loads((PROFILED_BASELINE / "provenance.json").read_text())
    assert provenance["kind"] == "transport_create_profiled_baseline"
    assert provenance["base_commit"] == PROFILED_BASE_COMMIT
    # As for the no-profile baseline: an edit to the capture module must show
    # again that it reproduces the files at the base commit.
    capture = paths_for("microcosm-build").repository / provenance["capture_module"]
    recorded = provenance["capture_module_sha256"]
    assert sha256(capture.read_bytes()).hexdigest() == recorded
    assert provenance["pairs"] == {
        f"{name}.json": {"kernel": kernel, "donor_profile_version": version}
        for name, (kernel, version) in PROFILED_PAIRS.items()
    }
    assert set(provenance["files"]) == set(provenance["pairs"])
    assert set(provenance["lineage_restored_sha256"]) == set(provenance["pairs"])
    for name, value in provenance["files"].items():
        stored = (PROFILED_BASELINE / name).read_bytes()
        assert sha256(stored).hexdigest() == value
        # The bytes with the lineage column's name put back are pinned too, so
        # the substitution cannot hide a change in the name it restores.
        restored = sha256(decode(stored, lineage_values())).hexdigest()
        assert restored == provenance["lineage_restored_sha256"][name]
    assert {path.name for path in PROFILED_BASELINE.iterdir()} == {
        "provenance.json",
        *provenance["files"],
    }


# --- One donor file, one CREATE with a profile and one without --------------


@pytest.mark.parametrize(
    "order", [("plain", "profiled"), ("profiled", "plain")], ids="-then-".join
)
@pytest.mark.parametrize(
    ("kernel_ref", "baseline"),
    [
        (TRANSPORT_CREATE.ref, "toy_profile_columns"),
        (TRANSPORT_CREATE_DECLARED.ref, "toy_profile_columns_v2"),
    ],
    ids=["create-v1", "create-v2"],
)
def test_two_single_create_runs_on_one_donor_file_profiled_and_not(
    tmp_path, order, kernel_ref, baseline
):
    """A graph that sets no profile keeps the frozen base
    bytes on the very file another graph's CREATE reads with a profile, in
    either order. The donor codec, read right after the profiled run, keeps
    its frozen base bytes too."""
    sources = _sources(tmp_path / "toy_profile_columns", time_period=2024)
    params = create_params(sources)
    if kernel_ref == TRANSPORT_CREATE_DECLARED.ref:
        declaration = MultiUnitRule.from_benefit_unit(UNIT_RULE).to_dict()
        params.update(
            unit_rule=canonical_text(declaration), unit_rule_sha256=digest(declaration)
        )
    text = _profile_text(sources.donor)
    frozen = json.loads((BASELINE / f"{baseline}.json").read_bytes())
    runs = {}
    for run in order:
        runs[run] = run_create(
            kernel_ref,
            params if run == "plain" else {**params, "donor_profile": text},
            _paths(sources),
        )
        if run == "profiled":
            codec = frame_document(load_populace_us_h5(sources.donor))
            assert canonical_json(codec) == canonical_json(frozen["codec"])
    plain, profiled = runs["plain"], runs["profiled"]
    assert _create_document(kernel_ref, plain) == canonical_json(frozen["create"])
    for entity in ENTITIES:
        before = plain.frame.table(entity)
        after = profiled.frame.table(entity)
        added = STAGED.get(entity, set())
        assert set(after.columns) == set(before.columns) | added
        assert [name for name in after if name not in added] == list(before)
        changed = {"rent", "mortgage_interest"} if entity == "household" else set()
        for column in before.columns:
            if column not in changed:
                pd.testing.assert_series_equal(after[column], before[column])
    household = profiled.frame.table("household")
    assert household["rent"].tolist() == [0.0, 0.0]
    assert household["mortgage_interest"].tolist() == [12.0, 0.0]
    assert household["tenure"].tolist() == [
        "owned_with_mortgage",
        "rented_public_authority",
    ]
    np.testing.assert_array_equal(
        profiled.frame.weights_for("household").values,
        plain.frame.weights_for("household").values,
    )
    assert dict(profiled.frame.metadata) == dict(plain.frame.metadata)
    assert set(profiled.receipt) == set(plain.receipt) | {"donor_profile"}
    for key, value in plain.receipt.items():
        assert profiled.receipt[key] == value, key
    record = profiled.receipt["donor_profile"]
    assert record["document_sha256"] == sha256(text.encode("utf-8")).hexdigest()
    assert (record["profile"], record["version"]) == ("populace-us-cps-asec", 1)
    assert record["choices"] == CHOICES
    assert record["full_time_study"]["read_false_by_source_year"] == {"2024": 1}
    assert record["reconciliation"]["rent"]["contradicting_households"] == 1
    assert record["reconciliation"]["mortgage_principal"] == {"column": "absent"}
    assert record["tenure"]["rented_public_authority"]["households"] == 1
    # The record is part of a canonical receipt.
    canonical_json(profiled.receipt)


def test_both_create_versions_stage_the_same_profile(tmp_path):
    assert TRANSPORT_CREATE_DECLARED.run.__func__ is TRANSPORT_CREATE.run.__func__
    sources = _sources(tmp_path)
    text = _profile_text(sources.donor, assisted_renter_tenure="rented_private")
    params = {**create_params(sources), "donor_profile": text}
    declaration = MultiUnitRule.from_benefit_unit(UNIT_RULE).to_dict()
    versioned = {
        **params,
        "unit_rule": canonical_text(declaration),
        "unit_rule_sha256": digest(declaration),
    }
    first = run_create(TRANSPORT_CREATE.ref, params, _paths(sources))
    second = run_create(TRANSPORT_CREATE_DECLARED.ref, versioned, _paths(sources))
    for entity, columns in STAGED.items():
        for column in columns:
            pd.testing.assert_series_equal(
                first.frame.table(entity)[column], second.frame.table(entity)[column]
            )
    assert first.frame.table("household")["tenure"].tolist()[1] == "rented_private"
    assert first.receipt["donor_profile"] == second.receipt["donor_profile"]


def _add_school_columns(tables):
    """The toy donor's answers plus ``A_HSCOL``. By age: 40 and 45 code 0,
    38 code 2 (the full-time student), 10 code 1 (replaced by the age rule),
    42 and 12 code 0."""
    add_profile_columns(tables)
    tables["person"]["A_HSCOL"] = [0, 2, 1, 0, 0, 0]


@pytest.mark.parametrize("kernel", [TRANSPORT_CREATE, TRANSPORT_CREATE_DECLARED])
def test_a_version_2_profile_stages_education_enrollment_through_create(
    tmp_path, kernel
):
    sources = write_population_sources(
        tmp_path, edit_tables=_add_school_columns, time_period=2024
    )
    params = create_params(sources)
    if kernel is TRANSPORT_CREATE_DECLARED:
        declaration = MultiUnitRule.from_benefit_unit(UNIT_RULE).to_dict()
        params = {
            **params,
            "unit_rule": canonical_text(declaration),
            "unit_rule_sha256": digest(declaration),
        }
    text1 = _profile_text(sources.donor)
    text2 = _profile_text(sources.donor, version=2)
    version1 = run_create(
        kernel.ref, {**params, "donor_profile": text1}, _paths(sources)
    )
    version2 = run_create(
        kernel.ref, {**params, "donor_profile": text2}, _paths(sources)
    )
    person = version2.frame.table("person")
    by_age = dict(
        zip(person["age"].tolist(), person["education_enrollment"], strict=True)
    )
    assert by_age == {
        40: "not_enrolled",
        38: "tertiary",
        10: "primary",
        45: "not_enrolled",
        42: "not_enrolled",
        12: "lower_secondary",
    }
    assert person["education_enrollment"].dtype == person["legal_marital_status"].dtype
    pd.testing.assert_frame_equal(
        person.drop(columns="education_enrollment"),
        version1.frame.table("person"),
    )
    for entity in ENTITIES:
        if entity != "person":
            pd.testing.assert_frame_equal(
                version2.frame.table(entity), version1.frame.table(entity)
            )
    record = version2.receipt["donor_profile"]
    assert (record["profile"], record["version"]) == ("populace-us-cps-asec", 2)
    assert record["document_sha256"] == sha256(text2.encode("utf-8")).hexdigest()
    assert record["choices"] == {**CHOICES, **SCHOOL_CHOICES}
    assert record["education_enrollment"] == {
        "source_column": "A_HSCOL",
        "count_by_enrollment": {
            "not_enrolled": 3,
            "early_childhood": 0,
            "primary": 1,
            "lower_secondary": 1,
            "upper_secondary": 0,
            "post_secondary_non_tertiary": 0,
            "tertiary": 1,
        },
        "under_16_persons": 2,
        "under_16_codes_replaced": 1,
    }
    version1_record = version1.receipt["donor_profile"]
    assert "education_enrollment" not in version1_record
    assert version1_record["document_sha256"] == (
        sha256(text1.encode("utf-8")).hexdigest()
    )
    assert version1_record["choices"] == CHOICES
    assert {
        k: v
        for k, v in record.items()
        if k not in {"version", "document_sha256", "choices", "education_enrollment"}
    } == {
        k: v
        for k, v in version1_record.items()
        if k not in {"version", "document_sha256", "choices"}
    }
    canonical_json(version2.receipt)


def test_a_profiled_create_runs_under_the_executor_with_declared_columns(tmp_path):
    sources = _sources(tmp_path / "sources")
    params = {**create_params(sources), "donor_profile": _profile_text(sources.donor)}
    frame = run_create(TRANSPORT_CREATE.ref, params, _paths(sources)).frame
    structural = {
        "person": {"person_id", "person_household_id", "person_family_id"},
        "household": {"household_id"},
        "family": {"family_id"},
    }
    node = Node(
        "toy.create",
        TRANSPORT_CREATE.ref,
        sources=("donor", "facts"),
        structural=StructuralDelta.CREATE,
        params=params,
        outputs=tuple(
            Owned(entity, column, str(frame.table(entity)[column].dtype))
            for entity in ENTITIES
            for column in frame.table(entity)
            if column not in structural[entity]
        ),
    )
    declared = {(item.entity, item.column): item.dtype for item in node.outputs}
    assert declared["household", "tenure"] == "string"
    assert declared["person", "legal_marital_status"] == "string"
    assert declared["person", "enrolled_full_time"] == "bool"
    graph = Graph(
        "single-create",
        (
            SourceRef("donor", "populace-us-h5-v1"),
            SourceRef("facts", "ledger-consumer-artifact-v1"),
        ),
        (node,),
    )
    manifest = run_graph(
        compile_graph(graph),
        sources=_paths(sources),
        store=ContentStore(tmp_path / "store"),
        kernels=population_registry(),
    )
    population = manifest.population("toy.create")
    for entity in ENTITIES:
        pd.testing.assert_frame_equal(population.table(entity), frame.table(entity))
    receipt = manifest.nodes["toy.create"].receipt
    assert receipt["donor_profile"]["choices"] == CHOICES


# --- Oracles read through the same parsed profile ---------------------------


def test_a_profiled_create_equals_the_population_oracle(tmp_path, monkeypatch):
    sources = _sources(tmp_path)
    text = _profile_text(sources.donor)
    monkeypatch.setattr(
        population_module,
        "read_populace_us_donor",
        partial(read_populace_us_donor, profile=parse_donor_profile(text)),
    )
    expected, dropped = direct_population(sources)
    result = run_create(
        TRANSPORT_CREATE.ref,
        {**create_params(sources), "donor_profile": text},
        _paths(sources),
    )
    assert canonical_json(result.receipt["dropped_columns"]) == canonical_json(dropped)
    for entity in ENTITIES:
        table = result.frame.table(entity)
        assert STAGED.get(entity, set()) <= set(table.columns)
        pd.testing.assert_frame_equal(table, expected.table(entity))
    np.testing.assert_array_equal(
        result.frame.weights_for("household").values,
        expected.weights_for("household").values,
    )
    pd.testing.assert_series_equal(result.frame.strata, expected.strata)


def _toy_profile_columns(tables):
    """Profile answers for the forty-household toy donor: one SPM unit per
    household, every household tenure label, assisted and unassisted renters,
    every marital code and blank enrollment answers."""
    nz_toy_module.synthetic_households(tables)
    person, household = tables["person"], tables["household"]
    n = len(household)
    labels = ["OWNED_WITH_MORTGAGE", "RENTED", "NONE"]
    household["tenure_type"] = [labels[h % 3] for h in range(n)]
    household["H_TENURE"] = [h % 3 + 1 for h in range(n)]
    person["person_spm_unit_id"] = person["person_household_id"] * 10
    person["A_MARITL"] = [i % 7 + 1 for i in range(len(person))]
    person["A_ENRLW"] = [[1.0, 2.0, 0.0, np.nan][i % 4] for i in range(len(person))]
    person["A_FTPT"] = [[1.0, 1.0, 2.0, np.nan][i % 5 % 4] for i in range(len(person))]
    tables["spm_unit"] = pd.DataFrame(
        {
            "spm_unit_id": household["household_id"] * 10,
            "spm_unit_tenure_type": [
                ["OWNER_WITH_MORTGAGE", "RENTER", "OWNER_WITHOUT_MORTGAGE"][h % 3]
                if h % 3 != 0
                else ["OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE"][h % 2]
                for h in range(n)
            ],
            "receives_housing_assistance": [h % 4 == 1 for h in range(n)],
        }
    )


def test_a_profiled_create_equals_the_nz_toy_oracle(tmp_path, monkeypatch):
    sources = write_population_sources(
        tmp_path, mass=120, edit_tables=_toy_profile_columns, time_period=2024
    )
    text = _profile_text(sources.donor)
    monkeypatch.setattr(
        nz_toy_module,
        "read_populace_us_donor",
        partial(read_populace_us_donor, profile=parse_donor_profile(text)),
    )
    expected = nz_toy_module._synthetic_frame(sources)
    rule = nz_toy_module.UNIT_RULE.to_dict()
    params = {
        **create_params(sources, seed_stream="synthetic:composed:takeup"),
        "unit_rule": canonical_text(rule),
        "unit_rule_sha256": digest(rule),
        "donor_profile": text,
    }
    result = run_create(TRANSPORT_CREATE.ref, params, _paths(sources))
    tenure = result.frame.table("household")["tenure"]
    assert set(tenure) == {
        "owned_with_mortgage",
        "owned_outright",
        "rented_private",
        "rented_public_authority",
        "rent_free",
    }
    for entity in ENTITIES:
        pd.testing.assert_frame_equal(
            result.frame.table(entity), expected.table(entity)
        )
    np.testing.assert_allclose(
        result.frame.weights_for("household").values,
        expected.weights_for("household").values,
        rtol=1e-12,
    )
    blanks = result.receipt["donor_profile"]["full_time_study"]
    assert sum(blanks["read_false_by_source_year"].values()) > 0


def test_the_codec_path_reads_through_the_same_profile(tmp_path, monkeypatch):
    sources = _sources(tmp_path)
    profile = parse_donor_profile(_profile_text(sources.donor))
    direct = read_populace_us_donor(
        sources.donor, **donor_pin(sources.donor), profile=profile
    )
    monkeypatch.setattr(
        codecs_module,
        "read_populace_us_donor",
        partial(read_populace_us_donor, profile=profile),
    )
    frame = load_populace_us_h5(sources.donor)
    for entity, table in direct.tables.items():
        pd.testing.assert_frame_equal(frame.table(entity), table)
    assert "tenure" in frame.table("household")
    np.testing.assert_array_equal(frame.weights_for("household").values, direct.weights)


# --- Refusals ----------------------------------------------------------------


def test_create_param_sets_are_pinned():
    required = {
        "donor_source",
        "facts_source",
        "donor_sha256",
        "donor_size",
        "donor_pin_sha256",
        "unit_rule",
        "unit_rule_sha256",
        "mass_reference",
        "mass_reference_sha256",
        "country",
        "concept_schema_sha256",
        "seed_stream",
    }
    optional = {
        "facts_sha256",
        "chronicle_feed_pin",
        "donor_profile",
        "weight_initialization",
    }
    for kernel in (TRANSPORT_CREATE, TRANSPORT_CREATE_DECLARED):
        assert kernel._required == required
        assert kernel._optional == optional


@pytest.mark.parametrize("kernel", [TRANSPORT_CREATE, TRANSPORT_CREATE_DECLARED])
@pytest.mark.parametrize(
    "name", ["donor_profiles", "donor_profile_sha256", "target_references"]
)
def test_an_unknown_create_param_refuses(tmp_path, kernel, name):
    sources = write_population_sources(tmp_path)
    params = {**create_params(sources), name: "x"}
    with pytest.raises(ValueError, match=rf"unknown parameter\(s\): \['{name}'\]"):
        run_create(kernel.ref, params, _paths(sources))


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (1, TypeError, "non-empty string"),
        ("", TypeError, "non-empty string"),
        ("{", ValueError, "is not JSON"),
        ('{"profile":"x"}', ValueError, "lacks field"),
        ("populace-us-cps-asec@1", ValueError, "is not JSON"),
    ],
)
def test_a_malformed_profile_refuses_before_any_source_is_read(
    tmp_path, value, error, message
):
    sources = write_population_sources(tmp_path / "sources")
    params = {**create_params(sources), "donor_profile": value}
    absent = {"donor": tmp_path / "absent-donor", "facts": tmp_path / "absent-facts"}
    with pytest.raises(error, match=message):
        run_create(TRANSPORT_CREATE.ref, params, absent)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d.update(profile="populace-us-cps-asec-nz"), "Unknown donor"),
        (lambda d: d.update(version=4), "Unknown donor profile"),
        (lambda d: d.update(format="microcosm.donor-profile/0"), "format"),
        (lambda d: d.update(country="nz"), "unknown field"),
        (lambda d: d["choices"].update(rent="x"), "declares no choice field"),
        (lambda d: d["choices"].pop("blank_full_time_study"), "requires choice"),
        (
            lambda d: d["choices"].update(assisted_renter_tenure="rent_free"),
            "must be one of",
        ),
    ],
)
def test_an_unknown_profile_field_or_value_refuses_before_any_source_is_read(
    tmp_path, edit, message
):
    sources = write_population_sources(tmp_path / "sources")
    document = json.loads(_profile_text(sources.donor))
    edit(document)
    params = {**create_params(sources), "donor_profile": canonical_text(document)}
    absent = {"donor": tmp_path / "absent-donor", "facts": tmp_path / "absent-facts"}
    with pytest.raises(ValueError, match=message):
        run_create(TRANSPORT_CREATE.ref, params, absent)


def test_a_non_canonical_profile_refuses(tmp_path):
    sources = _sources(tmp_path)
    document = json.loads(_profile_text(sources.donor))
    params = {**create_params(sources), "donor_profile": json.dumps(document)}
    with pytest.raises(ValueError, match="must be canonical JSON"):
        run_create(TRANSPORT_CREATE.ref, params, _paths(sources))


def test_a_profile_naming_another_donor_refuses(tmp_path):
    sources = _sources(tmp_path)
    document = json.loads(_profile_text(sources.donor))
    document["donor_sha256"] = "0" * 64
    params = {**create_params(sources), "donor_profile": canonical_text(document)}
    with pytest.raises(ValueError, match="names donor bytes other than"):
        run_create(TRANSPORT_CREATE.ref, params, _paths(sources))


def test_a_profile_on_a_donor_without_profile_answers_refuses(tmp_path):
    sources = write_population_sources(tmp_path)
    params = {**create_params(sources), "donor_profile": _profile_text(sources.donor)}
    with pytest.raises(ValueError, match="needs the donor's spm_unit table"):
        run_create(TRANSPORT_CREATE.ref, params, _paths(sources))


# --- Ruling term 7 -----------------------------------------------------------


def test_create_names_no_country_node_id_or_donor_digest():
    """CREATE selects a profile only through its param: its module holds no
    country name or code, node id, or donor digest or digest prefix."""
    source = Path(population_kernels_module.__file__).read_text()
    assert country_or_digest_literals(source) == []


# --- Weight initialization ---------------------------------------------------


def _params_for_kernel(kernel, sources):
    params = create_params(sources)
    if kernel is TRANSPORT_CREATE_DECLARED:
        declaration = MultiUnitRule.from_benefit_unit(UNIT_RULE).to_dict()
        params = {
            **params,
            "unit_rule": canonical_text(declaration),
            "unit_rule_sha256": digest(declaration),
        }
    return params


@pytest.mark.parametrize("kernel", [TRANSPORT_CREATE, TRANSPORT_CREATE_DECLARED])
def test_uniform_source_household_weight_initialization_equalizes_source_households(
    tmp_path, kernel
):
    """Uniform source-household initialization gives every original source
    household identical total design weight regardless of donor L0 weights or
    cloning, while conserving destination person mass within float64 rounding
    (``rtol=1e-12``)."""

    def _skew_and_clone(tables):
        hh = tables["household"].copy()
        p = tables["person"].copy()
        # Skew donor weights by 1e6x and clone household 0 with a second row
        # sharing its source_household_id (simulating cloned Build P rows).
        hh["household_weight"] = np.array([1e-6, 1000.0] + [1.0] * (len(hh) - 2))[
            : len(hh)
        ]
        clone_hh = hh.iloc[[0]].copy()
        new_hh_id = int(hh["household_id"].max()) + 1
        clone_hh["household_id"] = new_hh_id
        clone_hh["household_weight"] = 1e-6
        clone_p = p[p["person_household_id"] == int(hh.iloc[0]["household_id"])].copy()
        next_pid = int(p["person_id"].max()) + 1
        clone_p["person_id"] = np.arange(next_pid, next_pid + len(clone_p))
        clone_p["person_household_id"] = new_hh_id
        clone_p["parent_1_person_id"] = -1
        clone_p["parent_2_person_id"] = -1
        clone_p["partner_person_id"] = -1
        if "reference_person_id" in clone_hh:
            clone_hh["reference_person_id"] = int(clone_p["person_id"].iloc[0])
        hh = pd.concat([hh, clone_hh], ignore_index=True)
        p = pd.concat([p, clone_p], ignore_index=True)
        tables["household"] = hh
        tables["person"] = p

    sources = write_population_sources(tmp_path, edit_tables=_skew_and_clone)
    base_params = _params_for_kernel(kernel, sources)
    default_result = run_create(kernel.ref, base_params, _paths(sources))
    assert "weight_initialization" not in default_result.receipt

    donor_explicit = run_create(
        kernel.ref,
        {**base_params, "weight_initialization": "donor"},
        _paths(sources),
    )
    assert donor_explicit.receipt["weight_initialization"] == "donor"
    np.testing.assert_array_equal(
        donor_explicit.frame.weights_for("household").values,
        default_result.frame.weights_for("household").values,
    )

    uniform_result = run_create(
        kernel.ref,
        {**base_params, "weight_initialization": "uniform_source_household"},
        _paths(sources),
    )
    assert uniform_result.receipt["weight_initialization"] == "uniform_source_household"

    household = uniform_result.frame.table("household")
    person = uniform_result.frame.table("person")
    weights = pd.Series(
        uniform_result.frame.weights_for("household").values,
        index=household["household_id"],
    )
    source_ids = household["source_household_id"].to_numpy()
    by_source = weights.groupby(source_ids).sum()
    assert len(by_source) >= 2
    # Every original source household gets identical total design weight.
    np.testing.assert_allclose(
        by_source.to_numpy(dtype=np.float64),
        by_source.iloc[0],
        rtol=1e-12,
        atol=0.0,
    )
    # Cloned rows split their source household's weight evenly (half of an uncloned row).
    cloned_src = source_ids[0]
    cloned_rows = weights[source_ids == cloned_src].to_numpy(dtype=np.float64)
    assert len(cloned_rows) == 2
    np.testing.assert_allclose(cloned_rows, by_source.loc[cloned_src] / 2.0, rtol=1e-12)

    person_mass = float(person["person_household_id"].map(weights).sum())
    assert person_mass == pytest.approx(
        uniform_result.receipt["destination_mass"], rel=1e-12
    )


@pytest.mark.parametrize("kernel", [TRANSPORT_CREATE, TRANSPORT_CREATE_DECLARED])
@pytest.mark.parametrize("bad_value", ["", "uniform", "equal", 1])
def test_invalid_weight_initialization_refuses_before_reading_sources(
    tmp_path, kernel, bad_value
):
    sources = write_population_sources(tmp_path / "sources")
    params = {**_params_for_kernel(kernel, sources), "weight_initialization": bad_value}
    absent = {"donor": tmp_path / "absent-donor", "facts": tmp_path / "absent-facts"}
    expected_error = (
        TypeError if not isinstance(bad_value, str) or not bad_value else ValueError
    )
    with pytest.raises(expected_error):
        run_create(kernel.ref, params, absent)


@pytest.mark.parametrize("kernel", [TRANSPORT_CREATE, TRANSPORT_CREATE_DECLARED])
@pytest.mark.parametrize("corruption", ["null", "missing"])
def test_uniform_source_household_refuses_null_or_missing_source_household_id(
    tmp_path, monkeypatch, kernel, corruption
):
    sources = write_population_sources(tmp_path)
    params = {
        **_params_for_kernel(kernel, sources),
        "weight_initialization": "uniform_source_household",
    }
    orig_split = population_kernels_module.split_for_transport

    def _corrupt_split(tables):
        out, dropped = orig_split(tables)
        hh = out["household"].copy()
        if corruption == "null":
            hh["source_household_id"] = hh["source_household_id"].astype("object")
            hh.loc[hh.index[0], "source_household_id"] = None
        else:
            hh = hh.drop(columns=["source_household_id"])
        out["household"] = hh
        return out, dropped

    monkeypatch.setattr(
        population_kernels_module, "split_for_transport", _corrupt_split
    )
    expected_match = (
        "non-null source_household_id"
        if corruption == "null"
        else "requires a source_household_id column"
    )
    with pytest.raises(ValueError, match=expected_match):
        run_create(kernel.ref, params, _paths(sources))
