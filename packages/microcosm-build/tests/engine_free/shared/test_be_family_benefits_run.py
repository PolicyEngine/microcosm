"""Exercise the packaged Belgian graph and its release-input-coverage gate.

The donor is synthetic and is pinned in memory so CREATE and the donor
receipt kernel authenticate its bytes. The Chronicle input is a reduced
artifact containing unchanged Belgian FPB and Statbel fact extracts. The
engine-free run uses fake dense outputs, the committed input surface and
byte-exact bound modules. It exercises graph wiring and closure evidence.
The receipt flags match the selectors because the fake grants every selected
row entitlement. The real Brussels rules give the fixture's unenrolled
20-year-olds zero entitlement.

The graph test runs one Adam step with fixture solver settings. The first real
build runs with the engineering settings in ``be/calibration_settings.json``,
copied from NZ after #1918. Those settings fall outside the method-card rulings.
"""

import gzip
import json
import tarfile
from copy import deepcopy
from functools import partial
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport.cli import prepare_transport_build, through
from microcosm.build.transport.compose import load_transport_spec
from microcosm.build.transport.evidence_contract import partition_counts
from microcosm.frame.adapters.axiom import AxiomEngine, _batch_from_table
from microcosm.frame.adapters.axiom_input_surface import load_axiom_input_surface
from microcosm.frame.concept_mapping import ConceptMapping
from microcosm.frame.concepts import ENROLLMENT_DOMAIN
from microcosm.frame.input_closure import InputClosure, apply_defaults
from microcosm.graph import ContentStore, NodeRejectedError, compile_graph, run_graph
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.transport_create_baseline import add_profile_columns
from test_support.microcosm_build.transport_population import (
    donor_pin,
    write_population_sources,
)
from test_support.paths import paths_for

_FIXTURES = paths_for("microcosm-build").tests / "fixtures"
_SURFACE = paths_for("microcosm-frame").tests / "fixtures/axiom_input_surfaces/be.json"
_CLOSURE_NODE = "be.evidence.input_closure"
_BATTERY = "be.gates.terminal"
_EXPORT = "be.export.prepare"


def _donor_tables(tables):
    add_profile_columns(tables)
    people = tables["person"]
    people["A_ENRLW"] = 2
    people["A_FTPT"] = 0
    people["A_HSCOL"] = 0
    copies = {entity: [] for entity in tables}
    # Both sexes occur in every age band across the deterministically assigned
    # regions. Copies 282 and 313 draw German-speaking communes and carry
    # children past the neighboring schemes' reform cut-offs.
    for index in (*range(100), 282, 313):
        for entity, original in tables.items():
            chunk = original.copy()
            for column in (
                "person_id",
                "person_household_id",
                "source_household_id",
                "household_id",
                "person_spm_unit_id",
                "spm_unit_id",
            ):
                if column in chunk:
                    chunk[column] += index * 1000
            if entity == "person":
                for column in ("source_person_id", "person_source_id"):
                    chunk[column] = chunk[column].map(
                        lambda value, offset=index * 1000: f"{int(value) + offset:022d}"
                    )
                chunk.loc[chunk["age"] < 18, "age"] = (5, 6, 7, 17, 20)[index % 5]
                if index % 2:
                    chunk.loc[original["age"] >= 18, "age"] = 70
            copies[entity].append(chunk)
    tables.update(
        {
            entity: pd.concat(chunks, ignore_index=True)
            for entity, chunks in copies.items()
        }
    )


def _replace_resource(spec, name, document):
    spec["resources"][name] = document
    spec["resource_hashes"][name] = sha256(canonical_json(document)).hexdigest()


def _fact_extracts(root, spec):
    facts = (_FIXTURES / "be_fpb_t07_total_population_2025_2026.jsonl").read_bytes()
    facts += gzip.decompress(
        (_FIXTURES / "be_statbel_commune_population_2025.jsonl.gz").read_bytes()
    )
    # Exact rows of statbel.population_structure.cy2026.people.by_nuts1_age_sex
    # from the pinned Chronicle artifact.
    facts += gzip.decompress(
        (_FIXTURES / "be_statbel_nuts1_age_sex_population_2026.jsonl.gz").read_bytes()
    )
    artifact = root / "chronicle"
    artifact.mkdir()
    (artifact / "consumer_facts.jsonl").write_bytes(facts)
    feed = spec["resources"]["chronicle_feed"]
    manifest = {
        "schema_version": feed["artifact_schema_version"],
        "facts_sha256": sha256(facts).hexdigest(),
        "fact_row_count": len(facts.splitlines()),
        "consumer_fact_schema_versions": feed["consumer_fact_schema_versions"],
        "consumer_fact_schema_sha256": feed["consumer_fact_schema_sha256"],
    }
    manifest_bytes = canonical_json(manifest)
    (artifact / "manifest.json").write_bytes(manifest_bytes)
    feed.update(
        facts_sha256=manifest["facts_sha256"],
        fact_row_count=manifest["fact_row_count"],
        manifest_sha256=sha256(manifest_bytes).hexdigest(),
    )
    _replace_resource(spec, "chronicle_feed", feed)
    return artifact


def _extract_rulespec(root):
    rulespec = root / "rulespec-be"
    with tarfile.open(_FIXTURES / "be_rulespec_bound_modules.tar.gz") as archive:
        archive.extractall(rulespec, filter="data")
    return rulespec


def _synthetic_inputs(root, rulespec=None, chronicle=None):
    spec = load_transport_spec("be")
    resources = spec["resources"]
    donor = write_population_sources(
        root / "donor", edit_tables=_donor_tables, time_period=2024
    ).donor
    pin = {
        "sha256": donor_pin(donor)["sha256"],
        "size_bytes": donor.stat().st_size,
        "locator": donor.name,
        "revision": "synthetic-belgium-4b",
    }
    inputs = resources["transport_inputs"]
    inputs["donor"].update(pin)
    _replace_resource(spec, "transport_inputs", inputs)
    stages = resources["source_stages"]
    stages["stages"][0]["artifacts"][0].update(pin)
    _replace_resource(spec, "source_stages", stages)
    profile = resources["donor_profile"]
    profile["donor_sha256"] = pin["sha256"]
    _replace_resource(spec, "donor_profile", profile)

    if chronicle is None:
        chronicle = _fact_extracts(root, spec)
    if rulespec is None:
        rulespec = _extract_rulespec(root)
    return spec, {
        "populace_us_donor": donor,
        "be_chronicle_facts": chronicle,
        "rulespec_be": rulespec,
    }


class _FakeDenseProgram:
    def __init__(self, module, binding):
        self.root_inputs = module.inputs["Child"]
        self.relations = ()
        # At the pinned engine Count outputs are Decimal, like Money.
        self.derived_metadata = [
            SimpleNamespace(name=name, entity="Child", dtype="decimal", period="month")
            for name in binding["variables"]
        ]

    def execute(self, *, start, end, period_kind, inputs, outputs):
        assert (start, end, period_kind) == (
            "2026-01-01",
            "2026-01-31",
            "calendar_month",
        )
        rows = len(next(iter(inputs.values())))
        return {"outputs": {name: np.ones(rows, dtype=np.float64) for name in outputs}}


def _stub_dense_programs(monkeypatch, bindings):
    surface = load_axiom_input_surface(_SURFACE)
    programs = {
        row["rulespec_path"]: _FakeDenseProgram(
            surface.modules[row["rulespec_path"]], row
        )
        for row in bindings["bindings"]
    }

    def from_file(module, *, rulespec_roots, entity):
        if entity != "Child":
            raise ValueError(
                f"dense compilation could not find derived outputs for entity `{entity}`"
            )
        return programs[module.relative_to(rulespec_roots[0]).as_posix()]

    monkeypatch.setattr(
        AxiomEngine,
        "_import_engine",
        staticmethod(
            lambda: SimpleNamespace(
                CompiledDenseProgram=SimpleNamespace(from_file=from_file)
            )
        ),
    )


@pytest.fixture(scope="module")
def fixture_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("be-4b")
    return (*_synthetic_inputs(root), root / "graph-store")


@pytest.mark.parametrize(
    "mutant",
    [
        pytest.param(None, id="all-roots-closed"),
        pytest.param("drop_default", id="missing-default"),
        pytest.param("drop_slice_column", id="missing-frame-column"),
    ],
)
def test_family_benefits_closure_run(fixture_inputs, monkeypatch, mutant):
    packaged, sources, store_path = fixture_inputs
    spec = deepcopy(packaged)
    resources = spec["resources"]
    _stub_dense_programs(monkeypatch, resources["axiom_rules_bindings"])
    closure = resources["axiom_input_closure"]
    graph = resources["transport_graph"]
    solver = next(node for node in graph["nodes"] if node["id"] == "be.calibrate")
    solver["params"] = {"epochs": 1, "learning_rate": 0.01, "mass": "free"}
    if mutant == "drop_default":
        default = next(
            entry for entry in closure["entries"] if entry["class"] == "defaulted"
        )
        closure["entries"].remove(default)
        _replace_resource(spec, "axiom_input_closure", closure)
    if mutant == "drop_slice_column":
        evidence = next(node for node in graph["nodes"] if node["id"] == _CLOSURE_NODE)
        person = next(item for item in evidence["inputs"] if item["entity"] == "person")
        person["columns"].remove("belgium_family_benefits_region")
    _replace_resource(spec, "transport_graph", graph)

    prepared = prepare_transport_build(spec, sources=sources)
    store = ContentStore(store_path, codecs=prepared.registry.codecs)
    manifest = run_graph(
        compile_graph(through(prepared.graph, _BATTERY)),
        kernels=prepared.registry.kernels,
        store=store,
        sources=sources,
        retain_populations=("be.terminal",),
    )
    artifact = manifest.nodes[_CLOSURE_NODE].opaque_artifacts["axiom_input_closure"]
    partition = json.loads(store.load_bytes(artifact))
    artifact = manifest.nodes[_BATTERY].opaque_artifacts["gate_report"]
    report = json.loads(store.load_bytes(artifact))
    gate = next(
        row
        for row in report["report"]["outcomes"]
        if row["id"] == "release_input_coverage"
    )
    modules = partition["modules"]
    assert len(modules) == 12
    assert sum(len(row["roots"]) for row in modules) == 277
    for row in modules:
        assert sum(partition_counts(row).values()) == len(row["roots"])
        assert row["unmapped_entity"] == row["unexpected"] == []

    if mutant == "drop_default":
        root = f"Child.{default['input']}"
        assert [name for row in modules for name in row["gap"]] == [root]
        assert gate["status"] == "failed"
        assert any(f"gap {root}" in message for message in gate["failures"])
    elif mutant == "drop_slice_column":
        root = "Child.belgium_family_benefits_region"
        assert [name for row in modules for name in row["frame_missing"]] == [root]
        assert gate["status"] == "failed"
        assert any(
            root in message and "frame slice lacks" in message
            for message in gate["failures"]
        )
    else:
        assert partition["check"] == []
        assert not any(row["gap"] or row["frame_missing"] for row in modules)
        assert {
            f"be.rules.{row['id']}"
            for row in resources["axiom_rules_bindings"]["bindings"]
        } <= set(manifest.nodes)
        assert (
            partition["engine"]["declared_commit"]
            == partition["engine"]["closure_surface_commit"]
        )
        assert gate["status"] == "passed"
        assert gate["failures"] == []
        people = manifest.populations["be.terminal"].table("person")
        schemes = {
            "dutch": ("flanders_family_benefits", 0, 7),
            "brussels_bilingual": ("brussels_family_benefits", 1, 25),
            "french": ("wallonia_family_benefits", 2, 6),
            "german": ("german_speaking_community_family_benefits", 3, 25),
        }
        assert set(people["belgium_family_benefits_region"]) == {0, 1, 2, 3}
        regional = []
        for community, (program, code, age_limit) in schemes.items():
            domicile = people["community_code"].eq(community)
            np.testing.assert_array_equal(
                people["belgium_family_benefits_region"].eq(code), domicile
            )
            selected = domicile & people["age"].lt(age_limit)
            np.testing.assert_array_equal(
                people[f"{program}_child_candidate"], selected
            )
            np.testing.assert_array_equal(people[f"receives_{program}"], selected)
            regional.append(selected)
        np.testing.assert_array_equal(
            people["belgium_family_benefits_child_candidate"],
            np.logical_or.reduce(regional),
        )
        assert not people["belgium_lgaf_child_candidate"].any()
        assert report["enforcement"]["artifact_permitted"] is False
        with pytest.raises(NodeRejectedError, match="blocking gate report"):
            run_graph(
                compile_graph(through(prepared.graph, _EXPORT)),
                kernels=prepared.registry.kernels,
                store=store,
                sources=sources,
                retain_populations=(),
            )


_ADULT_BANDS = ("not_enrolled", "upper_secondary", "tertiary")


def _real_engine_rows(mapping, keys):
    """Encode one person row per (age, enrolment) key, as the closure node does."""
    ages, enrolment = zip(*keys, strict=True)
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(keys) + 1, dtype=np.int64),
            "person_household_id": 1,
            "age": ages,
            "education_enrollment": enrolment,
        }
    )
    household = pd.DataFrame({"household_id": [1]})
    return mapping.encode({"person": person, "household": household}).tables["person"]


def _real_engine_run(engine, rulespec, closure, encoded, path, output, staged=()):
    """One bound module's January 2026 output on encoded rows plus closure defaults.

    ``staged`` names defaulted roots the graph produces itself; the rows carry
    them, so their defaults are left out.
    """
    program = engine.CompiledDenseProgram.from_file(
        rulespec / path, rulespec_roots=(rulespec,), entity="Child"
    )
    defaults = closure.defaults(path, "Child")
    assert set(staged) <= set(defaults), path
    defaults = {name: value for name, value in defaults.items() if name not in staged}
    inputs = _batch_from_table(apply_defaults(encoded, defaults), program.root_inputs)
    assert set(inputs) == set(program.root_inputs), path
    result = program.execute(
        start="2026-01-01",
        end="2026-01-31",
        period_kind="calendar_month",
        inputs=inputs,
        outputs=[output],
    )
    return np.asarray(result["outputs"][output])


@pytest.fixture
def real_engine(tmp_path):
    """The pinned engine, the committed RuleSpec modules and the BE resources.

    Local only: CI skips these tests because it installs no engine.
    """
    engine = pytest.importorskip("axiom_rules_engine")
    resources = load_transport_spec("be")["resources"]
    return SimpleNamespace(
        engine=engine,
        rulespec=_extract_rulespec(tmp_path),
        closure=InputClosure.from_dict(resources["axiom_input_closure"]),
        mapping=ConceptMapping.from_dict(resources["concept_mapping"]),
    )


@pytest.mark.parametrize(
    ("path", "output"),
    [
        (
            "be-bru/statutes/family_benefits/eligibility.yaml",
            "brussels_family_benefits_child_entitlement",
        ),
        (
            "be-dg/statutes/family_benefits/eligibility.yaml",
            "german_speaking_community_family_benefits_statutory_base_entitlement",
        ),
    ],
)
def test_real_engine_family_benefits_eligibility(real_engine, path, output):
    """Brussels and German-speaking entitlement in January 2026, locally."""
    expected = {(age, band): 1 for age in (5, 17) for band in ENROLLMENT_DOMAIN}
    expected.update(
        {
            (age, band): int(band != "not_enrolled")
            for age in range(18, 25)
            for band in _ADULT_BANDS
        }
    )
    expected.update({(25, band): 0 for band in ENROLLMENT_DOMAIN})
    encoded = _real_engine_rows(real_engine.mapping, list(expected))
    actual = _real_engine_run(
        real_engine.engine,
        real_engine.rulespec,
        real_engine.closure,
        encoded,
        path,
        output,
    )
    assert dict(zip(expected, actual.tolist(), strict=True)) == expected


@pytest.mark.parametrize(
    ("path", "output", "any_enrolment_below"),
    [
        # Article 8 section 2: every child under 18, then to 25 only as a
        # pupil, student, intern or school leaver (the enrolment binding). The
        # closure keeps the support-need and birth-month routes closed.
        (
            "be-vlg/statutes/family_benefits/eligibility.yaml",
            "flanders_family_benefits_child_entitlement",
            18,
        ),
        # Article 5: every child whose age on 31 August is under 18, then to 21
        # while no government obstacle applies (closed as true), then to 25 only
        # in qualifying courses (the enrolment binding).
        (
            "be-wal/statutes/family_benefits/eligibility.yaml",
            "wallonia_family_benefits_child_entitlement",
            21,
        ),
    ],
)
def test_real_engine_flanders_and_wallonia_eligibility(
    real_engine, path, output, any_enrolment_below
):
    """Flemish and Walloon entitlement in January 2026, locally.

    The graph selects Flemish children under 7 and Walloon children under 6 on
    1 January 2026 (BE-MC10). The modules have no cohort cut, so ages 6 and 7
    sit inside their windows. The older ages pin the age and enrolment windows,
    so a flipped closure default changes a cell.
    """
    expected = {}
    for age in (0, 3, 5, 6, 7, 17, 18, 20, 21, 24, 25):
        bands = _ADULT_BANDS if 18 <= age < 25 else ENROLLMENT_DOMAIN
        for band in bands:
            if age < any_enrolment_below:
                expected[(age, band)] = 1
            else:
                expected[(age, band)] = int(age < 25 and band != "not_enrolled")
    encoded = _real_engine_rows(real_engine.mapping, list(expected))
    actual = _real_engine_run(
        real_engine.engine,
        real_engine.rulespec,
        real_engine.closure,
        encoded,
        path,
        output,
    )
    assert dict(zip(expected, actual.tolist(), strict=True)) == expected


def test_real_engine_regional_bridge_routes_by_region_code(real_engine):
    """The bridge returns the chosen scheme's eligible amount, and 0 for code 99.

    The graph's region node gives each staged person a code from 0 to 3, which
    replaces the closure's default of 99.
    """
    schemes = {
        0: (
            "be-vlg/statutes/family_benefits/eligibility.yaml",
            "flanders_family_benefits_eligible_monthly_amount",
        ),
        1: (
            "be-bru/statutes/family_benefits/eligibility.yaml",
            "brussels_family_benefits_eligible_monthly_amount",
        ),
        2: (
            "be-wal/statutes/family_benefits/eligibility.yaml",
            "wallonia_family_benefits_eligible_monthly_amount",
        ),
        3: (
            "be-dg/statutes/family_benefits/eligibility.yaml",
            "german_speaking_community_family_benefits_eligible_monthly_amount",
        ),
    }
    keys = [(age, "primary") for age in (0, 3, 5, 10)]
    keys += [(age, band) for age in (17, 20, 24) for band in _ADULT_BANDS]
    codes = np.array([0, 1, 2, 3, 99], dtype=np.int64)
    encoded = _real_engine_rows(
        real_engine.mapping, [key for key in keys for _ in codes]
    )
    region = np.tile(codes, len(keys))
    run = partial(
        _real_engine_run,
        real_engine.engine,
        real_engine.rulespec,
        real_engine.closure,
    )
    bridge = run(
        encoded.assign(belgium_family_benefits_region=region),
        "be/statutes/family_benefits/regional_routing.yaml",
        "belgium_family_benefits_eligibility_gated_monthly_amount",
        staged=("belgium_family_benefits_region",),
    )
    for code, (path, output) in schemes.items():
        chosen = region == code
        scheme = run(encoded, path, output)[chosen]
        np.testing.assert_allclose(bridge[chosen], scheme, err_msg=output)
        assert (scheme > 0).any(), output
    assert not bridge[region == 99].any()
