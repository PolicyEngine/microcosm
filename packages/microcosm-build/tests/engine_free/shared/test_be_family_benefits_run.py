"""Exercise the packaged Belgian graph and its release-input-coverage gate.

The donor is synthetic and is pinned in memory so CREATE and the donor
receipt kernel authenticate its bytes. The Chronicle input is a reduced
artifact containing unchanged Belgian FPB, Statbel, Eurostat, ONSS and RSZ fact
extracts. The exchange rate and the wage factor are re-declared for that artifact, so
be.money.normalize runs. The engine-free run uses fake dense outputs, the
committed input surface and byte-exact bound modules. It exercises graph wiring,
money normalization, the pay map, both comparisons and closure evidence.
The receipt flags match the selectors because the fake grants every selected
row entitlement. The real Brussels rules give the fixture's unenrolled
20-year-olds zero entitlement.

The graph test runs one Adam step with fixture solver settings. The first real
build runs with the engineering settings in ``be/calibration_settings.json``.
Those settings fall outside the method-card rulings.
"""

import gzip
import itertools
import json
import os
import tarfile
from copy import deepcopy
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.ledger_artifact import (
    chronicle_feed_identity,
    load_ledger_consumer_artifact,
)
from microcosm.build.reference_factors import resolve_reference_factor
from microcosm.build.transport import cli as cli_module
from microcosm.build.transport.cli import prepare_transport_build, through
from microcosm.build.transport.compose import load_transport_spec
from microcosm.build.transport.evidence_contract import partition_counts
from microcosm.frame.adapters.axiom import AxiomEngine, _batch_from_table
from microcosm.frame.adapters.axiom_input_surface import load_axiom_input_surface
from microcosm.frame.concept_mapping import ConceptMapping
from microcosm.frame.concepts import ENROLLMENT_DOMAIN
from microcosm.frame.input_closure import InputClosure, apply_defaults
from microcosm.frame.transport import quantile_map
from microcosm.graph import ContentStore, NodeRejectedError, compile_graph, run_graph
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.transport_create_baseline import add_profile_columns
from test_support.microcosm_build.transport_population import (
    donor_pin,
    write_population_sources,
)
from test_support.paths import paths_for
from tools import report_be_money

_FIXTURES = paths_for("microcosm-build").tests / "fixtures"
_SURFACE = paths_for("microcosm-frame").tests / "fixtures/axiom_input_surfaces/be.json"
_CLOSURE_NODE = "be.evidence.input_closure"
_BATTERY = "be.gates.terminal"
_EXPORT = "be.export.prepare"
_COMPARISONS = {
    "be.evidence.work_income_holdouts": {
        "eurostat_d51a_c1_individual_income_tax",
        "fpb_net_mixed_income",
    },
    "be.evidence.work_income_diagnostics": {
        "fpb_gross_wages_and_salaries",
        "rsz_people_with_pay",
        "rsz_pay",
    },
}
_RSZ_COMPARED = _FIXTURES / "be_rsz_compared_facts_2025.jsonl.gz"
_FPB_WAGES = "fpb_t11_gross_wages_and_salaries_cy2024_to_cy2025_observed"
# Raw donor columns the synthetic donor lacks, in dollars. They go to the first
# person, the reference person of household 101. Each pair adds up to one money
# column of 10,824 dollars either way: 10,000 euros at the 2024 rate.
_RAW_MONEY = {
    "self_employment_income_before_lsr": 8_000.0,
    "sstb_self_employment_income_before_lsr": 2_824.0,
    "farm_operations_income": -10_824.0,
    "qualified_dividend_income": 10_000.0,
    "non_qualified_dividend_income": 824.0,
    "rental_income": -10_824.0,
    "long_term_capital_gains_before_response": -12_000.0,
    "short_term_capital_gains": 1_176.0,
    "taxable_private_pension_income": 10_000.0,
    "tax_exempt_private_pension_income": 824.0,
    "real_estate_taxes": 10_824.0,
}
# The same amounts after conversion and ageing by 1.031993, in cents.
_AGED_CENTS = {
    ("person", "nonfarm_self_employment_income"): 1_031_993,
    ("person", "farm_self_employment_income"): -1_031_993,
    ("person", "dividend_income"): 1_031_993,
    ("person", "rental_income"): -1_031_993,
    ("person", "realized_capital_gains"): -1_031_993,
    ("person", "private_pension_income"): 1_031_993,
    ("household", "property_tax"): 1_031_993,
}


def _donor_tables(tables):
    add_profile_columns(tables)
    people = tables["person"]
    people["A_ENRLW"] = 2
    people["A_FTPT"] = 0
    people["A_HSCOL"] = 0
    people["is_disabled"] = False
    for column, dollars in _RAW_MONEY.items():
        people[column] = [dollars] + [0.0] * (len(people) - 1)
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
                chunk.loc[chunk["age"] < 18, "age"] = (4, 5, 6, 17, 20)[index % 5]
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
    # The commune extract also holds the 18 region, sex and age counts for 2025.
    # A second copy of them would make each target match two facts.
    facts += gzip.decompress(
        (_FIXTURES / "be_statbel_commune_population_2025.jsonl.gz").read_bytes()
    )
    money = (_FIXTURES / "be_money_rate_and_wages_2024_2025.jsonl").read_bytes()
    facts += money
    # The pay classes, then the facts that both comparison nodes read.
    classes = gzip.decompress(
        (_FIXTURES / "be_rsz_t17_daily_wage_2025q1_q4.jsonl.gz").read_bytes()
    )
    facts += b"".join(
        line
        for line in classes.splitlines(keepends=True)
        if json.loads(line)["period"]["value"] == "2025-Q1"
    )
    # FPB's 2025 wages are in the money extract too. A repeat would match twice.
    held = set(money.splitlines())
    comparators = (_FIXTURES / "be_work_income_comparators.jsonl").read_bytes()
    repeated = [line for line in comparators.splitlines() if line in held]
    assert len(repeated) == 1
    facts += b"".join(
        line + b"\n" for line in comparators.splitlines() if line not in held
    )
    facts += gzip.decompress(_RSZ_COMPARED.read_bytes())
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
    _redeclare_money(spec, artifact, feed)
    return artifact


def _redeclare_money(spec, artifact, feed):
    """Name the reduced feed in the rate and the wage factor, and nothing else.

    Both documents name the feed their facts came from, and the kernel refuses
    another. No node selects the two RSZ factors, so they keep the full feed.
    """
    identity = chronicle_feed_identity(feed)
    money = spec["resources"]["money_normalization"]
    money["rate"]["feed_identity"] = deepcopy(identity)
    _replace_resource(spec, "money_normalization", money)
    aging = spec["resources"]["reference_aging"]
    aging["feed_identity"] = deepcopy(identity)
    (wages,) = (
        row for row in aging["factors"] if row["declaration"]["id"] == _FPB_WAGES
    )
    wages["declaration"]["feed_identity"] = deepcopy(identity)
    facts = load_ledger_consumer_artifact(
        artifact, feed_pin=feed, lexical_floats=True
    ).facts
    factor, wages["receipt"] = resolve_reference_factor(
        wages["declaration"], facts, identity
    )
    assert factor == wages["operational_factor"]
    _replace_resource(spec, "reference_aging", aging)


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


#: The entity each program runs on, and the one period it may run for.
_PROGRAM_PERIODS = {
    "Child": ("2025-09-01", "2025-09-30", "calendar_month"),
    "Person": ("2025-01-01", "2025-12-31", "calendar_year"),
}


class _FakeDenseProgram:
    def __init__(self, inputs, binding, extra=()):
        # The entity that holds the binding's variables. The tax module also has a
        # Household program, whose inputs only the closure evidence reads.
        self.entity = "Child" if binding.get("views") else binding["engine_entity"]
        self.root_inputs = inputs
        self.relations = ()
        period = "month" if self.entity == "Child" else "year"
        # At the pinned engine Count outputs are Decimal, like Money.
        self.derived_metadata = [
            SimpleNamespace(
                name=name, entity=self.entity, dtype="decimal", period=period
            )
            for name in dict.fromkeys((*binding["variables"], *extra))
        ]

    def execute(self, *, start, end, period_kind, inputs, outputs):
        assert (start, end, period_kind) == _PROGRAM_PERIODS[self.entity]
        rows = len(next(iter(inputs.values())))
        return {"outputs": {name: np.ones(rows, dtype=np.float64) for name in outputs}}


def _stub_dense_programs(monkeypatch, bindings, graph):
    surface = load_axiom_input_surface(_SURFACE)
    # A counterfactual names its binding in its parameters, and may ask for a
    # variable that the binding doesn't list.
    asked = {}
    for node in graph["nodes"]:
        reference = node.get("params", {}).get("engine_ref")
        if isinstance(reference, dict) and "binding" in reference:
            asked.setdefault(reference["binding"], []).extend(
                node["params"]["variables"]
            )
    assert asked.keys() == {"self_employed_contributions", "individual_income_tax"}
    programs = {
        (row["rulespec_path"], entity): _FakeDenseProgram(
            inputs, row, asked.get(row["id"], ())
        )
        for row in bindings["bindings"]
        for entity, inputs in surface.modules[row["rulespec_path"]].inputs.items()
        if inputs
    }

    def from_file(module, *, rulespec_roots, entity):
        path = module.relative_to(rulespec_roots[0]).as_posix()
        program = programs.get((path, entity))
        if program is None:
            raise ValueError(
                f"dense compilation could not find derived outputs for entity `{entity}`"
            )
        return program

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


def test_the_money_extract_is_three_recorded_artifact_lines():
    path = _FIXTURES / "be_money_rate_and_wages_2024_2025.jsonl"
    provenance = json.loads(path.with_name(path.name + ".provenance.json").read_text())
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == provenance["output_sha256"]
    recorded = [
        (row["sha256"], row["aggregate_fact_key"], row["period"], row["value"])
        for row in provenance["lines"]
    ]
    facts = [(line, json.loads(line)) for line in raw.splitlines()]
    assert recorded == [
        (
            sha256(line).hexdigest(),
            fact["aggregate_fact_key"],
            fact["period"]["value"],
            fact["value"],
        )
        for line, fact in facts
    ]
    assert {fact["assertion"] for _, fact in facts} == {"observation"}
    # The packaged files select these three facts and no other.
    resources = load_transport_spec("be")["resources"]
    (wages,) = (
        row["declaration"]
        for row in resources["reference_aging"]["factors"]
        if row["declaration"]["id"] == _FPB_WAGES
    )
    selected = [
        resources["money_normalization"]["rate"]["selector"],
        *(slot["selector"] for slot in wages["source_schedule"]),
        *(slot["selector"] for slot in wages["target_schedule"]),
    ]
    assert [row["aggregate_fact_key"] for row in selected] == [
        fact["aggregate_fact_key"] for _, fact in facts
    ]


def test_the_rsz_extract_matches_its_provenance_and_the_feed():
    provenance = json.loads(
        _RSZ_COMPARED.with_name(_RSZ_COMPARED.name + ".provenance.json").read_text()
    )
    raw = _RSZ_COMPARED.read_bytes()
    assert sha256(raw).hexdigest() == provenance["output_sha256"]
    lines = gzip.decompress(raw).splitlines(keepends=True)
    assert sha256(b"".join(lines)).hexdigest() == provenance["facts_sha256"]
    ranges = provenance["artifact_lines"]
    assert sum(last - first + 1 for first, last in ranges) == len(lines)
    assert len(lines) == provenance["line_count"] == 1072 + 2
    # A feed repin fails here until the facts are extracted again.
    resources = load_transport_spec("be")["resources"]
    for key in ("facts_sha256", "manifest_sha256"):
        assert provenance["source"][key] == resources["chronicle_feed"][key]
    # The two RSZ diagnostics read these facts and no other.
    reads = {
        fact["aggregate_fact_key"]
        for entry in resources["reference_inventory"]["resolved_reads"]
        if entry["name"] in ("rsz_people_with_pay", "rsz_pay")
        for fact in entry["operand_facts"]
    }
    held = {json.loads(line)["aggregate_fact_key"] for line in lines}
    assert held == reads


def test_the_rsz_extract_is_the_artifacts_own_lines():
    path = os.environ.get("BE_CHRONICLE_ARTIFACT")
    if not path:
        pytest.skip("BE_CHRONICLE_ARTIFACT is unset; Belgian feed audit unavailable")
    provenance = json.loads(
        _RSZ_COMPARED.with_name(_RSZ_COMPARED.name + ".provenance.json").read_text()
    )
    numbers = {
        number
        for first, last in provenance["artifact_lines"]
        for number in range(first, last + 1)
    }
    with (Path(path) / provenance["source"]["path"]).open("rb") as artifact:
        found = [
            line
            for number, line in enumerate(
                itertools.islice(artifact, max(numbers)), start=1
            )
            if number in numbers
        ]
    assert b"".join(found) == gzip.decompress(_RSZ_COMPARED.read_bytes())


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
    closure = resources["axiom_input_closure"]
    graph = resources["transport_graph"]
    _stub_dense_programs(monkeypatch, resources["axiom_rules_bindings"], graph)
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
        person["columns"].remove("belgium_lgaf_child_age_years")
    _replace_resource(spec, "transport_graph", graph)

    # The wage factor is valid from 22 December 2026 to 30 June 2027, and a new
    # run checks today's date.
    monkeypatch.setattr(cli_module, "_today", lambda: date(2026, 12, 22))
    prepared = prepare_transport_build(spec, sources=sources)
    store = ContentStore(store_path, codecs=prepared.registry.codecs)
    manifest = run_graph(
        compile_graph(through(prepared.graph, _BATTERY)),
        kernels=prepared.registry.kernels,
        store=store,
        sources=sources,
        retain_populations=("be.calibrate", "be.terminal"),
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
    assert len(modules) == 15
    assert sum(len(row["roots"]) for row in modules) == 295
    for row in modules:
        assert sum(partition_counts(row).values()) == len(row["roots"])
        assert row["unmapped_entity"] == row["unexpected"] == []

    if mutant == "drop_default":
        root = f"Child.{default['input']}"
        assert [name for row in modules for name in row["gap"]] == [root]
        assert gate["status"] == "failed"
        assert any(f"gap {root}" in message for message in gate["failures"])
    elif mutant == "drop_slice_column":
        root = "Child.belgium_lgaf_child_age_years"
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
            "dutch": ("flanders_family_benefits", 6),
            "brussels_bilingual": ("brussels_family_benefits", 25),
            "french": ("wallonia_family_benefits", 5),
            "german": ("german_speaking_community_family_benefits", 25),
        }
        assert set(people["community_code"]) == set(schemes)
        for community, (program, age_limit) in schemes.items():
            domicile = people["community_code"].eq(community)
            selected = domicile & people["age"].lt(age_limit)
            np.testing.assert_array_equal(
                people[f"{program}_child_candidate"], selected
            )
            np.testing.assert_array_equal(people[f"receives_{program}"], selected)
            # People on both sides of the cut-off, so neither side is empty.
            assert selected.any() and (domicile & ~selected).any(), community
        assert not people["belgium_lgaf_child_candidate"].any()
        tables = manifest.populations["be.terminal"]
        for (entity, column), cents in _AGED_CENTS.items():
            table = tables.table(entity)
            assert set(table[f"{column}_cents"]) == {0, cents}, column
            assert set(table[column]) == {0.0, cents / 100}, column
        before = manifest.populations["be.calibrate"].table("person")
        _check_pay(tables, before.set_index("person_id")["employment_income"])
        _check_comparisons(manifest, store, tables)
        # The donor report reads a real frame: eleven money columns, and pay.
        money = resources["money_normalization"]["columns"]
        totals = report_be_money.frame_report(tables, money)["columns"]
        assert len(totals) == 12
        profit = totals["person.nonfarm_self_employment_income"]["all"]
        loss = totals["person.farm_self_employment_income"]["all"]
        assert profit["total"] == -loss["total"] > 0
        assert report["enforcement"]["artifact_permitted"] is False
        with pytest.raises(NodeRejectedError, match="blocking gate report"):
            run_graph(
                compile_graph(through(prepared.graph, _EXPORT)),
                kernels=prepared.registry.kernels,
                store=store,
                sources=sources,
                retain_populations=(),
            )


def _check_pay(population, donor_pay):
    """Mapped pay is the shared map's answer on RSZ's five 2025-Q1 class counts."""
    people = population.table("person")
    pay = people["employment_income"].to_numpy()
    raw = donor_pay.reindex(people["person_id"]).to_numpy()
    assert set(raw) == {0, 10, 20, 30, 40, 50}
    np.testing.assert_array_equal(pay == 0, raw == 0)
    assert not set(pay) & (set(raw) - {0})
    weights = pd.Series(
        population.weights_for("household").values,
        index=population.table("household")["household_id"],
    )
    # Annual edges: 224.1 times EUR 100, 150, 200 and 300 a day.
    edges = [0, 22_410, 33_615, 44_820, 67_230, None]
    counts = np.array([129_423, 1_283_577, 1_164_596, 1_013_336, 335_930], float)
    expected = quantile_map(
        raw,
        weights.reindex(people["person_household_id"]).to_numpy(),
        [
            {"lower": lower, "upper": upper, "share": share}
            for lower, upper, share in zip(
                edges, edges[1:], counts / counts.sum(), strict=False
            )
        ],
        interpolation={"method": "pareto", "alpha": 3.429181},
    )
    np.testing.assert_allclose(pay, expected, atol=0.01, rtol=0)
    assert people["employment_income_cents"].dtype == np.int64
    np.testing.assert_allclose(
        people["employment_income_cents"], pay * 100, atol=0.5 + 1e-6, rtol=0
    )
    np.testing.assert_array_equal(people["people_with_pay"], (raw > 0).astype(int))


def _check_comparisons(manifest, store, population):
    """Each comparison node ran on its own rows, on the calibrated weights."""
    people = population.table("person")
    weights = pd.Series(
        population.weights_for("household").values,
        index=population.table("household")["household_id"],
    ).reindex(people["person_household_id"])
    for node_id, names in _COMPARISONS.items():
        artifact = manifest.nodes[node_id].opaque_artifacts["comparison"]
        document = json.loads(store.load_bytes(artifact))
        assert {row["name"] for row in document["comparisons"]} == names
        assert document["weight_kind"] == "calibrated"
        for row in document["comparisons"]:
            total = float(people[row["measure"]].to_numpy() @ weights.to_numpy())
            assert row["model"] == pytest.approx(total, rel=1e-9), row["name"]
            assert row["comparator"] > 0
            # Profit and loss cancel in this donor, so net mixed income is zero.
            assert (row["model"] > 0) == (row["name"] != "fpb_net_mixed_income")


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


def _real_engine_run(engine, rulespec, closure, encoded, path, output):
    """One bound module's September 2025 output on encoded rows plus defaults."""
    program = engine.CompiledDenseProgram.from_file(
        rulespec / path, rulespec_roots=(rulespec,), entity="Child"
    )
    defaults = closure.defaults(path, "Child")
    inputs = _batch_from_table(apply_defaults(encoded, defaults), program.root_inputs)
    assert set(inputs) == set(program.root_inputs), path
    result = program.execute(
        start="2025-09-01",
        end="2025-09-30",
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
    """Brussels and German-speaking entitlement in September 2025, locally."""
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
    """Flemish and Walloon entitlement in September 2025, locally.

    The graph selects Flemish children under 6 and Walloon children under 5 on
    1 January 2025 (BE-MC10). The modules have no cohort cut, so ages 5 and 6
    sit inside their windows. The older ages pin the age and enrolment windows,
    so a flipped closure default changes a cell.
    """
    expected = {}
    for age in (0, 3, 4, 5, 6, 7, 17, 18, 20, 21, 24, 25):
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


@pytest.mark.parametrize(
    ("path", "output"),
    [
        (
            "be-vlg/statutes/family_benefits/eligibility.yaml",
            "flanders_family_benefits_eligible_monthly_amount",
        ),
        (
            "be-bru/statutes/family_benefits/eligibility.yaml",
            "brussels_family_benefits_eligible_monthly_amount",
        ),
        (
            "be-wal/statutes/family_benefits/eligibility.yaml",
            "wallonia_family_benefits_eligible_monthly_amount",
        ),
        (
            "be-dg/statutes/family_benefits/eligibility.yaml",
            "german_speaking_community_family_benefits_eligible_monthly_amount",
        ),
    ],
)
def test_real_engine_pays_entitled_children_only(real_engine, path, output):
    """Each region pays some entitled child in September 2025, locally.

    The entitlement tests above fix who is entitled. Under 18 every child is,
    and at 24 without enrolment or at 25 nobody is, in all four regions.
    """
    entitled = [(age, "primary") for age in (0, 3, 5, 10)]
    entitled += [(17, band) for band in _ADULT_BANDS]
    outside = [(24, "not_enrolled")]
    outside += [(25, band) for band in _ADULT_BANDS]
    amounts = _real_engine_run(
        real_engine.engine,
        real_engine.rulespec,
        real_engine.closure,
        _real_engine_rows(real_engine.mapping, entitled + outside),
        path,
        output,
    ).astype(np.float64)
    assert amounts.shape == (len(entitled) + len(outside),)
    assert np.isfinite(amounts).all()
    assert (amounts >= 0).all()
    assert (amounts[: len(entitled)] > 0).any()
    assert not amounts[len(entitled) :].any()
