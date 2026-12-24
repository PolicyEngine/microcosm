"""US Chronicle feed pin, scope file and feed builder.

``us/chronicle_feed.json`` pins the feed the US target registry compiles
from; ``us/chronicle_feed_scope.json`` names the Chronicle package and build
year for every (record set, period) pair; ``tools/build_us_chronicle_feed.py``
rebuilds the feed from those two. These tests pin the declaration, gate the
parity resources against it, check the scope file's shape, and drive the
builder against a fake Chronicle command.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import textwrap
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.us_runtime import chronicle_feed
from microcosm.build.us_runtime.chronicle_feed import (
    load_us_chronicle_feed,
    us_chronicle_feed_scope_sha256,
)
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL
from test_support.git_repositories import NO_BACKGROUND_MAINTENANCE
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

_ROOT = _TEST_PATHS.repository
_CHRONICLE_COMMIT = "54378082153bd53c80a3edb230e3bab53cd5372d"
_FACTS_SHA256 = "3b10aa4571220e634cd3b11f5096094eb8cd6a06775ed71c89525ce44b4b433e"
_SCHEMA_SHA256 = "acd33a091cd8d192be5d264e3e94c13e00afb6fd1972e57d4576ac55a54f6970"


def _load_tool(name: str):
    path = _ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _us_resource(name: str) -> dict:
    return json.loads(files("microcosm.build.us").joinpath(name).read_text())


def test_pin_records_the_rebuilt_bare_feed() -> None:
    pin = load_us_chronicle_feed()
    raw = files("microcosm.build.us").joinpath("chronicle_feed.json").read_bytes()
    assert pin.source_repo == "PolicyEngine/chronicle"
    assert pin.source_commit == _CHRONICLE_COMMIT
    assert pin.scope == "us_fiscal_targets"
    assert pin.fact_row_count == 85124
    assert pin.facts_sha256 == _FACTS_SHA256
    assert pin.consumer_fact_schema_versions == ("chronicle.consumer_fact.v5",)
    assert pin.consumer_fact_schema_sha256 == _SCHEMA_SHA256
    assert pin.is_bare_feed
    assert pin.manifest_sha256 is None
    assert pin.artifact_schema_version is None
    assert pin.scope_sha256 == us_chronicle_feed_scope_sha256()
    assert pin.resource_sha256 == hashlib.sha256(raw).hexdigest()
    assert pin.resource_size_bytes == len(raw)
    assert pin.to_dict()["consumer_fact_schema_versions"] == [
        "chronicle.consumer_fact.v5"
    ]


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("facts_sha256", "not-a-digest", "facts_sha256"),
        ("consumer_fact_schema_sha256", "a" * 63, "consumer_fact_schema_sha256"),
        ("source_commit", "c5e5bf8", "source_commit"),
        ("fact_row_count", True, "fact_row_count"),
        ("country", "uk", "country"),
        ("scope", "uk_calibration", "scope"),
        ("scope_sha256", "0" * 64, "scope_sha256 does not match"),
        ("manifest_sha256", "A" * 64, "manifest_sha256"),
        ("manifest_sha256", "a" * 64, "both be set"),
        ("artifact_schema_version", "policyengine_ledger.consumer_artifact.v2", "both"),
        ("build", "  ", "build"),
        ("consumer_fact_schema_versions", [], "consumer_fact_schema_versions"),
    ],
)
def test_pin_rejects_malformed_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
    bad_value: object,
    message: str,
) -> None:
    raw = json.loads(chronicle_feed._feed_path().read_text())
    raw[field] = bad_value
    path = tmp_path / "pin.json"
    path.write_text(json.dumps(raw))
    monkeypatch.setattr(chronicle_feed, "_feed_path", lambda: path)
    with pytest.raises(ValueError, match=message):
        chronicle_feed.load_us_chronicle_feed()


@pytest.mark.parametrize(
    "versions",
    [
        ["chronicle.consumer_fact.v6"],
        ["chronicle.consumer_fact.v3", "chronicle.consumer_fact.v6"],
    ],
    ids=["undeclared_only", "declared_and_undeclared"],
)
def test_pin_rejects_an_undeclared_row_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, versions: list[str]
) -> None:
    """A pin naming a row contract chronicle_epoch does not declare is refused."""
    raw = json.loads(chronicle_feed._feed_path().read_text())
    raw["consumer_fact_schema_versions"] = versions
    path = tmp_path / "pin.json"
    path.write_text(json.dumps(raw))
    monkeypatch.setattr(chronicle_feed, "_feed_path", lambda: path)

    with pytest.raises(ValueError) as refusal:
        chronicle_feed.load_us_chronicle_feed()

    message = str(refusal.value)
    assert "['chronicle.consumer_fact.v6']" in message
    assert "microcosm.build.chronicle_epoch" in message


def test_pin_rejects_an_unsupported_artifact_schema(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = json.loads(chronicle_feed._feed_path().read_text())
    raw["manifest_sha256"] = "a" * 64
    raw["artifact_schema_version"] = "not.a.consumer.artifact"
    path = tmp_path / "pin.json"
    path.write_text(json.dumps(raw))
    monkeypatch.setattr(chronicle_feed, "_feed_path", lambda: path)
    with pytest.raises(ValueError, match="artifact_schema_version is unsupported"):
        chronicle_feed.load_us_chronicle_feed()


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (["chronicle.consumer_fact.v6"], "['chronicle.consumer_fact.v6']"),
        (["chronicle.consumer_fact.v4"], "consumer_fact_schema_versions"),
        (
            ["chronicle.consumer_fact.v3", "chronicle.consumer_fact.v4"],
            "consumer_fact_schema_versions",
        ),
    ],
    ids=["undeclared", "not_in_the_pin", "pin_lists_fewer"],
)
def test_parity_generator_holds_the_rows_row_contracts_to_the_pin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rows: list[str],
    message: str,
) -> None:
    """The target-parity generator checks the rows it compiles, as the release does.

    It holds the feed to the committed pin by digest and writes committed
    files, so on the pinned feed the rows must carry exactly the pin's
    ``consumer_fact_schema_versions``; the refusal comes before any compile
    or write.
    """
    generator = _load_tool("build_us_target_parity_manifest")
    feed = tmp_path / "consumer_facts.jsonl"
    feed.write_text(
        "".join(
            json.dumps({"aggregate_fact_key": f"fact-{index}", "schema_version": row})
            + "\n"
            for index, row in enumerate(rows)
        )
    )
    facts_sha256 = hashlib.sha256(feed.read_bytes()).hexdigest()
    pin = SimpleNamespace(
        facts_sha256=facts_sha256,
        consumer_fact_schema_versions=("chronicle.consumer_fact.v3",),
    )
    monkeypatch.setattr(generator, "EXPECTED_FEED_SHA256", facts_sha256)
    monkeypatch.setattr(generator, "load_us_chronicle_feed", lambda: pin)
    monkeypatch.setattr(generator, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(generator, "FEED_FAMILIES_PATH", tmp_path / "families.json")

    def build_manifest(*args, **kwargs):
        raise AssertionError("the rows reached the manifest build")

    monkeypatch.setattr(generator, "build_manifest", build_manifest)
    monkeypatch.setattr(sys, "argv", ["generator", "--ledger-facts", str(feed)])

    with pytest.raises(ValueError, match=re.escape(message)):
        generator.main()

    assert not (tmp_path / "manifest.json").exists()


def test_parity_resources_and_generator_restate_the_pin() -> None:
    pin = load_us_chronicle_feed()
    manifest = _us_resource("target_parity_manifest.json")
    feed_families = _us_resource("target_parity_feed_families.json")
    generator = _load_tool("build_us_target_parity_manifest")
    assert feed_families["feed_sha256"] == pin.facts_sha256
    assert manifest["reference"]["feed_sha256"] == pin.facts_sha256
    assert generator.EXPECTED_FEED_SHA256 == pin.facts_sha256
    assert feed_families["feed"] == generator.DEFAULT_FEED_NAME
    assert manifest["reference"]["feed"] == generator.DEFAULT_FEED_NAME
    assert generator.DEFAULT_FEED_PATH.name == generator.DEFAULT_FEED_NAME
    # 32 and 64 until one national row held each column (microcosm#1760): the
    # filing-season and state_2023 IRS SOI families bind no target since.
    # census_pep.v2025, the state age rows, is the third exclusion more
    # (microcosm#1528). The re-pin to Chronicle 00151520 (microcosm#1760):
    # irs_soi.table_4_3 binds no target beside Table 1.4, and the four fenced
    # families of chronicle#472 and chronicle#473 join, while two us-data
    # families leave the source-absent list.
    # 29 and 70 there; the two FNS persons families compile since
    # microcosm#1843, and the district feed adds census_acs.acs1_2024, the
    # ACS district age bands and households, to the exclusions
    # (microcosm#1731).
    # 31 and 69 there; BEA's employer health premiums compile since
    # microcosm#2345.
    assert manifest["reference"]["compiled_families"] == "32"
    assert manifest["reference"]["reviewed_exclusions"] == "68"


#: The dimension values the pinned feed labels more than one way, as the
#: generator records them in the feed-family inventory. microcosm#1343 gave
#: adjusted gross income ``under_1`` and ``all`` and age ``85_plus`` one label
#: each. The age_20 and age_21 pairs (Census projections against ACS B01001)
#: had two labels each until the re-pin to Chronicle 13294b93 (microcosm#1760),
#: whose feed labels no dimension value more than one way.
_REVIEWED_FEED_LABEL_VARIANTS: dict[str, dict[str, list[str]]] = {}


def test_feed_inventory_lists_only_the_reviewed_label_variants() -> None:
    """Runs in CI without the feed. A re-pin regenerates the inventory from its
    feed (the inventory restates the pinned digest), so a re-pin built on a
    Chronicle commit without the microcosm#1343 label commits lists those
    values here again and fails, and so does any new dimension value with two
    labels until it is reviewed."""
    feed_families = _us_resource("target_parity_feed_families.json")
    variants = feed_families["dimension_value_label_variants"]
    for dimension_id, value_id in (
        ("us:statutes/26/62#adjusted_gross_income", "under_1"),
        ("us:statutes/26/62#adjusted_gross_income", "all"),
        ("age", "85_plus"),
    ):
        assert value_id not in variants.get(dimension_id, {})
    assert variants == _REVIEWED_FEED_LABEL_VARIANTS


def test_scope_names_every_pinned_pair_once() -> None:
    builder = _load_tool("build_us_chronicle_feed")
    scope_path = builder.default_scope_path()
    scope = builder.load_scope(scope_path)
    raw = scope["raw"]
    assert scope["commit"] == load_us_chronicle_feed().source_commit
    # The re-pin to Chronicle 13294b93 left out the TY2023 copy of the W-2
    # tips table, whose TY2020 pair is in the scope (microcosm#1760). The move
    # of the SOI state, US and district rows to tax year 2023 (microcosm#1760)
    # replaced each TY2022 pair with its TY2023 twin and left out the 51
    # TY2022 state AGI-band pairs, whose TY2023 twins were already in the scope:
    # 654 pairs. The 51 Census Vintage 2025 state age-group pairs joined them at
    # the same commit (microcosm#1528). The re-pin to Chronicle 00151520 added
    # the 54 fenced record sets of the 2024 period of the packages of
    # chronicle#472 and chronicle#473 (microcosm#1760). The district targets
    # (microcosm#1731) added 441 at the same commit: the district file's three
    # AGI classes from $100,000 up, the 437 ACS S0101 district age record sets
    # and the ACS B11001 district households record set. The re-pin to
    # Chronicle b3e7b412 (microcosm#2147) keeps the pairs: its new rows are in
    # record sets already in the scope. At that commit microcosm#297 adds
    # 51 ACS S1501 state attainment pairs. The re-pin to Chronicle 54378082
    # (microcosm#2307) adds the TY2023 record set of itemized gifts by AGI,
    # from a package run already in the scope.
    assert len(scope["pairs"]) == 1252 == raw["pair_count"]
    # 62 package runs, plus the B4923C package in its three years (#454),
    # plus the six packages/ed_fsa packages at build year 2026 (#1074). The
    # move to tax year 2023 took six TY2022 runs out and five TY2023 runs in,
    # and the Census Vintage 2025 state age-group package joined at 2024 (#1528).
    # The five packages of chronicle#472 and chronicle#473 joined at 00151520:
    # SSA Table 5.J1 and the two HUD packages at 2024, the two FNS packages at
    # 2025 (microcosm#1760). The two ACS district packages joined at 2024
    # (microcosm#1731); the AGI classes are in the district file's 2023 run.
    # The ACS S1501 package adds one run at 2024 (microcosm#297).
    assert sum(len(p) for p in scope["runs"].values()) == 80
    assert set(scope["runs"]) == {
        2020,
        2021,
        2022,
        2023,
        2024,
        2025,
        2026,
        2027,
        2028,
        2029,
    }
    listed = [
        (e["record_set_id"], e["period_type"], e["period_value"]) for e in raw["pairs"]
    ]
    assert listed == sorted(listed), "pairs are written in sorted order"
    assert all(
        package.startswith("packages/") for package, _ in scope["pairs"].values()
    )
    assert {e["period_type"] for e in raw["pairs"]} == {
        "calendar_year",
        "fiscal_year",
        "month",
        "tax_year",
    }
    assert raw["rule"].strip()


def test_s1501_scope_keeps_only_age_25_plus_in_the_50_states_and_dc() -> None:
    scope = _us_resource("chronicle_feed_scope.json")
    package = "packages/census/acs_s1501_state_2024"
    prefix = "census_acs.acs1_2024.s1501.state_attainment_25_plus"
    pairs = [
        pair
        for pair in scope["pairs"]
        if ".s1501." in pair["record_set_id"] or pair["package"] == package
    ]
    assert len(pairs) == 51
    assert pairs == [
        {
            "record_set_id": f"{prefix}.{fips}",
            "period_type": "calendar_year",
            "period_value": "2024",
            "package_id": "census-acs-s1501-state-attainment-2024",
            "package": package,
            "build_year": 2024,
        }
        for fips in sorted(US_STATE_FIPS_TO_POSTAL)
    ]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda s: s["pairs"].append(dict(s["pairs"][0])), "listed twice"),
        (lambda s: s["runs"].pop(next(iter(s["runs"]))), "runs listing disagrees"),
        (lambda s: s.update(pair_count=1), "pair_count disagrees"),
        (lambda s: s.update(source_commit="abc"), "40-hex"),
        (lambda s: s["pairs"][0].update(package="irs_soi/table_1_4"), "packages/ path"),
    ],
    ids=["duplicate-pair", "runs-mismatch", "pair-count", "commit", "package-path"],
)
def test_load_scope_refuses_an_inconsistent_file(
    tmp_path: Path, mutate, message: str
) -> None:
    builder = _load_tool("build_us_chronicle_feed")
    scope = json.loads(builder.default_scope_path().read_text())
    mutate(scope)
    path = tmp_path / "scope.json"
    path.write_text(json.dumps(scope))
    with pytest.raises(ValueError, match=message):
        builder.load_scope(path)


_FAKE_CHRONICLE = textwrap.dedent(
    '''
    """Stand-in for the chronicle CLI: bundles come from a fixture file."""
    import hashlib, json, os, shutil, sys
    from pathlib import Path

    fixture = json.loads(Path(os.environ["FAKE_CHRONICLE_FIXTURE"]).read_text())
    args = sys.argv[1:]

    def option(name, multi=False):
        values = [args[i + 1] for i, a in enumerate(args) if a == name]
        return values if multi else values[0]

    if args[0] == "build-bundle":
        year = option("--year")
        out = Path(option("--out"))
        if out.exists():
            shutil.rmtree(out)
        entries = []
        for package in option("--source", multi=True):
            target = out / "sources" / package.replace("/", "-")
            target.mkdir(parents=True)
            rows = fixture["bundles"].get(f"{package}@{year}", [])
            facts = target / "consumer_facts.jsonl"
            facts.write_text("".join(json.dumps(r, sort_keys=True) + "\\n" for r in rows))
            entries.append(
                {
                    "source": package,
                    "valid": package not in fixture.get("invalid", []),
                    "outputs": {"consumer_facts": str(facts)},
                }
            )
        (out / "source_packages.json").write_text(
            json.dumps({"year": int(year), "source_packages": entries})
        )
    elif args[0] == "build-consumer-artifact":
        out = Path(option("--out"))
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        payload = Path(option("--facts")).read_bytes()
        (out / "consumer_facts.jsonl").write_bytes(payload)
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "policyengine_ledger.consumer_artifact.v2",
                    "facts_sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        )
    else:
        raise SystemExit(f"unknown command {args[0]}")
    '''
)


def _row(key: str, record_set: str, period_type: str, period_value, value) -> dict:
    return {
        "aggregate_fact_key": key,
        "layout": {"record_set_id": record_set},
        "period": {"type": period_type, "value": period_value},
        "value": value,
    }


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *NO_BACKGROUND_MAINTENANCE, "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def chronicle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A clean git checkout, a fake chronicle command and a two-package fixture."""

    root = tmp_path / "chronicle"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "test")
    (root / "README").write_text("fixture\n")
    _git(root, "add", "README")
    _git(root, "commit", "-q", "-m", "fixture")
    commit = _git(root, "rev-parse", "HEAD")

    fixture = {
        "bundles": {
            "packages/a/one@2023": [
                _row("k2", "rs.a", "tax_year", 2023, 10),
                # Out of scope: a record set the scope does not keep.
                _row("k9", "rs.z", "tax_year", 2023, 99),
                # Scoped to packages/b/two@2024, so this copy must be ignored.
                _row("k1", "rs.b", "calendar_year", 2024, 777),
            ],
            "packages/b/two@2024": [_row("k1", "rs.b", "calendar_year", 2024, 20)],
        }
    }
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(json.dumps(fixture))
    monkeypatch.setenv("FAKE_CHRONICLE_FIXTURE", str(fixture_path))
    fake = tmp_path / "fake_chronicle.py"
    fake.write_text(_FAKE_CHRONICLE)

    scope = {
        "version": 1,
        "country": "us",
        "source_repo": "PolicyEngine/chronicle",
        "source_commit": commit,
        "rule": "fixture",
        "pair_count": 2,
        "runs": {"2023": ["packages/a/one"], "2024": ["packages/b/two"]},
        "pairs": [
            {
                "record_set_id": "rs.a",
                "period_type": "tax_year",
                "period_value": "2023",
                "package_id": "a-one",
                "package": "packages/a/one",
                "build_year": 2023,
            },
            {
                "record_set_id": "rs.b",
                "period_type": "calendar_year",
                "period_value": "2024",
                "package_id": "b-two",
                "package": "packages/b/two",
                "build_year": 2024,
            },
        ],
    }
    scope_path = tmp_path / "scope.json"
    scope_path.write_text(json.dumps(scope))
    return {
        "root": root,
        "commit": commit,
        "fixture": fixture,
        "fixture_path": fixture_path,
        "scope": scope,
        "scope_path": scope_path,
        "command": f"{sys.executable} {fake}",
    }


def _build(chronicle: dict, out: Path, *extra: str) -> dict:
    builder = _load_tool("build_us_chronicle_feed")
    assert (
        builder.main(
            [
                "--chronicle-root",
                str(chronicle["root"]),
                "--out",
                str(out),
                "--scope",
                str(chronicle["scope_path"]),
                "--chronicle-command",
                chronicle["command"],
                *extra,
            ]
        )
        == 0
    )
    return json.loads((out / "receipt.json").read_text())


def test_builder_keeps_each_scoped_pair_from_its_own_run_and_is_deterministic(
    chronicle: dict, tmp_path: Path
) -> None:
    first = _build(chronicle, tmp_path / "run-1")
    lines = (tmp_path / "run-1" / "consumer_facts.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["aggregate_fact_key"] for r in rows] == ["k1", "k2"]
    assert [r["value"] for r in rows] == [20, 10]
    assert first["row_count"] == 2
    assert first["pair_count"] == 2
    assert first["source_commit"] == chronicle["commit"]
    assert [run["year"] for run in first["runs"]] == [2023, 2024]
    assert "--source packages/a/one" in first["runs"][0]["command"]
    assert (
        first["facts_sha256"]
        == hashlib.sha256(
            (tmp_path / "run-1" / "consumer_facts.jsonl").read_bytes()
        ).hexdigest()
    )
    assert first["artifact"]["facts_sha256"] == first["facts_sha256"]
    assert (
        first["artifact"]["artifact_schema_version"]
        == "policyengine_ledger.consumer_artifact.v2"
    )
    assert len(first["artifact"]["manifest_sha256"]) == 64

    second = _build(chronicle, tmp_path / "run-2", "--skip-artifact")
    assert second["facts_sha256"] == first["facts_sha256"]
    assert second["artifact"] is None
    assert (tmp_path / "run-2" / "consumer_facts.jsonl").read_bytes() == (
        tmp_path / "run-1" / "consumer_facts.jsonl"
    ).read_bytes()


def test_builder_refuses_to_overwrite_without_replace(
    chronicle: dict, tmp_path: Path
) -> None:
    _build(chronicle, tmp_path / "run", "--skip-artifact")
    with pytest.raises(SystemExit, match="pass --replace"):
        _build(chronicle, tmp_path / "run", "--skip-artifact")
    _build(chronicle, tmp_path / "run", "--skip-artifact", "--replace")


def test_builder_refuses_a_pair_no_run_emits(chronicle: dict, tmp_path: Path) -> None:
    chronicle["fixture"]["bundles"]["packages/b/two@2024"] = []
    chronicle["fixture_path"].write_text(json.dumps(chronicle["fixture"]))
    with pytest.raises(SystemExit, match=r"1 scoped pairs produced no row"):
        _build(chronicle, tmp_path / "run", "--skip-artifact")


def test_builder_refuses_conflicting_bytes_under_one_fact_key(
    chronicle: dict, tmp_path: Path
) -> None:
    chronicle["fixture"]["bundles"]["packages/a/one@2023"].append(
        _row("k2", "rs.a", "tax_year", 2023, 11)
    )
    chronicle["fixture_path"].write_text(json.dumps(chronicle["fixture"]))
    with pytest.raises(SystemExit, match=r"aggregate_fact_key k2 appears twice"):
        _build(chronicle, tmp_path / "run", "--skip-artifact")


def test_builder_refuses_a_package_chronicle_marked_invalid(
    chronicle: dict, tmp_path: Path
) -> None:
    chronicle["fixture"]["invalid"] = ["packages/a/one"]
    chronicle["fixture_path"].write_text(json.dumps(chronicle["fixture"]))
    with pytest.raises(SystemExit, match=r"marked 'packages/a/one' invalid"):
        _build(chronicle, tmp_path / "run", "--skip-artifact")


def test_builder_refuses_the_wrong_commit_or_a_dirty_tree(
    chronicle: dict, tmp_path: Path
) -> None:
    chronicle["scope"]["source_commit"] = "0" * 40
    chronicle["scope_path"].write_text(json.dumps(chronicle["scope"]))
    with pytest.raises(SystemExit, match="not the scope's commit"):
        _build(chronicle, tmp_path / "run", "--skip-artifact")

    chronicle["scope"]["source_commit"] = chronicle["commit"]
    chronicle["scope_path"].write_text(json.dumps(chronicle["scope"]))
    (chronicle["root"] / "stray.txt").write_text("uncommitted\n")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        _build(chronicle, tmp_path / "run", "--skip-artifact")


def test_slim_builds_the_same_feed(chronicle: dict, tmp_path: Path) -> None:
    full = _build(chronicle, tmp_path / "full", "--skip-artifact")
    slim = _build(chronicle, tmp_path / "slim", "--skip-artifact", "--slim")
    assert slim["facts_sha256"] == full["facts_sha256"]
    assert all(run["command"].endswith("--slim") for run in slim["runs"])
    assert not any("--slim" in run["command"] for run in full["runs"])


@pytest.mark.parametrize(
    "field, wrong",
    [
        ("source_commit", "0" * 40),
        ("scope_sha256", "0" * 64),
        ("fact_row_count", 3),
        # The pin's loader refuses a count that isn't a whole number.
        ("fact_row_count", 2.0),
        ("facts_sha256", "0" * 64),
    ],
)
def test_builder_holds_the_feed_to_its_pin(
    chronicle: dict, tmp_path: Path, field: str, wrong: object
) -> None:
    receipt = _build(chronicle, tmp_path / "first", "--skip-artifact")
    pin = {
        "source_commit": receipt["source_commit"],
        "scope_sha256": receipt["scope_sha256"],
        "fact_row_count": receipt["row_count"],
        "facts_sha256": receipt["facts_sha256"],
    }
    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps(pin))
    _build(chronicle, tmp_path / "same", "--skip-artifact", "--pin", str(pin_path))

    pin_path.write_text(json.dumps({**pin, field: wrong}))
    out = tmp_path / "different"
    with pytest.raises(SystemExit, match=f"{field}: pinned {wrong}, built "):
        _build(chronicle, out, "--skip-artifact", "--pin", str(pin_path))
    # A new pin is read from these two files.
    assert (out / "consumer_facts.jsonl").is_file()
    built = json.loads((out / "receipt.json").read_text())
    assert built["facts_sha256"] == receipt["facts_sha256"]


def test_the_feed_workflow_reads_both_pins_and_runs_when_they_change() -> None:
    workflow = (_ROOT / ".github/workflows/us-chronicle-feed.yml").read_text()
    us = "packages/microcosm-build/src/microcosm/build/us"
    assert f"          us={us}\n" in workflow
    diff = workflow.split("git diff --name-only HEAD^1 HEAD -- \\\n")[1]
    watched = [
        line.strip(' "\\)').replace("$us", us)
        for line in diff.split(')"\n')[0].splitlines()
    ]
    assert set(watched) == {
        ".github/workflows/us-chronicle-feed.yml",
        "tools/build_us_chronicle_feed.py",
        *(
            f"{us}/{stem}{suffix}.json"
            for stem in ("chronicle_feed", "chronicle_county_facts")
            for suffix in ("", "_scope")
        ),
    }
    assert all((_ROOT / path).is_file() for path in watched)
    # GitHub reads a `paths` filter against 300 changed files at most.
    assert "paths:" not in workflow
    assert "feed: [chronicle_feed, chronicle_county_facts]" in workflow
    assert f"      US: {us}\n" in workflow
    assert '--scope "$US/${FEED}_scope.json"' in workflow
    assert '--pin "$US/$FEED.json"' in workflow
    assert "secrets." not in workflow
    # The tests that compile from a feed skip without one, so a job gives them
    # both files once they match the pins, and fails if one still skips.
    targets = workflow.split("\n  targets:\n")[1]
    assert "needs: [changes, rebuild]" in targets
    assert "\n    if:" not in targets
    assert "tools/ci_test_plan.py list" in targets
    assert "Fail if a test that reads a feed skipped" in targets
    for name in ("MICROCOSM_US_CHRONICLE_FACTS", "MICROCOSM_US_CHRONICLE_COUNTY_FACTS"):
        assert f'echo "{name}=' in targets
