"""Country packages are declarative resource packages, not Python runtimes."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path, PurePosixPath

import pytest

from microcosm.build.country_spec import ALLOWED_COUNTRY_RESOURCE_KINDS
from microcosm.build.spec_engine import GENERATED_LOCK_FILENAMES, load_yaml12
from test_support.paths import paths_for
from tools import build_be_transport_graph

_TEST_PATHS = paths_for("microcosm-build")

ROOT = _TEST_PATHS.repository
COUNTRY_PACKAGE_ROOT = ROOT / "packages/microcosm-build/src/microcosm/build"
SPEC_SUFFIXES = {".json", ".jsonld", ".yaml", ".yml"}
FORBIDDEN_EXECUTABLE_TOKENS = frozenset(
    {
        "callable",
        "callback",
        "entry",
        "entry_point",
        "entrypoint",
        "function",
        "handler",
        "import",
        "loader",
        "module",
        "python",
    }
)


def test__given_country_packages__then_no_python_files_are_present() -> None:
    # Given
    country_roots = _country_package_roots()

    # When
    offenders = [
        path.relative_to(ROOT).as_posix()
        for root in country_roots
        for path in root.rglob("*.py")
    ]

    # Then
    assert offenders == []


def test__given_country_packages__then_only_spec_files_are_present() -> None:
    # Given
    country_roots = _country_package_roots()

    # When
    offenders = [
        path.relative_to(ROOT).as_posix()
        for root in country_roots
        for path in root.rglob("*")
        if path.is_file() and path.suffix not in SPEC_SUFFIXES
    ]

    # Then
    assert offenders == []


def test__given_country_package_manifests__then_resources_are_local_specs() -> None:
    # Given
    country_roots = _country_package_roots()

    # When
    offenders: list[str] = []
    for root in country_roots:
        country = root.name
        manifest_path = root / "country_package.json"
        if not manifest_path.exists():
            offenders.append(f"{country}: missing country_package.json")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("country") != country:
            offenders.append(f"{country}: country mismatch")
        resource_rows = _resource_rows(manifest, country, offenders)
        resources = {path for path, _, _ in resource_rows}
        actual_files = {
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file()
        }
        generated_locks = actual_files & GENERATED_LOCK_FILENAMES
        expected_files = resources | {"country_package.json"} | generated_locks
        for generated_lock in sorted(resources & GENERATED_LOCK_FILENAMES):
            offenders.append(
                f"{country}: generated lock is an authored resource {generated_lock}"
            )
        for extra in sorted(actual_files - expected_files):
            offenders.append(f"{country}: unlisted resource {extra}")
        for resource, kind, schema_id in sorted(resource_rows):
            relative = PurePosixPath(resource)
            resource_path = root.joinpath(*relative.parts)
            if (
                relative.is_absolute()
                or resource != relative.as_posix()
                or ".." in relative.parts
            ):
                offenders.append(f"{country}: non-local resource {resource}")
            elif resource_path.suffix not in SPEC_SUFFIXES:
                offenders.append(f"{country}: non-spec resource {resource}")
            elif not resource_path.exists():
                offenders.append(f"{country}: missing resource {resource}")
            if kind not in ALLOWED_COUNTRY_RESOURCE_KINDS:
                offenders.append(f"{country}: unknown resource kind {kind}")
            if not schema_id:
                offenders.append(f"{country}: missing schema_id for {resource}")

    # Then
    assert offenders == []


def test__given_country_like_directories__then_each_has_a_manifest() -> None:
    # Given
    roots = [
        path
        for path in COUNTRY_PACKAGE_ROOT.iterdir()
        if path.is_dir() and re.fullmatch(r"[a-z]{2}", path.name)
    ]

    # When
    offenders = [
        root.relative_to(ROOT).as_posix()
        for root in roots
        if not (root / "country_package.json").exists()
    ]

    # Then
    assert offenders == []


def test__given_greenfield_country_packages__then_armenia_uses_the_typed_schema() -> (
    None
):
    # Given
    country_roots = {root.name: root for root in _country_package_roots()}

    # When
    armenia = country_roots["am"]
    manifest = json.loads(
        (armenia / "country_package.json").read_text(encoding="utf-8")
    )
    resource_kinds = {row["kind"] for row in manifest["resources"]}

    # Then
    assert {"am", "be"} <= set(country_roots)
    assert manifest["schema_version"] == 1
    assert resource_kinds == ALLOWED_COUNTRY_RESOURCE_KINDS & {
        "bundle",
        "catalogs",
        "geography",
        "legacy_json",
        "sources",
        "spine",
        "vintages",
    }


def test__given_greenfield_country_packages__then_new_zealand_uses_the_typed_schema() -> (
    None
):
    # Given
    country_roots = {root.name: root for root in _country_package_roots()}

    # When
    new_zealand = country_roots["nz"]
    manifest = json.loads(
        (new_zealand / "country_package.json").read_text(encoding="utf-8")
    )
    resource_kinds = {row["kind"] for row in manifest["resources"]}
    legacy_paths = {
        row["path"] for row in manifest["resources"] if row["kind"] == "legacy_json"
    }

    # Then
    assert manifest["schema_version"] == 1
    assert resource_kinds == ALLOWED_COUNTRY_RESOURCE_KINDS & {
        "bundle",
        "catalogs",
        "geography",
        "legacy_json",
        "sources",
        "spine",
        "vintages",
    }
    assert all(PurePosixPath(path).suffix == ".json" for path in legacy_paths)
    assert not (COUNTRY_PACKAGE_ROOT / "nz_runtime").exists()


def test__given_greenfield_country_packages__then_canada_uses_the_typed_schema() -> (
    None
):
    # Given
    country_roots = {root.name: root for root in _country_package_roots()}

    # When
    canada = country_roots["ca"]
    manifest = json.loads((canada / "country_package.json").read_text(encoding="utf-8"))
    resource_kinds = {row["kind"] for row in manifest["resources"]}
    legacy_paths = {
        row["path"] for row in manifest["resources"] if row["kind"] == "legacy_json"
    }

    # Then
    assert manifest["schema_version"] == 1
    assert resource_kinds == ALLOWED_COUNTRY_RESOURCE_KINDS & {
        "bundle",
        "catalogs",
        "geography",
        "legacy_json",
        "sources",
        "spine",
        "vintages",
    }
    assert legacy_paths == {
        "checks.json",
        "geography_spine.json",
        "mass_references.json",
        "source_stages.json",
        "target_references.json",
    }
    assert not (COUNTRY_PACKAGE_ROOT / "ca_runtime").exists()


def test__given_country_specs__then_no_python_entrypoints_are_declared() -> None:
    # Given
    specs = [
        path
        for country_root in _country_package_roots()
        for path in country_root.rglob("*")
        if path.is_file() and path.suffix in SPEC_SUFFIXES
    ]

    # When
    offenders: list[str] = []
    for path in specs:
        text = path.read_text(encoding="utf-8")
        payload = (
            json.loads(text)
            if path.suffix in {".json", ".jsonld"}
            else load_yaml12(text, source=path.relative_to(ROOT).as_posix())
        )
        _collect_executable_content(
            payload,
            path.relative_to(ROOT).as_posix(),
            offenders,
            resource_path=path.relative_to(ROOT).as_posix(),
        )

    # Then
    assert offenders == []


def test__given_schema_kernel_reference__then_it_is_not_an_entrypoint() -> None:
    assert not _looks_like_python_entrypoint("kernel:fit_qrf")


@pytest.mark.parametrize(
    ("location", "value", "refused"),
    [
        ("pkg/nz/concept_mapping.json.bindings[0]", "nz/statutes/a/b.yaml", False),
        ("pkg/be/concept_mapping.json.bindings[0]", "be-vlg/statutes/a/b.yaml", False),
        ("pkg/be/concept_mapping.json.bindings[0]", "be/statutes/a/37-10.yaml", False),
        ("pkg/nz/concept_mapping.json.bindings[0]", "dotted.module", True),
        ("pkg/nz/concept_mapping.json.bindings[0]", "dotted.module:callable", True),
        ("pkg/nz/concept_mapping.json.bindings[0]", "../outside.yaml", True),
        ("pkg/nz/concept_mapping.json.bindings[0]", "nz/statutes/a/b.py", True),
        ("pkg/nz/concept_mapping.json", "nz/statutes/a/b.yaml", True),
        ("pkg/nz/transport_graph.json.bindings[0]", "nz/statutes/a/b.yaml", True),
    ],
)
def test__given_a_concept_mapping_module__then_only_a_rulespec_path_is_data(
    location,
    value,
    refused,
) -> None:
    offenders = []
    _collect_executable_content({"module": value}, location, offenders)
    assert (f"{location}.module" in offenders) is refused


@pytest.mark.parametrize(
    ("resource_path", "document", "refused"),
    [
        (
            "packages/microcosm-build/src/microcosm/build/nz/checks.json",
            {
                "checks": [
                    {
                        "name": "exported_nonzero",
                        "parameters": {
                            "exemptions": {
                                "social_security_only_temporary_entry_class_visa_holder": (
                                    "Axiom input closure default (False): not observed."
                                ),
                            }
                        },
                    }
                ]
            },
            False,
        ),
        (
            "packages/microcosm-build/src/microcosm/build/nz/checks.json",
            {
                "checks": [
                    {
                        "name": "exported_nonzero",
                        "parameters": {
                            "exemptions": {
                                "social_security_only_temporary_entry_class_visa_holder": (
                                    "pkg.mod:callable"
                                ),
                            }
                        },
                    }
                ]
            },
            True,
        ),
        (
            "packages/microcosm-build/src/microcosm/build/nz/transport_graph.json",
            {
                "gates": [
                    {
                        "parameters": {
                            "exemptions": {
                                "social_security_only_temporary_entry_class_visa_holder": (
                                    "Axiom input closure default (False): not observed."
                                ),
                            }
                        }
                    }
                ]
            },
            True,
        ),
        (
            "packages/microcosm-build/src/microcosm/build/nz/transport_graph.json",
            {
                "pkg/nz/checks.json.checks[0].parameters.exemptions": {
                    "social_security_only_temporary_entry_class_visa_holder": (
                        "Axiom input closure default (False): not observed."
                    ),
                }
            },
            True,
        ),
        (
            "packages/microcosm-build/src/microcosm/build/nz/checks.json",
            {
                "checks[0].parameters.exemptions": {
                    "social_security_only_temporary_entry_class_visa_holder": (
                        "Axiom input closure default (False): not observed."
                    ),
                }
            },
            True,
        ),
    ],
)
def test__given_a_gate_exemption_column__then_only_structural_gates_exemptions_are_data(
    resource_path,
    document,
    refused,
) -> None:
    offenders = []
    _collect_executable_content(
        document,
        resource_path,
        offenders,
        resource_path=resource_path,
    )
    assert bool(offenders) is refused


def _partition_fact_key_roster() -> dict:
    keys = [
        "ledger.aggregate_fact.v2:" + "a" * 24,
        "ledger.aggregate_fact.v2:" + "1" * 24,
    ]
    return {
        "role": "partition",
        "member_selectors": [{"aggregate_fact_key": key} for key in keys],
        "allocation_member_keys": keys.copy(),
    }


def _signed_partition_fact_key_roster() -> dict:
    partition = _partition_fact_key_roster()
    partition["discrepancy_policy"] = {
        "kind": "signed_proportional_reconciliation",
        "max_abs": 3,
    }
    partition["positive_allocation_member_keys"] = partition["allocation_member_keys"][
        :1
    ]
    return partition


@pytest.mark.parametrize(
    "shape",
    ["all_members", "recipient_subset", "signed", "signed_positive"],
)
def test__given_typed_partition_fact_keys__then_the_roster_is_data(shape) -> None:
    partition = _partition_fact_key_roster()
    if shape == "recipient_subset":
        partition["allocation_member_keys"] = partition["allocation_member_keys"][:1]
    elif shape.startswith("signed"):
        partition = _signed_partition_fact_key_roster()
        if shape == "signed":
            del partition["positive_allocation_member_keys"]
    offenders = []
    _collect_executable_content(partition, "reference.value_operands[2]", offenders)
    assert offenders == []


@pytest.mark.parametrize(
    "defect",
    [
        "mixed",
        "callable",
        "citation",
        "outside_partition",
        "wrong_role",
        "unpinned",
        "malformed_digest",
        "duplicate_roster",
        "positive_unsigned",
        "positive_two",
        "positive_outside",
    ],
)
def test__given_untyped_partition_keys__then_entrypoint_shapes_are_rejected(
    defect,
) -> None:
    partition = _partition_fact_key_roster()
    payload = partition
    expected = "reference.allocation_member_keys[0]"
    if defect == "mixed":
        partition["allocation_member_keys"].append("dotted.module:callable")
        expected = "reference.allocation_member_keys[2]"
    elif defect == "callable":
        partition["allocation_member_keys"] = ["dotted.module:callable"]
    elif defect == "citation":
        payload = {"partition": partition, "citation": "dotted.module:callable"}
        expected = "reference.citation"
    elif defect == "outside_partition":
        payload = {"allocation_member_keys": partition["allocation_member_keys"]}
    elif defect == "wrong_role":
        partition["role"] = "base"
    elif defect == "unpinned":
        partition["allocation_member_keys"] = ["ledger.aggregate_fact.v2:" + "b" * 24]
    elif defect == "malformed_digest":
        partition["allocation_member_keys"] = ["ledger.aggregate_fact.v2:callable"]
    elif defect == "duplicate_roster":
        partition["allocation_member_keys"] = [
            partition["allocation_member_keys"][0]
        ] * 2
    else:
        payload = partition = _signed_partition_fact_key_roster()
        expected = "reference.positive_allocation_member_keys[0]"
        if defect == "positive_unsigned":
            del partition["discrepancy_policy"]
        elif defect == "positive_two":
            partition["positive_allocation_member_keys"] = partition[
                "allocation_member_keys"
            ].copy()
        else:
            partition["positive_allocation_member_keys"] = [
                "ledger.aggregate_fact.v2:" + "b" * 24
            ]
    offenders = []
    _collect_executable_content(payload, "reference", offenders)
    assert expected in offenders


def _reconciliation_receipt() -> dict:
    keys = ["ledger.aggregate_fact.v2:" + letter * 24 for letter in "abc"]
    return {
        "leaf_selectors": [{"aggregate_fact_key": key} for key in keys[:2]],
        "total_selector": {"aggregate_fact_key": keys[2]},
        "raw_fact_keys": {"leaves": {"1": keys[0], "2": keys[1]}, "total": keys[2]},
    }


def test__given_reconciliation_raw_keys_copying_their_pins__then_they_are_data() -> (
    None
):
    offenders = []
    _collect_executable_content(_reconciliation_receipt(), "receipt", offenders)
    assert offenders == []


@pytest.mark.parametrize(
    "defect",
    ["callable_total", "unpinned_leaf", "outside_receipt", "extra_field"],
)
def test__given_untyped_raw_fact_keys__then_entrypoint_shapes_are_rejected(
    defect,
) -> None:
    receipt = _reconciliation_receipt()
    raw = receipt["raw_fact_keys"]
    payload = receipt
    expected = "reference.raw_fact_keys.leaves.1"
    if defect == "callable_total":
        raw["total"] = "dotted.module:callable"
        expected = "reference.raw_fact_keys.total"
    elif defect == "unpinned_leaf":
        raw["leaves"]["2"] = "ledger.aggregate_fact.v2:" + "d" * 24
        expected = "reference.raw_fact_keys.leaves.2"
    elif defect == "outside_receipt":
        payload = {"raw_fact_keys": raw}
    else:
        raw["citation"] = "dotted.module:callable"
        expected = "reference.raw_fact_keys.citation"
    offenders = []
    _collect_executable_content(payload, "reference", offenders)
    assert expected in offenders


def test__given_ledger_selector_aggregate_fact_key_list__then_fact_ids_are_data() -> (
    None
):
    payload = {
        "target_references": [
            {
                "ledger_selector": {
                    "aggregate_fact_key": [
                        "ledger.aggregate_fact.v2:" + "a" * 24,
                        "ledger.aggregate_fact.v2:" + "b" * 24,
                    ]
                }
            }
        ]
    }
    offenders: list[str] = []
    _collect_executable_content(payload, "references", offenders)
    assert offenders == []


@pytest.mark.parametrize(
    ("defect", "expected"),
    [
        ("callable_member", "references.ledger_selector.aggregate_fact_key[1]"),
        ("malformed_digest", "references.ledger_selector.aggregate_fact_key[0]"),
        ("duplicate_key", "references.ledger_selector.aggregate_fact_key[0]"),
        ("outside_ledger_selector", "references.other.aggregate_fact_key[0]"),
    ],
)
def test__given_untyped_aggregate_fact_key_list__then_entrypoint_shapes_are_rejected(
    defect: str,
    expected: str,
) -> None:
    key_a = "ledger.aggregate_fact.v2:" + "a" * 24
    if defect == "callable_member":
        payload: dict = {
            "ledger_selector": {"aggregate_fact_key": [key_a, "pkg.mod:fn"]}
        }
    elif defect == "malformed_digest":
        payload = {
            "ledger_selector": {
                "aggregate_fact_key": ["ledger.aggregate_fact.v2:callable"]
            }
        }
    elif defect == "duplicate_key":
        payload = {"ledger_selector": {"aggregate_fact_key": [key_a, key_a]}}
    else:
        payload = {"other": {"aggregate_fact_key": [key_a]}}
    offenders: list[str] = []
    _collect_executable_content(payload, "references", offenders)
    assert expected in offenders


FACT_KEY = "ledger.aggregate_fact.v2:" + "a1" * 12
ENTRYPOINT = "dotted.module:callable"


def _offenders(payload: object, location: str = "graph") -> list[str]:
    offenders: list[str] = []
    _collect_executable_content(payload, location, offenders)
    return offenders


def _nested_text(value: object, depth: int) -> str:
    text = json.dumps(value)
    for _ in range(depth - 1):
        text = json.dumps({"text": text})
    return text


@pytest.mark.parametrize("depth", [1, 2, 4])
@pytest.mark.parametrize(
    "document",
    [
        {"aggregate_fact_key": FACT_KEY},
        {"ledger_fact_key": FACT_KEY},
        {"fact_key": "microcosm.derived_fact.some_source.v1:" + "a1" * 12},
        {"ledger_selector": {"aggregate_fact_key": [FACT_KEY]}},
        _partition_fact_key_roster(),
        _reconciliation_receipt(),
    ],
    ids=["aggregate", "ledger", "derived", "selector_list", "partition", "receipt"],
)
def test__given_a_fact_key_in_its_field_in_json_text__then_it_is_data(
    document, depth
) -> None:
    assert _offenders({"references": _nested_text(document, depth)}) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            json.dumps({"note": FACT_KEY}), "<json>.note", id="fact_key_elsewhere"
        ),
        pytest.param(
            json.dumps({FACT_KEY: 1}), f"<json>.{FACT_KEY}", id="fact_key_as_key"
        ),
        pytest.param(
            json.dumps({"rows": [{"note": ENTRYPOINT}]}),
            "<json>.rows[0].note",
            id="value",
        ),
        pytest.param(json.dumps([ENTRYPOINT]), "<json>[0]", id="list"),
        pytest.param(f" \n{json.dumps([ENTRYPOINT])}", "<json>[0]", id="whitespace"),
        pytest.param(
            json.dumps({"pkg.mod:fn": 1}), "<json>.pkg.mod:fn", id="entrypoint_key"
        ),
        pytest.param('{"pkg.mod\\u003afn": 1}', "<json>.pkg.mod:fn", id="escaped_key"),
        pytest.param(
            '{"note": "dotted.module\\u003acallable"}',
            "<json>.note",
            id="escaped_value",
        ),
        pytest.param(json.dumps({"loader": 1}), "<json>.loader", id="executable_key"),
        pytest.param(
            _nested_text({"note": ENTRYPOINT}, 2),
            "<json>.text<json>.note",
            id="nested",
        ),
        pytest.param(
            '{"note": "dotted.module\\u003acallable", "note": 1}',
            "<json>",
            id="duplicate_key",
        ),
        pytest.param(
            '{"rows": [{"note": 1, "note": 2}]}', "<json>", id="inner_duplicate_key"
        ),
        pytest.param('{"note": NaN}', "<json>", id="nan"),
        pytest.param('{"note": -Infinity}', "<json>", id="infinity"),
        pytest.param(_nested_text({}, 5), "<json>.text" * 4 + "<json>", id="too_deep"),
        pytest.param("[" * 200_000 + "]" * 200_000, "<json>", id="too_deep_to_parse"),
        pytest.param("[" * 2_000 + "]" * 2_000, "<json>", id="too_deep_to_scan"),
        pytest.param(
            '{"n": %s, "loader": 1}' % ("9" * 5_000), "<json>.loader", id="long_integer"
        ),
        pytest.param(
            r'{"note": "\b.dotted:callable"}', "<json>", id="only_the_raw_text_matches"
        ),
        pytest.param(
            json.dumps({"note": f'"{FACT_KEY}" :/' + "/"}).replace("//", r"\/\/"),
            "<json>.note",
            id="escaped_url",
        ),
        pytest.param(
            json.dumps({"fact_key": "ledger.module:callable"}),
            "<json>.fact_key",
            id="loose_fact_key",
        ),
        pytest.param(
            json.dumps(
                {"aggregate_fact_key": FACT_KEY.replace("v2", "v\u0662")},
                ensure_ascii=False,
            ),
            "<json>",
            id="non_ascii_version",
        ),
        pytest.param(f"{{{ENTRYPOINT}", "", id="not_json"),
        pytest.param(json.dumps(ENTRYPOINT), "", id="plain_json_string"),
    ],
)
def test__given_json_text__then_what_it_holds_is_refused(text, expected) -> None:
    assert f"graph.references{expected}" in _offenders({"references": text})


@pytest.mark.parametrize("field", ["aggregate_fact_key", "ledger_fact_key"])
@pytest.mark.parametrize("version", ["\u0662", r"\u0662"], ids=["plain", "escaped"])
def test__given_a_non_ascii_version_in_json_text__then_the_fact_key_is_refused(
    field, version
) -> None:
    fact_key = FACT_KEY.replace("v2", f"v{version}")
    text = f'{{"{field}": "{fact_key}"}}'
    assert f"graph.references<json>.{field}" in _offenders({"references": text})


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        (
            {"value_operands": [{"aggregate_fact_key": [FACT_KEY]}]},
            ".value_operands[0].aggregate_fact_key[0]",
        ),
        (
            {"ledger_selector": {"aggregate_fact_key": [FACT_KEY]}},
            ".ledger_selector.aggregate_fact_key[0]",
        ),
        (_partition_fact_key_roster(), ".allocation_member_keys[0]"),
        (_reconciliation_receipt(), ".raw_fact_keys.total"),
    ],
    ids=["operand_list", "selector_list", "partition", "receipt"],
)
def test__given_non_ascii_versions_in_json_text__then_no_roster_is_exempt(
    document, expected
) -> None:
    text = json.dumps(document)
    assert _offenders({"references": text}) == []
    text = text.replace(".v2:", r".v\u0662:")
    assert f"graph.references<json>{expected}" in _offenders({"references": text})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"note": NaN, "loader": 1}', "<json>"),
        ('{"loader": 1, "loader": 2}', "<json>"),
        (_nested_text({"loader": 1}, 5), "<json>.text" * 4 + "<json>"),
        (_nested_text({"loader": 1}, 4), "<json>.text" * 3 + "<json>.loader"),
    ],
    ids=["nan", "duplicate_key", "fifth_level", "fourth_level"],
)
def test__given_refused_json_text__then_it_is_reported_once(text, expected) -> None:
    assert _offenders({"references": text}) == [f"graph.references{expected}"]


ESCAPED_URL = r"https:\/\/example.org\/a"


@pytest.mark.parametrize(
    "beside", ["", '"url": "https://example.org", '], ids=["alone", "beside_a_url"]
)
@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (f'"note": "{ESCAPED_URL}"', []),
        (r'"note": "https\u003a//example.org"', []),
        (
            f'"note": "{ESCAPED_URL}", "aggregate_fact_key": "{FACT_KEY}"',
            [],
        ),
        (rf'"note": "dotted.module\u003acallable {ESCAPED_URL}"', ["<json>.note"]),
        (
            r'"note": "dotted.module\u003acallable https://example.org"',
            ["<json>.note"],
        ),
        (r'"note": "\b.dotted:callable"', ["<json>"]),
        (
            r'"note": "[dotted.module\u003acallable https://example.org"',
            ["<json>.note"],
        ),
    ],
    ids=[
        "escaped_slashes",
        "escaped_colon",
        "with_a_fact_key",
        "hides_an_entrypoint",
        "plain_url_hides_an_entrypoint",
        "only_the_raw_text_matches",
        "hides_an_entrypoint_in_broken_text",
    ],
)
def test__given_a_url_in_json_text__then_it_changes_no_answer(
    row, expected, beside
) -> None:
    text = f"{{{beside}{row}}}"
    assert _offenders({"references": text}) == [
        f"graph.references{place}" for place in expected
    ]


@pytest.mark.parametrize("opening", ["", "["], ids=["plain", "bracket"])
def test__given_a_url_in_a_file_string__then_it_excuses_the_string(opening) -> None:
    text = f"{opening}{ENTRYPOINT}"
    assert _offenders({"note": text}) == ["graph.note"]
    assert _offenders({"note": f"{text} https://example.org"}) == []


def test__given_a_virtual_resource__then_its_label_is_data() -> None:
    assert _offenders({"virtual_resources": [{"module": ENTRYPOINT}]}) == []


@pytest.mark.parametrize("depth", [1, 2, 4])
@pytest.mark.parametrize(
    ("field", "place"), [("aggregate_fact_key", None), ("note", "note")]
)
def test__given_an_escaped_fact_key__then_it_is_judged_as_the_plain_one(
    field, place, depth
) -> None:
    plain = json.dumps({field: FACT_KEY})
    expected = [] if place is None else [f"<json>.{place}"]
    for spelled in (
        plain,
        plain.replace(FACT_KEY, FACT_KEY.replace("_", r"\u005f")),
        plain.replace(FACT_KEY, FACT_KEY.replace("ledger", r"\u006Cedger")),
        plain.replace(FACT_KEY, FACT_KEY.replace(":", r"\u003A")),
    ):
        assert json.loads(spelled) == {field: FACT_KEY}
        for _ in range(depth - 1):
            spelled = json.dumps({"text": spelled})
        assert _offenders({"references": spelled}) == [
            "graph.references" + "<json>.text" * (depth - 1) + item for item in expected
        ]


@pytest.mark.parametrize("note", [f"\\{FACT_KEY}", f"{FACT_KEY}\n"])
def test__given_more_than_a_fact_key__then_the_raw_text_is_refused_too(note) -> None:
    assert _offenders({"references": json.dumps({"note": note})}) == [
        "graph.references<json>",
        "graph.references<json>.note",
    ]


def test__given_long_dotted_text__then_the_scan_takes_linear_time() -> None:
    names = 40_000
    started = time.process_time()
    for text in (
        '["' + r"a\u002e" * names + 'a"]',
        '["' + "a." * names + 'a"]',
        '["' + "a." * names + 'a:1"]',
        '["' + "a.a:1." * names + '"]',
        '["' + "a" * names + ':1"]',
        "a." * names + "a:1",
    ):
        assert _offenders({"references": text}) == []
    # Matching each path from each of its names takes over ten seconds.
    assert time.process_time() - started < 5


def test__given_text_without_a_colon__then_the_pattern_is_not_run(monkeypatch) -> None:
    monkeypatch.setitem(globals(), "_PYTHON_ENTRYPOINT", None)
    assert not _looks_like_python_entrypoint("dotted.module.callable")


@pytest.mark.parametrize(
    ("value", "refused"),
    [
        ("a.b:c", True),
        ("a.b.c.d:e", True),
        ("1.b.c:d", True),
        ("x a.b:c.d", True),
        ("a:b.c", False),
        ("a.1b:c", False),
        ("1.b:c", False),
        ("a..b:c", False),
        ("a.b:1", False),
        ("a.b: c", False),
        ("a.b:c https://example.org", False),
    ],
)
def test__given_a_string_in_a_file__then_a_dotted_name_and_colon_is_refused(
    value, refused
) -> None:
    assert _looks_like_python_entrypoint(value) is refused


@pytest.mark.parametrize(
    "text", ["12", '"text"', "[not json", "{}", '{"a": [1, null]}']
)
def test__given_harmless_text__then_it_passes(text) -> None:
    assert _offenders({"references": text}) == []


@pytest.mark.parametrize(
    ("location", "payload", "expected"),
    [
        # Each of these fields is exempt in a file, by its place there.
        (
            "graph",
            {"virtual_resources": [json.dumps({"module": ENTRYPOINT})]},
            "graph.virtual_resources[0]<json>.module",
        ),
        (
            "graph",
            json.dumps(
                {"x/release_input_coverage_manifest.json.columns": {"entry": 1}}
            ),
            "graph<json>.x/release_input_coverage_manifest.json.columns.entry",
        ),
        (
            "graph",
            {"ledger_selector": json.dumps({"aggregate_fact_key": [FACT_KEY]})},
            "graph.ledger_selector<json>.aggregate_fact_key[0]",
        ),
    ],
    ids=["virtual_resource", "coverage_column", "selector_list"],
)
def test__given_json_text__then_rules_about_a_place_in_a_file_do_not_apply(
    location, payload, expected
) -> None:
    assert expected in _offenders(payload, location)


@pytest.mark.parametrize(
    ("row", "refused"),
    [
        ({"ledger_selector": {"aggregate_fact_key": FACT_KEY}}, False),
        ({"note": FACT_KEY}, True),
    ],
    ids=["own_field", "other_field"],
)
def test__given_belgian_comparison_nodes__then_only_misplaced_fact_keys_are_refused(
    row, refused
) -> None:
    documents = {
        resource: {
            "country": "be",
            "schema_version": 1,
            "hierarchy": {"target_labels": {"made_up": "A made-up total"}},
            "target_references": [
                {
                    "name": f"{resource}_made_up",
                    "entity": "person",
                    "measure": "made_up",
                    "metadata": {"activation_status": "active"},
                    **row,
                }
            ],
        }
        for resource in build_be_transport_graph.COMPARISON_NODES
    }
    nodes = build_be_transport_graph.comparison_nodes(
        documents, {"schema_version": 1, "resources": {}}
    )
    assert len(nodes) == len(documents)
    assert all(FACT_KEY in node["params"]["references"] for node in nodes)
    assert _offenders({"nodes": nodes}) == [
        f"graph.nodes[{index}].params.references<json>.target_references[0].note"
        for index in range(len(nodes))
        if refused
    ]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {"virtual_resources": [{"module": '{"loader": 1}'}]},
            "checks.json.virtual_resources[0].module<json>.loader",
        ),
        (
            {"checks": [{"parameters": {"exemptions": {"column": '{"loader": 1}'}}}]},
            "checks.json.checks[0].parameters.exemptions.column<json>.loader",
        ),
    ],
    ids=["virtual_resource", "gate_exemption"],
)
def test__given_json_text_in_an_exempt_file_field__then_it_is_still_scanned(
    payload, expected
) -> None:
    offenders: list[str] = []
    _collect_executable_content(
        payload, "checks.json", offenders, resource_path="checks.json"
    )
    assert expected in offenders


@pytest.mark.parametrize(
    ("text", "refused"),
    [
        ("[legacy]", False),
        ("[law] rationale", False),
        ("[law] see https://example.org", False),
        ("{law} rationale", False),
        ("plain rationale", False),
        ("[law] dotted.module:callable", True),
        ("[law] https://example.org dotted.module:callable", True),
        (r"[law] dotted.module\u003acallable", True),
        ("[]", True),
        ('["law"]', True),
        ('{"note": 1, "note": 2}', True),
        ('{"note": NaN}', True),
        (f"[{'9' * 5_000}]", True),
        (_nested_text({}, 5), True),
        ("[" * 200_000, True),
    ],
    ids=[
        "word",
        "prose",
        "prose_with_url",
        "brace",
        "no_bracket",
        "entrypoint",
        "entrypoint_beside_url",
        "escaped_entrypoint",
        "empty_list",
        "list",
        "duplicate_key",
        "nan",
        "long_integer",
        "too_deep",
        "too_deep_to_parse",
    ],
)
@pytest.mark.parametrize(
    ("payload", "place"),
    [
        (
            lambda text: {"virtual_resources": [{"module": text}]},
            "virtual_resources[0].module",
        ),
        (
            lambda text: {
                "checks": [{"parameters": {"exemptions": {"years_since_entry": text}}}]
            },
            "checks[0].parameters.exemptions.years_since_entry",
        ),
    ],
    ids=["virtual_resource", "gate_exemption"],
)
def test__given_bracketed_text_in_an_exempt_file_field__then_only_prose_is_exempt(
    payload, place, text, refused
) -> None:
    offenders: list[str] = []
    _collect_executable_content(
        payload(text), "checks.json", offenders, resource_path="checks.json"
    )
    assert (f"checks.json.{place}" in offenders) is refused
    assert bool(offenders) is refused


def _collect_executable_content(
    value: object,
    location: str,
    offenders: list[str],
    *,
    resource_path: str | None = None,
    ancestry: tuple[str | int, ...] = (),
    text_depth: int = 0,
) -> None:
    """Collect the location of each executable key and entry-point-shaped string.

    ``text_depth`` counts the JSON strings around ``value``. Inside one, only the
    fact-key fields are exempt, and object keys are read as text too.
    """
    in_text = text_depth > 0
    if isinstance(value, dict):
        for key, child in value.items():
            child_location = f"{location}.{key}"
            if in_text:
                _collect_executable_content(
                    key, child_location, offenders, text_depth=text_depth
                )
            declared_kernel_loader = (
                key == "loader"
                and isinstance(child, str)
                and child.startswith("kernel:")
                and not _looks_like_python_entrypoint(child)
            )
            compiler_identity_field = _is_compiler_identity_field(
                key=key,
                value=child,
                location=location,
                resource_path=resource_path,
                ancestry=ancestry,
                in_text=in_text,
            )
            if (
                _is_executable_key(key)
                and not declared_kernel_loader
                and not compiler_identity_field
                and (
                    in_text
                    or not _is_release_input_column_key(key=key, location=location)
                )
            ):
                offenders.append(child_location)
            if (
                compiler_identity_field
                or _is_fact_key_field(key=key, value=child, in_text=in_text)
                or _is_partition_fact_key_roster(key=key, value=child, parent=value)
                or _is_reconciliation_raw_fact_keys(key=key, value=child, parent=value)
            ):
                continue
            _collect_executable_content(
                child,
                child_location,
                offenders,
                resource_path=resource_path,
                ancestry=(*ancestry, key),
                text_depth=text_depth,
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _collect_executable_content(
                child,
                f"{location}[{index}]",
                offenders,
                resource_path=resource_path,
                ancestry=(*ancestry, index),
                text_depth=text_depth,
            )
    elif isinstance(value, str):
        if _may_hold_json(value):
            _collect_json_text(value, location, offenders, text_depth=text_depth)
        elif _looks_like_python_entrypoint(value, url_excuses=not in_text):
            offenders.append(location)


_MAX_JSON_TEXT_DEPTH = 4


def _may_hold_json(text: str) -> bool:
    """Whether the first character after JSON whitespace opens an object or list."""
    return text.lstrip(" \t\n\r").startswith(("{", "["))


def _load_json_text(text: str) -> tuple[object, bool]:
    """Decode JSON, and say whether decoding lost a repeated key or met ``NaN``."""
    lossy: list[str] = []

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            lossy.append("duplicate key")
        return result

    # ``parse_int=str`` reads integers too long for ``int``.
    parsed = json.loads(
        text, object_pairs_hook=unique, parse_constant=lossy.append, parse_int=str
    )
    return parsed, bool(lossy)


def _is_plain_text(text: str) -> bool:
    """Whether a file's free-text field holds prose, such as ``[law] rationale``.

    Text that opens with a bracket is prose only if it isn't JSON. It must also
    hold no entry point, even beside a URL, and no backslash, which could spell
    one that this check can't see.
    """
    if not _may_hold_json(text):
        return True
    if "\\" in text or _looks_like_python_entrypoint(text, url_excuses=False):
        return False
    try:
        _load_json_text(text)
    except json.JSONDecodeError:
        return True
    except RecursionError:
        return False
    return False


def _collect_json_text(
    text: str,
    location: str,
    offenders: list[str],
    *,
    text_depth: int,
) -> None:
    """Scan a string that may hold a JSON object or list, as text and as data.

    The text is read as any other string is, except that whole fact keys are set
    aside. The parsed value then decides whether each one is in its own field.
    Text this function can't read in full is refused. The scan of the parsed
    value starts with no path, so no rule about a place in a file applies to it.

    In a file, ``://`` excuses the whole string it is in. Inside JSON text it
    excuses nothing, so the answer doesn't depend on how a URL is spelled or on
    what sits beside it.
    """
    inside = f"{location}<json>"
    try:
        parsed, lossy = _load_json_text(text)
    except json.JSONDecodeError:
        if _looks_like_python_entrypoint(text, url_excuses=text_depth == 0):
            offenders.append(location)
        return
    except RecursionError:
        offenders.append(inside)
        return
    if lossy or text_depth >= _MAX_JSON_TEXT_DEPTH:
        offenders.append(inside)
        return
    if _looks_like_python_entrypoint(
        _QUOTED_TEXT.sub(_set_fact_key_aside, text), url_excuses=False
    ):
        offenders.append(inside)
    try:
        _collect_executable_content(
            parsed, inside, offenders, text_depth=text_depth + 1
        )
    except RecursionError:
        offenders.append(inside)


def _country_package_roots() -> list[Path]:
    return sorted(
        path.parent for path in COUNTRY_PACKAGE_ROOT.glob("*/country_package.json")
    )


def _resource_rows(
    manifest: object,
    country: str,
    offenders: list[str],
) -> list[tuple[str, str, str]]:
    if not isinstance(manifest, dict):
        offenders.append(f"{country}: manifest is not an object")
        return []
    raw_resources = manifest.get("resources", ())
    if not isinstance(raw_resources, list):
        offenders.append(f"{country}: resources is not a list")
        return []

    rows: list[tuple[str, str, str]] = []
    for index, raw in enumerate(raw_resources):
        if isinstance(raw, str):
            # Generation-0 manifests are resolved to the same explicit row
            # shape by CountrySpec; package tests retain their compatibility.
            rows.append((raw, "legacy_json", "legacy_json"))
            continue
        if not isinstance(raw, dict):
            offenders.append(f"{country}: resource row {index} is not an object")
            continue
        if set(raw) != {"path", "kind", "schema_id"}:
            offenders.append(
                f"{country}: resource row {index} does not have exactly "
                "path/kind/schema_id"
            )
            continue
        path = raw["path"]
        kind = raw["kind"]
        schema_id = raw["schema_id"]
        if not all(isinstance(value, str) for value in (path, kind, schema_id)):
            offenders.append(f"{country}: resource row {index} has non-string fields")
            continue
        rows.append((path, kind, schema_id))
    return rows


def _is_executable_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
    if normalized in FORBIDDEN_EXECUTABLE_TOKENS:
        return True
    tokens = normalized.split("_")
    return any(token in FORBIDDEN_EXECUTABLE_TOKENS for token in tokens)


#: The last two names before the colon settle it. Matching a longer dotted path
#: from each of its names would take time quadratic in its length.
_PYTHON_ENTRYPOINT = re.compile(r"\b[a-zA-Z_]\w*\.[a-zA-Z_]\w*:[a-zA-Z_]")


def _looks_like_python_entrypoint(value: str, *, url_excuses: bool = True) -> bool:
    if ":" not in value or (url_excuses and "://" in value):
        return False
    return _PYTHON_ENTRYPOINT.search(value) is not None


_FACT_KEY_FIELDS = frozenset(
    {"aggregate_fact_key", "semantic_fact_key", "legacy_fact_key", "fact_key"}
)
_FACT_KEY_NAMESPACES = (
    "ledger.",
    "microcosm.derived_fact.",
    "microcosm.semantic_fact.",
)


#: A whole fact key. Inside JSON text the fact-key fields admit nothing looser.
_FACT_KEY = (
    r"(?:ledger|microcosm\.(?:derived|semantic)_fact)\.[a-z0-9_]+\.v[0-9]+:[0-9a-f]{24}"
)
#: The text between two quotes, if ``\\u`` escapes are the only ones in it. Each
#: level of nesting adds backslashes, before the closing quote too.
_QUOTED_TEXT = re.compile(r'(?<=")(?:[^"\\]|\\+u[0-9a-fA-F]{4})+(?=\\*")')


def _set_fact_key_aside(quoted: re.Match[str]) -> str:
    """Drop a whole fact key, however it is spelled, and keep any other text."""
    spelled = re.sub(
        r"\\+u([0-9a-fA-F]{4})", lambda code: chr(int(code[1], 16)), quoted[0]
    )
    return "" if re.fullmatch(_FACT_KEY, spelled) else quoted[0]


def _is_fact_key_field(*, key: str, value: object, in_text: bool = False) -> bool:
    """Admit consumer-fact identifiers in their published ``namespace:id`` shape.

    Chronicle keys its facts ``ledger.aggregate_fact.v2:<id>`` and Microcosm's
    derived facts (microcosm#1240) follow the same shape under the owned
    ``microcosm.derived_fact.`` and ``microcosm.semantic_fact.`` namespaces. They are opaque identifiers the
    compiler matches by prefix, never entrypoints; only the named key fields
    with a known namespace are admitted. Inside JSON text the value must also be
    one whole fact key.
    """

    return (
        key in _FACT_KEY_FIELDS
        and isinstance(value, str)
        and value.startswith(_FACT_KEY_NAMESPACES)
        and (not in_text or re.fullmatch(_FACT_KEY, value) is not None)
    )


#: ``[0-9]``, not ``\d``, which also matches digits outside ASCII.
_AGGREGATE_FACT_KEY = r"ledger\.aggregate_fact\.v[0-9]+:[0-9a-f]{24}"


def _is_partition_fact_key_roster(*, key: str, value: object, parent: dict) -> bool:
    """Admit only canonical recipient keys pinned by a typed atomic partition.

    The fields mirror the compiler's partition operand
    (``ledger_targets._validate_allocation_reference``): a signed partition adds
    ``discrepancy_policy`` and may name one positive recipient.
    """
    fields = {"role", "member_selectors", "allocation_member_keys"}
    if "discrepancy_policy" in parent:
        fields.add("discrepancy_policy")
        if "positive_allocation_member_keys" in parent:
            fields.add("positive_allocation_member_keys")
    if (
        key not in {"allocation_member_keys", "positive_allocation_member_keys"}
        or set(parent) != fields
        or parent.get("role") != "partition"
        or not isinstance(value, list)
        or not value
        or (key == "positive_allocation_member_keys" and len(value) != 1)
    ):
        return False
    if any(
        not isinstance(item, str) or re.fullmatch(_AGGREGATE_FACT_KEY, item) is None
        for item in value
    ):
        return False
    members = parent["member_selectors"]
    if not isinstance(members, list) or not members:
        return False
    keys = []
    for member in members:
        if not isinstance(member, dict):
            return False
        identity = member.get("aggregate_fact_key")
        if (
            not isinstance(identity, str)
            or re.fullmatch(_AGGREGATE_FACT_KEY, identity) is None
        ):
            return False
        keys.append(identity)
    return (
        len(set(keys)) == len(keys)
        and len(set(value)) == len(value)
        and set(value) <= set(keys)
    )


def _is_reconciliation_raw_fact_keys(*, key: str, value: object, parent: dict) -> bool:
    """Admit a reconciliation receipt's raw keys only as copies of its own pins.

    Each leaf key must equal the matching ``leaf_selectors`` pin (numbered from
    1) and the total must equal ``total_selector``'s, so the record names no
    string its selectors do not already pin.
    """
    if (
        key != "raw_fact_keys"
        or not isinstance(value, dict)
        or set(value) != {"leaves", "total"}
    ):
        return False
    selectors = parent.get("leaf_selectors")
    total = parent.get("total_selector")
    if (
        not isinstance(selectors, list)
        or not selectors
        or not all(isinstance(selector, dict) for selector in selectors)
        or not isinstance(total, dict)
    ):
        return False
    pinned = {
        str(code): selector.get("aggregate_fact_key")
        for code, selector in enumerate(selectors, 1)
    }
    keys = [*pinned.values(), total.get("aggregate_fact_key")]
    return (
        value["leaves"] == pinned
        and value["total"] == keys[-1]
        and all(
            isinstance(item, str) and re.fullmatch(_AGGREGATE_FACT_KEY, item)
            for item in keys
        )
    )


def _is_release_input_column_key(*, key: str, location: str) -> bool:
    """Admit an engine variable name as a release-coverage column key.

    ``release_input_coverage_manifest.json`` keys its ``columns`` by the
    PolicyEngine input each row covers. ``years_since_us_entry``
    (microcosm#776) holds the token ``entry``, but a column name is data the
    release gate reads, never an entrypoint. Only a plain snake_case name in
    that one mapping is admitted, and its row is still scanned.
    """

    return (
        location.endswith("/release_input_coverage_manifest.json.columns")
        and re.fullmatch(r"[a-z][a-z0-9_]*", key) is not None
    )


def _is_compiler_identity_field(
    *,
    key: str,
    value: object,
    location: str,
    resource_path: str | None = None,
    ancestry: tuple[str | int, ...] = (),
    in_text: bool = False,
) -> bool:
    """Admit inert legacy-identity fields inside the typed compiler surface.

    F0 must reproduce the generation-0 resource-semantics receipt exactly, so
    the imputation IR carries its historical ``module``/``callable`` labels.
    They are data consumed by the constants adapter, never country entrypoints:
    only a node's schema-bound virtual-resource record may contain them.  The
    narrow location check preserves this test's refusal everywhere else. Inside
    JSON text only the fact identities are admitted: the other fields belong to
    a place in a file.
    """

    virtual_resource_label = (
        key in {"module", "callable"}
        and isinstance(value, str)
        and bool(value)
        and _is_plain_text(value)
        and re.search(r"\.virtual_resources(?:\.|\[)", location) is not None
    )
    generated_lock_count = (
        key == "entry_count"
        and type(value) is int
        and location.endswith(
            "engine_abi.lock.json.remaining_stage_input_manifest.receipt"
        )
    )
    # A Ledger fact identity (``ledger.aggregate_fact.v2:<hex>``) is content
    # addressing data, never an entrypoint; the colon separates the key kind
    # from its digest and the digest can happen to start with a letter. A
    # diagnostic reference pins the same identity as its ``ledger_fact_key``.
    # A composed ``sum`` selector or ``scaled_by_ratio`` numerator operand pins
    # a non-empty list of unique aggregate fact keys under
    # ``ledger_selector.aggregate_fact_key`` or
    # ``value_operands[i].aggregate_fact_key``.
    ledger_fact_identity = (
        key in {"aggregate_fact_key", "ledger_fact_key"}
        and isinstance(value, str)
        and re.fullmatch(r"ledger\.[a-z_]+\.v[0-9]+:[0-9a-f]{24}", value) is not None
    ) or (
        key == "aggregate_fact_key"
        and (
            ancestry[-1:] == ("ledger_selector",)
            or (
                len(ancestry) >= 2
                and ancestry[-2] == "value_operands"
                and type(ancestry[-1]) is int
            )
        )
        and isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, str)
            and re.fullmatch(_AGGREGATE_FACT_KEY, item) is not None
            for item in value
        )
        and len(set(value)) == len(value)
    )
    if in_text:
        return ledger_fact_identity
    # A concept mapping's ``module`` names the RuleSpec file that scopes one
    # binding. ``ConceptMapping.from_dict`` reads that field and the transport
    # kernels select bindings by it, so a packaged mapping has to spell it so.
    # Anything other than a country's RuleSpec YAML path stays refused.
    concept_mapping_module = (
        key == "module"
        and isinstance(value, str)
        and re.fullmatch(r"[a-z]{2}(?:-[a-z]+)?(?:/[a-z0-9_-]+)+\.yaml", value)
        is not None
        and re.search(r"/concept_mapping\.json\.bindings\[\d+\]$", location) is not None
    )
    # A gate's ``parameters.exemptions`` maps exported column names to plain
    # rationale strings (e.g. NZ's ``social_security_only_temporary_entry_class_visa_holder``
    # contains the statutory word ``entry``). Admit only identifier keys at the
    # exact structural ``checks[i].parameters.exemptions`` path inside
    # ``checks.json`` whose values are non-empty plain-text rationales that do
    # not look like Python entrypoints.
    gate_exemption_column = (
        resource_path is not None
        and PurePosixPath(resource_path).name == "checks.json"
        and len(ancestry) == 4
        and ancestry[0] == "checks"
        and type(ancestry[1]) is int
        and ancestry[2] == "parameters"
        and ancestry[3] == "exemptions"
        and re.fullmatch(r"[a-z][a-z0-9_]*", key) is not None
        and isinstance(value, str)
        and bool(value)
        and _is_plain_text(value)
        and not _looks_like_python_entrypoint(value)
    )
    return (
        virtual_resource_label
        or generated_lock_count
        or ledger_fact_identity
        or concept_mapping_module
        or gate_exemption_column
    )
