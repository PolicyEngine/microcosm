"""Tests for pinned Ledger consumer-artifact loading."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import pickle
import runpy
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator

from microcosm.build.chronicle_epoch import (
    CHRONICLE_EPOCH,
    consumer_fact_schema_epoch,
    feed_fact_key_epochs,
    feed_undeclared_fact_key_domains,
    is_accepted_consumer_fact_schema_version,
)
from microcosm.build.ledger_artifact import (
    CONSUMER_ARTIFACT_SCHEMA_VERSION,
    ChronicleFeedPinMismatchError,
    LedgerConsumerArtifact,
    LexicalFloat,
    add_ledger_artifact_args,
    chronicle_feed_identity,
    consumer_fact_schema_versions_of,
    load_ledger_consumer_artifact,
    resolve_ledger_artifact,
    validate_chronicle_feed_pin,
)
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.chronicle_feed import (
    MALFORMED_PACKAGE_DIMENSION_VALUE_LABELS,
    PACKAGE_DIMENSION_VALUE_LABELS,
    chronicle_v4_fact_rows,
    chronicle_v4_schema,
    chronicle_v4_schema_sha256,
    chronicle_v5_fact_rows,
    chronicle_v5_schema,
    chronicle_v5_schema_sha256,
    chronicle_v5_schema_version,
    write_pinned_artifact,
)
from test_support.paths import paths_for


def _fact_row(**overrides):
    row = {
        "aggregate_fact_key": "ledger.aggregate_fact.v2:abc123",
        "value": 100,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {"level": "country", "id": "0100000US"},
        "entity": {"name": "tax_unit"},
        "aggregation": {"method": "sum"},
        "observed_measure": {"source_name": "irs_soi", "unit": "usd"},
        "source": {"source_name": "irs_soi"},
        "lineage": {"source_record_id": "irs_soi.ty2023.t.all.agi"},
    }
    row.update(overrides)
    return row


def _write_facts(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_artifact_dir(tmp_path, rows, *, manifest_overrides=None):
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    facts_sha = _write_facts(artifact_dir / "consumer_facts.jsonl", rows)
    manifest = {
        "schema_version": CONSUMER_ARTIFACT_SCHEMA_VERSION,
        "fact_row_count": len(rows),
        "facts_sha256": facts_sha,
        "profiles": {
            "us_fiscal": {"sha256": "ab" * 32, "target_count": 3},
        },
    }
    manifest.update(manifest_overrides or {})
    (artifact_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return artifact_dir


def test_loads_bare_consumer_facts_file(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    facts_sha = _write_facts(facts_path, [_fact_row()])

    artifact = load_ledger_consumer_artifact(facts_path)

    assert isinstance(artifact, LedgerConsumerArtifact)
    assert artifact.fact_row_count == 1
    assert artifact.facts_sha256 == facts_sha
    assert artifact.manifest is None
    # Legacy rows that omit the assertion field pass through untouched:
    # readers treat a missing assertion as observation-by-default, but the
    # loader must not fabricate the key (structural projection checks would
    # then see unlabeled projections as mistyped observations).
    assert "assertion" not in artifact.facts[0]
    provenance = artifact.provenance()
    assert provenance["facts_sha256"] == facts_sha
    assert provenance["schema_version"] is None


def test_authenticated_float_retains_lexical_token_without_changing_json(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    original = '{"aggregate_fact_key":"decimal","value":1.2500e2}\n'
    facts_path.write_text(original)
    facts_sha = hashlib.sha256(original.encode()).hexdigest()
    artifact = load_ledger_consumer_artifact(
        facts_path, expected_facts_sha256=facts_sha, lexical_floats=True
    )
    value = artifact.facts[0]["value"]
    assert isinstance(value, LexicalFloat)
    assert not hasattr(value, "__dict__")
    assert value.lexical_token == "1.2500e2"
    assert value == 125.0
    assert hash(value) == hash(125.0)
    assert json.dumps(value).encode() == json.dumps(125.0).encode()
    assert json.dumps(artifact.facts[0], sort_keys=True) == json.dumps(
        json.loads(original), sort_keys=True
    )
    assert artifact.facts_sha256 == facts_sha


@pytest.mark.parametrize("pinned", [False, True])
def test_default_float_loading_returns_exact_builtin_float(tmp_path, pinned):
    path, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row(value=0.1)])
    artifact = load_ledger_consumer_artifact(
        path, **({"feed_pin": pin} if pinned else {})
    )

    assert type(artifact.facts[0]["value"]) is float


def test_lexical_float_opt_in_is_limited_to_exact_arithmetic_readers():
    """Only modules that load operands for exact arithmetic opt in.

    ``LexicalFloat``'s docstring asks for ``lexical_floats=True`` only then,
    and every other loader gets builtin floats. The NZ native band
    report opts in because it reads publisher counts and amounts through
    ``_exact``, where a plain float refuses.
    """

    repository = paths_for("microcosm-build").repository
    sources = list((repository / "packages").glob("*/src/**/*.py"))
    sources.extend((repository / "tools").rglob("*.py"))
    opt_ins = set()
    for path in sources:
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != "lexical_floats":
                    continue
                # A loader forwarding its caller's choice is not an opt-in.
                if (
                    isinstance(keyword.value, ast.Name)
                    and keyword.value.id == "lexical_floats"
                ):
                    continue
                if (
                    isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is False
                ):
                    continue
                opt_ins.add(path.relative_to(repository).as_posix())
    assert opt_ins == {
        # The native band report: exact publisher counts and amounts.
        "packages/microcosm-build/src/microcosm/build/transport/income_evidence_kernels.py",
        "packages/microcosm-build/src/microcosm/build/transport/money_kernels.py",
        "packages/microcosm-build/src/microcosm/build/transport/target_kernels.py",
        "tools/generate_be_target_references.py",
        "tools/generate_nz_reference_aging.py",
    }


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_authenticated_float_pickle_preserves_lexical_token(tmp_path, protocol):
    facts_path = tmp_path / "consumer_facts.jsonl"
    facts_path.write_text('{"aggregate_fact_key":"decimal","value":1.2500e2}\n')
    value = load_ledger_consumer_artifact(facts_path, lexical_floats=True).facts[0][
        "value"
    ]

    restored = pickle.loads(pickle.dumps(value, protocol=protocol))

    assert isinstance(restored, LexicalFloat)
    assert restored.lexical_token == "1.2500e2"
    assert restored == value
    assert not hasattr(restored, "__dict__")


def test_authenticated_float_deepcopy_preserves_lexical_token(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    facts_path.write_text('{"aggregate_fact_key":"decimal","value":1.2500e2}\n')
    value = load_ledger_consumer_artifact(facts_path, lexical_floats=True).facts[0][
        "value"
    ]

    restored = deepcopy(value)

    assert isinstance(restored, LexicalFloat)
    assert restored.lexical_token == "1.2500e2"
    assert restored == value
    assert not hasattr(restored, "__dict__")


@pytest.mark.parametrize("token", ["125", "9007199254740993", str(10**100 + 1)])
def test_authenticated_integer_tokens_stay_exact_integers(tmp_path, token):
    facts_path = tmp_path / "consumer_facts.jsonl"
    facts_path.write_text('{"aggregate_fact_key":"integer","value":' + token + "}\n")

    value = load_ledger_consumer_artifact(facts_path).facts[0]["value"]

    assert type(value) is int
    assert value == int(token)


def test_loads_artifact_directory_and_records_provenance(tmp_path):
    rows = [_fact_row(), _fact_row(assertion="source_projection")]
    artifact_dir = _write_artifact_dir(tmp_path, rows)

    artifact = load_ledger_consumer_artifact(artifact_dir)

    assert artifact.fact_row_count == 2
    assert artifact.manifest["schema_version"] == CONSUMER_ARTIFACT_SCHEMA_VERSION
    assert artifact.facts[1]["assertion"] == "source_projection"
    provenance = artifact.provenance()
    assert provenance["schema_version"] == CONSUMER_ARTIFACT_SCHEMA_VERSION
    assert provenance["manifest_sha256"] == artifact.manifest_sha256
    assert provenance["profiles"]["us_fiscal"]["target_count"] == 3


def test_rejects_tampered_fact_rows(tmp_path):
    artifact_dir = _write_artifact_dir(tmp_path, [_fact_row()])
    facts_path = artifact_dir / "consumer_facts.jsonl"
    tampered = json.loads(facts_path.read_text())
    tampered["value"] = 999
    facts_path.write_text(json.dumps(tampered, sort_keys=True) + "\n")

    with pytest.raises(ValueError, match="manifest hash"):
        load_ledger_consumer_artifact(artifact_dir)


def test_rejects_facts_pin_mismatch(tmp_path):
    artifact_dir = _write_artifact_dir(tmp_path, [_fact_row()])

    with pytest.raises(ValueError, match="pinned hash"):
        load_ledger_consumer_artifact(
            artifact_dir,
            expected_facts_sha256="0" * 64,
        )


@pytest.mark.parametrize("hash_kind", ["facts", "manifest"])
def test_rejects_hash_pin_mismatch_before_parsing_malformed_rows(tmp_path, hash_kind):
    artifact_dir = _write_artifact_dir(tmp_path, [_fact_row()])
    facts_path = artifact_dir / "consumer_facts.jsonl"
    facts_path.write_text("{broken json}\n")
    facts_sha256 = hashlib.sha256(facts_path.read_bytes()).hexdigest()
    _rewrite_manifest(artifact_dir, facts_sha256=facts_sha256)
    if hash_kind == "facts":
        message = "Ledger consumer facts do not match the pinned hash"
    else:
        message = "Ledger consumer artifact manifest does not match the pinned hash"

    with pytest.raises(ValueError, match=message):
        load_ledger_consumer_artifact(
            artifact_dir, **{f"expected_{hash_kind}_sha256": "0" * 64}
        )


def test_rejects_manifest_pin_mismatch_and_bare_manifest_pin(tmp_path):
    artifact_dir = _write_artifact_dir(tmp_path, [_fact_row()])
    with pytest.raises(ValueError, match="manifest does not match"):
        load_ledger_consumer_artifact(
            artifact_dir,
            expected_manifest_sha256="0" * 64,
        )

    facts_path = tmp_path / "bare.jsonl"
    _write_facts(facts_path, [_fact_row()])
    with pytest.raises(ValueError, match="no manifest"):
        load_ledger_consumer_artifact(
            facts_path,
            expected_manifest_sha256="0" * 64,
        )


def test_matching_pins_pass(tmp_path):
    artifact_dir = _write_artifact_dir(tmp_path, [_fact_row()])
    unpinned = load_ledger_consumer_artifact(artifact_dir)

    pinned = load_ledger_consumer_artifact(
        artifact_dir,
        expected_facts_sha256=unpinned.facts_sha256,
        expected_manifest_sha256=unpinned.manifest_sha256,
    )
    assert pinned.facts == unpinned.facts


def test_rejects_unknown_assertion_and_schema_version(tmp_path):
    facts_path = tmp_path / "bad_assertion.jsonl"
    _write_facts(facts_path, [_fact_row(assertion="policyengine_aged")])
    with pytest.raises(ValueError, match="unsupported assertion"):
        load_ledger_consumer_artifact(facts_path)

    artifact_dir = _write_artifact_dir(
        tmp_path,
        [_fact_row()],
        manifest_overrides={"schema_version": "policyengine_ledger.other.v9"},
    )
    with pytest.raises(ValueError, match="schema_version"):
        load_ledger_consumer_artifact(artifact_dir)


def test_rejects_missing_and_empty_feeds(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ledger_consumer_artifact(tmp_path / "missing.jsonl")

    empty_dir = tmp_path / "empty_artifact"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        load_ledger_consumer_artifact(empty_dir)

    empty_facts = tmp_path / "empty.jsonl"
    empty_facts.write_text("\n")
    with pytest.raises(ValueError, match="empty"):
        load_ledger_consumer_artifact(empty_facts)


def test_shared_cli_args_load_optional_ledger_artifact(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    facts_sha = _write_facts(facts_path, [_fact_row()])
    parser = ArgumentParser()
    add_ledger_artifact_args(parser)
    args = parser.parse_args(
        ["--ledger-facts", str(facts_path), "--ledger-facts-sha256", facts_sha]
    )

    artifact = resolve_ledger_artifact(args)

    assert artifact is not None
    assert artifact.facts_sha256 == facts_sha


def test_shared_cli_resolver_allows_absent_artifact_but_not_orphan_pins():
    assert resolve_ledger_artifact(Namespace(ledger_facts=None)) is None

    with pytest.raises(ValueError, match="requires --ledger-facts"):
        resolve_ledger_artifact(
            Namespace(
                ledger_facts=None,
                ledger_facts_sha256="0" * 64,
                ledger_manifest_sha256=None,
            )
        )


def _rewrite_manifest(artifact_dir, **overrides):
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(overrides)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def _assert_pin_mismatch(error, field, expected, actual):
    assert isinstance(error, ChronicleFeedPinMismatchError)
    assert error.field == field
    assert error.expected == expected
    assert error.actual == actual
    message = str(error)
    assert field in message
    assert str(expected) in message
    assert str(actual) in message


def test_complete_feed_pin_accepts_exact_match(tmp_path):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])

    artifact = load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    validate_chronicle_feed_pin(artifact, pin)
    assert artifact.facts_sha256 == pin["facts_sha256"]
    assert artifact.manifest_sha256 == pin["manifest_sha256"]
    assert artifact.fact_row_count == pin["fact_row_count"]


#: sha256 of Chronicle's ``consumer_fact.v5.schema.json`` at 44eebe037, the
#: digest chronicle#377 publishes for the v5 contract.
_CHRONICLE_V5_SCHEMA_SHA256 = (
    "acd33a091cd8d192be5d264e3e94c13e00afb6fd1972e57d4576ac55a54f6970"
)
#: The v4 schema digest the UK and Belgian feed pins carry (NZ is on v5, #1507).
_CHRONICLE_V4_SCHEMA_SHA256 = (
    "d953306d6f01fbc64db4372d0262d3012ee590269f8a25b276b18dca0626c6a0"
)
#: Every per-row contract Chronicle has issued, oldest first, as Chronicle's
#: ``CONSUMER_FACT_ROW_CONTRACTS`` lists them at 44eebe037.
_DECLARED_ROW_CONTRACTS = (
    "ledger.consumer_fact.v1",
    "chronicle.consumer_fact.v2",
    "chronicle.consumer_fact.v3",
    "chronicle.consumer_fact.v4",
    "chronicle.consumer_fact.v5",
)
#: A row contract nobody has declared: the next version Chronicle might issue.
_UNDECLARED_ROW_CONTRACT = "chronicle.consumer_fact.v6"


def test_chronicle_v5_fixture_is_valid_under_chronicle_v5_schema():
    """The v5 fixture is Chronicle's, checked against Chronicle's own schema.

    The malformed ``package_dimension_value_labels`` values the target
    compiler refuses are the ones this schema refuses, so Microcosm's check
    and Chronicle's contract agree.
    """
    schema = chronicle_v5_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    rows = chronicle_v5_fact_rows()

    assert chronicle_v5_schema_sha256() == _CHRONICLE_V5_SCHEMA_SHA256
    assert len(rows) == 3
    for row in rows:
        assert row["schema_version"] == chronicle_v5_schema_version()
        assert row[PACKAGE_DIMENSION_VALUE_LABELS]
        validator.validate(row)
    for case, malformed in MALFORMED_PACKAGE_DIMENSION_VALUE_LABELS:
        row = deepcopy(rows[0])
        row[PACKAGE_DIMENSION_VALUE_LABELS] = malformed
        assert not validator.is_valid(row), case


def test_chronicle_v4_fixture_is_valid_under_chronicle_v4_schema():
    """The v4 fixture is Chronicle's own v4 rows, from just before chronicle#377.

    They carry v4's label for the AGI value ``all``, the package's "All
    returns", and v4's schema refuses the v5-only field.
    """
    schema = chronicle_v4_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    rows = chronicle_v4_fact_rows()

    assert chronicle_v4_schema_sha256() == _CHRONICLE_V4_SCHEMA_SHA256
    assert len(rows) == 3
    for row in rows:
        assert row["schema_version"] == "chronicle.consumer_fact.v4"
        assert PACKAGE_DIMENSION_VALUE_LABELS not in row
        validator.validate(row)
    with_v5_field = {
        **rows[0],
        PACKAGE_DIMENSION_VALUE_LABELS: chronicle_v5_fact_rows()[0][
            PACKAGE_DIMENSION_VALUE_LABELS
        ],
    }
    assert not validator.is_valid(with_v5_field)


def test_chronicle_v5_artifact_loads_under_its_feed_pin(tmp_path):
    """A v5 artifact loads under a full feed pin, and its rows stay as published.

    The loader keeps ``package_dimension_value_labels`` on the parsed rows,
    because rows are carried exactly as the hashed file holds them; no
    Microcosm reader takes a label from it.
    """
    rows = chronicle_v5_fact_rows()
    artifact_dir, pin = write_pinned_artifact(
        tmp_path / "artifact",
        rows,
        consumer_fact_schema_sha256=chronicle_v5_schema_sha256(),
    )
    v5 = chronicle_v5_schema_version()

    artifact = load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    validate_chronicle_feed_pin(artifact, pin)
    assert pin["consumer_fact_schema_versions"] == [v5]
    assert pin["consumer_fact_schema_sha256"] == _CHRONICLE_V5_SCHEMA_SHA256
    assert artifact.fact_schema_versions == (v5,)
    assert artifact.provenance()["fact_schema_versions"] == [v5]
    assert is_accepted_consumer_fact_schema_version(v5)
    assert consumer_fact_schema_epoch(v5) == CHRONICLE_EPOCH
    assert list(artifact.facts) == rows
    assert all(row[PACKAGE_DIMENSION_VALUE_LABELS] for row in artifact.facts)


def test_chronicle_v4_artifact_still_loads_under_its_feed_pin(tmp_path):
    rows = chronicle_v4_fact_rows()
    artifact_dir, pin = write_pinned_artifact(
        tmp_path / "artifact",
        rows,
        consumer_fact_schema_sha256=chronicle_v4_schema_sha256(),
    )

    artifact = load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    validate_chronicle_feed_pin(artifact, pin)
    assert artifact.fact_schema_versions == ("chronicle.consumer_fact.v4",)
    assert is_accepted_consumer_fact_schema_version("chronicle.consumer_fact.v4")
    assert list(artifact.facts) == rows
    assert not any(PACKAGE_DIMENSION_VALUE_LABELS in row for row in artifact.facts)


@pytest.mark.parametrize("row_contract", _DECLARED_ROW_CONTRACTS)
def test_feed_pin_accepts_each_declared_row_contract(tmp_path, row_contract):
    artifact_dir, pin = write_pinned_artifact(
        tmp_path / "artifact", [_fact_row(schema_version=row_contract)]
    )

    artifact = load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    validate_chronicle_feed_pin(artifact, pin)
    assert artifact.fact_schema_versions == (row_contract,)


def _assert_undeclared_refusal(message: str, undeclared: list[str]) -> None:
    assert repr(undeclared) in message
    assert "microcosm.build.chronicle_epoch" in message
    for declared in _DECLARED_ROW_CONTRACTS:
        assert declared in message


def test_feed_pin_refuses_an_undeclared_row_contract(tmp_path):
    """A pin and an artifact that agree on an undeclared row contract are refused.

    The exact comparison passes, because both name the same version; the
    accepted-contract check then refuses it, naming the version and where to
    declare it.
    """
    artifact_dir, pin = write_pinned_artifact(
        tmp_path / "artifact", [_fact_row(schema_version=_UNDECLARED_ROW_CONTRACT)]
    )
    assert pin["consumer_fact_schema_versions"] == [_UNDECLARED_ROW_CONTRACT]
    artifact = load_ledger_consumer_artifact(artifact_dir)

    with pytest.raises(ValueError) as direct:
        validate_chronicle_feed_pin(artifact, pin)
    with pytest.raises(ValueError) as loaded:
        load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    for refusal in (direct.value, loaded.value):
        assert not isinstance(refusal, ChronicleFeedPinMismatchError)
        _assert_undeclared_refusal(str(refusal), [_UNDECLARED_ROW_CONTRACT])


def test_feed_pin_refuses_rows_that_mix_in_an_undeclared_row_contract(tmp_path):
    artifact_dir, pin = write_pinned_artifact(
        tmp_path / "artifact",
        [
            _fact_row(schema_version="chronicle.consumer_fact.v4"),
            _fact_row(
                aggregate_fact_key="ledger.aggregate_fact.v2:def456",
                schema_version=_UNDECLARED_ROW_CONTRACT,
            ),
        ],
    )
    assert pin["consumer_fact_schema_versions"] == [
        "chronicle.consumer_fact.v4",
        _UNDECLARED_ROW_CONTRACT,
    ]

    with pytest.raises(ValueError) as refusal:
        load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    _assert_undeclared_refusal(str(refusal.value), [_UNDECLARED_ROW_CONTRACT])


@pytest.mark.parametrize(
    ("versions", "undeclared"),
    [
        ([_UNDECLARED_ROW_CONTRACT], [_UNDECLARED_ROW_CONTRACT]),
        (
            ["chronicle.consumer_fact.v5", _UNDECLARED_ROW_CONTRACT],
            [_UNDECLARED_ROW_CONTRACT],
        ),
    ],
    ids=["undeclared_only", "declared_and_undeclared"],
)
def test_feed_identity_refuses_an_undeclared_row_contract(
    tmp_path, versions, undeclared
):
    """Factor declarations and restated identities go through the same check.

    ``chronicle_feed_identity`` selects the reviewed fields of a feed pin for
    reference factors, money normalization and the transport composer.
    """
    _, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    pin["source_commit"] = "c" * 40
    assert chronicle_feed_identity(pin)["consumer_fact_schema_versions"] == [
        "chronicle.consumer_fact.v4"
    ]

    with pytest.raises(ValueError) as refusal:
        chronicle_feed_identity({**pin, "consumer_fact_schema_versions": versions})

    _assert_undeclared_refusal(str(refusal.value), undeclared)


def test_feed_identity_refuses_a_foreign_row_contract_without_advising_a_declaration(
    tmp_path,
):
    """An id outside Chronicle's namespaces is not a row contract to declare.

    ``_declare`` refuses any namespace outside ``CHRONICLE_NAMESPACES``, so the
    message must not tell the reader to declare ``arch.consumer_fact.v1``.
    """
    _, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    pin["source_commit"] = "c" * 40

    with pytest.raises(ValueError) as refusal:
        chronicle_feed_identity(
            {
                **pin,
                "consumer_fact_schema_versions": [
                    "arch.consumer_fact.v1",
                    _UNDECLARED_ROW_CONTRACT,
                ],
            }
        )

    message = str(refusal.value)
    assert "['arch.consumer_fact.v1'] is not a Chronicle row contract" in message
    assert "cannot declare it" in message
    assert f"declare {[_UNDECLARED_ROW_CONTRACT]!r}" in message
    for declared in _DECLARED_ROW_CONTRACTS:
        assert declared in message


def test_feed_pin_refuses_rows_carrying_a_row_contract_the_pin_does_not_list(
    tmp_path,
):
    """Rows carrying a declared row contract the pin's list leaves out are refused."""
    artifact_dir, pin = write_pinned_artifact(
        tmp_path / "artifact",
        [
            _fact_row(schema_version="chronicle.consumer_fact.v4"),
            _fact_row(
                aggregate_fact_key="ledger.aggregate_fact.v2:def456",
                schema_version="chronicle.consumer_fact.v5",
            ),
        ],
    )
    pinned_v4 = {**pin, "consumer_fact_schema_versions": ["chronicle.consumer_fact.v4"]}

    with pytest.raises(ChronicleFeedPinMismatchError) as refusal:
        load_ledger_consumer_artifact(artifact_dir, feed_pin=pinned_v4)

    _assert_pin_mismatch(
        refusal.value,
        "consumer_fact_schema_versions",
        ["chronicle.consumer_fact.v4"],
        ["chronicle.consumer_fact.v4", "chronicle.consumer_fact.v5"],
    )


def test_feed_identity_refuses_a_row_contract_list_that_is_not_a_list(tmp_path):
    _, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    pin["source_commit"] = "c" * 40

    with pytest.raises(
        ValueError, match="consumer_fact_schema_versions must be a list"
    ):
        chronicle_feed_identity(
            {**pin, "consumer_fact_schema_versions": "chronicle.consumer_fact.v4"}
        )


def _committed_feed_identities():
    """``(resource, path, object)`` for each committed object naming row contracts.

    Every JSON resource of every workspace package, at any depth.
    """
    packages = paths_for("microcosm-build").repository / "packages"
    found = []

    def walk(node, resource, location):
        if isinstance(node, dict):
            if "consumer_fact_schema_versions" in node:
                found.append((resource, location, node))
            for key, child in node.items():
                walk(child, resource, f"{location}/{key}")
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, resource, f"{location}[{index}]")

    for path in sorted(packages.glob("*/src/**/*.json")):
        resource = path.relative_to(packages).as_posix()
        walk(json.loads(path.read_text()), resource, "")
    return found


def test_committed_feed_pins_and_restated_identities_name_declared_row_contracts():
    """The UK, US, NZ and BE pins, and every resource restating one, still pass."""
    identities = _committed_feed_identities()
    resources = {resource for resource, _location, _identity in identities}

    build = "microcosm-build/src/microcosm/build"
    assert {
        f"{build}/uk/chronicle_feed.json",
        f"{build}/us/chronicle_feed.json",
        f"{build}/nz/chronicle_feed.json",
        f"{build}/be/chronicle_feed.json",
        f"{build}/be/reference_inventory.json",
        f"{build}/be/reference_aging.json",
        f"{build}/nz/reference_inventory.json",
        f"{build}/nz/reference_aging.json",
        f"{build}/nz/msd_pre_activation_reconciliation.json",
    } <= resources
    for resource, location, identity in identities:
        versions = identity["consumer_fact_schema_versions"]
        assert all(
            is_accepted_consumer_fact_schema_version(version) for version in versions
        ), (resource, location)
        assert chronicle_feed_identity(identity)["consumer_fact_schema_versions"] == (
            versions
        ), (resource, location)


def test_feed_pin_rejects_changed_facts_with_self_consistent_manifest(tmp_path):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    facts_path = artifact_dir / "consumer_facts.jsonl"
    rows = [json.loads(line) for line in facts_path.read_text().splitlines()]
    rows[0]["value"] = 999
    changed_facts_sha256 = _write_facts(facts_path, rows)
    _rewrite_manifest(artifact_dir, facts_sha256=changed_facts_sha256)
    # The artifact's own checksum is valid; the reviewed feed pin must still
    # reject it before any consumer can use the substituted facts.
    assert load_ledger_consumer_artifact(artifact_dir).facts[0]["value"] == 999

    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    _assert_pin_mismatch(
        exc.value, "facts_sha256", pin["facts_sha256"], changed_facts_sha256
    )


def test_feed_pin_rejects_manifest_only_change(tmp_path):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    changed_manifest_sha256 = _rewrite_manifest(artifact_dir, producer_note="changed")
    assert (
        load_ledger_consumer_artifact(artifact_dir).facts_sha256 == pin["facts_sha256"]
    )

    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    _assert_pin_mismatch(
        exc.value, "manifest_sha256", pin["manifest_sha256"], changed_manifest_sha256
    )


@pytest.mark.parametrize(
    ("field", "altered"),
    [
        ("facts_sha256", "0" * 64),
        ("manifest_sha256", "0" * 64),
        ("artifact_schema_version", "policyengine_ledger.consumer_artifact.v2"),
        ("consumer_fact_schema_versions", ["chronicle.consumer_fact.v5"]),
        ("consumer_fact_schema_sha256", "0" * 64),
        ("fact_row_count", 2),
    ],
    ids=[
        "facts_sha256",
        "manifest_sha256",
        "artifact_schema_version",
        "consumer_fact_schema_versions",
        "consumer_fact_schema_sha256",
        "fact_row_count",
    ],
)
def test_feed_pin_rejects_each_identity_field(tmp_path, field, altered):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    changed_pin = {**pin, field: altered}

    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(artifact_dir, feed_pin=changed_pin)

    _assert_pin_mismatch(exc.value, field, altered, pin[field])


@pytest.mark.parametrize(
    "field",
    [
        "facts_sha256",
        "manifest_sha256",
        "artifact_schema_version",
        "consumer_fact_schema_versions",
        "consumer_fact_schema_sha256",
        "fact_row_count",
    ],
)
def test_feed_pin_requires_every_identity_field(tmp_path, field):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    del pin[field]

    with pytest.raises(ValueError, match=field):
        load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)


@pytest.mark.parametrize(
    ("field", "manifest_value"),
    [
        ("consumer_fact_schema_versions", ["chronicle.consumer_fact.v5"]),
        ("fact_row_count", 2),
    ],
)
def test_feed_pin_checks_manifest_declarations_against_observed_rows(
    tmp_path, field, manifest_value
):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    # Re-pin the changed manifest bytes to isolate its false declaration from
    # the separate byte-identity check. Rows still declare v4 and number one.
    pin["manifest_sha256"] = _rewrite_manifest(artifact_dir, **{field: manifest_value})

    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)

    _assert_pin_mismatch(exc.value, field, pin[field], manifest_value)


def test_feed_pin_checks_observed_rows_when_manifest_matches_pin(tmp_path):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    artifact = load_ledger_consumer_artifact(artifact_dir)
    # The row contracts the whole file carries are stored when it is read, so
    # the stored field, not the kept rows, is what the pin check compares.
    changed_artifact = replace(
        artifact, fact_schema_versions=("chronicle.consumer_fact.v5",)
    )

    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        validate_chronicle_feed_pin(changed_artifact, pin)

    _assert_pin_mismatch(
        exc.value,
        "consumer_fact_schema_versions",
        pin["consumer_fact_schema_versions"],
        ["chronicle.consumer_fact.v5"],
    )


def test_feed_pin_requires_artifact_manifest(tmp_path):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])

    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(
            artifact_dir / "consumer_facts.jsonl", feed_pin=pin
        )

    _assert_pin_mismatch(exc.value, "manifest_sha256", pin["manifest_sha256"], None)


def test_feed_pin_cannot_omit_schema_digest_even_when_manifest_omits_it(tmp_path):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    pin["manifest_sha256"] = _rewrite_manifest(
        artifact_dir, consumer_fact_schema_sha256=None
    )
    pin["consumer_fact_schema_sha256"] = None
    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(artifact_dir, feed_pin=pin)
    _assert_pin_mismatch(exc.value, "consumer_fact_schema_sha256", None, None)


def test_full_feed_pin_error_precedes_legacy_hash_error(tmp_path):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    facts_path = artifact_dir / "consumer_facts.jsonl"
    rows = [json.loads(line) for line in facts_path.read_text().splitlines()]
    rows[0]["value"] = 999
    changed_hash = _write_facts(facts_path, rows)
    _rewrite_manifest(artifact_dir, facts_sha256=changed_hash)
    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(
            artifact_dir, feed_pin=pin, expected_facts_sha256=pin["facts_sha256"]
        )
    _assert_pin_mismatch(exc.value, "facts_sha256", pin["facts_sha256"], changed_hash)


@pytest.mark.parametrize("hash_kind", ["facts", "manifest"])
@pytest.mark.parametrize(
    ("field", "altered"),
    [
        ("consumer_fact_schema_versions", ["chronicle.consumer_fact.v5"]),
        ("fact_row_count", 2),
    ],
)
def test_full_feed_row_pin_error_precedes_legacy_hash_error(
    tmp_path, hash_kind, field, altered
):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(
            artifact_dir,
            feed_pin={**pin, field: altered},
            **{f"expected_{hash_kind}_sha256": "0" * 64},
        )
    _assert_pin_mismatch(exc.value, field, altered, pin[field])


@pytest.fixture(scope="module")
def valid_feed_artifact(tmp_path_factory):
    artifact_dir, pin = write_pinned_artifact(
        tmp_path_factory.mktemp("feed-pin-property"), [_fact_row()]
    )
    return load_ledger_consumer_artifact(artifact_dir), pin


@settings(max_examples=60, deadline=None, database=None)
@given(
    field=st.sampled_from(
        [
            "facts_sha256",
            "manifest_sha256",
            "artifact_schema_version",
            "consumer_fact_schema_versions",
            "consumer_fact_schema_sha256",
            "fact_row_count",
        ]
    ),
    delta=st.integers(min_value=1, max_value=65535),
)
def test_single_field_feed_pin_perturbation_is_always_rejected(
    valid_feed_artifact, field, delta
):
    artifact, pin = valid_feed_artifact
    validate_chronicle_feed_pin(artifact, pin)
    previous = pin[field]
    if field.endswith("sha256"):
        index = delta % len(previous)
        replacement = format((int(previous[index], 16) + 1 + delta % 15) % 16, "x")
        altered = previous[:index] + replacement + previous[index + 1 :]
    elif field == "fact_row_count":
        altered = previous + delta
    elif field == "consumer_fact_schema_versions":
        altered = [f"chronicle.consumer_fact.v{4 + delta}"]
    else:
        altered = f"policyengine_ledger.consumer_artifact.v{1 + delta}"

    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        validate_chronicle_feed_pin(artifact, {**pin, field: altered})

    _assert_pin_mismatch(exc.value, field, altered, previous)


def test_committed_feed_pin_preserves_uk_runtime_expectations():
    build_root = paths_for("microcosm-build").package / "src/microcosm/build"
    # Run the unchanged reader without importing the entire country runtime.
    # Its resource lookup and parsing remain exactly the shipped implementation.
    reader = runpy.run_path(str(build_root / "uk_runtime/chronicle_feed.py"))
    resource = build_root / "uk/chronicle_feed.json"
    raw = json.loads(resource.read_text())
    runtime_pin = reader["load_uk_chronicle_feed"]().to_dict()

    assert {key: runtime_pin[key] for key in raw} == raw
    assert (
        runtime_pin["resource_sha256"]
        == hashlib.sha256(resource.read_bytes()).hexdigest()
    )
    assert runtime_pin["resource_size_bytes"] == resource.stat().st_size


def test_real_nz_artifact_matches_committed_feed_pin():
    artifact_path = os.environ.get("NZ_CHRONICLE_ARTIFACT")
    if not artifact_path:
        pytest.skip(
            "NZ_CHRONICLE_ARTIFACT is unset; real NZ Chronicle artifact unavailable"
        )

    from microcosm.build import load_country_spec

    spec = load_country_spec("nz")
    assert "chronicle_feed.json" in spec.resources
    resource = (
        paths_for("microcosm-build").package
        / "src/microcosm/build/nz/chronicle_feed.json"
    )
    pin = json.loads(resource.read_text())

    artifact = load_ledger_consumer_artifact(Path(artifact_path), feed_pin=pin)

    validate_chronicle_feed_pin(artifact, pin)
    assert artifact.fact_row_count == pin["fact_row_count"]
    assert artifact.schema_version == pin["artifact_schema_version"]
    assert list(artifact.fact_schema_versions) == pin["consumer_fact_schema_versions"]


def test_real_nz_lexical_opt_in_preserves_canonical_bytes():
    artifact_path = os.environ.get("NZ_CHRONICLE_ARTIFACT")
    if not artifact_path:
        pytest.skip("NZ_CHRONICLE_ARTIFACT is unset")
    pin_path = (
        paths_for("microcosm-build").package
        / "src/microcosm/build/nz/chronicle_feed.json"
    )
    pin = json.loads(pin_path.read_text())
    plain = load_ledger_consumer_artifact(artifact_path, feed_pin=pin)
    lexical = load_ledger_consumer_artifact(
        artifact_path, feed_pin=pin, lexical_floats=True
    )

    def floats(value):
        if isinstance(value, float):
            yield value
        elif isinstance(value, dict):
            for child in value.values():
                yield from floats(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from floats(child)

    plain_values, lexical_values = (
        list(floats(plain.facts)),
        list(floats(lexical.facts)),
    )
    assert plain_values
    assert all(type(value) is float for value in plain_values)
    assert all(type(value) is LexicalFloat for value in lexical_values)
    assert [float(value.lexical_token) for value in lexical_values] == plain_values
    assert canonical_json(plain.facts) == canonical_json(lexical.facts)


# ``keep_fact``: a reader keeps only the rows it can use (3.2 · 3). The file is
# still read once, in order, and every row is checked and described.

_LEDGER_AGGREGATE_KEY = "ledger.aggregate_fact.v2:abc123"


def _described_rows():
    """Rows whose keys, row contracts and sources differ, in file order."""

    return [
        _fact_row(
            aggregate_fact_key=_LEDGER_AGGREGATE_KEY,
            schema_version="chronicle.consumer_fact.v4",
        ),
        _fact_row(
            aggregate_fact_key="chronicle.aggregate_fact.v3:def456",
            semantic_fact_key="chronicle.semantic_fact.v9:undeclared",
            source={"source_name": "ons"},
            schema_version="chronicle.consumer_fact.v5",
        ),
        _fact_row(
            aggregate_fact_key="populace_us_trade.a.v1:minted",
            source={"source_name": "hmrc"},
        ),
        _fact_row(
            aggregate_fact_key="chronicle.aggregate_fact.v3:ghi789",
            source={"source_name": "ons"},
            assertion="source_projection",
        ),
    ]


def _whole_file_description(artifact):
    return (
        artifact.fact_row_count,
        artifact.fact_schema_versions,
        artifact.fact_key_epochs,
        artifact.undeclared_fact_key_domains,
        artifact.provenance(),
    )


def test_keep_fact_keeps_only_the_rows_it_accepts_in_file_order(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    _write_facts(facts_path, _described_rows())

    artifact = load_ledger_consumer_artifact(
        facts_path, keep_fact=lambda fact: fact["source"]["source_name"] == "ons"
    )

    assert [fact["aggregate_fact_key"] for fact in artifact.facts] == [
        "chronicle.aggregate_fact.v3:def456",
        "chronicle.aggregate_fact.v3:ghi789",
    ]


def test_keep_fact_unset_keeps_every_row(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    _write_facts(facts_path, _described_rows())

    assert load_ledger_consumer_artifact(facts_path).facts == tuple(
        json.loads(line) for line in facts_path.read_text().splitlines()
    )


@pytest.mark.parametrize(
    "keep_fact",
    [
        lambda fact: fact["source"]["source_name"] == "ons",
        lambda fact: fact["source"]["source_name"] == "irs_soi",
        lambda fact: False,
    ],
    ids=["two_rows", "one_row", "no_row"],
)
def test_keep_fact_describes_the_whole_file_not_the_kept_rows(tmp_path, keep_fact):
    artifact_dir = _write_artifact_dir(tmp_path, _described_rows())

    every_row = load_ledger_consumer_artifact(artifact_dir)
    kept = load_ledger_consumer_artifact(artifact_dir, keep_fact=keep_fact)

    assert len(kept.facts) < len(every_row.facts)
    assert _whole_file_description(kept) == _whole_file_description(every_row)
    assert kept.fact_row_count == 4
    assert kept.fact_schema_versions == (
        "chronicle.consumer_fact.v4",
        "chronicle.consumer_fact.v5",
    )
    assert kept.undeclared_fact_key_domains == ("chronicle.semantic_fact.v9",)


def test_keep_fact_that_drops_every_row_is_not_an_empty_file(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    _write_facts(facts_path, _described_rows())

    artifact = load_ledger_consumer_artifact(facts_path, keep_fact=lambda fact: False)

    assert artifact.facts == ()
    assert artifact.fact_row_count == 4


def test_keep_fact_still_refuses_a_file_without_rows(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    facts_path.write_text("\n")

    with pytest.raises(ValueError, match="feed is empty"):
        load_ledger_consumer_artifact(facts_path, keep_fact=lambda fact: True)


@pytest.mark.parametrize(
    ("bad_line", "message"),
    [
        (json.dumps(_fact_row(assertion="guess")), "unsupported assertion"),
        ("[1, 2]", "expected object"),
        ("{not json", "Invalid Ledger facts JSONL row 2"),
    ],
    ids=["assertion", "not_an_object", "not_json"],
)
def test_keep_fact_still_checks_the_rows_it_drops(tmp_path, bad_line, message):
    facts_path = tmp_path / "consumer_facts.jsonl"
    facts_path.write_text(json.dumps(_fact_row()) + "\n" + bad_line + "\n")

    with pytest.raises(ValueError, match=message):
        load_ledger_consumer_artifact(facts_path, keep_fact=lambda fact: False)


def test_keep_fact_sees_every_row_once_in_file_order(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    rows = _described_rows()
    _write_facts(facts_path, rows)
    seen = []

    load_ledger_consumer_artifact(
        facts_path, keep_fact=lambda fact: seen.append(fact["aggregate_fact_key"])
    )

    assert seen == [row["aggregate_fact_key"] for row in rows]


def test_keep_fact_is_not_called_before_the_hash_checks(tmp_path):
    facts_path = tmp_path / "consumer_facts.jsonl"
    _write_facts(facts_path, _described_rows())

    def refuse(fact):
        raise AssertionError("a row was read before the hash check")

    with pytest.raises(ValueError, match="do not match the pinned hash"):
        load_ledger_consumer_artifact(
            facts_path, expected_facts_sha256="0" * 64, keep_fact=refuse
        )


def test_keep_fact_passes_a_full_pin_on_the_whole_file(tmp_path):
    artifact_dir, pin = write_pinned_artifact(
        tmp_path / "artifact", [_fact_row(), _fact_row(source={"source_name": "x"})]
    )

    artifact = load_ledger_consumer_artifact(
        artifact_dir, feed_pin=pin, keep_fact=lambda fact: False
    )

    assert artifact.facts == ()
    assert artifact.fact_row_count == pin["fact_row_count"] == 2


def test_keep_fact_keeps_a_full_pin_refusal(tmp_path):
    artifact_dir, pin = write_pinned_artifact(tmp_path / "artifact", [_fact_row()])
    pin["fact_row_count"] = 2

    with pytest.raises(ChronicleFeedPinMismatchError) as exc:
        load_ledger_consumer_artifact(
            artifact_dir, feed_pin=pin, keep_fact=lambda fact: False
        )

    _assert_pin_mismatch(exc.value, "fact_row_count", 2, 1)


def test_an_artifact_built_without_the_loader_describes_its_rows():
    rows = tuple(_described_rows())

    artifact = LedgerConsumerArtifact(
        path=Path("consumer_facts.jsonl"), facts=rows, facts_sha256="0" * 64
    )

    assert artifact.fact_row_count == 4
    assert artifact.fact_schema_versions == consumer_fact_schema_versions_of(rows)
    assert artifact.fact_key_epochs == feed_fact_key_epochs(rows)
    assert artifact.undeclared_fact_key_domains == (
        feed_undeclared_fact_key_domains(rows)
    )


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_fact_row()],
        _described_rows(),
        list(reversed(_described_rows())),
        [_fact_row(aggregate_fact_key="populace_us_trade.a.v1:minted")],
    ],
    ids=["none", "ledger", "mixed", "mixed_reversed", "minted"],
)
def test_key_domains_of_rows_equal_the_whole_file_calls(rows):
    from microcosm.build import ledger_artifact

    assert ledger_artifact._key_domains_of_rows(iter(rows)) == (
        feed_fact_key_epochs(rows),
        feed_undeclared_fact_key_domains(rows),
    )


def test_key_domains_of_rows_on_the_published_fixture_rows():
    from microcosm.build import ledger_artifact

    rows = [*chronicle_v4_fact_rows(), *chronicle_v5_fact_rows()]

    assert ledger_artifact._key_domains_of_rows(iter(rows)) == (
        feed_fact_key_epochs(rows),
        feed_undeclared_fact_key_domains(rows),
    )
