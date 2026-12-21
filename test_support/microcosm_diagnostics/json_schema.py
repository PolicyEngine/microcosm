"""Check diagnostics documents the way a JSON Schema intake would: calibration
diagnostics, check results and verification reports."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping

from jsonschema import Draft202012Validator, ValidationError

from microcosm import diagnostics


def _refuse_non_finite_literal(literal: str) -> float:
    raise ValueError(f"strict JSON has no {literal} literal")


def load_strict_json(text: str | bytes) -> object:
    """Decode RFC 8259 JSON, refusing the NaN and Infinity tokens Python accepts."""

    return json.loads(text, parse_constant=_refuse_non_finite_literal)


def _leaf_errors(errors: Iterable[ValidationError]) -> Iterator[ValidationError]:
    """Descend into ``anyOf`` branches so each error names its innermost path."""

    for error in errors:
        if error.context:
            yield from _leaf_errors(error.context)
        else:
            yield error


def json_schema_errors(document: object, schema: Mapping[str, object]) -> list[str]:
    """Return every ``<JSON path>: <message>`` error, sorted for stable output."""

    validator = Draft202012Validator(schema)
    return sorted(
        f"{error.json_path}: {error.message}"
        for error in _leaf_errors(validator.iter_errors(document))
    )


def published_json_schema_errors(document: object) -> list[str]:
    """Return the errors against the committed schema file consumers read.

    A document declaring ``schema_version`` 9 is checked against the schema-9
    file the writer's output must satisfy; any other document against the
    schema-8 file, so a schema-8 document is still checked as before.
    """

    schema_version = (
        document.get("schema_version") if isinstance(document, Mapping) else None
    )
    schema = (
        diagnostics.load_calibration_diagnostics_v9_json_schema()
        if schema_version == 9
        else diagnostics.load_calibration_diagnostics_v8_json_schema()
    )
    return json_schema_errors(document, schema)


#: The loader of the committed schema each check document's ``kind`` names.
_CHECK_SCHEMA_LOADERS = {
    "microcosm_check_results": "load_check_results_v1_json_schema",
    "microcosm_verification_report": "load_verification_report_v1_json_schema",
}


def committed_check_schema_errors(document: Mapping[str, object]) -> list[str]:
    """Return the errors against the committed schema the document's ``kind``
    names: the check results schema or the verification report schema.

    ``published_json_schema_errors`` sends any document that isn't schema 9 to
    the calibration schema-8 file, so it can't check these. A document of
    another kind is refused, so it can't pass by naming no schema.
    """

    kind = document.get("kind")
    if kind not in _CHECK_SCHEMA_LOADERS:
        raise ValueError(f"no committed check schema for kind {kind!r}")
    load_schema = getattr(diagnostics, _CHECK_SCHEMA_LOADERS[kind])
    return json_schema_errors(document, load_schema())


def model_validator_names(core_schema: object) -> set[str]:
    """Every validator function pydantic runs for a model, by qualified name.

    Pass the model's ``__pydantic_core_schema__``.
    """

    names: set[str] = set()
    pending = [core_schema]
    visited: set[int] = set()
    while pending:
        node = pending.pop()
        if id(node) in visited:
            continue
        visited.add(id(node))
        if isinstance(node, dict):
            if str(node.get("type", "")).startswith("function-"):
                names.add(node["function"]["function"].__qualname__)
            pending.extend(node.values())
        elif isinstance(node, (list, tuple)):
            pending.extend(node)
    return names


#: A change made in place to a JSON document, for a test's case table.
DocumentMutation = Callable[[dict], None]


def set_value(path: tuple[object, ...], value: object) -> DocumentMutation:
    """Set the value at ``path``, a tuple of object keys and list indexes."""

    def mutate(document: dict) -> None:
        owner = document
        for part in path[:-1]:
            owner = owner[part]
        owner[path[-1]] = value

    return mutate


def delete_value(path: tuple[object, ...]) -> DocumentMutation:
    """Delete the value at ``path``, a tuple of object keys and list indexes."""

    def mutate(document: dict) -> None:
        owner = document
        for part in path[:-1]:
            owner = owner[part]
        del owner[path[-1]]

    return mutate


def all_of(*mutations: DocumentMutation) -> DocumentMutation:
    """Apply ``mutations`` in order."""

    def mutate(document: dict) -> None:
        for mutation in mutations:
            mutation(document)

    return mutate
