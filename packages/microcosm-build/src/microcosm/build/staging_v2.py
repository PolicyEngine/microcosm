"""Version 2 staging telemetry file contract.

The one staging run-file contract for every country's builds: country modules
supply repository configuration and identify the country in each run record,
and may name the result files their review found to hold tables of
aggregates (:class:`StagingContentPolicy`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Literal, NoReturn

from jsonschema import Draft202012Validator, FormatChecker
from microcosm_emitter_interface.staging import ReadBackResult

from microcosm.build.staging_storage import (
    FinalCommitCheck,
    RunFileEmitter,
    RunFileHandOver,
    warn_final_commit_unconfirmed,
    warn_hand_over_failure,
)

#: The delivery summary's contract version. Its shape has not changed since version 2,
#: and publishers and release assemblers pin it, so it does not follow the documents.
STAGING_CONTRACT_VERSION = 2
#: The schema version of the run documents this writer emits. Version 3 adds the
#: ``blocked`` run status with its ``block`` details, and ``failure_class`` on failures.
STAGING_DOCUMENT_VERSION = 3
#: Document versions this module reads: every historical run stays valid.
SUPPORTED_DOCUMENT_VERSIONS = (2, 3)
DEFAULT_STAGING_PREFIX = "runs"

RUN_MANIFEST_SCHEMA = "microcosm.staging.run-manifest"
PROGRESS_SCHEMA = "microcosm.staging.progress"
CALIBRATION_PROGRESS_SCHEMA = "microcosm.staging.calibration-progress"
EVENT_SCHEMA = "microcosm.staging.event"

DeliveryMode = Literal["local_and_remote", "local_only", "disabled"]
#: The status of a stage event a caller records (``stage``).
EventStatus = Literal["started", "completed", "failed", "progress"]
#: The longest message a document or event carries.
MAX_MESSAGE_CHARACTERS = 500
LifecycleStatus = Literal["running", "completed", "blocked", "failed"]

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SCHEMA_NAMES = {
    RUN_MANIFEST_SCHEMA,
    PROGRESS_SCHEMA,
    CALIBRATION_PROGRESS_SCHEMA,
    EVENT_SCHEMA,
}
_ARTIFACT_KINDS = {
    "aggregate_diagnostics",
    "build_metadata",
    "sampling_receipt",
    "validation_summary",
}
_ARTIFACT_CLASSIFICATIONS = {"aggregate", "non_row_level"}
_PROHIBITED_SUFFIXES = {
    ".7z",
    ".arrow",
    ".csv",
    ".feather",
    ".gz",
    ".h5",
    ".hdf",
    ".hdf5",
    ".npz",
    ".parquet",
    ".rar",
    ".tab",
    ".tar",
    ".tsv",
    ".xz",
    ".zip",
}
_PROHIBITED_CONTENT_KEYS = {
    "access_key",
    "access_token",
    "api_key",
    "api_token",
    "auth_token",
    "authorization",
    "benunit_id",
    "credential",
    "credentials",
    "env",
    "environment",
    "environment_variables",
    "household_id",
    "password",
    "passwd",
    "person_id",
    "raw_record",
    "raw_records",
    "row_id",
    "secret",
    "secrets",
    "source_value",
    "source_values",
    "token",
    "tokens",
}
_ROW_COLLECTION_KEYS = {
    "benunits",
    "households",
    "individuals",
    "people",
    "persons",
    "raw_data",
    "records",
    "rows",
    "source_data",
}
_INDIVIDUAL_RECORD_KEYS = {
    "address",
    "age",
    "birth_date",
    "date_of_birth",
    "email",
    "first_name",
    "income",
    "last_name",
    "name",
    "national_insurance_number",
    "nino",
    "phone",
    "postcode",
    "ssn",
    "zip_code",
}
_MAX_REMOTE_FILE_BYTES = 5 * 1024 * 1024
#: The emitter refuses a whole hand-over in which one file is larger than
#: this, or whose files together are larger than ``EMITTER_MAX_REQUEST_BYTES``.
EMITTER_MAX_FILE_BYTES = 32 * 1024 * 1024
EMITTER_MAX_REQUEST_BYTES = 64 * 1024 * 1024
#: The documents every hand-over carries: the run manifest, the progress, the
#: events and the calibration progress.
_RUN_DOCUMENTS = 4


class StagingContractError(ValueError):
    """A version 2 record or bundle violates the published contract."""


class StagingContentError(StagingContractError):
    """A file is not permitted in a staging repository."""


class StagingReadBackError(StagingContractError):
    """Authenticated verification could not read back the uploaded run."""


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    item = getattr(value, "item", None)
    if callable(item):
        return _jsonable(item())
    return str(value)


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(_jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _ndjson_bytes(events: list[dict[str, Any]]) -> bytes:
    return (
        "".join(
            json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
            for event in events
        )
    ).encode()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_identifier(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise StagingContractError(
            f"{label} must match {_SAFE_ID.pattern!r}; received {value!r}."
        )
    return value


def _safe_relative_path(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StagingContractError(f"{label} must be a non-empty relative path.")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise StagingContractError(f"{label} must not escape its contract root.")
    if any(not part or part in {"/", "\\"} for part in path.parts):
        raise StagingContractError(f"{label} contains an invalid path segment.")
    return path.as_posix()


def _normalized_content_key(value: object) -> str:
    """Normalize JSON property names before applying disclosure rules."""

    with_word_boundaries = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(value))
    return re.sub(r"[^a-z0-9]+", "_", with_word_boundaries.lower()).strip("_")


def _schema_identity(name: str, version: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "schema_name": {"const": name},
            "schema_version": {"const": version},
        },
        "required": ["schema_name", "schema_version"],
    }


_SAFE_ID_SCHEMA = {"type": "string", "pattern": _SAFE_ID.pattern}
_NULLABLE_SAFE_ID_SCHEMA = {"anyOf": [_SAFE_ID_SCHEMA, {"type": "null"}]}
_TIMESTAMP_SCHEMA = {"type": "string", "format": "date-time"}
_SHA256_SCHEMA = {"type": "string", "pattern": _SHA256.pattern}

_SAMPLE_SCHEMA: dict[str, Any] = {
    "type": ["object", "null"],
    "properties": {"mode": {"const": "full"}},
    "required": ["mode"],
    "additionalProperties": False,
}

_DELIVERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "contract_version": {"const": STAGING_CONTRACT_VERSION},
        "enabled": {"type": "boolean"},
        "mode": {"enum": ["local_and_remote", "local_only", "disabled"]},
        "run_id": _NULLABLE_SAFE_ID_SCHEMA,
        "configured_repository": {"type": ["string", "null"], "minLength": 1},
        "upload_attempts": {"type": "integer", "minimum": 0},
        "upload_successes": {"type": "integer", "minimum": 0},
        "read_back": {"enum": ["not_requested", "passed", "failed"]},
        "last_error_code": {"type": ["string", "null"], "pattern": "^[A-Z0-9_]+$"},
        "opt_out_reason": {"type": ["string", "null"], "minLength": 1},
    },
    "required": [
        "contract_version",
        "enabled",
        "mode",
        "run_id",
        "configured_repository",
        "upload_attempts",
        "upload_successes",
        "read_back",
        "last_error_code",
        "opt_out_reason",
    ],
    "additionalProperties": False,
}

_ARTIFACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "logical_name": _SAFE_ID_SCHEMA,
        "artifact_kind": {"enum": sorted(_ARTIFACT_KINDS)},
        "contract_relative_path": {"type": "string", "minLength": 1},
        "media_type": {"const": "application/json"},
        "sha256": _SHA256_SCHEMA,
        "classification": {"enum": sorted(_ARTIFACT_CLASSIFICATIONS)},
    },
    "required": [
        "logical_name",
        "artifact_kind",
        "contract_relative_path",
        "media_type",
        "sha256",
        "classification",
    ],
    "additionalProperties": False,
}

_FAILURE_SCHEMA: dict[str, Any] = {
    "type": ["object", "null"],
    "properties": {
        "error_code": {"type": "string", "pattern": "^[A-Z0-9_]+$"},
        "error_type": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]*$"},
        "message": {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_MESSAGE_CHARACTERS,
        },
        "local_diagnostic_reference": {"type": ["string", "null"], "maxLength": 200},
    },
    "required": [
        "error_code",
        "error_type",
        "message",
        "local_diagnostic_reference",
    ],
    "additionalProperties": False,
}

_FAILURE_SCHEMA_V3: dict[str, Any] = {
    **_FAILURE_SCHEMA,
    "properties": {
        **_FAILURE_SCHEMA["properties"],
        "failure_class": {
            "type": ["string", "null"],
            "pattern": "^[a-z][a-z0-9_]*$",
        },
    },
    "required": [*_FAILURE_SCHEMA["required"], "failure_class"],
}

#: Why a run's gates refused its candidate (version 3). ``phase`` names the
#: check-file stage that refused it (``national.preflight``, ``calibration.end``,
#: ``spine.assembled``); any identifier is accepted.
_BLOCK_SCHEMA: dict[str, Any] = {
    "type": ["object", "null"],
    "properties": {
        "phase": _SAFE_ID_SCHEMA,
        "blocking_failure_count": {"type": "integer", "minimum": 1},
        "blocking_gate_ids": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 200},
        },
    },
    "required": ["phase", "blocking_failure_count", "blocking_gate_ids"],
    "additionalProperties": False,
}

_PIPELINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": _SAFE_ID_SCHEMA,
        "version": {"type": "string", "minLength": 1},
    },
    "required": ["id", "version"],
    "additionalProperties": False,
}

_RUN_STATUSES: dict[int, list[str]] = {
    2: ["running", "completed", "failed"],
    3: ["running", "completed", "blocked", "failed"],
}
_EVENT_STATUSES: dict[int, list[str]] = {
    2: ["started", "completed", "failed", "progress"],
    3: ["started", "completed", "failed", "progress", "blocked"],
}

_RUN_FIELDS: dict[str, Any] = {
    "run_id": _SAFE_ID_SCHEMA,
    "country_code": {"type": "string", "pattern": "^[A-Z]{2}$"},
    "operation_id": _SAFE_ID_SCHEMA,
    "pipeline": _PIPELINE_SCHEMA,
    "candidate_id": _SAFE_ID_SCHEMA,
    "release_id": _NULLABLE_SAFE_ID_SCHEMA,
    "run_kind": _SAFE_ID_SCHEMA,
    "non_release": {"type": "boolean"},
    "started_at": _TIMESTAMP_SCHEMA,
    "updated_at": _TIMESTAMP_SCHEMA,
    "status": {"enum": ["running", "completed", "failed"]},
    "current_stage": _SAFE_ID_SCHEMA,
}
_RUN_REQUIRED = list(_RUN_FIELDS)


def _object_schema(
    name: str,
    properties: Mapping[str, Any],
    required: list[str],
    version: int,
) -> dict[str, Any]:
    identity = _schema_identity(name, version)
    return {
        "type": "object",
        "properties": {**identity["properties"], **properties},
        "required": [*identity["required"], *required],
        "additionalProperties": False,
    }


def _schemas(version: int) -> dict[str, dict[str, Any]]:
    """The four document schemas of one contract version."""

    run_fields = {**_RUN_FIELDS, "status": {"enum": _RUN_STATUSES[version]}}
    failure_schema = _FAILURE_SCHEMA if version == 2 else _FAILURE_SCHEMA_V3
    block = {} if version == 2 else {"block": _BLOCK_SCHEMA}
    block_required = [] if version == 2 else ["block"]
    return {
        RUN_MANIFEST_SCHEMA: _object_schema(
            RUN_MANIFEST_SCHEMA,
            {
                **run_fields,
                "sample": _SAMPLE_SCHEMA,
                "delivery": _DELIVERY_SCHEMA,
                "artifacts": {"type": "array", "items": _ARTIFACT_SCHEMA},
                "failure": failure_schema,
                **block,
                "paths": {
                    "type": "object",
                    "properties": {
                        "progress": {"type": "string"},
                        "events": {"type": "string"},
                        "calibration_progress": {"type": ["string", "null"]},
                    },
                    "required": ["progress", "events", "calibration_progress"],
                    "additionalProperties": False,
                },
            },
            [
                *_RUN_REQUIRED,
                "sample",
                "delivery",
                "artifacts",
                "failure",
                *block_required,
                "paths",
            ],
            version,
        ),
        PROGRESS_SCHEMA: _object_schema(
            PROGRESS_SCHEMA,
            {
                **run_fields,
                "sample": _SAMPLE_SCHEMA,
                "delivery": _DELIVERY_SCHEMA,
                "message": {
                    "type": ["string", "null"],
                    "maxLength": MAX_MESSAGE_CHARACTERS,
                },
                "details": {"type": "object"},
                "failure": failure_schema,
                **block,
            },
            [
                *_RUN_REQUIRED,
                "sample",
                "delivery",
                "message",
                "details",
                "failure",
                *block_required,
            ],
            version,
        ),
        CALIBRATION_PROGRESS_SCHEMA: _object_schema(
            CALIBRATION_PROGRESS_SCHEMA,
            {
                "run_id": _SAFE_ID_SCHEMA,
                "candidate_id": _SAFE_ID_SCHEMA,
                "updated_at": _TIMESTAMP_SCHEMA,
                "events": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "timestamp": _TIMESTAMP_SCHEMA,
                            "epoch": {"type": ["integer", "null"], "minimum": 0},
                            "epochs": {"type": ["integer", "null"], "minimum": 0},
                            "phase": {"type": ["string", "null"]},
                            "loss": {"type": ["number", "null"]},
                            "iteration": {"type": ["integer", "null"], "minimum": 0},
                            "budget_search": {
                                "type": ["integer", "null"],
                                "minimum": 0,
                            },
                            "budget_iteration": {
                                "type": ["integer", "null"],
                                "minimum": 0,
                            },
                            "budget_iters": {
                                "type": ["integer", "null"],
                                "minimum": 0,
                            },
                            "l0_lambda": {"type": ["number", "null"]},
                        },
                        "required": [
                            "timestamp",
                            "epoch",
                            "epochs",
                            "phase",
                            "loss",
                            "iteration",
                            "budget_search",
                            "budget_iteration",
                            "budget_iters",
                            "l0_lambda",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            ["run_id", "candidate_id", "updated_at", "events"],
            version,
        ),
        EVENT_SCHEMA: _object_schema(
            EVENT_SCHEMA,
            {
                "sequence": {"type": "integer", "minimum": 1},
                "timestamp": _TIMESTAMP_SCHEMA,
                "event_type": {"enum": ["stage", "calibration"]},
                "run_id": _SAFE_ID_SCHEMA,
                "stage_id": _SAFE_ID_SCHEMA,
                "status": {"enum": _EVENT_STATUSES[version]},
                "message": {
                    "type": ["string", "null"],
                    "maxLength": MAX_MESSAGE_CHARACTERS,
                },
                "details": {"type": "object"},
            },
            [
                "sequence",
                "timestamp",
                "event_type",
                "run_id",
                "stage_id",
                "status",
                "message",
                "details",
            ],
            version,
        ),
    }


SCHEMAS_BY_VERSION: dict[int, dict[str, dict[str, Any]]] = {
    version: _schemas(version) for version in SUPPORTED_DOCUMENT_VERSIONS
}
#: The schemas of the documents this writer emits.
SCHEMAS: dict[str, dict[str, Any]] = SCHEMAS_BY_VERSION[STAGING_DOCUMENT_VERSION]


def validate_staging_delivery(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a version 2 delivery summary."""

    normalized = _jsonable(payload)
    validator = Draft202012Validator(_DELIVERY_SCHEMA)
    errors = sorted(
        validator.iter_errors(normalized), key=lambda error: list(error.path)
    )
    if errors:
        raise StagingContractError(errors[0].message)
    enabled = normalized["enabled"]
    mode = normalized["mode"]
    repository = normalized["configured_repository"]
    run_id = normalized["run_id"]
    reason = normalized["opt_out_reason"]
    attempts = normalized["upload_attempts"]
    successes = normalized["upload_successes"]
    read_back = normalized["read_back"]
    error_code = normalized["last_error_code"]
    if successes > attempts:
        raise StagingContractError("upload_successes cannot exceed upload_attempts.")
    if enabled:
        if mode == "disabled" or run_id is None or reason is not None:
            raise StagingContractError(
                "Enabled staging has contradictory delivery fields."
            )
        if mode == "local_and_remote":
            if not isinstance(repository, str) or not repository.strip():
                raise StagingContractError(
                    "Remote staging requires a configured repository."
                )
            if read_back == "passed" and successes == 0:
                raise StagingContractError(
                    "Successful read-back requires at least one successful upload."
                )
            expected_read_back_error = (
                "READ_BACK_FAILED" if read_back == "failed" else None
            )
            if (
                read_back in {"passed", "failed"}
                and error_code != expected_read_back_error
            ):
                raise StagingContractError(
                    "Remote read-back status contradicts last_error_code."
                )
            if read_back == "not_requested" and error_code not in {
                None,
                "UPLOAD_FAILED",
            }:
                raise StagingContractError(
                    "Remote delivery has an error unrelated to its recorded state."
                )
        if mode == "local_only":
            if repository is not None:
                raise StagingContractError(
                    "Local-only staging cannot name a repository."
                )
            if attempts or successes or read_back != "not_requested" or error_code:
                raise StagingContractError(
                    "Local-only staging cannot report remote delivery activity."
                )
    elif (
        mode != "disabled"
        or run_id is not None
        or repository is not None
        or not isinstance(reason, str)
        or not reason.strip()
        or attempts
        or successes
        or read_back != "not_requested"
        or error_code is not None
    ):
        raise StagingContractError(
            "Disabled staging has contradictory delivery fields."
        )
    return normalized


def disabled_staging_delivery(reason: str) -> dict[str, Any]:
    """Return explicit version 2 evidence for a deliberate staging opt-out."""

    if not isinstance(reason, str) or not reason.strip():
        raise StagingContractError("A deliberate staging opt-out requires a reason.")
    return validate_staging_delivery(
        {
            "contract_version": STAGING_CONTRACT_VERSION,
            "enabled": False,
            "mode": "disabled",
            "run_id": None,
            "configured_repository": None,
            "upload_attempts": 0,
            "upload_successes": 0,
            "read_back": "not_requested",
            "last_error_code": None,
            "opt_out_reason": reason.strip(),
        }
    )


def validate_staging_document(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one independently identified staging document (version 2 or 3)."""

    normalized = _jsonable(payload)
    name = normalized.get("schema_name")
    version = normalized.get("schema_version")
    if name not in _SCHEMA_NAMES or version not in SCHEMAS_BY_VERSION:
        raise StagingContractError(
            f"Unsupported staging schema identity: {name!r} version {version!r}."
        )
    validator = Draft202012Validator(
        SCHEMAS_BY_VERSION[version][name], format_checker=FormatChecker()
    )
    errors = sorted(
        validator.iter_errors(normalized), key=lambda error: list(error.path)
    )
    if errors:
        path = ".".join(str(part) for part in errors[0].absolute_path)
        label = f" at {path}" if path else ""
        raise StagingContractError(f"Invalid {name}{label}: {errors[0].message}")
    if name in {RUN_MANIFEST_SCHEMA, PROGRESS_SCHEMA}:
        if normalized["non_release"] != (normalized["release_id"] is None):
            raise StagingContractError(
                "non_release must be true exactly when release_id is absent."
            )
        delivery = validate_staging_delivery(normalized["delivery"])
        status = normalized["status"]
        if status == "running" and delivery["read_back"] != "not_requested":
            raise StagingContractError(
                "Running staging runs cannot report completed remote read-back."
            )
        if status == "failed" and normalized["failure"] is None:
            raise StagingContractError("Failed runs require sanitized failure data.")
        if status != "failed" and normalized["failure"] is not None:
            raise StagingContractError("Non-failed runs cannot contain failure data.")
        if version >= 3:
            if status == "blocked" and normalized["block"] is None:
                raise StagingContractError(
                    "Blocked runs require the gate phase and gates that refused them."
                )
            if status != "blocked" and normalized["block"] is not None:
                raise StagingContractError(
                    "Non-blocked runs cannot contain block data."
                )
    return normalized


#: The version 2 name, kept for callers that predate version 3.
validate_v2_document = validate_staging_document


@dataclass(frozen=True)
class StagingContentPolicy:
    """Validate every remote file before a transport operation.

    ``aggregate_tables`` names, by logical name, the artifacts a review found
    to hold tables of aggregates: each may hold lists of objects (one per
    state, age band, program or target, say), up to its own size limit, at
    most the emitter's ``EMITTER_MAX_FILE_BYTES``. Every other check still
    applies to them: no sensitive or row-level field, no individual record,
    no row collection. ``max_artifact_bytes`` sets what one run's artifacts
    may hold together (``artifact_budget_bytes``); left unset, it is what
    remains of the emitter's request limit once a hand-over's four documents,
    each up to ``max_file_bytes``, are in.
    """

    max_file_bytes: int = _MAX_REMOTE_FILE_BYTES
    aggregate_tables: Mapping[str, int] = dataclass_field(default_factory=dict)
    max_artifact_bytes: int | None = None

    @property
    def artifact_budget_bytes(self) -> int:
        """What one run's artifacts may hold together, in bytes."""
        if self.max_artifact_bytes is not None:
            return self.max_artifact_bytes
        return EMITTER_MAX_REQUEST_BYTES - _RUN_DOCUMENTS * self.max_file_bytes

    def __post_init__(self) -> None:
        if self.max_artifact_bytes is not None and (
            isinstance(self.max_artifact_bytes, bool)
            or not isinstance(self.max_artifact_bytes, int)
            or self.max_artifact_bytes < 1
        ):
            raise StagingContractError("max_artifact_bytes must be a positive integer.")
        if self.artifact_budget_bytes < 1:
            raise StagingContractError(
                f"A max_file_bytes of {self.max_file_bytes} leaves no room for "
                "artifacts within the emitter's request limit; set "
                "max_artifact_bytes."
            )
        tables: dict[str, int] = {}
        for logical_name, limit in dict(self.aggregate_tables).items():
            _safe_identifier(logical_name, label="aggregate table logical name")
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise StagingContractError(
                    f"Aggregate table {logical_name!r} needs a positive byte limit."
                )
            if limit > EMITTER_MAX_FILE_BYTES:
                raise StagingContractError(
                    f"Aggregate table {logical_name!r} cannot be larger than the "
                    f"emitter's {EMITTER_MAX_FILE_BYTES}-byte limit for one file."
                )
            tables[logical_name] = limit
        object.__setattr__(self, "aggregate_tables", MappingProxyType(tables))

    def validate_payload(self, payload: Any) -> None:
        self._reject_sensitive_keys(payload)

    def validate_artifact_payload(
        self, payload: Any, *, logical_name: str | None = None
    ) -> None:
        """Require reviewed artifacts to use aggregate JSON.

        Only an artifact named in ``aggregate_tables`` may hold lists of
        objects.
        """

        if not isinstance(payload, Mapping):
            raise StagingContentError(
                "Reviewed staging artifacts must contain a JSON object."
            )
        self.validate_payload(payload)
        if logical_name not in self.aggregate_tables:
            self._reject_record_collections(payload)

    def _file_limit(self, safe_path: str) -> int:
        """A reviewed aggregate table's own limit, else ``max_file_bytes``."""
        path = PurePosixPath(safe_path)
        if path.parent.name == "artifacts" and path.suffix == ".json":
            return self.aggregate_tables.get(path.stem, self.max_file_bytes)
        return self.max_file_bytes

    def validate_remote_file(self, path: str, data: bytes) -> None:
        safe_path = _safe_relative_path(path, label="remote path")
        suffix = PurePosixPath(safe_path).suffix.lower()
        if suffix in _PROHIBITED_SUFFIXES:
            raise StagingContentError(f"Prohibited staging file type: {suffix}.")
        if suffix not in {".json", ".ndjson"}:
            raise StagingContentError(
                f"Unapproved staging file type: {suffix or '<none>'}."
            )
        limit = self._file_limit(safe_path)
        if len(data) > limit:
            raise StagingContentError(f"Staging file exceeds the {limit}-byte limit.")
        try:
            if suffix == ".ndjson":
                values = [
                    json.loads(line) for line in data.decode().splitlines() if line
                ]
            else:
                values = json.loads(data)
        except (UnicodeDecodeError, ValueError) as exc:
            raise StagingContentError(
                "Staging files must contain valid UTF-8 JSON."
            ) from exc
        self.validate_payload(values)

    def validate_artifact(
        self,
        *,
        logical_name: str,
        artifact_kind: str,
        source: Path,
        classification: str,
    ) -> bytes:
        _safe_identifier(logical_name, label="artifact logical name")
        if artifact_kind not in _ARTIFACT_KINDS:
            raise StagingContentError(f"Unapproved artifact kind: {artifact_kind!r}.")
        if classification not in _ARTIFACT_CLASSIFICATIONS:
            raise StagingContentError(
                f"Unapproved artifact classification: {classification!r}."
            )
        if source.suffix.lower() != ".json":
            raise StagingContentError("Reviewed staging artifacts must be JSON.")
        try:
            data = source.read_bytes()
        except OSError as exc:
            raise StagingContentError(
                "Reviewed staging artifact is not readable."
            ) from exc
        self.validate_remote_file(f"artifacts/{logical_name}.json", data)
        self.validate_artifact_payload(json.loads(data), logical_name=logical_name)
        return data

    def _reject_sensitive_keys(self, value: Any) -> None:
        if isinstance(value, Mapping):
            normalized_items = {
                _normalized_content_key(key): item for key, item in value.items()
            }
            individual_fields = set(normalized_items) & _INDIVIDUAL_RECORD_KEYS
            if len(individual_fields) >= 2:
                raise StagingContentError(
                    "Prohibited individual record in staging content."
                )
            for key, item in value.items():
                normalized = _normalized_content_key(key)
                if normalized in _PROHIBITED_CONTENT_KEYS:
                    raise StagingContentError(
                        "Prohibited row-level field or sensitive field in "
                        f"staging content: {key!r}."
                    )
                if normalized in _ROW_COLLECTION_KEYS and isinstance(
                    item, (Mapping, list, tuple)
                ):
                    raise StagingContentError(
                        f"Prohibited row-level collection in staging content: {key!r}."
                    )
                self._reject_sensitive_keys(item)
        elif isinstance(value, list):
            record_keys = {
                _normalized_content_key(key)
                for item in value
                if isinstance(item, Mapping)
                for key in item
            }
            if len(record_keys & _INDIVIDUAL_RECORD_KEYS) >= 2:
                raise StagingContentError(
                    "Prohibited repeated individual records in staging content."
                )
            for item in value:
                self._reject_sensitive_keys(item)

    def _reject_record_collections(self, value: Any) -> None:
        if isinstance(value, Mapping):
            for item in value.values():
                self._reject_record_collections(item)
        elif isinstance(value, list):
            if any(isinstance(item, Mapping) for item in value):
                raise StagingContentError(
                    "Prohibited record array in reviewed staging artifact."
                )
            for item in value:
                self._reject_record_collections(item)


class StagingRunBundleWriterV2:
    """Record, validate and persist a staging run bundle, and hand it over.

    Writes version 3 documents (``STAGING_DOCUMENT_VERSION``); the delivery summary
    keeps contract version 2.

    In ``local_and_remote`` mode the run's files go to ``emitter_client``, the
    build's local emitter, which commits them to ``repo_id`` with the build's
    own Hugging Face credential and reads them back on request. The writer
    hands them over, forced, at three points only: when the run starts (its
    construction), when an artifact is added and when the run ends. Stage
    events and calibration progress in between are written locally and reach
    the repository with the next of those hand-overs. Once the run has ended,
    :meth:`confirm_final_commit` has the emitter check that its final state
    reached the repository, and :meth:`verify_remote` is the stricter
    read-back that ``--staging-read-back`` asks for. The delivery
    summary in each document carries the emitter's counts as of that
    document's hand-over: the files it attempted to commit (plus any it did
    not accept) and the files it committed. A document never counts the
    commit that carries it.
    """

    #: How long read-back waits for the emitter to commit the run's pending
    #: files; it spaces two commits to one repository at least 10 seconds apart.
    READ_BACK_WAIT_SECONDS = 120.0

    def __init__(
        self,
        *,
        run_id: str,
        country_code: str,
        operation_id: str,
        pipeline_id: str,
        pipeline_version: str,
        candidate_id: str,
        local_dir: Path | str,
        release_id: str | None = None,
        run_kind: str = "build",
        delivery_mode: DeliveryMode = "local_and_remote",
        repo_id: str | None = None,
        emitter_client: RunFileEmitter | None = None,
        clock: Callable[[], str] = _utc_now,
        content_policy: StagingContentPolicy | None = None,
    ) -> None:
        self.run_id = _safe_identifier(run_id, label="run_id")
        self.candidate_id = _safe_identifier(candidate_id, label="candidate_id")
        self.release_id = (
            _safe_identifier(release_id, label="release_id") if release_id else None
        )
        self.operation_id = _safe_identifier(operation_id, label="operation_id")
        self.pipeline_id = _safe_identifier(pipeline_id, label="pipeline_id")
        self.run_kind = _safe_identifier(run_kind, label="run_kind")
        if not re.fullmatch(r"[A-Z]{2}", country_code):
            raise StagingContractError("country_code must be ISO 3166-1 alpha-2.")
        if not isinstance(pipeline_version, str) or not pipeline_version.strip():
            raise StagingContractError("pipeline_version must be non-empty.")
        if delivery_mode == "disabled":
            raise StagingContractError(
                "Do not construct a staging run bundle when staging is disabled; "
                "record an opt-out."
            )
        if delivery_mode == "local_and_remote" and not (repo_id or "").strip():
            raise StagingContractError(
                "Remote staging requires a repository identifier."
            )
        if delivery_mode == "local_only" and repo_id not in {None, ""}:
            raise StagingContractError("Local-only staging cannot name a repository.")
        self.country_code = country_code
        self.pipeline_version = pipeline_version.strip()
        self.delivery_mode = delivery_mode
        self.repo_id = (
            repo_id.strip() if isinstance(repo_id, str) and repo_id.strip() else None
        )
        self.local_dir = Path(local_dir)
        self.run_dir = self.local_dir / DEFAULT_STAGING_PREFIX / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._content_policy = content_policy or StagingContentPolicy()
        self.emitter_client = emitter_client
        self._hand_over = (
            RunFileHandOver(
                emitter_client,
                repository=self.repo_id,
                run_id=self.run_id,
                prefix=DEFAULT_STAGING_PREFIX,
            )
            if self.delivery_mode == "local_and_remote" and self.repo_id
            else None
        )
        self.started_at = self._clock()
        self.updated_at = self.started_at
        self.status: LifecycleStatus = "running"
        self.current_stage = "created"
        self.message: str | None = "Staging run created."
        self.details: dict[str, Any] = {}
        self.sample: dict[str, Any] | None = None
        self.failure: dict[str, Any] | None = None
        self.block_details: dict[str, Any] | None = None
        self._artifacts: list[dict[str, Any]] = []
        #: Each artifact's size in bytes, by logical name.
        self._artifact_bytes: dict[str, int] = {}
        self._events: list[dict[str, Any]] = []
        self._calibration_events: list[dict[str, Any]] = []
        #: Whether closing the run (completion, failure or a block)
        #: finished: its final state is written and, for a remote run, was
        #: handed to the emitter, accepted or not. Until then there is no
        #: final commit to check.
        self._closing_finished = False
        self._delivery = {
            "contract_version": STAGING_CONTRACT_VERSION,
            "enabled": True,
            "mode": self.delivery_mode,
            "run_id": self.run_id,
            "configured_repository": self.repo_id,
            "upload_attempts": 0,
            "upload_successes": 0,
            "read_back": "not_requested",
            "last_error_code": None,
            "opt_out_reason": None,
        }
        self._append_event(
            stage_id="created",
            status="started",
            message=self.message,
            details={},
            timestamp=self.started_at,
        )
        self._persist_bundle()
        # The run's start is handed over, so its folder exists in the
        # repository from the start even if the build dies before its next
        # hand-over (an artifact or the end).
        self._hand_over_run()

    @property
    def repo_run_prefix(self) -> str:
        return f"{DEFAULT_STAGING_PREFIX}/{self.run_id}"

    @property
    def remote_staging(self) -> bool:
        """Whether the run's files go to a repository, through the emitter."""
        return self._hand_over is not None

    @property
    def uploads_succeeded(self) -> int:
        return int(self._delivery["upload_successes"])

    @property
    def delivery_summary(self) -> dict[str, Any]:
        return validate_staging_delivery(dict(self._delivery))

    @property
    def closing_finished(self) -> bool:
        """Whether closing the run finished.

        Its final state is written and, for a remote run, was handed to the
        emitter, whether or not the emitter accepted it. False while the run
        is running, and for a closed run whose closing an interrupt or an
        error stopped first.
        """
        return self._closing_finished

    def hand_over_final_state(self) -> None:
        """Hand a closed run's final state over again.

        For a run whose closing was interrupted after its state changed but
        before its hand-over finished: the run keeps the state it closed
        with, and its documents are written and handed over once more.
        """
        if self.status == "running":
            raise StagingContractError(
                "Only a completed, blocked or failed staging run has a final state."
            )
        self._persist_bundle()
        self._terminal_upload()

    def set_sample(self, sample: Mapping[str, Any]) -> None:
        self._require_running("set sampling evidence")
        normalized = _jsonable(sample)
        validator = Draft202012Validator(_SAMPLE_SCHEMA)
        errors = sorted(
            validator.iter_errors(normalized), key=lambda error: list(error.path)
        )
        if errors:
            raise StagingContractError(
                f"Invalid sampling evidence: {errors[0].message}"
            )
        self.sample = normalized
        self._persist_bundle()

    def stage(
        self,
        stage_id: str,
        *,
        event_status: EventStatus = "started",
        message: str | None = None,
        **details: Any,
    ) -> None:
        """Record a stage locally; it reaches the repo with the next hand-over."""
        self._require_running("add a stage event")
        stage_id = _safe_identifier(stage_id, label="stage_id")
        safe_details = _jsonable(details)
        self._content_policy.validate_payload(safe_details)
        self.current_stage = stage_id
        self.updated_at = self._clock()
        self.message = message
        self.details = safe_details
        self._append_event(
            stage_id=stage_id,
            status=event_status,
            message=message,
            details=safe_details,
            timestamp=self.updated_at,
        )
        self._persist_bundle()

    def calibration_progress(self, event: Mapping[str, Any]) -> None:
        if event.get("kind") != "calibration_epoch":
            return
        self._require_running("add calibration progress")
        timestamp = self._clock()
        row = {
            "timestamp": timestamp,
            "epoch": _optional_int(event.get("epoch")),
            "epochs": _optional_int(event.get("epochs")),
            "phase": _optional_string(event.get("phase")),
            "loss": _optional_float(event.get("loss")),
            "iteration": _optional_int(event.get("iteration")),
            "budget_search": _optional_int(event.get("budget_search")),
            "budget_iteration": _optional_int(event.get("budget_iteration")),
            "budget_iters": _optional_int(event.get("budget_iters")),
            "l0_lambda": _optional_float(event.get("l0_lambda")),
        }
        self._calibration_events.append(row)
        self.current_stage = "calibrating"
        self.updated_at = timestamp
        self.details = {key: value for key, value in row.items() if key != "timestamp"}
        self._append_event(
            stage_id="calibrating",
            status="progress",
            message=None,
            details=self.details,
            timestamp=timestamp,
            event_type="calibration",
        )
        self._persist_bundle()

    def add_artifact(
        self,
        logical_name: str,
        source: Path | str,
        *,
        artifact_kind: str,
        classification: str,
    ) -> dict[str, Any]:
        """Record a result file and hand it over with the run's current files."""
        self._require_running("add an artifact")
        source_path = Path(source)
        data = self._content_policy.validate_artifact(
            logical_name=logical_name,
            artifact_kind=artifact_kind,
            source=source_path,
            classification=classification,
        )
        logical_name = _safe_identifier(logical_name, label="artifact logical name")
        artifact_bytes = len(data) + sum(
            size for name, size in self._artifact_bytes.items() if name != logical_name
        )
        if artifact_bytes > self._content_policy.artifact_budget_bytes:
            raise StagingContentError(
                f"Artifact {logical_name!r} would take the run's artifacts to "
                f"{artifact_bytes} bytes, past the "
                f"{self._content_policy.artifact_budget_bytes} bytes that keep a "
                "hand-over within the emitter's request limit."
            )
        relative_path = f"artifacts/{logical_name}.json"
        destination = self.run_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        artifact = {
            "logical_name": logical_name,
            "artifact_kind": artifact_kind,
            "contract_relative_path": relative_path,
            "media_type": "application/json",
            "sha256": _sha256_bytes(data),
            "classification": classification,
        }
        self._artifacts = [
            existing
            for existing in self._artifacts
            if existing["logical_name"] != logical_name
        ]
        self._artifacts.append(artifact)
        self._artifacts.sort(key=lambda item: item["logical_name"])
        self._artifact_bytes[logical_name] = len(data)
        self._persist_bundle()
        self._hand_over_run()
        return dict(artifact)

    def fail(
        self,
        error: BaseException,
        *,
        error_code: str = "BUILD_FAILED",
        failure_class: str | None = None,
        local_diagnostic_reference: str | None = None,
    ) -> None:
        self._require_running("record a failure")
        error_code = error_code.strip().upper()
        if not re.fullmatch(r"[A-Z0-9_]+", error_code):
            raise StagingContractError("error_code must contain only A-Z, 0-9, and _.")
        if failure_class is not None and not re.fullmatch(
            r"[a-z][a-z0-9_]*", failure_class
        ):
            raise StagingContractError(
                "failure_class must be a lowercase identifier (a-z, 0-9, _)."
            )
        error_type = type(error).__name__
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", error_type):
            error_type = "BuildError"
        stage = self.current_stage
        self.status = "failed"
        self.current_stage = "failed"
        self.updated_at = self._clock()
        self.message = f"The build failed during {stage}."
        self.details = {}
        self.failure = {
            "error_code": error_code,
            "error_type": error_type,
            "message": self.message,
            "local_diagnostic_reference": _safe_local_reference(
                local_diagnostic_reference
            ),
            "failure_class": failure_class,
        }
        self._append_event(
            stage_id="failed",
            status="failed",
            message=self.message,
            details={
                "error_code": error_code,
                "error_type": error_type,
                "failure_class": failure_class,
            },
            timestamp=self.updated_at,
        )
        self._persist_bundle()
        self._terminal_upload()

    def complete(self, *, message: str = "Staging run completed.") -> None:
        self._require_running("complete the run")
        self.status = "completed"
        self.current_stage = "complete"
        self.updated_at = self._clock()
        self.message = message
        self.details = {}
        self._append_event(
            stage_id="complete",
            status="completed",
            message=message,
            details={},
            timestamp=self.updated_at,
        )
        self._persist_bundle()
        self._terminal_upload()

    def block(
        self,
        *,
        phase: str,
        blocking_gate_ids: list[str] | tuple[str, ...],
        blocking_failure_count: int | None = None,
        gate_statuses: Mapping[str, str] | None = None,
    ) -> None:
        """Close the run as ``blocked``: it reached a gate decision and the gates
        refused its candidate. Distinct from ``failed``, where the build raised.

        ``blocking_gate_ids`` may be empty when the refusal named no gate; the
        caller then gives ``blocking_failure_count``. Every check runs before
        the run's state changes, so a refused block leaves the run ``running``
        and the caller can still close it ``failed``.
        """

        self._require_running("record a gate block")
        phase = _safe_identifier(phase, label="block phase")
        gate_ids = [str(gate_id) for gate_id in blocking_gate_ids]
        count = (
            len(gate_ids) if blocking_failure_count is None else blocking_failure_count
        )
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
            or any(not gate_id for gate_id in gate_ids)
        ):
            raise StagingContractError(
                "A gate block needs at least one blocking failure, and every gate "
                "id it names must be a non-empty string."
            )
        block_details = {
            "phase": phase,
            "blocking_failure_count": int(count),
            "blocking_gate_ids": gate_ids,
        }
        details: dict[str, Any] = dict(block_details)
        if gate_statuses is not None:
            details["gate_statuses"] = {
                str(gate_id): str(status) for gate_id, status in gate_statuses.items()
            }
        details = _jsonable(details)
        self._content_policy.validate_payload(details)
        self.status = "blocked"
        self.current_stage = "blocked"
        self.updated_at = self._clock()
        self.message = f"The gates refused the candidate at {phase}."
        self.block_details = block_details
        self.details = details
        self._append_event(
            stage_id="blocked",
            status="blocked",
            message=self.message,
            details=details,
            timestamp=self.updated_at,
        )
        self._persist_bundle()
        self._terminal_upload()

    def confirm_final_commit(
        self, *, wait_seconds: float, read_back: bool = True
    ) -> FinalCommitCheck | None:
        """Check that the ended run's final state reached the Hub, through the emitter.

        With ``read_back`` the emitter commits the run's pending files, waiting
        up to ``wait_seconds``, and compares the Hub's copies; without it only
        its receipts are read (see ``RunFileHandOver.confirm_final_commit``).
        A check that fails warns and returns; it never fails the build, and
        the delivery summary's ``read_back`` stays the record of
        :meth:`verify_remote`. A run without remote staging has nothing to
        check.
        """
        if self._hand_over is None:
            return None
        if self.status == "running":
            raise StagingContractError(
                "Only a completed, blocked or failed staging run has a final commit."
            )
        if not self._closing_finished:
            # Closing the run failed before its final state was handed over
            # (its documents could not be written, say), so the emitter's
            # last commit is an earlier state of the run.
            check = FinalCommitCheck(
                confirmed=False,
                reason="not_handed_over",
                method="read_back" if read_back else "receipt",
            )
        else:
            check = self._hand_over.confirm_final_commit(
                wait_seconds=wait_seconds, read_back=read_back
            )
        if not check.confirmed:
            warn_final_commit_unconfirmed(self._hand_over.repository, check)
        return check

    def verify_remote(self) -> ReadBackResult:
        """Have the emitter compare the Hub's copy of the run with what it committed.

        The emitter first commits the run's pending files, waiting up to
        ``READ_BACK_WAIT_SECONDS``. Any answer but ``passed`` (a differing or
        missing file, files still pending, no emitter) fails the read-back.
        Returns the emitter's answer when it passed.
        """
        if self.status == "running":
            raise StagingContractError(
                "Authenticated remote read-back requires a completed, blocked or "
                "failed staging run."
            )
        if self._hand_over is None:
            raise StagingReadBackError("Remote read-back requires remote staging mode.")
        self._hand_over_run()
        if self._hand_over.last_accepted is not True:
            # The emitter compares the Hub with what it committed; without the
            # current files that can be an older state of the run.
            self._fail_read_back(
                "Authenticated staging read-back failed: the run's current "
                "files were not handed over to the local emitter."
            )
        result = self._hand_over.read_back(wait_seconds=self.READ_BACK_WAIT_SECONDS)
        self._hand_over.receipt()
        self._record_delivery()
        if result["status"] != "passed" or self._hand_over.files_committed < 1:
            self._fail_read_back(_read_back_failure(result))
        self._delivery["read_back"] = "passed"
        self._delivery["last_error_code"] = None
        self._persist_bundle()
        # Make the verified state visible to authenticated consumers. This is
        # best effort because read-back has already established that the core
        # run files are present and valid: a failed refresh cannot change the
        # verified local state (``_record_delivery``), and the remote copy may
        # then still show the delivery as it was before read-back.
        self._hand_over_run()
        return result

    def _fail_read_back(self, message: str) -> NoReturn:
        self._delivery["read_back"] = "failed"
        self._delivery["last_error_code"] = "READ_BACK_FAILED"
        self._persist_bundle()
        raise StagingReadBackError(message)

    def _require_running(self, action: str) -> None:
        if self.status != "running":
            raise StagingContractError(
                f"Cannot {action} when staging run status is {self.status!r}; "
                "content changes require status 'running'."
            )

    def validate_local_bundle(self) -> dict[str, Any]:
        return validate_staging_bundle(
            self.local_dir,
            self.run_id,
            content_policy=self._content_policy,
        )

    def _append_event(
        self,
        *,
        stage_id: str,
        status: str,
        message: str | None,
        details: Mapping[str, Any],
        timestamp: str,
        event_type: str = "stage",
    ) -> None:
        event = {
            "schema_name": EVENT_SCHEMA,
            "schema_version": STAGING_DOCUMENT_VERSION,
            "sequence": len(self._events) + 1,
            "timestamp": timestamp,
            "event_type": event_type,
            "run_id": self.run_id,
            "stage_id": stage_id,
            "status": status,
            "message": message,
            "details": _jsonable(details),
        }
        self._content_policy.validate_payload(event["details"])
        self._events.append(validate_staging_document(event))

    def _run_fields(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "country_code": self.country_code,
            "operation_id": self.operation_id,
            "pipeline": {"id": self.pipeline_id, "version": self.pipeline_version},
            "candidate_id": self.candidate_id,
            "release_id": self.release_id,
            "run_kind": self.run_kind,
            "non_release": self.release_id is None,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "status": self.status,
            "current_stage": self.current_stage,
        }

    def _manifest(self) -> dict[str, Any]:
        calibration_path = (
            f"{self.repo_run_prefix}/calibration_progress.json"
            if self._calibration_events
            else None
        )
        return {
            "schema_name": RUN_MANIFEST_SCHEMA,
            "schema_version": STAGING_DOCUMENT_VERSION,
            **self._run_fields(),
            "sample": self.sample,
            "delivery": self.delivery_summary,
            "artifacts": list(self._artifacts),
            "failure": self.failure,
            "block": self.block_details,
            "paths": {
                "progress": f"{self.repo_run_prefix}/progress.json",
                "events": f"{self.repo_run_prefix}/events.ndjson",
                "calibration_progress": calibration_path,
            },
        }

    def _progress(self) -> dict[str, Any]:
        return {
            "schema_name": PROGRESS_SCHEMA,
            "schema_version": STAGING_DOCUMENT_VERSION,
            **self._run_fields(),
            "sample": self.sample,
            "delivery": self.delivery_summary,
            "message": self.message,
            "details": self.details,
            "failure": self.failure,
            "block": self.block_details,
        }

    def _calibration_progress(self) -> dict[str, Any]:
        return {
            "schema_name": CALIBRATION_PROGRESS_SCHEMA,
            "schema_version": STAGING_DOCUMENT_VERSION,
            "run_id": self.run_id,
            "candidate_id": self.candidate_id,
            "updated_at": self.updated_at,
            "events": list(self._calibration_events),
        }

    def _persist_bundle(self) -> None:
        documents = {
            self.run_dir / "run_manifest.json": self._manifest(),
            self.run_dir / "progress.json": self._progress(),
        }
        if self._calibration_events:
            documents[self.run_dir / "calibration_progress.json"] = (
                self._calibration_progress()
            )
        for path, payload in documents.items():
            validate_staging_document(payload)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_json_bytes(payload))
        (self.run_dir / "events.ndjson").write_bytes(_ndjson_bytes(self._events))

    def _upload_paths(self) -> list[tuple[Path, str]]:
        paths = [
            (
                self.run_dir / "run_manifest.json",
                f"{self.repo_run_prefix}/run_manifest.json",
            ),
            (self.run_dir / "progress.json", f"{self.repo_run_prefix}/progress.json"),
            (self.run_dir / "events.ndjson", f"{self.repo_run_prefix}/events.ndjson"),
        ]
        calibration = self.run_dir / "calibration_progress.json"
        if calibration.exists():
            paths.append(
                (calibration, f"{self.repo_run_prefix}/calibration_progress.json")
            )
        for artifact in self._artifacts:
            relative = artifact["contract_relative_path"]
            paths.append(
                (self.run_dir / relative, f"{self.repo_run_prefix}/{relative}")
            )
        return paths

    def _record_delivery(self) -> None:
        """Copy the emitter's counts, and the last hand-over's outcome, locally."""
        hand_over = self._hand_over
        if hand_over is None:
            return
        attempts = hand_over.files_attempted
        self._delivery["upload_attempts"] = attempts
        self._delivery["upload_successes"] = min(hand_over.files_committed, attempts)
        # Once read-back has given its verdict, the verdict owns the error
        # code: the delivery contract ties a passed read-back to no error and
        # a failed one to READ_BACK_FAILED, so a later refresh, delivered or
        # not, cannot rewrite it (microcosm#1301). A refresh the emitter did
        # not accept stays visible as an attempt without a success.
        if self._delivery["read_back"] != "not_requested":
            return
        failed = hand_over.last_accepted is False or (
            hand_over.last_error_code is not None
        )
        self._delivery["last_error_code"] = "UPLOAD_FAILED" if failed else None

    def _hand_over_files(self, files: list[tuple[str, Path]]) -> bool:
        assert self._hand_over is not None
        result = self._hand_over.hand_over(files)
        if not result.accepted:
            warn_hand_over_failure(self._hand_over.repository, result)
        if result.became_paused:
            print(
                "warning: pausing staging hand-overs after three in a row "
                "failed; local telemetry continues.",
                file=sys.stderr,
            )
        return result.accepted

    def _terminal_upload(self) -> None:
        """Hand over the final state even after failures paused hand-overs.

        Mid-run, three hand-overs in a row that the emitter does not accept
        pause them for the rest of the run, so a missing or stalled emitter
        cannot slow the build. The final state is different: a run whose
        remote copy stays "running" forever is the last-mile gap the v20
        national run met (its final state was delivered by hand), so
        completion, failure and a refusal by the validation checks hand it
        over once more. The emitter retries its commits itself.
        """

        if self._hand_over is None:
            self._closing_finished = True
            return
        self._hand_over.reopen()
        self._hand_over_run()
        self._closing_finished = True
        if self._hand_over.last_accepted is False:
            print(
                "warning: the staging run's final state was not handed over to "
                f"the local emitter for {self.repo_id}; the local bundle is "
                "complete.",
                file=sys.stderr,
            )

    def _hand_over_run(self) -> None:
        """Hand the run's current files over: its start, an artifact, its end."""
        hand_over = self._hand_over
        if hand_over is None or not hand_over.enabled:
            return
        # The documents carry the emitter's counts as of this hand-over.
        hand_over.receipt()
        self._record_delivery()
        self._persist_bundle()
        prefix = f"{self.repo_run_prefix}/"
        files = []
        for local_path, remote_path in self._upload_paths():
            self._content_policy.validate_remote_file(
                remote_path, local_path.read_bytes()
            )
            files.append((remote_path.removeprefix(prefix), local_path))
        handed_over = dict(self._delivery)
        self._hand_over_files(files)
        self._record_delivery()
        if self._delivery == handed_over:
            return
        self._persist_bundle()
        if not hand_over.last_accepted or not hand_over.enabled:
            return
        # The hand-over changed what the documents report (the emitter
        # committed, or an earlier failure cleared): hand the two documents
        # that carry the delivery over again, so the remote copy matches.
        self._hand_over_files(
            [
                ("run_manifest.json", self.run_dir / "run_manifest.json"),
                ("progress.json", self.run_dir / "progress.json"),
            ]
        )
        if hand_over.last_accepted is False:
            self._record_delivery()
            self._persist_bundle()


def _read_back_failure(result: Mapping[str, Any]) -> str:
    """Describe a failed read-back from the emitter's answer, without secrets."""
    status = result.get("status")
    mismatched = [str(path) for path in result.get("mismatched_paths") or []]
    if mismatched:
        detail = "the Hub's copies differ from the committed bytes: " + ", ".join(
            mismatched
        )
    elif result.get("error_code"):
        detail = f"the emitter reported {status} ({result['error_code']})"
    else:
        detail = f"the emitter reported {status}"
    return f"Authenticated staging read-back failed: {detail}."


def validate_staging_bundle(
    local_dir: Path | str,
    run_id: str,
    *,
    content_policy: StagingContentPolicy | None = None,
) -> dict[str, Any]:
    """Validate a complete locally stored bundle (version 2 or 3, not mixed)."""

    run_id = _safe_identifier(run_id, label="run_id")
    prefix = DEFAULT_STAGING_PREFIX
    root = Path(local_dir)
    run_dir = root / prefix / run_id
    documents: dict[str, Any] = {}
    required = {
        "run_manifest": (run_dir / "run_manifest.json", RUN_MANIFEST_SCHEMA),
        "progress": (run_dir / "progress.json", PROGRESS_SCHEMA),
    }
    for label, (path, schema_name) in required.items():
        try:
            payload = validate_staging_document(json.loads(path.read_text()))
        except OSError as exc:
            raise StagingContractError(
                f"Missing required staging file: {path}."
            ) from exc
        if payload["schema_name"] != schema_name:
            raise StagingContractError(f"{path} has the wrong schema identity.")
        documents[label] = payload
    event_path = run_dir / "events.ndjson"
    try:
        events = [
            validate_staging_document(json.loads(line))
            for line in event_path.read_text().splitlines()
            if line
        ]
    except OSError as exc:
        raise StagingContractError(
            f"Missing required staging file: {event_path}."
        ) from exc
    if not events:
        raise StagingContractError("A staging run must contain at least one event.")
    sequences = [event["sequence"] for event in events]
    if sequences != list(range(1, len(events) + 1)):
        raise StagingContractError(
            "Staging event sequence is not contiguous and ordered."
        )
    if any(event["run_id"] != run_id for event in events):
        raise StagingContractError("Staging events identify a different run.")
    for label in ("run_manifest", "progress"):
        if documents[label]["run_id"] != run_id:
            raise StagingContractError(f"{label} identifies a different run.")
    manifest = documents["run_manifest"]
    expected_run_paths = {
        "progress": f"{prefix}/{run_id}/progress.json",
        "events": f"{prefix}/{run_id}/events.ndjson",
    }
    for field, expected in expected_run_paths.items():
        if manifest["paths"][field] != expected:
            raise StagingContractError(
                f"Run manifest {field} path does not identify the validated run."
            )
    version = manifest["schema_version"]
    if any(
        document["schema_version"] != version
        for document in (documents["progress"], *events)
    ):
        raise StagingContractError("A staging run cannot mix contract versions.")
    compared = (*_RUN_REQUIRED, "sample", "delivery", "failure")
    if version >= 3:
        compared = (*compared, "block")
    for field in compared:
        if documents["run_manifest"][field] != documents["progress"][field]:
            raise StagingContractError(f"Bundle disagrees on {field}.")
    calibration_path = manifest["paths"]["calibration_progress"]
    if calibration_path is not None:
        expected_calibration = f"{prefix}/{run_id}/calibration_progress.json"
        if (
            _safe_relative_path(calibration_path, label="calibration progress path")
            != expected_calibration
        ):
            raise StagingContractError(
                "Calibration progress path does not identify the validated run."
            )
        try:
            calibration = validate_staging_document(
                json.loads((root / calibration_path).read_text())
            )
        except OSError as exc:
            raise StagingContractError(
                f"Missing calibration progress file: {root / calibration_path}."
            ) from exc
        if calibration["schema_version"] != version:
            raise StagingContractError("A staging run cannot mix contract versions.")
        if calibration["schema_name"] != CALIBRATION_PROGRESS_SCHEMA:
            raise StagingContractError(
                "Calibration progress has the wrong schema identity."
            )
        if calibration["run_id"] != run_id:
            raise StagingContractError(
                "Calibration progress identifies a different run."
            )
        if calibration["candidate_id"] != manifest["candidate_id"]:
            raise StagingContractError("Bundle disagrees on candidate_id.")
        documents["calibration_progress"] = calibration
    policy = content_policy or StagingContentPolicy()
    artifact_names: set[str] = set()
    artifact_paths: set[str] = set()
    for artifact in manifest["artifacts"]:
        logical_name = artifact["logical_name"]
        relative = _safe_relative_path(
            artifact["contract_relative_path"], label="artifact path"
        )
        expected_relative = f"artifacts/{logical_name}.json"
        if relative != expected_relative:
            raise StagingContractError(
                f"Artifact {logical_name!r} path must be {expected_relative!r}."
            )
        if logical_name in artifact_names or relative in artifact_paths:
            raise StagingContractError("Run manifest contains a duplicate artifact.")
        artifact_names.add(logical_name)
        artifact_paths.add(relative)
        artifact_path = run_dir / relative
        try:
            data = artifact_path.read_bytes()
        except OSError as exc:
            raise StagingContractError(
                f"Missing reviewed staging artifact: {artifact_path}."
            ) from exc
        if _sha256_bytes(data) != artifact["sha256"]:
            raise StagingContractError(
                f"Reviewed staging artifact {logical_name!r} has the wrong digest."
            )
        policy.validate_remote_file(f"{prefix}/{run_id}/{relative}", data)
        policy.validate_artifact_payload(json.loads(data), logical_name=logical_name)
    documents["events"] = events
    return documents


#: The version 2 name, kept for callers that predate version 3.
validate_v2_bundle = validate_staging_bundle


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise StagingContractError("Calibration integer fields cannot be booleans.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise StagingContractError("Calibration integer field is invalid.") from exc
    if parsed < 0:
        raise StagingContractError("Calibration integer fields cannot be negative.")
    return parsed


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise StagingContractError("Calibration numeric field is invalid.") from exc
    return parsed if math.isfinite(parsed) else None


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    parsed = str(value).strip()
    return parsed or None


def _safe_local_reference(value: str | None) -> str | None:
    if value is None:
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        return None
    parsed = path.as_posix()
    return parsed[:200] if parsed else None
