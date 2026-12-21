"""Pinned loading for PolicyEngine Chronicle consumer artifacts.

Chronicle (formerly Ledger) publishes consumer artifacts: a directory with
``manifest.json`` (schema version, content hashes, embedded profile hashes),
``consumer_facts.jsonl``, per-profile JSON, and coverage diagnostics. A
Microcosm build should consume facts through this loader so the release
manifest can record exactly which Chronicle data resolved its target values
(PolicyEngine/microcosm#160, #271) and so tampered or mismatched feeds fail
before they calibrate anything.

Like the rest of Microcosm's Chronicle consumption, this module is duck-typed
against the published artifact contract (stdlib only); it does not import the
Chronicle implementation package.

**Every declared era loads.** The manifest's ``schema_version`` is checked
for membership in :data:`ACCEPTED_CONSUMER_ARTIFACT_SCHEMA_VERSIONS`, never
for equality with one era, so an artifact published after Chronicle's rename
cutover loads here without a code change — see
:mod:`microcosm.build.chronicle_epoch` and PolicyEngine/chronicle#143. Three
spellings are accepted, not two: Microcosm's own minted
``policyengine_ledger.consumer_artifact.v1``, the
``policyengine_ledger.consumer_artifact.v2`` Chronicle's ``main`` emits
today, and the chronicle-era
``policyengine_chronicle.consumer_artifact.v3`` successor.

The observed id, its epoch, the fact-key epochs present in the feed, any
Chronicle-namespace key domain the declaration table does not carry, and the
per-row schema ids the rows themselves declare are all recorded in
:meth:`LedgerConsumerArtifact.provenance`, so a release manifest witnesses
which era it actually consumed rather than which era it assumed.

Acceptance widened here; a reviewed pin narrows it. A load checks the
*manifest* schema id against the declared ids. Row-level ids and fact keys are
carried as published, because this loader also serves feeds loaded by path
for diagnostics and experiments, and bare feeds with no manifest, some minted
in namespaces that belong to neither era. A feed held to a reviewed pin is
narrower: :func:`validate_chronicle_feed_pin` requires every row contract the
full pin and its rows name to be declared, and
:func:`validate_pinned_row_contracts` does the same for the UK and US builds,
which hold their feeds to committed pins by digest. So a re-pin onto a new
Chronicle row contract has to declare it first.
"""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from microcosm.build.chronicle_epoch import (
    ACCEPTED_CONSUMER_ARTIFACT_SCHEMA_VERSIONS,
    FACT_KEY_EPOCH_LABELS,
    MICROCOSM_CONSUMER_ARTIFACT_SCHEMA_VERSION,
    consumer_artifact_schema_epoch,
    describe_accepted_consumer_artifact_schema_versions,
    feed_fact_key_epochs,
    feed_undeclared_fact_key_domains,
    is_accepted_consumer_artifact_schema_version,
    require_accepted_consumer_fact_schema_versions,
    row_fact_key_epochs,
)

__all__ = [
    "ACCEPTED_CONSUMER_ARTIFACT_SCHEMA_VERSIONS",
    "ALLOWED_LEDGER_ASSERTIONS",
    "CONSUMER_ARTIFACT_SCHEMA_VERSION",
    "DEFAULT_LEDGER_ASSERTION",
    "CHRONICLE_FEED_RESOURCE",
    "ChronicleFeedPinMismatchError",
    "LedgerConsumerArtifact",
    "LexicalFloat",
    "add_ledger_artifact_args",
    "chronicle_feed_identity",
    "consumer_fact_schema_versions_of",
    "load_ledger_consumer_artifact",
    "resolve_ledger_artifact",
    "validate_chronicle_feed_pin",
    "validate_pinned_row_contracts",
]

#: The id Microcosm's own minted artifacts still declare. Frozen at v1 by
#: microcosm#639; loading is governed by the accepted *set*, not by this. It
#: is deliberately *not* the id Chronicle emits — Chronicle's ``main`` stamps
#: ``policyengine_ledger.consumer_artifact.v2``, which the set also accepts.
CONSUMER_ARTIFACT_SCHEMA_VERSION = MICROCOSM_CONSUMER_ARTIFACT_SCHEMA_VERSION
ALLOWED_LEDGER_ASSERTIONS = frozenset(("observation", "source_projection"))
DEFAULT_LEDGER_ASSERTION = "observation"
CHRONICLE_FEED_RESOURCE = "chronicle_feed.json"
_FEED_IDENTITY_FIELDS = (
    "source_commit",
    "facts_sha256",
    "manifest_sha256",
    "artifact_schema_version",
    "consumer_fact_schema_versions",
    "consumer_fact_schema_sha256",
    "fact_row_count",
)


def chronicle_feed_identity(feed_pin: Mapping[str, Any]) -> dict[str, Any]:
    """Select reviewed source commit and loader-verified fields, excluding prose.

    The source commit is a caller declaration unless the authenticated manifest
    also carries it; the artifact loader verifies the remaining six fields. An
    identity naming a row contract :mod:`microcosm.build.chronicle_epoch` does
    not declare is refused.
    """
    missing = sorted(set(_FEED_IDENTITY_FIELDS) - feed_pin.keys())
    if missing:
        raise ValueError(
            f"Chronicle factor feed identity is missing fields: {missing}."
        )
    if not isinstance(feed_pin["source_commit"], str) or not feed_pin["source_commit"]:
        raise ValueError("Chronicle factor feed identity requires a source commit.")
    require_accepted_consumer_fact_schema_versions(
        feed_pin["consumer_fact_schema_versions"],
        subject="Chronicle feed identity",
    )
    return {field: feed_pin[field] for field in _FEED_IDENTITY_FIELDS}


class LexicalFloat(float):
    """An opt-in float retaining its authenticated JSON numeric token.

    Request ``lexical_floats=True`` when loading operands for exact arithmetic.
    The default loader returns plain floats, avoiding the instance and token
    overhead and preserving compatibility with serializers requiring exact
    float types. Standard JSON serialization retains the same numeric bytes.
    """

    __slots__ = ("lexical_token",)

    def __new__(cls, token: str):
        instance = super().__new__(cls, token)
        instance.lexical_token = token
        return instance

    def __reduce__(self):
        return type(self), (self.lexical_token,)


class ChronicleFeedPinMismatchError(ValueError):
    """A loaded artifact differs from a reviewed feed pin on one field."""

    def __init__(self, field: str, *, expected: Any, actual: Any) -> None:
        self.field = field
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Chronicle feed pin mismatch for {field}: "
            f"expected {expected!r}, loaded {actual!r}."
        )


@dataclass(frozen=True)
class LedgerConsumerArtifact:
    """A loaded, hash-verified Chronicle consumer fact feed.

    ``manifest`` and ``manifest_sha256`` are ``None`` when the feed was a
    bare ``consumer_facts.jsonl`` file rather than an artifact directory;
    bare feeds are still content-addressed by ``facts_sha256`` so builds can
    pin them, but they carry no Chronicle-side provenance. Rows are exactly as
    published: an ``assertion`` field is validated when present and never
    fabricated when absent (missing means observation-by-default to readers).

    ``facts`` holds the rows the reader kept (``keep_fact`` of
    :func:`load_ledger_consumer_artifact`; every row when it is unset).
    ``fact_row_count``, ``fact_schema_versions``, ``fact_key_epochs`` and
    ``undeclared_fact_key_domains`` describe every row of the file, kept or
    not: the loader stores them as it reads, so the pin checks and
    :meth:`provenance` read the file a reader that keeps fewer rows was given.
    An artifact built without them describes its ``facts``.

    The class name is ledger-era and stays: renaming an exported symbol
    Microcosm's tools and experiments import buys nothing the alias in
    :mod:`microcosm.build` does not, and chronicle#143 migrates identities,
    not vocabulary.
    """

    path: Path
    facts: tuple[dict[str, Any], ...]
    facts_sha256: str
    manifest: dict[str, Any] | None = None
    manifest_sha256: str | None = None
    #: Number of consumer fact rows in the file.
    fact_row_count: int = None  # type: ignore[assignment]
    #: Distinct per-row ``schema_version`` values in the file, sorted.
    #: Reported verbatim; the loader does not check them (see
    #: :func:`_checked_fact_rows`). :func:`validate_chronicle_feed_pin` and the
    #: UK and US builds' checks (:func:`validate_pinned_row_contracts`) hold
    #: them to a reviewed pin and the declared row contracts. Empty when no
    #: row declares one; more than one entry when a feed mixes producers.
    fact_schema_versions: tuple[str, ...] = None  # type: ignore[assignment]
    #: Epoch labels observed across the file's Chronicle fact keys. Empty
    #: when the feed carries only Microcosm-minted keys, and both epochs when
    #: a cutover-window feed mixes ledger-era history with chronicle-era
    #: rows. A Chronicle-namespace key whose exact spelling is undeclared
    #: appears as ``"undeclared"``: reported, never folded into an era it was
    #: not declared for.
    fact_key_epochs: tuple[str, ...] = None  # type: ignore[assignment]
    #: Chronicle-namespace key domains the declaration table lacks. Normally
    #: empty. A non-empty tuple means the feed carried a spelling this build
    #: was not told about, and names it, so the manifest says *what* went
    #: unrecognised instead of only that something did.
    undeclared_fact_key_domains: tuple[str, ...] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        described = {
            "fact_row_count": lambda: len(self.facts),
            "fact_schema_versions": lambda: consumer_fact_schema_versions_of(
                self.facts
            ),
            "fact_key_epochs": lambda: feed_fact_key_epochs(self.facts),
            "undeclared_fact_key_domains": lambda: feed_undeclared_fact_key_domains(
                self.facts
            ),
        }
        for name, describe in described.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, describe())

    @property
    def schema_version(self) -> str | None:
        """The schema id this feed actually declared, verbatim."""
        if self.manifest is None:
            return None
        schema_version = self.manifest.get("schema_version")
        return None if schema_version is None else str(schema_version)

    @property
    def schema_epoch(self) -> str | None:
        """``"ledger"`` or ``"chronicle"`` for the declared schema id."""
        return consumer_artifact_schema_epoch(self.schema_version)

    def provenance(self) -> dict[str, Any]:
        """Chronicle-artifact identity block for build and release manifests.

        Records the schema id as *observed*, plus the epoch it belongs to,
        the epoch labels of the fact keys in the feed, and any undeclared
        Chronicle-namespace domain among them, so a manifest witnesses which
        era of Chronicle actually resolved its targets — and says so when the
        feed carried a spelling this build did not declare.
        """
        payload: dict[str, Any] = {
            "path_name": self.path.name,
            "fact_row_count": self.fact_row_count,
            "facts_sha256": self.facts_sha256,
        }
        if self.manifest is not None:
            payload["schema_version"] = self.manifest.get("schema_version")
            payload["manifest_sha256"] = self.manifest_sha256
            profiles = self.manifest.get("profiles")
            if isinstance(profiles, dict):
                payload["profiles"] = {
                    str(profile_id): {
                        "sha256": (profile_meta or {}).get("sha256"),
                        "target_count": (profile_meta or {}).get("target_count"),
                    }
                    for profile_id, profile_meta in sorted(profiles.items())
                }
        else:
            payload["schema_version"] = None
            payload["manifest_sha256"] = None
        payload["schema_epoch"] = self.schema_epoch
        payload["fact_key_epochs"] = list(self.fact_key_epochs)
        payload["undeclared_fact_key_domains"] = list(self.undeclared_fact_key_domains)
        payload["fact_schema_versions"] = list(self.fact_schema_versions)
        return payload


def validate_chronicle_feed_pin(
    artifact: LedgerConsumerArtifact, feed_pin: Mapping[str, Any]
) -> None:
    """Check all reviewed artifact identities, including observed row metadata.

    The schema digest is the publisher's manifest declaration; the manifest's
    byte digest authenticates that declaration. Row counts and schema versions
    must agree with both the loaded rows and the manifest, rather than trusting
    manifest metadata alone. A full artifact pin cannot authenticate a bare
    facts file's missing manifest metadata.

    Once the pin, the rows and the manifest agree, every row contract they
    name must be one :mod:`microcosm.build.chronicle_epoch` declares, so a
    feed on a newer Chronicle row contract is refused until it is declared.
    The exact comparison runs first, so a pin that differs from its artifact
    reports the differing field.
    """

    if not isinstance(feed_pin, Mapping):
        raise ValueError("Chronicle feed pin must be an object.")
    manifest = artifact.manifest or {}
    observed = {
        "facts_sha256": artifact.facts_sha256,
        "manifest_sha256": artifact.manifest_sha256,
        "artifact_schema_version": artifact.schema_version,
        "consumer_fact_schema_versions": list(artifact.fact_schema_versions),
        "consumer_fact_schema_sha256": manifest.get("consumer_fact_schema_sha256"),
        "fact_row_count": artifact.fact_row_count,
    }
    missing = sorted(observed.keys() - feed_pin.keys())
    if missing:
        raise ValueError(f"Chronicle feed pin is missing required field(s): {missing}.")
    for field, actual in observed.items():
        expected = feed_pin[field]
        if actual is None or type(actual) is not type(expected) or actual != expected:
            raise ChronicleFeedPinMismatchError(field, expected=expected, actual=actual)
    for field in ("consumer_fact_schema_versions", "fact_row_count"):
        actual = manifest.get(field)
        expected = feed_pin[field]
        if type(actual) is not type(expected) or actual != expected:
            raise ChronicleFeedPinMismatchError(field, expected=expected, actual=actual)
    require_accepted_consumer_fact_schema_versions(
        feed_pin["consumer_fact_schema_versions"],
        subject="Chronicle feed pin and its artifact's rows",
    )


def consumer_fact_schema_versions_of(rows: Iterable[Any]) -> tuple[str, ...]:
    """Distinct per-row ``schema_version`` values of ``rows``, sorted.

    The same reading as :attr:`LedgerConsumerArtifact.fact_schema_versions`,
    for tools that parse a feed's rows themselves.
    """
    observed = {
        str(row["schema_version"])
        for row in rows
        if isinstance(row, Mapping) and row.get("schema_version") is not None
    }
    return tuple(sorted(observed))


def validate_pinned_row_contracts(
    fact_schema_versions: Iterable[str],
    *,
    pinned: Sequence[str] | None,
    subject: str,
    subset: bool = False,
) -> None:
    """Hold the row contracts a consumer's rows carry to the declared set and a pin.

    For builds that hold a feed to its committed pin by digest, where
    :func:`validate_chronicle_feed_pin` cannot run (the US pin describes a
    bare feed) or is not used. Every row contract the rows carry must be
    declared in :mod:`microcosm.build.chronicle_epoch`. With ``pinned``, the
    rows must also carry exactly the pin's ``consumer_fact_schema_versions``,
    which a re-pin types by hand; with ``subset``, only row contracts the pin
    lists, for a reader of part of the pinned feed. ``pinned=None`` is for a
    feed that is not the pinned one, whose rows are held to the declared row
    contracts only: a reviewed ``--allow-unpinned-feed`` run, or the UK
    release certifier given another feed than the committed one (it holds
    the feed to the operator's digests, not the pin's).
    """
    observed = list(fact_schema_versions)
    require_accepted_consumer_fact_schema_versions(observed, subject=f"{subject} rows")
    if pinned is None:
        return
    expected = list(pinned)
    if subset:
        matches = set(observed) <= set(expected)
    else:
        matches = set(observed) == set(expected)
    if not matches:
        raise ChronicleFeedPinMismatchError(
            "consumer_fact_schema_versions", expected=expected, actual=observed
        )


def load_ledger_consumer_artifact(
    path: str | Path,
    *,
    expected_facts_sha256: str | None = None,
    expected_manifest_sha256: str | None = None,
    feed_pin: Mapping[str, Any] | None = None,
    lexical_floats: bool = False,
    keep_fact: Callable[[dict[str, Any]], bool] | None = None,
) -> LedgerConsumerArtifact:
    """Load a Ledger consumer artifact directory or bare consumer-facts file.

    Artifact directories are verified against their own manifest: the fact
    file's SHA-256 must match ``manifest.facts_sha256``. The optional
    ``expected_*`` pins let a build config assert the exact artifact it was
    reviewed against; any mismatch raises before facts are used. ``feed_pin``
    additionally checks all six reviewed artifact fields, without replacing
    the manifest integrity checks or either optional hash check.
    ``lexical_floats=True`` retains numeric tokens for factor verification;
    otherwise JSON decimals load as plain ``float`` instances.

    ``keep_fact``, when given, is called once on every row, in file order,
    after the row is checked, and the artifact holds only the rows it
    accepts. Every row is still read and checked, the hash, pin and manifest
    checks run as without it, and the row count, row contracts and key
    domains the artifact reports are the whole file's. A file whose rows it
    drops all is not refused as empty; a file with no rows is.
    """
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"Ledger consumer artifact not found: {artifact_path}")

    manifest: dict[str, Any] | None = None
    manifest_sha256: str | None = None
    if artifact_path.is_dir():
        manifest_path = artifact_path / "manifest.json"
        facts_path = artifact_path / "consumer_facts.jsonl"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Ledger consumer artifact has no manifest.json: {artifact_path}"
            )
        if not facts_path.exists():
            raise FileNotFoundError(
                f"Ledger consumer artifact has no consumer_facts.jsonl: {artifact_path}"
            )
        manifest_bytes = manifest_path.read_bytes()
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        manifest = json.loads(manifest_bytes)
        if not isinstance(manifest, dict):
            raise ValueError(
                f"Ledger consumer artifact manifest must be an object: {manifest_path}"
            )
        schema_version = manifest.get("schema_version")
        # Membership, not equality: ledger-era and chronicle-era artifacts are
        # the same contract under different names, and all of them must load
        # through the rename cutover (chronicle#143). The predicate is total
        # over JSON — a manifest whose schema_version is a list or an object
        # is unsupported, and must say so with this message rather than
        # escaping as a TypeError from a membership test.
        if not is_accepted_consumer_artifact_schema_version(schema_version):
            raise ValueError(
                "Unsupported Chronicle consumer artifact schema_version "
                f"{schema_version!r}; expected one of "
                f"{describe_accepted_consumer_artifact_schema_versions()}."
            )
    else:
        facts_path = artifact_path

    facts_sha256 = _sha256_file(facts_path)
    if manifest is not None:
        declared = manifest.get("facts_sha256")
        if declared != facts_sha256:
            raise ValueError(
                "Ledger consumer artifact fact rows do not match the "
                f"manifest hash: {facts_sha256} != {declared}."
            )
    # Full-feed-pin refusals keep precedence over the optional legacy hashes.
    # Without a full pin, reject known digest mismatches before parsing rows.
    artifact = None
    if feed_pin is not None:
        artifact = _artifact_from_rows(
            artifact_path,
            _load_fact_rows(
                facts_path, lexical_floats=lexical_floats, keep_fact=keep_fact
            ),
            facts_sha256=facts_sha256,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
        )
        validate_chronicle_feed_pin(artifact, feed_pin)
    if expected_facts_sha256 is not None and expected_facts_sha256 != facts_sha256:
        raise ValueError(
            "Ledger consumer facts do not match the pinned hash: "
            f"{facts_sha256} != {expected_facts_sha256}."
        )
    if expected_manifest_sha256 is not None:
        if manifest_sha256 is None:
            raise ValueError(
                "A manifest hash pin was provided but the Ledger feed is a "
                f"bare consumer-facts file with no manifest: {artifact_path}."
            )
        if expected_manifest_sha256 != manifest_sha256:
            raise ValueError(
                "Ledger consumer artifact manifest does not match the pinned "
                f"hash: {manifest_sha256} != {expected_manifest_sha256}."
            )

    if artifact is None:
        artifact = _artifact_from_rows(
            artifact_path,
            _load_fact_rows(
                facts_path, lexical_floats=lexical_floats, keep_fact=keep_fact
            ),
            facts_sha256=facts_sha256,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
        )
    return artifact


def _artifact_from_rows(
    path: Path,
    rows: _FactRows,
    *,
    facts_sha256: str,
    manifest: dict[str, Any] | None,
    manifest_sha256: str | None,
) -> LedgerConsumerArtifact:
    return LedgerConsumerArtifact(
        path=path,
        facts=rows.kept,
        facts_sha256=facts_sha256,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        fact_row_count=rows.row_count,
        fact_schema_versions=rows.schema_versions,
        fact_key_epochs=rows.fact_key_epochs,
        undeclared_fact_key_domains=rows.undeclared_fact_key_domains,
    )


def add_ledger_artifact_args(parser: ArgumentParser) -> None:
    """Add shared Ledger consumer-artifact arguments to a CLI parser."""

    parser.add_argument(
        "--ledger-facts",
        type=Path,
        help=(
            "PolicyEngine Ledger consumer artifact directory (manifest.json "
            "+ consumer_facts.jsonl) or a bare consumer_facts.jsonl file."
        ),
    )
    parser.add_argument(
        "--ledger-facts-sha256",
        help="Pin: expected SHA-256 of consumer_facts.jsonl.",
    )
    parser.add_argument(
        "--ledger-manifest-sha256",
        help=(
            "Pin: expected SHA-256 of the Ledger consumer artifact manifest.json; "
            "requires an artifact directory feed."
        ),
    )


def resolve_ledger_artifact(args: Namespace) -> LedgerConsumerArtifact | None:
    """Load the CLI-selected Ledger artifact, returning ``None`` when absent."""

    ledger_facts = getattr(args, "ledger_facts", None)
    if ledger_facts is None:
        if getattr(args, "ledger_facts_sha256", None) is not None:
            raise ValueError("--ledger-facts-sha256 requires --ledger-facts.")
        if getattr(args, "ledger_manifest_sha256", None) is not None:
            raise ValueError("--ledger-manifest-sha256 requires --ledger-facts.")
        return None
    return load_ledger_consumer_artifact(
        ledger_facts,
        expected_facts_sha256=getattr(args, "ledger_facts_sha256", None),
        expected_manifest_sha256=getattr(args, "ledger_manifest_sha256", None),
    )


@dataclass(frozen=True)
class _FactRows:
    """The rows a reader kept, and what every row of the file carried."""

    kept: tuple[dict[str, Any], ...]
    row_count: int
    schema_versions: tuple[str, ...]
    fact_key_epochs: tuple[str, ...]
    undeclared_fact_key_domains: tuple[str, ...]


def _load_fact_rows(
    path: Path,
    *,
    lexical_floats: bool = False,
    keep_fact: Callable[[dict[str, Any]], bool] | None = None,
) -> _FactRows:
    kept: list[dict[str, Any]] = []
    schema_versions: set[str] = set()
    row_count = 0

    def checked_rows(file) -> Iterator[dict[str, Any]]:
        nonlocal row_count
        for row in _checked_fact_rows(file, lexical_floats=lexical_floats):
            row_count += 1
            if row.get("schema_version") is not None:
                schema_versions.add(str(row["schema_version"]))
            if keep_fact is None or keep_fact(row):
                kept.append(row)
            yield row

    with path.open() as file:
        fact_key_epochs, undeclared_domains = _key_domains_of_rows(checked_rows(file))
    if not row_count:
        raise ValueError(f"Ledger facts feed is empty: {path}")
    return _FactRows(
        kept=tuple(kept),
        row_count=row_count,
        schema_versions=tuple(sorted(schema_versions)),
        fact_key_epochs=fact_key_epochs,
        undeclared_fact_key_domains=undeclared_domains,
    )


def _key_domains_of_rows(
    rows: Iterable[Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The fact-key epochs and undeclared key domains of ``rows``, in one pass.

    Equal to ``(feed_fact_key_epochs(rows), feed_undeclared_fact_key_domains(rows))``
    on the same rows, read once, so the loader can describe a file whose
    rows it does not keep.
    """

    epochs: set[str] = set()
    undeclared: set[str] = set()
    for row in rows:
        epochs |= row_fact_key_epochs(row)
        undeclared.update(feed_undeclared_fact_key_domains((row,)))
    return (
        tuple(label for label in FACT_KEY_EPOCH_LABELS if label in epochs),
        tuple(sorted(undeclared)),
    )


def _checked_fact_rows(file, *, lexical_floats: bool) -> Iterator[dict[str, Any]]:
    """Each nonblank row of a facts file, parsed and checked, in file order."""

    for line_number, line in enumerate(file, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(
                stripped, parse_float=LexicalFloat if lexical_floats else float
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid Ledger facts JSONL row {line_number}: {exc.msg}"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f"Invalid Chronicle facts JSONL row {line_number}: expected "
                f"object, got {type(row).__name__}."
            )
        # A per-row ``schema_version`` is carried here, not checked. This
        # loader also serves feeds loaded by path for diagnostics and
        # experiments, and bare feeds with no manifest, some stamped from
        # namespaces that are neither era (the July 2026 US fiscal-refresh
        # feed, consumer_facts_buildn_v9_4.jsonl, mixes
        # 'arch.consumer_fact.v1' with 'ledger.consumer_fact.v1'). The
        # observed ids are reported through
        # :attr:`LedgerConsumerArtifact.fact_schema_versions`; the checks
        # that hold a reviewed feed to its pin refuse an undeclared one:
        # :func:`validate_chronicle_feed_pin` for a full pin, and
        # :func:`validate_pinned_row_contracts` in the UK and US builds,
        # which hold their feeds to committed pins by digest.
        assertion = row.get("assertion", DEFAULT_LEDGER_ASSERTION)
        if assertion not in ALLOWED_LEDGER_ASSERTIONS:
            raise ValueError(
                f"Ledger facts JSONL row {line_number} has unsupported "
                f"assertion {assertion!r}; expected one of "
                f"{sorted(ALLOWED_LEDGER_ASSERTIONS)}."
            )
        # Do not stamp the default onto rows that omit the field: legacy
        # feeds predate the assertion schema, and fabricating the key
        # would make downstream assertion checks treat unlabeled
        # publisher projections as mistyped observations.
        yield row


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
