"""Dataset acceptance gates: what a build must prove before it ships.

Each gate is a pure function from evidence to a :class:`GateResult` — no gate
mutates anything, every failure names the exact variable/target involved, and
a :class:`GateReport` aggregates the suite into one publishable verdict.

The gates encode the build lessons of 2026:

- :func:`parity_gate` — the incumbent-replacement contract: every variable
  layer the reference populates, the candidate populates. An all-zero layer
  the engine knows about silently masks the engine's own formulas.
- :func:`support_gate` — tail-faithful imputation must stay inside the
  donor's own realized support; a draw outside it is fabrication.
- :func:`aggregate_admin_gate` — weighted aggregates against administrative
  anchors (from the target registry), **with signs checked**. This is the
  permanent version of the check that would have caught short-term capital
  gains at −$3.9T and investment-interest at $33.5T.
- :func:`per_family_fit_gate` — calibration fit reported per source family,
  so a collapsed family cannot hide inside a good global average.
- :func:`source_coverage_gate` — hard-target source families must be active or
  explicitly excluded, while validation-only families must stay out of hard
  calibration.
- :func:`enum_domain_gate` — enum-typed engine inputs must carry engine enum
  member names, not raw source-system codes.
- :func:`export_surface_gate` and :func:`target_surface_gate` — replacement
  builds can prove they cover a reference artifact's export variables and
  calibration targets, e.g. UK Microcosm against eFRS.
- :func:`input_mass_parity_gate` — persisted input columns must carry their
  weighted mass through a derived artifact. A sparse selection or a rebuilt
  base pipeline that silently drops an input base (IRA contributions,
  childcare expenses) scores every reform on that base at ~$0 while hitting
  its own target surface perfectly (microcosm issue #278).

Scoring uses :func:`relative_error_loss` — the calibrator's own objective —
so there is no calibrator-vs-scorer objective mismatch: what the solver
minimizes is exactly what the gates and scorers measure.
"""

from __future__ import annotations

import math
import pickle
from collections import Counter
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from microcosm.build.input_mass import (
    input_mass_blank_details,
    without_structural_columns,
)
from microcosm.build.ledger_targets import ledger_target_registry_parity_report
from microcosm.calibrate.registry import TargetRegistry, TargetSpec
from microcosm.calibrate.solve import relative_error_loss
from microcosm.frame import WeightKind

__all__ = [
    "GateResult",
    "GateReport",
    "FitWeightRecord",
    "area_support_gate",
    "default_valued_columns_gate",
    "enum_domain_gate",
    "export_surface_gate",
    "formula_owned_export_gate",
    "exported_nonzero_gate",
    "input_column_coverage_gate",
    "input_mass_parity_gate",
    "ledger_compile_parity_gate",
    "ledger_compile_parity_signed_differences",
    "macro_realism_gate",
    "nonconstant_columns_gate",
    "nonnegative_columns_gate",
    "parity_gate",
    "support_gate",
    "aggregate_admin_gate",
    "column_implication_gate",
    "per_family_fit_gate",
    "source_coverage_gate",
    "source_stage_input_coverage_gate",
    "tail_concentration_gate",
    "single_record_concentration",
    "target_fit_gate",
    "target_profile_coverage_gate",
    "TargetCoverageRequirement",
    "TargetFitRequirement",
    "relative_error_loss",
    "target_surface_gate",
    "weights_audit_gate",
]

#: The string the fit operator uses to record a deliberately unweighted fit
#: (``microcosm.fit.NO_WEIGHTS``). Kept as a literal here rather than imported so
#: the build shard's gate does not pull in ``microcosm.fit`` (and its
#: scikit-learn / quantile-forest dependency footprint) just to name a string.
UNWEIGHTED_KIND = "none"

#: A DataFrame fit weighted by a caller-supplied column/vector with no kernel
#: :class:`~microcosm.frame.WeightKind` provenance (``microcosm.fit.EXPLICIT_WEIGHTS``).
#: Weighted — so the audit never flags it — but not one of the typed kinds.
EXPLICIT_KIND = "explicit"

#: The vocabulary a fit may record as its *resolved* weight kind: the kernel's
#: typed :class:`~microcosm.frame.WeightKind` values (``design`` / ``importance``
#: / ``calibrated``), :data:`UNWEIGHTED_KIND` (``none``), and :data:`EXPLICIT_KIND`
#: (a DataFrame explicit-vector fit). Kept in lockstep with the strings
#: ``microcosm.fit.resolved_weight_kind`` produces. Only ``none`` is treated as
#: unweighted by :func:`weights_audit_gate`; every other kind is weighted.
RESOLVED_WEIGHT_KINDS = frozenset(
    {kind.value for kind in WeightKind} | {UNWEIGHTED_KIND, EXPLICIT_KIND}
)

_STACKED_AUTHORITY_GATE_NAMES = frozenset(
    {"us_stacked_completeness", "us_by_origin_battery"}
)


@dataclass(frozen=True)
class GateResult:
    """One gate's verdict.

    Attributes:
        name: The gate's name (``"parity"``, ``"support"``, ...).
        passed: Whether the gate passed.
        failures: One human-readable line per failure, naming the variable
            or target and the observed-vs-expected values. Empty iff passed
            (a gate that fails must say why; a gate that passes must not
            invent caveats).
        details: Gate-specific numbers worth recording in a release manifest
            (counts, shares, worst offenders).
    """

    name: str
    passed: bool
    failures: tuple[str, ...] = ()
    details: Mapping[str, object] = field(default_factory=dict)
    _stacked_authority_seal: bytes | None = field(
        init=False,
        default=None,
        repr=False,
        compare=False,
    )
    _details_protocol_5_snapshot: bytes | None = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )

    def __post_init__(self) -> None:
        if self.passed and self.failures:
            raise ValueError(f"Gate {self.name!r} cannot pass with failures recorded.")
        if not self.passed and not self.failures:
            raise ValueError(
                f"Gate {self.name!r} cannot fail without naming a failure."
            )
        if self.name in _STACKED_AUTHORITY_GATE_NAMES:
            object.__setattr__(
                self,
                "_details_protocol_5_snapshot",
                pickle.dumps(dict(self.details), protocol=5),
            )


def _sealed_stacked_gate_result(
    *,
    name: str,
    passed: bool,
    failures: tuple[str, ...],
    details: Mapping[str, object],
) -> GateResult:
    """Mint a stacked-gate result whose evaluated evidence cannot be replaced."""

    seal = pickle.dumps(
        (name, passed, failures, dict(details)),
        protocol=5,
    )
    result = GateResult(
        name=name,
        passed=passed,
        failures=failures,
        details=details,
    )
    object.__setattr__(result, "_stacked_authority_seal", seal)
    return result


def ledger_compile_parity_gate(
    compiled_registry: TargetRegistry | Mapping[str, object],
    fixture: TargetRegistry | Mapping[str, object],
    *,
    signed_differences: Iterable[Mapping[str, object]] = (),
    unsupported: Iterable[Mapping[str, object]] = (),
    signed_difference_tolerance: float = 1e-9,
    name: str = "ledger_compile_parity",
) -> GateResult:
    """Compare a Ledger-compiled target registry against a signed fixture.

    ``signed_differences`` names reviewed ``(name, period)`` rows that may be
    absent or calibration-different on either side. Every unsigned row gap or
    target-value difference is still reported by the shared registry parity
    comparator.

    ``unsupported`` is the compile's own report of the references that did not
    resolve at this period. A fixture row whose reference is on it is
    ``ledger_absent``, as the signed-differences resource classifies it. Without
    the report the same row reads as ``fixture_only``, and a signed
    ``ledger_absent`` row fails as a changed kind.
    """

    actual = _ledger_compile_value_registry(
        _coerce_target_registry(compiled_registry, fallback_country="uk")
    )
    expected = _ledger_compile_value_registry(
        _coerce_target_registry(fixture, fallback_country=actual.country)
    )
    signed_rows = tuple(signed_differences)
    signed_keys = _signed_difference_keys(signed_rows)
    unsupported_rows = tuple(unsupported)
    live_signed_report = ledger_compile_parity_signed_differences(
        actual, expected, unsupported=unsupported_rows
    )
    signed_failures, checked_signed = _signed_difference_check_failures(
        signed_rows,
        live_signed_report["differences"],
        tolerance=signed_difference_tolerance,
    )
    if signed_keys:
        actual = _drop_registry_keys(actual, signed_keys)
        expected = _drop_registry_keys(expected, signed_keys)
    report = ledger_target_registry_parity_report(expected, actual)
    failures = signed_failures + _calibration_effective_parity_failures(report.failures)
    return GateResult(
        name=name,
        passed=not failures,
        failures=failures,
        details={
            **dict(report.details),
            "fixture": (
                fixture.get("fixture")
                if isinstance(fixture, Mapping)
                else "target_registry"
            ),
            "signed_difference_count": len(signed_keys),
            "signed_difference_tolerance": signed_difference_tolerance,
            "signed_differences": checked_signed,
            "unsupported_reference_count": len(unsupported_rows),
        },
    )


#: The classifier's reason for each kind of compile-parity difference. The UK
#: parity tool replaces it with a ruled rationale where one applies, and its
#: receipt test replays both, so either text changing marks the receipt stale.
PARITY_DIFFERENCE_REASONS = {
    "ledger_absent": (
        "Packaged Ledger reference did not resolve for this comparison period."
    ),
    "fixture_only": (
        "Fixture row has no Ledger-compiled counterpart at this comparison period."
    ),
    "ledger_only": (
        "Ledger-compiled row has no fixture counterpart at this comparison period."
    ),
    "calibration_drift": (
        "Ledger-compiled value differs from the fixture value at this comparison "
        "period."
    ),
}


def ledger_compile_parity_signed_differences(
    compiled_registry: TargetRegistry | Mapping[str, object],
    fixture: TargetRegistry | Mapping[str, object],
    *,
    unsupported: Iterable[Mapping[str, object]] = (),
) -> dict[str, object]:
    """Classify reviewed Ledger parity differences by ``(name, period, value)``.

    The compile-parity fixtures intentionally live in different namespaces from
    the compiled Ledger target registry. For these signed-difference resources,
    row equality is therefore only the calibration fact identity: same name,
    same period, and exactly equal float value.
    """

    actual = _coerce_target_registry(compiled_registry, fallback_country="uk")
    expected = _coerce_target_registry(fixture, fallback_country=actual.country)
    actual_by_key = {spec.key: spec for spec in actual}
    expected_by_key = {spec.key: spec for spec in expected}
    unsupported_by_key = {
        (str(row["name"]), row.get("period", 0)): row
        for row in unsupported
        if "name" in row
    }

    differences: list[dict[str, object]] = []
    for key in sorted(
        set(unsupported_by_key) & set(expected_by_key) - set(actual_by_key),
        key=_sort_key,
    ):
        name, period = key
        fixture_spec = expected_by_key.get(key)
        row = {
            "kind": "ledger_absent",
            "name": name,
            "period": period,
            "reason": PARITY_DIFFERENCE_REASONS["ledger_absent"],
        }
        if fixture_spec is not None:
            row["fixture_value"] = fixture_spec.value
        differences.append(row)

    for key in sorted(set(expected_by_key) - set(actual_by_key), key=_sort_key):
        if key in unsupported_by_key:
            continue
        spec = expected_by_key[key]
        differences.append(
            {
                "fixture_value": spec.value,
                "kind": "fixture_only",
                "name": spec.name,
                "period": spec.period,
                "reason": PARITY_DIFFERENCE_REASONS["fixture_only"],
            }
        )

    for key in sorted(set(actual_by_key) - set(expected_by_key), key=_sort_key):
        spec = actual_by_key[key]
        differences.append(
            {
                "kind": "ledger_only",
                "ledger_value": spec.value,
                "name": spec.name,
                "period": spec.period,
                "reason": PARITY_DIFFERENCE_REASONS["ledger_only"],
            }
        )

    for key in sorted(set(actual_by_key) & set(expected_by_key), key=_sort_key):
        actual_spec = actual_by_key[key]
        expected_spec = expected_by_key[key]
        if actual_spec.value == expected_spec.value:
            continue
        differences.append(
            {
                "fixture_value": expected_spec.value,
                "kind": "calibration_drift",
                "ledger_value": actual_spec.value,
                "name": actual_spec.name,
                "period": actual_spec.period,
                "reason": PARITY_DIFFERENCE_REASONS["calibration_drift"],
            }
        )

    counts = Counter(str(row["kind"]) for row in differences)
    return {
        "compiled_count": len(actual),
        "counts_by_kind": dict(sorted(counts.items())),
        "difference_count": len(differences),
        "differences": differences,
        "fixture_count": len(expected),
    }


def _sort_key(key: tuple[str, int | str]) -> tuple[str, str]:
    return (key[0], str(key[1]))


def _calibration_effective_parity_failures(
    failures: tuple[str, ...],
) -> tuple[str, ...]:
    calibration_failed = any(
        failure.startswith("calibration-effective target digest differs")
        for failure in failures
    )
    kept: list[str] = []
    for failure in failures:
        if failure.startswith("full target registry digest differs"):
            continue
        if failure.startswith("target ") and not calibration_failed:
            continue
        kept.append(failure)
    return tuple(kept)


def _coerce_target_registry(
    value: TargetRegistry | Mapping[str, object],
    *,
    fallback_country: str,
) -> TargetRegistry:
    if isinstance(value, TargetRegistry):
        return value
    rows = value.get("rows")
    if not isinstance(rows, Iterable) or isinstance(rows, (str, bytes)):
        raise TypeError("Ledger compile parity fixture must carry iterable rows.")
    materialized_rows = tuple(rows)
    mapped_names = [
        str(row["contract_target_id"])
        for row in materialized_rows
        if isinstance(row, Mapping) and row.get("contract_target_id")
    ]
    duplicate_mapped_names = {
        name for name in mapped_names if mapped_names.count(name) > 1
    }
    specs = []
    for row in materialized_rows:
        if not isinstance(row, Mapping):
            raise TypeError("Ledger compile parity fixture rows must be mappings.")
        mapped_name = row.get("contract_target_id")
        name = (
            mapped_name
            if mapped_name and str(mapped_name) not in duplicate_mapped_names
            else row["name"]
        )
        specs.append(
            TargetSpec(
                name=str(name),
                entity=str(row.get("entity", "household")),
                measure=str(row.get("measure", name)),
                value=float(row["value"]),
                period=row.get("period", 0),
                source=str(row.get("source", value.get("fixture", "fixture"))),
                family=str(row.get("family", row.get("source", "fixture"))),
                signed=bool(row.get("signed", False)),
                tolerance=(
                    float(row["tolerance"])
                    if row.get("tolerance") is not None
                    else None
                ),
                metadata={
                    str(key): str(child)
                    for key, child in (
                        row.get("metadata", {})
                        if isinstance(row.get("metadata", {}), Mapping)
                        else {}
                    ).items()
                },
            )
        )
    return TargetRegistry(specs, country=str(value.get("country", fallback_country)))


def _signed_difference_keys(
    signed_differences: Iterable[Mapping[str, object]],
) -> set[tuple[str, int | str]]:
    keys: set[tuple[str, int | str]] = set()
    for row in signed_differences:
        if "name" not in row or "period" not in row:
            raise ValueError("Signed ledger parity differences need name and period.")
        period = row["period"]
        if not isinstance(period, (int, str)):
            raise ValueError(
                "Signed ledger parity difference period must be int or str."
            )
        keys.add((str(row["name"]), period))
    return keys


def _signed_difference_check_failures(
    signed_differences: Iterable[Mapping[str, object]],
    live_differences: object,
    *,
    tolerance: float,
) -> tuple[tuple[str, ...], list[dict[str, object]]]:
    if tolerance < 0:
        raise ValueError("signed_difference_tolerance must be non-negative.")
    if not isinstance(live_differences, Iterable) or isinstance(
        live_differences, (str, bytes)
    ):
        raise TypeError("Live Ledger parity differences must be iterable rows.")
    live_by_key = {
        (str(row["name"]), row.get("period")): row
        for row in live_differences
        if isinstance(row, Mapping) and "name" in row
    }
    failures: list[str] = []
    checked: list[dict[str, object]] = []
    for signed in signed_differences:
        key = (str(signed["name"]), signed["period"])
        live = live_by_key.get(key)
        evidence = {
            "name": key[0],
            "period": key[1],
            "reason": str(signed.get("reason", "")),
            "signed_kind": signed.get("kind"),
            "signed_ledger_value": signed.get("ledger_value"),
            "signed_fixture_value": signed.get("fixture_value"),
            "live_kind": live.get("kind") if live is not None else None,
            "live_ledger_value": live.get("ledger_value") if live is not None else None,
            "live_fixture_value": (
                live.get("fixture_value") if live is not None else None
            ),
        }
        checked.append(evidence)
        label = f"{key[0]}[{key[1]}]"
        if live is None:
            failures.append(
                f"signed ledger parity difference {label} is stale: no live "
                "difference remains."
            )
            continue
        signed_kind = signed.get("kind")
        live_kind = live.get("kind")
        if not signed_kind:
            failures.append(f"signed ledger parity difference {label} is missing kind.")
            continue
        if signed_kind != live_kind:
            failures.append(
                f"signed ledger parity difference {label} changed kind: "
                f"signed={signed_kind!r}, live={live_kind!r}."
            )
            continue
        for value_field in _signed_difference_required_value_fields(str(signed_kind)):
            if value_field not in signed:
                failures.append(
                    f"signed ledger parity difference {label} is missing {value_field}."
                )
                continue
            if not _signed_difference_value_matches(
                signed.get(value_field),
                live.get(value_field),
                tolerance=tolerance,
            ):
                failures.append(
                    "signed ledger parity difference "
                    f"{label} changed {value_field}: "
                    f"signed={signed.get(value_field)!r}, "
                    f"live={live.get(value_field)!r}."
                )
    return tuple(failures), checked


def _signed_difference_required_value_fields(kind: str) -> tuple[str, ...]:
    if kind == "calibration_drift":
        return ("ledger_value", "fixture_value")
    if kind == "ledger_only":
        return ("ledger_value",)
    if kind in {"fixture_only", "ledger_absent"}:
        return ("fixture_value",)
    return ("ledger_value", "fixture_value")


def _signed_difference_value_matches(
    signed_value: object,
    live_value: object,
    *,
    tolerance: float,
) -> bool:
    if signed_value is None or live_value is None:
        return signed_value is live_value
    try:
        return math.isclose(
            float(signed_value),
            float(live_value),
            rel_tol=0.0,
            abs_tol=tolerance,
        )
    except (TypeError, ValueError):
        return signed_value == live_value


def _drop_registry_keys(
    registry: TargetRegistry,
    keys: set[tuple[str, int | str]],
) -> TargetRegistry:
    return TargetRegistry(
        (spec for spec in registry if spec.key not in keys),
        country=registry.country,
    )


def _ledger_compile_value_registry(registry: TargetRegistry) -> TargetRegistry:
    """Project compile-parity rows to the reviewed ``(name, period, value)`` key."""

    return TargetRegistry(
        (
            TargetSpec(
                name=spec.name,
                entity="target",
                measure=spec.name,
                value=spec.value,
                period=spec.period,
                source="ledger_compile_parity",
                family="ledger_compile_parity",
            )
            for spec in sorted(registry, key=lambda item: (item.name, str(item.period)))
        ),
        country=registry.country,
    )


@dataclass(frozen=True)
class GateReport:
    """The full acceptance suite: every gate, one verdict.

    Attributes:
        results: The individual gate results, in run order.
    """

    results: tuple[GateResult, ...]

    @property
    def passed(self) -> bool:
        """True iff every gate passed."""
        return all(result.passed for result in self.results)

    @property
    def failures(self) -> tuple[str, ...]:
        """Every failure line across the suite, gate-prefixed."""
        return tuple(
            f"[{result.name}] {line}"
            for result in self.results
            for line in result.failures
        )

    def to_manifest(self) -> dict[str, object]:
        """A JSON-ready summary for the release manifest."""
        for result in self.results:
            authority = result.details.get("authority")
            components = (
                authority.get("components") if isinstance(authority, Mapping) else None
            )
            targets = result.details.get("targets")
            recognizable_stacked_receipt = (
                isinstance(authority, Mapping)
                and (
                    str(authority.get("authority_id", "")).startswith(
                        "us_stacked_spine_authority"
                    )
                    or bool(
                        {
                            "authority_form",
                            "declared_authority_form",
                            "canonical",
                            "canonical_identity",
                            "canonical_content",
                            "integrity_valid",
                            "digest_matches_declared",
                            "production_manifest_permitted",
                        }
                        & set(authority)
                    )
                    or (
                        isinstance(components, Mapping)
                        and {
                            "gap_fill_plan",
                            "declared_surface",
                            "metric_registry",
                            "support_profile",
                        }.issubset(components)
                    )
                )
            ) or (
                isinstance(targets, Mapping)
                and any(
                    isinstance(receipt, Mapping)
                    and (
                        "authority_form" in receipt
                        or {
                            "authority_sha256",
                            "plan_sha256",
                            "surface_sha256",
                        }.issubset(receipt)
                    )
                    for receipt in targets.values()
                )
            )
            if result.name not in _STACKED_AUTHORITY_GATE_NAMES:
                if recognizable_stacked_receipt:
                    raise ValueError(
                        f"Gate {result.name!r} carries a stacked authority receipt "
                        "under an unrecognized gate name; production manifest "
                        "emission is forbidden."
                    )
                continue
            snapshot = result._details_protocol_5_snapshot
            if (
                snapshot is None
                or pickle.dumps(dict(result.details), protocol=5) != snapshot
            ):
                raise ValueError(
                    f"Gate {result.name!r} details changed after evaluation; "
                    "production manifest emission is forbidden."
                )
            # Import lazily to keep the generic gates shard independent during
            # module initialization. The stacked doctrine owns the trusted
            # canonical surface and digests; emission must not trust receipts.
            from microcosm.build.us_runtime.stacked_spine import (
                _validate_stacked_gate_manifest_details,
            )

            _validate_stacked_gate_manifest_details(
                result.name,
                result.details,
                passed=result.passed,
            )
            expected_seal = pickle.dumps(
                (
                    result.name,
                    result.passed,
                    result.failures,
                    dict(result.details),
                ),
                protocol=5,
            )
            if result._stacked_authority_seal != expected_seal:
                raise ValueError(
                    f"Gate {result.name!r} was not sealed by its evaluator; "
                    "production manifest emission is forbidden."
                )
        return {
            "passed": self.passed,
            "gates": {
                result.name: {
                    "passed": result.passed,
                    "failures": list(result.failures),
                    "details": deepcopy(dict(result.details)),
                }
                for result in self.results
            },
        }


@dataclass(frozen=True)
class FitWeightRecord:
    """One production fit's resolved weight kind, for the weights audit.

    The microcosm-fit operator is weighted by construction: a Frame fit defaults
    to typed design weights and ``weights="none"`` is the only unweighted path
    (``microcosm.fit.model``). :func:`weights_audit_gate` lifts that API guarantee
    to the *build* level — every production fit emits one of these records so a
    release can prove no fit silently resolved unweighted. This is the auditable
    form of the guarantee the issue #300 motivation measures (an unweighted
    donor fit was 6x worse on net-worth Wasserstein-1 and inflated the imputed
    q99 by ~2x).

    Attributes:
        fit_name: A stable name for the fit (e.g. ``"puf_tax_detail_support"``),
            unique within an audit. Non-empty.
        weight_kind: The kind the fit *resolved* to, from
            :data:`RESOLVED_WEIGHT_KINDS` — a typed
            :class:`~microcosm.frame.WeightKind` value (``"design"`` /
            ``"importance"`` / ``"calibrated"``) or ``"none"`` for a
            deliberately unweighted fit. A :class:`~microcosm.frame.WeightKind`
            is accepted and normalized to its string value.
    """

    fit_name: str
    weight_kind: str

    def __init__(self, fit_name: str, weight_kind: str | WeightKind) -> None:
        if not isinstance(fit_name, str) or not fit_name.strip():
            raise ValueError("FitWeightRecord.fit_name must be a non-empty string.")
        if isinstance(weight_kind, WeightKind):
            weight_kind = weight_kind.value
        if weight_kind not in RESOLVED_WEIGHT_KINDS:
            raise ValueError(
                f"FitWeightRecord {fit_name!r}: unknown resolved weight kind "
                f"{weight_kind!r}; expected one of {sorted(RESOLVED_WEIGHT_KINDS)}. "
                "A fit recorded with an uninterpretable weight kind is "
                "unauditable — record the kind microcosm.fit resolved."
            )
        # frozen dataclass: set through object.__setattr__.
        object.__setattr__(self, "fit_name", fit_name)
        object.__setattr__(self, "weight_kind", weight_kind)


@dataclass(frozen=True)
class TargetCoverageRequirement:
    """One required concept in a calibration target profile.

    A source-coverage gate can prove the build *loaded* SOI, JCT, or Census
    packages; it cannot prove the compiled target registry actually contains
    the fiscal aggregates that replacement scoring depends on. This
    requirement names a target concept and the target names, name prefixes,
    substrings, measures, or families that satisfy it.
    """

    requirement_id: str
    label: str
    accepted_names: tuple[str, ...] = ()
    accepted_name_prefixes: tuple[str, ...] = ()
    accepted_name_substrings: tuple[str, ...] = ()
    accepted_measures: tuple[str, ...] = ()
    accepted_families: tuple[str, ...] = ()
    required_measures: tuple[str, ...] = ()
    required_metadata: tuple[tuple[str, str], ...] = ()
    required_metadata_keys: tuple[str, ...] = ()
    min_matches: int = 1
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.requirement_id:
            raise ValueError("TargetCoverageRequirement.requirement_id is required.")
        if not self.label:
            raise ValueError(
                f"TargetCoverageRequirement {self.requirement_id!r}: label is required."
            )
        if self.min_matches < 1:
            raise ValueError(
                f"TargetCoverageRequirement {self.requirement_id!r}: "
                "min_matches must be at least 1."
            )
        if not (
            self.accepted_names
            or self.accepted_name_prefixes
            or self.accepted_name_substrings
            or self.accepted_measures
            or self.accepted_families
        ):
            raise ValueError(
                f"TargetCoverageRequirement {self.requirement_id!r}: at least "
                "one accepted selector is required."
            )
        bad_metadata = [
            (key, value)
            for key, value in self.required_metadata
            if not key or not value
        ]
        if bad_metadata:
            raise ValueError(
                f"TargetCoverageRequirement {self.requirement_id!r}: "
                f"metadata requirements need non-empty keys and values: {bad_metadata}."
            )
        bad_metadata_keys = [key for key in self.required_metadata_keys if not key]
        if bad_metadata_keys:
            raise ValueError(
                f"TargetCoverageRequirement {self.requirement_id!r}: "
                "metadata key requirements need non-empty keys."
            )


@dataclass(frozen=True)
class _TargetInventoryEntry:
    name: str
    measure: str
    family: str
    metadata: Mapping[str, str]


def _target_inventory_entry(target: object) -> _TargetInventoryEntry:
    if isinstance(target, str):
        name = target
        measure = ""
        family = name.split("/", 1)[0] if "/" in name else ""
        return _TargetInventoryEntry(
            name=name, measure=measure, family=family, metadata={}
        )
    metadata: dict[str, str] = {}
    if isinstance(target, Mapping):
        name = str(target.get("name", ""))
        measure = str(target.get("measure") or "")
        family = str(target.get("family") or "")
        metadata = {
            str(key): str(value)
            for key, value in target.items()
            if key not in {"name", "measure", "family", "metadata"}
            and value is not None
        }
        nested_metadata = target.get("metadata")
        if isinstance(nested_metadata, Mapping):
            metadata.update(
                {
                    str(key): str(value)
                    for key, value in nested_metadata.items()
                    if value is not None
                }
            )
    else:
        name = str(getattr(target, "name", "") or getattr(target, "target_name", ""))
        measure = str(getattr(target, "measure", "") or "")
        family = str(getattr(target, "family", "") or "")
        nested_metadata = getattr(target, "metadata", None)
        if isinstance(nested_metadata, Mapping):
            metadata.update(
                {
                    str(key): str(value)
                    for key, value in nested_metadata.items()
                    if value is not None
                }
            )
        for key in (
            "kind",
            "output_variable",
            "matrix_row",
            "neutralized_variable",
        ):
            value = getattr(target, key, None)
            if value is not None:
                metadata[key] = str(value)
    if not family and "/" in name:
        family = name.split("/", 1)[0]
    return _TargetInventoryEntry(
        name=name, measure=measure, family=family, metadata=metadata
    )


def _matches_target_requirement(
    entry: _TargetInventoryEntry,
    requirement: TargetCoverageRequirement,
) -> bool:
    name = entry.name
    lower_name = name.lower()
    selector_matched = (
        name in requirement.accepted_names
        or any(name.startswith(prefix) for prefix in requirement.accepted_name_prefixes)
        or any(
            substring.lower() in lower_name
            for substring in requirement.accepted_name_substrings
        )
        or entry.measure in requirement.accepted_measures
        or entry.family in requirement.accepted_families
    )
    if not selector_matched:
        return False
    if (
        requirement.required_measures
        and entry.measure not in requirement.required_measures
    ):
        return False
    if not all(
        entry.metadata.get(key) == value for key, value in requirement.required_metadata
    ):
        return False
    return all(key in entry.metadata for key in requirement.required_metadata_keys)


def target_profile_coverage_gate(
    targets: Iterable[object],
    requirements: Iterable[TargetCoverageRequirement],
    *,
    reviewed_exclusions: Mapping[str, str] | None = None,
) -> GateResult:
    """Require a target profile to contain specified fiscal/admin concepts.

    This complements :func:`source_coverage_gate`: source coverage proves the
    administrative package is available, while this gate proves the compiled
    target registry actually activates rows for the concepts that must be hard
    calibration constraints.
    """

    inventory = tuple(_target_inventory_entry(target) for target in targets)
    requirements = tuple(requirements)
    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)

    failures: list[str] = []
    matches_by_requirement: dict[str, list[str]] = {}
    for requirement in requirements:
        matches = sorted(
            {
                entry.name
                for entry in inventory
                if entry.name and _matches_target_requirement(entry, requirement)
            }
        )
        matches_by_requirement[requirement.requirement_id] = matches
        if len(matches) >= requirement.min_matches:
            continue
        if requirement.requirement_id in exclusions:
            continue
        failures.append(
            f"{requirement.requirement_id}: target profile has {len(matches)} "
            f"match(es), needs {requirement.min_matches} for {requirement.label}."
        )

    requirement_ids = {requirement.requirement_id for requirement in requirements}
    unused_exclusions = sorted(set(exclusions) - requirement_ids)
    if unused_exclusions:
        failures.append(
            f"Reviewed exclusions not in target coverage requirements: "
            f"{unused_exclusions}."
        )

    return GateResult(
        name="target_profile_coverage",
        passed=not failures,
        failures=tuple(failures),
        details={
            "targets_checked": len(inventory),
            "requirements_checked": len(requirements),
            "matches_by_requirement": matches_by_requirement,
            "reviewed_exclusions": {
                requirement.requirement_id: exclusions[requirement.requirement_id]
                for requirement in requirements
                if requirement.requirement_id in exclusions
            },
            "unused_reviewed_exclusions": unused_exclusions,
        },
    )


def macro_realism_gate(
    metrics: Mapping[str, float],
    bands: Mapping[str, tuple[float, float]],
) -> GateResult:
    """Validate macro ratios against broad release-blocking bands.

    Bands are intentionally coarse backstops, not calibration objectives. They
    catch a published file whose aggregate fiscal profile is implausible even
    if the solver reports a low loss on the rows it was given.
    """

    failures: list[str] = []
    checked: dict[str, float] = {}
    for name, band in sorted(bands.items()):
        if len(band) != 2:
            raise ValueError(f"Band for {name!r} must be a (low, high) pair.")
        low, high = map(float, band)
        if low > high:
            raise ValueError(f"Band for {name!r} has low > high: {band!r}.")
        if name not in metrics:
            failures.append(f"{name}: macro metric missing.")
            continue
        value = float(metrics[name])
        checked[name] = value
        if not np.isfinite(value):
            failures.append(f"{name}: macro metric is not finite ({value!r}).")
        elif value < low or value > high:
            failures.append(
                f"{name}: {value:.6g} outside acceptable band [{low:.6g}, {high:.6g}]."
            )

    return GateResult(
        name="macro_realism",
        passed=not failures,
        failures=tuple(failures),
        details={
            "metrics_checked": checked,
            "bands": {name: tuple(map(float, band)) for name, band in bands.items()},
        },
    )


def exported_nonzero_gate(
    column_shares: Mapping[str, float],
    *,
    exemptions: Mapping[str, str] | None = None,
) -> GateResult:
    """Every exported column carries signal: no all-zero stored layers.

    Stronger than parity (which only checks layers the reference populates):
    if the artifact stores a column at all, it must be populated. An
    all-zero stored column is either a pipeline bug (real values lost on
    the way to export — the v3 head-carry incident) or dead scaffolding
    that masks the engine's own defaults/formulas; the fix is to populate
    it or remove it upstream, never to ship zeros.

    Args:
        column_shares: Stored column -> share of records with a non-zero
            (or True) value, over every exported column.
        exemptions: Column -> REASON for columns allowed to ship all-zero.
            Every exemption is a named, documented decision and is recorded
            in the gate details; an empty reason is refused.

    Returns:
        Pass iff every non-exempt column has a positive non-zero share.

    Raises:
        ValueError: If an exemption has an empty reason — an undocumented
            exemption is just a silent zero with extra steps.
    """
    exemptions = dict(exemptions or {})
    for column, reason in exemptions.items():
        if not reason:
            raise ValueError(
                f"Exemption for {column!r} needs a reason; an undocumented "
                "exemption is just a silent zero with extra steps."
            )
    failures = []
    for name, share in sorted(column_shares.items()):
        if share > 0.0 or name in exemptions:
            continue
        failures.append(
            f"{name}: stored but all-zero — populate it or remove it upstream "
            "(zeros mask engine defaults/formulas)."
        )
    unused = sorted(set(exemptions) - set(column_shares))
    return GateResult(
        name="exported_nonzero",
        passed=not failures,
        failures=tuple(failures),
        details={
            "columns_checked": len(column_shares),
            "exempted": {
                name: reason
                for name, reason in sorted(exemptions.items())
                if name in column_shares
            },
            "unused_exemptions": unused,
        },
    )


def unobserved_mask(values: Iterable[object]) -> np.ndarray:
    """Mark nulls and non-finite floats, including those in object columns."""
    arr = np.asarray(values)
    if isinstance(values, pd.Series):
        missing = values.isna().to_numpy(dtype=bool)
    else:
        # Object arrays need pandas' elementwise scalar classification so
        # pd.NA, pd.NaT, None, and NaN are all treated as unobserved.
        missing = np.asarray(pd.isna(arr), dtype=bool)
    if arr.ndim == 0:
        arr = arr.reshape(1)
        missing = missing.reshape(1)
    else:
        arr = arr.reshape(-1)
        missing = missing.reshape(-1)
    if arr.dtype.kind == "f":
        return missing | ~np.isfinite(arr)
    if arr.dtype.kind in {"b", "i", "u", "S", "U"}:
        return missing
    for index, value in enumerate(arr):
        if isinstance(value, (float, np.floating)) and not np.isfinite(float(value)):
            missing[index] = True
    return missing


def _observed_column_values(values: Iterable[object]) -> np.ndarray:
    arr = np.asarray(values).reshape(-1)
    observed = arr[~unobserved_mask(values)]
    return observed if arr.dtype.kind in "fbiuSU" else observed.astype(object)


def _json_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def _unique_observed_values(values: np.ndarray) -> np.ndarray:
    try:
        return np.unique(values)
    except TypeError:
        return np.asarray(sorted({repr(value) for value in values}), dtype=object)


def observed_value_counts(values: Iterable[object]) -> list[tuple[object, int]]:
    """Each distinct observed value of a column and how many records carry it.

    Observation is the degeneracy gates' own rule (:func:`default_valued_columns_gate`,
    :func:`nonconstant_columns_gate`): nulls and non-finite floats are not
    observed. Values are returned as JSON scalars, largest count first. The
    release dry run bounds how many records a household selection must keep for
    a column to stay non-degenerate or nonconstant.
    """

    observed = _observed_column_values(values)
    if observed.size == 0:
        return []
    try:
        unique, counts = np.unique(observed, return_counts=True)
        pairs = [
            (_json_scalar(value), int(count))
            for value, count in zip(unique, counts, strict=True)
        ]
    except TypeError:
        tallies: dict[str, tuple[object, int]] = {}
        for value in observed:
            key = repr(value)
            first, count = tallies.get(key, (value, 0))
            tallies[key] = (first, count + 1)
        pairs = [(_json_scalar(value), count) for value, count in tallies.values()]
    return sorted(pairs, key=lambda pair: -pair[1])


def non_default_record_count(values: Iterable[object], default: object) -> int:
    """How many observed records differ from the engine ``default``.

    Uses :func:`default_valued_columns_gate`'s comparison, so a column whose
    count is zero is exactly one that gate calls degenerate (or unobserved).
    """

    target = _json_scalar(default)
    return sum(
        count
        for value, count in observed_value_counts(values)
        if not _scalar_values_equal(value, target)
    )


def nonconstant_columns_gate(
    column_values: Mapping[str, Iterable[object]],
    required_nonconstant: Iterable[str],
    *,
    reviewed_exclusions: Mapping[str, str] | None = None,
) -> GateResult:
    """Require selected release-input columns to carry distributional signal.

    This catches a different failure mode than an all-zero check: a boolean
    take-up input can be populated but all ``True``, or a plan-choice scalar
    can be populated but exactly ``1.0`` for every record. Those columns pass
    presence and non-zero gates while still masking the intended stochastic or
    imputed source signal.
    """

    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)
    required = {str(name) for name in required_nonconstant}
    failures: list[str] = []
    unique_counts: dict[str, int] = {}
    observed_counts: dict[str, int] = {}
    unique_examples: dict[str, list[object]] = {}
    constant_values: dict[str, object] = {}

    for name in sorted(required):
        if name in exclusions:
            continue
        if name not in column_values:
            failures.append(f"{name}: required nonconstant column missing.")
            observed_counts[name] = 0
            unique_counts[name] = 0
            unique_examples[name] = []
            continue
        observed = _observed_column_values(column_values[name])
        observed_counts[name] = int(observed.size)
        if observed.size == 0:
            failures.append(f"{name}: required nonconstant column has no values.")
            unique_counts[name] = 0
            unique_examples[name] = []
            continue
        unique = _unique_observed_values(observed)
        unique_counts[name] = int(unique.size)
        examples = [_json_scalar(value) for value in unique[:5]]
        unique_examples[name] = examples
        if unique.size < 2:
            constant = examples[0] if examples else None
            constant_values[name] = constant
            failures.append(
                f"{name}: required nonconstant column has one observed value "
                f"({constant!r}); regenerate upstream source inputs before release."
            )

    unused = sorted(set(exclusions) - required)
    return GateResult(
        name="nonconstant_columns",
        passed=not failures,
        failures=tuple(failures),
        details={
            "columns_checked": len(required),
            "observed_counts": observed_counts,
            "unique_counts": unique_counts,
            "unique_examples": unique_examples,
            "constant_values": constant_values,
            "reviewed_exclusions": {
                name: reason
                for name, reason in sorted(exclusions.items())
                if name in required
            },
            "unused_exclusions": unused,
        },
    )


def default_valued_columns_gate(
    column_values: Mapping[str, Iterable[object]],
    default_values: Mapping[str, object],
    *,
    reviewed_exclusions: Mapping[str, str] | None = None,
) -> GateResult:
    """Refuse persisted input columns with no signal beyond the engine default.

    A column with no finite/non-null observed values, or whose every observed
    value equals the engine's default for that variable, adds zero information
    — the dataset would behave identically without it — while looking populated
    to anyone inspecting the artifact. That is how a failed or missing
    imputation ships silently: an all-null asset column, a weekly-hours column
    constant at the 40-hour default, or a take-up flag constant at ``True``.
    Unlike :func:`nonconstant_columns_gate`, which checks a named allowlist,
    this gate sweeps every column it is handed. It also
    complements :func:`input_mass_parity_gate`: a parity check against a
    parent artifact passes when the parent is equally degenerate (the
    constant-40 hours column had full mass in every ancestor), while this
    gate needs no reference artifact and catches inherited degeneracy
    directly.

    Columns with no entry in ``default_values`` are skipped (the caller
    decides which columns have a meaningful engine default). Constant columns
    whose value differs from the default pass this gate — an intentional
    broadcast is a modeling choice, not a masked imputation — and are
    reported in the details for visibility. Reviewed exclusions accept known
    degenerate columns by name with a recorded reason. An exclusion for a
    column that is present but no longer degenerate is stale and fails the
    gate so the list cannot rot; an exclusion for a column absent from this
    surface is dormant and only reported (different release lines persist
    different column sets).
    """

    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)
    failures: list[str] = []
    checked_names: set[str] = set()
    degenerate: dict[str, object] = {}
    excluded: dict[str, str] = {}
    constant_nondefault: dict[str, object] = {}
    no_observed: list[str] = []

    for name in sorted(column_values):
        if name not in default_values:
            continue
        checked_names.add(name)
        observed = _observed_column_values(column_values[name])
        if observed.size == 0:
            no_observed.append(name)
            if name in exclusions:
                excluded[name] = exclusions[name]
                continue
            degenerate[name] = None
            failures.append(
                f"{name}: no finite/non-null values were observed; the column "
                "is degenerate and masks a missing or failed imputation — "
                "impute it, drop it, or record a reviewed exclusion."
            )
            continue
        unique = _unique_observed_values(observed)
        if unique.size != 1:
            continue
        constant = _json_scalar(unique[0])
        default = _json_scalar(default_values[name])
        if not _scalar_values_equal(constant, default):
            constant_nondefault[name] = constant
            continue
        if name in exclusions:
            excluded[name] = exclusions[name]
            continue
        degenerate[name] = constant
        failures.append(
            f"{name}: every observed value equals the engine default "
            f"({default!r}); the column masks a missing or failed imputation "
            "— impute it, drop it, or record a reviewed exclusion."
        )

    stale = sorted(
        name for name in exclusions if name in checked_names and name not in excluded
    )
    dormant = sorted(name for name in exclusions if name not in checked_names)
    if stale:
        failures.append(
            f"Stale reviewed exclusions — the column carries signal now, "
            f"remove the exclusion: {stale}."
        )
    return GateResult(
        name="default_valued_columns",
        passed=not failures,
        failures=tuple(failures),
        details={
            "columns_checked": len(checked_names),
            "default_valued_columns": degenerate,
            "no_observed_value_columns": no_observed,
            "constant_nondefault_columns": constant_nondefault,
            "reviewed_exclusions": excluded,
            "stale_exclusions": stale,
            "dormant_exclusions": dormant,
        },
    )


def _scalar_values_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        # A bool column never equals a numeric default by coincidence:
        # True == 1 in Python, but a flag defaulting to 1.0 is a type bug.
        return False
    if left == right:
        return True
    if isinstance(left, int | float) and isinstance(right, int | float):
        return float(left) == float(right)
    return False


def _numeric_chunks(values: Iterable[float], chunk_size: int) -> Iterable[np.ndarray]:
    """Yield float chunks without forcing sliceable HDF5 columns into memory."""
    if isinstance(values, np.ndarray):
        yield values.astype(np.float64, copy=False).reshape(-1)
        return
    shape = getattr(values, "shape", None)
    if (
        shape
        and len(shape) >= 1
        and hasattr(values, "__getitem__")
        and not hasattr(values, "iloc")
    ):
        n_rows = int(shape[0])
        for start in range(0, n_rows, chunk_size):
            stop = min(start + chunk_size, n_rows)
            yield np.asarray(values[start:stop], dtype=np.float64).reshape(-1)
        return
    try:
        yield np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        yield np.fromiter(values, dtype=np.float64)


def nonnegative_columns_gate(
    column_values: Mapping[str, Iterable[float]],
    required_nonnegative: Iterable[str],
    *,
    reviewed_exclusions: Mapping[str, str] | None = None,
    atol: float = 0.0,
    chunk_size: int = 1_000_000,
) -> GateResult:
    """Require physically non-negative exported columns to have no negatives.

    Support guards only ensure imputations stay inside donor ranges. If a
    donor carries sentinel artifacts below zero for a physically non-negative
    quantity, support checks can preserve the bug. This gate is the release
    contract for columns such as loan interest amounts: all finite stored
    values must be at least zero, except for reviewed exclusions with reasons.
    """

    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)
    required = {str(name) for name in required_nonnegative}
    failures: list[str] = []
    negative_counts: dict[str, int] = {}
    minima: dict[str, float | None] = {}

    if atol < 0:
        raise ValueError(f"atol must be non-negative, got {atol!r}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size!r}.")

    for name in sorted(required):
        if name in exclusions:
            continue
        if name not in column_values:
            failures.append(f"{name}: required non-negative column missing.")
            minima[name] = None
            continue
        n_negative = 0
        minimum: float | None = None
        negative_minimum: float | None = None
        for values in _numeric_chunks(column_values[name], chunk_size):
            if values.size == 0:
                continue
            finite_mask = np.isfinite(values)
            if not finite_mask.any():
                continue
            finite = values[finite_mask]
            chunk_min = float(finite.min())
            minimum = chunk_min if minimum is None else min(minimum, chunk_min)
            negative = finite < -atol
            if negative.any():
                n_negative += int(negative.sum())
                chunk_negative_min = float(finite[negative].min())
                negative_minimum = (
                    chunk_negative_min
                    if negative_minimum is None
                    else min(negative_minimum, chunk_negative_min)
                )
        minima[name] = minimum
        negative_counts[name] = n_negative
        if n_negative:
            failures.append(
                f"{name}: {n_negative} finite value(s) below zero "
                f"(minimum {negative_minimum:.6g}); floor or fix "
                "the source before publishing."
            )

    unused_exclusions = sorted(set(exclusions) - required)
    if unused_exclusions:
        failures.append(
            f"Reviewed exclusions not in non-negative requirements: "
            f"{unused_exclusions}."
        )

    return GateResult(
        name="nonnegative_columns",
        passed=not failures,
        failures=tuple(failures),
        details={
            "columns_required": len(required),
            "columns_checked": sorted(required & set(column_values)),
            "negative_counts": negative_counts,
            "minima": minima,
            "reviewed_exclusions": {
                name: reason
                for name, reason in sorted(exclusions.items())
                if name in required
            },
            "unused_reviewed_exclusions": unused_exclusions,
            "atol": float(atol),
            "chunk_size": int(chunk_size),
        },
    )


def column_implication_gate(
    numeric_values: Iterable[float],
    boolean_values: Iterable[bool],
    *,
    numeric_column: str,
    boolean_column: str,
    threshold: float = 0.0,
) -> GateResult:
    """Require ``numeric_column > threshold`` to imply ``boolean_column``.

    This row-wise primitive is country agnostic. Country bindings may derive
    the aligned evidence at another entity grain before calling it (for
    example, aggregating person-level benefit reports to benunits).
    """

    if not numeric_column:
        raise ValueError("numeric_column must be non-empty.")
    if not boolean_column:
        raise ValueError("boolean_column must be non-empty.")
    if not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")

    try:
        numeric = np.asarray(numeric_values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{numeric_column} must be numeric.") from exc
    raw_boolean = np.asarray(boolean_values).reshape(-1)
    if numeric.shape != raw_boolean.shape:
        raise ValueError(
            f"{numeric_column} and {boolean_column} must have the same shape; "
            f"got {numeric.shape} and {raw_boolean.shape}."
        )
    if raw_boolean.dtype.kind == "b":
        boolean = raw_boolean.astype(bool, copy=False)
    elif raw_boolean.dtype.kind in "iu" and np.isin(raw_boolean, (0, 1)).all():
        boolean = raw_boolean.astype(bool)
    else:
        raise ValueError(
            f"{boolean_column} must contain only boolean or integer 0/1 values."
        )

    nonfinite = ~np.isfinite(numeric)
    implicated = numeric > float(threshold)
    violations = implicated & ~boolean
    failures: list[str] = []
    if nonfinite.any():
        failures.append(
            f"{numeric_column}: {int(nonfinite.sum())} non-finite value(s); "
            "the implication evidence must be finite."
        )
    if violations.any():
        failures.append(
            f"{numeric_column} > {float(threshold):g} must imply "
            f"{boolean_column} is true; {int(violations.sum())} violation(s)."
        )

    return GateResult(
        name="column_implication",
        passed=not failures,
        failures=tuple(failures),
        details={
            "numeric_column": numeric_column,
            "boolean_column": boolean_column,
            "threshold": float(threshold),
            "rows_checked": int(numeric.size),
            "implicated_rows": int(implicated.sum()),
            "violation_count": int(violations.sum()),
            "nonfinite_count": int(nonfinite.sum()),
        },
    )


def formula_owned_export_gate(
    exported_columns: Iterable[str],
    formula_owned_columns: Iterable[str],
    *,
    structural_columns: Iterable[str] = (),
) -> GateResult:
    """Formula-owned engine outputs must not be persisted as inputs.

    A PolicyEngine-native HDF5 file turns every persisted variable column into
    a simulation input. Persisting a formula-owned variable such as ``ssi``
    therefore pins the baseline value and masks reforms; the artifact must
    arrive at export without it, so the engine computes it. Entity ids and
    memberships can be exempted via ``structural_columns`` because those are
    reconstruction scaffolding, not policy inputs.

    Args:
        exported_columns: Columns the artifact will persist.
        formula_owned_columns: Variables owned by engine formulas.
        structural_columns: Non-input structural columns allowed through even
            when their names overlap the engine's variable registry.

    Returns:
        Pass iff no non-structural exported column is formula-owned.
    """
    exported = set(exported_columns)
    structural = set(structural_columns)
    formula_owned = set(formula_owned_columns)
    offenders = sorted((exported & formula_owned) - structural)
    return GateResult(
        name="formula_owned_export",
        passed=not offenders,
        failures=tuple(
            f"{name}: formula-owned engine output exported as an input; "
            "remove it upstream before export."
            for name in offenders
        ),
        details={
            "columns_checked": len(exported),
            "formula_owned_columns": len(formula_owned),
            "structural_exemptions": sorted(structural & exported & formula_owned),
            "offenders": offenders,
        },
    )


def _reviewed_exclusion_reasons(
    reviewed_exclusions: Mapping[str, str] | None,
) -> dict[str, str]:
    if reviewed_exclusions is None:
        return {}
    if not isinstance(reviewed_exclusions, Mapping):
        raise TypeError("Reviewed exclusions must be a mapping from name to reason.")
    exclusions = {
        str(name): str(reason) for name, reason in reviewed_exclusions.items()
    }
    undocumented = sorted(name for name, reason in exclusions.items() if not reason)
    if undocumented:
        raise ValueError(
            f"Reviewed exclusions need reasons; missing reasons for {undocumented}."
        )
    return exclusions


def export_surface_gate(
    candidate_columns: Iterable[str],
    reference_columns: Iterable[str],
    *,
    candidate_name: str = "candidate",
    reference_name: str = "reference",
    allowed_extra_columns: Iterable[str] = (),
    reviewed_exclusions: Mapping[str, str] | None = None,
) -> GateResult:
    """Require a published export surface to match a reference dataset.

    This is stricter than :func:`parity_gate`: parity checks whether populated
    reference layers are also populated, while this gate checks the exported
    variable *surface* itself. It is intended for live release blocking where a
    country has a known incumbent-compatible artifact, such as UK Microcosm
    matching eFRS exported variables. Extra columns are refused unless the
    build declares them as structural/compatibility additions; missing
    reference columns require a named reviewed exclusion.
    """
    candidate = {str(name) for name in candidate_columns}
    reference = {str(name) for name in reference_columns}
    allowed_extras = {str(name) for name in allowed_extra_columns}
    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)

    missing = sorted((reference - candidate) - set(exclusions))
    unexpected = sorted((candidate - reference) - allowed_extras)
    failures: list[str] = []
    if missing:
        failures.append(
            f"{candidate_name}: missing {len(missing)} {reference_name} export "
            f"column(s): {missing[:20]}."
        )
    if unexpected:
        failures.append(
            f"{candidate_name}: exports {len(unexpected)} column(s) outside the "
            f"{reference_name} surface without an allow-list entry: "
            f"{unexpected[:20]}."
        )

    return GateResult(
        name="export_surface",
        passed=not failures,
        failures=tuple(failures),
        details={
            "candidate_name": candidate_name,
            "reference_name": reference_name,
            "candidate_columns": len(candidate),
            "reference_columns": len(reference),
            "allowed_extra_columns": sorted(candidate & allowed_extras),
            "unused_allowed_extra_columns": sorted(allowed_extras - candidate),
            "reviewed_exclusions": {
                name: reason
                for name, reason in sorted(exclusions.items())
                if name in reference
            },
            "unused_reviewed_exclusions": sorted(set(exclusions) - reference),
            "missing_reference_columns": missing,
            "unexpected_candidate_columns": unexpected,
        },
    )


def input_mass_parity_gate(
    candidate_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    *,
    candidate_name: str = "candidate",
    reference_name: str = "reference",
    relative_tolerance: float = 0.5,
    minimum_reference_total: float = 0.0,
    reviewed_exclusions: Mapping[str, str] | None = None,
    structural_columns: Iterable[str] = (),
) -> GateResult:
    """Require persisted input mass to survive into a derived artifact.

    A sparse selection, a saved-weight reconstruction, or a rebuilt base
    pipeline can zero an untargeted input column while every calibrated
    target still fits: the on-surface residuals look perfect and every
    reform touching that base silently scores ~$0 (microcosm issue #278,
    where the sparse release dropped IRA/HSA/pension-contribution and
    childcare inputs the dense parent carried). This gate compares
    weighted per-column totals between the artifact and its parent or a
    certified reference release; columns that lose more than
    ``relative_tolerance`` of their reference mass — or disappear
    entirely — fail unless a reviewed exclusion documents why.

    Columns whose reference mass is at most ``minimum_reference_total``
    in absolute value are skipped: a near-zero reference total makes
    relative drift meaningless. Columns only the candidate carries are
    reported in details but never fail — added signal is the export
    surface gate's concern, not lost mass.

    The declared ``structural_columns`` are not compared on either side.
    They are columns that input mass does not measure, such as entity ids
    and a country's lineage identifiers
    (:func:`microcosm.build.input_mass.input_mass_structural_columns`).
    Both sides drop them before the comparison
    (:func:`microcosm.build.input_mass.without_structural_columns`). So a
    reference written before a column was declared structural, which still
    totals it, does not read as lost mass, and a renumbering that moves an
    identifier's total does not read as drift (microcosm#931). When a
    country declares any, the details name those that either side carried
    (``skipped_structural_columns``).

    Args:
        candidate_totals: Column -> weighted total in the derived artifact.
        reference_totals: Column -> weighted total in the parent build or
            certified reference release.
        candidate_name: Label for the derived artifact in messages.
        reference_name: Label for the reference artifact in messages.
        relative_tolerance: Maximum allowed ``|candidate - reference| /
            |reference|`` before a column fails.
        minimum_reference_total: Reference-mass floor below which a column
            is not checked.
        reviewed_exclusions: Column -> reason for columns allowed to drift
            or disappear (each needs a non-empty reason; unused entries are
            reported so the register cannot rot).
        structural_columns: Columns that input mass does not measure, dropped
            from both sides before the comparison. A country that declares
            none gets the same comparison and details as before.

    Returns:
        Pass iff every material reference column keeps its mass within
        tolerance or carries a reviewed exclusion.
    """
    if relative_tolerance < 0:
        raise ValueError(
            f"relative_tolerance must be non-negative, got {relative_tolerance!r}."
        )
    if minimum_reference_total < 0:
        raise ValueError(
            "minimum_reference_total must be non-negative, got "
            f"{minimum_reference_total!r}."
        )
    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)
    structural = frozenset(str(name) for name in structural_columns)
    reference = {
        name: float(total)
        for name, total in without_structural_columns(
            reference_totals, structural
        ).items()
    }
    candidate = {
        name: float(total)
        for name, total in without_structural_columns(
            candidate_totals, structural
        ).items()
    }
    skipped_structural = sorted(
        structural & {str(name) for name in (*reference_totals, *candidate_totals)}
    )

    failures: list[str] = []
    drifts: dict[str, float] = {}
    checked: list[str] = []
    skipped_below_floor: list[str] = []
    for name in sorted(reference):
        reference_total = reference[name]
        if not np.isfinite(reference_total):
            raise ValueError(f"Reference total for {name!r} must be finite.")
        if abs(reference_total) <= minimum_reference_total:
            skipped_below_floor.append(name)
            continue
        if name in exclusions:
            continue
        checked.append(name)
        if name not in candidate:
            drifts[name] = -1.0
            failures.append(
                f"{name}: {reference_name} carries {reference_total:.6g} but the "
                f"column is absent from {candidate_name}; carry the input "
                "through the build or add a reviewed exclusion."
            )
            continue
        candidate_total = candidate[name]
        if not np.isfinite(candidate_total):
            raise ValueError(f"Candidate total for {name!r} must be finite.")
        drift = (candidate_total - reference_total) / abs(reference_total)
        drifts[name] = float(drift)
        if candidate_total == 0.0:
            # Total loss is the issue #278 signature: a zeroed input base is
            # the same failure as an absent one, at any drift tolerance.
            failures.append(
                f"{name}: {reference_name} carries {reference_total:.6g} but "
                f"{candidate_name} mass is zero ({drift:+.1%}); carry the "
                "input through the build or add a reviewed exclusion."
            )
        elif abs(drift) > relative_tolerance:
            failures.append(
                f"{name}: {candidate_name} mass {candidate_total:.6g} vs "
                f"{reference_name} {reference_total:.6g} ({drift:+.1%}, beyond "
                f"±{relative_tolerance:.0%}); carry the input through the build "
                "or add a reviewed exclusion."
            )

    worst = sorted(
        ((name, drift) for name, drift in drifts.items()),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    return GateResult(
        name="input_mass_parity",
        passed=not failures,
        failures=tuple(failures),
        details={
            **input_mass_blank_details(candidate_totals, reference_totals),
            "candidate_name": candidate_name,
            "reference_name": reference_name,
            "relative_tolerance": float(relative_tolerance),
            "minimum_reference_total": float(minimum_reference_total),
            "columns_checked": len(checked),
            "columns_below_reference_floor": len(skipped_below_floor),
            "candidate_only_columns": sorted(set(candidate) - set(reference)),
            # Names only, and only when a country declares structural columns,
            # so a gate that declares none reports what it always did.
            **(
                {"skipped_structural_columns": skipped_structural} if structural else {}
            ),
            "worst_drifts": {name: drift for name, drift in worst[:20]},
            "reviewed_exclusions": {
                name: reason
                for name, reason in sorted(exclusions.items())
                if name in reference
            },
            "unused_reviewed_exclusions": sorted(set(exclusions) - set(reference)),
        },
    )


def target_surface_gate(
    candidate_targets: Iterable[str],
    reference_targets: Iterable[str],
    *,
    candidate_name: str = "candidate",
    reference_name: str = "reference",
    reviewed_exclusions: Mapping[str, str] | None = None,
) -> GateResult:
    """Require calibration targets to cover a reference target surface.

    A replacement population should not publish with a narrower calibration
    surface than the dataset it is replacing. Candidate extras are allowed:
    newer source-backed targets are a strict improvement as long as every
    reference target is covered or has a reviewed exclusion.
    """
    candidate = {str(name) for name in candidate_targets}
    reference = {str(name) for name in reference_targets}
    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)

    missing = sorted((reference - candidate) - set(exclusions))
    extras = sorted(candidate - reference)
    failures: list[str] = []
    if missing:
        failures.append(
            f"{candidate_name}: missing {len(missing)} {reference_name} "
            f"calibration target(s): {missing[:20]}."
        )

    return GateResult(
        name="target_surface",
        passed=not failures,
        failures=tuple(failures),
        details={
            "candidate_name": candidate_name,
            "reference_name": reference_name,
            "candidate_targets": len(candidate),
            "reference_targets": len(reference),
            "extra_candidate_targets": extras,
            "reviewed_exclusions": {
                name: reason
                for name, reason in sorted(exclusions.items())
                if name in reference
            },
            "unused_reviewed_exclusions": sorted(set(exclusions) - reference),
            "missing_reference_targets": missing,
        },
    )


def _enum_member_name(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode()
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return str(value)


def _enum_domain_names(domain: Iterable[object] | object) -> tuple[str, ...]:
    members = getattr(domain, "__members__", None)
    if isinstance(members, Mapping):
        return tuple(str(name) for name in members)
    return tuple(_enum_member_name(value) for value in domain)  # type: ignore[arg-type]


def enum_domain_gate(
    column_values: Mapping[str, Iterable[object]],
    enum_domains: Mapping[str, Iterable[object] | object],
    *,
    partitions: Mapping[str, Iterable[object]] | None = None,
    partition_domains: Mapping[str, Mapping[str, Iterable[object] | object]]
    | None = None,
) -> GateResult:
    """Validate exported enum inputs against their engine enum domains.

    A non-zero raw source code can pass parity and nonzero checks while still
    being impossible for the rules engine to interpret. This gate operates on
    exported columns whose corresponding engine variable declares enum
    ``possible_values`` and requires stored values to be enum member names
    such as ``"WHITE"`` rather than source codes such as ``"10"``.

    Args:
        column_values: Exported enum column -> stored values.
        enum_domains: Exported enum column -> valid enum members, member
            names, or an enum class exposing ``__members__``.
        partitions: Optional column -> one partition label per stored value,
            in the same order (a household's nation, say).
        partition_domains: Optional column -> partition label -> the members
            valid for rows with that label. Each must lie inside the column's
            enum domain. A value passes only when it is in the enum domain and
            in its row's partition domain; a label with no declared domain
            fails its rows.

    Returns:
        Pass iff every provided enum column's non-missing values are inside
        its declared domain, and inside its row's partition domain where one
        is declared. Missing values are treated as invalid because a present
        enum input column should be fully interpretable by the engine; omit
        the column to let the engine default it.
    """
    partitions = partitions or {}
    partition_domains = partition_domains or {}
    failures: list[str] = []
    invalid_counts: dict[str, int] = {}
    invalid_examples: dict[str, list[str]] = {}
    allowed_values: dict[str, list[str]] = {}
    partition_allowed_values: dict[str, dict[str, list[str]]] = {}
    columns_checked = 0

    for column, values in sorted(column_values.items()):
        if column not in enum_domains:
            continue
        allowed = set(_enum_domain_names(enum_domains[column]))
        allowed_values[column] = sorted(allowed)
        labels: list[str] | None = None
        by_partition: dict[str, set[str]] = {}
        if column in partition_domains:
            if column not in partitions:
                raise ValueError(
                    f"{column}: partition domains need the rows' partition labels."
                )
            by_partition = {
                str(label): set(_enum_domain_names(domain))
                for label, domain in partition_domains[column].items()
            }
            outside_enum = {
                label: sorted(domain - allowed)
                for label, domain in sorted(by_partition.items())
                if domain - allowed
            }
            if outside_enum:
                raise ValueError(
                    f"{column}: partition domains {outside_enum} lie outside "
                    "the enum domain."
                )
            partition_allowed_values[column] = {
                label: sorted(domain) for label, domain in sorted(by_partition.items())
            }
            labels = [str(label) for label in partitions[column]]
            values = list(values)
            if len(labels) != len(values):
                raise ValueError(
                    f"{column}: {len(labels)} partition labels for "
                    f"{len(values)} values."
                )
        columns_checked += 1
        invalid: list[str] = []
        total = 0
        for index, value in enumerate(values):
            total += 1
            if value is None or (
                isinstance(value, (float, np.floating)) and np.isnan(value)
            ):
                invalid.append("<missing>")
                continue
            name = _enum_member_name(value)
            if name not in allowed:
                invalid.append(name)
                continue
            if labels is not None and name not in by_partition.get(labels[index], ()):
                invalid.append(f"{name}@{labels[index]}")
        if not invalid:
            continue
        examples = sorted(set(invalid))[:8]
        invalid_counts[column] = len(invalid)
        invalid_examples[column] = examples
        domain_text = "its partition's domain" if labels is not None else "enum domain"
        failures.append(
            f"{column}: {len(invalid)}/{total} value(s) outside {domain_text}; "
            f"invalid examples {examples}; allowed values {sorted(allowed)[:8]}."
        )

    details: dict[str, object] = {
        "columns_checked": columns_checked,
        "invalid_counts": invalid_counts,
        "invalid_examples": invalid_examples,
        "allowed_values": allowed_values,
    }
    if partition_allowed_values:
        details["partition_allowed_values"] = partition_allowed_values
    return GateResult(
        name="enum_domain",
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )


def _coverage_field(entry: object, name: str, default: object = None) -> object:
    if isinstance(entry, Mapping):
        return entry.get(name, default)
    return getattr(entry, name, default)


def source_coverage_gate(
    coverage_entries: Iterable[object],
    *,
    active_target_aliases: Iterable[str] = (),
    active_target_families: Iterable[str] = (),
    reviewed_exclusions: Mapping[str, str] | None = None,
    name: str = "source_coverage",
) -> GateResult:
    """Gate source-family coverage for a release target profile.

    Hard-target source package aliases must either appear in the active target
    inventory or have an explicit reviewed exclusion. Validation-only families
    can appear in diagnostics, but fail the gate if activated as hard targets.
    Source gaps are reported in details without failing; they are facts about
    source availability, not evidence that the build covered the family.

    ``coverage_entries`` intentionally accepts either dict-like entries or the
    ``SourceCoverageEntry`` dataclass from ``microcosm.build.us_runtime.source_coverage``
    so callers can also pass a live Ledger coverage contract.
    """
    active_aliases = set(active_target_aliases)
    active_families = set(active_target_families)
    if not name:
        raise ValueError("source coverage gate name must be non-empty.")

    reviewed_exclusions = reviewed_exclusions or {}
    if not isinstance(reviewed_exclusions, Mapping):
        raise TypeError("reviewed_exclusions must be a mapping from alias to reason.")
    exclusion_reasons: dict[str, str | object] = {
        str(alias): reason for alias, reason in reviewed_exclusions.items()
    }
    valid_exclusion_reasons: dict[str, str] = {}

    failures: list[str] = []
    missing_hard_targets: list[str] = []
    reviewed: dict[str, str] = {}
    validation_misuse: list[str] = []
    source_gaps: dict[str, tuple[str, ...]] = {}
    hard_target_families: dict[str, dict[str, object]] = {}
    validation_only_families: dict[str, dict[str, object]] = {}
    source_gap_families: dict[str, dict[str, object]] = {}

    for alias, reason in sorted(exclusion_reasons.items()):
        if isinstance(reason, str) and reason.strip():
            valid_exclusion_reasons[alias] = reason
        else:
            failures.append(
                f"{alias}: reviewed exclusion requires a non-empty string reason."
            )

    for entry in coverage_entries:
        family = str(_coverage_field(entry, "family_id", ""))
        role = str(_coverage_field(entry, "role", ""))
        label = str(_coverage_field(entry, "label", ""))
        aliases = tuple(
            str(a) for a in (_coverage_field(entry, "package_aliases", ()) or ())
        )
        if role == "hard_target":
            covered_aliases: list[str] = []
            missing_aliases: list[str] = []
            reviewed_aliases: dict[str, str] = {}
            for alias in aliases:
                if alias in active_aliases:
                    covered_aliases.append(alias)
                    continue
                if alias in valid_exclusion_reasons:
                    reviewed[alias] = valid_exclusion_reasons[alias]
                    reviewed_aliases[alias] = valid_exclusion_reasons[alias]
                    continue
                missing_hard_targets.append(alias)
                missing_aliases.append(alias)
                failures.append(
                    f"{family}/{alias}: hard-target source alias is not active "
                    "and has no reviewed exclusion."
                )
            hard_target_families[family] = {
                "label": label,
                "package_aliases": aliases,
                "covered_package_aliases": tuple(sorted(covered_aliases)),
                "missing_package_aliases": tuple(sorted(missing_aliases)),
                "reviewed_exclusions": dict(sorted(reviewed_aliases.items())),
            }
        elif role == "validation_only":
            activated = family in active_families or any(
                alias in active_aliases for alias in aliases
            )
            validation_only_families[family] = {
                "label": label,
                "package_aliases": aliases,
                "activated_as_hard_target": activated,
            }
            if family in active_families or any(
                alias in active_aliases for alias in aliases
            ):
                validation_misuse.append(family)
                failures.append(
                    f"{family}: validation-only source family activated as a hard target."
                )
        elif role == "source_gap":
            missing_sources = tuple(
                str(item)
                for item in (
                    _coverage_field(entry, "missing_source_packages", ()) or ()
                )
            )
            source_gaps[family] = missing_sources
            source_gap_families[family] = {
                "label": label,
                "missing_source_packages": missing_sources,
            }

    unused_exclusions = sorted(set(valid_exclusion_reasons) - set(reviewed))
    if unused_exclusions:
        failures.append(
            f"Reviewed exclusions not in coverage contract: {unused_exclusions}."
        )

    covered_hard_targets = sorted(
        alias
        for summary in hard_target_families.values()
        for alias in summary["covered_package_aliases"]
    )
    reviewed_hard_targets = sorted(reviewed)
    validation_family_count = len(validation_only_families)
    source_gap_package_count = sum(len(packages) for packages in source_gaps.values())

    return GateResult(
        name=name,
        passed=not failures,
        failures=tuple(failures),
        details={
            "active_target_aliases": sorted(active_aliases),
            "active_target_families": sorted(active_families),
            "hard_target_families": hard_target_families,
            "covered_hard_targets": covered_hard_targets,
            "missing_hard_targets": sorted(missing_hard_targets),
            "reviewed_exclusions": reviewed,
            "validation_only_families": validation_only_families,
            "validation_only_activated": sorted(validation_misuse),
            "source_gaps": source_gaps,
            "source_gap_families": source_gap_families,
            "coverage_summary": {
                "hard_target": {
                    "families": len(hard_target_families),
                    "package_aliases": (
                        len(covered_hard_targets)
                        + len(missing_hard_targets)
                        + len(reviewed_hard_targets)
                    ),
                    "covered_package_aliases": len(covered_hard_targets),
                    "missing_package_aliases": len(missing_hard_targets),
                    "reviewed_excluded_package_aliases": len(reviewed_hard_targets),
                },
                "validation_only": {
                    "families": validation_family_count,
                    "activated_families": len(validation_misuse),
                },
                "source_gap": {
                    "families": len(source_gaps),
                    "missing_source_packages": source_gap_package_count,
                },
            },
        },
    )


def source_stage_input_coverage_gate(
    required_leaves: Mapping[str, Iterable[str]],
    *,
    declared_outputs: Iterable[str],
    reviewed_exclusions: Mapping[str, str] | None = None,
    name: str = "source_stage_input_coverage",
) -> GateResult:
    """Every provision-critical validation input leaf is produced by a stage.

    A validation config scores a policy provision (an OBBBA reform, a
    tax-expenditure repeal, an SOI baseline level) whose simulated effect is
    driven by one or more *pure-input leaves* — engine variables with no
    formula, whose values must come from a source stage. If a row's critical
    leaf is produced by no stage, the provision is structurally zero on the
    dataset and the row validates as a silent zero until an external benchmark
    exposes it (the ``qualified_tuition_expenses`` / education-credit and
    ``qualified_passenger_vehicle_loan_interest`` / OBBBA auto-loan cases,
    microcosm issues #253 and #252). This gate makes that a build failure.

    It is deliberately keyed on a curated map of the leaves each validation
    concern *critically* depends on, not the full transitive input-leaf closure
    of the row's measure: the closure of a broad measure such as ``income_tax``
    is the whole tax base (hundreds of leaves, most legitimately defaulted), so
    a closure gate would drown the real signal. The curated leaves are the ones
    whose absence zeroes the specific provision. The caller derives
    ``required_leaves`` from the validation configs and the PE-US variable graph
    and is expected to also prove — against the live engine — that each mapped
    leaf really is an input leaf the provision depends on, so the registry
    cannot silently rot (the reverse-direction check the other engine-derived
    guards carry).

    Args:
        required_leaves: Input-leaf name -> the validation row/concern ids that
            structurally require it. A leaf required by several rows lists all
            of them, so a single missing leaf names every affected row.
        declared_outputs: The variable names some source stage produces
            (``source_stages.json`` stage outputs, plus any other packaged
            input-producing surface the caller counts as declared).
        reviewed_exclusions: Leaf -> REASON for leaves allowed to be missing
            (a known, tracked imputation gap). Each needs a non-empty reason.
            An exclusion for a leaf that is now produced is stale and fails the
            gate; an exclusion for a leaf no row requires is dormant and only
            reported (different release lines validate different rows).
        name: Gate name for the manifest (defaults to
            ``"source_stage_input_coverage"``).

    Returns:
        Pass iff every required leaf is either a declared stage output or
        carries a reviewed exclusion, and no exclusion is stale.

    Raises:
        ValueError: If a reviewed exclusion has an empty reason.
        TypeError: If ``reviewed_exclusions`` is not a mapping.
    """
    if not name:
        raise ValueError("source stage input coverage gate name must be non-empty.")
    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)
    declared = {str(output) for output in declared_outputs}
    required = {
        str(leaf): sorted({str(consumer) for consumer in consumers})
        for leaf, consumers in required_leaves.items()
    }

    failures: list[str] = []
    missing: list[str] = []
    missing_consumers: dict[str, list[str]] = {}
    excluded: dict[str, str] = {}
    for leaf in sorted(required):
        if leaf in declared:
            continue
        if leaf in exclusions:
            excluded[leaf] = exclusions[leaf]
            continue
        missing.append(leaf)
        missing_consumers[leaf] = required[leaf]
        consumers = ", ".join(required[leaf])
        failures.append(
            f"{leaf}: required by validation row(s) [{consumers}] but produced "
            "by no source stage; the provision validates as a structural zero. "
            "Impute it (declare it as a source-stage output) or record a "
            "reviewed exclusion with the tracking issue."
        )

    stale = sorted(leaf for leaf in exclusions if leaf in required and leaf in declared)
    if stale:
        failures.append(
            f"Stale reviewed exclusions — the leaf is produced now, remove the "
            f"exclusion: {stale}."
        )
    dormant = sorted(leaf for leaf in exclusions if leaf not in required)

    return GateResult(
        name=name,
        passed=not failures,
        failures=tuple(failures),
        details={
            "required_leaves": len(required),
            "declared_outputs": len(declared),
            "missing": missing,
            "missing_consumers": missing_consumers,
            "reviewed_exclusions": excluded,
            "stale_exclusions": stale,
            "dormant_exclusions": dormant,
        },
    )


def input_column_coverage_gate(
    present_columns: Iterable[str],
    *,
    required_columns: Iterable[str],
    degenerate_columns: Iterable[str] = (),
    no_observed_columns: Iterable[str] = (),
    reviewed_exclusions: Mapping[str, str] | None = None,
    name: str = "input_column_coverage",
    reference_label: str = "eCPS",
) -> GateResult:
    """Every declared-required input column is present AND carries signal.

    This is the release-blocking column-coverage contract of microcosm #368: a
    release must persist every input column the reference eCPS exports, as a
    real dataset key whose values are not all the engine default. It is the
    generalization of ``assert_required_us_release_source_columns`` — which
    guarded five SNAP/ACA/immigration columns — to the full eCPS input surface,
    and it closes the gap the export-mass parity gate leaves open: parity only
    covers the ~35 columns with a weighted-mass anchor, so an input the base
    never imputed (SSI countable-resource assets, tips, overtime, education
    credits, IRA/HSA — microcosm #340/#356/#361/#278) is *absent from the export
    entirely* and every reform binding through it silently scores ~$0 while
    every mass and parity gate still passes.

    A required column fails when it is absent from ``present_columns`` (the
    engine defaults it at simulation time) or listed in ``degenerate_columns``
    (present as a key but with no finite/non-null observations, or every
    observed value equals the engine default, so the export writer's
    default-broadcast makes it indistinguishable from absence). Both are the
    same silent-zero failure and both are refused unless the column carries a
    reviewed exclusion.

    Reviewed exclusions accept a known, tracked gap by name with a reason (and,
    by convention, the tracking issue in the reason). They carry the #286
    "cannot rot" semantics: a reviewed exclusion whose column is now present
    *and* non-degenerate is stale — the data caught up, so the column must be
    promoted to a hard requirement — and fails the gate. An exclusion for a
    column absent from this surface is dormant and only reported (release lines
    persist different subsets). ``required_columns`` and
    ``reviewed_exclusions`` must be disjoint: a column is either a hard
    requirement or a tracked gap, never both.

    Args:
        present_columns: Every input column the export persists as a key.
        required_columns: Columns that must be present and non-degenerate.
        degenerate_columns: The subset of present columns whose every observed
            value equals the engine default or which have no finite/non-null
            observed values (computed by the caller against the engine's
            declared defaults). Columns not present are never here.
        no_observed_columns: The subset of ``degenerate_columns`` with no
            finite/non-null observed values. This preserves the reason in the
            named release-gate finding.
        reviewed_exclusions: Column -> reason for tracked gaps allowed to be
            absent or degenerate. Each needs a non-empty reason; a stale entry
            fails the gate, a dormant entry is only reported.
        name: Gate name for the manifest (defaults to
            ``"input_column_coverage"``).
        reference_label: Human-readable reference dataset label used in failure
            messages. Defaults to ``"eCPS"`` so existing US callers and output
            remain byte-for-byte unchanged.

    Returns:
        Pass iff every required column is present and non-degenerate, no
        required column overlaps the exclusion register, and no exclusion is
        stale.

    Raises:
        ValueError: If a reviewed exclusion has an empty reason, or a column is
            both required and a reviewed exclusion.
        TypeError: If ``reviewed_exclusions`` is not a mapping.
    """
    if not name:
        raise ValueError("input column coverage gate name must be non-empty.")
    if not reference_label:
        raise ValueError("input column coverage reference_label must be non-empty.")
    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)
    present = {str(column) for column in present_columns}
    degenerate = {str(column) for column in degenerate_columns} & present
    no_observed = {str(column) for column in no_observed_columns} & degenerate & present
    required = {str(column) for column in required_columns}

    both = sorted(required & set(exclusions))
    if both:
        raise ValueError(
            "A column cannot be both a hard requirement and a reviewed "
            f"exclusion: {both}."
        )

    failures: list[str] = []
    missing: list[str] = []
    degenerate_required: list[str] = []
    for column in sorted(required):
        if column not in present:
            missing.append(column)
            failures.append(
                f"{column}: required {reference_label} input column is absent "
                "from the "
                "export; the engine defaults it and every reform binding "
                "through it scores ~$0. Impute it (carry it through the base "
                "and selection) or record a reviewed exclusion with the "
                "tracking issue."
            )
        elif column in degenerate:
            degenerate_required.append(column)
            if column in no_observed:
                failures.append(
                    f"{column}: required {reference_label} input column is "
                    "present but has no finite/non-null observed values; the "
                    "column is degenerate and carries no release input signal. "
                    "Impute it or record a reviewed exclusion with the tracking "
                    "issue."
                )
            else:
                failures.append(
                    f"{column}: required {reference_label} input column is "
                    "present but every value equals the engine default; the "
                    "export writer's default-broadcast makes it "
                    "indistinguishable from absence. Impute it or record a "
                    "reviewed exclusion with the tracking issue."
                )

    signal_present = present - degenerate
    stale = sorted(column for column in exclusions if column in signal_present)
    if stale:
        failures.append(
            "Stale reviewed exclusions — the column carries signal now, "
            f"promote it to a hard requirement: {stale}."
        )
    dormant = sorted(column for column in exclusions if column not in present)

    return GateResult(
        name=name,
        passed=not failures,
        failures=tuple(failures),
        details={
            "required_columns": len(required),
            "present_columns": len(present),
            "missing": missing,
            "degenerate_required": degenerate_required,
            "no_observed_required": sorted(no_observed & required),
            "reviewed_exclusions": {
                column: reason
                for column, reason in sorted(exclusions.items())
                if column not in dormant
            },
            "stale_exclusions": stale,
            "dormant_exclusions": dormant,
        },
    )


def parity_gate(
    candidate_nonzero: Mapping[str, float],
    reference_nonzero: Mapping[str, float],
    *,
    known_gaps: Iterable[str] = (),
) -> GateResult:
    """Every layer the reference populates, the candidate populates.

    Args:
        candidate_nonzero: Variable -> share of records with a non-zero
            value in the candidate dataset.
        reference_nonzero: The same for the reference (incumbent) dataset.
            Variables only the candidate carries are ignored (extra layers
            are not a parity failure).
        known_gaps: Variables exempted *by name* — each must be a documented
            decision, and exemptions are recorded in the details. An exemption
            for a layer the candidate now populates is stale and fails the
            gate so the register cannot rot (the ``takes_up_medicaid_if_eligible``
            case: the candidate started producing the layer and the exemption
            silently stopped meaning anything); remove it or re-reason it. An
            exemption for a layer the reference never populates is dormant and
            only reported (different reference vintages populate different
            layers).

    Returns:
        Pass iff no reference-populated variable is candidate-empty and no
        exemption is stale.
    """
    exempt = set(str(name) for name in known_gaps)
    failures = []
    for name, ref_share in sorted(reference_nonzero.items()):
        if ref_share <= 0.0 or name in exempt:
            continue
        cand_share = candidate_nonzero.get(name, 0.0)
        if cand_share <= 0.0:
            failures.append(
                f"{name}: reference populates {ref_share:.1%} of records, "
                "candidate is all-zero (the layer would mask engine "
                "formulas or drop the variable entirely)."
            )
    gap_count = len(failures)
    stale = sorted(name for name in exempt if candidate_nonzero.get(name, 0.0) > 0.0)
    if stale:
        failures.append(
            f"Stale known-gap exemptions — the candidate populates the layer "
            f"now, remove the exemption or re-reason it: {stale}."
        )
    dormant = sorted(
        name
        for name in exempt
        if name not in stale and reference_nonzero.get(name, 0.0) <= 0.0
    )
    populated = sum(1 for share in reference_nonzero.values() if share > 0.0)
    return GateResult(
        name="parity",
        passed=not failures,
        failures=tuple(failures),
        details={
            "reference_populated_layers": populated,
            "gaps": gap_count,
            "exempted": sorted(exempt),
            "stale_exemptions": stale,
            "dormant_exemptions": dormant,
        },
    )


def support_gate(
    values: Mapping[str, np.ndarray],
    donor_ranges: Mapping[str, tuple[float, float]],
    *,
    atol: float = 1e-9,
) -> GateResult:
    """Every imputed value lies inside its donor's realized range.

    Args:
        values: Imputed column -> the candidate's values for it.
        donor_ranges: Column -> ``(min, max)`` realized in the *donor's own*
            data (never a third dataset's range — anchoring to the incumbent
            is exactly the contamination the v3 build removed).
        atol: Absolute slack for float round-trips.

    Returns:
        Pass iff no column escapes its donor support. Columns in ``values``
        without a declared range fail — an imputation without a recorded
        support is unauditable.
    """
    failures = []
    checked = 0
    for name, column in sorted(values.items()):
        if name not in donor_ranges:
            failures.append(
                f"{name}: no donor range declared — record the donor's "
                "realized (min, max) at imputation time."
            )
            continue
        lo, hi = donor_ranges[name]
        arr = np.asarray(column, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        checked += 1
        if finite.size == 0:
            continue
        below, above = float(finite.min()), float(finite.max())
        if below < lo - atol or above > hi + atol:
            failures.append(
                f"{name}: values span [{below:.6g}, {above:.6g}] outside "
                f"donor support [{lo:.6g}, {hi:.6g}]."
            )
    return GateResult(
        name="support",
        passed=not failures,
        failures=tuple(failures),
        details={"columns_checked": checked},
    )


#: The support columns of the long-form area support table, beside
#: ``geography_level`` and ``area_code``. A gate needs only the columns of the
#: floors it declares.
AREA_SUPPORT_ROWS = "nonzero_households"
AREA_SUPPORT_SOURCES = "nonzero_source_households"
AREA_SUPPORT_ESS = "effective_sample_size"
AREA_SUPPORT_STARTING_ESS = "starting_effective_sample_size"
AREA_SUPPORT_COLUMNS = (
    AREA_SUPPORT_ROWS,
    AREA_SUPPORT_SOURCES,
    AREA_SUPPORT_ESS,
    AREA_SUPPORT_STARTING_ESS,
)


def checked_area_support_floors(
    minimum_rows: int | None,
    minimum_effective_sample_size: float | None,
    minimum_distinct_sources: int | None,
    minimum_effective_sample_size_ratio: float | None = None,
) -> None:
    """Refuse a floor that is not a valid declaration (``None`` is unchecked)."""

    if minimum_rows is not None and (
        isinstance(minimum_rows, bool)
        or not isinstance(minimum_rows, int)
        or minimum_rows < 1
    ):
        raise ValueError("minimum_rows must be a positive integer.")
    if minimum_distinct_sources is not None and (
        isinstance(minimum_distinct_sources, bool)
        or not isinstance(minimum_distinct_sources, int)
        or minimum_distinct_sources < 1
    ):
        raise ValueError("minimum_distinct_sources must be a positive integer.")
    if minimum_effective_sample_size is not None and (
        isinstance(minimum_effective_sample_size, bool)
        or not math.isfinite(float(minimum_effective_sample_size))
        or minimum_effective_sample_size <= 0
    ):
        raise ValueError("minimum_effective_sample_size must be positive and finite.")
    if minimum_effective_sample_size_ratio is not None and (
        isinstance(minimum_effective_sample_size_ratio, bool)
        or not math.isfinite(float(minimum_effective_sample_size_ratio))
        or not 0.0 < minimum_effective_sample_size_ratio <= 1.0
    ):
        raise ValueError("minimum_effective_sample_size_ratio must be in (0, 1].")


def area_support_required_columns(
    minimum_rows: int | None,
    minimum_effective_sample_size: float | None,
    minimum_distinct_sources: int | None,
    minimum_effective_sample_size_ratio: float | None = None,
) -> list[str]:
    """The table columns the declared floors read."""

    columns = ["geography_level", "area_code"]
    if minimum_rows is not None:
        columns.append(AREA_SUPPORT_ROWS)
    if minimum_distinct_sources is not None:
        columns.append(AREA_SUPPORT_SOURCES)
    if (
        minimum_effective_sample_size is not None
        or minimum_effective_sample_size_ratio is not None
    ):
        columns.append(AREA_SUPPORT_ESS)
    if minimum_effective_sample_size_ratio is not None:
        columns.append(AREA_SUPPORT_STARTING_ESS)
    return columns


def area_support_shortfalls(
    rows: float,
    effective_sample_size: float,
    sources: float,
    *,
    minimum_rows: int | None,
    minimum_effective_sample_size: float | None,
    minimum_distinct_sources: int | None,
    starting_effective_sample_size: float | None = None,
    minimum_effective_sample_size_ratio: float | None = None,
) -> list[str]:
    """The support floors one area misses, worded as :func:`area_support_gate` reports them.

    Each shortfall states the area's measured value beside the floor: the
    release ships per-area support figures since María's ruling of
    2026-10-26, which dropped their withholding (microcosm#1301).

    A floor that is ``None`` is not declared and not checked. The relative
    floor (microcosm#1729) is missed when the ESS is below
    ``minimum_effective_sample_size_ratio`` times the area's starting ESS. The
    test multiplies, so an area whose starting ESS is zero never misses it.
    """

    shortfalls = []
    if minimum_rows is not None and rows < minimum_rows:
        shortfalls.append(f"rows {int(rows)} < {minimum_rows}")
    if (
        minimum_effective_sample_size is not None
        and effective_sample_size < minimum_effective_sample_size
    ):
        shortfalls.append(
            "ESS "
            f"{float(effective_sample_size):.6g} < "
            f"{float(minimum_effective_sample_size):.6g}"
        )
    if minimum_distinct_sources is not None and sources < minimum_distinct_sources:
        shortfalls.append(
            f"distinct sources {int(sources)} < {minimum_distinct_sources}"
        )
    if (
        minimum_effective_sample_size_ratio is not None
        and effective_sample_size
        < minimum_effective_sample_size_ratio * starting_effective_sample_size
    ):
        shortfalls.append(
            "ESS "
            f"{float(effective_sample_size):.6g} < "
            f"{float(minimum_effective_sample_size_ratio):.6g} x starting ESS "
            f"{float(starting_effective_sample_size):.6g}"
        )
    return shortfalls


def _area_shortfalls(row, floors: Mapping[str, object]) -> list[str]:
    """One table row's shortfalls under ``floors`` (undeclared columns unread)."""

    return area_support_shortfalls(
        getattr(row, AREA_SUPPORT_ROWS, 0),
        getattr(row, AREA_SUPPORT_ESS, 0.0),
        getattr(row, AREA_SUPPORT_SOURCES, 0),
        starting_effective_sample_size=getattr(row, AREA_SUPPORT_STARTING_ESS, None),
        **floors,
    )


def area_support_below_floor(
    area_support: pd.DataFrame,
    *,
    minimum_rows: int | None,
    minimum_effective_sample_size: float | None,
    minimum_distinct_sources: int | None,
    minimum_effective_sample_size_ratio: float | None = None,
) -> pd.Series:
    """Whether each area of a support table misses any floor, by the gate's rule.

    A reviewed exclusion does not lift the flag: an excluded area is still
    below the floor, which is what a consumer of the area's estimates needs.
    """

    floors = {
        "minimum_rows": minimum_rows,
        "minimum_effective_sample_size": minimum_effective_sample_size,
        "minimum_distinct_sources": minimum_distinct_sources,
        "minimum_effective_sample_size_ratio": minimum_effective_sample_size_ratio,
    }
    missing_columns = sorted(
        set(area_support_required_columns(**floors)) - set(area_support.columns)
    )
    if missing_columns:
        raise ValueError(
            f"area_support is missing required column(s): {missing_columns}."
        )
    return pd.Series(
        [
            bool(_area_shortfalls(row, floors))
            for row in area_support.itertuples(index=False)
        ],
        index=area_support.index,
        dtype=bool,
    )


def area_support_gate(
    area_support: pd.DataFrame,
    *,
    area_roster: Mapping[str, Iterable[str]],
    geography_levels: Iterable[str],
    minimum_rows: int | None = None,
    minimum_effective_sample_size: float | None = None,
    minimum_distinct_sources: int | None = None,
    minimum_effective_sample_size_ratio: float | None = None,
    reviewed_exclusions: Mapping[str, Mapping[str, object]] | None = None,
) -> GateResult:
    """Require adequate positive-weight support in every declared local area.

    ``area_support`` is the long-form candidate receipt.  The independently
    declared ``area_roster`` is load-bearing: a missing weak area cannot make
    the gate look better by disappearing from the evidence table.

    A failure and a reviewed exclusion state the area's measured support
    beside the floors it misses, and each geography level reports how many
    areas were checked and sit below a floor, and its minima (María's ruling
    of 2026-10-26 dropped the withholding of microcosm#1301).

    Each floor is a country's declaration, and ``None`` leaves it unchecked
    (microcosm#1729). The table needs only the columns of the declared
    floors.

    - ``minimum_rows``, ``minimum_effective_sample_size`` and
      ``minimum_distinct_sources`` are absolute floors. With these three and
      no relative floor, the result is the one this gate always gave.
    - ``minimum_effective_sample_size_ratio`` (in ``(0, 1]``) fails an area
      whose ESS is below that share of its
      ``starting_effective_sample_size``: the rule microcosm#1078 adopted. A
      gate that declares it also reports, for each level, how many areas are
      below it and the smallest ratio.

    The result reports. Whether a failure blocks a release is the caller's
    declaration, not this function's.
    """

    levels = tuple(str(level) for level in geography_levels)
    if not levels or len(set(levels)) != len(levels):
        raise ValueError("geography_levels must be non-empty and unique.")
    checked_area_support_floors(
        minimum_rows,
        minimum_effective_sample_size,
        minimum_distinct_sources,
        minimum_effective_sample_size_ratio,
    )
    ratio_floor = (
        None
        if minimum_effective_sample_size_ratio is None
        else float(minimum_effective_sample_size_ratio)
    )
    floors = {
        "minimum_rows": minimum_rows,
        "minimum_effective_sample_size": (
            None
            if minimum_effective_sample_size is None
            else float(minimum_effective_sample_size)
        ),
        "minimum_distinct_sources": minimum_distinct_sources,
        "minimum_effective_sample_size_ratio": ratio_floor,
    }
    if not isinstance(area_support, pd.DataFrame):
        raise TypeError("area_support must be a pandas DataFrame.")
    required_columns = area_support_required_columns(
        minimum_rows,
        minimum_effective_sample_size,
        minimum_distinct_sources,
        minimum_effective_sample_size_ratio,
    )
    missing_columns = sorted(set(required_columns) - set(area_support.columns))
    if missing_columns:
        raise ValueError(
            f"area_support is missing required column(s): {missing_columns}."
        )
    unexpected_levels = sorted(
        set(area_support["geography_level"].astype(str)) - set(levels)
    )
    if unexpected_levels:
        raise ValueError(
            "area_support contains geography level(s) outside the declared "
            f"scope: {unexpected_levels}."
        )

    rows = area_support.copy()
    rows["geography_level"] = rows["geography_level"].astype(str)
    rows["area_code"] = rows["area_code"].astype(str)
    duplicate_mask = rows.duplicated(["geography_level", "area_code"], keep=False)
    if duplicate_mask.any():
        duplicates = sorted(
            {
                f"{row.geography_level}/{row.area_code}"
                for row in rows.loc[
                    duplicate_mask, ["geography_level", "area_code"]
                ].itertuples(index=False)
            }
        )
        raise ValueError(f"area_support contains duplicate area rows: {duplicates}.")

    expected_pairs: set[tuple[str, str]] = set()
    for level in levels:
        if level not in area_roster:
            raise ValueError(f"area_roster is missing geography level {level!r}.")
        codes = tuple(str(code) for code in area_roster[level])
        if not codes or len(set(codes)) != len(codes):
            raise ValueError(f"area_roster[{level!r}] must be non-empty and unique.")
        expected_pairs.update((level, code) for code in codes)
    actual_pairs = set(zip(rows["geography_level"], rows["area_code"], strict=True))
    missing_areas = sorted(expected_pairs - actual_pairs)
    extra_areas = sorted(actual_pairs - expected_pairs)
    if missing_areas or extra_areas:
        raise ValueError(
            "area_support must exactly cover the declared roster; "
            f"missing={missing_areas[:10]}, extra={extra_areas[:10]}."
        )

    numeric_columns = [
        column for column in required_columns if column in AREA_SUPPORT_COLUMNS
    ]
    values = rows.loc[:, numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("area_support contains invalid support values.")

    exclusions = {} if reviewed_exclusions is None else dict(reviewed_exclusions)
    failures: list[str] = []
    used_exclusions: dict[str, dict[str, object]] = {}
    stale_exclusions: list[str] = []
    below_floor = dict.fromkeys(levels, 0)
    below_ratio = dict.fromkeys(levels, 0)
    for row in rows.sort_values(["geography_level", "area_code"]).itertuples(
        index=False
    ):
        key = f"{row.geography_level}/{row.area_code}"
        shortfalls = _area_shortfalls(row, floors)
        if shortfalls:
            below_floor[row.geography_level] += 1
        if ratio_floor is not None and getattr(
            row, AREA_SUPPORT_ESS
        ) < ratio_floor * getattr(row, AREA_SUPPORT_STARTING_ESS):
            below_ratio[row.geography_level] += 1
        record = exclusions.get(key)
        if record is not None and shortfalls:
            used: dict[str, object] = {"shortfalls": shortfalls}
            if AREA_SUPPORT_ROWS in rows.columns:
                used["rows"] = int(getattr(row, AREA_SUPPORT_ROWS))
            if AREA_SUPPORT_ESS in rows.columns:
                used["ess"] = float(getattr(row, AREA_SUPPORT_ESS))
            if AREA_SUPPORT_SOURCES in rows.columns:
                used["sources"] = int(getattr(row, AREA_SUPPORT_SOURCES))
            used["record"] = dict(record)
            used_exclusions[key] = used
        elif record is not None:
            stale_exclusions.append(key)
            failures.append(
                f"{key}: reviewed exclusion is stale; every support floor is met, "
                "so retire the exclusion."
            )
        elif shortfalls:
            failures.append(f"{key}: " + ", ".join(shortfalls))

    known_keys = {f"{level}/{code}" for level, code in expected_pairs}
    unknown_exclusions = sorted(set(exclusions) - known_keys)
    failures.extend(
        f"{key}: reviewed exclusion is unknown to the area roster."
        for key in unknown_exclusions
    )

    by_level: dict[str, dict[str, object]] = {}
    for level in levels:
        level_rows = rows.loc[rows["geography_level"] == level]
        summary: dict[str, object] = {
            "areas_checked": int(len(level_rows)),
            "areas_below_floor": below_floor[level],
        }
        if AREA_SUPPORT_ROWS in level_rows.columns:
            summary["minimum_rows"] = int(level_rows[AREA_SUPPORT_ROWS].min())
        if AREA_SUPPORT_ESS in level_rows.columns:
            summary["minimum_effective_sample_size"] = float(
                level_rows[AREA_SUPPORT_ESS].min()
            )
        if AREA_SUPPORT_SOURCES in level_rows.columns:
            summary["minimum_distinct_sources"] = int(
                level_rows[AREA_SUPPORT_SOURCES].min()
            )
        if ratio_floor is not None:
            ess = level_rows[AREA_SUPPORT_ESS].to_numpy(dtype=np.float64)
            starting = level_rows[AREA_SUPPORT_STARTING_ESS].to_numpy(dtype=np.float64)
            rated = starting > 0
            # A ratio too large for a float is infinite, as plain division gives.
            with np.errstate(over="ignore"):
                ratios = ess[rated] / starting[rated]
            summary["areas_below_effective_sample_size_ratio"] = below_ratio[level]
            summary["minimum_effective_sample_size_ratio"] = (
                float(ratios.min()) if rated.any() else None
            )
        by_level[level] = summary
    # A gate that declares no relative floor reports the three absolute
    # floors alone, as it always has.
    declared_floors = {
        key: value
        for key, value in floors.items()
        if key != "minimum_effective_sample_size_ratio" or value is not None
    }
    return GateResult(
        name="area_support",
        passed=not failures,
        failures=tuple(failures),
        details={
            "floors": declared_floors,
            "by_geography_level": by_level,
            "areas_checked": len(expected_pairs),
            "areas_failed": len(failures),
            "reviewed_exclusions": used_exclusions,
            "excluded_area_count": len(used_exclusions),
            "stale_exclusions": stale_exclusions,
            "unknown_exclusions": unknown_exclusions,
        },
    )


def aggregate_admin_gate(
    aggregates: Mapping[str, float],
    anchors: Iterable[TargetSpec],
    *,
    default_rtol: float = 0.5,
) -> GateResult:
    """Weighted aggregates against administrative anchors, signs checked.

    The permanent STCG/investment-interest catcher: every anchor is a
    registry :class:`~microcosm.calibrate.registry.TargetSpec` (value +
    citation), and the candidate's weighted aggregate must (1) carry the
    anchor's sign and (2) land within a relative tolerance of it.

    Args:
        aggregates: Anchor name -> the candidate's weighted aggregate.
        anchors: Registry specs to check against. A spec whose name is
            missing from ``aggregates`` fails — if a build declares an
            anchor, it must measure it.
        default_rtol: Relative tolerance when a spec declares no tolerance.
            Deliberately loose by default: this gate catches order-of-
            magnitude and sign disasters, not calibration slack.

    Returns:
        Pass iff every anchor is measured, sign-consistent, and within
        tolerance.
    """
    failures = []
    checked = 0
    for spec in anchors:
        if spec.name not in aggregates:
            failures.append(
                f"{spec.name}: declared as an admin anchor but the build "
                "did not measure it."
            )
            continue
        achieved = float(aggregates[spec.name])
        checked += 1
        if (
            spec.value != 0
            and achieved != 0
            and (np.sign(achieved) != np.sign(spec.value))
        ):
            failures.append(
                f"{spec.name}: sign flip — achieved {achieved:.4g} vs "
                f"admin {spec.value:.4g} ({spec.source})."
            )
            continue
        scale = max(abs(spec.value), 1.0)
        rtol = spec.tolerance / scale if spec.tolerance is not None else default_rtol
        miss = abs(achieved - spec.value) / scale
        if miss > rtol:
            failures.append(
                f"{spec.name}: achieved {achieved:.4g} vs admin "
                f"{spec.value:.4g} — relative miss {miss:.2f} exceeds "
                f"{rtol:.2f} ({spec.source})."
            )
    return GateResult(
        name="aggregate_vs_admin",
        passed=not failures,
        failures=tuple(failures),
        details={"anchors_checked": checked},
    )


def per_family_fit_gate(
    target_names: Iterable[str],
    relative_errors: Iterable[float],
    *,
    within: float = 0.10,
    min_family_share: float = 0.5,
    hard_within: float | None = 0.25,
    min_hard_family_share: float = 0.5,
    min_family_size: int = 5,
) -> GateResult:
    """Calibration fit per source family: no family hides in the average.

    Args:
        target_names: Compiled target names (``"family/..."`` prefixes; an
            unprefixed name lands in family ``"unspecified"``).
        relative_errors: Per-target relative errors, aligned to the names.
        within: Diagnostic hit threshold (default: within 10%). This is
            reported, but is not itself a hard release threshold.
        min_family_share: Diagnostic floor for the within-threshold share.
        hard_within: Wider hit threshold used for hard failures. Set to
            ``None`` to make this gate report-only.
        min_hard_family_share: Minimum hard-within-threshold share each family
            must reach when ``hard_within`` is set.
        min_family_size: Families smaller than this are reported but not
            gated (a 2-target family's share is too noisy to gate on).

    Returns:
        Pass iff every family of at least ``min_family_size`` targets hits
        ``min_hard_family_share`` at ``hard_within``. Details carry the
        diagnostic and hard-fit shares either way.
    """
    names = list(target_names)
    errors = list(relative_errors)
    if len(names) != len(errors):
        raise ValueError(
            f"target_names and relative_errors must align: {len(names)} "
            f"names vs {len(errors)} errors."
        )
    by_family: dict[str, list[float]] = {}
    for name, error in zip(names, errors, strict=True):
        family = name.split("/", 1)[0] if "/" in name else "unspecified"
        by_family.setdefault(family, []).append(abs(float(error)))
    shares = {
        family: float(np.mean([e <= within for e in errs]))
        for family, errs in sorted(by_family.items())
    }
    hard_shares = (
        {
            family: float(np.mean([e <= hard_within for e in errs]))
            for family, errs in sorted(by_family.items())
        }
        if hard_within is not None
        else {}
    )
    failures = (
        [
            f"{family}: only {share:.1%} of {len(by_family[family])} targets "
            f"within broad {hard_within:.0%} fit "
            f"(floor {min_hard_family_share:.0%})."
            for family, share in hard_shares.items()
            if len(by_family[family]) >= min_family_size
            and share < min_hard_family_share
        ]
        if hard_within is not None
        else []
    )
    return GateResult(
        name="per_family_fit",
        passed=not failures,
        failures=tuple(failures),
        details={
            "within": within,
            "min_family_share": min_family_share,
            "hard_within": hard_within,
            "min_hard_family_share": min_hard_family_share,
            "family_within_shares": shares,
            "family_hard_within_shares": hard_shares,
            "family_sizes": {f: len(e) for f, e in sorted(by_family.items())},
        },
    )


def weights_audit_gate(
    fit_records: Iterable[FitWeightRecord],
    *,
    allowed_unweighted: Mapping[str, str] | None = None,
) -> GateResult:
    """Audit every production fit's resolved weight kind; block silent unweighting.

    microcosm-fit already makes an unweighted fit impossible to request without
    writing ``weights="none"`` and meaning it (``microcosm.fit.model``). This gate
    is the *build-level* enforcement of that guarantee: each production fit
    records its resolved weight kind (:class:`FitWeightRecord`), the audit writes
    those kinds into the release manifest, and the release **fails** if any fit
    resolved unweighted (``"none"``) without an explicit ``allowed_unweighted``
    entry stating why. It is the guard the old microplex spec engine lacked (the
    microplex-us#263 regression class, and the $201T-scale landmine of the legacy
    stack): a fit that silently drops its weights ships a broken donor while its
    own on-surface residuals look perfect.

    The motivation is measured (issue #300): on an informative donor design the
    identical estimator fit unweighted is 6x worse on net-worth Wasserstein-1 and
    inflates the imputed q99 by ~2x; on a weakly-informative design weighting is
    free. A build cannot know a donor's regime in advance, so weighted fitting is
    structural — and the rare, deliberate unweighted fit is a reviewed exception,
    named with a reason, never a default.

    Args:
        fit_records: One :class:`FitWeightRecord` per production fit. Fit names
            must be unique; a repeated name is refused (two fits recorded under
            one name would let one mask the other's kind).
        allowed_unweighted: Fit name -> REASON for fits allowed to resolve
            unweighted. Every entry needs a non-empty reason (an undocumented
            allow entry is just a silent unweighted fit with extra steps).
            Entries not consumed by an actually-unweighted fit — because the fit
            is absent or now resolves weighted — are reported in the details as
            unused so the register cannot rot.

    Returns:
        Pass iff no fit resolved ``"none"`` without a matching
        ``allowed_unweighted`` entry. The details carry every fit's resolved
        kind (the manifest surface), the live unweighted fits, the honored
        allow entries, and any unused ones.

    Raises:
        TypeError: If ``allowed_unweighted`` is not a mapping.
        ValueError: If a fit name is empty or duplicated, a record carries an
            unknown weight kind (raised at :class:`FitWeightRecord` construction),
            or an allow entry has an empty reason.
    """
    allowed = _reviewed_exclusion_reasons(allowed_unweighted)

    records = list(fit_records)
    resolved_kinds: dict[str, str] = {}
    for record in records:
        if record.fit_name in resolved_kinds:
            raise ValueError(
                f"Duplicate fit name {record.fit_name!r} in the weights audit; "
                "each production fit must record its resolved weight kind under "
                "a unique name."
            )
        resolved_kinds[record.fit_name] = record.weight_kind

    unweighted_fits: list[str] = []
    allowed_used: dict[str, str] = {}
    failures: list[str] = []
    for fit_name in sorted(resolved_kinds):
        if resolved_kinds[fit_name] != UNWEIGHTED_KIND:
            continue
        if fit_name in allowed:
            allowed_used[fit_name] = allowed[fit_name]
            continue
        unweighted_fits.append(fit_name)
        failures.append(
            f"{fit_name}: fit resolved unweighted ({UNWEIGHTED_KIND!r}) with no "
            "allowed-unweighted entry. A microcosm fit is weighted by "
            "construction; fit it weighted, or record why unweighted is correct "
            "in the allowlist."
        )

    unused_allowed = sorted(set(allowed) - set(allowed_used))
    return GateResult(
        name="weights_audit",
        passed=not failures,
        failures=tuple(failures),
        details={
            "fits_checked": len(resolved_kinds),
            "resolved_weight_kinds": dict(sorted(resolved_kinds.items())),
            "unweighted_fits": unweighted_fits,
            "allowed_unweighted": dict(sorted(allowed_used.items())),
            "unused_allowed_unweighted": unused_allowed,
        },
    )


@dataclass(frozen=True)
class TargetFitRequirement:
    """One within-tolerance-blocking requirement over calibrated target rows.

    The exact-name critical-target registers (the release tool's
    ``US_CRITICAL_TARGET_FIT_REQUIREMENTS``, the release contract's
    ``_US_CRITICAL_TARGET_FIT_REQUIREMENTS``) can only block rows someone
    enumerated in advance. microcosm#462 is what slips through: the live Build M
    release shipped ``irs_soi.ty2023.table_1_4.all.capital_gain_distributions_
    amount@2024`` at +634.8% relative error — recorded in its own diagnostics —
    because no register named that row. A fit requirement names a row *class*
    (e.g. every national SOI Pub 1304 Table 1.4 dollar row) so new rows in the
    class are blocking the day the feed adds them.

    Selector semantics differ deliberately from
    :class:`TargetCoverageRequirement`: selectors here are **conjunctive across
    fields** and disjunctive within a field. A row matches when, for every
    non-empty selector field, it satisfies at least one entry of that field.
    Coverage requirements ask "is at least one of these concepts present?"
    (any-of); fit requirements ask "does every row shaped like this fit?" —
    which needs name-shape ANDs (prefix ``irs_soi.`` AND substring
    ``.table_1_4.`` AND suffix ``_amount@2024``).

    Attributes:
        requirement_id: Stable id for the requirement (manifest key).
        label: Human-readable class label used in failure lines.
        max_abs_relative_error: The blocking tolerance: every matched row's
            ``|relative_error|`` must be at or below this. Must be finite and
            positive.
        accepted_names: Exact row names that match.
        accepted_name_prefixes: Row-name prefixes (``str.startswith``).
        accepted_name_substrings: Row-name substrings (case-sensitive).
        accepted_name_suffixes: Row-name suffixes (``str.endswith``).
        rejected_names: Exact row names that never match, whatever the
            accepted selectors say. Each moves a row to another requirement
            with a bound of its own: :func:`target_fit_gate` fails a rejected
            row of the surface that no requirement of the gate holds.
        min_matches: Minimum rows the surface must contain for the requirement
            (default 1). A pattern that matches nothing is vacuous — a renamed
            table or a dropped feed family must fail loudly, not gate nothing.
        notes: Free-text rationale recorded alongside the requirement.
    """

    requirement_id: str
    label: str
    max_abs_relative_error: float
    accepted_names: tuple[str, ...] = ()
    accepted_name_prefixes: tuple[str, ...] = ()
    accepted_name_substrings: tuple[str, ...] = ()
    accepted_name_suffixes: tuple[str, ...] = ()
    rejected_names: tuple[str, ...] = ()
    min_matches: int = 1
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.requirement_id:
            raise ValueError("TargetFitRequirement.requirement_id is required.")
        if not self.label:
            raise ValueError(
                f"TargetFitRequirement {self.requirement_id!r}: label is required."
            )
        max_abs = float(self.max_abs_relative_error)
        if not np.isfinite(max_abs) or max_abs <= 0.0:
            raise ValueError(
                f"TargetFitRequirement {self.requirement_id!r}: "
                "max_abs_relative_error must be finite and positive, got "
                f"{self.max_abs_relative_error!r}."
            )
        if self.min_matches < 1:
            raise ValueError(
                f"TargetFitRequirement {self.requirement_id!r}: "
                "min_matches must be at least 1."
            )
        if not (
            self.accepted_names
            or self.accepted_name_prefixes
            or self.accepted_name_substrings
            or self.accepted_name_suffixes
        ):
            raise ValueError(
                f"TargetFitRequirement {self.requirement_id!r}: at least one "
                "accepted selector is required."
            )


def _matches_target_fit_requirement(
    name: str, requirement: TargetFitRequirement
) -> bool:
    if name in requirement.rejected_names:
        return False
    if requirement.accepted_names and name not in requirement.accepted_names:
        return False
    if requirement.accepted_name_prefixes and not any(
        name.startswith(prefix) for prefix in requirement.accepted_name_prefixes
    ):
        return False
    if requirement.accepted_name_substrings and not any(
        substring in name for substring in requirement.accepted_name_substrings
    ):
        return False
    if requirement.accepted_name_suffixes and not any(
        name.endswith(suffix) for suffix in requirement.accepted_name_suffixes
    ):
        return False
    return True


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return value


def target_fit_gate(
    target_rows: Iterable[object],
    requirements: Iterable[TargetFitRequirement],
    *,
    reviewed_exclusions: Mapping[str, str] | None = None,
    name: str = "target_fit",
) -> GateResult:
    """Every target row in a named class fits within its blocking tolerance.

    The microcosm#462 catcher, generalized: the Build M live release recorded a
    +634.8% relative error on a national SOI Pub 1304 Table 1.4 dollar target
    (and −25.6% on the table's net-capital-gains line) inside its own
    ``calibration_diagnostics.json`` and still certified, because dollar-target
    tolerance blocking existed only for individually enumerated rows. This gate
    takes the calibration's own per-target rows and a set of
    :class:`TargetFitRequirement` row classes, recomputes each matched row's
    relative error from ``target`` and ``final_estimate`` (never trusting a
    recorded ``relative_error`` it can't reproduce), and fails the release when
    any matched row's ``|relative_error|`` exceeds its class tolerance.

    Args:
        target_rows: Per-target diagnostics rows. Each row may be a mapping or
            an attribute object (both the calibrate ``TargetDiagnostic`` shape
            and the published ``calibration_diagnostics.json`` row shape work)
            carrying ``name``, ``target``, ``final_estimate``, and a numeric
            recorded ``relative_error`` that is cross-checked for staleness.
        requirements: The row classes to block on.
        reviewed_exclusions: Row name -> REASON for rows allowed to breach
            their class tolerance (an adjudicated, tracked defect). An entry
            for a row that no requirement matches, or for a row now within
            tolerance everywhere it matches, is rot and fails the gate.
        name: Gate name for the manifest (defaults to ``"target_fit"``).

    Returns:
        Pass iff every requirement matches at least ``min_matches`` rows and
        every matched, non-excluded row is within its class tolerance, with no
        stale or dangling exclusions.

    Raises:
        ValueError: If a reviewed exclusion has an empty reason.
        TypeError: If ``reviewed_exclusions`` is not a mapping.
    """
    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)
    requirements = tuple(requirements)

    rows: dict[str, object] = {}
    failures: list[str] = []
    n_rows = 0
    for row in target_rows:
        n_rows += 1
        row_name = str(_coverage_field(row, "name", "") or "")
        if not row_name:
            continue
        if row_name in rows:
            failures.append(
                f"{row_name}: duplicate target row in the fit surface; "
                "two rows under one name would let one mask the other's fit."
            )
            continue
        rows[row_name] = row

    matches_by_requirement: dict[str, list[str]] = {}
    matched_names: set[str] = set()
    for requirement in requirements:
        matches = sorted(
            row_name
            for row_name in rows
            if _matches_target_fit_requirement(row_name, requirement)
        )
        matches_by_requirement[requirement.requirement_id] = matches
        matched_names.update(matches)
        if len(matches) < requirement.min_matches:
            failures.append(
                f"{requirement.requirement_id}: target surface has "
                f"{len(matches)} match(es), needs {requirement.min_matches} "
                f"for {requirement.label} — a fit requirement that matches "
                "nothing gates nothing."
            )
    # A rejection moves a row to another bound; it never takes the row out of
    # the gate.
    for requirement in requirements:
        for row_name in sorted(set(requirement.rejected_names) - matched_names):
            if row_name in rows:
                failures.append(
                    f"{row_name}: {requirement.requirement_id} rejects the row "
                    "and no other fit requirement of the gate holds it."
                )

    # Row-level auditability, computed once per matched row: the relative
    # error is recomputed from target and final_estimate (the same convention
    # both critical-target registers use: a zero target compares the absolute
    # difference), and a recorded relative_error that disagrees is stale.
    relative_errors: dict[str, float] = {}
    for row_name in sorted(matched_names):
        row = rows[row_name]
        recorded = _coverage_field(row, "relative_error", None)
        if recorded is None:
            failures.append(
                f"{row_name}: missing recorded relative_error; "
                "the publish contract requires a numeric value."
            )
        target_value = _finite_number(_coverage_field(row, "target", None))
        final_estimate = _finite_number(_coverage_field(row, "final_estimate", None))
        if target_value is None or final_estimate is None:
            raw_target = _coverage_field(row, "target", None)
            raw_final = _coverage_field(row, "final_estimate", None)
            kind = (
                "non-finite"
                if isinstance(raw_target, int | float)
                and isinstance(raw_final, int | float)
                and not isinstance(raw_target, bool)
                and not isinstance(raw_final, bool)
                else "non-numeric"
            )
            failures.append(
                f"{row_name}: {kind} target/final_estimate "
                f"(target={raw_target!r}, final_estimate={raw_final!r}); "
                "an unauditable row cannot certify."
            )
            continue
        if target_value == 0.0:
            computed = final_estimate - target_value
        else:
            computed = (final_estimate - target_value) / target_value
        relative_errors[row_name] = float(computed)
        if recorded is not None:
            recorded_number = _finite_number(recorded)
            if recorded_number is None:
                failures.append(
                    f"{row_name}: non-numeric recorded relative_error {recorded!r}."
                )
            # math.isclose with the publish contract's exact arguments — NOT
            # np.isclose, whose additive rtol+atol formula admits recorded
            # values (delta ~1.05e-9 at |computed|=0.1) the publisher rejects.
            elif not math.isclose(
                recorded_number, computed, rel_tol=1e-9, abs_tol=1e-9
            ):
                failures.append(
                    f"{row_name}: stale relative_error {recorded_number!r}; "
                    f"computed {computed:.6g} from target and final_estimate."
                )

    breached_exclusions: dict[str, str] = {}
    for requirement in requirements:
        max_abs = float(requirement.max_abs_relative_error)
        for row_name in matches_by_requirement[requirement.requirement_id]:
            if row_name not in relative_errors:
                continue
            error = relative_errors[row_name]
            if abs(error) <= max_abs:
                continue
            if row_name in exclusions:
                breached_exclusions[row_name] = exclusions[row_name]
                continue
            row = rows[row_name]
            failures.append(
                f"{row_name}: relative_error={error:.6g} exceeds "
                f"{max_abs:.6g} for {requirement.label} "
                f"({requirement.requirement_id}); "
                f"target={_coverage_field(row, 'target', None)!r}, "
                f"final_estimate={_coverage_field(row, 'final_estimate', None)!r}."
            )

    unmatched_exclusions = sorted(set(exclusions) - matched_names)
    if unmatched_exclusions:
        failures.append(
            f"Reviewed exclusions not matched by any fit requirement: "
            f"{unmatched_exclusions}."
        )
    stale_exclusions = sorted(
        row_name
        for row_name in exclusions
        if row_name in matched_names and row_name not in breached_exclusions
    )
    if stale_exclusions:
        failures.append(
            f"Stale reviewed exclusions — the row fits its tolerance now, "
            f"remove the exclusion: {stale_exclusions}."
        )

    worst = sorted(
        relative_errors,
        key=lambda row_name: abs(relative_errors[row_name]),
        reverse=True,
    )
    return GateResult(
        name=name,
        passed=not failures,
        failures=tuple(failures),
        details={
            "rows_checked": n_rows,
            "requirements_checked": len(requirements),
            "matches_by_requirement": matches_by_requirement,
            "relative_errors": relative_errors,
            "worst_offenders": worst[:10],
            "reviewed_exclusions": breached_exclusions,
            "stale_exclusions": stale_exclusions,
            "unmatched_exclusions": unmatched_exclusions,
        },
    )


def tail_concentration_gate(
    column_values: Mapping[str, Iterable[float]],
    column_weights: Mapping[str, Iterable[float]],
    *,
    top_k: int = 100,
    max_top_share: float = 0.75,
    min_nonzero_records: int = 500,
    reviewed_exclusions: Mapping[str, str] | None = None,
) -> GateResult:
    """No sparse imputed dollar column hides its mass in a handful of records.

    The microcosm#462 signature: the Build M ``puf_tax_detail`` weighted-QRF
    stage broadcast a donor-tail point mass (a repeated $594,484 ceiling
    value) onto ``non_sch_d_capital_gains``, so 100 of the 2,295 weighted
    carrier records carried 89% of the shipped $74.6B — 7.3x the SOI dollar
    target — while the paired returns-count target was hit exactly. Support
    clipping cannot catch this (every draw is inside the donor's realized
    range) and count targets cannot either (the number of carriers is
    correct); the tell is weighted-mass concentration. This gate computes, for
    each column, the share of total weighted absolute mass (``|value| *
    weight``) carried by the ``top_k`` records and fails when that share
    exceeds ``max_top_share``.

    Calibrated to the incident: with the defaults, the Build M column fails at
    89% >> 75%, while every plausibly heavy-tailed sparse dollar column keeps
    top-100-of-500+ carriers well below the threshold; a genuinely
    concentrated column belongs behind a reviewed exclusion, not a silent
    pass.

    Args:
        column_values: Column -> per-record values (a sparse QRF-imputed
            dollar variable's export column). Signed columns are checked on
            absolute mass.
        column_weights: Column -> per-record weights, aligned with the
            column's values. Every checked column must have weights — an
            unweighted concentration check would miss weight-driven mass.
        top_k: How many top weighted records form the tail (default 100, the
            #462 measurement).
        max_top_share: Blocking share threshold in (0, 1) (default 0.75).
        min_nonzero_records: Columns with fewer weighted carriers (records
            with non-zero mass) are reported as thin and not checked — with
            ``top_k`` a material fraction of the carriers, a high share is
            arithmetic, not evidence. Must exceed ``top_k``.
        reviewed_exclusions: Column -> REASON for columns allowed to stay
            concentrated (a documented, tracked defect or a genuinely
            concentrated instrument). A column now below the threshold is a
            stale entry and fails; an entry for a column absent from this
            surface or too thin to check is dormant and only reported.

    Returns:
        Pass iff every checked, non-excluded column's top-``top_k`` weighted
        mass share is at or below ``max_top_share`` and no exclusion is stale.

    Raises:
        ValueError: On invalid thresholds, a checked column with no or
            misaligned weights, or an exclusion without a reason.
        TypeError: If ``reviewed_exclusions`` is not a mapping.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k!r}.")
    if not (0.0 < max_top_share < 1.0):
        raise ValueError(f"max_top_share must be in (0, 1), got {max_top_share!r}.")
    if min_nonzero_records <= top_k:
        raise ValueError(
            "min_nonzero_records must exceed top_k so the tail is a strict "
            f"subset of the carriers, got min_nonzero_records="
            f"{min_nonzero_records!r} with top_k={top_k!r}."
        )
    exclusions = _reviewed_exclusion_reasons(reviewed_exclusions)

    failures: list[str] = []
    top_share: dict[str, float] = {}
    carrier_counts: dict[str, int] = {}
    thin_columns: dict[str, int] = {}
    used_exclusions: dict[str, str] = {}
    stale_exclusions: list[str] = []

    for column in sorted(column_values):
        if column not in column_weights:
            raise ValueError(
                f"{column}: no weights declared for the tail-concentration "
                "check; concentration without record weights is unauditable."
            )
        values = np.asarray(column_values[column], dtype=np.float64).reshape(-1)
        weights = np.asarray(column_weights[column], dtype=np.float64).reshape(-1)
        if values.shape[0] != weights.shape[0]:
            raise ValueError(
                f"{column}: values and weights must align, got "
                f"{values.shape[0]} values vs {weights.shape[0]} weights."
            )
        finite = np.isfinite(values) & np.isfinite(weights)
        mass = np.abs(values[finite]) * weights[finite]
        mass = mass[mass > 0.0]
        carriers = int(mass.size)
        if carriers < min_nonzero_records:
            thin_columns[column] = carriers
            continue
        total = float(mass.sum())
        tail = float(np.partition(mass, -top_k)[-top_k:].sum())
        share = tail / total
        top_share[column] = float(share)
        carrier_counts[column] = carriers
        if column in exclusions:
            if share > max_top_share:
                used_exclusions[column] = exclusions[column]
            else:
                stale_exclusions.append(column)
            continue
        if share > max_top_share:
            failures.append(
                f"{column}: top {top_k} weighted records carry {share:.1%} of "
                f"the weighted |mass| across {carriers} carriers (threshold "
                f"{max_top_share:.0%}) — a donor-tail point mass broadcast by "
                "a sparse imputation (the microcosm#462 "
                "non_sch_d_capital_gains signature); fix the imputation or "
                "record a reviewed exclusion."
            )

    if stale_exclusions:
        failures.append(
            f"Stale reviewed exclusions — the column is below the "
            f"concentration threshold now, remove the exclusion: "
            f"{sorted(stale_exclusions)}."
        )
    dormant_exclusions = sorted(
        set(exclusions) - set(used_exclusions) - set(stale_exclusions)
    )

    return GateResult(
        name="tail_concentration",
        passed=not failures,
        failures=tuple(failures),
        details={
            "columns_checked": len(top_share),
            "top_k": int(top_k),
            "max_top_share": float(max_top_share),
            "min_nonzero_records": int(min_nonzero_records),
            "top_share": top_share,
            "carrier_counts": carrier_counts,
            "thin_columns": thin_columns,
            "reviewed_exclusions": used_exclusions,
            "stale_exclusions": sorted(stale_exclusions),
            "dormant_exclusions": dormant_exclusions,
        },
    )


def single_record_concentration(
    values: Iterable[float],
    weights: Iterable[float],
    *,
    top_k: int = 100,
) -> dict[str, float | int | None]:
    """One column's largest single record, as a share of its weighted mass.

    The measurement :func:`tail_concentration_gate` does not make. That gate
    asks whether the ``top_k`` records together carry too much of a column, so
    one record can carry a fifth of it and pass. In microcosm#1259's seed-0
    rerun of the microcosm#1251 chain, one tax unit of weight 644.7 drew a
    $218.9M Schedule E line-32 value. At initial weights it carried 21.7% of
    the column's weighted absolute mass, while the top 100 of its 16,001
    carriers carried 45.1%, under the gate's 0.75.

    Reporting only: this returns measurements, with no verdict and no
    threshold. After microcosm#1259's draw bound, the worst single-draw share
    in a 12-seed sweep was still 33% for collectibles gains.

    The population is the gate's: records whose value and weight are finite
    and whose weighted absolute mass ``|value| * weight`` is positive. This
    skips no column for being thin, so a column with at most ``top_k``
    carriers reports a ``top_k_share`` of exactly 1.

    Args:
        values: The column's per-record values. This takes a signed column's
            absolute mass.
        weights: Per-record weights, aligned with ``values``.
        top_k: How many of the largest records ``top_k_share`` covers
            (default 100, the gate's tail).

    Returns:
        ``carriers``, the number of records with positive mass, and three
        measurements:

        * ``top_1_share``: the largest record's mass over the column's total
          mass, which this sums in record order.
        * ``top_1_weight``: that record's weight. Among records tied for the
          largest mass it is the largest weight, so record order never
          changes it.
        * ``top_k_share``: the ``top_k`` largest records' share. This sums
          the tail as the gate does and caps the ratio at 1. On a column
          the gate checks whose total mass is finite, it equals
          ``min(top_share, 1)`` for the gate's ``top_share``. The gate sums
          its tail in the order ``np.partition`` leaves it, which numpy
          leaves undefined and which differs across platforms, and its total
          in record order; when the records outside the tail hold less mass
          than one rounding step, its share can pass 1 by a rounding step or
          two (the tests record 1.0000000000000002 and 1.0000000000000004).

        The three are ``None`` when the column has no share to report: its
        total mass is zero (no carriers) or not finite. Otherwise, exactly in
        float64, ``0 < top_1_share <= top_k_share <= 1``, and with
        ``top_k = 1`` the two shares are the same number. Raising ``top_k``
        never lowers ``top_k_share`` by more than float rounding; each
        ``top_k`` sums its own partition, so near a share of 1 it can fall by
        a rounding step, an intended drop that keeps ``top_k_share`` the
        gate's own number.

        Scaling every weight by a power of two scales ``top_1_weight`` by it
        and leaves both shares unchanged, exactly, as long as no product or
        sum overflows or underflows (a property pins factors from ``2**-20``
        to ``2**20``). Under the same condition, any other positive factor
        can round each mass differently: it leaves both shares unchanged to
        float rounding (a property pins 1e-9 relative for factors from 1e-3
        to 1e3) and can move ``top_1_weight`` to another record whose mass
        ties the largest to within rounding.

    Raises:
        ValueError: If ``top_k`` falls below 1 or the values and weights do
            not align.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k!r}.")
    value_vector = np.asarray(values, dtype=np.float64).reshape(-1)
    weight_vector = np.asarray(weights, dtype=np.float64).reshape(-1)
    if value_vector.shape[0] != weight_vector.shape[0]:
        raise ValueError(
            "values and weights must align, got "
            f"{value_vector.shape[0]} values vs {weight_vector.shape[0]} weights."
        )
    finite = np.isfinite(value_vector) & np.isfinite(weight_vector)
    carrier_weights = weight_vector[finite]
    # This reports a product or a sum past the float64 range as a column with
    # no share, never as a warning or a NaN.
    with np.errstate(over="ignore"):
        mass = np.abs(value_vector[finite]) * carrier_weights
        carrying = mass > 0.0
        mass = mass[carrying]
        carriers = int(mass.size)
        total = float(mass.sum())
        if not carriers or not math.isfinite(total):
            return {
                "carriers": carriers,
                "top_1_share": None,
                "top_1_weight": None,
                "top_k_share": None,
            }
        top = float(mass.max())
        # With at most top_k carriers the tail is the whole column. Above
        # that, this sums the tail as the gate does, in an order numpy's
        # partition leaves undefined; that sum can pass the record-order
        # total by a rounding step or two, hence the cap.
        tail = (
            total
            if carriers <= top_k
            else float(np.partition(mass, -top_k)[-top_k:].sum())
        )
    return {
        "carriers": carriers,
        "top_1_share": top / total,
        "top_1_weight": float(carrier_weights[carrying][mass == top].max()),
        "top_k_share": min(tail / total, 1.0),
    }
