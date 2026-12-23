"""Keep each student's tuition and the facts for one education credit.

The tax draw places both kinds on copied returns. The survey transfer
supplies only tuition. Assistance comes directly from ASEC ED_VAL.
"""

from __future__ import annotations

from importlib.resources import files

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_manifest import (
    SourceOperationSpec,
    SourceStageSpec,
    load_source_manifest,
)
from microcosm.build.source_runtime import (
    SourceRuntimeConfig,
    SourceRuntimeContext,
    SourceRuntimeError,
    run_source_stage,
)
from microcosm.build.us_runtime.education_assistance_source import (
    fill_asec_education_assistance_source,
)
from microcosm.build.us_runtime.education_tuition import (
    EDUCATION_FACTS,
    US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS,
    US_LLC_ELIGIBILITY_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    has_support_role_metadata,
    support_role_series,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS",
    "US_LLC_ELIGIBILITY_OUTPUT_COLUMNS",
    "US_EDUCATION_INPUTS_NONCONSTANT_PERSON_COLUMNS",
    "US_EDUCATION_INPUTS_OWNED_OUTPUT_COLUMNS",
    "US_EDUCATION_INPUTS_OUTPUT_COLUMNS",
    "US_EDUCATION_INPUTS_REQUIRED_SOURCE_COLUMNS",
    "US_EDUCATION_INPUTS_STAGE_NAME",
    "derive_us_education_inputs_from_manifest",
    "us_education_inputs_signal_gate",
    "us_education_inputs_stage_spec",
    "us_education_inputs_summary",
    "with_us_education_inputs",
]

US_EDUCATION_INPUTS_STAGE_NAME = "education_inputs"

US_EDUCATION_INPUTS_OUTPUT_COLUMNS: tuple[str, ...] = (
    "qualified_tuition_expenses",
    "educational_assistance",
    *EDUCATION_FACTS,
)

# Qualified tuition is produced upstream by the PUF tax-detail operator.  This
# stage validates and consumes it, but must not claim or rewrite it.
US_EDUCATION_INPUTS_OWNED_OUTPUT_COLUMNS: tuple[str, ...] = (
    "educational_assistance",
    *EDUCATION_FACTS,
)

US_EDUCATION_INPUTS_NONCONSTANT_PERSON_COLUMNS = US_EDUCATION_INPUTS_OUTPUT_COLUMNS

US_EDUCATION_INPUTS_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "ED_VAL",
    "qualified_tuition_expenses",
)

_PERSON_WEIGHT_COLUMN = "person_weight"
# Qualified tuition is a PUF-owned tax-detail input. The late producer DAG
# completes its recipient rows before this stage checks the credit facts,
# so the terminal surface is intentionally no longer channel-sparse.
_TUITION_SHARE_BAND = (0.001, 0.05)
_ASSISTANCE_SHARE_BAND = (0.005, 0.08)
_DERIVE_EDUCATION_INPUTS_PARAMETER_KEYS = frozenset()


def us_education_inputs_stage_spec() -> SourceStageSpec:
    """Load the packaged ``education_inputs`` source-stage declaration."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    stage_map = manifest.stage_map()
    if US_EDUCATION_INPUTS_STAGE_NAME not in stage_map:
        raise ValueError(
            f"US source manifest declares no {US_EDUCATION_INPUTS_STAGE_NAME!r} stage."
        )
    spec = stage_map[US_EDUCATION_INPUTS_STAGE_NAME]
    missing = sorted(set(US_EDUCATION_INPUTS_OUTPUT_COLUMNS) - set(spec.outputs))
    if missing:
        raise ValueError(
            f"{US_EDUCATION_INPUTS_STAGE_NAME!r} manifest stage does not declare "
            f"output(s) {missing}; the runtime and manifest have drifted."
        )
    return spec


def derive_us_education_inputs_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    _context: SourceRuntimeContext | None,
) -> pd.DataFrame:
    """Classify survey tuition and preserve the facts on copies.

    American Opportunity stops earning credit at $4,000 of tuition.
    Its inverse on a copied full-time student cannot exceed that amount.
    Treat larger transfers and other holders as Lifetime Learning.
    """

    if operation.kind != "derive_education_inputs":
        raise SourceRuntimeError(
            "US education-input derivation received unexpected operation "
            f"{operation.kind!r}."
        )
    if frame is None:
        raise SourceRuntimeError(
            "US education-input derivation requires the person table to be read first."
        )
    unexpected = sorted(
        set(operation.parameters) - _DERIVE_EDUCATION_INPUTS_PARAMETER_KEYS
    )
    if unexpected:
        raise SourceRuntimeError(
            "US education-input derivation received unsupported parameter(s): "
            f"{unexpected}."
        )
    missing = [
        column
        for column in US_EDUCATION_INPUTS_REQUIRED_SOURCE_COLUMNS
        if column not in frame.columns
    ]
    if missing:
        raise SourceRuntimeError(
            f"US education-input derivation requires source column(s): {missing}."
        )

    def _strict_nonnegative(column: str) -> np.ndarray:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        nonfinite = int(np.count_nonzero(~np.isfinite(values)))
        if nonfinite:
            raise SourceRuntimeError(
                f"US education-input source {column!r} contains {nonfinite} "
                "nonnumeric or nonfinite value(s)."
            )
        negative = int(np.count_nonzero(values < 0.0))
        if negative:
            raise SourceRuntimeError(
                f"US education-input source {column!r} contains {negative} "
                "negative value(s)."
            )
        return values

    tuition = _strict_nonnegative("qualified_tuition_expenses")
    assistance = _strict_nonnegative("ED_VAL")
    result = copy_for_pandas_writes(frame)
    result["educational_assistance"] = assistance
    _check_education_provenance(frame)
    student = (
        frame["is_full_time_college_student"]
        .eq(True)
        .fillna(False)
        .to_numpy(dtype=bool)
        if "is_full_time_college_student" in frame
        else np.zeros(len(frame), dtype=bool)
    )
    opportunity = student & (tuition > 0) & (tuition <= 4_000)
    lifetime = (tuition > 0) & ~opportunity
    placed = np.zeros(len(frame), dtype=bool)
    if has_support_role_metadata(frame, entity="person"):
        placed = (
            support_role_series(frame, entity="person")
            .eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL)
            .to_numpy()
        )
    missing_facts = set(EDUCATION_FACTS).difference(frame.columns)
    if placed.any() and missing_facts:
        raise SourceRuntimeError(
            f"Copied education facts missing: {sorted(missing_facts)}."
        )
    for column in EDUCATION_FACTS:
        values = (
            opportunity if column in US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS else lifetime
        ).copy()
        if placed.any():
            values[placed] = frame.loc[placed, column].to_numpy(dtype=bool)
        result[column] = values
    return result


@fragmentation_warnings_silenced()
def with_us_education_inputs(
    frame: Frame,
    *,
    seed: int,
    time_period: int,
    asec_education_source: pd.DataFrame | None = None,
) -> Frame:
    """Materialize education inputs on a US frame, healing default surfaces.

    The frozen census_cps inputs never carried raw ASEC ``ED_VAL``, so when
    the person table lacks it the pinned education-assistance sidecar
    (:mod:`.education_assistance_source`) must be supplied; the fill is an
    exact per-income-year ``PERIDNUM`` join and never predicts a value.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US education inputs require the US schema.")
    person = frame.table("person")
    _check_education_provenance(person)
    if _education_surface_carries_signal(frame):
        return frame

    stage_person = copy_for_pandas_writes(person)
    if "ED_VAL" not in stage_person.columns:
        if asec_education_source is None:
            raise SourceRuntimeError(
                "US education-inputs stage requires the pinned ASEC "
                "education-assistance sidecar to restore ED_VAL (the frozen "
                "census_cps inputs never carried it); pass "
                "--asec-education-source or allow the official fetch."
            )
        stage_person = fill_asec_education_assistance_source(
            stage_person, asec_education_source
        )
    stage_person[_PERSON_WEIGHT_COLUMN] = frame.resolve_weights("person").values
    output = run_source_stage(
        us_education_inputs_stage_spec(),
        tables={"person": stage_person},
        operation_handlers={
            "derive_education_inputs": derive_us_education_inputs_from_manifest,
        },
        config=SourceRuntimeConfig(seed=int(seed), target_year=int(time_period)),
    )
    aligned = output.set_index("person_id").reindex(person["person_id"])
    for column in US_EDUCATION_INPUTS_OWNED_OUTPUT_COLUMNS:
        if aligned[column].isna().any():
            raise ValueError(
                "US education-input stage output does not cover every person for "
                f"{column!r}."
            )

    output_columns: dict[str, np.ndarray] = {}
    for column in US_EDUCATION_INPUTS_OWNED_OUTPUT_COLUMNS:
        if column in EDUCATION_FACTS:
            output_columns[column] = aligned[column].to_numpy(dtype=bool)
        else:
            output_columns[column] = aligned[column].to_numpy(dtype=np.float64)
    return frame.with_columns("person", **output_columns)


def us_education_inputs_summary(frame: Frame) -> dict[str, object]:
    """Return weighted signal and coherence diagnostics for education inputs."""

    person = frame.table("person")
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    total_weight = float(weights.sum())
    tuition = pd.to_numeric(
        person["qualified_tuition_expenses"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    assistance = pd.to_numeric(
        person["educational_assistance"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    tuition_positive = np.isfinite(tuition) & (tuition > 0.0)
    assistance_positive = np.isfinite(assistance) & (assistance > 0.0)

    def _share(mask: np.ndarray) -> float:
        return float(weights[mask].sum()) / total_weight if total_weight > 0 else 0.0

    def _facts(columns: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        facts = person[list(columns)]
        return (
            facts.eq(True).fillna(False).all(axis=1).to_numpy(dtype=bool),
            facts.eq(False).fillna(False).all(axis=1).to_numpy(dtype=bool),
        )

    aotc, no_aotc = _facts(US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS)
    llc, no_llc = _facts(US_LLC_ELIGIBILITY_OUTPUT_COLUMNS)
    kinds = {"aotc": aotc & no_llc, "llc": llc & no_aotc}
    coherent = np.where(
        tuition_positive, kinds["aotc"] | kinds["llc"], no_aotc & no_llc
    )

    def _by_kind(mask: np.ndarray) -> dict[str, dict[str, float]]:
        result = {}
        for kind, flags in kinds.items():
            holders = mask & tuition_positive & flags
            result[kind] = {
                "weighted_students": float(weights[holders].sum()),
                "weighted_tuition": float(weights[holders] @ tuition[holders]),
            }
        return result

    channels: dict[str, dict[str, object]] = {}
    if has_support_role_metadata(person, entity="person"):
        channel = support_role_series(person, entity="person").to_numpy()
        for name in (
            BASE_ASEC_SUPPORT_CHANNEL,
            PUF_TAX_DETAIL_SUPPORT_CHANNEL,
        ):
            mask = channel == name
            channel_weight = float(weights[mask].sum())
            channels[name] = {
                "rows": int(np.count_nonzero(mask)),
                "by_kind": _by_kind(mask),
                "tuition_positive_rows": int(np.count_nonzero(mask & tuition_positive)),
                "tuition_positive_share": (
                    float(weights[mask & tuition_positive].sum()) / channel_weight
                    if channel_weight > 0.0
                    else 0.0
                ),
                "assistance_positive_share": (
                    float(weights[mask & assistance_positive].sum()) / channel_weight
                    if channel_weight > 0.0
                    else 0.0
                ),
            }
    return {
        "qualified_tuition_share": _share(tuition_positive),
        "educational_assistance_share": _share(assistance_positive),
        "channels": channels,
        "qualified_tuition_total": float(np.nansum(tuition)),
        "educational_assistance_total": float(np.nansum(assistance)),
        "tuition_share_band": list(_TUITION_SHARE_BAND),
        "assistance_share_band": list(_ASSISTANCE_SHARE_BAND),
        "nonfinite_tuition": int(np.count_nonzero(~np.isfinite(tuition))),
        "nonfinite_assistance": int(np.count_nonzero(~np.isfinite(assistance))),
        "negative_tuition": int(np.count_nonzero(tuition < 0.0)),
        "negative_assistance": int(np.count_nonzero(assistance < 0.0)),
        "by_kind": _by_kind(tuition_positive),
        "incoherent_credit_facts": int(np.count_nonzero(~coherent)),
    }


def us_education_inputs_signal_gate(frame: Frame) -> GateResult:
    """Require nonzero, plausible, coherent education-input signal."""

    person = frame.table("person")
    missing = [
        column
        for column in US_EDUCATION_INPUTS_OUTPUT_COLUMNS
        if column not in person.columns
    ]
    if missing:
        return GateResult(
            name="education_inputs_signal",
            passed=False,
            failures=(f"person columns missing: {missing}.",),
            details={"missing": missing},
        )

    summary = us_education_inputs_summary(frame)
    failures: list[str] = []
    for count_key, label in (
        ("nonfinite_tuition", "qualified_tuition_expenses nonfinite values"),
        ("nonfinite_assistance", "educational_assistance nonfinite values"),
        ("negative_tuition", "qualified_tuition_expenses negative values"),
        ("negative_assistance", "educational_assistance negative values"),
    ):
        count = int(summary[count_key])
        if count:
            failures.append(f"{label}: {count}.")

    for share_key, band_key, label in (
        (
            "qualified_tuition_share",
            "tuition_share_band",
            "qualified-tuition share",
        ),
        (
            "educational_assistance_share",
            "assistance_share_band",
            "educational-assistance share",
        ),
    ):
        share = float(summary[share_key])
        low, high = summary[band_key]
        if not (low <= share <= high):
            failures.append(
                f"{label} {share:.3f} outside plausibility band [{low}, {high}]."
            )

    if count := summary["incoherent_credit_facts"]:
        failures.append(f"{count} rows have incoherent tuition and credit facts.")

    return GateResult(
        name="education_inputs_signal",
        passed=not failures,
        failures=tuple(failures),
        details=summary,
    )


def _check_education_provenance(person: pd.DataFrame) -> None:
    """Refuse ambiguous placements before restoring assistance or deriving facts."""
    has_roles = has_support_role_metadata(person, entity="person")
    if not has_roles and any(
        column in person and person[column].any()
        for column in US_LLC_ELIGIBILITY_OUTPUT_COLUMNS
    ):
        raise SourceRuntimeError("Lifetime Learning facts require support metadata.")
    missing = set(US_LLC_ELIGIBILITY_OUTPUT_COLUMNS).difference(person.columns)
    if not missing:
        return
    copies = (
        has_roles
        and support_role_series(person, entity="person")
        .eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL)
        .any()
    )
    previous = set(US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS).issubset(person.columns) and (
        "ED_VAL" not in person
        or any(person[c].any() for c in US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS)
    )
    if copies or previous:
        raise SourceRuntimeError(
            "This base predates the Lifetime Learning facts and must be rebuilt."
        )


def _education_surface_carries_signal(frame: Frame) -> bool:
    person = frame.table("person")
    if not all(column in person for column in US_EDUCATION_INPUTS_OUTPUT_COLUMNS):
        return False
    return us_education_inputs_signal_gate(frame).passed
