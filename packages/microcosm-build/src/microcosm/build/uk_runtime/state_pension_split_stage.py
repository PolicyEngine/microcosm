"""Store the survey-year State Pension cap split from policyengine-uk."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.frame import Frame, MassChange

from . import receipt_counts
from .frs_release import resolve_uk_year_rule
from .national_frame import uk_time_period
from .rules_engine_provenance import rules_engine_provenance
from .spi_support import SPI_SYNTHETIC_SUPPORT_CHANNEL
from .state_pension_split import (
    STATE_PENSION_SPLIT_COLUMNS,
    STATE_PENSION_SPLIT_PAIR,
    STATE_PENSION_SPLIT_SALT,
    STATE_PENSION_SPLIT_SEED,
    STATE_PENSION_SPLIT_TYPE,
    STATE_PENSION_TYPES,
    refuse_state_pension_components,
    split_state_pension,
)
from .terminal_gates import STATE_PENSION_COPY_KEY
from .weekly_annualisation import WEEKS_IN_YEAR

STAGE = "state_pension_split"
TYPE = "state_pension_type"
REPORT = "state_pension_reported"
REPORT_EXCLUDING_AGE_ADDITION = "state_pension_reported_excluding_age_addition"
PREDICTORS = (TYPE, REPORT_EXCLUDING_AGE_ADDITION, *STATE_PENSION_SPLIT_PAIR)
YEAR_RULE = "survey_year"
MASS_REASON = (
    "State Pension split stored on the source spine: household weights pass "
    "through unchanged and total household mass is conserved."
)
# DWP State Pension age bands use the spine's age and gender columns, with
# under-66 support kept as its own band.
_AGE_EDGES = (66, 70, 75, 80, 85, 90)
_AGE_BANDS = ("under_66", "66_69", "70_74", "75_79", "80_84", "85_89", "90_plus")
_CAP_BANDS = ("below", "at", "above")
_FLOAT32 = np.finfo(np.float32)


def _operation_parameters() -> tuple[tuple[str, dict[str, object]], ...]:
    return (
        (
            "materialize_rules_engine_predictors",
            {"predictors": list(PREDICTORS), "year_rule": YEAR_RULE},
        ),
        (
            "split_reported_state_pension",
            {
                "reported_column": REPORT,
                "outputs": list(STATE_PENSION_SPLIT_COLUMNS),
                "seed": STATE_PENSION_SPLIT_SEED,
                "salt": STATE_PENSION_SPLIT_SALT,
            },
        ),
        (
            "record_mass_conservation_receipt",
            {
                "entity": "household",
                "reason": MASS_REASON,
                "declared_factor": 1.0,
                "gate_coupling": (
                    "The terminal family gate requires a valid mass-conserving "
                    "MassChangeRecord carrying exactly this stage-specific reason."
                ),
            },
        ),
    )


def _read_caps(
    pension_type: np.ndarray, names: np.ndarray, year: int
) -> tuple[np.ndarray, np.ndarray]:
    from policyengine_uk.utils.state_pension import (
        current_law_state_pension,
        rate_by_type,
    )

    cap = rate_by_type(pension_type, current_law_state_pension(), year)
    rates = current_law_state_pension()
    leaf = np.zeros(len(names))
    if (names == "BASIC").any():
        leaf[names == "BASIC"] = rates.basic_state_pension.amount(year)
    if (names == "NEW").any():
        leaf[names == "NEW"] = rates.new_state_pension.amount(year)
    return cap, leaf


def _check_pair(
    reported: np.ndarray, cap: np.ndarray, share: np.ndarray, addon: np.ndarray
) -> None:
    with np.errstate(all="ignore"):
        share32 = share.astype(np.float32)
        addon32 = addon.astype(np.float32)
        w32 = reported / WEEKS_IN_YEAR
        cap32 = cap.astype(np.float32)
        paid_type = cap > 0
        annual_cap = cap * WEEKS_IN_YEAR
        below = paid_type & (reported < annual_cap)
        at_or_above = paid_type & ~below
        zero = reported == 0
        expected_share = np.divide(
            np.minimum(w32, cap32),
            cap32,
            out=np.zeros_like(w32),
            where=paid_type,
        )
        weekly = reported.astype(float) / WEEKS_IN_YEAR
        flat = share32.astype(float) * cap
        tolerance = 2 * np.maximum(_FLOAT32.eps * weekly, _FLOAT32.smallest_subnormal)
        checks = (
            (~np.isfinite(share) | ~np.isfinite(addon), "a non-finite value"),
            (
                (share != share32) | (addon != addon32),
                "a value that is not float32-exact",
            ),
            (
                zero & ((share32 != 0) | (addon32 != 0)),
                "a non-zero pair for a zero report",
            ),
            (below & (addon32 != 0), "a non-zero add-on below the cap"),
            (
                below & (share32 != expected_share),
                "a share other than the float32 quotient below the cap",
            ),
            (
                at_or_above & (share32 != 1),
                "a share other than one at or above the cap",
            ),
            (
                ~paid_type & ((share32 != 0) | (addon32 != w32)),
                "a NONE pair other than zero share and the float32 weekly report",
            ),
            (
                ~np.isfinite(share32)
                | ~np.isfinite(addon32)
                | (share32 < 0)
                | (share32 > 1)
                | (~paid_type & (share32 != 0))
                | (flat > weekly + tolerance)
                | (addon32 < -tolerance)
                | (np.abs(flat + addon32 - weekly) > tolerance)
                | (zero & ((share32 != 0) | (addon32 != 0))),
                "a pair outside the model's feasibility tolerance",
            ),
            (
                at_or_above & (addon32 != np.maximum(w32 - cap, 0).astype(np.float32)),
                "an amount other than the engine's default add-on at or above the cap",
            ),
        )
    for invalid, reason in checks:
        if invalid.any():
            row = np.flatnonzero(invalid)[0]
            raise ValueError(f"{STAGE} row {row} has {reason}.")


def _diagnostics(
    names: np.ndarray,
    reported: np.ndarray,
    cap: np.ndarray,
    gender: np.ndarray,
    age: np.ndarray,
    weights: np.ndarray,
    sources: np.ndarray,
) -> dict[str, dict[str, object]]:
    positive = reported > 0
    delta = reported.astype(float) / WEEKS_IN_YEAR - cap
    cap_band = np.where(
        np.abs(delta) <= 0.005, "at", np.where(delta < 0, "below", "above")
    )
    age_band = np.asarray(_AGE_BANDS)[np.searchsorted(_AGE_EDGES, age, side="right")]
    cells: dict[str, dict[str, object]] = {}
    for kind in STATE_PENSION_TYPES:
        group = positive & (names == kind)
        total = float(weights[group].sum())
        keys = []
        masks = []
        for side in _CAP_BANDS:
            for sex in ("FEMALE", "MALE"):
                for band in _AGE_BANDS:
                    keys.append(f"{kind}/{side}/{sex}/{band}")
                    masks.append(
                        group
                        & (cap_band == side)
                        & (gender == sex)
                        & (age_band == band)
                    )
        support = [
            receipt_counts.distinct_count(sources, mask, weights) for mask in masks
        ]
        mass = [float(weights[mask].sum()) for mask in masks]
        withheld = receipt_counts.complementary_suppression(
            sources, masks, weights, support, mass
        )
        for i, key in enumerate(keys):
            cells[key] = (
                {"status": "withheld"}
                if i in withheld
                else {
                    "support": receipt_counts.support_band(support[i]),
                    "share": receipt_counts.small_cell_share(
                        mass[i] / total if total else 0.0, support[i]
                    ),
                }
            )
    return cells


# An index wheel has no PEP 610 commit. Record each reviewed release's
# source revision here when the UK engine and Core lock move together.
_VERIFIED_UK_RELEASE_REVISIONS: dict[str, str] = {}


def _split_engine_provenance() -> dict[str, object]:
    engine = rules_engine_provenance()
    direct = engine.get("direct_install")
    revision = (
        direct.get("commit_id")
        if isinstance(direct, dict)
        else _VERIFIED_UK_RELEASE_REVISIONS.get(str(engine["version"]))
    )
    return {**engine, "verified_revision": revision}


def _receipt(
    *,
    year: int,
    names: np.ndarray,
    reported: np.ndarray,
    cap: np.ndarray,
    addon: np.ndarray,
    gb: np.ndarray,
    gender: np.ndarray,
    age: np.ndarray,
    spi: np.ndarray,
    weights: np.ndarray,
    sources: np.ndarray,
    fits: dict,
) -> dict[str, object]:
    basic = gb & (names == "BASIC") & (reported > 0) & (weights > 0)
    total = float(np.dot(weights[basic], reported[basic]))
    denominator_support = receipt_counts.distinct_count(sources, basic, weights)
    numerator_support = receipt_counts.distinct_count(
        sources, basic & (addon > 0), weights
    )
    spi_basic = basic & spi
    spi_total = float(np.dot(weights[spi_basic], reported[spi_basic]))
    spi_count = receipt_counts.distinct_count(sources, spi_basic, weights)
    # Hash exactly the three aligned engine inputs, in person row order. Use
    # fixed-width encodings so host byte order cannot move the digest.
    observed = np.rec.fromarrays(
        [names.astype("S5"), cap.astype("<f8"), reported.astype("<f4")],
        names=("type", "cap", "reported"),
    )
    return {
        "data_year": year,
        "engine": _split_engine_provenance(),
        "type_cap_report_sha256": hashlib.sha256(observed.tobytes()).hexdigest(),
        "seed": STATE_PENSION_SPLIT_SEED,
        "salt": STATE_PENSION_SPLIT_SALT,
        "prior_family": "none (s = 1)",
        "flags": sorted({flag for fit in fits.values() for flag in fit["flags"]}),
        "fit_groups": {
            key: {field: fit[field] for field in ("count", "flags", "parameter")}
            for key, fit in sorted(fits.items())
        },
        "diagnostic_cells": _diagnostics(
            names, reported, cap, gender, age, weights, sources
        ),
        "none_counts": {
            label: receipt_counts.support_band(
                receipt_counts.distinct_count(sources, mask, weights)
            )
            for label, mask in (
                ("all", names == "NONE"),
                ("positive_report", (names == "NONE") & (reported > 0)),
            )
        },
        "c_today_numerator_support": receipt_counts.support_band(numerator_support),
        "c_today_denominator_support": receipt_counts.support_band(denominator_support),
        "c_today": receipt_counts.small_cell_share(
            float(np.dot(weights[basic], addon[basic])) * WEEKS_IN_YEAR / total
            if total
            else 0.0,
            numerator_support,
        ),
        "spi_clone_share": (
            receipt_counts.UK_WITHHELD
            if 0 < spi_count < receipt_counts.UK_DISCLOSURE_FLOOR
            else receipt_counts.floored_share(spi_total / total)
            if total
            else 0.0
        ),
        "retyped_counts": "omitted because s = 1 in every fit group",
    }


@dataclass
class UKStatePensionSplitStageTransform:
    """Store the engine defaults and fitted type with an aggregate receipt."""

    stage: SourceStageSpec
    engine: object
    cap_reader: Callable[
        [np.ndarray, np.ndarray, int], tuple[np.ndarray, np.ndarray]
    ] = _read_caps
    last_result: dict[str, object] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        operations = tuple(
            (op.kind, dict(op.parameters)) for op in self.stage.operations
        )
        if (
            self.stage.stage != STAGE
            or self.stage.grain != "person"
            or tuple(self.stage.outputs) != STATE_PENSION_SPLIT_COLUMNS
            or tuple(self.stage.nonnegative_outputs) != STATE_PENSION_SPLIT_PAIR
            or self.stage.rewrites
            or operations != _operation_parameters()
        ):
            raise ValueError(f"{STAGE} source declaration drifted.")

    def __call__(self, frame: Frame) -> Frame:
        self.last_result = None
        period = uk_time_period(frame)
        year = resolve_uk_year_rule(YEAR_RULE)
        if int(period) != year:
            raise ValueError(
                f"{STAGE} expects survey_year {year}, got frame period {period}."
            )
        person = frame.table("person")
        if set(STATE_PENSION_SPLIT_COLUMNS) & set(person):
            raise ValueError(f"{STAGE} inputs already stored on the source frame.")
        refuse_state_pension_components(person.columns, f"{STAGE} source frame")
        if (
            "months_since_last_birthday" not in person
            or not np.isfinite(
                person["months_since_last_birthday"].to_numpy(dtype=float)
            ).all()
        ):
            raise ValueError(
                f"{STAGE} requires finite stored months_since_last_birthday."
            )
        keys = person[list(STATE_PENSION_COPY_KEY)]
        if keys.isna().any().any() or keys.duplicated().any():
            raise ValueError(
                f"{STAGE} requires a complete, unique SPI lineage key at its slot."
            )
        answers = self.engine.materialize(frame, list(PREDICTORS), period)
        if TYPE not in answers:
            raise ValueError(f"{STAGE} received no State Pension type ({TYPE}).")
        arrays = [np.asarray(answers[name]) for name in PREDICTORS]
        for name, values in zip(PREDICTORS, arrays, strict=True):
            if values.shape != (len(person),):
                raise ValueError(f"{STAGE} {name} must align to the person table.")
        names, reported, share, addon = arrays
        if reported.dtype != np.dtype(np.float32):
            raise ValueError(f"{STAGE} requires the engine's float32 report.")
        if not all(
            isinstance(name, str) and name in STATE_PENSION_TYPES for name in names
        ):
            raise ValueError(f"{STAGE} received an unknown State Pension type.")
        pension_type = self.engine.enum_domain(TYPE).encode(names)
        cap, leaf = self.cap_reader(pension_type, names, year)
        if cap.shape != (len(person),) or not np.array_equal(cap, leaf):
            raise ValueError(
                f"{STAGE} weekly cap differs from its data-year parameter leaf."
            )
        _check_pair(reported, cap, share, addon)

        household = frame.table("household").set_index("household_id")
        household_weights = frame.weights_for("household")
        household_ids = person["person_household_id"]
        weights = household_ids.map(
            dict(zip(household.index, household_weights.values, strict=True))
        ).to_numpy(dtype=float)
        gb = household_ids.map(household["region"]).to_numpy() != "NORTHERN_IRELAND"
        sources = receipt_counts.record_source_households(frame, "person", stage=STAGE)
        _, _, fits = split_state_pension(
            person_id=person["person_id"].to_numpy(),
            annual_total=reported,
            cap_weekly=cap,
            sp_type=names,
            cell_key=[
                f"{kind}/{'GB' if in_gb else 'NI'}"
                for kind, in_gb in zip(names, gb, strict=True)
            ],
            household_weight=weights,
            source_household_id=sources,
            seed=STATE_PENSION_SPLIT_SEED,
            salt=STATE_PENSION_SPLIT_SALT,
        )
        result = frame.with_columns(
            "person",
            **{
                STATE_PENSION_SPLIT_PAIR[0]: share.astype(float),
                STATE_PENSION_SPLIT_PAIR[1]: addon.astype(float),
                STATE_PENSION_SPLIT_TYPE: names.astype(str),
            },
        )
        self.last_result = _receipt(
            year=year,
            names=names,
            reported=reported,
            cap=cap,
            addon=addon,
            gb=gb,
            gender=person["gender"].to_numpy(),
            age=person["age"].to_numpy(),
            spi=person["person_support_channel"].to_numpy()
            == SPI_SYNTHETIC_SUPPORT_CHANNEL,
            weights=weights,
            sources=sources,
            fits=fits,
        )
        return result.with_weights(
            "household",
            household_weights,
            mass=MassChange(factor=1.0, reason=MASS_REASON),
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        return {} if self.last_result is None else dict(self.last_result)
