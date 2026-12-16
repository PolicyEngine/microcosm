"""Build the UK release input-column coverage manifest.

The manifest mirrors the US coverage architecture while keeping the initial UK
statuses evidence-based:

* surface: every populated effective loader input in the sha-pinned enhanced
  FRS reference;
* ``required``: the certified Microcosm UK candidate persists the column with
  PolicyEngine-UK-default-aware signal on rows carrying at least the reviewed
  share of owning-entity effective population mass, or a pinned post-candidate
  source-family restoration carries that signal through the release seam; and
* ``reviewed_exclusion``: every remaining reference layer, carrying the exact
  campaign reason and a non-empty tracking note.

The candidate artifact itself is licensed and is never committed. Passing
``--candidate-h5`` refreshes only the sha-verified per-column evidence and the
derived known-gap register. Without it, this tool deterministically rebuilds
the release manifest from the checked-in reference and evidence files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.release_identity import (
    UK_RELEASE_TIER_FRS,
    validate_uk_release_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UK_PACKAGE_DIR = (
    REPO_ROOT / "packages" / "microcosm-build" / "src" / "microcosm" / "build" / "uk"
)
REFERENCE_PATH = UK_PACKAGE_DIR / "efrs_parity_reference.json"
KNOWN_GAPS_PATH = UK_PACKAGE_DIR / "efrs_parity_known_gaps.json"
MANIFEST_PATH = UK_PACKAGE_DIR / "release_input_coverage_manifest.json"
CGT_SOURCE_STAGES_PATH = UK_PACKAGE_DIR / "cgt_source_stages.json"
SOURCE_STAGES_PATH = UK_PACKAGE_DIR / "source_stages.json"

CANDIDATE_REPO_ID = "policyengine/populace-uk-private"
CANDIDATE_REPO_TYPE = "dataset"
CANDIDATE_FILENAME = "populace_uk_2023.h5"
CANDIDATE_REVISION = "populace-uk-2023-dd68c73-4aa4b14-20260619T023711Z"
CANDIDATE_HF_COMMIT = "a75a9a831d6b07aaffbd09713f2a1124f5c0f08f"
CANDIDATE_SHA256 = "f17306ccb2aad7ff0130be3589b560afb2e2a12a943570911cd0c77f07934833"
CANDIDATE_SIZE_BYTES = 1_315_880_118
CANDIDATE_PERIOD = "2023"
CANDIDATE_TIER = UK_RELEASE_TIER_FRS
CANDIDATE_URL = (
    f"https://huggingface.co/datasets/{CANDIDATE_REPO_ID}/resolve/"
    f"{CANDIDATE_REVISION}/{CANDIDATE_FILENAME}"
)

EXCLUSION_REASON = "not yet ported from enhanced FRS pipeline — pending review"
EXCLUSION_TRACKING_NOTE = (
    "Tracked in UK_COVERAGE_PROGRESS.md; assign this column to a named source-"
    "family restoration milestone before promoting it to required."
)
#: Reference inputs the release leaves for the engine to derive (microcosm#1106).
#: The enhanced FRS persists them, but policyengine-uk computes them from
#: inputs the candidate persists, and a persisted copy overrides the formula,
#: so they are reviewed exclusions by declaration, not parity debt: they sit in
#: their own section of the known-gap ledger, outside the evidence-derived
#: ``known_gaps``. The release and calibration boundaries drop them
#: (``national_frame.UK_RELEASE_EXPORT_DROPPED_COLUMNS``).
ENGINE_DERIVED_EXCLUSION_REASON = (
    "formula-owned in policyengine-uk and derived from persisted components; "
    "a persisted copy overrides the formula and is not uprated"
)
ENGINE_DERIVED_EXCLUSIONS: dict[str, dict[str, str]] = {
    "property_wealth": {
        "reason": ENGINE_DERIVED_EXCLUSION_REASON,
        "tracking_note": (
            "microcosm#1106 (the uk-data#543 defect): the release and "
            "calibration boundaries drop the WAS total, and policyengine-uk "
            "sums main_residence_value, other_residential_property_value and "
            "non_residential_property_value, which stay required."
        ),
        "approved_by": "juaristi22",
        "approved_on": "2026-10-11",
    },
    "tax_free_savings_income": {
        "reason": ENGINE_DERIVED_EXCLUSION_REASON,
        "tracking_note": (
            "microcosm#1360: under the additive ISA income contract the "
            "producer stores ISA interest in "
            "individual_savings_account_interest_income, which policyengine-uk "
            "adds into tax_free_savings_income; savings_interest_income, now "
            "interest outside ISAs, stays required."
        ),
        "approved_by": "juaristi22",
        "approved_on": "2026-10-28",
    },
    "pip_dl_category": {
        "reason": ENGINE_DERIVED_EXCLUSION_REASON,
        "tracking_note": (
            "microcosm#1095 (P1 of the November event-data plan): "
            "policyengine-uk 2.180.0 derives pip_dl_category from "
            "pip_dl_points (8 points for the standard rate, 12 for the "
            "enhanced) where no category is supplied for the year; the "
            "pip_points stage stores the points within the stored award, and "
            "the release and calibration boundaries drop the category, which "
            "the spine keeps (María's signature of 2026-11-09)."
        ),
        "approved_by": "juaristi22",
        "approved_on": "2026-11-09",
    },
    "pip_m_category": {
        "reason": ENGINE_DERIVED_EXCLUSION_REASON,
        "tracking_note": (
            "microcosm#1095 (P1 of the November event-data plan): "
            "policyengine-uk 2.180.0 derives pip_m_category from pip_m_points "
            "(8 points for the standard rate, 12 for the enhanced) where no "
            "category is supplied for the year; the pip_points stage stores "
            "the points within the stored award, and the release and "
            "calibration boundaries drop the category, which the spine keeps "
            "(María's signature of 2026-11-09)."
        ),
        "approved_by": "juaristi22",
        "approved_on": "2026-11-09",
    },
    "is_severely_disabled_for_benefits": {
        "reason": ENGINE_DERIVED_EXCLUSION_REASON,
        "tracking_note": (
            "microcosm#1095 (A4 of the November event-data plan's PR3): "
            "policyengine-uk 2.180.0 derives is_severely_disabled_for_benefits "
            "from the DLA care, PIP daily living and Attendance Allowance "
            "categories and Armed Forces Independence Payment; frs_disability "
            "no longer stores it, so a change to PIP's points thresholds "
            "reaches the tax credit severe disability elements and the "
            "working-age council tax reduction's child amounts, and the "
            "release and calibration boundaries drop a stored copy should one "
            "appear (María's signature of 2026-11-11)."
        ),
        "approved_by": "juaristi22",
        "approved_on": "2026-11-11",
    },
}
ENTITY_TABLES = ("person", "benunit", "household")
READ_BATCH_SIZE = 12
EFFECTIVE_MASS_COVERAGE = {
    "weight_source": "household_weight",
    "minimum_nondefault_mass_share": 1e-6,
    "reviewed_on": "2026-07-11",
    "rationale": (
        "One part per million rejects zero-weight support and numerical dust "
        "while remaining about 100 times below the rarest populated record "
        "share in the pinned enhanced-FRS reference."
    ),
}

# Reference-populated inputs whose source-family restoration has shipped after
# the certified base candidate. Keep the candidate evidence immutable and
# honest (these two columns have signal only on zero-weight SPI rows there);
# the national HMRC stage is what promotes them. This mirrors the US campaign's
# RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS anti-regression list.
#: Engine-derived exclusions the pinned policyengine-uk derives by formula but
#: the eFRS reference's engine (2.89.0) treated as plain inputs, so they are
#: absent from its formula_owned_persisted_overrides_included list. Each names
#: where the pinned engine derives it; the formula-owned check admits only
#: these beyond the reference's own list (microcosm#1095, P1).
ENGINE_DERIVED_SINCE_REFERENCE: dict[str, str] = {
    "pip_dl_category": (
        "policyengine-uk 2.180.0, variables/input/pip_dl_category.py through "
        "utils/pip.py pip_category: from pip_dl_points where no category is "
        "supplied for the year"
    ),
    "pip_m_category": (
        "policyengine-uk 2.180.0, variables/input/pip_m_category.py through "
        "utils/pip.py pip_category: from pip_m_points where no category is "
        "supplied for the year"
    ),
}
RESTORED_REFERENCE_EFRS_REQUIRED_INPUTS = (
    "charitable_investment_gifts",
    "gift_aid",
)
#: Inputs the current builds carry that a later build stops carrying on
#: purpose (microcosm#1095). The coverage gate requires what the cut's
#: reference carries, so each is a reviewed exclusion until a promotion moves
#: the reference past it; then it is dormant and leaves. Signed rulings, not
#: enhanced-FRS parity debt, so they sit here rather than in the ledger.
RETIRED_SINCE_REFERENCE_EXCLUSIONS: dict[str, dict[str, str]] = {
    "self_employment_gross_receipts": {
        "reason": (
            "microcosm#1550 (microcosm#1439) stops writing it: the trading "
            "allowance stage stores each trader's trading_allowance_claim_status "
            "and leaves gross receipts at the engine's zero, since neither the "
            "FRS nor the SPI records them. The current builds (national "
            "eeb6093e, dense 38605444) still carry the receipts encoding "
            "microcosm#1428 wrote (María's signature of 2026-11-10)."
        ),
        "tracking_note": (
            "microcosm#1095: remove once neither line's current build carries it."
        ),
    },
}

RESTORED_REQUIRED_COLUMN_EVIDENCE = {
    "charitable_investment_gifts": {
        "effective_signal_mass_share": 0.00028055329260683216,
        "minimum_nondefault_mass_share": 1e-6,
        "positive_mass_signal_rows": 294,
        "promotion_basis": "weighted release gate stale-exclusion remediation",
        "reviewed_on": "2026-07-13",
        "stage": "hmrc_spi_income",
        "current_producer_stage": "hmrc_spi_income_spine",
        "support_channel": "spi",
    },
    "gift_aid": {
        "effective_signal_mass_share": 0.01330315665904484,
        "minimum_nondefault_mass_share": 1e-6,
        "positive_mass_signal_rows": 12_894,
        "promotion_basis": "weighted release gate stale-exclusion remediation",
        "reviewed_on": "2026-07-13",
        "stage": "hmrc_spi_income",
        "current_producer_stage": "hmrc_spi_income_spine",
        "support_channel": "spi",
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-h5",
        type=Path,
        help=(
            "Exact certified populace_uk_2023.h5. When provided, refresh the "
            "checked-in candidate signal evidence and known-gap register."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail instead of writing if generated JSON differs from committed files.",
    )
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object.")
    return payload


def _render(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_candidate(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Microcosm UK candidate artifact not found: {path}.")
    size = path.stat().st_size
    if size != CANDIDATE_SIZE_BYTES:
        raise ValueError(
            f"{path}: expected {CANDIDATE_SIZE_BYTES} bytes for the certified "
            f"candidate, got {size}."
        )
    digest = _sha256(path)
    if digest != CANDIDATE_SHA256:
        raise ValueError(
            f"{path}: sha256 {digest} does not match the certified candidate "
            f"{CANDIDATE_SHA256}."
        )


def _hf_token() -> str | None:
    for name in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_TOKEN"):
        token = os.environ.get(name)
        if token:
            return token
    return None


def resolve_candidate_h5(explicit: Path | None = None) -> Path:
    if explicit is not None:
        candidate = explicit.expanduser().resolve()
        _verify_candidate(candidate)
        return candidate
    try:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
    except ImportError as exc:  # pragma: no cover - CLI dependency diagnostic
        raise RuntimeError(
            "huggingface_hub is required without --candidate-h5."
        ) from exc
    cached = try_to_load_from_cache(
        repo_id=CANDIDATE_REPO_ID,
        filename=CANDIDATE_FILENAME,
        revision=CANDIDATE_REVISION,
        repo_type=CANDIDATE_REPO_TYPE,
    )
    if isinstance(cached, str):
        candidate = Path(cached)
    else:
        candidate = Path(
            hf_hub_download(
                repo_id=CANDIDATE_REPO_ID,
                filename=CANDIDATE_FILENAME,
                revision=CANDIDATE_REVISION,
                repo_type=CANDIDATE_REPO_TYPE,
                token=_hf_token(),
            )
        )
    _verify_candidate(candidate)
    return candidate


def _nonzero_share(column: pd.Series) -> float:
    if column.dtype == bool:
        return float(column.mean())
    if pd.api.types.is_numeric_dtype(column):
        values = pd.to_numeric(column, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        return float((np.isfinite(values) & (values != 0.0)).mean())
    values = column.astype("string").str.strip()
    return float((values.notna() & values.ne("")).fillna(False).mean())


class _StoredEnumDefault:
    __slots__ = ("name", "index", "value")

    def __init__(self, *, name: str, index: int, value: str) -> None:
        self.name = name
        self.index = index
        self.value = value


def _stored_default(variable: Any) -> object:
    default = variable.default_value
    name = getattr(default, "name", None)
    index = getattr(default, "index", None)
    if isinstance(name, str) and isinstance(index, int):
        stored_value = getattr(default, "value", None)
        return _StoredEnumDefault(
            name=name,
            index=index,
            value=str(stored_value) if stored_value is not None else name,
        )
    return default


def _nondefault_mask(column: pd.Series, default: object) -> np.ndarray:
    if isinstance(default, _StoredEnumDefault):
        numeric = pd.to_numeric(column, errors="coerce").to_numpy(
            dtype=float,
            na_value=np.nan,
        )
        numeric_values = np.isfinite(numeric)
        signal = numeric_values & (numeric != float(default.index))
        if (~numeric_values).any():
            normalized = column.astype("string").str.strip()
            valid = normalized.notna() & normalized.ne("")
            string_signal = (
                valid
                & ~normalized.isin({default.name, default.value})
                & ~numeric_values
            ).fillna(False)
            signal |= string_signal.to_numpy(dtype=bool)
        return signal
    if isinstance(default, bool | np.bool_):
        if pd.api.types.is_numeric_dtype(column):
            values = pd.to_numeric(column, errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
        else:
            normalized = column.astype("string").str.strip().str.lower()
            values = normalized.map(
                {"false": 0.0, "0": 0.0, "true": 1.0, "1": 1.0}
            ).to_numpy(dtype=float, na_value=np.nan)
        return np.isfinite(values) & (values != float(bool(default)))
    if isinstance(default, int | float | np.integer | np.floating):
        values = pd.to_numeric(column, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        return np.isfinite(values) & (values != float(default))
    values = column.astype("string").str.strip()
    valid = values.notna() & values.ne("")
    return (valid & values.ne(str(default).strip())).fillna(False).to_numpy(dtype=bool)


def _nondefault_share(column: pd.Series, default: object) -> float:
    return float(_nondefault_mask(column, default).mean())


def _effective_nondefault_mass_share(
    column: pd.Series,
    default: object,
    effective_weights: np.ndarray,
) -> float:
    weights = np.asarray(effective_weights, dtype=np.float64)
    signal = _nondefault_mask(column, default)
    if len(signal) != len(weights):
        raise ValueError(
            "Candidate input column and owning-entity effective weights do not "
            f"align: {len(signal)} != {len(weights)}."
        )
    if (
        not np.isfinite(weights).all()
        or (weights < 0.0).any()
        or not (weights > 0.0).any()
    ):
        raise ValueError(
            "Candidate owning-entity effective weights must be finite, "
            "non-negative, and retain positive mass."
        )
    positive = weights > 0.0
    total_mass = float(weights[positive].sum())
    signal_mass = float(weights[positive & signal].sum())
    return signal_mass / total_mass


def _batches(names: list[str]) -> list[list[str]]:
    return [
        names[start : start + READ_BATCH_SIZE]
        for start in range(0, len(names), READ_BATCH_SIZE)
    ]


def _reference_input_entities(
    reference: dict[str, Any],
    surface: set[str],
) -> dict[str, str]:
    raw = reference.get("input_entities")
    if not isinstance(raw, dict):
        raise ValueError("Reference input_entities must be an object.")
    entities = {str(name): str(entity) for name, entity in raw.items()}
    missing = sorted(surface - set(entities))
    extra = sorted(set(entities) - surface)
    invalid = {
        name: entity
        for name, entity in entities.items()
        if entity not in set(ENTITY_TABLES)
    }
    if missing or extra or invalid:
        raise ValueError(
            "Reference input_entities must exactly describe the populated "
            f"surface: missing={missing}, extra={extra}, invalid={invalid}."
        )
    return entities


def _candidate_effective_weights(
    store: pd.HDFStore,
) -> dict[str, np.ndarray]:
    """Map the one reviewed household-mass source to every owning entity."""

    household = store.select(
        "household",
        columns=["household_id", "household_weight"],
    )
    person_links = store.select(
        "person",
        columns=["person_benunit_id", "person_household_id"],
    )
    benunit = store.select("benunit", columns=["benunit_id"])

    if (
        household["household_id"].isna().any()
        or household["household_id"].duplicated().any()
    ):
        raise ValueError(
            "Candidate effective-mass evidence requires unique household_id values."
        )
    household_weights = pd.to_numeric(
        household["household_weight"], errors="coerce"
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    if (
        not np.isfinite(household_weights).all()
        or (household_weights < 0.0).any()
        or not (household_weights > 0.0).any()
    ):
        raise ValueError(
            "Candidate household_weight must be finite, non-negative, and "
            "retain positive population mass."
        )
    weights_by_household = pd.Series(
        household_weights,
        index=household["household_id"].to_numpy(),
    )
    person_weights = person_links["person_household_id"].map(weights_by_household)
    if person_weights.isna().any():
        raise ValueError(
            "Candidate effective-mass evidence cannot map every person to a "
            "weighted household."
        )

    benunit_households = (
        person_links[["person_benunit_id", "person_household_id"]]
        .drop_duplicates()
        .groupby("person_benunit_id", sort=False)["person_household_id"]
        .agg(list)
    )
    ambiguous = benunit_households[benunit_households.map(len) != 1]
    if len(ambiguous):
        raise ValueError(
            "Candidate effective-mass evidence requires each benunit to belong "
            "to exactly one household."
        )
    household_by_benunit = benunit_households.map(lambda values: values[0])
    benunit_weights = benunit["benunit_id"].map(
        household_by_benunit.map(weights_by_household)
    )
    if benunit_weights.isna().any():
        raise ValueError(
            "Candidate effective-mass evidence cannot map every benunit to a "
            "weighted household."
        )
    return {
        "person": person_weights.to_numpy(dtype=np.float64),
        "benunit": benunit_weights.to_numpy(dtype=np.float64),
        "household": household_weights,
    }


def build_candidate_evidence(
    candidate_h5: Path,
    *,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract raw and effective-mass signal for the frozen reference surface."""
    _verify_candidate(candidate_h5)
    reference = reference or _load(REFERENCE_PATH)
    surface = set(reference["nonzero_shares"])
    expected_entities = _reference_input_entities(reference, surface)
    try:
        from policyengine_uk import CountryTaxBenefitSystem
    except ImportError as exc:  # pragma: no cover - CLI dependency diagnostic
        raise RuntimeError(
            "policyengine-uk is required to classify candidate defaults."
        ) from exc
    system = CountryTaxBenefitSystem()
    unknown = sorted(surface - set(system.variables))
    if unknown:
        raise ValueError(
            f"Reference surface contains unknown PolicyEngine-UK variables: {unknown}."
        )
    live_entities = {
        name: str(system.variables[name].entity.key) for name in sorted(surface)
    }
    entity_drift = {
        name: {"reference": expected_entities[name], "live": live_entities[name]}
        for name in sorted(surface)
        if expected_entities[name] != live_entities[name]
    }
    if entity_drift:
        raise ValueError(
            "Reference input owning entities disagree with PolicyEngine-UK: "
            f"{entity_drift}."
        )
    defaults = {
        name: _stored_default(system.variables[name]) for name in sorted(surface)
    }

    nonzero_shares: dict[str, float] = {}
    nondefault_shares: dict[str, float] = {}
    effective_nondefault_mass_shares: dict[str, float] = {}
    present: set[str] = set()
    column_entities: dict[str, str] = {}
    entity_rows: dict[str, int] = {}
    with pd.HDFStore(candidate_h5, mode="r") as store:
        available = {key.lstrip("/") for key in store.keys()}
        missing_tables = sorted(set((*ENTITY_TABLES, "time_period")) - available)
        if missing_tables:
            raise ValueError(
                f"{candidate_h5}: missing required H5 table(s): {missing_tables}."
            )
        period = str(store["time_period"].iloc[0])
        if period != CANDIDATE_PERIOD:
            raise ValueError(
                f"{candidate_h5}: expected time_period {CANDIDATE_PERIOD!r}, "
                f"got {period!r}."
            )
        effective_weights = _candidate_effective_weights(store)
        for entity in ENTITY_TABLES:
            storer = store.get_storer(entity)
            entity_rows[entity] = int(storer.nrows)
            columns = set(str(name) for name in storer.non_index_axes[0][1])
            selected = sorted(surface & columns)
            overlap = sorted(present & set(selected))
            if overlap:
                raise ValueError(
                    f"Candidate columns occur on multiple entity tables: {overlap}."
                )
            wrong_entities = {
                name: expected_entities[name]
                for name in selected
                if expected_entities[name] != entity
            }
            if wrong_entities:
                raise ValueError(
                    f"Candidate {entity!r} table contains input column(s) owned "
                    f"by another entity: {wrong_entities}."
                )
            present.update(selected)
            column_entities.update(dict.fromkeys(selected, entity))
            for batch in _batches(selected):
                frame = store.select(entity, columns=batch)
                for name in batch:
                    nonzero_shares[name] = round(_nonzero_share(frame[name]), 6)
                    nondefault_shares[name] = round(
                        _nondefault_share(frame[name], defaults[name]), 6
                    )
                    effective_nondefault_mass_shares[name] = round(
                        _effective_nondefault_mass_share(
                            frame[name],
                            defaults[name],
                            effective_weights[entity],
                        ),
                        12,
                    )

    missing = sorted(surface - present)
    default_only = sorted(
        name for name, share in nondefault_shares.items() if share <= 0.0
    )
    signal = sorted(name for name, share in nondefault_shares.items() if share > 0.0)
    effective_floor = float(EFFECTIVE_MASS_COVERAGE["minimum_nondefault_mass_share"])
    insufficient_effective_mass = sorted(
        name
        for name in surface
        if float(effective_nondefault_mass_shares.get(name, 0.0)) < effective_floor
    )
    effective_signal = sorted(surface - set(insufficient_effective_mass))
    return {
        "source": {
            "repo_id": CANDIDATE_REPO_ID,
            "repo_type": CANDIDATE_REPO_TYPE,
            "filename": CANDIDATE_FILENAME,
            "revision": CANDIDATE_REVISION,
            "hf_commit": CANDIDATE_HF_COMMIT,
            "sha256": CANDIDATE_SHA256,
            "size_bytes": CANDIDATE_SIZE_BYTES,
            "url": CANDIDATE_URL,
            "period": CANDIDATE_PERIOD,
            "tier": CANDIDATE_TIER,
        },
        "engine": {
            "package": "policyengine-uk",
            "version": version("policyengine-uk"),
            "h5_input_aliases": reference["engine"]["h5_input_aliases"],
        },
        "entity_records": entity_rows,
        "column_entities": dict(sorted(column_entities.items())),
        "reference_columns_evaluated": len(surface),
        "signal_columns": len(signal),
        "effective_signal_columns": len(effective_signal),
        "missing_columns": missing,
        "default_only_columns": default_only,
        "insufficient_effective_mass_columns": insufficient_effective_mass,
        "effective_mass_coverage": EFFECTIVE_MASS_COVERAGE,
        "nonzero_shares": dict(sorted(nonzero_shares.items())),
        "nondefault_shares": dict(sorted(nondefault_shares.items())),
        "effective_nondefault_mass_shares": dict(
            sorted(effective_nondefault_mass_shares.items())
        ),
    }


def build_known_gaps(
    candidate_evidence: dict[str, Any],
    *,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reference = reference or _load(REFERENCE_PATH)
    surface = set(reference["nonzero_shares"])
    shares = candidate_evidence.get("effective_nondefault_mass_shares", {})
    if not isinstance(shares, dict):
        raise ValueError(
            "candidate_evidence.effective_nondefault_mass_shares must be an object."
        )
    floor = float(EFFECTIVE_MASS_COVERAGE["minimum_nondefault_mass_share"])
    restored = set(RESTORED_REFERENCE_EFRS_REQUIRED_INPUTS)
    missing_restored = sorted(restored - surface)
    if missing_restored:
        raise ValueError(
            "Restored UK reference inputs are absent from the populated eFRS "
            f"surface: {missing_restored}."
        )
    gaps = sorted(
        name for name in surface - restored if float(shares.get(name, 0.0)) < floor
    )
    return {
        "schema_version": 1,
        "description": (
            "Canonical UK enhanced-FRS parity debt ledger. A reference-"
            "populated loader input appears in known_gaps when neither the "
            "sha-pinned certified Microcosm UK candidate nor a pinned post-"
            "candidate source-family restoration carries non-default signal "
            "on the reviewed minimum share of effective population mass."
        ),
        "exclusion_policy": {
            "reason": EXCLUSION_REASON,
            "tracking_note": EXCLUSION_TRACKING_NOTE,
        },
        "candidate_evidence": candidate_evidence,
        "restored_required_columns": RESTORED_REQUIRED_COLUMN_EVIDENCE,
        "engine_derived_exclusions": ENGINE_DERIVED_EXCLUSIONS,
        "known_gaps": {
            name: {
                "reason": EXCLUSION_REASON,
                "tracking_note": EXCLUSION_TRACKING_NOTE,
            }
            for name in gaps
        },
    }


def _validate_known_gaps(
    reference: dict[str, Any], known_gaps_payload: dict[str, Any]
) -> None:
    surface = set(reference["nonzero_shares"])
    raw_gaps = known_gaps_payload.get("known_gaps")
    raw_restored = known_gaps_payload.get("restored_required_columns")
    evidence = known_gaps_payload.get("candidate_evidence")
    if not isinstance(raw_gaps, dict):
        raise ValueError("efrs_parity_known_gaps.json: 'known_gaps' must be an object.")
    if not isinstance(evidence, dict):
        raise ValueError(
            "efrs_parity_known_gaps.json: 'candidate_evidence' must be an object."
        )
    candidate_source = evidence.get("source")
    if not isinstance(candidate_source, dict):
        raise ValueError("candidate_evidence.source must be an object.")
    candidate_tier = validate_uk_release_tier(candidate_source.get("tier"))
    if candidate_tier != CANDIDATE_TIER:
        raise ValueError(
            "Candidate source tier disagrees with the bundled UKDS-licensed "
            f"FRS lineage: {candidate_tier!r}."
        )
    if raw_restored != RESTORED_REQUIRED_COLUMN_EVIDENCE:
        raise ValueError(
            "efrs_parity_known_gaps.json: restored_required_columns disagrees "
            "with the pinned post-candidate restoration evidence."
        )
    effective_nondefault = evidence.get("effective_nondefault_mass_shares")
    if not isinstance(effective_nondefault, dict):
        raise ValueError(
            "candidate_evidence.effective_nondefault_mass_shares must be an object."
        )
    evidence_policy = evidence.get("effective_mass_coverage")
    if evidence_policy != EFFECTIVE_MASS_COVERAGE:
        raise ValueError(
            "Candidate effective-mass evidence disagrees with the reviewed "
            "manifest policy."
        )
    if set(effective_nondefault) != surface:
        raise ValueError(
            "Candidate effective-mass evidence must exactly cover the reference "
            f"surface: missing={sorted(surface - set(effective_nondefault))}, "
            f"extra={sorted(set(effective_nondefault) - surface)}."
        )
    reference_entities = _reference_input_entities(reference, surface)
    evidence_entities = evidence.get("column_entities")
    if not isinstance(evidence_entities, dict):
        raise ValueError("candidate_evidence.column_entities must be an object.")
    normalized_evidence_entities = {
        str(name): str(entity) for name, entity in evidence_entities.items()
    }
    if normalized_evidence_entities != reference_entities:
        missing = sorted(set(reference_entities) - set(normalized_evidence_entities))
        extra = sorted(set(normalized_evidence_entities) - set(reference_entities))
        mismatched = {
            name: {
                "reference": reference_entities[name],
                "candidate": normalized_evidence_entities[name],
            }
            for name in sorted(
                set(reference_entities) & set(normalized_evidence_entities)
            )
            if reference_entities[name] != normalized_evidence_entities[name]
        }
        raise ValueError(
            "Candidate owning-entity evidence disagrees with the reference: "
            f"missing={missing}, extra={extra}, mismatched={mismatched}."
        )
    floor = float(EFFECTIVE_MASS_COVERAGE["minimum_nondefault_mass_share"])
    restored = set(RESTORED_REFERENCE_EFRS_REQUIRED_INPUTS)
    missing_restored = sorted(restored - surface)
    if missing_restored:
        raise ValueError(
            "Restored UK reference inputs are absent from the populated eFRS "
            f"surface: {missing_restored}."
        )
    insufficient_restorations = sorted(
        name
        for name, restoration in RESTORED_REQUIRED_COLUMN_EVIDENCE.items()
        if float(restoration["effective_signal_mass_share"])
        < float(restoration["minimum_nondefault_mass_share"])
        or float(restoration["minimum_nondefault_mass_share"]) != floor
    )
    if insufficient_restorations:
        raise ValueError(
            "Restored UK reference inputs do not clear the reviewed effective-"
            f"mass floor: {insufficient_restorations}."
        )
    expected = {
        name for name in surface - restored if float(effective_nondefault[name]) < floor
    }
    actual = set(raw_gaps)
    if actual != expected:
        raise ValueError(
            "UK known-gap register disagrees with the checked-in candidate "
            f"effective-mass evidence: missing={sorted(expected - actual)}, "
            f"stale={sorted(actual - expected)}."
        )
    stray = sorted(actual - surface)
    if stray:
        raise ValueError(f"UK known-gap register names non-reference layers: {stray}.")
    stale_restored_gaps = sorted(actual & restored)
    if stale_restored_gaps:
        raise ValueError(
            "Restored UK reference inputs cannot remain in the known-gap "
            f"register: {stale_restored_gaps}."
        )
    for name, entry in raw_gaps.items():
        if not isinstance(entry, dict):
            raise ValueError(f"UK known gap {name!r} must be an object.")
        if entry.get("reason") != EXCLUSION_REASON:
            raise ValueError(
                f"UK known gap {name!r} must use the campaign's exact reason."
            )
        if not str(entry.get("tracking_note", "")).strip():
            raise ValueError(f"UK known gap {name!r} needs a tracking note.")
    raw_engine_derived = known_gaps_payload.get("engine_derived_exclusions")
    if raw_engine_derived != ENGINE_DERIVED_EXCLUSIONS:
        raise ValueError(
            "efrs_parity_known_gaps.json: engine_derived_exclusions disagrees "
            "with the reviewed declaration in this tool."
        )
    engine_derived = set(ENGINE_DERIVED_EXCLUSIONS)
    off_surface = sorted(engine_derived - surface)
    if off_surface:
        raise ValueError(
            "Engine-derived exclusions must name populated eFRS reference "
            f"inputs: {off_surface}."
        )
    engine = reference.get("engine")
    formula_owned = set(
        engine.get("formula_owned_persisted_overrides_included", ())
        if isinstance(engine, dict)
        else ()
    )
    stray = sorted(set(ENGINE_DERIVED_SINCE_REFERENCE) - engine_derived)
    if stray:
        raise ValueError(
            "Inputs the pinned engine derives since the reference must be "
            f"engine-derived exclusions: {stray}."
        )
    not_formula_owned = sorted(
        engine_derived - formula_owned - set(ENGINE_DERIVED_SINCE_REFERENCE)
    )
    if not_formula_owned:
        raise ValueError(
            "Engine-derived exclusions must be formula-owned inputs the "
            f"reference persists: {not_formula_owned}."
        )
    restored_engine_derived = sorted(engine_derived & restored)
    if restored_engine_derived:
        raise ValueError(
            "Restored UK reference inputs cannot be engine-derived exclusions: "
            f"{restored_engine_derived}."
        )
    gap_and_engine_derived = sorted(engine_derived & actual)
    if gap_and_engine_derived:
        raise ValueError(
            "A column cannot be both a parity known gap and an engine-derived "
            f"exclusion: {gap_and_engine_derived}."
        )


def build_manifest(
    *,
    reference: dict[str, Any] | None = None,
    known_gaps_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reference = reference or _load(REFERENCE_PATH)
    known_gaps_payload = known_gaps_payload or _load(KNOWN_GAPS_PATH)
    # The ledger is still checked against the frozen enhanced-FRS facts it
    # was measured on; neither decides the required inputs any more.
    _validate_known_gaps(reference, known_gaps_payload)
    known_gaps = known_gaps_payload["known_gaps"]
    restored_required = set(known_gaps_payload["restored_required_columns"])
    engine_derived = known_gaps_payload["engine_derived_exclusions"]
    # Schema 4 (microcosm#1095): the required inputs are the ones the cut's
    # reference build carries, measured at gate time, so the manifest
    # declares only the reviewed exclusions.
    retired = RETIRED_SINCE_REFERENCE_EXCLUSIONS
    clash = sorted(set(retired) & ({*known_gaps, *engine_derived} | restored_required))
    if clash:
        raise ValueError(
            "An input retired since the reference cannot also be a known gap, an "
            f"engine-derived exclusion or a restored input: {clash}."
        )
    columns: dict[str, dict[str, str]] = {}
    for name in sorted({*known_gaps, *engine_derived, *retired}):
        exclusion = known_gaps.get(name) or engine_derived.get(name) or retired[name]
        columns[name] = {
            "status": "reviewed_exclusion",
            "reason": str(exclusion["reason"]),
            "tracking_note": str(exclusion["tracking_note"]),
        }
    candidate_source = known_gaps_payload["candidate_evidence"]["source"]
    return {
        "schema_version": 4,
        "description": (
            "Release input-coverage contract for a UK cut: every loader input "
            "the current build of the cut's line carries must be persisted "
            "with non-default signal on the reviewed share of effective "
            "population mass, unless it carries a reviewed exclusion here "
            "with its reason and tracking note (microcosm#1095)."
        ),
        "reference": {
            "kind": "current_build",
            "required_inputs": (
                "The loader inputs the current build of the cut's line "
                "carries, measured by the coverage gate's own rule; the "
                "cut's reference step records them in reference_surface.json. "
                "Until microcosm#1095 they were the populated inputs of the "
                "frozen enhanced-FRS reference."
            ),
        },
        "candidate_evidence": {
            "derived_from": KNOWN_GAPS_PATH.name,
            "filename": str(candidate_source["filename"]),
            "revision": str(candidate_source["revision"]),
            "sha256": str(candidate_source["sha256"]),
            "period": str(candidate_source["period"]),
            "tier": validate_uk_release_tier(candidate_source["tier"]),
        },
        "restoration_evidence": {
            "derived_from": KNOWN_GAPS_PATH.name,
            "required_columns": sorted(restored_required),
        },
        "effective_mass_coverage": EFFECTIVE_MASS_COVERAGE,
        "family_coverage": {
            # The geographic expansion gives every household K clones that
            # split its design weight equally (microcosm#931). Its one mass
            # record keeps the household total to the split's rounding at any
            # K, one clone included. The record's reason names no K, and the
            # stage's transform refuses a declared reason other than it, so
            # the terminal gate demands that receipt like any other stage's.
            "geographic_expand": _source_stage_family_coverage_contract(
                stage_name="geographic_expand",
                candidate_source=candidate_source,
            ),
            "cgt_incidence_clone": _source_stage_family_coverage_contract(
                stage_name="cgt_incidence_clone",
                candidate_source=candidate_source,
            ),
            "cgt_support_split": _source_stage_family_coverage_contract(
                stage_name="cgt_support_split",
                candidate_source=candidate_source,
            ),
            # The high-value home support copies whole households at equal weight
            # (microcosm#1240), the CGT support split's mass semantics.
            "high_value_home_support": _source_stage_family_coverage_contract(
                stage_name="high_value_home_support",
                candidate_source=candidate_source,
            ),
            "hmrc_cgt_gains_spine": _cgt_spine_family_coverage_contract(
                candidate_source=candidate_source,
            ),
            "hmrc_cgt_asset_type_spine": _source_stage_family_coverage_contract(
                stage_name="hmrc_cgt_asset_type_spine",
                candidate_source=candidate_source,
            ),
            "cgt_incidence_anchor": _source_stage_family_coverage_contract(
                stage_name="cgt_incidence_anchor",
                candidate_source=candidate_source,
            ),
            # The residential split conserves mass like the other CGT
            # structural stages (microcosm#1063).
            "cgt_residential_split": _source_stage_family_coverage_contract(
                stage_name="cgt_residential_split",
                candidate_source=candidate_source,
            ),
            "salary_sacrifice": _source_stage_family_coverage_contract(
                stage_name="salary_sacrifice",
                candidate_source=candidate_source,
            ),
            "private_school_attendance": _source_stage_family_coverage_contract(
                stage_name="private_school_attendance",
                candidate_source=candidate_source,
            ),
            "student_loans": _source_stage_family_coverage_contract(
                stage_name="student_loans",
                candidate_source=candidate_source,
            ),
            # The reserved income rows are a support channel funded from the
            # incumbent households (microcosm#1063): the terminal gate demands
            # their conserving receipt like any other stage's.
            "spi_income_band_donors": _source_stage_family_coverage_contract(
                stage_name="spi_income_band_donors",
                candidate_source=candidate_source,
            ),
            "hmrc_spi_income": _hmrc_family_coverage_contract(
                candidate_source=candidate_source
            ),
            # Great Britain private renters' rents are read off their BRMA's
            # list in the spine (microcosm#931); the stage rewrites rent only
            # and records its own conservation receipt.
            "private_rent": _source_stage_family_coverage_contract(
                stage_name="private_rent",
                candidate_source=candidate_source,
            ),
            # Great Britain council tax is priced at each household's drawn
            # local authority just before the WAS chain (microcosm#931); the
            # stage rewrites the bill, the rebate and the reported reduction
            # in place, keeps the paid bill from before, and records its own
            # conservation receipt.
            "council_tax_localise": _source_stage_family_coverage_contract(
                stage_name="council_tax_localise",
                candidate_source=candidate_source,
            ),
            # The WAS chain reads England and Wales home values off each
            # owner's constituency inside the stage (microcosm#931), so the
            # family carries the draw it keeps beside them; the retired
            # regional_home_values family went with that stage.
            "was_wealth": _source_stage_family_coverage_contract(
                stage_name="was_wealth",
                candidate_source=candidate_source,
            ),
            "was_lisa": _source_stage_family_coverage_contract(
                stage_name="was_lisa",
                candidate_source=candidate_source,
            ),
            "isa_subscriptions": _source_stage_family_coverage_contract(
                stage_name="isa_subscriptions",
                candidate_source=candidate_source,
            ),
            # microcosm#1095 (Y1): the UC limited capability flags, DWP's
            # admin-linked status on linked claims and the proxy elsewhere.
            "uc_limited_capability": _source_stage_family_coverage_contract(
                stage_name="uc_limited_capability",
                candidate_source=candidate_source,
            ),
            "state_pension_split": _source_stage_family_coverage_contract(
                stage_name="state_pension_split",
                candidate_source=candidate_source,
            ),
            # B1 of microcosm#1710: the housing costs element claim flag, from
            # DWP's award statement on linked claims.
            "uc_housing_costs_claim": _source_stage_family_coverage_contract(
                stage_name="uc_housing_costs_claim",
                candidate_source=candidate_source,
            ),
            # microcosm#1095 (P1): the PIP points, drawn within the stored awards.
            "pip_points": _source_stage_family_coverage_contract(
                stage_name="pip_points",
                candidate_source=candidate_source,
            ),
            "trading_allowance_receipts": _source_stage_family_coverage_contract(
                stage_name="trading_allowance_receipts",
                candidate_source=candidate_source,
            ),
            # microcosm#1095: UC's new-claimant health element draw, by claim
            # recency within the units paid the LCWRA element.
            "uc_new_claimant_draw": _source_stage_family_coverage_contract(
                stage_name="uc_new_claimant_draw",
                candidate_source=candidate_source,
            ),
            # PolicyEngine/uk-autumn-budget-dashboard-2026#316: the company cars
            # declare their household-mass receipt like every other stage.
            "company_cars": _source_stage_family_coverage_contract(
                stage_name="company_cars",
                candidate_source=candidate_source,
            ),
            "nts_bus_travel": _source_stage_family_coverage_contract(
                stage_name="nts_bus_travel",
                candidate_source=candidate_source,
            ),
            "regional_property_uprating": _source_stage_family_coverage_contract(
                stage_name="regional_property_uprating",
                candidate_source=candidate_source,
            ),
            "property_components": _source_stage_family_coverage_contract(
                stage_name="property_components",
                candidate_source=candidate_source,
            ),
            "property_purchases": _source_stage_family_coverage_contract(
                stage_name="property_purchases",
                candidate_source=candidate_source,
            ),
            "lcfs_consumption": _source_stage_family_coverage_contract(
                stage_name="lcfs_consumption",
                candidate_source=candidate_source,
            ),
            # microcosm#2040: the TV licence inputs, drawn from the LCFS
            # licence gate after Pension Credit take-up and levelled to the BBC.
            "tv_licence_holding": _source_stage_family_coverage_contract(
                stage_name="tv_licence_holding",
                candidate_source=candidate_source,
            ),
            "etb_vat": _source_stage_family_coverage_contract(
                stage_name="etb_vat",
                candidate_source=candidate_source,
            ),
            "etb_services": _source_stage_family_coverage_contract(
                stage_name="etb_services",
                candidate_source=candidate_source,
            ),
        },
        "derivation": (
            "Columns = the reviewed exclusions of efrs_parity_known_gaps.json: "
            "its known gaps, with reason "
            f"{EXCLUSION_REASON!r} and a UK_COVERAGE_PROGRESS.md tracking note, "
            "and its engine_derived_exclusions, with their own reason because "
            "the engine computes them from persisted inputs; and the inputs "
            "the current builds carry that a later build stops carrying on "
            "purpose, each a signed ruling until a promotion moves the "
            "reference past it. Every other input "
            "the cut's reference build carries is required. The gate applies "
            "one effective-mass floor to the reference and the candidate, and "
            "distributional restorations must pass it on their required "
            "source channel."
        ),
        "counts": {"reviewed_exclusion": len(columns)},
        "columns": columns,
    }


def _source_stage_family_coverage_contract(
    *,
    stage_name: str,
    candidate_source: dict[str, Any],
) -> dict[str, Any]:
    payload = _load(SOURCE_STAGES_PATH)
    stages = payload.get("stages")
    if not isinstance(stages, list):
        raise ValueError(f"{SOURCE_STAGES_PATH}: expected source stages list.")
    matches = [
        stage
        for stage in stages
        if isinstance(stage, dict) and stage.get("stage") == stage_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{SOURCE_STAGES_PATH}: expected exactly one {stage_name!r} stage."
        )
    stage = matches[0]
    operations = [
        operation
        for operation in stage.get("operations", [])
        if isinstance(operation, dict)
    ]
    declared_reasons = [
        str(operation["reason"])
        for operation in operations
        if isinstance(operation.get("reason"), str) and operation.get("reason")
    ]
    # Every source stage records its household-mass receipt under its own
    # reason (a column-writing stage records a conservation receipt: old and
    # new totals agree, declared factor 1.0), so the terminal family gate
    # asserts positively that the stage left household mass unchanged. A
    # stage that declares none has no receipt to require, and the contract
    # refuses it rather than inventing one (the first release cut failed
    # five families on a reason the generator had invented).
    if not declared_reasons:
        raise ValueError(
            f"source stage {stage_name!r} declares no "
            "record_mass_conservation_receipt operation; every spine stage "
            "records its household-mass receipt so the terminal family gate can "
            "assert the mass was conserved."
        )
    required_mass_change_reason = declared_reasons[-1]
    from microcosm.build.uk_runtime.release_input_coverage import (
        UK_FAMILY_MASS_CHANGE_SEMANTICS,
    )

    # Every spine stage conserves household mass: microcosm#1045 retired the
    # CGT band-donor stack and microcosm#1063 made the SPI income-band donors
    # a funded support channel, so no family adds mass and the validator
    # accepts no other semantics.
    mass_change_semantics = UK_FAMILY_MASS_CHANGE_SEMANTICS
    return {
        "status": "required_at_build",
        "stage": stage_name,
        "source_manifest": SOURCE_STAGES_PATH.name,
        "source_manifest_sha256": _sha256(SOURCE_STAGES_PATH),
        "base_candidate_sha256": str(candidate_source["sha256"]),
        "base_candidate_tier": validate_uk_release_tier(candidate_source["tier"]),
        "source_vintages": {
            "survey": str(stage.get("survey", "")),
            "source": str(stage.get("source", "")),
        },
        "output_weight_kind": "importance",
        "required_mass_change_reason": required_mass_change_reason,
        "mass_change_semantics": mass_change_semantics,
        "outputs": list(stage.get("outputs", [])),
        "rewrites": list(stage.get("rewrites", [])),
        "effective_mass_requirements": {},
    }


def _cgt_spine_family_coverage_contract(
    *,
    candidate_source: dict[str, Any],
) -> dict[str, Any]:
    """Emit the canonical spine-side CGT family without touching the frozen path."""

    payload = _load(SOURCE_STAGES_PATH)
    stages = payload.get("stages")
    if not isinstance(stages, list):
        raise ValueError(f"{SOURCE_STAGES_PATH}: expected source stages list.")
    matches = [
        stage
        for stage in stages
        if isinstance(stage, dict) and stage.get("stage") == "hmrc_cgt_gains_spine"
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{SOURCE_STAGES_PATH}: expected exactly one hmrc_cgt_gains_spine stage."
        )
    stage = matches[0]
    artifacts = {
        artifact["role"]: artifact
        for artifact in stage.get("artifacts", [])
        if isinstance(artifact, dict) and isinstance(artifact.get("role"), str)
    }
    operations = {
        operation["kind"]: operation
        for operation in stage.get("operations", [])
        if isinstance(operation, dict) and isinstance(operation.get("kind"), str)
    }
    required_artifacts = {
        "policy_parameters",
        "cgt_conditioning_facts",
        "capital_gains_within_band_distribution",
    }
    required_operations = {
        "verify_vendored_fact_resource",
        "taxable_income_proxy",
        "rake_allocation_targets",
        "rank_preserving_allocation",
        "within_band_draws",
        "sub_aea_remainder",
        "record_mass_conservation_receipt",
        "classify_cgt_band_facts_with_reviewed_fence",
    }
    missing_artifacts = sorted(required_artifacts - set(artifacts))
    missing_operations = sorted(required_operations - set(operations))
    if missing_artifacts or missing_operations:
        raise ValueError(
            f"{SOURCE_STAGES_PATH}: incomplete spine CGT family contract; "
            f"missing_artifacts={missing_artifacts}, "
            f"missing_operations={missing_operations}."
        )
    surface = artifacts["cgt_conditioning_facts"]
    verify = operations["verify_vendored_fact_resource"]
    fence = operations["classify_cgt_band_facts_with_reviewed_fence"]
    if verify.get("artifact_role") != "cgt_conditioning_facts":
        raise ValueError("Spine CGT verification must bind the vendored resource role.")
    if verify.get("resource") != surface.get("resource"):
        raise ValueError("Spine CGT verification must name the vendored resource.")
    if not bool(verify.get("require_before_source_read")):
        raise ValueError("Spine CGT resource must be checked before source read.")
    if bool(fence.get("calibration_permitted", True)):
        raise ValueError("Spine CGT band facts must remain fenced from calibration.")
    if not bool(surface.get("runtime_sha256_required")):
        raise ValueError("Spine CGT resource must require its runtime sha256.")
    return {
        "status": "required_at_build",
        "stage": "hmrc_cgt_gains_spine",
        "source_manifest": SOURCE_STAGES_PATH.name,
        "source_manifest_sha256": _sha256(SOURCE_STAGES_PATH),
        "base_candidate_sha256": str(candidate_source["sha256"]),
        "base_candidate_tier": validate_uk_release_tier(candidate_source["tier"]),
        "source_vintages": {
            "hmrc_surface": str(verify["source_vintage"]),
            "mapped_build_period": str(verify["mapped_build_period"]),
            "conditioning_surface": str(verify["source_vintage"]),
            "conditioning_resource": str(surface["resource"]),
            "conditioning_resource_sha256": _sha256(
                UK_PACKAGE_DIR / str(surface["resource"])
            ),
        },
        "output_weight_kind": "importance",
        "required_mass_change_reason": str(
            operations["record_mass_conservation_receipt"]["reason"]
        ),
        "calibration_permitted": bool(fence["calibration_permitted"]),
        "fact_fence_id": str(fence["fact_fence_id"]),
        "fenced_fact_count": int(fence["fenced_fact_count"]),
        "outputs": list(stage.get("outputs", [])),
        "rewrites": list(stage.get("rewrites", [])),
        "effective_mass_requirements": {},
    }


def _hmrc_family_coverage_contract(
    *,
    candidate_source: dict[str, Any],
) -> dict[str, Any]:
    from microcosm.build.source_manifest import SourceStageSpec
    from microcosm.build.uk_runtime.hmrc_source_contract import (
        assert_uk_hmrc_income_source_contract_current,
    )
    from microcosm.build.uk_runtime.spi_spine import uk_spi_support_mass_change_reason

    assert_uk_hmrc_income_source_contract_current(SOURCE_STAGES_PATH)
    payload = _load(SOURCE_STAGES_PATH)
    stages = {stage["stage"]: stage for stage in payload["stages"]}
    stage = stages["hmrc_spi_income_spine"]
    artifacts = {artifact["role"]: artifact for artifact in stage["artifacts"]}
    operations = {operation["kind"]: operation for operation in stage["operations"]}
    frs_leaves = next(
        operation
        for operation in stages["frs_hmrc_spine_leaves"]["operations"]
        if operation["kind"] == "retain_adjudicated_frs_hmrc_leaves"
    )
    prior = next(
        operation
        for operation in stages["spi_support_channel"]["operations"]
        if operation["kind"] == "allocate_zero_weight_prior_mass"
    )
    classification = operations["classify_hmrc_income_facts_with_reviewed_fences"]
    effective = operations["gate_distributional_effective_mass"]
    floor = float(effective["minimum_nondefault_mass_share"])
    if floor != EFFECTIVE_MASS_COVERAGE["minimum_nondefault_mass_share"]:
        raise ValueError(
            "HMRC source-stage effective-mass floor disagrees with the release "
            "input-coverage policy."
        )
    support_channel_column = str(effective.get("support_channel_column", ""))
    required_support_channel = str(effective.get("required_support_channel", ""))
    if support_channel_column != "person_support_channel":
        raise ValueError(
            "HMRC source-stage effective-mass gate must use person_support_channel."
        )
    if required_support_channel != "spi":
        raise ValueError(
            "HMRC source-stage effective-mass gate must require the rebuilt "
            "SPI channel."
        )
    if effective.get("mass_share_denominator") != "all_person_effective_mass":
        raise ValueError(
            "HMRC source-stage effective-mass gate must measure its signal "
            "against all person effective mass."
        )
    restored_required = set(RESTORED_REFERENCE_EFRS_REQUIRED_INPUTS)
    effective_columns = {str(column) for column in effective["columns"]}
    if effective_columns != restored_required:
        raise ValueError(
            "HMRC source-stage distributional columns disagree with the pinned "
            "restored UK reference inputs: "
            f"stage_only={sorted(effective_columns - restored_required)}, "
            f"restoration_only={sorted(restored_required - effective_columns)}."
        )
    return {
        # The stage is executable and mandatory because its two restored input
        # columns now carry hard release status. The separate restoration_status
        # truthfully retains the 208-fact adjudicated-partial-replay verdict.
        "status": "required_at_build",
        "restoration_status": str(frs_leaves["status"]),
        "stage": "hmrc_spi_income_spine",
        "source_manifest": SOURCE_STAGES_PATH.name,
        "source_manifest_sha256": _sha256(SOURCE_STAGES_PATH),
        "base_candidate_tier": validate_uk_release_tier(candidate_source["tier"]),
        "required_predecessor_stages": [
            "frs_hmrc_spine_leaves",
            # The SPI copies carry the annual income descriptors their twins
            # hold, and the income stage holds them to the drawn incomes.
            "frs_annual_income_spells",
            "spi_support_channel",
            "spi_income_band_donors",
        ],
        "source_vintages": {
            "spi_donor": str(artifacts["qrf_donor"]["vintage"]),
            "hmrc_surface": str(artifacts["published_fact_surface"]["vintage"]),
            "mapped_build_period": str(
                artifacts["published_fact_surface"]["mapped_build_period"]
            ),
            "period_mapping": str(
                artifacts["published_fact_surface"]["period_mapping"]
            ),
        },
        "spi_prior_national_household_mass_share": float(prior["share"]),
        "required_mass_change_reason": uk_spi_support_mass_change_reason(
            SourceStageSpec.from_mapping(stages["spi_support_channel"])
        ),
        "input_weight_kind": str(classification["input_weight_kind"]),
        "output_weight_kind": str(classification["output_weight_kind"]),
        "calibration_permitted": bool(classification["calibration_permitted"]),
        "required_components": list(classification["components"]),
        "required_target_count": int(classification["required_fact_count"]),
        "band_measure": str(classification["breakdown_dependency"]),
        "fact_outcome_counts": dict(classification["outcome_counts"]),
        "fact_fence_id": str(classification["fact_fence_id"]),
        "reviewed_fence_ids": [
            str(fence["fence_id"]) for fence in classification["reviewed_fences"]
        ],
        "retained_frs_constituents": {
            "full": list(frs_leaves["retained_full_constituents"]),
            "named_subsets": list(frs_leaves["retained_named_subsets"]),
            "source_absent": list(frs_leaves["source_absent_full_constituents"]),
        },
        "effective_mass_requirements": {
            str(column): {
                "status": "distributional_required",
                "minimum_nondefault_mass_share": floor,
                "support_channel_column": support_channel_column,
                "required_support_channel": required_support_channel,
                "mass_share_denominator": str(effective["mass_share_denominator"]),
            }
            for column in effective["columns"]
        },
        "promotion_rule": (
            "Gift Aid inputs count as restored only in a build whose rebuilt "
            "SPI channel clears the effective-mass floor; raw column presence "
            "alone is not restoration."
        ),
    }


def _write_or_check(path: Path, payload: dict[str, Any], *, check: bool) -> None:
    rendered = _render(payload)
    if check:
        if not path.is_file() or path.read_text(encoding="utf-8") != rendered:
            raise SystemExit(f"{path} differs from regenerated coverage facts.")
        return
    path.write_text(rendered, encoding="utf-8")


def main() -> int:
    args = _parse_args()
    reference = _load(REFERENCE_PATH)
    if args.candidate_h5 is not None:
        candidate_h5 = resolve_candidate_h5(args.candidate_h5)
        evidence = build_candidate_evidence(candidate_h5, reference=reference)
        known_gaps = build_known_gaps(evidence, reference=reference)
        _write_or_check(KNOWN_GAPS_PATH, known_gaps, check=args.check)
    else:
        known_gaps = _load(KNOWN_GAPS_PATH)
    manifest = build_manifest(reference=reference, known_gaps_payload=known_gaps)
    declared_reasons: dict[str, str] = {}
    for family_name, family in manifest.get("family_coverage", {}).items():
        reason = str(family.get("required_mass_change_reason", "")).strip()
        if not reason:
            # A family whose stage records no receipt requires none; every
            # declared reason must be unique so a receipt identifies exactly
            # one family.
            continue
        if reason in declared_reasons:
            raise ValueError(
                f"family_coverage reasons must be unique receipt identities: "
                f"{family_name!r} and {declared_reasons[reason]!r} share "
                f"{reason!r}."
            )
        declared_reasons[reason] = family_name
    _write_or_check(MANIFEST_PATH, manifest, check=args.check)
    action = "current" if args.check else "wrote"
    print(
        f"{action}: {MANIFEST_PATH} — "
        f"{manifest['counts']['reviewed_exclusion']} reviewed exclusions; the "
        "required inputs come from each cut's reference build"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
