"""Household SNAP receipt as a predictor of the ACS rows' liquid assets.

The ACS local lane's shared transfer
(:func:`~microcosm.build.us_runtime.acs_transfer.transfer_acs_inputs`) draws
``bank_account_assets``, ``bond_assets`` and ``stock_assets`` in the person
family ``model_required_numeric``, with eight other targets and with
predictors that carry no SNAP receipt (age, sex, state, the income sums,
headship, tenure). An ACS household that answers ``FS`` = yes then holds the
liquid assets of donor households like it in those predictors, which need not
receive SNAP. SNAP's asset test and the asset propensity of the take-up fill
read those assets (microcosm#1712, the three follow-ups agreed on 10
December; Part A of the 15 December plan).

This stage draws the three assets again in a call of their own whose person
family reads one more predictor, household SNAP receipt:

- **The predictor is a household fact carried to its persons, read the same
  way on both sides.** Donor rows: 1 for every person whose household holds
  an SPM unit with ``receives_snap`` true, the reported receipt the donor
  produces from annual ASEC amounts; 0 when every unit of the household is
  false; blank when none is true and one is unknown, so that row leaves the
  fit. ACS rows: 1 for every person whose household is a housing unit
  (``TYPEHUGQ`` 1) answering ``FS`` = 1, 0 when it answers 2. ``FS`` is native,
  so it is there before any fit, and the receipt anchor that follows
  (:func:`~microcosm.build.us_runtime.acs_local_receipt_anchors.with_acs_local_snap_receipt_anchor`)
  keeps ``receives_snap`` consistent with it. Group quarters (``TYPEHUGQ`` 2
  or 3) are outside ``FS``'s universe and get 0; the receipt counts them, and
  any group-quarters record that carries a code anyway, which is ignored.
- **An extension, not a shared predictor.** The predictor enters as an
  :class:`~microcosm.build.us_runtime.acs_transfer.AcsPersonPredictorExtension`
  with ``replaces=None``, scoped to the asset call's family
  (:data:`ACS_LOCAL_SNAP_ASSET_FAMILY`). It follows the shared optional
  predictors there, and only the asset call binds it into its execution
  contract: every other call keeps its contract payload and SHA-256.
- **The asset call (decision D1, the default of the plan: the three assets
  only, in a call of their own, every other target keeping today's rows,
  predictors and draws).** The shared transfer's calls run as without this
  stage and still draw the three assets in ``model_required_numeric``, so
  every other target of that family keeps its batch, seed, chain and draws.
  The shared draws of the three are then discarded, and the asset call draws
  them again on every ACS person: on the rows of the shared call that drew
  them (its donor channel), with the shared predictors and the receipt
  predictor, under a family name and so a seed of its own. Taking the three
  out of the shared family instead would rename its batches and change their
  seeds and chains, which moves the other eight targets' draws; the
  discarded draws are the cost of keeping them. Five of the eight follow the
  three in the shared family's chain, and they keep the chain they had,
  conditioned on the discarded draws, as without this stage.
- **What the asset call reads (decision D2, the default: off).**
  :data:`ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS` set to ``True`` would make the
  asset call read the shared transfer's interest, dividend, rental, estate,
  pension and IRA draws, summed as the donor's shared retirement and
  investment predictors sum them, in place of the raw ``RETP`` and ``INTP``
  answers (blank under 15, as the answers are). Its rent is the drawn
  ``rental_income``; the donor's is the survey report. It moves every ACS person's
  assets, not only those of SNAP households.

The receipt records the predictor on each side (its weighted share of
households and persons, and the households it cannot read), the asset call's
family, seed, donor rows and fits, the cells drawn again, and the weighted
share of ``FS`` = 1 and ``FS`` = 2 housing units over
:data:`ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD` in liquid assets with the
shared draws and with the asset call's. The shares are recorded, never
graded, until María sets a bar; the gate grades structure only. The
temporary predictor columns never reach the pool: they are dropped from the
asset call's frame, and the donor's is set on a copy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.acs_local_receipt_anchors import (
    ACS_FS_NO,
    ACS_FS_YES,
    ACS_SNAP_RECIPIENCY,
)
from microcosm.build.us_runtime.acs_transfer import (
    ACS_DONOR_CHANNEL_AUTO,
    ACS_TRANSFER_SURVEY_COMPONENT_INPUTS,
    ASEC_PUF_DONOR_SPINE,
    DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    AcsImputedInput,
    AcsPersonPredictorExtension,
    AcsTransferResult,
    TargetFamilies,
    acs_transfer_execution_contract_identity,
    declared_acs_transfer_target_families,
    default_acs_transfer_target_families,
    resolve_acs_donor_channel,
    transfer_acs_inputs,
)
from microcosm.frame import US_SCHEMA, Frame

__all__ = [
    "ACS_LOCAL_SNAP_ASSET_DESIGN",
    "ACS_LOCAL_SNAP_ASSET_FAMILY",
    "ACS_LOCAL_SNAP_ASSET_PREDICTORS_GATE_NAME",
    "ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE",
    "ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY",
    "ACS_LOCAL_SNAP_ASSET_PREDICTORS_METHOD",
    "ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS",
    "ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD",
    "ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY",
    "ACS_LOCAL_SNAP_ASSET_TARGETS",
    "ACS_LOCAL_SNAP_ASSET_TEMPORARY_COLUMNS",
    "ACS_LOCAL_SNAP_RECEIPT_COLUMN",
    "ACS_LOCAL_SNAP_RECEIPT_FEATURE",
    "AcsLocalSnapAssetTransferResult",
    "acs_household_snap_receipt",
    "acs_local_snap_asset_plan",
    "acs_local_snap_asset_predictor_extensions",
    "acs_local_snap_asset_predictor_signal_gate",
    "acs_local_snap_asset_targets",
    "donor_household_snap_receipt",
    "require_acs_snap_asset_donor",
    "transfer_acs_snap_asset_draws",
]

ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE = "microcosm#1712"
ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY = "acs_local_snap_asset_predictors"
ACS_LOCAL_SNAP_ASSET_PREDICTORS_GATE_NAME = "acs_local_snap_asset_predictors_signal"
ACS_LOCAL_SNAP_ASSET_PREDICTORS_METHOD = (
    "household_snap_receipt_extension_on_an_asset_call_of_their_own_v1"
)
#: Decision D1 of the 15 December plan (María's; the plan's default): the
#: three assets only, in a call of their own, every other target keeping
#: today's rows, predictors and draws.
ACS_LOCAL_SNAP_ASSET_DESIGN = (
    "redraw: the shared calls draw every target as without this stage; the "
    "three liquid assets are then discarded and drawn again on every ACS "
    "person in a call of their own whose person family also reads household "
    "SNAP receipt, so every other target keeps its batch, seed, chain and draws"
)
#: The shared plan's person family that draws the three assets.
ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY = "model_required_numeric"
#: The three liquid assets, in the shared family's order.
ACS_LOCAL_SNAP_ASSET_TARGETS: tuple[str, ...] = (
    "bank_account_assets",
    "bond_assets",
    "stock_assets",
)
#: The asset call's person family: a name of its own, so its seed is its own.
ACS_LOCAL_SNAP_ASSET_FAMILY = "liquid_assets_by_snap_receipt"
#: The receipt predictor's model-only feature name.
ACS_LOCAL_SNAP_RECEIPT_FEATURE = "__acs_transfer_household_receives_snap"
#: The temporary person column holding it on both frames.
ACS_LOCAL_SNAP_RECEIPT_COLUMN = "acs_local_household_receives_snap"
#: Decision D2 (María's default: built, measured as arm S+I, and off).
ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS = False
#: The receipt's review measure: the weighted share of FS = 1 and FS = 2
#: housing units with more than this in liquid assets. Recorded, never graded.
ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD = 3_000.0

_DRAWN_SUFFIX = "_drawn"
_SNAP = "receives_snap"
_HOUSEHOLD_KIND = "TYPEHUGQ"
_HOUSING_UNIT = 1
_HOUSEHOLD_KINDS = (1, 2, 3)
_HOUSEHOLD_ID = "household_id"
_SPM_ID = "spm_unit_id"
_HOUSEHOLD_MEMBERSHIP = "person_household_id"
_SPM_MEMBERSHIP = "person_spm_unit_id"
#: The shared combined predictors the D2 stand-ins replace, by ACS source.
_TAX_DRAW_SOURCES: tuple[str, ...] = (
    "acs_retirement_income",
    "acs_interest_dividend_rental_income",
)


def _shared_combined_predictors() -> dict[str, tuple[str, tuple[str, ...]]]:
    """Each ACS source's shared feature and donor components, from the contract."""

    identity = acs_transfer_execution_contract_identity()
    sources = cast(Mapping[str, str], identity["recipient_combined_sources"])
    components = cast(
        Mapping[str, Sequence[str]], identity["donor_combined_components"]
    )
    shared = {
        str(source): (str(feature), tuple(str(name) for name in components[feature]))
        for feature, source in sources.items()
    }
    missing = sorted(set(_TAX_DRAW_SOURCES) - set(shared))
    if missing:  # pragma: no cover - the transfer's contract moved
        raise RuntimeError(
            f"The ACS transfer contract no longer reads {missing} as combined "
            "predictors; the asset call's D2 stand-ins must be reviewed."
        )
    return {source: shared[source] for source in _TAX_DRAW_SOURCES}


_SHARED_COMBINED_PREDICTORS = _shared_combined_predictors()


def _drawn_column(source: str) -> str:
    return f"{source}{_DRAWN_SUFFIX}"


#: Every temporary column this stage can write; none may reach the pool.
ACS_LOCAL_SNAP_ASSET_TEMPORARY_COLUMNS: tuple[str, ...] = (
    ACS_LOCAL_SNAP_RECEIPT_COLUMN,
    *(_drawn_column(source) for source in _TAX_DRAW_SOURCES),
)


def acs_local_snap_asset_targets(target_families: TargetFamilies) -> tuple[str, ...]:
    """The three assets of ``target_families``'s shared family, in its order.

    Refuses a plan whose person family
    :data:`ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY` lacks one of them, and a plan
    that names one in another family: the asset call draws again what the
    shared call drew there.
    """

    person = target_families.get("person") or {}
    shared = tuple(person.get(ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY) or ())
    targets = tuple(
        target for target in shared if target in ACS_LOCAL_SNAP_ASSET_TARGETS
    )
    missing = [
        target for target in ACS_LOCAL_SNAP_ASSET_TARGETS if target not in targets
    ]
    if missing:
        raise ValueError(
            f"The SNAP asset call draws again {list(ACS_LOCAL_SNAP_ASSET_TARGETS)}, "
            f"but the shared plan's person family "
            f"{ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY!r} does not draw {missing}."
        )
    elsewhere = sorted(
        f"{entity}.{family}"
        for entity, families in target_families.items()
        for family, family_targets in families.items()
        if (entity, family) != ("person", ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY)
        and set(family_targets) & set(ACS_LOCAL_SNAP_ASSET_TARGETS)
    )
    if elsewhere:
        raise ValueError(
            f"The shared plan also names a liquid asset in {elsewhere}; the SNAP "
            "asset call draws again only what the shared family drew."
        )
    return targets


def acs_local_snap_asset_plan(
    target_families: TargetFamilies,
) -> dict[str, dict[str, tuple[str, ...]]]:
    """The asset call's plan: its own person family with the three assets."""

    return {
        "person": {
            ACS_LOCAL_SNAP_ASSET_FAMILY: acs_local_snap_asset_targets(target_families)
        }
    }


def acs_local_snap_asset_predictor_extensions(
    *,
    reads_tax_draws: bool = ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS,
) -> tuple[AcsPersonPredictorExtension, ...]:
    """The asset call's extensions: the receipt predictor, and D2's stand-ins.

    The receipt predictor follows the shared optional predictors
    (``replaces=None``). With ``reads_tax_draws``, two stand-ins replace the
    shared retirement and investment predictors: they sum the same donor
    components (read from the transfer's contract, so they cannot drift),
    and on ACS rows they read the sums of the transferred draws.
    """

    receipt = AcsPersonPredictorExtension(
        feature=ACS_LOCAL_SNAP_RECEIPT_FEATURE,
        donor_components=(ACS_LOCAL_SNAP_RECEIPT_COLUMN,),
        recipient_source=ACS_LOCAL_SNAP_RECEIPT_COLUMN,
        families=(ACS_LOCAL_SNAP_ASSET_FAMILY,),
        replaces=None,
    )
    if not reads_tax_draws:
        return (receipt,)
    return (
        receipt,
        *(
            AcsPersonPredictorExtension(
                feature=f"{feature}{_DRAWN_SUFFIX}",
                donor_components=components,
                recipient_source=_drawn_column(source),
                families=(ACS_LOCAL_SNAP_ASSET_FAMILY,),
                replaces=feature,
            )
            for source, (feature, components) in _SHARED_COMBINED_PREDICTORS.items()
        ),
    )


def _numbers(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def _number_columns(table: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """``columns`` of ``table`` as one float matrix, a column per name."""

    return np.column_stack([_numbers(table[column]) for column in columns])


def _receipt_flags(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """``receives_snap`` per SPM unit as (true, unknown); refuses other codes."""

    unknown = values.isna().to_numpy(dtype=bool)
    present = values[~unknown]
    if pd.api.types.is_bool_dtype(present.dtype):
        flags = present.to_numpy(dtype=bool)
    else:
        if (
            present.dtype == object
            and present.map(lambda value: isinstance(value, (bool, np.bool_))).all()
        ):
            flags = present.to_numpy(dtype=bool)
        elif pd.api.types.is_numeric_dtype(present.dtype):
            codes = present.to_numpy(dtype=np.float64)
            if not np.isin(codes, (0.0, 1.0)).all():
                raise ValueError(
                    f"Donor {_SNAP!r} holds numeric codes other than 0 and 1; "
                    "the SNAP asset predictor reads reported receipt as a flag."
                )
            flags = codes == 1.0
        else:
            raise ValueError(
                f"Donor {_SNAP!r} has dtype {values.dtype}; the SNAP asset "
                "predictor reads reported receipt as a Boolean flag."
            )
    true = np.zeros(len(values), dtype=bool)
    true[~unknown] = flags
    return true, unknown


def require_acs_snap_asset_donor(donor: Frame) -> None:
    """Refuse, before any fetch or fit, a donor without readable SNAP receipt."""

    if donor.schema != US_SCHEMA:
        raise ValueError("The SNAP asset predictor requires the US schema.")
    spm = donor.table("spm_unit")
    if _SNAP not in spm:
        raise ValueError(
            f"The donor's SPM units carry no {_SNAP!r}, which the SNAP asset "
            f"predictor reads ({ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE})."
        )
    true, unknown = _receipt_flags(spm[_SNAP])
    if not true.any() or (true | unknown).all():
        raise ValueError(
            f"The donor's {_SNAP!r} is never true or never false on a known "
            "unit, so household SNAP receipt carries no signal to the asset fit."
        )


def _positions(ids: pd.Series, keys: pd.Series, *, what: str) -> np.ndarray:
    positions = pd.Index(ids.to_numpy()).get_indexer(keys.to_numpy())
    if (positions < 0).any():
        raise ValueError(
            f"{int((positions < 0).sum())} person(s) belong to a {what} outside "
            f"the {what} table."
        )
    return positions


def donor_household_snap_receipt(donor: Frame) -> np.ndarray:
    """Per donor person: household SNAP receipt as 1.0, 0.0 or blank.

    1.0 when the person's household holds an SPM unit with ``receives_snap``
    true; 0.0 when every unit of the household is false; ``NaN`` when none is
    true and one is unknown, so the row leaves every fit that reads it.
    """

    require_acs_snap_asset_donor(donor)
    spm = donor.table("spm_unit")
    person = donor.table("person")
    true, unknown = _receipt_flags(spm[_SNAP])
    units = _positions(spm[_SPM_ID], person[_SPM_MEMBERSHIP], what="SPM unit")
    codes, _ = pd.factorize(person[_HOUSEHOLD_MEMBERSHIP].to_numpy())
    households = int(codes.max()) + 1 if len(codes) else 0
    any_true = np.bincount(codes, weights=true[units], minlength=households) > 0
    any_unknown = np.bincount(codes, weights=unknown[units], minlength=households) > 0
    return np.where(
        any_true[codes], 1.0, np.where(any_unknown[codes], np.nan, 0.0)
    ).astype(np.float64)


@dataclass(frozen=True)
class _AcsReceipt:
    """FS read per ACS household and carried to its persons."""

    household_value: np.ndarray  # per household: 1.0 or 0.0
    housing_unit: np.ndarray  # per household
    group_quarters_coded: np.ndarray  # per household: GQ with an FS code
    person_household: np.ndarray  # per person: position in the household table

    @property
    def person_value(self) -> np.ndarray:
        return self.household_value[self.person_household]


def _acs_receipt(frame: Frame) -> _AcsReceipt:
    if frame.schema != US_SCHEMA:
        raise ValueError("The SNAP asset predictor requires the US schema.")
    household = frame.table("household")
    person = frame.table("person")
    absent = [
        column
        for column in (_HOUSEHOLD_ID, _HOUSEHOLD_KIND, ACS_SNAP_RECIPIENCY)
        if column not in household
    ]
    if absent:
        raise ValueError(
            f"The SNAP asset predictor reads ACS household column(s) {absent}."
        )
    kinds = _numbers(household[_HOUSEHOLD_KIND])
    unknown = int((~np.isin(kinds, _HOUSEHOLD_KINDS)).sum())
    if unknown:
        raise ValueError(
            f"{unknown} ACS household(s) have no {_HOUSEHOLD_KIND} 1/2/3, so "
            f"{ACS_SNAP_RECIPIENCY} cannot be scoped to housing units."
        )
    fs = _numbers(household[ACS_SNAP_RECIPIENCY])
    housing_unit = kinds == _HOUSING_UNIT
    invalid = int((housing_unit & ~np.isin(fs, (ACS_FS_YES, ACS_FS_NO))).sum())
    if invalid:
        raise ValueError(
            f"{invalid} ACS housing-unit household(s) carry {ACS_SNAP_RECIPIENCY} "
            f"outside {ACS_FS_YES} (yes) / {ACS_FS_NO} (no); a blank is refused, "
            "not read as no."
        )
    return _AcsReceipt(
        household_value=(housing_unit & (fs == ACS_FS_YES)).astype(np.float64),
        housing_unit=housing_unit,
        group_quarters_coded=~housing_unit & ~np.isnan(fs),
        person_household=_positions(
            household[_HOUSEHOLD_ID], person[_HOUSEHOLD_MEMBERSHIP], what="household"
        ),
    )


def acs_household_snap_receipt(frame: Frame) -> np.ndarray:
    """Per ACS person: 1.0 in a housing unit answering ``FS`` = 1, else 0.0.

    Group quarters are 0.0: ``FS`` is a housing-unit item. A housing unit
    without a readable ``FS`` (1 or 2) is refused, never read as no.
    """

    return _acs_receipt(frame).person_value


def _share(mask: np.ndarray, weights: np.ndarray) -> float | None:
    total = float(weights.sum())
    return float(weights[mask].sum()) / total if total > 0 else None


def _household_weights(frame: Frame) -> np.ndarray:
    return np.asarray(frame.weights_for("household").values, dtype=np.float64)


def _person_household_weights(frame: Frame) -> np.ndarray:
    household = frame.table("household")
    person = frame.table("person")
    positions = _positions(
        household[_HOUSEHOLD_ID], person[_HOUSEHOLD_MEMBERSHIP], what="household"
    )
    return _household_weights(frame)[positions]


def _acs_predictor_receipt(frame: Frame, receipt: _AcsReceipt) -> dict[str, Any]:
    weights = _household_weights(frame)
    person_weights = weights[receipt.person_household]
    yes = receipt.household_value == 1.0
    group_quarters = ~receipt.housing_unit
    return {
        "households": int(len(weights)),
        "housing_unit_households": int(receipt.housing_unit.sum()),
        "fs_yes_households": int(yes.sum()),
        "group_quarters_households": int(group_quarters.sum()),
        "group_quarters_households_with_fs_code_ignored": int(
            receipt.group_quarters_coded.sum()
        ),
        "persons": int(len(person_weights)),
        "persons_with_receipt": int((receipt.person_value == 1.0).sum()),
        "group_quarters_persons_at_zero": int(
            group_quarters[receipt.person_household].sum()
        ),
        "weighted_share_of_housing_unit_households": (
            _share(yes[receipt.housing_unit], weights[receipt.housing_unit])
        ),
        "weighted_share_of_persons": _share(
            receipt.person_value == 1.0, person_weights
        ),
        "weights": "ACS household design weights",
    }


def _donor_predictor_receipt(
    fit_donor: Frame, values: np.ndarray, *, channel: str | None
) -> dict[str, Any]:
    person = fit_donor.table("person")
    codes, _ = pd.factorize(person[_HOUSEHOLD_MEMBERSHIP].to_numpy())
    # Every person of a household carries its value; take the first.
    _, first = np.unique(codes, return_index=True)
    households = int(len(first))
    household_values = values[first]
    person_weights = _person_household_weights(fit_donor)
    household_weights = person_weights[first]
    known = ~np.isnan(household_values)
    known_persons = ~np.isnan(values)
    return {
        "rows": "the asset call's fit rows",
        "resolved_donor_channel": channel,
        "households": households,
        "households_with_receipt": int((household_values == 1.0).sum()),
        "households_unknown": int((~known).sum()),
        "persons": int(len(values)),
        "persons_with_receipt": int((values == 1.0).sum()),
        "persons_unknown": int((~known_persons).sum()),
        "weighted_share_of_known_households": _share(
            household_values[known] == 1.0, household_weights[known]
        ),
        "weighted_share_of_known_persons": _share(
            values[known_persons] == 1.0, person_weights[known_persons]
        ),
        "weights": "the donor's household weights",
    }


def _liquid_asset_shares(frame: Frame, receipt: _AcsReceipt) -> dict[str, Any]:
    """FS = 1 and FS = 2 housing units over the review threshold, weighted."""

    person = frame.table("person")
    liquid = np.nan_to_num(
        _number_columns(person, ACS_LOCAL_SNAP_ASSET_TARGETS), nan=0.0
    ).sum(axis=1)
    households = len(receipt.household_value)
    held = np.bincount(receipt.person_household, weights=liquid, minlength=households)
    weights = _household_weights(frame)
    fs = _numbers(frame.table("household")[ACS_SNAP_RECIPIENCY])
    shares: dict[str, Any] = {}
    for label, code in (("fs_yes", ACS_FS_YES), ("fs_no", ACS_FS_NO)):
        rows = receipt.housing_unit & (fs == code)
        shares[label] = {
            "households": int(rows.sum()),
            "weighted_share_over_threshold": _share(
                held[rows] > ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD, weights[rows]
            ),
            "weighted_share_with_any": _share(held[rows] > 0.0, weights[rows]),
        }
    return shares


def _in_family(name: object, family: str) -> bool:
    """Whether ``name`` is ``family`` or one of the transfer's batches of it."""

    return isinstance(name, str) and (
        name == family or name.startswith(f"{family}__batch_")
    )


def _shared_entries(
    shared: AcsTransferResult, targets: Sequence[str], *, persons: int
) -> dict[str, AcsImputedInput]:
    """The shared call's record of each asset; refuses a partial draw."""

    entries: dict[str, AcsImputedInput] = {}
    for item in shared.imputed_inputs:
        if item.column in targets:
            if item.column in entries:
                raise ValueError(
                    f"The shared transfer recorded {item.column!r} twice; the "
                    "SNAP asset call cannot tell which draw it replaces."
                )
            entries[item.column] = item
    for target in targets:
        item = entries.get(target)
        if item is None:
            raise ValueError(
                f"The shared transfer recorded no draw of {target!r}; the SNAP "
                "asset call draws again only what the shared call drew."
            )
        if item.entity != "person" or not _in_family(
            item.family, ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY
        ):
            raise ValueError(
                f"The shared transfer drew {target!r} in {item.entity}."
                f"{item.family}, not in person.{ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY}."
            )
        if item.imputed_recipient_rows != persons or item.unmodeled_recipient_rows:
            raise ValueError(
                f"The shared transfer drew {target!r} on "
                f"{item.imputed_recipient_rows} of {persons} ACS persons; the "
                "SNAP asset call draws every ACS person again, so it needs a "
                "shared draw on each."
            )
    return entries


def _drawn_sums(frame: Frame) -> dict[str, np.ndarray]:
    """D2: the shared transfer's draws summed as the donor's predictors are.

    Blank where the ACS answer is blank (under 15), so the asset call's
    availability patterns keep their rows.
    """

    person = frame.table("person")
    sums: dict[str, np.ndarray] = {}
    for source, (_feature, donor_components) in _SHARED_COMBINED_PREDICTORS.items():
        # ACS rows hold the drawn input, not the raw survey column.
        components = [
            ACS_TRANSFER_SURVEY_COMPONENT_INPUTS.get(column, column)
            for column in donor_components
        ]
        absent = [column for column in (source, *components) if column not in person]
        if absent:
            raise ValueError(
                f"The SNAP asset call's drawn {source!r} needs the transferred "
                f"column(s) {absent} on ACS rows."
            )
        parts = _number_columns(person, components)
        answer = _numbers(person[source])
        answered = ~np.isnan(answer)
        if np.isnan(parts[answered]).any():
            raise ValueError(
                f"The SNAP asset call's drawn {source!r} found a blank "
                "transferred component on an ACS row that answers it."
            )
        sums[_drawn_column(source)] = np.where(answered, parts.sum(axis=1), np.nan)
    return sums


@dataclass(frozen=True)
class AcsLocalSnapAssetTransferResult:
    """The shared transfer with the three assets drawn again, and the receipt."""

    transfer: AcsTransferResult
    receipt: Mapping[str, Any]


def transfer_acs_snap_asset_draws(
    shared: AcsTransferResult,
    donor: Frame,
    *,
    seed: int,
    target_families: TargetFamilies | None = None,
    donor_spine: str = ASEC_PUF_DONOR_SPINE,
    donor_channel: str | None = ACS_DONOR_CHANNEL_AUTO,
    n_estimators: int = 100,
    max_targets_per_fit: int = DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    reads_tax_draws: bool = ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS,
) -> AcsLocalSnapAssetTransferResult:
    """Draw the three liquid assets again with household SNAP receipt (D1).

    ``shared`` is the shared transfer's result on the ACS-only frame (both
    calls under the tax-scale predictors), whose plan ``target_families`` drew
    the three assets in :data:`ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY` on every
    ACS person. Their draws are discarded and the asset call draws them again
    on ``donor_channel``, the channel the shared call that drew them was
    given, with ``seed`` and the other options of the shared calls; its
    result must resolve the same donor rows. The other arguments are those of
    :func:`~microcosm.build.us_runtime.acs_transfer.transfer_acs_inputs`.

    Returns:
        The shared transfer with the asset call's frame (no temporary column),
        the asset call's imputed-input records in place of the shared call's
        for the three assets, the fit records of both, the shared deferred
        inputs and resolved channel, and the receipt.

    Raises:
        ValueError: If the plan does not draw the three assets in the shared
            family, the shared call did not draw each on every ACS person, the
            donor or the ACS frame cannot give the predictor, the asset call
            resolves other donor rows, or whatever the asset call refuses.
    """

    plan = (
        target_families
        if target_families is not None
        else default_acs_transfer_target_families(donor)
    )
    targets = acs_local_snap_asset_targets(plan)
    frame = shared.frame
    persons = frame.n("person")
    entries = _shared_entries(shared, targets, persons=persons)
    shared_channels = {entries[target].donor_channel for target in targets}
    if len(shared_channels) != 1:
        raise ValueError(
            "The shared transfer drew the three assets on different donor rows."
        )
    (shared_channel,) = shared_channels
    acs = _acs_receipt(frame)
    acs_receipt = _acs_predictor_receipt(frame, acs)
    donor_values = donor_household_snap_receipt(donor)
    extended_donor = donor.with_columns(
        "person", **{ACS_LOCAL_SNAP_RECEIPT_COLUMN: donor_values}
    )
    # The transfer resolves the same rows from the same request, so a call
    # that would fit elsewhere is refused before any fit.
    fit_donor, resolved = resolve_acs_donor_channel(extended_donor, donor_channel)
    if resolved != shared_channel:
        raise ValueError(
            f"The SNAP asset call would fit on donor rows {resolved!r}, not on "
            f"the shared call's {shared_channel!r}."
        )
    donor_receipt = _donor_predictor_receipt(
        fit_donor,
        np.asarray(
            fit_donor.table("person")[ACS_LOCAL_SNAP_RECEIPT_COLUMN], dtype=np.float64
        ),
        channel=resolved,
    )
    del fit_donor, donor_values
    before = _liquid_asset_shares(frame, acs)
    extensions = acs_local_snap_asset_predictor_extensions(
        reads_tax_draws=reads_tax_draws
    )
    columns: dict[str, np.ndarray] = {ACS_LOCAL_SNAP_RECEIPT_COLUMN: acs.person_value}
    if reads_tax_draws:
        columns.update(_drawn_sums(frame))
    person = frame.table("person").drop(columns=list(targets))
    recipient = frame.replace_tables(person=person.assign(**columns))
    del person, columns
    asset = transfer_acs_inputs(
        recipient,
        extended_donor,
        target_families=acs_local_snap_asset_plan(plan),
        donor_spine=donor_spine,
        donor_channel=donor_channel,
        seed=seed,
        n_estimators=n_estimators,
        max_targets_per_fit=max_targets_per_fit,
        person_predictor_extensions=extensions,
    )
    del recipient, extended_donor
    if asset.resolved_donor_channel != resolved:  # pragma: no cover - guard
        raise RuntimeError(
            f"The SNAP asset call resolved {asset.resolved_donor_channel!r} after "
            f"{resolved!r} was resolved from the same request."
        )
    asset_entries = {item.column: item for item in asset.imputed_inputs}
    unrecorded = [target for target in targets if target not in asset_entries]
    if unrecorded:  # pragma: no cover - the transfer records every target
        raise RuntimeError(f"The SNAP asset call recorded no draw of {unrecorded}.")
    result_person = asset.frame.table("person")
    left = [
        column
        for column in ACS_LOCAL_SNAP_ASSET_TEMPORARY_COLUMNS
        if column in result_person
    ]
    redrawn = asset.frame.replace_tables(person=result_person.drop(columns=left))
    del result_person
    after = _liquid_asset_shares(redrawn, acs)
    receipt: dict[str, Any] = {
        "issue": ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE,
        "method": ACS_LOCAL_SNAP_ASSET_PREDICTORS_METHOD,
        "design": ACS_LOCAL_SNAP_ASSET_DESIGN,
        "reads_tax_draws": bool(reads_tax_draws),
        "family": ACS_LOCAL_SNAP_ASSET_FAMILY,
        "targets": list(targets),
        "shared_family": ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY,
        "extensions": [extension.identity() for extension in extensions],
        "requested_donor_channel": donor_channel,
        "resolved_donor_channel": asset.resolved_donor_channel,
        "shared_donor_channel": shared_channel,
        "fits": len(asset.fit_records),
        "acs_persons": int(persons),
        "drawn_again": {
            target: {
                "shared_family": entries[target].family,
                "shared_seed": int(entries[target].seed),
                "shared_rows": int(entries[target].imputed_recipient_rows),
                "family": asset_entries[target].family,
                "seed": int(asset_entries[target].seed),
                "rows": int(asset_entries[target].imputed_recipient_rows),
                "unmodeled_rows": int(asset_entries[target].unmodeled_recipient_rows),
            }
            for target in targets
        },
        "predictor": {
            "feature": ACS_LOCAL_SNAP_RECEIPT_FEATURE,
            "acs": acs_receipt,
            "donor": donor_receipt,
            "rule": (
                "1 for every person of a household with SNAP receipt: an SPM "
                "unit with receives_snap true on donor rows, a housing unit "
                "answering FS = 1 on ACS rows; group quarters 0 on ACS rows; "
                "blank on donor rows when no unit is true and one is unknown"
            ),
        },
        "liquid_assets": {
            "assets": list(ACS_LOCAL_SNAP_ASSET_TARGETS),
            "threshold": ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD,
            "shared_draws": before,
            "asset_call_draws": after,
            "graded": False,
        },
    }
    del frame
    imputed_inputs = tuple(
        item for item in shared.imputed_inputs if item.column not in targets
    ) + tuple(asset.imputed_inputs)
    return AcsLocalSnapAssetTransferResult(
        transfer=AcsTransferResult(
            frame=redrawn,
            imputed_inputs=imputed_inputs,
            fit_records=tuple(shared.fit_records) + tuple(asset.fit_records),
            deferred_inputs=tuple(shared.deferred_inputs),
            resolved_donor_channel=shared.resolved_donor_channel,
        ),
        receipt=receipt,
    )


def _predictor_failures(predictor: object) -> list[str]:
    if not isinstance(predictor, Mapping):
        return ["The receipt records no SNAP receipt predictor."]
    failures: list[str] = []
    acs = predictor.get("acs")
    acs = acs if isinstance(acs, Mapping) else {}
    housing = acs.get("housing_unit_households")
    yes = acs.get("fs_yes_households")
    if not isinstance(housing, int) or not isinstance(yes, int):
        failures.append("The receipt records no FS count of ACS housing units.")
    elif not 0 < yes < housing:
        failures.append(
            f"{yes} of {housing} ACS housing units answer FS = 1: the predictor "
            "is constant on ACS rows."
        )
    donor = predictor.get("donor")
    donor = donor if isinstance(donor, Mapping) else {}
    households = donor.get("households")
    unknown = donor.get("households_unknown")
    receipt = donor.get("households_with_receipt")
    if not all(isinstance(value, int) for value in (households, unknown, receipt)):
        failures.append("The receipt records no donor count of the predictor.")
    elif not 0 < receipt < households - unknown:
        failures.append(
            f"{receipt} of {households - unknown} known donor households receive "
            "SNAP: the predictor is constant on the fit rows."
        )
    return failures


def acs_local_snap_asset_predictor_signal_gate(
    frame: Frame,
    *,
    receipt: Mapping[str, Any] | None,
    target_families: TargetFamilies | None = None,
) -> GateResult:
    """Fail on a structural break of the SNAP asset call.

    Fails unless ``receipt`` shows this method and design with the
    extensions of :data:`ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS`; the three
    assets of ``target_families`` (the declared shared plan by default) drawn
    again on every ACS person the shared call drew, in the asset call's own
    family, on the donor rows of the shared call; the predictor read on both
    sides with both values; and unless ``frame`` carries no temporary
    column. The liquid-asset shares are details, never graded.
    """

    failures: list[str] = []
    details: dict[str, Any] = {
        "threshold": ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD,
    }
    person = frame.table("person")
    left = [
        column for column in ACS_LOCAL_SNAP_ASSET_TEMPORARY_COLUMNS if column in person
    ]
    details["temporary_columns_on_frame"] = left
    if left:
        failures.append(
            f"The frame still carries the temporary SNAP asset column(s) {left}."
        )
    if not isinstance(receipt, Mapping):
        failures.append("No SNAP asset predictor receipt was recorded.")
        return GateResult(
            name=ACS_LOCAL_SNAP_ASSET_PREDICTORS_GATE_NAME,
            passed=False,
            failures=tuple(failures),
            details=details,
        )
    for key, expected in (
        ("method", ACS_LOCAL_SNAP_ASSET_PREDICTORS_METHOD),
        ("design", ACS_LOCAL_SNAP_ASSET_DESIGN),
        ("reads_tax_draws", ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS),
    ):
        if receipt.get(key) != expected:
            failures.append(
                f"The receipt's {key} {receipt.get(key)!r} is not {expected!r}."
            )
    # Checked on its own: the spine-blindness guard reads an iterated "family"
    # key as a fragment of the family entity's spine column.
    asset_family = receipt.get("family")
    if asset_family != ACS_LOCAL_SNAP_ASSET_FAMILY:
        failures.append(
            f"The receipt's family {asset_family!r} is not "
            f"{ACS_LOCAL_SNAP_ASSET_FAMILY!r}."
        )
    expected_extensions = [
        extension.identity()
        for extension in acs_local_snap_asset_predictor_extensions()
    ]
    if receipt.get("extensions") != expected_extensions:
        failures.append(
            "The receipt's predictor extensions are not this module's for the "
            "reviewed design."
        )
    plan = (
        target_families
        if target_families is not None
        else declared_acs_transfer_target_families()
    )
    try:
        targets = list(acs_local_snap_asset_targets(plan))
    except ValueError as exc:
        failures.append(str(exc))
        targets = list(ACS_LOCAL_SNAP_ASSET_TARGETS)
    if receipt.get("targets") != targets:
        failures.append(
            f"The asset call drew {receipt.get('targets')}, not the plan's {targets}."
        )
    channels = (
        receipt.get("resolved_donor_channel"),
        receipt.get("shared_donor_channel"),
    )
    if "resolved_donor_channel" not in receipt or channels[0] != channels[1]:
        failures.append(
            f"The asset call fitted on donor rows {channels[0]!r}, not on the "
            f"shared call's {channels[1]!r}."
        )
    persons = receipt.get("acs_persons")
    drawn = receipt.get("drawn_again")
    drawn = drawn if isinstance(drawn, Mapping) else {}
    for target in targets:
        entry = drawn.get(target)
        entry = entry if isinstance(entry, Mapping) else {}
        if not isinstance(persons, int) or persons <= 0:
            failures.append("The receipt records no ACS persons.")
            break
        shared_family = entry.get("shared_family")
        if not _in_family(shared_family, ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY):
            failures.append(
                f"{target}: the receipt's shared_family {shared_family!r} is not "
                f"{ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY!r} or one of its batches."
            )
        drawn_family = entry.get("family")
        if not _in_family(drawn_family, ACS_LOCAL_SNAP_ASSET_FAMILY):
            failures.append(
                f"{target}: the receipt's family {drawn_family!r} is not "
                f"{ACS_LOCAL_SNAP_ASSET_FAMILY!r} or one of its batches."
            )
        if entry.get("shared_rows") != persons or entry.get("rows") != persons:
            failures.append(
                f"{target}: drawn again on {entry.get('rows')} of {persons} ACS "
                f"persons (the shared call drew {entry.get('shared_rows')})."
            )
        if entry.get("unmodeled_rows") != 0:
            failures.append(
                f"{target}: {entry.get('unmodeled_rows')} ACS person(s) left "
                "without a draw."
            )
    failures.extend(_predictor_failures(receipt.get("predictor")))
    details["predictor"] = receipt.get("predictor")
    details["liquid_assets"] = receipt.get("liquid_assets")
    return GateResult(
        name=ACS_LOCAL_SNAP_ASSET_PREDICTORS_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )
