"""ACS answers on the donor's tax scale, as predictors of the shared transfer.

The ACS local lane's shared transfer
(:func:`~microcosm.build.us_runtime.acs_transfer.transfer_acs_inputs`) draws
an ACS person's tax inputs from a model fitted on donor rows. Three of its
optional predictors are tax-return amounts on donor rows and survey answers
on ACS rows (``donor_combined_components`` and ``recipient_combined_sources``
of :func:`~microcosm.build.us_runtime.acs_transfer.acs_transfer_execution_contract_identity`):
the retirement predictor sums five pension and IRA leaves on the donor and is
ACS ``RETP`` on ACS rows; the investment predictor sums six interest,
dividend, rental and estate leaves and is ACS ``INTP``; the Social Security
predictor sums four leaves and is ACS ``SSP``. An ACS person who answers
zero draws as a donor row with none of what the predictor sums
(microcosm#2022). On the 5 December staging, the inputs many people hold in
small amounts started shortest on ACS rows: their taxable interest summed to
0.45 of the donor rows', taxable private pensions to 0.57 and IRA
distributions to 0.51.

This stage puts each ACS answer on the donor's scale before the shared
transfer (design (a) of the 10 December plan), in a temporary person column
the shared call reads through its opt-in predictor extension
(:class:`~microcosm.build.us_runtime.acs_transfer.AcsPersonPredictorExtension`),
which stands in for the shared predictor. The transfer's model, targets and
execution contract are otherwise unchanged, and a call without the
extensions keeps its predictors, seeds, draws and contract SHA-256 byte for
byte.

The stand-ins serve the tax inputs alone (decision 2, tax-only, 11
December): the person family ``puf_tax_itemization`` reads them
(:data:`ACS_LOCAL_TAX_SCALE_FAMILIES`). The shared call is made as two calls
(:func:`transfer_acs_inputs_on_tax_scale`). The tax call fits the person and
tax-unit ``puf_tax_itemization`` families
(:data:`ACS_LOCAL_TAX_SCALE_TAX_FAMILIES`) on every donor row
(:data:`ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL`), the rows the alignment reads.
The other call fits every other family of the plan as the single call did:
on the requested channel, with the shared predictors. Each family draws as
it would in one call with its own set-up: its seed, donor rows and
predictors do not depend on the other families of its call, and no target of
either call is a predictor of the other.

- **Rows.** ACS persons with a value in the source column; a blank (under
  15) stays blank, so the transfer's availability patterns keep their rows.
  Donor: the rows :func:`~microcosm.build.us_runtime.acs_transfer.resolve_acs_donor_channel`
  returns for the shared call's channel, aged 15 and over, with the sum of
  the shared components as the transfer computes it (a missing component
  makes the row's sum missing).
- **Weights.** The fit's own person weights on the donor; each ACS person's
  household design weight.
- **Cells.** State, age band and tax-unit role. A cell whose donor rows have
  a Kish effective sample size under :data:`ACS_LOCAL_TAX_SCALE_MIN_DONOR_ESS`
  takes the census division's donor rows, and then the nation's; the receipt
  counts the cells at each level.
- **Each side of zero on its own.** A reporter keeps their sign and their
  order: the ACS people with a positive answer take the top of the donor's
  positive amounts in the cell by weighted mid-rank, through the inverse of
  the donor's weighted distribution, so every aligned value is a donor
  value; the same for negative answers and the donor's negative amounts.
  Where the donor's weighted non-zero share in the cell is above the ACS
  share, zero-reporters are promoted until the shares match (to within half
  a row's weight) and take the ranks nearest zero that the reporters leave
  free. Where it is below, nobody is promoted and nobody loses a reported
  amount.
- **Who is promoted.** A zero-reporter's class (age band, earnings band on
  wages plus self-employment, and role, over the nation) gives
  ``r = max(0, donor share - ACS share) / (1 - ACS share)``. Within a cell,
  zero-reporters are taken in decreasing order of ``log r + Gumbel(u)``,
  weighted sampling without replacement. ``u`` is a seeded blake2b uniform
  keyed on the tax unit (:data:`ACS_LOCAL_TAX_SCALE_DRAW_KEY_FORMAT`, the
  key of the ACS local ACA take-up draws), with its own stream per
  predictor, so spouses share it. A second stream splits the promoted
  between the two sides of zero in proportion to the donor's excess on each.

The ACS answers themselves are not changed and nothing new is exported: the
temporary columns are dropped from the tax call's result
(:func:`without_acs_tax_scale_predictors`) before the other call. Group
families (tax unit and SPM unit) keep the shared predictors, as the extension
is for person families; the receipt records them, and its ``split`` entry
records each call's families and donor rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import (
    ACS_DEFERRED_GEOGRAPHY_INPUTS,
    ACS_DONOR_CHANNEL_AUTO,
    ACS_TAX_UNIT_ROLES,
    ASEC_PUF_DONOR_SPINE,
    DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    AcsPersonPredictorExtension,
    AcsTransferResult,
    TargetFamilies,
    acs_transfer_execution_contract_identity,
    declared_acs_transfer_target_families,
    default_acs_transfer_target_families,
    resolve_acs_donor_channel,
    transfer_acs_inputs,
)
from microcosm.build.us_runtime.esi_premiums import load_meps_ic_esi_premium_cells
from microcosm.frame import US_SCHEMA, Frame

__all__ = [
    "ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES",
    "ACS_LOCAL_TAX_SCALE_ALIGN_SOCIAL_SECURITY",
    "ACS_LOCAL_TAX_SCALE_COLUMNS",
    "ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL",
    "ACS_LOCAL_TAX_SCALE_FAMILIES",
    "ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE",
    "ACS_LOCAL_TAX_SCALE_MIN_DONOR_ESS",
    "ACS_LOCAL_TAX_SCALE_PREDICTORS_GATE_NAME",
    "ACS_LOCAL_TAX_SCALE_PREDICTORS_ISSUE",
    "ACS_LOCAL_TAX_SCALE_PREDICTORS_KEY",
    "ACS_LOCAL_TAX_SCALE_PREDICTORS_METHOD",
    "ACS_LOCAL_TAX_SCALE_PREDICTOR_EXTENSIONS",
    "ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE",
    "ACS_LOCAL_TAX_SCALE_REVIEW_BAR",
    "ACS_LOCAL_TAX_SCALE_SOCIAL_SECURITY_SOURCE",
    "ACS_LOCAL_TAX_SCALE_TAX_FAMILIES",
    "AcsLocalTaxScalePredictorsResult",
    "AcsLocalTaxScaleTransferCall",
    "AcsLocalTaxScaleTransferResult",
    "acs_local_tax_scale_column",
    "acs_local_tax_scale_predictor_extensions",
    "acs_local_tax_scale_predictor_families",
    "acs_local_tax_scale_predictor_signal_gate",
    "acs_local_tax_scale_split_plan",
    "acs_local_tax_scale_transfer_calls",
    "align_acs_tax_scale_predictors",
    "transfer_acs_inputs_on_tax_scale",
    "without_acs_tax_scale_predictors",
]

ACS_LOCAL_TAX_SCALE_PREDICTORS_ISSUE = "microcosm#2022"
ACS_LOCAL_TAX_SCALE_PREDICTORS_KEY = "acs_local_tax_scale_predictors"
ACS_LOCAL_TAX_SCALE_PREDICTORS_GATE_NAME = "acs_local_tax_scale_predictors_signal"
ACS_LOCAL_TAX_SCALE_PREDICTORS_METHOD = (
    "within_cell_weighted_rank_onto_the_fit_donor_with_keyed_promotion_v1"
)
#: Decision 1 of the 10 December plan (María's default): design (a).
ACS_LOCAL_TAX_SCALE_DESIGN = (
    "a: each ACS answer takes the fit donor's amount at the same weighted "
    "rank within state, age band and tax-unit role"
)

#: The ACS answers the shared combined predictors read on ACS rows
#: (``RETP``, ``INTP`` and ``SSP`` times ``ADJINC``, blank under 15).
ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE = "acs_retirement_income"
ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE = "acs_interest_dividend_rental_income"
ACS_LOCAL_TAX_SCALE_SOCIAL_SECURITY_SOURCE = "acs_social_security_income"
_ACS_ITEMS: Mapping[str, str] = {
    ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE: "RETP",
    ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE: "INTP",
    ACS_LOCAL_TAX_SCALE_SOCIAL_SECURITY_SOURCE: "SSP",
}
#: Decision 3 (María's default): Social Security is measured (arm B2 of the
#: plan's check) and not aligned. On the 5 December staging the ACS rows'
#: Social Security (the four leaves) summed to 0.72 of the donor rows'.
ACS_LOCAL_TAX_SCALE_ALIGN_SOCIAL_SECURITY = False
#: The answers the local lane aligns, in this order.
ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES: tuple[str, ...] = (
    ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE,
    ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE,
    *(
        (ACS_LOCAL_TAX_SCALE_SOCIAL_SECURITY_SOURCE,)
        if ACS_LOCAL_TAX_SCALE_ALIGN_SOCIAL_SECURITY
        else ()
    ),
)
#: Decision 2 (María, 11 December: tax-only): the person family of the tax
#: inputs alone reads the aligned predictors. Assets and tax-exempt pensions
#: (``model_required_numeric``), coverage, care, housing and the benefit
#: families keep the shared predictors; SNAP's inputs are microcosm#1712's.
#: ``None`` would be every person family of the plan, the 10 December
#: default.
ACS_LOCAL_TAX_SCALE_FAMILIES: tuple[str, ...] | None = ("puf_tax_itemization",)
#: The families of the tax call (decision 2): the person and tax-unit tax
#: inputs. The person family reads the stand-ins; the tax-unit family keeps
#: the shared group predictors. Every other family of the plan is fitted by
#: the other call.
ACS_LOCAL_TAX_SCALE_TAX_FAMILIES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "person": ("puf_tax_itemization",),
        "tax_unit": ("puf_tax_itemization",),
    }
)
#: The tax call's donor rows (decision 2): every row of the donor
#: (``donor_channel=None``), the native records and all their clones. The
#: alignment reads the same rows, so the tax inputs are fitted on the rows
#: whose scale the ACS answers were put on.
ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL: str | None = None
#: Decision 4 (María's default): the bar of the plan's section 5 check. Per
#: person and by role, each aligned input's non-zero share and amount within
#: this relative distance of the donor's. Recorded for the check; this stage
#: grades only structure.
ACS_LOCAL_TAX_SCALE_REVIEW_BAR = 0.10

ACS_LOCAL_TAX_SCALE_COLUMN_SUFFIX = "_tax_scale"
ACS_LOCAL_TAX_SCALE_MIN_AGE = 15
#: Lower bounds of the age bands 15 to 24, 25 to 44, 45 to 64, 65 to 74 and
#: 75 and over.
ACS_LOCAL_TAX_SCALE_AGE_BAND_STARTS: tuple[int, ...] = (15, 25, 45, 65, 75)
#: Earnings (wages plus self-employment) bands: none or loss, under $25k,
#: $25k to $75k, $75k to $150k, and $150k and over.
ACS_LOCAL_TAX_SCALE_EARNINGS_BAND_STARTS: tuple[float, ...] = (
    25_000.0,
    75_000.0,
    150_000.0,
)
ACS_LOCAL_TAX_SCALE_EARNINGS_COLUMNS: tuple[str, ...] = (
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
)
ACS_LOCAL_TAX_SCALE_ROLE_COLUMN = "tax_unit_role_input"
ACS_LOCAL_TAX_SCALE_MIN_DONOR_ESS = 50.0
ACS_LOCAL_TAX_SCALE_LEVELS: tuple[str, ...] = ("state", "division", "nation")
ACS_LOCAL_TAX_SCALE_DRAW_SALT = "acs_local_tax_scale_predictors"
ACS_LOCAL_TAX_SCALE_DRAW_KEY_FORMAT = (
    f"{ACS_2024_1YR_SPINE}:SERIALNO:<lowest SPORDER of the tax unit>"
)
_DIVISION_SOURCE = (
    "state_census_division of the packaged MEPS-IC cell table "
    "(esi_premiums.load_meps_ic_esi_premium_cells, digest-pinned)"
)
_QUANTILES: tuple[float, ...] = (0.25, 0.5, 0.75, 0.9)
_STRUCTURAL_COUNTS: tuple[str, ...] = (
    "reporters_lost",
    "sign_changes",
    "blanks_filled",
    "values_not_from_donor",
    "in_scope_without_value",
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
    missing = sorted(set(_ACS_ITEMS) - set(shared))
    if missing:  # pragma: no cover - the transfer's contract moved
        raise RuntimeError(
            f"The ACS transfer contract no longer reads {missing} as combined "
            "predictors; the tax-scale alignment must be reviewed."
        )
    return shared


_SHARED_COMBINED_PREDICTORS = _shared_combined_predictors()


def _shared(source: str) -> tuple[str, tuple[str, ...]]:
    try:
        return _SHARED_COMBINED_PREDICTORS[source]
    except KeyError:
        raise ValueError(
            f"{source!r} is not an ACS source of a shared combined predictor "
            f"({sorted(_SHARED_COMBINED_PREDICTORS)})."
        ) from None


def acs_local_tax_scale_column(source: str) -> str:
    """The temporary person column holding ``source`` on the donor's scale."""

    _shared(source)
    return f"{source}{ACS_LOCAL_TAX_SCALE_COLUMN_SUFFIX}"


#: Every temporary column this stage can write; none may reach the pool.
ACS_LOCAL_TAX_SCALE_COLUMNS: tuple[str, ...] = tuple(
    acs_local_tax_scale_column(source) for source in _ACS_ITEMS
)


def acs_local_tax_scale_predictor_families(
    target_families: TargetFamilies,
) -> tuple[str, ...]:
    """The person families of ``target_families`` that read the aligned predictors.

    The families :data:`ACS_LOCAL_TAX_SCALE_FAMILIES` names (decision 2: the
    tax inputs' family), each of which the plan must hold with a target;
    every person family with a target if it is ``None``.
    """

    person = target_families.get("person") or {}
    planned = tuple(sorted(family for family, targets in person.items() if targets))
    if ACS_LOCAL_TAX_SCALE_FAMILIES is None:
        return planned
    absent = [
        family for family in ACS_LOCAL_TAX_SCALE_FAMILIES if family not in planned
    ]
    if absent:
        raise ValueError(
            f"The tax-scale predictors name person families {absent} that the "
            "shared plan does not fit."
        )
    return tuple(ACS_LOCAL_TAX_SCALE_FAMILIES)


def acs_local_tax_scale_predictor_extensions(
    families: Sequence[str],
    *,
    sources: Sequence[str] = ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES,
) -> tuple[AcsPersonPredictorExtension, ...]:
    """One stand-in per aligned source, for ``families``.

    Each replaces the shared combined predictor of its source, sums the same
    donor components (read from the transfer's contract, so they cannot
    drift) and reads the temporary column on ACS rows.
    """

    return tuple(
        AcsPersonPredictorExtension(
            feature=f"{_shared(source)[0]}{ACS_LOCAL_TAX_SCALE_COLUMN_SUFFIX}",
            donor_components=_shared(source)[1],
            recipient_source=acs_local_tax_scale_column(source),
            families=tuple(families),
            replaces=_shared(source)[0],
        )
        for source in sources
    )


#: The stand-ins for the declared shared plan, the plan R1 passes.
ACS_LOCAL_TAX_SCALE_PREDICTOR_EXTENSIONS: tuple[AcsPersonPredictorExtension, ...] = (
    acs_local_tax_scale_predictor_extensions(
        acs_local_tax_scale_predictor_families(declared_acs_transfer_target_families())
    )
)


@dataclass(frozen=True)
class AcsLocalTaxScalePredictorsResult:
    """The ACS frame with the temporary columns, their extensions and receipt."""

    frame: Frame
    extensions: tuple[AcsPersonPredictorExtension, ...]
    receipt: Mapping[str, Any]


@dataclass(frozen=True)
class _Persons:
    """One side's persons in a canonical order, with what the alignment reads."""

    positions: np.ndarray
    age_band: np.ndarray
    role: np.ndarray
    state: np.ndarray
    earnings_band: np.ndarray
    weight: np.ndarray


def _with_person(frame: Frame, person: pd.DataFrame) -> Frame:
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = person
    tables.update({name: frame.link(name) for name in frame.links})
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _numbers(series: pd.Series, *, context: str) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce")
    if (series.notna() & values.isna()).any():
        raise ValueError(f"{context} must be numeric.")
    array = values.to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(array).any():
        raise ValueError(f"{context} must be finite or blank.")
    return array


def _age_bands(age: np.ndarray) -> np.ndarray:
    """0 to 4 for the five bands; -1 under 15 or without an age."""

    starts = np.asarray(ACS_LOCAL_TAX_SCALE_AGE_BAND_STARTS, dtype=np.float64)
    bands = np.searchsorted(starts, np.nan_to_num(age, nan=-1.0), side="right") - 1
    return bands.astype(np.int64)


def _earnings_bands(earnings: np.ndarray) -> np.ndarray:
    """0 for none or a loss, then 1 to 4."""

    starts = np.asarray(ACS_LOCAL_TAX_SCALE_EARNINGS_BAND_STARTS, dtype=np.float64)
    bands = np.searchsorted(starts, earnings, side="right") + 1
    return np.where(earnings <= 0, 0, bands).astype(np.int64)


def _roles(person: pd.DataFrame, *, context: str) -> np.ndarray:
    if ACS_LOCAL_TAX_SCALE_ROLE_COLUMN not in person:
        raise ValueError(f"{context} needs {ACS_LOCAL_TAX_SCALE_ROLE_COLUMN!r}.")
    labels = person[ACS_LOCAL_TAX_SCALE_ROLE_COLUMN].astype("string").str.upper()
    codes = {role: index for index, role in enumerate(ACS_TAX_UNIT_ROLES)}
    return labels.map(codes).fillna(-1).to_numpy(dtype=np.int64)


def _persons(frame: Frame, *, context: str) -> tuple[_Persons, pd.DataFrame]:
    """Every person of ``frame`` in table order, with age, role, state, earnings."""

    person = frame.table("person")
    missing = [
        column
        for column in ("age", *ACS_LOCAL_TAX_SCALE_EARNINGS_COLUMNS)
        if column not in person
    ]
    if missing:
        raise ValueError(f"{context} needs person column(s) {missing}.")
    age = _numbers(person["age"], context=f"{context} age")
    earnings = np.zeros(len(person), dtype=np.float64)
    for column in ACS_LOCAL_TAX_SCALE_EARNINGS_COLUMNS:
        earnings += np.nan_to_num(
            _numbers(person[column], context=f"{context} {column}"), nan=0.0
        )
    state = _numbers(frame.broadcast("state_fips"), context=f"{context} state_fips")
    weight = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError(f"{context} person weights must be finite and non-negative.")
    return (
        _Persons(
            positions=np.arange(len(person), dtype=np.int64),
            age_band=_age_bands(age),
            role=_roles(person, context=context),
            state=np.where(np.isnan(state), -1, state).astype(np.int64),
            earnings_band=_earnings_bands(earnings),
            weight=weight,
        ),
        person,
    )


def _take(persons: _Persons, order: np.ndarray) -> _Persons:
    return _Persons(
        positions=persons.positions[order],
        age_band=persons.age_band[order],
        role=persons.role[order],
        state=persons.state[order],
        earnings_band=persons.earnings_band[order],
        weight=persons.weight[order],
    )


def _state_divisions() -> dict[int, int]:
    divisions = load_meps_ic_esi_premium_cells()["state_census_division"]
    names = sorted(set(divisions.values()))
    return {int(state): names.index(name) for state, name in divisions.items()}


def _acs_serials(frame: Frame, person: pd.DataFrame) -> pd.Series:
    """Each ACS person's household SERIALNO, after checking the key columns."""

    absent = [
        column for column in ("person_tax_unit_id", "SPORDER") if column not in person
    ]
    if absent or "SERIALNO" not in frame.table("household"):
        raise ValueError(
            "The tax-scale draws key on the tax unit: every ACS person needs "
            "person_tax_unit_id and SPORDER, and its household SERIALNO."
        )
    serial = frame.broadcast("SERIALNO").astype("string")
    sporder = pd.to_numeric(person["SPORDER"], errors="coerce")
    if (
        serial.isna().any()
        or sporder.isna().any()
        or person["person_tax_unit_id"].isna().any()
    ):
        raise ValueError(
            "Every ACS person needs its household SERIALNO, its SPORDER and a tax "
            "unit to key the tax-scale draws."
        )
    return serial


def _acs_unit_uniforms(
    serial: pd.Series,
    person: pd.DataFrame,
    order: np.ndarray,
    *,
    seed: int,
    salts: Sequence[str],
) -> dict[str, np.ndarray]:
    """Per person (canonical order), each stream's uniform of its tax unit."""

    sporder = pd.to_numeric(person["SPORDER"], errors="coerce")
    unit = person["person_tax_unit_id"]
    members = pd.DataFrame(
        {
            "unit": unit.to_numpy(),
            "serial": serial.to_numpy(dtype=object),
            "order": sporder.astype(np.int64).to_numpy(),
        }
    )
    if (members.groupby("unit")["serial"].nunique() > 1).any():
        raise ValueError("An ACS tax unit spans two ACS households.")
    first = members.groupby("unit", sort=True).agg(
        serial=("serial", "first"), order=("order", "min")
    )
    keys = f"{ACS_2024_1YR_SPINE}:" + first["serial"] + ":" + first["order"].astype(str)
    if keys.duplicated().any():
        raise ValueError(
            f"ACS tax unit draw keys repeat; {ACS_LOCAL_TAX_SCALE_DRAW_KEY_FORMAT} "
            "must identify one unit."
        )
    unit_position = pd.Index(first.index).get_indexer(members["unit"].to_numpy())
    key_list = keys.tolist()
    return {
        salt: stable_identity_uniforms(key_list, seed=int(seed), salt=salt)[
            unit_position
        ][order]
        for salt in salts
    }


def _canonical_acs_order(serial: pd.Series, person: pd.DataFrame) -> np.ndarray:
    """Persons by household SERIALNO, then SPORDER: independent of row order."""

    serial_codes = pd.factorize(serial.to_numpy(dtype=object), sort=True)[0]
    sporder = pd.to_numeric(person["SPORDER"], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    return np.lexsort((sporder, serial_codes))


def _donor_sums(
    person: pd.DataFrame, components: Sequence[str], *, source: str
) -> np.ndarray:
    """The shared components' row sum, a missing component making it missing."""

    absent = [component for component in components if component not in person]
    if absent:
        raise ValueError(
            f"The fit donor lacks {absent}, component(s) of the predictor the "
            f"tax-scale {source} stands in for."
        )
    matrix = np.column_stack(
        [
            _numbers(person[component], context=f"Donor {component}")
            for component in components
        ]
    )
    return matrix.sum(axis=1)


def _mid_ranks(weights: np.ndarray, starts_group: np.ndarray) -> np.ndarray:
    """Weighted mid-rank in (0, 1) of each row of an ordered sequence.

    Rows in one group (``starts_group`` False after the group's first row)
    share the group's mid-rank, so tied rows take one value.
    """

    total = float(weights.sum())
    before = np.cumsum(weights) - weights
    group = np.cumsum(starts_group) - 1
    group_start = before[starts_group]
    group_weight = np.bincount(group, weights=weights)
    return ((group_start + group_weight / 2.0) / total)[group]


def _new_groups(*keys: np.ndarray) -> np.ndarray:
    """True where any key changes from the previous row (and on row 0)."""

    if not len(keys[0]):
        return np.zeros(0, dtype=bool)
    change = np.zeros(len(keys[0]), dtype=bool)
    change[0] = True
    for key in keys:
        change[1:] |= key[1:] != key[:-1]
    return change


def _prefix_to_target(weights: np.ndarray, target: float) -> int:
    """Rows of an ordered sequence whose running weight rounds to ``target``.

    A row is taken while the running total before it plus half its own
    weight stays within the target, so the taken weight is within half a
    row's weight of the target.
    """

    before = np.cumsum(weights) - weights
    return int(np.count_nonzero(before + weights / 2.0 <= target))


@dataclass
class _DonorLevel:
    """The donor rows of one ladder level, sorted by cell, side, magnitude."""

    order: np.ndarray
    keys: dict[int, tuple[int, int]]
    side: np.ndarray
    magnitude: np.ndarray
    weight: np.ndarray


def _donor_level(
    cell: np.ndarray, side: np.ndarray, magnitude: np.ndarray, weight: np.ndarray
) -> _DonorLevel:
    order = np.lexsort((magnitude, side, cell))
    sorted_cells = cell[order]
    starts = np.flatnonzero(_new_groups(sorted_cells))
    ends = np.r_[starts[1:], len(order)]
    return _DonorLevel(
        order=order,
        keys={
            int(sorted_cells[start]): (int(start), int(end))
            for start, end in zip(starts, ends, strict=True)
        },
        side=side[order],
        magnitude=magnitude[order],
        weight=weight[order],
    )


def _cell_key(
    geography: np.ndarray, age_band: np.ndarray | int, role: np.ndarray | int
) -> np.ndarray:
    return (geography.astype(np.int64) * 10 + age_band) * 10 + role


class _DonorReference:
    """The fit donor's rows by ladder level, with cached side distributions."""

    def __init__(
        self,
        donor: _Persons,
        value: np.ndarray,
        divisions: Mapping[int, int],
    ) -> None:
        side = (np.sign(value) + 1).astype(np.int64)
        magnitude = np.abs(value)
        division = (
            pd.Series(donor.state).map(divisions).fillna(-1).to_numpy(dtype=np.int64)
        )
        geography = {
            "state": donor.state,
            "division": division,
            "nation": np.zeros(len(value), dtype=np.int64),
        }
        self.levels = {
            level: _donor_level(
                _cell_key(geography[level], donor.age_band, donor.role),
                side,
                magnitude,
                donor.weight,
            )
            for level in ACS_LOCAL_TAX_SCALE_LEVELS
        }
        self._stats: dict[tuple[str, int], dict[str, float]] = {}
        self._sides: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = {}

    def stats(self, level: str, key: int) -> dict[str, float] | None:
        cached = self._stats.get((level, key))
        if cached is not None:
            return cached
        bounds = self.levels[level].keys.get(key)
        if bounds is None:
            return None
        start, end = bounds
        rows = self.levels[level]
        weight = rows.weight[start:end]
        side = rows.side[start:end]
        total = float(weight.sum())
        squares = float(np.square(weight).sum())
        result = {
            "weight": total,
            "ess": total * total / squares if squares > 0 else 0.0,
            "positive": float(weight[side == 2].sum()),
            "negative": float(weight[side == 0].sum()),
        }
        self._stats[(level, key)] = result
        return result

    def side(self, level: str, key: int, side: int) -> tuple[np.ndarray, np.ndarray]:
        """The side's magnitudes (ascending) and cumulative weight shares."""

        cached = self._sides.get((level, key, side))
        if cached is not None:
            return cached
        rows = self.levels[level]
        start, end = rows.keys[key]
        within = rows.side[start:end]
        first = start + int(np.searchsorted(within, side, side="left"))
        last = start + int(np.searchsorted(within, side, side="right"))
        magnitude = rows.magnitude[first:last]
        weight = rows.weight[first:last]
        total = float(weight.sum())
        shares = np.cumsum(weight) / total if total > 0 else np.zeros(0)
        result = (magnitude, shares)
        self._sides[(level, key, side)] = result
        return result


def _cell_keys(
    state: int, age_band: int, role: int, divisions: Mapping[int, int]
) -> dict[str, int | None]:
    division = divisions.get(state)
    return {
        "state": int(_cell_key(np.asarray([state]), age_band, role)[0]),
        "division": (
            None
            if division is None
            else int(_cell_key(np.asarray([division]), age_band, role)[0])
        ),
        "nation": int(_cell_key(np.asarray([0]), age_band, role)[0]),
    }


def _resolve_level(
    reference: _DonorReference, keys: Mapping[str, int | None]
) -> tuple[int, dict[str, float]]:
    """The first ladder level whose donor cell is wide enough."""

    for position, level in enumerate(ACS_LOCAL_TAX_SCALE_LEVELS):
        key = keys[level]
        if key is None:
            continue
        stats = reference.stats(level, key)
        if stats is None or stats["weight"] <= 0:
            continue
        if level != "nation" and stats["ess"] < ACS_LOCAL_TAX_SCALE_MIN_DONOR_ESS:
            continue
        return position, stats
    raise ValueError(
        "The fit donor has no weighted person aged 15 and over in one age band "
        "and tax-unit role, even over the nation."
    )


def _side_reference(
    reference: _DonorReference,
    keys: Mapping[str, int | None],
    level: int,
    side: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    """The side's donor distribution at ``level`` or the first wider level."""

    for position in range(level, len(ACS_LOCAL_TAX_SCALE_LEVELS)):
        name = ACS_LOCAL_TAX_SCALE_LEVELS[position]
        key = keys[name]
        if key is None or reference.stats(name, key) is None:
            continue
        magnitude, shares = reference.side(name, key, side)
        if len(shares) and shares[-1] > 0:
            return position, magnitude, shares
    raise ValueError(
        "ACS answers on one side of zero have no donor amount on that side, "
        "even over the nation; the fit donor cannot place them."
    )


def _gumbel(uniform: np.ndarray) -> np.ndarray:
    clipped = np.clip(uniform, np.finfo(np.float64).tiny, None)
    return -np.log(-np.log(clipped))


def _class_index(persons: _Persons, rows: np.ndarray) -> np.ndarray:
    roles = len(ACS_TAX_UNIT_ROLES)
    earnings = len(ACS_LOCAL_TAX_SCALE_EARNINGS_BAND_STARTS) + 1
    return (
        persons.age_band[rows] * earnings + persons.earnings_band[rows]
    ) * roles + persons.role[rows]


def _class_count() -> int:
    return (
        len(ACS_LOCAL_TAX_SCALE_AGE_BAND_STARTS)
        * (len(ACS_LOCAL_TAX_SCALE_EARNINGS_BAND_STARTS) + 1)
        * len(ACS_TAX_UNIT_ROLES)
    )


def _propensities(
    acs: _Persons,
    acs_rows: np.ndarray,
    acs_nonzero: np.ndarray,
    donor: _Persons,
    donor_nonzero: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """``r`` per national class, and the class table for the receipt."""

    count = _class_count()
    acs_class = _class_index(acs, acs_rows)
    donor_class = _class_index(donor, np.arange(len(donor.weight)))
    acs_weight = np.bincount(acs_class, weights=acs.weight[acs_rows], minlength=count)
    acs_nz = np.bincount(
        acs_class, weights=acs.weight[acs_rows] * acs_nonzero, minlength=count
    )
    donor_weight = np.bincount(donor_class, weights=donor.weight, minlength=count)
    donor_nz = np.bincount(
        donor_class, weights=donor.weight * donor_nonzero, minlength=count
    )
    acs_rows_count = np.bincount(acs_class, minlength=count)
    donor_rows_count = np.bincount(donor_class, minlength=count)
    with np.errstate(divide="ignore", invalid="ignore"):
        acs_share = np.where(acs_weight > 0, acs_nz / acs_weight, np.nan)
        donor_share = np.where(donor_weight > 0, donor_nz / donor_weight, np.nan)
        propensity = np.where(
            np.isfinite(acs_share) & np.isfinite(donor_share) & (acs_share < 1.0),
            np.maximum(0.0, donor_share - acs_share) / (1.0 - acs_share),
            0.0,
        )
    roles = len(ACS_TAX_UNIT_ROLES)
    earnings = len(ACS_LOCAL_TAX_SCALE_EARNINGS_BAND_STARTS) + 1
    table = []
    for index in range(count):
        if not acs_rows_count[index] and not donor_rows_count[index]:
            continue
        age_band, rest = divmod(index, earnings * roles)
        earnings_band, role = divmod(rest, roles)
        table.append(
            {
                "age_band": _age_band_label(age_band),
                "earnings_band": _earnings_band_label(earnings_band),
                "role": ACS_TAX_UNIT_ROLES[role],
                "acs_rows": int(acs_rows_count[index]),
                "donor_rows": int(donor_rows_count[index]),
                "acs_nonzero_share": _finite(acs_share[index]),
                "donor_nonzero_share": _finite(donor_share[index]),
                "propensity": float(propensity[index]),
            }
        )
    return propensity, table


def _age_band_label(band: int) -> str:
    starts = ACS_LOCAL_TAX_SCALE_AGE_BAND_STARTS
    if band + 1 < len(starts):
        return f"{starts[band]}-{starts[band + 1] - 1}"
    return f"{starts[band]}+"


def _earnings_band_label(band: int) -> str:
    starts = ACS_LOCAL_TAX_SCALE_EARNINGS_BAND_STARTS
    if band == 0:
        return "none or loss"
    low = "1" if band == 1 else f"{starts[band - 2]:.0f}"
    if band - 1 < len(starts):
        return f"{low} to under {starts[band - 1]:.0f}"
    return f"{starts[-1]:.0f} and over"


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _weighted_share(mask: np.ndarray, weight: np.ndarray) -> float | None:
    total = float(weight.sum())
    return float(weight[mask].sum()) / total if total > 0 else None


def _weighted_quantiles(values: np.ndarray, weight: np.ndarray) -> list[float] | None:
    keep = weight > 0
    if not keep.any():
        return None
    order = np.argsort(values[keep], kind="stable")
    sorted_values = values[keep][order]
    shares = np.cumsum(weight[keep][order]) / float(weight[keep].sum())
    positions = np.minimum(
        np.searchsorted(shares, _QUANTILES, side="left"), len(shares) - 1
    )
    return [float(sorted_values[position]) for position in positions]


def _weighted_ks(
    first: np.ndarray,
    first_weight: np.ndarray,
    second: np.ndarray,
    second_weight: np.ndarray,
) -> float | None:
    if not len(first) or not len(second):
        return None
    if first_weight.sum() <= 0 or second_weight.sum() <= 0:
        return None
    grid = np.union1d(first, second)

    def cdf(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="stable")
        cumulative = np.cumsum(weight[order]) / float(weight.sum())
        index = np.searchsorted(values[order], grid, side="right") - 1
        return np.where(index >= 0, cumulative[np.maximum(index, 0)], 0.0)

    return float(np.max(np.abs(cdf(first, first_weight) - cdf(second, second_weight))))


def _align_source(
    source: str,
    *,
    acs: _Persons,
    answer: np.ndarray,
    donor: _Persons,
    donor_value: np.ndarray,
    divisions: Mapping[int, int],
    promotion_uniform: np.ndarray,
    side_uniform: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align one ACS answer (canonical order) onto the donor's amounts.

    Returns the aligned values in the same order (missing where the answer
    is blank) and the source's receipt.
    """

    in_scope = np.isfinite(answer)
    rows = np.flatnonzero(in_scope)
    young = rows[acs.age_band[rows] < 0]
    if len(young):
        raise ValueError(
            f"{len(young)} ACS person(s) under 15 or without an age carry "
            f"{source}; the item is blank under 15."
        )
    unknown = rows[(acs.role[rows] < 0) | (acs.state[rows] < 0)]
    if len(unknown):
        raise ValueError(
            f"{len(unknown)} ACS person(s) with {source} lack a tax-unit role "
            f"in {list(ACS_TAX_UNIT_ROLES)} or a state."
        )
    if (acs.weight[rows] <= 0).any():
        raise ValueError("ACS persons with an answer need a positive design weight.")
    donor_scope = (donor.age_band >= 0) & np.isfinite(donor_value)
    if (donor_scope & ((donor.role < 0) | (donor.state < 0))).any():
        raise ValueError(
            "Fit donor persons aged 15 and over need a tax-unit role in "
            f"{list(ACS_TAX_UNIT_ROLES)} and a state."
        )
    donor_in = _take(donor, np.flatnonzero(donor_scope))
    donor_in_value = donor_value[donor_scope]
    reference = _DonorReference(donor_in, donor_in_value, divisions)
    propensity, class_table = _propensities(
        acs, rows, answer[rows] != 0, donor_in, donor_in_value != 0
    )
    class_index = _class_index(acs, np.arange(len(answer)))
    has_propensity = propensity[class_index] > 0
    with np.errstate(divide="ignore"):
        log_propensity = np.where(has_propensity, np.log(propensity[class_index]), 0.0)
    priority = log_propensity + _gumbel(promotion_uniform)

    aligned = np.full(len(answer), np.nan)
    aligned[rows] = 0.0
    sign = np.sign(answer)
    cell_order = rows[
        np.lexsort(
            (rows, _cell_key(acs.state[rows], acs.age_band[rows], acs.role[rows]))
        )
    ]
    cell_of = _cell_key(acs.state, acs.age_band, acs.role)
    starts = np.flatnonzero(_new_groups(cell_of[cell_order]))
    ends = np.r_[starts[1:], len(cell_order)]
    levels = dict.fromkeys(ACS_LOCAL_TAX_SCALE_LEVELS, 0)
    side_fallbacks = 0
    promoted_counts = {"positive_rows": 0, "negative_rows": 0}
    promoted_without_propensity = 0
    by_state_levels: dict[int, dict[str, int]] = {}
    for start, end in zip(starts, ends, strict=True):
        cell = cell_order[start:end]
        first = cell[0]
        keys = _cell_keys(
            int(acs.state[first]),
            int(acs.age_band[first]),
            int(acs.role[first]),
            divisions,
        )
        level, stats = _resolve_level(reference, keys)
        level_name = ACS_LOCAL_TAX_SCALE_LEVELS[level]
        levels[level_name] += 1
        state_levels = by_state_levels.setdefault(
            int(acs.state[first]), dict.fromkeys(ACS_LOCAL_TAX_SCALE_LEVELS, 0)
        )
        state_levels[level_name] += 1
        weight = acs.weight[cell]
        total = float(weight.sum())
        acs_positive = float(weight[sign[cell] > 0].sum()) / total
        acs_negative = float(weight[sign[cell] < 0].sum()) / total
        donor_positive = stats["positive"] / stats["weight"]
        donor_negative = stats["negative"] / stats["weight"]
        target = (
            max(
                0.0,
                (donor_positive + donor_negative) - (acs_positive + acs_negative),
            )
            * total
        )
        promoted = {1: np.zeros(0, dtype=np.int64), -1: np.zeros(0, dtype=np.int64)}
        zeros = cell[sign[cell] == 0]
        if target > 0 and len(zeros):
            # Highest priority first: rows of a class with a positive
            # propensity before the rest, then log r + Gumbel(u), then the
            # canonical order, so ties never follow the input's row order.
            selection = zeros[
                np.lexsort((zeros, -priority[zeros], ~has_propensity[zeros]))
            ]
            taken = selection[: _prefix_to_target(acs.weight[selection], target)]
            promoted_without_propensity += int((~has_propensity[taken]).sum())
            need_positive = max(0.0, donor_positive - acs_positive)
            need_negative = max(0.0, donor_negative - acs_negative)
            negative_share = (
                need_negative / (need_positive + need_negative)
                if need_positive + need_negative > 0
                else 0.0
            )
            negative_count = 0
            if negative_share > 0 and len(taken):
                by_side = taken[np.lexsort((taken, side_uniform[taken]))]
                negative_count = _prefix_to_target(
                    acs.weight[by_side],
                    negative_share * float(acs.weight[taken].sum()),
                )
                negative = by_side[:negative_count]
                promoted[-1] = negative
                promoted[1] = taken[~np.isin(taken, negative)]
            else:
                promoted[1] = taken
            promoted_counts["negative_rows"] += int(negative_count)
            promoted_counts["positive_rows"] += len(taken) - int(negative_count)
        for direction, side_code in ((1, 2), (-1, 0)):
            reporters = cell[sign[cell] == direction]
            lifted = promoted[direction]
            if not len(reporters) and not len(lifted):
                continue
            side_level, magnitude, shares = _side_reference(
                reference, keys, level, side_code
            )
            side_fallbacks += int(side_level != level)
            # The promoted take the ranks nearest zero: the last taken lies
            # nearest. Then the reporters by size; equal answers tie.
            lifted_order = lifted[
                np.lexsort((-lifted, priority[lifted], has_propensity[lifted]))
            ]
            reporter_order = reporters[
                np.lexsort((reporters, np.abs(answer[reporters])))
            ]
            sequence = np.concatenate([lifted_order, reporter_order])
            groups = np.concatenate(
                [
                    _new_groups(has_propensity[lifted_order], priority[lifted_order]),
                    _new_groups(np.abs(answer[reporter_order])),
                ]
            )
            if len(reporter_order):
                groups[len(lifted_order)] = True
            ranks = _mid_ranks(acs.weight[sequence], groups)
            index = np.minimum(
                np.searchsorted(shares, ranks, side="left"), len(shares) - 1
            )
            aligned[sequence] = direction * magnitude[index]

    donor_nonzero = donor_in_value[donor_in_value != 0]
    structural = {
        "reporters_lost": int(((answer != 0) & in_scope & (aligned == 0)).sum()),
        "sign_changes": int(
            (in_scope & (answer != 0) & (np.sign(aligned) != sign)).sum()
        ),
        "blanks_filled": int((~in_scope & np.isfinite(aligned)).sum()),
        "values_not_from_donor": int(
            (
                in_scope
                & (aligned != 0)
                & np.isfinite(aligned)
                & ~np.isin(aligned, donor_nonzero)
            ).sum()
        ),
        "in_scope_without_value": int((in_scope & ~np.isfinite(aligned)).sum()),
    }
    return aligned, _source_receipt(
        source,
        acs=acs,
        answer=answer,
        aligned=aligned,
        rows=rows,
        donor=donor_in,
        donor_value=donor_in_value,
        donor_rows_without_sum=int(
            ((donor.age_band >= 0) & ~np.isfinite(donor_value)).sum()
        ),
        levels=levels,
        side_fallbacks=side_fallbacks,
        promoted=promoted_counts,
        promoted_without_propensity=promoted_without_propensity,
        class_table=class_table,
        by_state_levels=by_state_levels,
        structural=structural,
    )


def _source_receipt(
    source: str,
    *,
    acs: _Persons,
    answer: np.ndarray,
    aligned: np.ndarray,
    rows: np.ndarray,
    donor: _Persons,
    donor_value: np.ndarray,
    donor_rows_without_sum: int,
    levels: Mapping[str, int],
    side_fallbacks: int,
    promoted: Mapping[str, int],
    promoted_without_propensity: int,
    class_table: list[dict[str, Any]],
    by_state_levels: Mapping[int, Mapping[str, int]],
    structural: Mapping[str, int],
) -> dict[str, Any]:
    weight = acs.weight[rows]
    before = answer[rows]
    after = aligned[rows]
    feature, components = _shared(source)

    def shares(values: np.ndarray, weights: np.ndarray) -> dict[str, float | None]:
        return {
            "nonzero": _weighted_share(values != 0, weights),
            "negative": _weighted_share(values < 0, weights),
        }

    def mean_nonzero(values: np.ndarray, weights: np.ndarray) -> float | None:
        nonzero = values != 0
        total = float(weights[nonzero].sum())
        if total <= 0:
            return None
        return float((weights[nonzero] * values[nonzero]).sum()) / total

    def quantiles(values: np.ndarray, weights: np.ndarray) -> list[float] | None:
        nonzero = values != 0
        return _weighted_quantiles(np.abs(values[nonzero]), weights[nonzero])

    def ks(direction: int) -> float | None:
        mask = np.sign(after) == direction
        donor_mask = np.sign(donor_value) == direction
        return _weighted_ks(
            np.abs(after[mask]),
            weight[mask],
            np.abs(donor_value[donor_mask]),
            donor.weight[donor_mask],
        )

    by_state: dict[str, Any] = {}
    state = acs.state[rows]
    donor_state = donor.state
    for code in sorted(by_state_levels):
        selected = state == code
        donor_selected = donor_state == code
        by_state[f"{code:02d}"] = {
            "rows": int(selected.sum()),
            "acs_answer_nonzero_share": _weighted_share(
                before[selected] != 0, weight[selected]
            ),
            "aligned_nonzero_share": _weighted_share(
                after[selected] != 0, weight[selected]
            ),
            "donor_nonzero_share": _weighted_share(
                donor_value[donor_selected] != 0, donor.weight[donor_selected]
            ),
            "cells_by_level": dict(by_state_levels[code]),
        }
    return {
        "acs_item": _ACS_ITEMS[source],
        "temporary_column": acs_local_tax_scale_column(source),
        "shared_feature": feature,
        "extension_feature": f"{feature}{ACS_LOCAL_TAX_SCALE_COLUMN_SUFFIX}",
        "donor_components": list(components),
        "acs_rows": len(answer),
        "blank_rows": int(len(answer) - len(rows)),
        "in_scope_rows": len(rows),
        "donor_rows": len(donor_value),
        "donor_rows_15_and_over_without_sum": donor_rows_without_sum,
        "cells": {
            "total": int(sum(levels.values())),
            "by_level": dict(levels),
            "side_fallbacks": side_fallbacks,
        },
        "reporters": {
            "positive_rows": int((before > 0).sum()),
            "negative_rows": int((before < 0).sum()),
            "zero_rows": int((before == 0).sum()),
        },
        "promoted": {
            **dict(promoted),
            "rows_from_classes_without_propensity": promoted_without_propensity,
        },
        "weighted_shares_15_and_over": {
            "acs_answer": shares(before, weight),
            "aligned": shares(after, weight),
            "donor": shares(donor_value, donor.weight),
        },
        "weighted_mean_nonzero": {
            "acs_answer": mean_nonzero(before, weight),
            "aligned": mean_nonzero(after, weight),
            "donor": mean_nonzero(donor_value, donor.weight),
        },
        "nonzero_magnitude_quantiles": {
            "quantiles": list(_QUANTILES),
            "acs_answer": quantiles(before, weight),
            "aligned": quantiles(after, weight),
            "donor": quantiles(donor_value, donor.weight),
        },
        "distribution_distance": {
            "positive_ks": ks(1),
            "negative_ks": ks(-1),
            "note": (
                "national weighted Kolmogorov-Smirnov distance of the aligned "
                "non-zero magnitudes from the donor's; the two files' cell "
                "mixes differ, so it is recorded, never graded"
            ),
        },
        "propensity_classes": class_table,
        "by_state": by_state,
        "structural": dict(structural),
    }


def align_acs_tax_scale_predictors(
    recipient: Frame,
    donor: Frame,
    *,
    seed: int,
    donor_channel: str | None = ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL,
    target_families: TargetFamilies | None = None,
    sources: Sequence[str] = ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES,
) -> AcsLocalTaxScalePredictorsResult:
    """Write each ACS answer on the fit donor's scale, in a temporary column.

    Args:
        recipient: The ACS-only frame just before the shared transfer.
        donor: The donor the shared call fits on (the ASEC-by-PUF base).
        seed: The build seed; the promotion and side draws are keyed on it.
        donor_channel: The channel of the call that reads the stand-ins,
            resolved as the transfer resolves it, so the alignment reads the
            rows that call fits on; the default is the tax call's
            (:data:`ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL`, every donor row).
        target_families: The plan of the call that reads the stand-ins;
            ``None`` is the transfer's own default for ``donor``. Its person
            families named by :data:`ACS_LOCAL_TAX_SCALE_FAMILIES` read them
            (:func:`acs_local_tax_scale_predictor_families`).
        sources: The answers to align; the default is
            :data:`ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES`.

    Returns:
        The frame with one temporary column per source, the predictor
        extensions the shared call takes, and the receipt.

    Raises:
        ValueError: If the frame is not US-schema, a temporary column exists,
            a source or a column the alignment reads is absent, an answer
            sits under 15 or without a role, a state or a positive weight,
            the fit donor lacks a component or a role, or a side of zero has
            no donor amount even over the nation.
    """

    if recipient.schema != US_SCHEMA:
        raise ValueError("The ACS tax-scale predictors need the US schema.")
    sources = tuple(sources)
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("The tax-scale alignment needs distinct sources.")
    for source in sources:
        _shared(source)
    acs, person = _persons(recipient, context="The ACS frame")
    existing = [column for column in ACS_LOCAL_TAX_SCALE_COLUMNS if column in person]
    if existing:
        raise ValueError(f"The ACS frame already carries {existing}.")
    absent = [source for source in sources if source not in person]
    if absent:
        raise ValueError(f"The ACS frame lacks {absent}.")
    plan = (
        target_families
        if target_families is not None
        else default_acs_transfer_target_families(donor)
    )
    families = acs_local_tax_scale_predictor_families(plan)
    extensions = acs_local_tax_scale_predictor_extensions(families, sources=sources)

    serial = _acs_serials(recipient, person)
    order = _canonical_acs_order(serial, person)
    salts = {
        source: {
            stream: f"{ACS_LOCAL_TAX_SCALE_DRAW_SALT}:{source}:{stream}"
            for stream in ("promotion", "side")
        }
        for source in sources
    }
    uniforms = _acs_unit_uniforms(
        serial,
        person,
        order,
        seed=seed,
        salts=[salt for streams in salts.values() for salt in streams.values()],
    )
    canonical = _take(acs, order)
    answers = {
        source: _numbers(person[source], context=f"ACS {source}")[order]
        for source in sources
    }

    fit_donor, resolved_channel = resolve_acs_donor_channel(donor, donor_channel)
    donor_persons, donor_person = _persons(fit_donor, context="The fit donor")
    donor_weight_kind = fit_donor.resolve_weights("person").kind.value
    donor_values = {
        source: _donor_sums(donor_person, _shared(source)[1], source=source)
        for source in sources
    }
    del fit_donor, donor_person
    # Donor rows in a canonical order (by value and weight, then cell), so
    # the reference never depends on the donor's row order either.
    divisions = _state_divisions()
    columns: dict[str, np.ndarray] = {}
    predictors: dict[str, Any] = {}
    for source in sources:
        value = donor_values[source]
        donor_order = np.lexsort(
            (
                donor_persons.earnings_band,
                donor_persons.weight,
                np.nan_to_num(value, nan=np.inf),
                donor_persons.role,
                donor_persons.age_band,
                donor_persons.state,
            )
        )
        aligned, receipt = _align_source(
            source,
            acs=canonical,
            answer=answers[source],
            donor=_take(donor_persons, donor_order),
            donor_value=value[donor_order],
            divisions=divisions,
            promotion_uniform=uniforms[salts[source]["promotion"]],
            side_uniform=uniforms[salts[source]["side"]],
        )
        values = np.full(len(person), np.nan)
        values[canonical.positions] = aligned
        columns[acs_local_tax_scale_column(source)] = values
        predictors[source] = receipt
    frame = _with_person(recipient, person.assign(**columns))
    group_families = {
        entity: sorted(family for family, targets in families_.items() if targets)
        for entity, families_ in plan.items()
        if entity != "person"
    }
    receipt = {
        "issue": ACS_LOCAL_TAX_SCALE_PREDICTORS_ISSUE,
        "method": ACS_LOCAL_TAX_SCALE_PREDICTORS_METHOD,
        "design": ACS_LOCAL_TAX_SCALE_DESIGN,
        "seed": int(seed),
        "requested_donor_channel": donor_channel,
        "resolved_donor_channel": resolved_channel,
        "donor_weight_kind": donor_weight_kind,
        "acs_weights": "each person's household design weight",
        "sources": list(sources),
        "social_security_aligned": (
            ACS_LOCAL_TAX_SCALE_SOCIAL_SECURITY_SOURCE in sources
        ),
        "families": list(families),
        "group_families_keep_shared_predictors": {
            entity: names for entity, names in sorted(group_families.items()) if names
        },
        "extensions": [extension.identity() for extension in extensions],
        "cells": {
            "by": ["state", "age band", "tax-unit role"],
            "age_bands": [
                _age_band_label(band)
                for band in range(len(ACS_LOCAL_TAX_SCALE_AGE_BAND_STARTS))
            ],
            "roles": list(ACS_TAX_UNIT_ROLES),
            "min_donor_kish_ess": ACS_LOCAL_TAX_SCALE_MIN_DONOR_ESS,
            "ladder": list(ACS_LOCAL_TAX_SCALE_LEVELS),
            "division_source": _DIVISION_SOURCE,
        },
        "promotion": {
            "classes": ["age band", "earnings band", "tax-unit role"],
            "earnings": " + ".join(ACS_LOCAL_TAX_SCALE_EARNINGS_COLUMNS),
            "earnings_bands": [
                _earnings_band_label(band)
                for band in range(len(ACS_LOCAL_TAX_SCALE_EARNINGS_BAND_STARTS) + 1)
            ],
            "propensity": "max(0, donor share - ACS share) / (1 - ACS share)",
            "order": "log r + Gumbel(u), largest first; classes with r = 0 last",
            "draw_key": ACS_LOCAL_TAX_SCALE_DRAW_KEY_FORMAT,
            "streams": salts,
        },
        "review_bar": ACS_LOCAL_TAX_SCALE_REVIEW_BAR,
        "predictors": predictors,
    }
    return AcsLocalTaxScalePredictorsResult(
        frame=frame, extensions=extensions, receipt=receipt
    )


def without_acs_tax_scale_predictors(frame: Frame) -> Frame:
    """Drop the temporary columns after the shared transfer.

    No later stage reads them, and the pool and the release never carry them.
    """

    person = frame.table("person")
    present = [column for column in ACS_LOCAL_TAX_SCALE_COLUMNS if column in person]
    if not present:
        raise ValueError("The ACS frame carries no tax-scale column to drop.")
    return _with_person(frame, person.drop(columns=present))


def _plan_family_names(plan: TargetFamilies) -> dict[str, list[str]]:
    """Each entity's families with a target, sorted: the receipt's form."""

    names = {
        entity: sorted(family for family, targets in families.items() if targets)
        for entity, families in plan.items()
    }
    return {entity: names[entity] for entity in sorted(names) if names[entity]}


def acs_local_tax_scale_split_plan(
    target_families: TargetFamilies,
) -> tuple[TargetFamilies, TargetFamilies]:
    """The shared plan as the tax call's families and the other call's.

    The tax call takes each family of :data:`ACS_LOCAL_TAX_SCALE_TAX_FAMILIES`
    that the plan holds with a target; the other call takes every other
    family with a target. A family without a target is in neither, as the
    transfer fits none.
    """

    tax: dict[str, dict[str, Sequence[str]]] = {}
    other: dict[str, dict[str, Sequence[str]]] = {}
    for entity, families in target_families.items():
        for family, targets in families.items():
            if not targets:
                continue
            side = (
                tax
                if family in ACS_LOCAL_TAX_SCALE_TAX_FAMILIES.get(entity, ())
                else other
            )
            side.setdefault(entity, {})[family] = targets
    return tax, other


@dataclass(frozen=True)
class AcsLocalTaxScaleTransferCall:
    """One of the two calls that fit the shared plan."""

    name: str
    target_families: TargetFamilies
    donor_channel: str | None


def acs_local_tax_scale_transfer_calls(
    target_families: TargetFamilies,
    *,
    donor_channel: str | None = ACS_DONOR_CHANNEL_AUTO,
) -> tuple[AcsLocalTaxScaleTransferCall, ...]:
    """The calls that fit ``target_families`` under the tax-scale predictors.

    The tax call (``"tax"``) on :data:`ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL`,
    then the other call (``"other"``) on ``donor_channel``, each only if the
    plan gives it a family. R1 grades each call's donor coverage on the rows
    that call fits.
    """

    tax, other = acs_local_tax_scale_split_plan(target_families)
    calls = (
        AcsLocalTaxScaleTransferCall("tax", tax, ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL),
        AcsLocalTaxScaleTransferCall("other", other, donor_channel),
    )
    return tuple(call for call in calls if call.target_families)


@dataclass(frozen=True)
class AcsLocalTaxScaleTransferResult:
    """The shared plan's two calls as one transfer, and the receipt."""

    transfer: AcsTransferResult
    receipt: Mapping[str, Any]


def transfer_acs_inputs_on_tax_scale(
    recipient: Frame,
    donor: Frame,
    *,
    seed: int,
    target_families: TargetFamilies | None = None,
    donor_spine: str = ASEC_PUF_DONOR_SPINE,
    donor_channel: str | None = ACS_DONOR_CHANNEL_AUTO,
    n_estimators: int = 100,
    max_targets_per_fit: int = DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    semp_covers_partnership_income: bool = False,
) -> AcsLocalTaxScaleTransferResult:
    """The shared transfer with the tax inputs on the donor's scale (tax-only).

    The ACS answers are put on the scale of the tax call's donor rows
    (:func:`align_acs_tax_scale_predictors`). The tax call then fits the
    plan's tax families on those rows
    (:data:`ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL`), its person family reading
    the stand-ins; the temporary columns are dropped; and the other call
    fits every other family on ``donor_channel``, with the shared
    predictors, on the tax call's frame. ``semp_covers_partnership_income``
    goes to both calls and acts in the one that draws
    ``partnership_income``.

    The arguments are those of
    :func:`~microcosm.build.us_runtime.acs_transfer.transfer_acs_inputs`;
    ``target_families`` must hold the person family the stand-ins serve.

    Returns:
        The two calls as one transfer and the alignment's receipt with a
        ``split`` entry. The transfer carries the other call's frame, both
        calls' imputed inputs and fit records (the tax call's first), the
        geography inputs the single call defers on the default plan, and the
        other call's resolved channel (the tax call's if the plan leaves the
        other call no family).

    Raises:
        ValueError: If the plan lacks the person family the stand-ins serve
            or they serve a family outside the tax call, and whatever the
            alignment or either call refuses.
    """

    plan = (
        target_families
        if target_families is not None
        else default_acs_transfer_target_families(donor)
    )
    # The single call defers the geography inputs on the default plan; each
    # call below fits a part of it, so the result restores them.
    default_plan = (
        target_families is None
        or target_families == declared_acs_transfer_target_families()
    )
    tax_plan, other_plan = acs_local_tax_scale_split_plan(plan)
    tax_person = set(tax_plan.get("person", {}))
    outside = [
        family
        for family in acs_local_tax_scale_predictor_families(plan)
        if family not in tax_person
    ]
    if outside:
        raise ValueError(
            f"The tax-scale predictors serve person families {outside} that "
            "the tax call does not fit."
        )
    aligned = align_acs_tax_scale_predictors(
        recipient,
        donor,
        seed=seed,
        donor_channel=ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL,
        target_families=tax_plan,
    )
    receipt = dict(aligned.receipt)
    aligned_frame, extensions = aligned.frame, aligned.extensions
    del aligned
    tax = transfer_acs_inputs(
        aligned_frame,
        donor,
        target_families=tax_plan,
        donor_spine=donor_spine,
        donor_channel=ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL,
        seed=seed,
        n_estimators=n_estimators,
        max_targets_per_fit=max_targets_per_fit,
        person_predictor_extensions=extensions,
        semp_covers_partnership_income=semp_covers_partnership_income,
    )
    del aligned_frame
    # The temporary columns are the tax call's predictor sources only.
    frame = without_acs_tax_scale_predictors(tax.frame)
    imputed_inputs = tuple(tax.imputed_inputs)
    fit_records = tuple(tax.fit_records)
    resolved_channel = tax.resolved_donor_channel
    tax_entry = {
        "families": _plan_family_names(tax_plan),
        "requested_donor_channel": ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL,
        "resolved_donor_channel": tax.resolved_donor_channel,
        "reads_tax_scale_predictors": list(receipt["families"]),
        "fits": len(tax.fit_records),
    }
    del tax
    other_entry: dict[str, Any] = {
        "families": _plan_family_names(other_plan),
        "requested_donor_channel": donor_channel,
        "ran": False,
    }
    if other_plan:
        other = transfer_acs_inputs(
            frame,
            donor,
            target_families=other_plan,
            donor_spine=donor_spine,
            donor_channel=donor_channel,
            seed=seed,
            n_estimators=n_estimators,
            max_targets_per_fit=max_targets_per_fit,
            semp_covers_partnership_income=semp_covers_partnership_income,
        )
        frame = other.frame
        imputed_inputs += tuple(other.imputed_inputs)
        fit_records += tuple(other.fit_records)
        resolved_channel = other.resolved_donor_channel
        other_entry.update(
            ran=True,
            resolved_donor_channel=other.resolved_donor_channel,
            fits=len(other.fit_records),
        )
        del other
    receipt["split"] = {
        "order": ["tax", "other"],
        "tax": tax_entry,
        "other": other_entry,
        "semp_covers_partnership_income": bool(semp_covers_partnership_income),
        "draws": (
            "each family draws as in one call with its own set-up: its seed, "
            "donor rows and predictors do not depend on the other families of "
            "its call, and no target of either call is a predictor of the other"
        ),
    }
    return AcsLocalTaxScaleTransferResult(
        transfer=AcsTransferResult(
            frame=frame,
            imputed_inputs=imputed_inputs,
            fit_records=fit_records,
            deferred_inputs=(
                tuple(sorted(ACS_DEFERRED_GEOGRAPHY_INPUTS)) if default_plan else ()
            ),
            resolved_donor_channel=resolved_channel,
        ),
        receipt=receipt,
    )


def _split_failures(receipt: Mapping[str, Any], plan: TargetFamilies) -> list[str]:
    """The gate's failures on the receipt's ``split`` entry."""

    split = receipt.get("split")
    if not isinstance(split, Mapping):
        return [
            "The receipt records no split of the shared call: the tax families "
            "were not fitted on their own donor rows."
        ]
    failures: list[str] = []
    parts = zip(("tax", "other"), acs_local_tax_scale_split_plan(plan), strict=True)
    for name, part in parts:
        entry = split.get(name)
        families = entry.get("families") if isinstance(entry, Mapping) else None
        if families != _plan_family_names(part):
            failures.append(
                f"The {name} call fitted {families}, not the plan's "
                f"{_plan_family_names(part)}."
            )
    tax = split.get("tax")
    tax = tax if isinstance(tax, Mapping) else {}
    channel = "requested_donor_channel"
    if channel not in tax:
        failures.append("The tax call records no requested donor channel.")
    elif tax[channel] != ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL:
        failures.append(
            f"The tax call requested donor channel {tax[channel]!r}, not "
            f"{ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL!r}."
        )
    read = ("requested_donor_channel", "resolved_donor_channel")
    if any(key not in tax or key not in receipt for key in read) or any(
        tax[key] != receipt[key] for key in read
    ):
        failures.append("The alignment and the tax call read different donor rows.")
    return failures


def acs_local_tax_scale_predictor_signal_gate(
    frame: Frame,
    *,
    receipt: Mapping[str, Any] | None,
    target_families: TargetFamilies | None = None,
) -> GateResult:
    """Fail on a structural break of the alignment or the split.

    Fails unless ``receipt`` shows this method on the reviewed sources, with
    the stand-ins of this module for the person families of
    ``target_families`` (the declared shared plan by default), every source
    aligned on some ACS row with no reporter lost, no sign changed, no blank
    filled and every aligned value a donor value; unless its ``split`` shows
    the tax call fitting the plan's tax families on
    :data:`ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL`, the rows the alignment read,
    and the other call every other family; and unless ``frame`` carries no
    temporary column. Shares, means and distances are details, never graded.
    """

    failures: list[str] = []
    details: dict[str, Any] = {"review_bar": ACS_LOCAL_TAX_SCALE_REVIEW_BAR}
    person = frame.table("person")
    left = [column for column in ACS_LOCAL_TAX_SCALE_COLUMNS if column in person]
    details["temporary_columns_on_frame"] = left
    if left:
        failures.append(
            f"The frame still carries the temporary tax-scale column(s) {left}."
        )
    if not isinstance(receipt, Mapping):
        failures.append("No tax-scale predictor receipt was recorded.")
        return GateResult(
            name=ACS_LOCAL_TAX_SCALE_PREDICTORS_GATE_NAME,
            passed=False,
            failures=tuple(failures),
            details=details,
        )
    if receipt.get("method") != ACS_LOCAL_TAX_SCALE_PREDICTORS_METHOD:
        failures.append(
            f"The receipt's method {receipt.get('method')!r} is not "
            f"{ACS_LOCAL_TAX_SCALE_PREDICTORS_METHOD!r}."
        )
    if receipt.get("sources") != list(ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES):
        failures.append(
            f"The receipt aligned {receipt.get('sources')}, not the reviewed "
            f"{list(ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES)}."
        )
    plan = (
        target_families
        if target_families is not None
        else declared_acs_transfer_target_families()
    )
    try:
        expected = [
            extension.identity()
            for extension in acs_local_tax_scale_predictor_extensions(
                acs_local_tax_scale_predictor_families(plan)
            )
        ]
    except ValueError as exc:
        failures.append(str(exc))
    else:
        if receipt.get("extensions") != expected:
            failures.append(
                "The receipt's predictor extensions are not this module's "
                "stand-ins for the shared plan's person families."
            )
    failures.extend(_split_failures(receipt, plan))
    predictors = receipt.get("predictors")
    if not isinstance(predictors, Mapping):
        predictors = {}
    summary: dict[str, Any] = {}
    for source in ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES:
        entry = predictors.get(source)
        if not isinstance(entry, Mapping):
            failures.append(f"The receipt records no alignment of {source}.")
            continue
        if not entry.get("in_scope_rows"):
            failures.append(f"No ACS row carries {source}: nothing was aligned.")
        structural = entry.get("structural")
        structural = structural if isinstance(structural, Mapping) else {}
        for name in _STRUCTURAL_COUNTS:
            count = structural.get(name)
            if count != 0:
                failures.append(f"{source}: {name} is {count}, not 0.")
        summary[source] = {
            "weighted_shares_15_and_over": entry.get("weighted_shares_15_and_over"),
            "weighted_mean_nonzero": entry.get("weighted_mean_nonzero"),
            "cells": entry.get("cells"),
            "promoted": entry.get("promoted"),
        }
    details["predictors"] = summary
    return GateResult(
        name=ACS_LOCAL_TAX_SCALE_PREDICTORS_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )
