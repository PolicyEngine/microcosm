"""Congressional-district calibration pieces of the ACS local-area release.

``tools/build_us_acs_local_release.py`` imports this module for everything
that makes a district-level SOI surface affordable and checkable:

- **The ``state_cd`` SOI surface** (:func:`state_cd_soi_surface`): the TY2022
  congressional-district SOI file's district rows plus the state surface,
  keeping one vintage per state concept. Historic Table 2 supplies a state
  concept's level wherever it has that concept; the district file then
  supplies only each district's share of its state, and its district rows
  are rebased to sum to the Historic Table 2 parent. Concepts only the
  district file has keep the district file's own state row as their parent.
- **The sparse target matrix** (:class:`SparseTargetAssembler`): one CSR row
  per target over the household weight vector, assembled chunk by chunk.
  District SOI rows never exist as dense columns: each distinct SOI concept
  is materialized once without geography (a *carrier* column) and every
  district row is that carrier restricted to the district's households,
  which is exactly what the materializer's district mask computes, because a
  tax unit's geography is its household's.
- **The CD holdout** (:func:`assign_target_roles`): hash-assigned blocks of
  district targets that never reach the calibrator, scored against a naive
  pro-rata baseline (:func:`score_cd_holdout`).
- **Effective sample size over distinct households** and weight share by
  spine (:func:`weight_origin_summary`).
- **Sampling rungs** for development runs (:func:`sample_staging_frame`).

Everything here is engine-free; the tool supplies the engine pass.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from microcosm.build import ladder_population_targets, target_holdouts

# The shared role names; the county module and tests read them from here.
from microcosm.build.target_holdouts import ROLE_HOLDOUT, ROLE_TRAIN  # noqa: F401
from microcosm.build.us_runtime.local_target_construction import (
    DISTRICT_HOLDOUT,
    us_holdout_pass,
    us_holdout_scoring,
    us_ladder_population,
    us_target_holdouts,
)

# ---------------------------------------------------------------------------
# Surface constants
# ---------------------------------------------------------------------------

#: Ledger record-set specs from the congressional-district SOI file.
CD_FILE_RECORD_SET_SPEC_PREFIX = "irs_soi.congressional_district_"


def _district_soi_nesting():
    """The declared choices of the ``state_cd`` surface (microcosm#1760).

    ``us/cross_grain_declarations.json`` holds them with their reasons: the
    bridge between Historic Table 2 and the district file with its bound, the
    measure ids that the bridge pairs, and the registers of unparented
    district measures and excluded legs. The names below are those choices
    under the names this module always had.
    """

    from microcosm.build.us_runtime.cross_grain_declarations import (
        us_district_soi_nesting,
    )

    return us_district_soi_nesting()


def _cross_grain():
    """The shared cross-grain operator module (its metadata key names)."""

    from microcosm.build import cross_grain

    return cross_grain


_DISTRICT_SOI_NESTING = _district_soi_nesting()
#: The metadata that a reconciled district row keeps, as every row that the
#: shared cross-grain operator reconciles does (the UK rows too): its parent
#: row, what reconciled it, the factor, and its value before.
PARENT_KEY = _cross_grain().PARENT_KEY
NESTING_KEYS = (
    PARENT_KEY,
    _cross_grain().CONTROL_KEY,
    _cross_grain().FACTOR_KEY,
    _cross_grain().VALUE_BEFORE_KEY,
)
#: How the ``state_cd`` surface resolves the two vintages of a state concept.
STATE_CD_VINTAGE_RULE = _DISTRICT_SOI_NESTING.vintage_rule
#: District-file measures with no state parent in either vintage.
STATE_CD_UNPARENTED_CD_MEASURES: Mapping[str, str] = dict(
    _DISTRICT_SOI_NESTING.unparented_lower_measures
)
#: Historic Table 2 measure ids that the district file names differently,
#: mapped to the district file's ids (the declared bridge selector).
STATE_CD_PAIRED_MEASURE_IDS: Mapping[str, str] = dict(
    _DISTRICT_SOI_NESTING.paired_measure_ids
)
#: States whose district SOI rows stay off the surface, with the evidence.
STATE_CD_EXCLUDED_CD_STATES: Mapping[str, str] = dict(
    _DISTRICT_SOI_NESTING.excluded_legs
)
#: How far a state's Historic Table 2 / district-file factor may sit from its
#: measure's median across states: the declared bound of the bridge, as a
#: ratio to that median.
STATE_CD_FACTOR_BAND = _DISTRICT_SOI_NESTING.factor_band
#: The packaged crosswalk the registers above were reviewed against. A test
#: pins it, so regenerating the crosswalk forces a second look at them.
STATE_CD_REVIEWED_CROSSWALK_SHA256 = _DISTRICT_SOI_NESTING.reviewed_crosswalk_sha256

#: Relative tolerance for "district rows sum to their state parent".
RECONCILIATION_RTOL = _DISTRICT_SOI_NESTING.closure_rtol

SIGMA_BASIS_FEED = "feed_standard_error"
SIGMA_BASIS_NONE = "not_provided_by_feed"

# ---------------------------------------------------------------------------
# Holdout constants
# ---------------------------------------------------------------------------

#: The district hold-out pass, declared in ``us/local_target_construction.json``
#: (``holdouts``, microcosm#1728) and run by the shared
#: :mod:`microcosm.build.target_holdouts`. The held unit is every district
#: target of one SOI concept family in one state: a single district target is
#: not a fair holdout, because its state total and trained siblings pin it by
#: adding up. Changing the salt re-draws every held unit. ``ROLE_TRAIN`` and
#: ``ROLE_HOLDOUT`` are the shared role names.
_DISTRICT_HOLDOUT = us_holdout_pass(DISTRICT_HOLDOUT)
CD_HOLDOUT_SALT = _DISTRICT_HOLDOUT.salt
CD_HOLDOUT_UNIT = _DISTRICT_HOLDOUT.unit
DEFAULT_STATE_CD_HOLDOUT_FRACTION = _DISTRICT_HOLDOUT.default_fraction
MAX_CD_HOLDOUT_FRACTION = _DISTRICT_HOLDOUT.max_fraction

# ---------------------------------------------------------------------------
# Sampling constants: the rung tokens of tools/build_us_multispine_pool.py
# (DESIGN.md "Production US stacked spine" names f001, f010 and f100).
# ---------------------------------------------------------------------------

SAMPLE_RUNG_TOKENS: Mapping[float, str] = {
    0.01: "f001",
    0.04: "f004",
    0.10: "f010",
    0.25: "f025",
    1.0: "f100",
}
DEFAULT_SAMPLE_SEED = 578

GEOGRAPHY_STATE = "state"
GEOGRAPHY_CD = "congressional_district"


def _filter_rules():
    """The ledger filter rules the national ``irs_soi`` slice reads.

    They moved from ``tools/build_us_fiscal_refresh_release.py`` to the
    package (microcosm#1728), so this module no longer imports that tool.
    """

    from microcosm.build.us_runtime import ledger_filter_rules

    return ledger_filter_rules


# ---------------------------------------------------------------------------
# SOI concept identity
# ---------------------------------------------------------------------------


def _metadata(spec) -> Mapping[str, str]:
    return spec.metadata


def geography_level(spec) -> str | None:
    return _metadata(spec).get("ledger_geography_level")


def record_set_spec_id(spec) -> str:
    return str(_metadata(spec).get("ledger_layout_record_set_spec_id") or "")


def is_cd_file_spec(spec) -> bool:
    return record_set_spec_id(spec).startswith(CD_FILE_RECORD_SET_SPEC_PREFIX)


def soi_materializer_semantics(spec) -> tuple:
    """Everything the SOI slice reads from a spec, except its geography.

    ``_base_simulation_household_columns`` builds an ``irs_soi`` column from
    exactly these fields plus ``state_fips`` and
    ``congressional_district_geoid``. Two specs with equal semantics
    therefore materialize the same household column up to their geography
    masks.
    """

    rules = _filter_rules()
    metadata = _metadata(spec)
    return (
        spec.family,
        spec.entity,
        spec.filter,
        metadata.get("source_variable", metadata.get("variable")),
        repr(rules._as_bound(metadata["agi_lower_bound"])),
        repr(rules._as_bound(metadata["agi_upper_bound"])),
        metadata.get("taxable_only") == "true",
        metadata.get("filing_status"),
        rules._soi_eitc_child_count_filter(metadata),
        rules._soi_requires_positive_eitc_filter(metadata),
        metadata.get("itemized_only") == "true",
        metadata.get("measure_mode") == "indicator_sum",
        rules._unsupported_soi_ledger_filters(metadata),
    )


def soi_concept_identity(spec) -> tuple[str, ...]:
    """The published concept a spec measures, independent of vintage.

    Historic Table 2 and the district file name the same concept with the
    same ``source_measure_id``; the AGI band, filing status and EITC child
    count separate the Historic Table 2 band rows from the all-income rows.
    """

    rules = _filter_rules()
    metadata = _metadata(spec)
    return (
        str(metadata.get("source_measure_id")),
        repr(rules._as_bound(metadata["agi_lower_bound"])),
        repr(rules._as_bound(metadata["agi_upper_bound"])),
        str(metadata.get("filing_status", "")).lower(),
        str(rules._soi_eitc_child_count_filter(metadata)),
    )


def soi_concept_family(source_measure_id: str) -> str:
    """The holdout family of an SOI measure: its concept without count/amount.

    Every EITC measure is one family, because the per-child-count rows add up
    to the EITC total and holding one out would leave it pinned by the rest.
    The rule is declared in ``us/local_target_construction.json``
    (``holdouts.concept_families``, microcosm#1728).
    """

    return us_target_holdouts().concept_families.of_measure(source_measure_id)


# ---------------------------------------------------------------------------
# The state_cd surface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateCdSurface:
    """The ``state_cd`` SOI specs and the receipt that explains them."""

    specs: tuple
    receipt: dict


def _target_nesting():
    """The US adapter to the shared cross-grain operator (microcosm#1760)."""

    from microcosm.build.us_runtime import target_nesting

    return target_nesting


def state_cd_soi_surface(
    soi_specs: Sequence,
    *,
    state_surface_predicate: Callable[[object], bool],
    crosswalk: pd.DataFrame,
    crosswalk_sha256: str | None = None,
    factor_band: float = STATE_CD_FACTOR_BAND,
) -> StateCdSurface:
    """Select and reconcile the ``state_cd`` SOI surface.

    The work is in
    :func:`microcosm.build.us_runtime.target_nesting.district_soi_surface`:
    the shared cross-grain operator divides each state control among its
    district rows, with the choices declared in
    ``us/cross_grain_declarations.json`` (microcosm#1760).

    Args:
        soi_specs: Every compiled ``irs_soi`` spec (the ``full`` surface).
        state_surface_predicate: The ``state`` mode's predicate; its specs
            (Historic Table 2) are the state surface.
        crosswalk: The 117th->119th CD crosswalk the compiler used; it names
            each state's source-plan and current-plan districts.
        crosswalk_sha256: Recorded in the receipt.
        factor_band: Largest allowed ratio between a state's Historic Table 2
            / district-file ratio and its measure's median across states
            (either direction); see ``STATE_CD_FACTOR_BAND``.

    Returns:
        The surface in a fixed order (Historic Table 2 state rows, district
        file state rows, district rows) and its receipt.

    Raises:
        ValueError: If a district concept is incomplete in a state, if its
            district rows disagree on what they materialize, if a parent's
            materialization differs from its children's, or if a parent
            cannot absorb its children (zero sum under a nonzero parent, or
            a sign conflict).
    """

    surface = _target_nesting().district_soi_surface(
        soi_specs,
        state_surface_predicate=state_surface_predicate,
        crosswalk=crosswalk,
        crosswalk_sha256=crosswalk_sha256,
        factor_band=factor_band,
        concept_identity=soi_concept_identity,
        materializer_semantics=soi_materializer_semantics,
        is_lower_file_spec=is_cd_file_spec,
        # Read at call time: the builder re-checks its own output with the
        # report this module holds.
        closure_report=lambda specs: state_parent_reconciliation(specs),
    )
    return StateCdSurface(specs=surface.specs, receipt=surface.receipt)


def state_parent_reconciliation(
    specs: Sequence, *, rtol: float = RECONCILIATION_RTOL
) -> list[dict]:
    """Every (state parent, district rows) block and whether it adds up.

    A block is the district specs naming one parent (``cross_grain_parent``).
    Returns one entry per block with the parent value, the district sum and
    ``ok`` (relative difference within ``rtol``).
    """

    return _target_nesting().district_block_closure(specs, rtol=rtol)


# ---------------------------------------------------------------------------
# Sparse target matrix assembly
# ---------------------------------------------------------------------------


def is_cd_soi_spec(spec) -> bool:
    return spec.family == "irs_soi" and bool(
        spec.metadata.get("congressional_district_geoid")
    )


def _without_geography(metadata: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in metadata.items()
        if key not in ("state_fips", "congressional_district_geoid")
    }


@dataclass(frozen=True)
class CarrierPlan:
    """How declared specs map onto what the engine pass materializes.

    ``engine_specs`` are handed to the materializer: every declared spec
    that is not a district SOI row, then one carrier per distinct district
    SOI concept. ``split`` lists, per district SOI row, its declared row
    index, state (``NO_STATE_MASK`` when the spec carries no ``state_fips``,
    which the materializer then does not mask on), district and carrier
    measure.
    """

    declared: tuple
    engine_specs: tuple
    direct_rows: tuple[tuple[int, str], ...]
    split: tuple[tuple[int, int, int, str], ...]
    carrier_of: Mapping[str, str]

    @property
    def n_rows(self) -> int:
        return len(self.declared)


CARRIER_PREFIX = "__state_cd_carrier__"
#: ``split`` state value of a district row whose spec has no ``state_fips``.
NO_STATE_MASK = -1


def plan_carriers(specs: Sequence) -> CarrierPlan:
    """Factor district SOI rows into per-concept carriers.

    Each carrier is the first district row of its concept with the state and
    district keys removed, so it materializes the concept for every
    household; a district row is the carrier masked to the district's
    households (``SparseTargetAssembler`` applies the mask).
    """

    declared = tuple(specs)
    names = [spec.name for spec in declared]
    if len(set(names)) != len(names):
        raise ValueError("Declared target specs must have unique names.")
    direct_rows: list[tuple[int, str]] = []
    split: list[tuple[int, int, int, str]] = []
    carriers: dict[tuple, object] = {}
    carrier_of: dict[str, str] = {}
    for index, spec in enumerate(declared):
        if not is_cd_soi_spec(spec):
            direct_rows.append((index, spec.measure))
            continue
        semantics = soi_materializer_semantics(spec)
        carrier = carriers.get(semantics)
        if carrier is None:
            carrier_name = f"{CARRIER_PREFIX}{len(carriers):05d}"
            # A carrier is an engine-pass column, never a calibration target:
            # it drops the hierarchy, whose target id names the district row.
            carrier = replace(
                spec,
                name=carrier_name,
                measure=carrier_name,
                metadata=_without_geography(spec.metadata),
                hierarchy=None,
            )
            carriers[semantics] = carrier
        district = str(spec.metadata["congressional_district_geoid"])
        state = spec.metadata.get("state_fips")
        split.append(
            (
                index,
                NO_STATE_MASK if state is None else int(state),
                int(district),
                carrier.measure,
            )
        )
        carrier_of[spec.name] = carrier.measure
    engine_specs = tuple(spec for spec in declared if not is_cd_soi_spec(spec)) + tuple(
        carriers.values()
    )
    return CarrierPlan(
        declared=declared,
        engine_specs=engine_specs,
        direct_rows=tuple(direct_rows),
        split=tuple(split),
        carrier_of=carrier_of,
    )


def carrier_check_specs(plan: CarrierPlan, district_codes: np.ndarray) -> tuple:
    """District rows the first chunk also materializes directly, as a check.

    One per carrier: the row whose district has the most households in the
    chunk (ties to the lower row). ``materialize_chunked`` compares each
    directly materialized row with the row the assembler stored for it and
    refuses any difference.
    """

    counts = Counter(int(code) for code in district_codes)
    best: dict[str, tuple[int, int]] = {}
    for index, _state, district, carrier in plan.split:
        score = counts.get(district, 0)
        current = best.get(carrier)
        if current is None or score > current[0]:
            best[carrier] = (score, index)
    return tuple(plan.declared[index] for _score, index in best.values())


class SparseTargetAssembler:
    """Accumulate a (targets x households) CSR matrix one chunk at a time.

    Values are stored as float32, exactly as the dense checkpoint stored its
    columns, and a zero after float32 rounding is not stored, so the matrix
    is the dense float32 matrix with its zeros removed.
    """

    def __init__(self, n_rows: int, n_households: int) -> None:
        self.n_rows = int(n_rows)
        self.n_households = int(n_households)
        self._rows: list[np.ndarray] = []
        self._cols: list[np.ndarray] = []
        self._data: list[np.ndarray] = []

    def add_column(self, row: int, low: int, values: np.ndarray, *, name: str) -> None:
        """Add one target's values for households ``low .. low+len(values)``."""

        values32 = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values32).all():
            bad = int((~np.isfinite(values32)).sum())
            raise ValueError(
                f"Target {name!r} materialized {bad} non-finite household "
                "value(s); refusing to assemble the target matrix."
            )
        nonzero = np.flatnonzero(values32)
        if not len(nonzero):
            return
        self._rows.append(np.full(len(nonzero), row, dtype=np.int32))
        self._cols.append((nonzero + low).astype(np.int32))
        self._data.append(values32[nonzero])

    def add_masked(
        self,
        row: int,
        low: int,
        carrier: np.ndarray,
        positions: np.ndarray,
        *,
        name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Add a carrier restricted to chunk ``positions`` (the district's).

        Returns the chunk positions and float32 values actually stored.
        """

        values32 = np.asarray(carrier[positions], dtype=np.float32)
        if not np.isfinite(values32).all():
            raise ValueError(
                f"Target {name!r} derives non-finite values from its carrier."
            )
        keep = values32 != 0
        stored = (positions[keep], values32[keep])
        if not keep.any():
            return stored
        self._rows.append(np.full(int(keep.sum()), row, dtype=np.int32))
        self._cols.append((positions[keep] + low).astype(np.int32))
        self._data.append(values32[keep])
        return stored

    def extend(self, other_rows: sparse.csr_array, row_offset: int) -> None:
        """Append already-assembled CSR rows at ``row_offset``."""

        coo = sparse.coo_array(other_rows)
        self._rows.append((coo.row + row_offset).astype(np.int32))
        self._cols.append(coo.col.astype(np.int32))
        self._data.append(coo.data.astype(np.float32))

    def parts(
        self,
    ) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """The row, column and value arrays added so far, in the order added.

        A pool worker returns its chunk's parts, and the materialize process
        adds them (:meth:`add_parts`) in chunk order, so its matrix is built
        from the same arrays in the same order as a serial run's.
        """

        return tuple(self._rows), tuple(self._cols), tuple(self._data)

    def add_parts(
        self,
        parts: tuple[
            tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]
        ],
    ) -> None:
        """Add another assembler's :meth:`parts` after what this one holds."""

        rows, cols, data = parts
        if not len(rows) == len(cols) == len(data):
            raise ValueError(
                f"Assembler parts hold {len(rows)} row, {len(cols)} column and "
                f"{len(data)} value arrays; they must be equal in number."
            )
        self._rows.extend(rows)
        self._cols.extend(cols)
        self._data.extend(data)

    def to_csr(self) -> sparse.csr_array:
        if self._data:
            rows = np.concatenate(self._rows)
            cols = np.concatenate(self._cols)
            data = np.concatenate(self._data)
        else:
            rows = np.empty(0, dtype=np.int32)
            cols = np.empty(0, dtype=np.int32)
            data = np.empty(0, dtype=np.float32)
        self._rows, self._cols, self._data = [], [], []
        coo = sparse.coo_array(
            (data, (rows, cols)), shape=(self.n_rows, self.n_households)
        )
        stored = coo.nnz
        coo.sum_duplicates()
        if coo.nnz != stored:
            raise ValueError(
                f"{stored - coo.nnz} (target, household) cell(s) were written "
                "twice; a chunk or a district split overlapped."
            )
        matrix = sparse.csr_array(coo)
        matrix.sort_indices()
        if matrix.data.dtype != np.float32:
            raise TypeError("target matrix data must stay float32.")
        return matrix


def district_positions(district_codes: np.ndarray) -> dict[int, np.ndarray]:
    """Chunk positions of each district's households, in household order."""

    codes = np.asarray(district_codes, dtype=np.int64)
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [len(codes)]))
    return {
        int(sorted_codes[start]): order[start:stop]
        for start, stop in zip(starts, stops, strict=True)
        if stop > start
    }


def split_carriers_into(
    assembler: SparseTargetAssembler,
    plan: CarrierPlan,
    carrier_columns: Mapping[str, np.ndarray],
    *,
    low: int,
    state_codes: np.ndarray,
    district_codes: np.ndarray,
    capture: set[int] | frozenset[int] = frozenset(),
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Add every district SOI row of one chunk from its carrier column.

    Returns, for each declared row index in ``capture``, the chunk positions
    and float32 values the assembler stored for it.
    """

    positions_by_district = district_positions(district_codes)
    states = np.asarray(state_codes, dtype=np.int64)
    empty = np.empty(0, dtype=np.int64)
    captured: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for index, state, district, carrier in plan.split:
        positions = positions_by_district.get(district, empty)
        if len(positions) and state != NO_STATE_MASK:
            positions = positions[states[positions] == state]
        stored = assembler.add_masked(
            index,
            low,
            carrier_columns[carrier],
            positions,
            name=plan.declared[index].name,
        )
        if index in capture:
            captured[index] = stored
    return captured


def district_row_parents(
    plan: CarrierPlan, compiled_names: Iterable[str]
) -> tuple[dict[int, tuple[str, bool]], list[int]]:
    """Each district row's directly materialized state parent, for the check.

    Returns ``{row index: (parent name, strict)}`` and the rows with no parent,
    over the rows whose carrier compiled.

    - A ``state_cd`` row names its parent (``cross_grain_parent``),
      and its block partitions that parent's state, so the check is strict:
      the stored district rows, laid side by side, must equal the parent's
      column on every household. A ``state_cd`` row without a compiled parent
      is refused, since the check would silently skip it.
    - Any other district row falls back to a compiled state row of the same
      materializer semantics in the same state (in ``full``, the district
      file's own state total). Its block need not cover the state, so the
      check compares the row's stored values with that column on the row's
      own households only.
    """

    compiled = set(compiled_names)
    same_concept_state_row: dict[tuple, str] = {}
    for index, _measure in plan.direct_rows:
        spec = plan.declared[index]
        metadata = spec.metadata
        if (
            spec.family == "irs_soi"
            and spec.name in compiled
            and metadata.get("state_fips")
            and not metadata.get("congressional_district_geoid")
        ):
            same_concept_state_row.setdefault(
                (soi_materializer_semantics(spec), str(metadata["state_fips"])),
                spec.name,
            )
    parents: dict[int, tuple[str, bool]] = {}
    unchecked: list[int] = []
    for index, _state, _district, carrier in plan.split:
        if carrier not in compiled:
            continue  # the row is not materialized, so not on the surface
        spec = plan.declared[index]
        metadata = spec.metadata
        named = metadata.get(PARENT_KEY)
        if PARENT_KEY in metadata and named not in compiled:
            raise ValueError(
                f"state_cd district row {spec.name} has no compiled state "
                f"parent ({named!r}); its per-chunk check would be vacuous."
            )
        if named in compiled:
            parents[index] = (named, True)
            continue
        fallback = same_concept_state_row.get(
            (soi_materializer_semantics(spec), str(metadata.get("state_fips")))
        )
        if fallback is None:
            unchecked.append(index)
        else:
            parents[index] = (fallback, False)
    return parents, unchecked


#: Digits of a ladder population target's geography code, by ladder geography.
POPULATION_TARGET_CODE_DIGITS: Mapping[str, int] = {
    # The state and district levels are declared in
    # us/local_target_construction.json (ladder_population, microcosm#1728);
    # the county rung names its own rows.
    **{level.geography: level.code_digits for level in us_ladder_population().levels},
    "county": 5,
}


def population_target_name(geography: str, code: int) -> str:
    """A ladder population target's name: ``pop_state_06``, ``pop_cd_0601``."""

    digits = POPULATION_TARGET_CODE_DIGITS[geography]
    return f"{us_ladder_population().name_prefix}{geography}_{int(code):0{digits}d}"


def population_rows(
    households: pd.DataFrame,
    household_size: np.ndarray,
    ladder_populations: Mapping[str, Mapping[int, float]],
    geographies: Sequence[str],
    *,
    county_column: str = "county_fips",
) -> tuple[list[dict], sparse.csr_array, list[str]]:
    """Ladder population marginals as sparse rows (household size x 1[geo]).

    Returns (target records, CSR rows, dropped cell names). A ladder cell
    with no supporting household is dropped and named, as before. The rows
    are the shared
    :func:`microcosm.build.ladder_population_targets.population_rows` over the
    declared US state and district levels (microcosm#1728). County rows are
    the county rung's (``us_acs_local_county_surface.population_rows``), which
    calls this function for its other levels; ``county_column`` is kept for
    callers that pass it.
    """

    if "county" in geographies:
        raise ValueError(
            "County population rows are the county rung's: call "
            "us_acs_local_county_surface.population_rows."
        )
    return ladder_population_targets.population_rows(
        households,
        household_size,
        ladder_populations,
        geographies,
        us_ladder_population(),
    )


def save_target_matrix(path: Path, matrix: sparse.csr_array) -> str:
    """Write the CSR (float32 data) uncompressed; return its sha256."""

    matrix = sparse.csr_array(matrix)
    if matrix.data.dtype != np.float32:
        raise TypeError("target matrix data must be float32.")
    sparse.save_npz(path, matrix, compressed=False)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_target_matrix(path: Path) -> sparse.csr_array:
    matrix = sparse.csr_array(sparse.load_npz(path))
    matrix.sort_indices()
    return matrix


csr_row_measure = target_holdouts.csr_row_measure


# ---------------------------------------------------------------------------
# Target records, roles and the calibration target set
# ---------------------------------------------------------------------------


#: The metadata keys of district and county rows until microcosm#1760, when
#: the keys of the shared cross-grain operator (``cross_grain_*``) replaced
#: them, and the fields of the district receipt that went with them. A saved
#: target or receipt that still holds one was written by older code. A later
#: stage that read it with this code would find no parent, no value before
#: and no factor, without an error.
RETIRED_NESTING_KEY_PREFIXES = ("state_cd_", "state_county_")
RETIRED_SURFACE_RECEIPT_FIELDS = (
    "rebase_factor_by_measure",
    "factor_band",
    "internal_consistency",
)
_OLDER_CODE = (
    "it was materialized by older code, before the keys of the shared "
    "cross-grain operator (microcosm#1760). Re-run --stage materialize with "
    "the current tool."
)


def refuse_targets_of_older_code(targets, *, where: str) -> None:
    """Refuse saved targets that carry the retired nesting keys.

    ``targets`` are role records (mappings) or specs (their metadata is
    read). ``where`` names the file, for the message.
    """

    for target in targets:
        metadata = target if isinstance(target, Mapping) else target.metadata
        retired = sorted(
            key
            for key in metadata
            if str(key).startswith(RETIRED_NESTING_KEY_PREFIXES)
        )
        if retired:
            raise SystemExit(
                f"{where} holds the metadata key {retired[0]!r}: {_OLDER_CODE}"
            )


def refuse_surface_receipt_of_older_code(surface: Mapping, *, where: str) -> None:
    """Refuse a saved district surface receipt with the retired fields."""

    retired = sorted(set(RETIRED_SURFACE_RECEIPT_FIELDS) & set(surface))
    if retired:
        raise SystemExit(f"{where} holds the field {retired[0]!r}: {_OLDER_CODE}")


def target_record(spec) -> dict:
    """The target_roles.json record for one admin spec (metadata subset)."""

    metadata = spec.metadata
    level = metadata.get("ledger_geography_level")
    se = getattr(spec, "se", None)
    record = {
        "name": spec.name,
        "entity": spec.entity,
        "period": spec.period,
        "value": float(spec.value),
        "source": spec.source or "ledger_feed",
        "family": spec.family,
        "geography_level": level,
        "state_fips": metadata.get("state_fips"),
        "congressional_district_geoid": metadata.get("congressional_district_geoid"),
        "source_measure_id": metadata.get("source_measure_id"),
        "sigma": None if se is None else float(se),
        "sigma_basis": SIGMA_BASIS_NONE if se is None else SIGMA_BASIS_FEED,
    }
    for key in NESTING_KEYS:
        if key in metadata:
            record[key] = metadata[key]
    return record


def cd_holdout_unit_key(record: Mapping) -> str | None:
    """The holdout unit of a district SOI target, or None if not eligible."""

    return _DISTRICT_HOLDOUT.unit_key(record, us_target_holdouts().concept_families)


def assign_target_roles(
    records: Sequence[dict],
    *,
    fraction: float,
    salt: str = CD_HOLDOUT_SALT,
) -> dict:
    """Set ``role`` and ``holdout_unit`` on every record; return the receipt.

    Only district SOI targets with a bound state parent are eligible; every
    other target trains. A unit is held out by
    :func:`microcosm.build.holdout.hash_holdout_unit` on its key. The shared
    :func:`microcosm.build.target_holdouts.assign_holdout_roles` runs the
    declared district pass (microcosm#1728).
    """

    return target_holdouts.assign_holdout_roles(
        records,
        _DISTRICT_HOLDOUT,
        us_target_holdouts().concept_families,
        fraction=fraction,
        salt=salt,
    )


#: The training and the held-out rows, the CSR-row measure and the training
#: target set are shared code (microcosm.build.target_holdouts, microcosm#1728).
train_rows = target_holdouts.train_rows


holdout_rows = target_holdouts.holdout_rows


calibration_target_set = target_holdouts.training_target_set


# ---------------------------------------------------------------------------
# Holdout scoring against the pro-rata baseline
# ---------------------------------------------------------------------------


_error_summary = target_holdouts.error_summary


def pro_rata_baseline(records: Sequence[Mapping], rows: Sequence[int]) -> np.ndarray:
    """State parent value x district population share, for each row."""

    return target_holdouts.pro_rata_baseline(
        records, rows, us_holdout_scoring(DISTRICT_HOLDOUT)
    )


def score_cd_holdout(
    records: Sequence[Mapping],
    matrix: sparse.csr_array,
    *,
    design_weights: np.ndarray,
    final_weights: np.ndarray,
    cap: float,
    receipt: Mapping | None = None,
) -> dict:
    """Held-out district targets: calibrated vs design vs pro-rata baseline."""

    return target_holdouts.score_holdout(
        records,
        matrix,
        us_holdout_scoring(DISTRICT_HOLDOUT),
        design_weights=design_weights,
        final_weights=final_weights,
        cap=cap,
        receipt=receipt,
    )


# ---------------------------------------------------------------------------
# Effective sample size over distinct households, weight share by spine
# ---------------------------------------------------------------------------


def kish_ess(weights: np.ndarray) -> float:
    """Kish ESS; refuses negative, NaN or infinite weights (microcosm#1585)."""
    from microcosm.calibrate.solve import effective_sample_size

    return effective_sample_size(weights)


def distinct_household_weights(
    weights: np.ndarray, spine: np.ndarray, source_id: np.ndarray
) -> np.ndarray:
    """Weights summed over rows that are copies of one source household.

    A household is ``(household_spine, household_source_id)``: ACS source ids
    are the pre-offset ACS ids and collide with donor ids, and a donor
    household can appear as its native row and its PUF-detail clone.
    """

    frame = pd.DataFrame(
        {
            "spine": np.asarray(spine).astype(str),
            "source": np.asarray(source_id),
            "weight": np.asarray(weights, dtype=np.float64),
        }
    )
    return frame.groupby(["spine", "source"], sort=True)["weight"].sum().to_numpy()


def top_weight_share(weights: np.ndarray, fraction: float = 0.01) -> float:
    """Share of total weight on the heaviest ``ceil(fraction * n)`` records."""

    weights = np.asarray(weights, dtype=np.float64)
    if not len(weights) or float(weights.sum()) <= 0.0:
        return 0.0
    k = max(1, math.ceil(fraction * len(weights)))
    return float(np.sort(weights)[-k:].sum() / weights.sum())


def _distribution(values: Mapping[str, float]) -> dict[str, float | int]:
    array = np.asarray(list(values.values()), dtype=np.float64)
    if not len(array):
        return {"n": 0}
    return {
        "n": int(len(array)),
        "min": float(array.min()),
        "p10": float(np.quantile(array, 0.1)),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.9)),
        "max": float(array.max()),
    }


def weight_origin_summary(
    weights: np.ndarray,
    *,
    spine: np.ndarray | None,
    source_id: np.ndarray | None,
    state: np.ndarray | None = None,
    district: np.ndarray | None = None,
) -> dict:
    """Concentration and origin of a household weight vector.

    Kish ESS over rows (national, per spine, per state, per district), over
    distinct households, the top-1% weight share, and household-weight share
    by spine.
    """

    from microcosm.build.area_support import effective_sample_size_by_group

    weights = np.asarray(weights, dtype=np.float64)
    summary: dict[str, object] = {
        "rows": int(len(weights)),
        "effective_sample_size_rows": kish_ess(weights),
        "top_1pct_weight_share": top_weight_share(weights, 0.01),
    }
    for label, codes in (("state", state), ("district", district)):
        if codes is None:
            continue
        by_group = effective_sample_size_by_group(weights, codes)
        summary[f"effective_sample_size_by_{label}"] = by_group
        summary[f"effective_sample_size_by_{label}_distribution"] = _distribution(
            by_group
        )
    if spine is None:
        summary["note"] = "no household_spine column; distinct ESS unavailable"
        return summary
    spine = np.asarray(spine).astype(str)
    total = float(weights.sum())
    summary["weight_share_by_spine"] = {
        str(value): float(weights[spine == value].sum() / total) if total else 0.0
        for value in sorted(set(spine))
    }
    summary["effective_sample_size_rows_by_spine"] = {
        str(value): kish_ess(weights[spine == value]) for value in sorted(set(spine))
    }
    if source_id is not None:
        distinct = distinct_household_weights(weights, spine, source_id)
        summary["distinct_households"] = int(len(distinct))
        summary["effective_sample_size_distinct_households"] = kish_ess(distinct)
        summary["distinct_key"] = ["household_spine", "household_source_id"]
    return summary


# ---------------------------------------------------------------------------
# Sampling rungs for development runs
# ---------------------------------------------------------------------------


def rung_token(fraction: float) -> str:
    for value, token in SAMPLE_RUNG_TOKENS.items():
        if math.isclose(float(fraction), value, rel_tol=0.0, abs_tol=1e-12):
            return token
    raise ValueError(
        f"sample fraction {fraction!r} is not a rung; use one of "
        f"{sorted(SAMPLE_RUNG_TOKENS)} (the stacked pool's rungs)."
    )


def _staging_strata(households: pd.DataFrame, tag: str) -> pd.Series:
    return (
        households[tag]
        .astype(str)
        .str.cat(households["congressional_district_geoid"].astype(str), sep="|cd=")
    )


def sample_staging_frame(frame, *, fraction: float, seed: int):
    """Sample whole households at a development rung.

    ``fraction == 1`` returns the frame unchanged. Otherwise
    :func:`microcosm.build.frame_sampling.sample_frame_households` draws
    ``floor(fraction * n_h)`` households in every (spine, district) stratum
    ``h``, each drawn household's weight is scaled by ``n_h / k_h`` (the
    stratum's inverse sampling rate, so a drawn stratum keeps its full
    household mass), and each spine is then scaled to its full household
    mass. A stratum that floors to zero draws loses its households; the
    receipt records how many strata and how much weight that is, and the
    per-spine scaling spreads that weight over the spine's drawn strata. At
    f001 that is material for the donor spine (its district strata are
    small), so read district-level evidence from f010 or above.
    """

    from microcosm.build.frame_sampling import (
        sample_frame_households,
        validate_sample_seed,
    )
    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import MassChange

    token = rung_token(fraction)
    validate_sample_seed(seed)
    households = frame.table("household")
    if token == "f100":
        return frame, {
            "sample_fraction": 1.0,
            "rung": token,
            "sample_seed": int(seed),
            "sampled": False,
            "households": int(len(households)),
        }
    tag = spine_column("household")
    strata = _staging_strata(households, tag)
    spine = households[tag].astype(str).to_numpy()
    full_weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    full_mass = {
        value: float(full_weights[spine == value].sum()) for value in sorted(set(spine))
    }
    stratum_size = strata.value_counts()
    stratum_mass = pd.Series(full_weights).groupby(strata.to_numpy()).sum()
    sampled, receipt = sample_frame_households(
        frame,
        fraction=float(fraction),
        seed=int(seed),
        source_name="ACS local staging",
        unit_strata=strata.to_numpy(),
        floor_context="the ACS local development rung",
    )
    sampled_households = sampled.table("household")
    sampled_strata = _staging_strata(sampled_households, tag)
    drawn = sampled_strata.value_counts()
    inverse_rate = sampled_strata.map(stratum_size).to_numpy(
        dtype=np.float64
    ) / sampled_strata.map(drawn).to_numpy(dtype=np.float64)
    sampled_spine = sampled_households[tag].astype(str).to_numpy()
    weights = sampled.weights_for("household")
    values = np.asarray(weights.values, dtype=np.float64) * inverse_rate
    factors = {}
    for value, mass in full_mass.items():
        mask = sampled_spine == value
        sampled_mass = float(values[mask].sum())
        if sampled_mass <= 0.0:
            raise ValueError(
                f"The {token} rung drew no weight on spine {value!r}; the "
                "sample cannot stand for it."
            )
        factors[value] = mass / sampled_mass
        values[mask] *= factors[value]
    zero_draw = sorted(set(stratum_size.index) - set(drawn.index))
    new_total = float(values.sum())
    normalized = sampled.with_weights(
        "household",
        weights.with_values(values, weights.kind),
        mass=MassChange(
            factor=new_total / float(weights.total),
            reason=(
                f"ACS local {token} development rung: inverse stratum sampling "
                "rate, then per-spine normalization to the full staging "
                "household mass"
            ),
        ),
    )
    receipt = {
        **{key: value for key, value in receipt.items() if key != "strata"},
        "rung": token,
        "sample_fraction": float(fraction),
        "sample_seed": int(seed),
        "sampled": True,
        "strata": "household_spine x congressional_district_geoid",
        "n_strata": int(len(stratum_size)),
        "zero_draw_strata": len(zero_draw),
        "zero_draw_weight_share": float(
            stratum_mass.reindex(zero_draw).sum() / full_weights.sum()
        )
        if zero_draw
        else 0.0,
        "per_spine_normalization_factor": factors,
        "full_household_mass_by_spine": full_mass,
        "households": int(len(sampled_households)),
    }
    return normalized, receipt


def iter_chunks(n: int, size: int) -> Iterable[tuple[int, int]]:
    for low in range(0, n, size):
        yield low, min(low + size, n)
