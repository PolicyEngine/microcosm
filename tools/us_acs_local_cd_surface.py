"""Congressional-district calibration pieces of the ACS local-area release.

``tools/build_us_acs_local_release.py`` imports this module for everything
that makes a district-level SOI surface affordable and checkable:

- **The registers of the ``state_cd`` SOI surface**, under the names its
  readers use. The compile builds the surface itself
  (:func:`microcosm.build.us_runtime.target_nesting.nest_soi_levels`,
  microcosm#1760): Historic Table 2 supplies a state concept's level wherever
  it has that concept; the district file then supplies only each district's
  share of its state, and its district rows are divided from the Historic
  Table 2 parent. Concepts only the district file has keep the district
  file's own state row as their parent. :func:`state_parent_reconciliation`
  checks the blocks of a finished surface.
- **The sparse target matrix** (:class:`SparseTargetAssembler`): one CSR row
  per target over the household weight vector, assembled chunk by chunk.
  District SOI rows are never materialized: each is its state parent's
  stored row restricted to the district's households
  (:func:`split_district_rows`, on the shared
  ``target_matrix.split_parent_rows``, microcosm#1760). That is exactly what
  the materializer's district mask computes, because the compile gives a
  block's rows and their parent one materialization and a tax unit's
  geography is its household's.
- **The CD holdout** (:func:`assign_target_roles`): hash-assigned blocks of
  district targets that never reach the calibrator, scored against a naive
  pro-rata baseline (:func:`score_cd_holdout`).
- **The scored-only district measures** (:func:`assign_scored_only_roles`):
  the district rows of the measures in the ``scored_only_district_measures``
  register never reach the calibrator and are never drawn; they are scored in
  every run against the same baseline (:func:`score_cd_scored_only`).
- **Effective sample size over distinct households** and weight share by
  spine (:func:`weight_origin_summary`), and what a weight vector does to
  each district's weight (:func:`district_weight_measures`).
- **The fit of every target row** by family, level and role
  (:func:`fit_by_family_level_role`).
- **Sampling rungs** for development runs (:func:`sample_staging_frame`).

The district measures and the fit table are functions of the lean frame's
household columns, a weight vector and the target matrix, so the release
tool's ``calibrate`` and an engine-free harness on a stored checkpoint compute
them with the same code.

Everything here is engine-free; the tool supplies the engine pass.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from microcosm.build import ladder_population_targets, target_holdouts

# The shared role names; the county module and tests read them from here.
from microcosm.build.target_holdouts import (  # noqa: F401
    ROLE_HOLDOUT,
    ROLE_SCORED_ONLY,
    ROLE_TRAIN,
)
from microcosm.build.target_matrix import split_parent_rows
from microcosm.build.us_runtime.fiscal_targets import _soi_base_variables
from microcosm.build.us_runtime.ledger_filter_rules import SOI_MATERIALIZER
from microcosm.build.us_runtime.local_target_construction import (
    DISTRICT_HOLDOUT,
    us_holdout_pass,
    us_holdout_scoring,
    us_ladder_population,
    us_target_holdouts,
)

# The district file's prefix and the test of it are the adapter's
# (microcosm#1760); this module names them for its readers.
from microcosm.build.us_runtime.target_nesting import (  # noqa: F401
    CD_FILE_RECORD_SET_SPEC_PREFIX,
    is_cd_file_spec,
)

# ---------------------------------------------------------------------------
# Surface constants
# ---------------------------------------------------------------------------

#: Ledger record-set specs from the congressional-district SOI file.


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
#: adding up. Changing the salt re-draws every held unit. ``ROLE_TRAIN``,
#: ``ROLE_HOLDOUT`` and ``ROLE_SCORED_ONLY`` are the shared role names.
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


def soi_materializer_semantics(spec) -> tuple:
    """Everything the SOI slice reads from a spec, except its geography.

    :func:`microcosm.build.us_runtime.ledger_filter_rules.soi_materializer_semantics`
    (moved there by microcosm#1760).
    """

    return _filter_rules().soi_materializer_semantics(spec)


def soi_concept_identity(spec) -> tuple[str, ...]:
    """The published concept a spec measures, independent of vintage.

    :func:`microcosm.build.us_runtime.ledger_filter_rules.soi_concept_identity`
    (moved there by microcosm#1760).
    """

    return _filter_rules().soi_concept_identity(spec)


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


def _target_nesting():
    """The US adapter to the shared cross-grain operator (microcosm#1760)."""

    from microcosm.build.us_runtime import target_nesting

    return target_nesting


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


def district_code(spec) -> int:
    """The code of the district a district row covers, as households carry it."""

    return int(spec.metadata["congressional_district_geoid"])


@dataclass(frozen=True)
class DistrictSplitPlan:
    """How declared specs map onto what the engine pass materializes.

    ``engine_specs`` go to the materializer: every declared spec except the
    district SOI rows that name a state parent (``cross_grain_parent``). Each
    of those rows is its parent's stored row on the district's households
    (:func:`split_district_rows`), so it needs no engine column. ``children``
    lists, for each such row, its declared row index, its parent's declared
    row index and its district code. A district row that names no parent is
    an ordinary target, materialized directly (``direct_rows``).
    """

    declared: tuple
    engine_specs: tuple
    direct_rows: tuple[tuple[int, str], ...]
    children: tuple[tuple[int, int, int], ...]

    @property
    def n_rows(self) -> int:
        return len(self.declared)


def plan_district_split(specs: Sequence) -> DistrictSplitPlan:
    """Give each district SOI row that names a state parent its parent's row.

    The compile nests every district row in a state parent, and it refuses a
    block whose parent materializes differently from the block's rows
    (:func:`microcosm.build.us_runtime.target_nesting.nest_soi_levels`,
    microcosm#1760). So a district row is its parent's row on the district's
    households. Refused here, before any engine work: a parent that is not a
    target of the run, a parent that is not a state row, and a district
    outside its parent's state.
    """

    declared = tuple(specs)
    names = [spec.name for spec in declared]
    if len(set(names)) != len(names):
        raise ValueError("Declared target specs must have unique names.")
    index_of = {name: index for index, name in enumerate(names)}
    direct_rows: list[tuple[int, str]] = []
    children: list[tuple[int, int, int]] = []
    for index, spec in enumerate(declared):
        if not is_cd_soi_spec(spec) or PARENT_KEY not in spec.metadata:
            direct_rows.append((index, spec.measure))
            continue
        parent_name = spec.metadata[PARENT_KEY]
        parent_index = index_of.get(parent_name)
        if parent_index is None:
            raise ValueError(
                f"District row {spec.name} names the state parent "
                f"{parent_name!r}, which is not a target of this run; its "
                "matrix row is its parent's row on the district's households."
            )
        parent = declared[parent_index]
        state = parent.metadata.get("state_fips")
        if is_cd_soi_spec(parent) or not state:
            raise ValueError(
                f"District row {spec.name} names {parent_name!r}, which is not "
                "a state row."
            )
        district = district_code(spec)
        if district // 100 != int(state):
            raise ValueError(
                f"District row {spec.name} (district {district}) is not in the "
                f"state of its parent {parent_name}."
            )
        children.append((index, parent_index, district))
    split = {index for index, _parent, _district in children}
    return DistrictSplitPlan(
        declared=declared,
        engine_specs=tuple(
            spec for index, spec in enumerate(declared) if index not in split
        ),
        direct_rows=tuple(direct_rows),
        children=tuple(children),
    )


def district_check_specs(plan: DistrictSplitPlan, district_codes: np.ndarray) -> tuple:
    """District rows the first chunk also materializes directly, as a check.

    One for each concept the district rows measure
    (:func:`soi_materializer_semantics`): the row whose district has the most
    households in the chunk (ties to the lower row). ``materialize_chunked``
    compares each with the row split from its parent and refuses any
    difference. That is the evidence that the engine's district mask is the
    households' district code, and that the parent measures what its district
    rows measure.
    """

    counts = Counter(int(code) for code in district_codes)
    best: dict[tuple, tuple[int, int]] = {}
    for index, _parent, district in plan.children:
        concept = soi_materializer_semantics(plan.declared[index])
        score = counts.get(district, 0)
        current = best.get(concept)
        if current is None or score > current[0]:
            best[concept] = (score, index)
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

    def add_column(
        self, row: int, low: int, values: np.ndarray, *, name: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Add one target's values for households ``low .. low+len(values)``.

        Returns the chunk positions and float32 values stored.
        """

        values32 = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values32).all():
            bad = int((~np.isfinite(values32)).sum())
            raise ValueError(
                f"Target {name!r} materialized {bad} non-finite household "
                "value(s); refusing to assemble the target matrix."
            )
        nonzero = np.flatnonzero(values32)
        stored = (nonzero, values32[nonzero])
        if len(nonzero):
            self._rows.append(np.full(len(nonzero), row, dtype=np.int32))
            self._cols.append((nonzero + low).astype(np.int32))
            self._data.append(stored[1])
        return stored

    def add_rows(self, rows: sparse.csr_array, at: Sequence[int], low: int) -> None:
        """Add chunk rows: row ``k`` of ``rows`` is target ``at[k]`` on the
        households ``low .. low + rows.shape[1]``."""

        if len(at) != rows.shape[0]:
            raise ValueError(f"{rows.shape[0]} row(s) for {len(at)} target index(es).")
        coo = sparse.coo_array(rows)
        if coo.data.dtype != np.float32:
            raise TypeError("target matrix data must stay float32.")
        self._rows.append(np.asarray(at, dtype=np.int32)[coo.row])
        self._cols.append((coo.col + low).astype(np.int32))
        self._data.append(coo.data)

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


def stored_rows(
    stored: Sequence[tuple[np.ndarray, np.ndarray]], n_households: int
) -> sparse.csr_array:
    """The CSR rows of what :meth:`SparseTargetAssembler.add_column` stored.

    ``stored`` holds, for each row, the chunk positions and float32 values
    that ``add_column`` returned.
    """

    indptr = np.zeros(len(stored) + 1, dtype=np.int64)
    np.cumsum([len(positions) for positions, _values in stored], out=indptr[1:])
    indices = np.concatenate(
        [np.empty(0, dtype=np.int64)]
        + [np.asarray(positions, dtype=np.int64) for positions, _values in stored]
    )
    data = np.concatenate(
        [np.empty(0, dtype=np.float32)]
        + [np.asarray(values, dtype=np.float32) for _positions, values in stored]
    )
    return sparse.csr_array(
        (data, indices, indptr), shape=(len(stored), int(n_households))
    )


def split_district_rows(
    parents: Sequence,
    stored: sparse.csr_array,
    children: Sequence,
    district_codes: np.ndarray,
    *,
    household_ids: np.ndarray,
) -> sparse.csr_array:
    """Each district row: its parent's stored row on the district's households.

    ``parents`` are the specs of the rows of ``stored``, ``children`` the
    district rows (each names one of ``parents``), and ``district_codes`` the
    district of each household (each column of ``stored``). The split is the
    shared :func:`microcosm.build.target_matrix.split_parent_rows`, as for the
    county rows. A stored household of a parent whose district has no row in
    the parent's block is refused first, by its household id.
    """

    codes = np.asarray(district_codes, dtype=np.int64)
    row_of = {spec.name: row for row, spec in enumerate(parents)}
    parent_rows = [row_of[spec.metadata[PARENT_KEY]] for spec in children]
    members = [{district_code(spec)} for spec in children]
    districts_of: dict[int, set[int]] = defaultdict(set)
    for row, member in zip(parent_rows, members, strict=True):
        districts_of[row] |= member
    for row, districts in districts_of.items():
        start, end = stored.indptr[row], stored.indptr[row + 1]
        positions = stored.indices[start:end]
        outside = positions[~np.isin(codes[positions], sorted(districts))]
        if len(outside):
            raise RuntimeError(
                f"{len(outside)} household(s) (household_id "
                f"{np.asarray(household_ids)[outside[:5]].tolist()}) carry "
                f"{parents[row].name} but sit in no district of its block: "
                "their congressional district is not one of their state's "
                "current-plan districts, or the block is missing that "
                "district's row."
            )
    return split_parent_rows(
        stored,
        parent_rows,
        members,
        codes,
        parent_names=[spec.name for spec in parents],
    )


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


def _reads_other_soi_columns(metadata: Mapping) -> bool:
    """Whether a saved IRS row names other model columns than this code reads."""

    if metadata.get("materializer") != SOI_MATERIALIZER:
        return False
    try:
        current = ",".join(_soi_base_variables(metadata["source_variable"]))
    except KeyError:  # This code no longer knows the concept.
        return True
    return current != (
        metadata.get("base_variables") or metadata.get("base_variable", "")
    )


def refuse_targets_of_older_code(targets, *, where: str) -> None:
    """Refuse saved targets that this code would misread or compute otherwise.

    Those are targets with the retired nesting keys, and IRS rows that older
    code read from other model columns: their saved matrix rows hold the old
    amounts. ``targets`` are role records (mappings) or specs (their metadata
    is read). ``where`` names the file, for the message.
    """

    for target in targets:
        metadata = target if isinstance(target, Mapping) else target.metadata
        retired = sorted(
            key for key in metadata if str(key).startswith(RETIRED_NESTING_KEY_PREFIXES)
        )
        if retired:
            raise SystemExit(
                f"{where} holds the metadata key {retired[0]!r}: {_OLDER_CODE}"
            )
        if _reads_other_soi_columns(metadata):
            columns = metadata.get("base_variables") or metadata.get("base_variable")
            raise SystemExit(
                f"{where} holds {metadata.get('source_variable')} rows that older "
                f"code read from {columns}. Re-run --stage materialize with the "
                "current tool."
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


def assign_scored_only_roles(
    records: Sequence[dict], measures: Mapping[str, tuple] | None = None
) -> dict:
    """Give the district rows of the scored-only measures their role; the receipt.

    ``measures`` is the ``scored_only_district_measures`` register (measure
    id -> reason and references), read from the package when omitted. A
    district SOI row of a listed measure that the district pass would make
    eligible gets its unit key and the scored-only role, so the draw
    (:func:`assign_target_roles`, run after this) never sees it and the
    training target set leaves it out; :func:`score_cd_scored_only` scores it
    after the solve. Every other record is left as it is: the state rows of a
    listed measure train. A district row of a listed measure with no state
    parent is refused, because the pro-rata baseline could not score it.

    The receipt gives, for each listed measure, its rows, its (state, concept
    family) units, its reason and its references, and lists the measures that
    have no row on the surface.
    """

    if measures is None:
        from microcosm.build.us_runtime.fiscal_targets import (
            US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES,
        )

        measures = US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES
    rows: Counter = Counter()
    units: dict[str, set[str]] = defaultdict(set)
    for record in records:
        measure = record.get("source_measure_id")
        if (
            measure not in measures
            or record.get("family") != "irs_soi"
            or record.get("geography_level") != GEOGRAPHY_CD
        ):
            continue
        unit = cd_holdout_unit_key(record)
        if unit is None:
            raise ValueError(
                f"{record['name']}: a district row of the scored-only measure "
                f"{measure} names no state parent, so the pro-rata baseline "
                "could not score it."
            )
        record["holdout_unit"] = unit
        record["role"] = ROLE_SCORED_ONLY
        rows[measure] += 1
        units[measure].add(unit)
    return {
        "register": "scored_only_district_measures",
        "scored_only_targets": sum(rows.values()),
        "scored_only_units": len(set().union(*units.values())) if units else 0,
        "measures": {
            measure: {
                "targets": rows[measure],
                "units": len(units[measure]),
                "reason": reason,
                "references": list(references),
            }
            for measure, (reason, references) in sorted(measures.items())
        },
        "measures_without_rows": sorted(set(measures) - set(rows)),
    }


#: The training, held-out and scored-only rows, the CSR-row measure and the
#: training target set are shared code (microcosm.build.target_holdouts,
#: microcosm#1728).
train_rows = target_holdouts.train_rows


holdout_rows = target_holdouts.holdout_rows


scored_only_rows = target_holdouts.scored_only_rows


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


def score_cd_scored_only(
    records: Sequence[Mapping],
    matrix: sparse.csr_array,
    *,
    design_weights: np.ndarray,
    final_weights: np.ndarray,
    cap: float,
    receipt: Mapping | None = None,
) -> dict:
    """Scored-only district targets, in the form of :func:`score_cd_holdout`.

    ``receipt`` is the materialize receipt of :func:`assign_scored_only_roles`
    as the run identity records it: its measures, with their reasons and
    references, head the score.
    """

    return target_holdouts.score_holdout(
        records,
        matrix,
        us_holdout_scoring(DISTRICT_HOLDOUT),
        design_weights=design_weights,
        final_weights=final_weights,
        cap=cap,
        receipt=receipt,
        role=ROLE_SCORED_ONLY,
    )


# ---------------------------------------------------------------------------
# Effective sample size over distinct households, weight share by spine
# ---------------------------------------------------------------------------


def kish_ess(weights: np.ndarray) -> float:
    """Kish ESS; refuses negative, NaN or infinite weights (microcosm#1585)."""
    from microcosm.calibrate.solve import effective_sample_size

    return effective_sample_size(weights)


#: The household columns that identify one source household across its copies
#: (the key of :func:`distinct_household_weights`).
DISTINCT_HOUSEHOLD_KEY = ("household_spine", "household_source_id")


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
    by spine. With ``district``, also what the weights do to each district
    (:func:`district_weight_measures`).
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
    if district is not None:
        summary.update(
            district_weight_measures(
                weights, district, spine=spine, source_id=source_id
            )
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
        summary["distinct_key"] = list(DISTINCT_HOUSEHOLD_KEY)
        # A row with no source id belongs to no distinct household, here and
        # in each district's figure; the count says whether that matters.
        summary["rows_without_source_id"] = int(pd.isna(np.asarray(source_id)).sum())
    return summary


# ---------------------------------------------------------------------------
# What a weight vector does to each district (report only)
# ---------------------------------------------------------------------------

#: The candidate district ESS floors the summary counts districts under. They
#: are report-only: no gate reads them (the gate's floors are its flags).
DISTRICT_ESS_REPORT_THRESHOLDS = (100, 150, 200)
#: A district's heaviest rows whose share of its weight is reported: this many
#: rows, and this fraction of its rows rounded up (``top_weight_share`` for
#: each district).
DISTRICT_TOP_ROWS = 5
DISTRICT_TOP_FRACTION = 0.01
#: The share of a district's weight whose holders are counted, heaviest first.
DISTRICT_HELD_WEIGHT_SHARE = 0.5
#: The weight summary's map of district ESS over distinct source households;
#: the release tool's district ESS gate reports on it.
DISTINCT_ESS_BY_DISTRICT = "effective_sample_size_distinct_households_by_district"


def _checked_weights(weights) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1:
        raise ValueError("weights must be one-dimensional.")
    if not np.isfinite(weights).all() or (weights < 0.0).any():
        raise ValueError("weights must be finite, non-negative values.")
    return weights


def _aligned(values, n: int, label: str) -> np.ndarray:
    values = np.asarray(values)
    if values.shape != (n,):
        raise ValueError(f"{values.shape} {label} do not align with {n} weights.")
    return values


def _groups(codes, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Each group's label (``str(code)``, sorted) and each row's group index."""

    labels, index = np.unique(
        _aligned(codes, n, "group codes").astype(str), return_inverse=True
    )
    return labels, index.reshape(-1)


def _heaviest_first(weights: np.ndarray, index: np.ndarray, n_groups: int):
    """The rows in group order, heaviest first in each group.

    Returns ``(order, rank, counts)``: the row order, each ordered row's rank
    in its group (0 for its heaviest row) and each group's row count. Rows of
    equal weight keep their input order.
    """

    order = np.lexsort((-weights, index))
    counts = np.bincount(index, minlength=n_groups)
    starts = np.cumsum(counts) - counts
    rank = np.arange(len(order)) - starts[index[order]]
    return order, rank, counts


def _by_label(labels: np.ndarray, values) -> dict:
    return {
        str(label): value for label, value in zip(labels, values.tolist(), strict=True)
    }


def _top_weight_share_by_group(weights, codes, rows_for) -> dict[str, float]:
    weights = _checked_weights(weights)
    labels, index = _groups(codes, len(weights))
    order, rank, counts = _heaviest_first(weights, index, len(labels))
    ordered_group, ordered_weight = index[order], weights[order]
    keep = rank < rows_for(counts)[ordered_group]
    top = np.bincount(
        ordered_group[keep], weights=ordered_weight[keep], minlength=len(labels)
    )
    # The total sums the same rows in the same order, so a group whose rows
    # are all kept has a share of exactly 1.
    total = np.bincount(ordered_group, weights=ordered_weight, minlength=len(labels))
    share = np.zeros(len(labels), dtype=np.float64)
    np.divide(top, total, out=share, where=total > 0)
    return _by_label(labels, share)


def top_rows_weight_share_by_group(
    weights, codes, rows: int = DISTRICT_TOP_ROWS
) -> dict[str, float]:
    """The share of each group's weight on its ``rows`` heaviest rows.

    A group with ``rows`` rows or fewer has a share of 1; a group whose
    weights are all zero has 0.0, as :func:`top_weight_share` gives the whole
    file. Groups are keyed by ``str(code)``, sorted, as
    :func:`microcosm.build.area_support.effective_sample_size_by_group` keys
    them. Refuses negative, NaN or infinite weights.
    """

    if isinstance(rows, bool) or not isinstance(rows, (int, np.integer)) or rows < 1:
        raise ValueError(f"rows must be a positive integer, got {rows!r}.")
    return _top_weight_share_by_group(
        weights, codes, lambda counts: np.minimum(counts, int(rows))
    )


def top_fraction_weight_share_by_group(
    weights, codes, fraction: float = DISTRICT_TOP_FRACTION
) -> dict[str, float]:
    """The share of each group's weight on its heaviest ``ceil(fraction * n)``
    rows, ``n`` the group's rows: :func:`top_weight_share` for each group."""

    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction!r}.")
    return _top_weight_share_by_group(
        weights,
        codes,
        lambda counts: np.maximum(1, np.ceil(float(fraction) * counts)).astype(
            np.int64
        ),
    )


def rows_holding_weight_share_by_group(
    weights, codes, share: float = DISTRICT_HELD_WEIGHT_SHARE
) -> dict[str, int]:
    """The fewest rows of each group, heaviest first, that hold ``share`` of
    its weight.

    A row counts once the group's heaviest rows up to and including it reach
    ``share`` of the group's total. A group whose weights are all zero holds
    nothing: 0.
    """

    if not 0.0 < float(share) <= 1.0:
        raise ValueError(f"share must be in (0, 1], got {share!r}.")
    weights = _checked_weights(weights)
    labels, index = _groups(codes, len(weights))
    order, _rank, counts = _heaviest_first(weights, index, len(labels))
    held = np.zeros(len(labels), dtype=np.int64)
    blocks = np.split(weights[order], np.cumsum(counts)[:-1])
    for group, block in enumerate(blocks):
        cumulative = np.cumsum(block)
        if len(cumulative) and cumulative[-1] > 0.0:
            reached = float(share) * cumulative[-1]
            held[group] = int(np.searchsorted(cumulative, reached, side="left")) + 1
    return _by_label(labels, held)


def weight_share_by_group(weights, codes, mask) -> dict[str, float]:
    """The share of each group's weight on the rows where ``mask`` holds.

    0.0 for a group whose weights are all zero.
    """

    weights = _checked_weights(weights)
    labels, index = _groups(codes, len(weights))
    mask = _aligned(mask, len(weights), "mask values").astype(bool)
    total = np.bincount(index, weights=weights, minlength=len(labels))
    selected = np.bincount(index[mask], weights=weights[mask], minlength=len(labels))
    share = np.zeros(len(labels), dtype=np.float64)
    np.divide(selected, total, out=share, where=total > 0)
    return _by_label(labels, share)


def rows_by_group(codes) -> dict[str, int]:
    """Each group's row count, keyed by ``str(code)``."""

    codes = np.asarray(codes)
    labels, index = _groups(codes, len(codes))
    return _by_label(labels, np.bincount(index, minlength=len(labels)))


def distinct_household_ess_by_group(
    weights, codes, spine, source_id
) -> dict[str, float]:
    """Kish ESS of each group over its distinct source households.

    The rows of a group that are copies of one source household (one
    ``(household_spine, household_source_id)``, the key of
    :func:`distinct_household_weights`) count once, with their weights
    summed; copies in two groups count in each. A row with no source id is
    in no distinct household, as in :func:`distinct_household_weights`, so a
    group none of whose rows has one has ESS 0.0. Groups are keyed as
    :func:`microcosm.build.area_support.effective_sample_size_by_group` keys
    them, and that function computes the ESS.
    """

    from microcosm.build.area_support import effective_sample_size_by_group

    weights = _checked_weights(weights)
    n = len(weights)
    if not n:
        return {}
    labels, index = _groups(codes, n)
    _spines, spine_index = np.unique(
        _aligned(spine, n, "spine labels").astype(str), return_inverse=True
    )
    frame = pd.DataFrame(
        {
            "group": index,
            "spine": spine_index.reshape(-1),
            "source": _aligned(source_id, n, "source ids"),
            "weight": weights,
        }
    )
    pooled = frame.groupby(["group", "spine", "source"], sort=True)["weight"].sum()
    group = pooled.index.get_level_values("group").to_numpy(dtype=np.int64)
    by_group = effective_sample_size_by_group(pooled.to_numpy(), labels[group])
    return {str(label): by_group.get(str(label), 0.0) for label in labels}


def ess_floor_summary(
    by_area: Mapping[str, float],
    thresholds: Sequence[float] = DISTRICT_ESS_REPORT_THRESHOLDS,
) -> dict[str, float | int]:
    """The distribution of areas' figures and how many are under each threshold.

    The number of areas, the lowest, the 10th percentile, the median, the
    90th percentile and the highest, then for each threshold how many areas
    are strictly under it (``under_<threshold>``). With no thresholds it is
    the distribution alone, for figures other than ESS, such as shares.
    """

    values = np.asarray(list(by_area.values()), dtype=np.float64)
    if not len(values):
        return {"n": 0}
    summary: dict[str, float | int] = {
        "n": int(len(values)),
        "lowest": float(values.min()),
        "p10": float(np.quantile(values, 0.1)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
        "highest": float(values.max()),
    }
    for threshold in thresholds:
        summary[f"under_{threshold}"] = int((values < threshold).sum())
    return summary


def district_weight_measures(
    weights,
    district,
    *,
    spine=None,
    source_id=None,
    donor_spine: str | None = None,
) -> dict:
    """What one household weight vector does to each congressional district.

    Report only; nothing reads it back into a solve. Arguments are the lean
    frame's household columns (``congressional_district_geoid``,
    ``household_spine``, ``household_source_id``) and a weight vector, so a
    calibrate run and a harness on a stored checkpoint compute the same
    figures. By district:

    - ``rows_by_district``: the district's rows;
    - ``effective_sample_size_distinct_households_by_district``: Kish ESS over
      the district's distinct source households (needs ``spine`` and
      ``source_id``);
    - ``top_5_rows_weight_share_by_district`` and
      ``top_1pct_weight_share_by_district``: the share of its weight on its
      5 heaviest rows and on its heaviest 1% of rows (rounded up);
    - ``rows_holding_half_weight_by_district``: the fewest rows, heaviest
      first, that hold half its weight;
    - ``donor_weight_share_by_district``: the share of its weight on donor
      rows, those whose spine is ``donor_spine`` (default: the pool's ASEC-PUF
      donor spine; needs ``spine``).

    Each map has its distribution across districts beside it
    (``..._distribution``). ``district_effective_sample_size_summary`` gives
    the lowest, the 10th percentile, the median, the 90th percentile and the
    highest district ESS over rows and over distinct households, and how many
    districts are under each of :data:`DISTRICT_ESS_REPORT_THRESHOLDS`
    (:func:`ess_floor_summary`).
    """

    from microcosm.build.area_support import effective_sample_size_by_group

    weights = _checked_weights(weights)
    district = _aligned(district, len(weights), "district codes")
    by_district: dict[str, dict] = {
        "rows_by_district": rows_by_group(district),
        "top_5_rows_weight_share_by_district": top_rows_weight_share_by_group(
            weights, district, DISTRICT_TOP_ROWS
        ),
        "top_1pct_weight_share_by_district": top_fraction_weight_share_by_group(
            weights, district, DISTRICT_TOP_FRACTION
        ),
        "rows_holding_half_weight_by_district": rows_holding_weight_share_by_group(
            weights, district, DISTRICT_HELD_WEIGHT_SHARE
        ),
    }
    summary = {
        "thresholds": list(DISTRICT_ESS_REPORT_THRESHOLDS),
        "rows": ess_floor_summary(effective_sample_size_by_group(weights, district)),
    }
    if spine is not None and source_id is not None:
        distinct = distinct_household_ess_by_group(weights, district, spine, source_id)
        by_district[DISTINCT_ESS_BY_DISTRICT] = distinct
        summary["distinct_households"] = ess_floor_summary(distinct)
    if spine is not None:
        if donor_spine is None:
            from microcosm.build.us_runtime.base_pool import ASEC_PUF_SPINE

            donor_spine = ASEC_PUF_SPINE
        donor = _aligned(spine, len(weights), "spine labels").astype(str) == str(
            donor_spine
        )
        by_district["donor_weight_share_by_district"] = weight_share_by_group(
            weights, district, donor
        )
    measures: dict[str, object] = {}
    for name, values in by_district.items():
        measures[name] = values
        if name != "rows_by_district":
            measures[f"{name}_distribution"] = _distribution(values)
    if spine is not None:
        measures["donor_spine"] = str(donor_spine)
    measures["district_effective_sample_size_summary"] = summary
    return measures


# ---------------------------------------------------------------------------
# The fit of every target row by family, level and role (report only)
# ---------------------------------------------------------------------------

#: Target-matrix rows whose estimates are computed in one block.
ROW_ESTIMATE_CHUNK = 4096


def row_estimates(
    matrix, weights, *, chunk_rows: int = ROW_ESTIMATE_CHUNK
) -> np.ndarray:
    """Every target row's estimate under ``weights`` (``matrix @ weights``).

    In float64, by :func:`microcosm.build.holdout.held_estimates` (the
    expression the held-out scoring uses), a block of rows at a time, so the
    widened copy of the matrix stays one block.
    """

    from microcosm.build.holdout import held_estimates

    n_rows = int(matrix.shape[0])
    estimates = np.empty(n_rows, dtype=np.float64)
    for low, high in iter_chunks(n_rows, int(chunk_rows)):
        estimates[low:high] = held_estimates(matrix, np.arange(low, high), weights)
    return estimates


def fit_by_family_level_role(
    records: Sequence[Mapping],
    targets,
    estimates: Mapping[str, np.ndarray],
    *,
    cap: float,
    role_field: str = "role",
) -> dict:
    """How close each cell of target rows comes to its targets (report only).

    A cell is the rows with one ``family``, one ``geography_level`` and one
    value of ``role_field``. The cells are whatever roles the records carry,
    so a new role makes new cells without a change here.
    ``targets`` and each vector of ``estimates`` are row-aligned with
    ``records``; ``estimates`` maps a label (the tool's ``design`` and
    ``calibrated``) to the rows' weighted sums under one weight vector
    (:func:`row_estimates`). Each cell gives its row count and, for each
    label, the held-out scoring's summary
    (:func:`microcosm.build.target_holdouts.error_summary`): the absolute
    relative error ``|estimate - target| / max(|target|, 1)`` (mean, median,
    90th percentile and largest), the share of rows within 10%, and the
    unweighted capped loss at ``cap``.
    """

    targets = np.asarray(targets, dtype=np.float64)
    if targets.shape != (len(records),):
        raise ValueError(
            f"{targets.shape} targets do not align with {len(records)} records."
        )
    vectors = {}
    for label, values in estimates.items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != targets.shape:
            raise ValueError(
                f"{values.shape} {label} estimates do not align with "
                f"{len(records)} records."
            )
        vectors[str(label)] = values
    cells: dict[tuple, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        key = (
            record.get("family"),
            record.get("geography_level"),
            record.get(role_field),
        )
        cells[key].append(index)
    table = []
    for (family, level, role), rows in sorted(
        cells.items(), key=lambda item: tuple(str(part) for part in item[0])
    ):
        rows = np.asarray(rows, dtype=np.int64)
        cell = {
            "family": family,
            "geography_level": level,
            "role": role,
            "rows": int(len(rows)),
        }
        for label, values in vectors.items():
            cell[label] = target_holdouts.error_summary(
                values[rows], targets[rows], cap=cap
            )
        table.append(cell)
    by_role = Counter(str(record.get(role_field)) for record in records)
    return {
        "report_only": True,
        "role_field": role_field,
        "error": (
            "|estimate - target| / max(|target|, 1); a row is within 10% when "
            "its error is at most 0.10"
        ),
        "target_loss_cap": float(cap),
        "rows_by_role": dict(sorted(by_role.items())),
        "cells": table,
    }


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
