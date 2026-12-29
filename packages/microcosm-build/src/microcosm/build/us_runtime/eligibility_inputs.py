"""SNAP eligibility and exemption inputs from measured CPS ASEC variables.

Without this stage the published dataset stores none of the demographic
inputs that SNAP work-requirement and student-eligibility rules read, so
each one silently takes its engine default: ``is_disabled`` False (no
disability exemptions anywhere), ``is_full_time_college_student`` False
(the SNAP student rules never bind), ``own_children_in_household`` 0
(``is_parent`` is False for everyone, erasing parent/child exemption
logic), and ``veterans_benefits`` 0 (``is_veteran`` — a formula over this
input — is False for everyone, erasing the pre-HR1 veteran ABAWD
exemption). That is the failure mode of microcosm issues #244/#248.

The stage writes these PolicyEngine-facing person input columns, each a
direct mapping of measured CPS ASEC person variables, reproducing the
retired enhanced-CPS pipeline's constructions (cited per mapping below
against the retired enhanced-CPS repo @ 42ed5d45c5; nothing is imputed):

- ``is_disabled`` ← any of the six ASEC disability-difficulty items
  (PEDISDRS, PEDISEAR, PEDISEYE, PEDISOUT, PEDISPHY, PEDISREM) == 1,
  then aligned with reported SSI receipt: an under-65 person with
  positive ``SSI_VAL`` is disabled, since SSI requires under-65
  recipients to be disabled or blind. Both steps are retired-pipeline
  constructions: the battery is ``datasets/cps/cps.py`` (the
  ``CPS_SSI_DISABILITY_DIFFICULTY_COLUMNS`` any-of), and the alignment
  is ``align_reported_ssi_disability`` in ``datasets/cps/takeup.py``,
  applied to ``is_disabled`` in ``cps.py``'s take-up block.
- ``is_blind`` ← PEDISEYE == 1 ("serious difficulty seeing even when
  wearing glasses").
- ``is_full_time_college_student`` ← A_HSCOL == 2 (enrolled in college
  or university) & A_FTPT == 1 (enrolled full-time in school). This is
  the retired pipeline's primary branch — ``cps.py`` applies the A_FTPT
  filter whenever the column is loaded, and ``census_cps.py`` includes
  A_FTPT in the raw person load, so the strict form is what the
  published surface ran. The retired A_HSCOL-only fallback (for loads
  without A_FTPT) is deliberately not reproduced: this stage requires
  A_FTPT and fails loudly if it is missing.
- ``own_children_in_household`` ← count of household members whose
  parent pointers (PEPAR1/PEPAR2, parent line numbers within PH_SEQ)
  resolve to the person.
- ``parent_1_id`` / ``parent_2_id`` ← the ``person_id`` of the household
  member the person's PEPAR1/PEPAR2 pointer resolves to within the same
  PH_SEQ, and ``0`` when the pointer is absent (<= 0), does not resolve
  to a co-resident line. A person recorded as their own parent is left
  as the data says and reported by the gate, never quietly rewritten.
  These are
  the same resolution ``own_children_in_household`` counts, kept as the
  relation rather than only its cardinality, so downstream rules can ask
  *whose* child a person is (microcosm#884,
  policyengine-us#9404). ``person_id`` already exists on the person table
  when this stage runs — the stage aligns its output on ``person_id`` —
  so the pointers resolve straight to the exported identifier and no
  later id-mapping pass is needed. Stored as int64, never float: the PUF
  support clone remaps person ids up to ``10**16``, past the 2**53 bound
  where float64 stops representing integers exactly.

  Sentinel note: ``assign_us_unit_structure`` mints ``person_id`` as a
  0-based ``arange``, so exactly one person in a frame carries id 0 and
  cannot be named by a 0-means-unknown pointer. Their co-resident
  children therefore read 0 and fall back to PolicyEngine-US's
  count-based proxy; :func:`us_eligibility_inputs_summary` reports how
  many pointers that costs (``pointers_unnameable_at_person_id_zero``)
  so it stays visible rather than silent, and the identity check
  excludes that one person for the same reason. Widening the sentinel is
  a contract change on the PolicyEngine-US side (policyengine-us#9404
  specifies 0), not something this stage decides.
- ``veterans_benefits`` ← VET_VAL (veterans' payments received).
- ``financial_assistance`` ← FIN_VAL (money from people outside the
  household) and ``survivor_benefits`` ← the survivor income whose source is
  workers' compensation, black lung or "other or don't know" (SUR_SC1/SUR_SC2
  codes 6, 7 and 10). :mod:`.survivor_income` has the split and its rules, and
  adds the other sources, which are pensions and estate income, to the survey
  half's own lines after the tax-file copies are final.

Ownership note: ``is_veteran`` is formula-owned in PolicyEngine-US
(derived from ``veterans_benefits``), so this stage exports the input
dollars and never the derived flag — storing formula-owned variables is
the over-export failure of microcosm #24.

Healing behavior: a frame that already carries every output column
*with signal* passes through untouched (idempotent). A frame carrying a
constant ``is_disabled`` — indistinguishable from the engine's broadcast
default — is recomputed from the raw columns rather than trusted.

Clone/pool note: the operator is declared ``pre_clone`` and
``cps_source``-scoped (``POOL_OPERATOR_CONTRACTS`` in
``multispine_pool``), so the pointers are resolved once per source
person, against PH_SEQ values ``asec_pool`` has already made unique
across pooled ASEC years. The PUF support clone that follows renumbers
``person_id``; :func:`microcosm.build.us_runtime.puf_support.clone_us_frame_for_puf_support`
therefore shifts these two columns with the rest of the person id
surface, preserving ``0``. The gate below re-checks co-residence, the
count bound, and int32 safety on whatever frame it is handed, so a missed
remap fails closed instead of exporting a stale pointer.

Existing-frame note: a frame that already carries the pre-#884 outputs
with signal (a ``--base-h5`` release input, an existing pool) keeps every
column it carries. If it lacks the parent ids but still carries the raw
pointers, the CPS evidence column and ``person_household_id``, the ids are
resolved from those carried columns and added; nothing else changes
(microcosm#1185). The resolution keys on ``(person_household_id, A_LINENO)``,
not ``(PH_SEQ, A_LINENO)``: a support clone keeps its source's PH_SEQ and line
numbers but sits in its own household, so the frame's household id is what
keeps each pointer inside its own copy of the household. Only rows with CPS
evidence (a non-empty ``PERIDNUM``, the column the pool's ``cps_source`` scope
reads) take part, on both sides of a pointer: ACS rows carry synthesized
reference-person links under the same PEPAR names (``acs_pums``), which
``acs_inputs`` deliberately reports as unknown (0). On the CPS rows the carried
``own_children_in_household`` came from the same pointers, so the stage
requires the two to agree exactly and fails closed if they do not. A frame
without those carried columns passes through untouched, without parent ids;
the gate asserts the parent-id identities only on frames that carry them.

``financial_assistance`` and ``survivor_benefits`` follow the same rule: a frame
built before their Census columns were fetched carries neither and stays as it
is. The gate requires both on any frame that carries either of them or one of
those columns.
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
from microcosm.build.us_runtime.survivor_income import (
    US_SURVIVOR_AND_ASSISTANCE_INPUTS,
    derive_us_survivor_and_assistance_inputs,
    us_inputs_nobody_reported,
    us_inputs_older_files_lack,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "US_ELIGIBILITY_INPUTS_NONCONSTANT_PERSON_COLUMNS",
    "US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS",
    "US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS",
    "US_ELIGIBILITY_INPUTS_REQUIRED_SOURCE_COLUMNS",
    "US_ELIGIBILITY_INPUTS_STAGE_NAME",
    "derive_us_eligibility_inputs_from_manifest",
    "us_eligibility_inputs_signal_gate",
    "us_eligibility_inputs_stage_spec",
    "us_eligibility_inputs_summary",
    "with_us_eligibility_inputs",
]

US_ELIGIBILITY_INPUTS_STAGE_NAME = "eligibility_inputs"

#: Person-referencing id columns this stage owns, in PEPAR pointer order.
#: They hold a co-resident parent's ``person_id`` (``0`` = unknown or
#: absent), so any operator that renumbers ``person_id`` must shift these
#: with it — see ``puf_support.clone_us_frame_for_puf_support``.
US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS: tuple[str, ...] = (
    "parent_1_id",
    "parent_2_id",
)

#: The PolicyEngine-facing person input columns this stage owns.
US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS: tuple[str, ...] = (
    "is_disabled",
    "is_blind",
    "is_full_time_college_student",
    "own_children_in_household",
    *US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
    "veterans_benefits",
)

#: The columns this stage owned before the parent ids (microcosm#884).
_LEGACY_OUTPUT_COLUMNS: tuple[str, ...] = tuple(
    column
    for column in US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS
    if column not in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
)

#: Release gates require these person columns to carry signal (≥2 values).
#: The parent ids are not among them: all-zero parent ids mean "unknown",
#: which PolicyEngine-US reads as "use the count-based proxy", so a frame
#: that has no parent pointers to resolve (an ACS-only or legacy base) is
#: valid with zeros. Their integrity is asserted by
#: :func:`_parent_id_invariant_failures` instead.
US_ELIGIBILITY_INPUTS_NONCONSTANT_PERSON_COLUMNS: tuple[str, ...] = (
    _LEGACY_OUTPUT_COLUMNS
)

#: PolicyEngine-US stores ``int`` variables as int32, and matches a parent id
#: against the household members' ``person_id``. Every id in a household that
#: carries a parent link must therefore survive an int32 cast unchanged.
_INT32_MAX = 2**31 - 1

#: The six ASEC disability-difficulty items; 1 means "yes".
_DISABILITY_DIFFICULTY_COLUMNS: tuple[str, ...] = (
    "PEDISDRS",
    "PEDISEAR",
    "PEDISEYE",
    "PEDISOUT",
    "PEDISPHY",
    "PEDISREM",
)

#: The two ASEC parent line pointers, in ``parent_1_id``/``parent_2_id``
#: order. Positional correspondence with
#: :data:`US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS` is load-bearing.
_PARENT_POINTER_COLUMNS: tuple[str, ...] = ("PEPAR1", "PEPAR2")

#: The frame's person identifier. Not an ASEC source column: it is the
#: structural id the stage aligns its output on, so it is already present.
_PERSON_ID_COLUMN = "person_id"

#: The frame's own household of each person. Unlike PH_SEQ it differs between
#: a support clone and its source, so carried pointers resolve against it.
_PERSON_HOUSEHOLD_ID_COLUMN = "person_household_id"

#: The household key this stage's parent pointers resolve within. The stage
#: runs before the PUF support clone, on CPS rows whose PH_SEQ ``asec_pool``
#: has made unique, and the count and the parent ids must share one key.
_PRE_CLONE_HOUSEHOLD_COLUMN = "PH_SEQ"

#: The raw CPS ASEC column that marks a CPS-lineage row. ACS rows do not carry
#: it; the multispine pool's ``cps_source`` scope reads the same column
#: (``multispine_pool._CPS_SOURCE_EVIDENCE_COLUMN``).
_CPS_EVIDENCE_COLUMN = "PERIDNUM"

#: Raw CPS ASEC person columns the derivation reads. PH_SEQ/A_LINENO are
#: the household sequence and person line number the parent pointers
#: (PEPAR1/PEPAR2) resolve against; SSI_VAL and A_AGE feed the reported-SSI
#: disability alignment.
US_ELIGIBILITY_INPUTS_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    *_DISABILITY_DIFFICULTY_COLUMNS,
    "A_HSCOL",
    "A_FTPT",
    *_PARENT_POINTER_COLUMNS,
    "PH_SEQ",
    "A_LINENO",
    "VET_VAL",
    "SSI_VAL",
    "A_AGE",
)

_SSI_DISABILITY_AGE_LIMIT = 65

_PERSON_WEIGHT_COLUMN = "person_weight"

_DERIVE_ELIGIBILITY_INPUTS_PARAMETER_KEYS = frozenset()


def us_eligibility_inputs_stage_spec() -> SourceStageSpec:
    """Load the packaged ``eligibility_inputs`` source-stage manifest entry."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    stage_map = manifest.stage_map()
    if US_ELIGIBILITY_INPUTS_STAGE_NAME not in stage_map:
        raise ValueError(
            f"US source manifest declares no "
            f"{US_ELIGIBILITY_INPUTS_STAGE_NAME!r} stage."
        )
    return stage_map[US_ELIGIBILITY_INPUTS_STAGE_NAME]


def _parent_pointers(
    frame: pd.DataFrame, *, household_column: str
) -> tuple[np.ndarray, list[np.ndarray]]:
    """The household key and the two numeric parent line pointers.

    Shared by the count and the id resolution so the two can never read
    the pointers differently — the release gate asserts the identity
    between them, and one normalization is what makes it hold.
    ``household_column`` names the household the line pointers resolve
    within (see :func:`_own_children_in_household`). ``PH_SEQ`` is read as
    a number, as it always was. Any other key is a frame membership id and
    is compared by its own value, as the other post-clone pointer resolvers
    compare ``person_household_id``: reading it as a number would merge the
    ids ``"01"`` and ``"1"`` and give an id such as ``"household-a"`` no
    household at all.
    """

    if household_column == _PRE_CLONE_HOUSEHOLD_COLUMN:
        household = pd.to_numeric(frame[household_column], errors="coerce").to_numpy()
    else:
        household = frame[household_column].to_numpy()
    pointers = [
        pd.to_numeric(frame[column], errors="coerce").to_numpy()
        for column in _PARENT_POINTER_COLUMNS
    ]
    return household, pointers


def _own_children_in_household(
    frame: pd.DataFrame, *, household_column: str
) -> np.ndarray:
    """Count each person's own children in the household via parent pointers.

    PEPAR1/PEPAR2 carry the A_LINENO of the person's first and second
    parent within the same household (or -1 when absent) — the retired
    enhanced-CPS pipeline's ``children_per_parent`` construction.

    ``household_column`` is the household the pointers resolve within, and
    every caller names it. This stage runs before the PUF support clone and
    passes ``PH_SEQ``, which ``asec_pool`` has made unique per household by
    then. A caller that runs on the assembled or cloned frame must pass the
    frame's ``person_household_id``, because ``PH_SEQ`` repeats there: a
    support clone keeps its source's ``PH_SEQ`` and line numbers in a
    household of its own, and spine assembly offsets ids but not ``PH_SEQ``,
    so pooled ASEC and ACS rows, both numbered from 1, can share one. A
    ``PH_SEQ`` key would count the children of every household sharing it.
    """

    counts: dict[tuple[object, float], int] = {}
    household_key, pointers = _parent_pointers(frame, household_column=household_column)
    for pointer in pointers:
        for household, parent_line in zip(household_key, pointer, strict=True):
            if parent_line > 0:
                key = (household, parent_line)
                counts[key] = counts.get(key, 0) + 1
    line_number = pd.to_numeric(frame["A_LINENO"], errors="coerce").to_numpy()
    return np.array(
        [
            float(counts.get((household, line), 0))
            for household, line in zip(household_key, line_number, strict=True)
        ],
        dtype=np.float64,
    )


def _parent_person_ids(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Resolve PEPAR1/PEPAR2 to the pointed-at member's ``person_id``.

    The pointer is a within-household A_LINENO, so the resolution keys on
    ``(PH_SEQ, A_LINENO)`` — exactly the pair
    :func:`_own_children_in_household` counts against. A pointer that is
    absent (``<= 0``), missing, or names a line no co-resident row
    carries resolves to ``0``: "unknown or absent", the value
    PolicyEngine-US reads as "fall back to the count-based proxy".

    Raises:
        SourceRuntimeError: If ``person_id`` is absent, or if a
            ``(PH_SEQ, A_LINENO)`` pair repeats. A repeated line makes the
            pointer ambiguous and would silently break the count identity,
            so it fails closed rather than picking a row.
    """

    if _PERSON_ID_COLUMN not in frame.columns:
        raise SourceRuntimeError(
            f"US eligibility-inputs parent-id resolution requires the person "
            f"table's {_PERSON_ID_COLUMN!r} column; the stage aligns its "
            "output on it, so it is present before the derivation runs."
        )
    household_key, pointers = _parent_pointers(
        frame, household_column=_PRE_CLONE_HOUSEHOLD_COLUMN
    )
    line_number = pd.to_numeric(frame["A_LINENO"], errors="coerce").to_numpy()
    person_id = pd.to_numeric(frame[_PERSON_ID_COLUMN], errors="raise").to_numpy(
        dtype=np.int64
    )
    person_id_by_line: dict[tuple[float, float], int] = {}
    for household, line, identifier in zip(
        household_key, line_number, person_id, strict=True
    ):
        if not np.isfinite(household) or not np.isfinite(line):
            # An unusable key can never be pointed at: the count treats it
            # the same way, so both surfaces read 0 for that row.
            continue
        key = (float(household), float(line))
        if key in person_id_by_line:
            raise SourceRuntimeError(
                "US eligibility-inputs parent-id resolution requires "
                "(PH_SEQ, A_LINENO) to identify at most one person; "
                f"household {key[0]:.0f} repeats line {key[1]:.0f}."
            )
        person_id_by_line[key] = int(identifier)
    resolved: dict[str, np.ndarray] = {}
    for column, pointer in zip(
        US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS, pointers, strict=True
    ):
        resolved[column] = np.array(
            [
                person_id_by_line.get((float(household), float(parent_line)), 0)
                if parent_line > 0 and np.isfinite(household)
                else 0
                for household, parent_line in zip(household_key, pointer, strict=True)
            ],
            dtype=np.int64,
        )
    return resolved


def derive_us_eligibility_inputs_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    _context: SourceRuntimeContext,
) -> pd.DataFrame:
    """Map raw ASEC demographic columns onto the PolicyEngine input names.

    The current frame must be the raw-column person table (from the stage's
    ``read_table`` operation).
    """

    if operation.kind != "derive_eligibility_inputs":
        raise SourceRuntimeError(
            f"US eligibility-inputs derivation received unexpected operation "
            f"{operation.kind!r}."
        )
    if frame is None:
        raise SourceRuntimeError(
            "US eligibility-inputs derivation requires the person table to "
            "be read first."
        )
    unexpected = sorted(
        set(operation.parameters) - _DERIVE_ELIGIBILITY_INPUTS_PARAMETER_KEYS
    )
    if unexpected:
        raise SourceRuntimeError(
            f"US eligibility-inputs derivation received unsupported "
            f"parameter(s): {unexpected}."
        )
    missing = [
        column
        for column in US_ELIGIBILITY_INPUTS_REQUIRED_SOURCE_COLUMNS
        if column not in frame.columns
    ]
    if missing:
        raise SourceRuntimeError(
            f"US eligibility-inputs derivation requires raw ASEC column(s): {missing}."
        )

    def _numeric(column: str) -> pd.Series:
        return pd.to_numeric(frame[column], errors="coerce")

    result = copy_for_pandas_writes(frame)
    difficulty_any = np.column_stack(
        [
            (_numeric(column) == 1).to_numpy()
            for column in _DISABILITY_DIFFICULTY_COLUMNS
        ]
    ).any(axis=1)
    # SSI alignment: under-65 reported-SSI recipients are disabled or blind
    # by program rule (the retired pipeline's align_reported_ssi_disability).
    reported_ssi = (_numeric("SSI_VAL").fillna(0.0) > 0).to_numpy()
    under_age_limit = (
        _numeric("A_AGE").fillna(0.0) < _SSI_DISABILITY_AGE_LIMIT
    ).to_numpy()
    result["is_disabled"] = difficulty_any | (reported_ssi & under_age_limit)
    result["is_blind"] = (_numeric("PEDISEYE") == 1).to_numpy()
    result["is_full_time_college_student"] = (
        (_numeric("A_HSCOL") == 2) & (_numeric("A_FTPT") == 1)
    ).to_numpy()
    result["own_children_in_household"] = _own_children_in_household(
        frame, household_column=_PRE_CLONE_HOUSEHOLD_COLUMN
    )
    for column, values in _parent_person_ids(frame).items():
        result[column] = values
    result["veterans_benefits"] = np.maximum(
        _numeric("VET_VAL").fillna(0.0).to_numpy(dtype=np.float64), 0.0
    )
    for column, values in derive_us_survivor_and_assistance_inputs(frame).items():
        result[column] = values
    return result


def _disabled_carries_signal(person: pd.DataFrame) -> bool:
    """Whether the persisted disability column is trustworthy as-is.

    A constant column (one observed value) is indistinguishable from the
    engine's broadcast default and must be recomputed, not passed through.
    """

    values = person["is_disabled"].dropna()
    return values.nunique() > 1


def _cps_evidence_mask(person: pd.DataFrame) -> np.ndarray:
    """Rows with a non-empty CPS evidence value (``PERIDNUM``)."""

    evidence = person[_CPS_EVIDENCE_COLUMN]
    available = evidence.notna()
    if pd.api.types.is_string_dtype(evidence.dtype) or evidence.dtype == object:
        available &= evidence.astype("string").str.strip().ne("").fillna(False)
    return available.to_numpy(dtype=bool)


def _integral_positive(values: np.ndarray) -> np.ndarray:
    """Finite, positive, whole-number entries (a usable line or pointer)."""

    finite = np.isfinite(values)
    whole = np.zeros(len(values), dtype=bool)
    whole[finite] = values[finite] == np.floor(values[finite])
    return finite & whole & (values > 0)


def _parent_ids_from_carried_pointers(
    person: pd.DataFrame,
) -> dict[str, np.ndarray] | None:
    """Resolve the parent ids of a frame that carries the pre-#884 outputs.

    Returns ``None`` when the frame lacks a column the resolution needs (the
    pointers, ``A_LINENO``, ``person_id``, ``person_household_id`` or the CPS
    evidence column) or carries a non-numeric household or person id; the
    frame then passes through without parent ids, as before microcosm#1185.

    A pointer names the person on the same ``A_LINENO`` in the pointing
    person's own ``person_household_id``. Only CPS-evidenced rows point or are
    pointed at; every other row reads 0 ("unknown"). Keys are exact int64, so
    household ids past 2**53 stay distinct.

    Raises:
        SourceRuntimeError: If ``(person_household_id, A_LINENO)`` repeats
            among CPS-evidenced rows (an ambiguous pointer), or if the
            resolved ids disagree with the carried
            ``own_children_in_household`` on a CPS-evidenced row. Both read
            the same pointers, so a disagreement means the frame's pointers or
            households no longer describe the relationships it was built from.
    """

    required = (
        *_PARENT_POINTER_COLUMNS,
        "A_LINENO",
        _PERSON_ID_COLUMN,
        _PERSON_HOUSEHOLD_ID_COLUMN,
        _CPS_EVIDENCE_COLUMN,
    )
    if any(column not in person.columns for column in required):
        return None
    household_values = pd.to_numeric(
        person[_PERSON_HOUSEHOLD_ID_COLUMN], errors="coerce"
    )
    person_id_values = pd.to_numeric(person[_PERSON_ID_COLUMN], errors="coerce")
    if household_values.isna().any() or person_id_values.isna().any():
        return None
    household = household_values.to_numpy(dtype=np.int64)
    person_id = person_id_values.to_numpy(dtype=np.int64)
    cps = _cps_evidence_mask(person)
    line = pd.to_numeric(person["A_LINENO"], errors="coerce").to_numpy(dtype=np.float64)

    person_id_by_line: dict[tuple[int, int], int] = {}
    for row in np.flatnonzero(cps & _integral_positive(line)).tolist():
        key = (int(household[row]), int(line[row]))
        if key in person_id_by_line:
            raise SourceRuntimeError(
                "US eligibility-inputs parent-id resolution on a carried frame "
                "requires (person_household_id, A_LINENO) to identify at most "
                f"one CPS person; household {key[0]} repeats line {key[1]}."
            )
        person_id_by_line[key] = int(person_id[row])

    resolved: dict[str, np.ndarray] = {}
    for column, pointer_column in zip(
        US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS, _PARENT_POINTER_COLUMNS, strict=True
    ):
        pointer = pd.to_numeric(person[pointer_column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        values = np.zeros(len(person), dtype=np.int64)
        for row in np.flatnonzero(cps & _integral_positive(pointer)).tolist():
            values[row] = person_id_by_line.get(
                (int(household[row]), int(pointer[row])), 0
            )
        resolved[column] = values

    observed = pd.to_numeric(
        person["own_children_in_household"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    expected = _pointed_at_counts(person_id, resolved)
    mismatched = cps & (observed != expected) & (person_id != 0)
    if mismatched.any():
        examples = [
            {
                "person_id": int(person_id[row]),
                "own_children_in_household": float(observed[row]),
                "pointed_at_by": float(expected[row]),
            }
            for row in np.flatnonzero(mismatched)[:5].tolist()
        ]
        raise SourceRuntimeError(
            "US eligibility-inputs parent ids resolved on a carried frame "
            "disagree with its own_children_in_household for "
            f"{int(mismatched.sum())} CPS person(s); both come from the same "
            f"PEPAR pointers. Examples: {examples}."
        )
    return resolved


@fragmentation_warnings_silenced()
def with_us_eligibility_inputs(frame: Frame, *, seed: int, time_period: int) -> Frame:
    """Run the ``eligibility_inputs`` manifest stage over a US frame.

    A frame already carrying every output column with a non-constant
    disability distribution passes through untouched (idempotent). A frame
    carrying every output column except the parent ids keeps its values and
    gains the ids from its carried pointers, when it has the columns
    :func:`_parent_ids_from_carried_pointers` reads; otherwise it too passes
    through untouched. Any other surface — columns missing, or disability
    constant at the engine default — is recomputed from the raw ASEC columns.

    Args:
        frame: A US-schema frame whose person table still carries the raw
            CPS ASEC source columns (unless the outputs already carry
            signal).
        seed: Build-wide imputation seed (recorded in the stage run; the
            derivation itself is deterministic).
        time_period: The dataset's time period.

    Returns:
        A new frame whose person table carries every eligibility column, and
        ``financial_assistance`` and ``survivor_benefits`` when it carries their
        Census columns.
        The parent-id columns land as int64 so a clone-remapped
        ``person_id`` past 2**53 stays exact.

    Raises:
        ValueError: If the frame is not US-schema or the stage output does
            not cover every person.
        SourceRuntimeError: If required raw ASEC columns are missing, if
            the parent pointers cannot be resolved unambiguously, or if ids
            resolved on a carried frame disagree with its carried
            ``own_children_in_household``.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US eligibility inputs require the US schema.")
    person = frame.table("person")
    have_legacy = all(
        column in person.columns for column in _LEGACY_OUTPUT_COLUMNS
    ) and _disabled_carries_signal(person)
    if have_legacy:
        # A frame that already carries trusted eligibility inputs keeps every
        # value it has: recomputing here would overwrite carried values with
        # raw-column re-derivations. A frame built before the parent ids
        # existed (a --base-h5 input, an existing pool) gains them from its
        # carried pointers when it still has them (microcosm#1185). The
        # resolution keys on the frame's own household, because a clone or a
        # pooled frame repeats (PH_SEQ, A_LINENO) pairs. Without those
        # columns, PolicyEngine-US uses its count-based proxy, as before
        # microcosm#884.
        if any(
            column in person.columns
            for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
        ):
            # Ids already present (or one without its pair, which the gate
            # refuses) are never rewritten.
            return frame
        carried = _parent_ids_from_carried_pointers(person)
        if carried is None:
            return frame
        return frame.with_columns("person", **carried)

    stage_person = copy_for_pandas_writes(person)
    stage_person[_PERSON_WEIGHT_COLUMN] = frame.resolve_weights("person").values
    output = run_source_stage(
        us_eligibility_inputs_stage_spec(),
        tables={"person": stage_person},
        operation_handlers={
            "derive_eligibility_inputs": derive_us_eligibility_inputs_from_manifest,
        },
        config=SourceRuntimeConfig(seed=int(seed), target_year=int(time_period)),
    )
    aligned = output.set_index("person_id").reindex(person["person_id"])
    written = (
        *US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS,
        *(
            column
            for column in US_SURVIVOR_AND_ASSISTANCE_INPUTS
            if column in aligned.columns
        ),
    )
    for column in written:
        if aligned[column].isna().any():
            raise ValueError(
                f"US eligibility-inputs stage output does not cover every "
                f"person for {column!r}."
            )
    # Where the relationships are measured, the count and the ids come from
    # the same pointers, so they must agree exactly. Downstream frames (ACS
    # rows with imputed counts and zero pointers, clones of the person who
    # held id 0) only satisfy the weaker gate identity.
    derived = aligned.reset_index()
    mismatched = _count_identity_mismatches(derived)
    if mismatched:
        raise SourceRuntimeError(
            "US eligibility-inputs derivation produced own_children_in_household "
            "counts that disagree with the resolved parent ids for "
            f"{mismatched} person(s); both read the same PEPAR pointers, so this "
            "is a derivation defect."
        )

    bool_columns = ("is_disabled", "is_blind", "is_full_time_college_student")
    output_columns: dict[str, np.ndarray] = {}
    for column in written:
        if column in bool_columns:
            output_columns[column] = aligned[column].to_numpy(dtype=bool)
        elif column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS:
            output_columns[column] = pd.to_numeric(
                aligned[column], errors="raise"
            ).to_numpy(dtype=np.int64)
        else:
            output_columns[column] = aligned[column].to_numpy(dtype=np.float64)
    return frame.with_columns("person", **output_columns)


def _pointed_at_counts(
    person_id: np.ndarray, resolved: dict[str, np.ndarray]
) -> np.ndarray:
    """How many people's parent ids name each person (by row)."""

    position_by_id = {
        identifier: index for index, identifier in enumerate(person_id.tolist())
    }
    counts = np.zeros(len(person_id), dtype=np.float64)
    for column_ids in resolved.values():
        for value in column_ids[column_ids > 0].tolist():
            position = position_by_id.get(int(value))
            if position is not None:
                counts[position] += 1.0
    return counts


def _count_identity_mismatches(person: pd.DataFrame) -> int:
    """Rows whose child count differs from the number of ids naming them.

    Exact on a freshly derived CPS frame, except for the one person holding
    ``person_id`` 0, whom a 0-means-unknown pointer cannot name.
    """

    person_id = pd.to_numeric(person[_PERSON_ID_COLUMN], errors="raise").to_numpy(
        dtype=np.int64
    )
    resolved = {
        column: pd.to_numeric(person[column], errors="raise").to_numpy(dtype=np.int64)
        for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
    }
    observed = pd.to_numeric(
        person["own_children_in_household"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    expected = _pointed_at_counts(person_id, resolved)
    return int(((observed != expected) & (person_id != 0)).sum())


def us_eligibility_inputs_summary(
    frame: Frame,
    *,
    disabled_share_band: tuple[float, float],
    full_time_student_share_band: tuple[float, float],
    parent_share_band: tuple[float, float],
    veterans_benefits_share_band: tuple[float, float],
) -> dict[str, object]:
    """Weighted eligibility-share summary for gates and release manifests."""

    person = frame.table("person")
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    total_weight = float(weights.sum())

    def _share(mask: np.ndarray) -> float:
        return float(weights[mask].sum()) / total_weight if total_weight > 0 else 0.0

    disabled = person["is_disabled"].astype(bool).to_numpy()
    student = person["is_full_time_college_student"].astype(bool).to_numpy()
    children = pd.to_numeric(
        person["own_children_in_household"], errors="coerce"
    ).fillna(0.0)
    veterans = pd.to_numeric(person["veterans_benefits"], errors="coerce").fillna(0.0)
    unique_counts = {
        column: int(person[column].dropna().nunique())
        for column in (
            *US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS,
            *US_SURVIVOR_AND_ASSISTANCE_INPUTS,
        )
        if column in person.columns
    }
    summary: dict[str, object] = {
        "disabled_share": _share(disabled),
        "full_time_college_student_share": _share(student),
        "parent_share": _share(children.to_numpy() > 0),
        "veterans_benefits_share": _share(veterans.to_numpy() > 0),
        "disabled_share_band": list(disabled_share_band),
        "full_time_student_share_band": list(full_time_student_share_band),
        "parent_share_band": list(parent_share_band),
        "veterans_benefits_share_band": list(veterans_benefits_share_band),
        "unique_counts": unique_counts,
    }
    if all(
        column in person.columns for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
    ):
        pointed_at_any = np.zeros(len(person), dtype=bool)
        for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS:
            values = pd.to_numeric(person[column], errors="coerce").fillna(0).to_numpy()
            pointed_at_any |= values > 0
            summary[f"{column}_resolved_share"] = _share(values > 0)
        # Diagnostic only: reported, never banded. The invariants below are
        # exact identities, so this stage does not guess an empirical band
        # for a surface no published build has measured yet.
        summary["any_parent_id_resolved_share"] = _share(pointed_at_any)
        summary["pointers_unnameable_at_person_id_zero"] = (
            _pointers_unnameable_at_person_id_zero(person)
        )
    return summary


def _pointers_unnameable_at_person_id_zero(person: pd.DataFrame) -> int:
    """Pointers lost because the parent they name is the person holding id 0.

    ``person_id`` is 0-based and ``0`` is the "unknown parent" sentinel, so
    one person per frame cannot be named. Their children read 0 and fall back
    to the count-based proxy; this reports how many that is.
    """

    if _PERSON_ID_COLUMN not in person.columns:
        return 0
    identifiers = pd.to_numeric(person[_PERSON_ID_COLUMN], errors="coerce")
    at_zero = identifiers == 0
    if not bool(at_zero.any()):
        return 0
    children = pd.to_numeric(
        person.loc[at_zero, "own_children_in_household"], errors="coerce"
    )
    return int(children.fillna(0.0).sum())


def _parent_id_invariant_failures(person: pd.DataFrame) -> list[str]:
    """Exact identities every resolved parent-id surface must satisfy.

    These are not plausibility bands. Each is a structural consequence of
    "``parent_k_id`` is the ``person_id`` of a co-resident parent, or 0",
    so any violation is a build defect — a stale pointer carried through
    an id remap, a dropped household member, a donated id — rather than an
    unusual population.
    """

    failures: list[str] = []
    if _PERSON_ID_COLUMN not in person.columns:
        return [
            f"{_PERSON_ID_COLUMN!r} is absent, so the parent-id identities "
            "cannot be checked."
        ]
    person_id = pd.to_numeric(person[_PERSON_ID_COLUMN], errors="coerce")
    if person_id.isna().any():
        return [f"{_PERSON_ID_COLUMN!r} carries non-numeric values."]
    person_id = person_id.to_numpy(dtype=np.int64)
    known_ids = set(person_id.tolist())

    resolved: dict[str, np.ndarray] = {}
    for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS:
        values = pd.to_numeric(person[column], errors="coerce")
        if values.isna().any():
            failures.append(
                f"{column}: {int(values.isna().sum())} row(s) carry no value; "
                "an unknown parent must be stored as 0, never as null."
            )
            values = values.fillna(0)
        integral = values.to_numpy(dtype=np.float64)
        if not np.all(integral == np.floor(integral)):
            failures.append(f"{column}: carries non-integral person ids.")
        column_ids = values.fillna(0).to_numpy(dtype=np.int64)
        if (column_ids < 0).any():
            failures.append(f"{column}: carries negative person ids.")
        resolved[column] = column_ids

    for column, column_ids in resolved.items():
        pointed = column_ids > 0
        unknown = {
            int(value)
            for value in np.unique(column_ids[pointed])
            if int(value) not in known_ids
        }
        if unknown:
            failures.append(
                f"{column}: {len(unknown)} value(s) name no person in the "
                f"table (examples {sorted(unknown)[:5]}) — a stale pointer "
                "survives an id remap that did not shift this column."
            )
        self_pointed = pointed & (column_ids == person_id)
        if self_pointed.any():
            failures.append(
                f"{column}: {int(self_pointed.sum())} person(s) are recorded "
                "as their own parent."
            )

    household_column = "person_household_id"
    if household_column in person.columns:
        household = pd.to_numeric(person[household_column], errors="coerce")
        if household.isna().any():
            failures.append(f"{household_column!r} carries non-numeric values.")
        else:
            # Exact integers: household ids can run past 2**53, where a float
            # comparison would call two different households equal.
            household_ids = household.to_numpy(dtype=np.int64)
            household_by_id = dict(
                zip(person_id.tolist(), household_ids.tolist(), strict=True)
            )
            linked_households: set[int] = set()
            for column, column_ids in resolved.items():
                pointed = np.flatnonzero(column_ids > 0)
                offsite = 0
                for row in pointed.tolist():
                    parent_household = household_by_id.get(int(column_ids[row]))
                    # A name no person carries is reported above as unknown.
                    if parent_household is None:
                        continue
                    if parent_household != int(household_ids[row]):
                        offsite += 1
                    linked_households.add(int(household_ids[row]))
                if offsite:
                    failures.append(
                        f"{column}: {offsite} pointer(s) name a person outside "
                        "the pointing person's household; a parent id is only "
                        "ever a co-resident."
                    )
            if linked_households:
                in_linked = np.isin(household_ids, list(linked_households))
                linked_ids = person_id[in_linked]
                out_of_range = (linked_ids < 0) | (linked_ids > _INT32_MAX)
                if out_of_range.any():
                    failures.append(
                        f"{int(out_of_range.sum())} person_id(s) in households "
                        f"that carry a parent link fall outside [0, {_INT32_MAX}]. "
                        "PolicyEngine-US stores parent and person ids as int32, "
                        "so such ids would wrap and could name the wrong member "
                        "or collide with the 0 sentinel; renumber person ids "
                        "(and both parent-id columns with them) before export."
                    )

    # Every id naming a person counts toward that person's own children, so
    # the count can never be smaller. It can be larger: ACS rows carry an
    # imputed count with pointers declared unknown, and the person who held
    # id 0 (unnameable) keeps their count after a clone renumbers them. The
    # exact equality holds where relationships are measured and is checked
    # when the stage derives them.
    pointed_at_by = _pointed_at_counts(person_id, resolved)
    observed = (
        pd.to_numeric(person["own_children_in_household"], errors="coerce")
        .fillna(-1.0)
        .to_numpy(dtype=np.float64)
    )
    overcounted = pointed_at_by > observed
    if overcounted.any():
        examples = [
            {
                "person_id": int(person_id[index]),
                "own_children_in_household": float(observed[index]),
                "pointed_at_by": float(pointed_at_by[index]),
            }
            for index in np.flatnonzero(overcounted)[:5]
        ]
        failures.append(
            f"{int(overcounted.sum())} person(s) are named as a parent by more "
            "people than own_children_in_household counts; a parent id can "
            f"only name a person's own co-resident child. Examples: {examples}."
        )
    return failures


# The gate takes ``disabled_share_band`` from its entry in us/checks.json.
# Weighted share of all persons flagged disabled must land in this band.
# The six-item ASEC difficulty battery yields ~10% of all persons
# (children included); the SSI alignment adds a fraction of a point.
#
# The gate takes ``full_time_student_share_band`` from its entry in
# us/checks.json.
# Weighted share of all persons enrolled full-time in college must land
# in this band (NCES: ~11M full-time postsecondary students ≈ 3-4% of
# the population).
#
# The gate takes ``parent_share_band`` from its entry in us/checks.json.
# Weighted share of all persons with at least one own child in the
# household must land in this band (roughly a quarter of persons are
# parents of a co-resident child).
#
# The gate takes ``veterans_benefits_share_band`` from its entry in
# us/checks.json.
# Weighted share of all persons with positive veterans' payments must
# land in this band (VA compensation/pension reaches ~2% of persons;
# the ASEC measures somewhat less).
def us_eligibility_inputs_signal_gate(
    frame: Frame,
    *,
    disabled_share_band: tuple[float, float],
    full_time_student_share_band: tuple[float, float],
    parent_share_band: tuple[float, float],
    veterans_benefits_share_band: tuple[float, float],
) -> GateResult:
    """Require the eligibility surface to carry plausible distributions.

    Fails when a column is missing or constant, or when the weighted
    disabled, full-time-student, parent, or veterans'-payment shares leave
    their plausibility bands — each of which reproduces (or inverts) the
    everyone-defaults failure of microcosm #244.

    It also asserts the parent-id identities from
    :func:`_parent_id_invariant_failures`: every resolved pointer names a
    co-resident person, nobody parents themselves, nobody is named as a
    parent by more people than ``own_children_in_household`` counts, and
    every id in a linked household survives PolicyEngine-US's int32 storage
    (microcosm#884). Those hold for every valid frame, so they fail closed
    on a stale or donated id rather than on an unusual population. The
    parent ids themselves may be all zero ("unknown").

    ``financial_assistance`` and ``survivor_benefits`` must be there on a frame
    built with them, and vary unless the Census columns show that nobody in it
    reported such money (:func:`.survivor_income.us_inputs_nobody_reported`): a
    small sample can lack the rarer one. A frame built before them carries
    neither, nor their Census columns, and passes without
    (:func:`.survivor_income.us_inputs_older_files_lack`).
    """

    person = frame.table("person")
    failures: list[str] = []
    # The parent ids are optional: a frame built before them (or without raw
    # pointers) carries none, and PolicyEngine-US then uses its count-based
    # proxy. When present, their identities are asserted below.
    required = (
        *_LEGACY_OUTPUT_COLUMNS,
        *(
            ()
            if us_inputs_older_files_lack(frame)
            else US_SURVIVOR_AND_ASSISTANCE_INPUTS
        ),
    )
    missing = [column for column in required if column not in person.columns]
    if missing:
        return GateResult(
            name="eligibility_inputs_signal",
            passed=False,
            failures=(f"person columns missing: {missing}.",),
            details={"missing": missing},
        )

    summary = us_eligibility_inputs_summary(
        frame,
        disabled_share_band=disabled_share_band,
        full_time_student_share_band=full_time_student_share_band,
        parent_share_band=parent_share_band,
        veterans_benefits_share_band=veterans_benefits_share_band,
    )
    for column, count in summary["unique_counts"].items():
        if column not in required:
            continue
        if count < 2 and column not in us_inputs_nobody_reported(frame):
            failures.append(
                f"{column}: constant column (one observed value) — the "
                "eligibility surface carries no signal."
            )
    for share_key, band_key, label in (
        ("disabled_share", "disabled_share_band", "disabled share"),
        (
            "full_time_college_student_share",
            "full_time_student_share_band",
            "full-time college student share",
        ),
        ("parent_share", "parent_share_band", "parent share"),
        (
            "veterans_benefits_share",
            "veterans_benefits_share_band",
            "veterans' payments share",
        ),
    ):
        share = float(summary[share_key])
        low, high = summary[band_key]
        if not (low <= share <= high):
            failures.append(
                f"{label} {share:.3f} outside plausibility band [{low}, {high}]."
            )
    parent_columns = [
        column
        for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
        if column in person.columns
    ]
    if parent_columns and len(parent_columns) != len(
        US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
    ):
        failures.append(
            f"person columns {parent_columns} are present without their pair; "
            f"the parent ids {list(US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS)} are "
            "written together."
        )
    elif parent_columns:
        failures.extend(_parent_id_invariant_failures(person))
    return GateResult(
        name="eligibility_inputs_signal",
        passed=not failures,
        failures=tuple(failures),
        details=summary,
    )
