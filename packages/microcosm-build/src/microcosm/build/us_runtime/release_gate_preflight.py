"""Statically-knowable US release-gate failures, computed without a solve.

Build M release attempts 9/10/11 each burned ~2h of calibration to surface ONE
gate-group failure that was already determined by the *inputs* — the base pool
values, the frozen selection, and the target/coverage registry — and needed no
weight solve to see. This module recovers those signals in minutes so a release
launch is not the first place a knowable defect is caught.

Five checks, each mirroring a live release gate but evaluated pre-solve:

1. **Selection carryover** — does the frozen selection-source manifest map
   cleanly onto the base pool? (Reuses
   :meth:`~microcosm.build.us_runtime.warm_start_selection.SelectionSource.base_selection_mask`
   in ``frozen_support`` mode: an unmapped/ambiguous/non-unique key is the same
   hard failure the release refuses on, found in seconds instead of after a
   base rebuild.)

2. **Zero-support preview** — for every compiled *positive* fiscal target, its
   materialized support under the selection at base weights. A positive target
   whose estimate is ~0 pre-solve has no records to move and stays a structural
   zero after calibration (the release ``zero_support`` gate's exact condition,
   ``initial_estimate ~ final_estimate ~ 0``). Direct-column targets are checked
   by reusing the calibrate constraint compiler
   (:func:`microcosm.calibrate.matrix.build_constraint_matrix`); targets whose
   measure is engine-derived (needs a microsim materialization pass) are marked
   explicitly as *not statically checkable* rather than silently passed.

3. **Export-mass parity risk** — the release's export input-mass check, run
   with the pool at *base* weights as its candidate, against the run's
   current-build reference record (microcosm#2088), at the values
   ``us/checks.json`` pins and on the receipts the US register holds for that
   build. A column the check fails at base weights is an AT-RISK signal: the
   solve optimizes the target surface, not this untargeted column, so a
   pre-solve failure usually stays. The check is the gate itself
   (:func:`microcosm.build.us_runtime.input_mass_reference.us_current_build_input_mass_parity_gate`),
   so each column's class comes from the gate's drift table and this check
   keeps no band arithmetic of its own. The gate compares Schedule E line 32,
   the pension split and the summed columns on its declared terms
   (:data:`microcosm.build.us_runtime.input_mass.US_INPUT_MASS_TERMS`). When a
   pool column counts more than one column, the check's details name them, as
   the gate's do.

4. **Smoke-probe support audit** — for every reform-coverage probe, for every
   ``binding_inputs`` leaf: pool nonzero support, *selected* nonzero support
   (via the frame's declared entity->household linkage), selected weighted mass,
   and the pool sign-leg decomposition (positive/negative weighted). A leaf with
   pool support but **zero selected support** is the ``keogh_distributions``
   restoration-vs-frozen-selection failure (microcosm#434): the smoke gate's only
   teeth, computed as a set intersection instead of after a solve. A thin
   selection (<5 records) or a signed leaf whose net sign contradicts the
   probe's declared ``expected_sign`` (the ``farm_operations_income`` net-+$10.4B
   Schedule-F-loss-heavy defect, microcosm#432) is AT-RISK.

5. **SPM measurement composition** — does every SPM unit have a classified
   adult? In ``spm-calculator`` 1.0.0 a *single* SPM unit whose members are all
   under 18, with none aged 15-17 carrying an SPM independence role, raises
   ``SPMInputError("SPM_COMPOSITION_REQUIRED")`` for the SPM measurement of
   **every unit in its simulation** (``spm_calculator/policyengine_adapter.py``
   ``policyengine_amount``: ``if np.any(adults < 1): raise``). The release's 104
   state SPM poverty levels are measured on the written H5, one engine per
   household batch (the release tool's post-export scorer, microcosm#956),
   *after* calibration, export and the NPZ write, so that engine traceback —
   which names neither the unit nor a remedy, and aborts the stage — is what an
   operator gets hours into a build. This reproduces the engine rule
   (``adult = (age >= 18) | ((age >= 15) & role)``) over frame columns and names
   the offending units and the remedy in seconds.

**New lineage** (``run_preflight(new_lineage=True)``, CLI ``--new-lineage``). A
release built on a fresh base with no selection source is a new lineage
(``docs/us-release-build-rule.md`` section 3): the release tool reduces the base
to a frozen support only when a selection source is supplied, so it calibrates
the whole base, and there is no prior selection to carry over. In that mode
check 1 is recorded as ``SKIPPED`` with reason ``new_lineage`` instead of being
run, and nothing else about it is dropped: the one refusal inside check 1 that
is a property of the base rather than of a selection — the base must carry the
materialized PUF capital-gains own-tail, which the release tool requires on
every arm right after the base loads — runs as its own check,
``capital_gains_tail_presence``. Checks 2-5 run unchanged, graded on the whole
base (the population a no-selection release calibrates) instead of a frozen
subset. The mode is opt-in and mutually exclusive with a selection-source
manifest; without it a manifest is required, as before.

**Checks mode** (``run_preflight(checks=...)``, CLI ``--checks``). ``enforce``,
the default, and ``report`` grade every check. They differ in the base pool
they read: ``enforce`` refuses a pool whose own checks failed (status
``gate_failed``), and ``report`` reads it and carries its red verdict in the
report without changing the exit code. ``skip`` loads nothing and grades
every check ``SKIPPED`` with reason :data:`CHECKS_SKIPPED_REASON`, so the
report exits 0.

The pure check functions take frames and already-loaded registry material so they
unit-test on tiny synthetic fixtures with no policyengine-us and no large H5.
:func:`run_preflight` is the runbook entry point that loads the real artifacts
and reuses the release tool's own register and engine input-variable surface.

**Entries** (microcosm#1585 item 11). :func:`run_preflight` grades the checks
as the entries of the ``release_check_preflight`` part of ``us/checks.json``,
in that part's one stage, through the shared check runner: each ``*_verdict``
function here grades one check and returns its verdict under the entry's
check name. The run reports every entry and stops at none (it does not
enforce, and it is not a release candidate), and it writes the part's results
file. A ``release_blocking`` entry that fails makes the exit code 1; a
``diagnostic`` one, the export-mass parity risk or thin smoke-probe support,
makes it 2 when nothing blocks. A check with nothing to grade is
``evidence_absent``, which blocks nothing, and the report lists it as
``SKIPPED`` with today's reason.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.check_run import (
    CHECK_RESULTS_FILENAME,
    CheckRun,
    StageBlockedError,
    StageResult,
    open_check_run,
)
from microcosm.build.gate_battery import GateStatus
from microcosm.build.gates import GateResult
from microcosm.build.input_mass_policy import INPUT_MASS_FAILING_CLASSES
from microcosm.build.us_runtime.battery_bindings import us_part_manifest
from microcosm.build.us_runtime.fiscal_targets import USReleaseTargetOptions
from microcosm.build.us_runtime.h5_io import (
    identify_us_multispine_pool_manifest,
    load_authenticated_us_multispine_pool_for_release,
    require_authenticated_us_multispine_pool_h5,
    us_multispine_pool_release_receipt,
)
from microcosm.build.us_runtime.input_mass import us_input_mass_totals
from microcosm.build.us_runtime.input_mass_reference import (
    US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP,
    US_EXPORT_INPUT_MASS_MINIMUM_REFERENCE_TOTAL,
    US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE,
    USReviewedExclusion,
    load_us_input_mass_reference,
    us_current_build_input_mass_parity_gate,
    us_export_input_mass_policy,
    us_input_mass_reviewed_exclusions,
    us_term_carriers,
    us_totals_on_terms,
)
from microcosm.build.us_runtime.puf_capital_gains_tail import (
    assert_puf_capital_gains_tail_survives_selection,
)
from microcosm.build.us_runtime.release_input_coverage import (
    ReformCoverageProbe,
    us_release_reform_coverage_probes,
)
from microcosm.build.us_runtime.spm_composition import (
    _MAX_REPORTED_SPM_UNITS,
    MAX_REPORTED_SPM_UNITS_HARD_CAP,
    SPM_COMPOSITION_REMEDY,
    CheckResult,
    PreflightStatus,
    check_spm_composition,
    spm_independence_role,
)
from microcosm.build.us_runtime.warm_start_selection import (
    SelectionSource,
    load_selection_source_from_manifest,
)
from microcosm.calibrate.matrix import build_constraint_matrix
from microcosm.calibrate.registry import TargetRegistry, TargetSpec
from microcosm.diagnostics.check_constants import CHECK_GROUP_MODES, CheckGroupMode
from microcosm.frame import Frame

__all__ = [
    "MAX_REPORTED_SPM_UNITS_HARD_CAP",
    "NEW_LINEAGE_SKIP_REASON",
    "SPM_COMPOSITION_REMEDY",
    "US_RELEASE_CHECK_PREFLIGHT_PART",
    "CheckResult",
    "PreflightReport",
    "capital_gains_tail_verdict",
    "check_capital_gains_tail_presence",
    "check_export_mass_parity_risk",
    "check_selection_carryover",
    "check_smoke_probe_support",
    "check_spm_composition",
    "check_zero_support_preview",
    "export_mass_parity_risk_verdict",
    "new_lineage_selection_carryover_skip",
    "run_preflight",
    "selected_household_ids",
    "selection_carryover_verdict",
    "smoke_probe_support_verdict",
    "smoke_probe_thin_support_verdict",
    "spm_composition_verdict",
    "spm_independence_role",
    "zero_support_verdict",
]


#: An estimate at or below this absolute value is treated as zero support —
#: the same magnitude the release ``zero_support`` gate uses for a target's
#: initial and final estimate.
_ZERO_ESTIMATE_ATOL = 1e-9

#: A probe leaf with fewer than this many selected nonzero records is AT-RISK:
#: the selection can express the input, but so thinly that a tail-heavy column's
#: mass is one record away from a structural zero (microcosm#434's 4-of-13 case).
_MIN_SELECTED_RECORDS = 5

#: A column is "materially signed" — a genuine positive/negative column rather
#: than a one-signed amount that merely has a stray outlier — when its minority
#: leg carries at least this share of its majority leg's weighted mass. Only
#: materially-signed columns are eligible for the sign-contradiction check, so a
#: one-signed deduction leaf (e.g. a refund amount) is never a false positive.
_CANCELLATION_LEG_RATIO = 0.15

_STATUS_RANK = {"PASS": 0, "SKIPPED": 0, "AT_RISK": 1, "FAIL": 2}

#: The machine-readable reason a new-lineage preflight records on its SKIPPED
#: ``selection_carryover`` result.
NEW_LINEAGE_SKIP_REASON = "new_lineage"

#: The machine-readable reason every check of a ``--checks skip`` run records.
CHECKS_SKIPPED_REASON = "checks_skipped"

#: Why that check is skipped, recorded verbatim beside the reason.
_NEW_LINEAGE_SKIP_EXPLANATION = (
    "new lineage: no prior selection to carry over. The release is built on a "
    "fresh base without a selection source, so the release tool performs no "
    "frozen-support reduction and calibrates the whole base; there is no "
    "selection to map onto it."
)


@dataclass(frozen=True)
class PreflightReport:
    """Every check's verdict plus the run's inputs, and the process exit code.

    Attributes:
        check_stage: The ``release_check_preflight`` stage's result, when
            :func:`run_preflight` graded the checks as its entries; its
            entries then give the exit code. A report built from checks alone
            takes it from their statuses.
    """

    checks: tuple[CheckResult, ...]
    inputs: Mapping[str, Any] = field(default_factory=dict)
    base_pool: Mapping[str, Any] | None = None
    check_stage: StageResult | None = None

    @property
    def status(self) -> PreflightStatus:
        """The worst check status: FAIL > AT_RISK > (PASS/SKIPPED); from the
        entries, what their exit code says."""
        if self.check_stage is not None:
            return _EXIT_CODE_STATUS[self.exit_code]
        worst = max((_STATUS_RANK[c.status] for c in self.checks), default=0)
        for status, rank in (("FAIL", 2), ("AT_RISK", 1)):
            if worst == rank:
                return status  # type: ignore[return-value]
        return "PASS"

    @property
    def exit_code(self) -> int:
        """1 on any FAIL, 2 on AT-RISK only, 0 clean.

        From the entries: 1 when a ``release_blocking`` entry blocks, 2 when
        only a ``diagnostic`` entry failed, 0 otherwise.
        """
        if self.check_stage is not None:
            if self.check_stage.blocking:
                return 1
            if any(
                outcome.status is GateStatus.FAILED
                for outcome in self.check_stage.outcomes.values()
            ):
                return 2
            return 0
        if any(c.status == "FAIL" for c in self.checks):
            return 1
        if any(c.status == "AT_RISK" for c in self.checks):
            return 2
        return 0

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "status": self.status,
            "exit_code": self.exit_code,
            "inputs": dict(self.inputs),
            "checks": [check.to_dict() for check in self.checks],
        }
        if self.base_pool is not None:
            payload["base_pool"] = dict(self.base_pool)
        return payload

    def human_table(self) -> str:
        """A compact, terminal-friendly rendering of every check."""
        lines: list[str] = []
        if self.base_pool is not None:
            agreement = self.base_pool.get("agreement_gate_reference")
            if (
                isinstance(agreement, Mapping)
                and agreement.get("battery_status") == "red"
            ):
                failure_count = agreement.get("failure_count")
                lines.extend(
                    [
                        "!" * 72,
                        f"BASE POOL BATTERY: RED — {failure_count} FAILURES",
                        "Read by a run that doesn't enforce its checks "
                        f"(--checks {self.inputs.get('checks')})",
                        f"Gates JSON SHA-256: {agreement.get('gates_json_sha256')}",
                        "Human publication decision required; this evidence "
                        "does not determine the preflight exit code.",
                    ]
                )
                failures = agreement.get("failures")
                if isinstance(failures, list):
                    for failure in failures:
                        if isinstance(failure, Mapping):
                            lines.append(
                                f"  [{failure.get('gate')}] {failure.get('message')}"
                            )
                lines.append("!" * 72)
        badge = {
            "PASS": "PASS   ",
            "FAIL": "FAIL   ",
            "AT_RISK": "AT-RISK",
            "SKIPPED": "SKIPPED",
        }
        lines.append("US release-gate preflight (no calibration solve)")
        if self.inputs.get("new_lineage") is True:
            lines.append(
                "Lineage: NEW (no selection source) — selection_carryover "
                "SKIPPED; the other checks are graded on the whole base pool"
            )
        lines.append("=" * 72)
        for check in self.checks:
            lines.append(f"[{badge[check.status]}] {check.name}")
            lines.append(f"          {check.summary}")
            for failure in check.failures:
                lines.append(f"    FAIL: {failure}")
            for at_risk in check.at_risks:
                lines.append(f"    RISK: {at_risk}")
        lines.append("-" * 72)
        counts = Counter(check.status for check in self.checks)
        lines.append(
            "Checks: "
            + ", ".join(
                f"{label.strip()}={counts[status]}" for status, label in badge.items()
            )
        )
        lines.append(
            f"Overall: {self.status} (exit {self.exit_code})  "
            "[Exit codes: FAIL=1, AT-RISK=2, clean=0]"
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# The checks as entries of us/checks.json
# ---------------------------------------------------------------------------

#: The part of ``us/checks.json`` whose entries are the preflight's checks.
US_RELEASE_CHECK_PREFLIGHT_PART = "release_check_preflight"

#: The part's one stage: every check grades the run's inputs.
_PREFLIGHT_STAGE = "release_check_preflight.inputs"

#: The report status each exit code stands for.
_EXIT_CODE_STATUS: Mapping[int, PreflightStatus] = {
    0: "PASS",
    1: "FAIL",
    2: "AT_RISK",
}

#: The details key under which each verdict carries the check it graded.
_GRADED_CHECK = "preflight_check"


def _verdict(check: str, graded: CheckResult, *, fails_on: str) -> GateResult:
    """``graded`` as entry ``check``'s verdict: failed when its status is
    ``fails_on``, with its failure lines (``FAIL``) or its at-risk lines
    (``AT_RISK``), and the whole check in its details."""

    failed = graded.status == fails_on
    lines = graded.failures if fails_on == "FAIL" else graded.at_risks
    return GateResult(
        name=check,
        passed=not failed,
        failures=(tuple(lines) or (graded.summary,)) if failed else (),
        details={_GRADED_CHECK: graded.to_dict()},
    )


def selection_carryover_verdict(selection_carryover: CheckResult) -> GateResult:
    """The selection-carryover entry: the graded mapping of the frozen
    selection onto the base, which every other check's selection comes
    from."""

    return _verdict(
        "us_preflight_selection_carryover", selection_carryover, fails_on="FAIL"
    )


def capital_gains_tail_verdict(base_frame: Frame) -> GateResult:
    """The base-level PUF capital-gains own-tail entry."""

    return _verdict(
        "us_preflight_capital_gains_tail",
        check_capital_gains_tail_presence(base_frame),
        fails_on="FAIL",
    )


def zero_support_verdict(
    selected_frame: Frame, target_specs: Sequence[TargetSpec]
) -> GateResult:
    """The zero-support preview entry."""

    return _verdict(
        "us_preflight_zero_support",
        check_zero_support_preview(selected_frame, target_specs),
        fails_on="FAIL",
    )


def export_mass_parity_risk_verdict(
    export_mass_parity_gate: GateResult,
    pool_on_terms: Mapping[str, float],
    reference_on_terms: Mapping[str, float],
) -> GateResult:
    """The export-mass parity-risk entry, diagnostic: a risk fails it."""

    return _verdict(
        "us_preflight_export_mass_parity_risk",
        check_export_mass_parity_risk(
            export_mass_parity_gate, pool_on_terms, reference_on_terms
        ),
        fails_on="AT_RISK",
    )


def smoke_probe_support_verdict(smoke_probe_support: CheckResult) -> GateResult:
    """The smoke-probe support entry: a probe leaf with no selected support
    fails it. The preflight grades the audit once, before its stage, for this
    entry and its thin-support one."""

    return _verdict(
        "us_preflight_smoke_probe_support", smoke_probe_support, fails_on="FAIL"
    )


def smoke_probe_thin_support_verdict(
    smoke_probe_support: CheckResult,
) -> GateResult:
    """The smoke-probe audit's diagnostic entry: thin support, or a net sign
    against the probe's, fails it when no leaf lacks support."""

    return _verdict(
        "us_preflight_smoke_probe_thin_support",
        smoke_probe_support,
        fails_on="AT_RISK",
    )


def spm_composition_verdict(spm_composition: CheckResult) -> GateResult:
    """The SPM composition entry: the composition check graded before the
    stage ran, since a pool with no readable inputs is one with no evidence."""

    return _verdict("us_preflight_spm_composition", spm_composition, fails_on="FAIL")


def _graded_check(stage: StageResult, entry_id: str) -> CheckResult:
    """The check entry ``entry_id``'s verdict graded, as the report lists it."""

    result = stage.outcomes[entry_id].result
    if result is None or _GRADED_CHECK not in result.details:
        raise RuntimeError(
            f"preflight entry {entry_id!r} has no graded check: "
            f"{stage.outcomes[entry_id].status.value}."
        )
    graded = result.details[_GRADED_CHECK]
    return CheckResult(
        name=graded["name"],
        status=graded["status"],
        summary=graded["summary"],
        failures=tuple(graded["failures"]),
        at_risks=tuple(graded["at_risks"]),
        rows=tuple(graded["rows"]),
        details=graded["details"],
    )


@contextmanager
def _preflight_check_run(
    *,
    release_id: str,
    selection_source_supplied: bool,
    check_results_path: Path | None,
    mode: CheckGroupMode,
) -> Iterator[CheckRun]:
    """The part's check run in ``mode``, open while the block runs. Its
    results go to ``check_results_path``, or to a temporary file when none
    is given."""

    with ExitStack() as stack:
        if check_results_path is None:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            check_results_path = folder / CHECK_RESULTS_FILENAME
        yield stack.enter_context(
            open_check_run(
                us_part_manifest(US_RELEASE_CHECK_PREFLIGHT_PART),
                US_RELEASE_CHECK_PREFLIGHT_PART,
                release_id=release_id,
                results_path=check_results_path,
                release_candidate=False,
                conditions={"selection_source_supplied": selection_source_supplied},
                mode=mode,
            )
        )


def _run_preflight_entries(
    evidence: Mapping[str, object],
    *,
    release_id: str,
    selection_source_supplied: bool,
    check_results_path: Path | None,
    mode: CheckGroupMode,
) -> StageResult:
    """Grade the part's one stage on ``evidence`` in ``mode`` (``enforce``
    or ``report``) and write its results.

    The stage grades every entry before its run decides it. An ``enforce``
    run stops there at a failed ``release_blocking`` entry; a ``report`` run
    stops at nothing. Either way the stage's outcomes give the report, so its
    checks and exit code are the same in both modes. The results go to
    ``check_results_path``, or to a temporary file when none is given.

    Raises:
        RuntimeError: A check raised; the results file records it.
    """

    with _preflight_check_run(
        release_id=release_id,
        selection_source_supplied=selection_source_supplied,
        check_results_path=check_results_path,
        mode=mode,
    ) as run:
        try:
            stage = run.run_stage(_PREFLIGHT_STAGE, artifacts=evidence)
        except StageBlockedError as blocked:
            (stage,) = (
                result for result in blocked.results if result.stage == _PREFLIGHT_STAGE
            )
        else:
            try:
                run.finish()
            except StageBlockedError:
                # The run stops at its close only at a stage left waiting or
                # carried, which this one-stage part never has; the stage's
                # outcomes would still give the report.
                pass
    if stage.errors:
        raise RuntimeError(
            "The release-check preflight's checks raised: "
            + "; ".join(
                f"{entry_id}: {error_type}: {message}"
                for entry_id, (error_type, message) in stage.errors.items()
            )
        )
    return stage


# ---------------------------------------------------------------------------
# Shared linkage helpers
# ---------------------------------------------------------------------------


def selected_household_ids(base_frame: Frame, household_mask: np.ndarray) -> np.ndarray:
    """The household ids the selection mask marks, in household-table order."""
    household = base_frame.table("household")
    id_column = base_frame.schema.id_column("household")
    return household[id_column].to_numpy()[np.asarray(household_mask, dtype=bool)]


def _selected_entity_mask(
    frame: Frame, entity: str, selected_ids: np.ndarray
) -> np.ndarray:
    """Boolean mask over ``entity``'s rows: is each row in a selected household?

    The selection is at household granularity and every microcosm US entity nests
    inside exactly one household, so a group entity is selected iff its household
    is. The mapping uses only the schema's declared id / membership columns
    (``household_id``, ``person_household_id``, ``{group}_id``,
    ``person_{group}_id``) — never a guessed name.
    """
    schema = frame.schema
    selected = np.asarray(selected_ids)
    if entity == "household":
        ids = frame.table("household")[schema.id_column("household")].to_numpy()
        return np.isin(ids, selected)
    if entity == schema.person_entity:
        person_hh = frame.table("person")[
            schema.membership_column("household")
        ].to_numpy()
        return np.isin(person_hh, selected)
    # A group entity: map each group id to its household through the persons
    # (every group nests in exactly one household), then test membership.
    person = frame.table("person")
    group_to_household = (
        pd.DataFrame(
            {
                "group": person[schema.membership_column(entity)].to_numpy(),
                "household": person[schema.membership_column("household")].to_numpy(),
            }
        )
        .drop_duplicates("group")
        .set_index("group")["household"]
    )
    group_ids = frame.table(entity)[schema.id_column(entity)].to_numpy()
    group_household = group_to_household.reindex(group_ids).to_numpy()
    return np.isin(group_household, selected)


def _numeric_column(series: pd.Series) -> np.ndarray:
    """A leaf column as float64: booleans become their 1.0/0.0 mass."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).to_numpy(dtype=np.float64)
    return pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Check 1: selection carryover
# ---------------------------------------------------------------------------


def check_selection_carryover(
    base_frame: Frame,
    selection_source: SelectionSource,
    *,
    require_capital_gains_tail: bool = True,
) -> tuple[CheckResult, np.ndarray | None]:
    """Does the frozen selection map cleanly onto the base pool (no solve)?

    Reuses the frozen-support recovery contract directly: any unmapped,
    ambiguous, or non-unique-key identity raises the same hard error the release
    refuses on, surfaced here in seconds. Returns the household selection mask
    (or ``None`` on failure) so the smoke-probe audit can reuse it.
    """
    try:
        mask, report = selection_source.base_selection_mask(
            base_frame, mode="frozen_support"
        )
        selected_frame = base_frame.select(_household_person_mask(base_frame, mask))
        tail_retention = assert_puf_capital_gains_tail_survives_selection(
            base_frame,
            selected_frame,
            require_present=require_capital_gains_tail,
        )
    except ValueError as exc:
        return (
            CheckResult(
                name="selection_carryover",
                status="FAIL",
                summary=(
                    "selection-source manifest does NOT map cleanly onto the base "
                    "pool (the release would refuse this base)"
                ),
                failures=(str(exc),),
                details={"mode": "frozen_support"},
            ),
            None,
        )

    n_selected = int(report.n_selected)
    n_source = int(report.n_source)
    clean = (
        n_selected == n_source and report.n_unmapped == 0 and report.n_ambiguous == 0
    )
    row = {
        "n_source_identities": n_source,
        "n_selected": n_selected,
        "n_base_candidates": int(report.n_base_candidates),
        "n_unmapped": int(report.n_unmapped),
        "n_ambiguous": int(report.n_ambiguous),
    }
    return (
        CheckResult(
            name="selection_carryover",
            status="PASS" if clean else "FAIL",
            summary=(
                f"{n_selected}/{n_source} selection identities map onto "
                f"{report.n_base_candidates} base households (frozen_support)"
            ),
            failures=()
            if clean
            else (
                f"{report.n_unmapped} unmapped / {report.n_ambiguous} ambiguous "
                "identities under the join key.",
            ),
            rows=(row,),
            details={
                "join_key": list(selection_source.join_key),
                "puf_capital_gains_tail_retention": tail_retention,
                **row,
            },
        ),
        mask,
    )


def new_lineage_selection_carryover_skip() -> CheckResult:
    """Check 1's result for a new lineage: SKIPPED, with the reason recorded.

    Not a PASS: nothing was mapped. The details say what the skipped check
    would have graded and where its base-level refusal went, so a reader of the
    report never has to infer why check 1 did not run.
    """
    return CheckResult(
        name="selection_carryover",
        status="SKIPPED",
        summary=_NEW_LINEAGE_SKIP_EXPLANATION,
        details={
            "reason": NEW_LINEAGE_SKIP_REASON,
            "explanation": _NEW_LINEAGE_SKIP_EXPLANATION,
            "skipped_protections": [
                "every frozen selection identity maps onto exactly one base "
                "household under a unique stable join key (no unmapped, "
                "ambiguous or duplicated identity)",
                "the frozen selection keeps every materialized PUF "
                "capital-gains own-tail donor, with its design weight unchanged",
            ],
            "retained_as": {
                "check": "capital_gains_tail_presence",
                "protection": (
                    "the base carries the materialized PUF capital-gains "
                    "own-tail provenance"
                ),
            },
            "graded_population": "base_pool",
        },
    )


def check_capital_gains_tail_presence(base_frame: Frame) -> CheckResult:
    """Does the base carry a well-formed materialized PUF capital-gains own-tail?

    The release tool makes this exact call on the base it loads, on every arm
    and before calibration
    (``assert_puf_capital_gains_tail_survives_selection(base, base,
    require_present=True)``), and refuses the base when it raises. Check 1 covers
    the same refusal as a by-product of grading a selection (it calls the helper
    with ``require_present=True``); a new-lineage preflight skips check 1, so
    this keeps the base half of it rather than dropping it with the selection
    half.
    """
    try:
        receipt = assert_puf_capital_gains_tail_survives_selection(
            base_frame,
            base_frame,
            require_present=True,
        )
    except ValueError as exc:
        return CheckResult(
            name="capital_gains_tail_presence",
            status="FAIL",
            summary=(
                "the base carries no usable PUF capital-gains own-tail (the "
                "release would refuse this base before calibration)"
            ),
            failures=(str(exc),),
        )
    return CheckResult(
        name="capital_gains_tail_presence",
        status="PASS",
        summary=(
            f"{int(receipt['base_tail_record_count']):,} materialized PUF "
            "capital-gains own-tail donor(s) in the base"
        ),
        details=dict(receipt),
    )


# ---------------------------------------------------------------------------
# Check 2: zero-support preview
# ---------------------------------------------------------------------------


def _positive_specs(target_specs: Iterable[TargetSpec]) -> list[TargetSpec]:
    return [spec for spec in target_specs if float(spec.value) > 0.0]


def check_zero_support_preview(
    selected_frame: Frame,
    target_specs: Iterable[TargetSpec],
    *,
    weight_entity: str = "household",
    country: str = "us",
) -> CheckResult:
    """Compiled positive targets whose materialized support is ~0 pre-solve.

    A positive target whose estimate at base weights is ~0 has no records for
    calibration to move, so it stays a structural zero after the solve — exactly
    the release ``zero_support`` gate's condition, knowable now. Targets whose
    measure/filter are direct columns of ``selected_frame`` are checked by
    compiling the calibrate constraint system (the release's own materialization
    algebra); targets whose measure is engine-derived (needs a microsim pass) are
    reported as *not statically checkable* rather than silently passed.
    """
    positive = _positive_specs(target_specs)
    if not positive:
        return CheckResult(
            name="zero_support_preview",
            status="PASS",
            summary="no positive fiscal targets to preview",
            details={"positive_targets": 0},
        )

    registry = TargetRegistry(positive, country=country)
    try:
        problem = build_constraint_matrix(
            selected_frame, registry.to_target_set(), weight_entity=weight_entity
        )
        compiled_targets = problem.targets
        skipped = problem.skipped
        estimates = problem.estimates(problem.initial_weights.values)
        row_nnz = np.diff(problem.matrix.indptr)
    except ValueError:
        # Every positive target's measure is engine-derived on this raw frame:
        # nothing is statically checkable without a materialization pass.
        compiled_targets = ()
        skipped = tuple(_SkippedLike(target=spec) for spec in registry.to_target_set())
        estimates = np.zeros(0)
        row_nnz = np.zeros(0, dtype=int)

    failures: list[str] = []
    rows: list[dict[str, Any]] = []
    for index, target in enumerate(compiled_targets):
        estimate = float(estimates[index])
        support = int(row_nnz[index])
        zero_support = support == 0 or abs(estimate) <= _ZERO_ESTIMATE_ATOL
        rows.append(
            {
                "target": getattr(target, "name", str(target)),
                "value": float(getattr(target, "value", 0.0)),
                "checkable": True,
                "support_records": support,
                "base_weight_estimate": estimate,
                "verdict": "zero_support" if zero_support else "supported",
            }
        )
        if zero_support:
            failures.append(
                f"{getattr(target, 'name', target)}: positive target "
                f"(value {float(getattr(target, 'value', 0.0)):,.0f}) materializes "
                f"{support} support record(s) and a base-weight estimate of "
                f"{estimate:,.2f} under the selection — a structural zero the "
                "solve cannot move."
            )

    not_checkable = 0
    for skip in skipped:
        target = getattr(skip, "target", skip)
        not_checkable += 1
        rows.append(
            {
                "target": getattr(target, "name", str(target)),
                "value": float(getattr(target, "value", 0.0)),
                "checkable": False,
                "verdict": "not_statically_checkable",
            }
        )

    status: PreflightStatus = "FAIL" if failures else "PASS"
    checkable = len(compiled_targets)
    summary = (
        f"{len(failures)} zero-support of {checkable} statically-checkable "
        f"positive targets ({not_checkable} derived/reform-materialized, not "
        "statically checkable)"
    )
    return CheckResult(
        name="zero_support_preview",
        status=status,
        summary=summary,
        failures=tuple(failures),
        rows=tuple(rows),
        details={
            "positive_targets": len(positive),
            "statically_checkable": checkable,
            "not_statically_checkable": not_checkable,
            "zero_support": len(failures),
        },
    )


@dataclass(frozen=True)
class _SkippedLike:
    """Uniform ``.target`` holder for the all-skipped fallback path."""

    target: Any


# ---------------------------------------------------------------------------
# Check 3: export-mass parity risk (at base weights)
# ---------------------------------------------------------------------------


def check_export_mass_parity_risk(
    gate: GateResult,
    pool_totals: Mapping[str, float],
    reference_totals: Mapping[str, float],
    *,
    relative_tolerance: float = US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE,
    minimum_reference_total: float = US_EXPORT_INPUT_MASS_MINIMUM_REFERENCE_TOTAL,
    maximum_relative_drop: float = US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP,
) -> CheckResult:
    """Pool mass at base weights against the export check's current build.

    Pass in the release's export input-mass check run with the pre-solve pool
    as candidate, against the run's reference record, and both sides' totals
    on the check's terms (:func:`~microcosm.build.us_runtime.input_mass_reference.us_totals_on_terms`).
    The gate's drift table is the authority on each column's class, so this
    check keeps no band arithmetic of its own (microcosm#2088). A column the
    gate fails at base weights (absent, zero, out of band, or a drop past the
    limit) is AT-RISK: the solve targets the calibration surface, not this
    untargeted column, so a pre-solve failure is unlikely to clear. Columns a
    receipt excludes are reported as excluded and never escalate.
    """
    classes = {str(row["column"]): row for row in gate.details.get("drift_table", ())}
    rows: list[dict[str, Any]] = []
    at_risks: list[str] = []
    counted = {"in_band": 0, "excluded": 0, "below_reference_floor": 0}
    for name in sorted(classes):
        column_class = classes[name]["class"]
        if column_class == "candidate_only":
            continue
        drift = classes[name]["drift"]
        reference = float(reference_totals[name])
        pool = pool_totals.get(name)
        if column_class in ("below_reference_floor", "excluded", "in_band"):
            verdict = column_class
            counted[column_class] += 1
        elif column_class in INPUT_MASS_FAILING_CLASSES:
            verdict = "out_of_band_at_base_weights"
            shown = "absent" if pool is None else f"{pool:,.0f}"
            at_risks.append(
                f"{name}: pool mass {shown} at base weights fails the export "
                f"check ({column_class}; reference {reference:,.0f}"
                + ("" if drift is None else f", drift {drift:+.1%}")
                + "); confirm the calibration surface targets this column — a "
                "targeted column is lifted into band by the solve, an untargeted "
                "one fails the export-mass parity gate (the "
                "rental_income/microcosm#432 class)."
            )
        else:
            verdict = column_class
        rows.append(
            {
                "column": name,
                "reference_mass": reference,
                "pool_mass_at_base_weights": pool,
                "drift": drift,
                "class": column_class,
                "verdict": verdict,
            }
        )

    status: PreflightStatus = "AT_RISK" if at_risks else "PASS"
    summary = (
        f"{len(at_risks)} column(s) failing at base weights, "
        f"{counted['in_band']} in-band, {counted['excluded']} excluded, "
        f"{counted['below_reference_floor']} below reference floor"
    )
    return CheckResult(
        name="export_mass_parity_risk",
        status=status,
        summary=summary,
        at_risks=tuple(at_risks),
        rows=tuple(rows),
        details={
            "relative_tolerance": float(relative_tolerance),
            "minimum_reference_total": float(minimum_reference_total),
            "maximum_relative_drop": float(maximum_relative_drop),
            "in_band": counted["in_band"],
            "out_of_band_at_base_weights": len(at_risks),
            "excluded": counted["excluded"],
            "below_reference_floor": counted["below_reference_floor"],
            # A row whose mass measures more than one column (a sum, Schedule E
            # line 32, pensions) is named here, as in the gate's details.
            **{
                str(key): list(value)
                for key, value in gate.details.items()
                if str(key).endswith("_counts")
            },
        },
    )


# ---------------------------------------------------------------------------
# Check 4: smoke-probe support audit
# ---------------------------------------------------------------------------


def _leaf_entity(frame: Frame, leaf: str) -> str | None:
    try:
        return frame.column_entity(leaf)
    except ValueError:
        return None


def _sign_legs(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Weighted (positive_leg, negative_leg) of a signed column; N is <= 0."""
    positive = float(values[values > 0] @ weights[values > 0])
    negative = float(values[values < 0] @ weights[values < 0])
    return positive, negative


def check_smoke_probe_support(
    base_frame: Frame,
    selected_ids: np.ndarray,
    probes: Iterable[ReformCoverageProbe],
    *,
    min_selected_records: int = _MIN_SELECTED_RECORDS,
    cancellation_leg_ratio: float = _CANCELLATION_LEG_RATIO,
) -> CheckResult:
    """Reform-coverage probe leaves without selection support, or wrong-signed.

    For every probe leaf: pool nonzero support, *selected* nonzero support (via
    the frame's declared entity->household linkage), selected weighted mass, and
    the pool sign-leg decomposition.

    - **FAIL** when a leaf has pool support but zero selected support — an input
      restored after the selection froze, invisible to every count-based gate
      (microcosm#434, ``keogh_distributions``).
    - **AT-RISK** when selected support is thin (<``min_selected_records``), or
      when a materially-signed leaf's net weighted sign contradicts its probe's
      declared ``expected_sign`` (microcosm#432, ``farm_operations_income``
      imputed net-positive where the Schedule-F instrument is loss-heavy).
      Probes declaring ``expected_sign="either"`` assert no direction and are
      exempt from the sign check.
    """
    probes = tuple(probes)
    selected_ids = np.asarray(selected_ids)

    entity_selected: dict[str, np.ndarray] = {}
    entity_weights: dict[str, np.ndarray] = {}

    failures: list[str] = []
    at_risks: list[str] = []
    rows: list[dict[str, Any]] = []

    for probe in probes:
        # An "either"-sign probe (microcosm#437: net direction is a frame
        # property, not a coverage property) declares no direction, so the
        # sign-contradiction check below never applies to it.
        directional = probe.expected_sign in ("positive", "negative")
        expected_positive = probe.expected_sign == "positive"
        for leaf in probe.binding_inputs:
            entity = _leaf_entity(base_frame, leaf)
            if entity is None:
                rows.append(
                    {
                        "probe": probe.id,
                        "leaf": leaf,
                        "verdict": "absent_from_base_pool",
                    }
                )
                continue
            if entity not in entity_selected:
                entity_selected[entity] = _selected_entity_mask(
                    base_frame, entity, selected_ids
                )
                entity_weights[entity] = np.asarray(
                    base_frame.resolve_weights(entity).values, dtype=np.float64
                )
            selected_mask = entity_selected[entity]
            weights = entity_weights[entity]
            values = _numeric_column(base_frame.table(entity)[leaf])

            nonzero = values != 0.0
            pool_support = int(nonzero.sum())
            selected_nonzero = nonzero & selected_mask
            selected_support = int(selected_nonzero.sum())
            selected_mass = float(values[selected_nonzero] @ weights[selected_nonzero])
            positive_leg, negative_leg = _sign_legs(values, weights)
            net = positive_leg + negative_leg

            verdict = "supported"
            if pool_support > 0 and selected_support == 0:
                verdict = "structural_zero_in_selection"
                failures.append(
                    f"{probe.id}/{leaf}: {pool_support} pool carrier(s) but 0 in "
                    "the selection — an input the frozen selection cannot express; "
                    "the reform-coverage smoke probe will score a structural zero "
                    f"(issue {probe.issue})."
                )
            elif 0 < selected_support < min_selected_records:
                verdict = "thin_selection"
                at_risks.append(
                    f"{probe.id}/{leaf}: only {selected_support} selected carrier(s) "
                    f"(pool has {pool_support}); a tail-heavy column is one record "
                    "from a structural zero under this selection."
                )

            # Sign-structure contradiction, for genuinely-signed columns only.
            majority = max(positive_leg, -negative_leg)
            minority = min(positive_leg, -negative_leg)
            materially_signed = majority > 0 and minority / majority >= (
                cancellation_leg_ratio
            )
            net_positive = net > 0
            if (
                directional
                and materially_signed
                and pool_support > 0
                and net != 0.0
                and net_positive != expected_positive
            ):
                if verdict == "supported":
                    verdict = "sign_structure_contradicts_probe"
                at_risks.append(
                    f"{probe.id}/{leaf}: pool sign legs +{positive_leg:,.0f} / "
                    f"{negative_leg:,.0f} net {net:+,.0f} — a "
                    f"{'positive' if net_positive else 'negative'} net that "
                    f"contradicts the probe's expected_sign="
                    f"{probe.expected_sign!r} (issue {probe.issue})."
                )

            rows.append(
                {
                    "probe": probe.id,
                    "leaf": leaf,
                    "entity": entity,
                    "pool_support": pool_support,
                    "selected_support": selected_support,
                    "selected_weighted_mass": selected_mass,
                    "pool_positive_leg": positive_leg,
                    "pool_negative_leg": negative_leg,
                    "pool_net": net,
                    "expected_sign": probe.expected_sign,
                    "verdict": verdict,
                }
            )

    if failures:
        status = "FAIL"
    elif at_risks:
        status = "AT_RISK"
    else:
        status = "PASS"
    summary = (
        f"{len(failures)} leaf(s) with pool support but zero selected support, "
        f"{len(at_risks)} at-risk (thin selection / sign structure)"
    )
    return CheckResult(
        name="smoke_probe_support",
        status=status,
        summary=summary,
        failures=tuple(failures),
        at_risks=tuple(at_risks),
        rows=tuple(rows),
        details={
            "probes": len(probes),
            "min_selected_records": int(min_selected_records),
            "cancellation_leg_ratio": float(cancellation_leg_ratio),
        },
    )


# ---------------------------------------------------------------------------
# Check 5: SPM measurement composition
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Runbook orchestrator (loads real artifacts; reuses the release tool register)
# ---------------------------------------------------------------------------


def _release_tool_module() -> Any:
    """Import ``build_us_fiscal_refresh_release`` (the release tool) by locating
    the repo ``tools/`` directory relative to this file.

    Keeps the engine input-variable surface single-sourced in the release
    tool — this preflight never re-declares it.
    """
    repo_root = Path(__file__).resolve()
    for parent in repo_root.parents:
        candidate = parent / "tools" / "build_us_fiscal_refresh_release.py"
        if candidate.exists():
            if str(candidate.parent) not in sys.path:
                sys.path.insert(0, str(candidate.parent))
            import build_us_fiscal_refresh_release as release  # type: ignore

            return release
    raise ModuleNotFoundError(
        "Could not locate tools/build_us_fiscal_refresh_release.py to reuse the "
        "engine input-variable surface; pass engine_input_variables explicitly."
    )


def _resolve_congressional_district_vintage_crosswalk(
    path: str | Path | None,
) -> Path:
    """The crosswalk the release tool would translate CD facts through.

    ``tools/build_us_fiscal_refresh_release.py`` defaults
    ``--congressional-district-vintage-crosswalk`` to the canonical packaged
    crosswalk, so every release compiles its congressional-district targets
    in the current vintage. The preview resolves the same default.
    """
    from microcosm.build.us_runtime.congressional_district_vintage import (
        default_congressional_district_vintage_crosswalk_path,
    )

    if path is None:
        return default_congressional_district_vintage_crosswalk_path()
    return Path(path)


_DEFAULT_TARGET_OPTIONS = USReleaseTargetOptions()


def _load_ledger_target_specs(
    ledger_facts: Path,
    *,
    target_period: int | str,
    ledger_facts_sha256: str | None,
    congressional_district_vintage_crosswalk: Path,
    target_options: USReleaseTargetOptions = _DEFAULT_TARGET_OPTIONS,
) -> tuple[TargetSpec, ...]:
    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime.congressional_district_vintage import (
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.build.us_runtime.fiscal_targets import (
        compile_us_fiscal_target_registry,
        require_national_pension_deduction,
    )

    artifact = load_ledger_consumer_artifact(
        ledger_facts, expected_facts_sha256=ledger_facts_sha256
    )
    # The compiler applies the same vintage and support exclusions as the build.
    registry = compile_us_fiscal_target_registry(
        artifact.facts,
        target_period=target_period,
        congressional_district_vintage_crosswalk=(
            load_congressional_district_vintage_crosswalk(
                congressional_district_vintage_crosswalk
            )
        ),
        **asdict(target_options),
    )
    # The release tool refuses a 2024 feed without this row.
    if str(target_period) == "2024":
        require_national_pension_deduction(registry.specs)
    return registry.specs


def run_preflight(
    *,
    base_h5: str | Path,
    selection_source_manifest: str | Path | None = None,
    new_lineage: bool = False,
    export_input_mass_reference_record: str | Path | None = None,
    ledger_facts: str | Path | None = None,
    ledger_facts_sha256: str | None = None,
    congressional_district_vintage_crosswalk: str | Path | None = None,
    target_options: USReleaseTargetOptions = _DEFAULT_TARGET_OPTIONS,
    target_period: int | str = 2024,
    probes: Iterable[ReformCoverageProbe] | None = None,
    engine_input_variables: Sequence[str] | None = None,
    export_mass_reviewed_exclusions: Mapping[str, USReviewedExclusion] | None = None,
    checks: CheckGroupMode = "enforce",
    max_reported_spm_units: int = _MAX_REPORTED_SPM_UNITS,
    check_results_path: str | Path | None = None,
) -> PreflightReport:
    """Load the real artifacts and run every preflight check (no solve).

    Read-only against ``base_h5`` / ``export_input_mass_reference_record``.
    The engine input-variable surface defaults to the release tool's own
    definition, and the export check's receipts to those the US register holds
    for the record's build (single-sourced, never re-declared here). The
    export check's values are the ones ``us/checks.json`` pins.

    Exactly one of ``selection_source_manifest`` and ``new_lineage`` must be
    given. ``new_lineage=True`` is the explicit opt-in for a release built on a
    fresh base with no selection source: check 1 is recorded as SKIPPED (reason
    :data:`NEW_LINEAGE_SKIP_REASON`), its base-level refusal runs as
    :func:`check_capital_gains_tail_presence`, and checks 2-5 run unchanged on
    the whole base, which is what a no-selection release calibrates.

    The checks are the entries of the ``release_check_preflight`` part of
    ``us/checks.json``: each is handed its evidence and graded in the part's
    one stage, whose results go to ``check_results_path`` (a temporary file
    when it is ``None``), and the entries give the report's exit code. A
    check with nothing to grade is listed as ``SKIPPED``, as before.

    ``checks`` is the run's ``--checks`` mode, and the mode of the part's
    check run. ``enforce`` and ``report`` grade every check and give the same
    report and exit code; ``enforce`` refuses a base pool whose own checks
    failed (status ``gate_failed``), and stops its run at a failed
    ``release_blocking`` entry, and ``report`` reads such a pool, carries its
    red verdict, and finishes its run. ``skip`` loads nothing, grades every
    check ``SKIPPED`` (:func:`_skipped_preflight`), so the report exits 0,
    and writes the part finished with no stages.
    """

    if checks not in CHECK_GROUP_MODES:
        raise ValueError(
            f"checks must be one of {list(CHECK_GROUP_MODES)}, got {checks!r}."
        )
    if new_lineage and selection_source_manifest is not None:
        raise ValueError(
            "new_lineage and selection_source_manifest are mutually exclusive: a "
            "new lineage has no prior selection to carry over, and a release "
            "built with a frozen selection must have that selection preflighted."
        )
    if not new_lineage and selection_source_manifest is None:
        raise ValueError(
            "selection_source_manifest is required: the selection-carryover "
            "check grades the frozen selection the release will apply. Only a "
            "release built on a fresh base with no selection source may skip it, "
            "and it must say so explicitly with new_lineage=True."
        )

    base_h5 = Path(base_h5)
    release_id = f"us-release-check-preflight:{base_h5.name}"
    if checks == "skip":
        # The part is written finished with no stages, as every US tool's
        # skipped part is.
        with _preflight_check_run(
            release_id=release_id,
            selection_source_supplied=not new_lineage,
            check_results_path=(
                None if check_results_path is None else Path(check_results_path)
            ),
            mode="skip",
        ) as run:
            run.finish()
        return _skipped_preflight(
            base_h5=base_h5,
            selection_source_manifest=selection_source_manifest,
            new_lineage=new_lineage,
            export_input_mass_reference_record=export_input_mass_reference_record,
            ledger_facts=ledger_facts,
            target_period=target_period,
        )
    base_frame, base_pool, base_pool_manifest = _load_preflight_base(
        base_h5, checks_mode=checks
    )

    # The report lists each check in this order: one the run grades is named
    # by its entry, and one with nothing to grade is its SKIPPED result.
    listed: list[CheckResult | str] = []
    # Each entry's evidence. The base-level capital-gains own-tail refusal is
    # graded on every run; with a selection source the selection check
    # carries the same refusal, so the report lists it only for a new lineage.
    evidence: dict[str, object] = {"base_frame": base_frame}

    if new_lineage:
        # No selection source: the release calibrates the whole base, so the
        # whole base is the "selection" checks 2-5 grade. Check 1 has nothing to
        # map and is recorded as skipped; its base-level refusal still runs.
        listed.append(new_lineage_selection_carryover_skip())
        listed.append("us_preflight_capital_gains_tail")
        mask: np.ndarray | None = np.ones(base_frame.n("household"), dtype=bool)
        selected = selected_household_ids(base_frame, mask)
        selected_frame: Frame | None = base_frame
    else:
        selection_source = load_selection_source_from_manifest(
            selection_source_manifest
        )

        carryover, mask = check_selection_carryover(base_frame, selection_source)
        evidence["selection_carryover"] = carryover
        listed.append("us_preflight_selection_carryover")

        selected = (
            selected_household_ids(base_frame, mask)
            if mask is not None
            else np.array([])
        )
        selected_frame = (
            base_frame.select(_household_person_mask(base_frame, mask))
            if mask is not None
            else None
        )

    # Check 2: zero-support preview (requires the compiled fiscal-target surface).
    crosswalk_path = _resolve_congressional_district_vintage_crosswalk(
        congressional_district_vintage_crosswalk
    )
    if ledger_facts is not None and selected_frame is not None:
        target_specs = _load_ledger_target_specs(
            Path(ledger_facts),
            target_period=target_period,
            ledger_facts_sha256=ledger_facts_sha256,
            congressional_district_vintage_crosswalk=crosswalk_path,
            target_options=target_options,
        )
        evidence["selected_frame"] = selected_frame
        evidence["target_specs"] = target_specs
        listed.append("us_preflight_zero_support")
    else:
        listed.append(
            CheckResult(
                name="zero_support_preview",
                status="SKIPPED",
                summary=(
                    "no --ledger-facts feed provided; the compiled fiscal-target "
                    "surface is unavailable so zero-support cannot be previewed"
                ),
                details={"reason": "ledger_facts_not_provided"},
            )
        )

    # Check 3: export-mass parity risk (requires the reference record).
    if export_input_mass_reference_record is not None:
        if engine_input_variables is None:
            engine_input_variables = _release_tool_module()._engine_input_variables()
        reference = load_us_input_mass_reference(export_input_mass_reference_record)
        if export_mass_reviewed_exclusions is None:
            export_mass_reviewed_exclusions = us_input_mass_reviewed_exclusions(
                str(reference.label)
            )
        base_totals = us_input_mass_totals(base_frame, columns=engine_input_variables)
        carriers = us_term_carriers(base_frame, reference)
        gate = us_current_build_input_mass_parity_gate(
            base_totals,
            reference,
            term_carriers=carriers,
            policy=us_export_input_mass_policy(export_mass_reviewed_exclusions),
            candidate_name="base_pool_at_base_weights",
        )
        pool_on_terms, reference_on_terms = us_totals_on_terms(
            base_totals, reference, term_carriers=carriers
        )
        evidence["export_mass_parity_gate"] = gate
        evidence["pool_on_terms"] = pool_on_terms
        evidence["reference_on_terms"] = reference_on_terms
        listed.append("us_preflight_export_mass_parity_risk")
    else:
        listed.append(
            CheckResult(
                name="export_mass_parity_risk",
                status="SKIPPED",
                summary="no --export-input-mass-reference-record provided",
                details={"reason": "reference_record_not_provided"},
            )
        )

    # Check 4: smoke-probe support audit.
    if mask is not None:
        probe_set = tuple(
            probes if probes is not None else us_release_reform_coverage_probes()
        )
        # The report lists the audit once, and its two entries grade it: the
        # support entry its failure lines, the thin-support entry its at-risk
        # lines.
        evidence["smoke_probe_support"] = check_smoke_probe_support(
            base_frame, selected, probe_set
        )
        listed.append("us_preflight_smoke_probe_support")
    else:
        listed.append(
            CheckResult(
                name="smoke_probe_support",
                status="SKIPPED",
                summary="selection did not map onto the base; cannot audit probes",
                details={"reason": "selection_carryover_failed"},
            )
        )

    # Check 5: SPM measurement composition (no engine, no solve).
    #
    # Graded on the selected pool when the selection mapped, because that is the
    # population the release calibrates, exports and measures; on the base pool
    # otherwise, which is still the right answer about the pool's own validity.
    # A new lineage has no selection: the base pool is the calibrated population.
    try:
        evidence["spm_composition"] = check_spm_composition(
            base_frame,
            None if new_lineage else selected_frame,
            max_reported=max_reported_spm_units,
        )
        listed.append("us_preflight_spm_composition")
    except ValueError as exc:
        listed.append(
            CheckResult(
                name="spm_composition",
                status="SKIPPED",
                summary=(
                    "the pool carries no readable SPM composition inputs, so "
                    "the classification rule cannot be evaluated"
                ),
                details={"reason": "composition_inputs_unavailable", "error": str(exc)},
            )
        )

    stage = _run_preflight_entries(
        evidence,
        release_id=release_id,
        selection_source_supplied=not new_lineage,
        check_results_path=(
            None if check_results_path is None else Path(check_results_path)
        ),
        mode=checks,
    )
    graded_checks = [
        check if isinstance(check, CheckResult) else _graded_check(stage, check)
        for check in listed
    ]

    inputs = {
        "base_h5": str(base_h5),
        "base_pool_manifest": (
            str(base_pool_manifest) if base_pool_manifest is not None else None
        ),
        "checks": checks,
        "selection_source_manifest": (
            str(selection_source_manifest)
            if selection_source_manifest is not None
            else None
        ),
        # Present only in the opt-in mode, so a default report is unchanged.
        **(
            {
                "new_lineage": True,
                "graded_population": "base_pool",
            }
            if new_lineage
            else {}
        ),
        "export_input_mass_reference_record": (
            str(export_input_mass_reference_record)
            if export_input_mass_reference_record is not None
            else None
        ),
        "ledger_facts": str(ledger_facts) if ledger_facts is not None else None,
        # Recorded only when the feed was compiled, so a report without one is
        # unchanged.
        **(
            {
                "target_options": asdict(target_options),
                "congressional_district_vintage_crosswalk": {
                    "path": str(crosswalk_path),
                    "sha256": hashlib.sha256(crosswalk_path.read_bytes()).hexdigest(),
                },
            }
            if ledger_facts is not None and selected_frame is not None
            else {}
        ),
        "target_period": target_period,
        "relative_tolerance": float(US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE),
        "minimum_reference_total": float(US_EXPORT_INPUT_MASS_MINIMUM_REFERENCE_TOTAL),
        "maximum_relative_drop": float(US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP),
        "max_reported_spm_units": int(max_reported_spm_units),
    }
    return PreflightReport(
        checks=tuple(graded_checks),
        inputs=inputs,
        base_pool=base_pool,
        check_stage=stage,
    )


def _skipped_preflight(
    *,
    base_h5: Path,
    selection_source_manifest: str | Path | None,
    new_lineage: bool,
    export_input_mass_reference_record: str | Path | None,
    ledger_facts: str | Path | None,
    target_period: int | str,
) -> PreflightReport:
    """A ``--checks skip`` run's report: every check the run would grade,
    graded ``SKIPPED``, and nothing loaded."""

    names = (
        "selection_carryover",
        *(("capital_gains_tail_presence",) if new_lineage else ()),
        "zero_support_preview",
        "export_mass_parity_risk",
        "smoke_probe_support",
        "spm_composition",
    )
    summary = "the run skips its checks (--checks skip)"
    return PreflightReport(
        checks=tuple(
            CheckResult(
                name=name,
                status="SKIPPED",
                summary=summary,
                details={"reason": CHECKS_SKIPPED_REASON},
            )
            for name in names
        ),
        inputs={
            "base_h5": str(base_h5),
            "checks": "skip",
            "selection_source_manifest": (
                str(selection_source_manifest)
                if selection_source_manifest is not None
                else None
            ),
            **({"new_lineage": True} if new_lineage else {}),
            "export_input_mass_reference_record": (
                str(export_input_mass_reference_record)
                if export_input_mass_reference_record is not None
                else None
            ),
            "ledger_facts": str(ledger_facts) if ledger_facts is not None else None,
            "target_period": target_period,
        },
        base_pool=None,
    )


def _load_preflight_base(
    base_h5: Path,
    *,
    checks_mode: CheckGroupMode,
) -> tuple[Frame, dict[str, object] | None, Path | None]:
    """Load a generic base or authenticate a positively identified pool.

    A pool whose own checks failed (status ``gate_failed``) is read only by a
    run that doesn't enforce its checks (``checks_mode`` ``report``).
    """

    from microcosm.build.us_runtime.l0_refit_export import load_us_frame

    manifest_path = identify_us_multispine_pool_manifest(base_h5)
    if manifest_path is None:
        # A denied pool whose sidecar and metadata row were stripped lands
        # here; load_us_frame refuses its bytes before reading them.
        return load_us_frame(base_h5), None, None

    frame, manifest, authenticated_pool_h5 = (
        load_authenticated_us_multispine_pool_for_release(
            manifest_path, checks_mode=checks_mode
        )
    )
    require_authenticated_us_multispine_pool_h5(
        base_h5,
        authenticated_pool_h5,
        consumer="US release-gate preflight --base-h5",
    )
    receipt = us_multispine_pool_release_receipt(
        manifest, authenticated_pool_h5, checks_mode=checks_mode
    )
    return frame, receipt, manifest_path


def _household_person_mask(base_frame: Frame, household_mask: np.ndarray) -> np.ndarray:
    """Person mask for the households in ``household_mask`` (for ``Frame.select``)."""
    schema = base_frame.schema
    household = base_frame.table("household")
    selected = household[schema.id_column("household")].to_numpy()[
        np.asarray(household_mask, dtype=bool)
    ]
    person_hh = base_frame.table("person")[
        schema.membership_column("household")
    ].to_numpy()
    return np.isin(person_hh, selected)
