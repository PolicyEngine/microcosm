"""Where the US local-area tool runs each stage of the ``local`` part, for its
tests.

``tools/build_us_acs_local_release.py`` calls ``run_stage`` (through its
``_local_check``, ``_local_stage`` and ``_finalize_check`` helpers) at each
place where it has made what a stage's checks read. ``US_LOCAL_STEP_ENTRIES``
lists, per step of the tool, the entries whose stages that step runs, in the
order it runs them (``qa`` runs none); the block location runs only on
block_v1 staging. Finalize's stages wait for ``local.finalize``, which holds
no entry and decides them together; package runs ``local.package_frame`` (the
hours and self-employment checks of the packaged frame) as one stage. The
tests drive the tool's helpers with these places and stand-in check functions;
they never run a step.
"""

from __future__ import annotations

from collections.abc import Mapping

from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.us_runtime.battery_bindings import US_CHECK_SPECS, us_part_manifest

US_LOCAL_PART = "local"
#: The stage, holding no entry, whose call decides finalize's other stages.
US_LOCAL_FINALIZE_STAGE = "local.finalize"

#: Per step, the entries whose stages it runs, in the order it runs them.
US_LOCAL_STEP_ENTRIES: Mapping[str, tuple[str, ...]] = {
    "materialize": (
        # The donor's five inherited limitations, measured before the staging
        # frame is loaded (tracker task 3.1 · 8).
        "us_local_donor_aged_ssi",
        "us_local_donor_miscellaneous_loss",
        "us_local_donor_tip_returns",
        "us_local_donor_sparse_selection",
        "us_local_donor_social_security",
        "us_local_hours_materialize",
        "us_local_self_employment_identity_materialize",
        "us_local_ssi_medicaid_take_up_materialize",
        "us_local_aca_take_up_materialize",
        "us_local_snap_take_up_materialize",
    ),
    "calibrate": (
        "us_local_hours_calibrate",
        "us_local_self_employment_identity_calibrate",
    ),
    "finalize": (
        "us_local_hours_finalize",
        "us_local_puma_ladder",
        "us_local_block_location",
        "us_local_hours_worked",
        "us_local_take_up",
        "us_local_immigration",
        "us_local_work_disability",
        "us_local_income_transfer",
        "us_local_ssi_disability",
        "us_local_ssi_medicaid_take_up_finalize",
        "us_local_receipt_anchors",
        "us_local_esi_premiums_signal",
        "us_local_esi_premiums_anchor",
        "us_local_spm_units",
        "us_local_reviewed_fill_consumers_finalize",
        "us_local_calibration",
        "us_local_consumer_ready",
        "us_local_district_ess_collapse",
    ),
    "package": (
        "us_local_stored_inputs",
        "us_local_work_experience_inputs",
        "us_local_spm_measurement",
        "us_local_hours_package",
        "us_local_self_employment_identity_package",
        "us_local_reviewed_fill_consumers_package",
    ),
}


def us_local_entries() -> dict:
    """The local part's entries, by id, in file order."""

    return {entry.id: entry for entry in us_part_manifest(US_LOCAL_PART).gates}


def us_local_part_stages() -> tuple[str, ...]:
    """The local part's stages, in file order."""

    return tuple(us_part_manifest(US_LOCAL_PART).phases)


def step_stages(step: str, conditions: Mapping[str, bool]) -> tuple[str, ...]:
    """The stages ``step`` runs on a run with ``conditions``: each stage with
    an entry that applies, once, in the order the step reaches it. Finalize's
    deciding stage is not among them."""

    entries = us_local_entries()
    stages: list[str] = []
    for entry_id in US_LOCAL_STEP_ENTRIES[step]:
        entry = entries[entry_id]
        condition = entry.applies_when
        applies = condition is None or conditions[condition.condition]
        if applies and entry.phase not in stages:
            stages.append(entry.phase)
    return tuple(stages)


def stage_evidence(stage: str) -> EvidenceContext:
    """Evidence of the right shape for every entry of ``stage``; the stand-in
    check functions ignore its values."""

    needs_frame = False
    artifacts: dict[str, object] = {}
    for entry in us_local_entries().values():
        if entry.phase == stage:
            spec = US_CHECK_SPECS[entry.gate]
            needs_frame = needs_frame or spec.needs_frame
            artifacts.update({key: object() for key in spec.artifact_keys})
    return EvidenceContext(frame=object() if needs_frame else None, artifacts=artifacts)


def run_place(tool, step: str, stage: str, results: list):
    """Run one place as the tool's step does: finalize runs its stages without
    deciding them, and the other steps stop where a stage blocks."""

    if step == "finalize":
        tool._finalize_check(stage, stage_evidence(stage), results)
        return results[-1]
    return tool._local_stage(stage, stage_evidence(stage))


def run_step(tool, run_arguments, step: str) -> tuple[str, ...]:
    """Run ``step``'s places in a check run of its own, as its process does:
    a step saves its stages for the steps after it, and package, the last one,
    finishes the part instead. Returns the stages it ran."""

    stages = step_stages(step, tool._local_gate_conditions(run_arguments))
    with tool._open_local_check_run(run_arguments, step) as check_run:
        results: list = []
        for stage in stages:
            run_place(tool, step, stage, results)
        if step == "finalize":
            tool._decide_finalize_stages(hint="finalize: see gate_summary.json.")
        if step == "package":
            tool._finish_check_run()
        else:
            check_run.save()
    return stages
