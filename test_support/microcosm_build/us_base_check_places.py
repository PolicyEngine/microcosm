"""Where the US base tool runs each stage of the ``base`` part, for its tests.

``tools/build_us_puf_support_base.py`` calls ``run_stage`` (through its
``_base_check`` and ``_base_stage`` helpers) at each place where it has made
what a stage's checks read. ``US_BASE_STEP_ENTRIES`` lists, per step of the
tool's pipeline, the entries whose stages that step runs, in the order it runs
them; on a block_v1 run the household location step runs ``base.location``
(the block draw and the geography ladder together), and on a legacy ladder run
the block ladder step runs it for the ladder alone. The tests drive the tool's
helpers with these places and stand-in check functions; they never run a step.
"""

from __future__ import annotations

from microcosm.build import FitWeightRecord
from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.us_runtime.battery_bindings import US_CHECK_SPECS, us_part_manifest

US_BASE_PART = "base"
US_BASE_LADDER = "us_base_geography_ladder"
US_BASE_LOCATION = "us_base_block_location"

#: Per step, the entries whose stages it runs, in the order it runs them.
US_BASE_STEP_ENTRIES: dict[str, tuple[str, ...]] = {
    "pre_clone_enrichment": (
        "us_base_relationship_inputs",
        "us_base_spm_independence_role",
        "us_base_medicare_take_up_pre_clone",
        "us_base_housing_inputs_pre_clone",
        "us_base_eligibility_inputs",
        "us_base_pregnancy",
        "us_base_wic_claim_pre_clone",
        "us_base_esi_premiums_pre_clone",
    ),
    "qrf_finalization": ("us_base_weights_audit",),
    "wic_post_clone": (
        "us_base_wic_claim_post_clone",
        "us_base_medicare_take_up_post_clone",
    ),
    "prior_year_income_post_clone": (
        "us_base_prior_year_income",
        "us_base_prior_year_income_source_reconciliation",
        "us_base_housing_inputs_post_clone",
        "us_base_qbi_inputs",
        "us_base_farm_business_income",
        "us_base_domestic_production_ald",
    ),
    "child_support_post_clone": ("us_base_child_support",),
    "disability_benefits_post_clone": ("us_base_disability_benefits",),
    "workers_compensation_post_clone": ("us_base_workers_compensation",),
    "weeks_unemployed_post_clone": (
        "us_base_weeks_unemployed",
        "us_base_educator_expense",
        "us_base_form_4952_election",
        "us_base_salt_refund_income",
        "us_base_capital_gain_details",
    ),
    "childcare_post_clone": ("us_base_childcare",),
    "adult_care_post_clone": ("us_base_adult_care",),
    "energy_subsidy_post_clone": (
        "us_base_energy_subsidy",
        "us_base_alimony",
        "us_base_casualty_loss",
        "us_base_misc_itemized",
    ),
    "retirement_contributions_post_clone": ("us_base_retirement_contributions",),
    "retirement_distributions_post_clone": (
        "us_base_retirement_distributions",
        "us_base_support_half_levels",
        "us_base_dependent_drawn_income",
    ),
    "education_inputs_post_clone": (
        "us_base_education_inputs",
        "us_base_esi_premiums_post_clone",
    ),
    "block_ladder_assignment": (US_BASE_LADDER,),
    "household_location_assignment": (US_BASE_LOCATION, US_BASE_LADDER),
}

#: The location stage's evidence; the stand-in check functions ignore it.
US_BASE_LOCATION_EVIDENCE = EvidenceContext(
    artifacts={
        "household": object(),
        "household_weights": object(),
        "location_ladder": object(),
    }
)


def us_base_entries() -> dict:
    """The base part's entries, by id, in file order."""

    return {entry.id: entry for entry in us_part_manifest(US_BASE_PART).gates}


def us_base_part_stages() -> tuple[str, ...]:
    """The base part's stages, in file order."""

    return tuple(us_part_manifest(US_BASE_PART).phases)


def entry_applies(tool, run_arguments, entry_id: str) -> bool:
    """Whether the entry applies on the run, by the tool's own conditions."""

    condition = us_base_entries()[entry_id].applies_when
    return (
        condition is None or tool._gate_conditions(run_arguments)[condition.condition]
    )


def step_stages(tool, run_arguments, step: str) -> tuple[str, ...]:
    """The stages ``step`` runs on the run: each stage with an entry that
    applies, once, in the order the step reaches it."""

    entries = us_base_entries()
    stages: list[str] = []
    for entry_id in US_BASE_STEP_ENTRIES.get(step, ()):
        stage = entries[entry_id].phase
        if stage not in stages and entry_applies(tool, run_arguments, entry_id):
            stages.append(stage)
    return tuple(stages)


def stage_evidence(stage: str) -> EvidenceContext:
    """Evidence of the right shape for every entry of ``stage``; the stand-in
    check functions ignore its values."""

    entries = [entry for entry in us_base_entries().values() if entry.phase == stage]
    if {entry.id for entry in entries} == {US_BASE_LOCATION, US_BASE_LADDER}:
        return US_BASE_LOCATION_EVIDENCE
    if [entry.gate for entry in entries] == ["us_weights_audit"]:
        records = [FitWeightRecord("us_puf_tax_detail_support", "design")]
        return EvidenceContext(artifacts={"fit_weight_records": records})
    needs_frame = False
    artifacts: dict[str, object] = {}
    for entry in entries:
        spec = US_CHECK_SPECS[entry.gate]
        needs_frame = needs_frame or spec.needs_frame
        artifacts.update({key: object() for key in spec.artifact_keys})
    return EvidenceContext(frame=object() if needs_frame else None, artifacts=artifacts)


def run_step_stages(tool, run_arguments, step: str) -> list[str]:
    """Run, through the tool's ``_base_stage``, the stages ``step`` runs on
    the run, and return them."""

    stages = step_stages(tool, run_arguments, step)
    for stage in stages:
        tool._base_stage(stage, stage_evidence(stage))
    return list(stages)
