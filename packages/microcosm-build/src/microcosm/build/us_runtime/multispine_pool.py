"""Canonical pre-calibration build path for the assembled US spine pool.

The path is intentionally small and order-bearing:

``assemble -> clone -> impute -> derive -> seed -> simulate -> agreement``.

Assembly owns source provenance. The clone stage first prepares source-derived
values that must exist before row expansion, then physically clones the pool.
Every population operator remains source-spine blind; PUF-detail routing is
clone-index based. The simulation copy exists only to evaluate formula-owned
agreement outputs and is not the input-only pool returned for H5 publication.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import version
from typing import Protocol

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.serialization_dtypes import canonicalize_frame_string_dtypes
from microcosm.build.us_runtime.acs_bedrooms import with_cps_bedrooms
from microcosm.build.us_runtime.acs_income_universe import (
    ACS_PUMS_EARNINGS_UNIVERSE_PERSON_INPUTS,
)
from microcosm.build.us_runtime.acs_transfer import (
    ACS_NATIVE_PERSON_INPUTS,
    TargetFamilies,
    declared_acs_transfer_target_families,
    derive_acs_schedule_d_capital_gain_distributions,
)
from microcosm.build.us_runtime.adult_care import with_us_adult_care_inputs
from microcosm.build.us_runtime.child_support import with_us_child_support_inputs
from microcosm.build.us_runtime.childcare import with_us_childcare_inputs
from microcosm.build.us_runtime.cps_carried import derive_us_cps_carried_inputs
from microcosm.build.us_runtime.disability_benefits import (
    with_us_disability_benefits,
)
from microcosm.build.us_runtime.education_inputs import with_us_education_inputs
from microcosm.build.us_runtime.education_tuition import EDUCATION_FACTS
from microcosm.build.us_runtime.eligibility_inputs import (
    US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
    with_us_eligibility_inputs,
)
from microcosm.build.us_runtime.energy_subsidy import (
    with_us_energy_subsidy_input,
)
from microcosm.build.us_runtime.hours_worked import (
    US_HOURS_WORKED_POOL_EXCLUDED_COLUMNS,
    with_us_hours_worked_inputs,
)
from microcosm.build.us_runtime.housing_inputs import (
    _HOUSEHOLD_TENURE_CODES,
    US_HOUSING_ASSISTANCE_PUF_MAX_TRAIN_SAMPLES,
    US_HOUSING_ASSISTANCE_PUF_N_ESTIMATORS,
    impute_us_housing_assistance_to_puf_support,
    with_us_housing_inputs,
)
from microcosm.build.us_runtime.immigration import with_us_immigration_inputs
from microcosm.build.us_runtime.medicare_take_up import (
    with_us_medicare_take_up_input,
)
from microcosm.build.us_runtime.operator_boundary import (
    FORMULA_OWNED_SOURCE_COLUMNS,
    PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES,
)
from microcosm.build.us_runtime.pregnancy import with_us_pregnancy_inputs
from microcosm.build.us_runtime.prior_year_income import (
    with_us_prior_year_income_inputs,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    PUF_TAX_DETAIL_PERSON_OUTPUTS,
    clone_us_frame_for_puf_support,
)
from microcosm.build.us_runtime.qbi_inputs import (
    US_QBI_RECONCILED_PERSON_COLUMNS,
    bind_us_qbi_reconciliation_transition_authority,
    us_qbi_post_reconciliation_person_columns,
    us_qbi_reconciliation_change_receipt,
    validate_us_qbi_reconciliation_live_output,
    validate_us_qbi_reconciliation_transition,
    with_us_qbi_input_reconciliation,
)
from microcosm.build.us_runtime.relationship_inputs import (
    with_us_relationship_inputs,
)
from microcosm.build.us_runtime.retirement_contributions import (
    US_RETIREMENT_SURVEY_DRAW_ATTR,
    US_RETIREMENT_WORKPLACE_REMOVALS_ATTR,
    us_retirement_contributions_summary,
    with_us_retirement_contribution_inputs,
)
from microcosm.build.us_runtime.retirement_distributions import (
    with_us_retirement_distribution_inputs,
)
from microcosm.build.us_runtime.spine_agreement import (
    default_spine_agreement_registry,
)
from microcosm.build.us_runtime.spine_assembly import assemble_spines
from microcosm.build.us_runtime.spm_independence_role import (
    US_SPM_INDEPENDENCE_ROLE_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.support_provenance import (
    SPINE_ASSEMBLY_MANIFEST_KEY,
    spine_assembly_receipt,
    spine_provenance_counts,
    support_clone_index_column,
    support_source_id_column,
    validate_assembly_provenance,
    without_support_role_metadata,
)
from microcosm.build.us_runtime.take_up import with_us_take_up_inputs
from microcosm.build.us_runtime.take_up_contract import (
    TakeUpContract,
    TakeUpProgram,
    load_take_up_contract,
)
from microcosm.build.us_runtime.unit_placement import split_by_weights
from microcosm.build.us_runtime.us_late_overlap_ownership import (
    US_LATE_EDUCATION_NOOP_TARGETS,
    US_LATE_RETIREMENT_PUF_TARGETS,
    us_late_overlap_ownership_receipt,
)
from microcosm.build.us_runtime.weeks_unemployed import with_us_weeks_unemployed
from microcosm.build.us_runtime.wic_claim import with_us_wic_claim_input
from microcosm.build.us_runtime.workers_compensation import (
    with_us_workers_compensation,
)
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.adapters.policyengine_us import (
    PolicyEngineUSVariableMetadataIndex,
    VariableDependencyClosure,
)

__all__ = [
    "POOL_CHECKPOINT_STAGE_ORDER",
    "POOL_ENGINE_INPUT_PROJECTION_CONTRACT",
    "POOL_HOUSEHOLD_MASS_SHARES",
    "POOL_HOUSING_ASSISTANCE_MAX_TRAIN_SAMPLES",
    "POOL_HOUSING_ASSISTANCE_N_ESTIMATORS",
    "POOL_DERIVE_OPERATOR_ORDER",
    "POOL_DEFERRED_TRANSFER_INPUTS",
    "POOL_DEFERRED_TRANSFER_STATUS",
    "POOL_OPERATOR_CONTRACTS",
    "POOL_OPERATOR_ORDER",
    "POOL_RANDOM_SEED",
    "POOL_REMAINING_STAGE_INPUT_MANIFEST_SHA256",
    "POOL_PROJECTION_INPUT_PROVISION_COUNTS",
    "POOL_SSI_INPUT_PROVISION_COUNTS",
    "POOL_SSI_DEPENDENCY_CONTRACT",
    "POOL_SIMULATION_HOUSEHOLD_BATCH_SIZE",
    "POOL_POST_CLONE_SOURCE_OPERATOR_ORDER",
    "POOL_POST_CLONE_SOURCE_PHASE",
    "POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER",
    "POOL_SOURCE_OPERATOR_CONTRACTS",
    "POOL_SOURCE_OPERATOR_ORDER",
    "POOL_SOURCE_ALLOW_EXISTING_WITHOUT_SOURCE",
    "POOL_SPINE_AGREEMENT_REGISTRY",
    "POOL_TIME_PERIOD",
    "MultispinePoolCheckpoint",
    "MultispinePoolResult",
    "PoolInputSurfaceEntry",
    "PoolEngineInputProjectionContract",
    "PoolRemainingStageInput",
    "PoolSsiDependencyContract",
    "PoolStageOutput",
    "SourceOperatorContract",
    "assert_no_model_simulated_take_up_columns",
    "complete_multispine_source_inputs",
    "derive_multispine_pool_inputs",
    "finalize_multispine_source_inputs",
    "materialize_multispine_agreement_outputs",
    "materialize_pool_deferred_transfer_inputs",
    "pool_input_surface",
    "pool_engine_input_projection_receipt",
    "pool_remaining_stage_input_manifest",
    "pool_remaining_stage_input_manifest_receipt",
    "pool_ssi_dependency_closure",
    "pool_post_puf_puf_producer_target_families",
    "pool_post_puf_source_producer_target_families",
    "pool_post_puf_transfer_target_families",
    "pool_pre_clone_gap_fill_target_families",
    "pool_transfer_target_families",
    "prepare_multispine_puf_predictors",
    "prepare_multispine_source_inputs_for_clone",
    "run_multispine_post_clone_source_operator",
    "run_multispine_pool_path",
    "seed_multispine_pool_inputs",
]

POOL_HOUSEHOLD_MASS_SHARES: Mapping[str, float] = {
    "asec": 0.5,
    "acs": 0.5,
}
"""Fixed peer-spine mass shares; calibration remains downstream."""

POOL_OPERATOR_ORDER = (
    "assemble",
    "clone",
    "impute",
    "derive",
    "seed",
    "simulate",
    "agreement",
)
"""The executable pool-build order, including the terminal QA evaluation."""

POOL_CHECKPOINT_STAGE_ORDER = ("assembled", "transferred", "simulated")
"""Durable pool states in their fixed resume-precedence order."""

POOL_SOURCE_OPERATOR_ORDER = (
    "derive_us_cps_carried_inputs",
    "with_us_hours_worked_inputs",
    "with_us_prior_year_income_inputs",
    "with_us_relationship_inputs",
    "with_us_medicare_take_up_input",
    "with_us_housing_inputs",
    "with_us_eligibility_inputs",
    "with_us_pregnancy_inputs",
    "with_us_wic_claim_input",
    "impute_us_housing_assistance_to_puf_support",
    "with_us_child_support_inputs",
    "with_us_disability_benefits",
    "with_us_workers_compensation",
    "with_us_weeks_unemployed",
    "with_us_childcare_inputs",
    "with_us_adult_care_inputs",
    "with_us_energy_subsidy_input",
    "with_us_retirement_contribution_inputs",
    "with_us_retirement_distribution_inputs",
    "with_us_immigration_inputs",
    "with_us_education_inputs",
)
"""Logical source-input ownership inventory in legacy relative order.

Executable placement is declared separately because prior-year income has a
pre-clone derivation and a post-clone PUF-imputation pass.
"""

POOL_DERIVE_OPERATOR_ORDER = (
    "_complete_schedule_d_input",
    "with_us_qbi_input_reconciliation",
)
"""Whole-pool deterministic operators owned by the derive stage."""

POOL_RANDOM_SEED = 0
"""Fixed seed shared by pool imputations and seeded input stages."""

POOL_TIME_PERIOD = 2024
"""PolicyEngine period of the 2024 source pool."""

POOL_SOURCE_ALLOW_EXISTING_WITHOUT_SOURCE = False
"""Source construction never reuses an unreceipted pre-existing surface."""

POOL_HOUSING_ASSISTANCE_N_ESTIMATORS = US_HOUSING_ASSISTANCE_PUF_N_ESTIMATORS
POOL_HOUSING_ASSISTANCE_MAX_TRAIN_SAMPLES = US_HOUSING_ASSISTANCE_PUF_MAX_TRAIN_SAMPLES
"""Exact direct-QRF controls for the housing-assistance source producer."""

POOL_SIMULATION_HOUSEHOLD_BATCH_SIZE = 5_000
"""Fixed household batch size for terminal formula-output evaluation."""


class _PoolRulesEngine(Protocol):
    def default_values(self, names: list[str]) -> Mapping[str, object]: ...

    def variable_metadata(self, name: str) -> object: ...

    def variables(self) -> list[str]: ...

    def materialize(
        self,
        bundle: Frame,
        variables: list[str],
        period: int,
    ) -> Mapping[str, np.ndarray]: ...


@dataclass(frozen=True)
class PoolInputSurfaceEntry:
    """One normalized member of the pre-simulation pool input surface.

    ``provenance`` names every source registry that requires the same
    variable/entity pair. Overlaps retain the family from the first registry
    in production precedence order: transfer, deferred, primary QRF, then
    take-up contract.
    """

    variable: str
    entity: str
    family: str
    provenance: tuple[str, ...]


@dataclass(frozen=True, order=True)
class PoolRemainingStageInput:
    """One statically declared read after the transferred checkpoint.

    ``provision`` names the producer or fallback doctrine that makes the read
    valid by ``available_by``.  Pseudo-columns enclosed in angle brackets are
    structural Frame resources rather than persisted PolicyEngine variables.
    """

    stage: str
    consumer: str
    entity: str
    variable: str
    execution_scope: str
    provision: str
    available_by: str
    fallback: str | None = None


@dataclass(frozen=True)
class PoolSsiDependencyContract:
    """Checked-in identity of the static PE-US SSI dependency closure."""

    engine_version: str
    root: str
    input_leaf_count: int
    formula_node_count: int
    edge_count: int
    sha256: str


@dataclass(frozen=True)
class PoolEngineInputProjectionContract:
    """Pinned identity of every installed engine input scanned at simulate."""

    engine_version: str
    input_count: int
    default_count: int
    sha256: str
    defaults_sha256: str


POOL_SSI_DEPENDENCY_CONTRACT = PoolSsiDependencyContract(
    engine_version="2.247.2",
    root="ssi",
    input_leaf_count=983,
    formula_node_count=2888,
    edge_count=11456,
    sha256="b8e69d0e263d7bf72805f6dd0abadb5aff927dd61f3105a20793193888aa1ca1",
)
"""Exact static graph consumed by the terminal SSI agreement simulation."""

POOL_ENGINE_INPUT_PROJECTION_CONTRACT = PoolEngineInputProjectionContract(
    engine_version="2.247.2",
    input_count=1837,
    default_count=1836,
    sha256="4a24462ad29f86c664b6d1ccbe60807dc83d25f045134916cf8870958901f183",
    defaults_sha256="7c543ed12efaf38e31c40707359f1ab60631afd686115619ab14b1c84f036cdc",
)
"""Exact installed input registry scanned by the disposable projection."""

POOL_SSI_INPUT_PROVISION_COUNTS: tuple[tuple[str, int], ...] = (
    ("assembled_native_person_input", 1),
    ("declared_absent_engine_input", 856),
    ("declared_deferred_null_input", 3),
    ("materialized_pool_input_surface", 117),
    ("seed_stage_program_contract", 6),
)
"""How each SSI input leaf is provisioned, by count.

Hoisted out of the manifest builder so that every engine-pinned quantity this
module carries is re-derived by one tool
(``tools/repin_us_pool_engine_contracts.py``) rather than hand-edited where it
is asserted.
"""

POOL_PROJECTION_INPUT_PROVISION_COUNTS: tuple[tuple[str, int], ...] = (
    ("assembled_native_engine_input", 7),
    ("declared_absent_engine_input", 1657),
    ("declared_deferred_null_input", 3),
    ("derived_schedule_d_input", 1),
    ("frame_structural_engine_input", 10),
    ("materialized_pool_input_surface", 128),
    ("pre_clone_source_and_acs_native_engine_input", 2),
    ("preserved_stacked_engine_input", 5),
    ("seed_stage_program_contract", 23),
    ("unprovisioned_source_input", 1),
)
"""How every installed engine input is provisioned, by count.

Hoisted for the same reason as :data:`POOL_SSI_INPUT_PROVISION_COUNTS`: one
tool re-derives every engine-pinned quantity this module carries.
"""

POOL_REMAINING_STAGE_INPUT_MANIFEST_SHA256 = (
    "853811012083b1edccb7668feb1c273bd947a157bf5672f5970bb1587a3f8e7b"
)
"""Pinned content digest of all 2,905 post-transfer consumer/input rows."""


@dataclass(frozen=True)
class PoolStageOutput:
    """One source-blind operator result and its manifest-ready receipt."""

    frame: Frame
    receipt: Mapping[str, object] = field(default_factory=dict)
    qbi_transition_authority_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.frame, Frame):
            raise TypeError(
                "PoolStageOutput.frame must be a Frame, got "
                f"{type(self.frame).__name__}."
            )
        if not isinstance(self.receipt, Mapping):
            raise TypeError("PoolStageOutput.receipt must be a mapping.")
        if self.qbi_transition_authority_sha256 is not None and not isinstance(
            self.qbi_transition_authority_sha256,
            str,
        ):
            raise TypeError(
                "PoolStageOutput.qbi_transition_authority_sha256 must be a "
                "string when present."
            )


@dataclass(frozen=True)
class MultispinePoolCheckpoint:
    """One validated in-memory pool state suitable for durable serialization.

    ``frame`` is always the input-only state that production may eventually
    publish. Only the terminal ``simulated`` checkpoint also carries the
    disposable formula-output view used by the always-fresh agreement gate.
    """

    stage: str
    frame: Frame
    assembly_receipt: Mapping[str, object]
    stage_receipts: Mapping[str, Mapping[str, object]]
    simulation_frame: Frame | None = None
    qbi_transition_authority_sha256: str | None = None
    late_producer_transition_authority_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.stage not in POOL_CHECKPOINT_STAGE_ORDER:
            raise ValueError(
                f"Unknown multispine pool checkpoint stage {self.stage!r}; "
                f"expected one of {POOL_CHECKPOINT_STAGE_ORDER}."
            )
        if not isinstance(self.frame, Frame):
            raise TypeError(
                "MultispinePoolCheckpoint.frame must be a Frame, got "
                f"{type(self.frame).__name__}."
            )
        if not isinstance(self.assembly_receipt, Mapping):
            raise TypeError(
                "MultispinePoolCheckpoint.assembly_receipt must be a mapping."
            )
        if not isinstance(self.stage_receipts, Mapping) or any(
            not isinstance(name, str) or not isinstance(receipt, Mapping)
            for name, receipt in self.stage_receipts.items()
        ):
            raise TypeError(
                "MultispinePoolCheckpoint.stage_receipts must map stage names "
                "to receipt mappings."
            )
        if self.stage == "simulated":
            if not isinstance(self.simulation_frame, Frame):
                raise TypeError(
                    "A simulated multispine pool checkpoint requires a "
                    "simulation_frame."
                )
        elif self.simulation_frame is not None:
            raise ValueError(
                "Only a simulated multispine pool checkpoint may carry a "
                "simulation_frame."
            )
        if self.qbi_transition_authority_sha256 is not None and not isinstance(
            self.qbi_transition_authority_sha256,
            str,
        ):
            raise TypeError(
                "MultispinePoolCheckpoint.qbi_transition_authority_sha256 must "
                "be a string when present."
            )
        if (
            self.late_producer_transition_authority_sha256 is not None
            and not isinstance(
                self.late_producer_transition_authority_sha256,
                str,
            )
        ):
            raise TypeError(
                "MultispinePoolCheckpoint."
                "late_producer_transition_authority_sha256 must be a string "
                "when present."
            )


@dataclass(frozen=True)
class MultispinePoolResult:
    """Input-only pool plus receipts from its terminal agreement evaluation."""

    frame: Frame
    assembly_receipt: Mapping[str, object]
    provenance_counts: Mapping[str, Mapping[str, object]]
    stage_receipts: Mapping[str, Mapping[str, object]]
    agreement_gate: GateResult
    qbi_transition_authority_sha256: str | None = None
    #: The failed verdicts of the stages a ``--checks report`` run went on
    #: past (2.1 · 4), which join the agreement verdict in the manifest.
    report_failures: tuple[GateResult, ...] = ()

    @property
    def simulation_ready(self) -> bool:
        """Whether the unchanged terminal agreement gate passed and no stage
        before it failed."""

        return self.agreement_gate.passed and not self.report_failures


type PoolOperator = Callable[[Frame], PoolStageOutput]
type AgreementGate = Callable[[Frame], GateResult]
type SourceFrameOperator = Callable[..., Frame | PoolStageOutput]


@dataclass(frozen=True)
class SourceOperatorContract:
    """Clone-phase placement and the mechanism that requires it."""

    family: str
    phases: tuple[str, ...]
    mechanism: str
    execution_scope: str = "cps_source"


_PRE_CLONE_PHASE = "pre_clone"
_POST_CLONE_PHASE = "post_clone"
POOL_POST_CLONE_SOURCE_PHASE = _POST_CLONE_PHASE
_CPS_SOURCE_EXECUTION_SCOPE = "cps_source"
_WHOLE_POOL_EXECUTION_SCOPE = "whole_pool"

POOL_OPERATOR_CONTRACTS: Mapping[str, SourceOperatorContract] = {
    "derive_us_cps_carried_inputs": SourceOperatorContract(
        "cps_carried",
        (_PRE_CLONE_PHASE,),
        "rowwise measured mappings needed by the pre-clone rent predictors",
    ),
    "with_us_hours_worked_inputs": SourceOperatorContract(
        "hours_worked",
        (_PRE_CLONE_PHASE,),
        "direct measured mappings should be cloned once per source person",
    ),
    "with_us_prior_year_income_inputs": SourceOperatorContract(
        "prior_year_income",
        (_PRE_CLONE_PHASE, _POST_CLONE_PHASE),
        "unique adjacent-year source join before cloning, then role-aware PUF QRF",
    ),
    "with_us_relationship_inputs": SourceOperatorContract(
        "relationship_inputs",
        (_PRE_CLONE_PHASE,),
        "household-head input needed by the pre-clone rent recipient",
    ),
    "with_us_medicare_take_up_input": SourceOperatorContract(
        "medicare_take_up",
        (_POST_CLONE_PHASE,),
        "rowwise source carry with clone-role-aware completion",
    ),
    "with_us_housing_inputs": SourceOperatorContract(
        "housing_inputs",
        (_PRE_CLONE_PHASE,),
        "rent must be drawn once per source household and cloned unchanged",
    ),
    "with_us_eligibility_inputs": SourceOperatorContract(
        "eligibility_inputs",
        (_PRE_CLONE_PHASE,),
        "raw household parent pointers must be counted before rows duplicate",
    ),
    "with_us_pregnancy_inputs": SourceOperatorContract(
        "pregnancy",
        (_POST_CLONE_PHASE,),
        "stable source-identity draws are shared across support clones",
    ),
    "with_us_wic_claim_input": SourceOperatorContract(
        "wic_claim",
        (_POST_CLONE_PHASE,),
        "remapped family grouping and stable source-identity draws are clone-safe",
    ),
    "impute_us_housing_assistance_to_puf_support": SourceOperatorContract(
        "housing_assistance",
        (_POST_CLONE_PHASE,),
        "PUF-only assistance replacement requires clone roles",
    ),
    "with_us_child_support_inputs": SourceOperatorContract(
        "child_support",
        (_POST_CLONE_PHASE,),
        "role-aware QRF replacement uses remapped structural IDs",
    ),
    "with_us_disability_benefits": SourceOperatorContract(
        "disability_benefits",
        (_POST_CLONE_PHASE,),
        "role-aware QRF replacement uses remapped structural IDs",
    ),
    "with_us_workers_compensation": SourceOperatorContract(
        "workers_compensation",
        (_POST_CLONE_PHASE,),
        "role-aware QRF replacement uses remapped structural IDs",
    ),
    "with_us_weeks_unemployed": SourceOperatorContract(
        "weeks_unemployed",
        (_POST_CLONE_PHASE,),
        "role-aware QRF replacement uses remapped structural IDs",
    ),
    "with_us_childcare_inputs": SourceOperatorContract(
        "childcare",
        (_POST_CLONE_PHASE,),
        "role-aware QRF replacement uses remapped SPM-unit IDs",
    ),
    "with_us_adult_care_inputs": SourceOperatorContract(
        "adult_care",
        (_POST_CLONE_PHASE,),
        "clone-local unit imputation explicitly requires support roles",
    ),
    "with_us_energy_subsidy_input": SourceOperatorContract(
        "energy_subsidy",
        (_POST_CLONE_PHASE,),
        "role-aware QRF replacement uses remapped SPM-unit IDs",
    ),
    "with_us_retirement_contribution_inputs": SourceOperatorContract(
        "retirement_contributions",
        (_POST_CLONE_PHASE,),
        "copies keep tax deductions and use remapped units for workplace plans",
    ),
    "with_us_retirement_distribution_inputs": SourceOperatorContract(
        "retirement_distributions",
        (_POST_CLONE_PHASE,),
        "forced PUF imputation explicitly requires support roles",
    ),
    "with_us_immigration_inputs": SourceOperatorContract(
        "immigration",
        (_POST_CLONE_PHASE,),
        "source-keyed draws preserve equality across support clones",
    ),
    "with_us_education_inputs": SourceOperatorContract(
        "education_inputs",
        (_POST_CLONE_PHASE,),
        "deterministic rowwise derivation follows PUF tuition imputation",
    ),
    "_complete_schedule_d_input": SourceOperatorContract(
        "capital_gain_distributions",
        (_POST_CLONE_PHASE,),
        "transferred tax-unit parents exist only on the physically cloned pool",
        execution_scope=_WHOLE_POOL_EXECUTION_SCOPE,
    ),
    "with_us_qbi_input_reconciliation": SourceOperatorContract(
        "qbi_reconciliation",
        (_POST_CLONE_PHASE,),
        "all-or-nothing identities reconcile the post-transfer PUF detail surface",
        execution_scope=_WHOLE_POOL_EXECUTION_SCOPE,
    ),
}
"""Total clone-phase registry for all 23 pool-path operator kernels."""

POOL_SOURCE_OPERATOR_CONTRACTS = POOL_OPERATOR_CONTRACTS
"""Backward-compatible name for the now-total pool operator registry."""

POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER = tuple(
    name
    for name in POOL_SOURCE_OPERATOR_ORDER
    if _PRE_CLONE_PHASE in POOL_OPERATOR_CONTRACTS[name].phases
)
"""Source operations owned by the clone stage before physical expansion."""

POOL_POST_CLONE_SOURCE_OPERATOR_ORDER = tuple(
    name
    for name in POOL_SOURCE_OPERATOR_ORDER
    if _POST_CLONE_PHASE in POOL_OPERATOR_CONTRACTS[name].phases
)
"""Source operations safe or required after physical support expansion."""

_CPS_SOURCE_EVIDENCE_COLUMN = "PERIDNUM"
_SOURCE_OPERATOR_FAMILIES: Mapping[str, str] = {
    name: contract.family for name, contract in POOL_OPERATOR_CONTRACTS.items()
}
# Pool-only output ownership: the shared family also defines release coverage.
_POOL_SOURCE_OUTPUT_FAMILIES = {
    **PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES,
    "housing_inputs": {
        **PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES["housing_inputs"],
        "household": (
            PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES["housing_inputs"]["household"]
            | frozenset({"bedrooms"})
        ),
    },
}
_FORMULA_OWNED_SOURCE_OUTPUTS = FORMULA_OWNED_SOURCE_COLUMNS
_POOL_NATIVE_COMPLETE_OUTPUTS: Mapping[str, frozenset[str]] = {
    "person": frozenset(
        {
            *ACS_NATIVE_PERSON_INPUTS,
            "age",
            "is_female",
            "is_household_head",
            # The parent ids are complete on both arms without a transfer:
            # the eligibility operator resolves them on the CPS projection
            # and ``map_acs_native_inputs`` writes the ACS spine's declared
            # 0. They must never enter the QRF plan — a parent id is an
            # identifier, not an amount, so a QRF draw would hand an ACS
            # child a fractional interpolation between two unrelated ASEC
            # person ids (microcosm#884).
            *US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
        }
    ),
    "household": frozenset({"tenure_type"}),
    "spm_unit": frozenset({"spm_unit_tenure_type"}),
}
#: ACS RELSHIPP 22/24 report the unmarried partner of the reference person
#: natively at assembly, while the ASEC arm computes it during
#: ``prepare_multispine_source_inputs_for_clone`` (pre-clone enrichment via
#: ``with_us_relationship_inputs``), before cloning completes. Keeping it in
#: its own pre-clone table keeps it out of QRF transfer without claiming it is
#: already complete on both spines at ``stage='assembled'``.
_POOL_PRE_CLONE_NATIVE_COMPLETE_OUTPUTS: Mapping[str, frozenset[str]] = {
    "person": frozenset({"is_unmarried_partner_of_household_head"}),
    # Native ACS counts (including GQ absences) never enter a transfer fit.
    "household": frozenset({"bedrooms"}),
}
_POOL_SIMULATION_PRESERVED_ENGINE_INPUTS: Mapping[
    tuple[str, str], tuple[str, str | None]
] = {
    ("person", "is_related_to_head_or_spouse"): ("assembled", None),
    # policyengine-us#9617 reads microunit's HEAD / SPOUSE / DEPENDENT roles
    # through this person Enum input (its default UNSPECIFIED falls back to
    # age ordering), so the build-time simulation projection keeps the roles
    # the published model will use (microcosm#1027).
    ("person", "tax_unit_role_input"): ("assembled", None),
    ("household", "puma"): (
        "assembled",
        "ephemeral_simulation_projection_engine_default_for_null",
    ),
    ("person", "ssi_reported"): (
        "transferred",
        "ephemeral_simulation_projection_engine_default_for_null",
    ),
    ("household", "state_fips"): ("assembled", None),
}

_SCF_WEALTH_DEFERRAL_REASON = (
    "The increment-2 pool input contract contains no SCF 2022 or SIPP 2023 "
    "financial-asset donor. The downstream fiscal-refresh SCF-wealth stage "
    "owns this required release input; the pool preserves an explicit null "
    "column until that donor-backed operator runs."
)
POOL_DEFERRED_TRANSFER_INPUTS: Mapping[str, Mapping[str, str]] = {
    column: {
        "entity": "person",
        "legacy_family": "model_required_numeric",
        "owner": "with_us_scf_wealth_inputs",
        "physical_dtype": "float64",
        "reason": _SCF_WEALTH_DEFERRAL_REASON,
    }
    for column in (
        "bank_account_assets",
        "bond_assets",
        "stock_assets",
    )
}
POOL_DEFERRED_TRANSFER_STATUS = "deferred_pending_source_donor"
"""Pool-stage-only deferrals for source inputs whose donors are out of scope.

These remain hard release requirements and remain in the legacy ACS transfer
declaration. The raw-only increment-2 pool has only its six pinned inputs, so
it cannot honestly manufacture the SCF/SIPP asset surface. It instead carries
typed all-null columns and a receipt; engine defaults may be used only on the
disposable SSI agreement view, whose default fills are separately receipted.
"""


def pool_transfer_target_families() -> TargetFamilies:
    """Return the fixed pool-only raw-preserving QRF transfer plan.

    The legacy declaration remains unchanged. This pool-local copy excludes
    only the explicitly receipted SCF/SIPP asset deferrals, then adds every
    persisted historical source-operator output that ACS does not map natively
    and the legacy plan does not already own. A target appears in exactly one
    family, so transfer provenance stays unambiguous. Formula-owned outputs are
    never transfer targets.

    The #581 agreement registry supplements this plan with the complete take-up
    inventory and formula-owned SSI. Take-up inputs not owned by QRF remain in
    the later seed stage, where sourced draws and disclosed engine defaults
    remain distinguishable in the receipt.
    """

    deferred = frozenset(POOL_DEFERRED_TRANSFER_INPUTS)
    plan: dict[str, dict[str, tuple[str, ...]]] = {
        entity: {
            family: tuple(column for column in columns if column not in deferred)
            for family, columns in families.items()
        }
        for entity, families in declared_acs_transfer_target_families().items()
    }
    declared = {
        column
        for families in plan.values()
        for columns in families.values()
        for column in columns
    }
    for operator_name in POOL_SOURCE_OPERATOR_ORDER:
        family = _SOURCE_OPERATOR_FAMILIES[operator_name]
        additions: dict[str, tuple[str, ...]] = {}
        for entity, columns in _POOL_SOURCE_OUTPUT_FAMILIES[family].items():
            excluded = (
                declared
                # Derived from the final total, never a second fit.
                | {"tax_exempt_disability_benefits"}
                | set(_POOL_NATIVE_COMPLETE_OUTPUTS.get(entity, ()))
                | set(_POOL_PRE_CLONE_NATIVE_COMPLETE_OUTPUTS.get(entity, ()))
                | set(_FORMULA_OWNED_SOURCE_OUTPUTS.get(entity, ()))
            )
            targets = tuple(sorted(set(columns) - excluded))
            if targets:
                additions[entity] = targets
                declared.update(targets)
        for entity, targets in additions.items():
            plan.setdefault(entity, {})[f"source_operator_{family}"] = targets
    return plan


def _partition_pool_transfer_target_families(
    target_families: TargetFamilies,
) -> tuple[TargetFamilies, TargetFamilies]:
    """Split the legacy transfer surface at its declared producer boundary.

    Targets emitted by a pre-clone source operator are eligible for the early
    cross-origin gap-fill. Every other target is produced only by the primary
    PUF pass or post-clone source completion and therefore belongs to the
    post-PUF transfer. The partition preserves the legacy entity, family, and
    target order so fit identities stay deterministic.
    """

    pre_clone_outputs = {
        (entity, column)
        for operator_name in POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER
        for entity, columns in _POOL_SOURCE_OUTPUT_FAMILIES[
            POOL_OPERATOR_CONTRACTS[operator_name].family
        ].items()
        for column in columns
    }
    early: dict[str, dict[str, tuple[str, ...]]] = {}
    late: dict[str, dict[str, tuple[str, ...]]] = {}
    for entity, families in target_families.items():
        for family, targets in families.items():
            early_targets = tuple(
                target for target in targets if (entity, target) in pre_clone_outputs
            )
            late_targets = tuple(
                target
                for target in targets
                if (entity, target) not in pre_clone_outputs
            )
            if early_targets:
                early.setdefault(entity, {})[family] = early_targets
            if late_targets:
                late.setdefault(entity, {})[family] = late_targets
    return early, late


def pool_pre_clone_gap_fill_target_families() -> TargetFamilies:
    """Return targets available after native pre-clone source preparation."""

    early, _late = _partition_pool_transfer_target_families(
        pool_transfer_target_families()
    )
    return early


def pool_post_puf_transfer_target_families() -> TargetFamilies:
    """Return targets first available after PUF and source completion."""

    _early, late = _partition_pool_transfer_target_families(
        pool_transfer_target_families()
    )
    return late


def _filter_target_families_by_outputs(
    target_families: TargetFamilies,
    outputs: set[tuple[str, str]],
) -> TargetFamilies:
    """Preserve declaration order while retaining targets with named producers."""

    filtered: dict[str, dict[str, tuple[str, ...]]] = {}
    for entity, families in target_families.items():
        for family, targets in families.items():
            produced = tuple(
                target for target in targets if (entity, target) in outputs
            )
            if produced:
                filtered.setdefault(entity, {})[family] = produced
    return filtered


def pool_post_puf_puf_producer_target_families() -> TargetFamilies:
    """Return late targets whose producer role is a live PUF clone."""

    puf_outputs = {
        (entity, target)
        for entity, targets in _POOL_SOURCE_OUTPUT_FAMILIES["primary_puf_qrf"].items()
        for target in targets
    }
    return _filter_target_families_by_outputs(
        pool_post_puf_transfer_target_families(),
        puf_outputs,
    )


def pool_post_puf_source_producer_target_families() -> TargetFamilies:
    """Return late targets whose producer role is an ASEC source clone."""

    source_outputs = {
        (entity, target)
        for operator_name in POOL_POST_CLONE_SOURCE_OPERATOR_ORDER
        for entity, targets in _POOL_SOURCE_OUTPUT_FAMILIES[
            POOL_OPERATOR_CONTRACTS[operator_name].family
        ].items()
        for target in targets
    }
    return _filter_target_families_by_outputs(
        pool_post_puf_transfer_target_families(),
        source_outputs,
    )


def _resolve_take_up_program_bindings(
    bindings: tuple[tuple[str, str, str], ...] | None,
) -> tuple[tuple[str, str, str], ...]:
    """Return ``(variable, entity, treatment)`` rows for static manifests."""

    if bindings is None:
        from microcosm.build.spec_engine.engine_abi import (
            active_take_up_manifest_program_bindings,
        )

        bindings = active_take_up_manifest_program_bindings()
    if bindings is None:
        return tuple(
            (program.variable, program.entity, program.populace_treatment)
            for program in load_take_up_contract().programs
            if program.engine_class != "model_simulated"
            and program.populace_treatment != "model_simulated"
        )
    filtered: list[tuple[str, str, str]] = []
    for index, binding in enumerate(bindings):
        if len(binding) != 3 or not all(
            isinstance(value, str) and value for value in binding
        ):
            raise ValueError(
                "Take-up manifest program binding must contain three non-empty "
                f"strings at index {index}."
            )
        if binding[2] == "model_simulated":
            continue
        filtered.append(binding)
    return tuple(filtered)


def pool_input_surface(
    *,
    take_up_program_bindings: tuple[tuple[str, str, str], ...] | None = None,
) -> tuple[PoolInputSurfaceEntry, ...]:
    """Return the complete registry-derived pool input/imputation surface.

    The surface includes transfer targets and their derived subsets, explicit deferred
    inputs, the production primary-QRF target order, and every checked-in
    take-up contract variable. Variables repeated across registries are merged
    by variable/entity and carry every provenance receipt. A variable assigned
    to conflicting entities fails closed.
    """

    entries: dict[tuple[str, str], PoolInputSurfaceEntry] = {}
    entity_by_variable: dict[str, str] = {}

    def register(
        variable: str,
        *,
        entity: str,
        family: str,
        provenance: str,
    ) -> None:
        previous_entity = entity_by_variable.setdefault(variable, entity)
        if previous_entity != entity:
            raise ValueError(
                f"Pool input {variable!r} has conflicting entities "
                f"{previous_entity!r} and {entity!r}."
            )
        key = (variable, entity)
        existing = entries.get(key)
        if existing is None:
            entries[key] = PoolInputSurfaceEntry(
                variable=variable,
                entity=entity,
                family=family,
                provenance=(provenance,),
            )
            return
        if provenance not in existing.provenance:
            entries[key] = PoolInputSurfaceEntry(
                variable=existing.variable,
                entity=existing.entity,
                family=existing.family,
                provenance=(*existing.provenance, provenance),
            )

    for entity, families in pool_transfer_target_families().items():
        for family, variables in families.items():
            for variable in variables:
                register(
                    variable,
                    entity=entity,
                    family=family,
                    provenance="pool_transfer_target_families",
                )

    register(
        "tax_exempt_disability_benefits",
        entity="person",
        family="source_operator_disability_benefits",
        provenance="derived_disability_subset",
    )
    for variable, declaration in POOL_DEFERRED_TRANSFER_INPUTS.items():
        register(
            variable,
            entity=declaration["entity"],
            family="deferred_asset",
            provenance="POOL_DEFERRED_TRANSFER_INPUTS",
        )

    primary_qrf_outputs = PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES["primary_puf_qrf"]
    # Keep the pool provenance label. Only the placed inputs reach the engine.
    for variable in (
        *PUF_TAX_DETAIL_PERSON_OUTPUTS,
        *PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    ):
        entities = sorted(
            entity
            for entity, variables in primary_qrf_outputs.items()
            if variable in variables
        )
        if not entities:
            raise ValueError(
                f"Primary QRF pool input {variable!r} has no declared entity."
            )
        if len(entities) != 1:
            raise ValueError(
                f"Primary QRF pool input {variable!r} has conflicting entities "
                f"{entities}."
            )
        register(
            variable,
            entity=entities[0],
            family="primary_puf_qrf_nontransfer",
            provenance="PRIMARY_QRF_TARGET_ORDER",
        )

    for variable, entity, populace_treatment in _resolve_take_up_program_bindings(
        take_up_program_bindings
    ):
        register(
            variable,
            entity=entity,
            family=f"take_up_{populace_treatment}",
            provenance="load_take_up_contract",
        )

    return tuple(
        sorted(entries.values(), key=lambda entry: (entry.variable, entry.entity))
    )


def pool_ssi_dependency_closure(
    metadata_index: PolicyEngineUSVariableMetadataIndex | None = None,
) -> VariableDependencyClosure:
    """Return SSI's static PE-US graph after checking the pinned identity."""

    index = (
        metadata_index
        if metadata_index is not None
        else PolicyEngineUSVariableMetadataIndex()
    )
    closure = index.variable_dependency_closure(POOL_SSI_DEPENDENCY_CONTRACT.root)
    observed = {
        "engine_version": closure.engine_version,
        "root": closure.root,
        "input_leaf_count": len(closure.input_leaves),
        "formula_node_count": len(closure.formula_nodes),
        "edge_count": len(closure.edges),
        "sha256": closure.sha256,
    }
    expected = {
        "engine_version": POOL_SSI_DEPENDENCY_CONTRACT.engine_version,
        "root": POOL_SSI_DEPENDENCY_CONTRACT.root,
        "input_leaf_count": POOL_SSI_DEPENDENCY_CONTRACT.input_leaf_count,
        "formula_node_count": POOL_SSI_DEPENDENCY_CONTRACT.formula_node_count,
        "edge_count": POOL_SSI_DEPENDENCY_CONTRACT.edge_count,
        "sha256": POOL_SSI_DEPENDENCY_CONTRACT.sha256,
    }
    if observed != expected:
        raise ValueError(
            "PolicyEngine-US SSI dependency closure drifted; refresh the "
            f"remaining-stage input audit. expected={expected}, observed={observed}."
        )
    return closure


def _pool_engine_input_projection(
    metadata_index: PolicyEngineUSVariableMetadataIndex,
    *,
    engine_version: str,
) -> tuple[tuple[str, str], ...]:
    """Return every installed engine input after checking its pinned digest."""

    projection = tuple(
        (metadata_index.variable_metadata(variable).entity, variable)
        for variable in metadata_index.variables()
    )
    payload = [
        {"entity": entity, "variable": variable} for entity, variable in projection
    ]
    digest = hashlib.sha256(
        json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    observed = {
        "engine_version": engine_version,
        "input_count": len(projection),
        "sha256": digest,
    }
    expected = {
        "engine_version": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.engine_version,
        "input_count": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.input_count,
        "sha256": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.sha256,
    }
    if observed != expected:
        raise ValueError(
            "PolicyEngine-US simulation input projection drifted; refresh the "
            f"remaining-stage input audit. expected={expected}, observed={observed}."
        )
    return projection


def pool_engine_input_projection_receipt(
    engine: _PoolRulesEngine | None = None,
) -> dict[str, object]:
    """Validate defaults, keeping required source observations without a default."""

    rules_engine = engine
    if rules_engine is None:
        from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

        rules_engine = PolicyEngineUSEngine()
    variables = list(rules_engine.variables())
    defaults = dict(rules_engine.default_values(variables))
    required_source_inputs = set(US_SPM_INDEPENDENCE_ROLE_OUTPUT_COLUMNS)
    missing_defaults = sorted(set(variables) - set(defaults) - required_source_inputs)
    extra_defaults = sorted(set(defaults) - set(variables))
    defaulted_sources = sorted(required_source_inputs & set(defaults))
    missing_sources = sorted(required_source_inputs - set(variables))
    if missing_defaults or extra_defaults or defaulted_sources or missing_sources:
        raise ValueError(
            "PolicyEngine-US simulation input default surface is not exact; "
            f"missing={missing_defaults}, extra={extra_defaults}, "
            f"defaulted_sources={defaulted_sources}, missing_sources={missing_sources}."
        )
    rows = [
        {
            "entity": rules_engine.variable_metadata(variable).entity,
            "variable": variable,
            **(
                {"source_required": True}
                if variable in required_source_inputs
                else {"default": defaults[variable]}
            ),
        }
        for variable in variables
    ]
    defaults_sha256 = hashlib.sha256(
        json.dumps(
            rows,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    observed = {
        "engine_version": version("policyengine-us"),
        "input_count": len(variables),
        "default_count": len(defaults),
        "defaults_sha256": defaults_sha256,
    }
    expected = {
        "engine_version": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.engine_version,
        "input_count": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.input_count,
        "default_count": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.default_count,
        "defaults_sha256": (POOL_ENGINE_INPUT_PROJECTION_CONTRACT.defaults_sha256),
    }
    if observed != expected:
        raise ValueError(
            "PolicyEngine-US simulation input defaults drifted; refresh the "
            f"remaining-stage input audit. expected={expected}, observed={observed}."
        )
    return observed


@lru_cache(maxsize=8)
def pool_remaining_stage_input_manifest(
    metadata_index: PolicyEngineUSVariableMetadataIndex | None = None,
    *,
    take_up_program_bindings: tuple[tuple[str, str, str], ...] | None = None,
) -> tuple[PoolRemainingStageInput, ...]:
    """Enumerate and statically provision every remaining-stage data read.

    The manifest starts at a validated ``transferred`` checkpoint and covers
    tail preparation, both derive kernels, all seventeen seed-program branches,
    and the terminal SSI simulation.  Simulation leaves come from the pinned
    source-index graph rather than a handwritten dependency list.
    """

    entries: dict[
        tuple[str, str, str, str],
        PoolRemainingStageInput,
    ] = {}

    def register(
        stage: str,
        consumer: str,
        entity: str,
        variable: str,
        *,
        execution_scope: str,
        provision: str,
        available_by: str,
        fallback: str | None = None,
    ) -> None:
        entry = PoolRemainingStageInput(
            stage=stage,
            consumer=consumer,
            entity=entity,
            variable=variable,
            execution_scope=execution_scope,
            provision=provision,
            available_by=available_by,
            fallback=fallback,
        )
        key = (stage, consumer, entity, variable)
        previous = entries.setdefault(key, entry)
        if previous != entry:
            raise ValueError(
                "Remaining-stage input has conflicting provisions: "
                f"{previous!r} versus {entry!r}."
            )

    program_bindings = _resolve_take_up_program_bindings(take_up_program_bindings)
    surface = {
        entry.variable: entry
        for entry in pool_input_surface(take_up_program_bindings=program_bindings)
    }

    def surface_provision(variable: str) -> str:
        declaration = surface.get(variable)
        if declaration is None:
            raise ValueError(
                f"Remaining-stage input {variable!r} has no pool input producer."
            )
        return f"pool_input_surface:{declaration.family}"

    # The stacked tail step reads only clone provenance and the optional memo
    # leaf that it deliberately clears before deterministic re-derivation.
    register(
        "derive",
        "prepare_stacked_tail_derivation",
        "person",
        support_clone_index_column("person"),
        execution_scope="whole_pool",
        provision="assembly_support_provenance",
        available_by="assembled",
    )
    register(
        "derive",
        "prepare_stacked_tail_derivation",
        "person",
        "schedule_d_capital_gain_distributions",
        execution_scope="clone_2",
        provision="optional_existing_derived_leaf",
        available_by="transferred",
        fallback="absent_or_cleared_then_schedule_d_derived",
    )

    for variable in (
        "long_term_capital_gains_before_response",
        "non_sch_d_capital_gains",
    ):
        register(
            "derive",
            "_complete_schedule_d_input",
            "person",
            variable,
            execution_scope="whole_pool",
            provision=surface_provision(variable),
            available_by="transferred",
        )
    for entity, variable, provision in (
        ("person", "person_tax_unit_id", "frame_membership"),
        ("tax_unit", "tax_unit_id", "frame_entity_id"),
    ):
        register(
            "derive",
            "_complete_schedule_d_input",
            entity,
            variable,
            execution_scope="whole_pool",
            provision=provision,
            available_by="assembled",
        )
    register(
        "derive",
        "_complete_schedule_d_input",
        "person",
        "schedule_d_capital_gain_distributions",
        execution_scope="whole_pool",
        provision="optional_transferred_or_schedule_d_derived",
        available_by="transferred",
        fallback="derive_from_finite_transferred_parents",
    )

    for variable in US_QBI_RECONCILED_PERSON_COLUMNS:
        register(
            "derive",
            "with_us_qbi_input_reconciliation",
            "person",
            variable,
            execution_scope="whole_pool",
            provision=surface_provision(variable),
            available_by="transferred",
        )
    for variable in (
        "partnership_income",
        "s_corp_income",
        "estate_income",
        "non_qualified_dividend_income",
    ):
        register(
            "derive",
            "with_us_qbi_input_reconciliation",
            "person",
            variable,
            execution_scope="whole_pool",
            provision=surface_provision(variable),
            available_by="transferred",
        )
    for variable, provision in (
        ("age", "assembled_native_person_input"),
        ("SEMP", "assembled_raw_acs_source_authority"),
        ("person_tax_unit_id", "frame_membership"),
        (support_clone_index_column("person"), "assembly_support_provenance"),
    ):
        register(
            "derive",
            "with_us_qbi_input_reconciliation",
            "person",
            variable,
            execution_scope="whole_pool",
            provision=provision,
            available_by="assembled",
        )
    universe_owner_inputs = ACS_PUMS_EARNINGS_UNIVERSE_PERSON_INPUTS
    for variable in set(universe_owner_inputs) - {
        "age",
        "person_tax_unit_id",
        support_clone_index_column("person"),
        support_source_id_column("person"),
    }:
        register(
            "derive",
            "with_us_qbi_input_reconciliation",
            "person",
            variable,
            execution_scope="whole_pool",
            provision=universe_owner_inputs[variable],
            available_by="assembled",
        )
    register(
        "derive",
        "with_us_qbi_input_reconciliation",
        "person",
        support_source_id_column("person"),
        execution_scope="whole_pool",
        provision="assembly_support_source_identity",
        available_by="assembled",
        fallback="person_id_for_unstacked_lineage_digest",
    )
    register(
        "derive",
        "with_us_qbi_input_reconciliation",
        "person",
        "person_id",
        execution_scope="whole_pool",
        provision="frame_entity_id",
        available_by="assembled",
    )

    transfer_owned = {
        variable
        for families in pool_transfer_target_families().values()
        for variables in families.values()
        for variable in variables
    }
    for variable, entity, populace_treatment in program_bindings:
        if populace_treatment == "seed":
            provision = "administrative_seed_or_preserved_input"
            fallback = "sourced_seed_when_input_is_missing"
        elif variable in transfer_owned:
            provision = "transferred_or_preserved_input"
            fallback = None
        else:
            provision = "preserved_input_or_disclosed_engine_default"
            fallback = "checked_take_up_contract_engine_default"
        register(
            "seed",
            "seed_multispine_pool_inputs",
            entity,
            variable,
            execution_scope="whole_pool",
            provision=provision,
            available_by=("transferred" if variable in transfer_owned else "seeded"),
            fallback=fallback,
        )

    # Stable Bernoulli draws consume these structural columns and resolved
    # weights.  The source-identity triplet is optional as a unit: support or
    # entity identity remains the declared deterministic fallback.
    for entity in (
        "person",
        "household",
        "tax_unit",
        "spm_unit",
        "family",
        "marital_unit",
    ):
        register(
            "seed",
            "with_us_take_up_inputs",
            entity,
            support_source_id_column(entity),
            execution_scope="whole_pool",
            provision="assembly_support_source_identity",
            available_by="assembled",
        )
    for entity in ("tax_unit", "spm_unit"):
        register(
            "seed",
            "with_us_take_up_inputs",
            entity,
            f"{entity}_id",
            execution_scope="whole_pool",
            provision="frame_entity_id",
            available_by="assembled",
        )
        register(
            "seed",
            "with_us_take_up_inputs",
            "person",
            f"person_{entity}_id",
            execution_scope="whole_pool",
            provision="frame_membership",
            available_by="assembled",
        )
        register(
            "seed",
            "with_us_take_up_inputs",
            entity,
            "<resolved_weight>",
            execution_scope="whole_pool",
            provision="frame_resolve_weights_from_household_weight",
            available_by="assembled",
        )
    for variable in ("source_year", "source_household_id", "source_person_id"):
        register(
            "seed",
            "with_us_take_up_inputs",
            "person",
            variable,
            execution_scope="whole_pool",
            provision="optional_assembled_source_identity",
            available_by="assembled",
            fallback="support_source_id_then_entity_id",
        )
    register(
        "seed",
        "with_us_take_up_inputs",
        "person",
        "age",
        execution_scope="whole_pool",
        provision="assembled_native_person_input",
        available_by="assembled",
    )

    resolved_metadata_index = (
        metadata_index
        if metadata_index is not None
        else PolicyEngineUSVariableMetadataIndex()
    )
    closure = pool_ssi_dependency_closure(resolved_metadata_index)
    take_up_variables = {variable for variable, _entity, _treatment in program_bindings}
    actual_surface_provenance = {
        "pool_transfer_target_families",
        "PRIMARY_QRF_TARGET_ORDER",
    }
    ssi_provisions: dict[str, int] = {}
    for variable in closure.input_leaves:
        metadata = resolved_metadata_index.variable_metadata(variable)
        declaration = surface.get(variable)
        if variable in POOL_DEFERRED_TRANSFER_INPUTS:
            provision = "declared_deferred_null_input"
            available_by = "transferred"
            fallback = "ephemeral_simulation_projection_engine_default"
        elif variable == "age":
            provision = "assembled_native_person_input"
            available_by = "assembled"
            fallback = None
        elif variable in take_up_variables:
            provision = "seed_stage_program_contract"
            available_by = "seeded"
            fallback = "seed_receipted_value_or_disclosed_engine_default"
        elif declaration is not None and actual_surface_provenance.intersection(
            declaration.provenance
        ):
            provision = "materialized_pool_input_surface"
            available_by = "transferred"
            fallback = None
        else:
            provision = "declared_absent_engine_input"
            available_by = "simulate"
            fallback = "policyengine_default_for_absent_input"
        ssi_provisions[provision] = ssi_provisions.get(provision, 0) + 1
        register(
            "simulate",
            "ssi_static_dependency_closure",
            metadata.entity,
            variable,
            execution_scope="whole_pool",
            provision=provision,
            available_by=available_by,
            fallback=fallback,
        )

    if ssi_provisions != dict(POOL_SSI_INPUT_PROVISION_COUNTS):
        raise ValueError(
            "SSI input-leaf provisioning drifted; "
            f"expected={dict(POOL_SSI_INPUT_PROVISION_COUNTS)}, "
            f"observed={ssi_provisions}."
        )

    for group in US_SCHEMA.group_entities:
        register(
            "simulate",
            "PolicyEngineUSEngine.materialize",
            group,
            US_SCHEMA.entity_id_column(group),
            execution_scope="whole_pool",
            provision="frame_entity_id",
            available_by="assembled",
        )
        register(
            "simulate",
            "PolicyEngineUSEngine.materialize",
            "person",
            US_SCHEMA.membership_column(group),
            execution_scope="whole_pool",
            provision="frame_membership",
            available_by="assembled",
        )
    register(
        "simulate",
        "PolicyEngineUSEngine.materialize",
        "person",
        US_SCHEMA.person_id_column,
        execution_scope="whole_pool",
        provision="frame_entity_id",
        available_by="assembled",
    )
    register(
        "simulate",
        "PolicyEngineUSEngine.materialize",
        "household",
        "<resolved_weight>",
        execution_scope="whole_pool",
        provision="frame_household_weight",
        available_by="assembled",
    )
    engine_structural_inputs = {
        (group, US_SCHEMA.entity_id_column(group)) for group in US_SCHEMA.group_entities
    } | {
        ("person", US_SCHEMA.membership_column(group))
        for group in US_SCHEMA.group_entities
    }
    native_engine_inputs = {
        (entity, variable)
        for entity, variables in _POOL_NATIVE_COMPLETE_OUTPUTS.items()
        for variable in variables
    }
    pre_clone_native_engine_inputs = {
        (entity, variable)
        for entity, variables in _POOL_PRE_CLONE_NATIVE_COMPLETE_OUTPUTS.items()
        for variable in variables
    }
    projection_provisions: dict[str, int] = {}
    for entity, variable in _pool_engine_input_projection(
        resolved_metadata_index,
        engine_version=closure.engine_version,
    ):
        fallback: str | None = (
            "ephemeral_simulation_projection_engine_default_if_present_null"
        )
        if variable in US_SPM_INDEPENDENCE_ROLE_OUTPUT_COLUMNS:
            provision = "unprovisioned_source_input"
            available_by = "release"
            fallback = "refuse_null_if_present_no_default"
        elif variable in POOL_DEFERRED_TRANSFER_INPUTS:
            provision = "declared_deferred_null_input"
            available_by = "transferred"
            fallback = "ephemeral_simulation_projection_engine_default"
        elif variable in take_up_variables:
            provision = "seed_stage_program_contract"
            available_by = "seeded"
        elif variable in surface:
            provision = "materialized_pool_input_surface"
            available_by = "transferred"
        elif (entity, variable) in native_engine_inputs:
            provision = "assembled_native_engine_input"
            available_by = "assembled"
        elif (entity, variable) in pre_clone_native_engine_inputs:
            provision = "pre_clone_source_and_acs_native_engine_input"
            available_by = "pre_clone_enriched"
        elif (entity, variable) in engine_structural_inputs:
            provision = "frame_structural_engine_input"
            available_by = "assembled"
        elif (entity, variable) in _POOL_SIMULATION_PRESERVED_ENGINE_INPUTS:
            provision = "preserved_stacked_engine_input"
            available_by, preserved_fallback = _POOL_SIMULATION_PRESERVED_ENGINE_INPUTS[
                (entity, variable)
            ]
            if preserved_fallback is not None:
                fallback = preserved_fallback
        elif variable == "schedule_d_capital_gain_distributions":
            provision = "derived_schedule_d_input"
            available_by = "derived"
        else:
            provision = "declared_absent_engine_input"
            available_by = "simulate"
            fallback = "policyengine_default_if_absent"
        projection_provisions[provision] = projection_provisions.get(provision, 0) + 1
        register(
            "simulate",
            "_simulation_projection",
            entity,
            variable,
            execution_scope="disposable_simulation_copy",
            provision=provision,
            available_by=available_by,
            fallback=fallback,
        )

    if projection_provisions != dict(POOL_PROJECTION_INPUT_PROVISION_COUNTS):
        raise ValueError(
            "Simulation input-projection provisioning drifted; "
            f"expected={dict(POOL_PROJECTION_INPUT_PROVISION_COUNTS)}, "
            f"observed={projection_provisions}."
        )

    return tuple(sorted(entries.values()))


def pool_remaining_stage_input_manifest_receipt(
    metadata_index: PolicyEngineUSVariableMetadataIndex | None = None,
    *,
    take_up_program_bindings: tuple[tuple[str, str, str], ...] | None = None,
) -> dict[str, object]:
    """Return a content identity for the exhaustive post-transfer manifest."""

    manifest = pool_remaining_stage_input_manifest(
        metadata_index,
        take_up_program_bindings=take_up_program_bindings,
    )
    rows = [
        {
            "stage": entry.stage,
            "consumer": entry.consumer,
            "entity": entry.entity,
            "variable": entry.variable,
            "execution_scope": entry.execution_scope,
            "provision": entry.provision,
            "available_by": entry.available_by,
            "fallback": entry.fallback,
        }
        for entry in manifest
    ]
    manifest_sha256 = hashlib.sha256(
        json.dumps(
            rows,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if manifest_sha256 != POOL_REMAINING_STAGE_INPUT_MANIFEST_SHA256:
        raise ValueError(
            "Remaining-stage input manifest drifted; refresh its static audit. "
            f"expected={POOL_REMAINING_STAGE_INPUT_MANIFEST_SHA256}, "
            f"observed={manifest_sha256}."
        )
    stage_counts = {
        stage: sum(entry.stage == stage for entry in manifest)
        for stage in ("derive", "seed", "simulate")
    }
    consumer_names = sorted({entry.consumer for entry in manifest})
    consumer_counts = {
        consumer: sum(entry.consumer == consumer for entry in manifest)
        for consumer in consumer_names
    }
    receipt: dict[str, object] = {
        "schema_version": 1,
        "entry_count": len(manifest),
        "stage_counts": stage_counts,
        "consumer_counts": consumer_counts,
        "ssi_dependency_contract": {
            "engine_version": POOL_SSI_DEPENDENCY_CONTRACT.engine_version,
            "root": POOL_SSI_DEPENDENCY_CONTRACT.root,
            "input_leaf_count": POOL_SSI_DEPENDENCY_CONTRACT.input_leaf_count,
            "formula_node_count": POOL_SSI_DEPENDENCY_CONTRACT.formula_node_count,
            "edge_count": POOL_SSI_DEPENDENCY_CONTRACT.edge_count,
            "sha256": POOL_SSI_DEPENDENCY_CONTRACT.sha256,
        },
        "engine_input_projection_contract": {
            "engine_version": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.engine_version,
            "input_count": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.input_count,
            "default_count": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.default_count,
            "sha256": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.sha256,
            "defaults_sha256": (POOL_ENGINE_INPUT_PROJECTION_CONTRACT.defaults_sha256),
        },
        "manifest_sha256": manifest_sha256,
    }
    receipt["sha256"] = hashlib.sha256(
        json.dumps(
            receipt,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    return receipt


@fragmentation_warnings_silenced()
def materialize_pool_deferred_transfer_inputs(frame: Frame) -> PoolStageOutput:
    """Represent pool-local source deferrals as typed, all-null input columns.

    A pre-existing column means the deferred owner has gained a real producer;
    fail closed rather than leaving a stale exclusion in the transfer plan.
    """

    if not isinstance(frame, Frame):
        raise TypeError(
            "Pool deferred-input materialization requires a Frame, got "
            f"{type(frame).__name__}."
        )
    tables = {
        entity: copy_for_pandas_writes(frame.table(entity)) for entity in frame.entities
    }
    receipts: dict[str, dict[str, object]] = {}
    for column, declaration in POOL_DEFERRED_TRANSFER_INPUTS.items():
        entity = declaration["entity"]
        if entity not in tables:
            raise ValueError(
                f"Pool deferred input {column!r} names missing entity {entity!r}."
            )
        if column in tables[entity]:
            raise ValueError(
                f"Pool deferred input {entity}.{column} already exists; retire "
                "the stale deferral and register its real producer."
            )
        tables[entity][column] = pd.Series(
            np.nan,
            index=tables[entity].index,
            dtype=declaration["physical_dtype"],
        )
        receipts[column] = {
            **declaration,
            "status": POOL_DEFERRED_TRANSFER_STATUS,
            "rows": int(len(tables[entity])),
            "null_rows": int(len(tables[entity])),
        }
    result = frame.replace_tables(**tables)
    return PoolStageOutput(result, {"inputs": receipts})


POOL_SPINE_AGREEMENT_REGISTRY = default_spine_agreement_registry(
    pool_transfer_target_families()
)
"""Immutable pool charter: transfers, derived leaves, take-up, and SSI."""


def prepare_multispine_puf_predictors(frame: Frame) -> PoolStageOutput:
    """Derive CPS-carried primary-QRF predictors after assembly, before cloning.

    ``PERIDNUM`` is raw CPS evidence and is absent from the harmonized ACS
    source. Only rows carrying that raw evidence enter the historical
    derivation. Explicit output families are merged back by structural entity
    ID, leaving unavailable peer-spine cells nullable and preserving native
    non-null cells.
    """

    return _run_source_operator_chain(
        frame,
        phase=_PRE_CLONE_PHASE,
        operator_names=("derive_us_cps_carried_inputs",),
        operators={
            "derive_us_cps_carried_inputs": derive_us_cps_carried_inputs,
        },
    )


def prepare_multispine_source_inputs_for_clone(
    frame: Frame,
    *,
    acs_rent_donor: pd.DataFrame,
    acs_bedroom_donor: pd.DataFrame | None = None,
    hours_worked_check: Callable[[Frame], GateResult],
    enforcing: bool = True,
) -> PoolStageOutput:
    """Prepare source-derived values whose grain would be corrupted by cloning.

    This is the source-blind preparation subphase of the coarse ``clone``
    stage. It runs only after assembly and on a CPS-evidence projection with
    support-role metadata removed. Physical cloning then copies the outputs,
    including the transient prior-year wage target needed by the later PUF QRF.

    ``hours_worked_check`` grades the hours-worked operator's output before
    the next operator runs: the pool tool (``tools/build_us_multispine_pool.py``)
    passes its ``_pool_hours_worked_check``, which runs the pool's
    ``pool.hours_worked`` stage. ``enforcing`` says whether the pool's check
    run enforces its checks. When it does, a failed verdict stops the
    preparation; under ``--checks report`` it goes on. Either way the verdict
    goes into the operator's receipt.
    """

    hours_worked_inputs = _gated_us_hours_worked_operator(
        hours_worked_check, enforcing=enforcing
    )

    def housing_inputs(current: Frame) -> Frame | PoolStageOutput:
        housed = with_us_housing_inputs(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            acs_rent_donor=acs_rent_donor,
        )
        if acs_bedroom_donor is None:
            return housed
        eligible = _pool_bedroom_household_mask(housed)
        prepared = with_cps_bedrooms(
            housed,
            acs_bedroom_donor,
            seed=POOL_RANDOM_SEED,
            household_mask=eligible,
        )
        if "bedrooms" not in prepared.table("household"):
            # An empty eligible cohort is a no-op, but the output merge still
            # needs a declared nullable column for the excluded households.
            prepared = prepared.with_columns("household", bedrooms=np.nan)
        return PoolStageOutput(
            prepared,
            {"bedrooms": _pool_bedroom_diagnostics(housed, prepared, eligible)},
        )

    operators: Mapping[str, SourceFrameOperator] = {
        "derive_us_cps_carried_inputs": derive_us_cps_carried_inputs,
        "with_us_hours_worked_inputs": hours_worked_inputs,
        "with_us_prior_year_income_inputs": lambda current: (
            with_us_prior_year_income_inputs(
                current,
                seed=POOL_RANDOM_SEED,
                time_period=POOL_TIME_PERIOD,
            )
        ),
        "with_us_relationship_inputs": lambda current: with_us_relationship_inputs(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
        ),
        "with_us_housing_inputs": housing_inputs,
        "with_us_eligibility_inputs": lambda current: with_us_eligibility_inputs(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
        ),
    }
    return _run_source_operator_chain(
        frame,
        phase=_PRE_CLONE_PHASE,
        operator_names=POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER,
        operators=operators,
        output_families=(
            PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES
            if acs_bedroom_donor is None
            else _POOL_SOURCE_OUTPUT_FAMILIES
        ),
    )


def _pool_bedroom_household_mask(frame: Frame) -> np.ndarray:
    """Limit the new draw to observed housing/classifier inputs on CPS rows.

    The source chain has already projected nonblank CPS evidence and run the
    existing housing operator. Incomplete demographic/tenure records do not
    enter either the bedroom fit recipients or their rent-rank denominator.
    Missing rent is supported by the classifier; malformed rent still fails
    in its existing numerical validator.
    """
    household = frame.table("household")
    person = frame.table("person")
    ids = household["household_id"]
    state = pd.to_numeric(household["state_fips"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    age = pd.to_numeric(person["age"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    member_observed = (
        pd.Series(
            np.isfinite(age)
            & (age >= 0)
            & person["is_household_head"].isin([True, False]),
            index=person.index,
        )
        .groupby(person["person_household_id"])
        .all()
    )
    heads = (
        person["is_household_head"]
        .eq(True)
        .groupby(person["person_household_id"])
        .sum()
    )
    weights = frame.weights_for("household").values
    eligible = (
        household["tenure_type"].isin(_HOUSEHOLD_TENURE_CODES).to_numpy()
        & np.isfinite(state)
        & (state >= 1)
        & (state == np.floor(state))
        & member_observed.reindex(ids, fill_value=False).to_numpy(dtype=bool)
        & heads.reindex(ids, fill_value=0).eq(1).to_numpy()
        & np.isfinite(weights)
        & (weights >= 0)
    )
    if "TYPEHUGQ" in household:
        eligible &= (
            household["TYPEHUGQ"].isna() | household["TYPEHUGQ"].eq(1)
        ).to_numpy(dtype=bool)
    return eligible


def _pool_bedroom_diagnostics(
    before: Frame, after: Frame, eligible: np.ndarray
) -> dict[str, object]:
    """Pool-local completeness/support receipt, separate from the rent gate."""
    original = before.table("household")
    output = after.table("household").set_index("household_id")
    if "bedrooms" not in output:
        raise ValueError("Pool bedroom callback did not emit household.bedrooms.")
    values = pd.to_numeric(
        output["bedrooms"].reindex(original["household_id"]), errors="coerce"
    ).to_numpy(dtype=float, na_value=np.nan)
    measured = values[eligible]
    complete = np.isfinite(measured)
    valid = (
        complete & (measured >= 0) & (measured <= 99) & (measured == np.floor(measured))
    )
    if not valid.all():
        raise ValueError("Pool bedrooms must be complete integer counts from 0 to 99.")
    was_missing = (
        original["bedrooms"].isna().to_numpy()
        if "bedrooms" in original
        else np.ones(len(original), dtype=bool)
    )
    return {
        "eligible_households": int(eligible.sum()),
        "excluded_households": int((~eligible).sum()),
        "drawn_households": int((eligible & was_missing).sum()),
        "complete_households": int(complete.sum()),
        "observed_support": sorted(set(measured.astype(int).tolist())),
        "passed": True,
    }


def _gated_us_hours_worked_operator(
    hours_worked_check: Callable[[Frame], GateResult],
    *,
    enforcing: bool = True,
) -> SourceFrameOperator:
    """The pre-clone hours-worked operator: run the shared hours kernel,
    grade its output with ``hours_worked_check``, then keep only pool-owned
    input leaves. A failed verdict stops it only when ``enforcing``."""

    def gated_us_hours_worked_inputs(frame: Frame) -> PoolStageOutput:
        produced = with_us_hours_worked_inputs(
            frame,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
        )
        # The pool's hours-worked stage (microcosm#1585 item 11): on a run
        # that enforces, a failure stops the build here. The pool tool's check
        # raises when it fails; one that returns a failure stops it too. A
        # --checks report run goes on, and the receipt records the failure.
        gate = hours_worked_check(produced)
        if not gate.passed and enforcing:
            raise ValueError(
                "Pool pre-clone hours-worked signal gate failed:\n  "
                + "\n  ".join(gate.failures)
            )
        pool_surface, removed = _drop_source_output_columns(
            produced,
            {"person": US_HOURS_WORKED_POOL_EXCLUDED_COLUMNS},
        )
        return PoolStageOutput(
            pool_surface,
            {
                "hours_worked_signal_gate": {
                    "name": gate.name,
                    "passed": gate.passed,
                    "failures": list(gate.failures),
                    "details": dict(gate.details),
                },
                "pool_excluded_outputs_removed": removed,
            },
        )

    return gated_us_hours_worked_inputs


def complete_multispine_source_inputs(
    frame: Frame,
) -> PoolStageOutput:
    """Run the legacy post-clone source chain through the narrow public API.

    This compatibility entrypoint retains the historical source-only order for
    callers whose late inputs are already complete. Production late-stage
    orchestration invokes :func:`run_multispine_post_clone_source_operator`
    according to the declared producer DAG, then calls
    :func:`finalize_multispine_source_inputs` once all sixteen receipts exist.
    """

    current = frame
    operator_receipts: dict[str, Mapping[str, object]] = {}
    for operator_name in POOL_POST_CLONE_SOURCE_OPERATOR_ORDER:
        completed = run_multispine_post_clone_source_operator(
            current,
            operator_name,
        )
        current = completed.frame
        operator_receipts[operator_name] = completed.receipt
    return finalize_multispine_source_inputs(
        current,
        operator_receipts=operator_receipts,
    )


def _post_clone_source_operators() -> Mapping[str, SourceFrameOperator]:
    """Return the fixed-seed, fixed-period post-clone kernel mapping."""

    operators: Mapping[str, SourceFrameOperator] = {
        "with_us_prior_year_income_inputs": lambda current: (
            with_us_prior_year_income_inputs(
                current,
                seed=POOL_RANDOM_SEED,
                time_period=POOL_TIME_PERIOD,
            )
        ),
        "with_us_medicare_take_up_input": lambda current: (
            with_us_medicare_take_up_input(
                current,
                seed=POOL_RANDOM_SEED,
                time_period=POOL_TIME_PERIOD,
            )
        ),
        "with_us_pregnancy_inputs": lambda current: with_us_pregnancy_inputs(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
        ),
        "with_us_wic_claim_input": lambda current: with_us_wic_claim_input(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
        ),
        "impute_us_housing_assistance_to_puf_support": lambda current: (
            impute_us_housing_assistance_to_puf_support(
                current,
                seed=POOL_RANDOM_SEED,
                n_estimators=POOL_HOUSING_ASSISTANCE_N_ESTIMATORS,
                max_train_samples=POOL_HOUSING_ASSISTANCE_MAX_TRAIN_SAMPLES,
            )
        ),
        "with_us_child_support_inputs": lambda current: with_us_child_support_inputs(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            allow_existing_without_source=(POOL_SOURCE_ALLOW_EXISTING_WITHOUT_SOURCE),
        ),
        "with_us_disability_benefits": lambda current: with_us_disability_benefits(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            allow_existing_without_source=(POOL_SOURCE_ALLOW_EXISTING_WITHOUT_SOURCE),
        ),
        "with_us_workers_compensation": lambda current: with_us_workers_compensation(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            allow_existing_without_source=(POOL_SOURCE_ALLOW_EXISTING_WITHOUT_SOURCE),
        ),
        "with_us_weeks_unemployed": lambda current: with_us_weeks_unemployed(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            asec_2023_source=None,
        ),
        "with_us_childcare_inputs": lambda current: with_us_childcare_inputs(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            allow_existing_without_source=(POOL_SOURCE_ALLOW_EXISTING_WITHOUT_SOURCE),
        ),
        "with_us_adult_care_inputs": lambda current: with_us_adult_care_inputs(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            allow_existing_without_source=(POOL_SOURCE_ALLOW_EXISTING_WITHOUT_SOURCE),
        ),
        "with_us_energy_subsidy_input": lambda current: with_us_energy_subsidy_input(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            allow_existing_without_source=(POOL_SOURCE_ALLOW_EXISTING_WITHOUT_SOURCE),
        ),
        "with_us_retirement_contribution_inputs": lambda current: (
            with_us_retirement_contribution_inputs(
                current,
                seed=POOL_RANDOM_SEED,
                time_period=POOL_TIME_PERIOD,
            )
        ),
        "with_us_retirement_distribution_inputs": lambda current: (
            with_us_retirement_distribution_inputs(
                current,
                seed=POOL_RANDOM_SEED,
                time_period=POOL_TIME_PERIOD,
                force_puf_imputation=True,
            )
        ),
        "with_us_immigration_inputs": lambda current, *, person_weight_scale=1.0: (
            with_us_immigration_inputs(
                current,
                seed=POOL_RANDOM_SEED,
                time_period=POOL_TIME_PERIOD,
                person_weight_scale=person_weight_scale,
                feeds_acs_transfer=True,
            )
        ),
        "with_us_education_inputs": lambda current: with_us_education_inputs(
            current,
            seed=POOL_RANDOM_SEED,
            time_period=POOL_TIME_PERIOD,
            asec_education_source=None,
        ),
    }
    return operators


def run_multispine_post_clone_source_operator(
    frame: Frame,
    operator_name: str,
) -> PoolStageOutput:
    """Run exactly one declared post-clone source producer.

    Separating kernel execution from orchestration lets the late-stage DAG
    interleave source producers with the transfer groups that fill their
    declared inputs. The existing phase, projection, structure, and output
    ownership checks remain centralized in the guarded source runner.
    """

    operators = _post_clone_source_operators()
    if operator_name not in POOL_POST_CLONE_SOURCE_OPERATOR_ORDER:
        raise ValueError(
            f"{operator_name!r} is not a declared post-clone source operator; "
            f"expected one of {POOL_POST_CLONE_SOURCE_OPERATOR_ORDER}."
        )
    if set(operators) != set(POOL_POST_CLONE_SOURCE_OPERATOR_ORDER):
        raise RuntimeError(
            "Post-clone source operator mapping drifted from its declaration; "
            f"missing={sorted(set(POOL_POST_CLONE_SOURCE_OPERATOR_ORDER) - set(operators))}, "
            f"unexpected={sorted(set(operators) - set(POOL_POST_CLONE_SOURCE_OPERATOR_ORDER))}."
        )
    return _run_source_operator_chain(
        frame,
        phase=_POST_CLONE_PHASE,
        operator_names=(operator_name,),
        operators={operator_name: operators[operator_name]},
    )


def finalize_multispine_source_inputs(
    frame: Frame,
    *,
    operator_receipts: Mapping[str, Mapping[str, object]],
) -> PoolStageOutput:
    """Validate complete source execution and finalize its persisted surface.

    ``operator_receipts`` must map each of the sixteen declared post-clone
    source producers to its single-operator receipt. Mapping insertion order is
    retained as the actual execution order, which may be interleaved with
    transfer producers by the late-stage DAG. Formula-owned outputs are rejected
    before the three explicitly deferred SCF inputs are materialized exactly
    once.
    """

    if not isinstance(operator_receipts, Mapping):
        raise TypeError("Post-clone source operator receipts must be a mapping.")
    receipt_items = tuple(operator_receipts.items())
    normalized: list[dict[str, object]] = []
    operator_order: list[str] = []
    evidence_receipts: list[object] = []
    for receipt_index, (receipt_operator, receipt) in enumerate(receipt_items):
        if not isinstance(receipt_operator, str):
            raise TypeError(
                "Post-clone source operator receipt keys must be strings; "
                f"receipt {receipt_index} is keyed by "
                f"{type(receipt_operator).__name__}."
            )
        if not isinstance(receipt, Mapping):
            raise TypeError(
                "Post-clone source operator receipts must be mappings; "
                f"receipt {receipt_index} is {type(receipt).__name__}."
            )
        declared_order = receipt.get("operator_order")
        if (
            receipt.get("phase") != _POST_CLONE_PHASE
            or not isinstance(declared_order, (list, tuple))
            or len(declared_order) != 1
            or not isinstance(declared_order[0], str)
        ):
            raise ValueError(
                "Each post-clone source receipt must declare phase "
                f"{_POST_CLONE_PHASE!r} and exactly one operator; receipt "
                f"{receipt_index} was {dict(receipt)!r}."
            )
        operator_name = declared_order[0]
        if operator_name != receipt_operator:
            raise ValueError(
                f"Post-clone source receipt key {receipt_operator!r} is "
                f"misbound to operator {operator_name!r}."
            )
        suboperators = receipt.get("suboperators")
        if (
            not isinstance(suboperators, (list, tuple))
            or len(suboperators) != 1
            or not isinstance(suboperators[0], Mapping)
            or suboperators[0].get("operator") != operator_name
        ):
            raise ValueError(
                "Each post-clone source receipt must carry the matching single "
                f"suboperator receipt for {operator_name!r}."
            )
        operator_order.append(operator_name)
        normalized_suboperator = dict(suboperators[0])
        normalized_suboperator["order_index"] = receipt_index
        normalized.append(normalized_suboperator)
        evidence_receipts.append(receipt.get("cps_source_evidence"))

    expected = set(POOL_POST_CLONE_SOURCE_OPERATOR_ORDER)
    observed = set(operator_order)
    if (
        len(receipt_items) != len(POOL_POST_CLONE_SOURCE_OPERATOR_ORDER)
        or observed != expected
    ):
        raise ValueError(
            "Post-clone source finalization requires exactly "
            f"{len(POOL_POST_CLONE_SOURCE_OPERATOR_ORDER)} one-operator receipts; "
            f"missing={sorted(expected - observed)}, "
            f"unexpected={sorted(observed - expected)}."
        )
    if evidence_receipts and any(
        evidence != evidence_receipts[0] for evidence in evidence_receipts[1:]
    ):
        raise ValueError(
            "Post-clone source receipts disagree on the CPS source-evidence projection."
        )

    _assert_formula_owned_source_outputs_absent(frame)
    deferred = materialize_pool_deferred_transfer_inputs(frame)
    return PoolStageOutput(
        deferred.frame,
        {
            "phase": _POST_CLONE_PHASE,
            "operator_order": operator_order,
            "cps_source_evidence": (
                evidence_receipts[0] if evidence_receipts else None
            ),
            "transient_outputs_carried_through_clone": {},
            "suboperators": normalized,
            "deferred_transfer_inputs": deferred.receipt,
        },
    )


def _run_source_operator_chain(
    frame: Frame,
    *,
    phase: str,
    operator_names: tuple[str, ...],
    operators: Mapping[str, SourceFrameOperator],
    output_families: Mapping[
        str,
        Mapping[str, frozenset[str]],
    ] = PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES,
) -> PoolStageOutput:
    """Run an injectable source-available chain and merge declared outputs."""

    if not isinstance(frame, Frame):
        raise TypeError(
            f"Multispine source operators require a Frame, got {type(frame).__name__}."
        )
    if phase not in {_PRE_CLONE_PHASE, _POST_CLONE_PHASE}:
        raise ValueError(f"Unknown multispine source-operator phase {phase!r}.")
    expected_operators = set(operator_names)
    if set(operators) != expected_operators:
        raise ValueError(
            "Multispine source operator mapping must exactly match the requested "
            f"order; missing={sorted(expected_operators - set(operators))}, "
            f"unexpected={sorted(set(operators) - expected_operators)}."
        )
    invalid = [name for name, operator in operators.items() if not callable(operator)]
    if invalid:
        raise TypeError(f"Multispine source operator(s) are not callable: {invalid}.")

    misplaced = [
        name
        for name in operator_names
        if name not in POOL_OPERATOR_CONTRACTS
        or phase not in POOL_OPERATOR_CONTRACTS[name].phases
    ]
    if misplaced:
        raise ValueError(
            f"Multispine source operator(s) are not declared for {phase}: {misplaced}."
        )

    _assert_source_operator_boundary(frame, phase=phase)
    current = frame
    receipts: list[dict[str, object]] = []
    for order_index, operator_name in enumerate(operator_names):
        contract = POOL_OPERATOR_CONTRACTS[operator_name]
        family = _SOURCE_OPERATOR_FAMILIES.get(operator_name, operator_name)
        if family not in output_families:
            raise ValueError(
                f"Multispine source operator {operator_name!r} has no declared "
                f"output family {family!r}."
            )
        declared_outputs = dict(output_families[family])
        if (
            phase == _POST_CLONE_PHASE
            and contract.execution_scope == _CPS_SOURCE_EXECUTION_SCOPE
        ):
            declared_outputs = _persisted_source_outputs(declared_outputs)
        person_design_weight_scaling: dict[str, float] | None = None
        if contract.execution_scope == _CPS_SOURCE_EXECUTION_SCOPE:
            available_mask = _cps_source_evidence_mask(current, phase=phase)
            if operator_name == "with_us_immigration_inputs":
                full_person_weights = np.asarray(
                    current.resolve_weights(current.schema.person_entity).values,
                    dtype=np.float64,
                )
                cps_person_weights = full_person_weights[
                    available_mask.to_numpy(dtype=bool)
                ]
                if (
                    not np.isfinite(full_person_weights).all()
                    or (full_person_weights < 0).any()
                    or not np.isfinite(cps_person_weights).all()
                    or (cps_person_weights < 0).any()
                ):
                    raise ValueError(
                        "Pooled immigration controls require finite non-negative "
                        "person design weights."
                    )
                full_person_mass = float(full_person_weights.sum())
                cps_person_mass = float(cps_person_weights.sum())
                if full_person_mass <= 0 or cps_person_mass <= 0:
                    raise ValueError(
                        "Pooled immigration controls require positive full-pool "
                        "and CPS-projection person design-weight mass; "
                        f"got full={full_person_mass!r}, cps={cps_person_mass!r}."
                    )
                person_weight_scale = full_person_mass / cps_person_mass
                person_design_weight_scaling = {
                    "full_pool_person_design_weight_mass": full_person_mass,
                    "cps_projection_person_design_weight_mass": cps_person_mass,
                    "person_weight_scale": person_weight_scale,
                    "cps_person_mass_share": cps_person_mass / full_person_mass,
                }
            available = _source_available_projection(
                current,
                available_mask,
                phase=phase,
            )
            available = _without_unavailable_output_columns(
                available,
                declared_outputs,
            )
        elif contract.execution_scope == _WHOLE_POOL_EXECUTION_SCOPE:
            available = current
        else:
            raise ValueError(
                f"Multispine operator {operator_name!r} has unknown execution "
                f"scope {contract.execution_scope!r}."
            )
        before_rows = _frame_row_counts(current)
        available_rows = _frame_row_counts(available)
        if person_design_weight_scaling is None:
            kernel_outcome = operators[operator_name](available)
        else:
            kernel_outcome = operators[operator_name](
                available,
                person_weight_scale=person_design_weight_scaling["person_weight_scale"],
            )
        kernel_receipt: Mapping[str, object] = {}
        if isinstance(kernel_outcome, PoolStageOutput):
            outcome = kernel_outcome.frame
            kernel_receipt = kernel_outcome.receipt
        else:
            outcome = kernel_outcome
        if person_design_weight_scaling is not None:
            if "person_design_weight_scaling" in kernel_receipt:
                raise ValueError(
                    "Pooled immigration kernel receipt may not override the "
                    "orchestrator-owned person-design-weight scaling contract."
                )
            kernel_receipt = {
                **dict(kernel_receipt),
                "person_design_weight_scaling": person_design_weight_scaling,
            }
        if not isinstance(outcome, Frame):
            raise TypeError(
                f"Multispine source operator {operator_name!r} must return Frame, "
                f"got {type(outcome).__name__}."
            )
        output_rows = _frame_row_counts(outcome)
        if output_rows != available_rows:
            raise ValueError(
                f"Multispine source operator {operator_name!r} changed entity row "
                f"counts: input={available_rows}, output={output_rows}."
            )
        overlap_ownership: Mapping[str, object] | None = None
        overlap_targets = (
            set(US_LATE_EDUCATION_NOOP_TARGETS)
            if operator_name == "with_us_education_inputs"
            else set(US_LATE_RETIREMENT_PUF_TARGETS)
            if operator_name == "with_us_retirement_contribution_inputs"
            else set()
        )
        declared_person_outputs = set(
            declared_outputs.get(available.schema.person_entity, ())
        )
        available_person_columns = set(
            available.table(available.schema.person_entity).columns
        )
        overlap_passthrough_required = bool(overlap_targets) and overlap_targets <= (
            available_person_columns
        )
        if phase == _POST_CLONE_PHASE and (
            overlap_targets & declared_person_outputs or overlap_passthrough_required
        ):
            finalized_person, overlap_ownership = _finalize_source_overlap_output(
                available.table(available.schema.person_entity),
                outcome.table(outcome.schema.person_entity),
                operator_name=operator_name,
            )
            if operator_name == "with_us_retirement_contribution_inputs":
                if US_RETIREMENT_SURVEY_DRAW_ATTR in finalized_person.attrs:
                    summary = us_retirement_contributions_summary(outcome)
                    kernel_receipt = {
                        **kernel_receipt,
                        "survey_draw": summary["survey_draw"],
                        "survey_joint_participation": summary[
                            "survey_joint_participation"
                        ],
                        "workplace_share_among_ira_contributors": summary[
                            "workplace_share_among_ira_contributors"
                        ],
                        "copy_training": summary["copy_training"],
                    }
                removals = finalized_person.attrs.get(
                    US_RETIREMENT_WORKPLACE_REMOVALS_ATTR
                )
                if removals is not None:
                    kernel_receipt = {**kernel_receipt, "workplace_removals": removals}
        _assert_source_operator_structure(
            available,
            outcome,
            operator_name=operator_name,
        )
        if contract.execution_scope == _CPS_SOURCE_EXECUTION_SCOPE:
            current, merged_rows = _merge_source_operator_outputs(
                current,
                outcome,
                declared_outputs,
                operator_name=operator_name,
            )
        else:
            current = outcome
            merged_rows = output_rows
        formula_owned_removed: dict[str, list[str]] = {}
        if (
            phase == _POST_CLONE_PHASE
            and contract.execution_scope == _CPS_SOURCE_EXECUTION_SCOPE
        ):
            formula_owned = {
                entity: frozenset(
                    set(columns) & set(_FORMULA_OWNED_SOURCE_OUTPUTS.get(entity, ()))
                )
                for entity, columns in output_families[family].items()
            }
            current, formula_owned_removed = _drop_source_output_columns(
                current,
                formula_owned,
            )
        after_rows = _frame_row_counts(current)
        if after_rows != before_rows:
            raise AssertionError(
                f"Multispine source output merge changed pool row counts at "
                f"{operator_name!r}: input={before_rows}, output={after_rows}."
            )
        receipts.append(
            {
                "order_index": order_index,
                "operator": operator_name,
                "family": family,
                "phase": phase,
                "execution_scope": contract.execution_scope,
                "pool_input_rows": before_rows,
                "operator_input_rows": available_rows,
                "cps_available_rows": (
                    available_rows
                    if contract.execution_scope == _CPS_SOURCE_EXECUTION_SCOPE
                    else None
                ),
                "operator_output_rows": output_rows,
                "merged_rows": merged_rows,
                "operator_projection": {
                    "selection": (
                        _CPS_SOURCE_EVIDENCE_COLUMN
                        if contract.execution_scope == _CPS_SOURCE_EXECUTION_SCOPE
                        else _WHOLE_POOL_EXECUTION_SCOPE
                    ),
                    "lineage_state_persisted": (
                        contract.execution_scope == _WHOLE_POOL_EXECUTION_SCOPE
                    ),
                    "support_role_metadata_exposed": phase == _POST_CLONE_PHASE,
                },
                "output_columns": {
                    entity: sorted(columns)
                    for entity, columns in declared_outputs.items()
                    if columns
                },
                "formula_owned_outputs_removed": formula_owned_removed,
                "kernel_receipt": dict(kernel_receipt),
                "overlap_ownership": (
                    dict(overlap_ownership) if overlap_ownership is not None else None
                ),
            }
        )
    uses_cps_source = any(
        POOL_OPERATOR_CONTRACTS[name].execution_scope == _CPS_SOURCE_EXECUTION_SCOPE
        for name in operator_names
    )
    return PoolStageOutput(
        current,
        {
            "phase": phase,
            "operator_order": list(operator_names),
            "cps_source_evidence": (
                {
                    "column": _CPS_SOURCE_EVIDENCE_COLUMN,
                    "person_rows": int(
                        _cps_source_evidence_mask(frame, phase=phase).sum()
                    ),
                }
                if uses_cps_source
                else None
            ),
            "transient_outputs_carried_through_clone": (
                _transient_source_outputs(operator_names, output_families)
                if phase == _PRE_CLONE_PHASE
                else {}
            ),
            "suboperators": receipts,
        },
    )


def _assert_source_operator_boundary(frame: Frame, *, phase: str) -> None:
    manifest = frame.metadata.get(SPINE_ASSEMBLY_MANIFEST_KEY)
    if not isinstance(manifest, Mapping):
        raise ValueError(
            "Multispine source operators require the immutable spine assembly "
            "manifest before any source derivation."
        )
    person = frame.table(frame.schema.person_entity)
    clone_column = support_clone_index_column(frame.schema.person_entity)
    if clone_column not in person:
        raise ValueError(
            "Multispine source operators require post-assembly clone provenance; "
            f"missing {clone_column!r}."
        )
    clone_index = pd.to_numeric(person[clone_column], errors="coerce")
    if clone_index.isna().any():
        raise ValueError(
            f"Multispine source clone provenance {clone_column!r} must be integral."
        )
    clone_values = clone_index.to_numpy(dtype=np.float64)
    invalid_numeric = (clone_values < 0.0).any() or not np.equal(
        clone_values, np.floor(clone_values)
    ).all()
    pre_clone_invalid = phase == _PRE_CLONE_PHASE and not np.all(clone_values == 0.0)
    post_clone_invalid = phase == _POST_CLONE_PHASE and (
        not np.any(clone_values == 0.0) or not np.any(clone_values > 0.0)
    )
    if invalid_numeric or pre_clone_invalid or post_clone_invalid:
        raise ValueError(
            f"Multispine {phase} source operators received incompatible clone "
            "provenance; pre-clone requires only index 0, while post-clone "
            "requires both native and positive clone indices."
        )


def _cps_source_evidence_mask(frame: Frame, *, phase: str) -> pd.Series:
    """Select CPS lineage only from a raw column unavailable on ACS."""

    person = frame.table(frame.schema.person_entity)
    if _CPS_SOURCE_EVIDENCE_COLUMN not in person:
        raise ValueError(
            "Multispine source operators require raw CPS evidence column "
            f"{_CPS_SOURCE_EVIDENCE_COLUMN!r}."
        )
    evidence = person[_CPS_SOURCE_EVIDENCE_COLUMN]
    available = evidence.notna()
    if pd.api.types.is_string_dtype(evidence.dtype) or evidence.dtype == object:
        available &= evidence.astype("string").str.strip().ne("").fillna(False)
    if not available.any():
        raise ValueError(
            "Multispine source operators found no CPS-evidenced person rows in "
            f"{_CPS_SOURCE_EVIDENCE_COLUMN!r}."
        )
    clone_column = support_clone_index_column(frame.schema.person_entity)
    clone_index = pd.to_numeric(person[clone_column], errors="coerce")
    evidenced_clones = set(clone_index.loc[available].astype(int).tolist())
    invalid_evidence = (
        evidenced_clones != {0}
        if phase == _PRE_CLONE_PHASE
        else 0 not in evidenced_clones
        or not any(index > 0 for index in evidenced_clones)
    )
    if invalid_evidence:
        raise ValueError(
            f"Raw CPS evidence is incompatible with the {phase} source-operator "
            "boundary."
        )
    return available.astype(bool)


def _source_available_projection(
    frame: Frame,
    person_mask: pd.Series,
    *,
    phase: str,
) -> Frame:
    """Build an ephemeral CPS-only kernel input without a false pool receipt.

    The public source-chain boundary receives and validates the fully assembled
    clone pool. Historical source operators cannot safely consume rows lacking
    their raw CPS inputs, so their internal kernel runs on this structural
    projection. Assembly metadata and mass history describe the full pool and
    therefore must not be attached to the subset. Only declared outputs are
    merged back into the still-receipted full pool.
    """

    selected = frame.select(person_mask)
    tables = {
        entity: (
            without_support_role_metadata(selected.table(entity), entity=entity)
            if phase == _PRE_CLONE_PHASE
            else selected.table(entity)
        )
        for entity in selected.entities
    }
    # ``selected`` is this function's own frame and is discarded here, so the
    # projection stores its tables without copying them. Like ``Frame(...)``
    # before, it carries no mass log or metadata.
    return Frame.adopt(
        tables,
        selected.schema,
        {entity: selected.weights_for(entity) for entity in selected.weighted_entities},
        selected.strata,
    )


def _drop_source_output_columns(
    frame: Frame,
    outputs: Mapping[str, frozenset[str]],
) -> tuple[Frame, dict[str, list[str]]]:
    """Drop transient source outputs from the whole pool after their consumer."""

    remaining: dict[str, pd.DataFrame] = {}
    removed: dict[str, list[str]] = {}
    for entity, columns in outputs.items():
        if entity not in frame.entities:
            continue
        table = frame.table(entity)
        present = sorted(set(columns) & set(table.columns))
        if present:
            remaining[entity] = table.drop(columns=present)
            removed[entity] = present
    if not removed:
        return frame, removed
    return frame.replace_tables(**remaining), removed


def _transient_source_outputs(
    operator_names: tuple[str, ...],
    output_families: Mapping[str, Mapping[str, frozenset[str]]],
) -> dict[str, list[str]]:
    transients: dict[str, set[str]] = {}
    for operator_name in operator_names:
        family = _SOURCE_OPERATOR_FAMILIES[operator_name]
        for entity, columns in output_families[family].items():
            formula_owned = set(columns) & set(
                _FORMULA_OWNED_SOURCE_OUTPUTS.get(entity, ())
            )
            if formula_owned:
                transients.setdefault(entity, set()).update(formula_owned)
    return {entity: sorted(columns) for entity, columns in transients.items()}


def _assert_formula_owned_source_outputs_absent(frame: Frame) -> None:
    """Fail closed on every formula-owned name classified at the boundary."""

    remaining = {
        entity: sorted(set(columns) & set(frame.table(entity).columns))
        for entity, columns in _FORMULA_OWNED_SOURCE_OUTPUTS.items()
        if entity in frame.entities
        and set(columns).intersection(frame.table(entity).columns)
    }
    if remaining:
        raise ValueError(
            "Completed multispine source inputs retain formula-owned source "
            f"output(s): {remaining}."
        )


def _persisted_source_outputs(
    outputs: Mapping[str, frozenset[str]],
) -> dict[str, frozenset[str]]:
    return {
        entity: frozenset(
            set(columns) - set(_FORMULA_OWNED_SOURCE_OUTPUTS.get(entity, ()))
        )
        for entity, columns in outputs.items()
    }


def _numeric_series_byte_receipt(
    series: pd.Series,
    *,
    boundary: str,
) -> dict[str, object]:
    values = np.ascontiguousarray(series.to_numpy(copy=False))
    if values.dtype.kind not in "biufc":
        raise TypeError(
            f"{boundary} requires a physical numeric dtype, got {series.dtype!s}."
        )
    digest = hashlib.sha256()
    digest.update(str(series.dtype).encode("utf-8"))
    digest.update(b"\0")
    digest.update(len(series).to_bytes(8, byteorder="little", signed=False))
    digest.update(values.tobytes())
    return {
        "dtype": str(series.dtype),
        "rows": int(len(series)),
        "sha256": digest.hexdigest(),
    }


def _finalize_source_overlap_output(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    operator_name: str,
) -> tuple[pd.DataFrame, dict[str, object] | None]:
    """Enforce the reviewed final owner for source-callback overlap cells."""

    education_operator = "with_us_education_inputs"
    retirement_operator = "with_us_retirement_contribution_inputs"
    if operator_name not in {education_operator, retirement_operator}:
        return after, None

    person_id = "person_id"
    required_structure = {
        person_id,
        support_clone_index_column("person"),
        support_source_id_column("person"),
    }
    missing_structure = sorted(
        required_structure - set(before.columns)
        | required_structure - set(after.columns)
    )
    if missing_structure:
        raise ValueError(
            f"US late overlap ownership for {operator_name!r} requires "
            f"person columns {missing_structure}."
        )
    if before[person_id].duplicated().any() or after[person_id].duplicated().any():
        raise ValueError(
            f"US late overlap ownership for {operator_name!r} requires unique "
            "person_id values."
        )
    if set(before[person_id]) != set(after[person_id]):
        raise ValueError(
            f"US late overlap ownership for {operator_name!r} requires unchanged "
            "person_id values."
        )

    retirement = operator_name == retirement_operator
    family = "retirement" if retirement else "education"
    targets = (
        US_LATE_RETIREMENT_PUF_TARGETS if retirement else US_LATE_EDUCATION_NOOP_TARGETS
    )
    for target in targets:
        if target not in before or target not in after:
            raise ValueError(f"US {family} overlap target person.{target} is absent.")
    protected = before[[person_id, *targets]]
    observed = after[[person_id, *targets]].set_index(person_id)
    if retirement:
        clone_column = support_clone_index_column("person")
        source_id = support_source_id_column("person")
        clone = pd.to_numeric(before[clone_column], errors="raise")
        if not ((clone >= 0) & (clone == np.floor(clone))).all():
            raise ValueError(
                "US retirement overlap ownership requires integral clone roles."
            )
        protected = protected.loc[clone > 0]
        if before.loc[clone > 0, [source_id, clone_column]].duplicated().any():
            raise ValueError(
                "US retirement overlap ownership requires unique source IDs "
                "within each clone role."
            )
        parents = before.loc[clone == 1, [source_id, *targets]].set_index(source_id)
        tails = before.loc[clone > 1, [source_id, *targets]]
        if not tails[source_id].isin(parents.index).all():
            raise ValueError("US retirement copies require clone-1 parents.")

    targets_receipt: dict[str, object] = {}
    for target in targets:
        boundary = f"US {family} overlap target person.{target}"
        before_values = protected[target]
        after_values = observed.loc[protected[person_id], target]
        before_receipt = _numeric_series_byte_receipt(before_values, boundary=boundary)
        after_receipt = _numeric_series_byte_receipt(after_values, boundary=boundary)
        if before_receipt != after_receipt:
            raise ValueError(f"{boundary} violated byte identity on protected rows.")
        if retirement:
            # The tax step already copied these bytes. Repairing a mismatch
            # here would hide a broken inheritance or a second write.
            expected = parents.loc[tails[source_id], target]
            if _numeric_series_byte_receipt(
                expected, boundary=boundary
            ) != _numeric_series_byte_receipt(tails[target], boundary=boundary):
                raise ValueError(f"{boundary} failed byte-exact clone-1 inheritance.")
        targets_receipt[f"person.{target}"] = {
            "action": "consume_only_byte_exact_noop",
            "verified_rows": int(len(after_values)),
            "byte_identity": after_receipt,
        }
    if not retirement:
        # The tax step placed these facts on copies. The callback fills them on
        # every other row, which changes the column type, so compare values.
        clone = pd.to_numeric(
            before[support_clone_index_column("person")], errors="raise"
        )
        copies = before.loc[clone > 0]
        kept = after.set_index(person_id).loc[copies[person_id]]
        for fact in EDUCATION_FACTS if len(copies) else ():
            if (
                any(
                    fact not in table
                    or table[fact].isna().any()
                    or not _is_physical_boolean_series(table[fact])
                    for table in (copies, kept)
                )
                or copies[fact].astype(bool).tolist()
                != kept[fact].astype(bool).tolist()
            ):
                raise ValueError(
                    f"US education overlap target person.{fact} changed on copies."
                )
            targets_receipt[f"person.{fact}"] = {
                "action": "keep_placed_values_on_copies",
                "verified_rows": int(len(copies)),
            }

    ownership_receipt = us_late_overlap_ownership_receipt()
    return after, {
        "passed": True,
        "operator": operator_name,
        "ownership_sha256": ownership_receipt["sha256"],
        "targets": targets_receipt,
    }


def _assert_source_operator_structure(
    before: Frame,
    after: Frame,
    *,
    operator_name: str,
) -> None:
    if after.metadata != before.metadata or after.mass_log != before.mass_log:
        raise ValueError(
            f"Multispine source operator {operator_name!r} changed immutable "
            "assembly metadata or mass history."
        )
    for entity in before.entities:
        entity_id = before.schema.entity_id_column(entity)
        before_ids = before.table(entity)[entity_id]
        after_ids = after.table(entity)[entity_id]
        if after_ids.duplicated().any() or set(after_ids.tolist()) != set(
            before_ids.tolist()
        ):
            raise ValueError(
                f"Multispine source operator {operator_name!r} changed structural "
                f"{entity_id!r} values."
            )


def _without_unavailable_output_columns(
    frame: Frame,
    outputs: Mapping[str, frozenset[str]],
) -> Frame:
    """Remove union-created all-null outputs before an available-source run."""

    remaining: dict[str, pd.DataFrame] = {}
    for entity, columns in outputs.items():
        if entity not in frame.entities:
            continue
        table = frame.table(entity)
        unavailable = [
            column
            for column in columns
            if column in table and table[column].isna().all()
        ]
        if unavailable:
            remaining[entity] = table.drop(columns=unavailable)
    if not remaining:
        return frame
    return frame.replace_tables(**remaining)


@fragmentation_warnings_silenced()
def _merge_source_operator_outputs(
    pool: Frame,
    operated: Frame,
    outputs: Mapping[str, frozenset[str]],
    *,
    operator_name: str,
) -> tuple[Frame, dict[str, int]]:
    """Merge only one operator's explicit family by entity ID."""

    tables = {
        entity: copy_for_pandas_writes(pool.table(entity)) for entity in pool.entities
    }
    merged_rows: dict[str, int] = {}
    for entity, columns in outputs.items():
        if not columns:
            continue
        if entity not in pool.entities or entity not in operated.entities:
            raise ValueError(
                f"Multispine source operator {operator_name!r} declares outputs "
                f"for absent entity {entity!r}."
            )
        target = tables[entity]
        source = operated.table(entity)
        entity_id = pool.schema.entity_id_column(entity)
        if entity_id not in target or entity_id not in source:
            raise ValueError(
                f"Multispine source operator {operator_name!r} cannot align "
                f"{entity!r} without {entity_id!r}."
            )
        if source[entity_id].duplicated().any():
            raise ValueError(
                f"Multispine source operator {operator_name!r} returned duplicate "
                f"{entity_id!r} values."
            )
        missing_outputs = sorted(set(columns) - set(source.columns))
        if missing_outputs:
            raise ValueError(
                f"Multispine source operator {operator_name!r} did not emit its "
                f"declared {entity!r} output(s): {missing_outputs}."
            )
        source_by_id = source.set_index(entity_id)
        target_ids = target[entity_id]
        eligible = target_ids.isin(source_by_id.index)
        if int(eligible.sum()) != len(source):
            raise ValueError(
                f"Multispine source operator {operator_name!r} output IDs do not "
                f"align one-to-one with the {entity!r} pool."
            )
        for column in sorted(columns):
            source_values = source_by_id[column]
            aligned = source_values.reindex(target_ids)
            source_is_boolean = _is_physical_boolean_series(source_values)
            if source_is_boolean:
                positions = np.flatnonzero(eligible.to_numpy())
                aligned_boolean = pd.Series(
                    pd.array(aligned, dtype="boolean"),
                    index=target.index,
                    name=column,
                )
                if column not in target:
                    target[column] = aligned_boolean
                    continue
                incumbent = target[column]
                invalid_incumbent = incumbent.dropna().map(
                    lambda value: not isinstance(value, (bool, np.bool_))
                )
                if invalid_incumbent.any():
                    offending_types = sorted(
                        {
                            f"{type(value).__module__}.{type(value).__qualname__}"
                            for value in incumbent.dropna().loc[invalid_incumbent]
                        }
                    )
                    raise TypeError(
                        f"Multispine source operator {operator_name!r} emitted "
                        f"physical booleans for {entity}.{column}, but the pool "
                        "materialized observed non-boolean values with "
                        f"dtype {incumbent.dtype!s}: {offending_types}."
                    )
                merged_boolean = pd.Series(
                    pd.array(incumbent, dtype="boolean"),
                    index=target.index,
                    name=column,
                )
                merged_boolean.iloc[positions] = aligned_boolean.iloc[positions].array
                target[column] = merged_boolean
                continue
            if column in target and pd.api.types.is_bool_dtype(target[column].dtype):
                raise TypeError(
                    f"Multispine source operator {operator_name!r} emitted "
                    f"non-boolean values for boolean-materialized "
                    f"{entity}.{column}; source dtype={source_values.dtype!s}."
                )
            if column not in target:
                target[column] = aligned.to_numpy()
            else:
                positions = np.flatnonzero(eligible.to_numpy())
                target.loc[target.index[positions], column] = aligned.iloc[
                    positions
                ].to_numpy()
        merged_rows[entity] = int(eligible.sum())

    merged = pool.replace_tables(**tables)
    return merged, merged_rows


def _is_physical_boolean_series(values: pd.Series) -> bool:
    """Recognize boolean values without treating numeric 0/1 as booleans."""

    if pd.api.types.is_bool_dtype(values.dtype):
        return True
    observed = values.dropna()
    return bool(
        len(observed)
        and observed.map(lambda value: isinstance(value, (bool, np.bool_))).all()
    )


def _frame_row_counts(frame: Frame) -> dict[str, int]:
    return {entity: int(len(frame.table(entity))) for entity in frame.entities}


def derive_multispine_pool_inputs(frame: Frame) -> PoolStageOutput:
    """Complete deterministic post-transfer inputs without reading a spine.

    Schedule D capital-gain distributions are derived once per tax unit from
    the transferred parent inputs. A unit with no pre-existing values splits
    them by each person's own positive long-term gain. Existing non-null values
    are never rewritten. The shared QBI reconciliation then restores its
    documented all-or-nothing identities on the imputed PUF-detail surface.
    """

    remaining_stage_manifest_receipt = pool_remaining_stage_input_manifest_receipt()

    def reconcile_qbi_with_receipt(input_frame: Frame) -> PoolStageOutput:
        reconciled = with_us_qbi_input_reconciliation(input_frame)
        receipt = us_qbi_reconciliation_change_receipt(input_frame, reconciled)
        validate_us_qbi_reconciliation_transition(
            input_frame,
            reconciled,
            receipt,
            boundary="multispine QBI reconciliation generation",
        )
        return PoolStageOutput(
            reconciled,
            receipt,
        )

    completed = _run_source_operator_chain(
        frame,
        phase=_POST_CLONE_PHASE,
        operator_names=POOL_DERIVE_OPERATOR_ORDER,
        operators={
            "_complete_schedule_d_input": _complete_schedule_d_input,
            "with_us_qbi_input_reconciliation": reconcile_qbi_with_receipt,
        },
    )
    schedule_d_receipt = completed.receipt["suboperators"][0]["kernel_receipt"]
    qbi_receipt = completed.receipt["suboperators"][1]["kernel_receipt"]
    authorized = bind_us_qbi_reconciliation_transition_authority(
        completed.frame,
        qbi_receipt,
    )
    validate_us_qbi_reconciliation_live_output(
        authorized,
        qbi_receipt,
        boundary="multispine pool derivation output",
        expected_transition_authority_sha256=qbi_receipt["sha256"],
    )
    return PoolStageOutput(
        authorized,
        {
            "phase": _POST_CLONE_PHASE,
            "operator_order": list(POOL_DERIVE_OPERATOR_ORDER),
            "remaining_stage_input_manifest": remaining_stage_manifest_receipt,
            "schedule_d_capital_gain_distributions": schedule_d_receipt,
            "qbi_input_reconciliation": dict(qbi_receipt),
        },
        qbi_transition_authority_sha256=qbi_receipt["sha256"],
    )


def _complete_schedule_d_input(frame: Frame) -> PoolStageOutput:
    person = frame.table("person")
    membership_column = frame.schema.membership_column("tax_unit")
    tax_unit_id_column = frame.schema.entity_id_column("tax_unit")
    source_columns = (
        "long_term_capital_gains_before_response",
        "non_sch_d_capital_gains",
    )
    missing_sources = sorted(
        column for column in source_columns if column not in person
    )
    if missing_sources:
        raise ValueError(
            "Schedule D pool derivation requires transferred parent input(s): "
            f"{missing_sources}."
        )
    numeric_sources = person.loc[:, list(source_columns)].apply(
        pd.to_numeric,
        errors="coerce",
    )
    source_values = numeric_sources.to_numpy(dtype=np.float64)
    if not np.isfinite(source_values).all():
        raise ValueError(
            "Schedule D pool derivation requires finite transferred parent inputs."
        )

    tax_unit_ids = frame.table("tax_unit")[tax_unit_id_column]
    unit_of_person = person[membership_column]
    grouped = numeric_sources.groupby(unit_of_person, sort=False).sum()
    grouped = grouped.reindex(tax_unit_ids.to_numpy())
    if grouped.isna().any().any():
        raise ValueError(
            "Schedule D pool derivation could not align every tax unit to people."
        )
    derived, derivation_receipt = derive_acs_schedule_d_capital_gain_distributions(
        grouped
    )
    derived_by_tax_unit = pd.Series(derived, index=tax_unit_ids.to_numpy())
    # The distributions are part of the unit's long-term gain, so each person
    # gets them in proportion to their own positive gain and never more than it.
    # A unit has some only when its gains add up to more than zero, so somebody
    # in it has a gain to split by.
    placed = pd.Series(
        split_by_weights(
            unit_of_person,
            unit_of_person.map(derived_by_tax_unit),
            numeric_sources["long_term_capital_gains_before_response"].clip(lower=0.0),
        ),
        index=person.index,
    )

    output_column = "schedule_d_capital_gain_distributions"
    if output_column in person:
        output = person[output_column].copy()
        observed = output.notna()
        observed_numeric = pd.to_numeric(output.loc[observed], errors="coerce")
        if not np.isfinite(observed_numeric.to_numpy(dtype=np.float64)).all():
            raise ValueError(
                "Schedule D pool derivation cannot preserve non-finite existing values."
            )
    else:
        output = pd.Series(np.nan, index=person.index, dtype=np.float64)
        observed = pd.Series(False, index=person.index)

    # A unit with any existing value keeps it and fills the rest with zero; only
    # a unit with none gets the derived memo.
    unit_has_value = observed.groupby(unit_of_person, sort=False).transform("any")
    derived_rows = ~observed & ~unit_has_value
    zero_rows = ~observed & unit_has_value
    output.loc[derived_rows] = placed.loc[derived_rows]
    output.loc[zero_rows] = 0.0

    completed = frame.with_columns(
        "person",
        **{
            output_column: pd.to_numeric(output, errors="raise").to_numpy(
                dtype=np.float64
            )
        },
    )
    return PoolStageOutput(
        completed,
        {
            "entity": "person",
            "source_grain": "tax_unit",
            "source_columns": list(source_columns),
            "preserved_nonnull_rows": int(observed.sum()),
            "filled_rows": int((~observed).sum()),
            "derived_tax_units": int(unit_of_person[derived_rows].nunique()),
            "partially_observed_tax_units_filled_with_zero": int(
                unit_of_person[zero_rows].nunique()
            ),
            "derivation": derivation_receipt,
        },
    )


def assert_no_model_simulated_take_up_columns(
    frame: Frame,
    *,
    boundary: str,
    contract: TakeUpContract | None = None,
) -> None:
    resolved = contract if contract is not None else load_take_up_contract()
    for program in resolved.programs:
        if (
            program.engine_class == "model_simulated"
            or program.populace_treatment == "model_simulated"
        ):
            if program.variable in frame.table(program.entity).columns:
                raise ValueError(
                    f"{boundary}: formula-owned model_simulated take-up variable "
                    f"{program.variable!r} must not be present on the "
                    f"{program.entity!r} pool table."
                )


_assert_no_model_simulated_take_up_columns = assert_no_model_simulated_take_up_columns


@fragmentation_warnings_silenced()
def seed_multispine_pool_inputs(
    frame: Frame,
    *,
    engine: _PoolRulesEngine | None = None,
) -> PoolStageOutput:
    """Seed sourced flags, then disclose and fill unresolved engine defaults.

    TANF and EITC use their checked-in administrative seed mechanisms over the
    whole assembled pool. Existing non-null values survive byte-for-byte.
    Other take-up owners are not fabricated here: any unresolved cells receive
    the installed engine's declared default and the receipt names that fact,
    the contract treatment, and its scope owner/follow-up evidence.
    """

    contract = load_take_up_contract()
    data_seeded_programs = tuple(
        program
        for program in contract.programs
        if program.engine_class != "model_simulated"
        and program.populace_treatment != "model_simulated"
    )
    before = _take_up_snapshots(frame, data_seeded_programs)
    seeded = with_us_take_up_inputs(
        frame,
        seed=POOL_RANDOM_SEED,
        time_period=POOL_TIME_PERIOD,
    )
    _assert_take_up_values_preserved(before, seeded)

    rules_engine = engine
    if rules_engine is None:
        from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

        rules_engine = PolicyEngineUSEngine()
    names = [program.variable for program in data_seeded_programs]
    defaults = dict(rules_engine.default_values(names))
    transfer_owned = {
        column
        for families in pool_transfer_target_families().values()
        for columns in families.values()
        for column in columns
    }

    tables = {
        entity: copy_for_pandas_writes(seeded.table(entity))
        for entity in seeded.entities
    }
    programs: dict[str, dict[str, object]] = {}
    for program in contract.programs:
        table = tables[program.entity]
        if (
            program.engine_class == "model_simulated"
            or program.populace_treatment == "model_simulated"
        ):
            if program.variable in table:
                raise ValueError(
                    "Formula-owned model_simulated take-up variable "
                    f"{program.variable!r} must not be present on the "
                    f"{program.entity!r} pool table."
                )
            rate = program.rate
            programs[program.variable] = {
                "entity": program.entity,
                "populace_treatment": program.populace_treatment,
                "provenance_kind": "engine_formula_simulated",
                "preserved_nonnull_rows": 0,
                "seeded_rows": 0,
                "defaulted_rows": 0,
                "engine_default": program.default,
                "administrative_source": rate.get("source"),
                "administrative_rate_status": rate.get("status"),
                "scope_owner": program.raw.get("scope_owner"),
                "followup": program.raw.get("followup"),
            }
            continue
        if program.variable in table:
            values = table[program.variable].copy()
            missing = values.isna()
        else:
            values = pd.Series(pd.NA, index=table.index, dtype="boolean")
            missing = pd.Series(True, index=table.index)

        if program.is_seeded:
            if missing.any():
                raise ValueError(
                    f"Seeded take-up input {program.variable!r} still has "
                    f"{int(missing.sum())} missing row(s)."
                )
            provenance_kind = "administrative_seed_or_preserved_input"
            defaulted_rows = 0
            seeded_rows = int(
                len(table)
                if program.variable not in before
                else before[program.variable][1].isna().sum()
            )
        elif program.variable in transfer_owned:
            if missing.any():
                raise ValueError(
                    f"Transfer-owned take-up input {program.variable!r} still "
                    f"has {int(missing.sum())} missing row(s); refusing to hide "
                    "an incomplete transfer behind an engine default."
                )
            provenance_kind = "transferred_or_preserved_input"
            defaulted_rows = 0
            seeded_rows = 0
        else:
            # TODO(microcosm#1019): takes_up_snap_if_eligible lands here, so
            # its missing (ACS-row) cells get the engine default, universal
            # take-up. The legacy local lane seeds them in acs_local_take_up;
            # this module must stay spine-blind, so the fix here needs a
            # spine-blind receipt-anchored SNAP seed and a contract change.
            if program.variable not in defaults:
                raise ValueError(
                    "PolicyEngine exposes no input default for take-up variable "
                    f"{program.variable!r}."
                )
            default = defaults[program.variable]
            if default != program.default:
                raise ValueError(
                    f"Take-up contract default for {program.variable!r} is "
                    f"{program.default!r}, but the installed engine reports "
                    f"{default!r}."
                )
            values.loc[missing] = default
            table[program.variable] = values.astype(bool)
            provenance_kind = "preserved_input_or_disclosed_engine_default"
            defaulted_rows = int(missing.sum())
            seeded_rows = 0

        rate = program.rate
        programs[program.variable] = {
            "entity": program.entity,
            "populace_treatment": program.populace_treatment,
            "provenance_kind": provenance_kind,
            "preserved_nonnull_rows": int(len(table) - defaulted_rows),
            "seeded_rows": seeded_rows,
            "defaulted_rows": defaulted_rows,
            "engine_default": program.default,
            "administrative_source": rate.get("source"),
            "administrative_rate_status": rate.get("status"),
            "scope_owner": program.raw.get("scope_owner"),
            "followup": program.raw.get("followup"),
        }

    result = seeded.replace_tables(**tables)
    _assert_take_up_values_preserved(before, result)
    return PoolStageOutput(
        result,
        {
            "seed": POOL_RANDOM_SEED,
            "time_period": POOL_TIME_PERIOD,
            "programs": programs,
        },
    )


def materialize_multispine_agreement_outputs(
    frame: Frame,
    *,
    engine: _PoolRulesEngine | None = None,
) -> PoolStageOutput:
    """Materialize SSI in fixed household batches on an ephemeral gate view.

    The returned frame preserves the assembly receipt and adds ``person.ssi``.
    The caller must gate this view and publish :attr:`MultispinePoolResult.frame`
    instead; persisting ``ssi`` would pin a formula-owned output and mask
    reforms.
    """

    if any("ssi" in frame.table(entity) for entity in frame.entities):
        raise ValueError(
            "Multispine agreement simulation refuses a persisted 'ssi' column; "
            "SSI must remain formula-owned and gate-view-only."
        )
    rules_engine = engine
    if rules_engine is None:
        from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

        rules_engine = PolicyEngineUSEngine()
        projection_contract_receipt: Mapping[str, object] = (
            pool_engine_input_projection_receipt(rules_engine)
        )
    else:
        projection_contract_receipt = {"status": "injected_test_engine"}

    simulation_frame, default_fills = _simulation_projection(frame, rules_engine)
    household_ids = simulation_frame.table("household")["household_id"].to_numpy()
    person = frame.table("person")
    membership = person["person_household_id"]
    person_ids = person["person_id"]
    if person_ids.duplicated().any():
        raise ValueError("Multispine SSI materialization requires unique person IDs.")

    values_by_person_id = pd.Series(
        np.nan,
        index=pd.Index(person_ids.to_numpy(), name="person_id"),
        dtype=np.float64,
    )
    batch_count = 0
    for low in range(0, len(household_ids), POOL_SIMULATION_HOUSEHOLD_BATCH_SIZE):
        selected_households = household_ids[
            low : low + POOL_SIMULATION_HOUSEHOLD_BATCH_SIZE
        ]
        person_mask = membership.isin(selected_households).to_numpy()
        selected = simulation_frame.select(person_mask)
        materialized = np.asarray(
            rules_engine.materialize(
                selected,
                ["ssi"],
                POOL_TIME_PERIOD,
            )["ssi"],
            dtype=np.float64,
        )
        selected_ids = selected.table("person")["person_id"].to_numpy()
        if materialized.shape != (len(selected_ids),):
            raise ValueError(
                "Materialized SSI does not align with the selected person table."
            )
        values_by_person_id.loc[selected_ids] = materialized
        batch_count += 1

    if values_by_person_id.isna().any():
        raise ValueError(
            "Batched SSI materialization did not cover every person exactly once."
        )
    evaluation = frame.with_columns(
        "person", ssi=values_by_person_id.reindex(person_ids).to_numpy()
    )
    return PoolStageOutput(
        evaluation,
        {
            "formula_outputs": {
                "ssi": {
                    "entity": "person",
                    "period": POOL_TIME_PERIOD,
                    "rows": int(len(person)),
                }
            },
            "household_batch_size": POOL_SIMULATION_HOUSEHOLD_BATCH_SIZE,
            "batches": batch_count,
            "engine_input_projection_contract": dict(projection_contract_receipt),
            "simulation_projection_default_fills": default_fills,
            "persisted_to_pool": False,
        },
    )


def _simulation_projection(
    frame: Frame,
    engine: _PoolRulesEngine,
) -> tuple[Frame, dict[str, dict[str, object]]]:
    """Fill nullable engine inputs only on the disposable simulation copy."""

    variables_method = getattr(engine, "variables", None)
    metadata_method = getattr(engine, "variable_metadata", None)
    if not callable(variables_method) or not callable(metadata_method):
        return frame, {}

    input_names = list(variables_method())
    defaults = dict(engine.default_values(input_names))
    tables = {
        entity: copy_for_pandas_writes(frame.table(entity)) for entity in frame.entities
    }
    fills: dict[str, dict[str, object]] = {}
    for name in input_names:
        metadata = metadata_method(name)
        entity = getattr(metadata, "entity", None)
        if entity not in tables or name not in tables[entity]:
            continue
        missing = tables[entity][name].isna()
        if not missing.any():
            continue
        if name not in defaults:
            raise ValueError(
                f"SSI simulation projection cannot resolve {int(missing.sum())} "
                f"missing value(s) in engine input {entity}.{name}; the engine "
                "declares no default."
            )
        tables[entity].loc[missing, name] = defaults[name]
        fills[name] = {
            "entity": entity,
            "rows": int(missing.sum()),
            "value": defaults[name],
            "persisted_to_pool": False,
        }
    if not fills:
        return frame, {}
    return frame.replace_tables(**tables), fills


def _take_up_snapshots(
    frame: Frame,
    programs: tuple[TakeUpProgram, ...],
) -> dict[str, tuple[str, pd.Series, pd.Series]]:
    snapshots: dict[str, tuple[str, pd.Series, pd.Series]] = {}
    for program in programs:
        table = frame.table(program.entity)
        if program.variable not in table:
            continue
        values = table[program.variable].copy(deep=True)
        snapshots[program.variable] = (
            program.entity,
            values,
            values.notna(),
        )
    return snapshots


def _assert_take_up_values_preserved(
    snapshots: Mapping[str, tuple[str, pd.Series, pd.Series]],
    frame: Frame,
) -> None:
    for variable, (entity, before, observed) in snapshots.items():
        after = frame.table(entity)[variable]
        before_values = before.loc[observed].to_numpy(dtype=object)
        after_values = after.loc[observed].to_numpy(dtype=object)
        if not np.array_equal(before_values, after_values):
            raise ValueError(
                f"Pool take-up stage would overwrite non-null input "
                f"{entity}.{variable}; measured/source-owned values must remain "
                "untouched."
            )


def _checkpoint_stage_receipts(
    resume: MultispinePoolCheckpoint,
) -> dict[str, Mapping[str, object]]:
    receipts = {name: dict(receipt) for name, receipt in resume.stage_receipts.items()}
    required = {
        "assembled": frozenset(),
        "transferred": frozenset({"impute"}),
        "simulated": frozenset({"impute", "derive", "seed", "simulate"}),
    }[resume.stage]
    allowed = required | ({"clone"} if resume.stage != "assembled" else set())
    actual = frozenset(receipts)
    if not required <= actual or not actual <= allowed:
        clone_expectation = (
            " with an optional clone receipt" if resume.stage != "assembled" else ""
        )
        raise ValueError(
            f"Multispine pool {resume.stage!r} checkpoint stage receipts are "
            f"incomplete or out of scope: expected {sorted(required)}"
            f"{clone_expectation}, got {sorted(actual)}."
        )
    return receipts


def _validated_resume_checkpoint(
    resume: MultispinePoolCheckpoint,
) -> tuple[dict[str, object], dict[str, Mapping[str, object]]]:
    if not isinstance(resume, MultispinePoolCheckpoint):
        raise TypeError(
            f"resume must be a MultispinePoolCheckpoint, got {type(resume).__name__}."
        )
    assembly_receipt = spine_assembly_receipt(
        resume.frame,
        boundary=f"multispine pool {resume.stage} checkpoint",
    )
    if assembly_receipt != dict(resume.assembly_receipt):
        raise ValueError(
            f"Multispine pool {resume.stage!r} checkpoint assembly receipt "
            "differs from its live frame provenance."
        )
    if resume.simulation_frame is not None:
        simulation_receipt = spine_assembly_receipt(
            resume.simulation_frame,
            boundary="multispine pool simulated checkpoint evaluation frame",
        )
        if simulation_receipt != assembly_receipt:
            raise ValueError(
                "Multispine pool simulated checkpoint evaluation provenance "
                "differs from its persistent frame."
            )
    receipts = _checkpoint_stage_receipts(resume)
    if resume.stage == "simulated":
        _validate_qbi_stage_receipt(
            resume.frame,
            receipts,
            boundary="multispine pool simulated checkpoint resume",
            transition_authority_sha256=(resume.qbi_transition_authority_sha256),
        )
    return assembly_receipt, receipts


def _qbi_receipt_from_stage_receipts(
    stage_receipts: Mapping[str, Mapping[str, object]],
    *,
    boundary: str,
) -> Mapping[str, object]:
    derive = stage_receipts.get("derive")
    if not isinstance(derive, Mapping):
        raise ValueError(f"{boundary}: stage receipts have no derive object.")
    if "pool_derivation" in derive:
        raise ValueError(
            f"{boundary}: legacy checkpoint used the stacked derive receipt route."
        )
    receipt = derive.get("qbi_input_reconciliation")
    if not isinstance(receipt, Mapping):
        raise ValueError(
            f"{boundary}: derive receipt has no QBI reconciliation object."
        )
    return receipt


def _validate_qbi_stage_receipt(
    frame: Frame,
    stage_receipts: Mapping[str, Mapping[str, object]],
    *,
    boundary: str,
    transition_authority_sha256: str | None,
) -> None:
    receipt = _qbi_receipt_from_stage_receipts(
        stage_receipts,
        boundary=boundary,
    )
    validate_us_qbi_reconciliation_live_output(
        frame,
        receipt,
        boundary=boundary,
        expected_transition_authority_sha256=transition_authority_sha256,
        allowed_post_reconciliation_person_columns=(
            us_qbi_post_reconciliation_person_columns(stage_receipts.get("seed"))
        ),
    )


def _emit_pool_checkpoint(
    callback: Callable[[MultispinePoolCheckpoint], None] | None,
    *,
    stage: str,
    frame: Frame,
    assembly_receipt: Mapping[str, object],
    stage_receipts: Mapping[str, Mapping[str, object]],
    simulation_frame: Frame | None = None,
    qbi_transition_authority_sha256: str | None = None,
) -> None:
    if callback is None:
        return
    if stage == "simulated":
        _validate_qbi_stage_receipt(
            frame,
            stage_receipts,
            boundary="multispine pool simulated checkpoint emission",
            transition_authority_sha256=qbi_transition_authority_sha256,
        )
    callback(
        MultispinePoolCheckpoint(
            stage=stage,
            frame=frame,
            assembly_receipt=dict(assembly_receipt),
            stage_receipts={
                name: dict(receipt) for name, receipt in stage_receipts.items()
            },
            simulation_frame=simulation_frame,
            qbi_transition_authority_sha256=(qbi_transition_authority_sha256),
        )
    )


def run_multispine_pool_path(
    asec: Frame | None,
    acs: Frame | None,
    *,
    prepare_clone: PoolOperator | None = None,
    impute: PoolOperator,
    derive: PoolOperator,
    seed: PoolOperator,
    simulate: PoolOperator,
    agreement_gate: AgreementGate,
    checkpoint: Callable[[MultispinePoolCheckpoint], None] | None = None,
    resume: MultispinePoolCheckpoint | None = None,
) -> MultispinePoolResult:
    """Run the fixed assembly-to-agreement path over two peer source frames.

    ``prepare_clone`` is the source-blind preparation subphase of ``clone`` and
    receives the assembled all-native pool. ``impute``, ``derive``, and
    ``seed`` each receive the entire physically cloned pool.
    They have no source label argument and are checked at their output boundary
    against the immutable assembly receipt. ``simulate`` returns a temporary
    evaluation frame: formula-owned outputs on that copy are visible to the
    terminal gate but never enter :attr:`MultispinePoolResult.frame`.

    ``agreement_gate`` grades the simulated frame. The pool tool
    (``tools/build_us_multispine_pool.py``) passes its
    ``_pool_legacy_spine_agreement``, which runs the pool's ``pool.end``
    stage: its spine agreement entry calls
    :func:`~microcosm.build.us_runtime.spine_agreement.spine_agreement_gate`
    with the immutable pool-specific registry and fixed tolerances. Small
    synthetic tests pass their own.

    ``checkpoint`` observes fresh expensive boundaries in
    :data:`POOL_CHECKPOINT_STAGE_ORDER`. ``resume`` starts from one such state,
    revalidates its live assembly provenance and completed-stage receipts, and
    skips only the stages already represented there. Provenance counts and the
    terminal agreement gate are always recomputed.
    """

    operators = {
        "impute": impute,
        "derive": derive,
        "seed": seed,
        "simulate": simulate,
    }
    invalid = [name for name, operator in operators.items() if not callable(operator)]
    if invalid:
        raise TypeError(f"Pool operator(s) are not callable: {invalid}.")
    if checkpoint is not None and not callable(checkpoint):
        raise TypeError("checkpoint must be callable when provided.")

    resume_stage: str | None
    if resume is None:
        if not isinstance(asec, Frame) or not isinstance(acs, Frame):
            raise TypeError("Fresh multispine pool builds require ASEC and ACS Frames.")
        assembled = assemble_spines(
            {"asec": asec, "acs": acs},
            household_mass_shares=POOL_HOUSEHOLD_MASS_SHARES,
            mass_anchor_channel="asec",
        )
        assembled = canonicalize_frame_string_dtypes(
            assembled,
            boundary="multispine pool assembled checkpoint",
            in_place=True,
        )
        assembly_receipt = spine_assembly_receipt(
            assembled,
            boundary="multispine pool assembly",
        )
        receipts: dict[str, Mapping[str, object]] = {}
        qbi_transition_authority_sha256: str | None = None
        resume_stage = None
        _emit_pool_checkpoint(
            checkpoint,
            stage="assembled",
            frame=assembled,
            assembly_receipt=assembly_receipt,
            stage_receipts=receipts,
        )
    else:
        assembly_receipt, receipts = _validated_resume_checkpoint(resume)
        assembled = canonicalize_frame_string_dtypes(
            resume.frame,
            boundary=f"multispine pool {resume.stage} resume",
        )
        qbi_transition_authority_sha256 = resume.qbi_transition_authority_sha256
        resume_stage = resume.stage

    if resume_stage in {None, "assembled"}:
        clone_input = assembled
        clone_preparation_receipt: Mapping[str, object] = {}
        if prepare_clone is not None:
            if not callable(prepare_clone):
                raise TypeError("Pool prepare_clone operator must be callable.")
            prepared = prepare_clone(clone_input)
            if not isinstance(prepared, PoolStageOutput):
                raise TypeError(
                    "Pool prepare_clone operator must return PoolStageOutput, got "
                    f"{type(prepared).__name__}."
                )
            clone_input = prepared.frame
            validate_assembly_provenance(
                clone_input,
                boundary="multispine pool clone preparation output",
            )
            clone_preparation_receipt = dict(prepared.receipt)

        clone_input_rows = _frame_row_counts(clone_input)
        current = clone_us_frame_for_puf_support(clone_input)
        validate_assembly_provenance(
            current,
            boundary="multispine pool clone output",
        )

        if prepare_clone is not None:
            receipts["clone"] = {
                "source_preparation": clone_preparation_receipt,
                "physical_clone": {
                    "input_rows": clone_input_rows,
                    "output_rows": _frame_row_counts(current),
                },
            }
        outcome = operators["impute"](current)
        if not isinstance(outcome, PoolStageOutput):
            raise TypeError(
                "Pool impute operator must return PoolStageOutput, got "
                f"{type(outcome).__name__}."
            )
        current = canonicalize_frame_string_dtypes(
            outcome.frame,
            boundary="multispine pool transferred checkpoint",
            in_place=True,
        )
        validate_assembly_provenance(
            current,
            boundary="multispine pool impute output",
        )
        receipts["impute"] = dict(outcome.receipt)
        _emit_pool_checkpoint(
            checkpoint,
            stage="transferred",
            frame=current,
            assembly_receipt=assembly_receipt,
            stage_receipts=receipts,
        )
    else:
        current = canonicalize_frame_string_dtypes(
            resume.frame,
            boundary=f"multispine pool {resume.stage} persistent resume",
        )

    if resume_stage != "simulated":
        for stage_name in ("derive", "seed"):
            outcome = operators[stage_name](current)
            if not isinstance(outcome, PoolStageOutput):
                raise TypeError(
                    f"Pool {stage_name} operator must return PoolStageOutput, got "
                    f"{type(outcome).__name__}."
                )
            current = canonicalize_frame_string_dtypes(
                outcome.frame,
                boundary=f"multispine pool {stage_name} output",
                in_place=True,
            )
            validate_assembly_provenance(
                current,
                boundary=f"multispine pool {stage_name} output",
            )
            receipts[stage_name] = dict(outcome.receipt)
            if stage_name == "derive":
                qbi_transition_authority_sha256 = (
                    outcome.qbi_transition_authority_sha256
                )

        simulated = operators["simulate"](current)
        if not isinstance(simulated, PoolStageOutput):
            raise TypeError(
                "Pool simulate operator must return PoolStageOutput, got "
                f"{type(simulated).__name__}."
            )
        simulation_frame = canonicalize_frame_string_dtypes(
            simulated.frame,
            boundary="multispine pool simulated checkpoint",
            in_place=True,
        )
        validate_assembly_provenance(
            simulation_frame,
            boundary="multispine pool simulation output",
        )
        receipts["simulate"] = dict(simulated.receipt)
        _emit_pool_checkpoint(
            checkpoint,
            stage="simulated",
            frame=current,
            assembly_receipt=assembly_receipt,
            stage_receipts=receipts,
            simulation_frame=simulation_frame,
            qbi_transition_authority_sha256=(qbi_transition_authority_sha256),
        )
    else:
        if resume.simulation_frame is None:  # pragma: no cover - dataclass validates
            raise AssertionError("Simulated resume checkpoint has no evaluation frame.")
        simulation_frame = canonicalize_frame_string_dtypes(
            resume.simulation_frame,
            boundary="multispine pool simulated evaluation resume",
        )
        _assert_no_model_simulated_take_up_columns(
            current,
            boundary="multispine pool simulated persistent resume",
        )
        _assert_no_model_simulated_take_up_columns(
            simulation_frame,
            boundary="multispine pool simulated evaluation resume",
        )

    counts = spine_provenance_counts(
        current,
        boundary="multispine pool pre-agreement output",
    )

    # A failed agreement marks the pool not ready.
    agreement = agreement_gate(simulation_frame)
    if not isinstance(agreement, GateResult):
        raise TypeError(
            "Pool agreement operator must return GateResult, got "
            f"{type(agreement).__name__}."
        )
    return MultispinePoolResult(
        frame=current,
        assembly_receipt=assembly_receipt,
        provenance_counts=counts,
        stage_receipts=receipts,
        agreement_gate=agreement,
        qbi_transition_authority_sha256=qbi_transition_authority_sha256,
    )
