"""The TV licence holders, levelled to the BBC after Pension Credit take-up.

``lcfs_consumption`` fits the LCFS diary's licence payments (b181 positive)
with a cross-fitted regime-gated forest and stores each household's chance of
paying for a licence, the carrier ``tv_licence_holding_probability``
(microcosm#2040). This stage draws the licence inputs from it right after
``pension_credit_take_up``, so the free licences it sets read the redrawn
Pension Credit claims, not ``frs_take_up``'s early draw (María's ruling of
2026-12-15 on the review of microcosm#2048).

One engine materialization at the frame's period gives each household's free
TV licence share (someone aged 75 or over on Pension Credit), its HBAI net
income and its HBAI equivalence scale. A household with a free licence holds
one and is not drawn. The others' probabilities move by one logit shift
(:func:`~microcosm.build.logit_level.logit_level`) so that the paid licences
are the BBC's holding share of all households (the share that needs a
licence, less the share that evades: the take-up contract's
``tv_licence_required_rate`` and ``tv_licence_evasion_rate``) less the free
licences. A household holds a licence where a uniform keyed on its id reaches
one less its levelled probability, as the gate's own draw places it. A
household without one needs none (``household_owns_tv`` false) where a second
keyed uniform falls below the share of all households that need none over the
share without a licence, and evades (``would_evade_tv_licence_fee``)
otherwise, so both are the BBC's shares of all households in expectation. The
uniforms are the streams the LCFS step drew on before the move: seed 0 and
the salt ``lcfs_tv_licence``.

The receipt counts distinct source households: a figure that one or two carry
reads "<3", and the paid target and the levelled paid share are withheld with
the free-licence share, which either would give back by difference against
the published holding share.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.logit_level import logit_level
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime.household_income import (
    UK_HBAI_NET_INCOME_PREDICTOR,
    UK_HBAI_NET_INCOME_VARIABLE,
    household_level,
    income_tenths,
)
from microcosm.build.uk_runtime.lcfs_consumption import (
    UK_TV_LICENCE_HOLDING_PROBABILITY,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    distinct_count,
    small_cell_share,
    source_household_ids,
)
from microcosm.build.uk_runtime.take_up_contract import (
    UKTakeUpContract,
    load_uk_take_up_contract,
)
from microcosm.frame import (
    Frame,
    MassChangeRecord,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.rules import assert_rules_engine_country

__all__ = [
    "LEVEL_TV_LICENCE_HOLDING_KIND",
    "TV_LICENCE_HOLDING_STAGE_NAME",
    "TV_LICENCE_HOLDING_MASS_CHANGE_REASON",
    "TVLicenceLevel",
    "UKTVLicenceHoldingResult",
    "UKTVLicenceHoldingStageTransform",
    "UK_TV_LICENCE_ENGINE_VARIABLES",
    "UK_TV_LICENCE_EQUIVALISATION_VARIABLE",
    "UK_TV_LICENCE_FREE_SHARE_VARIABLE",
    "UK_TV_LICENCE_INPUT_COLUMNS",
    "UK_TV_LICENCE_LEVEL_RULE",
    "assign_tv_licence_holding",
    "holder_share_by_income_decile",
    "level_tv_licence",
    "tv_licence_holding_operation_parameters",
]

TV_LICENCE_HOLDING_STAGE_NAME = "tv_licence_holding"
LEVEL_TV_LICENCE_HOLDING_KIND = "level_tv_licence_holding"
#: The level (microcosm#2040): the gate's probabilities of paying for a licence
#: move by one logit shift, so that the paid licences are the BBC's holding
#: share of all households less the free licences, and the households without
#: a licence split into those that need none and those that evade at the BBC's
#: shares.
UK_TV_LICENCE_LEVEL_RULE = "bbc_licence_holding"
#: The engine inputs the stage writes. policyengine-uk reads household_owns_tv
#: as whether the household needs a licence (watches or records live TV or
#: uses BBC iPlayer: tv_licence_required) and would_evade_tv_licence_fee as
#: whether it evades the fee.
UK_TV_LICENCE_INPUT_COLUMNS = ("household_owns_tv", "would_evade_tv_licence_fee")
#: The engine's share of the year a household's free TV licence covers: someone
#: aged 75 or over on Pension Credit. The stage does not draw these households.
UK_TV_LICENCE_FREE_SHARE_VARIABLE = "tv_licence_free_licence_share"
#: The HBAI equivalence scale the receipt's income deciles rank by.
UK_TV_LICENCE_EQUIVALISATION_VARIABLE = "household_equivalisation_bhc"
#: The engine variables the stage materializes, all household-level: the free
#: licence share, then the HBAI net income and scale the deciles rank by.
UK_TV_LICENCE_ENGINE_VARIABLES = (
    UK_TV_LICENCE_FREE_SHARE_VARIABLE,
    UK_HBAI_NET_INCOME_VARIABLE,
    UK_TV_LICENCE_EQUIVALISATION_VARIABLE,
)
UK_TV_LICENCE_REQUIRED_RATE_KEY = "tv_licence_required_rate"
UK_TV_LICENCE_EVASION_RATE_KEY = "tv_licence_evasion_rate"
#: The streams the LCFS licence step drew on before the draw moved here.
UK_TV_LICENCE_SEED = 0
UK_TV_LICENCE_SALT = "lcfs_tv_licence"
TV_LICENCE_HOLDING_MASS_CHANGE_REASON = (
    "TV licence holders drawn on the source spine: household weights pass "
    "through unchanged and total household mass is conserved."
)
_MASS_GATE_COUPLING = (
    "The terminal family gate requires a valid mass-conserving MassChangeRecord "
    "carrying exactly this stage-specific reason."
)


def tv_licence_holding_operation_parameters() -> tuple[
    tuple[str, dict[str, object]], ...
]:
    """The reviewed operations the manifest must carry verbatim."""

    owns_tv, evades = UK_TV_LICENCE_INPUT_COLUMNS
    return (
        (
            "materialize_rules_engine_predictors",
            {
                "predictors": list(UK_TV_LICENCE_ENGINE_VARIABLES),
                "consumed_only": True,
            },
        ),
        (
            LEVEL_TV_LICENCE_HOLDING_KIND,
            {
                "rule": UK_TV_LICENCE_LEVEL_RULE,
                "probability": UK_TV_LICENCE_HOLDING_PROBABILITY,
                "free_licence": UK_TV_LICENCE_FREE_SHARE_VARIABLE,
                "required_rate_key": UK_TV_LICENCE_REQUIRED_RATE_KEY,
                "evasion_rate_key": UK_TV_LICENCE_EVASION_RATE_KEY,
                "owns_tv": owns_tv,
                "evades": evades,
                "seed": UK_TV_LICENCE_SEED,
                "salt": UK_TV_LICENCE_SALT,
            },
        ),
        (
            "record_mass_conservation_receipt",
            {
                "entity": "household",
                "reason": TV_LICENCE_HOLDING_MASS_CHANGE_REASON,
                "declared_factor": 1.0,
                "gate_coupling": _MASS_GATE_COUPLING,
            },
        ),
    )


@dataclass(frozen=True)
class TVLicenceLevel:
    """The licence holders, the engine inputs and the level's receipt."""

    holds: np.ndarray
    columns: Mapping[str, np.ndarray]
    receipt: Mapping[str, Any]


def level_tv_licence(
    probability: Sequence[float] | np.ndarray,
    *,
    level: Mapping[str, Any],
    recipient: pd.DataFrame,
    ids: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    seed: int,
    salt: str,
    contract: UKTakeUpContract,
    sources: np.ndarray | None = None,
) -> TVLicenceLevel:
    """Level the licence gate to the BBC and set the engine's licence inputs.

    ``probability`` is the gate's chance that each household pays for a
    licence (microcosm#2040). A household with a free licence (the engine's
    free-licence share positive: someone aged 75 or over on Pension Credit)
    holds one and is not drawn. The others' probabilities move by one logit
    shift (:func:`~microcosm.build.logit_level.logit_level`), so that the paid
    licences are the BBC's holding share of all households (the share that
    needs a licence, less the share that evades) less the free licences. A
    household holds a licence where its sign uniform reaches one less its
    levelled probability, as the gate's own draw places it.

    A household without a licence needs none (no TV for the engine) where a
    second uniform keyed on its id falls below the share of all households
    that need none over the share without a licence; otherwise it evades. So
    both shares of all households are the BBC's in expectation. Holders own a
    TV and do not evade.
    """

    rule = level.get("rule")
    if rule != UK_TV_LICENCE_LEVEL_RULE:
        raise ValueError(f"unsupported TV licence level rule {rule!r}.")
    keys = (
        "free_licence",
        "required_rate_key",
        "evasion_rate_key",
        "owns_tv",
        "evades",
    )
    names = {key: level.get(key) for key in keys}
    missing = [
        key for key, name in names.items() if not isinstance(name, str) or not name
    ]
    if missing:
        raise ValueError(f"The TV licence level needs declared {missing}.")
    if names["owns_tv"] == names["evades"]:
        raise ValueError("The TV licence level writes two different inputs.")
    free_variable = str(names["free_licence"])
    if free_variable not in recipient:
        raise ValueError(
            f"The TV licence level reads {free_variable!r}, which the stage does "
            "not materialize."
        )
    required = float(contract.rate(str(names["required_rate_key"])))
    evasion = float(contract.rate(str(names["evasion_rate_key"])))
    if not (0.0 < required <= 1.0 and 0.0 <= evasion < 1.0):
        raise ValueError(
            f"The TV licence rates must be shares: required {required}, "
            f"evasion {evasion}."
        )
    holding = required * (1.0 - evasion)
    if not holding < 1.0:
        raise ValueError("The BBC holding share leaves no household without a licence.")
    p = np.asarray(probability, dtype=float)
    weight = np.asarray(weights, dtype=float)
    free_share = pd.to_numeric(recipient[free_variable], errors="raise").to_numpy(
        dtype=float
    )
    if not bool(
        np.all(np.isfinite(free_share) & (free_share >= 0) & (free_share <= 1))
    ):
        raise ValueError(f"{free_variable} must be a share of the year.")
    free = free_share > 0.0
    households = float(weight.sum())
    if not households > 0:
        raise ValueError("The TV licence level needs household weight.")
    paid_target = holding * households - float(weight[free].sum())
    try:
        levelled = logit_level(p[~free], weight[~free], paid_target)
    except ValueError as error:
        raise ValueError(
            f"The TV licence gate cannot be levelled to the BBC's paid licences: "
            f"{error}"
        ) from error
    levelled_probability = np.ones(len(p), dtype=float)
    levelled_probability[~free] = levelled.probabilities
    sign = stable_identity_uniforms(ids, seed=seed, salt=f"{salt}:sign")
    holds = free | (sign >= 1.0 - levelled_probability)
    split = stable_identity_uniforms(ids, seed=seed, salt=f"{salt}:no_licence_needed")
    needs_none = ~holds & (split < (1.0 - required) / (1.0 - holding))
    evading = ~holds & ~needs_none
    carriers = np.arange(len(weight)) if sources is None else np.asarray(sources)

    def share_of_all(mask: np.ndarray) -> float:
        return float(weight[mask].sum()) / households

    free_licence_share = small_cell_share(
        share_of_all(free), distinct_count(carriers, free, weight)
    )
    # The paid target is the published holding share less the free-licence
    # share, so it is withheld with that share: the one would give back the
    # other by difference.
    free_withheld = free_licence_share == UK_WITHHELD
    receipt = {
        "rule": rule,
        "required_rate_key": names["required_rate_key"],
        "required_rate": required,
        "evasion_rate_key": names["evasion_rate_key"],
        "evasion_rate": evasion,
        "holding_share": holding,
        "free_licence": free_variable,
        "free_licence_share": free_licence_share,
        "paid_target_share": (
            UK_WITHHELD if free_withheld else paid_target / households
        ),
        "gate_paid_share": float(np.dot(weight[~free], p[~free])) / households,
        "logit_shift": levelled.shift,
        "levelled_paid_share": (
            UK_WITHHELD if free_withheld else levelled.total / households
        ),
        "holder_share": share_of_all(holds),
        "no_licence_share": share_of_all(needs_none),
        "evasion_share": share_of_all(evading),
        "holder_share_by_income_decile": holder_share_by_income_decile(
            holds, recipient, weights=weight, carriers=carriers
        ),
    }
    columns = {
        str(names["owns_tv"]): ~needs_none,
        str(names["evades"]): evading,
    }
    return TVLicenceLevel(holds, MappingProxyType(columns), receipt)


def holder_share_by_income_decile(
    holds: np.ndarray,
    recipient: pd.DataFrame,
    *,
    weights: np.ndarray,
    carriers: np.ndarray,
) -> dict[str, float | str | None]:
    """The licence holders' share of each income decile's households.

    The deciles rank households by HBAI net income over the engine's HBAI
    equivalence scale (``household_equivalisation_bhc``), each at its weight.
    A decile whose households, holders or other households one or two source
    households carry is withheld.
    """

    for column in (UK_HBAI_NET_INCOME_PREDICTOR, UK_TV_LICENCE_EQUIVALISATION_VARIABLE):
        if column not in recipient:
            raise ValueError(f"The TV licence deciles read {column!r}.")
    tenths = income_tenths(
        pd.to_numeric(recipient[UK_HBAI_NET_INCOME_PREDICTOR], errors="raise"),
        pd.to_numeric(recipient[UK_TV_LICENCE_EQUIVALISATION_VARIABLE], errors="raise"),
        weights,
    )
    shares: dict[str, float | str | None] = {}
    for decile in range(1, 11):
        members = tenths == decile
        mass = float(weights[members].sum())
        counts = (
            distinct_count(carriers, members, weights),
            distinct_count(carriers, members & holds, weights),
            distinct_count(carriers, members & ~holds, weights),
        )
        if not mass > 0:
            shares[str(decile)] = None
        elif any(0 < count < UK_DISCLOSURE_FLOOR for count in counts):
            shares[str(decile)] = UK_WITHHELD
        else:
            shares[str(decile)] = float(weights[members & holds].sum()) / mass
    return shares


@dataclass(frozen=True)
class UKTVLicenceHoldingResult:
    """Output frame and receipt of the TV licence draw."""

    frame: Frame
    receipt: Mapping[str, Any]

    def evidence(self) -> dict[str, object]:
        return {"stage": TV_LICENCE_HOLDING_STAGE_NAME, **dict(self.receipt)}


@fragmentation_warnings_silenced()
def assign_tv_licence_holding(
    frame: Frame,
    *,
    recipient: pd.DataFrame,
    contract: UKTakeUpContract,
) -> UKTVLicenceHoldingResult:
    """Draw the licence inputs from the stored LCFS gate probability.

    ``recipient`` holds the engine's answers at household grain, in the
    frame's household order: the free-licence share, the HBAI net income (as
    ``hbai_household_net_income``) and the HBAI equivalence scale.
    """

    validate_uk_national_frame(frame)
    household = copy_for_pandas_writes(frame.table("household"))
    if UK_TV_LICENCE_HOLDING_PROBABILITY not in household.columns:
        raise ValueError(
            f"The TV licence draw reads {UK_TV_LICENCE_HOLDING_PROBABILITY!r}, "
            "which lcfs_consumption stores; it is missing."
        )
    written = sorted(set(UK_TV_LICENCE_INPUT_COLUMNS) & set(household.columns))
    if written:
        raise ValueError(
            f"{written} are already stored: {TV_LICENCE_HOLDING_STAGE_NAME} is "
            "their only writer."
        )
    if len(recipient) != len(household):
        raise ValueError(
            "The TV licence draw needs one engine answer per household: "
            f"{len(recipient)} for {len(household)}."
        )
    probability = pd.to_numeric(
        household[UK_TV_LICENCE_HOLDING_PROBABILITY], errors="raise"
    ).to_numpy(dtype=float)
    if not bool(
        np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1))
    ):
        raise ValueError(
            f"{UK_TV_LICENCE_HOLDING_PROBABILITY} must be a probability on every "
            "household."
        )
    household_weights = frame.weights_for("household")
    level_parameters = dict(tv_licence_holding_operation_parameters()[1][1])
    level = level_tv_licence(
        probability,
        level=level_parameters,
        recipient=recipient.reset_index(drop=True),
        ids=household["household_id"].to_numpy(),
        weights=household_weights.values,
        seed=UK_TV_LICENCE_SEED,
        salt=UK_TV_LICENCE_SALT,
        contract=contract,
        sources=source_household_ids(household, stage=TV_LICENCE_HOLDING_STAGE_NAME),
    )
    for column, values in level.columns.items():
        household[column] = np.asarray(values, dtype=bool)
    mass = MassChangeRecord(
        entity="household",
        old_total=household_weights.total,
        new_total=household_weights.total,
        declared_factor=1.0,
        reason=TV_LICENCE_HOLDING_MASS_CHANGE_REASON,
    )
    result = uk_national_frame(
        person=frame.table("person"),
        benunit=frame.table("benunit"),
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=household_weights.values,
        mass_log=(*frame.mass_log, mass),
    )
    validate_uk_national_frame(result)
    receipt = {
        "operation": LEVEL_TV_LICENCE_HOLDING_KIND,
        "probability": UK_TV_LICENCE_HOLDING_PROBABILITY,
        "seed": UK_TV_LICENCE_SEED,
        "salt": UK_TV_LICENCE_SALT,
        "level": dict(level.receipt),
    }
    return UKTVLicenceHoldingResult(frame=result, receipt=receipt)


def _assert_stage_parameters(stage: SourceStageSpec) -> None:
    """Bind the stage's operations closed-world."""

    if stage.stage != TV_LICENCE_HOLDING_STAGE_NAME:
        raise ValueError(
            f"The TV licence draw received stage {stage.stage!r}, expected "
            f"{TV_LICENCE_HOLDING_STAGE_NAME!r}."
        )
    expected = tv_licence_holding_operation_parameters()
    operations = tuple(stage.operations)
    if tuple(operation.kind for operation in operations) != tuple(
        kind for kind, _ in expected
    ):
        raise ValueError(
            f"{TV_LICENCE_HOLDING_STAGE_NAME} operation order drifted: "
            f"{[operation.kind for operation in operations]!r}."
        )
    for operation, (kind, parameters) in zip(operations, expected, strict=True):
        if dict(operation.parameters) != dict(parameters):
            raise ValueError(
                f"{TV_LICENCE_HOLDING_STAGE_NAME} {kind} parameters drifted: "
                f"{dict(operation.parameters)!r} != {dict(parameters)!r}."
            )
    if tuple(stage.outputs) != UK_TV_LICENCE_INPUT_COLUMNS or tuple(stage.rewrites):
        raise ValueError(
            f"{TV_LICENCE_HOLDING_STAGE_NAME} must declare exactly the outputs "
            f"{list(UK_TV_LICENCE_INPUT_COLUMNS)} and no rewrite."
        )
    if stage.grain != "household":
        raise ValueError(
            f"{TV_LICENCE_HOLDING_STAGE_NAME} is household grain, got {stage.grain!r}."
        )


@dataclass(frozen=True)
class UKTVLicenceHoldingStageTransform:
    """Whole-stage callable drawing the TV licence inputs after Pension Credit."""

    stage: SourceStageSpec
    engine: object
    #: The take-up contract the level reads its rates from; the checked-in one
    #: when none is given.
    contract: UKTakeUpContract | None = None
    last_result: UKTVLicenceHoldingResult | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        _assert_stage_parameters(self.stage)

    def __call__(self, frame: Frame) -> Frame:
        _assert_stage_parameters(self.stage)
        assert_rules_engine_country(self.engine, "uk")
        answers = self.engine.materialize(  # type: ignore[attr-defined]
            frame, list(UK_TV_LICENCE_ENGINE_VARIABLES), uk_time_period(frame)
        )
        missing = [
            name for name in UK_TV_LICENCE_ENGINE_VARIABLES if name not in answers
        ]
        if missing:
            raise ValueError(
                f"The TV licence draw's engine outputs are missing: {missing}."
            )
        recipient = pd.DataFrame(
            {
                # The HBAI net income keeps the predictor name the LCFS stage
                # gives it (household_income.UK_HBAI_NET_INCOME_PREDICTOR).
                (
                    UK_HBAI_NET_INCOME_PREDICTOR
                    if variable == UK_HBAI_NET_INCOME_VARIABLE
                    else variable
                ): household_level(frame, self.engine, variable, answers[variable])
                for variable in UK_TV_LICENCE_ENGINE_VARIABLES
            }
        )
        result = assign_tv_licence_holding(
            frame,
            recipient=recipient,
            contract=self.contract or load_uk_take_up_contract(),
        )
        object.__setattr__(self, "last_result", result)
        return result.frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UK_TV_LICENCE_INPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": self.last_result.evidence()}
