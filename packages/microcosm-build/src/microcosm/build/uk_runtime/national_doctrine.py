"""UK national calibration doctrine: reviewed solve constants for #623.

The national release path exposes calibration knobs only as receipted per-run
overrides on the calibration seam driver; defaults remain the reviewed
constants. Every solver option that the first Ledger-backed national
calibration currently inherits is declared here so a future default change
must edit this module and its pinned tests, forcing review before any armed
run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from types import MappingProxyType

import numpy as np

from microcosm.build.uk_runtime.loss_families import (
    UK_LOSS_FAMILY_SIZE_POWER,
    uk_loss_families,
)
from microcosm.calibrate.target_loss_rules import (
    TargetLossRows,
    TargetWeightRule,
    target_loss_weights_for_rule,
)

__all__ = [
    "UK_NATIONAL_LEARNING_RATE",
    "UK_NATIONAL_L0_LAMBDA",
    "UK_NATIONAL_MASS_RULE",
    "UK_NATIONAL_MAX_WEIGHT_RATIO",
    "UK_NATIONAL_SEED",
    "UK_NATIONAL_SOLVE_DOCTRINE",
    "UK_NATIONAL_SOLVE_EPOCHS",
    "UK_NATIONAL_TARGET_LOSS_CAP",
    "UK_NATIONAL_TARGET_WEIGHT_RULE",
    "UK_NATIONAL_TARGET_WEIGHT_RULE_DECLARATIONS",
    "uk_doctrine_with_overrides",
    "uk_national_target_loss_weights",
    "UKNationalSolveDoctrine",
]

UK_NATIONAL_SOLVE_EPOCHS = 1500
UK_NATIONAL_LEARNING_RATE = 0.02
UK_NATIONAL_MAX_WEIGHT_RATIO = 10.0
UK_NATIONAL_SEED = 0
UK_NATIONAL_TARGET_LOSS_CAP = 10.0
UK_NATIONAL_L0_LAMBDA = 0.0
UK_NATIONAL_MASS_RULE = "free"
UK_NATIONAL_TARGET_WEIGHT_RULE = "loss_family_sized"

_ALLOWED_SCALE_RULES = ("default_target_loss_scales",)

# "family_equal" gives every declared target family one equal share of the
# objective, split evenly within the family — the reviewed rule name the
# local doctrine reserved for exactly this ("a future family-level weighting
# would be a new reviewed rule name here — never a per-target vector").
#
# Vocabulary admitted on 2026-08-23 from the first armed-run receipts: under
# "uniform" the hmrc SPI income-band family is 57% of the target surface and
# supplied 101 of the 102 references that start past the loss cap; pursuing
# them annihilated 24 population and OBR targets that were never past cap
# themselves (objective gain from annihilating a segment: +4.48 uniform vs
# +0.68 family_equal at cap 10, negative at cap 2). María's ruling
# (2026-08-24) kept "uniform" as the default while the weighting doctrine was
# being measured, with family_equal reachable only as an explicit, receipted
# per-run override (its own run-9 receipts show a 9-member family carrying
# 5.5x the per-reference weight of a 50-member one).
#
# María's ruling (2026-09-20, acknowledged on microcosm#965): every campaign
# national
# run since v18 has overridden to family_equal at 1,500 epochs — the v20
# certified-cut posture (spine-s, loss 0.0104, 6/6 seam gates) carried the
# receipt {epochs 256 → 1500, target_weight_rule uniform → family_equal} —
# so those two values are now the doctrine and a certified national cut
# records no overrides. "uniform" stays vocabulary: a receipted per-run
# override, never silently reachable.
#
# María's ruling (2026-11-25, microcosm#1710): the doctrine moves to
# "loss_family_equal", family_equal over loss families. A row's loss family is
# its register family, unless the UK declaration
# (microcosm.build.uk_runtime.loss_families.UK_LOSS_FAMILIES) lists its
# contract target under a loss family: it splits DWP's Universal Credit family
# into three and HMRC's SPI family into its eight income sources, and the
# Scottish property rows join the SPI property source. Only the loss weights
# change: the register family keeps its place on every other surface (source
# months, holds, exclusions, the support floor, gates, diagnostics and the
# mass reason). "family_equal" stays vocabulary: a receipted per-run override
# that reproduces the weighting before loss families.
#
# "loss_family_sized" is "loss_family_equal" with each loss family's share
# sized by its row count to the power UK_LOSS_FAMILY_SIZE_POWER, instead of
# equal, and it is the doctrine. On the national problem of December 2026
# (the cut at 2c9067a5e), re-solved at the doctrine's 1,500 epochs and set
# against loss_family_equal before the SPI split, it cut the objective by
# 13% (both scored with that rule's weights) and the plain mean error by 35%;
# 12 families fitted better than that rule's reruns and 2 a little worse.
# "loss_family_equal" stays vocabulary: a receipted per-run override.
_ALLOWED_TARGET_WEIGHT_RULES = (
    "uniform",
    "family_equal",
    "loss_family_equal",
    "loss_family_sized",
)
#: The national rules that weigh a row in its loss family.
_LOSS_FAMILY_RULES = frozenset({"loss_family_equal", "loss_family_sized"})
#: Each national rule name as a shared rule of
#: :mod:`microcosm.calibrate.target_loss_rules`: the UK's declaration
#: (microcosm#1729). ``family_equal`` is the shared ``level_equal`` with each
#: family as one level: one equal share for each family, divided evenly among
#: its members. ``loss_family_equal`` is the same shared rule with each loss
#: family (:func:`~microcosm.build.uk_runtime.loss_families.uk_loss_families`)
#: as one level. ``loss_family_sized`` sizes each loss family's share by its
#: row count to the power
#: :data:`~microcosm.build.uk_runtime.loss_families.UK_LOSS_FAMILY_SIZE_POWER`.
UK_NATIONAL_TARGET_WEIGHT_RULE_DECLARATIONS: Mapping[str, TargetWeightRule] = (
    MappingProxyType(
        {
            "uniform": TargetWeightRule("uniform"),
            "family_equal": TargetWeightRule("level_equal"),
            "loss_family_equal": TargetWeightRule("level_equal"),
            "loss_family_sized": TargetWeightRule(
                "level_equal", {"size_power": UK_LOSS_FAMILY_SIZE_POWER}
            ),
        }
    )
)
_ALLOWED_MASS_RULES = ("free",)
_OVERRIDABLE_FIELDS = frozenset(
    {"epochs", "learning_rate", "target_weight_rule", "target_loss_cap"}
)


@dataclass(frozen=True)
class UKNationalSolveDoctrine:
    """The declared constants of the UK national calibration solve."""

    epochs: int = UK_NATIONAL_SOLVE_EPOCHS
    learning_rate: float = UK_NATIONAL_LEARNING_RATE
    max_weight_ratio: float | None = UK_NATIONAL_MAX_WEIGHT_RATIO
    seed: int = UK_NATIONAL_SEED
    target_loss_cap: float = UK_NATIONAL_TARGET_LOSS_CAP
    scale_rule: str = "default_target_loss_scales"
    target_weight_rule: str = UK_NATIONAL_TARGET_WEIGHT_RULE
    mass_rule: str = UK_NATIONAL_MASS_RULE
    l0_lambda: float = UK_NATIONAL_L0_LAMBDA

    def __post_init__(self) -> None:
        if (
            not isinstance(self.epochs, int)
            or isinstance(self.epochs, bool)
            or self.epochs <= 0
        ):
            raise ValueError(
                f"doctrine epochs must be a positive integer, got {self.epochs!r}."
            )
        if (
            not isinstance(self.learning_rate, int | float)
            or isinstance(self.learning_rate, bool)
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError(
                "doctrine learning_rate must be a positive finite number, "
                f"got {self.learning_rate!r}."
            )
        if self.max_weight_ratio is not None and (
            not isinstance(self.max_weight_ratio, int | float)
            or isinstance(self.max_weight_ratio, bool)
            or not np.isfinite(self.max_weight_ratio)
            or self.max_weight_ratio <= 1
        ):
            raise ValueError(
                "doctrine max_weight_ratio must be None or a finite number "
                f"greater than 1, got {self.max_weight_ratio!r}."
            )
        if (
            not isinstance(self.seed, int)
            or isinstance(self.seed, bool)
            or self.seed < 0
        ):
            raise ValueError(
                f"doctrine seed must be a non-negative integer, got {self.seed!r}."
            )
        if (
            not isinstance(self.target_loss_cap, int | float)
            or isinstance(self.target_loss_cap, bool)
            or not np.isfinite(self.target_loss_cap)
            or self.target_loss_cap <= 0
        ):
            raise ValueError(
                "doctrine target_loss_cap must be a positive finite number, "
                f"got {self.target_loss_cap!r}."
            )
        if self.scale_rule not in _ALLOWED_SCALE_RULES:
            raise ValueError(
                f"doctrine scale_rule must be one of {_ALLOWED_SCALE_RULES}, "
                f"got {self.scale_rule!r}."
            )
        if self.target_weight_rule not in _ALLOWED_TARGET_WEIGHT_RULES:
            raise ValueError(
                "doctrine target_weight_rule must be one of "
                f"{_ALLOWED_TARGET_WEIGHT_RULES}, got "
                f"{self.target_weight_rule!r}."
            )
        if self.mass_rule not in _ALLOWED_MASS_RULES:
            raise ValueError(
                f"doctrine mass_rule must be one of {_ALLOWED_MASS_RULES}, "
                f"got {self.mass_rule!r}."
            )
        if (
            not isinstance(self.l0_lambda, int | float)
            or isinstance(self.l0_lambda, bool)
            or not np.isfinite(self.l0_lambda)
            or self.l0_lambda < 0
        ):
            raise ValueError(
                "doctrine l0_lambda must be a non-negative finite number, "
                f"got {self.l0_lambda!r}."
            )


UK_NATIONAL_SOLVE_DOCTRINE = UKNationalSolveDoctrine()


def uk_doctrine_with_overrides(
    **overrides: object,
) -> tuple[UKNationalSolveDoctrine, dict[str, dict[str, object]]]:
    """Return the national doctrine plus a receipt of effective overrides."""

    fields_by_name = {field.name for field in fields(UKNationalSolveDoctrine)}
    unknown = sorted(set(overrides) - fields_by_name)
    if unknown:
        raise ValueError(
            "unknown UK national doctrine field(s) "
            f"{unknown}; frozen fields are {sorted(fields_by_name)}."
        )
    frozen = sorted(set(overrides) - _OVERRIDABLE_FIELDS)
    if frozen:
        raise ValueError(
            "UK national doctrine field(s) are reviewed constants, not knobs: "
            f"{frozen}; overridable fields are {sorted(_OVERRIDABLE_FIELDS)}."
        )
    doctrine = replace(UK_NATIONAL_SOLVE_DOCTRINE, **overrides)
    receipt: dict[str, dict[str, object]] = {}
    for name in sorted(_OVERRIDABLE_FIELDS):
        default = getattr(UK_NATIONAL_SOLVE_DOCTRINE, name)
        effective = getattr(doctrine, name)
        if effective != default:
            receipt[name] = {"default": default, "effective": effective}
    return doctrine, receipt


def uk_national_target_loss_weights(
    families: Sequence[str],
    *,
    rule: str = UK_NATIONAL_TARGET_WEIGHT_RULE,
    contract_target_ids: Sequence[str | None] | None = None,
) -> np.ndarray | None:
    """The declared target-weight vector for one compiled register.

    ``uniform`` returns ``None`` — the kernel's own equal weighting, and the
    identity this doctrine shipped with. ``family_equal`` gives each declared
    family one equal share of the objective, divided evenly among its
    members, so an over-supplied family cannot outvote the rest of the
    surface by sheer count. ``loss_family_equal`` does the same over loss
    families (:func:`~microcosm.build.uk_runtime.loss_families.uk_loss_families`),
    and needs each row's
    ``contract_target_ids`` entry to place the rows of a split family.
    ``loss_family_sized`` is ``loss_family_equal`` with each loss family's
    share sized by its row count to the power
    :data:`~microcosm.build.uk_runtime.loss_families.UK_LOSS_FAMILY_SIZE_POWER`.

    The vector is derived from the compiled register's declared families and
    contract targets and nothing else: it is a rule, not a per-target vector,
    which is the property the local doctrine requires of any weighting.
    """

    if rule not in _ALLOWED_TARGET_WEIGHT_RULES:
        raise ValueError(
            f"target_weight_rule must be one of {_ALLOWED_TARGET_WEIGHT_RULES}, "
            f"got {rule!r}."
        )
    if rule == "uniform":
        return None
    labels = [str(family) for family in families]
    if not labels:
        raise ValueError(f"{rule} weighting requires a non-empty register.")
    if any(not label for label in labels):
        raise ValueError(f"every target must declare a family for {rule}.")
    if rule in _LOSS_FAMILY_RULES:
        if contract_target_ids is None:
            raise ValueError(
                f"{rule} needs each row's contract target to place the rows of a "
                "split family."
            )
        labels = uk_loss_families(labels, contract_target_ids)
    # The arithmetic is the shared rule's; this rule reads no target value.
    return target_loss_weights_for_rule(
        TargetLossRows(values=np.zeros(len(labels)), levels=labels),
        UK_NATIONAL_TARGET_WEIGHT_RULE_DECLARATIONS[rule],
    )
