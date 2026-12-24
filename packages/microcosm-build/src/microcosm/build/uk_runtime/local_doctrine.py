"""UK local solve doctrine: one uniform operator, declared bounds (#495).

The doctrine adjudicated on the microcosm#492/#493 lane: **no per-target
calibration knobs**. The UK local solve is one operator over the whole
area x metric surface — the canonical capped relative-error loss on the
default target-defined scales, uniform target weights, one declared loss
cap, one declared weight-ratio stretch bound. A miss is local-support work
(rows, clones, ladder coverage) or target work (fix or fence the target),
never a knob.

This module declares the release path's reviewed bounds. The solve surface
that consumes them is the rowwise doctrine solve
(:func:`microcosm.build.uk_runtime.local_rowwise.solve_uk_rowwise_weights_under_doctrine`);
it exposes no per-target parameters — the refusal is structural, not a
runtime flag — and every solve carries the microcosm#492 past-cap census so
written-off rows are first-class diagnostics. The pre-ladder stacked
research harness was removed with microcosm#612 increment 2.

The declared values below are the current reviewed contract. Revising either
constant is a doctrine change: it must edit this module (and the pinned
test), which forces review. The microcosm#493 one-stretch-contract
adjudication may revise ``UK_LOCAL_MAX_WEIGHT_RATIO``; the first calibrated
rowwise candidate review (#495 increment 6) adjudicates the cap against
measured fit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from types import MappingProxyType

import numpy as np

__all__ = [
    "UK_LOCAL_CLONE_COUNT",
    "UK_LOCAL_FRS_YEARS",
    "UK_NATIONAL_FRS_YEARS",
    "UK_LOCAL_DATASET_HOUSEHOLDS",
    "UK_LOCAL_L0_SEARCH_FLOOR",
    "UK_LOCAL_MAX_WEIGHT_RATIO",
    "UK_LOCAL_ROW_METADATA_RULES",
    "UK_LOCAL_SIZE_BASELINE_PI_FLOOR",
    "UK_LOCAL_SIZE_REFIT_L2_ANCHOR",
    "UK_LOCAL_SIZE_REFIT_L2_BASIS",
    "UK_LOCAL_SIZE_REFIT_L2_LAMBDA",
    "UK_LOCAL_SIZE_SELECTION_PI_HI",
    "UK_LOCAL_SOLVE_DOCTRINE",
    "UK_LOCAL_SOLVE_EPOCHS",
    "UK_LOCAL_TARGET_LOSS_CAP",
    "UK_LOCAL_TARGET_WEIGHT_RULE",
    "UK_LOCAL_TARGET_WEIGHT_RULES",
    "UKLocalSolveDoctrine",
    "uk_local_doctrine_with_overrides",
    "uk_local_size_doctrine",
    "uk_local_target_loss_weights",
]

#: Declared uniform loss cap for the UK local solve (scaled absolute
#: relative-error units on the default target-defined scales).
UK_LOCAL_TARGET_LOSS_CAP = 10.0

#: Declared weight-ratio stretch bound for the UK local solve.
#:
#: microcosm#762 A3 adjudication (2026-09-03, receipts R8–R10 in
#: ``experiments/762-uk-rowwise-candidate-receipts.md``): 10.0, measured
#: against 100.0 and 20.0 on spine-m at K=10 under both weighting rules.
#: Tightening 100 → 10 left the final loss and every family's within-10 %
#: share unchanged to a tenth of a point; the extra stretch bought weight
#: concentration, not fit (max/median 312 → 105 under ``uniform``, 1,014 →
#: 578 under ``grain_equal``), and 10 was the only bound at which any run
#: cleared the ESS ≥ 50 support floor. It is also the national doctrine's
#: bound, so the two UK solves now agree. The #493 record (2026-08-07) had
#: held 100.0 explicitly as the inherited, not-yet-measured value pending
#: this review. Any revision must edit this constant and its pinned test.
UK_LOCAL_MAX_WEIGHT_RATIO = 10.0

#: Declared target-weighting rule for the UK local solve.
#:
#: microcosm#762 A2 adjudication (2026-09-03, receipts R6–R10):
#: ``grain_equal`` — the national rows, the constituency rows and the
#: local-authority rows take one equal share of the loss each, uniform
#: within. Under ``uniform`` the 364 national rows are 1.8 % of the 20,480-
#: row matrix and are effectively ignored (78 % within 10 %; OBR aggregates
#: 43 %); ``grain_equal`` holds them at 92–93 % for about two points of
#: census-household and tenure fit. ``uniform`` stays a receipted override.
#:
#: microcosm#1124 (PR #1163 experiments on the K=25 pool, and the K=25 /
#: 100,000-household build of 2026-10-11): ``nation_grain_family_equal_sqrt_count``
#: — each grain's loss share is split equally across its target families
#: (national rows by nation as a fourth grain), and count rows within a
#: family by the square root of their count. Under ``grain_equal`` the 662
#: HMRC rows took 18.9 % of the loss and the size selection kept a lone-person
#: share of 23 % against the dense solve's 28.6 %; under this rule the selection
#: keeps the composition (28.8 %) and the Northern Ireland share (2.73 %). It
#: dilutes the HMRC top-income bands, which is where the national misses
#: remain (microcosm#1123). ``grain_equal`` and ``uniform`` stay receipted
#: overrides; the other row-metadata rules too.
#:
#: ``nation_nested_loss_family_sized_sqrt_count`` is that rule with the SPI's
#: national rows in their loss families, one budget per family across the
#: national and nation_region grains, and each family's share inside a grain
#: sized by its row count. Through the size chain on the stored problem of
#: the K=5 pooled dense build (microcosm#1765, December 2026) it took the
#: national rows past 25% from 10 to 0 and the local rows past 25% from 27
#: to 15; three draws of the earlier rule gave 10-11 and 27-29. It lowered
#: the effective sample size by 2% and the selection's lone-person share
#: from 28.96% to 28.73%, against a census 29.58%.
#: ``nation_grain_family_equal_sqrt_count`` stays a receipted override.
UK_LOCAL_TARGET_WEIGHT_RULE = "nation_nested_loss_family_sized_sqrt_count"

#: The grain a local row's loss share is taken in, where it is not its own.
#: Scotland's 18 BRMA rent rows weigh inside the local-authority grain, in
#: its private-rent family: a grain of their own would take a fifth of the
#: loss for 18 rows and dilute the local energy and bus families below their
#: floors (microcosm#1262). Every rule maps through it, ``grain_equal``
#: included (the #1305 review).
UK_LOCAL_WEIGHT_GRAIN: Mapping[str, str] = MappingProxyType({"brma": "la"})


def uk_weight_grains(grain_labels: Sequence[str]) -> list[str]:
    """Each row's weighting grain: its own, or the one it weighs inside."""

    return [UK_LOCAL_WEIGHT_GRAIN.get(str(label), str(label)) for label in grain_labels]


#: The least share of the dense solve's loss weight a named family must carry
#: (microcosm#1207, ruling of 2026-10-14: a check on the rule, never a change
#: to its arithmetic). Under the doctrine's rule DESNZ's local energy is one of
#: nine local-authority families (about 2.8 % of the loss) and the BUS01 region
#: journeys one of the nation and region families (seventeen at the ruling,
#: about 1.5 %); a surface or a rule that dilutes either below its floor is
#: refused before the solve runs. Families are the census families (local) and
#: the register families (national), as the rule reads them. María's ruling of
#: 2026-10-15: 2.5 % and 1.25 %, checked under the doctrine's row-metadata
#: rules only (the ``uniform`` and ``grain_equal`` overrides carry no family
#: and stay usable for experiments; a release candidate refuses them anyway).
#: María's ruling of 2026-11-16 ("Lower the floor") takes bus to 1.15 %:
#: binding England's PIP cases by age (her call 7 of 2026-11-11) made
#: ``dwp_pip`` the twenty-first nation and region family of the dense surface,
#: so the bus journeys' share fell from 1/20 to 1/21 of that grain's quarter
#: (1.25 % to about 1.19 %). 1.15 % admits twenty-one families and refuses a
#: twenty-second, so the next family bound at that grain comes back for a
#: ruling. María's ruling of 2026-12-07 (microcosm#1765) makes the floors
#: report-only: the solve's receipt records each floored family's share and
#: whether it meets its floor, nothing is refused, and the fit gate judges
#: the family's rows. A family's pull shows in how well its rows fit, not in
#: its share of the loss.
UK_LOCAL_FAMILY_LOSS_SHARE_FLOORS: Mapping[str, float] = MappingProxyType(
    {
        "domestic_energy": 0.025,
        "dft_bus_journeys": 0.0115,
    }
)

#: Declared solve length for the UK local solve (Adam epochs).
#:
#: microcosm#762 adjudication (2026-09-03, receipt R10): 1500, María's
#: ruling, matching the national certified-cut posture. The solver has no
#: stopping criterion; at 512 the loss was still falling 2–6 % per 128
#: epochs, at 1500 it is 0.4 % (``uniform``) / 2.8 % (``grain_equal``).
#:
#: microcosm#1124: 2000, the length every #1124 measurement ran at (the
#: 2026-10-06 and 2026-10-11 builds and the #1163 experiments). On the
#: 2026-10-11 build's stored trajectories the dense solve's best loss by
#: epoch 1500 is 3.5 % above its best by 2000, and the size search is still
#: falling at 2000 (7.5 % above at 1500); the refit is within 0.2 % of its
#: best by epoch 500. The K=15 rebuild re-measures it per stage.
UK_LOCAL_SOLVE_EPOCHS = 2000

#: Declared clone count K for the UK local candidate (rows per spine
#: household through the OA ladder).
#:
#: microcosm#762 adjudication (2026-09-03, receipt R9): 15. Smaller K left
#: target cells without supporting households and constituencies under the
#: ESS floor; K=15 cleared the floor at unchanged fit and flat memory
#: (receipts R8-R10 in experiments/762-uk-rowwise-candidate-receipts.md).
#:
#: microcosm#1124 (ruling of 2026-10-13): stays 15. Across the dense pools of
#: the uk-dataset-evaluation reports (``55k-candidates`` and ``55k-rebuild`` at
#: K=15, ``55k-k20`` at K=20, ``k25-60k`` and ``k25-100k`` at K=25), more clones
#: did not lift the weakest seat's support, and the 100,000-household draw's
#: support gain on the K=25 pool came from the size settings below, not from
#: K. The K=15 / 150,000-household release build (microcosm#1301) re-measures
#: it.
#:
#: microcosm#1765 (plan decision 5; María's ruling of 8 December 2026): 5.
#: The local line now pools three FRS years (:data:`UK_LOCAL_FRS_YEARS`),
#: whose end-user files hold 58,087 households against 16,288 in 2024-25
#: alone. K = round(15 x 16,288 / 58,087) = 4, the plan's default, kept the
#: candidate count near the one K=15 gave on one year (232,348 against
#: 244,320). But a group that grew over the three years, such as Universal
#: Credit claimants, has fewer source households in the older years, so at
#: K = 4 it had fewer candidate copies than at K=15 on one year (measured on
#: the spine of the first pooled local build, B3). K = 5 gives such groups
#: about as many copies as K=15 on one year, and every household about a
#: fifth more candidates (290,435 against 244,320). Each source household
#: takes fewer clones, but there are 3.6 times as many of them. The first
#: pooled local build at K = 5 measures support and ESS.
UK_LOCAL_CLONE_COUNT = 5

#: The FRS vintages each release line pools (microcosm#1765, decision 7: the
#: recipes name their years, so a new pin moves a release only through a
#: reviewed edit here). The national line reads the anchor alone, at one
#: clone. The local line pools 2022-23, 2023-24 and 2024-25 at
#: :data:`UK_LOCAL_CLONE_COUNT`. The spine's release-candidate guard and the
#: dense build's binding hold a release to exactly these years at its K.
UK_NATIONAL_FRS_YEARS: tuple[str, ...] = ("2024_25",)
UK_LOCAL_FRS_YEARS: tuple[str, ...] = ("2022_23", "2023_24", "2024_25")

#: Target-weighting rules that read more row metadata than the grain
#: (microcosm#1124): the row's target family, its geography and its value
#: basis. They are computed in :mod:`microcosm.build.uk_runtime.target_weights`
#: from one row-aligned carrier, and each is a declared function of that
#: metadata, never a per-target vector. The ``nation_nested_loss_family_*``
#: rules also read the national row's contract target, for its loss family.
#: ``nation_nested_loss_family_sized_sqrt_count`` is the doctrine's rule; the
#: others are receipted overrides, which a release candidate refuses like any
#: rule but the default.
UK_LOCAL_ROW_METADATA_RULES = (
    "grain_family_equal",
    "grain_family_equal_sqrt_count",
    "nation_grain_family_equal",
    "nation_grain_family_equal_sqrt_count",
    "nation_nested_loss_family_sqrt_count",
    "nation_nested_loss_family_sized_sqrt_count",
)
#: The closed target-weighting vocabulary of the UK local solve.
UK_LOCAL_TARGET_WEIGHT_RULES = ("uniform", "grain_equal", *UK_LOCAL_ROW_METADATA_RULES)

#: Declared defaults of a sized (``--dataset-households``) local build, applied
#: when the request leaves them unset (microcosm#1124; PR #1163's
#: ``SAN_f0.5_u0.022`` and the 2026-10-11 K=25 / 100,000-household build):
#: the exact-k draw's inclusion-probability ceiling, the refit's
#: Horvitz–Thompson baseline floor, and a chi-square L2 penalty on the refit's
#: weights toward their uniform mean. The penalty is a Kish-ESS control (with
#: a uniform anchor it equals n / ESS − 1, so its λ means the same at any
#: size); λ is 10⁻² times the doctrine rule's loss ratio to ``grain_equal``
#: (2.1575). A sized release candidate must use exactly these settings at
#: :data:`UK_LOCAL_DATASET_HOUSEHOLDS`. The microcosm#1301 amendment keeps all
#: of them at 150,000 households.
UK_LOCAL_SIZE_SELECTION_PI_HI = 0.5
UK_LOCAL_SIZE_BASELINE_PI_FLOOR = 0.5
UK_LOCAL_SIZE_REFIT_L2_LAMBDA = 0.0215748772773509
UK_LOCAL_SIZE_REFIT_L2_ANCHOR = "uniform"
UK_LOCAL_SIZE_REFIT_L2_BASIS = "chi_square"

#: The household count a sized local release ships. The microcosm#1124
#: ruling of 2026-10-13 made the local release the exact-k selection from the
#: K-clone pool at a declared size, then 100,000 households; the pool itself
#: is too large for one engine and for the consumers who load the file.
#:
#: microcosm#1124 as amended for microcosm#1301: 150,000 households, at K=15
#: and with the size settings above. 100,000 was out of reach at K=15 under
#: the solver's floor penalty of 1e-7 (the size search's open mass there was
#: about 94,500), hence also :data:`UK_LOCAL_L0_SEARCH_FLOOR`. The
#: publication requirements are the dense line's: every release-blocking
#: gate passed, on signed reviewed exclusions where it needs them, and the
#: pre-flight. The rotated holdout and the incumbent-surface comparison are
#: opt-in diagnostics, no longer requirements; a release without them
#: records the limitations it does not claim. A release candidate may also
#: be unsized (the whole pool); any other size stays candidate-only.
UK_LOCAL_DATASET_HOUSEHOLDS = 150_000

#: The lowest L0 penalty the local size search may probe (microcosm#1301).
#: The solver's default bracket starts at 1e-7, where the K=15 pool's open
#: mass stopped short of 100,000 households; 1e-10 sits about two decades
#: below where a 150,000-household search is expected to settle (1.3e-8 to
#: 5e-8, extrapolated from the 100,000-household probes). Only the UK size
#: search runs under it (``dataset_size.uk_size_search_bracket``, whose
#: ceiling stays the solver's); every other caller, and the US contract that
#: records the solver's bracket, keep the default. The size receipt records
#: the bracket each search ran under and the pre-flight checks it. It has no
#: command-line setting, so it is not part of :func:`uk_local_size_doctrine`.
UK_LOCAL_L0_SEARCH_FLOOR = 1e-10


def uk_local_size_doctrine() -> dict[str, object]:
    """The settings a sized local release candidate must carry, by name."""

    return {
        "dataset_households": UK_LOCAL_DATASET_HOUSEHOLDS,
        "selection_pi_hi": UK_LOCAL_SIZE_SELECTION_PI_HI,
        "baseline_pi_floor": UK_LOCAL_SIZE_BASELINE_PI_FLOOR,
        "refit_l2_lambda": UK_LOCAL_SIZE_REFIT_L2_LAMBDA,
        "refit_l2_anchor": UK_LOCAL_SIZE_REFIT_L2_ANCHOR,
        "refit_l2_basis": UK_LOCAL_SIZE_REFIT_L2_BASIS,
        # The selection (search) stage carries no L2 penalty.
        "selection_l2": None,
    }


_ALLOWED_SCALE_RULES = (
    "default_target_loss_scales",
    "default_target_loss_scales_with_family_floors",
)
_ALLOWED_TARGET_WEIGHT_RULES = UK_LOCAL_TARGET_WEIGHT_RULES
_OVERRIDABLE_FIELDS = frozenset({"target_weight_rule"})


@dataclass(frozen=True)
class UKLocalSolveDoctrine:
    """The declared, reviewed bounds of the uniform UK local solve operator.

    ``scale_rule`` and ``target_weight_rule`` are closed vocabularies: the
    admissible scale rules are the canonical target-defined default and that
    default with the reviewed per-family floors (microcosm#1240), and
    the admissible target weightings are ``uniform``, ``grain_equal`` and the
    row-metadata rules of :data:`UK_LOCAL_ROW_METADATA_RULES`, of which
    ``nation_nested_loss_family_sized_sqrt_count`` is the reviewed default and the
    rest are receipted overrides. Any other
    weighting would be a new reviewed rule name here — never a per-target
    vector.
    """

    target_loss_cap: float = UK_LOCAL_TARGET_LOSS_CAP
    max_weight_ratio: float | None = UK_LOCAL_MAX_WEIGHT_RATIO
    #: microcosm#1240 review: the default rule with the family floors of
    #: ``target_weights.UK_LOCAL_LOSS_SCALE_FLOORS``.
    scale_rule: str = "default_target_loss_scales_with_family_floors"
    target_weight_rule: str = UK_LOCAL_TARGET_WEIGHT_RULE

    def __post_init__(self) -> None:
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


#: The reviewed doctrine instance every release-path solve uses.
UK_LOCAL_SOLVE_DOCTRINE = UKLocalSolveDoctrine()


def uk_local_target_loss_weights(
    grain_labels: Sequence[str],
    *,
    rule: str,
) -> np.ndarray | None:
    """Derive doctrine weights from row-grain labels, never target knobs.

    Only the grain rules (``uniform``, ``grain_equal``) are computable from
    grain labels alone; a row-metadata rule refuses here and is computed by
    :func:`microcosm.build.uk_runtime.target_weights.uk_target_loss_weights_for_rows`.
    """

    if rule not in _ALLOWED_TARGET_WEIGHT_RULES:
        raise ValueError(
            f"target_weight_rule must be one of {_ALLOWED_TARGET_WEIGHT_RULES}, "
            f"got {rule!r}."
        )
    if rule in UK_LOCAL_ROW_METADATA_RULES:
        raise ValueError(
            f"target_weight_rule {rule!r} derives from row metadata (grain, "
            "family, geography and value basis), not grain labels alone; compute "
            "it with microcosm.build.uk_runtime.target_weights."
            "uk_target_loss_weights_for_rows."
        )
    if rule == "uniform":
        return None
    from microcosm.build.uk_runtime.national_doctrine import (
        uk_national_target_loss_weights,
    )

    return uk_national_target_loss_weights(
        uk_weight_grains(grain_labels), rule="family_equal"
    )


def uk_local_doctrine_with_overrides(
    doctrine: UKLocalSolveDoctrine,
    overrides: Mapping[str, object],
) -> tuple[UKLocalSolveDoctrine, dict[str, dict[str, object]]]:
    """Apply the sole reviewed local override and return its receipt."""

    if not isinstance(doctrine, UKLocalSolveDoctrine):
        raise TypeError("doctrine must be a UKLocalSolveDoctrine instance.")
    fields_by_name = {field.name for field in fields(UKLocalSolveDoctrine)}
    unknown = sorted(set(overrides) - fields_by_name)
    if unknown:
        raise ValueError(
            f"unknown UK local doctrine field(s) {unknown}; frozen fields are "
            f"{sorted(fields_by_name)}."
        )
    frozen = sorted(set(overrides) - _OVERRIDABLE_FIELDS)
    if frozen:
        raise ValueError(
            "UK local doctrine field(s) are reviewed constants, not knobs: "
            f"{frozen}; overridable fields are {sorted(_OVERRIDABLE_FIELDS)}."
        )
    effective_doctrine = replace(doctrine, **overrides)
    receipt: dict[str, dict[str, object]] = {}
    for name in sorted(_OVERRIDABLE_FIELDS):
        default = getattr(doctrine, name)
        effective = getattr(effective_doctrine, name)
        if effective != default:
            receipt[name] = {"default": default, "effective": effective}
    return effective_doctrine, receipt
