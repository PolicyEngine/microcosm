"""The calibration solver: targets -> calibrated weights on a Frame.

:func:`calibrate` is the representation operator. It compiles a
:class:`~microcosm.calibrate.target.TargetSet` against a
:class:`~microcosm.frame.Frame` (:mod:`microcosm.calibrate.matrix`), then optimizes
the weight vector of ``weight_entity`` to minimize fixed-scale weighted MAPE

    ``weighted_mean(abs((A @ w - b) / s))``

where ``s`` is a per-target scale fixed before optimization. By default,
``s = max(abs(b), 1)``: the loss is measured against the administrative target
value, while zero-valued targets use one unit in their measure basis.

The default ``method="adam"`` optimizes with torch's Adam over the
**log-weights** (so weights stay strictly positive by construction).
``method="prox"`` uses proximal gradient on raw non-negative weight ratios for
the nonsmooth L1 selection path. It returns a
:class:`CalibrationResult` carrying a new frame whose ``weight_entity`` weights
are :class:`~microcosm.frame.WeightKind.CALIBRATED`, per-target diagnostics, and
the loss trajectory.

Declared options, each a real feature (and each its own test):

- ``mass="free"`` (default) lets the total weight move to fit the targets;
  ``mass="conserve"`` projects every step's weights back to the input total, so
  the calibrated population conserves the starting mass exactly.
- ``max_weight_ratio`` is a **hard** per-record bound: no calibrated weight may
  exceed ``max_weight_ratio * initial_weight``. It is clamped after every step —
  the documented guard against the tail "landmine" (a rare high-value,
  near-zero-weight donor whose weight detonates on reweight and blows up an
  aggregate). The bound is against the frame's weights, never against a warm
  start, so a stage whose frame carries an earlier stage's weights bounds
  against those (:mod:`microcosm.calibrate.weight_bound` states the contract).
- ``max_weight_reference`` (opt-in) bounds against a declared weight for each
  record instead: no calibrated weight may exceed
  ``max_weight_ratio * max_weight_reference``. A record that starts heavier
  than the others then gets no larger a bound for it. The starting weights,
  the mass and the L2 anchor stay the frame's.
- ``target_records`` turns on hard-concrete L0 gates
  (:mod:`microcosm.calibrate.gates`) with **budget control**: the solver searches
  ``l0_lambda`` (a bisection on its log) so the achieved non-zero count tracks
  ``target_records``, and reports the penalty it settled on — the
  generate-big-then-prune path. A supplied ``l0_lambda`` is the search's warm
  start. ``budget_search_bracket`` bounds the penalties it may probe (default
  ``[1e-7, 10]``); a warm start outside it is refused, never clamped.
- ``l0_lambda`` alone (no ``target_records``) prunes at a fixed penalty: ``> 0``
  gates the pool, ``0.0`` keeps every record. It is the sole control when no
  budget is given.
- ``l1_lambda`` adds a proximal L1 penalty on
  ``mean(weight / initial_weight)`` under ``method="prox"``. The soft-threshold
  step can send unneeded records to exact zero, so L1 is a sparse selection path
  with a clear objective coefficient.
- ``l2_lambda`` adds an experimental soft concentration penalty on
  ``mean((pre_gate_weight / initial_weight) ** 2)``. With no L0 gates this is
  the realized weight ratio; with L0 gates it intentionally penalizes the
  latent pre-gate weight so a nearly closed gate cannot hide an exploding
  ``log_w``. It is cleanest as an ESS/design-effect knob under
  ``mass="conserve"``; ``max_weight_ratio`` remains the hard safety bound.
  This penalty is only implemented by ``method="adam"``. In the two-stage
  :func:`calibrate_l0_refit` path it applies to both stages unless
  ``refit_l2_lambda`` overrides the refit stage, whose weights that function
  returns.
- ``l2_basis`` selects the penalty's functional form. ``"record"`` (default)
  is the record-weighted ``mean(r ** 2)`` above, ``r = w / anchor``. Under
  ``mass="conserve"`` its target-free minimizer is ``w ∝ anchor ** 2``, and
  ``r = 0`` is each record's cheapest value, so it spreads weight without
  anchoring to the design. ``"chi_square"`` is GREG's anchor-weighted
  chi-square distance ``sum(anchor * (r - 1) ** 2) / sum(anchor)``
  (``= sum((w - anchor) ** 2 / anchor) / sum(anchor)``): zero exactly at
  ``w = anchor`` and nonnegative everywhere. With no targets and no binding
  cap its minimizer is ``w = anchor`` under ``mass="free"`` and the anchor
  rescaled to the input total under ``mass="conserve"`` (the anchor itself
  when it is the initial weights), so ``l2_lambda`` trades target fit against
  distance from the design weights: penalized ("ridge") calibration, the soft
  form of GREG.
- ``mass_parametrization`` selects how ``mass="conserve"`` holds the total
  under Adam: the historical per-step uniform log shift (``"projection"``,
  default) or ``w = total * softmax(log_w)`` (``"softmax"``), whose gradient
  already has its mass-constraint component removed.

An explicit exact-k frozen refit requires the selected records' aligned marginal
inclusion probabilities ``q_i`` and benchmarks them with Horvitz--Thompson
weights ``w_i / q_i``. For selection indicator ``I_i``,
``E[I_i * w_i / q_i] = w_i``, so their sum is design-unbiased for full-pool
mass. Because that mass is known, the realized weights are subsequently
projected to the exact control total while preserving the relative allocation
defined by ``w_i / q_i``. This normalized benchmark is the optimizer's initial
weight, so ``max_weight_ratio`` scales its inclusion-aware allocation. Constant
``q`` reduces algebraically to the previous known-total ratio rescale. The
legacy thresholded L0 refit does not perform this normalization and remains
unchanged.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from microcosm.calibrate.exact_k import (
    BOUNDARY_MASS_SHORT,
    BOUNDARY_SHORT_OF_DRAW,
    CERTAINTIES_EXCEED_K,
    FEASIBLE,
    assert_exact_k_support,
    exact_k_design_feasibility,
)
from microcosm.calibrate.initialization import GateInitialization
from microcosm.calibrate.matrix import (
    CalibrationProblem,
    SkippedTarget,
    build_constraint_matrix,
)
from microcosm.calibrate.stored_rows import (
    StoredTargetRows,
    build_constraint_matrix_from_rows,
)
from microcosm.calibrate.target import TargetSet
from microcosm.frame import Frame, MassChange, WeightKind, Weights

if TYPE_CHECKING:
    # Torch is imported by the functions that use it, so importing this
    # module (as every importer of microcosm.calibrate does) does not import it.
    import torch

    from microcosm.calibrate.gates import HardConcrete

__all__ = [
    "calibrate",
    "calibrate_l0_refit",
    "rebuild_calibration_result",
    "refit_l0_selection",
    "solve_constraint_system",
    "default_target_loss_scales",
    "chi_square_distance",
    "effective_sample_size",
    "relative_error_loss",
    "CalibrationResult",
    "L0RefitResult",
    "TargetDiagnostic",
    "FREE_MASS",
    "CONSERVE_MASS",
    "L2_BASIS_RECORD",
    "L2_BASIS_CHI_SQUARE",
    "L2_BASES",
    "MASS_PARAMETRIZATION_PROJECTION",
    "MASS_PARAMETRIZATION_SOFTMAX",
    "MASS_PARAMETRIZATIONS",
]

#: ``mass="free"`` — the total weight may move to fit the targets (the default).
FREE_MASS = "free"

#: ``mass="conserve"`` — project the weights to the input total every step, so
#: the calibrated population conserves the starting mass exactly.
CONSERVE_MASS = "conserve"

#: ``l2_basis="record"`` — the historical record-weighted penalty
#: ``mean((w / anchor) ** 2)`` (the default). Its mass-conserved, target-free
#: minimizer is ``w ∝ anchor ** 2``; ``w -> 0`` is each record's cheapest value.
L2_BASIS_RECORD = "record"

#: ``l2_basis="chi_square"`` — the anchor-weighted chi-square distance
#: ``sum(anchor * (w / anchor - 1) ** 2) / sum(anchor)``, GREG's distance
#: function. Zero exactly at ``w = anchor``; its target-free minimizer is
#: ``w ∝ anchor``, and a record's collapse toward zero costs ``anchor_i``.
L2_BASIS_CHI_SQUARE = "chi_square"

L2_BASES = frozenset({L2_BASIS_RECORD, L2_BASIS_CHI_SQUARE})

#: ``mass_parametrization="projection"`` (the default) — the historical
#: ``mass="conserve"`` scheme: Adam steps the log-weights, then every step
#: clamps them to the ratio cap and shifts them uniformly back to the input
#: total. Adam divides each coordinate's gradient by its running RMS (plus
#: ``eps``) before that shift. When every record's gradient has the same sign
#: and is well above ``eps``, the steps are all about ``lr`` and the shift
#: cancels them, so the iterate can stall away from the constrained optimum;
#: every target missing on the same side produces that. Measured on small
#: problems in docs/calibration-l2-basis.md; how much it matters at a given
#: scale is an empirical question that document answers for the ACS release.
MASS_PARAMETRIZATION_PROJECTION = "projection"

#: ``mass_parametrization="softmax"`` — ``w = total * softmax(log_w)``, so
#: the input total holds by construction and autograd hands Adam the
#: gradient with its component along the mass constraint already removed.
#: For a smooth objective that reduced gradient vanishes at the constrained
#: optimum, which the projection scheme's full gradient does not; with the
#: capped-MAPE kink Adam still oscillates there on the scale of ``lr``, as it
#: does under ``mass="free"``. After every step the log-weights are projected
#: exactly onto the capped simplex (:func:`_project_softmax_log_weights_`),
#: and the closing float64 projection is shared with ``"projection"``.
MASS_PARAMETRIZATION_SOFTMAX = "softmax"

MASS_PARAMETRIZATIONS = frozenset(
    {MASS_PARAMETRIZATION_PROJECTION, MASS_PARAMETRIZATION_SOFTMAX}
)

#: Active-set rounds the softmax cap projection takes before it finishes with
#: a sort. Each round is one pass over the records and only ever adds records
#: to the capped set, so the rounds alone are exact and finite, but an
#: adversarial input can need one per record. The sort bounds that worst case
#: at ``O(n log n)``. On the ACS local release (1.59M records, a 5x cap) every
#: step of two full-scale solves settled in one to three rounds
#: (experiments/us-acs-local-l2-basis-20260928/results/exact_cap.md).
_SOFTMAX_CAP_ACTIVE_SET_ROUNDS = 8

#: Threshold below which a weight counts as pruned (a "zero") when reporting the
#: non-zero record count for the L0 path. Relative to the *initial* mean weight.
_PRUNE_REL_ATOL = 1e-6

#: Bracket for the ``l0_lambda`` budget search (Finding 3). The achieved non-zero
#: count is monotone decreasing in ``l0_lambda``; this bracket spans
#: "essentially no pruning" to "prune almost everything" across sparse-weight
#: regimes. The search bisects on ``log10(l0_lambda)`` inside it. It is the
#: default of ``calibrate(budget_search_bracket=...)``; a caller whose pool
#: needs a smaller penalty passes its own bracket (microcosm#1301: the UK
#: local size search at K=15 and 150,000 households, whose open mass at
#: 1e-7 falls short of the budget).
_L0_SEARCH_LO = 1e-7
_L0_SEARCH_HI = 1e1
DEFAULT_L0_SEARCH_BRACKET: tuple[float, float] = (_L0_SEARCH_LO, _L0_SEARCH_HI)

#: Two penalties within this many decades of each other are one probe: the
#: search never spends an optimization on a penalty it has already measured
#: (microcosm#1301: the 100,000-household search re-ran 1e-7 on a bracket that
#: had collapsed onto the floor).
_L0_SAME_PROBE_DECADES = 1e-6

#: Why a ``target_records`` budget search stopped, as both its receipt and its
#: closing ``budget_search_done`` event record it. A run within tolerance (and
#: drawable, when the search asks) stops on ``acceptable_within_tolerance``.
#: Otherwise the search names what ended it: a probe on the lower (upper)
#: bound of the bracket that still asks for a smaller (larger) penalty is
#: ``search_floor_reached`` (``search_ceiling_reached``), since no penalty
#: inside the bracket moves the measure further that way; a bracket narrowed
#: onto an already-probed penalty is ``bracket_exhausted``; and a search that
#: spent every probe is ``budget_exhausted``.
BUDGET_STOP_ACCEPTABLE = "acceptable_within_tolerance"
BUDGET_STOP_EXHAUSTED = "budget_exhausted"
BUDGET_STOP_FLOOR = "search_floor_reached"
BUDGET_STOP_CEILING = "search_ceiling_reached"
BUDGET_STOP_BRACKET = "bracket_exhausted"

#: Number of outer iterations (full optimizations) the budget search may spend
#: bisecting ``l0_lambda``. Each iteration is one ``_optimize`` run, so this caps
#: the search's cost at ``budget_iters`` optimizations; ~10 bisection steps cut
#: the ``log10`` bracket by 2^10, far finer than the count is resolvable.
_DEFAULT_BUDGET_ITERS = 10

#: Warm start (microcosm#1115): with a user-supplied ``initial_lambda`` the
#: budget search probes it first and, when that probe misses, brackets the
#: budget within this many decades of it before interpolating, instead of
#: re-bisecting the whole search bracket. Half a decade (a factor 3.16 either
#: way) covers the drift of a re-solved pool; a miss beyond it hands the
#: search the rest of the bracket on that side.
_L0_WARM_SPAN_DECADES = 0.5
#: What the ``target_records`` budget search measures against the budget.
BUDGET_BASIS_NONZERO_COUNT = "nonzero_count"
BUDGET_BASIS_OPEN_PROBABILITY_MASS = "open_probability_mass"
BUDGET_BASES = frozenset(
    {BUDGET_BASIS_NONZERO_COUNT, BUDGET_BASIS_OPEN_PROBABILITY_MASS}
)

# Per-target contribution cap for weighted MAPE. A target can contribute at most
# a 1000% scaled miss to the objective.
_DEFAULT_TARGET_LOSS_CAP = 10.0


@dataclass(frozen=True)
class TargetDiagnostic:
    """Per-target calibration diagnostics.

    Attributes:
        name: The target's ``"name@period"`` row label.
        target: The sum target value aimed at; this is the compiled right-hand
            side ``b``.
        initial_estimate: The achieved aggregate under the input weights —
            ``row @ w0``.
        final_estimate: The achieved aggregate under the calibrated weights —
            ``row @ w``.
        relative_error: ``(final_estimate - target) / target`` (or
            ``final_estimate - target`` when ``target`` is zero, since the
            relative form is undefined there).
        within_tolerance: Whether ``|final_estimate - target|`` is within the
            target's declared tolerance. ``None`` when the target declared no
            tolerance.
    """

    name: str
    target: float
    initial_estimate: float
    final_estimate: float
    relative_error: float
    within_tolerance: bool | None


@dataclass(frozen=True)
class CalibrationResult:
    """The output of :func:`calibrate`.

    Attributes:
        frame: A new :class:`~microcosm.frame.Frame` whose ``weight_entity``
            weights are :class:`~microcosm.frame.WeightKind.CALIBRATED`, or
            ``None`` when :func:`calibrate` ran with ``return_frame=False``
            (or a caller dropped the frame with :func:`dataclasses.replace`).
            Under pandas copy-on-write it shares the input frame's column
            memory (:meth:`~microcosm.frame.Frame.with_weights` does not copy
            tables).
        weight_entity: The entity whose weights were calibrated.
        weights: The calibrated weight values (also on :attr:`frame`, when
            the result carries one).
        initial_weights: The input weight values. These remain the frame's
            original weights even when the optimizer is initialized from
            ``warm_start_weights``.
        diagnostics: Per-target :class:`TargetDiagnostic`, aligned to the
            compiled problem rows.
        loss_trajectory: The optimizer-start loss at each epoch (length
            ``epochs``). With no warm start, the first value is the input-weight
            loss; with a warm start, the first value is the warm-start loss.
            Best-iterate selection does not truncate this history.
        skipped: Targets that could not be compiled (carried through from the
            matrix build), each with its reason.
        problem: The compiled :class:`CalibrationProblem` (matrix, b, names).
        l0_lambda: The L0 penalty actually applied (0.0 when no pruning). When a
            ``target_records`` budget was set, this is the penalty the budget
            search settled on, not the value passed in.
        n_nonzero: Number of calibrated weights above the prune threshold. With a
            ``target_records`` budget, the quantity the search drives toward it.
        closing_loss: The capped weighted-MAPE calibration loss evaluated once on the
            *returned* weights (after the closing mass/cap projections). Exposed
            as :attr:`final_loss`; recorded separately from the trajectory, whose
            tail is a pre-step/pre-projection value and may follow an earlier
            selected best iterate.
        target_loss_weights: The effective non-negative target-importance vector,
            aligned to :attr:`diagnostics`. Uniform defaults are materialized as
            ones so diagnostics can publish the exact final loss basis.
        target_loss_scales: The effective positive target-loss denominator vector,
            aligned to :attr:`diagnostics` after skipped targets are removed.
        target_loss_cap: The positive per-target scaled-error cap used by the final
            loss evaluation.
        options: The solver configuration as passed (method, epochs,
            learning_rate, mass, max_weight_ratio, target_records, seed,
            l1_lambda, l2_lambda) plus the realized ``matrix_format``
            (``"dense"`` or ``"sparse_csr"``). This is what a build records in its release
            manifest — the max_weight_ratio bound is part of the dataset's
            provenance, not a local solver detail.
        gate_open_probabilities: Per-record hard-concrete open probabilities
            ``pi_i``, aligned to :attr:`weights`, for an L0 solve. ``None`` for
            ordinary Adam, proximal, and score-only results, which have no
            learned gate state.

    The result is a frozen record; the calibrated frame is the primary product
    and every operator downstream consumes :attr:`frame`, except a caller that
    asked for weights and diagnostics only (``return_frame=False``).
    """

    frame: Frame | None
    weight_entity: str
    weights: np.ndarray
    initial_weights: np.ndarray
    diagnostics: tuple[TargetDiagnostic, ...]
    loss_trajectory: np.ndarray
    skipped: tuple[SkippedTarget, ...]
    problem: CalibrationProblem
    l0_lambda: float
    n_nonzero: int
    closing_loss: float
    target_loss_weights: np.ndarray
    target_loss_scales: np.ndarray
    target_loss_cap: float
    options: Mapping[str, object] = field(default_factory=dict)
    gate_open_probabilities: np.ndarray | None = None

    @property
    def initial_loss(self) -> float:
        """The capped weighted-MAPE loss at the optimizer's starting weights.

        Without ``warm_start_weights`` this is the input-weight loss. With a warm
        start this is the supplied starting vector's loss; per-target diagnostic
        ``initial_estimate`` values still describe the original input weights.
        """
        return float(self.loss_trajectory[0])

    @property
    def final_loss(self) -> float:
        """The capped weighted-MAPE calibration loss of the *returned* weights.

        This is a single eval-mode evaluation on the weights actually returned —
        after the closing mass/cap projections — so it describes the calibrated
        vector. It is **not** ``loss_trajectory[-1]``: the trajectory records each
        epoch's loss before that epoch's step and before the closing projections,
        so its tail can differ (e.g. under ``mass="conserve"`` with a cap or when
        an earlier feasible iterate has a lower loss).
        """
        return self.closing_loss

    @property
    def fraction_within_10pct(self) -> float:
        """Share of targets whose final relative error is within 10%.

        A summary of representation quality: the fraction of compiled targets
        the calibrated weights reproduce to within 10% (in relative terms, or
        absolute terms for a zero-valued target).
        """
        if not self.diagnostics:
            return 0.0
        hits = sum(abs(d.relative_error) <= 0.10 for d in self.diagnostics)
        return hits / len(self.diagnostics)

    @property
    def effective_sample_size(self) -> float:
        """Kish effective sample size of the calibrated weights.

        ``(sum w)^2 / sum(w^2)`` — the number of equal-weight records carrying
        the same information as the calibrated vector. Uniform weights maximize
        it at the record count; concentrating mass on few records lowers it.
        Pruned (zero) weights contribute nothing, so a sparse L0 result's ESS
        describes its surviving support.
        """
        return effective_sample_size(self.weights)

    @property
    def realized_max_weight_ratio(self) -> float:
        """The largest calibrated-to-initial weight ratio actually realized.

        The realized counterpart of the ``max_weight_ratio`` *bound* in
        :attr:`options`: how far calibration actually inflated its most
        inflated record, whether or not a bound was set.
        """
        weights = np.asarray(self.weights, dtype=np.float64)
        initial = np.asarray(self.initial_weights, dtype=np.float64)
        return float((weights / initial).max())

    @property
    def top_1pct_weight_share(self) -> float:
        """Share of total calibrated weight carried by the heaviest 1% of records.

        A tail-concentration summary to read alongside
        :attr:`effective_sample_size`: with uniform weights the heaviest 1% of
        records carry 1% of the weight; values far above that mean few records
        represent much of the population.
        """
        weights = np.asarray(self.weights, dtype=np.float64)
        total = float(weights.sum())
        if total <= 0.0:
            return 0.0
        k = max(1, math.ceil(0.01 * weights.size))
        return float(np.sort(weights)[-k:].sum() / total)

    @property
    def chi_square_distance(self) -> float:
        """Chi-square distance of the calibrated weights from the input weights.

        ``sum(d * (w / d - 1) ** 2) / sum(d)`` with ``d`` the input weights —
        the quantity ``l2_basis="chi_square"`` penalizes under the default
        ``"initial"`` anchor, reported for every solve whatever its penalty.
        It is zero only when calibration returned the input weights. Under
        ``mass="conserve"`` it equals ``sum(w ** 2 / d) / sum(d) - 1``: the
        calibration's weighting effect relative to the input weights, minus
        one. See :func:`chi_square_distance` for zero input weights.
        """
        return chi_square_distance(self.weights, self.initial_weights)


@dataclass(frozen=True)
class L0RefitResult:
    """L0 probability/support selection followed by an ordinary frozen refit.

    The :attr:`selection` stage is a normal :func:`calibrate` call with
    hard-concrete L0 gates. The :attr:`refit` stage keeps either the legacy
    weight-threshold support or a caller-supplied exact-k support, removes the
    gates and L0 penalty, and runs ordinary calibration on the resulting frame.
    Convenience properties delegate to :attr:`refit`, because the refit stage
    produces the calibrated frame and weights.
    """

    selection: CalibrationResult
    refit: CalibrationResult
    selected_entity_ids: np.ndarray
    selected_mask: np.ndarray

    @property
    def frame(self) -> Frame | None:
        """The post-L0-refit sparse frame (``None`` if the refit carries none)."""
        return self.refit.frame

    @property
    def weight_entity(self) -> str:
        """The entity whose weights were calibrated."""
        return self.refit.weight_entity

    @property
    def weights(self) -> np.ndarray:
        """The post-L0-refit weights on the sparse frame."""
        return self.refit.weights

    @property
    def initial_weights(self) -> np.ndarray:
        """The refit's starting weights on its frozen support.

        The legacy path inherits surviving L0 weights. The explicit exact-k
        path starts from original-frame ``w_i / q_i`` design weights and
        projects them to the known full-pool total, so a positive-probability
        record whose deterministic gate closed remains refittable without
        losing population mass.
        """
        return self.refit.initial_weights

    @property
    def diagnostics(self) -> tuple[TargetDiagnostic, ...]:
        """Per-target diagnostics from the post-L0 refit."""
        return self.refit.diagnostics

    @property
    def loss_trajectory(self) -> np.ndarray:
        """The post-L0 refit's loss trajectory."""
        return self.refit.loss_trajectory

    @property
    def skipped(self) -> tuple[SkippedTarget, ...]:
        """Targets skipped by the post-L0 refit."""
        return self.refit.skipped

    @property
    def problem(self) -> CalibrationProblem:
        """The post-L0 refit's compiled calibration problem."""
        return self.refit.problem

    @property
    def l0_lambda(self) -> float:
        """The L0 penalty used by the selection stage."""
        return self.selection.l0_lambda

    @property
    def n_nonzero(self) -> int:
        """Number of positive weights in the post-L0 refit."""
        return self.refit.n_nonzero

    @property
    def initial_loss(self) -> float:
        """The refit's initial loss on the selected support."""
        return self.refit.initial_loss

    @property
    def final_loss(self) -> float:
        """The post-L0 refit's final penalty-free target loss."""
        return self.refit.final_loss

    @property
    def target_loss_weights(self) -> np.ndarray:
        """The final refit's aligned target-importance vector."""
        return self.refit.target_loss_weights

    @property
    def target_loss_scales(self) -> np.ndarray:
        """The final refit's aligned target-loss scale vector."""
        return self.refit.target_loss_scales

    @property
    def target_loss_cap(self) -> float:
        """The final refit's per-target scaled-error cap."""
        return self.refit.target_loss_cap

    @property
    def fraction_within_10pct(self) -> float:
        """Share of targets the post-L0 refit reproduces within 10%."""
        return self.refit.fraction_within_10pct

    @property
    def effective_sample_size(self) -> float:
        """Kish ESS of the post-L0 refit weights (the returned vector)."""
        return self.refit.effective_sample_size

    @property
    def realized_max_weight_ratio(self) -> float:
        """The post-L0 refit's largest realized calibrated-to-initial ratio."""
        return self.refit.realized_max_weight_ratio

    @property
    def top_1pct_weight_share(self) -> float:
        """Weight share of the post-L0 refit's heaviest 1% of records."""
        return self.refit.top_1pct_weight_share

    @property
    def chi_square_distance(self) -> float:
        """Chi-square distance of the post-L0 refit from its own input weights."""
        return self.refit.chi_square_distance

    @property
    def options(self) -> Mapping[str, object]:
        """Combined refit options and selection provenance."""
        return {
            **dict(self.refit.options),
            "post_l0_refit": True,
            "selection_l0_lambda": self.selection.l0_lambda,
            "selection_n_nonzero": self.selection.n_nonzero,
            "selection_final_loss": self.selection.final_loss,
            "selection_options": dict(self.selection.options),
        }


#: Density above which a sparse matrix gains nothing over dense compute.
_SPARSE_DENSITY_CUTOFF = 0.25
#: Matrices smaller than this (cells) stay dense; sparse kernels have
#: per-call overhead that only pays off at scale.
_SPARSE_MIN_CELLS = 1_000_000


@functools.cache
def _cached_transpose_product():
    """The autograd function behind :class:`_CachedTransposeCSR`.

    Defined on first use, so importing this module does not import torch.
    """

    import torch

    class CachedTransposeProduct(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weights, operator):
            ctx.operator = operator
            return torch.mv(operator.matrix, weights.squeeze(1)).unsqueeze(1)

        @staticmethod
        def backward(ctx, grad):
            return torch.mv(ctx.operator.transpose, grad.squeeze(1)).unsqueeze(1), None

    return CachedTransposeProduct


class _CachedTransposeCSR:
    """A constant sparse-CSR ``A`` with its transpose, built once.

    The gradient of ``A @ W`` with respect to a dense 2-D ``W`` is ``A.T @ G``.
    Torch's own backward transposes ``A`` to CSC and converts that to CSR on
    every call; this holds a CSR ``A.T`` for the solve's lifetime, one more
    copy of ``A``'s nonzeros. :func:`_torch_constraint_matrix` has SciPy build
    it, with the row pointers, column indices and values that torch's
    conversion gives, byte for byte, and in less time. The bytes match when
    each (row, column) entry is stored once, as in every float64 input, whose
    float32 copy sums repeats. A float32 input that repeats an entry keeps the
    repeats, which SciPy orders differently from torch, so its gradients can
    differ from torch's in their last bits. ``A`` and ``A.T`` must not change
    after construction and get no gradient. It carries the ``shape``,
    ``layout`` and ``@`` that :func:`_apply_constraint` and the solve read.

    ``@`` takes only the ``(records, 1)`` column that :func:`_apply_constraint`
    passes to every sparse operator, plain or cached, and returns a
    ``(targets, 1)`` column, which must not be changed in place. Both
    multiplies take the column as a vector (``torch.mv``), which on macOS
    arm64 is over ten times faster than torch's sparse product with a
    one-column matrix.

    Where torch has no MKL, as on macOS arm64, the results have the one-column
    product's bytes, except that a row whose nonzero sum underflows to a
    negative zero comes out as a positive zero. Where torch multiplies through
    Intel's MKL library, as on Linux x86_64, the two products call different
    MKL routines, which add a row's terms in different orders. Calibrated
    weights then move in their last bits, and in the repository's tests loss
    histories move by at most 1e-5 of their largest value: late entries, near
    the optimum, move in about their fourth significant digit (about 1e-7).
    Anthony accepted that on 2026-12-22 (#2264).
    """

    def __init__(self, matrix: torch.Tensor, transpose: torch.Tensor) -> None:
        self.matrix = matrix
        self.transpose = transpose
        self.shape = matrix.shape
        self.layout = matrix.layout

    def __matmul__(self, weights: torch.Tensor) -> torch.Tensor:
        return _cached_transpose_product().apply(weights, self)


def _torch_constraint_matrix(matrix) -> torch.Tensor | _CachedTransposeCSR:
    """Torch operator for ``A`` (targets x records): sparse CSR when it pays.

    The dense path materializes ``A`` as a float32 tensor — fine for small
    problems, fatal at national scale (3,704 x 75k is ~1.1 GB; a 3M-record
    pool would need ~44 GB). Above :data:`_SPARSE_MIN_CELLS` cells and below
    :data:`_SPARSE_DENSITY_CUTOFF` density, the scipy CSR converts directly
    to a torch sparse-CSR tensor and every epoch runs a sparse
    matrix-times-vector product instead; autograd flows to the dense weight
    operand through a transpose SciPy builds once (:class:`_CachedTransposeCSR`).
    """

    import torch

    cells = int(matrix.shape[0]) * int(matrix.shape[1])
    density = (matrix.nnz / cells) if cells else 1.0
    if cells >= _SPARSE_MIN_CELLS and density <= _SPARSE_DENSITY_CUTOFF:
        as_f32 = matrix.astype(np.float32)
        transpose = as_f32.T.tocsr()
        return _CachedTransposeCSR(
            torch.sparse_csr_tensor(
                torch.from_numpy(np.asarray(as_f32.indptr, dtype=np.int64)),
                torch.from_numpy(np.asarray(as_f32.indices, dtype=np.int64)),
                torch.from_numpy(as_f32.data),
                size=as_f32.shape,
            ),
            torch.sparse_csr_tensor(
                torch.from_numpy(np.asarray(transpose.indptr, dtype=np.int64)),
                torch.from_numpy(np.asarray(transpose.indices, dtype=np.int64)),
                torch.from_numpy(transpose.data),
                size=transpose.shape,
            ),
        )
    return torch.tensor(matrix.toarray(), dtype=torch.float32)


def _apply_constraint(matrix: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``A @ w`` for a dense or sparse-CSR ``A`` (targets x records)."""

    import torch

    if matrix.layout == torch.sparse_csr:
        # SpMM needs a 2-D dense operand; SpMV is not exposed with autograd.
        return (matrix @ weights.unsqueeze(1)).squeeze(1)
    return matrix @ weights


def relative_error_loss(
    estimates: np.ndarray,
    targets: np.ndarray,
    *,
    target_loss_weights: np.ndarray | None = None,
    target_loss_scales: np.ndarray | None = None,
    target_loss_cap: float = _DEFAULT_TARGET_LOSS_CAP,
) -> float:
    """THE loss, in numpy: capped weighted MAPE on fixed row scales.

    The single canonical definition every measurement imports — the solver's
    closing loss, the acceptance gates, and scorers all call this function
    (the torch twin below is the autograd path of the same formula). Refuses
    non-finite inputs: a NaN estimate is a harness bug, not a large miss.

    ``target_loss_scales`` is the row denominator ``s`` in
    ``abs((estimate - target) / s)``. If omitted, rows use
    ``max(abs(target), 1)`` so the target surface, not the starting estimate,
    defines the permanent scale. Target weights are normalized by their own
    sum, so multiplying all weights by a constant does not change the
    objective. Each row's scaled absolute miss is capped by
    ``target_loss_cap``.
    """
    estimates = np.asarray(estimates, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if estimates.shape != targets.shape:
        raise ValueError(
            f"estimates and targets must align, got shapes "
            f"{estimates.shape} vs {targets.shape}."
        )
    if not (np.isfinite(estimates).all() and np.isfinite(targets).all()):
        raise ValueError(
            "relative_error_loss requires finite inputs; got non-finite "
            "estimate or target values."
        )
    scales = _validate_target_loss_scales(
        target_loss_scales,
        targets.shape,
        targets=targets,
    )
    cap = _validate_target_loss_cap(target_loss_cap)
    loss = np.minimum(np.abs((estimates - targets) / scales), cap)
    weights = _validate_target_loss_weights(target_loss_weights, targets.shape)
    if weights is None:
        return float(loss.mean())
    return float(np.average(loss, weights=weights))


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size: ``(sum w)^2 / sum(w^2)``.

    The number of equal-weight records carrying the same information as the
    weighted vector — the canonical weight-concentration diagnostic (the
    design-effect denominator). Uniform weights maximize it at the record
    count; piling mass onto few records drives it down. Usable on any
    non-negative weight vector, e.g. to score a published artifact's weights
    without re-running calibration.

    Args:
        weights: Non-negative, finite weight values.

    Returns:
        The ESS; ``0.0`` for an all-zero vector.

    Raises:
        ValueError: If any weight is negative or non-finite.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0.0).any():
        raise ValueError("effective_sample_size requires finite, non-negative weights.")
    denominator = float(np.square(weights).sum())
    if denominator == 0.0:
        return 0.0
    return float(weights.sum() ** 2 / denominator)


def chi_square_distance(weights: np.ndarray, anchor: np.ndarray) -> float:
    """Anchor-weighted chi-square distance ``sum(d * (w / d - 1) ** 2) / sum(d)``.

    The float64 reference form of the ``l2_basis="chi_square"`` penalty, with
    ``d = anchor``; equivalently ``sum((w - d) ** 2 / d) / sum(d)``. It is
    zero exactly when ``w == d`` and positive otherwise. When
    ``sum(w) == sum(d)`` it equals ``sum(w ** 2 / d) / sum(d) - 1``, the
    weighting effect of ``w`` relative to ``d`` minus one; with a uniform
    ``d`` that is ``n / effective_sample_size(w) - 1``.

    A record with ``d == 0`` contributes nothing when its weight is also zero
    and makes the distance infinite otherwise (no finite rescaling of a zero
    anchor reaches a positive weight).

    Args:
        weights: Non-negative, finite weight values.
        anchor: Non-negative, finite anchor values aligned to ``weights``,
            with a positive total.

    Returns:
        The distance, ``>= 0`` (``inf`` as above).

    Raises:
        ValueError: If the vectors are misaligned, any value is negative or
            non-finite, or the anchor total is not positive.
    """
    weights = np.asarray(weights, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    if weights.shape != anchor.shape:
        raise ValueError(
            f"weights shape {weights.shape} must match anchor shape {anchor.shape}."
        )
    for label, values in (("weights", weights), ("anchor", anchor)):
        if not np.isfinite(values).all() or (values < 0.0).any():
            raise ValueError(
                f"chi_square_distance requires finite, non-negative {label}."
            )
    total = float(anchor.sum())
    if total <= 0.0:
        raise ValueError("chi_square_distance requires a positive anchor total.")
    supported = anchor > 0.0
    if (weights[~supported] > 0.0).any():
        return math.inf
    residual = weights[supported] - anchor[supported]
    return float(np.sum(residual * residual / anchor[supported]) / total)


def _relative_error_loss(
    estimate: torch.Tensor,
    targets: torch.Tensor,
    target_loss_weights: torch.Tensor | None,
    target_loss_scales: torch.Tensor,
    target_loss_cap: float,
) -> torch.Tensor:
    """The capped weighted-MAPE target loss, optionally averaged with row weights."""

    import torch

    scaled_error = (estimate - targets) / target_loss_scales
    loss = torch.clamp(
        torch.abs(scaled_error),
        max=_validate_target_loss_cap(target_loss_cap),
    )
    if target_loss_weights is None:
        return loss.mean()
    return (loss * target_loss_weights).sum() / target_loss_weights.sum()


def _validate_target_loss_cap(target_loss_cap: float) -> float:
    cap = float(target_loss_cap)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(
            f"target_loss_cap must be positive and finite, got {target_loss_cap!r}."
        )
    return cap


def default_target_loss_scales(
    targets: np.ndarray,
    initial_estimates: np.ndarray | None = None,
) -> np.ndarray:
    """Default fixed row scales for calibration.

    The old objective used ``target + 1`` as the denominator. That makes a
    zero-valued target with a large starting estimate dominate the loss by many
    orders of magnitude. The production scale is instead target-defined:
    the absolute target or one unit in the row's measure basis. Starting
    estimates are deliberately excluded; they describe the baseline, not the
    administrative fact we are trying to hit. ``initial_estimates`` is accepted
    only for compatibility with callers of the earlier helper signature.
    """
    targets = np.asarray(targets, dtype=np.float64)
    if initial_estimates is not None:
        initial_estimates = np.asarray(initial_estimates, dtype=np.float64)
        if targets.shape != initial_estimates.shape:
            raise ValueError(
                "targets and initial_estimates must align, got shapes "
                f"{targets.shape} vs {initial_estimates.shape}."
            )
    if not np.isfinite(targets).all():
        raise ValueError("default_target_loss_scales requires finite targets.")
    return np.maximum(np.abs(targets), np.ones_like(targets, dtype=np.float64))


def _validate_target_loss_weights(
    target_loss_weights: np.ndarray | None,
    shape: tuple[int, ...],
) -> np.ndarray | None:
    if target_loss_weights is None:
        return None
    weights = np.asarray(target_loss_weights, dtype=np.float64)
    if weights.shape != shape:
        raise ValueError(
            "target_loss_weights must align with targets, got shapes "
            f"{weights.shape} vs {shape}."
        )
    if not np.isfinite(weights).all():
        raise ValueError("target_loss_weights must be finite.")
    if (weights < 0).any():
        raise ValueError("target_loss_weights must be non-negative.")
    if float(weights.sum()) <= 0.0:
        raise ValueError("target_loss_weights must have positive total weight.")
    return weights


def _validate_target_loss_scales(
    target_loss_scales: np.ndarray | None,
    shape: tuple[int, ...],
    *,
    targets: np.ndarray,
) -> np.ndarray:
    if target_loss_scales is None:
        scales = np.maximum(np.abs(np.asarray(targets, dtype=np.float64)), 1.0)
    else:
        scales = np.asarray(target_loss_scales, dtype=np.float64)
    if scales.shape != shape:
        raise ValueError(
            "target_loss_scales must align with targets, got shapes "
            f"{scales.shape} vs {shape}."
        )
    if not np.isfinite(scales).all():
        raise ValueError("target_loss_scales must be finite.")
    if (scales <= 0).any():
        raise ValueError("target_loss_scales must be positive.")
    return scales


def _target_loss_weight_options(
    target_loss_weights: np.ndarray | None,
) -> Mapping[str, object]:
    if target_loss_weights is None:
        return {"kind": "uniform"}
    weights = np.asarray(target_loss_weights, dtype=np.float64)
    return {
        "kind": "provided",
        "n": int(weights.shape[0]),
        "sum": float(weights.sum()),
        "min": float(weights.min()),
        "max": float(weights.max()),
    }


def _target_loss_scale_options(
    target_loss_scales: np.ndarray,
    *,
    kind: str,
    target_loss_cap: float,
    targets: np.ndarray | None = None,
    target_loss_weights: np.ndarray | None = None,
) -> Mapping[str, object]:
    scales = np.asarray(target_loss_scales, dtype=np.float64)
    options: dict[str, object] = {
        "kind": kind,
        "formula": "weighted_mean(min(abs((estimate - target) / scale), cap))",
        "cap": float(target_loss_cap),
        "n": int(scales.shape[0]),
        "min": float(scales.min()),
        "median": float(np.median(scales)),
        "max": float(scales.max()),
    }
    if targets is not None:
        options["zero_targets"] = zero_target_loss_census(
            targets, scales, target_loss_weights
        )
    return options


def zero_target_loss_census(
    targets: np.ndarray,
    target_loss_scales: np.ndarray,
    target_loss_weights: np.ndarray | None = None,
) -> Mapping[str, object]:
    """How the loss treats the zero-valued targets (microcosm#104).

    A zero target is a real fact (no recipients of a benefit in an area, no
    dwellings in a band) and must stay in the loss: the default scale
    ``max(abs(target), 1)`` gives it one unit of its measure basis, so a
    positive estimate is charged its full miss rather than ignored. The census
    reports how many rows are zero, the scales they carry and the loss weight
    each receives (uniform weights are one), so a weighting scheme that
    silently zeroes them is visible in the diagnostics.
    """

    values = np.asarray(targets, dtype=np.float64)
    scales = np.asarray(target_loss_scales, dtype=np.float64)
    zero = values == 0.0
    count = int(zero.sum())
    if not count:
        return {"n": 0}
    weights = (
        np.ones_like(values)
        if target_loss_weights is None
        else np.asarray(target_loss_weights, dtype=np.float64)
    )
    return {
        "n": count,
        "scale_min": float(scales[zero].min()),
        "scale_max": float(scales[zero].max()),
        "loss_weight_min": float(weights[zero].min()),
        "loss_weight_max": float(weights[zero].max()),
        "zero_weighted": int((weights[zero] == 0.0).sum()),
    }


def _build_diagnostics(
    problem: CalibrationProblem,
    frame: Frame,
    initial_weights: np.ndarray,
    final_weights: np.ndarray,
) -> tuple[TargetDiagnostic, ...]:
    """Assemble per-target diagnostics from the problem and both weight vectors.

    Sum rows are exactly ``A @ w``, so their estimates and target come straight
    from the compiled system.
    """
    initial_est = problem.estimates(initial_weights)
    final_est = problem.estimates(final_weights)
    diagnostics: list[TargetDiagnostic] = []
    for i, target in enumerate(problem.targets):
        tgt = float(problem.target_vector[i])
        initial_value = float(initial_est[i])
        final = float(final_est[i])
        if tgt != 0.0:
            rel = (final - tgt) / tgt
        else:
            rel = final - tgt
        within: bool | None
        if target.tolerance is None:
            within = None
        else:
            within = abs(final - tgt) <= target.tolerance
        diagnostics.append(
            TargetDiagnostic(
                name=problem.names[i],
                target=tgt,
                initial_estimate=float(initial_value),
                final_estimate=float(final),
                relative_error=float(rel),
                within_tolerance=within,
            )
        )
    return tuple(diagnostics)


def _prepare_warm_start_weights(
    initial_weights: np.ndarray,
    warm_start_weights: np.ndarray | None,
    *,
    conserve_mass: bool,
    max_weight_ratio: float | None,
) -> np.ndarray:
    w0 = np.asarray(initial_weights, dtype=np.float64)
    if warm_start_weights is None:
        return w0.copy()
    start = np.asarray(warm_start_weights, dtype=np.float64)
    if start.shape != w0.shape:
        raise ValueError(
            "warm_start_weights shape must match the calibration weights: "
            f"got {start.shape}, expected {w0.shape}."
        )
    if not np.isfinite(start).all():
        raise ValueError("warm_start_weights must be finite.")
    if (start <= 0.0).any():
        raise ValueError(
            "warm_start_weights must be strictly positive for log-weight optimization."
        )
    prepared = start.copy()
    if max_weight_ratio is not None:
        prepared = np.minimum(prepared, max_weight_ratio * w0)
    if conserve_mass:
        prepared = _project_to_total(prepared, float(w0.sum()), max_weight_ratio, w0)
    return prepared


def _prepare_reference_bound_start(
    initial_weights: np.ndarray,
    warm_start_weights: np.ndarray | None,
    reference: np.ndarray,
    *,
    conserve_mass: bool,
    max_weight_ratio: float,
) -> np.ndarray:
    """The optimizer's start under a bound against a declared reference.

    Under ``max_weight_reference`` a record may start above its bound,
    ``max_weight_ratio * reference``. The start is the starting weights (or
    the warm start) held to the bound and, under mass conservation, brought
    back to the input total below the bound. A warm start gets the same
    projection under the default bound.
    """
    w0 = np.asarray(initial_weights, dtype=np.float64)
    # The warm start's checks and copy, with no bound and no projection.
    start = _prepare_warm_start_weights(
        w0, warm_start_weights, conserve_mass=False, max_weight_ratio=None
    )
    start = np.minimum(start, max_weight_ratio * reference)
    if conserve_mass:
        start = _project_to_total(start, float(w0.sum()), max_weight_ratio, reference)
    return start


def _l2_penalty(
    pre_gate_weights: torch.Tensor,
    anchor: torch.Tensor,
    anchor_share: torch.Tensor | None,
    basis: str,
) -> torch.Tensor:
    """The L2 concentration penalty on the pre-gate weights.

    ``"record"``: ``mean((pre_gate_weights / anchor) ** 2)`` — the historical
    form, kept as the same torch expression so default runs are bit-identical.
    ``"chi_square"``: ``sum(anchor_share * (pre_gate_weights / anchor - 1) ** 2)``
    with ``anchor_share = anchor / sum(anchor)`` precomputed in float64, i.e.
    the anchor-weighted chi-square distance of :func:`chi_square_distance`.

    Under the projection parametrization the caller passes a fresh
    ``torch.exp(log_w)``: its own autograd node, exactly as the historical
    inline expression was. Reusing the loss path's ``exp`` would change the
    order of the gradient accumulation into ``log_w`` and so the bits.
    """
    if basis == L2_BASIS_RECORD:
        return ((pre_gate_weights / anchor) ** 2).mean()
    if basis == L2_BASIS_CHI_SQUARE:
        if anchor_share is None:  # pragma: no cover - set up with the anchor
            raise RuntimeError("the chi-square L2 basis needs the anchor shares.")
        return (anchor_share * (pre_gate_weights / anchor - 1.0) ** 2).sum()
    raise ValueError(f"l2_basis must be one of {sorted(L2_BASES)}, got {basis!r}.")


def _sorted_capped_log_shift(
    cap_shift: torch.Tensor,
    caps: torch.Tensor,
    log_weights: torch.Tensor,
    total: float,
    capped: torch.Tensor,
    lower: float,
) -> float:
    """Finish :func:`_capped_log_shift` exactly with one sort, in log space.

    ``capped`` marks records known to be at their caps at the answer and
    ``lower`` is a lower bound on it. Sort the other records that carry
    weight by the shift at which each meets its cap. With the first ``k`` of
    them capped too, the shift that meets ``total`` is
    ``log(room_k) - log(free_k)``, ``room_k`` being the total less every
    capped record's cap and ``free_k`` the weight of the records from the
    ``k``-th on, summed in log space so that a weight below float64's range
    still counts. A positive ``room_k`` enters the logarithm as it is, so a
    remainder below float64's normal range still sets the shift. The answer
    is that shift at the smallest ``k`` where it does not pass the ``k``-th
    record's own cap shift: the ``k`` records before it reach their caps at a
    smaller shift, so they are capped, and every record from the ``k``-th on
    is not. A ``room_k`` that is not positive means the caps of those ``k``
    records already hold the total; the lower-bound argument in
    :func:`_capped_log_shift` rules that out beyond rounding, so the answer
    caps exactly those ``k`` and the rest keep their rounding-sized share. If
    no ``k`` qualifies, the caps of every record that carries weight hold
    less than the total, and the answer caps them all.

    The logic is exact; its sums are float64. The running log-space sum
    rounds once per record, at the resolution of a log-sum that size
    (*Precision* in :func:`_capped_log_shift` gives the figures).
    """

    import torch

    rest = ~capped & torch.isfinite(log_weights)
    order = torch.argsort(cap_shift[rest])
    rest_shift = cap_shift[rest][order]
    if not rest_shift.numel():
        return lower
    rest_caps = caps[rest][order]
    capped_before = torch.cat(
        (rest_caps.new_zeros(1), torch.cumsum(rest_caps, dim=0)[:-1])
    )
    room = (total - float(caps[capped].sum())) - capped_before
    log_free = torch.flip(
        torch.logcumsumexp(torch.flip(log_weights[rest][order], (0,)), dim=0), (0,)
    )
    # Mask only a room that is not positive before the logarithm (its
    # candidate is -inf either way); a positive room, subnormal included,
    # keeps its value.
    candidate = torch.where(
        room > 0.0,
        torch.log(torch.where(room > 0.0, room, 1.0)) - log_free,
        -math.inf,
    )
    meets = candidate <= rest_shift
    if not bool(meets.any()):
        return max(lower, float(rest_shift[-1]))
    k = int(meets.to(torch.uint8).argmax())
    # Exact arithmetic puts the answer past the (k-1)-th record's cap shift,
    # since that record failed; the clamp keeps rounding from uncapping it.
    previous = float(rest_shift[k - 1]) if k else lower
    return max(lower, previous, float(candidate[k]))


def _capped_log_shift(
    log_weights: torch.Tensor,
    log_upper: torch.Tensor,
    total: float,
    *,
    active_set_rounds: int = _SOFTMAX_CAP_ACTIVE_SET_ROUNDS,
) -> tuple[float, int]:
    """The shift ``s`` with ``sum(min(exp(log_weights + s), exp(log_upper))) == total``.

    Float64 tensors; ``log_weights`` sums to ``total`` (``exp`` of it does),
    so ``s >= 0``. The left side is continuous and nondecreasing in ``s``, so
    the shift exists and the projection it defines is unique whenever the caps
    of the records that carry weight sum to at least ``total``.

    Active-set rounds: with ``C`` the records whose cap shift
    ``log_upper - log_weights`` is at most the current shift, the next shift
    solves ``sum(caps[C]) + exp(s) * sum(mass[~C]) == total``. That left side
    bounds the true one from above for every ``C`` (a record outside ``C``
    contributes ``exp(...)`` where the true sum has the smaller ``min``), so
    every round's shift is a lower bound on the answer and ``C`` only grows.
    When a round adds no record, the bound is attained and the shift is exact.

    The same bound gives ``total - sum(caps[C]) >= exp(s) * sum(mass[~C])``
    at every round, so a room that is not positive is float64 rounding: the
    capped records' caps hold the total, and the records outside ``C`` hold a
    share below that rounding. The current shift is then the answer, and
    they keep that share. When the uncapped mass sums below float64's normal
    range, that sum is subnormal or zero and cannot carry the shift, so the
    rounds hand over to :func:`_sorted_capped_log_shift`, which sums in log
    space. By the same bound, a remainder ``total - sum(caps[C])`` below
    float64's normal range comes, up to rounding, only with such a sum, so
    it reaches the sort too. The sort and the rounds both take the
    remainder's logarithm as it is, subnormal or not. So do
    ``active_set_rounds`` rounds that end without the bound attained; the
    sort finishes from the current capped set and bound.
    Records with a zero cap are capped at every shift; records with zero
    weight (a log-weight of ``-inf``) never reach a positive cap and
    contribute nothing. A record whose finite log-weight underflows float64
    still carries weight.

    Precision. The shift is exact up to the float64 rounding of the sums it
    is built from, and so is the projected total. A float64 near ``x`` sits
    about ``2e-16 * abs(x)`` from its neighbours, so that rounding grows with
    how far below the total the uncapped weights sit and, in the sort, with
    their number. Three inputs are pinned in
    ``test_softmax_cap_projection.py``; the measured figures are arm64
    macOS's:

    * 1,588,854 records, the full-scale measurement's count, with weights
      the size a solve's are: log-weights 9 to 24 nats below the total's.
      The rounds leave the total within 1e-13 of itself (7e-16 measured) and
      the sort within 1e-11 (4e-13 measured): the sort's running log-space
      sum rounds once per record.
    * The same count of uncapped weights 690 nats below the total, each
      still in float64's normal range. The rounds stay within 1e-12 (1e-14
      measured). The sort rounds each step of its running sum at the spacing
      of a float64 near -700, 1e-13, and ends 3e-11 off (pinned within 1e-9).
    * Uncapped weights below the normal range. The hand-off above tests
      their sum, not each record, and it buys range, not digits. A sum that
      is still normal has lost up to about ``2**-53`` of itself for each
      subnormal term: a million records that share one subnormal weight
      leave the total 1.5e-11 off. The sort is no closer on that input
      (1.0e-11 measured), for the second input's reason.

    ``_optimize`` then rounds ``log_w`` to float32, which moves a weight by
    up to 5e-7 of itself (half an ulp of a log-weight below 16), so no solve
    resolves any of these.

    Returns the shift and the rounds taken (``active_set_rounds + 1`` when
    the sort finished it).
    """

    import torch

    cap_shift = torch.where(
        torch.isneginf(log_upper),
        torch.full_like(log_upper, -math.inf),
        log_upper - log_weights,
    )
    caps = torch.exp(log_upper)
    mass = torch.exp(log_weights)
    zero = torch.zeros((), dtype=torch.float64)
    shift = 0.0
    capped = cap_shift <= shift
    for rounds in range(1, active_set_rounds + 1):
        room = total - float(torch.where(capped, caps, zero).sum())
        if room <= 0.0:
            return shift, rounds
        free = float(torch.where(capped, zero, mass).sum())
        if free < torch.finfo(torch.float64).tiny:
            break
        shift = max(shift, math.log(room) - math.log(free))
        grown = capped | (cap_shift <= shift)
        if int(grown.sum()) == int(capped.sum()):
            return shift, rounds
        capped = grown
    return (
        _sorted_capped_log_shift(cap_shift, caps, log_weights, total, capped, shift),
        active_set_rounds + 1,
    )


def _project_softmax_log_weights_(
    log_w: torch.Tensor, total: float, log_upper: torch.Tensor | None
) -> int:
    """Project ``log_w`` exactly onto the capped simplex, in place.

    The softmax parametrization's per-step cap. The target is
    ``{w : sum(w) == total, w <= exp(log_upper)}``, reached in log space:
    every log-weight moves by one common shift ``s``, then each is clamped to
    its log cap, ``log_w <- min(log_w + s, log_upper)``, with ``s`` from
    :func:`_capped_log_shift` (a finite number of steps in float64, exact up
    to the rounding its *Precision* note states). This is the projection in
    Kullback-Leibler divergence: the uncapped records keep their relative
    weights, which is the direction ``total * softmax(log_w)`` cannot see,
    and only records whose share would pass their caps are held at them. A
    vector already within its caps after the shift moves by the shift alone.

    Afterwards ``exp(log_w)`` sums to ``total`` up to float32 rounding of
    ``log_w`` and never passes ``exp(log_upper)``, so the realized weights
    ``total * softmax(log_w)`` sit within the caps up to the float32 error of
    the softmax's own normalizer. ``log_upper`` is the float64 copy of the
    float32 log caps, so the clamp is exact in float32. Without a cap the
    projection is the shift alone. Returns the active-set rounds taken (0
    without a cap).
    """

    import torch

    log_weights = log_w.detach().to(torch.float64)
    log_weights = log_weights + (
        math.log(total) - float(torch.logsumexp(log_weights, dim=0))
    )
    if log_upper is None:
        log_w.copy_(log_weights)
        return 0
    shift, rounds = _capped_log_shift(log_weights, log_upper, total)
    log_w.copy_(torch.minimum(log_weights + shift, log_upper))
    return rounds


def _max_cap_ratio(weights: torch.Tensor, cap: torch.Tensor) -> float:
    """The largest ``weights / cap``, in float64 against the float64 cap.

    A record with a zero cap reads ``0`` while its weight is zero (``0 / 0``)
    and ``inf`` once it is not.
    """

    import torch

    ratio = weights.detach().to(torch.float64) / cap
    return float(torch.nan_to_num(ratio, nan=0.0, posinf=math.inf).max())


def _optimize(
    matrix: torch.Tensor,
    targets: torch.Tensor,
    target_loss_weights: torch.Tensor | None,
    target_loss_scales: torch.Tensor,
    target_loss_cap: float,
    initial_weights: np.ndarray,
    *,
    gate_initialization: GateInitialization | None = None,
    warm_start_weights: np.ndarray | None = None,
    epochs: int,
    learning_rate: float,
    conserve_mass: bool,
    max_weight_ratio: float | None,
    l0_lambda: float,
    l2_lambda: float,
    l2_anchor: str = "initial",
    l2_anchor_weights: np.ndarray | None = None,
    l2_basis: str = L2_BASIS_RECORD,
    mass_parametrization: str = MASS_PARAMETRIZATION_PROJECTION,
    target_records: int | None,
    init_mean: float,
    temperature: float,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    progress_context: Mapping[str, object] | None = None,
    return_gate_open_probabilities: bool = False,
    selection_receipt: dict[str, object] | None = None,
    retain_best_objective: bool = False,
    weight_bound_reference: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run the torch optimization and return weights plus its trajectory.

    Optimizes the log-weights with Adam against capped weighted MAPE.
    Positivity is by construction (``w = exp(log_w)`` times optional gates). The
    hard constraints — mass conservation and ``max_weight_ratio`` — are applied
    by projecting the realized weights after each step, so they hold on the
    returned vector exactly, not merely in expectation.

    For deterministic, unregularized free-mass runs, return the best feasible
    iterate seen within the requested budget, including the warm start and the
    final update. Constant-step Adam can otherwise discard an earlier better
    fit when it oscillates across the absolute-error kink. Gated, regularized,
    and conserved-mass runs keep their closing-state selection: their stochastic
    penalties or closing mass projection need a different selection criterion.

    The private opt-in ``return_gate_open_probabilities`` adds a third return
    value without changing the two-item tuple used by existing workspace
    callers. The third value is aligned per-record ``pi_i`` for an L0 run and
    ``None`` when no gates were active.

    ``weight_bound_reference`` is the weight ``max_weight_ratio`` multiplies
    for each record. ``None`` (default) is the record's own starting weight,
    and every expression below is then the historical one.
    """

    import torch

    from microcosm.calibrate.gates import HardConcrete

    w0 = np.asarray(initial_weights, dtype=np.float64)
    if weight_bound_reference is None:
        bound_base = w0
        start = _prepare_warm_start_weights(
            w0,
            warm_start_weights,
            conserve_mass=conserve_mass,
            max_weight_ratio=max_weight_ratio,
        )
    else:
        bound_base = np.asarray(weight_bound_reference, dtype=np.float64)
        start = _prepare_reference_bound_start(
            w0,
            warm_start_weights,
            bound_base,
            conserve_mass=conserve_mass,
            max_weight_ratio=max_weight_ratio,
        )
    total0 = float(w0.sum())
    # Same prune threshold the result's n_nonzero uses, so "pruned" here means
    # exactly what the reported non-zero count means.
    prune_atol = _PRUNE_REL_ATOL * float(np.mean(w0))
    log_w = torch.tensor(np.log(start), dtype=torch.float32, requires_grad=True)
    softmax_mass = mass_parametrization == MASS_PARAMETRIZATION_SOFTMAX
    if softmax_mass and (
        not conserve_mass or l0_lambda > 0.0 or target_records is not None
    ):
        # calibrate() refuses these combinations first; this guards the seam.
        raise ValueError(
            "mass_parametrization='softmax' requires mass='conserve' without L0 gates."
        )

    gates: HardConcrete | None = None
    params: list[torch.Tensor] = [log_w]
    if l0_lambda > 0.0 or target_records is not None:
        gates = HardConcrete(
            len(w0),
            init_mean=init_mean,
            temperature=temperature,
            **(
                {}
                if gate_initialization is None
                else {
                    "initial_probabilities": gate_initialization.probabilities,
                    "protected_mask": gate_initialization.protected,
                }
            ),
        )
        params = [log_w, *gates.parameters()]

    optimizer = torch.optim.Adam(params, lr=learning_rate)
    upper = (
        torch.tensor(max_weight_ratio * bound_base, dtype=torch.float32)
        if max_weight_ratio is not None
        else None
    )
    # The caps are fixed for the whole solve, so their log is taken once here
    # for every step's clamp rather than once per clamp.
    log_upper = None if upper is None else torch.log(upper)
    # Under softmax: the float32 log caps the per-step projection clamps to
    # (float64 copies, so its arithmetic stays float64), and the float64 cap
    # the in-loop receipt measures every realized weight against.
    softmax_log_upper: torch.Tensor | None = None
    softmax_cap: torch.Tensor | None = None
    softmax_max_cap_ratio = 0.0
    if softmax_mass and log_upper is not None:
        softmax_log_upper = log_upper.to(torch.float64)
        softmax_cap = torch.tensor(max_weight_ratio * bound_base, dtype=torch.float64)
    if l2_lambda > 0.0:
        # The L2 penalty's reference vector. "initial" divides by each record's
        # own starting weight; "uniform" divides by the shared mean weight; an
        # explicit vector (e.g. the pre-selection design weights during a
        # refit) overrides both. Under mass conservation the record basis's
        # constrained optimum is w_i ∝ anchor_i², so anchoring on
        # heterogeneous starting weights (e.g. a refit whose start is a
        # concentrated selection vector) pulls toward MORE concentration; the
        # uniform anchor makes the penalty a direct 1/ESS control regardless
        # of the starting distribution.
        #
        # The chi-square basis instead weights each record's (r - 1)² by its
        # anchor share; its constrained optimum is w_i ∝ anchor_i, so the
        # "initial" anchor pulls toward the design weights themselves.
        if l2_anchor_weights is not None:
            anchor = np.asarray(l2_anchor_weights, dtype=np.float64)
        elif l2_anchor == "initial":
            anchor = w0
        else:
            anchor = np.full_like(w0, w0.mean())
        w0_t = torch.tensor(anchor, dtype=torch.float32)
        anchor_share_t = (
            torch.tensor(anchor / anchor.sum(), dtype=torch.float32)
            if l2_basis == L2_BASIS_CHI_SQUARE
            else None
        )
    else:
        w0_t = None
        anchor_share_t = None

    # Without an L2 penalty the solve keeps its best target-loss epoch. With
    # one, ``retain_best_objective`` keeps the epoch with the lowest objective
    # the optimizer minimizes (target loss plus the weighted penalty); without
    # it the closing state is returned, as before.
    track_objective = l2_lambda != 0.0 and retain_best_objective
    retain_best = (
        gates is None and not conserve_mass and (l2_lambda == 0.0 or track_objective)
    )
    best_loss = float("inf")
    best_epoch = 0
    best_log_w: torch.Tensor | None = None
    trajectory = np.empty(epochs, dtype=np.float64)
    for epoch in range(epochs):
        optimizer.zero_grad()
        if softmax_mass:
            weights = total0 * torch.softmax(log_w, dim=0)
            if softmax_cap is not None:
                softmax_max_cap_ratio = max(
                    softmax_max_cap_ratio, _max_cap_ratio(weights, softmax_cap)
                )
        else:
            weights = torch.exp(log_w)
        if gates is not None:
            weights = weights * gates()
        estimate = _apply_constraint(matrix, weights)
        loss = _relative_error_loss(
            estimate,
            targets,
            target_loss_weights,
            target_loss_scales,
            target_loss_cap,
        )
        penalty = (
            l0_lambda * gates.get_penalty()
            if (gates is not None and l0_lambda > 0.0)
            else torch.zeros((), dtype=torch.float32)
        )
        # Penalize latent pre-gate weights. Under L0, a nearly closed gate
        # should not be able to hide a very large exp(log_w).
        if w0_t is None:
            l2_penalty = torch.zeros((), dtype=torch.float32)
        elif softmax_mass:
            # No gates under softmax: the realized weights are the pre-gate ones.
            l2_penalty = _l2_penalty(weights, w0_t, anchor_share_t, l2_basis)
        else:
            l2_penalty = _l2_penalty(torch.exp(log_w), w0_t, anchor_share_t, l2_basis)
        total_loss = loss + penalty + l2_lambda * l2_penalty
        trajectory[epoch] = float(loss.item())
        tracked = (
            float((loss + l2_lambda * l2_penalty).item())
            if track_objective
            else trajectory[epoch]
        )
        if retain_best and tracked < best_loss:
            best_loss = tracked
            best_epoch = epoch
            best_log_w = log_w.detach().clone()
        if progress_callback is not None:
            progress_callback(
                {
                    **dict(progress_context or {}),
                    "kind": "calibration_epoch",
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "loss": trajectory[epoch],
                }
            )
        total_loss.backward()
        optimizer.step()

        if softmax_mass:
            # The softmax weights sum to the input total whatever log_w is, so
            # there is no mass shift for Adam's normalized step to fight; only
            # the ratio cap needs a per-step projection, exact in one call.
            with torch.no_grad():
                _project_softmax_log_weights_(log_w, total0, softmax_log_upper)
            continue

        # Hard projections, applied to the realized weights every step so the
        # guarantees hold on the returned vector, not just in expectation.
        with torch.no_grad():
            if log_upper is not None:
                # Clamp log-weights so exp(log_w) <= max_weight_ratio*w0. This is
                # the landmine guard: a rare high-value near-zero-weight record
                # can never be inflated past its bound.
                log_w.clamp_(max=log_upper)
            if conserve_mass:
                realized = torch.exp(log_w)
                if gates is not None:
                    realized = realized * gates()
                current_total = float(realized.sum().item())
                if current_total > 0:
                    log_w.add_(float(np.log(total0 / current_total)))
                    if log_upper is not None:
                        # Re-clamp: the rescale may have pushed a record over its
                        # bound. The mass invariant is held within rtol by the
                        # final-vector rescale below; per-step we keep the bound
                        # hard so it can never be violated mid-run.
                        log_w.clamp_(max=log_upper)

    gate_open_probabilities: np.ndarray | None = None
    with torch.no_grad():
        if softmax_mass:
            weights = total0 * torch.softmax(log_w, dim=0)
            if softmax_cap is not None:
                softmax_max_cap_ratio = max(
                    softmax_max_cap_ratio, _max_cap_ratio(weights, softmax_cap)
                )
            if selection_receipt is not None:
                # Every realized vector the solve evaluated, and the closing
                # one, over its float64 cap, before the closing projection.
                selection_receipt["softmax_in_loop_max_cap_ratio"] = (
                    softmax_max_cap_ratio if softmax_cap is not None else None
                )
        else:
            weights = torch.exp(log_w)
        if best_log_w is not None:
            closing_loss = _relative_error_loss(
                _apply_constraint(matrix, weights),
                targets,
                target_loss_weights,
                target_loss_scales,
                target_loss_cap,
            )
            if track_objective:
                closing_loss = closing_loss + l2_lambda * _l2_penalty(
                    weights, w0_t, anchor_share_t, l2_basis
                )
            if float(closing_loss.item()) > best_loss:
                # retain_best requires free mass, so never under softmax.
                assert not softmax_mass, "best-iterate retention under softmax"
                weights = torch.exp(best_log_w)
                selected_epoch = best_epoch
                selected_loss = best_loss
            else:
                selected_epoch = epochs
                selected_loss = float(closing_loss.item())
            if selection_receipt is not None:
                selection_receipt.update(
                    {
                        "rule": (
                            "best_feasible_objective"
                            if track_objective
                            else "best_feasible_loss"
                        ),
                        "selected_epoch": selected_epoch,
                        "epochs_executed": epochs,
                        "epoch_convention": "completed_optimizer_updates; zero is start",
                        "selected_loss_float32": selected_loss,
                        "closing_iterate_loss_float32": float(closing_loss.item()),
                    }
                )
        if gates is not None:
            gates.eval()
            weights = weights * gates()
            if return_gate_open_probabilities:
                gate_open_probabilities = (
                    gates.get_active_prob()
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64, copy=True)
                )
        final = weights.detach().numpy().astype(np.float64)

    # Make the hard ratio bound exact on the returned vector. The per-step
    # clamp is in float32, so exp() can overshoot the bound by a float epsilon
    # (~1e-7 relative); a closing float64 cap guarantees no returned weight
    # exceeds max_weight_ratio * w0 (or the declared reference), which
    # downstream code may assert.
    if max_weight_ratio is not None:
        final = np.minimum(
            final, max_weight_ratio * np.asarray(bound_base, dtype=np.float64)
        )

    # Exact mass conservation on the returned vector: a single closing rescale
    # to the input total. When a max_weight_ratio is also set, the rescale is
    # capped at the bound and the residual is redistributed below the bound, so
    # both invariants hold together. When L0 pruning is active, the deficit is
    # redistributed only over surviving (gate-open) records so the cap fill never
    # resurrects a pruned one.
    if conserve_mass:
        pruned = (
            final <= prune_atol if (gates is not None and l0_lambda > 0.0) else None
        )
        final = _project_to_total(
            final, total0, max_weight_ratio, bound_base, pruned=pruned
        )
    if return_gate_open_probabilities:
        return final, trajectory, gate_open_probabilities
    return final, trajectory


def _optimize_proximal(
    matrix: torch.Tensor,
    targets: torch.Tensor,
    target_loss_weights: torch.Tensor | None,
    target_loss_scales: torch.Tensor,
    target_loss_cap: float,
    initial_weights: np.ndarray,
    *,
    warm_start_weights: np.ndarray | None = None,
    epochs: int,
    learning_rate: float,
    conserve_mass: bool,
    max_weight_ratio: float | None,
    l1_lambda: float,
    prune_atol: float,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    progress_context: Mapping[str, object] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Proximal gradient (ISTA-style) on weight ratios -- the L1 selection path.

    Minimizes the same capped weighted-MAPE loss as :func:`_optimize` plus an L1
    penalty ``l1_lambda * mean(w_i / w0_i)``. To keep the optimization well-scaled
    it parameterizes the ratio ``r_i = w_i / w0_i`` (which starts at 1, the same
    O(1) scale the log-weight path enjoys) rather than the raw weights, and uses
    a gradient-RMS-normalized smooth step. After each smooth step the L1 prox --
    the non-negative soft-threshold ``r <- max(r - eta * l1_lambda / n, 0)``
    -- sends unneeded records to *exact* zero, so the returned weight vector is
    sparse (the convex analog of the L0 gates; Adam on log-weights can never reach
    exact zero). The same effective step size ``eta`` used for the smooth update
    is used for the prox, so ``l1_lambda`` is the recorded mean-ratio objective
    coefficient.
    """

    import torch

    w0 = np.asarray(initial_weights, dtype=np.float64)
    start = _prepare_warm_start_weights(
        w0,
        warm_start_weights,
        conserve_mass=conserve_mass,
        max_weight_ratio=max_weight_ratio,
    )
    total0 = float(w0.sum())
    n = w0.size
    w0_t = torch.tensor(w0, dtype=torch.float32)
    # r = w / w0, so a uniform start is r == 1 (O(1) scale, like the log-weight
    # path). ISTA uses a *plain* gradient step, not Adam: Adam normalizes every
    # coordinate's step to ~lr, which keeps even untargeted records alive and
    # defeats the soft-threshold. Plain gradient lets low-pull records fall to the
    # prox, which is what selects the sparse subset.
    ratio = torch.tensor(start / w0, dtype=torch.float32, requires_grad=True)
    trajectory = np.empty(epochs, dtype=np.float64)
    for epoch in range(epochs):
        if ratio.grad is not None:
            ratio.grad = None
        weights = torch.clamp(ratio, min=0.0) * w0_t
        estimate = _apply_constraint(matrix, weights)
        loss = _relative_error_loss(
            estimate,
            targets,
            target_loss_weights,
            target_loss_scales,
            target_loss_cap,
        )
        trajectory[epoch] = float(loss.item())
        if progress_callback is not None:
            progress_callback(
                {
                    **dict(progress_context or {}),
                    "kind": "calibration_epoch",
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "loss": trajectory[epoch],
                }
            )
        loss.backward()
        with torch.no_grad():
            grad = ratio.grad
            # Scale-robust step: normalize the gradient to unit RMS so the step is
            # ~learning_rate in ratio space regardless of the loss's gradient scale,
            # while preserving each record's *relative* pull (so low-pull records
            # still fall to the prox).
            rms = float(torch.sqrt((grad**2).mean()).item())
            step_size = learning_rate / rms if rms > 0 else learning_rate
            if rms > 0:
                ratio.add_(grad, alpha=-step_size)
            # Prox of l1_lambda * mean(r): max(r - step_size*l1_lambda/n, 0).
            thresh = step_size * l1_lambda / n
            if thresh > 0.0:
                ratio.copy_(torch.clamp(ratio - thresh, min=0.0))
            else:
                ratio.clamp_(min=0.0)
            if max_weight_ratio is not None:
                ratio.clamp_(max=max_weight_ratio)
            # Note: mass conservation is NOT enforced per step. A uniform rescale
            # would multiply shrinking ratios back up and resurrect records the prox
            # is trying to zero, defeating selection. The run optimizes at free mass
            # and conservation is applied once at the end, over the survivors only.

    final = (torch.clamp(ratio, min=0.0) * w0_t).detach().numpy().astype(np.float64)
    # Make sub-threshold residuals exact zeros so the reported n_nonzero and the
    # returned weights agree on which records survived.
    final[final <= prune_atol] = 0.0
    if max_weight_ratio is not None:
        final = np.minimum(final, max_weight_ratio * w0)
    if conserve_mass:
        final = _project_to_total(
            final,
            total0,
            max_weight_ratio,
            w0,
            pruned=(final <= 0.0),
            pruning_label="L1 proximal pruning",
            pruning_remedy="lower l1_lambda",
        )
    return final, trajectory


def _check_l0_search_bracket(bracket: object) -> tuple[float, float]:
    """A ``(lower, upper)`` penalty bracket: two finite numbers, ``0 < lower < upper``."""

    if (
        not isinstance(bracket, tuple | list)
        or len(bracket) != 2
        or any(
            isinstance(bound, bool)
            or not isinstance(bound, int | float)
            or not math.isfinite(bound)
            for bound in bracket
        )
        or not (0.0 < float(bracket[0]) < float(bracket[1]))
    ):
        raise ValueError(
            "budget_search_bracket must be (lower, upper) with finite "
            f"0 < lower < upper, got {bracket!r}."
        )
    return float(bracket[0]), float(bracket[1])


def _check_warm_start_in_bracket(
    initial_lambda: float, bracket: tuple[float, float]
) -> None:
    """Refuse a warm-start penalty outside the search bracket, never clamp it."""

    lower, upper = bracket
    if not (lower <= float(initial_lambda) <= upper):
        raise ValueError(
            f"initial_lambda {initial_lambda!r} lies outside the L0 search "
            f"bracket [{lower!r}, {upper!r}]; a warm start is refused there, "
            "never clamped. Pass a budget_search_bracket that contains it."
        )


def _search_l0_lambda_for_budget(
    matrix: torch.Tensor,
    targets: torch.Tensor,
    target_loss_weights: torch.Tensor | None,
    target_loss_scales: torch.Tensor,
    target_loss_cap: float,
    initial_weights: np.ndarray,
    *,
    gate_initialization: GateInitialization | None = None,
    target_records: int,
    epochs: int,
    learning_rate: float,
    conserve_mass: bool,
    max_weight_ratio: float | None,
    l2_lambda: float,
    l2_anchor: str = "initial",
    l2_anchor_weights: np.ndarray | None = None,
    l2_basis: str = L2_BASIS_RECORD,
    init_mean: float,
    temperature: float,
    seed: int,
    prune_atol: float,
    initial_lambda: float | None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    budget_iters: int = _DEFAULT_BUDGET_ITERS,
    return_gate_open_probabilities: bool = False,
    budget_basis: str = BUDGET_BASIS_NONZERO_COUNT,
    feasible_draw_pi_hi: float | None = None,
    search_receipt: dict[str, object] | None = None,
    search_bracket: tuple[float, float] = DEFAULT_L0_SEARCH_BRACKET,
) -> (
    tuple[np.ndarray, np.ndarray, float, int]
    | tuple[np.ndarray, np.ndarray, float, int, np.ndarray]
):
    """Search ``l0_lambda`` so the achieved budget measure tracks the budget.

    ``budget_basis`` names what the search measures against
    ``target_records``: the historical non-zero *count* of surviving weights
    (``BUDGET_BASIS_NONZERO_COUNT``), or the gates' expected open count, the
    sum of their open probabilities (``BUDGET_BASIS_OPEN_PROBABILITY_MASS``).
    An exact-count draw on the learned probabilities can only draw from that
    mass, so a selection that targets a count with the mass basis is feasible
    by construction; the count basis can leave partly polarised gates counted
    as survivors while carrying a fraction of a record each.

    The realized non-zero count is monotone *decreasing* in ``l0_lambda`` (a
    stronger penalty closes more gates), so a bisection on ``log10(l0_lambda)``
    drives the count toward ``target_records``. Each evaluation is a full
    :func:`_optimize` run reseeded to ``seed`` (so the count-vs-lambda response is
    a deterministic function the bisection can trust). This is the budget control
    Finding 3 requires: the *number* of records now enters the optimization, not
    just the penalty.

    The search keeps inside ``search_bracket`` (``(lower, upper)`` penalties,
    :data:`DEFAULT_L0_SEARCH_BRACKET` unless the caller passes another) and
    tracks the best run seen (the one whose non-zero count is closest to the
    budget), returning it even if the bracket never pins the budget exactly —
    the count is a noisy discrete function, so "closest within ``budget_iters``
    steps" is the honest contract. Stops early once the achieved count is
    within ``tol`` of the budget, where ``tol = max(1, round(0.05 *
    target_records))``. It never probes a penalty twice, and it stops with a
    named reason when a probe on a bound of the bracket asks to go past it, or
    the bracket narrows onto a probed penalty (see ``BUDGET_STOP_*``).

    ``feasible_draw_pi_hi`` (mass basis only) adds the exact-count draw's own
    inequality to the stopping rule: a probe counts as acceptable only when
    :func:`~microcosm.calibrate.exact_k.exact_k_design_feasibility` says a
    draw of ``target_records`` at that certainty threshold is feasible on its
    gate probabilities. The band is two-sided but the draw's condition is
    one-sided (roughly "open mass at least the budget"), so without it a
    search can stop inside the band on the wrong side and the draw refuses
    (microcosm#355, 2026-09-08: 54,834 open mass for 55,000 requested). An
    infeasible probe steers the bisection like a count miss would: short
    boundary mass toward a smaller penalty, too many certainties toward a
    larger one. Feasible probes are preferred over infeasible ones when the
    best run is chosen; if no probe is feasible within the iteration budget the
    closest run is still returned and the draw refuses with its measurement.
    ``search_receipt``, when supplied, is filled in place with every probe's
    penalty, measure and verdict and the reason the search stopped. Beside the
    per-epoch ``calibration_epoch`` events, ``progress_callback`` receives one
    ``budget_probe`` event per finished probe (the same fields as the receipt's
    probe entry) and a closing ``budget_search_done`` event.

    Args:
        matrix: The constraint matrix ``A`` (dense or sparse-CSR torch tensor), as
            :func:`_optimize` consumes it.
        targets: The target vector tensor.
        initial_weights: The starting weights.
        target_records: The non-zero budget to hit.
        epochs, learning_rate, conserve_mass, max_weight_ratio, init_mean,
            temperature: Passed through to :func:`_optimize`.
        l2_lambda: Fixed soft concentration penalty passed through to
            :func:`_optimize`; the budget search varies only ``l0_lambda``.
            ``l2_anchor``, ``l2_anchor_weights`` and ``l2_basis`` pass
            through with it.
        seed: Reseeded before every evaluation for a deterministic response.
        prune_atol: Threshold counting a weight as non-zero (a survivor).
        initial_lambda: A user-supplied ``l0_lambda`` to evaluate first as a warm
            start; one outside ``search_bracket`` is refused, never clamped
            (a clamped start would probe a penalty nobody asked for while the
            receipt recorded the one requested). ``None`` starts at the
            bracket's log mid-point. A warm probe that misses is followed by
            one probe ``_L0_WARM_SPAN_DECADES`` away on the side it steered to
            (no further than the bracket's bound): if that edge steers back
            the search interpolates between the two measured ends (the
            measure is close to log-linear in the penalty), otherwise it
            probes the bracket's bound beyond the edge next, which either
            stops the search there by name or measures the far end the
            interpolation needs. The cold path is unchanged: mid-point
            first, then bisection.
        budget_iters: Maximum number of optimizations the search may spend.
        search_bracket: The ``(lower, upper)`` penalties the search may probe,
            two finite numbers with ``0 < lower < upper``. Recorded in the
            receipt as ``search_bracket``.

    Returns:
        ``(weights, trajectory, l0_lambda, n_nonzero)`` of the best run found.
        When ``return_gate_open_probabilities`` is true, the aligned ``pi_i``
        vector is appended. The default four-item tuple is retained for
        existing workspace callers.
    """

    import torch

    bracket_lo, bracket_hi = _check_l0_search_bracket(search_bracket)
    lo_u, hi_u = math.log10(bracket_lo), math.log10(bracket_hi)
    warm = initial_lambda is not None and initial_lambda > 0
    if warm:
        _check_warm_start_in_bracket(initial_lambda, (bracket_lo, bracket_hi))
    if budget_basis not in BUDGET_BASES:
        raise ValueError(
            f"budget_basis must be one of {sorted(BUDGET_BASES)}, got {budget_basis!r}."
        )
    if budget_basis == BUDGET_BASIS_OPEN_PROBABILITY_MASS:
        return_gate_open_probabilities = True
    if feasible_draw_pi_hi is not None:
        if budget_basis != BUDGET_BASIS_OPEN_PROBABILITY_MASS:
            raise ValueError(
                "feasible_draw_pi_hi requires the open-probability-mass budget basis."
            )
        if (
            isinstance(feasible_draw_pi_hi, bool)
            or not isinstance(feasible_draw_pi_hi, int | float)
            or not math.isfinite(feasible_draw_pi_hi)
            or not (0.0 < float(feasible_draw_pi_hi) <= 1.0)
        ):
            raise ValueError(
                "feasible_draw_pi_hi must be a finite value in (0, 1], got "
                f"{feasible_draw_pi_hi!r}."
            )
        feasible_draw_pi_hi = float(feasible_draw_pi_hi)
    tol = max(1, round(0.05 * target_records))

    evaluation = 0

    def evaluate(
        lam: float,
    ) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None]:
        nonlocal evaluation
        evaluation += 1
        torch.manual_seed(seed)
        optimize_kwargs = {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "conserve_mass": conserve_mass,
            "max_weight_ratio": max_weight_ratio,
            "l0_lambda": lam,
            "l2_lambda": l2_lambda,
            "l2_anchor": l2_anchor,
            "l2_anchor_weights": l2_anchor_weights,
            "l2_basis": l2_basis,
            "target_records": target_records,
            "init_mean": init_mean,
            "temperature": temperature,
            "progress_callback": progress_callback,
            "progress_context": {
                "budget_search": True,
                "budget_iteration": evaluation,
                "budget_iters": budget_iters,
                "l0_lambda": lam,
            },
        }
        if gate_initialization is not None:
            optimize_kwargs["gate_initialization"] = gate_initialization
        if return_gate_open_probabilities:
            weights, trajectory, gate_open_probabilities = _optimize(
                matrix,
                targets,
                target_loss_weights,
                target_loss_scales,
                target_loss_cap,
                initial_weights,
                **optimize_kwargs,
                return_gate_open_probabilities=True,
            )
            if gate_open_probabilities is None:  # pragma: no cover - L0 invariant
                raise RuntimeError(
                    "L0 budget search did not produce gate probabilities."
                )
        else:
            # Preserve the historical call and two-item tuple for private
            # workspace consumers that do not opt into the probability seam.
            weights, trajectory = _optimize(
                matrix,
                targets,
                target_loss_weights,
                target_loss_scales,
                target_loss_cap,
                initial_weights,
                **optimize_kwargs,
            )
            gate_open_probabilities = None
        if budget_basis == BUDGET_BASIS_OPEN_PROBABILITY_MASS:
            if gate_open_probabilities is None:  # pragma: no cover - guarded above
                raise RuntimeError("mass-basis budget search needs gate probabilities.")
            n_nonzero = int(round(float(np.sum(gate_open_probabilities))))
        else:
            n_nonzero = int((weights > prune_atol).sum())
        return weights, trajectory, n_nonzero, gate_open_probabilities

    best: tuple[np.ndarray, np.ndarray, float, int, np.ndarray | None] | None = None
    # (0 for a feasible/unconstrained probe, 1 for an infeasible one; distance
    # to the budget): feasible probes always beat infeasible ones.
    best_key: tuple[int, int] | None = None
    probes: list[dict[str, object]] = []
    # Sentinel: a probe whose penalty over-pruned past the cap-feasible floor
    # (the conserve+cap projection raised). It is *more* pruning than feasible,
    # so it steers the search the same way "too few survivors" does — toward a
    # smaller penalty — without crashing the whole search or polluting ``best``.
    _over_pruned = -1
    _not_required = "not_required"
    _steer_smaller = "smaller_penalty"
    _steer_larger = "larger_penalty"
    _steer_stop = "stop"

    def consider(lam: float) -> tuple[int, str]:
        nonlocal best, best_key
        try:
            weights, trajectory, n_nonzero, gate_open_probabilities = evaluate(lam)
        except ValueError as exc:
            if "Infeasible combination" in str(exc):
                probes.append(
                    {"l0_lambda": lam, "measure": None, "verdict": "over_pruned"}
                )
                if progress_callback is not None:
                    progress_callback(
                        {
                            "kind": "budget_probe",
                            "budget_iteration": evaluation,
                            "budget_iters": budget_iters,
                            "target_records": target_records,
                            "budget_basis": budget_basis,
                            **probes[-1],
                        }
                    )
                return _over_pruned, "over_pruned"
            raise
        probe: dict[str, object] = {"l0_lambda": lam, "measure": int(n_nonzero)}
        verdict = _not_required
        if feasible_draw_pi_hi is not None:
            if gate_open_probabilities is None:  # pragma: no cover - guarded above
                raise RuntimeError("feasibility-aware search needs gate probabilities.")
            design = exact_k_design_feasibility(
                gate_open_probabilities, target_records, feasible_draw_pi_hi
            )
            verdict = str(design["reason"])
            probe.update(
                certainty_count=int(design["certainty_count"]),
                boundary_draw=int(design["boundary_draw"]),
                boundary_mass=float(design["boundary_mass"]),
                boundary_max=float(design["boundary_max"]),
                feasible=bool(design["feasible"]),
            )
        probe["verdict"] = verdict
        probes.append(probe)
        if progress_callback is not None:
            # One event per finished probe, beside the per-epoch stream, so a
            # long search is readable from a log: penalty, measure, verdict.
            progress_callback(
                {
                    "kind": "budget_probe",
                    "budget_iteration": evaluation,
                    "budget_iters": budget_iters,
                    "target_records": target_records,
                    "budget_basis": budget_basis,
                    **probe,
                }
            )
        key = (
            0 if verdict in (_not_required, FEASIBLE) else 1,
            abs(n_nonzero - target_records),
        )
        if best_key is None or key < best_key:
            best = (
                weights,
                trajectory,
                lam,
                n_nonzero,
                gate_open_probabilities,
            )
            best_key = key
        return n_nonzero, verdict

    def steer(n_nonzero: int, verdict: str) -> str:
        # An infeasible draw steers like a count miss: short boundary mass needs
        # more open mass (smaller penalty); surplus certainties need less.
        if n_nonzero == _over_pruned or verdict in (
            BOUNDARY_MASS_SHORT,
            BOUNDARY_SHORT_OF_DRAW,
        ):
            return _steer_smaller
        if verdict == CERTAINTIES_EXCEED_K:
            return _steer_larger
        if n_nonzero < target_records:
            return _steer_smaller
        if n_nonzero > target_records:
            return _steer_larger
        return _steer_stop

    def settled() -> bool:
        return (
            best is not None
            and best_key is not None
            and best_key[0] == 0
            and abs(best[3] - target_records) <= tol
        )

    def seen(u: float) -> bool:
        # A penalty within _L0_SAME_PROBE_DECADES of one already measured is
        # the same probe: the response is deterministic, so a repeat buys
        # nothing (microcosm#1301: the 100,000-household search's third probe
        # re-ran the floor its second had measured).
        return any(
            abs(u - math.log10(float(probe["l0_lambda"]))) <= _L0_SAME_PROBE_DECADES
            for probe in probes
        )

    def bound_stop(u: float, direction: str) -> str | None:
        # A probe on a bound of the bracket that asks to go past it: by the
        # measure's monotonicity no penalty inside the bracket moves it
        # further that way, so the search stops and says which bound.
        if direction == _steer_smaller and u <= global_lo_u + _L0_SAME_PROBE_DECADES:
            return BUDGET_STOP_FLOOR
        if direction == _steer_larger and u >= global_hi_u - _L0_SAME_PROBE_DECADES:
            return BUDGET_STOP_CEILING
        return None

    # Warm start: evaluate the user's lambda (or the bracket mid-point) first.
    global_lo_u, global_hi_u = lo_u, hi_u
    if warm:
        # Inside the bracket by the check above: refused, never clamped.
        first_u = math.log10(initial_lambda)
    else:
        first_u = (lo_u + hi_u) / 2.0
    iters_left = budget_iters
    # A warm start is probed at exactly the penalty requested, so the receipt's
    # first probe is the value the caller passed, not its log round trip.
    n_nonzero, verdict = consider(float(initial_lambda) if warm else 10.0**first_u)
    iters_left -= 1
    # The measure at each bracket end (None while unprobed or over-pruned):
    # the warm path interpolates on them, the cold path never reads them.
    lo_m: int | None = None
    hi_m: int | None = None
    first_m = None if n_nonzero == _over_pruned else int(n_nonzero)
    first_direction = steer(n_nonzero, verdict)
    # Seed the bracket so the side the warm start landed on is tightened. An
    # over-pruned (infeasible) probe groups with "too few survivors".
    if first_direction == _steer_larger:
        lo_u, lo_m = first_u, first_m  # too many survivors -> larger penalty
    else:
        hi_u, hi_m = first_u, first_m  # too few / over-pruned -> smaller penalty
    # A run within tolerance outranks a bound: ``stopped_on`` says so below.
    stop_reason = bound_stop(first_u, first_direction)
    edge_probe: dict[str, object] | None = None
    if warm and stop_reason is None and iters_left > 0 and not settled():
        # The warm probe missed. Probe _L0_WARM_SPAN_DECADES away on the side
        # it steered to: an edge that steers back closes a narrow bracket
        # around the budget; one that steers on hands the search the rest of
        # the bracket beyond the edge, as a cold start would have had. The
        # side is the probe's own steer: a warm start on the floor that asks
        # for a smaller penalty has stopped above, and is never sent upward.
        steered_larger = first_direction == _steer_larger
        if steered_larger:
            edge_u = min(first_u + _L0_WARM_SPAN_DECADES, global_hi_u)
        else:
            edge_u = max(first_u - _L0_WARM_SPAN_DECADES, global_lo_u)
        if not seen(edge_u):
            n_nonzero, verdict = consider(10.0**edge_u)
            iters_left -= 1
            edge_m = None if n_nonzero == _over_pruned else int(n_nonzero)
            direction = steer(n_nonzero, verdict)
            edge_probe = {"l0_lambda": 10.0**edge_u, "steer": direction}
            stop_reason = bound_stop(edge_u, direction)
            if steered_larger:
                if direction == _steer_smaller:
                    hi_u, hi_m = edge_u, edge_m
                elif direction == _steer_larger:
                    lo_u, lo_m = edge_u, edge_m
                    hi_u, hi_m = global_hi_u, None
            else:
                if direction == _steer_larger:
                    lo_u, lo_m = edge_u, edge_m
                elif direction == _steer_smaller:
                    hi_u, hi_m = edge_u, edge_m
                    lo_u, lo_m = global_lo_u, None

    # Keep searching while no acceptable run is known yet, or the best is
    # outside tolerance, until the iteration budget is spent or a bound of
    # the bracket stops the search.
    while stop_reason is None and iters_left > 0 and not settled():
        if (
            warm
            and lo_m is None
            and lo_u <= global_lo_u + _L0_SAME_PROBE_DECADES
            and not seen(global_lo_u)
        ):
            # The warm edge still asked for a smaller penalty and handed the
            # search the rest of the bracket down to an unmeasured floor.
            # Probe the floor itself: it either stops the search there by
            # name or measures the far end the interpolation needs, where a
            # bisection toward it would spend every probe without ever
            # reaching it (microcosm#1301).
            mid_u = global_lo_u
        elif (
            warm
            and hi_m is None
            and hi_u >= global_hi_u - _L0_SAME_PROBE_DECADES
            and not seen(global_hi_u)
        ):
            mid_u = global_hi_u  # the mirror case, on the ceiling
        elif warm and lo_m is not None and hi_m is not None and lo_m != hi_m:
            # Interpolate on the measured ends (regula falsi with a progress
            # safeguard): bisection would spend about six probes halving a
            # decade down to the draw's window; the secant lands in one or two.
            aim = target_records + _warm_aim_margin(probes)
            frac = (lo_m - aim) / (lo_m - hi_m)
            mid_u = lo_u + (hi_u - lo_u) * min(max(frac, 0.1), 0.9)
        else:
            mid_u = (lo_u + hi_u) / 2.0
        if hi_u - lo_u <= _L0_SAME_PROBE_DECADES or seen(mid_u):
            # The bracket has narrowed onto a penalty already measured.
            stop_reason = BUDGET_STOP_BRACKET
            break
        n_nonzero, verdict = consider(10.0**mid_u)
        iters_left -= 1
        mid_m = None if n_nonzero == _over_pruned else int(n_nonzero)
        direction = steer(n_nonzero, verdict)
        if direction == _steer_smaller:
            hi_u, hi_m = mid_u, mid_m  # over-pruned / too few / short mass
        elif direction == _steer_larger:
            lo_u, lo_m = mid_u, mid_m  # too many survivors or certainties
        else:
            break
        stop_reason = bound_stop(mid_u, direction)

    stopped_on = (
        BUDGET_STOP_ACCEPTABLE
        if settled()
        else stop_reason
        if stop_reason is not None
        else BUDGET_STOP_EXHAUSTED
    )
    searched_bracket = {"lower": float(bracket_lo), "upper": float(bracket_hi)}
    if progress_callback is not None:
        progress_callback(
            {
                "kind": "budget_search_done",
                "evaluations": int(evaluation),
                "budget_iters": int(budget_iters),
                "target_records": int(target_records),
                "search_bracket": dict(searched_bracket),
                "stopped_on": stopped_on,
                "selected_l0_lambda": None if best is None else float(best[2]),
                "selected_measure": None if best is None else int(best[3]),
                "selected_feasible": (
                    None
                    if best_key is None or feasible_draw_pi_hi is None
                    else best_key[0] == 0
                ),
            }
        )
    if search_receipt is not None:
        search_receipt.update(
            {
                "budget_basis": budget_basis,
                "target_records": int(target_records),
                "tolerance": int(tol),
                "budget_iters": int(budget_iters),
                "feasible_draw_pi_hi": feasible_draw_pi_hi,
                "search_bracket": dict(searched_bracket),
                "evaluations": int(evaluation),
                "probes": probes,
                "initial_lambda": float(initial_lambda) if warm else None,
                "warm_span_decades": _L0_WARM_SPAN_DECADES if warm else None,
                "warm_edge_probe": edge_probe,
                "selected_l0_lambda": None if best is None else float(best[2]),
                "selected_measure": None if best is None else int(best[3]),
                "selected_feasible": (
                    None
                    if best_key is None or feasible_draw_pi_hi is None
                    else best_key[0] == 0
                ),
                "stopped_on": stopped_on,
            }
        )

    if best is None:
        # Every penalty tried over-pruned past the cap-feasible floor: the budget
        # cannot be met under this conservation + cap. Name the three causes.
        raise ValueError(
            f"Cannot meet target_records={target_records} with mass='conserve' "
            f"and max_weight_ratio={max_weight_ratio}: every L0 penalty searched "
            "over-pruned past the mass the surviving records can carry under the "
            "cap. Loosen max_weight_ratio, relax mass conservation, or raise the "
            "record budget."
        )
    if return_gate_open_probabilities:
        if best[4] is None:  # pragma: no cover - opt-in invariant
            raise RuntimeError("L0 budget search lost its gate probabilities.")
        return best
    return best[:4]


def _warm_aim_margin(probes: list[dict[str, object]]) -> float:
    """Where a warm search aims above the budget.

    A feasibility-aware search can only stop inside the draw's window, which
    runs from the budget up to the budget plus the gates' boundary mass; aim
    at its middle, taken from the latest probe that measured one. A plain
    count search aims at the budget itself.
    """

    for probe in reversed(probes):
        mass = probe.get("boundary_mass")
        if isinstance(mass, int | float) and math.isfinite(mass) and mass > 0:
            return 0.5 * float(mass)
    return 0.0


def _project_to_total(
    weights: np.ndarray,
    total: float,
    max_weight_ratio: float | None,
    initial_weights: np.ndarray,
    *,
    pruned: np.ndarray | None = None,
    pruning_label: str = "L0 pruning",
    pruning_remedy: str = "loosen the record budget (smaller l0_lambda)",
) -> np.ndarray:
    """Scale ``weights`` to sum to ``total`` while respecting an optional cap.

    Without a cap this is a single multiplicative rescale (which preserves
    zeros, so pruned records stay pruned). With a cap, records are scaled up only
    to their bound and any shortfall is spread over the records still below their
    bound, iterating until the total is met or no headroom remains.

    When ``pruned`` is given (L0 pruning is active), the gate-closed records it
    marks are held at their pruned value and are *never* refilled: the cap-fill
    deficit is redistributed only over surviving records. This is the guard
    against the cap fill resurrecting pruned records (Finding 4) — additive
    redistribution over *all* records with headroom would re-open every gate.

    Args:
        weights: The realized weights to rescale (capped already or not).
        total: The mass to restore (the input total).
        max_weight_ratio: The per-record cap multiplier, or ``None``.
        initial_weights: The initial weights the cap multiplies.
        pruned: Optional boolean mask of gate-closed records to hold at zero and
            exclude from deficit redistribution. ``None`` redistributes over
            every record with headroom (the no-pruning case).
        pruning_label: Human-readable name of the pruning path for infeasibility
            errors.
        pruning_remedy: Path-specific remediation text for infeasibility errors.

    Raises:
        ValueError: If pruning is active and the surviving (non-pruned) records
            lack the headroom to absorb the freed mass under the cap — pruning +
            conserve + cap are then jointly infeasible.
    """
    weights = weights.astype(np.float64).copy()
    if max_weight_ratio is None:
        current = weights.sum()
        if current > 0:
            weights *= total / current
        return weights

    cap = max_weight_ratio * np.asarray(initial_weights, dtype=np.float64)
    weights = np.minimum(weights, cap)
    # Survivors are the records eligible to absorb the deficit: below their cap
    # and, when pruning is active, not gate-closed.
    eligible = np.ones(len(weights), dtype=bool) if pruned is None else ~pruned
    for _ in range(64):
        current = weights.sum()
        if current <= 0 or np.isclose(current, total, rtol=1e-12):
            break
        if current > total:
            weights *= total / current
            continue
        headroom = cap - weights
        free = (headroom > 0) & eligible
        if not free.any():
            if pruned is not None and pruned.any():
                # The survivors are pinned at their caps yet the mass is still
                # short: the only way to close it would be to refill pruned
                # records, which we refuse. Surface the joint infeasibility.
                raise ValueError(
                    f"Infeasible combination: {pruning_label} + mass='conserve' + "
                    f"max_weight_ratio={max_weight_ratio!r}. After pruning "
                    f"{int(pruned.sum())} record(s), the {int(eligible.sum())} "
                    "surviving record(s) cannot absorb the freed mass under the "
                    "cap (sum of survivor caps < input total). Raise "
                    f"max_weight_ratio, {pruning_remedy}, or use mass='free'."
                )
            break  # no pruning: cap binds everywhere; total is the maximum.
        deficit = total - current
        share = headroom[free] / headroom[free].sum()
        weights[free] = np.minimum(weights[free] + deficit * share, cap[free])
    return weights


def _l2_penalty_label(basis: str, anchor: str) -> str:
    """The ``options["l2_penalty"]`` provenance label for a basis and anchor.

    ``anchor`` is ``"initial"``, ``"uniform"`` or ``"explicit_anchor"``. The
    record labels are the historical strings, unchanged.
    """
    if basis == L2_BASIS_CHI_SQUARE:
        return f"chi_square_{anchor}_pre_gate_weight_distance"
    return f"mean_{anchor}_pre_gate_weight_ratio_squared"


def _check_mass(mass: str) -> None:
    if mass not in (FREE_MASS, CONSERVE_MASS):
        raise ValueError(
            f"mass must be {FREE_MASS!r} or {CONSERVE_MASS!r}, got {mass!r}."
        )


def _check_epochs_and_weight_ratio(
    epochs: int,
    max_weight_ratio: float | None,
    *,
    mass: str,
    reference_bound: bool = False,
) -> None:
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs!r}.")
    if max_weight_ratio is not None and not (max_weight_ratio > 0):
        raise ValueError(
            f"max_weight_ratio must be positive, got {max_weight_ratio!r}."
        )
    # Against a declared reference a ratio below 1 can still admit the total;
    # _check_max_weight_reference checks the bounds themselves.
    if (
        max_weight_ratio is not None
        and max_weight_ratio < 1
        and mass == CONSERVE_MASS
        and not reference_bound
    ):
        # Every capped weight is below its initial, so sum(cap) < input total:
        # mass conservation is infeasible a priori (Finding 7). Reject it here
        # with a named error rather than letting it surface later as the kernel's
        # opaque mass-conservation failure.
        raise ValueError(
            f"max_weight_ratio={max_weight_ratio!r} < 1 with mass={mass!r} is "
            "infeasible: every weight is capped below its initial value, so the "
            "total cannot be conserved (sum of caps < input total). Use "
            "max_weight_ratio >= 1, or mass='free'."
        )


def _checked_l2_options(
    l2_lambda: float,
    l2_basis: str,
    mass_parametrization: str,
    l2_anchor: str,
    l2_anchor_weights: np.ndarray | None,
    *,
    method: str,
    mass: str,
    l0_lambda: float,
    target_records: int | None,
) -> np.ndarray | None:
    """Check the L2 and mass-parametrization options; return the anchor weights."""
    if not math.isfinite(l2_lambda) or l2_lambda < 0.0:
        raise ValueError(
            f"l2_lambda must be finite and non-negative, got {l2_lambda!r}."
        )
    if l2_basis not in L2_BASES:
        raise ValueError(
            f"l2_basis must be one of {sorted(L2_BASES)}, got {l2_basis!r}."
        )
    if mass_parametrization not in MASS_PARAMETRIZATIONS:
        raise ValueError(
            f"mass_parametrization must be one of {sorted(MASS_PARAMETRIZATIONS)}, "
            f"got {mass_parametrization!r}."
        )
    if mass_parametrization == MASS_PARAMETRIZATION_SOFTMAX and (
        method != "adam"
        or mass != CONSERVE_MASS
        or l0_lambda > 0.0
        or target_records is not None
    ):
        raise ValueError(
            "mass_parametrization='softmax' reparametrizes the Adam solve's "
            "conserved total: it requires method='adam', mass='conserve', and "
            "no L0 gates (l0_lambda=0, target_records=None)."
        )
    if l2_anchor_weights is None:
        if l2_anchor not in ("initial", "uniform"):
            raise ValueError(
                f"l2_anchor must be 'initial' or 'uniform', got {l2_anchor!r}."
            )
        return None
    if not isinstance(l2_anchor, str) or not l2_anchor:
        raise ValueError(
            "l2_anchor must be a non-empty label when l2_anchor_weights "
            f"is supplied, got {l2_anchor!r}."
        )
    l2_anchor_weights = np.asarray(l2_anchor_weights, dtype=np.float64)
    if not np.isfinite(l2_anchor_weights).all() or (l2_anchor_weights <= 0).any():
        raise ValueError("l2_anchor_weights must be finite and strictly positive.")
    return l2_anchor_weights


def _check_l2_anchor_shape(
    l2_anchor_weights: np.ndarray | None, shape: tuple[int, ...]
) -> None:
    if l2_anchor_weights is not None and l2_anchor_weights.shape != shape:
        raise ValueError(
            f"l2_anchor_weights shape {l2_anchor_weights.shape} must match "
            f"the calibrated weight vector shape {shape}."
        )


def _checked_max_weight_reference(
    max_weight_reference: np.ndarray | None,
    max_weight_ratio: float | None,
    *,
    method: str,
    l0_lambda: float,
    target_records: int | None,
) -> np.ndarray | None:
    """Check the declared weight-bound reference; return it as float64."""
    if max_weight_reference is None:
        return None
    if max_weight_ratio is None:
        raise ValueError(
            "max_weight_reference declares what max_weight_ratio multiplies; "
            "pass max_weight_ratio too."
        )
    if method != "adam" or l0_lambda > 0.0 or target_records is not None:
        raise ValueError(
            "max_weight_reference is implemented for the Adam solve without L0 "
            "gates (method='adam', l0_lambda=0, target_records=None)."
        )
    reference = np.asarray(max_weight_reference, dtype=np.float64)
    if (
        reference.ndim != 1
        or not np.isfinite(reference).all()
        or (reference <= 0).any()
    ):
        raise ValueError(
            "max_weight_reference must be one finite, strictly positive weight "
            "for each record."
        )
    return reference


def _check_max_weight_reference(
    reference: np.ndarray | None,
    initial_weights: np.ndarray,
    max_weight_ratio: float | None,
    *,
    mass: str,
) -> None:
    """The reference fits the records, and its bounds admit a conserved total."""
    if reference is None:
        return
    if reference.shape != initial_weights.shape:
        raise ValueError(
            f"max_weight_reference shape {reference.shape} must match the "
            f"calibrated weight vector shape {initial_weights.shape}."
        )
    total = float(initial_weights.sum())
    admitted = float(max_weight_ratio * reference.sum())
    if mass == CONSERVE_MASS and admitted < total * (1.0 - 1e-12):
        raise ValueError(
            f"max_weight_ratio={max_weight_ratio!r} times max_weight_reference "
            f"admits a total of {admitted!r}, below the input total {total!r}: "
            "the mass cannot be conserved under these bounds. Raise "
            "max_weight_ratio, declare a larger reference, or use mass='free'."
        )


def _weight_bound_options(
    reference: np.ndarray,
    initial_weights: np.ndarray,
    final_weights: np.ndarray,
    max_weight_ratio: float,
) -> dict[str, object]:
    """What a solve under a declared reference records about its bound."""
    return {
        "reference": "declared",
        "records_started_above_bound": int(
            (initial_weights > max_weight_ratio * reference).sum()
        ),
        "realized_max_ratio_to_reference": float((final_weights / reference).max()),
    }


def calibrate(
    frame: Frame,
    targets: TargetSet,
    *,
    gate_initialization: GateInitialization | None = None,
    weight_entity: str = "household",
    method: str = "adam",
    epochs: int = 256,
    learning_rate: float = 0.02,
    mass: str = FREE_MASS,
    mass_reason: str | None = None,
    mass_parametrization: str = MASS_PARAMETRIZATION_PROJECTION,
    max_weight_ratio: float | None = None,
    max_weight_reference: np.ndarray | None = None,
    target_records: int | None = None,
    l0_lambda: float = 0.0,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    l2_anchor: str = "initial",
    l2_anchor_weights: np.ndarray | None = None,
    l2_basis: str = L2_BASIS_RECORD,
    init_mean: float = 0.999,
    temperature: float = 0.25,
    budget_iters: int = _DEFAULT_BUDGET_ITERS,
    budget_search_bracket: tuple[float, float] | None = None,
    budget_basis: str = BUDGET_BASIS_NONZERO_COUNT,
    feasible_draw_pi_hi: float | None = None,
    seed: int = 0,
    target_loss_weights: np.ndarray | None = None,
    target_loss_scales: np.ndarray | None = None,
    target_loss_cap: float = _DEFAULT_TARGET_LOSS_CAP,
    warm_start_weights: np.ndarray | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    retain_best_objective: bool = False,
    return_frame: bool = True,
    target_rows: StoredTargetRows | None = None,
) -> CalibrationResult:
    """Calibrate ``weight_entity``'s weights to ``targets`` over ``frame``.

    Compiles the targets into a sparse system and optimizes the log-weights with
    Adam to minimize capped fixed-scale weighted MAPE
    ``weighted_mean(min(abs((A @ w - b) / s), cap))``. Returns a new frame whose
    ``weight_entity`` weights are :class:`~microcosm.frame.WeightKind.CALIBRATED`.

    Args:
        frame: The frame to calibrate.
        targets: The :class:`~microcosm.calibrate.target.TargetSet` of facts.
        weight_entity: Entity whose weights to calibrate (default
            ``"household"``).
        method: Optimization method. ``"adam"`` (default) runs the torch Adam
            optimizer on the log-weights described above (weights stay strictly
            positive by construction). Unregularized free-mass runs retain their
            best feasible fit within the requested epoch budget. ``"prox"`` runs proximal
            gradient (ISTA) on raw non-negative weight ratios with a
            soft-threshold step, the optimizer required for the nonsmooth
            ``l1_lambda`` penalty: it drives unneeded records to exact zero, so
            L1 selects a sparse weighted subset. ``"apg"`` is accepted only as a
            deprecated alias for ``"adam"`` and is recorded as ``"adam"`` in
            result options. Any other value is rejected.
        epochs: Number of optimization steps.
        learning_rate: Adam learning rate on the log-weights. Capped MAPE has a
            nearly constant gradient away from zero, so the default is lower
            than the old squared-error objective to avoid oscillating around
            feasible targets.
        mass: :data:`FREE_MASS` (default) to let the total move, or
            :data:`CONSERVE_MASS` to hold it to the input total.
        mass_reason: Optional caller-supplied reason recorded on the
            :class:`~microcosm.frame.MassChange` a :data:`FREE_MASS`
            calibration appends to the frame's mass log — domain context
            (which target families moved the mass) instead of the generic
            default. Must be ``None`` under :data:`CONSERVE_MASS`, which
            appends no record.
        mass_parametrization: How ``method="adam"`` holds the total under
            :data:`CONSERVE_MASS`. :data:`MASS_PARAMETRIZATION_PROJECTION`
            (``"projection"``, default) is the historical scheme, unchanged
            bit for bit: step the log-weights, then shift them uniformly back
            to the input total. Adam normalizes each coordinate's gradient
            before that shift, so when every record's gradient shares a sign
            and sits well above Adam's ``eps`` (every target missing on the
            same side does that) the shift cancels the step and the solve can
            stall away from the constrained optimum.
            :data:`MASS_PARAMETRIZATION_SOFTMAX` (``"softmax"``) optimizes
            ``w = total * softmax(log_w)`` instead: the total holds by
            construction and Adam sees the gradient with its mass-constraint
            component removed. It requires ``mass="conserve"`` and no L0
            gates. Recorded in ``options["mass_parametrization"]`` whatever
            the mass mode, like ``l2_basis`` whatever ``l2_lambda``. Every
            softmax step ends on an exact projection onto the capped simplex,
            and a softmax solve records in
            ``options["iterate_selection_receipt"]
            ["softmax_in_loop_max_cap_ratio"]`` the largest ratio of a
            realized weight it evaluated to its ``max_weight_ratio`` cap,
            before the closing projection (``None`` without a cap). It is 1
            up to the float32 error of the softmax's normalizer.
            docs/calibration-l2-basis.md compares the two parametrizations
            at the ACS local release's scale.
        max_weight_ratio: If given, a hard per-record cap: no calibrated weight
            exceeds ``max_weight_ratio * initial_weight``. The landmine guard.
        max_weight_reference: Optional declared reference for the cap: one
            finite, strictly positive weight for each ``weight_entity``
            record. The cap is then ``max_weight_ratio *
            max_weight_reference`` instead of ``max_weight_ratio *
            initial_weight``, so a record that starts heavier than the others
            gets no larger a cap for it (for example one shared weight, or
            the mean weight of the record's area;
            :func:`microcosm.calibrate.weight_bound.weight_bound_reference`).
            ``None`` (default) is the historical cap, unchanged bit for bit.
            The frame's weights still define the starting point, mass
            conservation, the L2 anchor and the diagnostics. A record may
            start above its cap: the solve then starts from the starting
            weights held to the cap and, under ``mass="conserve"``, brought
            back to the input total below it, the projection a warm start
            gets. Under ``mass="conserve"`` the caps must admit the total
            (``max_weight_ratio * sum(max_weight_reference) >= sum(initial)``).
            Requires ``max_weight_ratio`` and the Adam solve without L0
            gates. Recorded in ``options["weight_bound"]``, a key a solve
            without a reference does not have.
        target_records: If given, enable L0 pruning with **budget control**: the
            solver searches ``l0_lambda`` (a bisection on its log, ``budget_iters``
            optimizations) so the achieved non-zero count tracks this budget, and
            reports the penalty it settled on as
            :attr:`CalibrationResult.l0_lambda`. A supplied ``l0_lambda`` is the
            search's warm start. The achieved count tracks the budget within a
            tolerance (the count is a noisy discrete function of the penalty), not
            exactly. ``budget_basis`` names the measure the search tracks (the
            surviving non-zero count, or the gates' open-probability mass);
            ``feasible_draw_pi_hi`` (mass basis only) makes the search stop only
            on a probe whose gate probabilities admit an exact-count draw of
            ``target_records`` at that certainty threshold, recording every probe
            under ``options["budget_search"]``.
        l0_lambda: L0 penalty strength. Used directly when ``target_records`` is
            ``None``: ``> 0`` enables hard-concrete gates that prune the pool,
            ``0.0`` (default) keeps every record. When ``target_records`` is set,
            this is only the budget search's warm start (the search overrides it),
            and it must lie inside ``budget_search_bracket``.
        l1_lambda: L1 penalty strength for ``method="prox"``. Positive values
            add ``l1_lambda * mean(weight / initial_weight)`` to the objective and
            use a proximal soft-threshold step that can drive records to exact
            zero. ``l1_lambda`` must be zero unless ``method="prox"``.
        l2_lambda: Experimental soft concentration penalty strength. ``0.0``
            (default) preserves the unpenalized path. Positive values add
            ``l2_lambda`` times the ``l2_basis`` penalty, by default
            ``mean((pre_gate_weight / initial_weight) ** 2)``, to the
            optimization loss while leaving ``max_weight_ratio`` as the hard
            per-record cap. When L0 gates are active, this is a latent pre-gate
            penalty on ``exp(log_w)``, not the realized gated returned weight;
            that preserves the original L0 behavior of discouraging hidden
            weight explosion behind partially closed gates. Its ESS/design-effect
            interpretation is cleanest with ``mass="conserve"``; with
            ``mass="free"`` it also penalizes total weight scale.
        l2_anchor: The L2 penalty's reference weights. ``"initial"`` (default)
            divides by each record's own starting weight — a "stay near the
            start" prior. ``"uniform"`` divides by the shared mean starting
            weight, making the penalty (under ``mass="conserve"``) a direct
            1/ESS control. The distinction matters when starting weights are
            heterogeneous: the mass-constrained optimum of the penalty is
            ``w_i ∝ anchor_i²``, so an ``"initial"`` anchor on concentrated
            starting weights (e.g. a post-L0 refit) pulls toward *more*
            concentration, not less. Only consulted when ``l2_lambda > 0``.
        l2_anchor_weights: Optional explicit anchor vector (one positive
            finite value per ``weight_entity`` record), overriding the
            ``l2_anchor`` presets — the harness seam for anchors the frame
            cannot express, e.g. the pre-selection *design* weights during a
            post-L0 refit. When supplied, ``l2_anchor`` becomes a free-form
            provenance label recorded in options (e.g. ``"design"``).
        l2_basis: The L2 penalty's functional form, with ``r = w / anchor``.
            :data:`L2_BASIS_RECORD` (``"record"``, default) is the historical
            record-weighted ``mean(r ** 2)`` above, unchanged bit for bit.
            :data:`L2_BASIS_CHI_SQUARE` (``"chi_square"``) is GREG's
            anchor-weighted chi-square distance
            ``sum(anchor * (r - 1) ** 2) / sum(anchor)``: zero exactly at
            ``w = anchor``, it pulls toward the anchor itself (target-free
            optimum ``w ∝ anchor`` under ``mass="conserve"``, ``w = anchor``
            under ``mass="free"``) and makes a record's collapse toward zero
            cost its anchor share, where the record basis pulls toward
            ``w ∝ anchor ** 2`` and makes ``r = 0`` free of penalty. Recorded
            in ``options["l2_basis"]``; only consulted when ``l2_lambda > 0``.
        gate_initialization: Optional informed L0 prior and protected-record
            mask, aligned to the weight entity. Requires an Adam L0 solve;
            protected gates remain open throughout training and selection.
        init_mean: Initial expected open-probability of the L0 gates (only used
            when pruning).
        temperature: Hard-concrete temperature (only used when pruning).
        budget_iters: Maximum optimizations the ``target_records`` budget search
            may spend bisecting ``l0_lambda`` (only used when ``target_records``
            is set). Higher resolves the budget finer at a proportional cost.
        budget_search_bracket: The ``(lower, upper)`` penalties the
            ``target_records`` budget search may probe; ``None`` (default) is
            :data:`DEFAULT_L0_SEARCH_BRACKET`, ``[1e-7, 10]``. A warm start
            (``l0_lambda``) outside it is refused, never clamped. The search
            records it in ``options["budget_search"]["search_bracket"]`` and
            stops with ``search_floor_reached`` (``search_ceiling_reached``)
            when a probe on its lower (upper) bound still asks for a smaller
            (larger) penalty. Requires ``target_records``.
        seed: Seed for torch's RNG (the gate sampling), for reproducibility.
        target_loss_weights: Optional non-negative row weights aligned to the
            supplied :class:`TargetSet`. When omitted, every compiled target row
            contributes equally. When supplied, the weights for skipped targets
            are dropped with those targets, and the capped scaled misses for
            compiled rows are averaged with the remaining weights, normalized by
            their sum.
        target_loss_scales: Optional positive row scales aligned to the supplied
            :class:`TargetSet`. When omitted, compiled rows use
            :func:`default_target_loss_scales`, fixed from target values only.
            Supplying scales is mainly for harnesses and specialized releases.
        target_loss_cap: Positive per-row cap on scaled absolute misses. The
            default caps each target's objective contribution at 1000%.
        warm_start_weights: Optional positive starting weights aligned to
            ``weight_entity``. These initialize the optimizer only; the frame's
            original weights still define mass conservation, hard ratio caps,
            diagnostics' initial estimates, and release provenance. Warm starts
            are not yet supported with L0 gates or record-budget search because
            that would also need persisted gate state.
        progress_callback: Optional observer called during optimization with
            JSON-serializable dictionaries such as ``{"kind":
            "calibration_epoch", "epoch": 1, "epochs": 256, "loss": ...}``.
            Build drivers use this to publish staging telemetry; calibration
            results are unchanged.
        retain_best_objective: With ``l2_lambda > 0`` on the plain Adam path
            (free mass, no L0), return the epoch with the lowest objective the
            optimizer minimizes, target loss plus ``l2_lambda`` times the
            penalty, instead of the closing state. Recorded as
            ``options["iterate_selection"] == "best_feasible_objective"``.
            Without an L2 penalty the solve already keeps its best target-loss
            epoch, and the flag changes nothing.
        return_frame: ``True`` (default) returns the calibrated frame as
            :attr:`CalibrationResult.frame`. ``False`` returns ``frame=None``
            for a caller that needs only the weights and diagnostics, so the
            result keeps nothing of the input's tables alive. Every other
            field is the same, and the calibrated weights pass the same
            weight checks :meth:`~microcosm.frame.Frame.with_weights` makes
            (forward kind transition, the mass policy), so a vector that
            breaks them is refused either way. Building the frame also
            re-checks the input frame's table invariants; without a frame
            they are not re-checked (they already held when the input frame
            was built, unless a caller changed its tables in place since).
        target_rows: Optional :class:`~microcosm.calibrate.stored_rows.StoredTargetRows`:
            measure columns stored as sparse rows before calibration. When
            given, the matrix is compiled by
            :func:`~microcosm.calibrate.stored_rows.build_constraint_matrix_from_rows`:
            a target whose measure names a stored row reads it for the records
            ``frame`` holds (found by id), not the frame's column, and every
            other target is compiled from the frame; the result is the one the
            frame's columns would give if they held the rows' values. ``None``
            (default) compiles every target from the frame's columns.

    Returns:
        A :class:`CalibrationResult` with the calibrated frame (``None`` when
        ``return_frame=False``), per-target diagnostics, loss trajectory, and
        any skipped targets.

    Raises:
        TypeError: If ``return_frame`` is not a bool.
        ValueError: If ``method`` is unknown, ``mass`` is not ``"free"`` or
            ``"conserve"``, ``epochs`` is not positive, ``max_weight_ratio`` is
            given and is not ``> 0``, or ``target_records`` is given and is not
            a positive integer, if ``l1_lambda`` or ``l2_lambda`` is negative or
            non-finite, if ``l1_lambda`` is used outside ``method="prox"``, if
            ``method="prox"`` is combined with L0/budget pruning or
            ``l2_lambda``, if ``l2_basis`` is unknown, if
            ``mass_parametrization`` is unknown or is ``"softmax"`` outside
            an Adam ``mass="conserve"`` solve without L0 gates, if
            ``max_weight_reference`` is given without ``max_weight_ratio``,
            outside the Adam solve without L0 gates, misaligned, not strictly
            positive, or (under ``mass="conserve"``) too small to admit the
            total, if
            ``budget_search_bracket`` is malformed or given without
            ``target_records``, if a ``target_records`` warm start
            (``l0_lambda``) lies outside the search bracket, or if no
            targets compile (from the matrix build).
    """

    import torch

    if method == "apg":
        warnings.warn(
            "method='apg' is deprecated and now aliases method='adam'; result "
            "options record the normalized method='adam'.",
            DeprecationWarning,
            stacklevel=2,
        )
        method = "adam"
    if method not in ("adam", "prox"):
        raise ValueError(
            f"Unknown method {method!r}; supported: 'adam' (Adam on log-weights), "
            "'prox' (proximal gradient on raw weights, for the l1_lambda penalty), "
            "and deprecated alias 'apg' -> 'adam'."
        )
    _check_mass(mass)
    if not isinstance(return_frame, bool):
        raise TypeError(
            f"return_frame must be a bool, got {type(return_frame).__name__}."
        )
    if mass_reason is not None:
        if mass != FREE_MASS:
            raise ValueError(
                "mass_reason requires mass='free'; a mass-conserving "
                "calibration appends no mass record to carry it."
            )
        if not isinstance(mass_reason, str) or not mass_reason.strip():
            raise ValueError("mass_reason must be a non-empty string when provided.")
    _check_epochs_and_weight_ratio(
        epochs,
        max_weight_ratio,
        mass=mass,
        reference_bound=max_weight_reference is not None,
    )
    max_weight_reference = _checked_max_weight_reference(
        max_weight_reference,
        max_weight_ratio,
        method=method,
        l0_lambda=l0_lambda,
        target_records=target_records,
    )
    if gate_initialization is not None:
        if method != "adam" or (target_records is None and l0_lambda <= 0):
            raise ValueError("gate_initialization requires an Adam L0 solve.")
    if target_records is not None and (
        not isinstance(target_records, int) or target_records <= 0
    ):
        raise ValueError(
            f"target_records must be a positive integer, got {target_records!r}."
        )
    l2_anchor_weights = _checked_l2_options(
        l2_lambda,
        l2_basis,
        mass_parametrization,
        l2_anchor,
        l2_anchor_weights,
        method=method,
        mass=mass,
        l0_lambda=l0_lambda,
        target_records=target_records,
    )
    if not math.isfinite(l1_lambda) or l1_lambda < 0.0:
        raise ValueError(
            f"l1_lambda must be finite and non-negative, got {l1_lambda!r}."
        )
    if l1_lambda > 0.0 and method != "prox":
        raise ValueError(
            "l1_lambda requires method='prox': the nonsmooth L1 penalty needs the "
            "proximal soft-threshold step, which Adam cannot provide (no exact zeros)."
        )
    if method == "prox" and (l0_lambda > 0.0 or target_records is not None):
        raise ValueError(
            "method='prox' is the L1 selection path and does not use L0 gates; pass "
            "l0_lambda=0 and target_records=None (use method='adam' for L0/budget search)."
        )
    if method == "prox" and l2_lambda > 0.0:
        raise ValueError(
            "method='prox' does not implement l2_lambda; use method='adam' for the "
            "L2 concentration penalty or pass l2_lambda=0."
        )
    if warm_start_weights is not None and (
        l0_lambda > 0.0 or target_records is not None
    ):
        raise ValueError(
            "warm_start_weights is not supported with L0 pruning or target_records "
            "budget search yet; persisted gate state is needed for a faithful "
            "warm start of sparse calibration."
        )
    if budget_iters <= 0:
        raise ValueError(f"budget_iters must be positive, got {budget_iters!r}.")
    if budget_search_bracket is not None and target_records is None:
        raise ValueError(
            "budget_search_bracket applies to a target_records budget search."
        )
    search_bracket = (
        DEFAULT_L0_SEARCH_BRACKET
        if budget_search_bracket is None
        else _check_l0_search_bracket(budget_search_bracket)
    )
    if target_records is not None and l0_lambda > 0.0:
        _check_warm_start_in_bracket(l0_lambda, search_bracket)
    if budget_basis not in BUDGET_BASES:
        raise ValueError(
            f"budget_basis must be one of {sorted(BUDGET_BASES)}, got {budget_basis!r}."
        )
    if budget_basis != BUDGET_BASIS_NONZERO_COUNT and target_records is None:
        raise ValueError("budget_basis applies to a target_records budget search.")
    if feasible_draw_pi_hi is not None:
        if target_records is None or budget_basis != BUDGET_BASIS_OPEN_PROBABILITY_MASS:
            raise ValueError(
                "feasible_draw_pi_hi requires a target_records budget search on the "
                "open-probability-mass basis."
            )
        if (
            isinstance(feasible_draw_pi_hi, bool)
            or not isinstance(feasible_draw_pi_hi, int | float)
            or not math.isfinite(feasible_draw_pi_hi)
            or not (0.0 < float(feasible_draw_pi_hi) <= 1.0)
        ):
            raise ValueError(
                "feasible_draw_pi_hi must be a finite value in (0, 1], got "
                f"{feasible_draw_pi_hi!r}."
            )
        feasible_draw_pi_hi = float(feasible_draw_pi_hi)
    target_loss_cap = _validate_target_loss_cap(target_loss_cap)

    target_loss_weights_input = _validate_target_loss_weights(
        target_loss_weights,
        (len(targets),),
    )
    target_loss_scales_input = (
        None
        if target_loss_scales is None
        else _validate_target_loss_scales(
            target_loss_scales,
            (len(targets),),
            targets=np.asarray([target.value for target in targets], dtype=np.float64),
        )
    )
    problem = (
        build_constraint_matrix(frame, targets, weight_entity)
        if target_rows is None
        else build_constraint_matrix_from_rows(
            frame, targets, target_rows, weight_entity
        )
    )
    initial = problem.initial_weights
    w0 = initial.values
    prune_atol = _PRUNE_REL_ATOL * float(np.mean(w0))
    _check_l2_anchor_shape(l2_anchor_weights, w0.shape)
    _check_max_weight_reference(max_weight_reference, w0, max_weight_ratio, mass=mass)

    torch.manual_seed(seed)
    matrix_t = _torch_constraint_matrix(problem.matrix)
    targets_t = torch.tensor(problem.target_vector, dtype=torch.float32)
    target_loss_weights_np: np.ndarray | None = None
    target_loss_scales_np: np.ndarray
    target_loss_scale_kind = "default_target"
    if target_loss_weights_input is not None:
        weights_by_key = {
            target.key: weight
            for target, weight in zip(targets, target_loss_weights_input, strict=True)
        }
        target_loss_weights_np = np.asarray(
            [weights_by_key[target.key] for target in problem.targets],
            dtype=np.float64,
        )
        target_loss_weights_np = _validate_target_loss_weights(
            target_loss_weights_np,
            problem.target_vector.shape,
        )
    if target_loss_scales_input is not None:
        scales_by_key = {
            target.key: scale
            for target, scale in zip(targets, target_loss_scales_input, strict=True)
        }
        target_loss_scales_np = np.asarray(
            [scales_by_key[target.key] for target in problem.targets],
            dtype=np.float64,
        )
        target_loss_scales_np = _validate_target_loss_scales(
            target_loss_scales_np,
            problem.target_vector.shape,
            targets=problem.target_vector,
        )
        target_loss_scale_kind = "provided"
    else:
        target_loss_scales_np = default_target_loss_scales(problem.target_vector)
    target_loss_weights_t = (
        torch.tensor(target_loss_weights_np, dtype=torch.float32)
        if target_loss_weights_np is not None
        else None
    )
    target_loss_scales_t = torch.tensor(target_loss_scales_np, dtype=torch.float32)

    iterate_selection_receipt: dict[str, object] = {}
    budget_search: dict[str, object] | None = None
    if method == "prox":
        # L1 path: proximal gradient (ISTA) on raw weights. The soft-threshold
        # drives unneeded records to exact zero, so L1 selects a sparse weighted
        # subset jointly with calibrating it (the convex analog of the L0 gates).
        effective_l0 = 0.0
        gate_open_probabilities = None
        final_weights, trajectory = _optimize_proximal(
            matrix_t,
            targets_t,
            target_loss_weights_t,
            target_loss_scales_t,
            target_loss_cap,
            w0,
            epochs=epochs,
            learning_rate=learning_rate,
            conserve_mass=(mass == CONSERVE_MASS),
            max_weight_ratio=max_weight_ratio,
            warm_start_weights=warm_start_weights,
            l1_lambda=l1_lambda,
            prune_atol=prune_atol,
            progress_callback=progress_callback,
        )
        n_nonzero = int((final_weights > prune_atol).sum())
        if n_nonzero == 0:
            if l1_lambda > 0.0:
                raise ValueError(
                    f"L1 penalty zeroed every weight: l1_lambda={l1_lambda!r} "
                    "overwhelmed the fit loss. Lower l1_lambda."
                )
            raise ValueError(
                "method='prox' returned every calibrated weight as zero. "
                "Microcosm frames require at least one positive calibrated weight; "
                "use method='adam', mass='conserve', or a target surface that "
                "does not make zero total mass optimal."
            )
    elif target_records is not None:
        # Budget control (Finding 3): search l0_lambda so the achieved non-zero
        # count tracks target_records. The supplied l0_lambda (if any) is the
        # warm start; the search reports the penalty it settled on.
        budget_search = {}
        (
            final_weights,
            trajectory,
            effective_l0,
            n_nonzero,
            gate_open_probabilities,
        ) = _search_l0_lambda_for_budget(
            matrix_t,
            targets_t,
            target_loss_weights_t,
            target_loss_scales_t,
            target_loss_cap,
            w0,
            target_records=target_records,
            epochs=epochs,
            learning_rate=learning_rate,
            conserve_mass=(mass == CONSERVE_MASS),
            max_weight_ratio=max_weight_ratio,
            l2_lambda=l2_lambda,
            l2_anchor=l2_anchor,
            l2_anchor_weights=l2_anchor_weights,
            l2_basis=l2_basis,
            init_mean=init_mean,
            temperature=temperature,
            seed=seed,
            prune_atol=prune_atol,
            initial_lambda=(l0_lambda if l0_lambda > 0.0 else None),
            progress_callback=progress_callback,
            budget_iters=budget_iters,
            budget_basis=budget_basis,
            feasible_draw_pi_hi=feasible_draw_pi_hi,
            search_receipt=budget_search,
            search_bracket=search_bracket,
            return_gate_open_probabilities=True,
            **(
                {}
                if gate_initialization is None
                else {"gate_initialization": gate_initialization}
            ),
        )
    else:
        effective_l0 = l0_lambda
        final_weights, trajectory, gate_open_probabilities = _optimize(
            matrix_t,
            targets_t,
            target_loss_weights_t,
            target_loss_scales_t,
            target_loss_cap,
            w0,
            epochs=epochs,
            learning_rate=learning_rate,
            conserve_mass=(mass == CONSERVE_MASS),
            max_weight_ratio=max_weight_ratio,
            warm_start_weights=warm_start_weights,
            l0_lambda=effective_l0,
            l2_lambda=l2_lambda,
            l2_anchor=l2_anchor,
            l2_anchor_weights=l2_anchor_weights,
            l2_basis=l2_basis,
            mass_parametrization=mass_parametrization,
            target_records=target_records,
            init_mean=init_mean,
            temperature=temperature,
            progress_callback=progress_callback,
            return_gate_open_probabilities=True,
            selection_receipt=iterate_selection_receipt,
            retain_best_objective=retain_best_objective,
            **(
                {}
                if gate_initialization is None
                else {"gate_initialization": gate_initialization}
            ),
            **(
                {}
                if max_weight_reference is None
                else {"weight_bound_reference": max_weight_reference}
            ),
        )
        n_nonzero = int((final_weights > prune_atol).sum())
        if effective_l0 > 0.0 and n_nonzero == 0:
            # Every gate closed: the penalty overwhelmed the fit loss (under
            # Adam the tug-of-war is about gradient sign, so a penalty far
            # above the loss marches every gate logit shut). The kernel would
            # reject the all-zero vector with an opaque "Weights cannot be all
            # zero" — name the cause and the remedies here instead.
            raise ValueError(
                f"L0 pruning closed every gate: l0_lambda={effective_l0!r} "
                "overwhelmed the fit loss and every calibrated weight is "
                "zero. Lower l0_lambda, or use target_records= budget "
                "control, which adapts the penalty to a survivor count."
            )

    calibrated = initial.with_values(final_weights, kind=WeightKind.CALIBRATED)
    new_frame = _apply_weights(
        frame,
        weight_entity,
        initial,
        calibrated,
        mass,
        targets,
        mass_reason=mass_reason,
        return_frame=return_frame,
    )

    diagnostics = _build_diagnostics(problem, frame, w0, final_weights)
    # One closing eval-mode loss on the RETURNED weights (Finding 8): the same
    # capped weighted-MAPE loss the optimizer minimizes, evaluated after the closing
    # mass/cap projections — so final_loss describes
    # what calibrate returns, not the trajectory's pre-projection tail.
    closing_loss = relative_error_loss(
        problem.estimates(final_weights),
        problem.target_vector,
        target_loss_weights=target_loss_weights_np,
        target_loss_scales=target_loss_scales_np,
        target_loss_cap=target_loss_cap,
    )
    effective_target_loss_weights = (
        np.ones(problem.target_vector.shape, dtype=np.float64)
        if target_loss_weights_np is None
        else target_loss_weights_np.copy()
    )

    return CalibrationResult(
        frame=new_frame,
        weight_entity=weight_entity,
        weights=final_weights,
        initial_weights=w0.copy(),
        diagnostics=diagnostics,
        loss_trajectory=trajectory,
        skipped=problem.skipped,
        problem=problem,
        l0_lambda=effective_l0,
        n_nonzero=n_nonzero,
        closing_loss=closing_loss,
        target_loss_weights=effective_target_loss_weights,
        target_loss_scales=target_loss_scales_np.copy(),
        target_loss_cap=target_loss_cap,
        options={
            "gate_initialization_supplied": gate_initialization is not None,
            "budget_basis": budget_basis,
            "feasible_draw_pi_hi": feasible_draw_pi_hi,
            "budget_search": budget_search,
            "method": method,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "iterate_selection": (
                "closing_state"
                if method != "adam"
                or mass != FREE_MASS
                or l0_lambda != 0.0
                or target_records is not None
                or (l2_lambda != 0.0 and not retain_best_objective)
                else "best_feasible_objective"
                if l2_lambda != 0.0
                else "best_feasible_loss"
            ),
            "iterate_selection_receipt": iterate_selection_receipt,
            "mass": mass,
            "mass_reason": mass_reason,
            "mass_parametrization": mass_parametrization,
            "max_weight_ratio": max_weight_ratio,
            "target_records": target_records,
            "l1_lambda": l1_lambda,
            "l1_penalty": "mean_initial_weight_ratio_abs",
            "l2_lambda": l2_lambda,
            "l2_anchor": l2_anchor,
            "l2_anchor_weights_supplied": l2_anchor_weights is not None,
            "l2_basis": l2_basis,
            "l2_penalty": _l2_penalty_label(
                l2_basis,
                "explicit_anchor" if l2_anchor_weights is not None else l2_anchor,
            ),
            "seed": seed,
            "target_loss_weights": _target_loss_weight_options(target_loss_weights_np),
            "target_loss_scales": _target_loss_scale_options(
                target_loss_scales_np,
                kind=target_loss_scale_kind,
                target_loss_cap=target_loss_cap,
                targets=problem.target_vector,
                target_loss_weights=target_loss_weights_np,
            ),
            "warm_start_weights": {
                "enabled": warm_start_weights is not None,
                "kind": "explicit" if warm_start_weights is not None else None,
            },
            "matrix_format": (
                "sparse_csr" if matrix_t.layout == torch.sparse_csr else "dense"
            ),
            # Only a solve under a declared reference records its bound, so
            # the options of every other solve are unchanged.
            **(
                {}
                if max_weight_reference is None
                else {
                    "weight_bound": _weight_bound_options(
                        max_weight_reference, w0, final_weights, max_weight_ratio
                    )
                }
            ),
        },
        gate_open_probabilities=gate_open_probabilities,
    )


def solve_constraint_system(
    matrix,
    targets: np.ndarray,
    initial_weights: np.ndarray,
    *,
    target_loss_weights: np.ndarray | None = None,
    target_loss_scales: np.ndarray | None = None,
    target_loss_cap: float = _DEFAULT_TARGET_LOSS_CAP,
    mass: str = FREE_MASS,
    mass_parametrization: str = MASS_PARAMETRIZATION_PROJECTION,
    max_weight_ratio: float | None = None,
    max_weight_reference: np.ndarray | None = None,
    l2_lambda: float = 0.0,
    l2_anchor: str = "initial",
    l2_anchor_weights: np.ndarray | None = None,
    l2_basis: str = L2_BASIS_RECORD,
    epochs: int = 256,
    learning_rate: float = 0.02,
    seed: int = 0,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run :func:`calibrate`'s Adam solve, without L0 gates, on a prebuilt system.

    ``matrix`` is the targets x records constraint matrix. A SciPy sparse
    matrix becomes the torch operator :func:`calibrate` builds; any other
    operator (a torch tensor, or an object with ``shape``, a non-CSR
    ``layout`` and ``@``) is used as given, so its own float32 arithmetic is
    kept. ``targets`` holds one finite value per row and ``initial_weights``
    one weight per column, held to a frame's weight rules. The options, their
    defaults and their checks are :func:`calibrate`'s.

    Returns:
        ``(weights, trajectory)``, as :func:`calibrate` reports ``weights``
        and ``loss_trajectory``.
    """

    import torch

    _check_mass(mass)
    _check_epochs_and_weight_ratio(
        epochs,
        max_weight_ratio,
        mass=mass,
        reference_bound=max_weight_reference is not None,
    )
    max_weight_reference = _checked_max_weight_reference(
        max_weight_reference,
        max_weight_ratio,
        method="adam",
        l0_lambda=0.0,
        target_records=None,
    )
    l2_anchor_weights = _checked_l2_options(
        l2_lambda,
        l2_basis,
        mass_parametrization,
        l2_anchor,
        l2_anchor_weights,
        method="adam",
        mass=mass,
        l0_lambda=0.0,
        target_records=None,
    )
    w0 = Weights(initial_weights, kind=WeightKind.DESIGN).values
    target_vector = np.asarray(targets, dtype=np.float64)
    if target_vector.ndim != 1 or not np.isfinite(target_vector).all():
        raise ValueError("targets must be one-dimensional and finite.")
    if tuple(matrix.shape) != (target_vector.shape[0], w0.shape[0]):
        raise ValueError(
            f"matrix shape {tuple(matrix.shape)} must be (targets, records) = "
            f"{(target_vector.shape[0], w0.shape[0])}."
        )
    _check_l2_anchor_shape(l2_anchor_weights, w0.shape)
    _check_max_weight_reference(max_weight_reference, w0, max_weight_ratio, mass=mass)
    target_loss_cap = _validate_target_loss_cap(target_loss_cap)
    target_loss_weights = _validate_target_loss_weights(
        target_loss_weights, target_vector.shape
    )
    target_loss_scales = (
        default_target_loss_scales(target_vector)
        if target_loss_scales is None
        else _validate_target_loss_scales(
            target_loss_scales, target_vector.shape, targets=target_vector
        )
    )

    torch.manual_seed(seed)
    operator = (
        _torch_constraint_matrix(sparse.csr_array(matrix))
        if sparse.issparse(matrix)
        else matrix
    )
    return _optimize(
        operator,
        torch.tensor(target_vector, dtype=torch.float32),
        (
            None
            if target_loss_weights is None
            else torch.tensor(target_loss_weights, dtype=torch.float32)
        ),
        torch.tensor(target_loss_scales, dtype=torch.float32),
        target_loss_cap,
        w0,
        epochs=epochs,
        learning_rate=learning_rate,
        conserve_mass=(mass == CONSERVE_MASS),
        max_weight_ratio=max_weight_ratio,
        l0_lambda=0.0,
        l2_lambda=l2_lambda,
        l2_anchor=l2_anchor,
        l2_anchor_weights=l2_anchor_weights,
        l2_basis=l2_basis,
        mass_parametrization=mass_parametrization,
        target_records=None,
        init_mean=0.999,
        temperature=0.25,
        progress_callback=progress_callback,
        **(
            {}
            if max_weight_reference is None
            else {"weight_bound_reference": max_weight_reference}
        ),
    )


def rebuild_calibration_result(
    frame: Frame,
    targets: TargetSet,
    *,
    weight_entity: str = "household",
    weights: np.ndarray,
    loss_trajectory: np.ndarray,
    l0_lambda: float,
    n_nonzero: int,
    target_loss_weights: np.ndarray,
    target_loss_scales: np.ndarray,
    target_loss_cap: float,
    options: Mapping[str, object],
    gate_open_probabilities: np.ndarray | None = None,
    closing_loss: float | None = None,
) -> CalibrationResult:
    """Re-assemble a :class:`CalibrationResult` from a solve's persisted outputs.

    Compiles ``targets`` against ``frame`` exactly as :func:`calibrate` does,
    places ``weights`` on the frame under the recorded mass policy
    (``options["mass"]`` / ``options["mass_reason"]``), and rebuilds the
    per-target diagnostics and the closing loss from the compiled system.
    Nothing is optimised: this is the checkpoint/resume seam for builds whose
    solve is expensive and whose later stages (an exact-count draw, a refit)
    need only the solve's outputs. ``closing_loss``, when supplied, must agree
    with the recomputed loss to a relative 1e-9; a mismatch means the frame,
    the targets or the weights are not the ones the outputs were cut from.
    """
    problem = build_constraint_matrix(frame, targets, weight_entity)
    if problem.skipped:
        names = ", ".join(skipped.target.name for skipped in problem.skipped[:5])
        raise ValueError(
            f"cannot rebuild a result with {len(problem.skipped)} uncompilable "
            f"target(s): {names}."
        )
    initial = problem.initial_weights
    w0 = np.asarray(initial.values, dtype=np.float64)
    final_weights = np.asarray(weights, dtype=np.float64)
    if final_weights.shape != w0.shape:
        raise ValueError(
            f"weights shape {final_weights.shape} must match the {w0.shape} "
            f"{weight_entity!r} weight vector."
        )
    if not np.isfinite(final_weights).all() or (final_weights < 0.0).any():
        raise ValueError("weights must be finite and non-negative.")
    trajectory = np.asarray(loss_trajectory, dtype=np.float64)
    if trajectory.ndim != 1 or trajectory.size == 0:
        raise ValueError("loss_trajectory must be a non-empty vector.")
    loss_weights = _validate_target_loss_weights(
        np.asarray(target_loss_weights, dtype=np.float64), problem.target_vector.shape
    )
    loss_scales = _validate_target_loss_scales(
        np.asarray(target_loss_scales, dtype=np.float64),
        problem.target_vector.shape,
        targets=problem.target_vector,
    )
    loss_cap = _validate_target_loss_cap(target_loss_cap)
    if gate_open_probabilities is not None:
        gate_open_probabilities = np.asarray(gate_open_probabilities, dtype=np.float64)
        if gate_open_probabilities.shape != w0.shape:
            raise ValueError("gate_open_probabilities must align with the weights.")
    mass = str(options.get("mass", FREE_MASS))
    if mass not in (CONSERVE_MASS, FREE_MASS):
        raise ValueError(f"options['mass'] must be conserve or free, got {mass!r}.")
    mass_reason = options.get("mass_reason")
    calibrated = initial.with_values(final_weights, kind=WeightKind.CALIBRATED)
    new_frame = _apply_weights(
        frame,
        weight_entity,
        initial,
        calibrated,
        mass,
        targets,
        mass_reason=None if mass_reason is None else str(mass_reason),
    )
    diagnostics = _build_diagnostics(problem, frame, w0, final_weights)
    recomputed = relative_error_loss(
        problem.estimates(final_weights),
        problem.target_vector,
        target_loss_weights=loss_weights,
        target_loss_scales=loss_scales,
        target_loss_cap=loss_cap,
    )
    if closing_loss is not None and not math.isclose(
        float(closing_loss), float(recomputed), rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError(
            f"closing loss {closing_loss!r} disagrees with the loss recomputed on "
            f"the compiled system ({recomputed!r}); the frame, targets or weights "
            "are not the ones these outputs were cut from."
        )
    return CalibrationResult(
        frame=new_frame,
        weight_entity=weight_entity,
        weights=final_weights,
        initial_weights=w0.copy(),
        diagnostics=diagnostics,
        loss_trajectory=trajectory,
        skipped=problem.skipped,
        problem=problem,
        l0_lambda=float(l0_lambda),
        n_nonzero=int(n_nonzero),
        closing_loss=float(recomputed),
        target_loss_weights=loss_weights,
        target_loss_scales=loss_scales,
        target_loss_cap=loss_cap,
        options=dict(options),
        gate_open_probabilities=gate_open_probabilities,
    )


def _apply_weights(
    frame: Frame,
    weight_entity: str,
    initial: Weights,
    calibrated: Weights,
    mass: str,
    targets: TargetSet,
    *,
    mass_reason: str | None = None,
    return_frame: bool = True,
) -> Frame | None:
    """Place the calibrated weights on the frame with the right mass policy.

    ``mass="conserve"`` uses the kernel's ``CONSERVE_MASS`` (the total is held
    to the input within rtol, so the kernel's conservation check passes).
    ``mass="free"`` declares a :class:`~microcosm.frame.MassChange`: the total
    moved on purpose to fit the targets, and the change is recorded on the
    frame's mass log with the caller's ``mass_reason`` when supplied, else a
    generic reason naming the calibration.

    With ``return_frame=False`` no frame is built: the weights go through the
    same weight checks ``Frame.with_weights`` makes
    (``Frame._checked_weight_change``), and ``None`` is returned.
    """
    if mass == CONSERVE_MASS:
        from microcosm.frame import CONSERVE_MASS as FRAME_CONSERVE

        policy: str | MassChange = FRAME_CONSERVE
    else:
        factor = calibrated.total / initial.total if initial.total != 0 else None
        reason = mass_reason or (
            f"calibrated {weight_entity!r} weights to {len(targets)} target(s) "
            "(capped weighted-MAPE loss); total mass free to move"
        )
        policy = MassChange(factor=factor, reason=reason)
    if not return_frame:
        frame._checked_weight_change(weight_entity, calibrated, mass=policy)
        return None
    return frame.with_weights(weight_entity, calibrated, mass=policy)


def _phase_callback(
    progress_callback: Callable[[dict[str, object]], None] | None,
    phase: str,
) -> Callable[[dict[str, object]], None] | None:
    if progress_callback is None:
        return None

    def callback(event: dict[str, object]) -> None:
        progress_callback({"phase": phase, **event})

    return callback


def _selected_person_mask(
    frame: Frame,
    weight_entity: str,
    selected_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a selected weight-entity row mask to person rows and entity ids."""
    schema = frame.schema
    entity_table = frame.table(weight_entity)
    entity_ids = entity_table[schema.entity_id_column(weight_entity)].to_numpy()
    if selected_mask.shape != (len(entity_ids),):
        raise ValueError(
            "selected_mask must align with the calibrated weight entity: "
            f"got {selected_mask.shape}, expected {(len(entity_ids),)}."
        )
    selected_ids = entity_ids[selected_mask]
    if weight_entity == schema.person_entity:
        return selected_mask.copy(), selected_ids.copy()
    if weight_entity not in schema.group_entities:
        raise ValueError(
            f"Post-L0 refit can only map the person entity or a group entity; "
            f"got {weight_entity!r}."
        )
    membership = frame.person[schema.membership_column(weight_entity)].to_numpy()
    person_mask = np.isin(membership, selected_ids)
    return person_mask, selected_ids.copy()


def _with_exact_k_full_pool_weights(
    subset: Frame,
    pool: Frame,
    weight_entity: str,
    support_inclusion_probabilities: np.ndarray,
) -> Frame:
    """Set the selected support's normalized Horvitz--Thompson baseline.

    For selection indicator ``I_i`` with marginal inclusion probability
    ``q_i``, ``E[I_i * w_i / q_i] = w_i``. Thus the sum of ``I_i * w_i / q_i``
    is an unbiased estimator of full-pool mass. The pool total is known here,
    so the realized Horvitz--Thompson weights are subsequently projected to
    that exact total while preserving their relative ``w_i / q_i`` allocation.
    """
    selected = subset.resolve_weights(weight_entity)
    pool_total = pool.resolve_weights(weight_entity).total
    inverse_probability_values = selected.values / support_inclusion_probabilities
    expanded_values = _project_to_total(
        inverse_probability_values,
        pool_total,
        max_weight_ratio=None,
        initial_weights=inverse_probability_values,
    )
    expanded = selected.with_values(expanded_values, kind=selected.kind)
    return subset.with_weights(
        weight_entity,
        expanded,
        mass=MassChange(
            factor=pool_total / selected.total,
            reason=(
                "exact-k selected-support Horvitz-Thompson weights normalized "
                "to the known full-pool mass"
            ),
        ),
    )


def refit_l0_selection(
    frame: Frame,
    targets: TargetSet,
    selection: CalibrationResult,
    *,
    weight_entity: str | None = None,
    support: np.ndarray | None = None,
    k: int | None = None,
    support_inclusion_probabilities: np.ndarray | None = None,
    epochs: int = 256,
    learning_rate: float = 0.02,
    mass: str = FREE_MASS,
    mass_reason: str | None = None,
    mass_parametrization: str = MASS_PARAMETRIZATION_PROJECTION,
    max_weight_ratio: float | None = None,
    l2_lambda: float = 0.0,
    l2_anchor: str = "initial",
    l2_basis: str = L2_BASIS_RECORD,
    init_mean: float = 0.999,
    temperature: float = 0.25,
    budget_iters: int = _DEFAULT_BUDGET_ITERS,
    seed: int = 0,
    target_loss_weights: np.ndarray | None = None,
    target_loss_scales: np.ndarray | None = None,
    target_loss_cap: float = _DEFAULT_TARGET_LOSS_CAP,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    retain_best_objective: bool = False,
    target_rows: StoredTargetRows | None = None,
) -> L0RefitResult:
    """Refit ordinary calibration on a frozen support from an L0 solve.

    Use this when the caller has already run :func:`calibrate` with L0 pruning
    and wants to reuse a frozen selection. By default the refit preserves the
    existing path: it subsets to records whose L0 weights survived. A caller may
    instead pass the stage-2 exact-k ``support`` index array together with ``k``;
    :func:`~microcosm.calibrate.exact_k.assert_exact_k_support` then applies the
    named, fail-closed cardinality gate before any refit work. In either case the
    gates and L0 penalty are removed and :func:`calibrate` runs again with
    ``l0_lambda=0`` on only the selected records.

    ``mass_reason`` carries a caller's calibration provenance into the refit.

    The explicit exact-k path subsets the original ``frame`` rather than
    ``selection.frame``. A record may have positive open probability while its
    deterministic L0 gate is closed; starting from the original frame keeps
    such a valid stage-2 draw available to ordinary log-weight calibration.
    Its selected design weights become ``w_i / q_i`` using the required,
    support-aligned ``support_inclusion_probabilities``, then are normalized to
    the original frame's known full-pool mass as described in this module's
    estimator note. Omitting ``support``, ``k``, and the inclusion probabilities
    explicitly selects the existing thresholded path and leaves its starting
    weights unchanged.
    ``l2_lambda`` applies the soft concentration penalty to the refit itself —
    the stage whose weights this function returns; the default ``0.0`` keeps
    the refit unpenalized.

    On the legacy path, the refit's starting weights are the *selection stage's
    calibrated weights*, which are already concentrated — so with
    ``l2_anchor="initial"`` a strong penalty pulls toward their square (more
    concentration, lower ESS). Pass ``l2_anchor="uniform"`` when the penalty's
    job is to spread the returned weights, or ``l2_anchor="design"`` to anchor at
    the *pre-selection* initial weights of the surviving records — "stay near
    the survey design", the natural choice when the candidate frame carries
    real design weights rather than a uniform reset. On the explicit exact-k
    path, the starting weights and design anchor instead use the original-frame
    design weights after the same normalized Horvitz--Thompson projection.
    ``l2_basis`` selects the refit penalty's form (see :func:`calibrate`);
    ``"chi_square"`` with the ``"design"`` anchor pulls the returned weights
    toward the survivors' design weights themselves rather than their square.
    ``mass_parametrization`` applies to the refit, which has no gates (see
    :func:`calibrate`).
    ``target_rows`` compiles the refit's matrix from stored constraint rows
    (see :func:`calibrate`), found by the subset's record ids, so the same rows
    serve the selection's pool and the refit's subset.
    """
    if l2_anchor not in ("initial", "uniform", "design"):
        raise ValueError(
            "refit l2_anchor must be 'initial', 'uniform', or 'design', got "
            f"{l2_anchor!r}."
        )
    refit_entity = selection.weight_entity if weight_entity is None else weight_entity
    if selection.weight_entity != refit_entity:
        raise ValueError(
            "weight_entity must match the L0 selection weight entity: "
            f"{refit_entity!r} != {selection.weight_entity!r}."
        )
    if selection.l0_lambda <= 0.0:
        raise ValueError(
            "refit_l0_selection requires a selection result produced with "
            "positive L0 pruning."
        )

    if (support is None) != (k is None):
        raise ValueError(
            "support and k must be provided together for an exact-k frozen-support "
            "refit."
        )
    if support is None:
        if support_inclusion_probabilities is not None:
            raise ValueError(
                "support_inclusion_probabilities may only be provided with "
                "support and k for an exact-k frozen-support refit."
            )
        selected_mask = selection.weights > (
            _PRUNE_REL_ATOL * float(np.mean(selection.initial_weights))
        )
        if selection.frame is None:
            raise ValueError(
                "refit_l0_selection selects the survivors from the selection's "
                "calibrated frame, and this selection carries none (it was "
                "calibrated with return_frame=False). Calibrate the selection "
                "with return_frame=True, or pass support and k for an exact-k "
                "refit, which selects from the original frame."
            )
        subset_source = selection.frame
        selected_inclusion_probabilities = None
    else:
        selected_indices = assert_exact_k_support(
            support,
            k,
            pool_size=len(selection.weights),
        )
        if support_inclusion_probabilities is None:
            raise ValueError(
                "support_inclusion_probabilities are required for an exact-k "
                "frozen-support refit."
            )
        try:
            supplied_probabilities = np.asarray(support_inclusion_probabilities)
        except (TypeError, ValueError):
            raise ValueError(
                "support_inclusion_probabilities must be a one-dimensional "
                "numeric vector aligned with support."
            ) from None
        if supplied_probabilities.dtype.kind == "c":
            raise ValueError(
                "support_inclusion_probabilities must be a one-dimensional "
                "numeric vector aligned with support."
            )
        try:
            supplied_probabilities = np.asarray(
                supplied_probabilities,
                dtype=np.float64,
            )
        except (TypeError, ValueError):
            raise ValueError(
                "support_inclusion_probabilities must be a one-dimensional "
                "numeric vector aligned with support."
            ) from None
        if supplied_probabilities.shape != selected_indices.shape:
            raise ValueError(
                "support_inclusion_probabilities must be one-dimensional and "
                "aligned with support: "
                f"got shape {supplied_probabilities.shape}, expected "
                f"{selected_indices.shape}."
            )
        if not np.isfinite(supplied_probabilities).all():
            raise ValueError("support_inclusion_probabilities must be finite.")
        if ((supplied_probabilities <= 0.0) | (supplied_probabilities > 1.0)).any():
            raise ValueError("support_inclusion_probabilities must lie in (0, 1].")
        support_order = np.argsort(np.asarray(support), kind="stable")
        selected_inclusion_probabilities = supplied_probabilities[support_order]
        selected_mask = np.zeros(len(selection.weights), dtype=bool)
        selected_mask[selected_indices] = True
        subset_source = frame
    if not selected_mask.any():
        raise ValueError("Cannot refit an L0 selection with no retained records.")
    person_mask, selected_ids = _selected_person_mask(
        frame, refit_entity, selected_mask
    )
    subset = subset_source.select(person_mask)
    if k is not None:
        realized_count = subset.n(refit_entity)
        assert_exact_k_support(
            np.arange(realized_count, dtype=np.int64),
            k,
            pool_size=realized_count,
        )
        if selected_inclusion_probabilities is None:  # pragma: no cover
            raise RuntimeError("exact-k refit lost its inclusion probabilities.")
        subset = _with_exact_k_full_pool_weights(
            subset,
            frame,
            refit_entity,
            selected_inclusion_probabilities,
        )

    refit_l2_anchor_weights = None
    if l2_anchor == "design":
        # The legacy branch uses the pre-selection design prior on survivors.
        # The exact-k branch uses that same prior after its full-pool ratio
        # normalization, keeping the anchor on the refit's expanded mass scale.
        if k is None:
            refit_l2_anchor_weights = np.asarray(
                selection.initial_weights, dtype=np.float64
            )[selected_mask]
        else:
            refit_l2_anchor_weights = subset.resolve_weights(refit_entity).values

    refit = calibrate(
        subset,
        targets,
        weight_entity=refit_entity,
        method="adam",
        epochs=epochs,
        learning_rate=learning_rate,
        mass=mass,
        mass_reason=mass_reason,
        mass_parametrization=mass_parametrization,
        max_weight_ratio=max_weight_ratio,
        target_records=None,
        l0_lambda=0.0,
        l2_lambda=l2_lambda,
        l2_anchor=l2_anchor,
        l2_anchor_weights=refit_l2_anchor_weights,
        l2_basis=l2_basis,
        init_mean=init_mean,
        temperature=temperature,
        budget_iters=budget_iters,
        seed=seed,
        target_loss_weights=target_loss_weights,
        target_loss_scales=target_loss_scales,
        target_loss_cap=target_loss_cap,
        progress_callback=progress_callback,
        retain_best_objective=retain_best_objective,
        target_rows=target_rows,
    )
    return L0RefitResult(
        selection=selection,
        refit=refit,
        selected_entity_ids=selected_ids,
        selected_mask=selected_mask.copy(),
    )


def calibrate_l0_refit(
    frame: Frame,
    targets: TargetSet,
    *,
    weight_entity: str = "household",
    epochs: int = 256,
    refit_epochs: int | None = None,
    learning_rate: float = 0.02,
    refit_learning_rate: float | None = None,
    mass: str = FREE_MASS,
    max_weight_ratio: float | None = None,
    target_records: int | None = None,
    l0_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    refit_l2_lambda: float | None = None,
    l2_anchor: str = "initial",
    refit_l2_anchor: str | None = None,
    l2_basis: str = L2_BASIS_RECORD,
    refit_l2_basis: str | None = None,
    refit_mass_parametrization: str = MASS_PARAMETRIZATION_PROJECTION,
    init_mean: float = 0.999,
    temperature: float = 0.25,
    budget_iters: int = _DEFAULT_BUDGET_ITERS,
    seed: int = 0,
    refit_seed: int | None = None,
    target_loss_weights: np.ndarray | None = None,
    target_loss_scales: np.ndarray | None = None,
    target_loss_cap: float = _DEFAULT_TARGET_LOSS_CAP,
    warm_start_weights: np.ndarray | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    target_rows: StoredTargetRows | None = None,
) -> L0RefitResult:
    """Select a sparse support with L0 gates, then refit ordinary calibration.

    Use it for a "generate big, then prune" solve whose result should be a
    sparse calibrated frame rather than the raw gated L0 weights. The first
    stage is exactly :func:`calibrate` with L0 pruning enabled by
    ``target_records`` or a positive fixed ``l0_lambda``. The second stage
    delegates to :func:`refit_l0_selection`, and the result's frame and
    weights are the refit stage's.

    ``l2_lambda`` applies the soft concentration penalty to both stages.
    ``refit_l2_lambda`` overrides the refit stage only (the ``refit_epochs`` /
    ``refit_learning_rate`` pattern), so selection-only
    (``refit_l2_lambda=0.0``) and refit-only (``l2_lambda=0.0`` with a positive
    override) penalties are both expressible. ``l2_anchor`` /
    ``refit_l2_anchor`` follow the same inherit-or-override pattern; note the
    refit starts from the selection stage's concentrated weights, so a
    penalized refit whose goal is spreading the returned weights should anchor
    ``"uniform"`` (see :func:`refit_l0_selection`). ``l2_basis`` /
    ``refit_l2_basis`` follow the same pattern for the penalty's form.
    ``refit_mass_parametrization`` applies to the refit stage only: the
    selection stage has L0 gates, which the softmax parametrization does not
    support. ``target_rows`` compiles both stages from stored constraint rows
    (see :func:`calibrate`).
    """
    if target_records is None and not (math.isfinite(l0_lambda) and l0_lambda > 0.0):
        raise ValueError(
            "calibrate_l0_refit requires L0 pruning: pass target_records or a "
            "positive fixed l0_lambda."
        )
    if not math.isfinite(l0_lambda) or l0_lambda < 0.0:
        raise ValueError(
            f"l0_lambda must be finite and non-negative, got {l0_lambda!r}."
        )
    if refit_l2_lambda is not None and (
        not math.isfinite(refit_l2_lambda) or refit_l2_lambda < 0.0
    ):
        # Fail before the expensive selection stage, not at the refit call.
        raise ValueError(
            f"refit_l2_lambda must be finite and non-negative, got {refit_l2_lambda!r}."
        )
    if l2_anchor not in ("initial", "uniform", "design"):
        raise ValueError(
            f"l2_anchor must be 'initial', 'uniform', or 'design', got {l2_anchor!r}."
        )
    if refit_l2_anchor is not None and refit_l2_anchor not in (
        "initial",
        "uniform",
        "design",
    ):
        # Same early check: an invalid refit anchor must not cost a selection run.
        raise ValueError(
            "refit_l2_anchor must be 'initial', 'uniform', 'design', or None, "
            f"got {refit_l2_anchor!r}."
        )
    if l2_basis not in L2_BASES:
        raise ValueError(
            f"l2_basis must be one of {sorted(L2_BASES)}, got {l2_basis!r}."
        )
    if refit_l2_basis is not None and refit_l2_basis not in L2_BASES:
        # Same early check: an invalid refit basis must not cost a selection run.
        raise ValueError(
            f"refit_l2_basis must be one of {sorted(L2_BASES)} or None, got "
            f"{refit_l2_basis!r}."
        )
    if refit_mass_parametrization not in MASS_PARAMETRIZATIONS or (
        refit_mass_parametrization == MASS_PARAMETRIZATION_SOFTMAX
        and mass != CONSERVE_MASS
    ):
        raise ValueError(
            "refit_mass_parametrization must be one of "
            f"{sorted(MASS_PARAMETRIZATIONS)}, and 'softmax' requires "
            f"mass='conserve'; got {refit_mass_parametrization!r} with "
            f"mass={mass!r}."
        )
    selection = calibrate(
        frame,
        targets,
        weight_entity=weight_entity,
        method="adam",
        epochs=epochs,
        learning_rate=learning_rate,
        mass=mass,
        max_weight_ratio=max_weight_ratio,
        target_records=target_records,
        l0_lambda=l0_lambda,
        l2_lambda=l2_lambda,
        # At a fresh selection the frame's initial weights ARE the design
        # prior, so the "design" anchor is exactly the "initial" anchor.
        l2_anchor="initial" if l2_anchor == "design" else l2_anchor,
        l2_basis=l2_basis,
        init_mean=init_mean,
        temperature=temperature,
        budget_iters=budget_iters,
        seed=seed,
        target_loss_weights=target_loss_weights,
        target_loss_scales=target_loss_scales,
        target_loss_cap=target_loss_cap,
        warm_start_weights=warm_start_weights,
        progress_callback=_phase_callback(progress_callback, "l0_selection"),
        target_rows=target_rows,
    )
    return refit_l0_selection(
        frame,
        targets,
        selection,
        weight_entity=weight_entity,
        epochs=epochs if refit_epochs is None else refit_epochs,
        learning_rate=(
            learning_rate if refit_learning_rate is None else refit_learning_rate
        ),
        mass=mass,
        mass_parametrization=refit_mass_parametrization,
        max_weight_ratio=max_weight_ratio,
        l2_lambda=l2_lambda if refit_l2_lambda is None else refit_l2_lambda,
        l2_anchor=l2_anchor if refit_l2_anchor is None else refit_l2_anchor,
        l2_basis=l2_basis if refit_l2_basis is None else refit_l2_basis,
        init_mean=init_mean,
        temperature=temperature,
        budget_iters=budget_iters,
        seed=seed if refit_seed is None else refit_seed,
        target_loss_weights=target_loss_weights,
        target_loss_scales=target_loss_scales,
        target_loss_cap=target_loss_cap,
        progress_callback=_phase_callback(progress_callback, "post_l0_refit"),
        target_rows=target_rows,
    )
