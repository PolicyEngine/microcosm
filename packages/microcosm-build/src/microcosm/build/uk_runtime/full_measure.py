"""Rules-engine evaluation for the selected full-build target surface.

Temporary inputs and prepared columns remain inside this operation. Graph
consumers receive compiled numerical contributions, never injected engine state.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from microcosm.build.target_materialization import resolve_target_measures
from microcosm.build.uk_runtime import (
    CalibrationFrameAdapter,
    UKRowwiseNationalRows,
    compute_household_metrics,
    drop_injected_measure_inputs,
    inject_measure_inputs,
    ladder_clone_index_column,
    materialize_uk_ledger_targets,
)
from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count
from microcosm.build.uk_runtime.measure_simulation import UKMeasureResolver
from microcosm.build.uk_runtime.national_frame import uk_time_period
from microcosm.calibrate.matrix import CalibrationProblem, build_constraint_matrix
from microcosm.frame import Frame, MassChangeRecord
from microcosm.frame.adapters.engine_population import (
    MEASURE_PASS,
    PoolShare,
    PoolShareError,
    factor_spread,
    pool_shares,
)
from microcosm.frame.adapters.engine_release import collect_pass_garbage
from microcosm.frame.adapters.policyengine_uk_population import UK_ENGINE_POPULATION

#: The engine variables of the national rows that read policyengine-uk's share
#: formulas (``ons.land.corporate_land_value`` and ``ons.land.land_value``),
#: matched against the run's measure inputs. Both rows have been held out of
#: the solve since the #931 move (calibration_measure_exclusions.json), so a
#: run on the packaged register resolves neither variable.
UK_BLOCK_SENSITIVE_MEASURE_COLUMNS = ("corporate_land_value", "land_value")

#: What ``engine_population_representation.exact`` certifies for per-clone
#: engine blocks (María's ruling of 2026-11-06, microcosm#931). A receipt
#: without it predates the correction, when exact meant identical copies.
UK_ENGINE_BLOCK_EXACT_BASIS = "pool_share_injection_with_population_guard"
UK_ENGINE_BLOCK_EXACT_SCOPE = (
    "per-clone engine blocks stand for the pool: each block's household weights "
    "are scaled to the pool's mass, and in every simulation the block builds "
    "shareholding and consumption_shareholding, which corporate_land_value and "
    "consumer_incident_tax_revenue_change read, are set at each period it "
    "computes to the block's own value times its pool-mass "
    "factor times its allocation-key total over the pool's, the engine carrying "
    "each key and the weights by one factor per year (checked per block); "
    "months_since_last_birthday and attends_private_school are stored inputs, "
    "every other policyengine-uk whole-population formula that ran was zero "
    "under the parameters checked, and nothing the block computed fell in the "
    "Universal Credit rebalancing years (2026 on), where policyengine-uk draws "
    "new-claimant status by benefit-unit position; the result equals one "
    "engine over the pool to float32 rounding, not bitwise, at the measure "
    "step's starting weights, and the annual-income simulation carries other "
    "spells by the engine's own growth parameters, the same in every block"
)
#: How far the blocks' parameter-driven factors (the engine's growth of each
#: key and of the weights, and the annual-income factor) may spread, relative
#: to their mean: float32 rounding, far inside it.
_BLOCK_FACTOR_AGREEMENT = 1e-6

#: policyengine-uk's weight-share formulas (a national total or a share
#: allocated by ``x * w / sum(x * w)``) and the frame columns their allocation
#: key ``x`` reads (microcosm#1115 review). Scaling a block's engine weights by
#: pool mass / block mass leaves such a formula exact only while every block
#: carries the same ``sum(x * w)``, which clones that differ do not. The
#: representation therefore records each block's ``sum(x * w)`` for every key
#: here, and each block's resolver sets the formula to its own value times
#: ``f_b * S_b / S`` (microcosm#931). The columns are the adds the UK
#: declaration names for each key (``UK_ENGINE_POPULATION.key_adds``), which a
#: test holds them to, and which the engine's own adds are held to.
UK_WEIGHT_SHARE_FORMULA_INPUTS: Mapping[str, tuple[str, ...]] = {
    # shareholding allocates by corporate_sector_wealth; since policyengine-uk
    # 2.179.2 corporate_land_value is that share times the aggregate corporate
    # land value, so it reads the corrected share and needs no key of its own.
    "shareholding": ("corporate_wealth", "private_pension_wealth"),
    # consumption_shareholding allocates by the engine's consumption total.
    "consumption_shareholding": (
        "food_and_non_alcoholic_beverages_consumption",
        "alcohol_and_tobacco_consumption",
        "clothing_and_footwear_consumption",
        "housing_water_and_electricity_consumption",
        "household_furnishings_consumption",
        "health_consumption",
        "transport_consumption",
        "communication_consumption",
        "recreation_consumption",
        "education_consumption",
        "restaurants_and_hotels_consumption",
        "miscellaneous_consumption",
    ),
}


def _without_scratch_paths(value, scratch_dir: Path):
    """Record scratch-relative paths in a receipt, never the scratch root.

    A scratch-mode resolver names the file it simulated from (its
    ``source_path``), which lies under the per-run temporary directory the
    measure node creates. The receipt rides into the problem's bindings and
    the stored measure artifact, so an absolute scratch path would change a
    deterministic node's output between identical runs; the path is kept
    relative to the scratch root, which is stable (``simulation-input.h5``,
    ``clone-0/simulation-input.h5``).
    """
    if isinstance(value, Mapping):
        return {
            key: _without_scratch_paths(item, scratch_dir)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_without_scratch_paths(item, scratch_dir) for item in value]
    if isinstance(value, str) and value:
        root = scratch_dir.resolve()
        candidate = Path(value)
        if candidate.is_absolute():
            try:
                return str(candidate.resolve().relative_to(root))
            except ValueError:
                return value
    return value


def _require_engine_clone_count(frame, clones: int) -> None:
    """Refuse a frame that does not hold the ``clones`` geographic clones its
    node binds (microcosm#931).

    The engine resolves the pool its node binds, the spine's version as it
    stands with all K of its geographic clones; a frame of another clone
    count (a part of the pool that misses a clone, say) stands for another
    population, at one block as at K; the check reads the clone count alone,
    so a part that keeps every clone index is not refused here. Reads only
    the household clone index, through
    :func:`~.geographic_clones.geographic_clone_count`, whose own refusals
    name the column; the refusal here names the two clone counts, never a
    row count, an id or a value.
    """

    held = geographic_clone_count(frame.table("household"), stage="Engine resolution")
    if held != clones:
        raise ValueError(
            "Engine resolution binds the geographic clone count "
            f"K = {clones}, but its frame's is K = {held}: a frame of another "
            "clone count is not the pool its node binds (microcosm#931)."
        )


class _EngineBlockFrames:
    """One scratch frame per clone index, each made when it is reached.

    Holds the whole frame and the clone indices. Going through it yields each
    ``(clone_index, block)`` and keeps no reference to the block, so a caller
    that drops each block before it asks for the next holds one block's tables
    at a time. It can be gone through more than once, and makes the same
    blocks again each time.
    """

    def __init__(self, frame, clone_indices: tuple[int, ...]) -> None:
        self._frame = frame
        self._clone_indices = clone_indices

    def __len__(self) -> int:
        return len(self._clone_indices)

    def __iter__(self) -> Iterator[tuple[int, Frame]]:
        for clone_index in self._clone_indices:
            yield clone_index, self._block(clone_index)

    def _block(self, clone_index: int) -> Frame:
        frame = self._frame
        household = frame.table("household")
        clone_column = ladder_clone_index_column("household")
        household_ids = set(
            household.loc[
                household[clone_column] == clone_index,
                "household_id",
            ].tolist()
        )
        person_mask = frame.table("person")["person_household_id"].isin(household_ids)
        block = frame.select(person_mask)
        # The block carries a K-th of the cloned mass while its log still
        # ends on the full-clone record, and the scratch export validates
        # the chain. Declare the subset explicitly: old = the cloned
        # total, new = the block total, reason naming the block. The block
        # frame is engine scratch and is discarded after resolution.
        block_weights = block.weights_for("household")
        full_total = float(frame.weights_for("household").total)
        block_total = float(block_weights.total)
        subset_record = MassChangeRecord(
            entity="household",
            old_total=full_total,
            new_total=block_total,
            declared_factor=block_total / full_total,
            reason=(
                f"engine resolution block {clone_index} of {len(self)}: "
                "scratch subset of the cloned frame for measure "
                "resolution only, discarded after resolution"
            ),
        )
        # The block's tables are new, from its selection; the scratch frame
        # takes them over without copying them again.
        return Frame.adopt(
            {
                **{name: block.table(name) for name in block.entities},
                **{name: block.link(name) for name in block.links},
            },
            block.schema,
            {entity: block.weights_for(entity) for entity in block.weighted_entities},
            block.strata,
            mass_log=(*block.mass_log, subset_record),
            metadata=block.metadata,
        )


def _engine_block_frames(
    frame, blocks: int, *, clones: int | None = None
) -> list[tuple[int | None, Frame]] | _EngineBlockFrames:
    """The engine blocks: the whole pool, or one scratch frame per clone index.

    With ``clones``, the spine's geographic clone count K that the calling
    node binds (microcosm#931), the frame must hold exactly K geographic
    clones at every block count, one included, and the blocks must be one or
    K; without it (callers outside the build graph) any frame resolves in one
    block, and K blocks need K realized clone indices. These checks run before
    this returns. The K scratch frames are made one at a time, as the caller
    reaches them (:class:`_EngineBlockFrames`), and each is checked as a frame
    every time it is made, the first time before any engine loads.
    """

    household = frame.table("household")
    if blocks < 1:
        raise ValueError("engine resolution blocks must be positive.")
    if clones is not None:
        _require_engine_clone_count(frame, clones)
        if blocks not in {1, clones}:
            raise ValueError(
                "Engine resolution blocks must be one or one per geographic "
                f"clone, K = {clones} (microcosm#931)."
            )
    if blocks == 1:
        return [(None, frame)]
    clone_column = ladder_clone_index_column("household")
    if clone_column not in household.columns:
        raise ValueError(f"per-clone engine resolution requires {clone_column}.")
    clone_indices = tuple(sorted(household[clone_column].unique().tolist()))
    if len(clone_indices) != blocks:
        raise ValueError(
            "engine resolution blocks must match the realized clone indices: "
            f"requested {blocks}, found {clone_indices}."
        )
    return _EngineBlockFrames(frame, clone_indices)


#: Columns that identify the spine household a cloned row was copied from, in
#: order of preference; every clone of a spine household shares the value.
_SOURCE_IDENTITY_COLUMNS = (
    "household_source_id",
    "source_household_id",
    "source_household_key",
)


def _engine_population_representation(frame, block_frames) -> dict[str, Any]:
    """How each engine block stands for the pool, before the blocks run.

    A weight-share formula (a national total allocated by ``x*w / sum(x*w)``,
    policyengine-uk's corporate land value among them) sees only its block's
    denominator, so each block would reproduce the whole national total: the
    ``K`` times artefact behind the #736 erratum. Every block's engine weights
    are therefore scaled by ``pool mass / block mass``, and each block's
    resolver corrects the share formulas to the pool's denominator from the
    allocation-key totals recorded here (:func:`_block_pool_shares`). Whether
    that made the blocks exact is known only once they ran: ``exact`` is
    provisional until :func:`_finalize_representation`. The checks of whether
    the blocks are identical copies stay as diagnostics; a block that lacks a
    key column gets no correction, and the representation stays inexact.
    """

    if len(block_frames) == 1 and block_frames[0][0] is None:
        return {"mode": "single_block", "exact": True, "blocks": 1}
    pool_mass = float(frame.weights_for("household").total)
    signatures: list[tuple[np.ndarray, np.ndarray]] = []
    identity_key: str | None = None
    identity_present = True
    household_counts: list[int] = []
    person_counts: list[int] = []
    factors: dict[str, float] = {}
    # sum(x * w) per block for every weight-share allocation key, and the key
    # columns a block lacks (an absent column leaves the formula unverified).
    input_sums: dict[str, dict[str, float]] = {
        formula: {} for formula in UK_WEIGHT_SHARE_FORMULA_INPUTS
    }
    missing_inputs: dict[str, list[str]] = {}
    for clone_index, block in block_frames:
        household = block.table("household")
        weights = np.asarray(block.weights_for("household").values, dtype=np.float64)
        block_mass = float(weights.sum())
        if not block_mass > 0.0:
            raise ValueError(
                f"engine block {clone_index} carries no household mass; it cannot "
                "represent the pool."
            )
        factors[str(clone_index)] = pool_mass / block_mass
        # A diagnostic (microcosm#931): blocks are compared as multisets of
        # (source household, weight). The clone expansion copies every spine
        # household into every clone, so identical copies have identical
        # multisets whatever geography each clone drew. Without a source
        # identity the comparison is weights only, which cannot establish
        # copies, so the identical-copies diagnostic never holds. Whether the
        # blocks stand for the pool is decided once they ran
        # (_finalize_representation).
        key = next((c for c in _SOURCE_IDENTITY_COLUMNS if c in household), None)
        if key is None:
            identity_present = False
            source = np.zeros(len(weights), dtype=np.int64)
        else:
            identity_key = key
            source = household[key].to_numpy()
        order = np.lexsort((weights, source))
        signatures.append((source[order], weights[order]))
        household_counts.append(int(len(household)))
        person_counts.append(int(len(block.table("person"))))
        for formula, columns in UK_WEIGHT_SHARE_FORMULA_INPUTS.items():
            absent = [c for c in columns if c not in household.columns]
            if absent:
                missing_inputs.setdefault(formula, [])
                for column in absent:
                    if column not in missing_inputs[formula]:
                        missing_inputs[formula].append(column)
                continue
            key_values = np.zeros(len(weights), dtype=np.float64)
            for column in columns:
                key_values += np.asarray(household[column], dtype=np.float64)
            input_sums[formula][str(clone_index)] = float(np.sum(key_values * weights))
        # Everything kept above is a copy. The loop makes the next block's frame
        # when it asks for it, so first drop this block and the arrays that view
        # its tables and weights.
        del block, household, weights, source
    first_source, first_weights = signatures[0]
    identical = all(
        len(source) == len(first_source)
        and np.array_equal(source, first_source)
        and np.array_equal(weights, first_weights)
        for source, weights in signatures
    )
    equal_households = len(set(household_counts)) == 1
    equal_persons = len(set(person_counts)) == 1
    blocks = len(block_frames)
    shares = np.array([1.0 / factor for factor in factors.values()], dtype=np.float64)
    weight_share_inputs: dict[str, dict[str, object]] = {}
    inputs_match = True
    for formula, columns in UK_WEIGHT_SHARE_FORMULA_INPUTS.items():
        sums = input_sums[formula]
        if formula in missing_inputs or len(sums) != blocks:
            inputs_match = False
            weight_share_inputs[formula] = {
                "columns": list(columns),
                "missing_columns": list(missing_inputs.get(formula, [])),
                "sum_by_block": dict(sums),
                "match": False,
            }
            continue
        values = np.array(list(sums.values()), dtype=np.float64)
        scale = max(float(np.max(np.abs(values))), 1.0)
        max_rel_diff = float((np.max(values) - np.min(values)) / scale)
        match = bool(max_rel_diff <= 1e-9)
        inputs_match = inputs_match and match
        weight_share_inputs[formula] = {
            "columns": list(columns),
            "missing_columns": [],
            "sum_by_block": dict(sums),
            "max_rel_diff": max_rel_diff,
            "match": match,
        }
    return {
        "mode": "block_weights_scaled_to_pool",
        # Provisional: _finalize_representation decides it from what every
        # block's resolver recorded.
        "exact": False,
        "exact_basis": UK_ENGINE_BLOCK_EXACT_BASIS,
        "blocks": blocks,
        # What ``exact`` certifies, and what it does not. A slice of the K=25
        # pool once differed between per-clone and single-block resolution on
        # a few person records (microcosm#1124), through draws a record's
        # position or a block's own identifiers decided. The identifiers are
        # the release's since microcosm#1194; the one draw policyengine-uk
        # still makes by position, which Universal Credit claimants count as
        # new claimants in the rebalancing years from 2026
        # (scenarios/uc_reform.py, REBALANCING_YEARS), is outside it, and the
        # guard refuses any block work in those years rather than certify it.
        # A dense release states this in its engine_measurement limitation;
        # re-measuring the released file on one engine is the
        # incumbent-surface evaluation's, an opt-in diagnostic since
        # microcosm#1301.
        "exact_scope": UK_ENGINE_BLOCK_EXACT_SCOPE,
        "factor_by_block": factors,
        "checks": {
            "identity_key": identity_key,
            "source_identity_present": identity_present,
            "equal_household_counts": equal_households,
            "equal_person_counts": equal_persons,
            "identical_source_weight_multisets": identical,
            "weight_share_inputs_match": inputs_match,
            "weight_share_inputs": weight_share_inputs,
            "max_abs_mass_share_deviation": float(
                np.max(np.abs(shares - 1.0 / blocks))
            ),
        },
    }


def _block_pool_shares(
    representation: Mapping[str, Any],
) -> dict[str, dict[str, PoolShare]] | None:
    """Each block's :class:`PoolShare` for every share formula, or None.

    From the representation's own frame totals: ``S_b``, each block's
    ``sum(x * w)`` at unscaled weights, the pool's ``S`` as their sum, and the
    block's pool-mass factor ``f_b``, so ``c_b = f_b * S_b / S``. None for a
    single block, and when a block lacks a key column or a total is not
    finite: no block is then corrected, and the representation stays inexact.
    """

    if representation.get("mode") != "block_weights_scaled_to_pool":
        return None
    factors = representation["factor_by_block"]
    inputs = representation["checks"]["weight_share_inputs"]
    formulas = dict(UK_ENGINE_POPULATION.corrected)
    if set(inputs) != set(formulas):
        return None
    for formula in formulas:
        entry = inputs[formula]
        if entry["missing_columns"] or set(entry["sum_by_block"]) != set(factors):
            return None
    try:
        return pool_shares(
            {
                block: {
                    formula: float(inputs[formula]["sum_by_block"][block])
                    for formula in formulas
                }
                for block in factors
            },
            {block: float(factor) for block, factor in factors.items()},
            key_variables=formulas,
        )
    except PoolShareError:
        return None


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _finalize_representation(
    representation: Mapping[str, Any],
    resolver_receipts: list[Mapping[str, Any]],
    *,
    shares_built: bool,
) -> dict[str, Any]:
    """Whether the per-clone engine blocks stood for the pool, once they ran.

    Read from each block's resolver receipt (``engine_pool_shares`` and
    ``engine_population_reach``). ``exact`` holds only if every block's
    resolver validated the declaration, passed checks (a) and (b), applied
    the correction in every simulation it built, refused nothing, and still
    held the block's keys and weights in each at the end; the blocks computed
    at the same periods; their growth factors and annual-income factors
    agree within ``_BLOCK_FACTOR_AGREEMENT``; and every block's verdict under
    the measure pass is clean, so nothing reached a refused rank or median,
    nothing a stored input stands for was derived, and nothing ran in the
    rebalancing years. A single block is returned as it is.
    """

    finalized = dict(representation)
    if representation.get("mode") != "block_weights_scaled_to_pool":
        return finalized
    blocks = [str(block) for block in representation["factor_by_block"]]
    receipts = list(resolver_receipts)
    by_block = dict(zip(blocks, receipts, strict=False))
    complete = shares_built and len(receipts) == len(blocks)
    shares = {
        block: receipt.get("engine_pool_shares") for block, receipt in by_block.items()
    }
    shares = {
        block: entry for block, entry in shares.items() if isinstance(entry, Mapping)
    }
    complete = complete and len(shares) == len(blocks)

    def every(field: str) -> bool:
        return complete and all(entry.get(field) is True for entry in shares.values())

    periods = {tuple(entry.get("periods") or ()) for entry in shares.values()}
    growth = {
        block: dict(entry.get("growth_factors") or {})
        for block, entry in shares.items()
    }
    growth_periods = sorted(
        {period for factors in growth.values() for period in factors}
    )
    growth_complete = all(
        set(factors) == set(growth_periods) for factors in growth.values()
    )
    growth_spread = 0.0
    for period in growth_periods:
        spread = factor_spread(
            {
                block: factors[period]
                for block, factors in growth.items()
                if period in factors
            }
        )
        growth_spread = max(growth_spread, *spread.values(), 0.0)
    growth_agree = growth_complete and growth_spread <= _BLOCK_FACTOR_AGREEMENT
    annual = {
        block: dict(
            (receipt.get("annual_income_measures") or {}).get(
                "other_spells_engine_factors"
            )
            or {}
        )
        for block, receipt in by_block.items()
    }
    annual_spread = max(factor_spread(annual).values(), default=0.0)
    annual_agree = annual_spread <= _BLOCK_FACTOR_AGREEMENT

    verdicts = {
        block: receipt.get("engine_population_reach")
        for block, receipt in by_block.items()
    }
    verdicts = {
        block: verdict
        for block, verdict in verdicts.items()
        if isinstance(verdict, Mapping)
    }
    clean = (
        complete
        and len(verdicts) == len(blocks)
        and all(
            verdict.get("clean") is True and verdict.get("pass") == MEASURE_PASS.name
            for verdict in verdicts.values()
        )
    )
    digests = {verdict.get("declaration_sha256") for verdict in verdicts.values()}
    engines = {
        tuple(sorted(dict(verdict.get("engine") or {}).items()))
        for verdict in verdicts.values()
    }
    classes: dict[str, set[str]] = {}
    refused: set[str] = set()
    window_violations: dict[tuple[str, str, str], dict[str, Any]] = {}
    for verdict in verdicts.values():
        for name, members in dict(verdict.get("classes") or {}).items():
            classes.setdefault(str(name), set()).update(map(str, members))
        refused.update(map(str, verdict.get("refused") or ()))
        for violation in dict(verdict.get("window") or {}).get("violations") or ():
            violation = dict(violation)
            key = tuple(
                str(violation.get(field)) for field in ("kind", "name", "period")
            )
            window_violations[key] = violation
    refusals = {
        block: list(entry["refusals"])
        for block, entry in shares.items()
        if entry.get("refusals")
    }
    exact = bool(
        complete
        and every("declaration_valid")
        and every("applied")
        and every("key_sums_verified")
        and every("uniform_growth_verified")
        and every("siblings_match")
        and not refusals
        and len(periods) == 1
        and growth_agree
        and annual_agree
        and clean
        and len(digests) == 1
        and not window_violations
    )
    finalized["exact"] = exact
    finalized["share_correction"] = {
        "formulas": dict(UK_ENGINE_POPULATION.corrected),
        "keys_complete": bool(shares_built),
        "periods": sorted({period for entry in periods for period in entry}),
        "corrections_by_block": {
            block: dict(entry.get("corrections") or {})
            for block, entry in shares.items()
        },
        "applied_in_every_block": every("applied"),
        "key_sums_verified": every("key_sums_verified"),
        "largest_key_sum_gap": max(
            (
                float(entry["largest_key_sum_gap"])
                for entry in shares.values()
                if entry.get("largest_key_sum_gap") is not None
            ),
            default=None,
        ),
        "uniform_growth_verified": every("uniform_growth_verified"),
        "growth_factors_by_block": growth,
        "growth_factors_agree_across_blocks": growth_agree,
        "max_growth_factor_spread": _finite_or_none(growth_spread),
        "siblings_match": every("siblings_match"),
        "refusals_by_block": refusals,
    }
    finalized["population_reach"] = {
        "pass": MEASURE_PASS.name,
        "declaration_valid": every("declaration_valid"),
        "declaration_sha256": next(iter(digests)) if len(digests) == 1 else None,
        "engine": dict(next(iter(engines))) if len(engines) == 1 else None,
        "clean_in_every_block": clean,
        "classes": {name: sorted(members) for name, members in sorted(classes.items())},
        "refused": sorted(refused),
        "window": {
            "first_year": UK_ENGINE_POPULATION.window.first_year,
            "violations": [window_violations[key] for key in sorted(window_violations)],
        },
        "violations_by_block": {
            block: list(verdict.get("violations") or ())
            for block, verdict in verdicts.items()
            if verdict.get("clean") is not True
        },
    }
    finalized["annual_income_projection_factors"] = {
        "agree_across_blocks": annual_agree,
        "max_rel_spread": _finite_or_none(annual_spread),
    }
    return finalized


def _run_engine_blocks(
    block_frames,
    national_registry,
    *,
    period: int,
    scratch_dir: Path,
    resolver_factory,
    local_grains: tuple[str, ...],
    on_block,
    engine_weight_scales: Mapping[str, float] | None = None,
    engine_pool_shares: Mapping[str, Mapping[str, PoolShare]] | None = None,
    identifier_universe=None,
) -> tuple[
    dict[str, list[pd.DataFrame]],
    list[Mapping[str, Any]],
    list[dict[str, Any]],
    set[tuple[str, str]],
]:
    """Resolve every block's measures, hand each block's inputs to ``on_block``
    while its engine is alive, and release the engine and drop the block's
    frame before the next block is made."""

    metric_parts: dict[str, list[pd.DataFrame]] = {grain: [] for grain in local_grains}
    resolver_receipts: list[Mapping[str, Any]] = []
    resolution_receipts: list[dict[str, Any]] = []
    national_input_keys: set[tuple[str, str]] | None = None
    for clone_index, block_frame in block_frames:
        block_scratch = (
            scratch_dir if clone_index is None else scratch_dir / f"clone-{clone_index}"
        )
        resolver_kwargs: dict[str, Any] = {
            "simulation_source": None,
            "scratch_dir": block_scratch,
            "year": period,
            "frame": block_frame,
        }
        if engine_weight_scales is not None and clone_index is not None:
            resolver_kwargs["engine_weight_scale"] = float(
                engine_weight_scales[str(clone_index)]
            )
        block_shares = None
        if engine_pool_shares is not None and clone_index is not None:
            # The block's share formulas take the pool's denominator in every
            # simulation its resolver builds (microcosm#931).
            block_shares = engine_pool_shares[str(clone_index)]
            resolver_kwargs["engine_pool_shares"] = block_shares
        if identifier_universe is not None and clone_index is not None:
            # A block's rows take the identifiers they have in the release,
            # which numbers the whole frame (microcosm#1194).
            resolver_kwargs["engine_identifier_universe"] = identifier_universe
        resolver = resolver_factory(**resolver_kwargs)
        resolution = resolve_target_measures(
            lambda block_frame=block_frame: CalibrationFrameAdapter(block_frame),
            national_registry,
            resolver,
            period=period,
        )
        resolution_receipts.append(
            _without_scratch_paths(dict(resolution.receipt), scratch_dir)
        )
        keys = set(resolution.measure_inputs)
        if national_input_keys is None:
            national_input_keys = keys
        elif keys != national_input_keys:
            raise RuntimeError(
                "per-clone engine resolution returned inconsistent national inputs."
            )
        on_block(block_frame, resolution.measure_inputs)
        block_household_ids = block_frame.table("household")["household_id"].tolist()
        for area_type in metric_parts:
            metric_parts[area_type].append(
                compute_household_metrics(
                    resolver,
                    area_type,
                    period=period,
                    household_ids=block_household_ids,
                    input_period=int(uk_time_period(block_frame)),
                )
            )
        if block_shares is not None:
            # Everything the block computes is computed: judge it while its
            # engine is alive, so the receipt below carries the verdict.
            close = getattr(resolver, "close_engine_block", None)
            if callable(close):
                close()
            # The bound method holds the resolver.
            del close
        resolver_receipts.append(
            _without_scratch_paths(dict(resolver.receipt()), scratch_dir)
        )
        # A policyengine simulation is a large cyclic object graph; the
        # collector does not reclaim it on `del`. Release the block's
        # simulations, which empties their holders, drop the block's frame
        # with every name that holds it, and collect before the next block's
        # frame is made and its engine loads, so one block is alive at a time.
        release = getattr(resolver, "release", None)
        if callable(release):
            release()
        del resolution, resolver, release, resolver_kwargs, block_frame
        collect_pass_garbage()
        simulation_input = block_scratch / "simulation-input.h5"
        simulation_input.unlink(missing_ok=True)
        try:
            block_scratch.rmdir()
        except OSError:
            pass
    return (
        metric_parts,
        resolver_receipts,
        resolution_receipts,
        set() if national_input_keys is None else national_input_keys,
    )


def _rejoin_local_metrics(frame, metric_parts) -> dict[str, pd.DataFrame]:
    full_household_ids = frame.table("household")["household_id"].tolist()
    local_metrics = {}
    for area_type, parts in metric_parts.items():
        combined = pd.concat(parts)
        if combined.index.has_duplicates:
            raise RuntimeError(
                f"per-clone engine resolution duplicated {area_type} household ids."
            )
        ordered = combined.reindex(full_household_ids)
        if ordered.isna().any().any():
            raise RuntimeError(
                f"per-clone engine resolution missed {area_type} household rows."
            )
        local_metrics[area_type] = ordered
    return local_metrics


def _block_provenance(resolver_receipts) -> tuple[Any, Any, Any]:
    modes = {receipt.get("mode") for receipt in resolver_receipts}
    versions = {receipt.get("policyengine_uk_version") for receipt in resolver_receipts}
    if len(modes) != 1 or len(versions) != 1:
        raise RuntimeError("per-clone engine resolver provenance is inconsistent.")
    cgt_period_contract = resolver_receipts[0].get("cgt_period_contract")
    if any(
        block_receipt.get("cgt_period_contract") != cgt_period_contract
        for block_receipt in resolver_receipts[1:]
    ):
        raise RuntimeError("per-clone CGT period contract is inconsistent.")
    return next(iter(modes)), next(iter(versions)), cgt_period_contract


def _measures_receipt(
    frame,
    *,
    mode,
    engine_version,
    cgt_period_contract,
    national_input_keys: set[tuple[str, str]],
    local_metrics: dict[str, pd.DataFrame],
    blocks: int,
    materialization_report,
    resolution_receipts,
    representation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    receipt = {
        "mode": mode,
        "engine_version": engine_version,
        "households": len(frame.table("household")),
        "persons": len(frame.table("person")),
        "benunits": len(frame.table("benunit")),
        "national_inputs": len(national_input_keys),
        "local_metrics": {
            area_type: len(metrics.columns)
            for area_type, metrics in local_metrics.items()
        },
        "blocks": blocks,
        "target_materialization": materialization_report,
        # The resolution loop's own receipt per block (which measure came from
        # which provider, the rounds, the provider's receipt): the seam
        # manifest's ``measure_resolution`` block, one per engine block.
        "resolution": resolution_receipts,
    }
    if cgt_period_contract is not None:
        receipt["cgt_period_contract"] = cgt_period_contract
    if blocks > 1:
        # The single-block receipt keeps its shape; a per-block resolution says
        # how its blocks stood for the pool.
        if representation is not None:
            receipt["engine_population_representation"] = dict(representation)
        exact = bool(representation and representation.get("exact"))
        receipt["deviation"] = "per_clone_block_engine_resolution"
        # The engine variables the measures read, matched by name: the
        # measure inputs are keyed (entity, engine variable).
        measured = {variable for _, variable in national_input_keys}
        present = sorted(
            column
            for column in UK_BLOCK_SENSITIVE_MEASURE_COLUMNS
            if column in measured
        )
        receipt["block_sensitivity"] = {
            "known_population_normalised_measures": list(
                UK_BLOCK_SENSITIVE_MEASURE_COLUMNS
            ),
            "present_in_this_run": present,
            "corrected_formulas": dict(UK_ENGINE_POPULATION.corrected),
            "weight_share_formulas": {
                formula: list(columns)
                for formula, columns in UK_WEIGHT_SHARE_FORMULA_INPUTS.items()
            },
            "mitigation": (
                "each block's engine household weights are scaled by pool mass / "
                "block mass, and every simulation the block builds sets the "
                "corrected formulas, at each period it computes, to the block's "
                "own value times its pool-mass factor times its allocation-key "
                "total over the pool's, so they see the pool's denominator; "
                "exact only when every block applied the correction with its "
                "checks holding and every whole-population formula it ran is one "
                "the declaration allows (engine_population_representation)"
            ),
            "exact": exact,
            "caveat": (
                None
                if exact
                else (
                    "the engine blocks are not certified to stand for the pool "
                    "(see engine_population_representation), so per-block engine "
                    "resolution may mis-measure population-normalised formulas; "
                    "rows on these measures are not evidence for adjudication "
                    "from this run. Resolve in a single block before ruling on "
                    "them."
                )
            ),
        }
    return receipt


def _national_rows(national_registry, targets) -> UKRowwiseNationalRows:
    return UKRowwiseNationalRows(
        targets=targets,
        registry=national_registry,
        families=tuple(sorted({spec.family for spec in national_registry.specs})),
    )


def resolve_uk_full_measures(
    frame,
    national_registry,
    *,
    period: int,
    scratch_dir: Path,
    band_edge_registry=None,
    resolver_factory=UKMeasureResolver,
    blocks: int = 1,
    clones: int | None = None,
    local_grains: tuple[str, ...] = ("constituency", "la"),
) -> tuple[Any, Any, UKRowwiseNationalRows, dict[str, pd.DataFrame], dict[str, Any]]:
    """Resolve national inputs and local metrics on the cloned frame.

    ``blocks=1`` uses one scratch-mode engine for the whole clone.  The
    reviewed escape hatch ``blocks=K`` resolves each clone index separately,
    then rejoins every entity-level prepared column by its stable entity id so
    the full-frame target materialization and single solve retain frame order.
    ``clones`` is the geographic clone count K the caller binds; with it the
    frame must hold K clones at every block count (:func:`_engine_block_frames`,
    microcosm#931). The national line passes one. The dense role's measures
    node uses :func:`resolve_uk_full_national_problem` instead, which never
    materializes the whole pool.
    """

    block_frames = _engine_block_frames(frame, blocks, clones=clones)
    representation = _engine_population_representation(frame, block_frames)
    block_shares = _block_pool_shares(representation)
    measure_parts: dict[tuple[str, str], list[pd.Series]] = {}

    def collect(block_frame, block_inputs):
        for (entity, variable), values in block_inputs.items():
            entity_table = block_frame.table(entity)
            entity_id = f"{entity}_id"
            measure_parts.setdefault((entity, variable), []).append(
                pd.Series(
                    np.asarray(values),
                    index=entity_table[entity_id].tolist(),
                )
            )

    metric_parts, resolver_receipts, resolution_receipts, _keys = _run_engine_blocks(
        block_frames,
        national_registry,
        period=period,
        scratch_dir=scratch_dir,
        resolver_factory=resolver_factory,
        engine_weight_scales=representation.get("factor_by_block"),
        engine_pool_shares=block_shares,
        identifier_universe=frame,
        local_grains=local_grains,
        on_block=collect,
    )
    representation = _finalize_representation(
        representation, resolver_receipts, shares_built=block_shares is not None
    )

    measure_inputs: dict[tuple[str, str], np.ndarray] = {}
    for (entity, variable), parts in measure_parts.items():
        combined = pd.concat(parts)
        if combined.index.has_duplicates:
            raise RuntimeError(
                f"per-clone engine resolution duplicated {entity} ids for {variable}."
            )
        ordered_ids = frame.table(entity)[f"{entity}_id"]
        ordered = combined.reindex(ordered_ids.tolist())
        if ordered.isna().any():
            raise RuntimeError(
                f"per-clone engine resolution missed {entity} rows for {variable}."
            )
        measure_inputs[(entity, variable)] = ordered.to_numpy()

    local_metrics = _rejoin_local_metrics(frame, metric_parts)

    adapter = CalibrationFrameAdapter(frame)
    # Injected engine inputs are scratch state for materialization only:
    # they must be dropped before the prepared frame is assembled, or the
    # flattening rule refuses columns that now exist on two entities
    # (region, esa_* on the live spine). Same lifecycle as the national stage.
    original_columns = {
        entity: set(table.columns) for entity, table in adapter.tables.items()
    }
    inject_measure_inputs(adapter, measure_inputs)
    materialized = materialize_uk_ledger_targets(
        adapter,
        national_registry,
        period=period,
        band_edge_registry=(
            national_registry if band_edge_registry is None else band_edge_registry
        ),
    )
    if materialized.skipped:
        raise RuntimeError(
            "candidate national target materialization skipped row(s): "
            f"{[skip.__dict__ for skip in materialized.skipped]}."
        )
    mode, engine_version, cgt_period_contract = _block_provenance(resolver_receipts)
    receipt = _measures_receipt(
        frame,
        mode=mode,
        engine_version=engine_version,
        cgt_period_contract=cgt_period_contract,
        national_input_keys=set(measure_inputs),
        local_metrics=local_metrics,
        blocks=blocks,
        representation=representation,
        materialization_report=materialized.report(),
        resolution_receipts=resolution_receipts,
    )
    try:
        scratch_dir.rmdir()
    except OSError:
        pass
    drop_injected_measure_inputs(adapter, measure_inputs, original_columns)
    national_rows = _national_rows(national_registry, national_registry.to_target_set())
    return (
        adapter.prepared_frame(),
        adapter.restore,
        national_rows,
        local_metrics,
        receipt,
    )


def _materialize_national_problem(
    block_frame,
    block_inputs,
    national_registry,
    targets,
    *,
    period: int,
    band_edge_registry,
) -> tuple[CalibrationProblem | None, dict[str, Any]]:
    """Materialize the national targets on one engine block and compile its
    columns of the national matrix, leaving the block untouched."""

    adapter = CalibrationFrameAdapter(block_frame)
    original_columns = {
        entity: set(table.columns) for entity, table in adapter.tables.items()
    }
    inject_measure_inputs(adapter, block_inputs)
    materialized = materialize_uk_ledger_targets(
        adapter,
        national_registry,
        period=period,
        band_edge_registry=band_edge_registry,
    )
    if materialized.skipped:
        raise RuntimeError(
            "candidate national target materialization skipped row(s): "
            f"{[skip.__dict__ for skip in materialized.skipped]}."
        )
    drop_injected_measure_inputs(adapter, block_inputs, original_columns)
    prepared = adapter.prepared_frame()
    problem = None
    if len(targets):
        problem = build_constraint_matrix(prepared, targets, "household")
        if problem.skipped:
            failures = "; ".join(
                f"{item.target.key}: {item.reason}" for item in problem.skipped
            )
            raise ValueError(
                "Selected national constraints failed to compile: " + failures
            )
    # The materialization is scratch state: the restored frame holds the
    # block's own tables, which share their columns with the adapter's working
    # tables, and restore refuses a raw write into any of them. Comparing the
    # tables with the block's would compare each column with itself.
    adapter.restore(prepared)
    return problem, materialized.report()


def _stitch_national_problems(frame, block_problems) -> CalibrationProblem:
    """One national problem over the pool from the per-block problems, columns
    in the pool's household order and the pool's weights as the start."""

    first, _ = block_problems[0]
    for problem, _ in block_problems[1:]:
        if (
            problem.names != first.names
            or problem.weight_entity != first.weight_entity
            or not np.array_equal(problem.target_vector, first.target_vector)
        ):
            raise RuntimeError(
                "per-clone national problems compiled different target rows."
            )
    household_ids = frame.table("household")["household_id"].to_numpy()
    position = pd.Index(household_ids)
    if not position.is_unique:
        raise RuntimeError("the pool's household ids are not unique.")
    stacked_ids = np.concatenate([ids for _, ids in block_problems])
    columns = position.get_indexer(stacked_ids)
    if (
        len(columns) != len(household_ids)
        or (columns < 0).any()
        or len(np.unique(columns)) != len(columns)
    ):
        raise RuntimeError(
            "per-clone national problems do not cover the pool's households "
            "exactly once."
        )
    stacked = sparse.hstack(
        [problem.matrix for problem, _ in block_problems], format="csc"
    )
    ordered = sparse.csr_array(stacked[:, np.argsort(columns)])
    return CalibrationProblem(
        matrix=ordered,
        target_vector=first.target_vector,
        names=first.names,
        initial_weights=frame.resolve_weights(first.weight_entity),
        weight_entity=first.weight_entity,
        targets=first.targets,
        skipped=first.skipped,
    )


def resolve_uk_full_national_problem(
    frame,
    national_registry,
    *,
    period: int,
    scratch_dir: Path,
    band_edge_registry=None,
    resolver_factory=UKMeasureResolver,
    blocks: int = 1,
    clones: int | None = None,
    local_grains: tuple[str, ...] = ("constituency", "la"),
) -> tuple[
    CalibrationProblem | None,
    UKRowwiseNationalRows,
    dict[str, pd.DataFrame],
    dict[str, Any],
]:
    """Resolve the national constraint problem block by block on the cloned frame.

    The dense role's measures node calls this instead of
    :func:`resolve_uk_full_measures`: materializing every national target as a
    column on a K-clone pool, then copying the prepared pool to compile it and
    again to check it was left untouched, needs tens of gigabytes on a
    1.6 million-household pool (the first K=25 build, 2026-10-05, reached a
    140 GB footprint and was killed before the solve). Here each engine block
    materializes its own targets while its engine is alive, compiles its own
    columns of the national matrix and is released; the per-block matrices are
    stitched into the pool's household order. Materialization is row-wise
    (band edges come from the compiled register), so the stitched problem is
    the pool's problem. ``None`` when the registry selects no national target.
    The measures node passes ``clones``, the spine's K, so the frame must hold
    K geographic clones at every block count (:func:`_engine_block_frames`,
    microcosm#931).
    """

    block_frames = _engine_block_frames(frame, blocks, clones=clones)
    representation = _engine_population_representation(frame, block_frames)
    block_shares = _block_pool_shares(representation)
    targets = national_registry.to_target_set()
    band_edges = national_registry if band_edge_registry is None else band_edge_registry
    block_problems: list[tuple[CalibrationProblem, np.ndarray]] = []
    reports: list[dict[str, Any]] = []

    def materialize(block_frame, block_inputs):
        problem, report = _materialize_national_problem(
            block_frame,
            block_inputs,
            national_registry,
            targets,
            period=period,
            band_edge_registry=band_edges,
        )
        reports.append(report)
        if problem is not None:
            # A copy: a view would keep the memory of the block's household
            # table alive, every whole-number column of it.
            household_ids = block_frame.table("household")["household_id"]
            block_problems.append((problem, household_ids.to_numpy(copy=True)))

    metric_parts, resolver_receipts, resolution_receipts, national_input_keys = (
        _run_engine_blocks(
            block_frames,
            national_registry,
            period=period,
            scratch_dir=scratch_dir,
            resolver_factory=resolver_factory,
            engine_weight_scales=representation.get("factor_by_block"),
            engine_pool_shares=block_shares,
            identifier_universe=frame,
            local_grains=local_grains,
            on_block=materialize,
        )
    )
    representation = _finalize_representation(
        representation, resolver_receipts, shares_built=block_shares is not None
    )
    if any(report != reports[0] for report in reports[1:]):
        raise RuntimeError(
            "per-clone national target materialization differs across blocks."
        )
    local_metrics = _rejoin_local_metrics(frame, metric_parts)
    national_problem = (
        _stitch_national_problems(frame, block_problems) if block_problems else None
    )
    mode, engine_version, cgt_period_contract = _block_provenance(resolver_receipts)
    receipt = _measures_receipt(
        frame,
        mode=mode,
        engine_version=engine_version,
        cgt_period_contract=cgt_period_contract,
        national_input_keys=national_input_keys,
        local_metrics=local_metrics,
        blocks=blocks,
        representation=representation,
        materialization_report=reports[0],
        resolution_receipts=resolution_receipts,
    )
    receipt["national_materialization"] = "per_engine_block"
    try:
        scratch_dir.rmdir()
    except OSError:
        pass
    return (
        national_problem,
        _national_rows(national_registry, targets),
        local_metrics,
        receipt,
    )
