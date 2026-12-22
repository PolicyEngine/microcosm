# microcosm-calibrate

The **representation operator** of the [microcosm](../../DESIGN.md) stack
(`import microcosm.calibrate`). The only place
[`CALIBRATED`](../microcosm-frame/src/microcosm/frame/weights.py) weights are
produced: it compiles declared facts into a sparse linear constraint system over
a [`Frame`](../microcosm-frame) and solves for the weight vector that best
reproduces them.

## What it does

1. **Declare facts as targets.** A `Target` is a known population aggregate — a
   sum of a prepared measure column on some entity, with an optional tolerance
   and provenance. Count-like facts use prepared indicator/count columns. A
   `TargetSet` groups them.
2. **Compile to a sparse system.** `build_constraint_matrix(frame, targets,
   weight_entity)` turns the targets into a `CalibrationProblem`: a CSR matrix
   `A` (one row per `(target, period)`, one column per record of the calibrated
   entity), the target vector `b`, and the initial weights. `A @ w` estimates
   every target's aggregate. Multi-period targets stack as extra rows over the
   **same** weight vector — the charter's "one weight per trajectory".
   Uncompilable targets (missing columns or invalid lengths) are **skipped and
   reported**, never dropped silently.
   A build that has computed its measure columns already can store them as
   `StoredTargetRows` (a float64 `scipy.sparse.csr_array` with one row per column, each
   row's column name, and the record id of each matrix column) and pass them
   as `target_rows` to `calibrate`, `calibrate_l0_refit`,
   `refit_l0_selection` and `score_targets`. `build_constraint_matrix_from_rows` then compiles the
   problem the column compile gives, its values, column indices, offsets and
   skipped targets alike (its index arrays keep the stored index width): a target whose measure names a stored row reads it, for the
   records the frame holds, found by id, so the rows also serve the subsets an
   L0 or exact-k refit calibrates on, and the frame's copy of that column is
   not read. Any other target is compiled from the frame as usual.
   `name in rows` says whether a row holds the column `name`, and
   `rows.row(name)` returns that row's record positions and values.
   `microcosm.calibrate.target_rows` builds household rows while a build
   computes the columns, one household batch at a time
   (`TargetRowAssembler`), or from household columns that already exist
   (`target_rows_from_household_columns`), with int32 column indices and row
   offsets. `constraint_matrix_for_targets` returns the rows of a list of
   targets in that list's order, and `household_values` lays one row out over
   every household. The package `__init__` does not import that module.
3. **Solve for calibrated weights.** `calibrate(frame, targets, ...)` minimizes
   **capped weighted MAPE**:
   `weighted_mean(min(abs((A @ w - b) / scale), cap))`. By default
   `scale = max(abs(target), 1)` and `cap = 10`
   (1000%). The default `method="adam"` optimizes log-weights with torch Adam,
   keeping weights strictly positive by construction (`w = exp(log_w)`).
   `method="prox"` optimizes non-negative weight ratios with a proximal
   soft-threshold step for L1 selection, so unneeded records can become exact
   zeros.
   The result carries a new `Frame` with `CALIBRATED` weights, per-target
   diagnostics, and the loss trajectory.

## Load-bearing options

- **`mass="free"`** (default) lets the total weight move to fit the targets;
  **`mass="conserve"`** projects every step back to the input total, so the
  calibrated population conserves the starting mass exactly. `"free"` records a
  `MassChange` on the frame's mass log; `"conserve"` uses the kernel's
  conservation check.
- **`max_weight_ratio`** is a **hard** per-record bound — no calibrated weight
  exceeds `max_weight_ratio * initial_weight`, clamped after every step. This is
  the documented guard against the tail **landmine**: a rare high-value,
  near-zero-weight donor whose weight detonates on reweight and blows up an
  aggregate (the $201T-scale failure the charter exists to prevent).
- **`target_records`** turns on hard-concrete L0 gates with **budget control**:
  the solver searches `l0_lambda` so the
  achieved non-zero count tracks the record budget, and reports the penalty it
  settled on (`result.l0_lambda`) — the generate-big-then-prune path
  (300k → 3M → 30M pools). A supplied `l0_lambda` warm-starts the search.
- **`l0_lambda`** alone (no `target_records`) prunes at a fixed penalty: `> 0`
  gates the pool, `0.0` keeps every record.
- **`l1_lambda`** uses `method="prox"` and adds a proximal L1 penalty on
  `mean(weight / initial_weight)`. The soft-threshold step can prune records to
  exact zero while keeping the recorded objective coefficient explicit.
- **`l2_lambda`** is an experimental soft concentration knob: positive values
  add `l2_lambda * mean((pre_gate_weight / initial_weight) ** 2)` to the loss.
  With no L0 gates this is the calibrated weight ratio; with L0 gates it is
  intentionally latent/pre-gate, so a nearly closed gate cannot hide an exploding
  underlying weight. It is useful for ESS/design-effect sweeps when
  `max_weight_ratio` is too blunt, especially with `mass="conserve"`; under
  `mass="free"` it also penalizes total weight scale. It is not a safety
  guarantee and does not replace the hard ratio cap. In the two-stage
  `calibrate_l0_refit` path, `l2_lambda` applies to both the L0 selection and
  the refit; `refit_l2_lambda` overrides the refit stage alone — the stage
  whose weights ship — so selection-only and refit-only penalties are both
  expressible.

Every result reports its weight-concentration coordinates alongside fit:
`result.effective_sample_size` (Kish ESS, `(Σw)² / Σw²`),
`result.realized_max_weight_ratio`, and `result.top_1pct_weight_share`, all
serialized into `calibration_diagnostics.json` — so an accuracy-vs-spread
frontier can be read off any run's artifact. The standalone
`effective_sample_size(weights)` scores any weight vector, e.g. a published
artifact's.

Registry-backed diagnostics use schema 8. Every target publishes one ordered
`hierarchy` object containing provider, category, geography, zero or more
dimensions, and target. Provider/category ownership comes from the normalized
country declaration; Chronicle supplies geography, fact labels, dimension ids,
and categorical value labels where present. Microcosm supplies a deterministic
label only when Chronicle has no label for that field. The dashboard consumes
these identifiers and labels verbatim and does not infer schema-8 display text.
Generic in-memory payloads whose targets carry no hierarchy retain schema 6 for
historical readers; a payload cannot mix hierarchy-bearing and hierarchy-free
targets. Current release builders assemble schema 8 and publish schema 9: they
pass a complete `TargetRegistry` to `write_calibration_diagnostics`, which
validates the typed document, declares each provider, category, geography and
dimension label once in `hierarchy_catalogs`, and writes it atomically. Rows
that give one identifier two labels are refused (`label_conflict`) unless the
registry country's reviewed choices in `microcosm.calibrate.hierarchy_labels`
name the label. The writer returns either `available` with the
file digest or `failed` with a structured error. A failed diagnostics attempt
does not invalidate the calibrated dataset.

Producer code converts an unavailable calculated measurement to `None` before
model construction. Schema 8 otherwise rejects non-finite numbers recursively,
including values nested in solver options, target metadata, or build provenance.
The writer repeats this requirement during strict JSON serialization and never
converts a surviving `NaN` or infinity to `null`.

Dimensions are not manually enumerated in the target declaration. A single
fact or fan-out target inherits all Chronicle dimensions, with
`layout.groupby_dimension` first and all remaining ids sorted. A target that
combines multiple facts inherits only dimensions whose values are constant
across every member fact; varying ids remain in aggregation provenance. Only
exactly equal ids are merged. See `docs/calibration-target-hierarchy.md` for
the authoring and propagation contract.

## Example

```python
from microcosm.calibrate import Target, TargetSet, calibrate

targets = TargetSet([
    Target(name="population", entity="household", measure="household_count",
           value=330_000_000, source="Census 2024 estimate"),
    Target(name="total_income", entity="household", measure="income",
           value=23_000_000_000_000, tolerance=1e11),
])

result = calibrate(frame, targets, weight_entity="household",
                   max_weight_ratio=10.0)
calibrated_frame = result.frame          # CALIBRATED weights
result.fraction_within_10pct             # representation quality
```

## Why a shard

`microcosm-calibrate` pulls **torch** and sparse/L0 solvers; an analyst doing
only imputation should never install them (and vice versa for
[`microcosm-fit`](../microcosm-fit)'s scikit-learn / quantile-forest). The shard
split earns its keep on disjoint heavy dependencies, per the charter.

Importing the shard asserts kernel compatibility (`microcosm-frame` 0.1.x) — the
constellation gate from `DESIGN.md`.
