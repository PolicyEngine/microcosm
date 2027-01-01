# ACS investment answers and state rental targets

Both options default to off. Use the original staging H5 and summary paths
on every invocation. Repeat the same switches on later release stages.

* Pass `--own-investment` to both the legacy staging builder and
  `tools/build_us_acs_local_release.py` to reconcile each ACS head or spouse
  aged 15 or older with an observed, inflation-adjusted INTP. The dependent
  reconciler supplies the split, including its fallback for a positive answer
  with no positive draws and its allocation of a negative answer to rent.
  The staging summary reports each part under `own_investment`, by state and
  across the ACS, using ACS design weights before pooling.
  Staging also takes excess farm rent off ACS returns
  ([step 1 of the county build](us-county-files-final-build.md)). With this
  option it splits the answers, takes the farm rent off, and splits again, so a
  person who loses farm rent keeps their whole answer in the other parts.
* Pass `--bounded-rent` to the release tool to adjust the split on the
  selected rung. It works independently of the first option. Keep the
  state loss cap the same when resuming. Materialization first runs take-up
  on the original records in `rental_baseline/` under the checkpoint.
  This determines which tax units file, including PTC filers. The baseline
  sums engine rent within filing units, then within households, then
  multiplies the float32 household row by the pooled starting weights.
  It uses the compiled state SOI dollar totals for net rent and AGI.

The state decision is fixed before any edit. Only an absolute miss greater
than the cap times the larger of one and the absolute target permits a step.
For a gain the factor multiplies rent. For a loss it divides rent.
Every movement points in the same direction, so the first binding limit
or the first point where all weighted filers have stopped moving gives the
closest feasible net with the least departure from one. Nonfilers count
toward gross movement but contribute nothing to the target.

The state budget is the smaller of the starting miss and 0.5% of target
AGI. Each change is clipped at the smaller of $100,000 and half the four
interest and dividend amounts combined. Those four amounts absorb the
opposite change in proportion. A missing answer, missing rent, zero rent,
missing or negative offset component, or zero combined offset prevents a
change. The step preserves the seven-part total even when the first option
is off.

The verified intermediate file is `rental_baseline/rental.h5`. Its sibling
`rental.summary.json` records the original digest and the `rental_states`
aggregates. Allow disk space for this additional file and memory for a
full staging frame during the rewrite. The release repeats take-up from
this file and uses it through consumer export. A check against the final
matrix stops materialization if a previously reachable state has left reach.
