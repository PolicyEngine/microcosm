# Entitlement declaration contract

This is an internal spec and hub hand-off contract. The executable example is
`test_support/microcosm_build/transport_entitlement.py`: its donor support,
facts, rates, references, pins and engine programs are invented test data.

The optional `entitlement_graph.json` resource has `schema_version: 1` and is
listed as a `legacy_json` row in the country package. Composition and the local
driver install it automatically. Its fields are:

| Field | Declaration |
| --- | --- |
| `nodes` | Ordered common bridge and validation node declarations, using the transport skeleton grammar. |
| `scenario_nodes`, `variant_nodes` | Node templates for the entitlement and calibration tiers of `scenarios.json`. A scenario row's `nodes` replaces its tier's template. Strings may contain `{scenario}` or `{variant}`. |
| `scenario_gap`, `variant_gap` | Gap producer id templates for the two tiers. |
| `bands` | `id`, `population`, `baseline_scenario`; all declared scenario gaps become typed inputs. |
| `package` | Final skeleton receipt `id`, bands `artifact_name`, optional additional `inputs` in the ordinary artifact-edge grammar. |
| `sources`, `checkpoints` | Additional sources with new names and ordered pre-export endpoints. The bands node is the default checkpoint. With an applicable cell-support gate, `<bands id>.cell_diagnostics` is also a checkpoint: the final one unless the document lists it. The run writes one manifest per checkpoint in the listed order, named `checkpoint-extension-<index>.json`. |

Activation checks resource selections in the common nodes and each scenario's
selected nodes, using the entitlement factory's row selection. A scenario's
explicit `nodes` replaces its tier template; an unused template contributes no
resource selections. Selected resources, paths and reference activation remain
preflight checks before registry preparation or graph-source reads.

Only explicit extension artifact edges may change a terminal skeleton package
receipt.
Every other skeleton predecessor set stays fixed. Scenarios branch below the
shared AS FILTER; calibration variants branch from the pre-calibration FILTER
and declare their own target/problem/calibration chain. AS inputs and AS engine
references may enter a calibration ancestor set only through stages declared in
`precalibration_stages.json`, as New Zealand's do. Hold-out sources never may.

Parameters accept the ordinary resource selectors and two additional selectors:

```json
{"binding": "rates_binding", "field": "engine_ref"}
{"binding": "rates_binding", "field": "period"}
{"scenario": "knobs", "path": [], "encoding": "json"}
{"scenario": "knobs", "path": [], "encoding": "sha256"}
```

Scenario selectors read the current row (`row` selects the entire row).
Their digest covers the selected subtree, so a sibling scenario edit or addition
does not move existing keys. Scenario overrides bind their selected knobs;
the keep-all scenario FILTER retains its key. Binding selectors inside selected
bridge JSON are resolved before canonical encoding. Structured literal records,
record lists and empty
lists are also canonical JSON; scalar lists remain graph tuples. Production
bridge declarations should select their coefficients and overrides from a
dedicated resource and bind its `resource_sha256`, rather than put policy data
in Python or bind the whole country fingerprint.

`simulate.counterfactual@1` uses a prepared engine-reference mapping. Primary
parameters are `engine_ref`, `period`, `variables`, `input_overrides` and
`output_coefficients`; `components` supplies independent additional engines.
Overrides name an entity/input column and a scalar value or source column.
Terms name a requested engine output, coefficient and target column. A
person-to-family term declares `sum`, `max` or `first` aggregation; masks select
receipt branches. Components evaluate on independent copies of the input frame.
All bridge outputs are produced float64 columns. Each family engine node and
keep-all FILTER declares a person data-column slice.

`simulate.solve_zero@1` adds `solve_input`, `bracket`, `tolerance` and
`iterations`. Each output row's residual must be independent of other rows'
trial inputs and non-increasing in its own trial input over the bracket. The
kernel does not support coupled systems. Fixed-count vector bisection locates
the boundary of positive residuals, including a benefit's zero plateau;
an already nonpositive lower endpoint returns that endpoint. A residual of
exactly zero at a positive trial input retains the nonzero boundary answer.
The iteration count must achieve the declared input-interval tolerance in
float64. After the fixed iterations the kernel evaluates the returned answers
and refuses if any row's positive residual exceeds the same declared tolerance.
A successful run reports `iterations + 3` residual evaluations: two bracket
endpoints, the fixed iterations and final verification. Each component engine
runs once per residual evaluation. The caller supplies the reference-case
overrides.

`takeup.gap@1` parameters are `country`, `references`, `references_sha256`,
`entities`, `weight_entity`, `annualisation_factors` and `scenario` (optional
`facts_sha256` and `annualisation_sha256`). References select measured columns,
filters, comparator facts and table-cell metadata. Metadata labels are flat
string-valued fields, following the target compiler contract. Annualisation
factors map each reference name to its positive factor; count measures can
declare a factor of one. The artifact
records weighted entitlement `E`, published actual `A`, exactly `E - A`, the
scenario and reference/fact trace. Groupings, including decile by family type
and receipt strata, are reference data. `takeup.bands@1` requires identical
table definitions across scenarios, records low/baseline/high for E, A and gap,
and names each bound's scenario; ties use the first label in lexical order.

The NZ package remains inactive. Its activation owner must supply the graph
declaration, prepared engine and RuleSpec pins, executable bridge overrides,
non-null knobs, active comparison references and annualisation/grouping data.
V1/V2 need explicit aged target-reference resources: the current target compiler
does not accept an `aging_index` parameter. If pre-calibration quantile maps are
aged too, those variants must branch from CREATE. V3 declares its receipt
override before its independent problem and calibration.

Reporting classifiers are available as three declarative kernels:
`reporting.income_decile@1`, `reporting.carry_income_decile@1`, and
`reporting.receipt_group@1`. Their `classifier` parameter is canonical JSON,
with a resource `classifier_sha256` and a `scenario` label. Income kernels
also declare `entities`, person first, including the reporting entity and
the stored weight entity. They reconstruct the Frame and resolve the unit's
inherited weights; the declared weight kind is checked. Every kernel owns
exactly one all-row classifier column: `income_decile` as `int64`, or
`receipt_group` as `string`.

The baseline income kernel runs only for `boundary_scenario`. Declared market
and benefit components must be before tax. Benefit components multiply the
engine payment by assigned boolean receipt and their annualisation factor;
missing flags, net components and explicitly excluded outcome columns refuse.
Member amounts sum in stable person-ID order. Income ties sort by the declared
unique tie key. The provisional `weighted_midpoint` convention assigns a unit
at cumulative weight before it plus half its own weight; an exact boundary
enters the higher decile. Zero-weight units have deterministic labels and no
weighted mass. A single positive-weight unit enters decile 6 with ten bins;
an all-zero population refuses. Each receipt reports all decile weighted shares.
Each finite float64 weight is represented as an exact dyadic rational. The
classifier converts these to integer weights at a common power-of-two
denominator and uses exact integer prefix sums and division to decide labels.
There is no boundary tolerance: a midpoint below a boundary stays below it.
Multiplying every weight by a power of two preserves all labels when the
scaling remains finite and exact (without underflow). Other floating-point
scalings can round individual weights and change their relative mass; labels
then follow the exact represented inputs. Published shares still use the
existing floating-point share calculation.

The baseline node declares `baseline_cells` with nominal type
`microcosm.reporting.income-cells`, version 1. Variant nodes consume it through
an ordinary typed artifact edge naming the baseline producer, for example:

```json
{"name": "baseline_cells", "producer": "baseline.income", "artifact": "baseline_cells"}
```

Typed artifact edges already support different populations. The carry kernel
checks the baseline scenario, classifier digest, entity, ID column, bin count,
and exact unit-ID set, then joins the saved labels by ID. It reads no income
amounts and reports weighted shares under the variant's weights. This preserves
baseline cells when calibration or assigned receipt changes. Wiring these
kernels into the production graph is the separate G8-w package.

Receipt predicates name assigned person flag columns and an any-member
reduction. All flags must be nonmissing booleans. The declared priority selects
the first matching group; the default handles unmatched units. Scenario receipts
include `mixed_units`, predicate counts and group counts. A mixed unit matches
more than one predicate, regardless of which member receives each programme.

`nz/reporting_classifiers.json` records A1/A2 parameters and provenance in the
[reporting method](nz-reporting-classifiers-method.md).
Its superannuitant predicate is also referenced by MC11 in `as_rate_bridge.json`.
The cell-support gate entry explicitly lists the S0–S4 superannuitant structural
zeros in its notes, and the classifier resource records them as data. The gate
continues to identify actual structural zeros from the measured amounts.
The income declaration deliberately refuses unresolved before-tax main-benefit
and Veterans Pension payment columns. The current bindings request net weekly
main-benefit payments and a separate gross Jobseeker rate; the bindings do not
declare a verified before-tax paid amount. The assigned Veterans Pension flag is also
unsupported in the current closure and must be supplied before classification.
Family IDs used for ties are deterministic head-person IDs for the same pinned
donor and unit rule; source-household keys shared by clones do not replace them.
Clones remain distinct reporting units and may occupy different cells, including
when their incomes and weights are equal.

Engine components and masks can declare an NZS/VP alternative; an explicit
exclusion input and counted excluded-unit reference can declare the fallback.
The toy tests exercise these declaration and grouping shapes with invented
rules. For one synthetic family (golden-08), the pinned Axiom engine matched
the oracle's reg 17 base rate within tolerance
([#1606](https://github.com/PolicyEngine/microcosm/pull/1606)). Broader activation
still requires approved bridge data, legal review and checks with real inputs.

The packaged NZ transport graph evaluates Working for Families (WFF) before
calibration. It uses the Family rules for family credits and a Child view of
the person table for Best Start, then sums Best Start by family. The
[calibration targets](nz-calibration-targets.md) compare take-up-adjusted
payments with projected Treasury appropriations. IRD recipient counts are
diagnostics only. The statutory interpretation is uncertified. The graph also
evaluates Accommodation Supplement entitlement before calibration, and the
targets include its recipients and expenditure. No family is held out. The toy
graph still exercises a separate, synthetic family-credit comparison.

`build/nz/as_rate_bridge.json` declares both NZ bridge outputs as kernel
calls, with no new kernel. A `calibration.prepare@1` node writes the family
masks the equality-only bridge masks compare, a `simulate.counterfactual@1`
node writes the reg 18(3)(b) sole-parent Jobseeker Support rate, and a
`simulate.solve_zero@1` node writes the reg 18 cutout: the zero of each
unit's Jobseeker Support residual over weekly income on [0, 5000]. A sole
parent's residual is the sole-parent rate minus the Income Test 3 reduction;
every other unit's residual is its own net payment. The shared `nz.as.bridge`
population, a FILTER branch of `nz.as`, runs these three nodes once for S0,
S1, S2, S3 and S5, and each variant repeats them on its own housing
population. A node on `nz.as` itself would re-key the skeleton's
`nz.terminal`, which composition refuses. The resource keeps the harness
expressions as the statement of equivalence. Each branch runs its own
reg 17 base-rate counterfactual: zero-income Jobseeker Support once for a
single unit and twice for a partnered one, plus the eldest-child family tax
credit over 52 for a unit with a dependent child. The tests in
`test_nz_as_bridge.py` reproduce golden-08's base rate and cutout with a
labelled fixture engine. The golden-08 differential case
(`tests/golden/nz_golden08_differential_case.json`, generated by
`tools/generate_nz_golden08_case.py`) declares these bridge calls and the S0
Accommodation Supplement node for one synthetic family. The pinned Axiom
engine matched all five oracle amounts within tolerance (#1606). Reducing
weekly rent from NZ$600 to NZ$500 lowered qualifying costs by NZ$100 and
the rounded weekly payment from NZ$303 to NZ$233.

rulespec-nz's rounded Accommodation Supplement payment never reads the
module's non-rate entitlement judgment, so the NZ graph gates the payment in
the host. Each branch's `positive_payment` node (`calibration.prepare@1`)
holds where the payment exceeds zero and the judgment reads "holds" (code 1;
undetermined fails), and, in every branch but S5, where the unit's receipt
group is not superannuitant (MC11's exclude-and-count). A
`simulate.counterfactual@1` node then writes
`accommodation_supplement_entitled_weekly_payment`, the rounded payment
masked on that indicator, which the dollar comparator, the reporting cells
and the gates read. S5 instead pays superannuitant units from a reg 17 base
rate that takes NZ Superannuation before tax.

The hub can compare approved small cases and sampled-unit outputs without donor
H5 I/O using the declared case format in
`tools/transport_bridge_differential.py`:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$(ls -d $PWD/packages/*/src | tr '\n' ':')$PWD:$PWD/test_support" \
UV_CACHE_DIR=$PWD/.hub-scratch/uv-cache \
uv run --no-project .venv/bin/python tools/transport_bridge_differential.py \
  --case packages/microcosm-build/tests/golden/nz_golden08_differential_case.json \
  --oracle packages/microcosm-build/tests/golden/nz_golden08_oracle_extract.json \
  --rulespec-root "${POPULACE_RULESPEC_NZ:?Set POPULACE_RULESPEC_NZ to the pinned RuleSpec tree}" \
  --out .hub-scratch/bridge-receipt.json
```

The case supplies unit-rule data, bindings, small entity tables and weights,
ordered kernel calls, and oracle JSON pointers with explicit absolute
tolerances. Call IDs must be distinct and nonempty, each output entity/column
coordinate must have one producer, and comparisons must name a declared call
output. These checks precede execution. Oracle pointers use RFC 6901 escapes;
array indices must be canonical nonnegative integers within bounds. A case can
include sampled units and matching oracle arrays. With the engine available,
the receipt records each comparison and the case/oracle hashes. If the engine
is absent the command writes a skipped receipt without reading case data;
no real-engine result is claimed.
