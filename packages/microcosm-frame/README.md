# microcosm-frame

The microcosm kernel, imported as `microcosm.frame`. One datatype — the
**`Frame`**, a weighted *sampling frame* of entity tables (the
survey-statistics sense: the list of units a sample is drawn from and the
thing weights refer back to) — and strict invariants the kernel enforces so
no operator ever re-derives structure or silently corrupts weights:

- **Entity tables** (person plus schema-declared group entities) with explicit
  linkage: `person_{group}_id` membership columns on the person table,
  `{group}_id` id columns on each group table, and globally unique column
  names across tables.
- **Read-only tables**: `Frame.table`, `Frame.link`, `Frame.person` and
  `Frame.strata` return a new pandas object over read-only views of the stored
  columns. A write into it never reaches the frame: put a changed table back
  with `Frame.replace_tables`, or set columns with `Frame.with_columns`.
- **Typed weights** (`design | importance | calibrated`) that are validated on
  construction (finite, non-negative, not all zero), only move forward
  (design → importance → calibrated), and can be held to mass conservation.
- **Strata**: per-person provenance labels, so pool design is explicit survey
  design.
- **Links** (experimental placeholder): `LinkSpec` declares many-to-many
  associations between entities (e.g. a `jobs` link between persons and
  firms); the frame validates link tables on construction. Firm tables and
  person-firm links are experimental, and the full link operator comes later.
- **Weighted accounting** (`wsum`, `wmean`, `wquantile`, `wmedian`, `gini`,
  `groupby_wsum`) computed on the frame.
- **US unit structure**: `assign_us_unit_structure` builds the PolicyEngine
  entity systems (tax units delegated to `microunit`, install via
  `microcosm-frame[us]`) and returns a validated frame.
- **The `RulesEngine` protocol** plus lazy `policyengine_us` (install via
  `microcosm-frame[policyengine]`) and Axiom adapters. The Axiom adapter's HDF5
  support installs via `microcosm-frame[axiom]`; the engine itself currently
  installs from an `axiom-rules-engine` checkout.

Shallow copy, deep copy and pickle round trips of base `Weights` objects
reconstruct through the validated constructor. They preserve exact float64
values and weight kind, create independent read-only storage, and leave the
class namespace unchanged, including Python 3.14's deferred annotation state.
Subclass instances retain their existing default or custom copy protocol so
extra state and different constructors keep working; subclasses remain
responsible for validation and read-only storage during reconstruction.

The Axiom adapter requires callers to declare the exact RuleSpec authority
roots used for compilation. It does not infer them from the module path,
environment, current directory, or sibling checkouts:

```python
from pathlib import Path

from microcosm.frame.adapters.axiom import AxiomEngine

rulespec_be = Path("/absolute/path/to/rulespec-be")
module = rulespec_be / "be/statutes/income_tax/individual/rate_scale.yaml"
engine = AxiomEngine(module, rulespec_roots=(rulespec_be,))
```

The sequence must be non-empty. On first engine-backed use, Axiom validates
that every supplied root is an absolute, canonical `rulespec-<country>`
checkout and resolves imports only through those roots.

See the repository `DESIGN.md` for the charter and
`tests/test_contracts.py` for the behavioral guarantees the kernel makes.
