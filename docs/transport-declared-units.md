# Declared transport units and binary relations

`transport.create@2` accepts a versioned `unit_rule` document, using the same
donor, fact, seed and digest parameters as `transport.create@1`:

```json
{
  "format": "microcosm.multi_unit_rule.v1",
  "units": [
    {
      "kind": "tax_unit",
      "rule": {
        "format": "microcosm.tax_unit_rule.v1",
        "entity": "tax_unit",
        "pairing_eligibility_column": "joint_assessment_eligible",
        "provenance": {"eligibility": "The declared source of eligibility"}
      }
    }
  ]
}
```

A declaration requires at least one entry and distinct physical entity names;
unknown kinds are refused. Each entry dispatches to a registered membership constructor. `benefit_unit`
uses the existing `BenefitUnitRule.to_dict()` format. The legacy CREATE reads
the unchanged NZ country rule and lifts it to a one-entry declaration. CREATE,
CLI inventory preparation, unit attributes, group encoding and the rules
registry share the declarations and their derived entity schema and nesting.

Tax units consume an explicit, non-null boolean eligibility column. Both
members must be eligible reciprocal co-resident partners to share an assessment;
every other person in a valid concept frame has a singleton assessment. Invalid
self, non-reciprocal or dangling pointers are refused by the shared concept
validation. Minors' assessment membership
does not allocate dependant relief. The smaller physical person ID is the
head (role `head`, spouse A); the other is `partner` (spouse B). This rule reads
no income and implements no Belgian legal eligibility test. Its eligibility
input must already exist in the supplied concept tables; CREATE's donor
boundary continues to carry only declared transport concepts. A country must
provide and document that input before activation.

All partitions use the same validation, household nesting and source-household
lineage. Units store no weights. `Frame.resolve_weights(unit)` inherits each
unit's household weight once. Household totals use the household table;
unit totals count the units explicitly. Changed membership changes CREATE's
population identity. Unchanged membership keeps IDs under row permutations and
income changes. Physical support clones keep distinct IDs and shared original
source-household lineage.

`transport.unit_attributes@1` accepts either declaration format. It can emit
`person.<entity>_role` for each partition when the node owns that output. Legacy
nodes keep their declared output inventory. Group encoding uses the sole
declared partition for legacy and one-entry declarations. With several
partitions, its node must name the physical `unit_entity`; `engine_entity`
separately names the logical engine entity. The person/household concept
mapping does not choose group partitions.

`transport.group_columns@1` computes person and group columns in declaration
order. Set `group` to the physical partition and supply a `declaration` with a
`columns` list. Each entry names the output `entity`, `column` and `expression`.
Expressions can read declared inputs and earlier outputs. For example,
`["sum", "earnings"]` and `["max", "receives_benefit"]` reduce person values
by membership, and `["broadcast", "family_income"]` reads a group value on
each member. Within an entity, use `["column", "name"]`, literals, comparisons
(`eq`, `gt`, `ge`, `le`), `subtract`, boolean `and` or `or`, and
`["where", condition, if_true, if_false]`. Every group must have members.

Binary Axiom bindings opt in with `relations` on the binding row. For example:

```json
{
  "predicate": "be:statutes/example#relation.spouse",
  "key": "be:statutes/example#relation.spouse:0:1",
  "current_slot": 0,
  "related_slot": 1,
  "arguments": ["TaxUnit", "Person"],
  "root_entity": "tax_unit",
  "related_entity": "person",
  "membership_column": "person_tax_unit_id",
  "role_column": "tax_unit_role",
  "roles": ["head", "partner"],
  "cardinality": "many",
  "period": "2026",
  "related_inputs": {"professional_income": "input_professional_income"}
}
```

The predicate and key use the compiler's canonical scoped names. Explicit tuple
coordinates are checked against compiled current/related slots and the source
relation declaration. The expected related input map must match the union of
compiled schemas sharing that key. `one` means exactly one selected person per
root; `many` permits zero. A role selector requires both its column and distinct
role values. This interface supports person members of genuine group partitions;
arbitrary links remain separate work. Binding-local views (below) run an engine
entity that has no frame table.

Rules nodes declare whole-table slices for selector columns and every mapped
related input. Tables always carry their IDs and memberships, and no slice can
declare those, but a row mask on any dependency's entity still fails, because it
can drop a member and leave every unit populated. Composition and every rules
kernel apply this one check. The adapter gathers per-root offsets and input arrays,
ordering people by physical identity and retaining distinct equal-valued people.
Data-derived batches are built at execution and never enter prepared adapter
configuration. Relation-enabled execution requires the native dense API with
`DenseRelationBatch.related_row_count`, including for relations with no related
input columns. Undeclared compiled relations continue to refuse.

Counterfactual and solve-zero bridges currently reject overrides of aliased
related inputs, where the engine input name differs from its physical column.
Either spelling of the alias refuses before native execution. Resolving these
overrides is deferred; ordinary relation materialization uses the declared map.

Relation declarations enter the binding and engine identity. An absent
declaration remains absent; an explicitly supplied empty declaration is distinct.
Bindings without relations retain their existing engine-reference serialization
and native execution call shape. Calibration roster counts use the same frame
unit framework, with frozen-kernel differential tests preserving NZ results.

## Binding-local views

A binding on the person entity may run its module's program on an engine
entity that no frame entity maps to, such as rulespec-be's `Child`, by
declaring `views`:

```json
"views": [
  {
    "logical_entity": "Child",
    "selector": {"column": "is_child"},
    "outside": {"child_benefit": 0.0}
  }
]
```

The adapter (`AxiomView`) gathers the person rows whose bool `selector`
column holds true, in table order, runs the program on `logical_entity` over
them, and scatters each output back through the same mask. Every other row
gets the view's `outside` value for that output. Each binding variable on the
logical entity needs an outside value, with no implicit fill, and the adapter
refuses one that doesn't cast to the output's graph dtype without loss. A
view's root inputs read the person columns of the same names, and its outputs
resolve to the person entity, so downstream kernels read them as person
columns. An empty selection makes no engine call, and a null or non-bool
selector refuses. An input override of a selector changes which rows each
view selects; the adapter accepts one only when a program reads the selector
as a root input, as bridges require of any overridden column, and otherwise
refuses it by the selector's name. Gather and scatter assume that the engine computes each
selected row from that row's inputs alone. Views refuse programs with dense
relations, and a real-engine differential, skip-gated on the dense extension and a
rulespec-be tree, is written to test the assumption.

The registry refuses `views: []`, views beside `relations`, views on a binding
on another entity than the person entity, a logical entity that a frame entity
maps to, two views on one logical entity, a selector that names a structural
column or a binding variable, and an outside key that names no binding
variable. Once the adapter pins its RuleSpec bytes, the registry also refuses
dense relations on a view's program or on the binding entity's program, outside
keys that differ from the binding's variables on the logical entity, and a
view input that shares its name with a root input of the binding entity's
program, since both would read one person column. Views need
`output_dtypes="graph"`, and an injected Python adapter can't run them.

A rules node slices each view's selector over the whole person table, as it
does a relation's selector columns; composition and every rules kernel apply
the same check. Composition refuses a spec that declares a view binding but
carries no input closure, whether or not a node selects that binding. It also
refuses a rules node on a view binding whose person slice omits an input that
the closure encodes (other than through a graph node) or defaults on the
logical entity, and a closure producer whose person slice omits a selector. The
closure counts a view's roots as live on its logical entity and checks them
against the person table; `unreached_roots` still excuses only roots on the
binding's engine entity. The support roster classes a defaulted root on a
view's logical entity as a person column.

A binding without `views` keeps its semantics, engine reference and native
execution call. The engine reference carries `views` only when the binding
declares them, with the views list in declaration order and each
`outside` mapping in sorted key order.
