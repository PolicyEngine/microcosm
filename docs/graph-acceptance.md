# Node graph: acceptance charter

The `microcosm-graph` shard replaces stages, families, batches, banks, and
whole-run authority receipts with one object: a content-addressed DAG of
cell-ownership nodes. This document is the definition of done. Every
property below is an executable test in
`packages/microcosm-graph/tests/**/test_acceptance_*.py`, committed **red**
(`pytest.mark.xfail(strict=True)`) before the implementation exists, and
flipped to green by the pull request that implements it. The shard is done
when the acceptance suite carries zero `xfail` markers. Nothing else counts.

Three process rules keep the suite honest:

1. **Strict xfail.** A property that starts passing before its
   implementation PR fails CI, so a test can never be green by accident.
2. **Monotone burndown.** `tools/graph_acceptance_burndown.py --verify`
   fails if the number of `xfail` markers in the suite is higher than on
   `origin/main` (`origin/node-graph` until the shard merged). Nobody re-reds a property.
3. **Implementer ≠ author.** The lane that writes a property's test is a
   different lane from the one that makes it pass, and implementation
   pull requests never edit the suite. Ownership is in the last section.

Properties are named by group letter and number. Each carries the review
finding it closes (numbers refer to the 2026-09-01 architecture review) and
its owner.

## A. Identity and reuse

| Id | Property | Closes | Owner |
|---|---|---|---|
| A1 | **Determinism.** Two runs of the same graph over the same source bytes with the same kernels produce identical node keys and byte-identical artifacts, across process restarts and a reloaded store. Keys never depend on paths, hostnames, or clocks. | F2 | María writes, Max's session implements |
| A2 | **Memoization.** The second run of an unchanged graph executes zero kernels; the run manifest records a store hit for every node. | F2 | same |
| A3 | **Descendant-exact invalidation.** Changing one node's normative parameter re-executes exactly that node and its transitive descendants. Every ancestor and every sibling is a store hit. The test asserts the exact set of misses. | F2 (over-invalidation: 21 stores, 117 files on a `reason` edit) | same |
| A4 | **Inert-field invariance.** Changing a non-normative field (`description`, `citation`, a label) changes no node key. The schema marks every field normative or descriptive; the canonicalizer hashes only the normative projection. | F2, leg 2 §3.1 | same |
| A5 | **Code identity.** Changing a kernel's implementation hash (its source, or a pinned behavior-bearing dependency version) invalidates exactly the nodes bound to that kernel and their descendants. | F2 (leg 6: stacked checkpoint omits code) | same |
| A6 | **Input content identity.** Changing the bytes of a source input under the same name invalidates exactly its consumers. Renaming a source file without changing bytes invalidates nothing. | F2 | same |
| A7 | **Provenance is separate from reuse.** Adding a human decision, a release label, or run-request metadata to the run manifest changes no node key. | leg 3 identity triad; `docs/spec-engine.md:157-223` | same |

## B. Ownership and mutation

| Id | Property | Closes | Owner |
|---|---|---|---|
| B1 | **Ownership is total and exclusive.** Every non-source column has exactly one owning node. The compiler rejects a graph with two owners, and a graph that consumes a column nobody owns. | F5, leg 2 §3.3 | María / Max's session |
| B2 | **Executor enforces ownership.** A kernel that returns cells outside its declared owned positions is rejected; nothing it wrote reaches the population. Enforcement lives in the executor, and a kernel has no handle to the population. | F5, WIC incident | same |
| B3 | **Storage-preserving patch.** Patching owned positions preserves the incumbent column's dtype (nullable `boolean` stays nullable `boolean`; float bits including negative zero survive) and leaves every non-owned position byte-identical. This is the WIC guard, made structural. | leg 2 §3.3 | same |
| B4 | **Inputs are immutable.** A kernel receives read-only views; an in-place write raises inside the kernel and the node fails. | leg 1 finding 5 | same |
| B5 | **Null means absence.** A node declares each owned cell as *produced* or *absent*. A kernel writing a non-null value into an absent-declared cell is rejected. | `DESIGN.md:128-134` | same |
| B6 | **Entrants are declared.** An `EXPAND` node with `entrants=True` may return rows with null lineage; the executor requires the kernel to materialize every carried column for such a row (dtype-checked), records them as entrants rather than copies in the lineage receipt, and refuses null lineage on a node without the declaration. `entrants=True` with `mass='conserve'` is a compile error. An entrant needs a design anchor: it is admitted only while the weighted entity still carries `design` weights, and its admitted weight becomes that anchor; after any reweight the executor refuses entrant rows on that entity, because a derived weight has no design origin to record (ruled 2026-09-03, #847 gate round 3). | Dynamics: immigrant cohorts (microcosm-dynamics#412, #218) | Max's session; amendment 11 |
| B7 | **Entrant persons carry their stratum.** An entrant row on the person entity takes its stratum from `KernelResult.strata` (indexed by its new id); an entrant person absent from it, a label for a copied or incumbent person, or a label for an unknown id rejects the node. Entrant persons join incumbent or entrant groups through the materialized membership columns, and the mass ledger counts them from the node that admits them. | Dynamics: immigrant cohorts are persons (microcosm-dynamics#412, #218) | Max's session; amendment 14 |

## C. Seeds and factorization

| Id | Property | Closes | Owner |
|---|---|---|---|
| C1 | **Order invariance.** Permuting the declaration order of nodes, or the scheduler's packing of independent nodes into batches, changes no node key and no output byte. | F5 (`0347a009`) | María / Max's session |
| C2 | **Removal invariance.** Removing a node that nothing depends on, or adding a new leaf node, changes no other node's key or output. This is the `0347a009` replay: five targets removed, zero survivors re-modeled. | F5 | same |
| C3 | **Declared predecessors only.** A chained target's predictors are exactly its declared predecessors. The executor hands a kernel only its declared slices, so an undeclared read is impossible rather than merely detected. | F5, leg 3 §legibility | same |
| C4 | **Seed from identity.** A node's RNG seed is a pure function of its node key. Two nodes with identical declarations, inputs, and kernels in different graphs draw identical values. No positional RNG consumption exists anywhere in the shard (static check). | F4, `docs/spec-engine.md:254-282` | same |
| C5 | **Tolerance is declared.** A kernel claiming `tolerance_bound` numerics without a `Tolerance` is refused at registration, and a bitwise kernel may not carry one. The tolerance is recorded in every receipt, and a kernel reading a cell sees the declared tolerance of the node that produced it in `KernelContext.tolerances`: a structural version (`FILTER`, `EXPAND`, `REWEIGHT`) carries a column's tolerance through unchanged, so a bitwise carrier neither tightens nor erases a producer's bound, and a rewrite sees the incumbent producer's. Where more than one node wrote rows of a column in a version — a producer plus an `EXPAND` kernel that materialized entrant rows, or a claimant that took them over — the reader sees the loosest declared tolerance among those writers (componentwise maximum of `rtol`, `atol`, `ulps`; a bitwise writer contributes none), and a claimant's `KernelContext.tolerances` includes the coordinates it claims; a gate comparing against anything else says so in its evidence. | H2 (arm64/x86 one-ulp weights); microcosm-dynamics#412 | Max's session; amendment 13 |

## D. Weights and mass

| Id | Property | Closes | Owner |
|---|---|---|---|
| D1 | **Weight transitions are typed nodes.** `design → importance → calibrated` are the only legal transitions; the executor rejects a regression and rejects a transition declared on inherited (non-explicit) weights. | F9 (leg 1 finding 1) | María / Max's session |
| D2 | **Mass ledger.** Every population-changing node (select, concat, clone, reweight) emits a mass record with before/after totals and per-stratum mass. Mass is weighted person mass per stratum, within each declared partition (amendment 12). Under `conserve`, a stratum losing mass fails the node. An expansion that conserves its weight entity's mass while changing group composition changes person mass and must say so: `declared`, with a receipt stating the invariant it does hold (ruled 2026-09-02 on #844). `select` cannot drop mass silently. | F9 | same |
| D3 | **Cap anchored to design.** A calibration node's `max_weight_ratio` is asserted against the declared anchor across composed stages; a selection-then-refit chain that ships a record above `R × design` fails. | F9 (#493) | same |
| D4 | **Filters are binary.** A target filter containing NaN or a non-binary value is rejected at compile. | F9 | same |
| D5 | **Uncertainty travels.** A target's declared standard error reaches the calibration kernel's inputs; a kernel that ignores a declared `se` must say so in its capability record. | scoreboard row 5 (leg 1 finding 7) | same |
| D6 | **Mass is partitioned.** With `Graph.mass_partition` set, the ledger reports per stratum within each partition value, `conserve` holds within each partition, and a node that moves mass between partitions under `conserve` fails. Every `CREATE` node declares the partition column with a partition dtype, and no later node may own it (write or rewrite), or compilation fails: a partition value is fixed when the row is created, because a reassignment with the total unchanged is invisible to every mass policy. A row contributes mass only to the partitions it exists in. | Dynamics: person-period residency (microcosm-dynamics#412) | Max's session; amendment 12 |

## E. Store and resume

| Id | Property | Closes | Owner |
|---|---|---|---|
| E1 | **Content validation on load.** A stored artifact whose bytes were altered is rejected on load with `StoreCorrupt`; it is never used. | F3 | María / Max's session |
| E2 | **Verifier unavailability is fatal.** If the codec or dependency needed to load an artifact is unavailable, the executor raises `StoreUnavailable` and does not recompute. The 8/31 `ImportError` replay: the run stops before any kernel runs. | F3 | same |
| E3 | **Resume policy is real.** `require` refuses to execute any node without a store hit; `forbid` never reads the store; `auto` memoizes. All three are tested against the same graph. | F3 (`docs/spec-engine.md:454-460`) | same |
| E4 | **Atomic writes.** An interruption during an artifact write leaves no partial artifact visible; the next run treats the node as a miss. | leg 5 finding 8 | same |
| E5 | **Manifest completeness.** The run manifest lists every node key, hit or miss, kernel receipt, and seed; two runs of the same graph produce manifests that differ only in run-level fields. | F7 | same |

## F. Gates and release

| Id | Property | Closes | Owner |
|---|---|---|---|
| F1 | **A gate is a node.** Its verdict is an artifact keyed like any other; identical inputs hit the store; changed inputs re-evaluate. | F7, #611 | María |
| F2 | **Tier is derived.** A release node whose ancestry contains a failed gate cannot be certified; it is evidence-tier by construction. The certified loader rejects any manifest whose ancestry carries a failed gate or an evidence-tier node. | F1 (critical), #506 | María |
| F3 | **The one-field flip is impossible.** Mutating `tier` or `schema_version` in a serialized release manifest is detected, because both are derived from content-addressed ancestry and the manifest is keyed by its content. The review's reproduction is the regression test. | F1 (critical) | María |
| F4 | **Five outcomes, no accidental pass.** Gate outcomes are exactly `pass`, `fail`, `evidence_absent`, `not_applicable`, `unreached`. A kernel exception inside a gate becomes `fail` with the exception as evidence. | F7 | María |
| F5 | **Human decisions gate publication without entering keys.** A publication decision is a signed record with an owner, carried in the run manifest. The release node's owned `tier` derives from gate ancestry alone (so A7 holds: a decision changes no key); the executor reports the release's outcome as `unreached` when a required decision is absent, and the certified loader refuses such a manifest. A release is never certified by default. | F7 | María |

## G. Legibility and country neutrality

| Id | Property | Closes | Owner |
|---|---|---|---|
| G1 | **One-screen view.** `describe(node)` renders predecessors, parameters, seed derivation, owned cells, and kernel identity from the graph alone, under 40 lines, with no other file consulted. | F14 | Max's session |
| G2 | **The executor knows no country.** `microcosm-graph` imports no country package and contains no country string (static AST check). A UK graph and a US graph run through the same executor. | leg 5 finding 7 | Max's session |
| G3 | **Toy country in CI.** A synthetic country graph runs source → two chained QRF targets → calibrate → simulate (stub engine) → gate → release end-to-end in under 60 seconds on the fast lane, with zero restricted data. This is #378 step 2. | #378 | Max's session |

## V. Visuals (human review surface)

Every run of the executor can render itself. These are the artifacts María
reviews; they are generated from the run manifest and the graph, never
hand-drawn, so they stay true as the code moves.

| Id | Property | Closes | Owner |
|---|---|---|---|
| V1 | **Graph explorer.** `microcosm-graph explain <manifest>` renders one HTML page: the DAG with node keys, owned cells per node, store hit/miss per node, seed derivation, kernel identity, and the one-screen `describe()` for any node on click. Works on the toy country in CI and on a real run. | F14, G1 | Max's session builds; María reviews |
| V2 | **Acceptance burndown.** The same page (or its sibling) shows every property in this charter with its state (red/green), the PR that flipped it, and the four incident replays with their current verdicts. Published as an artifact on every PR into `node-graph`. | process | same |
| V3 | **Calibration view.** For a calibrate node: the target table with declared `se`, the weight-ratio distribution against the design anchor, and the mass ledger before/after, rendered from the node's artifacts. This is the existing calibration dashboard rehomed onto graph artifacts. | D3, D5 | same |
| V4 | **Incident replays, animated.** The four replays rendered as before/after diffs of node keys and cells, so a reader can see a removal changing zero survivor keys, or a dtype breach stopping at the node boundary. | narrative | same |

## H. Parity (migration acceptance)

| Id | Property | Closes | Owner |
|---|---|---|---|
| H1 | **Kernel parity.** Each wrapped legacy kernel (QRF fit and draw via `microcosm-fit`, calibrate via `microcosm-calibrate`, simulate via a `RulesEngine`) produces byte-identical output to the direct call on a pinned fixture and seed. A platform-bitwise kernel (amendment 16) is byte-identical within a platform: its fixture carries one pin for each platform whose bytes were recorded, bytes are asserted on each of those, and on any other platform the node key must differ from every pinned key (identity partitioning). `fit.qrf@1` pins only its authoring platform, macOS arm64 with Python 3.14: when quantile-forest 1.5.0 moved one of its twelve values, the Linux x86_64 bytes were removed rather than recorded again, so CI's Linux runners check identity partitioning for it. | #378 step 3 | Max's session |
| H2 | **UK spine parity.** The UK 26-stage spine expressed as a graph reproduces the current spine's `uk_frame_content_identity` on the fixture. Both sides run all 26 transforms from the fixture's raw tables in the test's own process, the graph through a CREATE kernel bound to the root transform, and nothing is pinned: the root transform's household weights differ by one ulp between machines (2026-09-02: two of 135 households on x86 versus this Mac), which the LCFS raking and every weight split then inherit. Stage order is derived from declared `consumes`; the hand-maintained `_STAGE_NAMES` tuple is deleted. | F12, F8 | María |
| H3 | **US post-transfer parity.** The stacked spine's derive → seed → simulate subgraph reproduces a pinned fixture output. | #378 step 3 | Max's session, later |

## The four incident replays

The candidate-26 incident is the acceptance fixture for the properties that
matter most. Each replay is a named test that reconstructs the incident's
shape on synthetic data:

1. **WIC dtype breach → B3.** A kernel returns a dense `bool` over a
   nullable `boolean` incumbent. The executor rejects the node.
2. **`0347a009` repack → C1 + C2.** Five leaf nodes are removed; every
   surviving node's key and output are unchanged.
3. **Engine-less environment → E2.** The codec for the engine manifest is
   unavailable; the run stops before recomputing anything.
4. **Evidence flip → F3.** The serialized release manifest's tier field is
   edited; the certified loader refuses it.

## Measured payoffs, once green

The suite proves properties. These are the numbers to publish alongside it,
so the payoff is measured rather than asserted:

- **Refit share on an unrelated edit.** On the US graph, an edit to a
  gap-fill `reason` string: store misses = 0. (Today: 21 stores, up to 117
  files.)
- **Verifier line count.** Lines of after-the-fact verification code
  deleted from `stacked_spine.py` as each invariant becomes structural.
  (Baseline: 9,546 of 13,931.)
- **Legibility.** Lines a reader must open to answer "what predicts
  `charitable_non_cash_donations`": today 424 across three files; target
  one `describe()` screen.
- **Cold-cache cutover cost.** Wall clock of the first full US run through
  the executor, receipted, so the number stops being an estimate.

## Interface freeze

`packages/microcosm-graph/src/microcosm/graph/decl.py` and `kernel.py`
define the contract both sides build against. Their canonical hash is
recorded in `docs/graph-interface.lock` at the start of parallel work.
Changing either file requires the owner's sign-off on the pull request and
re-recording the lock. Everything else moves freely.

Amendments to the contract are numbered below. Changes to the two frozen
interface files are re-locked; runtime-only amendments leave their existing
lock unchanged:

1. **Structural kernels return data; the executor does the structural
   work.** Only `CREATE` returns `KernelResult.frame`. `FILTER` returns the
   surviving-row mask as `KernelResult.keep`; `REWEIGHT` and declared weight
   transitions return `KernelResult.weights`. No other kernel holds a
   population (B2). Raised by the acceptance lane; adopted 2026-09-01.
2. **Kernel roles.** `Capabilities.role` is `compute`, `gate`, or
   `release`. A gate's receipt carries `outcome` from `GATE_OUTCOMES` (now
   an interface constant) and `evidence`; a release owns a `tier` derived
   from the gate verdicts in its ancestry.
3. **Shared exception types** in `errors.py`, with the repository's
   `Error` suffix: `NodeRejectedError`, `StoreCorruptError`,
   `StoreUnavailableError`, `StoreMissError`.
4. **Decisions and keys** (F5, above): decisions live in the manifest, not
   in any key.
5. **Row masks are typed at compile time.** Every column's dtype is declared
   by its owner, so `compile_graph` refuses a row mask whose declared dtype
   is not `bool` or `boolean` (`MASK_DTYPES`); nulls inside a nullable mask
   are a run-time rejection. Raised by the runtime lane for D4; adopted
   2026-09-01.
6. **A weight transition is a REWEIGHT node.** Changing weights changes the
   population every later node reads, so `Node.weights` is legal only on a
   `REWEIGHT` node with a `base`, a `REWEIGHT` node must declare its
   transition, and the node's mass policy equals the transition's.
   `calibrate.adam@1` is therefore a structural kernel. Raised by the
   release lane; adopted 2026-09-01.
7. **Gate exceptions are verdicts.** A kernel whose role is `gate` and which
   raises produces outcome `fail` with the exception as evidence, and the
   run continues; a compute or release kernel that raises still aborts the
   run. `certified` requires every ancestral gate to be `pass` or
   `not_applicable`.
8. **Rewrites are declared cells.** `Owned.rewrite=True` says a node
   replaces a column its version carries from its base: the kernel receives
   the incumbent under the same name, the base's declared dtype must match,
   and the node owns the column in its own version. A rewrite therefore
   needs a version with a base (an identity `FILTER` opens one). Raised by
   the UK lane, which had ten rewriting stages; adopted 2026-09-01.
9. **Expansion lineage is a result field.** `KernelResult.expand` maps, per
   entity, the ids a new version adds to the base ids they copy; the
   executor carries columns from source rows, records lineage in the
   receipt, and records mass. Raised by the UK lane for the three clone
   stages; adopted 2026-09-01.
10. **Strings are `string`.** The graph stores text as pandas `string`
    (python storage); a population entering the graph with `object`
    strings is normalized at `CREATE`. Parity fixtures compare identities
    after the same normalization on the legacy side, and say so.
11. **Entrants are declared.** `Node.entrants=True` (EXPAND only) lets a
    kernel add rows that copy no base row: their lineage is null, the
    kernel materializes every carried column for them, the executor
    records them as entrants, and the node's mass policy cannot be
    `conserve`. An entrant is admitted only while the weighted entity
    carries `design` weights (its admitted weight is its design anchor);
    after a reweight the executor refuses entrant rows on that entity,
    since a derived weight has no design origin to record. Raised by the
    dynamics program (immigrant cohorts through the scheduled-entries seam,
    microcosm-dynamics#412 / #218); Max ruled go 2026-09-02; adopted
    2026-09-02; the design-anchor rule was stated 2026-09-03.
12. **Mass is partitioned.** `Graph.mass_partition = (entity, column)`
    partitions mass accounting (per stratum within each partition value;
    `conserve` per partition). Every `CREATE` node declares the column
    with a dtype in `PARTITION_DTYPES`, and `compile_graph` refuses any
    later owner of it, rewrite or not: a partition value is fixed when
    the row is created (review finding, 2026-09-02). The field is
    normative: the executor folds it into every structural node's key, so
    structural keys move once when a graph adopts it. Raised by the
    dynamics program for person-period residency; adopted 2026-09-02.
13. **Tolerance is declared.** `Capabilities.tolerance: Tolerance | None`
    (`rtol`, `atol`, `ulps`) is required for `tolerance_bound` kernels and
    forbidden for bitwise ones; `KernelContext.tolerances` hands each
    reader the declared tolerance of every input cell's producer, resolved
    through structural carriers to the node that wrote the values (a
    rewrite sees the incumbent producer's; where several nodes wrote rows
    of one column — entrant materialization, claims — the loosest declared
    tolerance among them). The whole `Capabilities`
    projection, tolerance included, is part of a node's identity and is
    compared on every cache hit. Raised by the H2 parity finding (root
    weights differ by one ulp between arm64 and x86) and the dynamics
    review; adopted 2026-09-02.

14. **Entrant persons carry their stratum.** `KernelResult.strata` (EXPAND
    kernels on an `entrants=True` node only) names the stratum of every
    entrant person by its new id; the executor requires exactly the entrant
    persons there. Raised by the implementation of amendment 11, which
    found the frozen result had no channel for a new person's mandatory
    stratum and left person entrants fail-closed; adopted 2026-09-02.

15. **Names are dot-free.** `compile`-time declarations refuse an entity,
    column, or row-mask name containing `.`: receipts, keys, and gate
    evidence spell a coordinate `entity.column`, and a dot inside either
    part would let two coordinates collide. `EntitySchema` itself still
    permits dots; the graph does not. Raised by the #847 gate review;
    adopted 2026-09-03.

16. **Platform-bitwise numerics.** `Numeric.PLATFORM_BITWISE`: identical
    bytes on one platform (architecture and locked dependencies), with no
    bound on cross-platform movement; a tolerance is forbidden on it as on
    `bitwise`. Adopted when measuring `fit.qrf@1` showed that a one-ulp
    difference in the forest flips which donor a quantile draw lands on
    (45 of 6,000 cells moved by up to 7% between arm64 and x86_64 while the
    rest agreed to one ulp; `docs/graph-qrf-cross-platform.md`), so no
    per-cell `Tolerance` is true of it. The node key of a platform-bitwise
    kernel carries a platform fingerprint (architecture, OS, Python minor),
    so a shared store never serves another platform's output, and parity
    pins record the platform: H1 asserts bytes on the pinned platform and
    identity partitioning elsewhere; a cross-platform gate on such a kernel
    says so in its evidence. Raised by the #847 gate review; adopted
    2026-09-03.

17. **Numeric scope per input coordinate.** `KernelContext.numerics` maps
    each declared input coordinate to a `NumericScope`: the loosest
    `Numeric` class among its writers (`bitwise` < `platform_bitwise` <
    `tolerance_bound`), the loosest declared `Tolerance` among the
    bounded writers, and the platform fingerprint the contract holds on.
    A platform-bitwise writer never disappears into a bound: it sets
    `platform`, so a sole platform-bitwise writer reaches a gate as
    `platform_bitwise` rather than as `None`, and a bounded writer mixed
    with one yields a bound that holds on that platform only.
    `KernelContext.tolerances` stays as the projection of `numerics`. A
    gate that compares across platforms must consult the scope and refuse
    or evidence a platform-scoped input (amendment 16). Raised by the
    #847 gate review (round 3); adopted 2026-09-03.

18. **Receipts are deterministic.** `KernelResult.receipt` is never hashed
    into a node key, but the run manifest's key hashes every node receipt
    less the executor's run-level fields (`hit`, `wall_time`, and a release
    node's decision-derived `outcome`), so a receipt must be a deterministic
    function of the computation: gate outcomes and evidence belong there;
    timings, host names, and iteration diagnostics that vary between runs of
    one computation do not. Manifest schema 2 records this identity; a
    schema-1 manifest loads as legacy in full (its receipts unauthenticated,
    `hit` forced to false) and `load_certified` refuses it. Raised by the
    #847 gate review; adopted 2026-09-03.

19. **Typed opaque artifacts.** A build has byte dependencies that are not
    cells — a fitted forest, a transfer matrix, a prepared table another
    node reads whole. Until now the only channel was
    `KernelResult.artifacts`: undeclared bytes, invisible to the compiler,
    outside every key, and unreadable by any other node, so the real edge
    was carried out of band. `decl.py` gains `ArtifactType` (a nominal
    `name` and positive `schema_version`; the graph never parses the
    payload), `ArtifactOutput` (a named, typed subset of the bytes a kernel
    already returns) and `ArtifactInput` (a consumer-local alias naming a
    producer, its output, and the exact type), plus `Node.artifact_inputs`
    and `Node.artifact_outputs`. `kernel.py` gains `ArtifactValue` —
    immutable bytes with the artifact's store identity (derived from the
    producing node's key and the output name, not a hash of the payload;
    the store validates the bytes against their own recorded SHA-256 on
    load, as E1 requires), its producer's node key, and the producer's
    `NumericScope` — and
    `KernelContext.artifacts`, one value per declared alias. It rides
    before `tolerances`, so amendment 17's statement that `numerics` rides
    at the end of the context stays literally true; the acceptance suite's
    B2 field set gains it in its own commit. Undeclared diagnostic bytes
    remain legal and stay unaddressable.

    `compile_graph` resolves every edge and refuses an unknown producer, an
    undeclared output, a type the producer does not declare, and
    self-dependence; the producer becomes a predecessor, so an artifact
    cycle is refused by the same depth computation as a cell cycle and C3's
    "declared predecessors only" now covers bytes as well as columns. The
    executor loads each declared input from the store after checking the
    producer receipt's identity, hands over verified values, and folds the
    payload and its provenance into the input context digest, so B4's
    mutation check covers artifacts. A kernel that omits a declared output
    is rejected; a cached record that lacks one is a miss. Bytes carry
    their producer's numeric class across the edge and may not launder it:
    a `platform_bitwise` or `tolerance_bound` payload requires a consumer
    of the same class (amendments 16 and 17), because opaque bytes have no
    per-cell coordinates to scope. The typed contract is pinned in the
    cache record (its schema moves to 2 only for a node that declares
    artifacts) and in `NodeReceipt.typed_artifacts`; a run manifest
    carrying any typed edge serializes at schema 3 and authenticates every
    edge on load. F2 is held by two separate mechanisms. In a run, a byte
    edge joins the same predecessor set as a cell edge, so the executor's
    tier derivation walks it and a gate reachable only through bytes is in
    the release's `gate_ancestry`. On load, the manifest additionally
    refuses a release whose `gate_ancestry` omits a gate in its typed
    ancestry — which binds only on a manifest produced elsewhere, since a
    gate in this codebase cannot be an artifact producer (see the refusal
    below), and is there so a foreign manifest cannot claim otherwise.
    `keys.py` exposes `opaque_artifact_key` under the domain and formula the
    executor already used for undeclared opaque outputs, so typed and
    undeclared bytes share one derivation and the amendment introduces no
    second identity scheme. A given output does **not** keep its identity
    when a type is declared for it: `artifact_outputs` is normative, so the
    declaration moves the producing node's key and the output's identity
    moves with it, like any other normative declaration.

    One shape is refused rather than modelled: a **gate kernel may not
    declare a typed artifact output**. A gate whose kernel raises becomes a
    `fail` verdict and the run continues (amendment 7), so its synthesized
    result carries no artifacts, and a declared output would turn that
    verdict into an aborted run. Amendment 19 carries no regime for an
    output a node was unable to produce and for the consumers that are
    therefore unreachable; until one is adopted the executor refuses the
    declaration outright, so amendment 7 stays literally true for every
    legal node shape.

    **Node keys do not move.** Unlike amendments 11's `entrants` and 12's
    `mass_partition`, the two new fields are normative but elided from the
    canonical projection when empty, and a consumer's `typed_artifacts`
    term is added only when it declares an input — so a node that declares
    no artifacts projects, keys, and serializes exactly as it did before.
    Measured rather than asserted: the whole `microcosm-graph` acceptance
    suite is green with no re-pin, and every node key of six graphs is
    byte-identical when computed against `origin/main`'s sources and against
    this amendment's — `_toy.small_graph()` (5 nodes),
    `_toy.chained_graph()` (5), `_toy.chained_graph(leaves=("leaf_a",))`
    (6), `_toy.full_graph()` (9), `uk_spine_graph(load_country_spec("uk"))`
    (41) and `us_post_transfer_graph()` (8), 74 node keys in all. Keys move
    for a node that declares an artifact edge and, by A3, for every
    descendant of either end — the consumer's cell readers, and any
    structural node whose base version contains the producer or consumer,
    since its key binds every member's key. No graph on `main` declares an
    edge, so no key there moves.
    Raised by the US launch integration branch
    (`microcosm-us-launch-integration-20260909`), which extended both
    frozen files without an amendment; extracted and adopted 2026-09-11.
20. **Keyed draw streams.** `SeedSource.KEYED` and
    `microcosm.graph.randomness.keyed_uniform`: a keyed kernel's draws are a
    pure function of normative stream parameters — `("sha256-u53-v1",
    experiment_id, replicate, base_seed)` — and one stable coordinate per
    draw, conventionally `(person_id, process, period, draw_index)`, with a
    float coordinate's signed zero normalised to one identity, as the
    capabilities projection already does for tolerances. It
    reads and advances no generator, so a row's draw stops depending on how
    many rows were drawn before it: the invariance to packing that C1 and C2
    already gave a node's key and seed now reaches each individual draw, and
    an inserted or removed identity leaves every other row's value alone. C4
    is neither weakened nor edited — `randomness.py` consumes no RNG at all,
    positionally or otherwise, so its static check still holds over the
    whole shard. `microcosm-fit` carries the first consumer surface,
    `FittedRegimeGatedQRF.predict_from_uniforms`, which draws from
    caller-supplied per-row uniforms; pairing those with stable entity ids
    makes a batch's results invariant to recipient ordering and chunking.
    **`fit.qrf@1`'s existing outputs are unchanged.** `predict`, its RNG
    consumption order, and every value it draws are untouched; the new
    method is additive, and the kernel still declares `PARAM` or `EXECUTOR`,
    never `KEYED`. Its *implementation* identity moves all the same, because
    `QRFKernel.implementation_hash()` hashes `microcosm.fit.qrf`'s module
    bytes — so H1's `fit.qrf` pins are re-recorded on every pinned platform
    while `direct.csv` stays byte-identical on each, and that byte-identity
    is the evidence for the additivity claim rather than a restatement of
    it. Unlike amendments 11 and 13 this adds an enum member, not a
    normative field: no node's canonical projection gains a field, so the
    member itself moves no node key — every kernel keeps projecting the seed
    source it already declared. The `fit.qrf` keys move because the
    implementation hash moved, not because `KEYED` exists. One deliberate
    difference from the generator path, commented where it lives: the sign
    gate's inverse CDF compares strictly and closes its final bin at 1.0,
    so a uniform of exactly zero skips a zero-probability class instead of
    selecting it, and a CDF that sums to just under one can no longer
    silently select the first class. Raised by the US launch integration
    branch, which carried the code without an amendment; adopted 2026-09-11.


21. **Raw sources have an explicit byte codec.** A lookup, crosswalk or fitted
    input may be a file rather than a population. `SourceCodecRegistry`
    therefore has separate Frame and byte registration/loading methods under
    one codec-name namespace. Registering a name in both modes is refused;
    loading through the wrong mode raises `TypeError`. Existing Frame
    enumeration and mapping methods remain Frame-only, and byte codecs have
    their own equivalents. `get` resolves availability in either mode, so a
    missing codec or import dependency still raises fatal `StoreUnavailable`
    before execution instead of authorizing recomputation (E2).

    The built-in `raw-bytes-v1` reads one regular file into immutable bytes,
    bounded at 64 MiB. Its descriptor is opened without blocking and checked
    for regular-file type; directories, pipes, devices and oversized files
    are refused. The consuming kernel owns payload parsing and validation.
    This codec does not turn a lookup into a Frame or a source receipt into
    survey data. Existing executor source-content identity and post-run
    mutation checks still apply. Source declarations and canonical projections
    do not change. A future country import must ship its declared resource
    files with its first consumer; this generic codec supplies no country
    resources. Extracted from the US launch integration on 2026-09-12.

22. **Frame metadata survives the content store.** Frame format
    `microcosm-graph-frame-v2` persists the complete recursively frozen
    metadata alongside entity/link tables, schema, strata, typed weights and
    the Frame mass log. Tagged metadata preserves mapping order, tuples,
    frozensets, scalar kinds and binary float values, including signed zero
    and supported non-finite values. The metadata payload has a separately
    recorded SHA-256, checked on load; writing the same frame key with
    different metadata is corruption, including concurrent write collisions.

    A stored v1 Frame is `StoreUnavailable`, never a metadata-empty substitute
    or an automatic cache miss. Malformed metadata is `StoreCorrupt`.
    Non-finite JSON literals and overflowing JSON numbers are refused at the
    JSON decode boundary; supported non-finite *metadata floats* use tagged
    binary encodings and remain valid. This is a complete Frame persistence
    contract, not a new source authority or a release verdict. Extracted from
    the US launch integration on 2026-09-12.

23. **Unavailable artifacts have executor-owned outcomes.** This amendment
    supersedes amendment 19's interim refusal of gate kernels with declared
    typed outputs. Such a gate may now produce verified bytes normally. If
    the kernel raises, amendment 7 still applies: the executor records its
    failed verdict and exception evidence. It additionally records
    `microcosm.graph.execution.v1`, state `gate_exception`, with the exact
    declared artifact names that were not produced. No replacement bytes or
    successful computation are invented. An ordinary returned result that
    omits a declared output is still rejected.

    A node requiring an unavailable artifact is `unreached`; this propagates
    through causal predecessors, including version/base, cell and byte
    dependencies. Its kernel does not run and it has no columns, Frame,
    weights, opaque bytes or observable population. Its receipt names each
    direct blocker by node id and key. A failed gate's existing verdict
    columns remain available, so an independent branch or a reader of that
    verdict can still run. An unreached release remains evidence-tier and
    cannot certify a file.

    Execution status and cache status are independent. Exceptional node
    records use schema 3 and manifests containing them use schema 4. A valid
    cached exceptional record is a hit only with the same blocker provenance;
    strict required replay validates that provenance before any kernel runs.
    Missing cache records remain misses, unavailable codecs remain fatal,
    and corrupt, fabricated or inconsistent execution evidence is refused.
    Manifests validate unavailable typed inputs and blocker identities on
    load. Ordinary typed records/manifests retain their previous schemas.

    Only the executor may author the exact tagged execution schema. Kernel
    attempts to return it are rejected; older free-form `execution`
    diagnostics without that schema remain uninterpreted. The graph view
    displays exceptional execution outcomes separately from hit/miss state.
    No fields in `Node`, `KernelContext`, `KernelResult` or their canonical
    declarations change. Extracted from the US launch integration on
    2026-09-12.

24. **Population observers cannot change computation.** The private executor
    observer receives a detached snapshot of each admitted Population, on
    cold execution and restored cache hits, before the current node is
    persisted. Entity/link tables, object-cell leaves, pandas attributes and
    axis/category buffers, strata, schema/link records, weights, design
    anchors, owners, metadata and both mass ledgers are detached. The
    observer may retain or mutate its snapshot during later callbacks or
    after return without changing downstream inputs or stored outputs.
    Its exception still refuses the run. An unreached node has no snapshot;
    an absent observer allocates none.

    The snapshot is an observation seam for an integrating verifier, not a
    kernel capability, authority-bearing receipt or input to node identity.
    The implementation uses an in-memory round trip of its own pandas
    objects and explicit record reconstruction; it accepts no external
    pickle bytes and introduces no pickle cache format. One complete copy
    and a temporary serialization buffer are needed per callback, and
    retained snapshots retain memory. Larger data pilots must measure that
    cost before scaling. Extracted with the independently reviewed observer
    isolation repair on 2026-09-12.

25. **A caller may decline the observer snapshot.** `run_graph(...,
    _population_observer_detach=False)` passes the live admitted population
    to the private observer instead of the detached snapshot amendment 24
    describes. The flag is the caller's declaration that its observer will
    neither retain nor mutate what it is given; in this mode the executor no
    longer enforces the execution or persistence guarantee of amendment 24,
    and a mutating observer can leave the content store holding bytes the
    node key does not name, served to every later run sharing that store as
    a cache hit. The default is unchanged (detached); the flag is passed at
    run time only and enters no node key, receipt or cache record; an
    observer's exception still refuses the run. Runtime-only, the interface
    lock is unchanged. Adopted 2026-09-18 for the retention seal's verifier,
    which reads the live population and seals its content (#950, #951).

26. **A weight update that keeps its kind is declarable.**
    `WeightTransition` only ever moves a kind forward, so a stage that
    recomputes weights it already holds — a sampling normalization is the
    case this was extracted for — could not be declared at all, and the
    only way to express it was to misdeclare a transition.
    `WeightUpdate(entity, kind, reason, mass)` is that declaration and is
    deliberately narrower than a transition: the incumbent kind, the
    declared kind and the returned weights' kind must all be the same one;
    `mass` is `conserve` or `declared` (`WEIGHT_UPDATE_MASS_POLICIES`),
    because an update that neither changes kind nor bounds mass records
    nothing a reader could check it against; and `reason` is required,
    non-empty and normative.

    Positional replacement values are not self-describing: the same vector
    is correct against one row order and silently wrong against another.
    A kernel therefore binds its ordered entity axis with
    `microcosm.graph.weight_update.weight_update_receipt` under
    `receipt['weight_update']`, and the executor recomputes that binding
    from the incumbent axis it is about to apply the values to. This is
    checked on replay by construction rather than by a parallel rule: a
    cache hit reconstructs the `KernelResult` with its restored weights
    and receipt and re-applies the REWEIGHT to the current base, so it
    re-enters the same function. A count mismatch, a missing binding and a
    binding against a different axis are each a rejection.

    An update replaces weight *values* and does not re-anchor design
    ancestry. `Population.design_weights` is captured once, at `CREATE`
    (`Population.from_frame`), and afterwards only carried by stable entity
    id (`_carry_design_weights`), which `patch` passes on explicitly so the
    re-derive-from-the-frame default is never taken. A design-kind update
    therefore leaves every existing row's anchor where it was; a later
    `EXPAND`'s copied rows still inherit the anchor of the row they copy
    rather than that row's current value; and `max_weight_ratio` with
    `weight_anchor='design'` keeps the denominator it was written against —
    the error text has always said "original design weight". A row admitted
    with no ancestor is anchored on whatever design weight the `EXPAND`
    installs for it, because it has no earlier weight to be anchored on;
    that is the anchor definition applied to a row with no ancestry, not a
    mixture. Re-anchoring on a same-kind update would instead let an
    unrelated normalization silently widen every cap declared upstream of
    it by that normalization's factor, which is a non-local change to an
    already-declared contract. A stage that wants a cap against normalized
    weights states the ratio it means.

    The shared calibration kernel does **not** consume this yet:
    `calibrate.adam@1` emits no `receipt['weight_update']`
    (`packages/microcosm-calibrate/src/microcosm/calibrate/kernels.py`), so
    declaring a re-solve of an existing calibration as a `WeightUpdate`
    would be refused by the axis check as unverifiable, and its own guard
    still asks for a `WeightTransition` by name. Re-solving an existing
    calibration through the shared kernel is a **future consumer
    adaptation**, not a case this amendment already covers.

    `WeightUpdate.to_kind` is a property, not a field, so the two
    declarations have disjoint field sets (`{entity, to_kind, mass}` and
    `{entity, kind, reason, mass}`) and a `WeightUpdate` can never
    canonicalize, or serialize, to the same bytes as a
    `WeightTransition`. Declaration JSON discriminates on those names, and
    a transition's payload is byte-for-byte what it was before this
    amendment, so every declaration written earlier restores unchanged.
    Existing `to_kind` readers — the design-weight cap and the calibration
    view — keep working through the property; the view drops the arrow
    that would claim a kind moved. `Node` gains no field, so no existing
    node key moves. `decl.py` is re-locked. Raised by the source review of
    the UK full-build graph (#901, head `051fb972`), whose
    `uk.full.normalize` node is the first consumer; its UK graph stages
    and calibration science stay in that branch.

27. **The context carries the version's metadata, mass log and column
    order.** The executor projects each entity table in *declaration*
    order, so `KernelContext.tables` is not the population version's
    layout, and the version's `Frame` metadata and mass log were not
    reachable from a kernel at all. A kernel that has to hand a declared
    projection back to a legacy function as a `Frame` therefore could not
    reconstruct one without inventing the parts it could not see.
    `kernel.py` gains three read-only fields:

    - `frame_metadata` — the version's own metadata. The executor passes
      `Frame.metadata`, which `Frame` has already deeply frozen;
      `KernelContext` adds a read-only view over it and does **not** itself
      deep-freeze a mapping built some other way. (This is a deliberate
      difference from the UK branch, which imports
      `microcosm.frame.bundle._freeze_metadata` into the frozen interface:
      a frozen contract should not depend on another shard's private name.)
    - `frame_mass_log` — the `Frame` mass records the node's *key* binds,
      in order. An ordinary node's key binds its version's structural
      boundary (`population_input`) and the owners of the columns it
      declared (`input_artifacts`); it does not bind the other ordinary
      members of its version. Its log is therefore the version's
      **boundary** log, captured when the structural node was admitted, and
      a record another member appends afterwards is not visible to it. The
      alternative — the cumulative log the version carries at the moment the
      node runs — would be a kernel input no key binds: adding or
      re-parameterising an unrelated sibling would change what the node
      sees while its key, and so its cache entry, stayed put, and a hit
      would replay output computed against a different log. A structural
      node is given its base version's cumulative log instead, because its
      key does bind it: `keys.py` binds the base's frame identity *and*
      every ordinary member of that version through `members`, which
      `compile_graph` fills with `members.get(base, ())`. Boundaries are
      captured where the version is admitted, so cold execution and a
      restored cache hit record the same one. A node needing a stage's
      completed records therefore runs after that stage's structural
      boundary or reads its predecessor's evidence; incidental node order is
      not authority. The write side already existed
      (`receipt['frame_mass_log_append']`); only the read side was missing.
    - `frame_column_order` — entity to the version's own column order,
      restricted to the columns projected into `tables`. An entry that is
      not exactly an ordering of that table's columns is refused, so an
      order can neither hide a column the node was given nor name one it
      was not: a column *name* is itself information about the version, and
      B1's "nothing else is visible" covers names as well as values.

    All three are detached before a kernel sees them and are covered by
    B4's before/after mutation check. Detachment is not redundant with
    `Frame`'s freezing: a frozen dataclass still yields to
    `object.__setattr__`, so passing the version's own `_FrozenMapping`
    leaves and `MassChangeRecord`s by reference would make every kernel — and
    anything that retains a context past its own mutation check — a live
    handle on the population. The executor therefore hands out a deep copy
    of the metadata and rebuilt mass records (the rule `_observer_snapshot`
    already followed, now shared), and `_context_digest` binds the metadata
    through the frame format's own store codec, the mass records field by
    field, and the projected column order. Neither is a substitute for the
    other: the digest catches a kernel whose output stops being a function
    of its declared inputs, while detachment is what stops a retained view
    from rewriting the live version after that check has passed.

    The three ride after `artifacts` and before `tolerances`, so amendment
    17's statement that `numerics` rides at the end of the context stays
    literally true and amendment 19's that `artifacts` rides before the
    pair does too — the unit assertion of *adjacency* becomes the ordering
    amendment 19 actually claimed. The acceptance suite's B2 field set
    gains the three in its own commit, as amendment 19's did. Nothing here
    is normative: `Node` is untouched, no canonical projection changes, and
    no node key moves. The fields are rebuilt from a restored `Frame` on a
    cache hit exactly as they are from a computed one, which is what
    amendment 22's metadata-preserving Frame format makes possible.
    `kernel.py` is re-locked. Raised by the same source review as amendment
    26; the UK full-build graph's `context_frame` helper (#901, head
    `051fb972`) is the first consumer. The executor keeps live references in its
    boundary mass logs, so under amendment 25's opt-in
    (`_population_observer_detach=False`) a mutating observer can change
    what a later node sees as `frame_mass_log`; that lies inside the
    guarantees amendment 25 already withdraws and adds no new one.
    Renumbered from 26 on the rebase onto main (2026-09-25), because main had
    recorded the observer opt-in as amendment 25 in the meantime; amendment 26
    above was 25 in the same lane.

28. **Descriptions are empty or contain non-whitespace text.**
    `SourceRef.description` and `Node.description` keep the empty string as the
    explicit no-description sentinel and reject every nonempty value whose
    characters are all whitespace. This makes the declaration boundary enforce
    the text contract shared by presentation adapters instead of allowing a
    graph to compile and later produce a document that its consumer rejects.
    Descriptions remain descriptive: they stay outside `Node.normative()`, so
    this validation changes no graph computation key. `decl.py` is re-locked.
    Adopted during the Orrery export review in #888.

29. **A kernel's report of a changed identity is never a verdict.**
    Amendment 7 makes a raising gate a `fail` verdict, and the executor files
    that verdict under the node key, so every later run that derives the key
    is served it. Keys are derived from each kernel's `implementation_hash`
    before any node runs. A kernel whose identity can move during a run would
    therefore have its failure filed under the key of an identity it no
    longer has. `gates.battery@1` is that kernel. It binds its binding
    registry and the registry's source closure, and raises once either moved
    after the kernel was built. An edit to a binding while a build ran, or a
    closure file rewritten during a long build, stored `fail` under the
    unedited registry's key, and a later run with the correct registry on the
    same store was served that `fail` (#1125 review, finding 1).

    `errors.py` gains `KernelIdentityChangedError`, a `NodeRejectedError`. A
    kernel raises it when state its `implementation_hash` describes has moved
    since that hash was fixed. When any kernel's `run` raises it, whatever the
    kernel's role, the executor re-raises it. For a gate, that replaces
    amendment 7's verdict and F4's "becomes `fail`" in this one case: the run
    refuses, and nothing for the node is applied or stored. The nodes the run
    completed before the refusal keep their stored results, as after any
    refused run whose sources are unchanged (`_settle_failed_run`). Their keys
    still name what computed them, so the next run reuses them and computes
    the refused node afresh. Every other gate exception is still a `fail`
    verdict, filed and reused.

    The executor does not re-derive a kernel's hash after `run` to detect a
    move itself. Most gate identities in this codebase are source hashes that
    re-read module files on every call. A file rewritten under a running
    process does not change the code that process already imported, so a
    re-derived hash moves without the computation changing. Comparing against
    the keyed hash would then refuse a correct build at the first gate whose
    hashed files a save, checkout or pull touched after the keys were
    derived, however long before that gate ran. Only the
    kernel knows whether its identity is state that can move in memory. A
    kernel whose identity can move in process must therefore check it in `run`
    and raise `KernelIdentityChangedError`. `gates.battery@1` does so in three
    places:

    - before it evaluates;
    - before it returns;
    - when evaluation raises, chained to that exception.

    A closure file that can no longer be read or parsed counts as a change. A
    move that is undone before the kernel's next check is not seen.

    Runtime-only. `decl.py` and `kernel.py` are untouched and the interface
    lock is unchanged. Three implementation hashes move:

    - `gates.battery@1`, whose own source changed. A binding whose source
      closure reaches `microcosm.graph` also binds the edited executor and
      errors modules.
    - `export.prepare@1` and `transport.package@1`, whose hashes include the
      battery's source.

    Their node keys move, and so do their descendants'. No other kernel's
    hash reads a file this change edits. That was checked for the 41
    `implementation_hash` definitions in `packages/*/src` on 2026-10-07, and
    again for the 71 on main (`ecf87ee24`) on 2026-11-11. A `fail` filed by an
    earlier version under a stale identity therefore sits under a key that no
    run of this version derives, and is never served. Raised by the
    independent review of #1125 (finding 1, Subfleet job 20261007-081708);
    adopted with the fix in #1140.

30. **A caller may name the versions it retains.** `run_graph(...,
    retain_populations=...)` names the population versions the caller will
    read from the manifest. `None`, the default, keeps every version to the
    end of the run and attaches all of them, as before. Given a collection,
    the executor drops each version it does not name once its last reader
    has applied its result, before that reader is observed or written. A
    last reader that is not reached drops it at its turn in the run order.
    Ordinary members read a version as their incumbent and structural nodes
    as their base; nothing else does, so a version nothing reads goes with
    the node that made it. Only the named versions and their mass ledgers
    are attached, and `RunManifest.population` refuses any other with the
    error it gives a manifest restored from JSON. An unknown name, an
    ordinary member's id, a name that is not a string, a bare `str` or
    `bytes`, and anything that is not a collection are refused before any
    source is read. Each node reads the same population with or without the
    keyword, and it enters no node key, receipt, cache record or portable
    manifest field. Runtime-only, the interface lock is unchanged. Adopted
    2026-11-06 for the 15-clone UK spine (#931), which cannot hold every
    version it builds in 32 GiB.

31. **Kernel inputs are read-only views, not copies.** The executor used to
    deep-copy every table a kernel reads (`_freeze_frame`), so each node
    held a second full copy of its input columns beside the stored
    population before the kernel made its own working copy. Each table and
    the strata are now new pandas objects whose buffers are read-only views
    of the memory they are projected from: the population's own memory for
    a node that reads every row, and the single copy `.loc` makes of the
    selected rows for a node with a row mask. Kernels see the same columns,
    order, dtypes, index, values and `attrs`, so no node key or output
    moves. A column type with no known view (datetime, timedelta, period,
    none of which the store accepts as a graph column) and an index with no
    view (for example a `DatetimeIndex`) are copied and frozen; a table or
    strata with a strided column is viewed through the old deep copy (BLAS
    products such as `np.dot` can round differently when an operand's
    layout or alignment changes, and that copy keeps the old layout); a
    pandas subclass gets the old frozen copy, since it keeps its type and
    metadata only through its own methods; and a categorical column's
    categories are copied. A subclass and a `CategoricalIndex` still share
    their categories with the population, as before; the store accepts no
    categorical column, so only a direct caller of `_project_context` can
    hand one to a kernel.

    Two rules hold for every viewed column and every layout. A pandas write
    (`.loc`, `.iloc`, `.at`, column assignment, `update`,
    `clip(inplace=True)`, ...) lands only in the kernel's own table or
    strata: each shares its memory with a second, kept-alive object, so
    pandas copies a column before writing into it, and B4's before/after
    comparison refuses the write if it changed a value. An item write into
    an array a column hands out (`to_numpy()`, `.values`, `.array`,
    `np.asarray`, `np.put`, `np.copyto`, `+=`), into its `.base`, or after
    `setflags(write=True)` raises: each view's `.base` is a small object
    that exposes no array, so neither reaches the population's writable
    block, which holds columns the node never declared. In a copied column
    or index, `setflags(write=True)` on the array behind `.base` succeeds,
    and the write lands in the kernel's own copy. A validation kernel
    that raises this way stores a failed verdict, like any exception it
    raises. On the old copy the outcome depended on the column type: a
    pandas write into a nullable or string column or the strata raised, and
    an item write into a NumPy column's `.array` landed in the copy.

    `np.<ufunc>.at` writes even into a read-only array, and so do the
    in-place routines of `scipy.linalg.blas` and in-place operations on a
    `torch` tensor over the array. With shared memory these change the
    population, within the declared column. B4's comparison rejects that
    node before its result is applied or stored and the run stops: the
    store is unchanged, the failed run's in-memory population is not. The
    comparison hashes the memory each NumPy or masked column stores, so a
    bool byte that such a write sets to 2 counts as a change. Writes through
    private attributes (`_data`, `_ndarray`, `_mgr`, the view object's
    `_owner`), raw pointers and pyarrow `Buffer` memoryviews are not guarded
    and can reach undeclared columns; the pyarrow case predates this change.
    A kernel that keeps an array and writes into it with one of these while
    a later node runs is caught only if that later node reads the column. A
    table a kernel derives from its context without copying and keeps after
    the context is freed holds read-only memory nothing else refers to, so
    pandas writes into it raise; copy it first. No workspace code writes
    into a column with `ufunc.at`, and the shared-buffer source scan refuses
    one whose target the function did not create.

    Two costs remain. A context table holds one pandas block per column, so
    inserting into a shallow copy of a wide one gives pandas'
    `PerformanceWarning`, and row-wise operations on it are slower; a deep
    copy merges the blocks into the layout the old copy had, which is what
    the UK and US graph kernels make before calling their runtimes. That
    merge copies each block and then stacks the copies into one block per
    dtype, and `Frame()` copies the result again, so a UK stage's peak falls
    by less than the copy the context no longer holds: from projection to
    the kernel's `Frame`, on an invented table of 20 float64 and 2 int64
    columns, the peak goes from 3.45x the columns read to 2.86x, while what
    stays held goes from 2.20x to 1.11x. The UK kernels' own copies
    (`_minimal_frame`, `context_frame`) now copy each column once, straight
    into its place in the block layout that merge gives
    (`microcosm.frame.table_copies.copy_table`), and build the `Frame`
    with `Frame.adopt`, which keeps the copies without a second one; on the
    same table the peak is then 1.29x the columns read, and 1.09x stays
    held. The transport and US kernels' copies still merge. And a
    kernel that runs a BLAS product directly on input columns sees them at
    their offsets in the population's blocks rather than in a fresh copy,
    which on Apple's Accelerate can move the last bit of `np.dot`.
    Adopted 2026-11-25 for #1679 (the 15-clone UK spine holds about 6 GiB
    per copy); checking digests of every handed-out buffer before each
    node's result is applied, which would also catch the kept array, was
    declined for its cost of about one SHA-256 pass over the population per
    node.

32. **A store of the earlier format is converted, never computed again.**
    Store format `microcosm-graph-content-store-v2` keeps each payload file
    once per store, at `payloads/<sha256[:2]>/<sha256>`, and an object's
    folder, `objects/<key[:2]>/<key>/`, holds only its `meta.json`. The
    payload table in `meta.json` is unchanged: it still names each payload
    and records its SHA-256 and size, and every object that records a
    SHA-256 reads the one file of that name, so a column object and the
    frame it belongs to share their value and id files. `StoreCorrupt`
    names a damaged or missing payload's file under `payloads/`.

    An object of the earlier format, `microcosm-graph-content-store-v1`,
    which kept its payload files in its own folder, is `StoreUnavailable`
    with a message that names the format, the store root and the command
    `python -m microcosm.graph.store_convert <store root>`, as E2 and
    amendment 22 require of a format the store cannot read; it is never a
    cache miss. The command converts the store in place, while no run uses
    it, and `--to-v1` converts it back. It checks every payload's size and
    SHA-256 before it moves or copies the payload, changes no payload's
    bytes and no field of `meta.json` but `format`, and touches nothing
    outside `objects/`, `payloads/` and `tmp/`. Each move, copy and
    `meta.json` replacement is one `os.replace`, so a conversion that
    stopped finishes when it is run again.

    Convert each existing store once, right after this change merges, while
    no run uses it. A run refuses an object of the earlier format only when
    it reads one, so a run whose steps all have new keys finishes and
    leaves a store that holds both formats. Its earlier objects keep their
    own copies of their payload files until the store is converted, and the
    first later run that reads one of them stops there.

    A write publishes the payload files before the `meta.json` that names
    them. It keeps an existing payload file only when the same
    `ContentStore` instance wrote or checked that SHA-256; it writes any
    other over whatever bytes the file holds, so `resume="forbid"` and a
    run after an eviction still replace a damaged file. Eviction removes the
    object's folder and leaves its payload files, which other objects may
    name; nothing removes a payload file that no object names.

    A cache hit of a step that changes rows loads its frame first, which
    reads and checks the SHA-256 of each of the frame's files. Each of the
    step's column objects, its weights' included, names only files of that
    frame, so it is checked with `check_metadata`, its `meta.json` and its
    files' sizes, and hashed with `metadata` only when it names a payload
    the frame lacks. The weights come from the loaded frame when the weight
    column's `values.npy` holds the bytes of the frame's weights for that
    entity; otherwise the weight column is loaded.

    A source read with the `frame-store` codec is an object folder in its
    store, and its content key hashes that folder's `meta.json`, which names
    each payload by SHA-256 and size. Converting the store rewrites the
    `format` field of each `meta.json`, so the steps that read such a source
    get new keys and run again once. No graph in this repository reads a
    `frame-store` source. Adopted 2026-12-30 for issue #2455.

Adding a normative field with a default changes the canonical projection
of every node that carries it, so node keys moved with amendments 11 and
13's sibling field `entrants`; no released artifact pins a graph key yet.
Amendment 19 elides its two fields when they are empty instead, so keys
move only for the nodes that use them.

## Ownership

Max's ruling (2026-09-01): the agents build all of it. The "implementer ≠
author" rule is kept by lane, not by person: the acceptance suite is
written by one sol lane from this charter against the frozen interfaces,
and implementation lanes never edit the suite; a suite change is its own
pull request reviewed by the Fable main.

- **Max's session (Fable main; sol lanes for every bounded leg):** the
  shard core, the legacy-kernel wrappers, the toy country, the acceptance
  suite (as its own lane), the visuals, and both country migrations.
- **María:** human review of the visual and interactive artifacts (group
  V), starting with the calibration view (V3), plus UK domain review of H2
  (open: H2 landed on `main` in #836 and awaits that review).
- **Max:** the rulings in the review's "Decisions that are yours" as they
  come due, and the `node-graph → main` merge (done: #836, 2026-09-02).

Branch history: `node-graph` was cut from `origin/main` at `4c6cc58c`; work
landed as pull requests into `node-graph`, and `node-graph` merged into
`main` in #836 on 2026-09-02 once the suite had zero `xfail` markers and
H1–H3 were green. Amendments to this charter now land as pull requests
into `main`.
