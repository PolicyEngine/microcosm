# Donor evidence at publication

A build folder can reach publication without passing through spec assembly.
[Issue #2043](https://github.com/PolicyEngine/microcosm/issues/2043) identifies
a donor fill that a build may use for measurement only. A publication check
needs to catch that choice even when someone prepares the folder by hand.

## What the consumer checks today

Both preflight and upload call `prepare_build_folder_release`. It checks the
release contract, identity, dataset role and artifact bytes before it checks
the donor receipt. It repeats the check on retries and on builds with recorded
`build_checks`. The earlier `publication_refusal` helper alone cannot cover
these paths.

The repository selects mandatory release IDs in
`TRANSPORT_DONOR_EVIDENCE_RELEASES`. The set starts empty. A folder that
omits both records can still pass this check, including a Belgian build that
used a transport graph. A folder that supplies either record must supply both
and satisfy the protocol. An enabled release cannot opt out through a local
flag or an empty list of selected profiles.

The consumer compares the two manifests, verifies the dataset binding and
recomputes each profile digest. It never opens the graph. Matching claims
cannot establish that the build ran the named graph or listed every profile.
The producer must establish those facts before activation.

## Version 1 records

The release manifest carries `transport_donor_evidence`. The build manifest
carries `transport_donor_provenance`, containing just `graph_sha256` and
`profiles`. The graph digest and profile receipts must agree by node ID. If
the build manifest also copies the full receipt, that copy must match the
release manifest.

| Release receipt field | Required value |
| --- | --- |
| `schema_version`, `check_version` | Integer `1` for each |
| `result` | `pass` |
| `release`, `build` | The identities in both manifests |
| `dataset` | The verified `path` and `sha256` of the sole dataset, matching the build's `filename` and `sha256` |
| `graph_sha256` | Lowercase SHA-256 of the graph bytes the producer used |
| `profiles` | A nonempty list of receipts with distinct `node_id` values |

Each profile receipt adds `node_id` and `document_sha256` to the five fields
of a donor profile document. The document contains `format`, `profile`,
`version`, `donor_sha256` and `choices`. Hash the UTF-8 bytes of
`DonorProfile.canonical_text`. This uses sorted JSON keys, no separating
whitespace, `ensure_ascii=False` and `allow_nan=False`. Exclude the two
receipt fields from that hash. Keep the graph, local paths and population
rows out of the receipt.

The consumer accepts `microcosm.donor-profile/1` for
`populace-us-cps-asec` versions 1 through 3. Each version requires all its
choice fields and rejects unknown ones. For version 3,
`zero_rent_in_rented_tenure` permits only `keep_zero` at publication.
[The producer change](https://github.com/PolicyEngine/microcosm/pull/2039)
treats `draw_from_paying_renters` as measurement only. The Frame reader
can decode that choice. The data wheel enforces its narrower publication
policy without importing Frame or Build.

## Conditions for activation

1. Verify the bytes of `graph.json` against `produced.graph` in
   `build-status.json`. Bind the graph and every CREATE node's selected
   profile to the verified export. Refuse an incomplete inventory. Emit both
   records through the assembly path. Test a synthetic export through
   assembly and preflight without injecting receipts.
2. Compare the producer's measurement-only choices directly with
   `MEASUREMENT_ONLY_DONOR_FILLS` in a build-side test. The current reader
   comparison checks supported values after filtering by the consumer's own
   list. It cannot detect a change in the producer's exclusion list. Review
   any changed transport kernel identities when the policy changes.
3. Cover promotion separately. `promote_build` reads published manifests
   and skips local folder preparation. Validate the published evidence
   against the downloaded artifacts before making a build current. Test
   refusal before emitter handover. Drain or revalidate requests already
   queued under the old contract before enabling a release ID.
4. Inventory every writer and decide how to handle legacy builds. Exercise
   hand-built folders, layout rewrites, previously checked folders and retries.
   Keep US and UK graphless fixtures and the separate Belgian legacy fixture.
   Add a graph-bearing Belgian case through the real producer.
5. Enable an ID only after those checks pass. Keep historical reads working.

## Transition for existing releases

Belgium's spec names a transport graph. The graphless Belgian fixture in
`test_support/microcosm_data/release.py` covers a separate writer. Before
requiring evidence for Belgian releases, either register a new identity for
future transport builds or review a repository-owned list of legacy builds
pinned to their exact identities and dataset digests. Decide which of those
builds can still publish or become current. A folder's own date, graph flag
or missing receipt cannot select an exemption.

Version 1 covers direct calibration builds. Rewriting a layout cannot transfer
a receipt to a new release or build. A derivative needs a separate contract
that verifies its parent, identifies the transformation and binds the result
to the child's dataset and identity. The US enrichment, annual projection and
compatibility recertification paths supply no general adapter for transport.
