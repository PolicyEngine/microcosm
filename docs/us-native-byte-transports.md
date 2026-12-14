# US native build: the byte-transport ceilings, and the one argument their new shapes follow

The [transport lane](us-native-scale-transport.md) turned the preparation
receipt and the allocation payload into segmented streams and, in its §2e,
reported the receipt ceiling gone. The [row-count lane](us-native-row-ceilings.md)
then measured three byte transports that still refused below one tenth of the
source (its §5b, §5c) and asked whether one lane or several should lift them.
The retention lane's report §8 found a fourth, in no census, refusing every
run above about 1/24: a 1 MiB canonical-JSON cap on the selected-ACS-`SERIALNO`
list. Its 1/10 and 1/15 runs both stopped there, 573 and 605 CPU-s in, behind
three catch-alls that discarded the cause.

This note is the byte family's argument. Max decided (2026-09-17) that
ceilings of one kind are lifted as one change with one argument, not one build
at a time. The row-count family has its rule; byte transports need their own,
because several of them are canonical-JSON documents whose shared encoder
refuses any limit above 64 MiB before encoding a byte, and because a whole
roster's honest transport is not a larger number but a segmented stream that
keeps every byte, digest and key unchanged.

Every line number is at `9af56aa8a`, the head the 1/15 run measured, unless
it names another.

## 1. The rule

> **A byte bound on the nineteen-node, forty-five-node or age path moves only
> if a full-source native build meets it. What moves depends on what stands
> behind the bound, read from the code:**
>
> - **A whole-roster canonical document** — one record per row of a roster the
>   selection grows — **keeps its 64 MiB accumulation ceiling and becomes a
>   segmented stream under one explicit total of 64 accumulations.** The
>   transport lane's shape, reused: the same tokens in the same order, closed
>   into segments before one would pass the ceiling, joined once. Its bytes,
>   digests and keys do not move.
> - **A consumer that re-checks issued bytes takes its producer's total.**
> - **A single body that exists whole before its bound** — a numpy buffer, not a
>   token stream — **takes a resource ceiling: four times the measured
>   full-source bytes, rounded up to the next power of two.** There is nothing
>   to segment, so the row-count family's headroom applies, in the units a byte
>   ceiling is written in.
> - **A bound that protects an encoder width, an upstream file's real size, a
>   fixed-width field or a scalar does not move.**

Four clauses, each load-bearing.

**"only if a full-source build meets it."** Most of the 297 bounds the census
read do not bind and never will: they cap fixed-shape receipts, headers,
descriptors, tokens, and files this build does not produce. A rule that raised
everything uniformly would weaken real checks for nothing. This one leaves them
alone by construction, and §7 says why each class must stay.

**"keeps its 64 MiB accumulation ceiling."** The number every one of these
transports shares is not a ceiling on a document; it is the largest allocation
the encoder will hold at once. `graph_survey_population._bounded_json`
(`:270-289`) opens with `_require(type(limit) is int and 0 < limit <= 64 *
1024**2, "TRANSPORT_LIMIT")` and appends one token at a time into a single
`bytearray`. That limit is **not touched**, deliberately. Raising it would
loosen every single-document cap in the runtime at once, would move the peak
encoder allocation with it, and would still leave a full-source preparation
receipt (1.25 GB) or origin budget (1.18 GB) refused — one number cannot admit
them. The segmented sibling `_segmented_json` (`:315-341`) is bounded by the
same 64 MiB *per segment*, through `_canonical_pieces` (`:292-312`), so the
encoder's width is the one thing that holds everything else together.

**"64 accumulations."** The total is the transport lane's `MAX_ROSTER_BYTES =
64 * MAX_SEGMENT_BYTES` = 4 GiB, kept as one law across every transport this
change moves rather than re-derived per document. It is 3.9× a full-source
preparation receipt at the replicated artifact's id widths (that lane's
measurement) and 3.4× at maximal seven-digit widths (this lane's), 3.6× a
full-source origin budget, 8.5× the allocation payload, 11× the coverage body
charge, 17× the numeric bounds. The smallest headroom is the largest document's,
and `test_us_native_row_ceilings.py` asserts it stays above 3× for every entry
of its `SEGMENTED` table.

**"four times … the next power of two."** One bound on the paths fronts a body
that exists whole before the check: the survey-age count artifact, a `(rows,
19)` int64 matrix written with `values.tobytes()`. A segment buys nothing
there, so it takes the row family's multiple in bytes. A full-source artifact
is 482,562,866 bytes; four times that, rounded up to a power of two, is 2 GiB.

The rule is not only written here. `test_us_native_row_ceilings.py` carries the
byte family beside the row family: the `SEGMENTED` table (accumulation
unchanged, total 64×, full-source bytes under it with headroom), the consumer
identities, the one resource ceiling, the encoder width that must not move,
and the three row counts this change lifted on the child lane under the row
rule.

## 2. The counts and the measurements

The counts are the row-count lane's, from the catalogues inside the recovered
1/1000 preparation artifact, which are counts of the whole upstream files and
therefore full-source counts:

| quantity | full source | at 1/10 | at 1/15 |
|---|---:|---:|---:|
| ACS households (selectable) | 1,531,614 | 153,161 | 102,107 |
| ACS persons | 3,422,888 | 342,288 | 228,192 |
| ASEC households | 55,762 | 5,576 | 3,717 |
| ASEC persons | 142,125 | 14,212 | 9,475 |
| stacked households (= selected = groups) | 1,587,376 | 158,737 | 105,825 |
| stacked persons | 3,565,013 | 356,501 | 237,667 |
| clone households | 3,174,752 | 317,475 | 211,650 |
| clone persons | 7,130,026 | 713,002 | 475,335 |

The bytes are measured through **each module's own encoder**, on invented rows
at full-source id widths, as a difference between two row counts so fixed
preambles cancel (`experiments/native-byte-transports/byte_census_measure.py`
and its receipt `byte-census-measurements.json`; the census agents' own
scripts for the rest). The two ACS documents are measured over the **whole
captured public ACS PUMS archive**, not sampled: every one of the 3,422,888
person records and 1,631,969 household records went through the coverage
module's charge and line encoders.

| document | per row | full source | 1/10 | under (base) | binds at |
|---|---:|---:|---:|---|---|
| ACS coverage body charge, `6*len(raw)+1024` | 5,240 B/person | 17,937,823,406 | 1,793,782,341 | 64 MiB | **12,911 persons, 0.38%** |
| ACS coverage body (NDJSON) | 90.26 B/person | 308,941,698 | 30,894,170 | 64 MiB | 743,525 persons, 21.7% |
| ACS selected `SERIALNO` list | 16 B/household | 24,505,825 | 2,450,583 | 1 MiB | **65,535 households, 4.28%** |
| ACS issuance receipt (embeds the list) | 16 B/household | 24,508,342 | 2,453,094 | 2 MiB | ~130,900 households, 8.5% |
| ACS `raw_person_keys_sha256` preimage | 20 B/person | 68,461,900 | 6,846,190 | 64 MiB | 3,355,443 persons, 98% |
| preparation receipt | 788.6 B/household | 1,251,912,520 | 126,660,764 | 64 MiB (consumer) | **96,839 households, 6.10%** |
| allocation payload | 309 B/household | 490,164,612 | 51,879,119 | 64 MiB/segment | already segmented |
| origin budget | 742 B/group | 1,177,832,992 | 117,782,854 | 64 MiB | **90,443 households, 5.7%** |
| numeric bounds | 76 B/clone row | 241,233,530 | 24,123,261 | 64 MiB | 883,185 clone rows, 27.8% |
| numeric `MAX_ROWS` | — | 3,174,752 rows | 317,475 | 524,288 rows | **16.5% of the clone** |
| age count artifact | 152 B/clone household | 482,562,866 | 48,256,747 | 64 MiB | 441,074 rows, 13.9% |
| predictor projection `origins` | 24 B/person | 85,702,912 | 8,570,284 | 64 MiB | 2,791,550 persons, 78% |
| child draw document | 273 B/eligible child | ≤ 973,248,549 | — | 64 MiB | 245,820 children |
| child `MAX_ORIGINALS`, `MAX_RECIPIENT_ROWS` | — | 3,565,013 persons | 356,501 | 600,000 rows | 16.8% |
| fit `MAX_RECIPIENTS` | — | 3,565,013 persons | 356,501 | 1,048,576 rows | 29.4% |

The row-count lane's §5b quoted 5,197 B and 12,911 persons for the charge from
200,000 sampled records and 764 B per origin group from a one-record encode;
the whole-archive and full-width figures here are within 1% and 3% of them and
change no verdict. The eligible-child count is not in any recovered artifact;
the child draw row is bounded above by every stacked person, which is the
number the tests use.

## 3. What refused, in the order it bound

At the base branch's values (`origin/native-row-ceilings`, `0319b1c73`), the
byte bounds a native build met, ordered by the fraction at which each refused:

| # | bound | refusal | admits | share of source |
|---|---|---|---:|---:|
| 1 | `acs_person_coverage_authentication.MAX_BODY_BYTES`, as the pre-allocation charge | `SELECTED_BODY_BUDGET` | 12,911 persons | **0.38%** |
| 2 | `min(MAX_EVIDENCE_BYTES, ACS_HU_RECEIPT_MAX_BYTES)` on the selected `SERIALNO` list | `CANONICAL_SIZE` | 65,535 households | **4.28%** |
| 3 | `survey_origin_budget.MAX_PAYLOAD_BYTES` | `TRANSPORT_LIMIT` | 90,443 households | **5.7%** |
| 4 | `graph_survey_population.PREPARATION_MAX_BYTES`, the consumer of the lifted receipt | `PREPARATION_BYTES` | 96,839 households | **6.10%** |
| 5 | `acs_native_coverage_binding.MAX_EVIDENCE_BYTES` on the issuance receipt | `CANONICAL_SIZE` | ~130,900 households | 8.5% |
| 6 | `graph_survey_age_artifact.MAX_BYTES` | `LIMIT` | 441,074 clone rows | 13.9% |
| 7 | `graph_survey_calibration.MAX_ROWS` | `ROW_COUNT` | 524,288 clone rows | 16.5% |
| 8 | `current_child_property_income_source.MAX_ROWS` on the recipient axis; `graph_child_property_income.MAX_ORIGINALS` | `RECIPIENT_AXIS`, `ORIGINAL_RECIPIENT_ROSTER` | 600,000 persons | 16.8% |
| 9 | `acs_person_coverage_authentication.MAX_BODY_BYTES`, as the body | `BODY_SIZE` | 743,525 persons | 21.7% |
| 10 | `graph_survey_calibration.MAX_BYTES` | `TRANSPORT_LIMIT` | 883,185 clone rows | 27.8% |
| 11 | `graph_joint_empirical.MAX_RECIPIENTS` | `RECIPIENT_COUNT` | 1,048,576 persons | 29.4% |
| 12 | `graph_child_property_income.MAX_ARTIFACT_BYTES` on the draw | `GRAPH_ARTIFACT_SIZE` | 245,820 children | ~37% of an 18.5% share |
| 13 | `survey_population_preparation.MAX_PAYLOAD_BYTES` on the predictor projection | `TRANSPORT_LIMIT` | 2,791,550 persons | 78% |
| 14 | `acs_person_coverage_authentication.MAX_BODY_BYTES`, as the key-pair digest's cap | `CANONICAL_SIZE` | 3,355,443 persons | 98% |
| 15 | `graph_joint_empirical.MAX_DRAW_BYTES`, the draw's consumer | `DRAW_BYTES` | as #12 | as #12 |

Rows 1, 2 and 5 are three ceilings in the first 9% of the source, on the one
path every run takes, and none was in the transport lane's census. Row 1 is
why the row lane called lifting `MAX_SELECTED_ROWS` "necessary and not
sufficient"; row 2 is why the retention lane's 1/15 could not start. **They
are lifted first, in their own commit (`d12f05a19`), because they gate any run
above the 1/1000 pilot.** Rows 3–15 follow in the commits after it. Rows 7, 8
and 11 are row counts wearing byte names or sitting beside byte transports on
the same roster; they take the row-count lane's rule (four times the
full-source count, next whole million) and are listed here because a lane that
lifted the byte caps around them and left them would have moved the refusal,
not removed it.

Reachability is from the code, not the module list. The forty-five-node pilot
ran with `household_roles=False` and `person_status=False`
(`_recovered/pilot-runs/native45-v5/run/test_native_completion45.py:405-408`),
so the roles projection (`graph_current_survey_household_roles.MAX_ARTIFACT_BYTES`,
64 MiB, 103,244 persons at 650 B each) and the person-status projection are
reachable only from the 49/51-node variants and are **not moved** (§8). The
origin budget, the numeric bounds and the age artifact execute in
`survey_age_calibration`, not in either graph; the row lane's brief named the
budget explicitly, so that path is in scope.

## 4. The three shapes, applied

### 4a. The ACS coverage owner, first

`acs_person_coverage_authentication` gained `MAX_ROSTER_BYTES = 64 *
MAX_BODY_BYTES` (`:47`) and three ways to materialise the one canonical stream
its `_json_chunks` (`:132-149`) yields, each charging the exact escaped size
before a token is allocated and each token again as produced:

| function | shape | used for |
|---|---|---|
| `_json(value, cap)` | whole bytes, one accumulation | every fixed-shape document, unchanged |
| `_json_sha256(value, cap)` | a digest, no accumulation | `raw_person_keys_sha256` in the binding (`acs_native_coverage_binding.py:656-659`), 68 MB at full source |
| `_json_roster(value, segment=MAX_BODY_BYTES, maximum=MAX_ROSTER_BYTES)` | segments of at most one accumulation, joined once | the issuance receipt (`:724`), which embeds the selected-key list |
| `_json_size(value, cap)` | the count alone | the selected-key list's pre-check (`:578`), sized before any capture or producer work without encoding a byte |

The **body** (`load_authenticated_acs_person_coverage`, `:757-772`) is one
NDJSON line per selected person, accumulated in segments no larger than
`MAX_BODY_BYTES` and joined once, because `AuthenticatedACSPersonCoverage`'s
payload is one byte string; `BODY_SIZE` keeps its code on the condition a
segmented stream can still reach (one line larger than one accumulation), and
the total refuses `BODY_LIMIT`.

The **charge** (`_inventory`, `:469-480`) was the tightest ceiling on the whole
path and is the one place the *formula* changed, not only the ceiling. It
charged `6 * len(raw) + 1024` per selected record — six times the raw CSV
record plus a kilobyte, against 64 MiB — for a body line that costs 90 bytes.
It now charges `_body_row_bound(cells, member, ordinal)` (`:191-213`): the
exact ASCII-JSON length of the cells the line will carry plus the member name
and ordinal, plus `_STATE_BYTES` for the two derived states (bounded by the
longest state string, 24 characters), plus the newline. That is an upper bound
on the line the body will hold, measured at 113 bytes per person against the
90.26 the archive needs, checked against `MAX_ROSTER_BYTES` — the body's own
total. `test_body_row_bound_covers_every_body_line` proves the bound covers
every line the reader emits.

`acs_native_coverage_binding` sizes the selected-key list under
`coverage.MAX_ROSTER_BYTES` (`:578`) instead of `min(MAX_EVIDENCE_BYTES,
housing.ACS_HU_RECEIPT_MAX_BYTES)`; `MAX_EVIDENCE_BYTES` stays, at 2 MiB, for
the one fixed-shape document still encoded under it (`_frame_sha256`'s frame
details). `ACS_HU_RECEIPT_MAX_BYTES` (1 MiB) stays in the housing source for
its own receipts, which are fixed-shape on this path.

### 4b. The whole-roster documents

Each takes `_segmented_json` (or the module's own equivalent) with its
accumulation ceiling unchanged as the segment and a new `MAX_ROSTER_BYTES =
64 × segment` as the total:

| document | module | segment (unchanged) | total (new) | refusal kept | narrowed to |
|---|---|---|---|---|---|
| preparation receipt, consumer side | `graph_survey_population` | `PREPARATION_MAX_BYTES` | `PREPARATION_ROSTER_BYTES` (`:76`) | `PREPARATION_BYTES` at `:398`, `:670` | the producer's own total |
| origin budget | `survey_origin_budget` | `MAX_PAYLOAD_BYTES` | `MAX_ROSTER_BYTES` (`:63`) | `TRANSPORT_LIMIT` | one piece larger than one accumulation; `TRANSPORT_ROSTER_LIMIT` on the total |
| `selection_sha256` | `survey_origin_budget` | — | streamed by `graph._json_sha256` (`:605`) | — | a digest has no accumulation |
| `checked_view` comparison | `survey_origin_budget` | — | streamed by `graph._json_matches` (`:935`) | `FINAL_BUDGET_VIEW_DOCUMENT` | a consumer no longer holds a second encoding of a 1 GB document |
| `household_ids`, `group_indices` | `survey_origin_budget` | — | streamed element by element (`append_list`, `:637-646`) | — | no single piece approaches the accumulation |
| numeric bounds | `graph_survey_budget`, `graph_survey_calibration` | `MAX_BYTES` | `MAX_ROSTER_BYTES` (`calibration:52`) | `TRANSPORT_LIMIT`, `NUMERIC_LIMIT`, `PAYLOAD` | as above; `MAX_ROWS` becomes the total `// 128` |
| predictor projection | `current_survey_predictors` | `source.MAX_PAYLOAD_BYTES` | `source.MAX_ROSTER_BYTES` (`:512-524`) | `TRANSPORT_LIMIT` | one token larger than one accumulation |
| child draw and artifacts | `graph_child_property_income` | `MAX_ARTIFACT_BYTES` | `MAX_ROSTER_BYTES` (`:86`) | `GRAPH_ARTIFACT_SIZE` | one token larger than one accumulation; `GRAPH_ARTIFACT_LIMIT` on the total |
| child draw, consumer side | `microcosm.fit.graph_joint_empirical` | — | `MAX_DRAW_BYTES = 64 × 64 MiB` (`:48`) | `DRAW_BYTES` | the producer's total |

**Every refusal that existed still fires with the same code.** What narrows is
the condition, and this note says so rather than leaving it to be found: a
per-accumulation code (`TRANSPORT_LIMIT`, `CANONICAL_SIZE`, `BODY_SIZE`,
`GRAPH_ARTIFACT_SIZE`) used to fire when the whole document passed 64 MiB;
under a segmented stream a segment closes instead, so it now fires on the
condition a segmented stream can still reach — one token larger than one
accumulation — and a new total code (`TRANSPORT_ROSTER_LIMIT`, `BODY_LIMIT`,
`GRAPH_ARTIFACT_LIMIT`, `CANONICAL_SIZE` above the maximum) fires above the
total. Every moved bound has a test that drives both at a patched-down value
and shows acceptance at a full-source-sized count without allocating one
(§6).

### 4c. The resource ceiling

`graph_survey_age_artifact.MAX_BYTES` (`:38`) goes from 64 MiB to 2 GiB. The
artifact is `MAGIC + header + values.tobytes()`, an int64 `(rows, 19)` matrix
that exists whole before `_shape` (`:59-64`) or `decode_survey_age_counts`
(`:103-105`) sees it. Nothing streams and nothing could; the ceiling is what a
process will spend on it. `MAX_PEOPLE` (10,000,000) is unchanged and, at
`_shape`'s `rows <= people <= MAX_PEOPLE`, is now the tighter of the two for a
count artifact, which is what the row lane's §5 already established.

### 4d. The row counts beside them

Three ceilings on the child-property lane count the same roster the byte caps
around them transport — every stacked person of the selection — and would have
become the first refusal there once the caps moved. They take the row-count
lane's rule, and are in its `MOVED` table:

| constant | was | now | counts |
|---|---:|---:|---|
| `graph_child_property_income.MAX_ORIGINALS` | 600,000 | 15,000,000 | original recipients = stacked persons |
| `current_child_property_income_source.MAX_RECIPIENT_ROWS` (new; `MAX_ROWS` stays for the ASEC source's own rows) | 600,000 | 15,000,000 | the recipient axis = stacked persons |
| `microcosm.fit.graph_joint_empirical.MAX_RECIPIENTS` | 1,048,576 | 15,000,000 | the recipient support table = stacked persons |

`graph_survey_calibration.MAX_ROWS` keeps the `// 128` form the allocation
pre-check uses (`graph_survey_population.py:69-74`) over the new total:
33,554,432, against 3,174,752 clone rows.

## 5. The catch-alls carry their cause

The retention lane recovered `CANONICAL_SIZE` through a `sys.monitoring` RAISE
observer because three nested `raise ... from None` sites hid it and four ACS
modules are producer-pinned and could not be instrumented. Every catch-all on
the path now chains the exception it caught — the code in the message stays
static, and the traceback names what refused:

| module | codes |
|---|---|
| `survey_population_preparation` | `PREPARATION_ISSUANCE_REFUSED`, `REQUEST_REFUSED`, `PREPARATION_VERIFICATION_REFUSED` (both sites) |
| `acs_native_coverage_binding` | `NATIVE_ISSUANCE_REFUSED`, `NATIVE_VERIFICATION_REFUSED` |
| `acs_person_coverage_authentication` | `SOURCE_RECONSTRUCTION_REFUSED`, `NATIVE_CONSISTENCY_REFUSED` |
| `acs_population_catalogue` | `CATALOGUE_ISSUANCE_REFUSED`, `CATALOGUE_VERIFICATION_REFUSED` |

`acs_person_coverage_authentication.py` is one of the four modules
`acs_native_coverage_binding._ACCEPTED` pins by whole-file sha256, so its pin
was re-derived through `regenerate_accepted_pin.py` (§9).
`test_exact_capture_refusals_are_static_and_carry_their_cause` asserts both
halves: the message is the static code and `__cause__` is the underlying
exception, never an `ACSCoverageAuthenticationError`.

## 6. Canonical bytes, digests and keys do not move

`preparation_sha256` is folded into the CREATE and ALLOCATION node params and
reaches every node key and store address through `normative(node)`
(transport note §2a). The same holds for `allocation_sha256`, the budget's
`selection_sha256`, the coverage payload digests and the child artifact
digests. So the proof obligation for every transport this change segments is
the one the transport lane discharged: **identical bytes at several segment
sizes**, down to the smallest that holds a token, and the refusal codes still
firing below it.

- **`test_segmented_json_is_the_bounded_encoding_at_every_segment_size`**
  (`test_us_graph_survey_population.py`) drives `_segmented_json` against
  `_bounded_json` on two documents at every segment size from the longest
  token up, and `test_json_matches_streams_the_comparison_a_consumer_used_to_re_encode`
  and `test_json_matches_holds_no_second_copy_of_the_payload` do the same for
  the streamed comparison, including a flipped byte, a truncation, an
  extension and an empty payload.
- **`test_body_segments_reassemble_identically_at_every_segment_size`** and
  **`test_canonical_size_digest_and_segments_are_one_stream`**
  (`test_us_acs_person_coverage_authentication.py`) do it for the coverage
  body and for `_json` / `_json_sha256` / `_json_roster`.
- **`test_budget_document_is_the_single_accumulation_at_every_segment_size`**
  (`test_us_survey_origin_budget.py`), **`test_numeric_bounds_are_the_single_accumulation_at_every_segment_size`**
  (`test_us_survey_calibration.py`), **`test_graph_json_is_the_adapter_encoding_at_every_segment_size`**
  (`test_us_child_property_income_graph.py`) and
  **`test_predictor_projection_is_the_segmented_stream_of_the_owners_transport`**
  (`test_us_current_survey_predictors.py`) do it for the four documents
  issued through the segmented encoders, each against the unsegmented
  encoding the module used to produce.
- **The seeded agreement sweep** (`experiments/native-byte-transports/agreement_sweep.py`,
  receipt `agreement-sweep-receipt.json`) is Max's standard from the retention
  lane's §11 question 3, applied wherever a predicate became a fold: 2,000
  seeded documents of nested dicts and lists of ints, finite floats including
  `-0.0` and subnormals, ASCII and non-ASCII strings, `None` and booleans, at
  random depth and width; **34,000 comparisons** of the five new encoders
  against their whole-bytes oracles at random segment sizes and **12,000
  refusals** at one byte under each per-accumulation and total ceiling; seed
  20260918; **no disagreement**.
- **The pilot's own receipt, scaled.** The transport lane replicated the
  recovered 1/1000 preparation artifact (1,136,063 bytes, sha256
  `34b362d8…`) through the segmented producer and got the same bytes; this
  change alters no producer of that document, only its consumer's ceiling,
  and `test_the_preparation_receipt_ceiling_is_still_enforced_by_its_consumer`
  pins the consumer's total to the producer's.

What does move, and is not a pin: every US stage's `implementation_hash` is
over its whole module roster, so editing any inventoried module moves it and
with it every node key and store address (#935). That was already true of the
row lane and the transport lane; it is true here for the eleven runtime
modules this change edits.

## 7. What must not move, and why

**The encoder width.** `_bounded_json`'s `limit <= 64 * 1024**2` and
`_canonical_pieces`' `segment <= 64 * 1024**2` are the largest token and the
largest accumulation the runtime will hold; `test_the_encoder_width_does_not_move`
pins both. Every single-document cap that equals 64 MiB and does not front a
roster (frame contexts, receipts, headers, the diagnostics artifact, the
successor document) stays at that number and is listed `must-not-move` or
`stays` in the census with its headroom.

**An upstream file's real size.** `acs_native_coverage_binding.MAX_ARCHIVE_BYTES`
(8 GiB), `MAX_EXPANDED_BYTES` (16 GiB), `acs_housing_universe_source.ACS_HU_SOURCE_MAX_BYTES`
(8 GiB), the `_copy(..., exact_size=)` checks, `acs_population_catalogue._ARCHIVE_BYTES`,
the ASEC member-size and checkpoint bounds, and the PUF source bounds assert
what a genuine archive is; a selection cannot exceed the source it is drawn
from, and the row lane's §4 already made this argument for the row forms.

**A fixed-width encoding.** The `PAYLOAD_MAX_BYTES = len(MAGIC) + 4 +
HEADER_MAX_BYTES + ROW_BYTES * MAX_HOUSEHOLDS + 32` family in the ASEC codecs
(`asec_housing_status`, `asec_housing_universe`, `asec_income_observations`,
`_asec_current_money_codec`, `asec_current_money_selection`) computes a byte
budget from a row ceiling over a source no fraction grows; `puf_monetary_source.ROW_BYTES`,
`puf_full_source.FULL_BODY_LIMIT`, the `struct.pack("<I")` header widths and
the `to_bytes(8)` digest prefixes are wire formats a reader depends on.

**A scalar or token.** `MAX_HEADER_BYTES`, `MAX_RECORD_BYTES`, `MAX_TOKEN_BYTES`,
`MAX_CSV_HEADER_BYTES`, `MAX_CSV_RECORD_CHARS`, `_MAX_SCALAR_BYTES`,
`MAX_STRING_CHARS`, `MAX_SCALAR_CHARS`, the request's 4,096, the instruction
document's 4,096: each bounds one value, and a whole-roster stream is built
from values these already bound, which is why the 64 MiB segment always holds
any token.

**The `_ACCEPTED` pins** are not ceilings, but they are the reason the ACS
modules could not be instrumented, and they are re-derived, not weakened.

## 8. What this change did not touch, and where it sits

The census read 297 bounds and every uncapped whole-roster materialisation it
met on the way, and this section records the ones that are not ceilings — so
the next lane does not rediscover them one build at a time — and the ceilings
that are off the three paths.

**Uncapped materialisations on the nineteen-node path.** None refuses at any
fraction; each is a whole copy that a streaming digest or comparison would
remove, and each is memory rather than a transport shape:

| site | what | at full source |
|---|---|---:|
| `acs_person_coverage_columns.py:295-297` `projection_sha256` | one `json.dumps` of the selected persons' 7-key records, hashed | ~440 MB |
| `acs_person_coverage_columns.py:292-294` `native_roster_sha256` | the selected persons' key records, hashed | 140 MB |
| `acs_housing_universe_source.py:605`, `:913` | `_sha(_json(chosen))` and the prepared receipt's `requested_serialnos`, in a producer-pinned module | 24.5 MB each |
| `graph_current_survey_predictors.py:391` | `codec.decode_json(loaded["allocation"])` re-encodes the whole allocation tree to prove canonical form, to read one digest | ~497 MB held three ways |
| `graph_combined_clone._digest:216-217` | the EXPAND lineage `[[source, 1, target], …]` over every entity, per EXPAND and per verification | ~250 MB |
| `puf_support._source_ids_sha256:1182-1187` | every detail household source id, for a digest, twice per clone | 12.7 MB |
| `graph_atomic_survey_financial` → `RunManifest.to_json` | the clone lineage receipt in the manifest | ~0.5 GB (SCALED) |

**Uncapped on the forty-five-node path**, found by the property family and
worth the owner's eye: `current_property_completion_routing.py:577-591`
materialises a 597-byte-per-stacked-person routing payload with no cap —
**2.13 GB at full source**, whole, at least three times per cold run;
`current_acs_income_anchor_source` retains a 683 B/ACS-person `to_json`
projection (2.34 GB) and re-encodes it on every seal; the tax-leaf receipts
carry a 20 B/clone-person diagnostics roster inside the manifest (~285 MB).
None is a refusal, all are memory, and whether they take the segmented shape,
a cap, or leave the stored artifact roster is §11's question 3.

**Ceilings off every path.** `graph_current_survey_household_roles.MAX_ARTIFACT_BYTES`
(64 MiB; the roles projection is `to_json(orient="table")` at 650 B/person,
103,244 persons), `current_survey_household_roles.MAX_PERSONS` /
`MAX_ROSTER_ROWS`, and `graph_current_survey_person_status.MAX_ARTIFACT_BYTES`
are reachable only from the 49/51-node variants (`graph_survey_completion_host.py:37-40`,
`graph_atomic_survey_financial.py:132-136`, both flags `False` on the pilots).
`puf_diagnostic_consumer.CURRENT_SURVEY_MAX_BYTES` (a 48 B/tax-unit numpy
matrix, ~102 MB SCALED at full source) is reached only from the PUF transfer
graph. `graph_acs_housing_universe.ACS_HU_PAYLOAD_MAX_BYTES` and the housing
source's `_parse_json` 1 MiB receipt cap bind at 1/10 **if the ACS housing
graph is run on a selection**, which no runner does. All are recorded with
their bytes in the census and left, because the brief's scope is the three
paths and a pandas `to_json` string is not the transport lane's shape.

## 9. Pins

Every pin the edited modules can move was re-derived through its generator,
never hand-edited, at this head (`experiments/native-row-ceilings/repin.py`,
`regenerate_accepted_pin.py`, `regenerate_inventory_contract.py`):

| pin | generator | result |
|---|---|---|
| `acs_native_coverage_binding._ACCEPTED["acs_person_coverage_authentication.py"]` | `sha256(<module>.read_bytes())`, the same call the check makes | **moved**, `9ec68721…` → `b8400706…` |
| the other three `_ACCEPTED` entries | same | unchanged; `acs_housing_universe_source.py` is not edited |
| `graph_implementation_inventory.json` → `contracts` (all 124) | `graph_implementation._dependency_contract(payload, name, _covered_imports(name, inventory))` | unchanged — no import, unbound use or resource access changed |
| all ten `implementation_manifest(stage)` | `graph_implementation.implementation_manifest` | built |

## 10. The census

`experiments/native-byte-transports/census.json` is the census: every byte
bound reachable from the nineteen-node graph, the forty-five-node pilot graph
and `survey_age_calibration`, read at this head by nine module-family agents
— **297 rows** — each with its constant, value, every enforcement site with its
refusal code and exception type, what it encodes, whether the site streams or
materialises, the bytes it meets at 1/10 and at full source through the
module's own encoder, whether it binds at the base branch's value and at this
head's, its reach chain, and its classification under §1. Every row then went
through a verification pass that tried to refute it from the code — one
refuter per binding or moved row, batch checkers over the rest, and three
completeness critics that swept each path for bounds the census missed. The
verification's corrections are applied field by field in `census.json` with
the original kept beside each, and `census-table.md` is the table. The lane
report states the verification's totals.

## 11. Open, for the owner

1. **The multiple for segmented totals is 64 accumulations, not 4×.** It keeps
   one law with the transport lane and it is 3.4–3.9× the largest full-source
   document. The row family's 4× would put the preparation receipt's total at
   5 GB, one number instead of a multiple of the segment. Keep 64×, or restate
   both families as 4× and re-derive?
2. **The encoder width.** 64 MiB is kept as the width of one accumulation and
   the largest token. A whole-roster document that grows past 64 × 64 MiB —
   none does; the largest is 1.25 GB — would need a larger total, not a larger
   width. Should the total be a per-module constant, as here, or one shared
   constant in `graph_survey_population`?
3. **Uncapped whole copies on the paths** (§8): the 2.13 GB completion routing
   payload and the 2.34 GB income-anchor projection on the forty-five-node
   path, and the ~440 MB projection digest and ~497 MB allocation re-encode on
   the nineteen-node path. None refuses; all are memory. Segment them,
   stream their digests, or leave them for the retention argument?
4. **The roles and person-status projections** are `to_json(orient="table")`
   strings under 64 MiB, refusing at 103,244 persons, reachable only when the
   49/51-node variants run. They are not the transport lane's shape. Lift
   them when those variants are next run, or now, as a separate change?
