The UK Chronicle feed moves to 5eae9a7b, the merge of PolicyEngine/chronicle#498 into Chronicle main (2,164,583 rows; e4d46c93: 2,160,837), for the council tax collection check's carries (microcosm#1521, microcosm#2116). The branch first re-pinned to 0aba8c73, the merge of PolicyEngine/chronicle#494. This note covers the whole move from e4d46c93.

**What it adds.**
- PolicyEngine/chronicle#494 adds 3,154 Welsh facts from two StatsWales exports that Chronicle already pins:
  - the average Band D council tax and its county council, community council and police elements, for Wales and its 22 billing authorities from 1996-97 to 2026-27, with Wales's average Band D from 1993-94 (2,970 facts);
  - the CT1 council tax base for tax-setting purposes (line E5) and the Band D equivalents before the collection rate (line E1), for Wales and its 22 billing authorities from 2023-24 to 2026-27 (184 facts).
- PolicyEngine/chronicle#498 adds 888 English facts from MHCLG's Council Tax levels set by local authorities in England, Table 10, for England's 296 billing authorities:
  - line 4, the council tax base after the council tax reduction scheme, for 2025-26 and 2026-27 (592 facts);
  - line 17, the average Band D for the area of the billing authority, for 2025-26 from the 2025-26 table (296 facts). These replace the 2025-26 rows of the 2026-27 table, which read line 16(d), the 2026-27 combined authority precept; 272 of them were 0.

No build reads them. The land leaf reads each nation's 2026-27 Band D by its table's spec, so it still sees one row per authority: Wales's 2026-27 Band D from #494 has its own spec, and England's 2026-27 Band D rows keep their values and spec.

**What moves.** A row-by-row diff with e4d46c93 finds 3,746 more rows: the 3,154 Welsh facts and the 592 facts of line 4. The 296 replaced rows keep their semantic keys. No other value moves, and the other 2,072 rows of England's 2026-27 table change only their record-set spec hash.
- **References and receipts:** the national and local references and both compile-parity receipts regenerate byte-identically, so no compiled value moves.
- **Vendored resources:** every one changes only its pin stamps. The DESNZ constituency resource keeps the same 2,526 rows and values, with new keys and input digests.
- **Memberships:** the national membership moves its feed label and the candidate counts of two groups of dwelling stock targets. Each of the ten Welsh targets matches 140 more facts. In each of the nine English targets, each regional candidate matches one more fact for each of its billing authorities at or before the target period, and two more overall: line 4 for 2025-26 and 2026-27. Every target resolves to the same fact. The local membership moves its feed label and the 1,263 DESNZ constituency keys, each to the same record.
- **Digests:** the local census, the validation-level register and the release input coverage manifest change only their source digests.
- **H2 fixture:** it moves only the stage contract hashes of 24 stages.
- **Feed-input checks:** the high-value home stock and the conditioned atomic-area supports pass theirs on the new pin, so neither is rebuilt.
