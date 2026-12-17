The UK Chronicle feed moves to 0aba8c73, the merge of PolicyEngine/chronicle#494 into Chronicle main (2,163,991 rows; e4d46c93: 2,160,837), for the council tax collection check's carries (microcosm#1521, microcosm#2116).

**What it adds.** PolicyEngine/chronicle#494 adds 3,154 Welsh facts from two StatsWales exports that Chronicle already pins:
- the average Band D council tax and its county council, community council and police elements, for Wales and its 22 billing authorities from 1996-97 to 2026-27, with Wales's average Band D from 1993-94 (2,970 facts);
- the CT1 council tax base for tax-setting purposes (line E5) and the Band D equivalents before the collection rate (line E1), for Wales and its 22 billing authorities from 2023-24 to 2026-27 (184 facts).

No build reads them. The 2026-27 Band D restates Wales's levels table under its own spec, so the land leaf, which reads that table's spec, still sees one row per authority.

**What moves.** A row-by-row diff of the two artifacts finds no row dropped and no value moved; the 3,154 new rows are #494's.
- **References and receipts:** the national and local references and both compile-parity receipts regenerate byte-identically, so no compiled value moves.
- **Vendored resources:** every one changes only its pin stamps. The DESNZ constituency resource keeps the same 2,526 rows and values, with new keys and input digests.
- **Memberships:** the national membership moves its feed label and the candidate counts of the ten Welsh dwelling stock targets (140 more matching facts each). Every target resolves to the same fact. The local membership moves its feed label and the 1,263 DESNZ constituency keys, each to the same record.
- **Digests:** the local census, the validation-level register and the release input coverage manifest change only their source digests.
- **H2 fixture:** it moves only the stage contract hashes of 24 stages.
- **Feed-input checks:** the high-value home stock and the conditioned atomic-area supports pass theirs on the new pin, so neither is rebuilt.
