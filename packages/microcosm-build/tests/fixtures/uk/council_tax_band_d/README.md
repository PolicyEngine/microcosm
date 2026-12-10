# Band D registrations for England and Wales, 2024-25

The two published files `tools/build_uk_council_tax_band_d.py` reads, each
with its Chronicle `manifest.yaml`, byte for byte as PolicyEngine/chronicle
holds them at commit `80a3482905843d447f8811b500a56dbf3b5f47fa`
(`db/data/mhclg/council_tax_levels_england_2024_25_table_8/` and
`db/data/welshgov/band_d_council_tax_composition_1993_94_to_2026_27/`).

- `mhclg/Table_8_24-25.ods`: MHCLG, Council Tax levels set by local
  authorities in England 2024 to 2025, Table 8.
- `welshgov/statswales_band_d_council_tax_composition_by_billing_authority.csv`:
  StatsWales, Composition of average band D council tax by billing authority.

Both are published under the Open Government Licence v3.0, as each manifest
records. The tool pins each file's sha256 and size and refuses other bytes,
so these files cannot change without the tool's pins.

`test_uk_council_tax_band_d_tool.py` rebuilds the committed resource
`council_tax_band_d_england_wales_2024_25.json` from them with `--check`, so
CI holds the 318 England and Wales values to their source (microcosm#1815).
When the tool's pins move to another Chronicle commit, replace these four
files with that commit's.
