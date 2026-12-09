CI now holds the England and Wales Band D values to their published sources (#1815).

- The two registrations `tools/build_uk_council_tax_band_d.py` reads (MHCLG's Table 8 and the StatsWales export, both Open Government Licence v3.0) and their Chronicle manifests are committed under `packages/microcosm-build/tests/fixtures/uk/council_tax_band_d`, byte for byte at the Chronicle commit the tool pins.
- `test_uk_council_tax_band_d_tool.py` rebuilds the committed resource from them with `--check` on every run. Before, that test skipped unless four `CHRONICLE_UK_BAND_D_*` variables named mounted files, which CI never set.
- Inverclyde's 2024-25 Band D stays at the nominal rate its source publishes; `docs/uk-full-build-graph.md` says so.
