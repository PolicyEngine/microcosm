Six names that UK stages and gates each spelled for themselves are now defined once (#1815).

- New names-only modules in `microcosm.build.uk_runtime`: `support_channel_names` (the SPI support channel's copy-id field, ordinals, copy kinds, band donor columns and seating forms), `weekly_annualisation` (`WEEKS_IN_YEAR`) and `float_tolerance` (`UK_FLOAT_RELATIVE_TOLERANCE`).
- `support_floor`, `geographic_clones`, `household_lineage`, `private_rent_localisation`, `frs_spine`, `spine_geography`, `spi_support`, `spi_band_donors` and `stage_health` import the shared definition. The source household column is `microcosm.frame.concepts.SOURCE_HOUSEHOLD_ID_COLUMN` everywhere.
- The six tests that held two spellings equal now hold that each reader uses the one definition.
- No value changes. Stage and gate keys move, because each reader hashes the module it now reads.
