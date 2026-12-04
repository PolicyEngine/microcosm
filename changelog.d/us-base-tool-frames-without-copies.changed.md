Three steps of the US base tool (`tools/build_us_puf_support_base.py`) no longer copy every table to change a few columns:

- The ASEC source-column step builds its frame with `Frame.replace_tables`. Only the joined person table is new; the other tables, the weights and the strata are its input's own.
- The capital-gain-distributions step adds its output with `Frame.with_columns`, and hands `run_source_stage` a shallow copy of the tax-unit table, since that function deep-copies the tables it reads.
- The `--base-h5` loader hands the tables it reads from the H5 to `Frame.adopt` instead of copying them twice.

The capital-gain-distributions step now carries its input frame's metadata, which it dropped before. Frame metadata is written to neither checkpoints nor the H5, and the checkpoints these steps write hold the same data as before.
