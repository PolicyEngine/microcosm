The US release tool (`tools/build_us_fiscal_refresh_release.py`) no longer copies every table where it builds one frame from another:

- The dense calibration (`--dense-default-dataset`) calls `calibrate(..., return_frame=False)`. The export frame was already built from the base frame and the calibrated weights, so the calibrated frame, which shared the target tables and hashed every one of their columns with SHA-256, is no longer built. The weights are the same.
- Target compilation, in the serial loop and in the worker-pool branch, adds the target columns to a shallow copy of the base household table and builds the target frame from it and the base frame's other tables without copying them. Before, it deep-copied every base table, and the `Frame` constructor then copied the whole target frame again, target columns included (about 17 GB on the full national pool).
- A target cache hit builds the target frame from the staged frame's tables without copying them, as a miss does. Before, the `Frame` constructor copied every staged table.
- The base H5 loader hands the tables it reads to `Frame.adopt` instead of copying them.
- The ACA input step and the Social Security and capital-gain-distribution repairs set their columns on a shallow copy of the one table they change, and share every other column with their input.

Each step keeps the weights, strata, mass log and metadata it kept before: the target frame (on a miss or a hit) and the ACA step's frame carry no mass log or metadata, and the two repairs carry their input's mass log but not its metadata. The frames these steps build hold the same tables, weights and strata as before. The exact-k and L0 + refit calibrations still build a calibrated frame.
