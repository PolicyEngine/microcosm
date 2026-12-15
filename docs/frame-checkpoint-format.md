# Frame checkpoint formats

`microcosm.build.frame_checkpoint.write_frame_checkpoint` writes deterministic,
local HDF5 checkpoints one column at a time. `load_frame_checkpoint` restores
tables, indexes and axis names, entity schema, typed weights, strata, mass history
and caller-owned external JSON metadata. Only load checkpoints from trusted
sources. A checkpoint alone cannot certify a release.

The writer selects the earliest schema that can represent all entity and link
columns, table indexes and the strata series. The dtype determines the version
even when every value is present.

| Version | When the writer uses it |
| --- | --- |
| 2 | Only NumPy, scalar object and pandas string storage |
| 3 | At least one nullable pandas `boolean` and no nullable integers |
| 4 | At least one nullable pandas integer, with or without nullable booleans |

## Nullable integers

Version 4 accepts `Int8`, `Int16`, `Int32`, `Int64`, `UInt8`, `UInt16`, `UInt32`
and `UInt64`. The `nullable_integer_v1` encoding records the exact pandas
`dtype` and a boolean `has_null_mask`. The one-dimensional HDF5 `values` dataset
uses the corresponding signed or unsigned NumPy integer width. Integers never
pass through floating-point storage, so IDs above `2**53` retain their precision.

If any value is missing, the writer sets `has_null_mask` to true and writes a
one-dimensional `uint8` dataset called `null_mask` with one entry per value.
A missing entry has mask 1 and stored value 0. An observed zero has mask 0
and stored value 0. For a complete series the flag is false and the writer
omits the mask.

The reader checks that each dtype matches its encoding and storage width.
It rejects missing, unexpected, misaligned, nonbinary and all-zero masks,
and nonzero storage under a missing entry. Versions 2 and 3 cannot declare
nullable integer storage. Version 4 requires at least one nullable integer
specification. Readers that support only versions 2 and 3 reject version 4.

## Compatibility

Nullable booleans keep their version 3 encoding in version 4. Frames without
nullable integers keep their previous version 2 or 3 file bytes in the same
runtime. HDF5 file layout can differ across runtimes and platforms.

`metadata=` stores external JSON. To restore intrinsic `Frame.metadata`, the
caller must validate it separately and pass it to
`load_frame_checkpoint(..., frame_metadata=...)`. Loading the HDF5 file alone
does not authenticate that context.

Other extension types, including nullable floats and Arrow-backed integer
arrays, remain unsupported. Graph column declarations and weights are unchanged.
