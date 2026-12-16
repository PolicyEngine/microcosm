US bases now validate and keep the CPS ASEC household type `HRHTYPE` when every source year supplies it. Sources without it still build, and the pool rejects mixed coverage. Housing units and group quarters both remain in the CPS SPM sample. The SPM classifier rejects conflicting `HRHTYPE` codes for one household id. It also rejects missing household ids on the household table and missing household membership ids on the person table, including unmasked NaNs.

The ASEC pool and SPM classifier now accept `HRHTYPE` in an `object` column of Python or NumPy integers or floats. Stacked pools use this storage for both `HRHTYPE` and ACS `TYPEHUGQ` when they pad the other survey's rows with `None`. Both codes must still equal an allowed integer exactly. Integer and floating-point columns remain valid.

Across households in one SPM unit, the classifier compares only the source arm and ACS `TYPEHUGQ`. The classifier can now reject ACS frames that `main` accepted with text codes. It refuses any non-null `TYPEHUGQ` on a non-ACS household, including text.

The unreviewed record-type guard still rejects `H_TYPE`, `H_HHTYPE`, `HUNITS` and `H_LIVQRT` on either table in frames with ASEC people. It does not guard other names.
