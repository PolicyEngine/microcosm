The UK survey reader `frs_spine.read_pinned_tab` reads the columns a step names through the new `pinned_inputs.read_pinned_columns`. That function first checks the file's size and SHA-256 through `verify_pinned_file`. It then matches the names to the header without regard to case, refuses missing and repeated names, refuses a file whose first row of data has more fields than the header has names (pandas would otherwise shift each column), and reads only those columns as text, 20,000 rows at a time. The UK reader then converts each column as pandas' typed read of the whole file in one pass (`low_memory=False`, as the old selective read used) does:
- a column of true-or-false text, in any capitals, is `bool` when nothing is blank, and 1.0, 0.0 and NaN when something is;
- a column holding integer text of 16 or more digits is read again by pandas' typed parser, so each value gets the same float as before;
- every other column goes through `pd.to_numeric(errors="coerce")`;
- a tab with a header and no rows gives empty `object` columns, as the whole read does.

Every tab's size and SHA-256 are checked through `verify_pinned_file`, so a file that differs from its pin is refused with that function's error messages. A tab given as a symbolic link is read as the file it links to. `verify_pinned_file` records the file's own name for an entry without `filename`.

`aps_occupation.read_pinned_columns` is removed: the occupation step reads its donor tab through `read_pinned_tab`. The bus-travel step (`nts_bus_travel`) reads only the columns its cleaning uses from each of its five National Travel Survey tabs (`NTSColumns.tab_columns`) instead of whole files. It refuses a declared frequency column that the individual table lacks, where before it switched to the published shares.

The UK household-build steps whose hashes included `trace.py` for the tab reader's SHA-256 now include `pinned_inputs.py` instead. Their stored results, and every later step's, are recomputed once.
