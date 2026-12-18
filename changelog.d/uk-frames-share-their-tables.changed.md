Build UK frames without copying the tables they are given. `uk_national_frame`, which most UK stages and several UK tools build their frames with, now holds tables of its own over the memory of the caller's columns, instead of copying all three tables on each call. Its arguments and results are unchanged, and so are its checks of the tables' structure. It no longer compares columns that frames already shared with their recorded digests before it builds the frame, as the `Frame` constructor does; a later `Frame.check_shared_columns` on the new frame still does that. `mint_frs_frame_ids`, the spine root's sampling adapter and `uk_release_identifier_tables` no longer copy the columns they leave unchanged either.

`load_uk_national_frame` and `load_uk_rowwise_dataset` still copy each table once. A UK single-year H5 loads with each number column spread out in memory, and NumPy can round a sum of products over such a column differently.

`uk_household_mass_conservation_receipt` returns the record that `Frame.with_weights` appends for the same weights, so one place builds it. It now refuses a blank reason.

The implementation hash of every UK spine step changes, and each later step's key includes the key of the population it reads, so a stored UK graph run is recomputed once.
