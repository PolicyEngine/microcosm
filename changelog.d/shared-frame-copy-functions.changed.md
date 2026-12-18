Functions that copy a frame's tables once, or not at all, are now shared by the US and UK build code:

- `Frame.replace_tables` takes `weights=`, which replaces the weights of the entities it names, and `mass_log=`, which replaces the log. The new frame shares every unchanged column with the old one. Neither runs the kind and mass checks of `with_weights`. Calls without them behave as before.
- The new `microcosm.frame.table_with_weights` returns one entity's table with its `{entity}_weight` column set, as `engine_tables` writes it, and shares every other column with the frame.
- `microcosm.build.graph_frames`, moved from `microcosm.build.uk_runtime.graph_frames`, holds the functions both countries' graph kernels use. `created_frame` builds a graph's first frame with one copy of each table; the two versions it replaces each made two or more. `owned_column` and `entity_id_index` replace the copies each country's `graph_kernels` had.
- The US PUF capital-gains tail reads each table without copying it first.

A test now finds every function in `us_runtime/` and `uk_runtime/` that copies a whole table or calls the `Frame` constructor, and compares them with lists: a US function that copies needs a listed reason, and each UK one waits on the list of the change that converts it.

No output value changes. UK and US graph nodes whose kernels hash the edited modules are computed once more, because their keys change.
