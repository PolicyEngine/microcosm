The UK spine build now holds a full-sample spine of more than one geographic clone to a memory floor (`--min-memory-gib`, 72 GiB by default, 0 for none), before it reads any input (#1815). Before, only `tools/run_uk_cut.py dense-spine` held it, so `tools/build_uk_frs_spine.py --n-clones 15` on a small host stopped hours in.

- The check reads the most memory the process may use: the machine's physical memory, the lowest memory limit on the process's own control group and on each one above it, or a Modal container's request. It read only the limit at the root of the container's view before. The refusal says which of the three the figure is; the cut tool's check is now named `memory`, not `physical memory`.
- The reading and the check are shared code (`microcosm.build.host_resources`: `memory_ceiling`, `lowest_cgroup_memory_limit_bytes`, `check_memory_floor`). `total_memory_bytes` and the memory budget do not change.
- `dense-spine` hands its `--min-memory-gib` to the spine build. A one-clone spine, a sampled rung and the synthetic fixture are not held to the floor.
- The floor stays 72 GiB, measured on one FRS year at 15 clones. Measure it again from the next spine's stage profile.
