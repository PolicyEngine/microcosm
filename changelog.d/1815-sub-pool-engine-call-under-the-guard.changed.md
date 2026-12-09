An engine call over part of a pool can now run under the population guard (#1815).

- `microcosm.frame.adapters.engine_population.materialize_sub_pool` runs one engine over some of a frame's households as a batch of the whole frame: the sub-pool's share of each total a formula divides by is formed from the frame's own totals and injected, and the declaration's guard judges what ran under a pass that raises. The call computes at its dataset's year only, since no engine runs over the rest of the pool.
- `PolicyEngineUKEngine.materialize_sub_pool` is the UK adapter's method for it.
- The UK copy stages (`spi_copy_areas`, `high_value_home_support`) read the `LHA_category` of their Northern Ireland copies through it. Before, that call ran on a scratch frame without the clone index, which no guard judged. The values do not change: the three-system engine test holds the call equal to one over the whole frame.
