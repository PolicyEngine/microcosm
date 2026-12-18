"""Statistics within each geographic clone of the UK spine (microcosm#1815).

The clone-first spine holds every source household ``K`` times, once per
geographic clone, each at ``1/K`` of its weight (microcosm#931). The rule: a
spine of one clone is clone 0 of a spine of many. A draw keyed on a row's own
id keeps the rule by itself. A statistic taken over every clone at once (a
rank, a pooled rate, a count against a floor, a walk to a target, a model
fit) does not, since clone 0's result then depends on what the other clones
hold.

This module is how a stage after ``geographic_expand`` keeps the rule:

- :func:`clone_strata` gives the rows of each clone, for a statistic that
  each clone takes on its own rows at the weights of a one-clone spine
  (:mod:`microcosm.build.replicate_strata`);
- :func:`clone_zero_training_fold` gives a fit's training rows: clone 0's,
  at ``K`` times their weight, which are the rows and weights a one-clone
  spine trains on.

On a frame of one clone, with or without the clone index, both leave every
row and weight as it is, value for value.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from microcosm.build.replicate_strata import ReplicateStratum, replicate_strata
from microcosm.build.source_lineage import ReplicaFold
from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count
from microcosm.build.uk_runtime.household_lineage import fold_geographic_clones
from microcosm.build.uk_runtime.receipt_counts import (
    record_clone_indices,
    record_clone_zero_rows,
)

__all__ = ["clone_strata", "clone_zero_training_fold"]


def clone_strata(
    tables: Mapping[str, pd.DataFrame], entity: str, *, stage: str | None = None
) -> tuple[ReplicateStratum, ...]:
    """``entity``'s rows by geographic clone, in clone order.

    ``tables`` holds the frame's tables by entity. A row's clone is its
    household's ``household_clone_index``, read through the person
    memberships for a person or a benefit unit
    (:func:`~microcosm.build.uk_runtime.receipt_counts.record_clone_indices`).
    Every stratum carries the frame's clone count as its weight factor, also
    where ``entity``'s rows do not reach every clone. A frame without the
    index is one stratum of every row at a factor of one.
    """

    return replicate_strata(
        record_clone_indices(tables, entity),
        rows=len(tables[entity]),
        replicates=geographic_clone_count(tables["household"], stage=stage),
    )


def clone_zero_training_fold(
    tables: Mapping[str, pd.DataFrame],
    entity: str,
    rows: np.ndarray,
    weights: np.ndarray,
    *,
    inputs: pd.DataFrame,
) -> ReplicaFold:
    """A fit's training rows on the clone-first spine: geographic clone 0's.

    ``rows`` marks the ``entity`` rows the fit would train on and ``weights``
    their weights, both over every row. The fit trains on the selected rows
    of clone 0 alone, each at ``K`` times its weight: the rows and weights a
    one-clone spine trains on, so the fit is that spine's fit whatever the
    other clones hold. (Before microcosm#1815 a record's clones folded into
    one row at their summed weight, and clones that differed on what the fit
    reads stayed rows of their own, so a fit at ``K`` clones was not the
    one-clone fit.) A record selected only in a later clone is no training
    row, as on a one-clone spine, where that clone does not exist.

    Returns a :class:`~microcosm.build.source_lineage.ReplicaFold` over every
    row of ``entity``:

    - ``kept``: clone 0's selected rows;
    - ``weights``: ``K`` times the weight on a kept row, every other weight
      as it was given;
    - ``representative``: for a selected row, clone 0's kept row of the same
      survey record (its true source and copy path without the geographic
      branch), or -1 where clone 0 holds no kept row of it; -1 off the
      selection;
    - ``varied`` and ``key_group``: as
      :func:`~microcosm.build.uk_runtime.household_lineage.fold_geographic_clones`
      gives them, so a receipt still says how many selected records' clones
      differ on ``inputs``, which is what training on clone 0 leaves out.

    On a frame of one clone the fold is ``fold_geographic_clones``' own,
    which keeps ``rows`` and ``weights`` value for value.
    """

    fold = fold_geographic_clones(tables, entity, rows, weights, inputs=inputs)
    count = geographic_clone_count(tables["household"])
    if count == 1:
        return fold
    selected = np.asarray(rows, dtype=bool)
    kept = selected & record_clone_zero_rows(tables, entity)
    scaled = np.array(weights, dtype=np.float64, copy=True)
    scaled[kept] = scaled[kept] * float(count)
    # Each survey record's kept row: clone 0 holds at most one row of a key.
    groups = np.asarray(fold.key_group)
    kept_rows = np.flatnonzero(kept)
    kept_groups = groups[kept_rows]
    if np.unique(kept_groups).size != kept_groups.size:
        raise ValueError(
            "Geographic clone 0 holds two training rows of one survey record; "
            "a fit trains on each record once."
        )
    row_of_group = pd.Series(kept_rows, index=kept_groups)
    representative = np.full(len(selected), -1, dtype=np.int64)
    chosen = np.flatnonzero(selected)
    representative[chosen] = (
        row_of_group.reindex(groups[chosen]).fillna(-1).to_numpy(dtype=np.int64)
    )
    return ReplicaFold(
        kept=kept,
        weights=scaled,
        representative=representative,
        varied=np.asarray(fold.varied),
        key_group=groups,
    )
