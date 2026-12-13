"""A stand-in for the UK adapter's declared sub-pool read (microcosm#1815).

``PolicyEngineUKEngine.materialize_sub_pool`` runs one simulation over some
of a frame's households under its population guard. A test's stand-in engine
has no guard: this mixin gives it the same call over its own
``materialize``, on the frame of the marked households, so a stage that
declares a sub-pool read runs on it.
"""

from __future__ import annotations

import numpy as np


class SubPoolByOwnMaterialize:
    """``materialize_sub_pool`` for a stand-in engine with ``materialize``."""

    def materialize_sub_pool(self, frame, households, variables, period):
        marked = np.asarray(households, dtype=bool)
        ids = frame.table("household")["household_id"].to_numpy()[marked]
        person = frame.table("person")
        sub_pool = frame.select(
            person["person_household_id"].isin(ids).to_numpy(dtype=bool)
        )
        return sub_pool, self.materialize(sub_pool, variables, period)
