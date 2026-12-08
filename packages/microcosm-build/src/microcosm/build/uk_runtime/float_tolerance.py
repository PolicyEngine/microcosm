"""The relative float tolerance the UK stage gates and stages share.

Eight units in the last place of a float64. A stage gate holds an exact
identity (a conserved mass, a share that sums to one) to it, and a stage
that refuses on the same identity before its gate reads it holds the same
figure, so the stage never passes what its gate fails (microcosm#1815; the
band donor stage held its own copy before, with a test that held the two
equal).
"""

from __future__ import annotations

import numpy as np

__all__ = ["UK_FLOAT_RELATIVE_TOLERANCE"]

UK_FLOAT_RELATIVE_TOLERANCE = 8.0 * np.finfo(np.float64).eps
