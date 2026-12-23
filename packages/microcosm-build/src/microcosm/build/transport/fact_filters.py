"""The filter a transport step hands the Chronicle facts loader.

A step that loads a feed can keep only the facts its own references and factors
read. The filter saves memory and time, and must not change what the step
answers or refuses. So it judges nothing. When the step's selectors can't be
collected, or one is malformed, no filter is built: the loader keeps every fact
and the step's own checks see exactly the input they saw without a filter.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping

from microcosm.build.ledger_targets import selected_fact_filter

__all__ = ["MAX_FILTER_KEYS", "fact_filter"]

#: The most lookup keys a filter may hold. ``selected_fact_filter`` makes one
#: for every combination of a selector's list members, so a few long lists
#: would cost far more memory than the facts they leave out.
MAX_FILTER_KEYS = 100_000


def _lookup_keys(selector: Mapping[str, object]) -> int:
    """At least the keys ``selector`` adds to the filter."""

    return math.prod(
        len(value) for value in selector.values() if isinstance(value, (list, tuple))
    )


def fact_filter(
    collect: Callable[[], Iterable[Mapping[str, object]] | None],
) -> Callable[[object], bool] | None:
    """A ``keep_fact`` for the facts the collected selectors match, or None.

    ``collect`` returns every selector the step reads facts through, or None
    when no selector covers one of its reads. None keeps every fact.
    """

    try:
        selectors = collect()
        if selectors is None:
            return None
        selectors = list(selectors)
        if sum(_lookup_keys(selector) for selector in selectors) > MAX_FILTER_KEYS:
            return None
        return selected_fact_filter(selectors)
    except Exception:
        # Whatever is wrong with the input is the step's to refuse, in its own
        # order and words. Raising here would refuse it first, or refuse an
        # input the step accepts.
        return None
