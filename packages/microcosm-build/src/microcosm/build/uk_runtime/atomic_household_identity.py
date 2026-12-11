"""Explicit post-clone household keys for UK atomic assignment.

The host supplies original-source identity and ordered structural branches.
This helper neither infers ancestry from financial values/ID offsets nor
authenticates the supplied lineage. Source/EXPAND receipts remain authoritative.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np

from microcosm.graph.canonical import canonical_json

#: Structural branches in path order, the order every key lists them: the SPI
#: support channel (its SPI copies and income band donors), the CGT support
#: split (copy ``k`` of a household, microcosm#1045), high-value home support
#: (microcosm#1240), the incidence clone, the residential split of a gaining
#: clone (arm ``k`` of the clone, microcosm#1063 item 7) and the geographic
#: clones (microcosm#931). The spine runs them in another order: it clones
#: first, and makes high-value copies before the CGT support split.
_BRANCHES = (
    "spi_support_channel",
    "cgt_support_split",
    "high_value_support",
    "cgt_incidence_clone",
    "cgt_residential_split",
    "geographic_support",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("UK geography identity: " + message)


def household_draw_key(
    *,
    source: str,
    source_vintage: str,
    source_household_id: int,
    clone_path: tuple[tuple[str, int], ...],
) -> str:
    """Encode an original-source ID and explicit ordered clone branch path.

    Each geographic clone, SPI copy, income band donor and high-value home
    support copy takes a distinct key; a copy a later step makes keeps its
    parent's key, with its area (microcosm#931). Branch ordinals are
    supplied lineage identities, never sample row counters. Original
    branches should use their declared ordinal consistently; growing K must
    not change an existing path. The clone count, weights, income and copy
    ids are deliberately not inputs. Exact IDs above 2**53 remain distinct.
    """
    _require(
        all(
            type(value) is str
            and value
            and value.strip() == value
            and len(value) <= 256
            for value in (source, source_vintage)
        ),
        "qualified source and vintage required",
    )
    _require(
        isinstance(source_household_id, Integral)
        and not isinstance(source_household_id, (bool, np.bool_))
        and 0 < source_household_id < 2**63,
        "original source household ID must be an exact positive int64",
    )
    _require(type(clone_path) is tuple, "explicit immutable clone path required")
    path = []
    previous = -1
    for branch in clone_path:
        _require(
            type(branch) is tuple and len(branch) == 2,
            "named branch/ordinal pair required",
        )
        name, ordinal = branch
        _require(type(name) is str and name in _BRANCHES, "unknown structural branch")
        position = _BRANCHES.index(name)
        _require(position > previous, "clone branches must be unique and ordered")
        _require(
            isinstance(ordinal, Integral)
            and not isinstance(ordinal, (bool, np.bool_))
            and 0 <= ordinal < 2**32,
            "clone ordinal must be a bounded exact integer",
        )
        path.append([name, str(int(ordinal))])
        previous = position
    return (
        "uk-household-v1:"
        + canonical_json(
            [source, source_vintage, str(int(source_household_id)), path]
        ).decode()
    )
