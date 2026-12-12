"""The one split of stored parent rows into child rows (microcosm#1760).

A child's row is its parent's stored row on the households of its members.
One property holds the rule with made-up areas: each child row is the parent
row masked to the child's members, with the stored values and dtype; the
children of a parent that cover its households add up to the parent row; and
the split refuses children that share a member and stored entries that no
child covers.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy import sparse

from microcosm.build.target_matrix import split_parent_rows

_AREAS = tuple(range(6))
_VALUE = st.sampled_from((0.0, 0.5, 1.0, 2.25, -3.0, 1e6))


@st.composite
def _splits(draw):
    """Stored parent rows, household codes, and children that partition areas."""

    households = draw(st.integers(1, 10))
    codes = draw(
        st.lists(st.sampled_from(_AREAS), min_size=households, max_size=households)
    )
    stored = [
        draw(st.lists(_VALUE, min_size=households, max_size=households))
        for _ in range(draw(st.integers(1, 3)))
    ]
    parents, members = [], []
    for parent in range(len(stored)):
        if not draw(st.booleans()):
            continue  # a stored row that no child names is not split
        cut = draw(st.permutations(_AREAS))
        sizes = draw(st.lists(st.integers(1, 3), min_size=1, max_size=4))
        start = 0
        for size in sizes:
            if start >= len(cut):
                break
            parents.append(parent)
            members.append(frozenset(cut[start : start + size]))
            start += size
        if start < len(cut):  # the last child takes the areas left
            members[-1] = members[-1] | frozenset(cut[start:])
    return np.asarray(stored, np.float32), np.asarray(codes), parents, members


@settings(max_examples=300, deadline=None)
@given(split=_splits())
# Two children of one parent: each household of the parent in one of them.
@example(
    split=(
        np.asarray([[1.0, 2.0, 3.0]], np.float32),
        np.asarray([0, 1, 1]),
        [0, 0],
        [frozenset({0}), frozenset({1, 2, 3, 4, 5})],
    )
)
def test_a_child_row_is_its_parent_row_on_its_members(split) -> None:
    stored, codes, parents, members = split
    children = split_parent_rows(sparse.csr_array(stored), parents, members, codes)

    assert children.shape == (len(parents), len(codes))
    assert children.dtype == stored.dtype
    dense = children.toarray()
    for child, (parent, cover) in enumerate(zip(parents, members, strict=True)):
        mask = np.isin(codes, sorted(cover))
        np.testing.assert_array_equal(dense[child], np.where(mask, stored[parent], 0))
    # The children of each parent cover every area, so they add up to it.
    for parent in set(parents):
        rows = [child for child, named in enumerate(parents) if named == parent]
        np.testing.assert_array_equal(dense[rows].sum(axis=0), stored[parent])


def test_children_that_share_a_member_are_refused() -> None:
    with pytest.raises(ValueError, match="row 0 overlap"):
        split_parent_rows(
            sparse.csr_array(np.ones((1, 2), np.float32)),
            [0, 0],
            [frozenset({1}), frozenset({1, 2})],
            np.asarray([1, 2]),
        )


def test_a_stored_entry_that_no_child_covers_is_refused() -> None:
    with pytest.raises(
        ValueError, match="1 stored household.*of total fall in no child"
    ):
        split_parent_rows(
            sparse.csr_array(np.asarray([[1.0, 0.0, 4.0]], np.float32)),
            [0],
            [frozenset({1})],
            np.asarray([1, 2, 3]),
            parent_names=["total"],
        )
    # A household that the parent row does not store needs no child.
    children = split_parent_rows(
        sparse.csr_array(np.asarray([[1.0, 0.0]], np.float32)),
        [0],
        [frozenset({1})],
        np.asarray([1, 2]),
    )
    np.testing.assert_array_equal(children.toarray(), [[1.0, 0.0]])
