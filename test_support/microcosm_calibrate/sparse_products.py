"""Comparisons of the calibration solver's sparse products with the one-column product.

The solver's cached-transpose operator multiplies a sparse CSR matrix by a
vector (``torch.mv``). Before #2264 it multiplied by a one-column matrix, which
the plain CSR tensor still does. Where PyTorch is built with Intel's MKL
library, as its Linux x86_64 wheels are, the two products call different MKL
routines, which add a row's terms in different orders, so products, weights and
loss histories move in their last bits. Anthony accepted that on 2026-12-22.
Without MKL, as on macOS arm64, the two give the same bytes.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

#: Whether this torch multiplies sparse CSR matrices through MKL.
SPARSE_PRODUCTS_USE_MKL = torch.backends.mkl.is_available()

#: The largest relative difference from the one-column product allowed where
#: torch multiplies through MKL.
MKL_RELATIVE_TOLERANCE = 1e-5


def largest_relative_difference(actual: np.ndarray, expected: np.ndarray) -> float:
    """The largest ``|actual - expected| / |expected|``, entry by entry.

    Equal entries, zeros and NaNs in the same places included, differ by 0.
    """

    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    same = (actual == expected) | (np.isnan(actual) & np.isnan(expected))
    if same.all():
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.abs(actual - expected)[~same] / np.abs(expected[~same])
    # A NaN on one side only gives NaN, which max() returns and the tolerance
    # check refuses.
    return float(np.max(relative))


def assert_matches_the_one_column_product(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    name: str,
    record_property: Callable[[str, object], None],
) -> None:
    """``actual`` from the cached operator, ``expected`` from the one-column product.

    Without MKL they must have the same bytes. With MKL they must be within
    :data:`MKL_RELATIVE_TOLERANCE`, entry by entry, and the test's JUnit report
    records the largest relative difference as
    ``<name>_largest_relative_difference``.
    """

    assert actual.dtype == expected.dtype, name
    if not SPARSE_PRODUCTS_USE_MKL:
        assert actual.tobytes() == expected.tobytes(), name
        return
    difference = largest_relative_difference(actual, expected)
    record_property(f"{name}_largest_relative_difference", repr(difference))
    assert difference <= MKL_RELATIVE_TOLERANCE, f"{name}: {difference!r}"
