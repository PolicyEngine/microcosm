"""Comparisons of the calibration solver's sparse products with the one-column product.

The solver's cached-transpose operator multiplies a sparse CSR matrix by a
vector (``torch.mv``). Before #2264 it multiplied by a one-column matrix, which
the plain CSR tensor still does. Where PyTorch is built with Intel's MKL
library, as its Linux x86_64 wheels are, the two products call different MKL
routines, which add a row's terms in different orders. Weights then move in
their last bits. Loss histories move by at most 1e-5 of their largest value:
late entries, near the optimum, move in about their fourth significant digit,
because there each estimate is close to its target. Anthony accepted that on
2026-12-22. Without MKL, as on macOS arm64, the two give the same bytes.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

#: Whether this torch multiplies sparse CSR matrices through MKL.
SPARSE_PRODUCTS_USE_MKL = torch.backends.mkl.is_available()

#: The largest relative difference from the one-column product allowed where
#: torch multiplies through MKL: of each entry's own value for weights and gate
#: probabilities, and of the largest value for loss histories.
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


def largest_difference_against_largest_value(
    actual: np.ndarray, expected: np.ndarray
) -> float:
    """The largest ``|actual - expected|``, over the largest ``|expected|``.

    Equal arrays, empty or all zero included, differ by 0. A NaN in either
    gives NaN, which the tolerance check refuses.
    """

    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    if np.array_equal(actual, expected):
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def assert_matches_the_one_column_product(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    name: str,
    record_property: Callable[[str, object], None],
    against_largest_value: bool = False,
) -> None:
    """``actual`` from the cached operator, ``expected`` from the one-column product.

    Without MKL they must have the same bytes. With MKL they must be within
    :data:`MKL_RELATIVE_TOLERANCE`: entry by entry, or, with
    ``against_largest_value`` (loss histories), of ``expected``'s largest
    value. The test's JUnit report records the measured difference as
    ``<name>_largest_relative_difference`` or
    ``<name>_largest_difference_against_largest_value``.
    """

    assert actual.dtype == expected.dtype, name
    if not SPARSE_PRODUCTS_USE_MKL:
        assert actual.tobytes() == expected.tobytes(), name
        return
    if against_largest_value:
        difference = largest_difference_against_largest_value(actual, expected)
        property_name = f"{name}_largest_difference_against_largest_value"
    else:
        difference = largest_relative_difference(actual, expected)
        property_name = f"{name}_largest_relative_difference"
    record_property(property_name, repr(difference))
    assert difference <= MKL_RELATIVE_TOLERANCE, f"{name}: {difference!r}"
