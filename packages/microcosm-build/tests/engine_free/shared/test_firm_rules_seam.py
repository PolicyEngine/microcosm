"""The country-neutral firm rules seam: outputs, alignment and totals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.firms import (
    FirmRuleOutputs,
    FirmRules,
    align_rule_outputs,
    weighted_totals,
)


def _outputs(ids, **values) -> FirmRuleOutputs:
    return FirmRuleOutputs(
        firm_id=np.asarray(ids, dtype=np.int64),
        values={name: np.asarray(v, dtype=np.float64) for name, v in values.items()},
        provenance={"rules": "test"},
    )


class _FlatTax:
    """A rules double: 10% of turnover, and a count of one per firm."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> FirmRuleOutputs:
        return FirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(),
            values={
                "tax": 0.1 * firms["turnover"].to_numpy(np.float64),
                "payers": np.ones(len(firms)),
            },
            provenance={"rules": "flat", "period": str(period)},
        )


def test_outputs_coerce_and_freeze() -> None:
    outputs = FirmRuleOutputs(
        firm_id=np.array([1, 2], dtype=np.int32),
        values={"tax": [1.5, -2.0]},
        provenance={"rules": "test"},
    )
    assert outputs.firm_id.dtype == np.int64
    assert outputs.values["tax"].dtype == np.float64
    with pytest.raises(TypeError):
        outputs.provenance["rules"] = "other"  # type: ignore[index]
    with pytest.raises(TypeError):
        outputs.values["tax"] = np.zeros(2)  # type: ignore[index]


@pytest.mark.parametrize(
    ("ids", "values", "match"),
    [
        ([1.0, 2.0], {"tax": [1.0, 2.0]}, "integer"),
        ([1, 2], {}, "at least one"),
        ([1, 2], {"tax": [1.0]}, "shape"),
        ([1, 2], {"tax": [1.0, np.nan]}, "finite"),
        ([1, 2], {"firm_id": [1.0, 2.0]}, "not allowed"),
        ([1, 2], {"": [1.0, 2.0]}, "not allowed"),
    ],
)
def test_outputs_refuse_malformed_arrays(ids, values, match) -> None:
    with pytest.raises(ValueError, match=match):
        FirmRuleOutputs(firm_id=np.asarray(ids), values=values, provenance={})


def test_align_reorders_every_output_by_firm_id() -> None:
    outputs = _outputs([3, 1, 2], tax=[30.0, 10.0, 20.0], payers=[3.0, 1.0, 2.0])
    aligned = align_rule_outputs(outputs, np.array([1, 2, 3]))
    assert list(aligned) == ["tax", "payers"]
    np.testing.assert_array_equal(aligned["tax"], [10.0, 20.0, 30.0])
    np.testing.assert_array_equal(aligned["payers"], [1.0, 2.0, 3.0])
    by_series = align_rule_outputs(outputs, pd.Series([2, 3, 1]))
    np.testing.assert_array_equal(by_series["tax"], [20.0, 30.0, 10.0])


@pytest.mark.parametrize(
    ("produced", "requested", "match"),
    [
        ([1, 2], [1, 2, 3], "miss 1 firm ids"),
        ([1, 2, 3], [1, 2], "unrequested"),
        ([1, 1, 2], [1, 2], "outputs repeat"),
        ([1, 2], [1, 1, 2], "requested firm ids repeat"),
    ],
)
def test_align_refuses_mismatched_ids(produced, requested, match) -> None:
    outputs = _outputs(produced, tax=np.zeros(len(produced)))
    with pytest.raises(ValueError, match=match):
        align_rule_outputs(outputs, np.asarray(requested))


@pytest.mark.parametrize(
    ("ids", "match"),
    [
        (np.array([10.5, 11.0]), "a fraction in row 0"),
        (np.array([10.0, np.nan]), "NaN in row 1"),
        (np.array([np.inf, 11.0]), "an infinity in row 0"),
        (np.array([10.0, 2.0**63]), "64-bit integer range in row 1"),
        (np.array([10, 2**64 - 1], dtype=np.uint64), "64-bit integer range in row 1"),
        (np.array([10, 2**64], dtype=object), "64-bit integer range in row 1"),
        (np.array([10, 10.5], dtype=object), "a fraction in row 1"),
        (np.array([10, None], dtype=object), "a missing value in row 1"),
        (np.array([10, True], dtype=object), "a boolean in row 1"),
        (pd.Series([10, pd.NA], dtype="Int64"), "NaN in row 1"),
        (np.array([True, False]), "a boolean in row 0"),
        (np.array(["10", "11"]), "text in row 0"),
        (np.array([10, 11], dtype="m8[ns]"), "type timedelta64 in row 0"),
        (np.array([10, "NaT"], dtype="m8[ns]"), "type timedelta64 in row 0"),
        ([10, True], "a boolean in row 1"),
        (np.array([[10, 11]]), "one-dimensional"),
    ],
)
def test_align_refuses_requested_ids_a_conversion_would_change(ids, match) -> None:
    outputs = _outputs([10, 11], tax=[1.0, 2.0])
    with pytest.raises(ValueError, match=match):
        align_rule_outputs(outputs, ids)


@pytest.mark.parametrize(
    "ids",
    [
        np.array([11, 10], dtype=np.uint64),
        np.array([11, 10], dtype=np.int32),
        np.array([11.0, 10.0]),
        np.array([11, 10.0], dtype=object),
        pd.Series([11, 10], dtype="Int64"),
    ],
)
def test_align_accepts_whole_ids_of_any_number_type(ids) -> None:
    outputs = _outputs([10, 11], tax=[1.0, 2.0])
    np.testing.assert_array_equal(align_rule_outputs(outputs, ids)["tax"], [2.0, 1.0])


def test_a_negative_id_never_matches_an_unsigned_one() -> None:
    values = {"tax": [1.0]}
    with pytest.raises(ValueError, match="64-bit"):
        FirmRuleOutputs(
            firm_id=np.array([2**64 - 1], dtype=np.uint64), values=values, provenance={}
        )
    outputs = FirmRuleOutputs(
        firm_id=np.array([1], dtype=np.uint64), values=values, provenance={}
    )
    with pytest.raises(ValueError, match="miss 1 firm ids"):
        align_rule_outputs(outputs, np.array([-1]))


def test_large_ids_keep_every_digit() -> None:
    ids = [2**53, 2**53 + 1, 2**63 - 1, -(2**63)]
    outputs = _outputs(ids, tax=[1.0, 2.0, 3.0, 4.0])
    aligned = align_rule_outputs(outputs, np.array(ids[::-1], dtype=object))
    np.testing.assert_array_equal(aligned["tax"], [4.0, 3.0, 2.0, 1.0])
    # As one array, this list would round 2**53 + 1 to firm 2**53.
    with pytest.raises(ValueError, match="miss 1 firm ids"):
        align_rule_outputs(_outputs([2**53, 1], tax=[1.0, 2.0]), [2**53 + 1, 1.0])


def test_a_rules_double_satisfies_the_protocol_and_aligns() -> None:
    rules: FirmRules = _FlatTax()
    firms = pd.DataFrame({"firm_id": [7, 5], "turnover": [100.0, 40.0]})
    outputs = rules.evaluate(firms, period=2024)
    assert outputs.provenance["period"] == "2024"
    aligned = align_rule_outputs(outputs, np.array([5, 7]))
    np.testing.assert_allclose(aligned["tax"], [4.0, 10.0])


def test_weighted_totals_sum_each_output_alone() -> None:
    table = pd.DataFrame(
        {
            "firm_id": [1, 2],
            "firm_weight": [2.0, 3.0],
            "tax": [10.0, -1.0],
            "payers": [1.0, 0.0],
        }
    )
    assert weighted_totals(table) == {"tax": 17.0, "payers": 2.0}
    renamed = table.rename(columns={"firm_weight": "w", "firm_id": "id"})
    assert weighted_totals(renamed, weight_column="w", id_column="id") == {
        "tax": 17.0,
        "payers": 2.0,
    }
    with pytest.raises(ValueError, match="firm_weight"):
        weighted_totals(table.drop(columns="firm_weight"))
