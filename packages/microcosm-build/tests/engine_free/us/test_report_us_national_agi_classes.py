"""Fixed-weight IRS report on four invented households."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL
from microcosm.data.us_engine_variables import SOI_FILER_INPUTS, SOI_FILER_VARIABLE
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from tools import report_us_national_agi_classes as tool


class _Households:
    n_households = 4
    income_column = "test_income"

    def select(self, rows):
        # Household 2 has a filer and a nonfiler at the same income.
        households = np.repeat([1, 2, 3, 4], [99, 2, 99, 1])
        mask = np.isin(households, rows + 1)
        units = np.flatnonzero(mask) + 1
        tables = {
            "person": pd.DataFrame(
                {
                    "person_id": units,
                    **{f"person_{e}_id": units for e in US_SCHEMA.group_entities},
                    "person_household_id": households[mask],
                }
            ),
            **{
                e: pd.DataFrame({f"{e}_id": units})
                for e in US_SCHEMA.group_entities
                if e != "household"
            },
            "household": pd.DataFrame({"household_id": rows + 1}),
        }
        tax = tables["tax_unit"]
        for column in SOI_FILER_INPUTS:
            tax[column] = False
        tax[SOI_FILER_VARIABLE] = units != 101
        tax[self.income_column] = np.repeat(
            [100_000, 150_000, 200_000, 10_000_000], [99, 2, 99, 1]
        )[mask]
        weights = np.array([2.0, 3.0, 10.0, 1.0])[rows]
        return Frame(
            tables,
            US_SCHEMA,
            {"household": Weights(weights, WeightKind.CALIBRATED)},
        )


class _Engine:
    tax_benefit_system = SimpleNamespace(variables={SOI_FILER_VARIABLE: None})

    def __init__(self, frame):
        self.tax = frame.table("tax_unit")

    def calculate(self, variable, period):
        assert period == tool.release.PERIOD
        if variable == "adjusted_gross_income":
            return self.tax["test_income"]
        return self.tax[variable]

    def get_holder(self, variable):
        return SimpleNamespace(get_known_periods=lambda: ())


def _specs():
    for lower, upper in tool.BANDS:
        for measure, target in (("return_count", 200), ("adjusted_gross_income", 27e6)):
            meta = {
                "agi_lower_bound": str(lower),
                "agi_upper_bound": str(upper),
                "source_measure_id": measure,
            }
            yield SimpleNamespace(
                metadata={**meta, "requires_national_agi_class_rebase": "true"},
                value=target,
            )
            if lower > 1_000_000:
                continue
            tail = lower == 1_000_000
            for state in US_STATE_FIPS_TO_POSTAL:
                yield SimpleNamespace(
                    metadata={
                        **meta,
                        "agi_upper_bound": "inf" if tail else str(upper),
                        "state_fips": state,
                        "requires_state_agi_band_rebase": "true",
                    },
                    value=target * (5 if tail else 1) / 50,
                )


def test_filing_units_at_fixed_weights_and_suppression(monkeypatch):
    monkeypatch.setattr(tool.release, "_input_batch_engine", _Engine)
    results = [tool.report(_specs(), _Households(), size) for size in (1, 3, 4)]
    assert results[0] == results[1] == results[2]
    rows = results[0]["classes"]
    assert len(rows) == 16
    count, amount = rows[:2]
    # 99 * 2 + 1 * 3 returns, with 198 * 100,000 + 3 * 150,000 AGI.
    assert count["records"] == amount["records"] == 100
    assert count["estimate"] == 201.0000
    assert count["miss_percent"] == 0.5000
    assert amount["estimate"] == 20_250_000.0000
    assert amount["miss_percent"] == -25.0000
    # Even 99 filers weighted to 990 are fewer than 100 records.
    for row in rows[2:]:
        assert row["records"] == "fewer than 100 records"
        assert "estimate" not in row and "miss_percent" not in row
    comparisons = results[0]["state_comparisons"]
    assert len(comparisons) == 8
    assert comparisons[0]["state_sum"] == 204.0000
    assert comparisons[-2]["target"] == 1_000.0000
    assert comparisons[-2]["state_sum"] == 1_020.0000
    assert comparisons[-1]["target"] == 135_000_000.0000
    for row in comparisons:
        assert row["state_to_national"] == 1.0200
        assert "estimate" not in row


def test_incomplete_targets(monkeypatch):
    monkeypatch.setattr(tool.release, "_input_batch_engine", _Engine)
    specs = list(_specs())
    with pytest.raises(ValueError, match="Table 1.1"):
        tool.report(specs[1:], _Households(), 4)
    del specs[1]
    comparison = tool.report(specs, _Households(), 4)["state_comparisons"][0]
    assert comparison["missing_states"] == [next(iter(US_STATE_FIPS_TO_POSTAL))]
    assert "state_sum" not in comparison


@pytest.fixture(autouse=True)
def _formula_metadata(monkeypatch):
    # Stand in for the engine's variable declarations in engine-free tests.
    def computed(tables, *, period):
        return {"adjusted_gross_income"}.intersection(tables["tax_unit"])

    monkeypatch.setattr(
        tool.release,
        "_formula_owned_gate_adapter",
        lambda: SimpleNamespace(_engine_computed_columns=computed),
    )


def test_stored_agi_refused_before_engine(monkeypatch):
    reader = _Households()
    reader.income_column = "adjusted_gross_income"
    monkeypatch.setattr(
        tool.release, "_input_batch_engine", lambda frame: pytest.fail("engine started")
    )
    with pytest.raises(ValueError, match="Formula-owned.*adjusted_gross_income"):
        tool.report(_specs(), reader, 4)
