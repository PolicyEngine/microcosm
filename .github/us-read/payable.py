"""Measure annual TANF and the months paid by state programs for one block."""
import inspect
import sys
from pathlib import Path

import numpy as np

YEAR = 2024
PAYABLE = "tanf_if_takes_up"


def calculate(sim, name, period=YEAR, **kwargs):
    result = np.asarray(sim.calculate(name, period, **kwargs), dtype=float)
    assert result.ndim == 1 and np.isfinite(result).all(), name
    return result


def programs(variables):
    """Read the model's own list from the formula namespace and verify the definition periods."""
    for name in ("tanf", PAYABLE):
        assert variables[name].definition_period == "year"
    var = variables[PAYABLE]
    names = getattr(var, "adds", None)
    if not names:
        formulas = getattr(var, "formulas", {}) or {}
        candidates = {tuple(ns["STATE_TANF_VARIABLES"])
                      for f in (*formulas.values(), getattr(var, "formula", None)) if callable(f)
                      for ns in (inspect.unwrap(f).__globals__,)
                      if "STATE_TANF_VARIABLES" in ns}
        assert len(candidates) == 1
        names = candidates.pop()
    assert len(names) == len(set(names)) == 51
    annual = {k for k in names if variables[k].definition_period == "year"}
    monthly = {k for k in names if variables[k].definition_period == "month"}
    assert annual == {"ca_tanf", "co_tanf", "nc_tanf"} and len(monthly) == 48
    return annual, monthly


def shares(sim, payable):
    variables = sim.tax_benefit_system.variables
    annual, monthly = programs(variables)
    dollars = np.zeros_like(payable)
    months = np.zeros(len(payable), dtype=int)
    for name in sorted(annual | monthly):
        # Never request either national variable by month. Each state has its own period.
        periods = [YEAR] if name in annual else [f"{YEAR}-{m:02d}" for m in range(1, 13)]
        kwargs = {} if variables[name].entity.key == "spm_unit" else {"map_to": "spm_unit"}
        count = np.zeros_like(months)
        for period in periods:
            amount = calculate(sim, name, period, **kwargs)
            assert amount.shape == payable.shape and (amount >= 0).all(), name
            count += amount > 0
            dollars += amount
        assert not ((count > 0) & (months > 0)).any(), "paid by multiple state programs"
        months += count * (12 if name in annual else 1)
    assert np.array_equal(months > 0, payable > 0) and (months <= 12).all()
    # Allow the model's float32 accumulation over 12 monthly payments.
    np.testing.assert_allclose(dollars, payable, rtol=12 * np.finfo(np.float32).eps, atol=0)
    return months / 12


def checked_cash(sim, frame):
    from blocks import FLAG

    flag = calculate(sim, FLAG)
    assert np.array_equal(flag, frame.table("spm_unit")[FLAG])
    payable, paid = calculate(sim, PAYABLE), calculate(sim, "tanf")
    assert (payable >= 0).all() and np.array_equal(paid, payable * flag)
    return payable, paid


def engine_pass(frame, measure):
    """Run a bounded simulation, returning SPM arrays in original order even for split households."""
    from blocks import positions
    import build_us_fiscal_refresh_release as fiscal
    from microcosm.build.us_runtime.household_batches import (
        checked_batch_engine, collect_batch_garbage, household_position_batches,
        select_households_by_position,
    )
    from policyengine_us import Microsimulation

    u = frame.table("spm_unit")
    h = frame.table("household")
    seen = np.zeros(len(u), bool)
    output = {}
    batches = tuple(household_position_batches(len(h), 5000))
    for b, homes in enumerate(batches):
        part = select_households_by_position(frame, homes)
        idx = positions(u.spm_unit_id, part.table("spm_unit").spm_unit_id)
        assert len(np.unique(idx)) == len(idx) and not seen[idx].any()
        seen[idx] = True
        assert np.array_equal(part.table("household").household_id, h.household_id.to_numpy()[homes])
        sim = Microsimulation(
            dataset=fiscal._dataset_from_frame(part, assert_no_formula_owned_columns=False, period_only=True),
            spm={"geography_kind": "county"},
        )
        with checked_batch_engine(
            sim, refuse_population_aggregates=True, batch=b + 1, batches=len(batches),
            work="TANF and child poverty", remedy="so these estimates cannot be combined.",
        ):
            for e in ("household", "spm_unit", "person"):
                key = f"{e}_id"
                assert np.array_equal(np.asarray(sim.calculate(key, YEAR)), part.table(e)[key]), key
            arrays = measure(sim, part)
            if not output:
                output = {name: np.empty(len(u), float) for name in arrays}
            assert output.keys() == arrays.keys()
            for name, values in arrays.items():
                assert values.shape == idx.shape and np.isfinite(values).all()
                output[name][idx] = values
        del sim, part
        collect_batch_garbage()
    assert seen.all()
    return output


def measure(sim, part):
    payable, paid = checked_cash(sim, part)
    return dict(payable=payable, paid=paid, share=shares(sim, payable))


if __name__ == "__main__":
    from blocks import load

    chunk, low, units, _ = load(Path(sys.argv[1]), int(sys.argv[3]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    units.assign(**engine_pass(chunk.frame, measure)).to_parquet(out / f"units-{low:07d}.parquet", index=False)
