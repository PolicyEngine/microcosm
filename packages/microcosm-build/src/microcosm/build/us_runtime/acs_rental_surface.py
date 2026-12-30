"""Bind the rental adjustment to the release's state SOI rows and design."""

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_local_rental import PARTS, adjust_rent
from microcosm.build.us_runtime.acs_own_investment import _answered
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.calibrate import default_target_loss_scales

RENT = "rent_and_royalty_net_income_less_loss"
AGI = "adjusted_gross_income"


def state_rows(specs):
    """Select the all-income, all-status dollar totals, excluding return counts."""
    rows = {}
    for index, spec in enumerate(specs):
        meta = spec.metadata
        variable = meta.get("source_variable")
        if (
            spec.family == "irs_soi"
            and meta.get("ledger_geography_level") == "state"
            and variable in (RENT, AGI)
            and meta.get("measure_mode") == "sum"
            and meta.get("agi_lower_bound") == "-inf"
            and meta.get("agi_upper_bound") == "inf"
            and meta.get("filing_status") == "All"
            and meta.get("taxable_only") != "true"
            and meta.get("itemized_only") != "true"
        ):
            key = int(meta["state_fips"]), variable
            if key in rows:
                raise ValueError(f"Ambiguous state SOI total {key}.")
            rows[key] = index
    if not any(variable == RENT for _, variable in rows):
        raise ValueError("The rental step needs state SOI rental totals.")
    return rows


def rental_inputs(frame, specs, cap, filed, engine_rent):
    """Mask tax units before collapsing into the solver's float32 household row."""
    rows = state_rows(specs)
    people = frame.table("person")
    homes = frame.table("household")
    units = frame.table("tax_unit")
    unit = pd.Index(units.tax_unit_id).get_indexer(people.person_tax_unit_id)
    home = pd.Index(homes.household_id).get_indexer(people.person_household_id)
    if (unit < 0).any() or (home < 0).any():
        raise ValueError("Missing rental membership.")
    unit_home = np.full(len(units), -1)
    unit_home[unit] = home
    if (unit_home < 0).any() or not np.array_equal(unit_home[unit], home):
        raise ValueError("Rental tax units must nest in households.")
    amounts = np.bincount(unit, weights=engine_rent, minlength=len(units))
    stored = np.bincount(
        unit_home, weights=amounts * filed, minlength=len(homes)
    ).astype(np.float32)
    states = homes.state_fips.to_numpy(dtype=int)
    design = np.asarray(frame.weights_for("household").values, dtype=float)
    targets = {}
    for (state, variable), index in rows.items():
        if variable != RENT:
            continue
        if (state, AGI) not in rows:
            raise ValueError(f"Missing state AGI target for {state}.")
        target = float(specs[index].value)
        selected = states == state
        start = float(stored[selected] @ design[selected])
        reach = cap * default_target_loss_scales(np.array([target]))[0]
        targets[state] = target, start, reach, float(specs[rows[state, AGI]].value)
    acs = homes.household_spine.to_numpy()[home] == ACS_2024_1YR_SPINE
    eligible = np.zeros(len(people), dtype=bool)
    eligible[_answered(people, np.flatnonzero(acs))] = True
    return states[home], design[home], eligible, targets, filed[unit]


def with_adjusted_rent(full, sample, inputs):
    """Put the sampled people's new split back in the full staging order."""
    people = sample.table("person")
    updated, receipt = adjust_rent(people[list(PARTS)], *inputs)
    original = full.table("person")
    positions = pd.Index(original.person_id).get_indexer(people.person_id)
    if (positions < 0).any() or not people.person_id.is_unique:
        raise ValueError("Rental sample does not match staging.")
    changes = {}
    for name in PARTS[:5]:
        values = original[name].to_numpy(dtype=float, copy=True)
        values[positions] = updated[name].to_numpy(dtype=float)
        changes[name] = values
    return full.with_columns("person", **changes), receipt


def check_final_reach(specs, matrix, weights, targets):
    """Use actual post-take-up rows, including any changes in filing."""
    rows = state_rows(specs)
    estimates = matrix @ weights
    for state, (target, start, reach, _) in targets.items():
        end = estimates[rows[state, RENT]]
        if abs(start - target) <= reach and not abs(end - target) <= reach:
            raise ValueError(f"State {state} moved out of rental reach.")
