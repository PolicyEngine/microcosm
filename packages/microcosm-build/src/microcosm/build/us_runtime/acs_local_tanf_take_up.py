"""Assign local ACS TANF take-up at state average-month family counts."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.acs_local_receipt_anchors import _public_assistance
from microcosm.build.us_runtime.acs_local_snap_take_up import (
    SnapMonthShare,
    _acs_draw_keys,
    _flags,
    _full_rate,
    _month_share,
    _origin_masks,
    _state_sums,
    _unit_states,
)
from microcosm.build.us_runtime.acs_local_take_up import US_TANF_TAKE_UP_OUTPUT_COLUMN
from microcosm.build.us_runtime.snap_state_take_up import _normalize_state_fips
from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.units import US_SCHEMA

ACS_LOCAL_TANF_TAKE_UP_COLUMN = US_TANF_TAKE_UP_OUTPUT_COLUMN
ACS_LOCAL_TANF_TAKE_UP_METHOD = "pap_then_market_income_at_state_residuals"
ACS_LOCAL_TANF_TAKE_UP_GATE_NAME = "acs_local_tanf_take_up_signal"
ACS_LOCAL_TANF_MONTH_SHARE_VARIABLE = "tanf_benefit_month_share"
_COLUMN = ACS_LOCAL_TANF_TAKE_UP_COLUMN
# Native ACS adjusted wages (WAGP) and net self-employment (SEMP).
MARKET_INCOME = ("employment_income_before_lsr", "self_employment_income_before_lsr")


def _ranking_inputs(frame, persons, ids, reviewed):
    fields = ["person_spm_unit_id", "AGEP", "PAP", *MARKET_INCOME]
    people = frame.table("person").loc[persons, fields]
    pap = _public_assistance(people)
    income = people.loc[:, list(MARKET_INCOME)].apply(pd.to_numeric)
    nulls = {c: int(n) for c, n in income.isna().sum().items() if n}
    if set(nulls) - set(reviewed):
        raise ValueError(f"Unreviewed blanks in ACS TANF market income: {nulls}")
    values = income.fillna(0).to_numpy(dtype=float).sum(axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite ACS TANF market income.")
    per_unit = (
        pd.DataFrame(
            {"pap": pap > 0, "income": values},
            index=people["person_spm_unit_id"].to_numpy(),
        )
        .groupby(level=0)
        .agg({"pap": "any", "income": "mean"})
        .reindex(ids)
    )
    return per_unit.pap.to_numpy(), per_unit.income.to_numpy(), nulls


def _digest(ids, flags):
    assignment = pd.DataFrame({"spm_unit_id": ids, _COLUMN: flags})
    hashes = pd.util.hash_pandas_object(assignment, index=False)
    return hashlib.sha256(hashes.to_numpy().tobytes()).hexdigest()


def _nearest_prefix(weights, residual):
    """Include a crossing unit only for a strict improvement."""
    cumulative = np.cumsum(weights)
    n = int(np.searchsorted(cumulative, residual))
    before = cumulative[n - 1] if n else 0.0
    if n < len(weights) and cumulative[n] - residual < residual - before:
        n += 1
    return n


def with_acs_local_tanf_take_up(
    frame: Frame,
    *,
    seed: int,
    state_targets: pd.DataFrame,
    benefit_month_share: SnapMonthShare,
    reviewed_income_nulls: Collection[str] = (),
) -> tuple[Frame, dict[str, Any]]:
    """Count donor participation first, then fill each state's ACS residual."""
    if frame.schema != US_SCHEMA:
        raise ValueError("ACS TANF take-up requires the US schema.")
    units = frame.table("spm_unit")
    people = frame.table("person")
    acs, persons = _origin_masks(frame)
    ids = units.loc[acs, "spm_unit_id"].to_numpy()
    households = people.loc[persons, "person_household_id"]
    if (
        not acs.any()
        or not np.array_equal(people.person_spm_unit_id.isin(ids), persons)
        or not np.array_equal(people.person_household_id.isin(households), persons)
    ):
        raise ValueError("ACS persons must fill whole SPM units and households.")
    flags, present = _flags(units[_COLUMN])
    if not present.all():
        raise ValueError(f"Incomplete {_COLUMN} before ACS TANF take-up.")
    weights = np.asarray(frame.resolve_weights("spm_unit").values, dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid TANF SPM unit weights.")
    states = _unit_states(frame)
    codes = _normalize_state_fips(state_targets["state_fips"].to_numpy())
    targets = pd.to_numeric(state_targets["target"]).to_numpy(dtype=float)
    if (
        len(set(codes)) != len(codes)
        or set(states) - set(codes)
        or not np.isfinite(targets).all()
        or (targets < 0).any()
    ):
        raise ValueError("Require one finite nonnegative TANF target per state.")
    keys = _acs_draw_keys(frame, acs)
    pap, income, nulls = _ranking_inputs(frame, persons, ids, reviewed_income_nulls)
    donor = ~acs
    donor_weights = weights[donor]
    if donor.any():
        donor_weights *= _month_share(
            benefit_month_share,
            ~persons,
            units=units.loc[donor, "spm_unit_id"].to_numpy(),
            label="donor TANF",
        )
    donor_domain = _state_sums(states[donor], donor_weights)
    donor_part = _state_sums(states[donor], donor_weights * flags[donor])
    shares = _month_share(benefit_month_share, persons, units=ids, label="ACS TANF")
    mass = weights[acs] * shares
    draws = stable_identity_uniforms(keys, seed=seed, salt=_COLUMN)
    original = flags[acs]
    assigned = np.zeros(len(ids), dtype=bool)
    rows = []
    by_state = pd.Series(states[acs]).groupby(states[acs]).indices
    for code, count in zip(codes, targets.tolist(), strict=True):
        part = donor_part.get(code, 0.0)
        residual = max(0.0, count - part)
        state = by_state.get(code, np.array([], dtype=int))
        eligible = state[shares[state] > 0]
        outside = state[shares[state] == 0]
        # PAP reporters tie. Income ranks only the remaining units. Ties go by
        # the unit's draw: the key itself sorts group quarters before homes.
        ranking = np.lexsort(
            (
                draws[eligible],
                np.where(pap[eligible], 0.0, income[eligible]),
                ~pap[eligible],
            )
        )
        ordered = eligible[ranking]
        domain = float(mass[ordered].sum())
        n = _nearest_prefix(mass[ordered], residual)
        selected = ordered[:n]
        assigned[selected] = True
        rate = _full_rate(count, donor_domain.get(code, 0.0) + domain)
        assigned[outside] = draws[outside] < rate
        reporters = int(pap[selected].sum())
        rows.append(
            {
                "state_fips": code,
                "official_families": count,
                "donor_families": part,
                "donor_domain_families": donor_domain.get(code, 0.0),
                "residual_target": residual,
                "domain_families": domain,
                "assigned_families": float(mass[selected].sum()),
                "short": domain < residual,
                "shortfall_families": max(0.0, residual - domain),
                "full_state_rate": rate,
                "assigned_units": n,
                "assigned_pap": reporters,
                "assigned_no_pap": n - reporters,
                "off_domain_assigned": int(assigned[outside].sum()),
                "changed_units": int((original[state] != assigned[state]).sum()),
                "last_mass": float(mass[selected[-1]]) if n else 0.0,
                "next_mass": float(mass[ordered[n]]) if n < len(ordered) else 0.0,
            }
        )
    flags[acs] = assigned
    updated = copy_for_pandas_writes(units)
    updated[_COLUMN] = flags
    return frame.replace_tables(spm_unit=updated), {
        "method": ACS_LOCAL_TANF_TAKE_UP_METHOD,
        "assigned_sha256": _digest(ids, assigned),
        "market_income": list(MARKET_INCOME),
        "reviewed_income_nulls": nulls,
        "seed": int(seed),
        "engine_prepass": {"variable": ACS_LOCAL_TANF_MONTH_SHARE_VARIABLE},
        "states": rows,
    }


def acs_local_tanf_take_up_assignment(frame: Frame) -> pd.DataFrame:
    acs, _ = _origin_masks(frame)
    units = frame.table("spm_unit")
    flags, present = _flags(units.loc[acs, _COLUMN])
    if not present.all():
        raise ValueError(f"Incomplete ACS {_COLUMN}.")
    ids = units.loc[acs, "spm_unit_id"].to_numpy()
    return pd.DataFrame({"spm_unit_id": ids, _COLUMN: flags})


def with_recorded_acs_local_tanf_take_up(
    frame: Frame, recorded: pd.DataFrame, *, assigned_sha256: str
) -> Frame:
    acs, _ = _origin_masks(frame)
    units = frame.table("spm_unit")
    ids = units.loc[acs, "spm_unit_id"].to_numpy()
    if (
        not {"spm_unit_id", _COLUMN}.issubset(recorded)
        or not np.array_equal(ids, recorded["spm_unit_id"])
        or recorded[_COLUMN].dtype != bool
        or _digest(ids, recorded[_COLUMN].to_numpy()) != assigned_sha256
    ):
        raise ValueError("Recorded ACS TANF assignment does not match units or digest.")
    flags, present = _flags(units[_COLUMN])
    if not present[~acs].all():
        raise ValueError(f"Incomplete donor {_COLUMN}.")
    flags[acs] = recorded[_COLUMN].to_numpy()
    updated = copy_for_pandas_writes(units)
    updated[_COLUMN] = flags
    return frame.replace_tables(spm_unit=updated)


def acs_local_tanf_take_up_signal_gate(
    frame: Frame,
    *,
    receipt: Mapping[str, Any] | None,
    residual_relative_tolerance: float,
) -> GateResult:
    """Check assignment identity, state arithmetic and nearest-prefix rounding."""
    failures = []
    try:
        if not receipt or receipt.get("method") != ACS_LOCAL_TANF_TAKE_UP_METHOD:
            raise ValueError("Missing ACS TANF receipt or wrong method.")
        assignment = acs_local_tanf_take_up_assignment(frame)
        ids = assignment.spm_unit_id.to_numpy()
        if _digest(ids, assignment[_COLUMN].to_numpy()) != receipt["assigned_sha256"]:
            failures.append("ACS TANF flags differ from assignment.")
        rows = receipt["states"]
        codes = {row["state_fips"] for row in rows}
        states = _unit_states(frame)
        acs, _ = _origin_masks(frame)
        assigned_counts = _state_sums(states[acs], assignment[_COLUMN].to_numpy())
        if len(codes) != len(rows) or set(states) - codes:
            failures.append("Missing or duplicate TANF state receipts.")
        for row in rows:
            count = row["official_families"]
            donor = row["donor_families"]
            domain = row["domain_families"]
            residual = max(0.0, count - donor)
            assigned = row["assigned_families"]
            gap = residual - assigned
            tol = residual_relative_tolerance * max(1.0, count)
            donor_domain = row["donor_domain_families"]
            rate = _full_rate(count, donor_domain + domain)
            if (
                not np.isfinite([count, donor, donor_domain, domain, assigned]).all()
                or not 0 <= donor <= donor_domain + tol
                or min(count, domain, row["last_mass"], row["next_mass"]) < 0
                or row["assigned_units"] + row["off_domain_assigned"]
                != assigned_counts.get(row["state_fips"], 0)
                or not abs(row["residual_target"] - residual) <= tol
                or not abs(row["full_state_rate"] - rate) <= residual_relative_tolerance
                or row["short"] != (domain < residual)
                or not abs(row["shortfall_families"] - max(0.0, residual - domain))
                <= tol
                or not 0 <= assigned <= domain + tol
                or (domain < residual and abs(domain - assigned) > tol)
                or (domain >= residual and gap > row["next_mass"] / 2 + tol)
                or -gap > row["last_mass"] / 2 + tol
                or row["assigned_pap"] + row["assigned_no_pap"] != row["assigned_units"]
            ):
                failures.append(
                    f"Invalid TANF assignment in state {row['state_fips']}."
                )
    except (KeyError, TypeError, ValueError) as exc:
        failures.append(str(exc))
    return GateResult(
        name=ACS_LOCAL_TANF_TAKE_UP_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details={},
    )
