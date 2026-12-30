"""Restore traditional workplace deferrals after the return wage is pinned."""

import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.support_provenance import (
    puf_tax_detail_clone_mask,
    support_channel_column,
    support_clone_index_column,
)
from microcosm.build.us_runtime.unit_placement import (
    TAX_UNIT_ROLE_COLUMN,
    tax_unit_filer_mask,
)
from microcosm.frame import Frame

RETURN_WAGE = "puf_return_wage"
GROSS_WAGE = "employment_income_before_lsr"


@lru_cache
def _limits(year: int):
    from policyengine_us import CountryTaxBenefitSystem

    return (
        CountryTaxBenefitSystem()
        .parameters(f"{year}-01-01")
        .gov.irs.gross_income.retirement_contributions
    )


def restore_puf_wages(frame: Frame, year: int) -> tuple[Frame, dict[str, object]]:
    """Rebuild from the saved wage, including on a second retirement draw."""
    person = frame.table("person").copy()
    if RETURN_WAGE not in person:
        person[RETURN_WAGE] = person[GROSS_WAGE]
    hashes = {}

    def record(name: str) -> pd.Series:
        values = person[name]
        bits = pd.util.hash_pandas_object(values, index=False).to_numpy("<u8")
        hashes[name] = hashlib.sha256(bits.tobytes()).hexdigest()
        return values

    def numeric(name: str) -> np.ndarray:
        values = record(name).to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite PUF wage input {name}")
        return values

    record("person_id")
    for column in (
        support_clone_index_column("person"),
        support_channel_column("person"),
    ):
        if column in person:
            record(column)
    copies = puf_tax_detail_clone_mask(person, entity="person")
    wage = numeric(RETURN_WAGE)
    eligible = copies & tax_unit_filer_mask(record(TAX_UNIT_ROLE_COLUMN)) & (wage > 0)
    age = numeric("age")
    policy = _limits(year)
    catch_up = policy.catch_up
    limit = getattr(policy.limit, "401k") + np.where(
        age >= catch_up.age_threshold, catch_up.limit.k401.calc(age), 0
    )

    # Mirror elective_deferral_contribution_scale. The retirement forest
    # produces both 401(k) columns. The engine defaults absent 403(b)s to zero.
    total = np.zeros(len(person))
    traditional = np.zeros(len(person))
    for plan in ("401k", "403b"):
        for kind in ("traditional", "roth"):
            name = f"{kind}_{plan}_contributions_desired"
            if plan == "403b" and name not in person:
                continue
            desired = numeric(name)
            if (desired < 0).any():
                raise ValueError(f"Negative PUF wage input {name}")
            total += desired
            if kind == "traditional":
                traditional += desired
    scale = np.minimum(limit / np.maximum(total, 1), 1)
    added = np.where(eligible, traditional * scale, 0)
    person[GROSS_WAGE] = wage + added
    receipt = {
        "year": year,
        "people": int(np.count_nonzero(added)),
        "amount_added": float(added.sum()),
        "input_sha256": hashes,
    }
    person.attrs["puf_wage_add_back"] = receipt
    return frame.replace_tables(person=person), receipt
