"""Shared by the steps: reads the public 17 December 2026 national build in blocks of whole households."""
import h5py, numpy as np, pandas as pd
BLOCKS, OUT6 = 12, ["charitable_cash_donations", "charitable_non_cash_donations", "home_mortgage_interest", "investment_interest_expense", "casualty_loss", "unreimbursed_business_employee_expenses"]


def reader(path):
    f = h5py.File(path, "r")

    def rows(table, keep=None, columns=None):
        t = f[table]["table"]; keep = np.ones(t.shape[0], bool) if keep is None else keep
        names = columns or [c for c in t.dtype.names if c != "index"]; parts = []
        for a in range(0, t.shape[0], 10_000):
            m = keep[a:a + 10_000]
            if m.any():
                x = t[a:a + 10_000][m]; parts.append({c: x[c].copy() for c in names})
        out = {c: np.concatenate([p[c] for p in parts]) for c in names}
        return pd.DataFrame({c: np.char.decode(v, "utf-8").astype(object) if v.dtype.kind == "S" else v for c, v in out.items()})
    return rows


def index(rows):
    """Households, the household row of each person, the flagged head of each household and the block of each household."""
    hh = rows("household", columns=["household_id", "state_fips", "tenure_type", "household_support_channel", "household_support_clone_index", "household_source_id", "household_weight"])
    pp = rows("person", columns=["person_id", "person_household_id", "is_household_head", "real_estate_taxes"])
    ph = pd.Series(np.arange(len(hh)), index=hh.household_id.values).loc[pp.person_household_id.values].values
    head = pp.is_household_head.values.astype(bool); assert (np.bincount(ph[head], minlength=len(hh)) == 1).all(), "not one flagged head a household"
    hh["owner"] = hh.tenure_type.astype(str).str.startswith("OWNED").values
    hh["tax"] = np.bincount(ph, pp.real_estate_taxes.values.astype(float), minlength=len(hh))
    return hh, pp, ph, np.flatnonzero(head)[np.argsort(ph[head])], np.arange(len(hh)) * BLOCKS // len(hh)
