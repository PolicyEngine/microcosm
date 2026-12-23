"""Cut the public local-area file into blocks of whole households, with stand-in property tax amounts beside the stored ones.

usage: cut.py <file.h5> <out folder>. Prints names, row counts and pass or fail only: the log is public.
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd

UNITS = ("tax_unit", "spm_unit", "family", "marital_unit")
ASEC, ACS = "asec_puf", "acs_2024_1yr"
N_ASEC, N_ACS, BLOCKS = 345_942, 1_529_668, {ASEC: 12, ACS: 52}
CHUNK, MIN_DONORS = 250_000, 30
INCOME = ("employment_income_before_lsr", "self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr", "farm_operations_income",
          "partnership_income", "s_corp_income", "farm_rent_income", "social_security_retirement", "social_security_disability", "social_security_survivors", "social_security_dependents",
          "taxable_private_pension_income", "tax_exempt_private_pension_income", "taxable_public_pension_income", "tax_exempt_public_pension_income",
          "taxable_ira_distributions", "taxable_interest_income", "tax_exempt_interest_income", "qualified_dividend_income", "non_qualified_dividend_income",
          "rental_income", "unemployment_compensation")


def by_income(income, ids, seed):
    """Order by income. Equal incomes go in a random order fixed by household id, so the file's own order never matters."""
    key = pd.util.hash_array(ids.astype(np.int64).astype(np.uint64) + np.uint64(seed * 0x9E3779B97F4A7C15 % 2**64)); return np.lexsort((key, income))


def pick(weight, donor_weight, half, rng):
    """For each household in income order, a donor near its rank. Over all the households' weight, every donor's chance is its share of the donors' weight."""
    top = np.cumsum(weight); rank = (top - rng.uniform(0, 1, len(weight)) * weight) / weight.sum()      # anywhere in the stretch of ranks it stands for
    u = np.abs(rank + rng.uniform(-half, half, len(rank))); u = np.where(u > 1, 2 - u, u)          # turned back at the ends, not piled up there
    return np.minimum(np.searchsorted(np.cumsum(donor_weight) / donor_weight.sum(), u, side="right"), len(donor_weight) - 1)


def draw(hh, seed):
    """A donor's amount for every owner household from the national file, by income rank in its district and age group."""
    rng, got = np.random.default_rng(seed), np.zeros(len(hh)); levels = {"district": 0, "state": 0, "nation": 0}
    own = hh.owner.values & (hh.weight.values > 0); nat, don = own & (hh.spine.values == ASEC), own & (hh.spine.values == ACS)
    at, n_at = np.flatnonzero(don), np.flatnonzero(nat); inc, ids, w = hh.income.values, hh.household_id.values, hh.weight.values
    groups = {"district": hh[don].groupby(["district", "old"]).indices, "state": hh[don].groupby(["state", "old"]).indices, "nation": hh[don].groupby(["spine", "old"]).indices}
    for (district, old), rows in sorted(hh[nat].groupby(["district", "old"]).indices.items()):
        g = n_at[rows]; none = np.empty(0, int)
        for level, key in (("district", (district, old)), ("state", (hh.state.values[g[0]], old)), ("nation", (ACS, old))):
            d = groups[level].get(key, none)
            if len(d) >= MIN_DONORS: break
        assert len(d) >= MIN_DONORS, "no donors for an age group"
        levels[level] += 1; d = at[d]; o, q = by_income(inc[g], ids[g], seed), by_income(inc[d], ids[d], seed); wo = w[g][o]
        i = pick(wo, w[d][q], min(0.25, max(0.05, 15 / len(d))), rng); got[g[o]] = hh.tax.values[d][q][i]
    return got, levels


def versions(hh):
    """Household property tax in each version of the file, and notes for the sealed results."""
    nat = hh.owner.values & (hh.spine.values == ASEC); don = hh.owner.values & (hh.spine.values == ACS); zero = nat & (hh.tax.values == 0)
    code, _ = pd.factorize(hh.district, sort=True); n = code.max() + 1; w, tax = hh.weight.values, hh.tax.values
    line = np.argsort(hh.household_id.values)                                          # added up in one fixed order, so rounding never depends on the file's
    total = lambda v, m: np.bincount(code[line][m[line]], (v * w)[line][m[line]], minlength=n)
    acs_w = total(np.ones(len(hh)), don); assert (acs_w > 0).all(), "a district has no ACS owner"
    room = total(tax, don) / acs_w * total(np.ones(len(hh)), nat) - total(tax, nat)   # dollars left under the ACS average
    room[np.abs(room) <= 1e-9 * total(tax, don)] = 0
    out, notes = {}, {"districts": int(n), "districts_already_above": int((room < 0).sum())}
    for name, seed in (("matched", 0), ("matched_seed1", 1)):
        got, levels = draw(hh, seed); filled = total(got, zero)
        scale = np.clip(np.divide(np.maximum(room, 0), filled, out=np.ones(n), where=filled > 0), 0, 1)
        out[name] = np.where(zero, got * scale[code], tax); put = zero & (got > 0); add = lambda v, m: float(v[line][m[line]].sum()); part = lambda a, b: a / b if b > 0 else None
        notes[name] = {"donor_groups": levels, "districts_scaled_down": int((scale < 1).sum()), "share_of_owners_with_none_reduced": part(add(w, put & (scale[code] < 1)), add(w, zero)),
                       "share_of_owners_with_none_left_at_zero_by_scaling": part(add(w, put & (scale[code] == 0)), add(w, zero)), "share_of_drawn_dollars_kept": part(add(out[name] * w, put), add(got * w, put))}
        assert (total(out[name], nat) - total(tax, nat) <= np.maximum(room, 0) * (1 + 1e-9) + 1e-3).all(), "a district ended above its ACS average"
        if seed == 0:
            out["all_unscaled"] = np.where(zero, got, tax); out["survey_half"] = np.where(zero & (hh.channel.values == "asec"), got, tax)
    return out, notes


def main(path, out):
    os.makedirs(out, exist_ok=True)
    with pd.HDFStore(path, "r") as s:
        house = s["household"].reset_index(drop=True)
        hid = house.household_id.values; assert house.household_id.notna().all(), "a household has no id"; pos = pd.Series(np.arange(len(hid)), index=hid); assert pos.index.is_unique
        spine = house.household_spine.astype(str).values; assert (spine == ASEC).sum() == N_ASEC and (spine == ACS).sum() == N_ACS and len(hid) == N_ASEC + N_ACS, "row types"
        first = s.select("person", start=0, stop=10); used = [c for c in INCOME if c in first.columns]; print("income columns", used); print("person id columns", [c for c in first.columns if c.endswith("_id")]); assert {"employment_income_before_lsr", "self_employment_income_before_lsr", "partnership_income", "s_corp_income", "social_security_retirement"} <= set(used)
        keep = ["person_id", "person_household_id", "age", "is_household_head", "real_estate_taxes", *[f"person_{u}_id" for u in UNITS], *used]
        parts, seen = [], 0
        while True:
            c = s.select("person", start=seen, stop=seen + CHUNK)
            if not len(c): break
            parts.append(c[keep].copy()); seen += len(c)
        people = pd.concat(parts, ignore_index=True); del parts; assert len(people) == 4_305_926 and people.person_id.is_unique and people.person_id.notna().all(), "person rows"
        ph = pos.loc[people.person_household_id.values].values; n = len(hid)
        head = people.is_household_head.fillna(False).values.astype(bool); flagged = np.bincount(ph[head], minlength=n); print("households by flagged heads", {k: np.bincount(np.minimum(flagged[spine == k], 3), minlength=4).tolist() for k in (ASEC, ACS)}); assert (flagged[spine == ASEC] == 1).all(), "a household from the national file hasn't one flagged head"
        tax = people.real_estate_taxes.values.astype(float); assert np.isfinite(tax).all() and (tax >= 0).all(); print("people with an amount who aren't the head", int(((tax > 0) & ~head).sum()))
        income = np.nan_to_num(people[used].to_numpy(dtype=float)).sum(axis=1)
        hh = pd.DataFrame({"household_id": hid, "spine": spine, "channel": house.household_support_channel.astype(str).values, "district": house.congressional_district_geoid.astype(str).values, "state": house.state_fips.astype(int).values,
                           "owner": house.tenure_type.astype(str).str.startswith("OWNED").values, "old": np.bincount(ph, people.age.values >= 65, minlength=n) > 0,
                           "income": np.bincount(ph, income, minlength=n), "tax": np.bincount(ph, tax, minlength=n), "weight": house.household_weight.values.astype(float)})
        assert np.isfinite(hh.weight).all() and (hh.weight >= 0).all(); print("row types and channels", hh.groupby(["spine", "channel"]).size().to_dict())
        amounts, notes = versions(hh); print("fill pass")
        block = np.empty(n, int); base = 0
        for name, k in BLOCKS.items():
            at = np.flatnonzero(spine == name); block[at] = base + np.arange(len(at)) * k // len(at); base += k
        heads = np.full(n, -1); heads[ph[head]] = np.flatnonzero(head); extra = {}          # a fill sits on the flagged head; survey rows are never filled
        for name, v in amounts.items():
            t = tax.copy(); changed = v != hh.tax.values; assert not (changed & ((spine != ASEC) | (hh.tax.values > 0) | ~hh.owner.values)).any(); t[heads[changed]] = v[changed]; extra[name] = t
        hh.assign(block=block, people=np.bincount(ph, minlength=n), **{f"tax_{k}": v for k, v in amounts.items()}).to_parquet(f"{out}/households.parquet", compression="zstd")
        dirs = [f"{out}/block-{b:02d}" for b in range(base)]; [os.makedirs(d, exist_ok=True) for d in dirs]
        for b, d in enumerate(dirs): house[block == b].to_parquet(f"{d}/household-000.parquet", compression="zstd")
        pb = block[ph]
        for i, a in enumerate(range(0, len(people), CHUNK)):
            c = s.select("person", start=a, stop=a + CHUNK).reset_index(drop=True); assert (c.person_household_id.values == people.person_household_id.values[a:a + CHUNK]).all()
            c = pd.concat([c, pd.DataFrame({f"fill_{k}": v[a:a + CHUNK] for k, v in extra.items()})], axis=1)
            for b in np.unique(pb[a:a + CHUNK]): c[pb[a:a + CHUNK] == b].to_parquet(f"{dirs[b]}/person-{i:03d}.parquet", compression="zstd")
        for u in UNITS:
            t = s[u].reset_index(drop=True); link = pd.DataFrame({"u": people[f"person_{u}_id"].values, "h": ph, "b": pb}).drop_duplicates(); assert link.u.notna().all() and link.u.is_unique, f"a {u} spans two households"
            assert t[f"{u}_id"].is_unique and np.array_equal(np.sort(t[f"{u}_id"].values), np.sort(link.u.values)), f"{u} rows and people don't match"
            ub = pd.Series(link.b.values, index=link.u.values).loc[t[f"{u}_id"].values].values
            for b in np.unique(ub): t[ub == b].to_parquet(f"{dirs[b]}/{u}-000.parquet", compression="zstd")
    json.dump({"income_columns": used, "fill": notes, "blocks": base, "people": len(people), "households": n, "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}, open(f"{out}/cut.json", "w"), indent=1)
    print("blocks", base, "pass")


if __name__ == "__main__":
    main(*sys.argv[1:3])
