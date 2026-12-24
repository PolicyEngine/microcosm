"""By state: how much tax-return income sits on dependents in a public Microcosm US build beyond what they reported, and how
many children live in those families (microcosm#2105)? Totals only, no simulation.

    python -B by_state.py BUILD.h5|URL OUT.csv        needs routes.py and dependents_held.py beside it
    python -B by_state.py --selftest

Two kinds of record, counted apart (Social Security is left out of both):
  copies   CPS records with predicted tax-return income. excess = what a dependent holds less what the same person reported
  acs      Census records in a local file. predicted = every listed amount a dependent holds except wages and
           self-employment, which the Census asks. Some of it can be right, so this is not a measure of error
A family is touched when one of its dependents is off by more than $1,000 either way (copies), or holds more than $1,000 of
predicted income (acs). Few records stand behind a state in a national build: read the record counts first. Copies whose survey record isn't in the
file are left out of the excess and counted in their own columns.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dependents_held as d
from routes import FLOORED, SIGNED

ASKED = ("employment_income_before_lsr", "self_employment_income_before_lsr")
KEYS = ["person_household_id", "person_tax_unit_id", "person_source_id", "person_support_clone_index", "tax_unit_role_input", "age"]
d.STEP = 10_000


def tables(f):
    have = d.names(f, "person"); cols = [c for c in FLOORED + SIGNED if c in have and not c.startswith("social_security_")]
    print("not in this file:", [c for c in FLOORED + SIGNED if c not in have]); assert set(KEYS) <= set(have), [k for k in KEYS if k not in have]
    hk = [c for c in ("household_id", "household_weight", "state_fips", "household_source_id", "household_spine") if c in d.names(f, "household")]
    h = pd.concat(d.slices(f, "household", hk)).set_index("household_id"); h["acs"] = d.text(h.household_spine).str.startswith("acs").to_numpy() if "household_spine" in h else False
    cps, acs = [], []
    for p in d.slices(f, "person", KEYS + cols):
        m = h.reindex(p.person_household_id); assert not m.household_weight.isna().any(), "a person without a household"
        x = p[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype("float64"); role = d.text(p.tax_unit_role_input).str.upper(); assert role.isin(["HEAD", "SPOUSE", "DEPENDENT"]).all(), role.unique()[:5]
        b = pd.DataFrame(dict(unit=p.person_tax_unit_id.to_numpy(), dep=role.eq("DEPENDENT").to_numpy(), age=p.age.to_numpy(float), w=m.household_weight.to_numpy(float), state=m.state_fips.to_numpy(int)))
        a = m.acs.to_numpy(bool); b["held"] = x[[c for c in cols if c not in ASKED]].sum(axis=1).to_numpy(); acs.append(b[a])
        c = b[~a].drop(columns="held"); c["hs"], c["sid"], c["clone"] = m.household_source_id.to_numpy()[~a], p.person_source_id.to_numpy()[~a], p.person_support_clone_index.to_numpy(int)[~a]
        cps.append(pd.concat([c, x[~a]], axis=1))
    acs = pd.concat(acs, ignore_index=True); cps = pd.concat(cps, ignore_index=True)
    survey = cps[cps.clone == 0].set_index(["hs", "sid"]); assert survey.index.is_unique, "a survey person appears twice"
    q = cps[cps.clone > 0].reset_index(drop=True); twin = survey[cols].reindex(pd.MultiIndex.from_frame(q[["hs", "sid"]])).to_numpy(float); found = ~np.isnan(twin).any(1)
    whole = pd.Series(found).groupby(q.unit).transform("all").to_numpy(); print(f"copied people {len(q)}, matched to their survey record {whole.mean() if len(q) else 0:.4f}")
    q["held"], q["reported"] = q[cols].sum(axis=1), np.nan_to_num(twin).sum(1); q["gap"] = np.abs(q[cols].to_numpy(float) - np.nan_to_num(twin)).max(1); lost = q[~whole]; every = q; q = q[whole]
    survey_side = cps[cps.clone == 0].assign(held=lambda t: t[cols].sum(axis=1))
    everyone = lambda t: t.assign(b=t.held * t.w / 1e9).groupby("state").b.sum()
    out = pd.DataFrame(index=sorted(h.state_fips.astype(int).unique())); out.index.name = "state_fips"
    def put(name, s): out[name] = s.reindex(out.index).fillna(0)
    for name, t, off in (("copies", q, lambda t: t.gap > 1000), ("acs", acs, lambda t: t.held.abs() > 1000)):
        if not len(t): continue
        t = t.assign(hit=off(t).to_numpy() & t.dep.to_numpy(), kid=t.age < 18); dep = t[t.dep]; t["touched"] = t.groupby("unit").hit.transform("any"); k = t[t.kid]
        put(name + "_dependent_records", dep.groupby("state").size()); put(name + "_dependent_records_touched", dep[dep.hit].groupby("state").size())
        put(name + "_everyone_holds_b", everyone(t)); put(name + "_dependents_hold_b", everyone(dep))
        if name == "copies": r = (dep.reported * dep.w / 1e9).groupby(dep.state).sum(); put("copies_same_people_reported_b", r); out["copies_excess_b"] = out.copies_dependents_hold_b - out.copies_same_people_reported_b
        else: put("acs_under_15_hold_b", everyone(dep[dep.age < 15]))
        put(name + "_children_m", (k.w / 1e6).groupby(k.state).sum()); put(name + "_children_in_touched_families_m", (k.w[k.touched] / 1e6).groupby(k.state).sum())
    if len(every): put("copies_people", every.groupby("state").size()); put("copies_people_without_survey_record", lost.groupby("state").size()); put("copies_dependents_without_survey_record_hold_b", everyone(lost[lost.dep]))  # not in the counts above
    put("survey_dependents_hold_b", everyone(survey_side[survey_side.dep]))
    return out


def selftest():
    import h5py, tempfile
    h = pd.DataFrame(dict(household_id=[1, 2, 3], household_weight=[1e6, 2e6, 1e6], household_source_id=[7, 7, 9], state_fips=[48, 2, 2], household_spine=["asec_puf", "asec_puf", "acs_2024_1yr"]))
    p = pd.DataFrame(dict(person_household_id=[1, 1, 2, 2, 3, 3], person_tax_unit_id=[1, 1, 2, 2, 3, 3], person_source_id=[1, 2, 1, 2, 1, 2], person_support_clone_index=[0, 0, 1, 1, 0, 0], tax_unit_role_input=["HEAD", "DEPENDENT"] * 3,
                          age=[40.0, 16, 40, 16, 50, 9], employment_income_before_lsr=[5e4, 3e3, 0, 9e4, 1e4, 7e3], s_corp_income=[0.0, 0, 0, -2e3, 0, 6e4]))
    for layout in ("table", "fixed"):
        with tempfile.TemporaryDirectory() as t:
            with pd.HDFStore(t + "/x.h5", "w") as s:
                for k, v in (("household", h), ("person", p)): s.put(k, v, format=layout, data_columns=True if layout == "table" else None)
            with h5py.File(t + "/x.h5", "r") as f: o = tables(f)
        ak, tx = o.loc[2], o.loc[48]
        assert np.isclose(ak.copies_dependents_hold_b, 176) and np.isclose(ak.copies_same_people_reported_b, 6) and np.isclose(ak.copies_excess_b, 170) and np.isclose(ak.copies_children_in_touched_families_m, 2)
        assert np.isclose(ak.acs_dependents_hold_b, 60) and np.isclose(ak.acs_under_15_hold_b, 60) and np.isclose(ak.acs_children_in_touched_families_m, 1) and ak.acs_dependent_records_touched == 1
        assert np.isclose(tx.survey_dependents_hold_b, 3) and tx.copies_excess_b == 0 and ak.copies_people == 2 and ak.copies_people_without_survey_record == 0
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: selftest(); sys.exit()
    import h5py
    src = sys.argv[1]; f = h5py.File(d.Remote(src) if src.startswith("https://") else src, "r"); o = tables(f); o.round(5).to_csv(sys.argv[2])
    print("whole country"); print(o.sum().round(3).to_string()); sys.stdout.flush(); os._exit(0)
