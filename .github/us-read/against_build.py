"""The kit's draw must be the build's. Runs both on made-up families: against_build.py, in an
environment whose microcosm has acs_local_tanf_take_up (branch codex/local-tanf-targets)."""
import numpy as np
import pandas as pd

from blocks import FLAG, survey
from common import ACS, DONOR, Layout
from draw import SEED, choose

CENTS = np.float32(1.0032841)  # The ACS adjusts each amount by its own factor, so the means aren't round numbers.

from microcosm.build.us_runtime.acs_local_tanf_take_up import with_acs_local_tanf_take_up
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights


def families(rng, n):
    """Homes with one or two units, one to five people, every kind of answer, ties in income."""
    states = np.r_[[6, 36, 48], rng.choice([6, 36, 48], n - 3)]
    donor = rng.random(n) < .3
    serial = [f"2024{'GQ' if rng.random() < .2 else 'HU'}{i:07d}" for i in rng.permutation(n)]
    home = pd.DataFrame(dict(
        household_id=np.arange(1, n + 1), SERIALNO=serial, state_fips=states,
        household_source_id=np.arange(n), household_support_clone_index=0))
    unit_home = np.repeat(np.arange(n), rng.integers(1, 3, n))
    m = len(unit_home)
    unit = pd.DataFrame(dict(
        spm_unit_id=np.arange(1, m + 1), spm_unit_source_id=np.arange(m), spm_unit_support_clone_index=0,
        receives_tanf=False, **{FLAG: rng.random(m) < .4}))
    who = np.repeat(np.arange(m), rng.integers(1, 6, m))
    p = len(who)
    age = rng.integers(0, 80, p)
    order = pd.Series(unit_home[who]).groupby(unit_home[who]).cumcount().to_numpy() + 1
    acs = ~donor[unit_home[who]]
    pap = np.where(age < 15, np.nan, np.where(rng.random(p) < .06, rng.integers(1, 9000, p), 0))
    person = pd.DataFrame(dict(
        person_id=np.arange(1, p + 1), person_household_id=unit_home[who] + 1, person_spm_unit_id=who + 1,
        SPORDER=order, AGEP=age, age=age, PAP=np.where(acs, pap, np.nan),
        employment_income_before_lsr=np.where(age < 15, 0., rng.choice([0., 0., 5000., 12000., 40000.], p) * CENTS),
        self_employment_income_before_lsr=np.where(age < 15, 0., rng.choice([0., 0., 0., -3000., 2500.], p) * CENTS),
        is_household_head=order == 1, A_SPOUSE=0, RELSHIPP=np.where(order == 1, 20, 25), CIT=1, ssn_card_type="CITIZEN"))
    tables = {"person": person, "spm_unit": unit, "household": home}
    for entity, where in (("person", unit_home[who]), ("spm_unit", unit_home), ("household", np.arange(n))):
        tables[entity][spine_column(entity)] = np.where(donor[where], DONOR, ACS)
    for entity in US_SCHEMA.entities:
        if entity not in tables:
            person[f"person_{entity}_id"] = person.person_id
            tables[entity] = pd.DataFrame({f"{entity}_id": person.person_id})
    weights = Weights(rng.gamma(2., 60., n), WeightKind.CALIBRATED)
    return Frame(tables, US_SCHEMA, {"household": weights}), unit_home


def compare(frame, uh, share, goals):
    """Both draws on one set of families. goals: official families by state. Every flag must be the same."""
    units, _, _ = survey(frame, uh)
    units = units.assign(share=share, payable=share * 5000.)
    units["paid"] = units.payable * units.old
    w = frame.weights_for("household").values
    table = frame.table("household")
    h = pd.DataFrame(dict(household_id=table.household_id, state_fips=table.state_fips, w0=w, w_end=w,
                          household_spine=table.household_spine, household_source_id=table.household_source_id,
                          household_support_clone_index=0))
    goal = goals(pd.Series(w[uh] * share).groupby(units.state).sum())
    layout = Layout(homes=len(h), size=len(h), units=len(units), states=tuple(sorted(goal)))
    flag, _ = choose(h, units, dict(families=goal, dollars=goal), layout)
    by_unit = pd.Series(share, index=units.spm_unit_id)

    def months(mask, overrides):
        return by_unit.loc[frame.table("person").loc[mask, "person_spm_unit_id"].unique()]

    built, receipt = with_acs_local_tanf_take_up(
        frame, seed=SEED, benefit_month_share=months,
        state_targets=pd.DataFrame(dict(state_fips=list(goal), target=list(goal.values()))))
    want = built.table("spm_unit")[FLAG].to_numpy(bool)
    assert np.array_equal(flag, want), int((flag != want).sum())
    acs, pap = units.spine.eq(ACS).to_numpy(), units.pap.to_numpy()
    for row in receipt["states"]:
        here = units.state.eq(int(row["state_fips"])).to_numpy() & acs & flag
        inside = here & (share > 0)
        assert inside.sum() == row["assigned_units"] and (inside & pap).sum() == row["assigned_pap"]
        assert (here & (share == 0)).sum() == row["off_domain_assigned"]
    return flag, units


def rounding(donors=(4, 6, 2), goal=1.5):
    """Donors paid for 4, 6 and 2 months make one family a year. Summed another way they make a hair less,
    and the ACS family at the crossing would change sides."""
    rng = np.random.default_rng(0)
    frame, uh = families(rng, 60)
    home = frame.table("household")
    acs = np.flatnonzero(home.household_spine.eq(ACS))[:1]
    kept = np.r_[np.flatnonzero(home.household_spine.eq(DONOR))[:len(donors)], acs]
    who = frame.table("person").person_household_id.isin(home.household_id.iloc[kept]).to_numpy()
    first = ~frame.table("person").person_spm_unit_id.duplicated() & ~frame.table("person").person_household_id.duplicated()
    frame = subset(frame, who & first)
    share = np.zeros(len(frame.table("spm_unit")))
    donor = frame.table("spm_unit")[spine_column("spm_unit")].eq(DONOR).to_numpy()
    share[donor], share[~donor] = np.array(donors) / 12, 1.
    flag, _ = compare(frame, np.arange(len(share)), share, lambda full: {6: goal})
    assert flag[donor].all() and not flag[~donor].any()  # An exact tie takes the smaller number.


def adding():
    """Two families with the same mean but for the last digit. Added in another way, the other one would win."""
    frame, _ = families(np.random.default_rng(0), 60)
    person = frame.table("person")
    sizes = person[person[spine_column("person")].eq(ACS)].groupby("person_spm_unit_id").size()
    home = person.drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id").person_household_id
    one = sizes[sizes == 3].index[0]
    two = next(k for k in sizes[sizes == 2].index if home[k] != home[one])
    part = subset(frame, person.person_spm_unit_id.isin([one, two]).to_numpy())
    p = part.table("person").assign(AGEP=40, age=40, PAP=0., self_employment_income_before_lsr=0.)
    p.loc[p.person_spm_unit_id == one, "employment_income_before_lsr"] = [1000.10, 1000.20, 1000.30]
    p.loc[p.person_spm_unit_id == two, "employment_income_before_lsr"] = [2000.40, 0.]
    part = part.replace_tables(person=p)
    row = {k: i for i, k in enumerate(part.table("household").household_id)}
    uh = np.array([row[home[k]] for k in part.table("spm_unit").spm_unit_id])
    flag, units = compare(part, uh, np.ones(2), lambda full: {6: 1.})
    assert units.spm_unit_id[flag].tolist() == [one]  # 1000.1999999999999 a head against 1000.2


def subset(frame, who):
    """The named people with their units and homes, all in state 6, every weight 1, every donor on TANF."""
    person = frame.table("person")[who].reset_index(drop=True)
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity != "person":
            table = frame.table(entity)
            ids = person[f"person_{entity}_id"]
            tables[entity] = table.set_index(f"{entity}_id").loc[ids.unique()].reset_index()
    tables["household"]["state_fips"] = 6
    tables["spm_unit"][FLAG] = True
    return Frame(tables, US_SCHEMA, {"household": Weights(np.ones(len(tables["household"])), WeightKind.CALIBRATED)})


def main():
    paid = idle = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        frame, uh = families(rng, 900)
        share = rng.choice([0, 0, 1, 3, 7, 12], len(uh)) / 12
        # Below the donors' part, inside the reporters, among the others, out of reach.
        parts = dict(zip((6, 36, 48), rng.permutation([.05, .2, .45, .7, 1.4])[:3]))
        flag, units = compare(frame, uh, share, lambda full: {s: float(full[s] * f) for s, f in parts.items()})
        changed = flag != units.old.to_numpy()
        assert changed[share > 0].sum() > 50 and changed[share == 0].sum() > 50
        paid += int((share > 0).sum())
        idle += int((share == 0).sum())
    rounding()
    adding()
    print(f"The kit's draw is the build's, flag by flag, in 12 worlds of three states: {paid:,} families that a "
          f"program would pay and {idle:,} that none would. An exact tie behind donors' months falls the same way")


if __name__ == "__main__":
    main()
