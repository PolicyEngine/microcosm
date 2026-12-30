"""The kit's draw must be the build's. Runs both on made-up families: against_build.py, in an
environment whose microcosm has acs_local_tanf_take_up (branch codex/local-tanf-targets)."""
import numpy as np
import pandas as pd

from blocks import FLAG, survey
from common import ACS, DONOR, Layout
from draw import SEED, choose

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
        employment_income_before_lsr=np.where(age < 15, 0., rng.choice([0., 0., 5000., 12000., 40000.], p)),
        self_employment_income_before_lsr=np.where(age < 15, 0., rng.choice([0., 0., 0., -3000., 2500.], p)),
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


def main():
    seen = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        frame, uh = families(rng, 900)
        units, homes, _ = survey(frame, uh)
        share = rng.choice([0, 0, 1, 3, 7, 12], len(units)) / 12
        units = units.assign(share=share, payable=share * 5000.)
        units["paid"] = units.payable * units.old
        w = frame.weights_for("household").values
        table = frame.table("household")
        h = pd.DataFrame(dict(household_id=table.household_id, state_fips=table.state_fips, w0=w, w_end=w,
                              household_spine=table.household_spine, household_source_id=table.household_source_id,
                              household_support_clone_index=0))
        full = pd.Series(w[uh] * share).groupby(units.state).sum()
        # Below the donors' part, inside the reporters, among the others, out of reach.
        goal = {s: float(full[s] * f) for s, f in zip((6, 36, 48), rng.permutation([.05, .2, .45, .7, 1.4])[:3])}
        layout = Layout(homes=len(h), size=len(h), units=len(units), states=(6, 36, 48))
        flag, _ = choose(h, units, dict(families=goal, dollars=goal), layout)
        by_unit = pd.Series(share, index=units.spm_unit_id)

        def months(mask, overrides):
            return by_unit.loc[frame.table("person").loc[mask, "person_spm_unit_id"].unique()]

        built, receipt = with_acs_local_tanf_take_up(
            frame, seed=SEED, benefit_month_share=months,
            state_targets=pd.DataFrame(dict(state_fips=list(goal), target=list(goal.values()))))
        inside = share > 0  # Units that no program would pay hold a flag that changes nothing here.
        want = built.table("spm_unit")[FLAG].to_numpy(bool)
        assert np.array_equal(flag[inside], want[inside]), seed
        for row in receipt["states"]:
            here = (units.state == int(row["state_fips"])).to_numpy() & (units.spine == ACS).to_numpy() & inside & flag
            assert here.sum() == row["assigned_units"] and (here & units.pap.to_numpy()).sum() == row["assigned_pap"]
        changed = (flag != units.old.to_numpy())[inside].sum()
        assert changed > 50
        seen += int(inside.sum())
    print(f"The kit's draw is the build's on {seen:,} families that a program would pay, in 12 worlds of three states")


if __name__ == "__main__":
    main()
