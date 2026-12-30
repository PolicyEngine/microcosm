"""Judge the eight opened solves against one yardstick, as RULE.md says, and print the decision and its evidence."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


from common import CHECKS

# Every limit of RULE.md, as fractions.
LIMITS = {
    "floor": 1.0, "cap": 1.0,
    "A_plain": .0004, "A_weighted": .00016,
    "B1_within": .10, "B1_minimum": .95, "B1_drop": .005,
    "B2_rise": .005, "B3_rise": .01, "B4_retained": .90, "B5_drift": .01, "B6_factor": 1.05,
    "known_gap": .01, "known_share": .02, "told_change": .05,
}
STARTS = ("dec", "n1")
CHANGED = ("T", "C", "J")
RUNS = tuple(f"{arm}-{start}" for start in STARTS for arm in ("O", *CHANGED))
AVERAGES = ("plain", "weighted")
HELD = ("agi", "tax", "eitc")
STATE = (*HELD, "snap")
TANF = ("dollars", "families")
CREDIT = ("ctc_amount", "ctc_claims", "actc_amount", "actc_claims")


def miss(estimate, target):
    relative = np.abs(estimate - target) / np.maximum(np.abs(target), LIMITS["floor"])
    return np.minimum(relative, LIMITS["cap"])


def check_runs(runs):
    """load_runs checks file hashes. Also check comparability here before scoring."""
    if set(runs) != set(RUNS):
        raise ValueError("Need exactly the eight arms and starts")
    base = runs["O-dec"]
    steps, rows, points = base["steps"], base["rows"], base["points"]
    keys = ["kind", "district", "target", "at_large", "held"]
    if steps not in CHECKS or not set(CHECKS[steps]) <= set(points) or points[-1] != steps:
        raise ValueError("Unexpected number of steps")
    shape = (len(points), len(rows))
    if not np.isfinite(rows[["target", "weight"]].to_numpy()).all() or not rows.weight.sum() > 0:
        raise ValueError("Invalid yardstick")
    for name, run in runs.items():
        d = run["districts"]
        if (run["steps"] != steps or run["points"] != points or not run["rows"].equals(rows)
                or not d[keys].equals(base["districts"][keys]) or run["draw"] != base["draw"]):
            raise ValueError(f"Different runs or yardsticks in {name}")
        if (run["est"].shape != shape or not np.isfinite(run["est"]).all()
                or run["district_est"].shape != (len(points), len(d)) or not np.isfinite(run["district_est"]).all()
                or not np.isfinite(d.target.to_numpy()).all()):
            raise ValueError(f"Missing or nonfinite estimates in {name}")
    return steps, rows


def known_answer(run, count):
    """O from December's start repeats a fit of 27 December: how many old rows end elsewhere?"""
    want, got = run["published"][:count], run["est"][-1][:count]
    away = np.abs(got - want) / np.maximum(np.abs(want), LIMITS["floor"]) > LIMITS["known_gap"]
    share = float(away.mean())
    return dict(share_away=share, same=share <= LIMITS["known_share"])


def averages(errors, weights, keep):
    """The two averages over some rows, and how many of them are within a tenth of their target."""
    e, w = errors[keep], weights[keep]
    if not len(e) or not w.sum() > 0:
        raise ValueError("No rows or no weight")
    return dict(plain=float(e.mean()), weighted=float(np.average(e, weights=w)),
                hit=int(np.count_nonzero(e <= LIMITS["B1_within"])), count=len(e))


def at(run, step):
    """One solve as it stands at a saved step."""
    i = run["points"].index(step)
    return {**run, "est": run["est"][i:i + 1], "end": run["checks"][str(step)],
            "districts": run["districts"].assign(estimate=run["district_est"][i])}


def children(summary):
    c = summary["children"]
    counts = np.asarray(c["groups"], dtype=float)
    if counts.shape != (8,) or not np.isfinite(counts).all() or not counts.sum() > 0:
        raise ValueError("Invalid child groups")
    n = float(counts.sum())
    return dict(**c, total=n, noncitizen=n - c["citizen"], shares=(counts / n).tolist(),
                poor_share=c["poor"] / n, deep_share=c["deep"] / n)


def state_totals(rows, estimate, states):
    # Sum state rows only, never the same dollars or returns again through districts.
    state = rows.assign(estimate=estimate)
    state = state[(state.district == 0) & (state.kind != "")]
    totals, by_state = {}, {}
    for kind, group in state.groupby("kind"):
        if len(group) != len(states) or set(group.state) != states:
            raise ValueError(f"Missing or duplicate states for {kind}")
        values = {}
        for r in group.itertuples():
            values[str(r.state)] = dict(target=r.target, estimate=r.estimate,
                                        miss=float(miss(r.estimate, r.target)))
        target, value = math.fsum(group.target), math.fsum(group.estimate)
        totals[kind] = dict(target=target, estimate=value, miss=float(miss(value, target)))
        by_state[kind] = values
    if set((*STATE, *CREDIT, *TANF, "rental", "medicaid")) - totals.keys():
        raise ValueError("Missing state totals")
    return totals, by_state


def tanf_table(run, by_state):
    """Measure error removed against the published weights and December flags, even in T and J."""
    out = {}
    draw = run["draw"]
    support = run["end"]["tanf"]
    for code in [*draw, "US"]:
        keys = list(draw) if code == "US" else [code]
        t = {k: sum(support[s][k] for s in keys) for k in ("homes", "pap", "no")}
        for k in TANF:
            target = math.fsum(draw[s]["official_" + k] for s in keys)
            old = math.fsum(draw[s]["published_" + k] for s in keys)
            new = math.fsum(by_state[k][s]["estimate"] for s in keys)
            before = abs(old - target)
            gone = before - abs(new - target)
            t.update({k: new, "hhs_" + k: target, "published_" + k: old,
                      "error_removed_" + k: gone, "fraction_removed_" + k: gone / before if before else None})
        t["annual_per_family"] = t["dollars"] / t["families"] if t["families"] else None
        t["monthly_per_family"] = t["annual_per_family"] / 12 if t["families"] else None
        if code == "US":
            # Recover the national sum of squared home contributions from state Kish counts.
            squares = math.fsum(out[s]["dollars"] ** 2 / support[s]["effective"]
                                for s in keys if support[s]["effective"] > 0)
            t["effective"] = t["dollars"] ** 2 / squares if squares else 0.0
        else:
            t["effective"] = support[code]["effective"]
        out[code] = t
    return out


def describe(run, rows, errors, ordinary):
    totals, states = state_totals(rows, run["est"][-1], {int(s) for s in run["draw"]})
    for key in ("ssi", "ssi_count"):
        if key not in totals:
            totals[key] = dict(target=None, estimate=run["end"][key], miss=None)
    d = run["districts"].copy()
    d["miss"] = miss(d.estimate.to_numpy(), d.target.to_numpy())
    held = d[d.held].groupby("kind").miss.mean().to_dict()
    if set(held) != set(HELD):
        raise ValueError("Missing held district measures")
    state = {k: math.fsum(v["miss"] for v in states[k].values()) / len(states[k]) for k in STATE}
    national = {k: totals[k]["miss"] for k in STATE}
    limit = LIMITS["told_change"]
    worse, better = errors > ordinary + limit, ordinary > errors + limit
    changes = rows.assign(worse=worse, better=better).groupby("family")[["worse", "better"]].sum()
    names = rows.assign(ordinary_miss=ordinary, miss=errors).loc[
        worse | better, ["family", "name", "ordinary_miss", "miss"]]
    return dict(tanf=tanf_table(run, states), totals=totals, rental=states["rental"],
                children={p: children(run[p]) for p in ("start", "end")},
                by_family=changes.to_dict("index"), changed_rows=names.to_dict("records"),
                districts=d.to_dict("records"), state_miss=state, us_miss=national, held_miss=held)


CHECK = ("B1", "B2", "B3", "B4", "B5", "B6")


def no_harm(run, base, facts, reference, last, first):
    covered = Fraction(last["hit"], last["count"])
    drop = Fraction(first["hit"] - last["hit"], first["count"])
    result = dict(within=float(covered), drop=float(drop),
                  B1=covered >= Fraction(str(LIMITS["B1_minimum"])) and drop <= Fraction(str(LIMITS["B1_drop"])))

    def pass_limit(section, limit):
        old, new = reference[section], facts[section]
        result[section] = {k: v - old[k] for k, v in new.items()}
        return all(v <= old[k] + limit for k, v in new.items())

    states = pass_limit("state_miss", LIMITS["B2_rise"])
    us = pass_limit("us_miss", LIMITS["B2_rise"])
    result["B2"] = states and us
    result["B3"] = pass_limit("held_miss", LIMITS["B3_rise"])
    result["effective"] = run["end"]["ess_source"]
    result["retained"] = result["effective"] / base["end"]["ess_source"]
    result["new_collapses"] = sorted(set(run["end"]["collapsed"]) - set(base["end"]["collapsed"]))
    result["B4"] = result["retained"] >= LIMITS["B4_retained"] and not result["new_collapses"]

    def shares(row):
        counts = [Fraction(float(n)) for n in row["groups"]]
        return [n / sum(counts) for n in counts]

    start = shares(reference["children"]["start"])
    old, new = (shares(x["children"]["end"]) for x in (reference, facts))
    extra = [abs(y - s) - abs(x - s) for x, y, s in zip(old, new, start)]
    result["extra_drift"] = list(map(float, extra))
    result["B5"] = max(extra) <= Fraction(str(LIMITS["B5_drift"]))
    result["others"] = {k: last[k] / first[k] if first[k] else (math.inf if last[k] else 1.) for k in AVERAGES}
    result["B6"] = all(last[k] <= first[k] * LIMITS["B6_factor"] for k in AVERAGES)
    result["harmless"] = all(result[k] for k in CHECK)
    return result


def decide(runs, rows, step):
    """A, B and the pick at one step. Every arm is compared with O of the same start."""
    target, weights = rows.target.to_numpy(), rows.weight.to_numpy()
    every = np.ones(len(rows), dtype=bool)
    other = ~rows.kind.isin((*TANF, *CREDIT)).to_numpy()
    scores, facts = {}, {}
    for start in STARTS:
        view = {arm: at(runs[f"{arm}-{start}"], step) for arm in ("O", *CHANGED)}
        errors = {arm: miss(v["est"][-1], target) for arm, v in view.items()}
        whole = {arm: averages(e, weights, every) for arm, e in errors.items()}
        rest = {arm: averages(e, weights, other) for arm, e in errors.items()}
        told = {arm: describe(v, rows, errors[arm], errors["O"]) for arm, v in view.items()}
        for arm in ("O", *CHANGED):
            gain = {k: whole["O"][k] - whole[arm][k] for k in AVERAGES}
            harm = no_harm(view[arm], view["O"], told[arm], told["O"], rest[arm], rest["O"])
            scores[f"{arm}-{start}"] = dict(
                **{k: whole[arm][k] for k in AVERAGES}, gain=gain,
                better=all(gain[k] > LIMITS["A_" + k] for k in AVERAGES), **harm)
            facts[f"{arm}-{start}"] = told[arm]
    passes = {arm: all(scores[f"{arm}-{s}"]["better"] and scores[f"{arm}-{s}"]["harmless"] for s in STARTS)
              for arm in CHANGED}
    # The credit alone goes before TANF alone: it replaces a wrong number.
    pick = next((arm for arm in ("J", "C", "T") if passes[arm]), "neither")
    return dict(step=step, scores=scores, passes=passes, pick=pick), facts


def judge(runs):
    steps, rows = check_runs(runs)
    base = int((~rows.kind.isin(TANF)).sum())
    known = known_answer(runs["O-dec"], base) if steps == 1500 else None
    checks, told = [], None
    for step in CHECKS[steps]:
        result, told = decide(runs, rows, step)
        checks.append(result)
    picks = [c["pick"] for c in checks]
    if known and not known["same"]:
        choice = "kit is wrong"
    elif len(set(picks)) > 1:
        choice = "rerun" if steps == 1500 else "no result"
    else:
        choice = picks[-1]
    target, weights = rows.target.to_numpy(), rows.weight.to_numpy()
    path = [dict(run=name, step=step, **averages(miss(run["est"][i], target), weights, np.ones(len(rows), bool)))
            for name, run in runs.items() for i, step in enumerate(run["points"])]
    return dict(steps=steps, known=known, checks=checks, picks=picks, C=choice, path=path, told=told,
                draw=runs["O-dec"]["draw"], limits=LIMITS)


def print_report(report):
    def table(title, records):
        items = list(records)
        if not items:
            return
        fields = list(items[0])
        print("\n" + title)
        print(*fields, sep="\t")
        for item in items:
            print(*("-" if item[k] is None else item[k] for k in fields), sep="\t")

    print("All shares and misses are fractions. Every arm is compared with O of its own start.")
    print("Known answer, O from December's start:", report["known"])
    print("RESULT", report["C"], "after", report["steps"], "steps; pick at each check", report["picks"])
    for c in report["checks"]:
        print(f"\nStep {c['step']}: pick {c['pick']}, passes {c['passes']}")
        table("A and B", (
            dict(run=k, plain=v["plain"], weighted=v["weighted"], gain_plain=v["gain"]["plain"],
                 gain_weighted=v["gain"]["weighted"], A=v["better"], within=v["within"], drop=v["drop"],
                 **{b: v[b] for b in CHECK}, B=v["harmless"], retained=v["retained"],
                 collapses=",".join(v["new_collapses"]), max_drift=max(v["extra_drift"]),
                 others_plain=v["others"]["plain"], others_weighted=v["others"]["weighted"])
            for k, v in c["scores"].items()))
        table("B2 and B3. Changes in mean miss from O", (
            dict(run=k, comparison=key, measure=m, change=x)
            for k, v in c["scores"].items() for key in ("state_miss", "us_miss", "held_miss")
            for m, x in v[key].items()))
    print("\nHHS counts months. California, Colorado and North Carolina count any annual payment as 12 months.")
    print("PAP includes general assistance. It sets the order and cannot establish TANF receipt.")
    print("no: everybody aged 15 or over in the unit answered that they had no public assistance.")
    print("Child groups are 1, 2, 3, 4+ children without a married couple at the head, then with one.")
    print("Error removed uses December's published weights. A dash denotes an undefined or inapplicable figure.")
    print("EITC district targets sum the four amounts by child count. B3 excludes at-large and component-fitted districts.")
    print("TANF effective homes use annual dollars. PAP and no count average monthly families.")
    table("Both averages and rows within a tenth at every saved step", report["path"])
    told = report["told"]
    table("US totals from state rows", (
        dict(run=k, measure=m, **v) for k, facts in told.items() for m, v in facts["totals"].items()))
    table("Children, including SPM poverty and deep SPM poverty", (
        dict(run=k, when=when, **v) for k, facts in told.items() for when, v in facts["children"].items()))
    table("Rows moving more than five percentage points", (
        dict(run=k, family=m, **v) for k, facts in told.items() for m, v in facts["by_family"].items()))
    table("Draw at December starting weights", (
        dict(state=s, **v) for s, v in report["draw"].items()))
    table("TANF against HHS", (
        dict(run=k, area=s, **v) for k, facts in told.items() for s, v in facts["tanf"].items()))
    table("Rental and royalty income", (
        dict(run=k, state=s, **v) for k, facts in told.items() for s, v in facts["rental"].items()))
    table("Rows moving by family", (
        dict(run=k, **v) for k, facts in told.items() for v in facts["changed_rows"]))


if __name__ == "__main__":
    from results import load_runs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opened", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = judge(load_runs(args.opened))
    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
