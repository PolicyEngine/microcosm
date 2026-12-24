"""Read a public file with the package's own model and write totals. usage: score.py <part> <output folder>"""

import json
import os
import re
import subprocess
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
START = time.time()
UNITS = ("tax_unit", "spm_unit", "family", "marital_unit")
LINES = (2e5, 5e5, 1e6, 2e6, 5e6, 1e7)
STATUS = ("SINGLE", "JOINT", "SEPARATE", "HEAD_OF_HOUSEHOLD", "SURVIVING_SPOUSE")
AGENT = "research-check/1.0"


def note(*x):
    print(f"[{time.time() - START:6.0f}]", *x, flush=True)


# ------------------------------------------------------------ parameter sets


def world(name):
    """Parameter values by path, or None for the file as it stands."""
    def since(y, v):
        return {f"{y}-01-01.2100-12-31": v}

    from policyengine_us.system import system

    def now(path, day):
        node = system.parameters
        for bit in path.split("."):
            node = node.children[bit] if hasattr(node, "children") and bit in node.children else getattr(node, bit)
        return node(day)

    kind, _, arg = name.partition(":")
    if kind == "base":
        return None
    if kind == "wa":
        return {"gov.states.wa.tax.income.millionaires_tax.in_effect": since(2028, False)}
    if kind == "co":
        return {"gov.contrib.states.co.progressive_income_tax.in_effect": since(int(arg), True)}
    if kind == "flat":
        return {"gov.states.co.tax.income.rate": {f"{arg}-01-01.{arg}-12-31": 0.044}}
    if kind == "ca":
        return {"gov.contrib.states.ca.prop3.in_effect": since(2031, True)}
    if kind == "sur":
        up = lambda y: float(now("gov.irs.uprating", f"{y}-01-01"))
        y = int(arg)
        d = {"gov.contrib.crfb.surtax.in_effect": since(2027, True)}
        for who, line in (("single", 3e5), ("joint", 6e5)):
            d[f"gov.contrib.crfb.surtax.rate.{who}[1].threshold"] = {f"{y}-01-01.{y}-12-31": line * up(y) / up(2027)}
            for b in (1, 2):
                d[f"gov.contrib.crfb.surtax.rate.{who}[{b}].rate"] = since(2027, 0.02)
        return d
    if kind == "two":
        return {"gov.irs.income.bracket.rates.6": since(2027, 0.37), "gov.irs.income.bracket.rates.7": since(2027, 0.39)}
    if kind == "gain":
        return {f"gov.irs.capital_gains.rates.{i}": since(2027, r) for i, r in ((1, 0.02), (2, 0.17), (3, 0.22))}
    if kind == "new":
        joint, single, head = {"1": (2_120_000, 1_884_425, 2_002_200), "3": (1_562_500, 1_388_875, 1_475_650)}[arg]
        line = {"JOINT": joint, "SURVIVING_SPOUSE": joint, "SEPARATE": joint / 2, "SINGLE": single, "HEAD_OF_HOUSEHOLD": head}
        c = "gov.contrib.additional_tax_bracket"
        d = {f"{c}.in_effect": since(2026, True), f"{c}.bracket.rates.8": since(2026, 0.396)}
        for i in range(1, 8):
            d[f"{c}.bracket.rates.{i}"] = since(2026, float(now(f"gov.irs.income.bracket.rates.{i}", "2026-01-01")))
            for s in STATUS:
                d[f"{c}.bracket.thresholds.{i}.{s}"] = since(2026, float(line[s] if i == 7 else now(f"gov.irs.income.bracket.thresholds.{i}.{s}", "2026-01-01")))
        return d
    if kind == "act":
        d = {"gov.contrib.congress.watca.in_effect": since(2026, True)}
        if arg == "part":
            d["gov.contrib.congress.watca.surtax.in_effect"] = since(2026, False)
        return d
    raise KeyError(name)


# ------------------------------------------------------------ the file


def fetch(url, to, sha):
    got = subprocess.run(["curl", "-sSfL", "--retry", "4", "-A", AGENT, "-o", str(to), url], check=False)
    have = subprocess.run(["sha256sum", str(to)], capture_output=True, text=True).stdout.split()[:1]
    note("fetched", got.returncode, have)
    assert have == [sha]


MARKED = "puf_capital_gains_tail_"
WIDE = re.compile(r"income|gain|dividend|interest|pension|social_security|distribution|royalt|alimony|compensation|wage")
NARROW = re.compile(r"last_year|expense|deduct|contribut|tax_|_tax|asset|^is_|^has_|threshold|spm_|hours|weeks|count|rate|share|_id$|mortgage|premium|limit|mask|flag|source")


def length(s):
    node = s.get_node("person")
    return int(node.table.nrows if "table" in node else node.axis1.nrows)


def plain(t):
    return t[[c for c in t.columns if not str(c).startswith(MARKED)]]


def load(path, states, floor=None):
    """Tables of the file, of some states, or of homes whose incomes add up to the floor or more."""
    with pd.HDFStore(path, "r") as s:
        home = plain(s["household"]).reset_index(drop=True)
        if floor:
            place, total = pd.Series(np.arange(len(home)), index=home.household_id), np.zeros(len(home))
            for a in range(0, length(s), 300_000):
                c = plain(s.select("person", start=a, stop=a + 300_000))
                n = [x for x in c.select_dtypes("number").columns if WIDE.search(x) and not NARROW.search(x)]
                total += np.bincount(place.loc[c.person_household_id].to_numpy(), np.nan_to_num(c[n].to_numpy(float)).clip(min=0).sum(1), minlength=len(home))
            note("columns added", len(n))
            home = home[total >= floor].reset_index(drop=True)
        if states:
            home = home[home.state_fips.astype(int).isin(states)].reset_index(drop=True)
        keep = pd.Index(home.household_id)
        if floor or s.get_storer("person").is_table:
            rows, got = length(s), []
            for a in range(0, rows, 300_000):
                c = s.select("person", start=a, stop=a + 300_000)
                got.append(plain(c[c.person_household_id.isin(keep)]).copy())
            person = pd.concat(got, ignore_index=True)
        else:
            person = plain(s["person"])
            person = person[person.person_household_id.isin(keep)].reset_index(drop=True)
        t = {"household": home, "person": person} | {u: plain(s[u]).reset_index(drop=True) for u in UNITS}
    note("homes", len(home), "people", len(person))
    return t


def deal(tables, count, folder):
    """Deal whole homes into piles at random, unlike the file's own order."""
    home, person = tables["household"], tables["person"]
    pile = np.random.default_rng(140).permutation(len(home)) % count
    out = []
    for i in range(count):
        h = home[pile == i].reset_index(drop=True)
        p = person[person.person_household_id.isin(h.household_id)].reset_index(drop=True)
        t = {"person": p, "household": h}
        for u in UNITS:
            t[u] = tables[u][tables[u][f"{u}_id"].isin(p[f"person_{u}_id"])].reset_index(drop=True)
        f = folder / f"pile{i:03d}.pkl"
        pd.to_pickle(t, f)
        out.append(str(f))
    return out


# ------------------------------------------------------------ one pile


def simulate(path, name, year):
    from policyengine_core.reforms import Reform
    from policyengine_us import Microsimulation

    d = world(name)
    r = Reform.from_dict(d, country_id="us") if d else None
    try:
        return Microsimulation(dataset=path, reform=r, dataset_end_year=year)
    except TypeError:
        return Microsimulation(dataset=path, reform=r)


def one(job):
    """Run a pile on a thread with a deep stack."""
    import threading

    box = []
    sys.setrecursionlimit(20_000)
    threading.stack_size(512 * 2**20)
    t = threading.Thread(target=lambda: box.append(pile_of(job)))
    t.start()
    t.join()
    return box[0]


def pile_of(job):
    """Weighted results for each return in a pile, kept on the runner only."""
    source, tasks, stem = job
    try:
        from policyengine_us.system import system

        t = pd.read_pickle(source)
        for frame in t.values():
            for c in frame.columns:
                v = system.variables.get(c)
                if v is not None and frame[c].isna().any():
                    d = v.default_value
                    frame[c] = frame[c].fillna(getattr(d, "name", d))
                    if v.value_type in (int, bool):
                        frame[c] = frame[c].astype(v.value_type)
        path = source.replace(".pkl", ".h5")
        with pd.HDFStore(path, "w") as s:
            for k, frame in t.items():
                s.put(k, frame, format="fixed")
            s.put("_time_period", pd.Series([2024]), format="fixed")
        area = "congressional_district_geoid" if tasks[0].get("by") else "state_fips"
        state = dict(zip(t["household"].household_id, pd.to_numeric(t["household"][area], errors="coerce").fillna(-1).astype(int)))
        first = t["person"].drop_duplicates("person_tax_unit_id")
        where = dict(zip(first.person_tax_unit_id, first.person_household_id))
        del t
        for k, task in enumerate(tasks):
            for name in task["worlds"]:
                sim = simulate(path, name, task["year"])
                known = sim.tax_benefit_system.variables
                out, missing = {}, []
                ids = np.asarray(sim.calculate("tax_unit_id", task["year"]))
                series = sim.calculate("adjusted_gross_income", task["year"])
                out["agi"], out["w"] = np.asarray(series, float), np.asarray(series.weights, float)
                out["fips"] = np.array([state[where[i]] for i in ids])
                for v in task["wanted"]:
                    if v not in known:
                        missing.append(v)
                        continue
                    try:
                        unit = known[v].entity.key == "tax_unit"
                        out[v] = np.asarray(sim.calculate(v, task["year"]) if unit else sim.calculate(v, task["year"], map_to="tax_unit"), float)
                    except Exception as e:
                        missing.append(f"{v}: {e!r}"[:200])
                o = np.argsort(ids)
                np.savez(f"{stem}-{k}-{task['worlds'].index(name)}.npz", **{a: b[o] for a, b in out.items()}, ids=ids[o])
                if missing:
                    Path(f"{stem}-{k}-{task['worlds'].index(name)}.miss").write_text("; ".join(missing))
                del sim
        os.remove(path)
        return stem, None
    except Exception:
        return stem, traceback.format_exc()[-3000:]


# ------------------------------------------------------------ totals


def worth(x):
    x = np.abs(np.asarray(x, float))
    return float(x.sum() ** 2 / np.square(x).sum()) if x.any() else 0.0


def shares(agi, tax, w):
    """Shares of the highest returns, by income, splitting the return at the cut."""
    o = np.argsort(-agi)
    c = np.cumsum(w[o]) / w.sum()
    res = {}
    for q in (0.001, 0.01, 0.05, 0.1, 0.5):
        res[str(q)] = [float(np.interp(q, c, np.cumsum((x * w)[o])) / (x * w).sum()) for x in (agi, tax)]
    return res


def add_up(stems, k, task):
    worlds = []
    for j in range(len(task["worlds"])):
        parts = [np.load(f"{s}-{k}-{j}.npz") for s in stems]
        worlds.append({n: np.concatenate([p[n] for p in parts]) for n in parts[0].files})
    base, res = worlds[0], {"year": task["year"], "missing": sorted({Path(f"{s}-{k}-{j}.miss").read_text() for s in stems for j in range(len(worlds)) if Path(f"{s}-{k}-{j}.miss").exists()}), "places": {}}
    places = {"all": np.ones(len(base["w"]), bool)} | {str(f): base["fips"] == f for f in task.get("states", [])}
    cuts = [-np.inf, *LINES, np.inf]
    for place, m in places.items():
        w, agi = base["w"][m], base["agi"][m]
        r = res["places"][place] = {"units": int(m.sum()), "returns": float(w.sum()), "agi": float((w * agi).sum()), "total": {v: float((base[v][m] * w).sum()) for v in task["wanted"] if v in base}, "from": {}, "change": {}}
        for line in LINES:
            u = agi >= line
            g = r["from"][str(int(line))] = {"records": int((u & (w > 0)).sum()), "worth": worth(w[u]), "returns": float(w[u].sum()), "agi": float((w * agi)[u].sum()), "over": float((w * (agi - line))[u].sum()), "worth over": worth((w * (agi - line))[u])}
            for v in task["wanted"]:
                if v in base:
                    g[v] = float((base[v][m] * w)[u].sum())
        if "long_term_capital_gains" in base and "short_term_capital_gains" in base:
            net = np.maximum(base["long_term_capital_gains"][m] + base["short_term_capital_gains"][m], -3000)
            r["net gains"] = {"all": float((net * w).sum())} | {str(int(x)): float((net * w)[agi >= x].sum()) for x in LINES}
        if "tax_unit_is_filer" in base:
            f = base["tax_unit_is_filer"][m] > 0
            for tax in ("income_tax_before_refundable_credits", "income_tax"):
                if tax in base:
                    r["shares " + tax] = shares(agi[f], base[tax][m][f], w[f])
            r["filers"] = float(w[f].sum())
        for j, name in enumerate(task["worlds"][1:], 1):
            new = worlds[j]
            assert np.array_equal(new["ids"], base["ids"]) and np.allclose(new["w"], base["w"])
            r["change"][name] = {}
            for v in task["wanted"]:
                if v not in base or v not in new:
                    continue
                d = (new[v] - base[v])[m] * w
                if not np.abs(d).sum():
                    continue
                r["change"][name][v] = {"sum": float(d.sum()), "worth": worth(d), "moved": int((np.abs(d) > 0).sum()), "bands": {f"{a / 1e6:g}-{b / 1e6:g}m": [float(d[(agi >= a) & (agi < b)].sum()), int(((agi >= a) & (agi < b) & (d != 0)).sum())] for a, b in zip(cuts, cuts[1:])}}
        if "wa_millionaires_tax" in base and place in ("53",):
            high, gain = base["wa_millionaires_tax"][m], base["wa_capital_gains_tax"][m]
            left = np.maximum(high - gain, 0)
            lt = base["long_term_capital_gains"][m]
            r["credit"] = {"tax": float((high * w).sum()), "payers": float(w[high > 0].sum()), "other tax, same returns": float((gain * w)[high > 0].sum()), "left after full credit": float((left * w).sum()), "payers left": float(w[left > 0].sum()), "worth left": worth(left * w), "tax without long-term gains": float((np.maximum(high - 0.099 * np.maximum(lt, 0) * (gain > 0), 0) * w).sum())}
    return res


# ------------------------------------------------------------ public pages


def pages(plan, out):
    log = {}
    for name, url in plan["pages"].items():
        time.sleep(2)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=120) as r:
                b = r.read()
            log[name] = {"url": url, "bytes": len(b)}
        except Exception as e:
            log[name] = {"url": url, "error": repr(e)[:200]}
            continue
        f = Path(name)
        f.write_bytes(b)
        if name.endswith(".pdf"):
            from pypdf import PdfReader

            words = [p.extract_text() or "" for p in PdfReader(str(f)).pages]
            want = plan["words"].get(name, [""])
            text = "\n".join(f"--- page {i + 1}\n{p}" for i, p in enumerate(words) if any(k.lower() in p.lower() for k in want))
        elif name.endswith((".xls", ".xlsx", ".csv")):
            text = b.decode("latin1") if name.endswith(".csv") else pd.read_excel(f, sheet_name=0, header=None).to_csv(index=False, header=False)
        else:
            h = re.sub(r"(?s)<(script|style).*?</\1>", " ", b.decode("utf8", "ignore"))
            h = re.sub(r"</(td|th)>", " | ", h)
            text = re.sub(r"\n\s*\n+", "\n", re.sub(r"<[^>]+>", "", re.sub(r"</(tr|p|li|h\d|div)>", "\n", h)))
        (out / (name + ".txt")).write_text(text[:900_000])
        log[name]["sha256"] = subprocess.run(["sha256sum", str(f)], capture_output=True, text=True).stdout.split()[0]
    (out / "log.json").write_text(json.dumps(log, indent=1))


def main():
    part, out = sys.argv[1], Path(sys.argv[2])
    plan = json.loads((HERE / "plan.json").read_text())[part]
    if "pages" in plan:
        return pages(plan, out)
    from importlib.metadata import version

    stamp = {p: version(p) for p in ("policyengine-us", "policyengine-core", "numpy", "pandas")}
    note(stamp)
    for c in ("sudo swapoff -a", "sudo rm -f /swapfile /mnt/swapfile", "sudo fallocate -l 28G /swap-more", "sudo chmod 600 /swap-more", "sudo mkswap /swap-more", "sudo swapon /swap-more", "sudo systemctl stop systemd-oomd.service systemd-oomd.socket"):
        subprocess.run(c.split(), capture_output=True)
    name, url, sha = plan["file"]
    fetch(url, "file.h5", sha)
    tables = load("file.h5", plan.get("states"), plan.get("floor"))
    os.remove("file.h5")
    folder = Path("piles").resolve()
    folder.mkdir()
    todo = []
    for i, g in enumerate(plan["groups"]):
        t = tables
        if g.get("states"):
            h = tables["household"][tables["household"].state_fips.astype(int).isin(g["states"])].reset_index(drop=True)
            t = tables | {"household": h, "person": tables["person"][tables["person"].person_household_id.isin(h.household_id)].reset_index(drop=True)}
        sub = folder / f"g{i}"
        sub.mkdir()
        for k in g["tasks"]:
            k["states"] = g.get("states", plan.get("report", []))
        todo.append([(s, g["tasks"], s[:-4]) for s in deal(t, g["piles"], sub)])
    del tables, t
    result, bad = {"part": part, "file": name, "sha256": sha, "versions": stamp, "groups": []}, 0
    with ProcessPoolExecutor(plan.get("at once", 3), mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        runs = [[pool.submit(one, j) for j in jobs] for jobs in todo]
        for g, jobs, r in zip(plan["groups"], todo, runs):
            trouble = []
            for f in r:
                stem, e = f.result()
                note("done", stem[-12:], "failed" if e else "")
                if e:
                    trouble.append(e)
                    print(e, flush=True)
            if trouble:
                bad += 1
                result["groups"].append({"error": trouble[0]})
            else:
                result["groups"].append([add_up([j[2] for j in jobs], k, task) for k, task in enumerate(g["tasks"])])
            (out / f"{part}.json").write_text(json.dumps(result))
    result["made"] = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
    (out / f"{part}.json").write_text(json.dumps(result))
    note("end", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
