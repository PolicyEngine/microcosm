"""Second reader's own count of one column in two public files: totals by kind of record and by place, and a test of what the shown totals give away. usage: score.py <part> <folder>"""
import csv, gc, hashlib, json, os, pickle, subprocess, sys, time
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from huggingface_hub import hf_hub_download

R, V = "policyengine/populace-us", "5d986da457223e7546cdee72e6d53ebf2aba4167"
N = "releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/"
C = "releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/"
F = "farm_operations_income"
E = ["employment_income_before_lsr", "self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr", "partnership_self_employment_net_earnings"]
PART, OUT, HERE = sys.argv[1], sys.argv[2], os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
RES = {"part": PART, "revision": V, "stamped_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def say(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


def fetch(p, sha=None):
    q = hf_hub_download(R, p, repo_type="dataset", revision=V, local_dir=os.environ["RUNNER_TEMP"] + "/dl")
    if sha:
        with open(q, "rb") as f:
            got = hashlib.file_digest(f, "sha256").hexdigest()
        say(p.rsplit("/", 1)[1], got)
        assert got.startswith(sha), "other bytes"
    return q


def national():
    q = fetch(N + "microcosm_us_2024.h5", "e3d0758c")
    hc = ["household_id", "household_weight", "state_fips", "county_fips", "household_source_id", "household_support_clone_index"]
    pc = ["person_household_id", "person_tax_unit_id", "person_support_clone_index", F, *E]
    with h5py.File(q) as f:
        r = []
        for name, cols in (("household", hc), ("person", pc)):
            d = f[name]["table"]
            parts = [d.fields(cols)[i : i + 100000] for i in range(0, len(d), 100000)]
            r.append({c: np.concatenate([x[c] for x in parts]) for c in cols})
    os.remove(q)
    z = np.load(fetch(N + "microcosm_us_2024_calibration.npz"))
    say("npz", z.files)
    return *r, z["initial_household_weight"].astype(float), z["household_weight"].astype(float)


def local():
    q = fetch(C + "microcosm_us_2024_acs_local.h5", "27d7f9ce")
    want = {"household": ["household_id", "household_weight", "state_fips", "county_fips", "household_source_id", "household_support_clone_index", "household_spine"],
            "person": ["person_household_id", "person_tax_unit_id", "person_support_clone_index", F, *E]}
    r = []
    with h5py.File(q) as f:
        for name, cols in want.items():
            g, d = f[name], {}
            for k in [k for k in g if k.startswith("block") and k.endswith("_items")]:
                i = g[k][()]
                lab = pickle.loads(i[0].tobytes()) if i.dtype == object else i
                lab = [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(lab).ravel()]
                hit = [(lab.index(c), c) for c in cols if c in lab]
                if not hit:
                    continue
                v = g[k.replace("_items", "_values")]
                if v.dtype == object:
                    a = np.asarray(pickle.loads(v[0].tobytes()))
                    if a.ndim == 2 and a.shape[0] == len(lab):
                        a = a.T
                    for j, c in hit:
                        d[c] = a[:, j] if a.ndim == 2 else a
                    continue
                assert v.shape[1] == len(lab), (name, k, v.shape, len(lab))
                for j, c in hit:
                    d[c] = np.empty(v.shape[0], v.dtype)
                for s in range(0, v.shape[0], 200000):
                    b = v[s : s + 200000]
                    for j, c in hit:
                        d[c][s : s + len(b)] = b[:, j]
            assert set(d) == set(cols), set(cols) - set(d)
            r.append(d)
    os.remove(q)
    return r


def dense(a):
    return np.unique(a, return_inverse=True)


def safe(usd, home, on):
    """Ten homes or more, and no home over half of the gains and losses taken together."""
    on = on & (usd != 0)
    if not on.any():
        return None
    b = np.bincount(dense(home[on])[1], np.abs(usd[on]))
    return bool(len(b) >= 10 and b.max() <= 0.5 * b.sum())


def amounts(x, w, home, on):
    u = x * w / 1e9
    g, l = np.where(on & (x > 0), u, 0), np.where(on & (x < 0), u, 0)
    a, b, c = (safe(v, home, on) for v in (u, g, l))
    ok = a and b is not False and c is not False
    return {"net": float(u[on].sum()) if a else "hidden", "gains": float(g.sum()) if ok else "hidden", "losses": float(l.sum()) if ok else "hidden"}


def split(x, unit, home, kind, w0, w1):
    out = {}
    for k in ("survey", "copies", "all"):
        on = (x != 0) & ((kind == k) if k != "all" else True)
        d = {"records": [int((on & (x > 0)).sum()), int((on & (x < 0)).sum())], "homes": int(len(np.unique(home[on])))}
        for n, w in (("start", w0), ("final", w1)):
            i = dense(unit[on])[1]
            tx, tw = np.bincount(i, x[on]), np.bincount(i, w[on]) / np.bincount(i)
            d[n] = {**amounts(x, w, home, on), "people_m": [float(w[on & (x > 0)].sum() / 1e6), float(w[on & (x < 0)].sum() / 1e6)], "tax_units_m": [float(tw[tx > 0].sum() / 1e6), float(tw[tx < 0].sum() / 1e6)]}
        out[k] = d
    return out


def matched(h, at, x, earn, kindh, w0, w1):
    """What the survey homes' and copies' gains and losses would be if their weights had moved like homes with no farm amount, same state and same tenth of earnings."""
    n = len(w0)
    has, he = np.bincount(at, x != 0, n) > 0, np.bincount(at, earn, n)
    g, l = np.bincount(at, np.clip(x, 0, None), n), np.bincount(at, np.clip(x, None, 0), n)
    out = {}
    for k in ("survey", "copies"):
        m = (kindh == k) & (w0 > 0)
        cuts = np.quantile(he[m], np.arange(0.1, 1, 0.1))
        cuts = np.unique(np.append(cuts, np.quantile(he[m], [0.95, 0.99])))
        for name, key in (("half only", np.zeros(n, int)), ("state and earnings", h["state_fips"].astype(int) * 100 + np.digitize(he, cuts)), ("earnings", np.digitize(he, cuts))):
            _, i = dense(key)
            no = m & ~has
            a, b = np.bincount(i[no], w0[no], i.max() + 1), np.bincount(i[no], w1[no], i.max() + 1)
            r = np.divide(b, a, out=np.full(len(a), np.nan), where=a > 0)[i]
            f = m & has & np.isfinite(r)
            out[f"{k}, {name}"] = {"gains_if": float((g * w0 * r)[f].sum() / 1e9), "gains": float((g * w1)[f].sum() / 1e9), "losses_if": float((l * w0 * r)[f].sum() / 1e9), "losses": float((l * w1)[f].sum() / 1e9), "homes_unmatched": int((m & has).sum() - f.sum())}
    return out


def ratios(at, x, other, kindh, w0, w1):
    """How much each group's weight rose, by the home's own farm and other business result."""
    n = len(w0)
    hx, ho, has = np.bincount(at, x, n), np.bincount(at, other, n), np.bincount(at, x != 0, n) > 0
    out = {}
    for k in ("survey", "copies"):
        for a, q in (("farm gain", has & (hx > 0)), ("farm loss", has & (hx < 0)), ("no farm", ~has), ("no farm, other business gain", ~has & (ho > 0)), ("no farm, other business loss", ~has & (ho < 0)), ("no farm, no other business", ~has & (ho == 0))):
            m = q & (kindh == k)
            if m.sum() >= 10:
                out[f"{k}|{a}"] = [int(m.sum()), float(w1[m].sum() / w0[m].sum())]
    return out


def giveaway(kind_of, place, x, w, home, parents, strict=False):
    """Test the shown totals: parents {name: code of the larger group for each place}. Counts groups whose hidden rest fails the ten-home or half test, and places that a sum of shown totals pins down exactly."""
    codes, i = dense(place)
    n = len(codes)
    keep = x != 0
    i, x, w, home = i[keep], x[keep], w[keep], home[keep]
    legs = {"net": x * w, "gains": np.clip(x, 0, None) * w, "losses": np.clip(x, None, 0) * w}
    on = x != 0
    ok = np.ones(n, bool)  # net may be shown
    okleg = np.ones(n, bool)
    some = np.zeros(n, bool)
    for j in np.unique(i[on]):
        m = on & (i == j)
        some[j] = True
        ok[j] = bool(safe(x * w, home, m))
        okleg[j] = ok[j] and safe(legs["gains"], home, m) is not False and safe(legs["losses"], home, m) is not False
    out = {"places": n, "places_with_an_amount": int(some.sum()), "net_shown": int((ok & some).sum()), "gains_and_losses_shown": int((okleg & some).sum())}
    pub = {}  # which larger groups are shown, by the first reader's rule
    for name, big in parents.items():
        bc, b = dense(big)
        pn, pl = {}, {}
        for k in range(len(bc)):
            m = on & (b[i] == k)
            if not m.any():
                continue
            net = bool(safe(x * w, home, m))
            leg = net and safe(legs["gains"], home, m) is not False and safe(legs["losses"], home, m) is not False
            if name == "state" and (~ok & some & (b == k)).sum() == 1:
                net = False  # his rule clears net here; gains and losses follow
                leg = False
            if strict and name == "state":  # hide a state too when its hidden places together fail the test
                rest = lambda u, seen: on & (b[i] == k) & ~seen[i] & (u != 0)  # noqa: E731
                if net and safe(x * w, home, rest(x * w, ok)) is False:
                    net = leg = False
                if leg and any(safe(legs[z], home, rest(legs[z], okleg)) is False for z in ("gains", "losses")):
                    leg = False
            pn[k], pl[k] = net, leg
        pub[name] = (bc, b, pn, pl)
    if "state" in pub:
        out["states_net_shown"], out["states_gains_and_losses_shown"] = sum(pub["state"][2].values()), sum(pub["state"][3].values())
    for leg, u in legs.items():
        vis = ok if leg == "net" else okleg
        hid = some & ~vis
        rows, res = [], []
        for name, (bc, b, pn, pl) in pub.items():
            for k, s in (pn if leg == "net" else pl).items():
                if not s:
                    continue
                inside = hid & (b == k)
                rows.append(inside.astype(float))
                m = on & inside[i] & (u != 0)
                if m.any() and not safe(u, home, m):
                    hm = len(np.unique(home[m]))
                    res.append({"group": f"{name} {bc[k]}", "hidden_places": int(inside.sum()), "homes": "1 to 9" if hm < 10 else hm, "one_home_over_half": True if hm >= 10 else None})
        live = np.array([bool(((u != 0) & (i == j)).any()) for j in range(n)]) & hid
        A = np.array(rows)[:, live] if rows else np.zeros((0, live.sum()))
        pinned = []
        if len(A) and A.shape[1]:
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
            Q = Vt[s > 1e-9 * s.max()]
            pinned = [str(c) for c, z in zip(codes[live], 1 - (Q**2).sum(0)) if z < 1e-9]
        out[leg] = {"hidden_places_with_an_amount": int(live.sum()), "groups_whose_hidden_rest_fails": res, "places_pinned_exactly": pinned}
        # And the whole country less every shown state.
        if "state" in pub:
            bc, b, pn, pl = pub["state"]
            sh = pn if leg == "net" else pl
            off = np.array([not sh.get(k, True) for k in range(len(bc))])
            m = on & off[b[i]] & (u != 0)
            out[leg]["hidden_states"] = [str(c) for c in bc[off]]
            out[leg]["hidden_states_together_pass"] = safe(u, home, m)
    return out


def run():
    nh, np_, w0, w1 = national()
    names = np.array(["survey", "copies", "copies"])
    if PART == "p0":
        h, p = nh, np_
        assert np.array_equal(h["household_weight"], w1)
        kh = names[h["household_support_clone_index"].astype(int)]
    else:
        nk = nh["household_source_id"].astype(np.int64) * 10 + nh["household_support_clone_index"].astype(np.int64)
        assert len(np.unique(nk)) == len(nk)
        o = np.argsort(nk)
        natfinal, natinit, natkey, natstate = w1[o], w0[o], nk[o], nh["state_fips"][o].astype(int)
        natcounty = nh["county_fips"][o].astype(str)
        total = w1.sum()
        del np_
        gc.collect()
        for d in ("/usr/local/lib/android", "/usr/share/dotnet", "/opt/ghc"):
            subprocess.run(["sudo", "rm", "-rf", d], check=False)
        h, p = local()
        spine = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in h["household_spine"]])
        acs = spine == "acs_2024_1yr"
        ci = np.nan_to_num(h["household_support_clone_index"].astype(float), nan=9).astype(int)
        kh = np.where(acs, "acs", np.where(ci == 0, "survey", "copies"))
        k = np.where(acs, -1, np.nan_to_num(h["household_source_id"].astype(float), nan=-1).astype(np.int64) * 10 + ci)
        j = np.clip(np.searchsorted(natkey, k), 0, len(natkey) - 1)
        assert (natkey[j] == k)[~acs].all()
        w00 = np.where(acs, 0, natinit[j] * 0.2)  # the national fit's own starting weights
        w0, w1 = np.where(acs, 0, natfinal[j] * 0.2), h["household_weight"].astype(float)
        RES["cps_homes"] = [int((~acs).sum()), len(natkey)]
        RES["cps_homes_in_another_state_than_national"] = int((h["state_fips"].astype(int) != natstate[j])[~acs].sum())
        RES["cps_homes_in_another_county_than_national"] = int((np.array([str(int(c)).zfill(5) for c in h["county_fips"]]) != natcounty[j])[~acs].sum())
        RES["national_total"] = float(total)
    o = np.argsort(h["household_id"])
    at = o[np.searchsorted(h["household_id"], p["person_household_id"], sorter=o)]
    assert np.array_equal(h["household_id"][at], p["person_household_id"])
    x = np.nan_to_num(p[F].astype(float))
    oth = sum(np.nan_to_num(p[c].astype(float)) for c in E[1:])
    earn = x + oth + np.nan_to_num(p[E[0]].astype(float))
    kind, home, unit = kh[at], np.nan_to_num(h["household_source_id"].astype(float), nan=-1).astype(np.int64)[at], p["person_tax_unit_id"].astype(np.int64)
    p0, p1 = w0[at], w1[at]
    RES["share_of_weight"] = {k: [float(w0[kh == k].sum() / w1.sum()), float(w1[kh == k].sum() / w1.sum())] for k in np.unique(kh)}
    RES["amounts_on_acs_rows"] = int((x[kind == "acs"] != 0).sum())
    RES["split"] = split(x, unit, home, kind, p0, p1)
    RES["matched"] = matched(h, at, x, earn, kh, w0, w1)
    RES["ratios"] = ratios(at, x, oth, kh, w0, w1)
    RES["check_totals_b"] = {c: float((np.nan_to_num(p[c].astype(float)) * p1).sum() / 1e9) for c in E}
    on = x != 0
    st = h["state_fips"].astype(int)[at]
    if PART == "p0":
        sc = np.unique(h["state_fips"].astype(int))
        RES["giveaway_states"] = giveaway(None, st, x, p1, home, {"country": np.zeros(len(sc), int)})
        return
    cty = np.array([int(c) for c in h["county_fips"]])[at]
    codes, i = dense(cty)
    e, f = np.bincount(i, earn * p1), np.bincount(i, x * p1)
    pos = e > 0
    s = f[pos] / e[pos]
    q = np.percentile
    RES["counties"] = {"n": len(codes), "earnings_b": float(e.sum() / 1e9), "at_or_below_zero": int((~pos).sum()), "above": {str(t): int((s > t).sum()) for t in (0.01, 0.05, 0.1)}, "below": {str(t): int((s < -t).sum()) for t in (0.01, 0.05, 0.1)},
                       "p95_p99": [float(q(s, 95)), float(q(s, 99))], "size_p95_p99": [float(q(np.abs(s), 95)), float(q(np.abs(s), 99))]}
    RES["counties"]["share_times_k"] = {str(m): {"above": [int((s * m > t).sum()) for t in (0.01, 0.05, 0.1)], "below": [int((s * m < -t).sum()) for t in (0.01, 0.05, 0.1)]} for m in (0.85, 0.9, 0.95, 1, 1.0346, 1.05, 1.1, 1.15, 1.2, 1.3)}
    pair = np.unique(np.stack([i[on], home[on]]), axis=1)
    nh_ = np.bincount(pair[0], minlength=len(codes))
    big = np.zeros(len(codes), bool)
    big[np.where(pos)[0]] = np.abs(s) > 0.05
    top = np.zeros(len(codes))
    for j in np.unique(i[on]):
        m = on & (i == j)
        b = np.bincount(dense(home[m])[1], np.abs(x[m] * p1[m]))
        top[j] = b.max() / b.sum()
    kinds_present = {k: np.bincount(i[on & (kind == k)], minlength=len(codes)) > 0 for k in ("survey", "copies")}
    size = {"0": nh_ == 0, "1": nh_ == 1, "2-4": (nh_ >= 2) & (nh_ <= 4), "5-9": (nh_ >= 5) & (nh_ <= 9), "10+": nh_ >= 10}
    RES["farm_homes_per_county"] = {k: int(m.sum()) for k, m in size.items()}
    RES["one_home_over_half"] = int((top > 0.5).sum())
    g = json.load(open(HERE + "/groups.json"))
    a, b = np.isin(codes, [int(c) for c in g["a"]]), np.isin(codes, [int(c) for c in g["b"]])
    RES["over_5pct"] = {"n": int(big.sum()), "by_homes": {k: int((m & big).sum()) for k, m in size.items()}, "one_home_over_half": int((big & (top > 0.5)).sum()), "in_a": int((big & a).sum()), "not_in_b": int((big & ~b).sum()), "with_survey_amounts": int((big & kinds_present["survey"]).sum()), "by_state": {str(k): int(v) for k, v in zip(*np.unique(codes[big] // 1000, return_counts=True))}}
    RES["group_a"] = {"n": int(a.sum()), "without": int((a & (nh_ == 0)).sum()), "share_of_all": float(f[a].sum() / f.sum()), "homes_share": float(w1[np.isin(np.array([int(c) for c in h["county_fips"]]), codes[a])].sum() / w1.sum())}
    # People's weight in each county: are farm homes where people are?
    pw = np.bincount(i, p1)
    r = np.argsort(np.argsort(-pw))
    RES["homes_with_an_amount_in_the_most_populous_tenth"] = float(len(np.unique(home[on & (r[i] < len(codes) // 10)])) / len(np.unique(home[on])))
    with open(fetch(C + "county_reliability.csv"), encoding="utf8", newline="") as z:
        gr = {int(v["county_fips"]): v["grade"] for v in csv.DictReader(z)}
    grade = np.array([gr.get(int(c), "none") for c in codes])
    pr = (np.argsort(np.argsort(pw, kind="stable"), kind="stable") + 1) / len(codes)
    tenth = np.ceil(pr * 10 - 1e-12).astype(int)
    RES["over_5pct"]["by_grade"] = {str(k): int(v) for k, v in zip(*np.unique(grade[big], return_counts=True))}
    # Weights as if each half had been raised as a whole.
    base = {k: w1[kh == k].sum() / w0[kh == k].sum() for k in ("survey", "copies")}
    u = p0 * np.where(kind == "survey", base["survey"], np.where(kind == "copies", base["copies"], 0))
    fp = np.bincount(i, x * u)
    ep = e - f + fp
    sp = np.divide(fp, ep, out=np.zeros(len(ep)), where=ep > 0)
    RES["each_half_raised_as_a_whole"] = {"net": float(fp.sum() / 1e9), "over_5pct_either_way": int((np.abs(sp) > 0.05).sum()), "above": {str(t): int((sp > t).sum()) for t in (0.01, 0.05, 0.1)}}
    # And each half at the level its own source gives: the national fit's starting weights, raised to the half's final share of homes.
    b2 = {k: w1[kh == k].sum() / w00[kh == k].sum() for k in ("survey", "copies")}
    u2 = w00[at] * np.where(kind == "survey", b2["survey"], np.where(kind == "copies", b2["copies"], 0))
    f2 = np.bincount(i, x * u2)
    e2 = e - f + f2
    s2 = np.divide(f2, e2, out=np.zeros(len(e2)), where=e2 > 0)
    RES["each_half_at_its_source_level"] = {"net": float(f2.sum() / 1e9), "over_5pct_either_way": int((np.abs(s2) > 0.05).sum()), "above": {str(t): int((s2 > t).sum()) for t in (0.01, 0.05, 0.1)}, "below": {str(t): int((s2 < -t).sum()) for t in (0.01, 0.05, 0.1)}, "size_p95_p99": [float(q(np.abs(s2), 95)), float(q(np.abs(s2), 99))]}
    # States shown at final weights that would fail the same test at starting weights.
    RES["states_shown_that_fail_at_start"] = [int(z) for z in np.unique(st) if safe(x * p1, home, on & (st == z)) and not safe(x * p0, home, on & (st == z))]
    # State by state: which way the shown state totals would survive a stricter rule is in giveaway.
    say("counties done")
    RES["giveaway_with_a_stricter_state_rule"] = giveaway(None, cty, x, p1, home, {"state": codes // 1000, "country": np.zeros(len(codes), int)}, strict=True)
    RES["giveaway"] = giveaway(None, cty, x, p1, home, {"state": codes // 1000, "country": np.zeros(len(codes), int), "grade": grade, "tenth": tenth, "a": a.astype(int), "b": b.astype(int)})
    RES["giveaway_state_and_country_only"] = giveaway(None, cty, x, p1, home, {"state": codes // 1000, "country": np.zeros(len(codes), int)})


def test():
    P, hid = [], 0
    for c, n, v in ((1001, 20, 100.0), (1003, 1, 500.0), (1005, 1, -300.0), (2001, 30, 100.0), (2003, 30, 90.0), (3001, 30, 100.0), (3003, 1, 50.0), (4001, 30, 10.0), (4003, 4, 10.0), (4005, 8, 20.0)):
        for k in range(n):
            P.append((c, hid, v if n == 1 else v * (1 + k % 3) * (-1 if k % 2 else 1)))
            hid += 1
    P = np.array(P)
    pl, home, x = P[:, 0].astype(int), P[:, 1].astype(int), P[:, 2]
    w = np.ones(len(x))
    codes = np.unique(pl)
    r = giveaway(None, pl, x, w, home, {"state": codes // 1000, "country": np.zeros(len(codes), int)})
    r2 = giveaway(None, pl, x, w, home, {"state": codes // 1000, "country": np.zeros(len(codes), int)}, strict=True)
    assert not r2["gains"]["places_pinned_exactly"] and not r2["net"]["places_pinned_exactly"], r2
    kind = np.where(home % 2 == 0, "survey", "copies")
    s = split(x, home, home, kind, w, w * 2)
    h = {"state_fips": np.ones(len(x))}
    m = matched(h, np.arange(len(x)), np.append(x[:-40], np.zeros(40)), np.arange(len(x)) % 7 * 1.0, kind, w, w * 3)
    RES["test"] = {"giveaway": r, "split": s, "matched": m}
    assert r["net"]["places_pinned_exactly"] == ["3003"], r["net"]
    assert r["gains"]["places_pinned_exactly"] == ["1003", "3003"], r["gains"]
    assert r["losses"]["places_pinned_exactly"] == ["1005"], r["losses"]
    assert abs(s["all"]["final"]["net"] - 2 * x.sum() / 1e9) < 1e-15
    assert s["survey"]["records"] == [int(((home % 2 == 0) & (x > 0)).sum()), int(((home % 2 == 0) & (x < 0)).sum())]
    v = m["survey, earnings"]
    assert abs(v["gains_if"] - v["gains"]) < 1e-15 and v["homes_unmatched"] == 0
    RES["test_passed"] = True


try:
    test() if PART == "pt" else run()
finally:
    json.dump(RES, open(f"{OUT}/{PART}.json", "w"), indent=1, default=str)
    say("done")
