"""Cut the county build's public inputs to a sample. The tool itself stays as it is.

usage: sample.py acs <downloads> <ladder.npz> <acs inputs> <manifest>   |   sample.py donor <donor.h5> <release_manifest.json> <run_identity.json> <national folder>
"""
import csv, hashlib, io, json, os, sys, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd
TREE = os.environ["TREE"]; sys.path.insert(0, f"{TREE}/tools"); t0 = time.time()
say = lambda *a: print(f"{time.time() - t0:6.0f}s", *a, flush=True)
BASE, PER_COUNTY, GQ, DONORS = (int(os.environ.get(k, v)) for k, v in (("ACS_BASE", 40), ("ACS_PER_COUNTY", 12), ("ACS_GQ", 5), ("DONORS", 85000)))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    return h.hexdigest()

if sys.argv[1] == "acs":
    import us_acs_local_county_surface as county
    down, ladder, inputs, out = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]); csv.field_size_limit(1 << 30)
    many = {}
    for c, where in county.county_puma_overlaps(ladder, "county_fips_2023").items():
        for puma, _ in where: many[puma] = many.get(puma, 0) + 1
    hus, pus = zipfile.ZipFile(down / "csv_hus.zip"), zipfile.ZipFile(down / "csv_pus.zip"); names = lambda z, p: sorted(n for n in z.namelist() if Path(n).name.lower().startswith(p) and n.lower().endswith(".csv")); parts = []
    for n in names(hus, "psam_hus"):
        with hus.open(n) as f:
            head = pd.read_csv(f, nrows=0).columns; st = "STATE" if "STATE" in head else "ST"
        with hus.open(n) as f: parts.append(pd.read_csv(f, usecols=["SERIALNO", st, "PUMA", "NP", "TYPEHUGQ"], dtype=str).rename(columns={st: "ST"}))
    h = pd.concat(parts, ignore_index=True); h = h[h.NP.astype(int) > 0]; h["puma"] = h.ST.astype(int) * 100000 + h.PUMA.astype(int); h["gq"] = h.TYPEHUGQ.astype(int) != 1
    say("occupied records", len(h), "group quarters", int(h.gq.sum()), "PUMAs", h.puma.nunique(), "not in the ladder", len(set(h.puma) - set(many)))
    h["key"] = [hashlib.sha256(("try-1226:" + s).encode()).hexdigest() for s in h.SERIALNO]; h = h.sort_values(["puma", "gq", "key"]); g = h.groupby(["puma", "gq"]).SERIALNO; have = g.transform("size").to_numpy()
    want = np.where(h.gq, GQ, BASE + PER_COUNTY * h.puma.map(many).fillna(1).to_numpy(int)); take = np.minimum(want, have); keep = g.cumcount().to_numpy() < take; rate = dict(zip(h.SERIALNO[keep], (have / take)[keep]))
    say("homes kept", int((keep & ~h.gq).sum()), "group-quarters records kept", int((keep & h.gq).sum()), "largest number of counties in a PUMA", max(many.values()))
    made = {}
    for src, prefix, weight, name in ((hus, "psam_hus", "WGTP", "csv_hus.zip"), (pus, "psam_pus", "PWGTP", "csv_pus.zip")):
        tmp = inputs / name; inputs.mkdir(parents=True, exist_ok=True); rows = total = new = 0
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z, z.open(zipfile.ZipInfo(f"{prefix}a.csv", (2026, 12, 26, 0, 0, 0)), "w", force_zip64=True) as raw, io.TextIOWrapper(raw, "utf-8", newline="") as text:
            put = csv.writer(text, lineterminator="\n"); first = None
            for n in names(src, prefix):
                with src.open(n) as f:
                    r = csv.reader(io.TextIOWrapper(f, "utf-8-sig", newline="")); head = next(r); first = first or (put.writerow(head), head)[1]; assert head == first; s, w = head.index("SERIALNO"), head.index(weight)
                    for row in r:
                        total += int(row[w] or 0)
                        if (k := rate.get(row[s])) is None: continue
                        if (v := int(row[w] or 0)) > 0: row[w] = str(max(1, round(v * k)))
                        put.writerow(row); rows += 1; new += int(row[w] or 0)
        d = sha(tmp); (inputs / d).mkdir(exist_ok=True); tmp.rename(inputs / d / name); made[name] = (d, (inputs / d / name).stat().st_size); say(name, "rows", rows, "weight in the whole file", total, "in the sample", new, "bytes", made[name][1])
    m = json.loads((Path(TREE) / "packages/microcosm-build/src/microcosm/build/us_runtime/acs_2024_1yr_sources.json").read_text())
    for a in m["artifacts"]: a["sha256"], a["size_bytes"] = made[a["filename"]]
    out.write_text(json.dumps(m, indent=1)); say("manifest written")
else:
    import tables
    from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households, load_legacy_calibrated_us_h5, read_nullable_us_h5_metadata, write_nullable_us_h5
    from microcosm.frame import MassChange
    src, manifest, identity, out = map(Path, sys.argv[2:6]); m = json.loads(manifest.read_text()); entry, = [a for a in m["artifacts"].values() if a["kind"] == "microdata"]; assert sha(src) == entry["sha256"]
    f = load_legacy_calibrated_us_h5(src); H = f.table("household"); n = len(H); say("donor homes", n, "people", f.n("person")); w0 = np.asarray(f.weights_for("household").values, float)
    source = "household_source_id" if "household_source_id" in H.columns else "household_id"; group = pd.factorize(H[source])[0]; G = group.max() + 1; say("grouped by", source, "groups", G)
    at = pd.Index(H.household_id); person = f.table("person"); ph = at.get_indexer(person.person_household_id); assert (ph >= 0).all(); rare = {}
    for e in f.entities:
        T = f.table(e)
        if e == "person": home = ph
        elif e == "household": home = np.arange(n)
        else: first = person.drop_duplicates(f"person_{e}_id"); home = pd.Series(at.get_indexer(first.person_household_id), index=first[f"person_{e}_id"].to_numpy()).reindex(T[f"{e}_id"]).to_numpy()
        ok = ~pd.isna(home); hg = np.full(len(T), -1); hg[ok] = group[home[ok].astype(int)]
        for c in T.columns:
            if c.endswith("_id"): continue
            v = T[c]; v = v.astype(str) if v.dtype == object or str(v.dtype).startswith(("string", "str", "category")) else pd.Series(np.asarray(v.astype("Float64").to_numpy(dtype=float, na_value=np.nan)))
            codes = pd.factorize(v, use_na_sentinel=False)[0]; common = np.bincount(codes).argmax(); far = np.unique(hg[(codes != common) & ok])
            if 0 < len(far) < 1200: rare[f"{e}.{c}"] = far
    say("columns whose signal sits in fewer than 1,200 groups", len(rare), sorted((len(v), k) for k, v in rare.items())[:60]); size = np.bincount(group)
    for least in (1200, 600, 300, 150):
        sure = np.zeros(G, bool)
        for v in rare.values():
            if len(v) < least: sure[v] = True
        say("threshold", least, "homes always kept", int(size[sure].sum()))
        if size[sure].sum() < DONORS * .5: break
    rest = np.flatnonzero(~sure); u = np.random.default_rng(20261226).random(G); p = (DONORS - size[sure].sum()) / size[rest].sum(); kept = sure | (u < p); scale = np.where(sure, 1.0, 1 / p); mine = kept[group]; pos = np.flatnonzero(mine)
    # The sample's weights are fitted to the whole file's own totals (homes by state, people, and what the employer-premium check adds up), so a check on a national total doesn't fail by chance.
    P = f.table("person"); num = lambda c: np.nan_to_num(P[c].astype("Float64").to_numpy(dtype=float, na_value=np.nan)) if c in P else say("not in the file:", c)
    own, paid, lf, prem, age = map(num, ("NOW_OWNGRP", "NOW_HIPAID", "PEMLR", "employer_sponsored_insurance_premiums", "age")); per = {"people": np.ones(len(P)), "premium": prem, "premium payers": (prem > 0) * 1.0}
    if age is not None: per |= {"under 18": (age < 18) * 1.0, "65 and over": (age >= 65) * 1.0}
    if own is not None and paid is not None and lf is not None:
        for k in (1, 2): per |= {f"holders, employed, paid {k}": ((own == 1) & np.isin(lf, (1, 2)) & (paid == k)) * 1.0, f"holders, not employed, paid {k}": ((own == 1) & ~np.isin(lf, (1, 2)) & (paid == k)) * 1.0}
    for c in ("employment_income_before_lsr", "social_security_retirement", "ssi_reported"):
        if c in P: per[c] = num(c)
    X = {k: np.bincount(ph, v, minlength=n) for k, v in per.items()}; st = H.congressional_district_geoid.astype(int).to_numpy() // 100 if "congressional_district_geoid" in H else np.zeros(n, int)
    for k in np.unique(st): X[f"homes {k}"] = (st == k) * 1.0
    A = np.column_stack(list(X.values())); T = w0 @ A; keepcol = T > 0; A, T, names = A[:, keepcol], T[keepcol], [k for k, q in zip(X, keepcol) if q]; B = A[pos] / T; d0 = w0[pos] * scale[group[pos]]; lam = np.zeros(B.shape[1]); say("before the fit, off by (%)", {k: round(100 * float(v), 2) for k, v in zip(names, d0 @ B - 1) if not k.startswith("homes")})
    for step in range(60):
        v = d0 * np.exp(np.clip(B @ (lam * w0.sum()), -1.5, 1.5)); gap = v @ B - 1
        if np.abs(gap).max() < 1e-8: break
        lam -= np.linalg.lstsq((B * v[:, None]).T @ B * w0.sum(), gap, rcond=1e-12)[0]
    ratio = v / d0; say("after", step, "steps off by at most (%)", round(100 * float(np.abs(gap).max()), 6), "weights changed by a factor of", np.round(np.quantile(ratio, [0, .01, .5, .99, 1]), 3).tolist())
    from microcosm.build.us_runtime.esi_premiums import us_esi_premiums_anchor_gate, us_esi_premiums_signal_gate
    def esi(name, q):
        for gate in (us_esi_premiums_anchor_gate(q, time_period=2024), us_esi_premiums_signal_gate(q)): say(name, gate.name, "passed" if gate.passed else "FAILED", list(gate.failures)[:3], "relative error", gate.details.get("relative_error"))
        return gate
    esi("whole donor file:", f); del P
    new = v * (w0.sum() / v.sum()); cd = H.congressional_district_geoid.astype(int).to_numpy() if "congressional_district_geoid" in H else None; say("homes kept", len(pos), "chance for the rest", round(p, 4), "districts", None if cd is None else (len(np.unique(cd)), len(np.unique(cd[pos]))))
    del f, H, person, T; r = LegacyCalibratedUSH5Households(src); s = r.select(pos); r.close(); old = s.weights_for("household"); assert np.allclose(old.values, w0[pos]); s = s.with_weights("household", old.with_values(new, old.kind), mass=MassChange(factor=float(new.sum() / old.total), reason="sample of the public donor file for a try-out"))
    esi("sample:", s); assert us_esi_premiums_anchor_gate(s, time_period=2024).passed
    attrs = {}
    with tables.open_file(str(src)) as h5:
        A = h5.root._v_attrs
        for k in A._v_attrnamesuser:
            v = A[k]; v = v.decode() if isinstance(v, bytes) else str(v) if isinstance(v, (str, np.str_)) else None
            if v and k.replace("_", "a").isalnum() and not k.startswith("PYTABLES"): attrs[k] = v
    try: kind = read_nullable_us_h5_metadata(src).get("artifact_kind")
    except Exception as x: kind = None; say("no metadata row:", type(x).__name__, str(x)[:120])
    say("root attributes", sorted(attrs), "kind", kind); rel = out / "releases/microcosm-us-2024-national"; rel.mkdir(parents=True); (out / "artifacts").mkdir(); to = out / "artifacts/microcosm_us_2024.h5"
    write_nullable_us_h5(s, to, period=2024, artifact_kind=str(kind or "sample_of_calibrated_us_h5"), root_attributes=attrs); entry["sha256"] = sha(to); (rel / "release_manifest.json").write_text(json.dumps(m, indent=1))
    record = json.loads(identity.read_text())["acs_local_snap_take_up"]["fill_propensity"]["record"]; (rel / "us_snap_state_take_up.json").write_text(json.dumps({"fill_propensity": record})); say("written", to.stat().st_size, "people", s.n("person"))
