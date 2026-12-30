"""Both programs on invented random surveys: same five files, or the same counts and both stop. usage: fuzz.py FOLDER FIRST LAST"""
import csv, random, subprocess, sys, shutil
from pathlib import Path
HERE = Path(__file__).parent
YEARS = (2024, 2025, 2026)
root, first, last = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

def save(p, rows, rnd):
    f = list(rows[0]); rnd.shuffle(f)
    with p.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, f); w.writeheader(); w.writerows(rows)

def world(seed, d):
    r = random.Random(seed); few = r.random() < .5
    states = r.sample([1, 2, 6, 11, 36, 48, 56], r.choice([1, 2, 4])); values = [r.randrange(1, 2_000_000) for _ in range(9)] + [50_000, 100_000, 200_000, 300_000]
    faults = r.random() < (.45 if seed < 1000 else .1); big = seed >= 1000  # From 1000 on: large enough to run through.
    for y in YEARS:
        hh, pp = [], []
        for i in r.sample(range(1, 900), r.choice([300, 500]) if big else r.choice([70, 130, 200])):
            seq = r.choice([str(i), f"{i:05d}"])
            h = dict(H_HHTYPE=r.choices([1, 2, 3], [20, 1, 1])[0], H_TENURE=r.choices([1, 2, 3], [20, 2, 1])[0], H_SEQ=seq, HSUP_WGT=r.randrange(1, 300_000), HPROP_VAL=r.choice(values) if few else r.randrange(1, 3_000_000),
                     HPRES_MORT=r.choice([1, 2]), H_LIVQRT=r.choices([1, 5, 6, 2], [6, 2, 1, 1])[0], GESTFIPS=r.choice(states), HFOODSP=r.choices([1, 2, 0], [2, 6, 1])[0], H_NUMPER=r.randrange(1, 9), HTOTVAL=r.choice([0, 50_000, 120_000, 49_999]) if few else r.randrange(-20_000, 400_000))
            hh.append(h); pp.append(dict(PH_SEQ=seq, PERRP=r.choice([40, 41]), A_AGE=r.randrange(16, 90)))
            if r.random() < .5: pp.append(dict(PH_SEQ=seq, PERRP=r.choice([42, 48]), A_AGE=r.choice(["", 5, 70])))
        if faults and r.random() < .3:
            h = r.choice(hh)
            k = r.randrange(9)
            if k == 0: h["HSUP_WGT"] = 0
            elif k == 1: h["HPROP_VAL"] = r.choice([0, "", -1])
            elif k == 2: h["HPRES_MORT"] = r.choice([0, "", 3])
            elif k == 3: pp.append(dict(PH_SEQ=h["H_SEQ"], PERRP=40, A_AGE=50))
            elif k == 4: hh.append(dict(h))
            elif k == 5: h["HTOTVAL"] = r.choice(["", "1.0", "NA", "1.5"])
            elif k == 6: next(p for p in pp if p["PH_SEQ"] == h["H_SEQ"])["A_AGE"] = r.choice(["", "x"])
            elif k == 7: h["GESTFIPS"] = r.choice(["", " "])
            else:
                for x in hh: x["HTOTVAL"] = r.choice([0, -1])
        r.shuffle(hh); r.shuffle(pp)
        save(d / f"hhpub{y % 100}.csv", hh, r); save(d / f"pppub{y % 100}.csv", pp, r)
    rows = []
    for i in range(r.choice([2200, 4000]) if big else r.choice([300, 900, 2200])):
        loan = r.random() < .6; a = r.choice([1, 2]) if loan and r.random() < .9 else 3; b = r.choice([1, 2, 4]) if loan and (a == 3 or r.random() < .2) else 3
        h = dict(SERIALNO=f"2024HU{i:07d}", TYPEHUGQ=r.choices([1, 2], [30, 1])[0], NP=r.choices([0, 1, 2, 3, 7], [1, 6, 9, 5, 2])[0], TEN=1 if loan else 2, STATE=r.choice(states + [72]), WGTP=r.choices([0, r.randrange(1, 400)], [1, 60])[0], BLD=r.choices([1, 2, 3, 10], [7, 20, 3, 1])[0],
                 VALP=r.choice(values) if few else r.randrange(1, 3_000_000), HINCP=r.choice([0, 50_000, 120_000]) if few else r.randrange(-20_000, 400_000), ADJINC=r.choice([1_000_000, 1_015_979]), ADJHSG=r.choice([1_000_000, 1_012_345]), FS=r.choice([1, 2, 2]), HHLDRAGEP=r.randrange(16, 95),
                 TAXAMT=r.choice(["", 0, r.randrange(1, 20_000)]), INSP=r.choice(["", 0, r.randrange(1, 9_000)]), CONP=r.choice(["", 0, r.randrange(1, 900)]), MRGX=a, MRGP=r.randrange(1, 6_000) if a < 3 else r.choice(["", "junk"]), MRGT=r.choice([1, 2]) if a < 3 else "", MRGI=r.choice([1, 2]) if a < 3 else "", SMX=b, SMP=r.randrange(0, 900) if b != 3 else "")
        rows.append(h)
    if faults:
        for _ in range(r.randrange(0, 4)):
            h = r.choice(rows); k = r.randrange(11)
            if k == 0: h["VALP"] = r.choice(["", 0])
            elif k == 1: h["MRGP"] = r.choice(["", 0, -4])
            elif k == 2: h["SERIALNO"] = r.choice(["", rows[0]["SERIALNO"], "a\nb", "NA", 'x,"y'])
            elif k == 3: h["HINCP"] = r.choice(["", "1.0", "NA"])
            elif k == 4: h.update(TEN=2, MRGX=1)
            elif k == 5: h["SMP"] = ""
            elif k == 6: h["HHLDRAGEP"] = r.choice(["", " "])
            elif k == 7: h.update(TEN=1, MRGX=3, SMX=3)
            elif k == 8: h["TYPEHUGQ"] = r.choice(["", 3])
            elif k == 9: h["MRGT"] = r.choice(["", 0])
            else: h["NP"] = ""
    r.shuffle(rows); cut = r.randrange(1, len(rows))
    save(d / "psam_husa.csv", rows[:cut], r); save(d / "psam_husb.csv", rows[cut:], r)

tally = {}
for seed in range(first, last):
    d = root / f"w{seed}"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); world(seed, d); said = {}
    for n in ("one", "two"):
        o = d / n; o.mkdir()
        p = subprocess.run([sys.executable, "-B", HERE / n / "program.py", d, d, o / "homes.csv"], capture_output=True, text=True, cwd=d)
        said[n] = (p.returncode != 0, {f.name: f.read_bytes() for f in sorted(o.iterdir())}, (p.stderr.strip().splitlines() or [""])[-1][:170])
    a, b = said["one"], said["two"]; same = a[0] == b[0] and a[1] == b[1]
    kind = "both stop" + (" with counts" if a[1] else " before counts") if a[0] and b[0] else "both finish" if not a[0] and not b[0] else "one stops"
    tally[(kind, same)] = tally.get((kind, same), 0) + 1
    if not same: print(seed, kind, "| one:", a[2], "| two:", b[2], "| files", [f for f in sorted(set(a[1]) | set(b[1])) if a[1].get(f) != b[1].get(f)], flush=True)
    else: shutil.rmtree(d)
print(first, last, tally)
