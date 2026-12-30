"""Do the real Census files meet the new rules on blanks? Prints counts only."""
import io, os, subprocess, tempfile, zipfile
import pandas as pd
RULES = {"PRDTRACE": (1, 26), "PEHSPNON": (1, 2), "PRDTHSP": (0, 8), "PAW_TYP": (0, 3)}
for survey in (2023, 2024, 2025, 2026):
    path = os.path.join(tempfile.gettempdir(), "asec.zip"); y = survey % 100
    url = f"https://www2.census.gov/programs-surveys/cps/datasets/{survey}/march/asecpub{y}csv.zip"
    if subprocess.run(["curl", "-sSfL", "-A", "curl", "-o", path, url]).returncode: print(survey, "not there"); continue
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if os.path.basename(n).lower().startswith("pppub") and n.lower().endswith(".csv"))
        head = pd.read_csv(io.BytesIO(z.read(name)), nrows=0).columns
        t = pd.read_csv(z.open(name), usecols=[c for c in [*RULES, "PAW_VAL", "PAW_YN", "PERIDNUM"] if c in head], dtype={"PERIDNUM": str})
    out = {c: {"blank": int(t[c].isna().sum()), "outside": int((~t[c].between(*r)).sum())} if c in t else "no such column" for c, r in RULES.items()}
    print(survey, len(t), out, "origin agrees with detail:", bool(((t.PEHSPNON == 1) == (t.PRDTHSP != 0)).all()), "paid without a type:", int(((t.PAW_VAL > 0) & (t.PAW_TYP == 0)).sum()), "same person number twice:", int(t.PERIDNUM.duplicated().sum()), flush=True)
    os.remove(path)
