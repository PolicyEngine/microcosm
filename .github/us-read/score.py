"""Read December's public US file and save totals only. usage: score.py <part> <output folder>"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

T0 = time.time()
N = "releases/microcosm-us-2024-national/"
FILES = {
    "N": (N + "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "2155df16b8cae2c30b30000355835a3a2d2c2a19", "23f749c8"),
    "F": (N + "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "5d986da457223e7546cdee72e6d53ebf2aba4167", "e3d0758c"),
}
KINDS = ["social_security_retirement", "social_security_survivors", "social_security_dependents", "social_security_disability"]
AGES = [0, 50, 62, 65, 70, 200]
LEVELS = [0.5, 0.69, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0]


def text(s):
    return s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).str.strip()


def people(v, fac, w):
    """Amounts after the four factors: how many people move how far."""
    a = v * fac
    was, now = v.sum(axis=1), a.sum(axis=1)
    single = (v > 0).sum(axis=1) == 1
    out = {"factor": fac.tolist(), "above 60000": float(w[now > 60000].sum()), "above 60000 before": float(w[was > 60000].sum()), "raised": {str(q): float(w[(was > 0) & (now > q * was)].sum()) for q in (1.5, 2, 3, 5)}}
    for i, c in enumerate(KINDS):
        m = single & (v[:, i] > 0)
        out[c] = {"people": float(w[m].sum()), "told": float((v[m, i] * w[m]).sum() / max(w[m].sum(), 1)), "scaled": float((a[m, i] * w[m]).sum() / max(w[m].sum(), 1))}
    return out


def main(part, folder):
    out = {}
    for f, (name, revision, want) in FILES.items():
        path = hf_hub_download("policyengine/populace-us", name, repo_type="dataset", revision=revision)
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if not sha.startswith(want):
            raise ValueError("unexpected file")
        notes = hf_hub_download("policyengine/populace-us", str(Path(name).parent / "calibration_diagnostics.json"), repo_type="dataset", revision=revision)
        notes = json.loads(Path(notes).read_text())
        k = notes["build"]["support_value_repairs"]["social_security_components"]["components"]
        with pd.HDFStore(path, "r") as h:
            person, home = h["person"], h["household"].set_index("household_id")["household_weight"]
        w = home.reindex(person["person_household_id"]).to_numpy(float)
        channel = text(person["person_support_channel"])
        two = channel.to_numpy() != "asec"
        x = person[KINDS].fillna(0).to_numpy(float) / np.array([k[c]["factor"] for c in KINDS])
        goal = np.array([k[c]["target"] for c in KINDS])
        row = {"sha": sha, "saved": k, "channels": {c: float(w[(channel == c).to_numpy()].sum()) for c in sorted(set(channel))}, "columns": [c for c in person.columns if any(q in c.lower() for q in ("role", "head", "spouse", "is_tax_unit", "ss_val", "resnss", "social_security"))]}
        own = pd.to_numeric(person["SS_VAL"], errors="coerce").fillna(0).to_numpy(float) > 0
        kinds = (x > 0).sum(axis=1)
        row["people"] = [
            {"copy": bool(c), "told": bool(t), "kinds": int(n), "rows": int(m.sum()), "people": float(w[m].sum()), "dollars": (x[m] * w[m, None]).sum(axis=0).tolist()}
            for c in (False, True) for t in (False, True) for n in range(5) if (m := (two == c) & (own == t) & (kinds == n)).any()
        ]
        role = text(person["tax_unit_role_input"]).str.upper() if "tax_unit_role_input" in person else None
        if role is not None:
            row["roles"] = {r: float(w[(role == r).to_numpy()].sum()) for r in sorted(set(role))}
            filer = role.isin(["HEAD", "SPOUSE"]).to_numpy()
        else:
            filer = person["is_tax_unit_head"].astype(bool).to_numpy() | person["is_tax_unit_spouse"].astype(bool).to_numpy()
        age = person["age"].to_numpy(float)
        drawn = x.copy()
        drawn[own | ~two] = 0.0
        told = x - drawn
        d = pd.DataFrame({"unit": person["person_tax_unit_id"].to_numpy(), "w": w, "filer own": own & filer, "other own": own & ~filer, "age": np.where(filer, age, -1), "filers": filer.astype(int), "draw": drawn.sum(axis=1), "draw on others": np.where(filer, 0, drawn.sum(axis=1))})[two]
        u = d.groupby("unit").agg({"w": "max", "filer own": "max", "other own": "max", "age": "max", "filers": "sum", "draw": "sum", "draw on others": "sum"})
        u["kind"] = np.where(u["filer own"], "filer told", np.where(u["other own"], "only others told", "nobody told"))
        u["bin"] = pd.cut(u["age"].clip(lower=0), AGES, right=False, labels=False)
        u["dollars"], u["other dollars"], u["with"] = u["draw"] * u["w"], u["draw on others"] * u["w"], np.where(u["draw"] > 0, u["w"], 0)
        g = u.groupby(["kind", "bin", "filers"]).agg(rows=("w", "size"), units=("w", "sum"), dollars=("dollars", "sum"), others=("other dollars", "sum"), drawn=("with", "sum")).reset_index()
        row["units"] = g.to_dict("records")
        none, only = g[g["kind"] == "nobody told"].set_index(["bin", "filers"]), g[g["kind"] == "only others told"].set_index(["bin", "filers"])
        rate = (none["dollars"] / none["units"]).reindex(only.index).fillna(0)
        extra = float((only["units"] * rate).sum() - only["dollars"].sum())
        base = drawn.sum(axis=1)
        D, T = float((base * w).sum()), (told * w[:, None]).sum(axis=0)
        row.update({"goal": goal.tolist(), "told": T.tolist(), "drawn": D, "drawn by kind": (drawn * w[:, None]).sum(axis=0).tolist(), "extra": extra, "levels": {}})
        row["now"] = people(x, goal / (x * w[:, None]).sum(axis=0), w)
        for s in LEVELS:
            total = T + s * D / 4
            v = told + (s * base / 4)[:, None]
            row["levels"][str(s)] = people(v, goal / total, w)
            row["levels"][str(s)]["one"] = float(goal.sum() / total.sum())
        out[f] = row
        print(f"[{time.time() - T0:5.0f}s]", f, len(person), flush=True)
        (folder / "four.json").write_text(json.dumps(out))
        del person


main(sys.argv[1], Path(sys.argv[2]))
