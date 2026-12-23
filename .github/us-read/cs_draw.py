"""Rerun the build's child-support stage on the public December file. usage: cs_draw.py <h5> <calibrated|equal> <out.json> [all]. Prints totals and shares only."""
import json, os, sys, time
import h5py, numpy as np, pandas as pd
from importlib.metadata import version
from importlib.resources import files
from types import SimpleNamespace
from microcosm.build.source_manifest import load_source_manifest
from microcosm.build.us_runtime import child_support as cs
from microcosm.build.us_runtime.support_provenance import support_role_series
from microcosm.fit import RegimeGatedQRF
h5, weighting, out = sys.argv[1:4]; every = sys.argv[4:] == ["all"]; t0 = time.time(); f = h5py.File(h5, "r")


def table(name, columns=None):
    t = f[name]["table"]; names = [c for c in t.dtype.names if c in columns] if columns else [c for c in t.dtype.names if c != "index"]
    parts = [{c: x[c].copy() for c in names} for x in (t[a:a + 20_000] for a in range(0, t.shape[0], 20_000))]
    return pd.DataFrame({c: (np.char.decode(v, "utf-8").astype(object) if v.dtype.kind == "S" else v) for c, v in ((c, np.concatenate([p[c] for p in parts])) for c in names)})


P = ["person_id", "person_household_id", "person_tax_unit_id", "tax_unit_role_input", "is_female", "age", "has_esi", "employment_income_before_lsr", "self_employment_income_before_lsr", "social_security_retirement", "social_security_disability",
     "social_security_survivors", "social_security_dependents", "child_support_received", "child_support_expense", "person_support_channel", "person_support_clone_index", "person_source_id"]
person, unit, home = table("person", P), table("tax_unit", ["tax_unit_id", "filing_status_input"]), table("household", ["household_id", "household_weight"])
w = home.set_index("household_id").household_weight.astype(float).loc[person.person_household_id.values].values
frame = SimpleNamespace(table=lambda name: {"person": person, "tax_unit": unit}[name])
x = cs._person_child_support_predictors(frame).add_prefix(cs._PREDICTOR_PREFIX)
role = np.asarray(support_role_series(person, entity="person").astype(str)); asec, puf = role == "asec", role == "puf_tax_detail"; assert (asec | puf).all() and asec.sum() > 3e5 and puf.sum() > 3e5, np.unique(role)
base = pd.concat([person, x], axis=1); base["person_weight"] = w if weighting == "calibrated" else np.where(w > 0, 1.0, 0.0)
stage = load_source_manifest(files("microcosm.build.us").joinpath("source_stages.json")).stage_map()[cs.US_CHILD_SUPPORT_STAGE_NAME]
op = next(o for o in stage.operations if o.kind == "impute_child_support_to_puf_support")
if every: op = SimpleNamespace(kind=op.kind, parameters={**dict(op.parameters), "max_train_samples": 10**9})
# B: the survey half again, as if it were the tax-file half.
again = base[asec].copy(); channel = str(person.person_support_channel[puf].mode()[0]); again["person_support_channel"] = channel; again["person_support_clone_index"] = 1
known = pd.concat([base[asec], again], ignore_index=True)
assert (np.asarray(support_role_series(known, entity="person").astype(str)) == np.repeat(["asec", "puf_tax_detail"], asec.sum())).all()
sets = {"A": (base, puf, w), "B": (known, np.repeat([False, True], asec.sum()), np.tile(w[asec], 2))}
OUT = ("child_support_expense", "child_support_received")


def shares(d, mask, weight):
    return {c: {"share": float(weight[mask & (d[c].values > 0)].sum() / weight[mask].sum()), "bn": float((weight * d[c].values)[mask].sum() / 1e9)} for c in OUT}


result = {"versions": {p: version(p) for p in ("scikit-learn", "numpy", "pandas")}, "weights": weighting, "every_row": every, "operation": {k: str(v) for k, v in dict(op.parameters).items()}, "stored": {"survey": shares(base, asec, w), "tax_file": shares(base, puf, w)}, "runs": []}
for seed in ((0, 1) if every else range(6)):
    for gate in (None, "cross_fitted"):
        for name, (d, mask, weight) in sets.items():
            seen = {}

            def factory(**kwargs):
                if gate: kwargs["gate_calibration"] = gate
                model = RegimeGatedQRF(**kwargs); fit = model.fit
                def watched(*a, **k): seen["payers"] = int((a[0].child_support_expense > 0).sum()); seen["rows"] = len(a[0]); return fit(*a, **k)
                model.fit = watched; return model
            cs.QRF = factory; t = time.time(); r = cs.impute_us_child_support_to_puf_support_from_manifest(d, op, SimpleNamespace(config=SimpleNamespace(seed=seed)))
            assert (r[~mask][list(OUT)].values == d[~mask][list(OUT)].values).all(), "a survey row changed"
            result["runs"].append({"test": name, "seed": seed, "gate": gate or "build", **seen, **shares(r, mask, weight), "seconds": round(time.time() - t, 1)}); print(json.dumps(result["runs"][-1]), flush=True)
            json.dump(result, open(out, "w"), indent=1)
print(json.dumps(result["stored"])); print(f"done in {time.time() - t0:.0f} s")
