"""WITHOUT THE ZERO RULE for people who hold no unemployment benefit. Rerun one capped base step of the build on the public December file, at its cap and with every survey person. usage: cap_draw.py <module> <h5> <calibration npz> <out.json>. Prints totals and shares only."""
import importlib, inspect, json, re, sys, time, traceback
from importlib.metadata import version
from types import SimpleNamespace
import h5py, numpy as np, pandas as pd
from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
from microcosm.build.us_runtime import support_provenance as sp
name, h5, npz, out = sys.argv[1:5]; t0 = time.time(); f = h5py.File(h5, "r")
m = importlib.import_module(f"microcosm.build.us_runtime.{name}"); text = inspect.getsource(m)
words = set(re.findall(r'"([A-Za-z_0-9]+)"', text)) | {v for v in vars(m).values() if isinstance(v, str)} | {x for v in vars(m).values() if isinstance(v, (tuple, frozenset, set, list)) for x in v if isinstance(x, str)}
words |= {"person_id", "person_household_id", "person_tax_unit_id", "person_spm_unit_id", "person_family_id", "person_marital_unit_id", "person_support_channel", "person_support_clone_index", "person_support_source_id", "person_source_id", "person_spine", "source_year", "PERIDNUM"}


def table(key, every=False):
    t = f[key]["table"]; names = [c for c in t.dtype.names if c != "index" and (every or c in words)]
    parts = [{c: x[c].copy() for c in names} for x in (t[a:a + 20_000] for a in range(0, t.shape[0], 20_000))]
    return pd.DataFrame({c: (np.char.decode(v, "utf-8").astype(object) if v.dtype.kind == "S" else v) for c, v in ((c, np.concatenate([p[c] for p in parts])) for c in names)})


T = {"person": table("person"), **{g: table(g, True) for g in ("household", "tax_unit", "spm_unit", "family", "marital_unit")}}; person, home = T["person"], T["household"]
z = np.load(npz, allow_pickle=False); assert np.array_equal(np.asarray(home.household_weight, "float32"), np.asarray(z["household_weight"], "float32")), "the calibration file is in another order"
w = pd.Series(z["initial_household_weight"].astype(float), index=home.household_id).loc[person.person_household_id.values].values; assert np.isfinite(w).all() and (w >= 0).all()
W = SimpleNamespace(values=w); frame = SimpleNamespace(table=lambda k: T[k], schema=getattr(m, "US_SCHEMA", None), resolve_weights=lambda k: W, metadata={})
role = np.asarray(sp.support_role_series(person, entity="person").astype(str)); asec, puf = role == "asec", role == "puf_tax_detail"; assert (asec | puf).all() and min(asec.sum(), puf.sum()) > 3e5
one = lambda pattern: (lambda c: c[0] if len(c) == 1 else sys.exit(f"{pattern}: {c}"))([k for k in vars(m) if re.fullmatch(pattern, k)])
prefix = m._PREDICTOR_PREFIX if hasattr(m, "_PREDICTOR_PREFIX") else m._PUF_PREDICTOR_PREFIX
impute, derive, spec = (getattr(m, one(p)) for p in (r"impute_us_\w+_to_puf_support_from_manifest", r"derive_us_\w+_from_manifest", r"us_\w+_stage_spec")); spec = spec()
stage = person.copy(); stage[getattr(m, "_PERSON_WEIGHT_COLUMN", "person_weight")] = w
x = getattr(m, one(r"_person_\w+_predictors"))(frame); stage = pd.concat([stage.drop(columns=[prefix + c for c in x if prefix + c in stage]), x.add_prefix(prefix)], axis=1)
op = next(o for o in spec.operations if o.kind.startswith("impute_")); seen, how = {}, "derived by the step"


def keep(d, operation, context): seen["d"] = d; raise StopIteration


if name == "prior_year_income":   # the step derives before the copies are made, so the survey half goes in alone and the copies start at zero
    alone = derive(person[asec].drop(columns=[c for c in person if "support_" in c or c in ("employment_income_last_year", "self_employment_income_last_year", "previous_year_income_available")]).reset_index(drop=True), next(o for o in spec.operations if o.kind.startswith("derive_")), None)
    for c in ("employment_income_last_year", "self_employment_income_last_year", "previous_year_income_available"): v = np.zeros(len(stage)); v[asec] = alone[c].values.astype(float); stage[c] = v.astype(bool) if c.startswith("previous") else v
try:   # the step's own first operation writes the survey values
    run_source_stage(spec, tables={"person": stage}, operation_handlers={o.kind: (keep if o is op else derive) for o in spec.operations}, config=SourceRuntimeConfig(seed=0, target_year=2024))
except BaseException as e:
    if "d" not in seen:
        traceback.print_exc(); how = f"as stored in the file ({type(e).__name__})"; d = stage
        for c in getattr(m, one(r"US_\w+(?<!STAGE)(?<!ATTRIBUTION)_OUTPUT_COLUMNS") if name != "prior_year_income" else "_PUF_QRF_OUTPUT_COLUMNS"):
            if c not in d: s = T["spm_unit"].set_index("spm_unit_id")[c]; d[c] = s.loc[d.person_spm_unit_id].values
        seen["d"] = d
base = seen["d"].reset_index(drop=True); assert (base.person_id.values == person.person_id.values).all()
again = base[asec].copy(); again["person_support_channel"] = str(person.person_support_channel[puf].mode()[0]); again["person_support_clone_index"] = 1
for c in [c for c in base if c.endswith("_id") and c.startswith("person") and base[c].dtype.kind in "iu"]: again[c] += int(base[c].max()) + 1
known = pd.concat([base[asec], again], ignore_index=True); half = np.repeat([False, True], asec.sum())
assert (np.asarray(sp.support_role_series(known, entity="person").astype(str)) == np.where(half, "puf_tax_detail", "asec")).all()
sets = {"A": (base, puf, w), "B": (known, half, np.tile(w[asec], 2))}; real = importlib.import_module("microcosm.fit").RegimeGatedQRF; probe = {}


def factory(**kwargs):
    model = real(**kwargs); fit = model.fit
    def watched(*a, **k): probe["d"] = a[0]; return fit(*a, **k)
    model.fit = watched; return model


post = m.postprocess_us_weeks_unemployed_predictions; m.postprocess_us_weeks_unemployed_predictions = lambda predicted, *, unemployment_compensation, clip=None: post(predicted, unemployment_compensation=None, clip=clip)   # without the rule that zeroes weeks where no unemployment benefit is held
m.QRF = factory; cap = int(op.parameters["max_train_samples"]); limit = getattr(m, "_MAX_TRAIN_SAMPLES", None)
if limit is not None: m._MAX_TRAIN_SAMPLES = 10**9
def stats(d, cols, mask, weight):
    return {c: {"share": float(weight[mask & (v != 0)].sum() / weight[mask].sum()), "bn": float((weight * v)[mask].sum() / 1e9)} for c, v in ((c, pd.to_numeric(d[c], errors="coerce").fillna(0).values.astype(float)) for c in cols)}
result = {"step": name, "survey_values": how, "cap": cap, "versions": {p: version(p) for p in ("scikit-learn", "numpy", "pandas")}, "stops": {k: str(v) for k, v in vars(m).items() if "BAND" in k}, "runs": []}
for rows, seeds in ((cap, range(6)), (10**9, range(2))):
    o = SimpleNamespace(**{k: getattr(op, k) for k in ("kind",)}, parameters={**dict(op.parameters), "max_train_samples": rows})
    for a in dir(op):
        if not a.startswith("_") and not hasattr(o, a): setattr(o, a, getattr(op, a))
    if hasattr(m, "WEEKS_UNEMPLOYED_PUF_IMPUTATION_PARAMETERS"): m.WEEKS_UNEMPLOYED_PUF_IMPUTATION_PARAMETERS = dict(o.parameters)   # the step refuses any other cap
    for seed in seeds:
        for test, (d, mask, weight) in sets.items():
            t = time.time(); r = impute(d, o, SimpleNamespace(config=SimpleNamespace(seed=seed, target_year=2024)))
            cols = [c for c in r if c in d and c in words and not c.startswith(prefix) and not pd.Series(r[c].values[mask]).equals(pd.Series(d[c].values[mask]))] if "cols" not in result else result["cols"]
            result.setdefault("cols", cols); result.setdefault("survey", stats(base, cols, asec, w))
            assert all(np.array_equal(pd.to_numeric(r[c]).values[~mask].astype(float), pd.to_numeric(d[c]).values[~mask].astype(float), equal_nan=True) for c in cols), "a survey row changed"
            result["runs"].append({"test": test, "seed": seed, "rows": min(rows, len(probe["d"])), "with_an_amount": {c: int((pd.to_numeric(probe["d"][c], errors="coerce").fillna(0) != 0).sum()) for c in cols if c in probe["d"]}, "out": stats(r, cols, mask, weight), "seconds": round(time.time() - t, 1)})
            print(json.dumps(result["runs"][-1]), flush=True); json.dump(result, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in result.items() if k != "runs"})); print(f"done in {time.time() - t0:.0f} s")
