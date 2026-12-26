"""Run the release checks and the county sum on one public file, as it is and with the two inputs. usage: trial2.py <output folder>. Names and weighted totals only; the output is sealed."""

import dataclasses
import gc
import json
import resource
import os
import sys
import time
import traceback
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime import asec_census_person_columns as census
from microcosm.build.us_runtime import release_input_coverage as coverage
from microcosm.build.us_runtime import survivor_income as survivor
from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5
from microcosm.build.us_runtime.support_provenance import support_copy_rank_series
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

sys.path.insert(0, os.path.join(os.environ["GITHUB_WORKSPACE"], "tools"))
import build_us_fiscal_refresh_release as release  # noqa: E402
import us_acs_local_county_surface as county  # noqa: E402

START = time.time()
OUT = Path(sys.argv[1])
URL = (
    "https://huggingface.co/datasets/policyengine/populace-us/resolve/5d986da457223e7546cdee72e6d53ebf2aba4167/"
    "releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5"
)
SHA = "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864"
RAW = ["FIN_VAL", "SRVS_VAL", "SUR_SC1", "SUR_SC2", "SUR_VAL1", "SUR_VAL2"]
PAIR = ["financial_assistance", "survivor_benefits"]
LINES = list(survivor.US_SURVIVOR_INCOME_ROUTED_COLUMNS)
answers = {}
warnings.simplefilter("ignore", pd.errors.PerformanceWarning)


def keep(name, value):
    answers[name] = value
    (OUT / "trial.json").write_text(json.dumps(answers, indent=1, default=str))
    print(f"[{time.time() - START:6.0f}s] {name}", flush=True)


def part(name, work):
    """One question; a failure is written down and the rest goes on."""
    try:
        keep(name, work())
    except Exception as error:  # noqa: BLE001
        keep(name, {"FAILED": f"{type(error).__name__}: {str(error)[:600]}"})
        traceback.print_exc()


def fetch(url, target):
    ask = urllib.request.Request(url, headers={"User-Agent": "microcosm-check/1.0"})
    for turn in range(4):
        try:
            with urllib.request.urlopen(ask, timeout=300) as reply, target.open("wb") as out:
                while block := reply.read(1 << 22):
                    out.write(block)
            return target
        except OSError:
            if turn == 3:
                raise
            time.sleep(45)


def money(x, w):
    x = np.nan_to_num(np.asarray(x, dtype=float))
    return {"bn": round(float(x @ w) / 1e9, 4), "m people": round(float(w[x != 0].sum()) / 1e6, 4)}


frame = load_legacy_calibrated_us_h5(fetch(URL, Path("file.h5")), expected_sha256=SHA)
Path("file.h5").unlink()
gc.collect()
person = frame.table("person")
w = np.asarray(frame.resolve_weights("person").values, dtype=float)
rank = support_copy_rank_series(person, entity="person").to_numpy()
survey = rank == 0


# ---------------------------------------------------------------- the checks, by the release tool's own functions
engine = PolicyEngineUSEngine()
manifest = coverage.load_release_input_coverage_manifest()
without = dataclasses.replace(manifest, columns=tuple(c for c in manifest.columns if c.name not in PAIR))


def names(failures):
    return {c: sum(c in line for line in failures) for c in PAIR}


def checks(f):
    cover = coverage.us_release_input_coverage_gate(f, engine)
    parity = release._ecps_parity_gate(f, known_gaps=coverage.us_ecps_parity_known_gaps_for(f))
    return {
        "coverage": {"passed": cover.passed, "failures": list(cover.failures), "naming the two": names(cover.failures), "built_before": sorted(cover.details.get("built_before", {})), "reported_only": cover.details.get("reported_only")},
        "parity": {"passed": parity.passed, "failures": list(parity.failures), "naming the two": names(parity.failures)},
    }


def older():
    out = checks(frame)
    bare = coverage.us_release_input_coverage_gate(frame, engine, manifest=without)
    out["the same coverage failures as with a list without the two"] = list(bare.failures) == out["coverage"]["failures"]
    counts = coverage.us_release_input_coverage_signal_counts(frame, engine)
    out["dry-run counts name the two"] = sorted(set(PAIR) & set(counts))
    return out


part("older file, checks", older)


def measured(f):
    home = f.table("household").assign(household_spine="asec_puf")
    return county.household_validation_measures(f.replace_tables(household=home))


kept = {}


def older_county():
    arrays, report = measured(frame)
    kept["older"], kept["report"] = arrays, report
    names_ = county.LATER_INCOME_COLUMNS
    try:
        county.LATER_INCOME_COLUMNS = ()
        was, said = measured(frame)
    finally:
        county.LATER_INCOME_COLUMNS = names_
    return {"arrays the same to the last bit": {k: np.asarray(was[k]).tobytes() == np.asarray(arrays[k]).tobytes() for k in arrays}, "receipt the same": said == report}


part("older file, county sum", older_county)

# ---------------------------------------------------------------- the six columns, read by the change's own reader
text = person["PERIDNUM"].map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).str.strip()
key = pd.DataFrame({"PERIDNUM": text.to_numpy(), "year": person["source_year"].astype(int).to_numpy()})
answered, seen = [], {}
for year in sorted(key["year"].unique()):
    pin = census._resolve_pin(int(year), None)
    path = fetch(pin.official_archive_url, Path(f"s{year}.zip"))
    member, form = census._read_member(path, pin, f"survey year {pin.survey_year}")
    path.unlink()
    t = member[["PERIDNUM", *RAW]].assign(year=int(year), PERIDNUM=member["PERIDNUM"].astype(str).str.strip())
    seen[int(year)] = {"form": form, "people": len(t), "types": sorted({str(t[c].dtype) for c in RAW}), "rules": survivor.us_survivor_income_receipt(t)}
    answered.append(t)
keep("Census's files by the change's own reader", seen)
told = key.merge(pd.concat(answered, ignore_index=True), on=["PERIDNUM", "year"], how="left", validate="many_to_one")
assert len(told) == len(person) and told[RAW].notna().all().all()
told.index = person.index

lines = {c: person[c].to_numpy(dtype=float) if c in person else np.zeros(len(person)) for c in LINES}
new = frame.with_columns("person", **lines, **{c: told[c].to_numpy(dtype=np.int64) for c in RAW})
new = new.with_columns("person", **survivor.derive_us_survivor_and_assistance_inputs(new.table("person")))
new = survivor.with_us_survivor_income_by_source(new, diagnostics={})
part("new file, checks", lambda: checks(new))
part("new file that lost both inputs", lambda: checks(new.replace_tables(person=new.table("person").drop(columns=PAIR))))
part("new file that lost one input", lambda: checks(new.replace_tables(person=new.table("person").drop(columns=PAIR[:1]))))


def new_county():
    arrays, report = measured(new)
    p = new.table("person")
    few = p["survivor_benefits"].to_numpy() + told["FIN_VAL"].to_numpy()
    want = np.where(survey, (told["SRVS_VAL"] + told["FIN_VAL"]).to_numpy(), few)
    at = pd.Index(new.table("household")["household_id"]).get_indexer(p["person_household_id"])
    want = np.bincount(at, weights=want, minlength=len(arrays["household_id"]))
    gain = arrays["household_income_approx"] - kept["older"]["household_income_approx"]
    hw = np.asarray(new.weights_for("household").values, dtype=float)
    return {"largest difference for one household": float(np.abs(gain - want).max()), "gain": money(np.where(np.abs(gain) > 1e-6, gain, 0), hw), "earnings the same": arrays["earnings"].tobytes() == kept["older"]["earnings"].tobytes(), "absent list the same": report["income_columns_absent"] == kept["report"]["income_columns_absent"]}


part("new file, county sum", new_county)
keep("largest memory, GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
bad = [k for k, v in answers.items() if isinstance(v, dict) and "FAILED" in v]
keep("questions that failed", bad)
sys.exit(1 if bad else 0)
