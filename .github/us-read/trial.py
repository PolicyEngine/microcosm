"""Run the change's own code on one public file and add up. usage: trial.py <output folder>. Weighted totals only; the output is sealed."""

import gc
import hashlib
import json
import resource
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
from microcosm.build.us_runtime import scf_education_debt as debt
from microcosm.build.us_runtime import snap_fill_asset_propensity as snap
from microcosm.build.us_runtime import survivor_income as survivor
from microcosm.build.us_runtime.eligibility_inputs import (
    US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS,
    us_eligibility_inputs_signal_gate,
    with_us_eligibility_inputs,
)
from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5
from microcosm.build.us_runtime.support_provenance import support_copy_rank_series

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
OPEN = dict.fromkeys(("disabled_share_band", "full_time_student_share_band", "parent_share_band", "veterans_benefits_share_band"), (0.0, 1.0))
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


def prints(frame):
    out = {}
    for entity in frame.entities:
        table = frame.table(entity)
        for column in table.columns:
            seen = pd.util.hash_pandas_object(table[column], index=False).to_numpy()
            out[f"{entity}.{column}"] = hashlib.sha256(seen.tobytes()).hexdigest() + str(table[column].dtype)
    return out


frame = load_legacy_calibrated_us_h5(fetch(URL, Path("file.h5")), expected_sha256=SHA)
Path("file.h5").unlink()
gc.collect()
person = frame.table("person")
w = np.asarray(frame.resolve_weights("person").values, dtype=float)
rank = support_copy_rank_series(person, entity="person").to_numpy()
survey = rank == 0
keep("people, millions", {"survey half": w[survey].sum() / 1e6, **{f"copy {k}": w[rank == k].sum() / 1e6 for k in np.unique(rank[~survey])}})
keep("the same halves as the channel column", bool((person["person_support_channel"].map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).eq("asec").to_numpy() == survey).all()))

# ---------------------------------------------------------------- 1. a file from before the change
first = prints(frame)


def older():
    notes = {}
    stage = with_us_eligibility_inputs(frame, seed=0, time_period=2024)
    done = survivor.with_us_survivor_income_by_source(stage, diagnostics=notes)
    after = prints(done)
    gate = us_eligibility_inputs_signal_gate(done, **OPEN)
    return {
        "carries any of the eight names": sorted({*RAW, *PAIR} & set(frame.table("person").columns)),
        "the same object after the eligibility stage": stage is frame,
        "the same object after the survey-half step": done is stage,
        "columns compared": len(first),
        "columns that differ": sorted(k for k in first.keys() | after.keys() if first.get(k) != after.get(k)),
        "survey-half step": notes,
        "eligibility check": [gate.passed, list(gate.failures)],
        "lacks, by the older-file rule": sorted(survivor.us_inputs_older_files_lack(done)),
        "parity gaps added": sorted({g.variable for g in coverage.us_ecps_parity_known_gaps_for(done)} & set(PAIR)),
        "outside-help report": survivor.us_financial_assistance_report(done),
    }


part("older file", older)
bands = snap.SNAP_FILL_INCOME_BAND_LABELS
unit_w = np.asarray(frame.resolve_weights("spm_unit").values, dtype=float)
unit_rank = np.zeros(len(unit_w), dtype=np.int64)
np.maximum.at(unit_rank, pd.Index(frame.table("spm_unit")["spm_unit_id"]).get_indexer(person["person_spm_unit_id"]), rank)


def split(ratio, at):
    i = np.searchsorted(snap.SNAP_FILL_INCOME_BAND_EDGES[1:-1], ratio, side="right")
    return {b: round(float(unit_w[at & (i == k)].sum()) / 1e6, 4) for k, b in enumerate(bands)}


ratios = {}


def older_snap():
    """The ratio by the code under test, and by the list as it was before the change."""
    ratios["older"] = snap.us_snap_unit_income_ratio(frame)
    whole, groups = snap.SNAP_FILL_INCOME_COLUMNS, snap._SNAP_FILL_OLDER_BASE_GROUPS
    try:
        snap.SNAP_FILL_INCOME_COLUMNS = tuple(c for c in whole if c not in PAIR)
        snap.SNAP_FILL_PERSON_INPUT_COLUMNS = (*snap.SNAP_FILL_INCOME_COLUMNS, "age", "is_household_head")
        snap._SNAP_FILL_OLDER_BASE_GROUPS = tuple(g for g in groups if set(g) != set(PAIR))
        was = snap.us_snap_unit_income_ratio(frame)
    finally:
        snap.SNAP_FILL_INCOME_COLUMNS, snap._SNAP_FILL_OLDER_BASE_GROUPS = whole, groups
        snap.SNAP_FILL_PERSON_INPUT_COLUMNS = (*whole, "age", "is_household_head")
    return {"the same to the last bit": was.tobytes() == ratios["older"].tobytes(), "units": {"survey half": split(was, unit_rank == 0), "copies": split(was, unit_rank != 0)}}


def debt_income(f):
    return debt._recipients(f).features["household_income"].to_numpy()


def older_debt():
    ratios["debt"] = debt_income(frame)
    p = frame.table("person")
    whole = debt._RECIPIENT_HOUSEHOLD_INCOME_COLUMNS
    try:
        debt._RECIPIENT_HOUSEHOLD_INCOME_COLUMNS = tuple(c for c in whole if c not in PAIR)
        was = debt_income(frame)
    finally:
        debt._RECIPIENT_HOUSEHOLD_INCOME_COLUMNS = whole
    return {"the same to the last bit": was.tobytes() == ratios["debt"].tobytes(), "households": len(was), "people": len(p)}


part("older file, SNAP ratio", older_snap)
part("older file, debt income", older_debt)

# ---------------------------------------------------------------- 2. the six columns, read by the change's own reader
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

lists = {*snap.SNAP_FILL_INCOME_COLUMNS, *snap.SOCIAL_SECURITY_COMPONENTS, *(f"{c}_reported" for c in snap.SOCIAL_SECURITY_COMPONENTS), *debt._RECIPIENT_HOUSEHOLD_INCOME_COLUMNS, *debt._REQUIRED_RECIPIENT_PERSON_COLUMNS, *US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS, *LINES, "PECOHAB", "is_household_head", "is_unmarried_partner_of_household_head", "person_id", "PERIDNUM", "A_LINENO"}
slim = person[[c for c in person.columns if c in lists or c.startswith("person_") or "support" in c or "source" in c or "spine" in c]].copy()
absent = [c for c in LINES if c not in slim]
for c in absent:  # a line that this file doesn't have yet: zeros, for the trial only
    slim[c] = 0.0
keep("lines the file lacks, set to zero for the trial", absent)
frame = frame.replace_tables(person=slim)
del person
gc.collect()

# ---------------------------------------------------------------- 3. the change on that file
frame = frame.with_columns("person", **{c: told[c].to_numpy(dtype=np.int64) for c in RAW})
frame = frame.with_columns("person", **survivor.derive_us_survivor_and_assistance_inputs(frame.table("person")))
notes = {}
new = survivor.with_us_survivor_income_by_source(frame, diagnostics=notes)
old_p, new_p = frame.table("person"), new.table("person")
keep("survey-half step", notes)
halves = {"survey half": survey, "copies": ~survey}
for name, g in halves.items():
    keep(
        name,
        {
            "inputs": {c: money(new_p[c].to_numpy()[g], w[g]) for c in PAIR},
            "added to each line": {c: money((new_p[c].to_numpy() - old_p[c].to_numpy())[g], w[g]) for c in LINES},
            "each line before": {c: money(old_p[c].to_numpy()[g], w[g]) for c in LINES},
            "told, SRVS_VAL and FIN_VAL": {c: money(told[c].to_numpy()[g], w[g]) for c in ("SRVS_VAL", "FIN_VAL")},
            "told, by code": {k: money(sum(np.where(told[f"SUR_SC{i}"] == k, told[f"SUR_VAL{i}"], 0) for i in (1, 2))[g], w[g]) for k in range(11)},
        },
    )


def by_hand():
    """The same money by my own rule from the answers, person by person."""
    a = lambda *codes: sum(np.where(told[f"SUR_SC{i}"].isin(codes), told[f"SUR_VAL{i}"], 0) for i in (1, 2)).astype(float)
    on = lambda x: np.where(survey, x, 0.0)
    want = {
        "taxable_private_pension_income": on(0.59 * a(1, 9)), "tax_exempt_private_pension_income": on(0.41 * a(1, 9)),
        "taxable_public_pension_income": on(0.59 * a(2, 3, 4, 5)), "tax_exempt_public_pension_income": on(0.41 * a(2, 3, 4, 5)),
        "taxable_federal_pension_income": on(0.59 * a(2)), "estate_income": on(a(8)),
    }
    worst = {c: float(np.nanmax(np.abs(new_p[c].to_numpy() - old_p[c].to_numpy() - x))) for c, x in want.items()}
    worst["survivor_benefits"] = float(np.abs(new_p["survivor_benefits"].to_numpy() - a(6, 7, 10)).max())
    worst["financial_assistance"] = float(np.abs(new_p["financial_assistance"].to_numpy() - told["FIN_VAL"].to_numpy()).max())
    parts = sum(new_p[c].to_numpy() - old_p[c].to_numpy() for c in LINES if c != "taxable_federal_pension_income") + new_p["survivor_benefits"].to_numpy()
    return {
        "largest difference for one person": worst,
        "survey half, parts less SRVS_VAL, largest": float(np.abs(parts - told["SRVS_VAL"].to_numpy())[survey].max()),
        "copies, bytes of the six lines the same": {c: new_p[c].to_numpy()[~survey].tobytes() == old_p[c].to_numpy()[~survey].tobytes() for c in LINES},
        "every other column the same": all(new_p[c].equals(old_p[c]) for c in old_p.columns if c not in LINES),
        "federal within public, survey half": bool((new_p["taxable_federal_pension_income"] <= new_p["taxable_public_pension_income"] + 1e-6)[survey].all()),
    }


part("by hand", by_hand)


def lists_once():
    """What each list gains for one person: every dollar once, on either half."""
    few = new_p["survivor_benefits"].to_numpy() + told["FIN_VAL"].to_numpy()
    want = np.where(survey, (told["SRVS_VAL"] + told["FIN_VAL"]).to_numpy(), few)
    out = {}
    for name, names in (("SNAP fill", snap.SNAP_FILL_INCOME_COLUMNS), ("education debt", debt._RECIPIENT_HOUSEHOLD_INCOME_COLUMNS)):
        have = [c for c in names if c in new_p]
        gain = sum(np.nan_to_num(new_p[c].to_numpy(dtype=float)) for c in have) - sum(np.nan_to_num(old_p[c].to_numpy(dtype=float)) for c in have if c not in PAIR)
        out[name] = {"largest difference for one person": float(np.abs(gain - want).max()), **{k: money(np.where(np.abs(gain) > 1e-6, gain, 0)[g], w[g]) for k, g in halves.items()}}
    return out


part("the lists", lists_once)


def new_snap():
    ratio = snap.us_snap_unit_income_ratio(new)
    moved = np.searchsorted(snap.SNAP_FILL_INCOME_BAND_EDGES[1:-1], ratio, side="right") != np.searchsorted(snap.SNAP_FILL_INCOME_BAND_EDGES[1:-1], ratios["older"], side="right")
    return {"units": {"survey half": split(ratio, unit_rank == 0), "copies": split(ratio, unit_rank != 0)}, "units in another band, millions": float(unit_w[moved].sum()) / 1e6, "a lower ratio, millions": float(unit_w[ratio < ratios["older"] - 1e-9].sum()) / 1e6}


def new_debt():
    income, hw = debt_income(new), np.asarray(new.weights_for("household").values, dtype=float)
    return {"households with more, millions": float(hw[income > ratios["debt"] + 1e-6].sum()) / 1e6, "with less, millions": float(hw[income < ratios["debt"] - 1e-6].sum()) / 1e6, "gain, bn": float((income - ratios["debt"]) @ hw) / 1e9}


def new_checks():
    gate = us_eligibility_inputs_signal_gate(new, **OPEN)
    return {"eligibility check": [gate.passed, list(gate.failures)], "older-file rule": sorted(survivor.us_inputs_older_files_lack(new)), "parity gaps added": coverage.us_ecps_parity_known_gaps_for(new), "report": survivor.us_financial_assistance_report(new)}


part("new file, SNAP ratio", new_snap)
part("new file, debt income", new_debt)
part("new file, checks", new_checks)
keep("largest memory, GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
bad = [k for k, v in answers.items() if isinstance(v, dict) and "FAILED" in v]
keep("questions that failed", bad)
sys.exit(1 if bad else 0)
