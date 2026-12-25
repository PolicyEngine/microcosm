"""Shared: the release tool at the pinned commit, the states of the test and the published file's facts."""
import hashlib, json, os, sys
TREE = os.environ["TREE"]; sys.path.insert(0, f"{TREE}/tools")
STATES = tuple(int(x) for x in os.environ.get("STATES", "36 34 9").split())
ROOT = "https://huggingface.co/datasets/policyengine/populace-us/resolve/5d986da457223e7546cdee72e6d53ebf2aba4167/releases"
COUNTY = f"{ROOT}/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z"
DONOR = f"{ROOT}/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z"
SHA = {"county.h5": "27d7f9ce6ce1d9896cb68ad19b6f8a7462d0b297ef549f33b0a006d81f43f2ec", "donor.h5": "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864",
       "diag.json": "117ba1d82fb3fb0b15d09fea70757aafde59febedeca41aae2ff7ec524229ae5"}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    return h.hexdigest()
def state_of(m):
    v = m.get("state_fips") or (m.get("county_fips") or m.get("congressional_district_geoid") or "")[:-3 if m.get("county_fips") else -2]
    return int(v)
def level(m): return m.get("ledger_geography_level") or m.get("geography_level")
def specs(rows):
    """The published rows as the tool's target specs. The measure's name is free here: every engine row is computed from its metadata."""
    from microcosm.calibrate import TargetSpec
    return [TargetSpec(name=r["name"], entity=r["entity"], value=r["target"], measure=r["name"], period=r["period"], source=r["source"], family=r["family"], signed=r["signed"], notes=r["notes"], metadata=r["metadata"]) for r in rows]
def split(rows):
    """Engine rows; county income rows (their state's row by county); household rows; population totals: as the tool groups them."""
    eng = [r for r in rows if not (r["family"] == "acs_households" or (r["family"] == "irs_soi" and level(r["metadata"]) == "county") or r["name"].startswith("pop_"))]
    return eng, [r for r in rows if r["family"] == "irs_soi" and level(r["metadata"]) == "county"], [r for r in rows if r["family"] == "acs_households"], [r for r in rows if r["name"].startswith("pop_")]
