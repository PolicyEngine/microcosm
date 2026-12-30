"""Pin both release tools, the December file, the official controls and the national layout."""
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("This test requires Python checks. Run without -O.")

HERE = Path(__file__).resolve().parent
TREE = os.getenv("TREE", "")
if TREE:
    sys.path.insert(0, f"{TREE}/tools")

ENGINE = "15dab735d3dde252c09d3e50cf5a9eb96c5b4c18"
SOLVER = "1671db23e9be4385b6fbdf8463066ae32ede49d2"
PINS = {
    ENGINE: ("af2a7ff4e86c8c97df694c2fd36a81d8ab57194627c4e3bbfcdd8e9a4459b1c7",
             "0d1a95c0d3b1e0d2ac637e8cc59cd657c7a747b4a0fa4a53a48cae76a9224c9f"),
    SOLVER: ("b2cbf19395c2c8aaf5bff273ebeb7a3e8217ac93fe29377851f1e0e4aee2a7ba",
             "67383b55328a5e9bfe75ed2e9f5cbc8d43fbdc5f2f36e826506bc8fd3f765b51"),
}
SURFACE_RUN = 52053833166
LOCAL = ("https://huggingface.co/datasets/policyengine/populace-us/resolve/"
         "5d986da457223e7546cdee72e6d53ebf2aba4167/releases/microcosm-us-2024-local/"
         "populace-us-2024-buildo-acs-local-15dab735d-20261218T153440Z")
SHA = {
    "local.h5": "ea24fb002c04b19ae50055e0ed1ddc3b3e4f5635a385aceb4ba3054047b263c5",
    "diag.json": "2ac0d64fcd166c17061de6c30650d0d079e4b7bb90f6ab1b7b9addc784a3ac0f",
    "hhs_tanf_2024.json": "4ae922beca3e441acdfde1f4adc97a9ed858fcf113a3e0d3210465f4acfd4d79",
    "nation.json": "40f284c0e17f827cad2d650e619d81c81f79106adda89696a72921752b0bac81",
    "public.pem": "6a96a603e0be416635d0642b9213e7b9b32047f740f0d16189a21dda056e3c5b",
}
ACS, DONOR = "acs_2024_1yr", "asec_puf"
N, SIZE, UNITS = 1_875_610, 12_500, 1_965_155
STATES = tuple(i for i in range(1, 57) if i not in {3, 7, 14, 43, 52})
ARMS = tuple(f"{arm}-{start}" for start in ("dec", "n1") for arm in "OTCJ")
BATCH = 400  # The release tool's own number of steps between two warm starts.
# The steps at which the pick must agree (RULE.md, D). The last one is the result.
CHECKS = {1500: (1200, 1350, 1500), 3000: (2600, 2800, 3000)}


@dataclass(frozen=True)
class Layout:
    homes: int = N
    size: int = SIZE
    units: int = UNITS
    states: tuple = STATES
    rows: int = 38_006
    districts: int = 436

    @property
    def lows(self):
        return range(0, self.homes, self.size)


US = Layout()
assert len(STATES) == 51 and len(US.lows) >= 64


def sha(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def saves(steps):
    """Every step whose weights are kept: the start, each batch end and the three checks."""
    return sorted({0, *range(BATCH, steps, BATCH), *CHECKS[steps]})


def published_gap(got, want):
    """How far estimates are from the published ones at most. More than one in a billion is refused everywhere.

    On the real file the gate measured 4e-15."""
    gap = float((np.abs(got - want) / np.maximum(np.abs(want), 1.)).max())
    assert gap <= 1e-9, gap
    return gap


def digest(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def start_weights(w0):
    w = w0 * np.exp(.05 * np.random.default_rng(1).standard_normal(len(w0)))
    return w * (w0.sum() / w.sum())


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, default=lambda x: x.item(), sort_keys=True))


def read_json(path):
    return json.loads(path.read_text())


def verify_tree(ref):
    def git(*args):
        return subprocess.check_output(["git", "-C", TREE, *args], text=True).strip()
    assert git("rev-parse", "HEAD") == ref and not git("status", "--porcelain", "-uno")
    assert tuple(sha(Path(TREE) / f) for f in ("uv.lock", "tools/build_us_acs_local_release.py")) == PINS[ref]
    assert sys.version_info[:2] == (3, 14)
    assert version("policyengine-us") == "2.180.7" and version("policyengine-core") == "3.43.0"
    for name in ("nation.json", "hhs_tanf_2024.json", "public.pem"):
        assert sha(HERE / name) == SHA[name]
    assert read_json(HERE / "nation.json") == dict(homes=N, size=SIZE)


def official():
    path = HERE / "hhs_tanf_2024.json"
    assert sha(path) == SHA[path.name]
    doc = read_json(path)
    result = {k: {int(s): float(x) for s, x in doc[k].items()} for k in ("families", "dollars")}
    for table in result.values():
        assert sorted(table) == list(STATES) and all(np.isfinite(x) and x > 0 for x in table.values())
    return result


def homes(path, layout=US):
    h = pd.read_parquet(path, columns=[
        "household_id", "household_spine", "household_source_id", "household_support_clone_index",
        "state_fips", "congressional_district_geoid", "w0", "w_end", "pos", "size",
    ])
    assert not h.isna().any().any() and h.household_id.is_unique
    assert np.array_equal(h.pos, np.arange(layout.homes)) and (h["size"] > 0).all()
    assert set(h.household_spine) == {ACS, DONOR}
    assert np.isfinite(h[["w0", "w_end"]]).all().all() and (h.w0 > 0).all() and (h.w_end >= 0).all()
    h["state_fips"] = h.state_fips.astype(int)
    h["congressional_district_geoid"] = h.congressional_district_geoid.astype(int)
    assert np.array_equal(h.state_fips, h.congressional_district_geoid // 100)
    assert set(h.state_fips) == set(layout.states)
    assert h.congressional_district_geoid.nunique() == layout.districts
    return h.reset_index(drop=True)


def block_files(folder, pattern, layout=US):
    files = sorted(folder.glob(pattern.format("*")))
    assert [p.name for p in files] == [pattern.format(f"{low:07d}") for low in layout.lows]
    return files


def level(m):
    return m.get("ledger_geography_level") or m.get("geography_level")


def specs(rows):
    from microcosm.calibrate import TargetSpec
    return [TargetSpec(measure=r["name"], value=r["target"], **{
        k: r[k] for k in ("name", "entity", "period", "source", "family", "signed", "notes", "metadata")
    }) for r in rows]


def split(rows):
    county = [r for r in rows if r["family"] == "irs_soi" and level(r["metadata"]) == "county"]
    acs = [r for r in rows if r["family"] == "acs_households"]
    pop = [r for r in rows if r["name"].startswith("pop_")]
    excluded = {r["name"] for r in county + acs + pop}
    return [r for r in rows if r["name"] not in excluded], county, acs, pop


if __name__ == "__main__":
    verify_tree(sys.argv[1])
