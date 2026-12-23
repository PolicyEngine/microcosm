"""pytest plugin: the pool tool's checkpoint identity binds January's take-up contract (55dda71764) and nothing else changes.

Run from the worktree root:
  PYTHONPATH=<this folder> python -m pytest -p january_contract -p no:cacheprovider --tb=short -vv \
    packages/microcosm-build/tests/engine_free/us/test_us_multispine_pool_tool.py::test_legacy_entrypoint_publication_matches_origin_main_golden
Expected: one failure whose printed manifest is 40e1cb99..., January's digest.
"""
import json, subprocess
import pytest
C = "55dda71764"
def january():
    text = subprocess.run(["git", "show", f"{C}:packages/microcosm-build/src/microcosm/build/us/take_up_contract.json"], check=True, capture_output=True, text=True).stdout
    d = json.loads(text); engine = d[next(k for k, v in d.items() if isinstance(v, dict) and "inventory_built_against" in v)]
    return {"version": d["version"], "country": d["country"],
            "resource_sha256": "074808b17792dd08f08919c853176ba36e3380cf25c486b266f4e7b0134fbd94",  # January's, from its inventory_coverage.py
            "asserted_constraint": engine["constraint"], "inventory_built_against": engine["inventory_built_against"], "programs": d["programs"]}
@pytest.fixture(autouse=True)
def _january_contract(pool_tool, monkeypatch):
    monkeypatch.setattr(pool_tool, "take_up_contract_identity", january)
