"""pytest plugin: give the legacy pool's checkpoint identity an older take-up contract, an older engine version, or both.

PUT_CONTRACT names a contract file beside this one (2.180.7 or 2.239.23) and PUT_VERSION an engine version. Unset means unchanged."""
import json, os
from copy import deepcopy
from pathlib import Path
import pytest
H = Path(__file__).parent; CONTRACT = os.environ.get("PUT_CONTRACT", ""); VERSION = os.environ.get("PUT_VERSION", "")
def older():
    from microcosm.build.us_runtime.take_up_contract import _canonical_resource_sha256
    d = json.loads((H / f"contract-{CONTRACT}.json").read_text())
    engine = next(v for v in d.values() if isinstance(v, dict) and "inventory_built_against" in v)
    assert engine["inventory_built_against"] == CONTRACT
    return {"version": d["version"], "country": d["country"], "resource_sha256": _canonical_resource_sha256(d),
            "asserted_constraint": engine["constraint"], "inventory_built_against": CONTRACT, "programs": deepcopy(d["programs"])}
@pytest.fixture(autouse=True)
def _put_back(pool_tool, monkeypatch):
    if CONTRACT: monkeypatch.setattr(pool_tool, "take_up_contract_identity", older)
    if VERSION: monkeypatch.setattr(pool_tool, "_policyengine_us_version", lambda: VERSION)
