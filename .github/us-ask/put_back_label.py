"""pytest plugin: give the legacy pool's checkpoint identity the capital gains tail label from before 7374dcc433, and January's take-up contract when PUT_CONTRACT is set."""
import json, os
from copy import deepcopy
from pathlib import Path
import pytest
H = Path(__file__).parent; CONTRACT = os.environ.get("PUT_CONTRACT", ""); LABEL = os.environ.get("PUT_LABEL", "")
OLD = "selected_q99_5_tail_donor_count_in_filing_status"; NEW = "selected_tail_donor_count_in_filing_status"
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
    if LABEL:
        live = pool_tool.puf_capital_gains_tail_support_contract_identity
        def old_label(*args, **kwargs):
            identity = live(*args, **kwargs); assert identity["required_minimum"] == NEW
            return {**identity, "required_minimum": OLD}
        monkeypatch.setattr(pool_tool, "puf_capital_gains_tail_support_contract_identity", old_label)
