"""One-off: does the --legacy-two-spine identity move with the stage file? Uses the new test file's own helpers."""
import importlib.util, json, shutil, sys, tempfile
from pathlib import Path
T="packages/microcosm-build/tests/engine_free/us/test_us_declared_predictor_checkpoints.py"
s=importlib.util.spec_from_file_location("ckpt",T); t=importlib.util.module_from_spec(s); sys.modules["ckpt"]=t; s.loader.exec_module(t)
import pytest
tool=t._load_tool("build_us_multispine_pool")
with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as mp:
    d=Path(d); v=t._verified_inputs_fixture(tool,d/"pins"); f=lambda: tool._pool_checkpoint_identity_sha256(tool._legacy_pool_checkpoint_base_identity(v,policyengine_us_version="x"))
    a=f(); (d/"us").mkdir(); shutil.copyfile(t._STAGE_FILE,d/"us/source_stages.json"); t._drop_last_predictor("child_support_inputs",d/"us/source_stages.json")
    for m in (t.stacked_spine,t.child_support): mp.setattr(m,"files",lambda _p:d/"us")
    print("legacy identity moves with the stage file:", a!=f())
