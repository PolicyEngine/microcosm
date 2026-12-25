"""Refresh the recorded gate summaries where, and only where, they state the engine's version, the fill register's hash or the limitations' text.
Runs both steps of test_the_gate_summary_keeps_its_keys_and_values, prints every value that differs, and writes the record.
Any other difference is a real change in the tool: it is printed, nothing is written, and the exit code is 1."""
import importlib.util, json, sys, tempfile
from pathlib import Path
import pytest
T = Path("packages/microcosm-build/tests/engine_free/us/test_us_acs_local_release_tool.py").resolve()
spec = importlib.util.spec_from_file_location("local_release_tests", T); t = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = t; spec.loader.exec_module(t)
def shared_setup(mp):
    """Apply the test file's automatic fixtures, as pytest does before each of its tests."""
    found = [v for v in vars(t).values() if getattr(getattr(v, "_fixture_function_marker", None), "autouse", False)]
    assert found, "the test file's automatic fixtures weren't found"
    for fixture in found: fixture._get_wrapped_function()(mp)
def finalize(tmp, mp):
    m = t._load_tool_module(); a = t._finalize_args(m, tmp)
    t._patch_finalize_collaborators(m, mp, t._plausible_hours_frame()); t._stub_local_take_up_gate(m, mp, passed=False)
    try: m.do_finalize(a)
    except SystemExit: pass
    return json.loads(a.gate_report.read_text())
def package(tmp, mp):
    m = t._load_tool_module(); a = t._package_evidence_args(m, tmp, mp, hours_report=t._PASSING_HOURS_REPORT)
    return json.loads((Path(m.do_package(a)["release_dir"]) / "gate_summary.json").read_text())
def walk(old, new, path=()):
    if type(old) is type(new) and isinstance(new, dict) and list(old) == list(new):
        for k in new: yield from walk(old[k], new[k], (*path, k))
    elif type(old) is type(new) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)): yield from walk(a, b, (*path, i))
    elif old != new: yield path, old, new
def allowed(path):
    leaf = path[-1]
    return (path[0] == "reviewed_limitations" and (leaf in ("reason", "treatment", "register_sha256") or "known_bias" in path)) or leaf in ("register_sha256", "installed_policyengine_us", "policyengine_us")
record = t._SUMMARIES_BEFORE; doc = json.loads(record.read_text()); bad = 0; moved = 0
for step, run in (("finalize", finalize), ("package", package)):
    with pytest.MonkeyPatch.context() as mp:
        shared_setup(mp); new = run(Path(tempfile.mkdtemp()), mp)
    new.pop("generated_at", None); old = doc["summaries"][step]
    for path, a, b in walk(old, new):
        ok = allowed(path); bad += not ok; moved += 1
        print("ok   " if ok else "OTHER", step, "/".join(map(str, path))); print("   old", json.dumps(a)[:700]); print("   new", json.dumps(b)[:700])
    if json.dumps(new) != json.dumps(old): doc["summaries"][step] = new
if bad: sys.exit(f"{bad} differences are not engine versions, hashes or stated text: nothing written")
if moved: record.write_text(json.dumps(doc, indent=2) + "\n")
print("changed", moved)
