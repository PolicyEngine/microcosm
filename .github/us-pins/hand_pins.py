"""Print the live values of the pins the repo's tools don't write: register digests and gate part digests. Reads only."""
import importlib.util, pathlib, sys
root = pathlib.Path.cwd()
T = root / "packages/microcosm-build/tests/engine_free/us"
def load(name):
    spec = importlib.util.spec_from_file_location(name, T / f"{name}.py"); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
r = load("test_us_fiscal_target_registers")
for (module, name), pinned in r.PINNED_REGISTERS.items():
    if module == "fiscal_targets":
        section = {v: k for k, v in r.SECTIONS.items()}[name]; live = r._digest(r.us_fiscal_target_register(section))
    else: live = r._digest(getattr(r.source_vintage, name))
    if live != pinned: print("REGISTER", name, pinned, live)
b = load("test_us_battery_bindings")
for part in b.WIRED_PARTS:
    live = b.us_part_digests(part, b._registry(part))
    for k, v in b.PART_PINS[part].items():
        if live[k] != v: print("PART", part, k, v, live[k])
    print("part", part, "keys", sorted(live))
