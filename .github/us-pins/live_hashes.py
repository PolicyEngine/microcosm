"""Print the live value of every hash #1085 keeps by hand. Reads only; run from the tree's root with its sources first on the path."""
import sys, json
from pathlib import Path
root = Path.cwd().resolve()
from microcosm.build.us_runtime import acs_transfer as at
assert Path(at.__file__).resolve().is_relative_to(root), at.__file__
from microcosm.build.us_runtime.stacked_spine import stacked_spine_authority_receipt
from microcosm.build.spec_engine.seeds import LEGACY_V1_PROTOCOL, LEGACY_V1_1_PROTOCOL
out = {}
r = stacked_spine_authority_receipt()
out["authority"] = r["sha256"]
for k, v in r["components"].items(): out["component." + k] = v["sha256"]
out["seeds.v1"] = LEGACY_V1_PROTOCOL.implementation_sha256
out["seeds.v1_1"] = LEGACY_V1_1_PROTOCOL.implementation_sha256
identity = at.acs_transfer_execution_contract_identity
fams = at.declared_acs_transfer_target_families()
declared = [t for f in fams.values() for ts in f.values() for t in ts]
out["acs.default"] = identity()["sha256"]
out["acs.declared"] = identity(targets=declared)["sha256"]
out["acs.declared_sorted"] = identity(targets=tuple(sorted(set(declared))))["sha256"]
out["acs.pregnancy"] = identity(targets=("is_pregnant",), derive_schedule_d=False)["sha256"]
out["acs.lane"] = identity(targets=tuple(sorted(set(declared))), semp_covers_partnership_income=True)["sha256"]
out["acs.pass_through"] = identity(targets=("partnership_income", "s_corp_income", "passive_partnership_s_corp_income"))["sha256"]
import hashlib
from microcosm.build.us_runtime import multispine_pool as mp
names = sorted({t for f in mp.pool_transfer_target_families().values() for ts in f.values() for t in ts})
out["pool.names"] = [len(names), hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()]

json.dump(out, sys.stdout, indent=1)
