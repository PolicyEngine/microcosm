"""List the person columns of public files without downloading them. usage: score.py <part> <output folder>"""
import json
import pickle
import sys
from pathlib import Path

import h5py
from huggingface_hub import HfFileSystem

REV = "5d986da457223e7546cdee72e6d53ebf2aba4167"
A = "releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-"
B = "releases/microcosm-us-2024-national/populace-us-2024-"
FILES = {
    "19 Dec": A + "15dab735d-20261219T042828Z/microcosm_us_2024_acs_local.h5",
    "18 Dec": A + "15dab735d-20261218T153440Z/microcosm_us_2024_acs_local.h5",
    "27 Nov": B + "3b3de63-12693b9db03d-20261127T193416Z/microcosm_us_2024.h5",
    "certified": B + "f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5",
}
LOOK = ["survivor_benefits", "financial_assistance", "SRVS_VAL", "FIN_VAL", "SUR_VAL1", "TRDINT_VAL", "INT_VAL", "taxable_interest_income", "tax_exempt_interest_income", "veterans_benefits", "VET_VAL", "acs_other_income", "OIP", "RETP", "INTP"]


def names(group):
    out = set()

    def take(x):
        if isinstance(x, bytes):
            out.add(x.decode(errors="ignore"))
        elif isinstance(x, str):
            out.add(x)

    def visit(path, obj):
        out.add(path.split("/")[-1])
        if isinstance(obj, h5py.Dataset):
            if path.split("/")[-1] == "axis0" or path.endswith("_items"):
                for x in obj[...].ravel():
                    take(x)
            if obj.dtype.names:
                out.update(obj.dtype.names)
        for k, v in obj.attrs.items():
            raw = v.tobytes() if hasattr(v, "tobytes") else v
            if isinstance(raw, bytes) and raw[:1] in (b"\x80", b"("):
                try:
                    stack = [pickle.loads(raw)]
                except Exception:
                    continue
                while stack:
                    y = stack.pop()
                    if isinstance(y, (list, tuple, set)) or type(y).__name__ in ("ndarray", "Index"):
                        stack.extend(list(y))
                    else:
                        take(y)
            else:
                take(v if isinstance(v, (str, bytes)) else "")

    group.visititems(visit)
    for k, v in group.attrs.items():
        raw = v.tobytes() if hasattr(v, "tobytes") else v
        if isinstance(raw, bytes) and raw[:1] in (b"\x80", b"("):
            try:
                y = pickle.loads(raw)
            except Exception:
                continue
            stack = [y]
            while stack:
                y = stack.pop()
                if isinstance(y, (list, tuple)):
                    stack.extend(list(y))
                else:
                    take(y)
    return out


out = {}
fs = HfFileSystem()
for label, f in FILES.items():
    try:
        with fs.open(f"datasets/policyengine/populace-us@{REV}/{f}", "rb", block_size=1 << 20) as h, h5py.File(h, "r") as g:
            n = names(g["person"])
            out[label] = {"tables": list(g), "found": len(n), "has": {k: k in n for k in LOOK}, "some": sorted(x for x in n if "benefits" in x or "assistance" in x)[:80]}
    except Exception as e:
        out[label] = repr(e)[:400]
    print(label, "read", flush=True)
(Path(sys.argv[2]) / "columns.json").write_text(json.dumps(out, indent=1))
