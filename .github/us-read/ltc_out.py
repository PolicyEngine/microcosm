"""Every variable defined in the engine's long-term care folder, and where its name appears outside that folder."""
import re, sys, ast
from pathlib import Path
root = Path(sys.argv[1]); ltc = [root/"variables/gov/hhs/medicaid/eligibility/long_term_care"]
names=set()
files=[p for p in root.rglob("*") if p.suffix in {".py",".yaml",".yml",".json",".csv"} and "tests" not in p.relative_to(root).parts and p.stat().st_size<20_000_000]
texts={p:p.read_text(errors="replace") for p in files}
for p,t in texts.items():
    if p.suffix==".py" and any(l in p.parents for l in ltc):
        names|=set(re.findall(r"^class (\w+)\(Variable",t,re.M))
print("ltc variables",len(names))
pat=re.compile(r"\b("+"|".join(sorted(names,key=len,reverse=True))+r")\b")
out={}
for p,t in texts.items():
    if any(l in p.parents for l in ltc): continue
    for n in set(pat.findall(t)): out.setdefault(str(p.relative_to(root)),set()).add(n)
for f in sorted(out): print(f, len(out[f]), sorted(out[f])[:12])
