"""Second argument of every np.isin in the formulas _CONSTANT_MEMBERSHIP_FORMULAS names (installed engine, source only)."""
import ast, re, sys
from pathlib import Path
root=Path(sys.argv[1]); src=Path(sys.argv[2]).read_text()
names=None
for n in ast.parse(src).body:
    if isinstance(n,ast.Assign) and n.targets[0].id=="_CONSTANT_MEMBERSHIP_FORMULAS": names=ast.literal_eval(n.value)
seen=set()
for p in root.rglob("variables/**/*.py"):
    s=p.read_text()
    if "np.isin" not in s: continue
    t=ast.parse(s)
    for c in ast.walk(t):
        if isinstance(c,ast.ClassDef) and c.name in names:
            seen.add(c.name)
            assigns={}
            for a in ast.walk(c):
                if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name): assigns.setdefault(a.targets[0].id,[]).append(ast.unparse(a.value)[:90])
            for k in ast.walk(c):
                if isinstance(k,ast.Call) and ast.unparse(k.func)=="np.isin":
                    b=ast.unparse(k.args[1]); 
                    root_name=re.match(r"\w+",b); d=assigns.get(root_name[0]) if root_name else None
                    if re.match(r"^(p\d?|parameters)\b",b) : continue
                    if "[" in b and not b.startswith("[") or d and any(re.search(r"person\(|tax_unit\(|spm_unit\(|household\(|period\)\s*$",x) and "parameters" not in x for x in d) or not (d or b.startswith("[") or b.startswith("(") or b.startswith("list")):
                        print(c.name,"|",b[:90],"|",d)
print(len(names),"names;",len(seen),"seen; missing",sorted(names-seen))
