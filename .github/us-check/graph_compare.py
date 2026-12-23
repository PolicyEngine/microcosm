import sys
from pathlib import Path
a = Path("packages/microcosm-graph/tests/fixtures/parity/us_post_transfer"); b = Path(sys.argv[1])
fa = {p.relative_to(a) for p in a.rglob("*") if p.is_file()}; fb = {p.relative_to(b) for p in b.rglob("*") if p.is_file()}
bad = [str(p) for p in sorted(fa | fb) if not ((a / p).is_file() and (b / p).is_file() and (a / p).read_bytes() == (b / p).read_bytes())]
print("files", len(fa), len(fb), "differ:", bad or "none"); sys.exit(bool(bad))
