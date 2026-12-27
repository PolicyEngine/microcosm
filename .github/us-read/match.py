"""Does this machine build the same starting weights, to the last bit? usage: match.py <surface> <start> <want.json>

exit 0 yes, 9 no. The lines that build the start are those of pairs.py.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
src, start, want = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text())
h = pd.read_parquet(src / "homes.parquet"); n = len(h)
w0 = h.w0.to_numpy(float); donor = h.household_spine.astype(str).to_numpy() == "asec_puf"; noise = lambda seed: np.exp(.05 * np.random.default_rng(seed).standard_normal(n)); same = lambda z: z * (w0.sum() / z.sum())
begin = {"dec": lambda: w0, "n1": lambda: same(w0 * noise(1)), "n2": lambda: same(w0 * noise(2)), "don": lambda: same(w0 * np.where(donor, 1.05, 1.0)), "mix": lambda: same(w0 * np.where(donor, 1.05, 1.0) * noise(20270126))}[start]()
got = hashlib.sha256(np.ascontiguousarray(begin).tobytes()).hexdigest(); print(start, got, got == want[start], flush=True); sys.exit(0 if got == want[start] else 9)
