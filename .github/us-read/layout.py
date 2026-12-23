"""Column names, types, storage and row counts of the local-area file. Prints no values from any record and no estimate."""
import json, sys
import h5py

f = h5py.File(sys.argv[1], "r")
want = ("district", "tenure", "channel", "spine", "support", "real_estate", "is_household_head", "weight", "state_fips", "puma", "source", "salt", "mortgage", "household_id", "group_quarters")
for name in f:
    g = f[name]
    print("==", name, dict((k, str(v)[:60]) for k, v in g.attrs.items() if k in ("pandas_type", "encoding", "nblocks", "ndim")))
    for k in g:
        d = g[k]
        if isinstance(d, h5py.Dataset):
            print("  ", k, d.shape, d.dtype, "chunks", d.chunks, d.compression)
        else:
            print("  ", k, "group", list(d)[:6])
    cols = []
    for k in g:
        if k.endswith("_items"):
            names = [x.decode() if isinstance(x, bytes) else str(x) for x in g[k][:]]
            cols += [(n, k[:-6]) for n in names]
    print("  columns", len(cols))
    for n, b in cols:
        if any(w in n for w in want):
            print("    ", n, b)
