"""Compile the release's national and state targets with the education option on, from this checkout. usage: surface_on.py <checkout> <feed> <expected targets>. The compile is the branch's own release_surface.py with one word changed."""
import gzip, json, pathlib, sys
root, feed, want = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
src = (root / "experiments/us-feed-00151520-s1501/release_surface.py").read_text()
assert src.count("attainment_targets=False") == 1
ns = {"__name__": "surface_on"}; exec(compile(src.replace("attainment_targets=False", "attainment_targets=True"), "surface_on", "exec"), ns)
ns["_write"](str(root), feed, "on.json.gz")
d = json.load(gzip.open("on.json.gz", "rt")); got = len(d["targets"])
print("TARGETS", got, "expected", want, "feed", d["feed_sha256"][:12], "version", d["surface_version"])
sys.exit(got != want)
