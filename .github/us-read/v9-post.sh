REL="$RUN/release/releases/microcosm-us-2024-local"
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["build"])' "$REL/release_manifest.json"
grep 'h5$' "$REL/sha256sums.txt"
stat -f %z "$RUN/release/microcosm_us_2024_acs_local.h5"
