set -eu
P=packages/microcosm-frame/src/microcosm/frame/adapters/_policyengine_us_source_index.py
case "$MODE" in new*) cp ../tool/.github/us-read/new_index.py $P;; esac
case "$MODE" in *1) export PYTHONHASHSEED=1;; *) export PYTHONHASHSEED=0;; esac
sha256sum $P
uv run --no-sync python -u ../tool/.github/us-read/prof.py "$MODE"
