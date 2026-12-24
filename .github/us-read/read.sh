set -eu
P=packages/microcosm-frame/src/microcosm/frame/adapters/_policyengine_us_source_index.py
uv run --no-sync python --version
for turn in 1 2 3; do for m in new plain; do
  cp ../tool/.github/us-read/${m}_index.py $P
  PYTHONHASHSEED=$turn uv run --no-sync python -u ../tool/.github/us-read/prof.py "$m-$turn" | sed -n 1,5p
done; done
