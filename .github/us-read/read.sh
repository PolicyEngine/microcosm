set -eu
P=packages/microcosm-frame/src/microcosm/frame/adapters/_policyengine_us_source_index.py
cp $P ../old_index.py
python3 --version; uv run --no-sync python --version
for turn in 1 2; do for m in old new; do
  if [ $m = new ]; then cp ../tool/.github/us-read/new_index.py $P; else cp ../old_index.py $P; fi
  PYTHONHASHSEED=$turn uv run --no-sync python -u ../tool/.github/us-read/prof.py "$m-$turn" | head -${LINES_KEPT:-6}
done; done
