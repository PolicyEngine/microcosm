set -eu
P=packages/microcosm-frame/src/microcosm/frame/adapters/_policyengine_us_source_index.py
if [ "$MODE" = new ]; then cp ../tool/.github/us-read/new_index.py $P; fi
sha256sum $P
uv run --no-sync python ../tool/.github/us-read/same.py "$MODE"
if [ "$MODE" = new ]; then uv run --no-sync python -m pytest -p no:cacheprovider packages/microcosm-frame/tests/engine_free/us/test_policyengine_us_consumer_index.py packages/microcosm-frame/tests/engine_free/us/test_policyengine_us_metadata_index.py packages/microcosm-frame/tests/engine_contract/us/test_policyengine_us_helper_reviews.py --durations=5; fi
