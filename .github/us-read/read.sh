set -euo pipefail
here=$PWD/.github/us-read T=$RUNNER_TEMP; B=https://huggingface.co/datasets/policyengine/populace-us/resolve/5d986da457223e7546cdee72e6d53ebf2aba4167/releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261218T153440Z
uv venv -q --python 3.14 $T/old; uv pip install -q --python $T/old/bin/python policyengine-us==2.180.7 policyengine-core==3.43.0 pyarrow==25.0.0 tables==3.11.1
uv venv -q --python 3.14 $T/new; uv pip install -q --python $T/new/bin/python policyengine-us==2.247.2 policyengine-core==3.49.44 pyarrow==25.0.0 tables==3.11.1
curl -sSL --retry 5 -o $T/local.h5 $B/microcosm_us_2024_acs_local.h5
echo "ea24fb002c04b19ae50055e0ed1ddc3b3e4f5635a385aceb4ba3054047b263c5  $T/local.h5" | sha256sum -c --quiet && echo "RESULT hash pass"
$T/old/bin/python $here/block.py $T/local.h5 $T/blocks 2
export OMP_NUM_THREADS=1
for b in 0 1; do for e in old new; do $T/$e/bin/python $here/run.py $T/blocks $b; done; done
