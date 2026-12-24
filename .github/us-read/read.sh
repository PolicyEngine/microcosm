set -eu
uv venv --python "$PY" .v; . .v/bin/activate
uv pip install -q "policyengine-us==$US" "policyengine-core==$CORE"
uv pip list 2>/dev/null | grep -iE "policyengine|numpy|pandas|yaml|numexpr"
for i in 1 2 3; do python .github/us-read/load.py time; done
python .github/us-read/load.py profile
