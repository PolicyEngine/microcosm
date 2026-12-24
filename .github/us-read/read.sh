set -u
uv run --no-sync python ../tool/.github/us-read/index_time.py
uv tool run --from py-spy py-spy --version || true
