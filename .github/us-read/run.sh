#!/usr/bin/env bash
# Run one part and seal everything it says. usage: run.sh <part>. The public log shows the part's name and exit code only.
set -uo pipefail
P=$1 H="$GITHUB_WORKSPACE/.github/us-read" R="$GITHUB_WORKSPACE/src" W="$RUNNER_TEMP/work" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed"
mkdir -p "$W" "$C" "$S"
cd "$W"
# More swap, and a memory limit for this part alone, so that a shortage ends one process and not the runner.
{
  for d in /mnt "$RUNNER_TEMP"; do sudo fallocate -l 12G $d/more && sudo chmod 600 $d/more && sudo mkswap $d/more && sudo swapon $d/more && break; done
  echo +memory | sudo tee /sys/fs/cgroup/cgroup.subtree_control
  sudo mkdir -p /sys/fs/cgroup/part && echo 14G | sudo tee /sys/fs/cgroup/part/memory.max && echo $$ | sudo tee /sys/fs/cgroup/part/cgroup.procs
  free -g; df -h; nproc; cat /proc/self/cgroup
} > "$C/log-machine.txt" 2>&1
{
  uv venv --quiet --python 3.13 "$W/env" && uv pip install --quiet --python "$W/env/bin/python" -r "$H/req.txt" &&
  for x in x y; do uv venv --quiet --python 3.13 "$W/env-$x" && uv pip install --quiet --python "$W/env-$x/bin/python" -r "$H/more-$x.txt" || exit 1; done &&
  ( cd "$R" && uv sync --quiet --all-packages --locked --extra us --python 3.13 )
} > "$C/log-install.txt" 2>&1; rc=$?
if [[ $rc == 0 ]]; then
  export PYTHONPATH="$R/tools" HOMES_PYTHON="$W/env/bin/python" PYTHON_X="$W/env-x/bin/python" PYTHON_Y="$W/env-y/bin/python"
  "$R/.venv/bin/python" "$H/score.py" "$P" "$C" > "$C/log.txt" 2>&1; rc=$?
fi
bash "$H/seal.sh" "$C" "$S/$P.bin" > /dev/null 2>&1 || { echo "part $P: seal failed"; exit 1; }
echo "part $P: rc $rc"
exit $rc
