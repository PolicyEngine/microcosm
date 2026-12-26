# A second solve that is cut off, by the build's newer shell functions. usage: <shell> chain3.sh <given> <work> <sealed>
# d: cut off, then the first solve comes back at once. e: cut off, solved again as the page says, packaged, then the first solve comes back.
GIVEN=$1 WORK=$2 CLEAR=$3; cd "$TREE"; export LADDER="$RUNNER_TEMP/given/ladder/us_puma_ladder_2020.npz"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fresh() { export RUN="$WORK/$1"; mkdir -p "$RUN/logs"; ln "$GIVEN"/acs_multispine_staging.h5 "$GIVEN"/acs_multispine_staging.summary.json "$RUN/"; cp -r "$GIVEN/checkpoints" "$RUN/checkpoints"; echo 3 > "$RUN/answer"; echo "--allow-esi-premium-gaps" > "$RUN/logs/extra"; echo x > "$RUN/logs/stop-second"; }
look() { say "$1: ended with $2; hold: $(cat "$RUN/logs/hold"); limit file: $(cat "$RUN/logs/county-limit"); first solve: $(cat "$RUN/logs/first-solve")"; (cd "$RUN" && ls -d * && for x in . checkpoints solve-set-aside-*; do echo "-- $x"; (cd "$x" && ls -ln --time-style=+%H:%M:%S | awk 'NR>1 && !/^d/ {print $5, $6, $7}'); done); du -sh "$RUN"; }
three() { r2 --stage qa && r2 --stage finalize && clean && r2 --stage package --out "$RUN/release"; }
. "$H/functions-new.sh"; say "shell: ${ZSH_VERSION:+zsh $ZSH_VERSION}${BASH_VERSION:+bash $BASH_VERSION}"; clean && say "tree is clean"
say "== d"; fresh d; SECONDS=0; solve && three; look "block with a second solve cut off" $?; tail -3 "$RUN/logs/r2-calibrate.log"; use_first_solve; look "use_first_solve" $?; say "$SECONDS s"
say "== e"; fresh e; SECONDS=0; solve && three; look "block with a second solve cut off" $?; solve_at_10 && three; look "from solve_at_10 on" $?; use_first_solve; look "use_first_solve" $?; say "$SECONDS s"
mkdir -p "$CLEAR/logs"; for r in d e; do for f in "$WORK/$r"/logs/*; do [ -f "$f" ] && cp "$f" "$CLEAR/logs/$r-${f##*/}"; done; done
uv run --no-sync python "$H/compare3.py" "$WORK" "$CLEAR"; say "compare ended with $?"
