# One case in the shell that runs this file. usage: <shell> case.sh <folder with functions.sh and run-block.sh> <run folder> <answer> [first: also bring the first solve back] ; FAIL names stages that fail
D=$1; export RUN=$2; ANSWER=$3; BACK=$4; mkdir -p "$RUN/logs" "$RUN/checkpoints"; export LADDER=x FEED=x FEED_SHA256=x DONOR_SNAP_TAKE_UP=x COUNTY_FACTS=x COUNTY_FACTS_SHA256=x; echo "$ANSWER" > "$RUN/answer"
. "$D/functions.sh"; . "$D/run-block.sh"; echo "block ended with $?"
if [ -n "$BACK" ]; then sleep 1; for d in "$RUN"/solve-set-aside-*; do first="$d"; done; use_first_solve "$first"; echo "use_first_solve ended with $?"; fi
echo "hold: $(cat "$RUN/logs/hold")"; echo "limit file: $(cat "$RUN/logs/county-limit")"; ls "$RUN"
