set -u
f=packages/microcosm-build/tests/engine_scenario/us/test_us_adult_care.py
g=packages/microcosm-build/tests/engine_contract/us/test_us_post_calibration_take_up_inputs.py
nproc; free -g | head -2; git log --oneline -1
run() { /usr/bin/time -f "  $1: %e s wall, %U s user, %S s system, %M kB, $(date +%T) start" uv run --no-sync python -m pytest "${@:2}" -q -p no:cacheprovider --durations=4 2>&1 | grep -E "wall|passed|failed|error|call|setup" | tail -8; }
if [ "$MODE" = time ]; then for i in 1 2; do run "adult care $i" $f; done; run "take-up" $g
elif [ "$MODE" = pair ]; then run "adult care, beside the next" $f & run "take-up, beside" $g & wait; run "adult care again" $f
else uv run --no-sync python -c "
import cProfile,pstats,io,sys,time,pytest
p=cProfile.Profile(); t=time.time(); p.enable(); pytest.main(['$f','-q','-p','no:cacheprovider']); p.disable(); print('seconds under the profiler',round(time.time()-t))
for k in ('tottime','cumulative'):
    o=io.StringIO(); pstats.Stats(p,stream=o).sort_stats(k).print_stats(50); print(o.getvalue()[:10000])
"
fi
