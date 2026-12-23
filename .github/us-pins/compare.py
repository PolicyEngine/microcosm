"""Run main's three stage modules and this branch's on the same fixtures and compare every value exactly."""
import importlib.util, sys
from pathlib import Path
import pandas as pd
import sklearn
from microcosm.build.us_runtime.puf_support import clone_us_frame_for_puf_support
here = Path(__file__).resolve().parent
T = Path("packages/microcosm-build/tests/engine_free/us/test_us_declared_predictors.py").resolve()
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
t = load("declared_predictor_tests", T)
def same(a, b, what):
    assert list(a._tables) == list(b._tables), what
    for name in a._tables:
        pd.testing.assert_frame_equal(a.table(name), b.table(name), check_exact=True, obj=f"{what} {name}")
        for column in a.table(name): assert a.table(name)[column].dtype == b.table(name)[column].dtype, (what, name, column)
runs = 0
for stage in t.STAGES:
    short = stage.module.__name__.rsplit(".", 1)[1]
    old = load(f"main_{short}", here / f"main_{short}.py")
    assert hasattr(old, "_PREDICTORS") or hasattr(old, "_PUF_PREDICTORS"), "not main's version"
    assert not hasattr(stage.module, "_PREDICTORS") and not hasattr(stage.module, "_PUF_PREDICTORS")
    before = getattr(old, stage.run.__name__)
    plain = stage.frame()
    for seed in range(5):
        same(before(plain, seed=seed, time_period=2024), stage.run(plain, seed=seed, time_period=2024), f"{short} ASEC only, seed {seed}")
        bare = clone_us_frame_for_puf_support(stage.run(plain, seed=seed, time_period=2024))
        for label, frame in (("fixture", bare), ("varied amounts", stage.expanded())):
            same(before(frame, seed=seed, time_period=2024), stage.run(frame, seed=seed, time_period=2024), f"{short} {label}, seed {seed}")
            runs += 1
        runs += 1
print(f"{runs} runs of each version, every table identical; scikit-learn {sklearn.__version__}")
