"""Run main's three stage modules and this branch's on the same inputs and compare every value exactly."""
import importlib.util, sys, tempfile
from importlib.resources import files
from pathlib import Path
import json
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
def filled(frame, stage):
    person = frame.table("person"); kept = [c for c in stage.targets if c in person]
    return person.loc[person["person_support_channel"].ne("asec"), kept]
runs = {}
with tempfile.TemporaryDirectory() as folder:
    capped = Path(folder)
    manifest = json.loads(files("microcosm.build.us").joinpath("source_stages.json").read_text())
    for row in manifest["stages"]:
        for operation in row["operations"]:
            if row["stage"] in {s.name for s in t.STAGES} and "max_train_samples" in operation: operation["max_train_samples"] = 6
    (capped / "source_stages.json").write_text(json.dumps(manifest))
    for stage in t.STAGES:
        short = stage.module.__name__.rsplit(".", 1)[1]
        old = load(f"main_{short}", here / f"main_{short}.py")
        assert hasattr(old, "_PREDICTORS") or hasattr(old, "_PUF_PREDICTORS"), "not main's version"
        assert not hasattr(stage.module, "_PREDICTORS") and not hasattr(stage.module, "_PUF_PREDICTORS")
        before = getattr(old, stage.run.__name__)
        plain = stage.frame(); varied = stage.expanded(); moved = 0
        names = stage.build_predictors(varied).columns
        left = lambda frame: frame.with_columns("person", **{stage.prefix + name: 1.0 for name in names})
        def numbered(frame):
            person = frame.table("person"); person[0] = 1.0; return frame.replace_tables(person=person)
        for seed in range(5):
            bare = clone_us_frame_for_puf_support(stage.run(plain, seed=seed, time_period=2024))
            for label, frame, cap in (("ASEC half only", plain, False), ("with PUF half", bare, False), ("varied, with PUF half", varied, False), ("varied, 6 training people", varied, True), ("ASEC half only, leftover columns", left(plain), False), ("varied, leftover columns", left(varied), False), ("ASEC half only, a column labelled 0", numbered(plain), False), ("varied, a column labelled 0", numbered(varied), False)):
                if cap: old.files = stage.module.files = lambda _package: capped
                a = before(frame, seed=seed, time_period=2024); b = stage.run(frame, seed=seed, time_period=2024)
                if cap:
                    old.files = stage.module.files = files
                    moved += not filled(a, stage).equals(filled(uncapped, stage))
                same(a, b, f"{short} {label}, seed {seed}"); runs[label] = runs.get(label, 0) + 1; uncapped = a
        print(short, 'the smaller training sample changed the draw in', moved, 'of 5 seeds'); assert moved
print(runs); print(f"{sum(runs.values())} runs of each version, every table identical; scikit-learn {sklearn.__version__}")
