"""Does a second solve in the same folder give the weights of a first one? Runs the tool's own calibrate stage. Only what reads the checkpoint and writes the big file is replaced.

usage: second.py one <surface> <folder> <limit> [--resume]   |   second.py all <surface> <work> <sealed>
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from common import *
import build_us_acs_local_release as T

def stage(src, folder, cap, more):
    doc = json.loads((src / "rows.json").read_text()); h = pd.read_parquet(src / "homes.parquet"); M = sparse.csr_array(sparse.load_npz(src / "matrix.npz").tocsr()); n = len(h); ids = np.arange(n, dtype=np.int64); w0 = h.w0.to_numpy(float)
    from microcosm.calibrate import TargetRegistry
    from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
    S = specs(doc["rows"]); registry = TargetRegistry(S, country="us"); roles = [{"name": s.name, "value": float(s.value), "role": "train", "family": s.family} for s in S]; assert T.cd_surface.train_rows(roles) == list(range(len(S)))
    frame = Frame({"household": pd.DataFrame({"household_id": ids}), "person": pd.DataFrame({"person_id": ids, "person_household_id": ids})}, EntitySchema(group_entities=("household",)), {"household": Weights(w0, WeightKind.CALIBRATED)})
    folder.mkdir(parents=True, exist_ok=True); (folder / "staging.json").write_text("{}"); identity = {"geographies": "state,cd,county", "soi_mode": "state_county", "households": n, "staging_sha256": "test", "target_roles_sha256": "test"}
    for name in [x for x in dir(T) if x.startswith(("_require_local_", "_recorded_")) or x in ("_require_summary_of_staging", "_require_reviewed_donor_lineage")]: setattr(T, name, lambda *a, **k: None)
    T._repo_code_identity = lambda **k: {}; T._verify_run_identity = lambda a: identity; T.checkpoint_families = lambda a: a.families; T._staging_summary_path = lambda a: folder / "staging.json"; T.load_checkpoint_surface = lambda *a: (frame, w0.copy(), registry, roles, M)
    T.calibration_evidence = lambda **k: {"n_holdout_targets": 0, "cd_holdout": {}, "cd_scored_only": {}}
    def artifact(args, weights, identity, settings, code=None):
        np.save(open(args.out_h5, "wb"), weights); (args.checkpoint_dir / "consumer_export.json").write_text(json.dumps({"run_identity_sha256": T._run_identity_digest(identity), "out_h5_sha256": T._sha256(args.out_h5), "weights_sha256": T._weights_digest(weights)}))
    T._write_calibrated_artifact = artifact
    args = T._parse_args(["--stage", "calibrate", *more, "--staging-h5", "x.h5", "--staging-summary", "x.json", "--checkpoint-dir", str(folder), "--ladder", "x", "--out-h5", str(folder / "out.h5"), "--families", "snap,medicaid,soi,age,aca,ssa", "--geographies", "state,cd,county", "--soi-mode", "state_county", "--county-column", "county_fips_2023",
                          "--county-holdout-fraction", "0.1", "--county-holdout-salt", "acs-local-county-v1", "--county-min-support", "3", "--county-target-loss-cap", cap, "--county-max-weight-ratio", "5", "--epochs", os.environ.get("EPOCHS", "1500"), "--hh-chunk", "20000", "--seed", "0"])
    T.do_calibrate(args)

def look(f):
    z = np.load(f / "weights_latest.npz"); s = json.loads((f / "calibration_summary.json").read_text()); d = json.loads((f / "calibration_diagnostics.json").read_text()); return z["weights"], int(z["epochs_done"]), s["solver_settings"], {t["target_name"]: t["final_estimate"] for t in d["targets"]}, d["build"]["target_loss_cap"], z["initial_weights"]

if sys.argv[1] == "one": stage(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5:])
else:
    src, work, clear = map(Path, sys.argv[2:5]); clear.mkdir(parents=True, exist_ok=True); res = {}
    def run(folder, cap, *more):
        p = subprocess.run([sys.executable, __file__, "one", str(src), str(folder), str(cap), *more], capture_output=True, text=True); print(folder.name, cap, more, "exit", p.returncode, (p.stderr + p.stdout)[-600:], flush=True); return p.returncode, (p.stderr + p.stdout)[-600:]
    a, b, c = work / "first-at-10", work / "again-in-the-same-folder", work / "after-the-first-solve"
    res["A: first solve at 10, own folder"] = run(a, 10)[0]; res["B1: first solve at 200"] = run(b, 200)[0]; shutil.copytree(b, c); hi = look(b); shutil.copytree(b, work / "moved"); stamp = {p.name: p.stat().st_mtime_ns for p in b.iterdir()}
    res["C: at 10 with --resume after 200"] = run(c, 10, "--resume"); same = look(c); res["C left the first solve's weights"] = bool((same[0] == hi[0]).all())
    res["B2: second solve at 10, same folder, no --resume"] = run(b, 10)[0]; A, B = look(a), look(b); res["files the second solve replaced"] = sorted(p.name for p in b.iterdir() if stamp.get(p.name) != p.stat().st_mtime_ns); res["files it left"] = sorted(p.name for p in b.iterdir() if stamp.get(p.name) == p.stat().st_mtime_ns)
    res["second solve's weights equal a first solve's"] = {"every weight the same": bool((A[0] == B[0]).all()), "largest gap": float(np.abs(A[0] - B[0]).max()), "every target's end the same": A[3] == B[3], "homes": len(A[0]), "steps": [A[1], B[1]], "same settings": A[2] == B[2], "limit": [A[4], B[4], hi[4]], "largest change from the solve at 200": float(np.abs(hi[0] - B[0]).max()), "started from the design weights": bool((B[5] == A[5]).all())}
    res["D: at 10 with --resume once it is complete"] = run(b, 10, "--resume"); res["D left the weights"] = bool((look(b)[0] == B[0]).all())
    # The check every later stage makes, on the right set and on each mixture of the two solves.
    m, ident = work / "moved", {"geographies": "state,cd,county", "soi_mode": "state_county", "households": len(A[0]), "staging_sha256": "test", "target_roles_sha256": "test"}; L = lambda f, n: json.loads((f / n).read_text()); check = T._require_current_artifact; res["later stages"] = {}
    for name, (e, s, h5, q) in {"second solve's set": (b, b, b, b), "first solve's set": (m, m, m, m), "first H5, second's records": (b, b, m, b), "second H5 and export, first summary": (b, m, b, b), "first export, second H5 and summary": (m, b, b, b), "QA of the first, rest of the second": (b, b, b, m)}.items():
        try: check(ident, consumer_export=L(e, "consumer_export.json"), summary=L(s, "calibration_summary.json"), spine_qa={"run_identity_sha256": T._run_identity_digest(ident), "artifact_sha256": T._sha256(q / "out.h5")}, out_h5=h5 / "out.h5", out_h5_sha256=T._sha256(h5 / "out.h5"), stage="package"); res["later stages"][name] = "accepted"
        except SystemExit as x: res["later stages"][name] = "refused: " + str(x)[:160].replace(str(work), "")
    json.dump(res, open(clear / "second.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str)); sys.exit(0 if res["second solve's weights equal a first solve's"]["every weight the same"] else 1)
