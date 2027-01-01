"""Way 1: the review script of the joined county code on a real donor. usage: hand.py FOLDER FEED OUT"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


folder, feed, out = map(Path, sys.argv[1:])
review, release = load("review_us_national_donor_lineage"), load("build_us_acs_local_release")
build = folder.name
held = dict(release.REVIEWED_DONOR_LINEAGES[build])
report = review.build_report(folder, feed=feed, holds=list(held))
out.write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report["donor"], indent=2))
print(json.dumps(report["limitations"], indent=2))
drafts = report["rulings"]["draft_reasons"]
for name, text in held.items():
    print("register's text equals the script's:", drafts[name] == text, name)
    if drafts[name] != text:
        print("  register:", text, "\n  script:  ", drafts[name])
print("without Social Security erasure, script and register:",
      report["rulings"]["add_to_donors_without_social_security_erasure"],
      build in release.DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE)
