"""Way 2: main's own measurement of the same donor. usage: measured.py FOLDER FEED OUT"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

from microcosm.build.us_runtime import donor_limitations as limits

folder, feed, out = map(Path, sys.argv[1:])
h5 = folder / "microcosm_us_2024.h5"
with h5.open("rb") as handle:
    digest = hashlib.file_digest(handle, "sha256").hexdigest()
base = {"path": str(h5), "sha256": digest,
        "donor_release": {"manifest_path": str(folder / "release_manifest.json")}}
donor = limits.read_donor_build(base, consumer="a trial of the donor review")
measured = limits.donor_limitation_figures(donor, limits.soi_reference_counts(feed))
print("not read:", dict(donor.not_read), "not measured:", dict(measured.unmeasured))
document = json.loads((Path(limits.__file__).parents[1] / "us/checks.json").read_text())
wanted = {"loss_return_ratio_ceiling", "relative_shortfall_tolerance", "aged_receipt_share_floor"}


def found(value, into):
    if isinstance(value, dict):
        for key, inner in value.items():
            if key in wanted and not isinstance(inner, (dict, list)):
                into[key] = inner
            found(inner, into)
    elif isinstance(value, list):
        for inner in value:
            found(inner, into)
    return into


limit = found(document, {})
print("limits:", limit)
CHECKS = {"donor_aged_ssi_band": limits.donor_aged_ssi_check, "donor_miscellaneous_loss": limits.donor_miscellaneous_loss_check,
          "donor_tip_returns": limits.donor_tip_returns_check, "donor_dataset_selection": limits.donor_dense_selection_check,
          "donor_social_security": limits.donor_social_security_check}
result = {}
for name, figures in measured.figures.items():
    check = CHECKS[name]
    extra = {key: limit[key] for key in inspect.signature(check).parameters if key in wanted}
    verdict = check(figures, **extra)
    result[name] = {"limitation holds": not verdict.passed, "failures": list(verdict.failures), "figures": dict(figures)}
out.write_text(json.dumps(result, indent=2, default=str))
print(json.dumps(result, indent=2, default=str))
