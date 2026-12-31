# Per-simulation TRO: chain a bundle TRO to the reform and the results
# payload for the run. The composition pins three artifacts by sha256:
#   - bundle TRO (plus its canonical URL when present)
#   - reform JSON
#   - results JSON
# A verifier can fetch bundle_tro_url, recompute its sha256, and confirm the
# chain without trusting the caller.
import json
from importlib.resources import files
from pathlib import Path

from policyengine.provenance.trace import (
    build_simulation_trace_tro,
    canonical_json_bytes,
    extract_bundle_tro_reference,
    serialize_trace_tro,
)

# Load the bundle TRO shipped in the installed release.
bundle_file = files("policyengine").joinpath("data", "bundle", "us.trace.tro.jsonld")
bundle_tro = json.loads(bundle_file.read_text(encoding="utf-8"))

reference = extract_bundle_tro_reference(bundle_tro)
print("bundle fingerprint:", reference["fingerprint"][:16], "...")
print("policyengine version:", reference["policyengine_version"])

# A synthetic payload illustrates how the TRO records results.
results_payload = {"example": "Synthetic results"}
reform_payload = {"gov.irs.credits.ctc.amount.adult_dependent": 1000}

sim_tro = build_simulation_trace_tro(
    bundle_tro=bundle_tro,
    results_payload=results_payload,
    reform_payload=reform_payload,
    simulation_id="us-example-reform",
    bundle_tro_url=reference["self_url"] or (
        "https://raw.githubusercontent.com/PolicyEngine/policyengine.py/"
        f"{reference['policyengine_version']}/src/policyengine/data/bundle/us.trace.tro.jsonld"
    ),
)
output_dir = Path("outputs") / "us-simulation-tro"
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "reform.json").write_bytes(canonical_json_bytes(reform_payload))
(output_dir / "results.json").write_bytes(canonical_json_bytes(results_payload))
tro_path = output_dir / "us.simulation.trace.tro.jsonld"
tro_path.write_bytes(serialize_trace_tro(sim_tro))
print("wrote simulation TRO to", tro_path)
