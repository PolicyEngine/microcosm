# TRACE is a standards-based JSON-LD export layer on top of the internal
# manifests. Use it when you need to cite a run in a paper, submit to an audit,
# or share provenance across tools that do not read PolicyEngine manifests
# directly. If the data build manifest is unavailable, the TRO still pins
# the certified dataset hash from the bundled runtime manifest.
#
# The CLI is the easiest path:
#   policyengine trace-tro us --out us.trace.tro.jsonld
#
# From Python:
from pathlib import Path

from policyengine.provenance.manifest import (
    DataReleaseManifestUnavailableError,
    get_data_release_manifest,
    get_release_manifest,
)
from policyengine.provenance.trace import (
    build_trace_tro_from_release_bundle,
    serialize_trace_tro,
)

country_manifest = get_release_manifest("us")

Path("outputs").mkdir(exist_ok=True)

try:
    data_manifest = get_data_release_manifest("us")
except DataReleaseManifestUnavailableError:
    data_manifest = None

tro = build_trace_tro_from_release_bundle(country_manifest, data_manifest)
Path("outputs/trace.tro.jsonld").write_bytes(serialize_trace_tro(tro))
print("wrote TRO to outputs/trace.tro.jsonld")

print("country:", "us")
