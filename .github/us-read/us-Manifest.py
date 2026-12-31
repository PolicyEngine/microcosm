# policyengine.py exposes two manifest layers.
#
# 1. Data build manifest (from the data release):
#      records which raw inputs, calibration targets, and country-model version
#      produced the artifact bytes. This is the provenance record for the data.
#
# 2. Certified runtime bundle (owned by policyengine.py):
#      records which model version and which staged data artifact are supported
#      together at runtime. This is the user-facing reproducibility boundary.
#
# policyengine.py ships a bundled country manifest for each supported release.
# get_release_manifest() returns the certified runtime bundle, and
# get_data_release_manifest() returns the data build manifest.
from policyengine.provenance.manifest import (
    DataReleaseManifestUnavailableError,
    get_data_release_manifest,
    get_release_manifest,
)

country_manifest = get_release_manifest("us")
print("runtime bundle:", country_manifest.bundle_id)
print("certified dataset:", country_manifest.certified_data_artifact.dataset)
print("certified model version:", country_manifest.certification.certified_for_model_version)
print("data build_id:", country_manifest.certified_data_artifact.build_id)
print("compatibility basis:", country_manifest.certification.compatibility_basis)

# DataReleaseManifestUnavailableError means that the manifest couldn't be read.
try:
    data_manifest = get_data_release_manifest("us")
    print("data manifest build_id:", data_manifest.build.build_id)
    print("built with model:", data_manifest.build.built_with_model_package.version)
except DataReleaseManifestUnavailableError:
    # The fields above come from the installed package.
    pass
