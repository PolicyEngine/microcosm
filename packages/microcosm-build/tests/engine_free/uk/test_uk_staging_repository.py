"""The UK builds' staging repository, as the build and the registry name it.

microcosm-data cannot import the build package, so the dataset registry holds
its own copy of the UK staging repository's identifier; this test keeps the
two the same.
"""

from __future__ import annotations

from microcosm.build.uk_runtime.staging import UK_STAGING_REPOSITORY
from microcosm.data.registry import REGISTRY


def test_the_registry_names_the_uk_staging_repository():
    """Every UK release stages its builds' bundles in the repository that
    already holds the UK builds' staging run files."""
    uk_destinations = {
        spec.staged_bundle_repo for spec in REGISTRY.values() if spec.country == "uk"
    }
    assert uk_destinations == {UK_STAGING_REPOSITORY.default_repo_id}
