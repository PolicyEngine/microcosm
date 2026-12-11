"""Recognise a US compatibility recertification, which Microcosm no longer makes.

A ``compatibility_recertification`` build was a new build of the US national
release (``microcosm-us-2024-national``) that republished a published,
certified parent build's files byte for byte, added evidence measured under a
newer policyengine-us (a loader replay, the stored columns that engine reads
differently, and drift scores), and carried a wider
``compatible_model_packages`` claim, so the old data could be certified for
the newer model without a rebuild. Microcosm no longer makes, certifies or
publishes them: policyengine.py's ``scripts/bundle.py check-compatibility``
checks a published build against a newer model version and records a pass
for its certification, which replaces them.

What stays is what still has to recognise one: the release type its
manifest declares (:data:`RECERTIFICATION_RELEASE_TYPE`) and
:func:`is_recertification`. Upload and the release contract refuse a
recertification with :data:`NO_LONGER_PUBLISHED`, and promotion refuses to
make one its release's current build. A recertification already published,
``populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9``, still loads by
name with ``microcosm.data.load("us", build=...)``, which reads it as any
other build folder.

See ``docs/us-compatibility-recertification.md``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

__all__ = [
    "NO_LONGER_PUBLISHED",
    "RECERTIFICATION_RELEASE_TYPE",
    "is_recertification",
]

#: The ``release_type`` a recertification's release manifest declares.
RECERTIFICATION_RELEASE_TYPE = "compatibility_recertification"

#: Why upload and the release contract refuse a recertification.
NO_LONGER_PUBLISHED = (
    "this build is a US compatibility recertification, and Microcosm no "
    "longer publishes them: policyengine.py's scripts/bundle.py "
    "check-compatibility, which checks a published build against a newer "
    "model version and records a pass for its certification, replaces them "
    "(docs/us-compatibility-recertification.md)."
)


def is_recertification(release_dir: Path | str) -> bool:
    """Whether ``release_dir``'s manifest declares this release type.

    It validates nothing, and an unreadable manifest reads as ``False``.
    """

    try:
        manifest = json.loads((Path(release_dir) / "release_manifest.json").read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(manifest, Mapping)
        and manifest.get("release_type") == RECERTIFICATION_RELEASE_TYPE
    )
