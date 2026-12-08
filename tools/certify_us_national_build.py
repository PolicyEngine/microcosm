#!/usr/bin/env python3
"""Certify a finished US national build so it can be published.

``tools/build_us_fiscal_refresh_release.py`` builds the dataset and stops: it
writes the H5, the calibration weights, the diagnostics, every gate verdict
the build itself checks, and ``build_record.json``, then exits so the build
can be evaluated. Nothing it writes is publishable.

This command runs the release's post-export checks on that build: the
reform-coverage smoke, reform validation, demographics and the holdouts,
scored on the written H5, then the source coverage and take-up receipts.
Last, it scores the build and a build of the national release on the target
registry compiled from the build's feed with its target-period options, with
``tools/score_us_release_head_to_head.py``, as a UK cut compares its
candidate with the current build. It writes both manifests, recording the
comparison in their ``certification`` block, so
``microcosm-publish-release-build`` can then publish the build (microcosm#1585
item 11, PR 4a). It reads the build's options from its record, never from
its own command line.

The comparison build is the national release's current build when
certification starts, or the listed build ``--reference-build`` names; never
a withdrawn build or the build being certified. Both tiers compare with the
national release. The targets are compiled from the feed the build read,
``--ledger-facts`` or by default the path the build recorded, refused unless
its facts have the SHA-256 the build recorded. The comparison applies no
threshold, and a failure to download, check or score it stops certification
before the manifests. Its scorecard is kept under the build's ``--out``
(``certification_comparison/``), and a rerun reuses it when it scored the
same two builds, feed, crosswalk and target options at the same commit.

A build has no tier: this command chooses it. By default it certifies the
build into the national release, ``releases/microcosm-us-2024-national``
under the build's ``--out``, and refuses a build that failed a release gate.
``--evidence-release`` certifies it into the evidence release instead,
``releases/microcosm-us-2024-evidence``, under its ID with an ``-evidence-``
segment, once every failure has an owner in ``--evidence-failure-owners
FILE`` or the standing register (the US ``evidence_failure_owners.json``)::

    uv run --no-sync python tools/certify_us_national_build.py <build --out dir>
    uv run --no-sync python tools/certify_us_national_build.py <build --out dir> \
        --evidence-release --evidence-failure-owners owners.json
    uv run --no-sync python tools/certify_us_national_build.py <build --out dir> \
        --ledger-facts <feed> --reference-build <listed build>

It runs at the commit the build was built at, or at a descendant of it that
changes only tests and their helpers (the root ``conftest.py`` included),
docs (``docs/``, ``LICENSE``, and Markdown or reStructuredText outside the
packages' sources), changelog fragments and the standing register, as a UK
cut is certified at its sign-off's head. A certification that fails before
it writes the manifests leaves the build as it was, apart from the gate
failures it found, which it adds to ``certification_failures.json`` beside
the build record, so the build is no reference until a certification ships
it; rerun this command once the cause is fixed. A certification whose final
checks refuse the build once it is scored, or stop before they finish, adds
that to ``certification_failures.json`` too, but keeps both manifests,
without the record that the checks ran: ``microcosm-publish-release-build``
runs those checks again when it publishes the build, and takes
``--allow-incomplete-reform-validation`` and ``--allow-missing-staging``, so
the build is not scored again. Removing both manifests by hand is the only
way to certify it again. A certified build is never certified again, at
either tier.
"""

from __future__ import annotations

import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import build_us_fiscal_refresh_release as fiscal_release  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    fiscal_release.certify_main(argv)


if __name__ == "__main__":
    main()
