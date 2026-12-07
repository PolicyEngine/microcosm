"""Certify a calibrated UK national candidate for release.

The certifier's code lives in
:mod:`microcosm.build.uk_runtime.release_cut_certifier`; this command passes
it the inputs its flags name and prints its summary.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from microcosm.build.uk_runtime.release_cut_certifier import (
    UKReleaseCutCertificationInputs,
    certify_uk_release_cut,
)

_SHA256 = re.compile(r"[0-9a-f]{64}")


def main(argv: list[str] | None = None) -> int:
    from microcosm.build.uk_runtime.spine_build import (
        SPINE_SUPPORT_FLAGS,
        _atomic_support_argument,
    )

    args = _parse_args(argv)
    supports = {
        system: getattr(args, _atomic_support_argument(flag))
        for system, flag in SPINE_SUPPORT_FLAGS.items()
        if getattr(args, _atomic_support_argument(flag)) is not None
    }
    summary = certify_uk_release_cut(
        UKReleaseCutCertificationInputs(
            candidate_h5=args.candidate_h5,
            candidate_sha256=args.candidate_sha256,
            candidate_name=args.candidate_name,
            spine_h5=args.spine_h5,
            spine_sha256=args.spine_sha256,
            diagnostics_json=args.diagnostics_json,
            build_record_json=args.build_record_json,
            seam_gate_report=args.seam_gate_report,
            ledger_facts=args.ledger_facts,
            ledger_facts_sha256=args.ledger_facts_sha256,
            ledger_manifest_sha256=args.ledger_manifest_sha256,
            input_mass_reference=args.input_mass_reference,
            reference_surface=args.reference_surface,
            score_receipt=args.score_receipt,
            reference_record=args.reference_record,
            release_id=args.release_id,
            release_cut_gate_json=args.release_cut_gate_json,
            certification_json=args.certification_json,
            spine_supports=supports,
            logbook_prev_row_digest=args.logbook_prev_row_digest,
        )
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-h5", required=True, type=Path)
    parser.add_argument("--candidate-sha256", required=True, type=_sha256)
    parser.add_argument(
        "--candidate-name",
        required=True,
        help="The dataset name the certification certifies, e.g. microcosm_uk_2024.",
    )
    parser.add_argument("--spine-h5", required=True, type=Path)
    parser.add_argument("--spine-sha256", required=True, type=_sha256)
    parser.add_argument("--diagnostics-json", required=True, type=Path)
    parser.add_argument("--build-record-json", required=True, type=Path)
    parser.add_argument("--seam-gate-report", required=True, type=Path)
    parser.add_argument("--ledger-facts", required=True, type=Path)
    parser.add_argument("--ledger-facts-sha256", required=True, type=_sha256)
    parser.add_argument("--ledger-manifest-sha256", required=True, type=_sha256)
    parser.add_argument("--input-mass-reference", required=True, type=Path)
    parser.add_argument(
        "--reference-surface",
        required=True,
        type=Path,
        help="The export surface and carried inputs of the cut's reference.",
    )
    parser.add_argument("--score-receipt", required=True, type=Path)
    parser.add_argument(
        "--reference-record",
        required=True,
        type=Path,
        help="The cut's record of the reference it was compared with.",
    )
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--release-cut-gate-json", type=Path)
    parser.add_argument("--certification-json", type=Path)
    parser.add_argument("--logbook-prev-row-digest", type=_sha256)
    # The spine's three conditioned supports, from which the certifier
    # recomputes the spine's area definition; required where the inputs are
    # bound (_verify_spine_package, microcosm#931).
    from microcosm.build.uk_runtime.spine_build import SPINE_SUPPORT_FLAGS

    for system, flag in SPINE_SUPPORT_FLAGS.items():
        parser.add_argument(
            flag,
            type=Path,
            help=(
                f"The {system} conditioned atomic-area support the spine's "
                "areas were drawn on, held to sources.yaml's conditioned "
                "register; the certifier recomputes the spine's area "
                "definition from the three (microcosm#931)."
            ),
        )
    args = parser.parse_args(argv)
    args.release_cut_gate_json = (
        args.release_cut_gate_json
        or args.candidate_h5.with_suffix(".release_cut_gates.json")
    )
    args.certification_json = args.certification_json or args.candidate_h5.with_suffix(
        ".release_certification.json"
    )
    distinct = {
        "--candidate-h5": args.candidate_h5,
        "--spine-h5": args.spine_h5,
        "--diagnostics-json": args.diagnostics_json,
        "--build-record-json": args.build_record_json,
        "--seam-gate-report": args.seam_gate_report,
        "--release-cut-gate-json": args.release_cut_gate_json,
        "--certification-json": args.certification_json,
        "--score-receipt": args.score_receipt,
        "--reference-record": args.reference_record,
        "--reference-surface": args.reference_surface,
    }
    resolved: dict[Path, str] = {}
    for flag, path in distinct.items():
        canonical = path.resolve()
        if canonical in resolved:
            parser.error(f"{flag} aliases {resolved[canonical]}: {path}")
        resolved[canonical] = flag
    return args


def _sha256(value: str) -> str:
    if not _SHA256.fullmatch(value):
        raise argparse.ArgumentTypeError("expected a 64-character lowercase sha256")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
