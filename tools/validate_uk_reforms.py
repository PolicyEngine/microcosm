"""Score the UK reform validation on a national candidate.

The reform validation step of the UK national build runner
(``tools/run_uk_cut.py``): it checks the candidate against its pinned digest,
simulates the file in the pinned policyengine-uk under current law and under
each configured HMRC ready-reckoner change
(``microcosm/build/uk/hmrc_ready_reckoner_reforms.json``), and writes
``reform_validation.json`` with each simulated budget effect beside HMRC's
figure (:mod:`microcosm.build.uk_runtime.reform_validation`). The
certifier refuses the candidate unless that file is complete; the assembler
copies it into the release, and publication hands it to the collector.

A reform whose simulation fails stops the command; a file that would not be
complete is not written. The command compares no effect with its official
figure: no difference refuses a build.

    uv run --no-sync python tools/validate_uk_reforms.py \\
        --candidate-h5 <run>/microcosm_uk_2024_25.h5 \\
        --candidate-sha256 <digest> \\
        --release-id microcosm-uk-2024-25-national \\
        --output-json <run>/reform_validation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

from microcosm.build.uk_runtime.reform_validation import (
    UKReformSimulate,
    load_uk_reform_specs,
    uk_reform_validation_failures,
    uk_reform_validation_payload,
    uk_reform_validation_simulator,
    write_uk_reform_validation,
)

_SHA256 = re.compile(r"[0-9a-f]{64}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(
    argv: list[str] | None = None,
    *,
    simulator_factory: Callable[[Path], UKReformSimulate] | None = None,
) -> int:
    args = _parse_args(argv)
    if args.output_json.resolve() == args.candidate_h5.resolve():
        raise SystemExit(
            "error: --output-json is the candidate itself; the reform "
            "validation would replace it."
        )
    measured = _sha256_file(args.candidate_h5)
    if measured != args.candidate_sha256:
        raise SystemExit(
            "error: --candidate-h5 sha mismatch: "
            f"measured {measured}, pinned {args.candidate_sha256}"
        )
    specs = load_uk_reform_specs()
    if simulator_factory is None:
        simulate = uk_reform_validation_simulator(args.candidate_h5, specs=specs)
    else:
        simulate = simulator_factory(args.candidate_h5)
    payload = uk_reform_validation_payload(
        specs=specs,
        simulate=simulate,
        release_id=args.release_id,
        dataset_filename=args.candidate_h5.name,
        dataset_sha256=measured,
    )
    failures = uk_reform_validation_failures(
        payload, dataset_sha256=measured, release_id=args.release_id, specs=specs
    )
    if failures:
        raise SystemExit(
            "error: the reform validation is not complete, so nothing was "
            "written:\n" + "\n".join(f"  - {failure}" for failure in failures)
        )
    write_uk_reform_validation(payload, args.output_json)
    print(
        json.dumps(
            {
                "reform_validation": str(args.output_json),
                "dataset_sha256": measured,
                "reforms": [
                    {
                        "id": row["id"],
                        "simulated_budget_effect": row["microcosm"]["budget_effect"],
                        "official_figure": row["jct"]["score"],
                    }
                    for row in payload["reforms"]
                ],
            },
            indent=1,
        ),
        flush=True,
    )
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-h5", required=True, type=Path)
    parser.add_argument("--candidate-sha256", required=True, type=_sha256)
    parser.add_argument(
        "--release-id",
        required=True,
        help="The release the candidate is built for, recorded in the file.",
    )
    parser.add_argument(
        "--output-json",
        required=True,
        type=Path,
        help="Where reform_validation.json is written, whole or not at all.",
    )
    return parser.parse_args(argv)


def _sha256(value: str) -> str:
    if not _SHA256.fullmatch(value):
        raise argparse.ArgumentTypeError("expected a 64-character lowercase sha256")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
