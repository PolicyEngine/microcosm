"""Pre-flight for the UK local release-candidate run (microcosm#762).

Two postures, both fail-closed and both printing every failure by name:

``--env``  before the run: the four pins are present and the pinned files
           exist with matching digests, and the doctrine constants are the
           ruled ones.
``--candidate-dir``  after the run: the manifest and the gate report
           say what a publishable release candidate must say — release
           posture attested, shippable, every release-blocking gate passed,
           the spine's geography binding a release's (the atomic law on the
           conditioned supports ``sources.yaml`` registers, at the doctrine's
           5 clones, the run's ``n_clones``; microcosm#931), Logbook row
           present, artifact digest recorded and matching. The build's four
           part files (``calibration``, ``national``, ``local`` and
           ``local_diagnostic``), listed in the manifest's ``outputs`` with
           their digests, each finished as a release candidate with every
           stage passed. The candidate's data checks are the entries of the
           ``local_release`` part of ``uk/checks.json``, decided here on the
           manifest and written to ``local_release.check_results.json`` in
           the candidate directory: the doctrine values (and, for a sized
           run, the size doctrine), an exact engine population (one block, or
           one block per clone that the build recorded exact), the rotated
           holdout either not requested (an opt-in diagnostic, microcosm#1301)
           or measured, the A15 census household uprating and A17 tenure
           application, and the measure exclusions in force today.

Exit 0 only when nothing failed. This is the check that stops a 3-hour run
from ending in a manifest that cannot be released for a missing pin or flag.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path

PIN_NAMES = ("spine", "ladder", "facts", "manifest")
RELEASE_BLOCKING = "release_blocking"
#: The parts of ``uk/checks.json`` the local-area build runs, each written to
#: its own part file, which the manifest lists as ``outputs.<part>_check_results``.
BUILD_CHECK_PARTS = ("calibration", "national", "local", "local_diagnostic")
#: The part this pre-flight runs, its one stage and its results file in the
#: candidate directory.
LOCAL_RELEASE_PART = "local_release"
LOCAL_RELEASE_STAGE = "local_release.final"
LOCAL_RELEASE_RESULTS = "local_release.check_results.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_env(
    *,
    pins_path: Path,
    spine_h5: Path,
    ladder_npz: Path,
    ledger_dir: Path,
    verify_digests: bool = True,
) -> list[str]:
    failures: list[str] = []
    if not pins_path.exists():
        failures.append(f"pins file missing: {pins_path}")
        return failures
    pins: dict[str, str] = {}
    for token in pins_path.read_text().split():
        if "=" in token:
            name, value = token.split("=", 1)
            pins[name] = value.strip()
    for name in PIN_NAMES:
        if not pins.get(name):
            failures.append(f"pin {name!r} missing from {pins_path.name}")
    targets = {
        "spine": spine_h5,
        "ladder": ladder_npz,
        "facts": ledger_dir / "consumer_facts.jsonl",
        "manifest": ledger_dir / "manifest.json",
    }
    for name, path in targets.items():
        if not path.exists():
            failures.append(f"pinned input missing on disk: {name} -> {path}")
        elif verify_digests and pins.get(name) and _sha256(path) != pins[name]:
            failures.append(f"pinned input digest mismatch: {name} -> {path}")
    try:
        from microcosm.build.uk_runtime.local_doctrine import (
            UK_LOCAL_CLONE_COUNT,
            UK_LOCAL_DATASET_HOUSEHOLDS,
            UK_LOCAL_FRS_YEARS,
            UK_LOCAL_L0_SEARCH_FLOOR,
            UK_LOCAL_MAX_WEIGHT_RATIO,
            UK_LOCAL_SOLVE_DOCTRINE,
            UK_LOCAL_SOLVE_EPOCHS,
        )

        doctrine = ruled_parameters("uk_local_doctrine")
        size = ruled_parameters("uk_local_size_doctrine")
        ruled = (
            float(doctrine["max_weight_ratio"]),
            doctrine["target_weight_rule"],
            int(doctrine["clone_count"]),
            int(doctrine["solve_epochs"]),
            int(size["dataset_households"]),
            float(size["selection_search_bracket"]["lower"]),
            tuple(doctrine["frs_vintages"]),
        )
        found = (
            float(UK_LOCAL_MAX_WEIGHT_RATIO),
            UK_LOCAL_SOLVE_DOCTRINE.target_weight_rule,
            int(UK_LOCAL_CLONE_COUNT),
            int(UK_LOCAL_SOLVE_EPOCHS),
            int(UK_LOCAL_DATASET_HOUSEHOLDS),
            float(UK_LOCAL_L0_SEARCH_FLOOR),
            tuple(UK_LOCAL_FRS_YEARS),
        )
        if found != ruled:
            failures.append(f"doctrine constants {found} are not the ruled {ruled}.")
    except ImportError as error:
        failures.append(f"doctrine module not importable: {error}")
    return failures


def ruled_parameters(entry_id: str) -> dict:
    """The parameters of one ``local_release`` entry of ``uk/checks.json``:
    the ruled values a release candidate is checked against."""

    from microcosm.build.country_spec import load_country_spec

    (entry,) = [
        entry for entry in load_country_spec("uk").gates.gates if entry.id == entry_id
    ]
    return _plain(entry.parameters)


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _part_file_failures(candidate_dir: Path, manifest: dict) -> list[str]:
    """Each build part's file is listed with its digest, and finished as a
    release candidate with every stage passed."""

    from pydantic import ValidationError

    from microcosm.diagnostics.check_results import CheckResultsV1

    failures: list[str] = []
    outputs = manifest.get("outputs") or {}
    for part in BUILD_CHECK_PARTS:
        key = f"{part}_check_results"
        record = outputs.get(key)
        if not isinstance(record, dict) or not record.get("path"):
            failures.append(
                f"outputs.{key} is missing: the {part} part file is not listed."
            )
            continue
        part_path = Path(str(record["path"]))
        if not part_path.is_absolute():
            part_path = candidate_dir / part_path
        if not part_path.is_file():
            failures.append(f"{part} part file missing: {part_path}")
            continue
        if record.get("sha256") != _sha256(part_path):
            failures.append(
                f"{part} part file digest does not match outputs.{key}.sha256."
            )
            continue
        try:
            document = CheckResultsV1.model_validate(json.loads(part_path.read_text()))
        except (ValueError, ValidationError) as error:
            failures.append(f"{part} part file is not a check results file: {error}")
            continue
        found = [entry for entry in document.parts if entry.part == part]
        if document.country != "uk" or len(found) != 1:
            failures.append(f"{part} part file holds no UK {part!r} part.")
            continue
        (result,) = found
        if result.run.mode == "skip":
            failures.append(f"{part} part's checks were skipped.")
        if result.run.release_candidate is not True:
            failures.append(f"{part} part did not run as a release candidate.")
        if result.finished is not True:
            failures.append(f"{part} part did not finish.")
        if result.stopped_at is not None:
            failures.append(f"{part} part stopped at stage {result.stopped_at!r}.")
        unpassed = [stage.stage for stage in result.stages if stage.status != "passed"]
        if unpassed:
            failures.append(f"{part} part stage(s) {unpassed} did not pass.")
    return failures


def _local_release_failures(
    candidate_dir: Path, manifest: dict, today: date
) -> list[str]:
    """Decide the ``local_release`` part on the manifest, enforcing, and
    write its results file; each failure is named by its entry."""

    from microcosm.build.check_registry import check_bindings
    from microcosm.build.check_run import StageBlockedError, open_check_run
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import part_manifest
    from microcosm.build.uk_runtime.local_release_checks import (
        CANDIDATE_MANIFEST,
        EVALUATED_ON,
    )
    from microcosm.build.uk_runtime.release_identity import UK_DENSE_RELEASE_ID

    with open_check_run(
        part_manifest(load_country_spec("uk").gates, LOCAL_RELEASE_PART),
        LOCAL_RELEASE_PART,
        release_id=str(manifest.get("release_id") or UK_DENSE_RELEASE_ID),
        results_path=candidate_dir / LOCAL_RELEASE_RESULTS,
        release_candidate=True,
        registry=check_bindings("uk"),
        enforcing=True,
    ) as run:
        try:
            run.run_stage(
                LOCAL_RELEASE_STAGE,
                artifacts={CANDIDATE_MANIFEST: manifest, EVALUATED_ON: today},
            )
            run.finish()
        except StageBlockedError as blocked:
            return _blocking_lines(blocked)
    return []


def _blocking_lines(blocked) -> list[str]:
    """One line per failure of each blocking outcome, or its status and
    reason when its check did not evaluate."""

    lines: list[str] = []
    for outcome in blocked.blocking:
        result = outcome.result
        if result is not None and result.failures:
            lines.extend(f"[{outcome.entry.id}] {line}" for line in result.failures)
        else:
            lines.append(
                f"[{outcome.entry.id}] {outcome.status.value}: {outcome.reason}"
            )
    return lines


def check_candidate_dir(candidate_dir: Path, *, today: date | None = None) -> list[str]:
    failures: list[str] = []
    today = today or date.today()
    manifest_path = candidate_dir / "rowwise_candidate_manifest.json"
    if not manifest_path.exists():
        return [f"manifest missing: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text())
    # The manifest declares its release role (microcosm#823); this pre-flight
    # is the dense line's and refuses every other role, including a
    # pre-role candidate, which is rebuilt rather than grandfathered.
    if manifest.get("release_role") != "dense":
        return [
            f"manifest.release_role is {manifest.get('release_role')!r}, not "
            "'dense': this pre-flight covers the dense line only."
        ]
    parameters = manifest.get("parameters", {})
    if parameters.get("release_candidate") is not True:
        failures.append("parameters.release_candidate is not true.")
    if manifest.get("releasable") is not True:
        failures.append("manifest.releasable is not true.")
    if manifest.get("blocked_at_f100"):
        failures.append(f"blocked at f100: {manifest.get('blocking_failures')}")
    failures.extend(_local_release_failures(candidate_dir, manifest, today))
    failures.extend(_part_file_failures(candidate_dir, manifest))
    for name in ("spine", "ladder"):
        if manifest.get("identity", {}).get(name, {}).get("pin_verified") is not True:
            failures.append(f"identity.{name}.pin_verified is not true.")
    # The release line's areas are the spine's (microcosm#931): the manifest
    # records the spine's geography binding as geography.assignment, and it
    # must be a release's, the identity-keyed atomic law on exactly the
    # conditioned supports sources.yaml registers, whatever digests the
    # operator pinned, on the spine's area stream at its declared seed, its
    # pins held to that register, at the doctrine's clone count, the run's
    # n_clones. The build's preparation holds a release candidate's spine to
    # the same check (country_adapter.uk_spine_geography_binding_failures),
    # which names fields only.
    from microcosm.build.uk_runtime import country_adapter

    failures.extend(
        f"geography.assignment.{failure}."
        for failure in country_adapter.uk_spine_geography_binding_failures(
            (manifest.get("geography") or {}).get("assignment"),
            clone_count=ruled_parameters("uk_local_doctrine")["clone_count"],
        )
    )
    dataset = manifest.get("outputs", {}).get("dataset", {})
    h5_path = Path(str(dataset.get("path", "")))
    if not h5_path.is_absolute():
        h5_path = candidate_dir / h5_path
    if not h5_path.exists():
        failures.append(f"artifact missing: {h5_path}")
    elif dataset.get("sha256") and _sha256(h5_path) != dataset["sha256"]:
        failures.append("artifact digest does not match outputs.dataset.sha256.")
    report_paths = glob.glob(str(candidate_dir / "*local_gates.json"))
    if not report_paths:
        failures.append("gate report missing.")
    else:
        report = json.loads(Path(report_paths[0]).read_text())
        if report.get("release_candidate") is not True:
            failures.append(
                "gate report release_candidate is not true (battery ran in dev posture)."
            )
        if report.get("shippable") is not True:
            failures.append("gate report shippable is not true.")
        if report.get("blocked_at_phase") is not None:
            failures.append(
                f"gate report blocked at phase {report.get('blocked_at_phase')!r}."
            )
        for gate_id, entry in (report.get("gates") or {}).items():
            if (
                entry.get("criticality") == RELEASE_BLOCKING
                and entry.get("status") != "passed"
            ):
                failures.append(
                    f"release-blocking gate {gate_id} status {entry.get('status')!r}."
                )
        # Check the report exactly as the release contract will, so a defect
        # surfaces right after the run rather than at assembly.
        try:
            from microcosm.data.contract import _check_uk_dense_gate_report

            contract_failures: list[str] = []
            _check_uk_dense_gate_report(report, failures=contract_failures)
            failures += [f"contract: {line}" for line in contract_failures]
        except ImportError:
            failures.append(
                "microcosm.data.contract is not importable; the report cannot be verified."
            )
    if not glob.glob(str(candidate_dir / "logbook-spool" / "*.json")):
        failures.append("no Logbook row in logbook-spool/.")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--env", action="store_true", help="check the pinned launch inputs"
    )
    parser.add_argument("--pins", type=Path)
    parser.add_argument("--spine-h5", type=Path)
    parser.add_argument("--ladder", type=Path)
    parser.add_argument("--ledger-facts", type=Path)
    parser.add_argument("--skip-digests", action="store_true")
    parser.add_argument("--candidate-dir", type=Path, help="check a finished run")
    parser.add_argument(
        "--incumbent-manifest",
        type=Path,
        help=(
            "with --candidate-dir, the incumbent extraction manifest assembly "
            "will attach"
        ),
    )
    parser.add_argument(
        "--release-dir", type=Path, help="validate an assembled release directory"
    )
    args = parser.parse_args(argv)
    if args.incumbent_manifest is not None and args.candidate_dir is None:
        parser.error("--incumbent-manifest needs --candidate-dir")
    failures: list[str] = []
    # The contract's warnings are printed but never fail the pre-flight.
    warnings: list[str] = []
    if args.release_dir is not None:
        from microcosm.data.contract import ReleaseContractError, validate_release_dir

        try:
            warnings += validate_release_dir(args.release_dir)
        except ReleaseContractError as error:
            failures += [str(line) for line in getattr(error, "failures", [str(error)])]
    if args.env:
        missing = [
            n
            for n, v in (
                ("--pins", args.pins),
                ("--spine-h5", args.spine_h5),
                ("--ladder", args.ladder),
                ("--ledger-facts", args.ledger_facts),
            )
            if v is None
        ]
        if missing:
            parser.error(f"--env needs {', '.join(missing)}")
        failures += check_env(
            pins_path=args.pins,
            spine_h5=args.spine_h5,
            ladder_npz=args.ladder,
            ledger_dir=args.ledger_facts,
            verify_digests=not args.skip_digests,
        )
    if args.candidate_dir is not None:
        failures += check_candidate_dir(args.candidate_dir)
        if (
            args.incumbent_manifest is not None
            and not args.incumbent_manifest.is_file()
        ):
            failures.append(f"incumbent manifest missing: {args.incumbent_manifest}")
    if not args.env and args.candidate_dir is None and args.release_dir is None:
        parser.error(
            "nothing to check: pass --env, --candidate-dir and/or --release-dir"
        )
    for warning in warnings:
        print(f"WARN {warning}", file=sys.stderr)
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    print(
        "preflight: "
        + ("OK" if not failures else f"{len(failures)} failure(s)")
        + (f", {len(warnings)} warning(s)" if warnings else ""),
        file=sys.stderr,
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
