"""The UK national calibration seam's contracts: sidecars, reports.

The seam's in-process runner (``run_uk_calibration``, the attempt runner and
its gate battery) retired when the national release role moved onto the
shared executable graph (:mod:`.graph_national`, the driver's national path
in :mod:`.full_build_cli`). What stays here is what both lines and the
release-cut certifier still consume: the Logbook pipeline and attempt-id
prefix, the bound spine sidecar and checkpoint authentication, the spine
provenance blocks, the CGT projection and admin-anchor artifacts, the Ledger
and runtime provenance blocks, the register census and doctrine payloads,
and the part reports' fields. Which entries each battery evaluates is the
part of ``uk/checks.json`` it runs
(:func:`~microcosm.build.gate_battery.part_manifest`).
"""

from __future__ import annotations

import hashlib
import json
import platform
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from microcosm.build.country_spec import GatesManifest, load_country_spec
from microcosm.build.gate_battery import part_manifest
from microcosm.build.uk_runtime.cgt_projection import (
    UKCGTProjection,
    uk_cgt_projection,
    uk_cgt_projection_from_pins,
    uk_engine_installed,
)
from microcosm.build.uk_runtime.etb_services import (
    UK_NHS_SPENDING_COMPONENT_COLUMNS,
)
from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count

# Moved to ledger_surface, which the UK target kernels hash, so an edit
# elsewhere in this module no longer re-keys them (microcosm#1492). Kept
# importable from here for this module's other callers.
from microcosm.build.uk_runtime.ledger_surface import (  # noqa: F401
    _ledger_provenance,
    _validate_band_edge_registry,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_time_period,
)
from microcosm.calibrate import TargetRegistry
from microcosm.frame import Frame

if TYPE_CHECKING:
    from microcosm.build.check_run import StageResult
    from microcosm.build.gate_battery import (
        EvidenceContext,
        GateBinding,
        ReducedBuild,
    )

_REPOSITORY = Path(__file__).resolve().parents[6]
# The FRS line's spine, staging, imputation and calibration stages share one
# hash chain (logbook/README.md): the dataset token names the base data, not
# the build mechanism, so calibration derives the ratified `uk/frs` scope.
#: The national calibration seam's Logbook pipeline and attempt-id prefix;
#: the rowwise driver's national release role mints ids with them
#: (microcosm#823) so a run built either way reads as one pipeline.
UK_CALIBRATION_PIPELINE = "uk-frs-calibration"
UK_CALIBRATION_ATTEMPT_ID_PREFIX = "uk-frs-calibration-attempt-"
_PIPELINE = UK_CALIBRATION_PIPELINE


def new_uk_calibration_attempt_id(*, timestamp: datetime) -> str:
    """Mint a calibration attempt id: the seam prefix, the instant, eight hex."""

    instant = timestamp.astimezone(UTC)
    return (
        f"{UK_CALIBRATION_ATTEMPT_ID_PREFIX}"
        f"{instant.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    )


_new_calibration_attempt_id = new_uk_calibration_attempt_id


def _assert_spine_engine_is_pinned(sidecar: Mapping[str, object]) -> None:
    """Refuse a spine built on a policyengine-uk other than the pinned one.

    The engine freeze holds the build's own engine (microcosm#1095); this
    holds the spine it binds. A sidecar that records no engine version, or
    "unavailable" as a synthetic one does, is left to the preflight's stage
    roster, which already refuses a spine built before the freeze.
    """

    from microcosm.build.uk_runtime.hmrc_uprating import pinned_engine_version

    recorded = sidecar.get("rules_engine")
    version = recorded.get("version") if isinstance(recorded, Mapping) else None
    if version in (None, "", "unavailable"):
        return
    pinned = pinned_engine_version()
    if str(version) != pinned:
        raise ValueError(
            f"Spine checkpoint was built on policyengine-uk {version}, but the UK "
            f"build is pinned to {pinned}: rebuild the spine on the pinned engine."
        )


def load_bound_spine_checkpoint(
    path: Path,
    frame: Frame,
    *,
    gate_report_path: Path | None = None,
    input_sha256: str | None = None,
) -> dict[str, object]:
    """Authenticate a canonical graph checkpoint, without historical bypasses.

    ``input_sha256`` is the measured digest of the H5 being bound. A sidecar
    that records its spine's file digest (``output.sha256``) must name that
    same file; older sidecars carry no such key and are bound by content
    identity alone.
    """
    from microcosm.build.uk_runtime.content_identity import uk_frame_content_identity

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"input H5 build sidecar absent: {path}")
    try:
        sidecar = json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"input H5 build sidecar is invalid JSON: {path}") from exc
    if not isinstance(sidecar, dict):
        raise ValueError(f"input H5 build sidecar must be a JSON object: {path}")
    _assert_spine_sidecar_binds_frame(sidecar, frame)
    _assert_spine_engine_is_pinned(sidecar)
    recorded = sidecar.get("output")
    if (
        input_sha256 is not None
        and isinstance(recorded, Mapping)
        and recorded.get("sha256")
        and recorded["sha256"] != input_sha256
    ):
        raise ValueError(
            "Spine checkpoint sidecar records another H5 file: its output.sha256 "
            f"{recorded['sha256']} is not the input's {input_sha256}."
        )
    identity = sidecar.get("uk_frame_content_identity")
    if not isinstance(identity, str) or not identity:
        raise ValueError("Unbound spine checkpoint: no uk_frame_content_identity.")
    if identity != uk_frame_content_identity(frame):
        raise ValueError("Spine checkpoint uk_frame_content_identity mismatch.")
    _strict_spine_gate_report(path, sidecar, gate_report_path=gate_report_path)
    return sidecar


def _strict_spine_gate_report(
    path: Path,
    sidecar: Mapping[str, object],
    *,
    gate_report_path: Path | None = None,
) -> tuple[Path, dict[str, object]]:
    """Authenticate the household-base checks report the sidecar binds.

    The sidecar must bind the report's SHA-256, and the report's bytes must
    match it. Whether the household base's checks passed is no longer judged
    here: entry ``uk_household_base_spine_checks_passed`` of stage
    ``calibration.household_base`` judges the household-base part file
    (``household_base_checks``), which the build runs on the sidecar this
    authentication returns.
    """

    report_path = (
        _spine_gate_report_path(Path(path))
        if gate_report_path is None
        else Path(gate_report_path)
    )
    binding = sidecar.get("spine_gate_report")
    if not isinstance(binding, Mapping) or not binding.get("sha256"):
        raise ValueError("Unbound spine checkpoint: no spine gate report SHA-256.")
    if not report_path.is_file():
        raise ValueError(f"input H5 spine gate report absent: {report_path}")
    report_bytes = report_path.read_bytes()
    if hashlib.sha256(report_bytes).hexdigest() != binding["sha256"]:
        raise ValueError("Spine checkpoint gate report SHA-256 mismatch.")
    try:
        report = json.loads(report_bytes)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(
            f"input H5 spine gate report is invalid JSON: {report_path}"
        ) from exc
    if not isinstance(report, dict):
        raise ValueError(
            f"input H5 spine gate report must be a JSON object: {report_path}"
        )
    return report_path, report


def load_household_base_check_results(
    path: Path, sidecar: Mapping[str, object]
) -> dict[str, object] | None:
    """The household-base (``spine``) part file the sidecar at ``path`` binds.

    The sidecar binds the file by name, beside it, and by its bytes' SHA-256
    (``spine_check_results``). A sidecar that binds none, as one written
    before household bases wrote the file, gives ``None``: entry
    ``uk_household_base_spine_checks_passed`` then has no evidence, which
    blocks. Whether the checks it records passed is that entry's to judge.

    Raises:
        ValueError: The binding is not a file name and a digest, the bound
            file is absent, its bytes differ from the digest, or it is not a
            JSON object.
    """

    binding = sidecar.get("spine_check_results")
    if binding is None:
        return None
    if (
        not isinstance(binding, Mapping)
        or not isinstance(binding.get("filename"), str)
        or not binding["filename"]
        or Path(binding["filename"]).name != binding["filename"]
        or not isinstance(binding.get("sha256"), str)
    ):
        raise ValueError(
            "input H5 build sidecar spine_check_results must name a file beside "
            "it and its SHA-256."
        )
    results_path = Path(path).with_name(binding["filename"])
    if not results_path.is_file():
        raise ValueError(f"input H5 spine check results absent: {results_path}")
    results_bytes = results_path.read_bytes()
    if hashlib.sha256(results_bytes).hexdigest() != binding["sha256"]:
        raise ValueError("Spine checkpoint check results SHA-256 mismatch.")
    try:
        results = json.loads(results_bytes)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(
            f"input H5 spine check results are invalid JSON: {results_path}"
        ) from exc
    if not isinstance(results, dict):
        raise ValueError(
            f"input H5 spine check results must be a JSON object: {results_path}"
        )
    return results


def run_household_base_stage(
    evidence: EvidenceContext,
    *,
    release_id: str,
    results_path: Path,
    save_path: Path,
    release_candidate: bool,
    reduced_build: ReducedBuild | None,
    conditions: Mapping[str, bool],
    registry: Mapping[str, GateBinding] | None = None,
) -> StageResult:
    """Run stage ``calibration.household_base`` and save it.

    The build runs it before its graph, on the evidence
    ``household_base_checks.household_base_evidence`` gives: the household
    base's authenticated sidecar and part file, its frame, and the build's
    role and review date. The run enforces: a stage that blocks writes the
    calibration part file at ``results_path``, stopped at the stage, and
    raises. A stage that passes is saved to ``save_path``, for the run that
    finishes the calibration part after the graph, which writes
    ``results_path``.

    Args:
        evidence: The stage's evidence.
        release_id: The build the stage belongs to.
        results_path: The calibration part file the build finishes later.
        save_path: Where the stage's results are saved.
        release_candidate, reduced_build, conditions: The settings every run
            of the build's calibration part states: the national build's
            ``False``, ``None`` and ``graph_national.NATIONAL_CHECK_CONDITIONS``.
        registry: The bindings of the part's checks, for a test that brings
            its own; by default the UK's.

    Returns:
        The stage's :class:`~microcosm.build.check_run.StageResult`.

    Raises:
        StageBlockedError: An entry of the stage blocks.
        ValueError: As ``open_check_run`` refuses the settings, such as a
            reduced release candidate.
    """

    from microcosm.build.check_run import open_check_run
    from microcosm.build.uk_runtime.household_base_checks import (
        HOUSEHOLD_BASE_PART,
        HOUSEHOLD_BASE_STAGE,
    )

    with open_check_run(
        _calibration_gate_manifest(),
        HOUSEHOLD_BASE_PART,
        release_id=release_id,
        results_path=results_path,
        save_path=save_path,
        release_candidate=release_candidate,
        registry=registry,
        reduced_build=reduced_build,
        conditions=conditions,
    ) as run:
        result = run.run_stage(HOUSEHOLD_BASE_STAGE, evidence)
        run.save()
    return result


def uk_spine_checkpoint_gate_digests() -> dict[str, str]:
    """Declare the current spine gate policy as part of checkpoint identity."""
    from microcosm.build.uk_runtime.release_certification import _part_digests

    return _part_digests("spine")


def strict_spine_provenance_from_sidecar(
    path: Path,
    sidecar: Mapping[str, object],
    *,
    gate_report_path: Path | None = None,
) -> dict[str, object]:
    """Retain exact gate bytes and fit records after strict checkpoint loading."""
    report_path, report = _strict_spine_gate_report(
        path, sidecar, gate_report_path=gate_report_path
    )
    provenance = spine_provenance_from_sidecar(path, sidecar)
    provenance["uk_frame_content_identity"] = sidecar["uk_frame_content_identity"]
    provenance["fit_weight_records"] = dict(sidecar.get("fit_weight_records", {}))
    provenance["spine_gate_report"] = {
        "path": str(report_path),
        "sha256": sidecar["spine_gate_report"]["sha256"],
        "payload": report,
    }
    return provenance


def _assert_spine_sidecar_binds_frame(
    sidecar: Mapping[str, object],
    frame: Frame,
) -> None:
    """Refuse a sidecar that describes another frame than the one bound.

    The row counts, the household weight kind and total, and the geographic
    clone count K (microcosm#931): a sidecar written before the spine recorded
    its K describes a spine of one clone, and the frame's K is counted from
    its clone index (``geographic_clone_count``). The refusals print counts,
    the weight kind and total and K, never an id or a value of a row.
    """
    expected_counts = sidecar.get("entity_row_counts")
    actual_counts = {entity: int(len(frame.table(entity))) for entity in frame.entities}
    if expected_counts != actual_counts:
        raise ValueError(
            "input H5 build sidecar row-count mismatch: "
            f"sidecar {expected_counts!r}, frame {actual_counts!r}"
        )
    expected_kind = sidecar.get("household_weight_kind")
    actual_kind = uk_household_weight_kind(frame).value
    if expected_kind != actual_kind:
        raise ValueError(
            "input H5 build sidecar household_weight_kind mismatch: "
            f"sidecar {expected_kind!r}, frame {actual_kind!r}"
        )
    expected_total = sidecar.get("household_weight_total")
    actual_total = float(frame.weights_for("household").values.sum())
    if not isinstance(expected_total, int | float) or not np.isclose(
        float(expected_total), actual_total
    ):
        raise ValueError(
            "input H5 build sidecar household_weight_total mismatch: "
            f"sidecar {expected_total!r}, frame {actual_total!r}"
        )
    expected_clones = sidecar.get("geographic_clone_count", 1)
    actual_clones = geographic_clone_count(
        frame.table("household"), stage="The bound spine"
    )
    if type(expected_clones) is not int or expected_clones != actual_clones:
        raise ValueError(
            "input H5 build sidecar geographic_clone_count mismatch: "
            f"sidecar {expected_clones!r}, frame {actual_clones!r}"
        )


def _spine_gate_report_path(sidecar_path: Path) -> Path:
    if sidecar_path.name.endswith(".build.json"):
        stem = sidecar_path.name[: -len(".build.json")]
        return sidecar_path.with_name(f"{stem}.spine_gates.json")
    return sidecar_path.with_suffix(".spine_gates.json")


def spine_provenance_from_sidecar(
    path: Path,
    sidecar: Mapping[str, object],
) -> dict[str, object]:
    report_path = _spine_gate_report_path(path)
    if report_path.is_file():
        spine_gate_report: Mapping[str, object] = {
            "path": str(report_path),
            "sha256": _sha256_file(report_path),
        }
    elif isinstance(sidecar.get("spine_gate_bypass"), Mapping):
        spine_gate_report = {"bypass": dict(sidecar["spine_gate_bypass"])}
    else:
        spine_gate_report = {}
    return {
        "sidecar": {
            "path": str(path),
            "sha256": _sha256_file(path),
            "schema_version": sidecar.get("schema_version"),
            "pipeline": sidecar.get("pipeline"),
        },
        "spine_gate_report": dict(spine_gate_report),
        "stages": list(sidecar.get("stages", ())),
        "stage_records": list(sidecar.get("stage_records", ())),
        "stage_evidence": dict(sidecar.get("stage_evidence", {})),
        "artifact_pins": dict(sidecar.get("artifact_pins", {})),
        "input_artifact_pins": dict(sidecar.get("input_artifact_pins", {})),
        "resource_pins": dict(sidecar.get("resource_pins", {})),
        "stage_artifact_pins": dict(sidecar.get("stage_artifact_pins", {})),
        "declared_seeds": dict(sidecar.get("declared_seeds", {})),
        "rules_engine": dict(sidecar.get("rules_engine", {})),
        "source_vintages": dict(sidecar.get("source_vintages", {})),
        "stochastic_contract_sha256": sidecar.get("stochastic_contract_sha256"),
        # Empty for a spine built before the marker; the release assemblers
        # rederive it from the stages either way (microcosm#1095).
        "spi_public_use_tape": dict(sidecar.get("spi_public_use_tape") or {}),
        # What the dense line takes from the spine it binds (microcosm#931):
        # its clone count K (one where a sidecar predates the record), its
        # geography binding (empty before the spine assigned areas), its
        # sampling receipt (none at f100) and its release posture.
        "geographic_clone_count": sidecar.get("geographic_clone_count", 1),
        "geography": dict(sidecar.get("geography") or {}),
        "sampling": (
            None if sidecar.get("sampling") is None else dict(sidecar["sampling"])
        ),
        "release_posture": sidecar.get("release_posture"),
    }


def _calibration_gate_manifest() -> GatesManifest:
    """The ``calibration`` part of ``uk/checks.json``: stages
    ``calibration.household_base`` and ``calibration.end``."""

    return part_manifest(load_country_spec("uk").gates, "calibration")


#: Admin anchors published against a concept the frame carries only in parts.
#: The anchor keeps the publisher's shape (one NHS budget line); our stages
#: carry the spend split by point of delivery. Composing is the translation,
#: declared here and recorded per anchor in the measurement receipt — never a
#: reason to drop the anchor or to let it measure a silent zero.
UK_DERIVED_ADMIN_ANCHOR_MEASURES: Mapping[str, tuple[str, ...]] = {
    "nhs_spending": UK_NHS_SPENDING_COMPONENT_COLUMNS,
}


def uk_cgt_projection_artifact(
    frame: Frame, manifest: GatesManifest
) -> UKCGTProjection:
    """Read the projection the declared entrants fence needs, fail-loud.

    The declared entry names the horizon and the two parameter paths; the
    base year is the calibrated frame's period. Reading from the installed
    engine keeps the receipt reproducible from the parameter tree alone;
    without an engine (a data-only build, the secrets-free fast lane) the
    entry's pinned path is used and the receipt names that source. Either
    way the binding drift-checks the projection against the pins; the pins
    label satisfies the gate but the release certifier refuses a seam part
    that carries it, so an engine-free seam evaluates the fence and never
    certifies a cut. Availability is decided by ``find_spec``: an engine that
    is installed but fails to import raises here instead of being mislabelled
    unavailable.
    """

    for entry in manifest.gates:
        if entry.id == "uk_cgt_projection_entrants":
            parameters = entry.parameters
            break
    else:
        raise ValueError(
            "The calibration seam declares no uk_cgt_projection_entrants entry; "
            "refusing to fabricate a projection."
        )
    base_year = int(uk_time_period(frame))
    horizon_year = int(parameters["horizon_year"])
    growth_parameter = str(parameters["gains_growth_parameter"])
    exempt_amount_parameter = str(parameters["exempt_amount_parameter"])
    if not uk_engine_installed():
        # No engine in this environment (a data-only build, the secrets-free
        # fast lane): the pins are the reviewed statement of the engine's
        # path and the receipt names that source. The release certifier
        # refuses a seam part whose fence carries that label, so this branch
        # evaluates the gate but can never certify a cut.
        return uk_cgt_projection_from_pins(
            base_year,
            horizon_year,
            growth_by_year=parameters["expected_yoy_growth_by_year"],
            exempt_amount_by_year=parameters["expected_exempt_amount_by_year"],
            growth_parameter=growth_parameter,
            exempt_amount_parameter=exempt_amount_parameter,
        )
    # An installed engine is read; one that is installed but fails to import
    # raises here rather than being mislabelled unavailable.
    return uk_cgt_projection(
        base_year,
        horizon_year,
        growth_parameter=growth_parameter,
        exempt_amount_parameter=exempt_amount_parameter,
    )


def uk_aggregate_admin_totals(
    frame: Frame, manifest: GatesManifest
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Measure every declared admin anchor, fail-loud on absent evidence.

    The anchor value's magnitude tells its statistic — NEED per-household
    means are hundreds of pounds, the NHS anchor is a national total — the
    same reviewed convention the first armed-run receipts used. Non-household
    entities carry their household's weight through the person linkage.

    The anchors are those of the manifest's entries of the ``uk_aggregate_admin``
    check: the national part's ``uk_aggregate_admin`` entry and the calibration
    part's ``uk_calibration_aggregate_admin`` entry declare the same ones.

    Raises:
        ValueError: If two ``uk_aggregate_admin`` entries' anchors differ.
    """

    declared = [
        (entry.id, list(entry.parameters.get("anchors", ())))
        for entry in manifest.gates
        if entry.gate == "uk_aggregate_admin"
    ]
    if any(listed != declared[0][1] for _, listed in declared[1:]):
        raise ValueError(
            "The uk_aggregate_admin entries' anchors differ: "
            f"{[entry_id for entry_id, _ in declared]}; they must declare the "
            "same anchors."
        )
    anchors = declared[0][1] if declared else []
    household_weights = np.asarray(frame.weights_for("household").values, dtype=float)
    totals: dict[str, float] = {}
    receipt: list[dict[str, object]] = []
    for anchor in anchors:
        entity = str(anchor.get("entity", "household"))
        name = str(anchor.get("name", anchor.get("measure")))
        measure = str(anchor.get("measure", anchor.get("name")))
        table = frame.table(entity)
        composed_from: tuple[str, ...] = ()
        if measure not in table:
            composed_from = UK_DERIVED_ADMIN_ANCHOR_MEASURES.get(measure, ())
            missing = [column for column in composed_from if column not in table]
            if not composed_from or missing:
                raise ValueError(
                    f"aggregate_admin anchor {name!r} needs {entity}.{measure}, "
                    "which the calibrated frame does not carry"
                    + (
                        f" (declared as the sum of {list(composed_from)}, "
                        f"missing {missing})"
                        if composed_from
                        else ""
                    )
                    + "; refusing to fabricate a measured value."
                )
        if entity == "household":
            weights = household_weights
        elif entity == "person":
            # `household_id` is a group-table id column, which the Frame
            # kernel validates unique before any frame exists, and the CGT
            # clone stage offsets its clones' ids for exactly that reason —
            # so this lookup cannot silently drop a duplicate key.
            person = frame.table("person")
            lookup = dict(
                zip(
                    frame.table("household")["household_id"].to_numpy(),
                    household_weights,
                    strict=True,
                )
            )
            weights = np.asarray(
                [lookup[key] for key in person["person_household_id"].to_numpy()],
                dtype=float,
            )
        else:
            raise ValueError(
                f"aggregate_admin anchor {name!r} declares entity {entity!r}; "
                "the calibration seam measures household and person anchors "
                "only."
            )
        values = (
            table[list(composed_from)].to_numpy(dtype=float).sum(axis=1)
            if composed_from
            else table[measure].to_numpy(dtype=float)
        )
        total = float(np.dot(values, weights))
        carriers = values != 0
        carrier_weight = float(weights[carriers].sum())
        mean_carriers = (
            float(np.dot(values[carriers], weights[carriers]) / carrier_weight)
            if carrier_weight
            else float("nan")
        )
        declared = float(anchor["value"])
        measured = mean_carriers if abs(declared) < 1e6 else total
        totals[name] = measured
        receipt.append(
            {
                "anchor": name,
                "entity": entity,
                "measure": measure,
                "measured": measured,
                "weighted_total": total,
                "weighted_mean_carriers": mean_carriers,
                "statistic_convention": "assessed_by_anchor_magnitude",
                "composed_from": list(composed_from),
            }
        )
    return totals, receipt


#: Packages whose versions the seam pins into the diagnostics build
#: block. The release assembler treats these as the only legitimate source
#: for manifest runtime/compatibility pins.
_RUNTIME_PROVENANCE_PACKAGES = (
    "policyengine-core",
    "policyengine-uk",
    "microcosm-frame",
    "microcosm-calibrate",
    "microcosm-build",
    "microcosm-data",
)


def runtime_provenance() -> dict[str, str]:
    """The calibrating environment's package versions, for the build block."""

    runtime = {"python": platform.python_version()}
    for package in _RUNTIME_PROVENANCE_PACKAGES:
        try:
            runtime[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            runtime[package] = "unavailable"
    return runtime


# Compatibility aliases for the established internal call sites.
_spine_provenance_from_sidecar = spine_provenance_from_sidecar
_runtime_provenance = runtime_provenance


def _register_census(
    registry: TargetRegistry, exclusions: Mapping[str, Mapping[str, str]]
) -> dict[str, object]:
    return {
        "country": registry.country,
        "version": registry.version,
        "compiled_count": len(registry.specs) + len(exclusions),
        "excluded_count": len(exclusions),
        "calibrated_count": len(registry.specs),
    }


def _doctrine_payload(doctrine: Any) -> dict[str, object]:
    return {
        key: getattr(doctrine, key)
        for key in (
            "epochs",
            "learning_rate",
            "max_weight_ratio",
            "seed",
            "target_loss_cap",
            "scale_rule",
            "target_weight_rule",
            "mass_rule",
            "l0_lambda",
        )
        if hasattr(doctrine, key)
    }


def _gate_summary(report: Mapping[str, object]) -> dict[str, object]:
    gates = report.get("gates", {})
    if not isinstance(gates, Mapping):
        return {}
    return {
        gate_id: payload.get("status")
        for gate_id, payload in gates.items()
        if isinstance(payload, Mapping)
    }


def finalize_uk_scoped_gate_report(
    payload: dict[str, object],
    *,
    posture: str,
    aggregate_admin_measurement: object,
) -> None:
    """Graft the part report's fields onto a battery payload.

    Every UK producer of one part's report (the calibration seam, the
    release-cut certification, the dense line's local battery) declares its
    posture and its admin-anchor measurement receipt. One implementation, shared, so the parts the
    certification composes over cannot drift apart in shape. The report
    carries no signature: the certification and the release manifest record
    the SHA-256 of the bytes written.
    """

    payload["posture"] = posture
    payload["aggregate_admin_measurement"] = aggregate_admin_measurement


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
