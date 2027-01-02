"""Compare a UK national candidate with the current build on one frozen register.

The head-to-head behind every UK national cut (microcosm#1095), shared by
the scorer command (``tools/score_uk_national_candidate.py``), the rowwise
driver's national role (which evaluates every build at its end) and the
release-cut certifier (which requires a receipt for this candidate and this
reference). The reference is the current build of the national line, as the
cut recorded it when it fetched its inputs (:mod:`.cut_reference`).

Both artifacts are materialized through the route the calibration seam
uses, and compared target by target through the country-neutral
:mod:`microcosm.build.head_to_head`. Each file is prepared once: the
candidate on the full register, the reference on the surface left once its
probes have dropped what it cannot materialize, and both are scored on that
surface. A file's measure resolver is released, and its simulations
collected, before the file's scored columns are prepared, so no engine
simulation is held while they are built. The comparison decides nothing: it is
evidence for the owner's decision to promote the candidate, with no
threshold, as the US head-to-head is. Until microcosm#1095 the reference was
the enhanced FRS and the receipt carried a strict rule-1 verdict.

A target whose measure the *candidate* cannot materialize refuses: that is a
defect. A target whose measure the *reference* cannot materialize (a build
from before an input existed) is pruned from both arms under a signed entry
of the reviewed reference-unresolvable register for that reference, scored
on the common surface with band edges from the full register (#803), and
reported in the receipt.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from microcosm.build.head_to_head import (
    compare_scored_targets,
    scored_targets_from_mapping,
)
from microcosm.build.target_materialization import (
    MeasureResolutionError,
    resolve_target_measures,
)
from microcosm.build.uk_runtime.national_calibration import (
    CalibrationFrameAdapter,
    prepare_uk_target_frame,
)
from microcosm.build.uk_runtime.national_frame import (
    load_uk_national_frame,
    uk_time_period,
)
from microcosm.build.uk_runtime.weight_year import (
    uk_engine_year_frame,
    uk_weight_projection_factor,
)
from microcosm.build.uk_runtime.weighted_integrity import (
    UKReviewedExclusion,
    exclusion_evaluation_date,
    load_uk_reference_scoped_exclusion_register,
)
from microcosm.calibrate import TargetRegistry, score_targets
from microcosm.frame.adapters.engine_release import collect_pass_garbage

UK_SCORE_LOSS_CAP = 10.0
UK_SCORE_HOLDOUT_BASIS = "none_declared"


def _holdout_loss(basis: str) -> float | None:
    """The holdout loss for a declared basis, or None when none exists.

    June's frozen fixture carries a genuinely different holdout value
    (0.1239 against a 0.0159 train loss) because it held rows out. This
    register declares no split, so the holdout keys report absence rather
    than the fitted loss wearing a holdout name — a copied value reads
    downstream as perfect generalization from a measurement never made.
    Declaring a basis without computing its split fails loudly here rather
    than falling back to the fitted loss.
    """

    if basis == "none_declared":
        return None
    raise NotImplementedError(
        f"holdout basis {basis!r} declares a split this scorer does not compute."
    )


@dataclass(frozen=True)
class PreparedFile:
    """One file prepared for scoring.

    ``frame`` carries the file's scored columns, ``resolution`` the record of
    how its measures were resolved (None when it is scored on raw columns)
    and ``artifact`` the file's path, SHA-256 and size, checked against its
    pin before the file was read.
    """

    frame: Any
    resolution: Mapping[str, Any] | None
    artifact: Mapping[str, object]


def _score_block(
    *,
    candidate: PreparedFile,
    reference: PreparedFile,
    target_registry: TargetRegistry,
    calibration_year: int,
    candidate_label: str,
    reference_label: str,
) -> dict[str, Any]:
    """The head-to-head score block of two prepared files on one register.

    Both frames are scored on ``target_registry``, the surface both can
    materialize; each was prepared once, and a frame prepared on a larger
    register is read only on this one's targets.
    """

    candidate_result = score_targets(
        candidate.frame,
        target_registry.to_target_set(),
        target_loss_cap=UK_SCORE_LOSS_CAP,
    )
    reference_result = score_targets(
        reference.frame,
        target_registry.to_target_set(),
        target_loss_cap=UK_SCORE_LOSS_CAP,
    )
    candidate_errors = _relative_errors(candidate_result)
    reference_errors = _relative_errors(reference_result)
    names = sorted(candidate_errors)
    missing = sorted(set(names) ^ set(reference_errors))
    if missing:
        raise RuntimeError(
            "candidate and reference scores produced different target rows: "
            f"{missing[:10]}."
        )
    families = {
        spec.to_target().row_name: spec.family for spec in target_registry.specs
    }
    head_to_head = compare_scored_targets(
        scored_targets_from_mapping(candidate_errors, families=families, order=names),
        scored_targets_from_mapping(reference_errors, families=families, order=names),
        candidate_loss=float(candidate_result.final_loss),
        reference_loss=float(reference_result.final_loss),
    )
    return {
        "candidate_train_loss": float(candidate_result.final_loss),
        "candidate_holdout_loss": _holdout_loss(UK_SCORE_HOLDOUT_BASIS),
        "candidate_full_loss": float(candidate_result.final_loss),
        "reference_train_loss": float(reference_result.final_loss),
        "reference_holdout_loss": _holdout_loss(UK_SCORE_HOLDOUT_BASIS),
        "reference_full_loss": float(reference_result.final_loss),
        "holdout_basis": UK_SCORE_HOLDOUT_BASIS,
        "loss": {
            "objective": "relative_error_loss",
            "target_loss_cap": UK_SCORE_LOSS_CAP,
            "train_equals_full": True,
        },
        "register": {
            "country": target_registry.country,
            "version": target_registry.version,
            "n_specs": len(target_registry),
        },
        "artifacts": {
            "candidate": {"label": candidate_label, **candidate.artifact},
            "reference": {"label": reference_label, **reference.artifact},
        },
        "measure_resolution": {
            "candidate": candidate.resolution,
            "reference": reference.resolution,
        },
        # Each file's own year and the factor the engine multiplies its
        # household weights by to reach the scored year. Scores taken before
        # this block existed used the stored weights and do not compare.
        "weight_year": {
            "scored_year": int(calibration_year),
            "candidate": _weight_year(candidate.frame, calibration_year),
            "reference": _weight_year(reference.frame, calibration_year),
        },
        "head_to_head": head_to_head.to_payload(),
        "signed_asymmetries": [
            {
                "id": "reference_own_registry",
                "description": (
                    "The reference was calibrated to the register of its own "
                    "build; both artifacts are rescored here on the "
                    "candidate's frozen register."
                ),
            },
        ],
    }


def _weight_year(frame: Any, calibration_year: int) -> dict[str, object]:
    dataset_year = int(uk_time_period(frame))
    return {
        "dataset_year": dataset_year,
        "engine_projection_factor": uk_weight_projection_factor(
            dataset_year, int(calibration_year)
        ),
    }


def _relative_errors(result) -> dict[str, float]:
    return {
        diagnostic.name: float(diagnostic.relative_error)
        for diagnostic in result.diagnostics
    }


def _load_registry(path: str | Path) -> TargetRegistry:
    """Load the frozen register through its own validating loader.

    ``TargetRegistry.from_json`` checks the format revision and re-derives the
    content hash, so a hand-edited or drifted register refuses here instead of
    silently deciding rule 1 on a surface nobody reviewed.
    """

    return TargetRegistry.from_json(path)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_artifact(role: str, path: str | Path, expected: str) -> dict[str, object]:
    measured = _sha256_file(path)
    if measured != expected:
        raise ValueError(
            f"{role} artifact sha mismatch: measured {measured}, pinned {expected}"
        )
    return {
        "path": str(path),
        "sha256": measured,
        "size_bytes": Path(path).stat().st_size,
    }


#: The comparison scores each file's best estimate of the year's income
#: against the same annual targets; a reference built before the annual
#: income descriptors existed has none, so its annual measures are its
#: current ones.
UK_REFERENCE_ANNUAL_INCOME_FALLBACK = (
    "reference without annual income descriptors: its annual measures are its "
    "current values (a share of 1 and no other spells)"
)
#: The same fallback for the enhanced FRS, which the dense line's opt-in
#: local diagnostic still reads (tools/extract_uk_local_incumbent_surface.py).
UK_INCUMBENT_ANNUAL_INCOME_FALLBACK = (
    "incumbent without annual income descriptors: its annual measures are its "
    "current values (a share of 1 and no other spells)"
)


def _scored_frame(
    h5_path: str | Path,
    registry: TargetRegistry,
    calibration_year: int,
    factory: Callable[[Path, Any], Any] | None,
    *,
    band_edge_registry: TargetRegistry | None = None,
    reference: bool = False,
) -> tuple[Any, Any]:
    """Prepare one file's scored columns for ``registry``.

    The resolver ``factory`` builds for the file resolves the register's
    measures (``band_edge_registry`` only bounds the bands), and is then
    released: its ``release`` empties its simulations' holders, and the
    pass's collection frees what refers to itself. Only then are the scored
    columns prepared, so no simulation is held while they are built. The
    collection that starts each preparation frees the simulations of an
    earlier probe that raised.
    """

    collect_pass_garbage()
    frame, _provenance = load_uk_national_frame(h5_path)
    # policyengine-uk projects a file's household weights from the file's own
    # year to the scored year, so each side is scored with the weights its
    # users get there (microcosm#796 A19). The engine reads the file itself.
    frame = uk_engine_year_frame(frame, simulation_year=calibration_year)
    resolution = None
    resolver = None if factory is None else factory(Path(h5_path), frame)
    if resolver is not None:
        fallback = getattr(resolver, "use_current_income_for_annual_measures", None)
        release = getattr(resolver, "release", None)
        try:
            if reference and fallback is not None:
                fallback(reason=UK_REFERENCE_ANNUAL_INCOME_FALLBACK)
            resolution = resolve_target_measures(
                lambda: CalibrationFrameAdapter(frame),
                registry,
                resolver,
                period=calibration_year,
                band_edge_registry=band_edge_registry,
            )
        finally:
            if callable(release):
                release()
            # The bound methods hold the resolver as well.
            del resolver, fallback, release
        collect_pass_garbage()
    return prepare_uk_target_frame(
        frame,
        registry,
        period=calibration_year,
        resolution=resolution,
        band_edge_registry=band_edge_registry,
    )


def uk_default_measure_resolver_factory(scratch_dir: Path, year: int):
    """The production measure-resolver factory (public name; the rowwise
    driver's national role imports it, so a rename here fails loudly)."""

    return _default_measure_resolver_factory(scratch_dir, year)


def _default_measure_resolver_factory(scratch_dir: Path, year: int):
    def build(h5_path: Path, frame: Any):
        from microcosm.build.uk_runtime.measure_simulation import UKMeasureResolver

        return UKMeasureResolver(
            simulation_source=h5_path,
            scratch_dir=scratch_dir,
            year=year,
            frame=frame,
        )

    return build


#: What the comparison is (schema 2, microcosm#1095; schema 1 was the strict
#: rule-1 verdict against the enhanced FRS).
UK_EVALUATION_RULE = (
    "microcosm#1095: the candidate and the current build of its release line "
    "(the reference), both rescored on the candidate's frozen register on the "
    "surface both can materialize, compared target by target with no "
    "threshold; rows the reference cannot materialize are pruned from both "
    "arms under the reviewed reference-unresolvable register and listed."
)
UK_EVALUATION_SCHEMA_VERSION = 2
REFERENCE_UNRESOLVABLE_NOTE = (
    "Rows pruned from BOTH arms because their measures cannot be computed on "
    "the reference (inputs the reference build does not carry), each under a "
    "signed entry of the reviewed reference-unresolvable register for this "
    "reference. The candidate's fit on these rows is measured by the "
    "calibration diagnostics and the terminal gates instead."
)

#: The reviewed register of measures a reference build is known not to carry
#: (``microcosm.build.uk`` resource, the per-reference schema 3, keyed by the
#: reference's ``<release>@<build>`` and then ``entity.variable``). Pruning a
#: target from both arms is a doctrine decision, not a scorer's inference:
#: only a measure with a signed, in-force entry for the cut's own reference
#: may be pruned, and an unlisted one refuses the evaluation. Entries for
#: another build are dormant: they go unused once a promotion moves the
#: reference past them.
UK_REFERENCE_UNRESOLVABLE_REGISTER = "reference_unresolvable_measures.json"

#: A materialization skip's reason names the missing column as
#: ``'entity.variable'`` (or ``'variable'``); the prune loop matches that
#: exactly, never by substring, so ``measure_b`` cannot claim ``measure_bb``.
_SKIP_COLUMN = re.compile(r"^'(?:([a-z_0-9]+)\.)?([A-Za-z_0-9]+)'$")


def load_uk_reference_unresolvable_register(
    source: str | Path | None = None,
) -> dict[str, Mapping[str, UKReviewedExclusion]]:
    """Every reference's reviewed unresolvable measures (packaged by default)."""

    return load_uk_reference_scoped_exclusion_register(
        source, resource=UK_REFERENCE_UNRESOLVABLE_REGISTER
    )


def load_uk_reference_unresolvable_measures(
    *,
    reference_label: str,
    source: str | Path | None = None,
) -> dict[str, UKReviewedExclusion]:
    """The reviewed unresolvable measures for one reference, empty if none."""

    register = load_uk_reference_unresolvable_register(source)
    return dict(register.get(reference_label, {}))


def uk_reference_unresolvable_register_digest(
    source: str | Path | None = None,
) -> dict[str, str]:
    """Name and digest of the register a receipt was evaluated under."""

    if source is None:
        from importlib import resources as importlib_resources

        raw = (
            importlib_resources.files("microcosm.build.uk")
            .joinpath(UK_REFERENCE_UNRESOLVABLE_REGISTER)
            .read_bytes()
        )
        name = UK_REFERENCE_UNRESOLVABLE_REGISTER
    else:
        raw = Path(source).read_bytes()
        name = str(source)
    return {"resource": name, "sha256": hashlib.sha256(raw).hexdigest()}


def _skip_names_the_measure(
    skip: Mapping[str, Any], entity: str, variable: str
) -> bool:
    if variable == str(skip.get("measure", "")):
        return True
    match = _SKIP_COLUMN.match(str(skip.get("reason", "")).strip())
    if match is None:
        return False
    skip_entity, skip_variable = match.group(1), match.group(2)
    return skip_variable == variable and skip_entity in (None, entity)


def _require_reviewed_unresolvable(
    reviewed: Mapping[str, UKReviewedExclusion],
    entity: str,
    variable: str,
    *,
    evaluated_on: date,
    reference_label: str,
) -> UKReviewedExclusion:
    key = f"{entity}.{variable}"
    record = reviewed.get(key)
    if record is None:
        raise MeasureResolutionError(
            f"{key} is unresolvable on the reference {reference_label} but has no "
            "entry for it on the reviewed reference-unresolvable register "
            f"({UK_REFERENCE_UNRESOLVABLE_REGISTER}); a target may be pruned "
            "from both arms only under a signed entry, so the evaluation "
            "refuses rather than pruning.",
            receipt={},
        )
    if record.premature(evaluated_on):
        raise MeasureResolutionError(
            f"the reviewed reference-unresolvable entry for {key} is not yet in "
            f"force (takes force {record.approved_on}, evaluated on "
            f"{evaluated_on.isoformat()}); correct the receipt's approved_on or "
            "wait for it.",
            receipt={},
        )
    if record.expired(evaluated_on):
        raise MeasureResolutionError(
            f"the reviewed reference-unresolvable entry for {key} expired "
            f"{record.expires_on} (evaluated on {evaluated_on.isoformat()}); renew "
            "the adjudication or remove the entry.",
            receipt={},
        )
    return record


_FAILED_MEASURE = re.compile(
    r"provider (?:failed computing|does not know) ([a-z_0-9]+)\.([A-Za-z0-9_]+)"
)
_UNMATERIALIZABLE = re.compile(
    r"([a-z_0-9]+)\.([A-Za-z0-9_]+) remained unmaterializable"
)


@dataclass(frozen=True)
class PrunedTarget:
    """One target dropped from both arms because the reference lacks its measure."""

    name: str
    family: str
    unresolvable_measure: str
    reason: str
    adjudication: str = ""


def _failing_measure(error: MeasureResolutionError) -> tuple[str, str] | None:
    message = str(error)
    for pattern in (_FAILED_MEASURE, _UNMATERIALIZABLE):
        match = pattern.search(message)
        if match is not None:
            return match.group(1), match.group(2)
    return None


def _binding_of(spec: Any, contract_targets: Mapping[str, Any]) -> Mapping[str, Any]:
    target = contract_targets.get(str(spec.metadata.get("contract_target_id")))
    if not isinstance(target, Mapping):
        return {}
    bindings = target.get("bindings")
    policyengine = (
        bindings.get("policyengine") if isinstance(bindings, Mapping) else None
    )
    return policyengine if isinstance(policyengine, Mapping) else {}


def _packaged_contract_targets() -> Mapping[str, Any]:
    from microcosm.build.uk_runtime.measure_simulation import _uk_contract_targets

    return _uk_contract_targets()


def prune_reference_unresolvable(
    reference_h5: str | Path,
    registry: TargetRegistry,
    calibration_year: int,
    measure_resolver_factory: Callable[[Path, Any], Any] | None,
    *,
    band_edge_registry: TargetRegistry | None = None,
    contract_targets: Mapping[str, Any] | None = None,
    max_rounds: int | None = None,
    reviewed_measures: Mapping[str, UKReviewedExclusion] | None = None,
    evaluated_on: date | None = None,
    reference_label: str,
) -> tuple[TargetRegistry, dict[str, PrunedTarget], tuple[Any, Any]]:
    """Drop every target whose measure the reference cannot materialize.

    Probes the reference's resolution on the scoring surface; on each
    :class:`MeasureResolutionError` naming a measure, requires a signed,
    in-force entry for that measure on the reviewed reference-unresolvable
    register for ``reference_label`` (``reviewed_measures``, the packaged
    register's entries for it by default, evaluated on ``evaluated_on``,
    today by default), then drops the targets
    the resolution receipt's skip rows name for it, else every target whose
    contract binding gates or values through it, and records each drop with
    the failing measure and the entry's adjudication. An unlisted measure
    refuses; a failure that names no target refuses rather than pruning
    blindly. Raw-column scoring (no resolver) has nothing to probe: the
    reference is prepared once on the full register, and nothing is dropped.

    Returns the remaining surface, the dropped targets, and the reference
    prepared on that surface by the probe that succeeded (its frame and its
    measure-resolution record, as :func:`_scored_frame` gives them), which is
    the reference the comparison scores.

    Every failing probe prunes at least one target or refuses, so the loop
    ends; ``max_rounds`` only bounds the probes. A signed measure's targets
    can fail over more than one probe, so by default the bound grows with the
    register: three probes per signed measure, and the clean probe.
    """

    # The probes stand on the full register's band edges too (#803): a
    # pruned surface never redraws its own edges, not even to be probed.
    edges = registry if band_edge_registry is None else band_edge_registry
    if measure_resolver_factory is None:
        return (
            registry,
            {},
            _scored_frame(
                reference_h5,
                registry,
                calibration_year,
                None,
                band_edge_registry=edges,
                reference=True,
            ),
        )
    reviewed = (
        load_uk_reference_unresolvable_measures(reference_label=reference_label)
        if reviewed_measures is None
        else reviewed_measures
    )
    now = exclusion_evaluation_date(evaluated_on)
    pruned: dict[str, PrunedTarget] = {}
    surface = registry
    # On 11 November 2026 two of the enhanced FRS's nine signed measures took
    # two probes each: eleven failing probes, past the fixed bound of ten this
    # replaced.
    rounds = 3 * len(reviewed) + 1 if max_rounds is None else max_rounds
    for _round in range(rounds):
        try:
            prepared = _scored_frame(
                reference_h5,
                surface,
                calibration_year,
                measure_resolver_factory,
                band_edge_registry=edges,
                reference=True,
            )
        except MeasureResolutionError as error:
            failing = _failing_measure(error)
            if failing is None:
                raise
            entity, variable = failing
            record = _require_reviewed_unresolvable(
                reviewed,
                entity,
                variable,
                evaluated_on=now,
                reference_label=reference_label,
            )
            receipt = getattr(error, "receipt", None) or {}
            skips = receipt.get("skips", []) if isinstance(receipt, Mapping) else []
            skip_names = {
                str(skip.get("name"))
                for skip in skips
                if isinstance(skip, Mapping)
                and _skip_names_the_measure(skip, entity, variable)
            }
            dropped = [spec for spec in surface.specs if spec.name in skip_names]
            if not dropped:
                contract = (
                    _packaged_contract_targets()
                    if contract_targets is None
                    else contract_targets
                )
                dropped = [
                    spec
                    for spec in surface.specs
                    if variable
                    in {
                        str(_binding_of(spec, contract).get("gated_variable", "")),
                        str(_binding_of(spec, contract).get("value_variable", "")),
                    }
                ]
            if not dropped:
                raise MeasureResolutionError(
                    f"{entity}.{variable} is unresolvable on the reference but "
                    "neither the resolution receipt nor any contract binding "
                    "names a target for it; refusing to prune blindly.",
                    receipt=receipt if isinstance(receipt, Mapping) else {},
                ) from error
            reason = str(error).splitlines()[0][:300]
            for spec in dropped:
                pruned[spec.name] = PrunedTarget(
                    name=spec.name,
                    family=spec.family,
                    unresolvable_measure=f"{entity}.{variable}",
                    reason=reason,
                    adjudication=record.adjudication,
                )
            surface = TargetRegistry(
                [spec for spec in surface.specs if spec.name not in pruned],
                country=surface.country,
            )
            if not surface.specs:
                raise RuntimeError(
                    "every target is unresolvable on the reference; nothing "
                    "remains to score."
                ) from error
            continue
        return surface, pruned, prepared
    raise RuntimeError(
        f"the reference's measure resolution still fails after {rounds} pruning rounds."
    )


def pruned_block(
    pruned: Mapping[str, PrunedTarget],
    *,
    n_scored: int,
    n_surface: int,
    reference_label: str,
    reviewed_measures: Mapping[str, UKReviewedExclusion] | None = None,
    register: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    families: dict[str, int] = {}
    for row in pruned.values():
        families[row.family] = families.get(row.family, 0) + 1
    measures = sorted({row.unresolvable_measure for row in pruned.values()})
    reviewed = {} if reviewed_measures is None else reviewed_measures
    entries_used = {
        measure: reviewed[measure].policy_payload()
        for measure in measures
        if measure in reviewed
    }
    return {
        "n_pruned": len(pruned),
        "n_scored": int(n_scored),
        "n_surface": int(n_surface),
        # Keyed ``pruned_targets``, never ``rows``: the staging telemetry's
        # content policy refuses row-level collections by key name, and this
        # receipt rides the run as a reviewed aggregate artifact.
        "pruned_targets": {name: asdict(row) for name, row in sorted(pruned.items())},
        "measures": measures,
        "families": dict(sorted(families.items())),
        # The candidate materialized every target of the full surface before
        # the reference's gaps were pruned; only the reference is pruned for.
        "candidate_validated_on_full_surface": True,
        "reviewed_register": {
            **(
                {"resource": UK_REFERENCE_UNRESOLVABLE_REGISTER, "sha256": None}
                if register is None
                else dict(register)
            ),
            "reference": reference_label,
            "entries_used": entries_used,
        },
        "note": REFERENCE_UNRESOLVABLE_NOTE,
    }


def evaluation_block(score: Mapping[str, Any]) -> dict[str, Any]:
    """The comparison's summary the certifier reads from a receipt: no verdict."""

    pruned = score.get("reference_unresolvable_pruned") or {}
    n_scored = int(pruned.get("n_scored", score["register"]["n_specs"]))
    n_pruned = int(pruned.get("n_pruned", 0))
    n_surface = int(pruned.get("n_surface", n_scored + n_pruned))
    targets = score["head_to_head"]["targets"]
    return {
        "schema_version": UK_EVALUATION_SCHEMA_VERSION,
        "rule": UK_EVALUATION_RULE,
        "reference": score["artifacts"]["reference"]["label"],
        "scored_surface": {
            "n_scored": n_scored,
            "n_pruned": n_pruned,
            "n_surface": n_surface,
        },
        "losses": {
            "candidate_full_loss": float(score["candidate_full_loss"]),
            "reference_full_loss": float(score["reference_full_loss"]),
        },
        "targets": {
            "candidate_lower_count": int(targets["candidate_lower_count"]),
            "reference_lower_count": int(targets["reference_lower_count"]),
            "equal_count": int(targets["equal_count"]),
        },
        "no_threshold_applied": True,
    }


def pruned_warning(score: Mapping[str, Any]) -> str | None:
    """The loud warning for a receipt that pruned rows, or None."""

    pruned = score.get("reference_unresolvable_pruned") or {}
    if not pruned.get("n_pruned"):
        return None
    lines = [
        f"warning: {pruned['n_pruned']} of {pruned['n_surface']} targets cannot be "
        "materialized on the reference and were pruned from BOTH arms; the "
        f"comparison stands on {pruned['n_scored']} common targets:"
    ]
    targets = pruned.get("pruned_targets", {})
    for measure in pruned.get("measures", []):
        names = sorted(
            name
            for name, row in targets.items()
            if row.get("unresolvable_measure") == measure
        )
        lines.append(
            f"  - {measure}: {len(names)} target(s), e.g. {', '.join(names[:3])}"
        )
    lines.append(
        "  the candidate's fit on these rows is measured by the calibration "
        "diagnostics and the terminal gates, not by this comparison."
    )
    return "\n".join(lines)


def evaluate_uk_candidate_against_reference(
    *,
    candidate_h5: str | Path,
    reference_h5: str | Path,
    candidate_sha256: str,
    reference_sha256: str,
    target_registry: TargetRegistry,
    calibration_year: int,
    reference_label: str,
    measure_resolver_factory: Callable[[Path, Any], Any] | None = None,
    candidate_label: str | None = None,
    band_edge_registry: TargetRegistry | None = None,
    prune_reference_unresolvable_measures: bool = True,
    contract_targets: Mapping[str, Any] | None = None,
    reviewed_measures: Mapping[str, UKReviewedExclusion] | None = None,
    evaluated_on: date | None = None,
    reference_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare on the common resolvable surface and summarize, with no verdict.

    Both files are checked against their SHA-256 pins first. The candidate is
    then prepared once on the full register, and the reference once on the
    surface its probes leave (:func:`prune_reference_unresolvable`); both are
    scored on that surface.

    Returns the score block with ``reference_unresolvable_pruned`` (every
    row dropped, its family, the absent measure and the register entry it
    was pruned under) and ``evaluation`` (rule, reference, counts, losses).
    Pruning stands on the reviewed reference-unresolvable register's entries
    for ``reference_label`` (the packaged register unless ``reviewed_measures``
    is supplied); with pruning off each file is prepared once on the full
    register and the strict refusal stands.
    ``reference_record`` (the cut's :class:`~.cut_reference.UKCutReference`
    record) is kept in the receipt as ``reference``; it must name the scored
    file.
    """

    if reference_record is not None and (
        reference_record.get("sha256") != reference_sha256
        or f"{reference_record.get('release')}@{reference_record.get('build')}"
        != reference_label
    ):
        raise ValueError(
            "The reference record names another build than the scored reference "
            f"({reference_label}, {reference_sha256})."
        )
    if target_registry.country != "uk" or not target_registry.specs:
        raise ValueError("UK candidate scoring requires a non-empty UK registry.")
    if candidate_label is None:
        candidate_label = Path(candidate_h5).stem
    # Both artifacts are verified against their declared digests before a
    # byte of either is read, so the score names the artifacts it actually
    # measured rather than two labels supplied on the command line.
    candidate_artifact = _verify_artifact("candidate", candidate_h5, candidate_sha256)
    reference_artifact = _verify_artifact("reference", reference_h5, reference_sha256)
    register_digest = (
        uk_reference_unresolvable_register_digest()
        if reviewed_measures is None
        else None
    )
    reviewed = (
        load_uk_reference_unresolvable_measures(reference_label=reference_label)
        if reviewed_measures is None
        else reviewed_measures
    )
    # Every band edge comes from the full register (#803): a pruned surface
    # never redraws its own.
    edges = target_registry if band_edge_registry is None else band_edge_registry
    # The candidate is prepared once, on the FULL surface, before the
    # reference is probed: a measure the candidate cannot materialize is a
    # defect and refuses whether or not the reference shares the gap (review
    # finding A1), so pruning only ever removes rows the reference cannot
    # express. The comparison reads only the surface's targets from it.
    candidate_frame, candidate_resolution = _scored_frame(
        candidate_h5,
        target_registry,
        calibration_year,
        measure_resolver_factory,
        band_edge_registry=edges,
    )
    if prune_reference_unresolvable_measures:
        surface, pruned, (reference_frame, reference_resolution) = (
            prune_reference_unresolvable(
                reference_h5,
                target_registry,
                calibration_year,
                measure_resolver_factory,
                band_edge_registry=band_edge_registry,
                contract_targets=contract_targets,
                reviewed_measures=reviewed,
                evaluated_on=evaluated_on,
                reference_label=reference_label,
            )
        )
    else:
        # With pruning off the strict refusal stands: the reference is
        # prepared once on the full register, with no probe.
        surface, pruned = target_registry, {}
        reference_frame, reference_resolution = _scored_frame(
            reference_h5,
            target_registry,
            calibration_year,
            measure_resolver_factory,
            band_edge_registry=edges,
            reference=True,
        )
    score = _score_block(
        candidate=PreparedFile(
            candidate_frame, candidate_resolution, candidate_artifact
        ),
        reference=PreparedFile(
            reference_frame, reference_resolution, reference_artifact
        ),
        target_registry=surface,
        calibration_year=calibration_year,
        candidate_label=candidate_label,
        reference_label=reference_label,
    )
    score["reference_unresolvable_pruned"] = pruned_block(
        pruned,
        n_scored=len(surface.specs),
        n_surface=len(target_registry.specs),
        reference_label=reference_label,
        reviewed_measures=reviewed,
        register=register_digest,
    )
    score["reference"] = None if reference_record is None else dict(reference_record)
    score["evaluation"] = evaluation_block(score)
    return score
