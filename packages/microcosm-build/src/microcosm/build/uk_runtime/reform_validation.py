"""UK reform validation: HMRC's ready-reckoner changes scored on a build.

Where ``calibration_diagnostics.json`` says whether a build reproduces its
calibration targets, ``reform_validation.json`` says whether it reproduces
the budget effects an authority has costed for policy changes. A US build
scores its reforms against the Joint Committee on Taxation
(:mod:`microcosm.build.us_runtime.reform_validation`); a UK national build
scores the changes in ``microcosm/build/uk/hmrc_ready_reckoner_reforms.json``
against HMRC's tax ready reckoner (*Direct effects of illustrative tax
changes*, June 2025): each one simulated on the finished file in
policyengine-uk, beside HMRC's figure for 2026-27.

The file has the US file's schema 1 fields, so the collector, the dashboard
and the publication checks read it unchanged. HMRC's figure sits in each
row's ``jct`` block, the block that holds the official figure in schema 1,
and the row's ``source`` names HMRC; the top level adds ``country``
(``"uk"``), ``currency`` (``"GBP"``) and ``dataset``, the file the reforms
were scored on, by name and digest. Every UK reform is out of sample: no
build calibrates to these figures.

:func:`uk_reform_validation_failures` is the one completeness check: the
national build runner (``tools/run_uk_cut.py``) reads it to decide whether
the step is done, the reform validation command refuses to write a file that fails it, and the
certification refuses a build whose file fails it. No difference between a
simulated effect and HMRC's figure refuses a build; the comparison is
published, as the US one is.

Only :func:`uk_reform` and :func:`uk_reform_validation_simulator` import
policyengine-uk, inside the function, so the rest reads without the engine.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Any

from microcosm.build.spec_release_files import REFORM_VALIDATION_SCHEMA_VERSION
from microcosm.frame.adapters.engine_release import collect_pass_garbage

__all__ = [
    "UK_REFORM_VALIDATION_CURRENCY",
    "UK_REFORM_VALIDATION_FILENAME",
    "UK_REFORM_VALIDATION_PERIOD",
    "UKReformSimulate",
    "UKReformSpec",
    "load_uk_reform_specs",
    "uk_reform",
    "uk_reform_parameter_values",
    "uk_reform_validation_failures",
    "uk_reform_validation_payload",
    "uk_reform_validation_simulator",
    "uk_reformed_copy",
    "write_uk_reform_validation",
]

UK_REFORM_VALIDATION_FILENAME = "reform_validation.json"
#: The year the reforms are simulated in: policyengine-uk's year 2026, which
#: stands for HMRC's fiscal year 2026-27.
UK_REFORM_VALIDATION_PERIOD = 2026
UK_REFORM_VALIDATION_CURRENCY = "GBP"
_REFORMS_RESOURCE = "hmrc_ready_reckoner_reforms.json"
_REFORMS_SCHEMA_VERSION = 1
_EFFECT_DIRECTIONS = frozenset({"reform_minus_baseline", "baseline_minus_reform"})


@dataclass(frozen=True)
class UKReformSpec:
    """One configured reform and HMRC's figure for it.

    ``parameter_changes`` adds each amount to the parameter's current-law
    value for :data:`UK_REFORM_VALIDATION_PERIOD`. ``official_score`` is
    HMRC's figure signed as a budget effect: positive where the change raises
    revenue, negative where it costs it. ``effect_direction`` says how the
    simulated effect is read from ``measure``'s weighted totals:
    ``reform_minus_baseline`` for a tax, ``baseline_minus_reform`` for a
    benefit, whose increase is a cost.
    """

    id: str
    name: str
    hmrc_label: str
    description: str
    parameter_changes: tuple[tuple[str, float], ...]
    measure: str
    effect_direction: str
    official_score: float
    period: int
    window: str
    category: str
    score_type: str
    source: str
    source_url: str


#: Weighted totals of the reforms' measures, by measure name, on the file
#: being scored: under the given reform (at least its own measure), or under
#: current law for None (every configured measure).
UKReformSimulate = Callable[[UKReformSpec | None], Mapping[str, float]]


class UKReformConfigurationError(ValueError):
    """The configured reforms cannot be read."""


def _finite_number(value: object) -> bool:
    """A number a float holds as a finite value. Never raises: a JSON
    integer too large for a float is not one."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise UKReformConfigurationError(f"{_REFORMS_RESOURCE}: {message}")


def load_uk_reform_specs(source: Path | None = None) -> tuple[UKReformSpec, ...]:
    """The configured reforms, in their file's order."""

    if source is None:
        text = (
            importlib_resources.files("microcosm.build.uk")
            .joinpath(_REFORMS_RESOURCE)
            .read_text(encoding="utf-8")
        )
    else:
        text = Path(source).read_text(encoding="utf-8")
    raw = json.loads(text)
    _require(isinstance(raw, Mapping), "is not a JSON object")
    _require(
        raw.get("schema_version") == _REFORMS_SCHEMA_VERSION,
        f"schema_version must be {_REFORMS_SCHEMA_VERSION}",
    )
    _require(
        raw.get("period") == UK_REFORM_VALIDATION_PERIOD,
        f"period must be {UK_REFORM_VALIDATION_PERIOD}",
    )
    for field in ("publication", "source_url", "window", "category", "score_type"):
        _require(isinstance(raw.get(field), str) and raw[field], f"{field} is missing")
    reforms = raw.get("reforms")
    _require(isinstance(reforms, list) and reforms, "reforms is not a list of reforms")
    specs: list[UKReformSpec] = []
    for entry in reforms:
        _require(isinstance(entry, Mapping), "a reform is not a JSON object")
        reform_id = entry.get("id")
        for field in ("id", "name", "hmrc_label", "description", "measure"):
            _require(
                isinstance(entry.get(field), str) and entry[field],
                f"reform {reform_id!r} has no {field}",
            )
        changes = entry.get("parameter_changes")
        _require(
            isinstance(changes, Mapping)
            and changes
            and all(
                isinstance(path, str) and _finite_number(change)
                for path, change in changes.items()
            ),
            f"reform {reform_id!r} must change at least one parameter by a "
            "finite amount",
        )
        _require(
            entry.get("effect_direction") in _EFFECT_DIRECTIONS,
            f"reform {reform_id!r} effect_direction must be one of "
            f"{sorted(_EFFECT_DIRECTIONS)}",
        )
        _require(
            _finite_number(entry.get("official_score")),
            f"reform {reform_id!r} has no finite official_score",
        )
        specs.append(
            UKReformSpec(
                id=reform_id,
                name=entry["name"],
                hmrc_label=entry["hmrc_label"],
                description=entry["description"],
                parameter_changes=tuple(
                    (path, float(change)) for path, change in changes.items()
                ),
                measure=entry["measure"],
                effect_direction=entry["effect_direction"],
                official_score=float(entry["official_score"]),
                period=UK_REFORM_VALIDATION_PERIOD,
                window=raw["window"],
                category=raw["category"],
                score_type=raw["score_type"],
                source=f"{raw['publication']}: {entry['hmrc_label']}",
                source_url=raw["source_url"],
            )
        )
    ids = [spec.id for spec in specs]
    _require(len(set(ids)) == len(ids), "reform ids must be unique")
    return tuple(specs)


def _finite_or_none(value: object) -> float | None:
    if not _finite_number(value):
        return None
    return float(value)  # type: ignore[arg-type]


def uk_reform_validation_payload(
    *,
    specs: Sequence[UKReformSpec],
    simulate: UKReformSimulate,
    release_id: str,
    dataset_filename: str,
    dataset_sha256: str,
) -> dict[str, Any]:
    """``reform_validation.json``: each reform's simulated effect beside HMRC's.

    ``simulate`` runs current law once, then each reform once. A total that is
    not a finite number leaves its reform's effect null, which
    :func:`uk_reform_validation_failures` refuses.
    """

    baseline = simulate(None)
    rows: list[dict[str, Any]] = []
    for spec in specs:
        reformed = simulate(spec)
        baseline_total = _finite_or_none(baseline[spec.measure])
        reform_total = _finite_or_none(reformed[spec.measure])
        effect: float | None = None
        if baseline_total is not None and reform_total is not None:
            change = reform_total - baseline_total
            effect = (
                change if spec.effect_direction == "reform_minus_baseline" else -change
            )
        rows.append(
            {
                "id": spec.id,
                "name": spec.name,
                "category": spec.category,
                "in_sample": False,
                "period": spec.period,
                "description": spec.description,
                "jct": {
                    "score": spec.official_score,
                    "score_fy2027": None,
                    "score_type": spec.score_type,
                    "window": spec.window,
                    "source": spec.source,
                    "source_url": spec.source_url,
                },
                "microcosm": {
                    "budget_effect": effect,
                    "period": spec.period,
                    "window": spec.window,
                    "measure": spec.measure,
                    "baseline_total": baseline_total,
                    "reform_total": reform_total,
                },
            }
        )
    windows = sorted({spec.window for spec in specs})
    return {
        "schema_version": REFORM_VALIDATION_SCHEMA_VERSION,
        "country": "uk",
        "currency": UK_REFORM_VALIDATION_CURRENCY,
        "release_id": release_id,
        "dataset": {"filename": dataset_filename, "sha256": dataset_sha256},
        "baseline_period": UK_REFORM_VALIDATION_PERIOD,
        "scoring_window": windows[0] if len(windows) == 1 else None,
        # Every reform is simulated: the UK step has no way to skip them.
        "out_of_sample_simulated": True,
        "reforms": rows,
    }


def _nested(node: object, *keys: str) -> object:
    for key in keys:
        if not isinstance(node, Mapping):
            return None
        node = node.get(key)
    return node


def uk_reform_validation_failures(
    payload: object,
    *,
    dataset_sha256: str,
    release_id: str,
    specs: Sequence[UKReformSpec] | None = None,
) -> list[str]:
    """Why ``payload`` is not a complete reform validation of the dataset.

    Complete means: schema 1, the UK's, for the release ``release_id``,
    scored on the file whose digest is ``dataset_sha256``, every reform
    simulated, and every configured reform listed once, no other, each with
    a finite simulated budget effect and the configured official figure. An
    empty list means complete; nothing here compares an effect with its
    official figure. Any JSON value gets reasons, never an exception.
    """

    file = UK_REFORM_VALIDATION_FILENAME
    if not isinstance(payload, Mapping):
        return [f"{file} is not a JSON object."]
    configured = load_uk_reform_specs() if specs is None else tuple(specs)
    failures: list[str] = []
    schema = payload.get("schema_version")
    if type(schema) is not int or schema != REFORM_VALIDATION_SCHEMA_VERSION:
        failures.append(
            f"{file} schema_version must be {REFORM_VALIDATION_SCHEMA_VERSION}, "
            f"got {schema!r}."
        )
    if payload.get("country") != "uk":
        failures.append(f"{file} country must be 'uk', got {payload.get('country')!r}.")
    if payload.get("release_id") != release_id:
        failures.append(
            f"{file} is for release {payload.get('release_id')!r}, not {release_id!r}."
        )
    scored = _nested(payload, "dataset", "sha256")
    if scored != dataset_sha256:
        failures.append(
            f"{file} was scored on dataset {scored!r}, not on the candidate "
            f"{dataset_sha256}."
        )
    if payload.get("out_of_sample_simulated") is not True:
        failures.append(
            f"{file} out_of_sample_simulated is not true: its reforms were not "
            "all simulated."
        )
    rows = payload.get("reforms")
    if not isinstance(rows, list):
        failures.append(f"{file} reforms is not a list.")
        return failures
    by_id: dict[str, Mapping] = {}
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            failures.append(f"{file} reform {position} is not an object.")
            continue
        reform_id = row.get("id")
        if not isinstance(reform_id, str):
            failures.append(
                f"{file} reform {position}'s id {reform_id!r} is not a string."
            )
            continue
        if reform_id in by_id:
            failures.append(f"{file} lists reform {reform_id!r} more than once.")
            continue
        by_id[reform_id] = row
    known = {spec.id for spec in configured}
    unconfigured = sorted(
        repr(reform_id) for reform_id in by_id if reform_id not in known
    )
    if unconfigured:
        failures.append(
            f"{file} lists reforms the configuration does not: "
            f"{', '.join(unconfigured)}."
        )
    for spec in configured:
        row = by_id.get(spec.id)
        if row is None:
            failures.append(f"{file} is missing the configured reform {spec.id}.")
            continue
        if not _finite_number(_nested(row, "microcosm", "budget_effect")):
            failures.append(
                f"{file} reform {spec.id} has no finite simulated budget effect."
            )
        score = _nested(row, "jct", "score")
        if not _finite_number(score):
            failures.append(f"{file} reform {spec.id} has no finite official figure.")
        elif float(score) != spec.official_score:  # type: ignore[arg-type]
            failures.append(
                f"{file} reform {spec.id}'s official figure {score!r} is not the "
                f"configured {spec.official_score!r}."
            )
    return failures


def write_uk_reform_validation(payload: Mapping[str, Any], path: Path) -> Path:
    """Write ``payload`` to ``path`` whole or not at all.

    A non-finite number is refused before anything is written: JSON has no
    such value, and the collector refuses one.
    """

    text = json.dumps(payload, indent=1, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


# --------------------------------------------------------------------------- #
# The engine                                                                  #
# --------------------------------------------------------------------------- #


def uk_reform_parameter_values(
    spec: UKReformSpec, parameters: Any
) -> dict[str, dict[str, float]]:
    """Each changed parameter's value for the scored year, by parameter path:
    its current-law value at the year's start plus the configured change,
    held for the whole year (policyengine-core's reform dictionary)."""

    year = spec.period
    return {
        path: {
            f"{year}-01-01.{year}-12-31": float(
                parameters.get_child(path)(f"{year}-01-01")
            )
            + change
        }
        for path, change in spec.parameter_changes
    }


def uk_reform(spec: UKReformSpec, parameters: Any) -> Any:
    """The policyengine-core reform that makes ``spec``'s changes to current
    law (``parameters``, a current-law tax-benefit system's)."""

    from policyengine_core.reforms import Reform

    return Reform.from_dict(
        uk_reform_parameter_values(spec, parameters), country_id="uk"
    )


def uk_reformed_copy(simulation: Any, spec: UKReformSpec, parameters: Any) -> Any:
    """A copy of the built current-law ``simulation`` under ``spec``'s reform.

    The copy has its own tax-benefit system, so ``simulation`` keeps current
    law; the reform is applied to the copy's parameters, and every value the
    copy carried over from ``simulation``'s calculations is dropped, so it
    calculates afresh under the reform. ``parameters`` are current law's.
    """

    reformed = simulation.clone()
    reformed.apply_reform(uk_reform(spec, parameters))
    reformed.drop_computed_arrays()
    return reformed


def uk_reform_validation_simulator(
    dataset: Path, *, specs: Sequence[UKReformSpec] | None = None
) -> UKReformSimulate:
    """Simulate ``dataset`` in the pinned policyengine-uk, as users load it.

    The first call builds one current-law simulation of the file, where
    policyengine-uk runs its whole rebalancing loop, as a release is scored.
    Under current law a call reads the weighted totals of every configured
    measure for the scored year; under a reform it reads the reform's own
    measure from a copy of that simulation under the reform
    (:func:`uk_reformed_copy`), then deletes the copy and collects before
    returning.

    Memory and time: the file is loaded once. policyengine-uk 2.180.0 keeps
    a full copy of the file's arrays in a current-law simulation, so while a
    reform is scored the current-law simulation, that copy and the reformed
    copy are held. A simulation built with the reform would load the file
    twice more for each reform; the engine tests hold the copy's totals
    equal to that simulation's.
    """

    from policyengine_uk import CountryTaxBenefitSystem, Microsimulation

    from microcosm.build.uk_runtime.hmrc_uprating import (
        assert_installed_engine_is_pinned,
    )
    from microcosm.frame.adapters.policyengine_uk import uk_whole_rebalancing_years

    assert_installed_engine_is_pinned()
    configured = load_uk_reform_specs() if specs is None else tuple(specs)
    measures = sorted({spec.measure for spec in configured})
    current_law = CountryTaxBenefitSystem().parameters
    built: list[Any] = []

    def current_law_simulation() -> Any:
        if not built:
            with uk_whole_rebalancing_years():
                built.append(Microsimulation(dataset=str(dataset)))
        return built[0]

    def total(simulation: Any, measure: str) -> float:
        return float(simulation.calculate(measure, UK_REFORM_VALIDATION_PERIOD).sum())

    def simulate(spec: UKReformSpec | None) -> dict[str, float]:
        simulation = current_law_simulation()
        if spec is None:
            return {measure: total(simulation, measure) for measure in measures}
        reformed = uk_reformed_copy(simulation, spec, current_law)
        try:
            return {spec.measure: total(reformed, spec.measure)}
        finally:
            # Not released: clone() gives the copy the current-law
            # simulation's baseline, which the next reform still reads.
            del reformed
            collect_pass_garbage()

    return simulate
