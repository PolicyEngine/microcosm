"""Age each pooled FRS year's money to the anchor year (microcosm#1765).

A pool of FRS survey years holds each year's money in that year's prices and
rates. Stage ``frs_year_aging`` runs after the last FRS stage that reads a
year's own rules and before the geographic clones, and moves every record of
an older year to the anchor's survey year, record by record, with the shared
ager (:func:`microcosm.calibrate.record_aging.age_records`). Each money column
is multiplied by its series' level at 1 January of the anchor's survey year
over its level at 1 January of the record's own survey year: policyengine-uk
keys a tax-year rate at 1 January of the year it opens, and the SPI rebase
reads its indices on the same dates.

The UK declares which series each column follows, per entity, and which
columns never age (``uk/frs_record_aging.json``): private income follows the
OBR series policyengine-uk projects it with; each benefit follows its own
uprating (the September CPI uprating, the triple lock, Universal Credit's
standard allowance, or a rate frozen over the pinned years); rent follows
social or private rents by tenure, and water by nation. Every column the FRS
stages write before the ager is either mapped or exempt, so no money column
is left unaged by accident. The series' levels are policyengine-uk
parameters, pinned per survey year in ``uk/frs_record_aging_engine_pins.json``
by ``tools/pin_uk_uprating_engine_values.py``, so the stage reads no engine.

A frame of one FRS year is returned unchanged, and its evidence says no
record was aged, so a one-year build's values do not move. The evidence of a
pooled frame gives each table's column series and each (series, year) factor,
and no row count.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cache
from importlib.resources import files
from types import MappingProxyType
from typing import Any

import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.frs_pool import UKFRSPool, frs_row_years, uk_frs_pool
from microcosm.build.uk_runtime.frs_release import load_uk_frs_releases
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.calibrate.record_aging import (
    KeyedSeries,
    RecordAgingDeclaration,
    age_records,
)
from microcosm.calibrate.static_aging import SeriesProjection
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

__all__ = [
    "FRS_YEAR_AGING_OPERATION_KIND",
    "FRS_YEAR_AGING_STAGE",
    "UK_FRS_AGING_ENTITIES",
    "UK_FRS_AGING_PINS_RESOURCE",
    "UK_FRS_AGING_RESOURCE",
    "UKFRSYearAgingStageTransform",
    "age_frs_frame",
    "assert_frs_year_aging_stage_parameters",
    "check_uk_frs_aging",
    "frs_year_aging_operation_parameters",
    "uk_frs_aging_columns",
    "uk_frs_aging_declaration",
    "uk_frs_aging_document",
    "uk_frs_aging_parameters",
    "uk_frs_aging_pin_instants",
    "uk_frs_aging_pins",
    "uk_frs_aging_series",
    "uk_frs_aging_series_faults",
]

_UK_PACKAGE = "microcosm.build.uk"
FRS_YEAR_AGING_STAGE = "frs_year_aging"
FRS_YEAR_AGING_OPERATION_KIND = "age_records_to_anchor"
UK_FRS_AGING_RESOURCE = "frs_record_aging.json"
UK_FRS_AGING_PINS_RESOURCE = "frs_record_aging_engine_pins.json"
UK_FRS_AGING_PINS_TOOL = "tools/pin_uk_uprating_engine_values.py"
#: The tables the ager ages, each with the id its rows' years are read from.
UK_FRS_AGING_ENTITIES: Mapping[str, str] = MappingProxyType(
    {"person": "person_id", "benunit": "benunit_id", "household": "household_id"}
)
_DOCUMENT_KEYS = frozenset(
    {"version", "stage", "basis", "pins", "series", "columns", "exempt"}
)
_SERIES_KEYS = frozenset({"parameter", "published", "frozen", "follows"})
_PUBLISHED_KEYS = frozenset({"levels", "source", "url"})


def _resource_text(name: str) -> str:
    return files(_UK_PACKAGE).joinpath(name).read_text(encoding="utf-8")


@cache
def uk_frs_aging_document() -> Mapping[str, Any]:
    """The UK's record aging declaration (:data:`UK_FRS_AGING_RESOURCE`)."""

    document = json.loads(_resource_text(UK_FRS_AGING_RESOURCE))
    if not isinstance(document, Mapping) or set(document) != _DOCUMENT_KEYS:
        raise ValueError(
            f"{UK_FRS_AGING_RESOURCE} must carry exactly {sorted(_DOCUMENT_KEYS)}."
        )
    if document["version"] != 1 or document["stage"] != FRS_YEAR_AGING_STAGE:
        raise ValueError(
            f"{UK_FRS_AGING_RESOURCE} must be version 1 of stage "
            f"{FRS_YEAR_AGING_STAGE!r}."
        )
    if document["pins"] != UK_FRS_AGING_PINS_RESOURCE:
        raise ValueError(
            f"{UK_FRS_AGING_RESOURCE} must name its pins "
            f"{UK_FRS_AGING_PINS_RESOURCE!r}."
        )
    for name, series in document["series"].items():
        if not isinstance(series, Mapping) or not set(series) <= _SERIES_KEYS:
            raise ValueError(
                f"{UK_FRS_AGING_RESOURCE} series {name!r} may carry only "
                f"{sorted(_SERIES_KEYS)}."
            )
        sources = [key for key in ("parameter", "published") if key in series]
        if len(sources) > 1:
            raise ValueError(
                f"{UK_FRS_AGING_RESOURCE} series {name!r} names both an engine "
                "parameter and published levels; declare one."
            )
        if not sources and series.get("frozen") is not True:
            raise ValueError(
                f"{UK_FRS_AGING_RESOURCE} series {name!r} names no engine "
                "parameter or published levels, so it must be declared frozen."
            )
        published = series.get("published")
        if published is not None and (
            not isinstance(published, Mapping) or set(published) != _PUBLISHED_KEYS
        ):
            raise ValueError(
                f"{UK_FRS_AGING_RESOURCE} series {name!r}: published levels "
                f"carry exactly {sorted(_PUBLISHED_KEYS)}."
            )
    for key in ("columns", "exempt"):
        if tuple(document[key]) != tuple(UK_FRS_AGING_ENTITIES):
            raise ValueError(
                f"{UK_FRS_AGING_RESOURCE} {key} must be keyed by "
                f"{list(UK_FRS_AGING_ENTITIES)}, in that order."
            )
    return document


def uk_frs_aging_parameters() -> tuple[str, ...]:
    """The engine parameters the declared series read, in series order."""

    parameters: list[str] = []
    for series in uk_frs_aging_document()["series"].values():
        parameter = series.get("parameter")
        if parameter is not None and parameter not in parameters:
            parameters.append(str(parameter))
    return tuple(parameters)


def uk_frs_aging_pin_instants() -> tuple[str, ...]:
    """1 January of each pinned FRS vintage's survey year, oldest first."""

    years = sorted({release.survey_year for release in load_uk_frs_releases().values()})
    return tuple(f"{year}-01-01" for year in years)


@cache
def uk_frs_aging_pins() -> Mapping[str, Any]:
    """The pinned engine levels (:data:`UK_FRS_AGING_PINS_RESOURCE`), read once."""

    pins = json.loads(_resource_text(UK_FRS_AGING_PINS_RESOURCE))
    engine = pins.get("engine") or {}
    if (
        pins.get("schema_version") != 1
        or engine.get("package") != "policyengine-uk"
        or not str(engine.get("version") or "").strip()
        or pins.get("declaration") != UK_FRS_AGING_RESOURCE
        or tuple(pins.get("instants") or ()) != uk_frs_aging_pin_instants()
        or tuple(pins.get("values") or ()) != uk_frs_aging_parameters()
    ):
        raise ValueError(
            f"{UK_FRS_AGING_PINS_RESOURCE} does not carry schema 1 policyengine-uk "
            f"pins of {UK_FRS_AGING_RESOURCE}'s parameters at "
            f"{list(uk_frs_aging_pin_instants())}; re-run {UK_FRS_AGING_PINS_TOOL} "
            "with the uk extra installed."
        )
    for parameter, by_instant in pins["values"].items():
        if tuple(by_instant) != uk_frs_aging_pin_instants():
            raise ValueError(
                f"{UK_FRS_AGING_PINS_RESOURCE} pins {parameter!r} at "
                f"{list(by_instant)}, not at the pinned FRS survey years."
            )
    return pins


@cache
def uk_frs_aging_series() -> SeriesProjection:
    """Each declared series' level at each pinned FRS survey year.

    An engine series reads its pinned levels; a published series, the
    official levels the declaration gives with their source; a frozen series
    with neither is 1 in every year, so its factor is 1.
    """

    return _series_from_pins(uk_frs_aging_pins())


def _series_from_pins(pins: Mapping[str, Any]) -> SeriesProjection:
    instants = uk_frs_aging_pin_instants()
    years = tuple(int(instant[:4]) for instant in instants)
    indices: dict[str, dict[int, float]] = {}
    for name, series in uk_frs_aging_document()["series"].items():
        parameter = series.get("parameter")
        if "published" in series:
            levels = series["published"]["levels"]
            missing = [year for year in years if str(year) not in levels]
            if missing:
                raise ValueError(
                    f"{UK_FRS_AGING_RESOURCE} series {name!r} publishes no level "
                    f"for survey year(s) {missing}."
                )
            indices[str(name)] = {year: float(levels[str(year)]) for year in years}
            continue
        if parameter is None:
            indices[str(name)] = dict.fromkeys(years, 1.0)
            continue
        by_instant = pins["values"][parameter]
        indices[str(name)] = {
            year: float(by_instant[instant])
            for year, instant in zip(years, instants, strict=True)
        }
    return SeriesProjection(
        indices=indices,
        source=(
            f"policyengine-uk {pins['engine']['version']} parameters at 1 January "
            f"of each FRS survey year ({UK_FRS_AGING_PINS_RESOURCE})"
        ),
    )


def uk_frs_aging_series_faults(
    pins: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Each declared series whose pinned levels contradict its declaration.

    A frozen series must hold one level in every pinned year. Any other series
    must move between each pair of adjacent pinned years: a flat step is a
    placeholder the engine carries before its data begin (its OBR council tax
    indices are flat before 2024), which would leave a record unaged. The pin
    tool refuses to write such pins (``pins``, before they are written), and
    a test holds the committed ones; a build never runs this check.
    """

    faults: list[str] = []
    series = uk_frs_aging_series() if pins is None else _series_from_pins(pins)
    for name, declared in uk_frs_aging_document()["series"].items():
        levels = [level for _, level in sorted(series.indices[str(name)].items())]
        steps = list(zip(levels, levels[1:], strict=False))
        if declared.get("frozen") is True:
            if len(set(levels)) != 1:
                faults.append(f"{name}: declared frozen, but its levels move.")
        elif any(after == before for before, after in steps):
            faults.append(
                f"{name}: its level is flat between two pinned FRS survey years, "
                "so it cannot age a record; declare another series."
            )
    return tuple(faults)


def _column_rule(rule: object) -> str | KeyedSeries:
    if isinstance(rule, str):
        return rule
    if isinstance(rule, Mapping) and set(rule) == {"key_column", "series_by_key"}:
        return KeyedSeries(
            key_column=str(rule["key_column"]),
            series_by_key={
                str(key): str(name) for key, name in rule["series_by_key"].items()
            },
        )
    raise ValueError(
        f"{UK_FRS_AGING_RESOURCE}: a column follows a series name or "
        f"{{key_column, series_by_key}}, not {rule!r}."
    )


def uk_frs_aging_columns(entity: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """One table's aged columns and its exempt columns, as declared."""

    document = uk_frs_aging_document()
    return (
        tuple(str(column) for column in document["columns"][entity]),
        tuple(str(column) for column in document["exempt"][entity]),
    )


@cache
def uk_frs_aging_declaration(entity: str) -> RecordAgingDeclaration:
    """The shared ager's declaration for one table (``person``, ``benunit``,
    ``household``)."""

    if entity not in UK_FRS_AGING_ENTITIES:
        raise ValueError(
            f"The FRS ager ages {list(UK_FRS_AGING_ENTITIES)}, not {entity!r}."
        )
    document = uk_frs_aging_document()
    return RecordAgingDeclaration(
        series=uk_frs_aging_series(),
        column_series={
            str(column): _column_rule(rule)
            for column, rule in document["columns"][entity].items()
        },
        exempt=frozenset(str(column) for column in document["exempt"][entity]),
    )


#: The column each table that is not the household's reaches its household
#: by, to read a key its own rows lack.
_HOUSEHOLD_LINKS: Mapping[str, str] = MappingProxyType(
    {"person": "person_household_id"}
)


@fragmentation_warnings_silenced()
def _lend_household_keys(
    entity: str,
    table: pd.DataFrame,
    household: pd.DataFrame,
    declaration: RecordAgingDeclaration,
) -> tuple[pd.DataFrame, RecordAgingDeclaration, tuple[str, ...]]:
    """``table`` with each key column its keyed series read and it lacks,
    read off its household, and ``declaration`` with those columns exempt.

    The caller drops the lent columns after aging, so the frame is as it was.
    A person's reported council tax benefit so follows its household's nation,
    as the household's rebate of the same reduction does (the review of
    #1838).
    """

    link = _HOUSEHOLD_LINKS.get(entity)
    lent = tuple(
        sorted(
            {
                rule.key_column
                for rule in declaration.column_series.values()
                if isinstance(rule, KeyedSeries)
                and rule.key_column not in table.columns
            }
        )
    )
    if not lent:
        return table, declaration, ()
    unreachable = [column for column in lent if column not in household.columns]
    if link is None or unreachable:
        raise ValueError(
            f"The {entity} table lacks the key column(s) {list(lent)} its keyed "
            "series read, and cannot read them off its household."
        )
    by_household = household.set_index("household_id")[list(lent)]
    keyed = copy_for_pandas_writes(table)
    for column in lent:
        keyed[column] = by_household[column].reindex(table[link].to_numpy()).to_numpy()
    exempt = declaration.exempt | frozenset(lent)
    return keyed, replace(declaration, exempt=exempt), lent


def check_uk_frs_aging(pool: UKFRSPool) -> None:
    """Load what the ager reads for ``pool`` before any stage runs
    (microcosm#1765): each table's declaration, which loads the declaration
    and checks the pinned engine levels against the pinned FRS years, and each
    pooled year's 1 January among the pinned instants. These are the ager's
    own refusals, raised at preparation instead of after the FRS stages. A
    one-year pool reads neither, as its ager does not."""

    if pool.is_single_year:
        return
    for entity in UK_FRS_AGING_ENTITIES:
        uk_frs_aging_declaration(entity)
    pinned = set(uk_frs_aging_pin_instants())
    missing = sorted(
        f"{pool.survey_year(vintage)}-01-01"
        for vintage in pool.vintages
        if f"{pool.survey_year(vintage)}-01-01" not in pinned
    )
    if missing:
        raise ValueError(
            f"{UK_FRS_AGING_PINS_RESOURCE} pins no level at {missing}, the "
            f"pooled FRS years' 1 January; re-run {UK_FRS_AGING_PINS_TOOL}."
        )


def age_frs_frame(frame: Frame, pool: UKFRSPool) -> tuple[Frame, dict[str, Any]]:
    """Age every older FRS year's records to the anchor's survey year.

    Each table's rows read their survey year off their id's vintage digits
    (:func:`frs_pool.frs_row_years`). A one-year pool returns ``frame`` itself.
    Weights, their kind, the time period and the mass log are carried
    unchanged.
    """

    years = {vintage: pool.survey_year(vintage) for vintage in pool.vintages}
    evidence: dict[str, Any] = {
        "stage": FRS_YEAR_AGING_STAGE,
        "frs_years": years,
        "to_year": pool.anchor_year,
        "declaration": UK_FRS_AGING_RESOURCE,
        "pins": UK_FRS_AGING_PINS_RESOURCE,
    }
    if pool.is_single_year:
        return frame, {
            **evidence,
            "aged": False,
            "reason": "One FRS year: every record is in the anchor's year.",
        }
    tables = {}
    receipts = {}
    household = frame.table("household")
    for entity, id_column in UK_FRS_AGING_ENTITIES.items():
        table, declaration, lent = _lend_household_keys(
            entity, frame.table(entity), household, uk_frs_aging_declaration(entity)
        )
        aged, receipt = age_records(
            table,
            years=frs_row_years(table[id_column].to_numpy(), pool),
            to_year=pool.anchor_year,
            declaration=declaration,
        )
        tables[entity] = aged.drop(columns=list(lent)) if lent else aged
        receipts[entity] = receipt.as_dict()
    aged_frame = uk_national_frame(
        person=tables["person"],
        benunit=tables["benunit"],
        household=tables["household"],
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    validate_uk_national_frame(aged_frame)
    return aged_frame, {
        **evidence,
        "aged": True,
        "engine": str(uk_frs_aging_pins()["engine"]["version"]),
        "tables": receipts,
    }


def frs_year_aging_operation_parameters() -> dict[str, Any]:
    """The ``age_records_to_anchor`` parameters the runtime implements."""

    return {
        "kind": FRS_YEAR_AGING_OPERATION_KIND,
        "declaration": UK_FRS_AGING_RESOURCE,
        "pins": UK_FRS_AGING_PINS_RESOURCE,
        "entities": dict(UK_FRS_AGING_ENTITIES),
        "row_year": "each row's FRS survey year, read off the vintage field of its id",
        "to_year": "the anchor vintage's survey year",
        "instant": "1 January of each survey year",
        "single_year": "a frame of one FRS year is returned unchanged",
    }


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_plain(item) for item in value]
    return value


def assert_frs_year_aging_stage_parameters(stage: SourceStageSpec) -> None:
    """Closed-world drift assert: the manifest declares exactly this stage."""

    if stage.stage != FRS_YEAR_AGING_STAGE:
        raise ValueError(f"The FRS year ager received stage {stage.stage!r}.")
    operations = list(stage.operations)
    kinds = [operation.kind for operation in operations]
    if kinds != [FRS_YEAR_AGING_OPERATION_KIND]:
        raise ValueError(
            f"{FRS_YEAR_AGING_STAGE} must declare {FRS_YEAR_AGING_OPERATION_KIND} "
            f"alone, got {kinds}."
        )
    declared = {"kind": operations[0].kind, **dict(operations[0].parameters)}
    expected = frs_year_aging_operation_parameters()
    for key, value in expected.items():
        if _plain(declared.get(key)) != _plain(value):
            raise ValueError(
                f"{FRS_YEAR_AGING_STAGE} stage parameter drift: {key!r} declares "
                f"{declared.get(key)!r} but the runtime implements {value!r}."
            )
    extra = set(declared) - set(expected) - {"reason"}
    if extra:
        raise ValueError(
            f"{FRS_YEAR_AGING_STAGE} declares parameter(s) {sorted(extra)} that "
            "the runtime does not implement."
        )
    if tuple(stage.outputs):
        raise ValueError(
            f"{FRS_YEAR_AGING_STAGE} writes no new column, but the manifest "
            f"declares outputs {list(stage.outputs)}."
        )


class UKFRSYearAgingStageTransform:
    """Stage ``frs_year_aging``: ages a pooled frame's older years in place."""

    def __init__(
        self, *, stage: SourceStageSpec, pool: UKFRSPool | None = None
    ) -> None:
        self.stage = stage
        self.pool = uk_frs_pool() if pool is None else pool
        self._evidence: dict[str, Any] | None = None

    def __call__(self, frame: Frame) -> Frame:
        assert_frs_year_aging_stage_parameters(self.stage)
        aged, evidence = age_frs_frame(frame, self.pool)
        self._evidence = evidence
        return aged

    def checkpoint_metadata(self) -> dict[str, object]:
        if self._evidence is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": dict(self._evidence)}
