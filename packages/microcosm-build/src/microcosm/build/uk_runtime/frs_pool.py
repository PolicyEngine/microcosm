"""Several Family Resources Survey years pooled as one UK sample (microcosm#1765).

The UK's declaration for the shared pool core
(:mod:`microcosm.build.source_pool`):

- **Years.** A pool is a set of pinned FRS vintages (``uk/frs_release.json``)
  that includes the anchor, the vintage whose money every record is aged to.
  The default pool is the anchor alone, so a build that names no years reads
  the one FRS year it read before.
- **Ids.** Each year's raw ids (``household_id`` the SERNUM, ``benunit_id``
  SERNUM x 100 + b, ``person_id`` SERNUM x 1000 + p) are kept for the anchor
  and minted in the copy-id table's ``vintage`` field for every older year, at
  ordinal ``anchor survey year - survey year``
  (:data:`UK_FRS_POOL_ID_RULE`). A SERNUM that two years share gives two
  households, and every later copy keeps the digits, so a row's year can be
  read off any of its ids at any stage (:func:`frs_row_years`): no column is
  added, and a one-year frame is the frame it was.
- **Weights.** Each year's ``GROSS4`` grosses to its own year's population.
  The pool holds the anchor year's population: each year takes an equal
  share of the anchor's weighted persons (:func:`frs_year_scales`), so a
  one-year pool's scale is exactly 1.0.

Every refusal names vintages, years, flags and declared constants only, never
an id, a weight or another value of a record.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.build.source_pool import (
    PooledYear,
    PoolIdRule,
    anchor_total,
    newest_years,
    require_unique_years,
    resolve_shares,
    year_scale,
)
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.frs_release import (
    UKFRSRelease,
    load_uk_frs_releases,
    uk_frs_anchor_vintage,
)
from microcosm.frame import Frame, MassChange, MassChangeRecord, Weights

__all__ = [
    "FRS_POOL_LABEL",
    "FRS_POOL_MASS_CHANGE_REASON",
    "FRS_YEARS_EVIDENCE",
    "UKFRSPool",
    "UK_FRS_POOL_ID_FIELD",
    "UK_FRS_POOL_ID_RULE",
    "UKFRSPooledSpineTransform",
    "UKFRSPooledStageTransform",
    "UKFRSPooledYearRuleTransform",
    "by_frs_year",
    "concat_frs_years",
    "frame_frs_years",
    "frs_row_years",
    "frs_year_scales",
    "frs_weighted_persons",
    "mint_frs_frame_ids",
    "mint_frs_pool_ids",
    "newest_pinned_frs_vintages",
    "parse_frs_years",
    "raw_dirs_by_vintage",
    "scale_pooled_frs_weights",
    "split_frame_by_frs_year",
    "uk_frs_pool",
]

#: How the pool names its source in a refusal.
FRS_POOL_LABEL = "FRS"
#: The copy-id field the pooled years' ids are minted in.
UK_FRS_POOL_ID_FIELD = "vintage"
#: Older years' ids are minted in the vintage field at ordinal
#: ``anchor survey year - survey year``; the anchor's ids are kept.
UK_FRS_POOL_ID_RULE = PoolIdRule.field(
    lambda ids, ordinal: copy_id_table.mint(ids, UK_FRS_POOL_ID_FIELD, ordinal),
    copy_id_table.ordinal_bound(UK_FRS_POOL_ID_FIELD),
)
#: Where a pooled stage's evidence keeps each year's own evidence, by the
#: year's vintage. The spine gates read each year's receipt there
#: (``stage_health.FRS_YEAR_RECEIPTS``, which writes the key out).
FRS_YEARS_EVIDENCE = "frs_years"
#: The reason of the pooled weights' mass record: it names no year or count.
FRS_POOL_MASS_CHANGE_REASON = (
    "Pooled FRS survey years are scaled so that each holds an equal share of "
    "the anchor year's weighted persons (microcosm#1765)."
)
#: The id columns a pooled year's ids are minted on, by entity.
_ID_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "person": ("person_id", "person_household_id", "person_benunit_id"),
        "benunit": ("benunit_id",),
        "household": ("household_id",),
    }
)


@dataclass(frozen=True)
class UKFRSPool:
    """The FRS vintages a build pools, oldest first, and their anchor."""

    vintages: tuple[str, ...]
    anchor: str

    def __post_init__(self) -> None:
        releases = load_uk_frs_releases()
        unknown = [vintage for vintage in self.vintages if vintage not in releases]
        if unknown:
            raise ValueError(
                f"FRS vintages {unknown} are not pinned; pinned vintages are "
                f"{sorted(releases)}."
            )
        if len(set(self.vintages)) != len(self.vintages):
            raise ValueError("An FRS pool names each vintage once.")
        if self.anchor not in self.vintages:
            raise ValueError(
                f"An FRS pool must include its anchor vintage {self.anchor!r}."
            )
        ordered = tuple(sorted(self.vintages, key=lambda v: releases[v].survey_year))
        object.__setattr__(self, "vintages", ordered)
        for vintage in ordered:
            UK_FRS_POOL_ID_RULE.ordinal(
                releases[vintage].survey_year,
                anchor_year=releases[self.anchor].survey_year,
            )

    @property
    def releases(self) -> Mapping[str, UKFRSRelease]:
        releases = load_uk_frs_releases()
        return MappingProxyType(
            {vintage: releases[vintage] for vintage in self.vintages}
        )

    @property
    def anchor_year(self) -> int:
        """The anchor vintage's survey year."""

        return load_uk_frs_releases()[self.anchor].survey_year

    @property
    def is_single_year(self) -> bool:
        return len(self.vintages) == 1

    def survey_year(self, vintage: str) -> int:
        return self.releases[vintage].survey_year

    def ordinal(self, vintage: str) -> int:
        """The vintage's ordinal in the ids' vintage field: 0 for the anchor."""

        return UK_FRS_POOL_ID_RULE.ordinal(
            self.survey_year(vintage), anchor_year=self.anchor_year
        )

    def vintage_of_survey_year(self, year: int) -> str:
        for vintage in self.vintages:
            if self.survey_year(vintage) == int(year):
                return vintage
        raise ValueError(f"The FRS pool holds no survey year {year}.")


def uk_frs_pool(vintages: Iterable[str] | None = None) -> UKFRSPool:
    """The pool of ``vintages`` on the registry's anchor; the anchor alone
    by default."""

    anchor = uk_frs_anchor_vintage()
    chosen = (anchor,) if vintages is None else tuple(vintages)
    return UKFRSPool(vintages=chosen, anchor=anchor)


def newest_pinned_frs_vintages(size: int) -> tuple[str, ...]:
    """The ``size`` newest pinned vintages, oldest first."""

    releases = load_uk_frs_releases()
    by_year = {release.survey_year: vintage for vintage, release in releases.items()}
    years = newest_years(by_year, size, unit="FRS survey year")
    return tuple(by_year[year] for year in years)


def parse_frs_years(values: Sequence[str]) -> tuple[str, ...]:
    """Vintages from ``--frs-years`` values, each a vintage (``2022_23``) or
    a survey year (``2022``); a repeated or unpinned year is refused."""

    releases = load_uk_frs_releases()
    by_year = {
        str(release.survey_year): vintage for vintage, release in releases.items()
    }
    vintages: list[str] = []
    for value in values:
        text = str(value).strip()
        vintage = text if text in releases else by_year.get(text)
        if vintage is None:
            raise ValueError(
                f"--frs-years: {text!r} is not a pinned FRS vintage or survey "
                f"year; pinned vintages are {sorted(releases)}."
            )
        vintages.append(vintage)
    require_unique_years(
        [releases[vintage].survey_year for vintage in vintages],
        label="--frs-years",
    )
    return tuple(vintages)


def mint_frs_pool_ids(
    tables: Mapping[str, object], *, pool: UKFRSPool, vintage: str
) -> dict[str, object]:
    """One year's tables with every id minted at the year's ordinal.

    ``tables`` maps an entity (person, benunit or household) to a table whose
    id and membership columns hold the year's raw ids, after
    :func:`~microcosm.build.uk_runtime.frs_spine.normalize_ids`. The anchor's
    tables come back unchanged; another year's take their ordinal in the
    ``vintage`` field on every id column they carry.
    """

    ordinal = pool.ordinal(vintage)
    if ordinal == 0:
        return dict(tables)
    minted: dict[str, object] = {}
    for entity, table in tables.items():
        copy = table.copy()  # type: ignore[attr-defined]
        for column in _ID_COLUMNS.get(entity, ()):
            if column in copy.columns:
                copy[column] = UK_FRS_POOL_ID_RULE.pooled_ids(
                    copy[column].to_numpy(dtype=np.int64),
                    year=pool.survey_year(vintage),
                    anchor_year=pool.anchor_year,
                )
        minted[entity] = copy
    return minted


def frs_row_years(ids: object, pool: UKFRSPool) -> np.ndarray:
    """Each row's survey year, read off its id's ``vintage`` digits.

    Any id of a row works (person, benefit unit or household, raw or a copy's),
    since every copy keeps the digits. A one-year pool gives every row the
    anchor's survey year. An ordinal the pool does not hold is refused by
    count.
    """

    ordinals = copy_id_table.ordinal(ids, UK_FRS_POOL_ID_FIELD)
    held = {pool.ordinal(vintage) for vintage in pool.vintages}
    stray = int((~np.isin(ordinals, sorted(held))).sum())
    if stray:
        raise ValueError(
            f"{stray} rows carry a vintage ordinal the FRS pool "
            f"{list(pool.vintages)} does not hold."
        )
    return (pool.anchor_year - ordinals).astype(np.int64)


def frs_year_scales(
    pool: UKFRSPool,
    raw_totals: Mapping[str, float],
    *,
    shares: Mapping[str, float] | None = None,
) -> dict[str, PooledYear]:
    """Each pooled year's weight scale, so the pool holds the anchor's total.

    ``raw_totals`` gives each vintage's own weighted total (weighted persons,
    microcosm#1765 decision 2) before scaling. Shares are equal unless every
    vintage declares one. The anchor year's total is the pool's.
    """

    vintages = list(pool.vintages)
    missing = [vintage for vintage in vintages if vintage not in raw_totals]
    if missing:
        raise ValueError(f"The FRS pool lacks raw totals for {missing}.")
    years = [pool.survey_year(vintage) for vintage in vintages]
    totals = [float(raw_totals[vintage]) for vintage in vintages]
    declared = [None if shares is None else shares.get(v) for v in vintages]
    resolved = resolve_shares(declared, label=FRS_POOL_LABEL)
    target = anchor_total(years, totals, pool.anchor_year, label=FRS_POOL_LABEL)
    scales: dict[str, PooledYear] = {}
    for vintage, year, total, share in zip(
        vintages, years, totals, resolved, strict=True
    ):
        scale = year_scale(target, share, total)
        scales[vintage] = PooledYear(
            year=year,
            share=share,
            scale=scale,
            raw_total=total,
            pooled_total=total * scale,
        )
    return scales


def raw_dirs_by_vintage(
    plain: Path | None, pairs: Sequence[tuple[str, Path]], pool: UKFRSPool
) -> dict[str, Path]:
    """Each pooled vintage's raw tab directory.

    ``pairs`` come from ``--frs-raw-dir VINTAGE=PATH``; a ``plain`` path is
    the anchor's. Every pooled vintage needs exactly one directory, and no
    other vintage may have one.
    """

    dirs: dict[str, Path] = {}
    if plain is not None:
        dirs[pool.anchor] = Path(plain)
    for name, path in pairs:
        vintage = parse_frs_years([name])[0]
        if vintage in dirs:
            raise ValueError(f"--frs-raw-dir names FRS vintage {vintage} twice.")
        dirs[vintage] = Path(path)
    missing = [vintage for vintage in pool.vintages if vintage not in dirs]
    extra = sorted(set(dirs) - set(pool.vintages))
    if missing or extra:
        raise ValueError(
            "--frs-raw-dir must give one directory per pooled FRS vintage "
            f"{list(pool.vintages)}; missing {missing}, not pooled {extra}."
        )
    return {vintage: dirs[vintage] for vintage in pool.vintages}


def mint_frs_frame_ids(frame: Frame, *, pool: UKFRSPool, vintage: str) -> Frame:
    """``frame`` with every id minted at ``vintage``'s ordinal; unchanged for
    the anchor. Rows keep their order, so the weights and strata still align."""

    if pool.ordinal(vintage) == 0:
        return frame
    tables = mint_frs_pool_ids(
        {entity: frame.table(entity) for entity in frame.entities},
        pool=pool,
        vintage=vintage,
    )
    return Frame(
        tables,  # type: ignore[arg-type]
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def frame_frs_years(frame: Frame, pool: UKFRSPool) -> np.ndarray:
    """Each person's survey year, read off the person ids."""

    return frs_row_years(frame.table("person")["person_id"].to_numpy(), pool)


def split_frame_by_frs_year(frame: Frame, pool: UKFRSPool) -> dict[str, Frame]:
    """The frame's persons of each pooled vintage, with the groups they
    reference, anchor first; a vintage with no rows is left out."""

    years = frame_frs_years(frame, pool)
    parts: dict[str, Frame] = {}
    for vintage in sorted(pool.vintages, key=pool.ordinal):
        mask = years == pool.survey_year(vintage)
        if mask.any():
            parts[vintage] = frame.select(mask)
    return parts


def concat_frs_years(frames: Mapping[str, Frame], pool: UKFRSPool) -> Frame:
    """One frame from each vintage's frame, in ordinal order (anchor first),
    which is the order of their ids."""

    ordered = [frames[vintage] for vintage in sorted(frames, key=pool.ordinal)]
    if not ordered:
        raise ValueError("An FRS pool needs at least one year's frame.")
    result = ordered[0]
    for frame in ordered[1:]:
        result = result.concat(frame)
    return result


def _with_mass_log(frame: Frame, mass_log: tuple[MassChangeRecord, ...]) -> Frame:
    """``frame`` with ``mass_log`` in place of its own. The new frame takes
    over ``frame``'s tables, so ``frame`` must not be used afterwards."""

    return Frame.adopt(
        {entity: frame.table(entity) for entity in frame.entities},
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=tuple(mass_log),
        metadata=frame.metadata,
    )


def by_frs_year(
    frame: Frame, pool: UKFRSPool, run: Callable[[Frame, str], Frame]
) -> Frame:
    """Run ``run(frame_of_year, vintage)`` on each pooled year's rows and
    join the results. A one-year pool runs it once on the whole frame, so a
    one-year build takes exactly the path it took before pooling.

    The pooled frame's mass log describes the whole pool: its last household
    record is the pool's scaling, whose total is every year's. So each year's
    rows run with an empty log, which no year's weights can disagree with; a
    per-year stage that changes weights is refused, since the pool's scaling
    holds each year's mass; and the joined frame takes ``frame``'s log back
    (microcosm#1765). Joining the parts' logs instead would repeat the pool's
    log once per year at every per-year stage.
    """

    if pool.is_single_year:
        return run(frame, pool.anchor)
    results: dict[str, Frame] = {}
    for vintage, part in split_frame_by_frs_year(frame, pool).items():
        result = run(_with_mass_log(part, ()), vintage)
        if result.mass_log:
            raise ValueError(
                f"A per-year FRS stage changed FRS {vintage}'s weights (mass "
                f"record {result.mass_log[-1].reason!r}); in a pooled run each "
                "year's weights are the pool's scaling of them (microcosm#1765)."
            )
        results[vintage] = result
    return _with_mass_log(concat_frs_years(results, pool), frame.mass_log)


def scale_pooled_frs_weights(
    frame: Frame, pool: UKFRSPool, scales: Mapping[str, PooledYear]
) -> Frame:
    """Each household's weight times its year's scale, with one mass record.

    A one-year pool's scale is exactly 1.0, and its frame is returned as it
    is, with no record.
    """

    if pool.is_single_year:
        return frame
    household = frame.table("household")
    years = frs_row_years(household["household_id"].to_numpy(), pool)
    factors = np.empty(len(household), dtype=np.float64)
    for vintage in pool.vintages:
        factors[years == pool.survey_year(vintage)] = scales[vintage].scale
    weights = frame.weights_for("household")
    return frame.with_weights(
        "household",
        Weights(np.asarray(weights.values, dtype=np.float64) * factors, weights.kind),
        mass=MassChange(factor=None, reason=FRS_POOL_MASS_CHANGE_REASON),
    )


def frs_weighted_persons(frame: Frame) -> float:
    """The frame's persons weighted by their households' weights."""

    household = frame.table("household")
    weights = pd.Series(
        np.asarray(frame.weights_for("household").values, dtype=np.float64),
        index=household["household_id"].to_numpy(),
    )
    person_households = frame.table("person")["person_household_id"].to_numpy()
    return float(weights.reindex(person_households).to_numpy().sum())


def _year_evidence(stage: str, transform: object) -> object:
    from microcosm.build.stage_evidence import snapshot_stage_evidence

    return snapshot_stage_evidence(stage, transform)["evidence"]


class UKFRSPooledSpineTransform:
    """The root FRS stage over a pool of years (microcosm#1765).

    Each pooled year is read from its own raw tab directory by the root
    stage's own transform (``make(raw_dir, vintage)``), so each year passes
    today's checks. An older year's ids are minted at its ordinal, the years
    are joined in id order, and the households' weights are scaled so each
    year holds its share of the anchor year's weighted persons. A one-year
    pool is never wrapped: the build runs the root transform itself.
    """

    def __init__(
        self,
        make: Callable[[Path, str], object],
        *,
        pool: UKFRSPool,
        raw_dirs: Mapping[str, Path],
        stage: str = "frs_spine",
    ) -> None:
        self.make = make
        self.pool = pool
        self.raw_dirs = dict(raw_dirs)
        self.stage = stage
        self.by_year: dict[str, object] = {}
        self.scales: dict[str, PooledYear] = {}

    def __call__(self, frame: Frame) -> Frame:
        frames: dict[str, Frame] = {}
        raw_totals: dict[str, float] = {}
        self.by_year = {}
        for vintage in self.pool.vintages:
            transform = self.make(self.raw_dirs[vintage], vintage)
            year_frame = transform(frame)  # type: ignore[operator]
            self.by_year[vintage] = transform
            raw_totals[vintage] = frs_weighted_persons(year_frame)
            frames[vintage] = mint_frs_frame_ids(
                year_frame, pool=self.pool, vintage=vintage
            )
        self.scales = frs_year_scales(self.pool, raw_totals)
        return scale_pooled_frs_weights(
            concat_frs_years(frames, self.pool), self.pool, self.scales
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        if not self.by_year:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {
            "evidence": {
                "frs_pool": {
                    "anchor": self.pool.anchor,
                    "vintages": list(self.pool.vintages),
                    "shares": {v: year.share for v, year in self.scales.items()},
                    "scales": {v: year.scale for v, year in self.scales.items()},
                },
                FRS_YEARS_EVIDENCE: {
                    vintage: _year_evidence(self.stage, transform)
                    for vintage, transform in self.by_year.items()
                },
            }
        }


class UKFRSPooledStageTransform:
    """One FRS stage that reads raw tabs, run on each pooled year's rows.

    ``make(raw_dir, vintage, vintage_ordinal)`` builds the stage's own
    transform for one year; it reads that year's tabs and mints their ids at
    the year's ordinal, so they join the year's rows. The years' results are
    joined in id order (:func:`by_frs_year`). Each year's evidence is kept
    under its vintage. A one-year pool is never wrapped.
    """

    def __init__(
        self,
        stage: str,
        make: Callable[[Path, str, int], object],
        *,
        pool: UKFRSPool,
        raw_dirs: Mapping[str, Path],
    ) -> None:
        self.stage = stage
        self.make = make
        self.pool = pool
        self.raw_dirs = dict(raw_dirs)
        self.by_year: dict[str, object] = {}

    def __call__(self, frame: Frame) -> Frame:
        self.by_year = {}

        def run(part: Frame, vintage: str) -> Frame:
            transform = self.make(
                self.raw_dirs[vintage], vintage, self.pool.ordinal(vintage)
            )
            self.by_year[vintage] = transform
            return transform(part)  # type: ignore[operator]

        return by_frs_year(frame, self.pool, run)

    def checkpoint_metadata(self) -> dict[str, object]:
        if not self.by_year:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {
            "evidence": {
                FRS_YEARS_EVIDENCE: {
                    vintage: _year_evidence(self.stage, transform)
                    for vintage, transform in self.by_year.items()
                }
            }
        }


class UKFRSPooledYearRuleTransform:
    """A stage with year rules, run on each pooled year's rows at its year.

    ``make(survey_year)`` builds the stage's own transform for one FRS survey
    year (its DWP rates or its grant capacity, say); the years' results are
    joined in id order (:func:`by_frs_year`), and each year's evidence is kept
    under its vintage. A one-year pool is never wrapped.
    """

    def __init__(
        self, stage: str, make: Callable[[int], object], *, pool: UKFRSPool
    ) -> None:
        self.stage = stage
        self.make = make
        self.pool = pool
        self.by_year: dict[str, object] = {}

    def __call__(self, frame: Frame) -> Frame:
        self.by_year = {}

        def run(part: Frame, vintage: str) -> Frame:
            transform = self.make(self.pool.survey_year(vintage))
            self.by_year[vintage] = transform
            return transform(part)  # type: ignore[operator]

        return by_frs_year(frame, self.pool, run)

    def checkpoint_metadata(self) -> dict[str, object]:
        if not self.by_year:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {
            "evidence": {
                FRS_YEARS_EVIDENCE: {
                    vintage: _year_evidence(self.stage, transform)
                    for vintage, transform in self.by_year.items()
                }
            }
        }
