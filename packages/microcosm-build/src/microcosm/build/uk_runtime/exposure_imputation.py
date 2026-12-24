"""UK AI-exposure imputation: LFS/APS-trained exposure scores onto FRS persons.

The FRS *does* observe occupation — the UKDA ``adult.tab`` files carry SOC
2020 at **major-group** level (1-digit; stored as thousands, ``1000``-``9000``)
— but not the 4-digit unit group that task-level AI-exposure measures are
published at. So exposure arrives the same way SPI incomes do
(:mod:`microcosm.build.uk_runtime.spi_support`): a donor survey that observes
the needed detail trains a conditional model, and the model draws values for
the target frame's persons from shared covariates.

**Design decision — refine within the true major group; impute the numeric
score, never the occupation code.** Two facts drive the design:

1. The stack's canonical imputer (:class:`microcosm.fit.RegimeGatedQRF`) is
   numeric-only by construction: every target is coerced to ``float64`` at
   fit time, regimes are detected from sign support, and draws are *linear
   interpolations* of quantile-forest predictions. A SOC code fed through
   that pipeline would be treated as a continuous quantity — a draw could
   land between two codes, inventing an occupation that does not exist. So
   the imputed quantity is the real-valued exposure score, for which the
   QRF's weighted conditional draws are exactly the right object.
2. The target person's 1-digit major group is *observed*, not modeled: it is
   merged from the raw FRS ``adult.tab`` (``SOC2020``, joined on the
   single-year person IDs by
   :mod:`microcosm.build.uk_runtime.frs_occupation`) upstream of this
   module. The imputer's job is therefore **not** to guess occupation from
   demographics — it is to refine exposure *within* the known major group,
   predicting where in the group's exposure distribution this person sits
   from education, income, industry, age, and hours. ``soc_major_group`` is
   accordingly the first (most important) entry of
   :data:`DEFAULT_PREDICTORS`. As a numeric predictor the code's arbitrary
   scale is harmless — forests split on it, they never interpolate it.

**Missing occupations.** A person without a major group and without a wage
(a child, a retired adult) gets no score, NaN, and stays in the frame. An
eligible employee (aged 16+ with positive ``employment_income``) without one
is refused, unless the caller passes a ``missing_group_fallback`` model fitted
without the major group; using it warns.

Two companion paths bracket the model:

- **Blind fallback** (documented, warned): a frame whose persons lack
  ``soc_major_group`` can still be imputed from demographics alone by
  passing predictors without it; :func:`fit_exposure_imputer` emits a
  :class:`UserWarning` so a build log shows the degradation explicitly.
- **Zero-model baseline**: :func:`exposure_from_major_group` assigns every
  person the employment-weighted mean exposure of their major group straight
  from the crosswalk — no model at all. This is the transparent lower bound
  reported alongside the QRF refinement; the gap between the two is the
  within-group refinement, and their sensitivity is a robustness check.

DONOR CONTRACT
==============
The donor passed to :func:`fit_exposure_imputer` must be an LFS/APS-derived
:class:`~microcosm.frame.Frame` (or DataFrame with explicit weights) whose
person table already carries the exposure score, produced by joining each
person's fine (4-digit) SOC 2020 code against the SOC->exposure crosswalk
(the ``microcosm.build.uk_runtime.ai_exposure`` module, developed on its own
branch; it is referenced lazily here so the two branches stay independent).

The concrete donor this stage is built for is the **UKDS EUL Five-Quarter
Longitudinal LFS** panels (seven panels, Apr 2022 - Dec 2024; tab-delimited
``*.tab``, pooled n ~ 16.5k persons, ~10k with a wave-1 4-digit SOC across
311 unit groups). These files give most variables one column per wave, with
the wave number (``1``-``5``) as a suffix. Earnings are asked only in waves 1
and 5. Take every field below from **one wave**, here wave 1:

==========================  ============  =====================================
Donor column                LFS field     Preparation
==========================  ============  =====================================
4-digit SOC 2020            ``SOC20M1``   join the exposure score; the first
                                          digit gives ``soc_major_group``
``age``                     ``AGE1``      years
``gender``                  ``SEX``       ``MALE`` / ``FEMALE``
``highest_education``       ``HIQUL22D1`` the engine's ``EducationType`` names
``employment_income``       ``GRSSWK1``   weekly gross pay, times 52
                                          (:func:`lfs_annual_pay`)
``hours``                   ``TTUSHR1``   total usual weekly hours
``sic_industry_division``   ``INDD07M1``  two-digit SIC 2007 division
                                          (:func:`lfs_industry_division`)
``region``                  region of     the engine's ``Region`` names
                            residence
==========================  ============  =====================================

Three fields are easy to mistake. ``USGRS99`` is not pay: it records whether
the last pay was the usual amount, and its code 2 means "No".
``INDS07M`` holds the 21 SIC 2007 *sections*, so its 3 is manufacturing, while
division 03 is fishing and aquaculture. The LFS does not record self-employment
profit, so ``self_employment_income`` needs a source or must be left out of
``predictors``. Check each field name against the data dictionary of the panel
in hand. Four caveats of this donor belong in every build that uses it:

1. **Sparse 4-digit cells**: at n ~ 16.5k many unit groups are thin. Attach
   exposure at the 3-digit *minor* group by default, using the 4-digit score
   only where the unit-group cell count meets a threshold, so no exposure
   value rides on a handful of respondents.
2. **Pooling panels**: adjacent five-quarter panels share four calendar
   quarters but follow different entry cohorts, so they are not expected to
   hold the same people. Check how far ``PERSID`` is unique across panels
   before joining or removing rows on it, and state how the pooled weights
   were scaled.
3. **Vintage**: the 2023-24 panels are cleanest — ONS revised a 2021-22
   occupation-miscoding problem, so earlier panels' SOC codes carry known
   error.
4. **Licensing**: the panels are UKDS End User Licence materials — the
   project registration must cover this use, and the microdata must never
   be committed (see below).

Whatever the source survey, the donor must carry:

- ``ai_exposure`` (or the ``target`` you name): the numeric exposure score,
  finite for every row — persons without a valid SOC must be dropped or
  resolved *before* fitting, never NaN-filled;
- ``soc_major_group``: the 1-digit SOC 2020 major group, derived from the
  donor's fine SOC. Any consistent numeric coding works (``1``-``9`` or the
  FRS's ``1000``-``9000``), but donor and target frames must use the *same*
  coding — the model conditions on the value, it does not normalize it;
- every remaining predictor in :data:`DEFAULT_PREDICTORS` (or the
  ``predictors`` you name), finite for every row and in the target's coding.
  :func:`prepare_exposure_predictors` gives donor and target the same
  treatment: ``hours`` is usual weekly hours, or annual ``hours_worked`` over
  52; ``region`` may sit on the household; ``gender``, ``highest_education``
  and ``region`` are the engine's member names, or numeric codes on **both**
  sides. ``employment_income`` and ``self_employment_income`` are annual GBP at
  the target's price level, and ``sic_industry_division`` is the two-digit
  SIC 2007 division, 0 for none;
- design weights for the persons (the LFS/APS person weight), stored as the
  frame's typed weights so the fit is weighted by construction.

The LFS/APS and FRS microdata are UKDS End User Licence materials: donor
frames are built locally from licensed files and are **never committed** to
this repository. Tests exercise the contract with synthetic donors only.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from microcosm.build.plan import DonorSpec, Stage
from microcosm.build.uk_runtime.ai_shock_scenarios import (
    _employed_mask,
    require_finite_for_employees,
)
from microcosm.build.uk_runtime.occupation_constants import uk_sic2007_sections
from microcosm.build.uk_runtime.weekly_annualisation import WEEKS_IN_YEAR
from microcosm.fit import DESIGN_WEIGHTS, FittedModel, WeightSpec, fit
from microcosm.frame import Frame

__all__ = [
    "DEFAULT_EXPOSURE_COLUMN",
    "DEFAULT_PREDICTORS",
    "LFS_APS_EXPOSURE_DONOR",
    "SOC_MAJOR_GROUP_COLUMN",
    "UK_EXPOSURE_IMPUTATION_STAGE_NAME",
    "attach_exposure",
    "exposure_from_major_group",
    "exposure_imputation_stage",
    "fit_exposure_imputer",
    "impute_exposure",
    "lfs_annual_pay",
    "lfs_industry_division",
    "prepare_exposure_predictors",
]

#: The person-table column the imputed exposure score lands on.
DEFAULT_EXPOSURE_COLUMN = "ai_exposure"

#: The observed 1-digit SOC 2020 major group on the person table. On the FRS
#: side it is merged from the raw UKDA ``adult.tab`` (``SOC2020``, values
#: ``1000``-``9000``, joined on ``SERNUM * 1000 + PERSON`` by
#: :mod:`microcosm.build.uk_runtime.frs_occupation`); on the LFS/APS donor
#: side it is derived from the fine SOC.
SOC_MAJOR_GROUP_COLUMN = "soc_major_group"

#: Covariates shared by the LFS/APS donor and the FRS target frame, in the
#: target frame's coding (see the module docstring's DONOR CONTRACT).
#: ``soc_major_group`` leads because it is the observed, most informative
#: predictor: the model refines exposure *within* the known major group.
DEFAULT_PREDICTORS = (
    SOC_MAJOR_GROUP_COLUMN,
    "age",
    "gender",
    "highest_education",
    "employment_income",
    "self_employment_income",
    "hours",
    "sic_industry_division",
    "region",
)

#: The UK person table holds annual ``hours_worked``, not weekly ``hours``, so
#: that is the column the stage reads for it.
_WEEKLY_HOURS_COLUMN = "hours"
_ANNUAL_HOURS_COLUMN = "hours_worked"

#: The engine's member names for the categorical predictors, in the order that
#: gives each its number. Education runs from least to most.
_CATEGORIES: Mapping[str, tuple[str, ...]] = {
    "gender": ("MALE", "FEMALE"),
    "highest_education": (
        "NOT_IN_EDUCATION",
        "PRE_PRIMARY",
        "NOT_COMPLETED_PRIMARY",
        "PRIMARY",
        "LOWER_SECONDARY",
        "UPPER_SECONDARY",
        "POST_SECONDARY",
        "TERTIARY",
    ),
    "region": (
        "UNKNOWN",
        "NORTH_EAST",
        "NORTH_WEST",
        "YORKSHIRE",
        "EAST_MIDLANDS",
        "WEST_MIDLANDS",
        "EAST_OF_ENGLAND",
        "LONDON",
        "SOUTH_EAST",
        "SOUTH_WEST",
        "WALES",
        "SCOTLAND",
        "NORTHERN_IRELAND",
    ),
}

#: Stage name for the exposure-imputation step of a UK build plan.
UK_EXPOSURE_IMPUTATION_STAGE_NAME = "ai_exposure_imputation"

#: The donor declaration a UK build plan records for this stage. The vintage
#: note is generic on purpose: the concrete quarter/wave is a property of the
#: locally held UKDS files, recorded by the build that loads them.
LFS_APS_EXPOSURE_DONOR = DonorSpec(
    survey="ONS Labour Force Survey, Five-Quarter Longitudinal (EUL)",
    source="UK Data Service (End User Licence), five-quarter longitudinal "
    "LFS panels, Apr 2022 - Dec 2024; SOC 2020 exposure scores joined per "
    "microcosm.build.uk_runtime.ai_exposure",
    notes="Donor microdata are UKDS-licensed and never committed; the donor "
    "frame is assembled locally with SOC->exposure already joined (see the "
    "DONOR CONTRACT caveats: sparse 4-digit cells, pooling across panels, "
    "2023-24 panels preferred post ONS occupation "
    "recoding). The target frame's soc_major_group comes from the raw FRS "
    "adult.tab (SOC2020, major-group level), merged upstream of this stage.",
)


def _crosswalk_hint() -> str:
    """Name where the donor's exposure column comes from, import-safely.

    The SOC->exposure crosswalk module (``ai_exposure``) is developed on its
    own branch; importing it lazily — and only to sharpen an error message —
    keeps this module usable before that branch lands.
    """
    try:  # pragma: no cover - exercised only once ai_exposure lands
        from microcosm.build.uk_runtime import ai_exposure  # noqa: F401

        return (
            "join it with microcosm.build.uk_runtime.ai_exposure "
            "(the SOC->exposure crosswalk) before fitting"
        )
    except ImportError:
        return (
            "join it via the SOC->exposure crosswalk "
            "(microcosm.build.uk_runtime.ai_exposure, once that module lands) "
            "before fitting"
        )


#: The two recognised numeric codings of the 1-digit SOC major group: plain
#: digits ``1``-``9`` (e.g. an LFS-derived donor) and the FRS ``adult.tab``
#: thousands ``1000``-``9000`` (what :mod:`~microcosm.build.uk_runtime.frs_occupation`
#: produces). The QRF conditions on the raw number, so a donor on one coding
#: and a target on the other would yield plausible-looking draws conditioned
#: on out-of-support values — silently. The fit therefore records the donor's
#: coding and :func:`impute_exposure` refuses a mismatched target.
_SOC_DIGIT_CODING = frozenset(range(1, 10))
_SOC_THOUSAND_CODING = frozenset(range(1000, 10_000, 1000))


def _soc_major_group_coding(values: pd.Series | np.ndarray) -> str | None:
    """Classify ``soc_major_group`` values as ``"digit"`` or ``"thousand"``.

    Returns None when there are no non-missing values to classify.

    Raises:
        ValueError: When the non-missing values fit neither recognised
            coding, or mix the two.
    """

    numeric = pd.to_numeric(pd.Series(np.asarray(values)), errors="coerce").dropna()
    if numeric.empty:
        return None
    unique = set(numeric.unique().tolist())
    if unique <= _SOC_DIGIT_CODING:
        return "digit"
    if unique <= _SOC_THOUSAND_CODING:
        return "thousand"
    raise ValueError(
        f"{SOC_MAJOR_GROUP_COLUMN!r} carries values fitting neither the 1-9 "
        "digit coding nor the FRS 1000-9000 coding (or mixing the two): "
        f"sample {sorted(unique)[:8]}. Normalise one side — "
        "frs_occupation.frs_major_group_to_digit converts FRS codes to "
        "digits — so donor and target share a coding."
    )


def _person_predictors(
    data: Frame | pd.DataFrame, predictors: Sequence[str]
) -> pd.DataFrame:
    """The raw predictor columns, one row per person, before any encoding.

    A column on a group entity (``region`` on the household) is copied to each
    member, and weekly ``hours`` is derived from annual ``hours_worked`` when
    the data does not carry it.

    Raises:
        ValueError: Naming the predictors the data cannot supply.
    """

    if isinstance(data, Frame):
        person = data.person
        schema = data.schema
    else:
        person = data
        schema = None

    def column(name: str) -> pd.Series | None:
        if name in person.columns:
            return person[name]
        if schema is None:
            return None
        for entity in schema.group_entities:
            table = data.table(entity)
            if name in table.columns:
                by_id = pd.Series(
                    table[name].to_numpy(), index=table[schema.id_column(entity)]
                )
                members = person[schema.membership_column(entity)]
                return pd.Series(by_id.reindex(members).to_numpy(), index=person.index)
        return None

    out: dict[str, pd.Series] = {}
    missing = []
    for name in predictors:
        values = column(name)
        if values is None and name == _WEEKLY_HOURS_COLUMN:
            annual = column(_ANNUAL_HOURS_COLUMN)
            if annual is not None:
                values = pd.to_numeric(annual) / WEEKS_IN_YEAR
        if values is None:
            missing.append(name)
        else:
            out[name] = values
    if missing:
        raise ValueError(
            f"Missing predictor column(s) {sorted(missing)}. Donor and target "
            f"must both carry the shared LFS/APS-FRS covariates {list(predictors)} "
            "(see the DONOR CONTRACT in "
            "microcosm.build.uk_runtime.exposure_imputation)."
        )
    return pd.DataFrame(out, index=person.index)


def _encode_category(values: pd.Series, name: str) -> tuple[pd.Series, str | None]:
    """One categorical predictor as floats, and which coding it arrived in."""

    numeric = pd.to_numeric(values, errors="coerce")
    present = values.notna()
    if not present.any():
        return numeric.astype(float), None
    if numeric[present].notna().all():
        return numeric.astype(float), "numeric"
    codes = {member: float(code) for code, member in enumerate(_CATEGORIES[name])}
    # An engine enum member, its name, or "Region.LONDON".
    names = values[present].map(
        lambda value: str(getattr(value, "name", value)).rsplit(".", 1)[-1]
    )
    unknown = sorted(set(names) - set(codes))
    if unknown:
        raise ValueError(
            f"{name!r} carries value(s) {unknown[:5]} outside the engine's names "
            f"{list(codes)}. Map the column to those names, or use numeric codes "
            "on both donor and target."
        )
    return names.map(codes).astype(float).reindex(values.index), "name"


def _prepare(
    data: Frame | pd.DataFrame, predictors: Sequence[str]
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Numeric predictors for every person, plus the coding of each coded one."""

    raw = _person_predictors(data, predictors)
    prepared: dict[str, pd.Series] = {}
    codings: dict[str, str | None] = {}
    for name in predictors:
        if name in _CATEGORIES:
            prepared[name], codings[name] = _encode_category(raw[name], name)
        else:
            prepared[name] = pd.to_numeric(raw[name]).astype(float)
            if name == SOC_MAJOR_GROUP_COLUMN:
                codings[name] = _soc_major_group_coding(raw[name])
    known = {name: coding for name, coding in codings.items() if coding is not None}
    return pd.DataFrame(prepared, index=raw.index), known


def prepare_exposure_predictors(
    data: Frame | pd.DataFrame, predictors: Sequence[str] = DEFAULT_PREDICTORS
) -> pd.DataFrame:
    """The numeric person table the model is fitted on and draws from.

    Donor and target go through this same step. It reads a predictor from the
    person table or from the group the person belongs to (``region`` is on the
    household), turns annual ``hours_worked`` into weekly ``hours``, and
    replaces the engine's names for gender, education and region with numbers.

    Args:
        data: A :class:`~microcosm.frame.Frame` or a person-level DataFrame.
        predictors: The columns to prepare.

    Returns:
        A float DataFrame, one column per predictor, indexed as the person
        table. Missing values stay NaN.

    Raises:
        ValueError: If a predictor cannot be supplied, or a categorical column
            holds a name the engine does not use.
    """

    return _prepare(data, list(predictors))[0]


def _require_finite_predictors(prepared: pd.DataFrame, side: str) -> None:
    """Refuse a NaN predictor: the forest would route it without a word."""

    missing = {
        name: int(count)
        for name, count in (~np.isfinite(prepared)).sum().items()
        if count
    }
    if missing:
        raise ValueError(
            f"The {side} has missing or non-finite predictor values "
            f"(rows by column: {missing}). Resolve or drop those rows first."
        )


@dataclass(frozen=True)
class _PreparedModel:
    """A :class:`~microcosm.fit.FittedModel` that prepares its own input.

    ``predict`` takes a Frame or a person DataFrame, whichever the donor was,
    and refuses a target whose codings differ from the donor's. Every other
    attribute (``predictors``, ``weight_kind``, ...) is the wrapped model's.
    """

    inner: FittedModel
    codings: Mapping[str, str] = field(default_factory=dict)

    @property
    def soc_major_group_coding(self) -> str | None:
        """The donor's major-group coding, ``"digit"`` or ``"thousand"``."""

        return self.codings.get(SOC_MAJOR_GROUP_COLUMN)

    def prepare(self, data: Frame | pd.DataFrame) -> pd.DataFrame:
        """The target's numeric predictors, with every coding checked."""

        prepared, codings = _prepare(data, self.inner.predictors)
        for name, donor_coding in self.codings.items():
            coding = codings.get(name, donor_coding)
            if coding != donor_coding:
                hint = (
                    " frs_occupation produces FRS 1000-9000 codes, and "
                    "frs_occupation.frs_major_group_to_digit converts them to "
                    "digits."
                    if name == SOC_MAJOR_GROUP_COLUMN
                    else ""
                )
                raise ValueError(
                    f"The exposure imputer was fitted on a donor whose {name!r} "
                    f"uses the {donor_coding} coding, but the target uses the "
                    f"{coding} coding; refusing to draw. Put both on one "
                    f"coding.{hint}"
                )
        return prepared

    def predict(self, data: Frame | pd.DataFrame) -> pd.DataFrame:
        prepared = self.prepare(data)
        _require_finite_predictors(prepared, "target")
        return self.inner.predict(prepared)

    def __getattr__(self, name: str):
        if name.startswith("__") or name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def _require_donor_columns(
    donor: Frame | pd.DataFrame, predictors: Sequence[str], target: str
) -> None:
    """Refuse a donor that does not satisfy the documented contract.

    :mod:`microcosm.fit` would also reject missing columns, but its message
    cannot know *why* the column should exist; this check names the donor
    contract and the crosswalk that produces the exposure column, so the
    failure is actionable.

    Raises:
        ValueError: Naming the missing columns and the fix.
    """
    if isinstance(donor, Frame):
        columns = {
            column
            for entity in donor.entities
            for column in donor.table(entity).columns
        }
    else:
        columns = set(donor.columns)
    if target not in columns:
        raise ValueError(
            f"Donor is missing the exposure target column {target!r}. The "
            "donor contract (see microcosm.build.uk_runtime.exposure_imputation) "
            "requires an LFS/APS-derived frame with the SOC-level exposure "
            f"score already attached; {_crosswalk_hint()}."
        )
    # Raises, naming the columns, when a predictor cannot be supplied.
    _person_predictors(donor, predictors)


def _prepared_donor(
    donor: Frame | pd.DataFrame, prepared: pd.DataFrame, target: str
) -> Frame | pd.DataFrame:
    """The donor reduced to its prepared predictors and target, weights kept."""

    if not isinstance(donor, Frame):
        return donor.assign(**{name: prepared[name] for name in prepared.columns})
    schema = donor.schema
    person = donor.person
    ids = [
        schema.person_id_column,
        *(schema.membership_column(entity) for entity in schema.group_entities),
    ]
    tables = {
        schema.person_entity: person[[*ids, target]].assign(
            **{name: prepared[name] for name in prepared.columns}
        )
    }
    for entity in schema.group_entities:
        tables[entity] = donor.table(entity)[[schema.id_column(entity)]].copy()
    for link in donor.links:
        tables[link] = donor.link(link)
    return Frame(
        tables,
        schema,
        {entity: donor.weights_for(entity) for entity in donor.weighted_entities},
        donor.strata,
        mass_log=donor.mass_log,
    )


def fit_exposure_imputer(
    donor_frame: Frame | pd.DataFrame,
    predictors: Sequence[str] = DEFAULT_PREDICTORS,
    target: str = DEFAULT_EXPOSURE_COLUMN,
    *,
    weights: WeightSpec = DESIGN_WEIGHTS,
    **model_kwargs,
) -> FittedModel:
    """Fit the exposure imputer on an LFS/APS donor frame.

    A thin, contract-checking front door over :func:`microcosm.fit.fit`: the
    single target is the numeric exposure score (see the module docstring for
    why the score, not the SOC code, is the imputed quantity), and the fit is
    weight-aware by construction — a Frame donor defaults to its typed design
    weights (the LFS/APS person weight), a DataFrame donor must state its
    weights explicitly, and ``weights="none"`` is the only unweighted path.

    The primary path conditions on the person's observed
    :data:`SOC_MAJOR_GROUP_COLUMN` (refinement within the known major group).
    Omitting it from ``predictors`` selects the documented *blind* fallback —
    exposure from demographics alone — which still runs but emits a
    :class:`UserWarning`, so a build log records the degradation.

    Args:
        donor_frame: The LFS/APS-derived donor satisfying the DONOR CONTRACT
            in the module docstring.
        predictors: Conditioning covariates shared with the target frame.
            Defaults to :data:`DEFAULT_PREDICTORS`.
        target: The exposure column to learn. Defaults to
            :data:`DEFAULT_EXPOSURE_COLUMN`.
        weights: The fit's weight spec, per the
            :class:`microcosm.fit.ConditionalModel` contract.
        **model_kwargs: Forwarded to the canonical model (e.g.
            ``n_estimators``, ``seed``).

    Returns:
        A fitted :class:`microcosm.fit.FittedModel` whose single target is
        ``target``.

    Raises:
        ValueError: If the donor is missing the target or a predictor (the
            message names the donor contract), or on any
            :func:`microcosm.fit.fit` contract violation (non-finite target,
            unresolvable weights, ...).

    Warns:
        UserWarning: When ``predictors`` omit :data:`SOC_MAJOR_GROUP_COLUMN`
            (the blind fallback path).
    """
    predictors = list(predictors)
    if SOC_MAJOR_GROUP_COLUMN not in predictors:
        warnings.warn(
            f"Fitting the exposure imputer without {SOC_MAJOR_GROUP_COLUMN!r}: "
            "this is the blind fallback (exposure from demographics alone). "
            "The FRS observes the 1-digit SOC 2020 major group in adult.tab; "
            "merge it onto the person table upstream and include "
            f"{SOC_MAJOR_GROUP_COLUMN!r} in predictors for the primary "
            "within-group refinement path.",
            UserWarning,
            stacklevel=2,
        )
    _require_donor_columns(donor_frame, predictors, target)
    prepared, codings = _prepare(donor_frame, predictors)
    _require_finite_predictors(prepared, "donor")
    fitted = fit(
        _prepared_donor(donor_frame, prepared, target),
        predictors,
        [target],
        weights=weights,
        **model_kwargs,
    )
    return _PreparedModel(fitted, codings)


def _person_table(data: Frame | pd.DataFrame) -> pd.DataFrame:
    return data.person if isinstance(data, Frame) else data


def _eligible_employees(person: pd.DataFrame) -> np.ndarray:
    """Who needs a score: employees, or everyone when pay is not recorded."""

    if "employment_income" not in person.columns or "age" not in person.columns:
        return np.ones(len(person), dtype=bool)
    return _employed_mask(person).to_numpy()


def impute_exposure(
    fitted: FittedModel,
    frame: Frame | pd.DataFrame,
    *,
    missing_group_fallback: FittedModel | None = None,
) -> pd.Series:
    """Draw one exposure score per person of ``frame`` from the fitted model.

    Args:
        fitted: The model from :func:`fit_exposure_imputer`.
        frame: The target :class:`~microcosm.frame.Frame` or a person-level
            DataFrame. Either works whichever the donor was; the predictors
            are prepared with :func:`prepare_exposure_predictors`.
        missing_group_fallback: A second model, fitted without
            :data:`SOC_MAJOR_GROUP_COLUMN`, for eligible employees whose major
            group is missing. ``None`` (the default) refuses them.

    Returns:
        A :class:`pandas.Series` of exposure draws named after the fitted
        target, index-aligned to the person rows. A person who is not an
        eligible employee and has no major group gets NaN.

    Raises:
        ValueError: If ``fitted`` imputes anything but a single target, a
            predictor cannot be supplied or is missing for someone being
            scored, a coded predictor uses a different coding than the donor
            did (such as digits ``1``-``9`` versus FRS thousands), an eligible
            employee has no major group and there is no fallback, or the
            fallback itself needs the major group.

    Warns:
        UserWarning: When the fallback scores anyone.
    """

    targets = list(fitted.targets)
    if len(targets) != 1:
        raise ValueError(
            "impute_exposure expects a model fitted on the single exposure "
            f"target, but this model imputes {targets}; fit it "
            "with fit_exposure_imputer."
        )
    if not isinstance(fitted, _PreparedModel):
        fitted = _PreparedModel(fitted)
    prepared = fitted.prepare(frame)
    draws = pd.Series(np.nan, index=prepared.index, name=targets[0], dtype=float)

    def draw(model: _PreparedModel, table: pd.DataFrame, rows: np.ndarray) -> None:
        if rows.any():
            chosen = table[rows]
            _require_finite_predictors(chosen, "target")
            draws[rows] = model.inner.predict(chosen).iloc[:, 0].to_numpy()

    if SOC_MAJOR_GROUP_COLUMN not in prepared.columns:
        draw(fitted, prepared, np.ones(len(prepared), dtype=bool))
        return draws

    has_group = prepared[SOC_MAJOR_GROUP_COLUMN].notna().to_numpy()
    unresolved = ~has_group & _eligible_employees(_person_table(frame))
    if unresolved.any():
        if missing_group_fallback is None:
            raise ValueError(
                f"{SOC_MAJOR_GROUP_COLUMN!r} is missing for "
                f"{int(unresolved.sum())} eligible employee(s). Resolve their "
                "occupation, or pass missing_group_fallback= a model fitted "
                "without the major group to score them from demographics."
            )
        if SOC_MAJOR_GROUP_COLUMN in missing_group_fallback.predictors:
            raise ValueError(
                "missing_group_fallback must be fitted without "
                f"{SOC_MAJOR_GROUP_COLUMN!r}; these people do not have one."
            )
        warnings.warn(
            "Some eligible employees have no major group; "
            "missing_group_fallback scores them from demographics alone.",
            UserWarning,
            stacklevel=2,
        )
        if not isinstance(missing_group_fallback, _PreparedModel):
            missing_group_fallback = _PreparedModel(missing_group_fallback)
        draw(missing_group_fallback, missing_group_fallback.prepare(frame), unresolved)
    draw(fitted, prepared, has_group)
    return draws


def exposure_from_major_group(
    soc_major_group: pd.Series | np.ndarray | Sequence[float],
    crosswalk: pd.DataFrame,
    *,
    group_column: str = SOC_MAJOR_GROUP_COLUMN,
    exposure_column: str = DEFAULT_EXPOSURE_COLUMN,
    employment_column: str = "employment",
    eligible: pd.Series | np.ndarray | Sequence[bool] | None = None,
) -> pd.Series:
    """Zero-imputation baseline: the major group's employment-weighted mean.

    No model at all: every person receives the employment-weighted mean
    exposure of their observed 1-digit major group, computed straight from
    the SOC->exposure crosswalk. This is the transparent lower bound reported
    alongside the QRF refinement (:func:`fit_exposure_imputer` /
    :func:`impute_exposure`); the difference between the two is exactly the
    within-group refinement, and their sensitivity is a robustness check.

    Args:
        soc_major_group: One major-group code per person (any consistent
            numeric coding — ``1``-``9`` or the FRS's ``1000``-``9000`` — as
            long as it matches ``crosswalk[group_column]`` exactly; codes are
            matched, never normalized).
        crosswalk: The SOC->exposure crosswalk at any SOC grain, one row per
            occupation, carrying ``group_column`` (the occupation's major
            group), ``exposure_column`` (its score), and
            ``employment_column`` (its employment count/weight, the
            aggregation weight).
        group_column: The crosswalk's major-group column. Defaults to
            :data:`SOC_MAJOR_GROUP_COLUMN`.
        exposure_column: The crosswalk's score column. Defaults to
            :data:`DEFAULT_EXPOSURE_COLUMN`.
        employment_column: The crosswalk's employment-weight column.
        eligible: Who must have a code, one flag per person. A missing code
            gives NaN where this is false and is refused where it is true.
            ``None`` (the default) requires a code from everyone.

    Returns:
        A :class:`pandas.Series` named ``exposure_column``, one baseline
        score per person, index-aligned to a Series input (positional for
        array input).

    Raises:
        ValueError: If the crosswalk is missing a column, carries non-finite
            or negative employment, a group's total employment is zero, a
            person who needs a code has none, or a code is absent from the
            crosswalk. Messages name the culprits.
    """
    missing = sorted(
        {group_column, exposure_column, employment_column} - set(crosswalk.columns)
    )
    if missing:
        raise ValueError(f"crosswalk is missing column(s): {missing}.")

    employment = crosswalk[employment_column].to_numpy(dtype=np.float64)
    if not np.isfinite(employment).all() or (employment < 0).any():
        raise ValueError(
            f"crosswalk.{employment_column} must be finite and non-negative."
        )
    exposure = crosswalk[exposure_column].to_numpy(dtype=np.float64)
    if not np.isfinite(exposure).all():
        raise ValueError(f"crosswalk.{exposure_column} must be finite.")

    grouped = pd.DataFrame(
        {
            "group": crosswalk[group_column].to_numpy(),
            "mass": employment * exposure,
            "employment": employment,
        }
    ).groupby("group", sort=True)
    totals = grouped[["mass", "employment"]].sum()
    zero_groups = totals.index[totals["employment"] <= 0.0].tolist()
    if zero_groups:
        raise ValueError(
            f"Major group(s) {zero_groups} have zero total employment in the "
            "crosswalk; an employment-weighted mean is undefined there."
        )
    means = totals["mass"] / totals["employment"]

    if isinstance(soc_major_group, pd.Series):
        codes = soc_major_group
    else:
        codes = pd.Series(np.asarray(soc_major_group))
    absent = codes.isna().to_numpy()
    required = (
        np.ones(len(codes), dtype=bool)
        if eligible is None
        else np.asarray(eligible, dtype=bool)
    )
    if required.shape != absent.shape:
        raise ValueError(
            f"eligible has {len(required)} entries for {len(codes)} person(s)."
        )
    if (absent & required).any():
        raise ValueError(
            f"soc_major_group is missing for {int((absent & required).sum())} "
            "person(s) who need a score. Resolve their occupation, or pass "
            "eligible= to mark who does not need one."
        )
    unmatched = sorted(set(codes[~absent].unique()) - set(means.index))
    if unmatched:
        raise ValueError(
            f"soc_major_group code(s) {unmatched[:5]} are absent from the "
            f"crosswalk's {group_column!r} values {means.index.tolist()}; "
            "donor and target must use one consistent major-group coding "
            "(codes are matched, never normalized)."
        )
    out = codes.map(means)
    out.name = exposure_column
    return out


def attach_exposure(
    frame: Frame,
    values: pd.Series | np.ndarray | Sequence[float],
    column: str = DEFAULT_EXPOSURE_COLUMN,
) -> Frame:
    """Return a new frame with the exposure scores on the person table.

    The person table gains ``column``. Every other table, the typed weights,
    the strata, the mass log and the metadata pass through untouched. Values are read **positionally** (a
    Series' index is ignored), matching how :func:`impute_exposure` returns
    draws aligned to the person rows.

    Args:
        frame: The target frame.
        values: One exposure score per person row, positionally aligned to the
            person table. NaN is allowed only for a person who is not an
            eligible employee (aged 16+ with positive ``employment_income``).
        column: The column name to attach under. Defaults to
            :data:`DEFAULT_EXPOSURE_COLUMN`.

    Returns:
        A new validated :class:`~microcosm.frame.Frame`.

    Raises:
        ValueError: If ``column`` already exists on any entity table (the
            stage must have one canonical producer, and silently overwriting
            scores would hide a double run), or ``values`` is not 1-D, has
            the wrong length, contains an infinite entry, or lacks a score
            for an eligible employee.
    """
    try:
        owner = frame.column_entity(column)
    except ValueError:
        owner = None
    if owner is not None:
        raise ValueError(
            f"Column {column!r} already exists on the {owner!r} table; "
            "attach_exposure refuses to overwrite it. The exposure stage "
            "should run exactly once — pass a different column name to "
            "attach a second draw deliberately."
        )

    if isinstance(values, pd.Series):
        array = values.to_numpy(dtype=np.float64)
    else:
        array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"values must be 1-D, got shape {array.shape}.")
    person_entity = frame.schema.person_entity
    n_persons = frame.n(person_entity)
    if len(array) != n_persons:
        raise ValueError(
            f"values has {len(array)} entries but the {person_entity!r} table "
            f"has {n_persons} row(s); exposure draws must align positionally."
        )
    if np.isinf(array).any():
        raise ValueError("values contains infinite entries.")
    require_finite_for_employees(array, _eligible_employees(frame.person), column)
    return frame.with_columns(person_entity, **{column: array})


def exposure_imputation_stage(
    fitted: FittedModel,
    *,
    column: str = DEFAULT_EXPOSURE_COLUMN,
    donor: DonorSpec = LFS_APS_EXPOSURE_DONOR,
    missing_group_fallback: FittedModel | None = None,
) -> Stage:
    """Declare the exposure-imputation step of a UK build plan.

    The donor fit happens *before* plan assembly (the LFS/APS donor is a
    licensed local artifact, not a frame column, so the plan's
    consumes/produces bookkeeping cannot see it); the stage closes over the
    fitted model and, when run, draws for the frame's persons and attaches
    the scores. The stage consumes the model's predictors under the names the
    UK frame gives them (annual ``hours_worked`` for ``hours``) — on the primary
    path that includes :data:`SOC_MAJOR_GROUP_COLUMN`, so the plan executor
    refuses to run before the FRS adult.tab merge has put it on the frame.
    Any failure inside — missing predictors, a double run — aborts the
    build, per the plan executor's loudness rules.

    Args:
        fitted: The model from :func:`fit_exposure_imputer`.
        column: The produced person column. Defaults to
            :data:`DEFAULT_EXPOSURE_COLUMN`.
        donor: The donor declaration recorded on the stage. Defaults to
            :data:`LFS_APS_EXPOSURE_DONOR`.
        missing_group_fallback: Passed to :func:`impute_exposure`.

    Returns:
        A :class:`microcosm.build.plan.Stage` consuming those source columns
        and producing ``column``.
    """

    def transform(frame: Frame) -> Frame:
        draws = impute_exposure(
            fitted, frame, missing_group_fallback=missing_group_fallback
        )
        return attach_exposure(frame, draws, column=column)

    models = [fitted, *([missing_group_fallback] if missing_group_fallback else [])]
    sources = dict.fromkeys(
        _ANNUAL_HOURS_COLUMN if name == _WEEKLY_HOURS_COLUMN else name
        for model in models
        for name in model.predictors
    )

    return Stage(
        name=UK_EXPOSURE_IMPUTATION_STAGE_NAME,
        transform=transform,
        produces=(column,),
        consumes=tuple(sources),
        donor=donor,
    )


def lfs_annual_pay(gross_weekly_pay: pd.Series | np.ndarray | Sequence) -> np.ndarray:
    """Annual pay from the LFS's gross weekly pay, ``GRSSWK1`` or ``GRSSWK5``.

    Weekly pay times 52, as the UK spine annualises the FRS's. The LFS codes
    -9 for people the question does not apply to, who get 0, and -8 for no
    answer, which stays NaN so the fit refuses it until it is resolved.
    ``USGRS99`` is not pay (see the DONOR CONTRACT).

    Raises:
        ValueError: On any other negative value.
    """

    weekly = np.asarray(gross_weekly_pay, dtype=float)
    known = np.where(weekly == -9, 0.0, np.where(weekly == -8, np.nan, weekly))
    if (known < 0).any():
        raise ValueError("GRSSWK holds a negative value other than -8 and -9.")
    return known * WEEKS_IN_YEAR


def lfs_industry_division(divisions: pd.Series | np.ndarray | Sequence) -> np.ndarray:
    """Two-digit SIC 2007 divisions from the LFS's ``INDD07M1``.

    -9 (no job) becomes 0, the FRS spine's value for no industry, and -8 (no
    answer) stays NaN.

    Raises:
        ValueError: If a value is not a SIC 2007 division. ``INDS07M`` holds
            sections 1-21, and its 4 (electricity supply) is no division, so a
            column of sections is caught here when it includes that industry.
    """

    codes = np.asarray(divisions, dtype=float)
    out = np.where(codes == -9, 0.0, np.where(codes == -8, np.nan, codes))
    present = out[np.isfinite(out) & (out != 0)]
    unknown = sorted(set(present[uk_sic2007_sections(present) == ""].tolist()))
    if unknown:
        raise ValueError(
            f"Value(s) {unknown[:5]} are not SIC 2007 divisions. Use INDD07M, "
            "which holds divisions; INDS07M holds sections."
        )
    return out
