"""Backcast: choose a future-year projection method against published actuals.

A projection method moves a base-year frame to a later year. Several are on
the table for Microcosm's future years:

* the engine's uniform growth, where every weight grows with total population
  and every amount with its series per person (policyengine-us
  ``data/economic_assumptions.py`` and ``tools/per_capita_uprating.py``), or
  with its series' full aggregate growth (policyengine-us before per-capita
  uprating);
* :func:`~microcosm.calibrate.static_aging.static_aging`, which recalibrates
  the weights to projected demographic cells and then solves one factor per
  amount column against the reweighted totals (one for each sign in a
  column of both signs);
* any variant of static aging: another distance, another margin set.

A backcast chooses among them by projecting an older base to a year whose
actuals are known, then scoring each method's predictions against those
actuals. The base can be any frame: a Microcosm release, or a survey year such
as a CPS ASEC file. The actuals can be published aggregates, or the same
quantities measured on an observed frame for the target year
(:func:`actuals_from_frame`), which makes a survey-to-survey backcast. This
module runs that comparison. It builds each method's frame for the target year
once, measures every scored quantity on it, and returns one tidy row per
method, quantity and metric.

Three rules shape the scorecard:

* **Counts and averages are scored separately.** Under a method that
  reweights only to demographics, the reweighting alone sets the growth in a
  program's recipient count: a positive amount factor keeps every recipient
  a recipient, so it closes the total by changing the average. When the
  total is right the split is wrong: where recipients grow faster than the cells
  imply, the count's predicted growth is too low and the average's too high
  (PWBM 2020 p.8; Immervoll et al. 2005), and where slower, the reverse. A
  count-plus-average split exposes that failure; a total alone hides it.
* **Growth is scored, not levels.** The base frame misses some actuals before
  any projection runs (microcosm#1213: about 15% too few Social Security
  beneficiaries). Comparing levels in the target year would mostly score that
  base error. Each row therefore compares the predicted growth from the base
  year to the target year with the actual growth over the same years, from
  the same series and period type. Levels are reported beside it.
* **What a method targets is not evidence.** A reweighting method fits the
  demographic cells, and every method that preserves series totals hits a
  column's national total by construction. A row is tagged ``targeted`` when
  the method fits it by construction *and* the statistic it fits is the one
  the row scores: every actual and every input names its concept, and a
  method that fits one concept (a CBO population projection, SSA's
  calendar-year payments) predicts another (Census estimates, CBO's
  fiscal-year outlays). No count is targeted through the cells a method
  fits. Under a method that fits each cell's growth from the frame's base
  count (static aging's default), a count of several fitted cells grows
  with the frame's own base composition, which can differ from the
  published one, and a count of one is sure to grow as the cell's fit only
  when the method keeps each person, their cell values and the weights the
  fit set, which the frames cannot show (moving persons between cells
  removes that guarantee). Either is held out, and marked
  (``constituents_fitted``) when the cells are of the actual's series and
  kind and every person it counts is in a selected cell, so its error is
  read as not independent of the fit; a method that fits target-year
  levels marks none. A series
  identifier names a table, which can hold several statistics, so each
  input total also declares its statistic: the columns whose sum it
  measures, by default every column that follows it. An amount is targeted
  only when it sums exactly those columns of a positive total, on an entity
  where the frames show the method keeps their sum's growth. The frames
  show a total's identity only approximately (weights that nest to a
  relative 1e-9 or scale by one factor within 1e-9 in log,
  amounts of both signs that cancel), and the population's rests on the
  method's declaration, so such a row is targeted only when the method's
  own prediction also grows as its input (within
  :data:`SAME_SERIES_GROWTH_RTOL` in log growth); the check reads the
  prediction and the input, never the actual. Part of a total (one benefit
  type of several
  that follow the total) is another statistic and held out, whatever its
  growth: a role never
  depends on the outcome scored. When such a part is predicted to grow and
  grows as the total (log growths that could be within
  :data:`SAME_SERIES_GROWTH_RTOL`, allowing for rounding) under a method that grows each column by it, aggregated where the method
  keeps each column's growth, its error of about zero may be a fit to a
  total that measures that part alone, undeclared, so the row is flagged
  (``same_growth_part_of_total``) for the declaration to be checked. An
  average is never targeted: its count, of units with a positive amount,
  is not the population.
  Targeted rows are left out of the summary. Only ``held_out`` rows count.
* **A projection is not an outturn.** An actual says whether it is a
  published outturn or a projection of the year (a CBO baseline, say). Rows
  against a projection are summarized apart, as comparisons with it.

The inputs carry a vintage. ``realized`` inputs (the target year's actual
demographics and series) isolate the method. ``forecast`` inputs (as
projected from the base year) score the method and the forecast together.
``mixed`` inputs (outturns for some values and projections for others, as an
engine's parameters hold them, or projections made after the base year,
each of them projected) do neither cleanly.

Everything here fails closed. It refuses a missing or non-positive actual,
one whose amount per count a float cannot hold at full precision, a base
or survey frame whose amount it cannot measure at full precision, a column
holding a value a float does not hold exactly, actuals
whose concept or period type differs between the two years, a frame
or method output for the wrong year, inputs that do not cover both years or
leave a total's concept undeclared, a total or index mapped to a column
whose growth between the two years is not a finite factor above the least
normal float, 2**-1022 (such a population growth is refused by uniform
growth, the one built-in method that applies it, as are weights it would
scale past a float's range or below its normal range, amounts it would
scale past its range or round below its normal range, and a column to scale
with a value a float does not hold exactly), a
series value,
population or actual value that is not a real number a float holds to one
part in 2**53, a series value that is not finite, a column value a float
does not hold exactly (dates, durations and strings included),
a quantity whose column the frame lacks
or whose filter column has missing values, a demographic projection whose
years do not carry exactly the same cells in the same order
(:func:`_check_same_cells`), a series mapped to a column of the frame's
ids or group memberships (:func:`_require_unscaled_keys`), a NumPy array
subclass, structured array, date or duration given as a filter column or
written to a report, and a person a reweighting method
cannot place in a cell with a positive base-year count. When a method would
fit a row by an input, it refuses an input and an actual of the same kind
that measure one statistic of one series unless they are shown to grow
alike within :data:`SAME_SERIES_GROWTH_RTOL`, after allowing for rounding;
it also refuses a
quantity whose actuals change kind between the years. Growth corroborates a
declared identity and never establishes one: when the input a method would
fit is of one kind (outturn or projection) and grows as an actual of the
other (log growths that could be within :data:`SAME_SERIES_GROWTH_RTOL`,
allowing for rounding), the row stays held out and is flagged, since an independent forecast can be right.
Growth is compared and scored as a difference of logs of the levels, so a
factor out of a float's range keeps its precision; a frame's average grows
as its amount less its count, so a quotient that rounds below a float's
full precision keeps its growth too. A frame's count and amount are its
exact weighted sums, rounded once (:func:`measure_quantity`), so values
that cancel keep their precision. A method whose predicted target-year
level for a row (for an average, its amount or count) is zero, negative,
not finite or not measured at full precision has no error there, and its
summaries for that metric are incomplete: it is never ranked on fewer rows
than the others. A targeted row is never one:
its predicted log growth is within :data:`SAME_SERIES_GROWTH_RTOL` of its
input's, and its input's of its actual's, whose levels are finite and
positive, so its absolute log growth error is at most twice that, give or
take rounding.

The arithmetic contract. **A prediction is the method's float64 output, and
every quantity is measured on the stored values.**

**What the harness scores.** The harness scores each candidate method as the
method computes it: the weights it fits, the factors it computes and the
values it scales, each rounded as that method rounds it.

* ``static_aging_method`` is scored as
  :mod:`microcosm.calibrate.static_aging`'s ``static_aging`` and ``frame_for``
  compute it, factors included.
* ``uniform_growth``, which this module implements, computes each factor it
  applies from the levels the harness holds, and rounds it once:

  * P_t/P_b for every weight;
  * I_t/I_b for an index;
  * for a total, T_t·P_b/(T_b·P_t) per capita (``uniform_per_capita``), or
    T_t/T_b in aggregate (``uniform_aggregate``).

* In both methods, applying a factor to a weight or a value is the method's
  output. The harness composes no other factor.

**Rounding inside a method is the method's answer.** The harness does not
compare a method with an exact-arithmetic version of itself, so rounding
inside a method's output is not a harness error. That includes:

* a scaled value that rounding moves across a filter's cutoff;
* a unit whose net a method's per-value rounding moves across zero;
* a signed total that per-value rounding moves.

**How the harness measures** (``measure_quantity``, ``Filter.mask``,
``_measured_log_growth``, ``_LOG_ERROR``):

* A filter compares each stored value exactly, or refuses its column by name.
* A unit is a recipient when the exact sum of its stored values is positive.
  The harness decides that sign exactly.
* A count is the exact sum of the stored weights of the units the filters
  keep. For a quantity with amount columns, it counts only the kept units that
  are recipients.
* An amount is the exact sum, over every unit the filters keep, recipient or
  not, of its stored weight times each of its stored values.
* Each count and amount is rounded once to float64. An amount below the
  float's normal range that this rounding moves by more than
  ``MEASUREMENT_RTOL`` (1e-12 of it) is refused on a base or survey frame
  where the quantity scores its amount or average, and unscored (NaN), with
  the average read from it, on a prediction.
* A measured average is its amount over its count, rounded once, and NaN when
  the count is 0. A growth is log|target| − log|base| in float64 when both
  levels are finite, nonzero and of one sign, and NaN otherwise.
* A measured average's growth, from the base frame to a prediction, is its
  amount's growth less its count's. An actual's average, given or derived as
  the exact quotient of its amount and count rounded once (``Actual``,
  ``actuals_from_frame``), grows as the log ratio of that level.
* Each log is the platform's ``math.log``, taken to be within four units of
  2**−43, the last place of a log near its largest magnitude (``_LOG_ERROR``).
  The tolerance tests allow for that (``_LOG_ERROR``, ``_GROWTH_ERROR``).

**What the harness refuses.** A method's arithmetic that leaves the float's
range is refused by name, as before:

* static aging's factor for a total whose arithmetic passes below the least
  normal float (2**−1022), or that is not above it
  (``_require_normal_factors``);
* a series growth that is not a finite factor above 2**−1022
  (``_require_full_growths``, and ``ProjectionInputs.require_years`` on a
  run), and, in uniform growth, a population growth or a column's factor that
  is not one;
* in both methods, a value scaled past a float's range or rounded below its
  normal range (``_scaling_loses``);
* in uniform growth, a weight scaled past a float's range or below its normal
  range, or a weight total past its range.

An infinite level that a growth reads is refused on a base frame or an actual,
and unscored (NaN) on a prediction. A measured average's growth reads its
amount and count, so a measured average outside a float's range still has its
growth scored.

**In scope for review:**

* a measurement that differs from this description;
* a factor, growth or scaled value outside the float's range that is neither
  refused nor unscored;
* a false refusal;
* a math or documentation error;
* a wrong answer from any other cause.

**Out of scope:** rounding within a method's output, however a filter cutoff,
a recipient test or a cancelling net amplifies it.

What the harness reads, and what it trusts. Where a caller's values enter
(the constructors of its classes, :func:`backcast`,
:func:`actuals_from_frame`, :func:`measure_quantity`,
:func:`require_cell_coverage`, :func:`uniform_growth` and
:func:`static_aging_method`), a number is read only when its type is
exactly a Python ``bool``, ``int``, ``float``, ``Fraction`` or ``Decimal``,
or one of NumPy's own boolean, integer or float scalar types, matched by
identity (a membership test would let a type's own class answer it); a
subclass of any of them is refused, since its own operations could give
another value on each read. A Fraction is read as the number its parts
hold, in lowest terms. A string of any ``str`` type (NumPy's ``str_``
among them) is read as its characters, through ``str``'s own method,
before it is checked, compared or tested for emptiness, so a subclass's
comparison, hash or ``repr`` never decides it; a method's ``cell_series``
that is both a string and a mapping is read as one name. A year is read only as an integer of
those types. Each input mapping or collection is read once and stored as
read: series names as strings, years as integers, values as the floats the
checks read, and a series value the harness cannot read as a description
of it that no method can read as a number. :func:`static_aging_method`
collects every keyword before binding any, each name read as its
characters, and reads each setting once as the value both the fit and the
description use: a string; True, False or None; an integer of those types;
or another real number of those types, as the nearest float (an infinity
or NaN as itself, for the fitter to judge; a value no float holds to one
part in 2**53, or a signalling decimal NaN, is refused). A setting of any
other type is refused. It reads each column the inputs map to a series as
floats before static aging scales it, refusing a value that is not finite
or that a float does not hold exactly, refuses a frame whose cell columns
static aging would match to the cells other than exactly
(:func:`_require_exact_cells`), and after the fit refuses a column whose
factor would scale a value past a float's range or round one below its
normal range (:func:`_scaling_loses`), as uniform growth does, and a
column whose factor for a total static aging computed through a value
below a float's least normal value, or that is not above it
(:func:`_require_normal_factors`). Called on its own, either method
refuses a mapped series whose growth is not a finite factor above that
value (:func:`_require_full_growths`), as a run does before any method.
The harness's own classes (:class:`Actual`,
:class:`ActualSet`, :class:`Quantity`, :class:`Filter`, :class:`Source`,
:class:`ProjectionInputs`, :class:`ProjectionMethod`,
:class:`MethodOutput`) and the demographic and series projection classes
are read only as themselves: a subclass of any of them is refused, since
its methods could read otherwise than its fields, except an
:class:`ActualSet` subclass, which :func:`backcast` reads once, through its
iteration, into an :class:`ActualSet`. A method's output is read once. A
column of a pandas type NumPy does not store is read value by value, as
iterating it gives them (:func:`_column_values`), so a sparse column of
dates is read as dates, not as the counts of their ticks. A frame's ids
and group memberships must be integers (:func:`_id_values`; a float id, a
whole one included, is refused where members are matched to their groups,
and counts as another row where a projected frame is compared with the
base frame) and are compared exactly, whatever their
integer types or pandas column types (sparse, nullable, categorical,
Arrow): as NumPy stores them when it does, otherwise value by value, each
as a Python integer. The frame's own weights are placed by
microcosm-frame, which matches ids as NumPy compares them (an int64 with
a uint64, or a pandas column converted to floats, through floats). A
frame whose match differs from the exact one for any of its groups is
refused wherever the harness reads its weights, stored weights and
another group's included, and before static aging runs: the frame's own
operations, static aging's reads of each mapped column's entity among
them, go through that match, and the harness refuses the frame rather
than track which read goes through which group. Past those entry points
the harness reads values it has already checked: a direct call to a query
method (:meth:`ActualSet.years`, :meth:`ProjectionInputs.input_series`
and the like) takes its arguments as given.

These rules cover values of Python's built-in types and of NumPy's and
pandas': where the harness reads a number, a year or one of its own
classes, a type outside the set it allows is refused, by the value's
exact type, and a string of any ``str`` type is read through ``str``'s
own method. Outside them are objects whose own
methods misreport their value (string subclasses that are mappings, a
``__str__`` with side effects, values that print as one number and
multiply as another, a lying ``__hash__``), keyword aliasing through a
key's ``__eq__`` (Python binds a keyword to a named parameter by the
keyword's own equality, before any harness code runs), and a harness
object built around its constructor. The harness trusts the code it runs
and the containers it is given (the method callables and what they report,
the collections and mappings, the frame with its tables, labels, schema
and weights, and the projection classes, which convert what they store):
it validates the values they hold, not their methods. It does not guard
against a value changed after it was given.
"""

from __future__ import annotations

import math
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.calibrate.static_aging import COUNT as CELL_COUNT
from microcosm.calibrate.static_aging import (
    DemographicProjection,
    SeriesProjection,
    _cell_masks,
    static_aging,
)
from microcosm.frame import Frame, MassChange, SignedScale, Weights, apply_scale

__all__ = [
    "AVERAGE",
    "AMOUNT",
    "COUNT",
    "FORECAST",
    "ACTUAL_KINDS",
    "DEMOGRAPHICS_INPUT",
    "HELD_OUT",
    "METRICS",
    "MIXED",
    "OUTTURN",
    "POPULATION_INPUT",
    "PROJECTION",
    "REALIZED",
    "MEASUREMENT_RTOL",
    "SAME_SERIES_GROWTH_RTOL",
    "TARGETED",
    "VINTAGES",
    "Actual",
    "ActualSet",
    "BackcastInputError",
    "BackcastResult",
    "Filter",
    "MethodOutput",
    "ProjectionInputs",
    "ProjectionMethod",
    "Quantity",
    "Source",
    "actuals_from_frame",
    "backcast",
    "backcast_markdown",
    "backcast_report",
    "measure_quantity",
    "require_cell_coverage",
    "static_aging_method",
    "uniform_growth",
]

COUNT = "count"
AMOUNT = "amount"
AVERAGE = "average"
METRICS = (COUNT, AMOUNT, AVERAGE)

REALIZED = "realized"
FORECAST = "forecast"
MIXED = "mixed"
VINTAGES = (REALIZED, FORECAST, MIXED)

TARGETED = "targeted"
HELD_OUT = "held_out"

#: What an actual reports: a published outturn, or a projection of the year
#: (a CBO baseline, say). Summaries score outturns; rows against a projection are
#: summarized apart as comparisons with that projection.
OUTTURN = "outturn"
PROJECTION = "projection"
ACTUAL_KINDS = (OUTTURN, PROJECTION)

#: Input slots of :class:`ProjectionInputs` besides its named totals. A slot,
#: not a series identifier, carries the vintage, so a realized input and a
#: projected one can share a series.
DEMOGRAPHICS_INPUT = "demographics"
POPULATION_INPUT = "population"

#: Tolerance within which two growth rates from one series agree: their log
#: growths, ``log(target) - log(base)`` from the levels, differ by at most
#: this, about a relative 1e-9 in the growth factor. Growth is compared, and
#: scored, as a difference of logs, so a factor too small or too large for a
#: float keeps its precision. The logs are read from floats, so a fit or an
#: identity passes only when the computed difference, plus a bound on its
#: rounding (:data:`_GROWTH_ERROR`, or :data:`_LOG_ERROR` per log of a
#: ratio), is within it, and so holds in exact arithmetic; a flag asking a
#: reader to check provenance is raised whenever the difference could be
#: within it.
SAME_SERIES_GROWTH_RTOL = 1e-9

#: A bound on how far a log of a ratio of two floats, ``log(a) - log(b)``,
#: can lie from the exact log of their ratio. A log of a positive finite
#: float is below 745 in magnitude, where a unit in the last place is
#: 2**-43; each log is taken to be within four such units (generously: a
#: correctly rounded log is within half of one), and their difference,
#: below 2**11, rounds by at most another 2**-43 or so. Ten units of
#: 2**-43 is about 1.14e-12.
_LOG_ERROR = 10 * 2.0**-43

#: A bound on how far the difference of two log growths the harness
#: compares can lie from the difference of the exact growths. A growth is
#: of two levels, an average's of four (its amount's and its count's): at
#: most eight levels, each within a relative 1e-12 of the value it stands
#: for (an input or an actual within one part in 2**53 of the number given,
#: a measured level within :data:`MEASUREMENT_RTOL` of its exact sum, or
#: not read), so each log within 1.000001e-12: 8.000008e-12. The eight logs
#: are within four units of 2**-43 each and the seven differences round by
#: at most 2**-41 each: 60 units of 2**-43, 6.82e-12. The sum, 1.49e-11, is
#: rounded up.
_GROWTH_ERROR = 2e-11

#: Frame metadata keys that say which year a frame describes. The harness
#: sets ``projection_year``; static aging's ``frame_for`` sets
#: ``static_aging_year``.
PROJECTION_YEAR_KEYS = ("projection_year", "static_aging_year")
BASE_YEAR_KEYS = (*PROJECTION_YEAR_KEYS, "time_period", "period", "data_year")

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

TABLE_COLUMNS = (
    "method",
    "quantity",
    "family",
    "entity",
    "metric",
    "role",
    "base_year",
    "target_year",
    "predicted_base",
    "actual_base",
    "predicted",
    "actual",
    "level_ratio_base",
    "level_ratio",
    "predicted_growth",
    "actual_growth",
    "growth_ratio",
    "log_growth_error",
    "constituents_fitted",
    "same_growth_other_kind",
    "same_growth_part_of_total",
    "actual_kind",
    "level_comparable",
    "period",
    "series",
    "vintage",
    "source_url",
)


class BackcastInputError(ValueError):
    """A backcast input is missing, inconsistent or for the wrong year."""


# --------------------------------------------------------------------------
# Scored quantities
# --------------------------------------------------------------------------


def _shown(value: Any) -> str:
    """``repr(value)``, or its type's name when its ``repr`` fails, so an
    error names what was given without raising another."""
    try:
        return repr(value)
    except Exception:  # noqa: BLE001 - any failure falls back to the type.
        return f"a {type(value).__name__}"


def _text(value: Any) -> str | None:
    """``value`` read as its characters, a plain string, when it is a string;
    None otherwise. A subclass's own methods never run: its comparison, hash,
    ``repr`` or ``__str__`` could each say something else."""
    return str.__str__(value) if isinstance(value, str) else None


#: Types whose ``repr`` names what a value is.
_PLAIN_TYPES = (str, bytes, int, float, complex, bool, type(None), Fraction, Decimal)


def _is_one_of(kind: Any, types: tuple[type, ...]) -> bool:
    """Whether ``kind`` is one of ``types``, compared by identity. A membership
    test (``kind in types``) would ask ``kind``'s own class, its metaclass, to
    hash or compare it, and a metaclass can answer that a subclass of ``int``
    is NumPy's int64."""
    return any(kind is member for member in types)


def _typed(value: Any) -> str:
    """``value`` as :func:`_shown` names it, with its type when it is a
    subclass of a built-in number or string type, a ``Fraction`` or a
    ``Decimal``, whose ``repr`` would read as that type's (an ``int``
    subclass holding 2023 shows as 2023). NumPy's own scalars name
    themselves. Like :func:`_shown`, it never raises."""
    shown = _shown(value)
    try:
        kind = type(value)
        if (
            not _is_one_of(kind, _PLAIN_TYPES)
            and not issubclass(kind, np.generic)
            and issubclass(kind, (str, bytes, int, float, complex, Fraction, Decimal))
        ):
            return f"{shown} (a {kind.__name__})"
    except Exception:  # noqa: BLE001 - a failure leaves the value as shown.
        pass
    return shown


def _read_collection(
    value: Any,
    what: str,
    error: type[Exception] = ValueError,
    *,
    names: bool = True,
    item: str = "column name",
) -> tuple[Any, ...]:
    """``value`` read once into a tuple, so a one-shot iterable is checked as
    what is stored.

    A declaration that takes a collection refuses one string or bytes-like
    value (which would read as its characters or bytes), a mapping (which
    would read as its keys, its values dropped) and anything not iterable.
    A set of strings is stored sorted. With ``names``, every item is a
    non-empty string (an ``item``) named once: a collection of columns or
    cells is a set, and a repeat would measure another statistic under the
    same names.
    """
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        raise error(f"{what} is a sequence, not one string: {_shown(value)}.")
    if isinstance(value, Mapping):
        raise error(
            f"{what} is a sequence, not a mapping; a mapping would read as its "
            f"keys: {_shown(value)}."
        )
    try:
        iterator = iter(value)
    except TypeError as failure:
        raise error(f"{what} is a sequence, not {_shown(value)}.") from failure
    # An error raised while reading the items is the iterable's own, and
    # propagates as itself.
    items = tuple(iterator)
    # Strings are kept as plain strings, read before anything compares or
    # orders them, so a subclass's own comparison or repr never decides one.
    items = tuple(
        str.__str__(entry) if isinstance(entry, str) else entry for entry in items
    )
    if isinstance(value, (set, frozenset)) and all(
        isinstance(entry, str) for entry in items
    ):
        # An unordered collection is stored in a fixed order, so the report
        # names it the same way on every run.
        items = tuple(sorted(items))
    if names:
        invalid = [entry for entry in items if not (isinstance(entry, str) and entry)]
        if invalid:
            # Each value is shown on its own, so one whose repr fails is named
            # by its type and the refusal is still the declaration's.
            shown = ", ".join(_shown(entry) for entry in invalid)
            raise error(f"{what} holds a value that is not a {item}: {shown}.")
        repeated = sorted({entry for entry in items if items.count(entry) > 1})
        if repeated:
            raise error(f"{what} names {repeated} more than once.")
    return items


@dataclass(frozen=True)
class Filter:
    """Keep the units whose ``column`` value passes every given condition.

    :meth:`mask` reads a column as :func:`_given_values` admits it and
    compares each stored value exactly. Allowed values match boolean,
    integer, float and fixed-width text (``U``) arrays, and object arrays
    value by value. Bounds compare boolean, integer and float arrays, and
    object arrays of numbers. A missing value is refused. So is a column a
    condition cannot compare, by name: NumPy's variable-width strings
    (``StringDType``) under any condition; bytes, complex numbers, dates and
    durations; and text against a bound.

    Attributes:
        column: A column on the quantity's entity table.
        values: Allowed values, or ``None`` for any value.
        low, high: Inclusive numeric bounds, or ``None`` for no bound.
    """

    column: str
    values: tuple[Any, ...] | None = None
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        column = _text(self.column)
        if not column:
            raise ValueError(
                f"A filter's column is a non-empty string, not {_shown(self.column)}."
            )
        object.__setattr__(self, "column", column)
        if self.values is None and self.low is None and self.high is None:
            raise ValueError(f"Filter on {_shown(self.column)} sets no condition.")
        if self.values is not None:
            object.__setattr__(
                self,
                "values",
                _read_collection(
                    self.values, f"Filter on {_shown(self.column)} values", names=False
                ),
            )
            if not self.values:
                # A filter nothing can pass would count no unit, silently.
                raise ValueError(f"Filter on {self.column!r} allows no value.")
            # Each allowed value is one a unit's value can equal: a string,
            # a boolean or a number read exactly (:func:`_member_key`).
            for value in self.values:
                try:
                    key = _member_key(value)
                except TypeError as error:
                    raise ValueError(
                        f"Filter on {_shown(self.column)} allows a value it "
                        f"cannot compare: {error}."
                    ) from error
                if key is None:
                    raise ValueError(
                        f"Filter on {_shown(self.column)} allows a missing value, "
                        f"{_shown(value)}, which no unit can hold."
                    )
        # A bound is a number a float holds exactly, so no unit passes or
        # fails a bound only because the bound rounded (2**53 + 1 would be
        # compared as 2**53).
        for label in ("low", "high"):
            bound = getattr(self, label)
            if bound is None:
                continue
            exact = None if _is_one_of(type(bound), (bool, np.bool_)) else _exact(bound)
            try:
                held = float(exact) if exact is not None else math.nan
            except OverflowError:
                held = math.nan
            if exact is None or not math.isfinite(held) or Fraction(held) != exact:
                raise ValueError(
                    f"Filter on {_shown(self.column)} has {label} "
                    f"{_shown(bound)}, not a finite number a float holds exactly."
                )
            object.__setattr__(self, label, held)
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError(f"Filter on {_shown(self.column)} has low above high.")

    def mask(self, values: np.ndarray) -> np.ndarray:
        values = _given_values(values)
        if values.dtype.kind == "T":
            # NumPy's variable-width strings (StringDType) are refused by
            # name, before the missing-value check: a missing marker
            # (``na_object``) that is itself a string reads as that text, so
            # neither check could tell a missing value from a value.
            raise BackcastInputError(
                f"Filter on {self.column!r} cannot compare a NumPy StringDType "
                f"array ({values.dtype}): pass fixed-width text, an object "
                "array, a list or a pandas column."
            )
        missing = int(np.count_nonzero(_missing(values)))
        if missing:
            # NaN, None, NA or NaT passes no bound and matches no allowed
            # value: refused here, for every caller, rather than dropped.
            raise BackcastInputError(
                f"Filter on {self.column!r} has {missing} missing values in its "
                "column; a filter would silently drop them."
            )
        keep = np.ones(len(values), dtype=bool)
        try:
            if self.values is not None:
                keep &= _isin_exactly(values, self.values)
            if self.low is not None:
                keep &= _compare_exactly(values, self.low, at_least=True)
            if self.high is not None:
                keep &= _compare_exactly(values, self.high, at_least=False)
        except TypeError as error:
            # A column of complex numbers, dates or durations, or a string
            # against a bound: refused by name, as the harness refuses other
            # inputs it cannot read.
            raise BackcastInputError(
                f"Filter on {self.column!r} cannot compare a value of its column "
                f"with its bounds or allowed values: {error}"
            ) from error
        return keep

    def describe(self) -> str:
        parts = []
        if self.values is not None:
            parts.append(f"in {list(self.values)}")
        if self.low is not None:
            parts.append(f">= {self.low:g}")
        if self.high is not None:
            parts.append(f"<= {self.high:g}")
        return f"{self.column} " + " and ".join(parts)


def _given_values(values: Any) -> np.ndarray:
    """Values to filter, as given. A one-dimensional NumPy array, of that
    class exactly and neither structured nor void, is read as stored and a pandas column
    by :func:`_column_values`; a list or tuple becomes an object array of
    its elements as given, since NumPy would convert a mixed sequence to one
    type first (2**53 + 1 beside a float reads as 2**53). Anything else is
    refused: a subclass of NumPy's array (a masked array, whose mask the
    missing-value check would not read, a matrix), a structured, void or
    multi-dimensional array, and a string, mapping, set or table, which
    iterating would read as characters, keys or labels."""
    if type(values) is np.ndarray and values.ndim == 1 and values.dtype.kind != "V":
        return values
    if isinstance(values, pd.Series):
        return _column_values(values)
    if type(values) in (list, tuple):
        return _object_array(list(values))
    raise BackcastInputError(
        f"A filter reads a one-dimensional NumPy array, a pandas column, a "
        f"list or a tuple, not a {type(values).__name__}"
        + (
            f" of {values.ndim} dimension(s) and type {values.dtype}"
            if isinstance(values, np.ndarray)
            else ""
        )
        + "."
    )


def _missing(values: np.ndarray) -> np.ndarray:
    """Which values are missing: None, NA, NaT or a NaN, a signalling
    decimal NaN among them (pandas' own test raises on one)."""
    try:
        return np.asarray(pd.isna(values), dtype=bool)
    except InvalidOperation:
        return np.array(
            [
                value.is_nan() if type(value) is Decimal else bool(pd.isna(value))
                for value in values
            ],
            dtype=bool,
        )


def _object_array(items: Sequence[Any]) -> np.ndarray:
    """``items`` as a one-dimensional object array, each element as given."""
    array = np.empty(len(items), dtype=object)
    array[:] = items
    return array


def _member_key(value: Any) -> tuple[str, Any] | None:
    """The value a membership test compares, the same for a unit's value and
    an allowed or cell value: a string as its characters, a number of a type
    :func:`_exact` reads by its exact value (a boolean as 0 or 1), and an
    infinity of a float or decimal type by its sign. None for a missing
    value (None, pandas' NA or NaT, or a float or decimal NaN), which matches
    nothing. Anything else (NumPy's NaT among them, a date)
    raises TypeError, naming it: a complex number, a date, a duration, a
    byte string, a subclass of a number type, or a decimal whose adjusted
    exponent passes :data:`_DECIMAL_EXPONENT_LIMIT` (its exact value is not
    built, and no other reading of it would be exact)."""
    if isinstance(value, str):
        return ("text", str.__str__(value))
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    exact = _exact(value)
    if exact is not None:
        return ("number", exact)
    kind = type(value)
    if kind is float or _is_one_of(kind, _NUMPY_FLOAT_TYPES):
        # Not finite: NaN, or an infinity.
        return None if value != value else ("infinity", bool(value > 0))
    if kind is Decimal:
        if value.is_nan():
            return None
        if value.is_infinite():
            return ("infinity", value > 0)
        raise TypeError(
            f"{_shown(value)} is a decimal whose adjusted exponent passes "
            f"{_DECIMAL_EXPONENT_LIMIT}, which is not compared exactly"
        )
    raise TypeError(
        f"{_shown(value)} is not a string or a real number of a type the harness reads"
    )


def _member_codes(
    values: np.ndarray, keys: Sequence[tuple[str, Any] | None]
) -> np.ndarray:
    """For each value, the position in ``keys`` of the one it equals
    (:func:`_member_key`), or -1. ``keys`` are distinct; a None key matches
    nothing. An integer or boolean column is looked up among the keys that
    are whole numbers in its type's range, each as that type; a float column
    among the numbers a float holds exactly and the infinities; a string
    column among the strings; each vectorized, so no value is rounded. An
    object column, or a float column wider than a float, is read value by
    value (:func:`_member_key`; one it cannot read raises TypeError). A
    column of another type (complex numbers, dates, durations, byte strings)
    raises TypeError."""
    kind = values.dtype.kind
    if kind == "f" and values.dtype.itemsize > 8:
        values, kind = _object_array(list(values)), "O"
    codes = np.full(len(values), -1, dtype=np.int64)
    if kind == "O":
        index = {key: at for at, key in enumerate(keys) if key is not None}
        for row, value in enumerate(values):
            key = _member_key(value)
            if key is not None:
                codes[row] = index.get(key, -1)
        return codes
    typed: list[Any] = []
    positions: list[int] = []
    if kind in "biu":
        if kind == "b":
            values = values.astype(np.int8)
        info = np.iinfo(values.dtype)
        for at, key in enumerate(keys):
            if key is not None and key[0] == "number":
                exact = key[1]
                if exact.denominator == 1 and info.min <= exact.numerator <= info.max:
                    typed.append(int(exact.numerator))
                    positions.append(at)
        lookup = np.array(typed, dtype=values.dtype)
    elif kind == "f":
        if values.dtype.itemsize < 8:
            values = values.astype(np.float64)
        for at, key in enumerate(keys):
            if key is None or key[0] == "text":
                continue
            if key[0] == "infinity":
                typed.append(math.inf if key[1] else -math.inf)
                positions.append(at)
                continue
            try:
                held = float(key[1])
            except OverflowError:
                continue
            if Fraction(held) == key[1]:
                typed.append(held)
                positions.append(at)
        lookup = np.array(typed, dtype=np.float64)
    elif kind == "U":
        # NumPy drops a string's trailing NULs when it stores it, so no
        # value of a string column equals a key that ends in one.
        for at, key in enumerate(keys):
            if key is not None and key[0] == "text" and not key[1].endswith("\x00"):
                typed.append(key[1])
                positions.append(at)
        lookup = np.array(typed, dtype=str)
    else:
        raise TypeError(
            f"its values are {values.dtype}, which membership does not read"
        )
    if not len(lookup) or not len(values):
        return codes
    order = np.argsort(lookup, kind="stable")
    ordered = lookup[order]
    at = np.minimum(np.searchsorted(ordered, values), len(ordered) - 1)
    hit = ordered[at] == values
    codes[hit] = np.asarray(positions, dtype=np.int64)[order[at[hit]]]
    return codes


def _isin_exactly(values: np.ndarray, allowed: tuple[Any, ...]) -> np.ndarray:
    """Whether each value is one of ``allowed``, compared exactly and alike
    on both sides (:func:`_member_key`, :func:`_member_codes`): a string
    equals only the same string, a number only the same exact value, and
    neither is rounded to a float first (pandas compares an integer column
    with a float as floats, so 2**53 + 1 would match 2**53.0). A value of
    either side that is neither raises TypeError, naming it."""
    keys = list(dict.fromkeys(_member_key(value) for value in allowed))
    return _member_codes(values, keys) >= 0


def _compare_exactly(values: np.ndarray, bound: float, *, at_least: bool) -> np.ndarray:
    """``values >= bound`` (or ``<=``) compared exactly. NumPy compares an
    integer column with a float bound as floats, rounding an integer past
    2**53 first, so an integer or boolean column is compared with the
    bound's integer edge in its own type instead (every unit, or none, when
    the edge lies outside the type's range). An object column, or a float
    column wider than a float, is compared value by value: a number by its
    exact value (NumPy would round a boxed integer to a float first), an
    infinity or a decimal past a float's range as given. A float column
    narrower than a float is compared as float64: NumPy would round the
    bound to the column's type, so a bound of 1 + 2**-40 would keep a
    float32 1.0. Only ordered real numbers are compared: a column of
    complex numbers, dates, durations or strings, or an object column
    holding one, raises TypeError (NumPy orders complex numbers by their
    real part)."""
    kind = values.dtype.kind
    if kind == "f" and values.dtype.itemsize > 8:
        values, kind = _object_array(list(values)), "O"
    if kind == "f":
        if values.dtype.itemsize < 8:
            values = values.astype(np.float64)
        return values >= bound if at_least else values <= bound
    if kind == "O":
        edge = Fraction(bound)
        kept = []
        for value in values:
            exact = _exact(value)
            if exact is not None:
                kept.append(exact >= edge if at_least else exact <= edge)
            elif type(value) is Decimal:
                # Compared with the bound's exact value as a decimal, so the
                # result is the same whatever the caller's decimal context
                # traps (comparing a decimal with a float signals
                # FloatOperation).
                limit = Decimal.from_float(bound)
                kept.append(bool(value >= limit if at_least else value <= limit))
            elif (
                type(value) is float or _is_one_of(type(value), _NUMPY_FLOAT_TYPES)
            ) and math.isinf(value):
                kept.append(bool(value >= bound if at_least else value <= bound))
            else:
                raise TypeError(f"{_shown(value)} is not an ordered real number")
        return np.array(kept, dtype=bool)
    if kind == "b":
        values = values.astype(np.int8)
    elif kind not in "iu":
        raise TypeError(f"its values are {values.dtype}, which a bound does not order")
    edge = math.ceil(bound) if at_least else math.floor(bound)
    info = np.iinfo(values.dtype)
    if edge > info.max:
        return np.full(len(values), not at_least)
    if edge < info.min:
        return np.full(len(values), at_least)
    typed = values.dtype.type(edge)
    return values >= typed if at_least else values <= typed


@dataclass(frozen=True)
class Quantity:
    """A quantity the projected frame predicts and an actual can score.

    Attributes:
        name: Unique name; actuals refer to it.
        family: Source family for grouping (for example ``"ssa"``).
        entity: The unit counted and summed over (``"person"``,
            ``"tax_unit"``, ...).
        metrics: Which of ``count``, ``amount`` and ``average`` to score.
            ``count`` is the weighted number of units with a positive amount
            (or passing the filters, when there are no amount columns);
            ``amount`` is the weighted sum of the amount over the filtered
            units; ``average`` is ``amount / count``.
        amount_columns: Columns summed per unit. A group-entity column
            broadcasts to persons for a person quantity; a person column sums
            to the group for a group quantity.
        filters: Conditions on the entity's own columns.
        count_margin: Person columns whose joint cells decide the count. No
            count is targeted through them: under a reweighting method whose
            cells include all of them and fit each cell's growth, from the
            series and kind the actual reports, with every person it counts
            in a selected cell, the count is held out and marked
            ``constituents_fitted``. Empty when no demographic margin decides
            it. Only
            a person count with no amount columns, whose filters read only
            these columns, can name one: anything else is not a sum of cells.
        description: Free text for the report.
    """

    name: str
    family: str
    entity: str
    metrics: tuple[str, ...]
    amount_columns: tuple[str, ...] = ()
    filters: tuple[Filter, ...] = ()
    count_margin: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        # Read as its characters before it is checked, so a subclass's own
        # length or repr never decides it.
        name = _text(self.name)
        if not name:
            raise ValueError(
                "Quantity.name must be a non-empty string: "
                f"{_typed(self.name if name is None else name)}."
            )
        object.__setattr__(self, "name", name)
        for label in ("family", "entity", "description"):
            plain = _text(getattr(self, label))
            if plain is None:
                raise ValueError(
                    f"Quantity {self.name!r} {label} is a string, not "
                    f"{_shown(getattr(self, label))}."
                )
            object.__setattr__(self, label, plain)
        # Each sequence is read once, so a one-shot iterable is checked as
        # what is stored. The amount sums each column as often as it is
        # named, while a total's statistic is a set of columns: a repeat
        # would measure another statistic under the same names.
        what = f"Quantity {self.name!r}"
        # Each metric is a name, read as its characters and named once, so
        # its own comparison or hash never picks another metric's value.
        metrics = _read_collection(self.metrics, f"{what} metrics", item="metric")
        amount_columns = _read_collection(self.amount_columns, f"{what} amount_columns")
        filters = _read_collection(self.filters, f"{what} filters", names=False)
        count_margin = _read_collection(self.count_margin, f"{what} count_margin")
        if not all(type(condition) is Filter for condition in filters):
            shown = ", ".join(_shown(c) for c in filters if type(c) is not Filter)
            raise ValueError(
                f"{what} filters holds a value that is not a Filter: {shown}."
            )
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "amount_columns", amount_columns)
        object.__setattr__(self, "filters", filters)
        object.__setattr__(self, "count_margin", count_margin)
        if not metrics or len(set(metrics)) != len(metrics):
            raise ValueError(f"Quantity {self.name!r} needs distinct metrics.")
        unknown = sorted(set(metrics) - set(METRICS))
        if unknown:
            raise ValueError(f"Quantity {self.name!r} has unknown metrics {unknown}.")
        if not amount_columns and set(metrics) - {COUNT}:
            raise ValueError(
                f"Quantity {self.name!r} scores an amount or average but names "
                "no amount columns."
            )
        if self.count_margin:
            if self.amount_columns:
                raise ValueError(
                    f"Quantity {self.name!r} names a count margin and amount "
                    "columns; its count (units with a positive amount) is not a "
                    "sum of cells. Score the cell count as its own quantity."
                )
            outside = sorted({f.column for f in self.filters} - set(self.count_margin))
            if outside:
                raise ValueError(
                    f"Quantity {self.name!r} filters on {outside}, outside its "
                    f"count margin {list(self.count_margin)}."
                )

    def columns(self) -> tuple[str, ...]:
        """Every frame column the quantity reads."""
        return (*self.amount_columns, *(f.column for f in self.filters))


#: A frame's amount is measured at full precision when rounding its exact
#: value once to a float moves it by at most this fraction of it.
MEASUREMENT_RTOL = 1e-12

#: A product of two floats at least this large has a rounding error that a
#: float holds exactly (``math.fma``); below it, or past a float's range,
#: the products are summed exactly as integers instead (:func:`_weighted_sum`).
_EXACT_PRODUCT_FLOOR = 2.0**-968

#: The least normal float, exactly. A value at least this large rounds to a
#: float within one part in 2**53 of it; one below it may round by more.
_MIN_NORMAL = Fraction(sys.float_info.min)

#: A decimal whose adjusted exponent passes this, either way, is far past a float's
#: range or far below its least subnormal (about 5e-324). Its exact value
#: is not read: that would build an integer with as many digits as the
#: exponent (1e-999999999 from a JSON file).
_DECIMAL_EXPONENT_LIMIT = 400

#: NumPy's integer and float scalar types, by exact type: every one this
#: NumPy has (the set differs by platform; ``longdouble`` among them). They
#: are matched by identity (:func:`_is_one_of`).
_NUMPY_INTEGER_TYPES = tuple(
    dict.fromkeys(np.dtype(code).type for code in np.typecodes["AllInteger"])
)
_NUMPY_FLOAT_TYPES = tuple(
    dict.fromkeys(np.dtype(code).type for code in np.typecodes["Float"])
)

#: Every finite float times 2**1074 is an integer.
_FLOAT_SCALE_BITS = 1074

#: Every integer of magnitude below 2**53 is a float; past it, a float holds
#: only some.
_FLOAT_INTEGER_LIMIT = 2.0**53


def _scaled(value: float) -> int:
    """``value`` times 2**1074: an integer for every finite float."""
    numerator, denominator = value.as_integer_ratio()
    return numerator * ((1 << _FLOAT_SCALE_BITS) // denominator)


def _rounded(exact: int, bits: int) -> float:
    """``exact / 2**bits`` rounded once to the nearest float (Python divides
    integers with one correct rounding), or infinite of its sign past a
    float's range."""
    try:
        return exact / (1 << bits)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


def _exact(value: Any) -> Fraction | None:
    """A finite real scalar's exact value, read once. Only a value whose type
    is exactly a Python ``bool``, ``int``, ``float``, ``Fraction`` or
    ``Decimal``, or NumPy's own boolean, integer or float scalar type, is
    read: a subclass of any of them could report another value on each read
    (its conversions and accessors are its own), so it is not. None for
    anything else (a string, None, a missing value, a complex number, a date,
    a duration, which NumPy stores as an integer), for a value that is not
    finite, and for a decimal whose adjusted exponent passes
    :data:`_DECIMAL_EXPONENT_LIMIT` either way. NumPy's integers are read as
    Python integers, since comparing one with a float would first round it
    to a float."""
    kind = type(value)
    if kind is int:
        return Fraction(value)
    if kind is bool or kind is np.bool_ or _is_one_of(kind, _NUMPY_INTEGER_TYPES):
        return Fraction(int(value))
    if kind is Fraction:
        # Its parts, read once: integers, the denominator positive (a Fraction
        # built around other parts is not a fraction). The value is built
        # again from them, in lowest terms, so a Fraction whose parts were set
        # unreduced (2/2) is the number it holds and hashes and compares as 1.
        parts = (value.numerator, value.denominator)
        if type(parts[0]) is int and type(parts[1]) is int and parts[1] > 0:
            return Fraction(parts[0], parts[1])
        return None
    if kind is Decimal:
        if (
            value.is_finite()
            and value
            and abs(value.adjusted()) > _DECIMAL_EXPONENT_LIMIT
        ):
            return None
    elif kind is not float and not _is_one_of(kind, _NUMPY_FLOAT_TYPES):
        return None
    try:
        return Fraction(*value.as_integer_ratio())
    except (OverflowError, ValueError):
        return None


def _is_number_type(kind: Any) -> bool:
    """Whether ``kind`` is exactly one of the number types the harness reads:
    Python's ``bool``, ``int``, ``float``, ``Fraction`` or ``Decimal``, or
    NumPy's own boolean, integer or float scalar type (by identity)."""
    return (
        _is_one_of(kind, (bool, int, float, Fraction, Decimal, np.bool_))
        or _is_one_of(kind, _NUMPY_INTEGER_TYPES)
        or _is_one_of(kind, _NUMPY_FLOAT_TYPES)
    )


def _is_integer(value: Any) -> bool:
    """A Python or NumPy integer, by exact type (matched by identity): not a
    boolean, not a subclass (whose comparison and hash are its own), and not a
    NumPy
    duration, which NumPy stores as an integer count of its unit's ticks (a
    duration of 2023 years would otherwise pass for the year 2023)."""
    kind = type(value)
    return kind is int or _is_one_of(kind, _NUMPY_INTEGER_TYPES)


def _float_values(
    values: np.ndarray,
    column: str,
    purpose: str = "the amount would sum the rounded value",
) -> np.ndarray:
    """A column's values as floats, refused by name when one is not a finite
    real number or a float does not hold it exactly: an integer past 2**53,
    say, would be summed as the float nearest it, and two such values that
    cancel would lose what remains. A column of dates, durations, strings or
    complex numbers is refused whole; each value of an object column must be
    a real number whose exact value the float equals. ``purpose`` ends the
    refusal of a value a float rounds: what would use the rounded value."""
    values = np.asarray(values)
    kind = values.dtype.kind
    if kind not in "biufO":
        raise BackcastInputError(
            f"Column {column!r} holds a value that is not a real number a "
            f"float can hold: its values are {values.dtype}."
        )
    if kind == "O":
        # Each object is read by its own type before any conversion, so a
        # subclass's own conversion never runs; a missing or non-finite value
        # is refused below.
        for each in values:
            if _exact(each) is None and not _missing_or_infinite(each):
                kind_text = (
                    "a decimal far past a float's range or below its least subnormal"
                    if type(each) is Decimal
                    else "not a real number a float can hold"
                )
                raise BackcastInputError(
                    f"Column {column!r} holds {_typed(each)}, which is {kind_text}."
                )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            floats = values.astype(float)
    except (TypeError, ValueError, OverflowError, Warning) as error:
        raise BackcastInputError(
            f"Column {column!r} holds a value that is not a real number a "
            f"float can hold: {error}"
        ) from error
    if not np.isfinite(floats).all():
        raise BackcastInputError(f"Column {column!r} has non-finite values.")
    if kind in "bf" and values.dtype.itemsize <= 8:
        return floats
    if kind in "iu":
        # An integer a float does not hold is at least 2**53 in magnitude,
        # and so is the float it rounds to; tolist gives Python integers.
        past = np.flatnonzero(np.abs(floats) >= _FLOAT_INTEGER_LIMIT)
        given, held = values[past].tolist(), floats[past].tolist()
    else:
        # Objects, and floats wider than a float: each element as given.
        given, held = list(values), floats.tolist()
    for each, converted in zip(given, held, strict=True):
        exact = _exact(each)
        if exact is None:
            raise BackcastInputError(
                f"Column {column!r} holds {_shown(each)}, which is not a real "
                "number a float can hold."
            )
        if exact != Fraction(converted):
            raise BackcastInputError(
                f"Column {column!r} holds {_shown(each)}, which a float holds "
                f"only as {converted!r}; {purpose}."
            )
    return floats


def _missing_or_infinite(value: Any) -> bool:
    """A missing value, or a float or decimal NaN or infinity: the values
    :func:`_float_values` refuses as missing or not finite."""
    kind = type(value)
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if kind is float or _is_one_of(kind, _NUMPY_FLOAT_TYPES):
        return not math.isfinite(value)
    return kind is Decimal and not value.is_finite()


def _column_values(column: pd.Series) -> np.ndarray:
    """A column's values as an array, without pandas converting them first.
    A column NumPy stores is returned as stored. A column of another pandas
    type (sparse, nullable, categorical, Arrow) is returned as an object
    array of the values iterating it gives, which the checks read one by
    one: converted whole, it may be rounded first (a sparse uint64 column
    whose fill value is a Python integer converts to floats, rounding values
    past 2**53), and a sparse column of dates or durations converts to the
    integer counts of their ticks, which would pass for numbers. Iterated,
    a date is a date and a duration a duration, which every reader
    refuses."""
    if isinstance(column.dtype, np.dtype):
        return column.to_numpy()
    return _object_array(list(column.array))


def _comparable_ids(
    ids: np.ndarray, members: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ids and member ids of two different types, as one type that compares
    them exactly: two integer types as int64 or uint64 when every value of
    both fits, otherwise as Python values. NumPy compares an int64 with a
    uint64 as floats, so ids past 2**53 would round together."""
    if set(ids.dtype.kind + members.dtype.kind) <= set("iu"):
        for common in (np.int64, np.uint64):
            info = np.iinfo(common)
            if all(
                not len(values)
                or (info.min <= int(values.min()) and int(values.max()) <= info.max)
                for values in (ids, members)
            ):
                return ids.astype(common), members.astype(common)
    return ids.astype(object), members.astype(object)


def _row_positions(ids: np.ndarray, members: np.ndarray, group: str) -> np.ndarray:
    """Each member id's row position among ``ids``, matched exactly, or refused
    by name when one has no row. Ids of two types are compared as one type
    that holds both exactly (:func:`_comparable_ids`); a member past every
    id is no match, not an index error."""
    if ids.dtype != members.dtype:
        ids, members = _comparable_ids(ids, members)
    matched = False
    positions = np.zeros(0, dtype=np.intp)
    try:
        if len(ids):
            order = np.argsort(ids, kind="stable")
            found = np.minimum(np.searchsorted(ids[order], members), len(ids) - 1)
            positions = order[found]
        matched = len(positions) == len(members) and bool(
            np.array_equal(ids[positions], members)
        )
    except TypeError:
        matched = False
    if not matched:
        raise BackcastInputError(f"Every person must belong to a {group} row.")
    return positions


def _id_values(column: pd.Series, name: str = "An id column") -> np.ndarray:
    """An id or membership column's values as integers, which compare
    exactly. A column NumPy stores as integers is returned as stored. Any
    other column (an object column, or a sparse, nullable, categorical or
    Arrow one) is read value by value (:func:`_column_values`), and each
    value must be a Python or NumPy integer by exact type
    (:func:`_is_integer`), read as a Python integer: converted whole, a
    sparse uint64 column with a gap rounds ids past 2**53 to floats, and
    NumPy compares a uint64 scalar with an int64 one as floats. Any other
    value is refused, named by ``name``: a boolean; a float of any width,
    one that holds a whole number included (on some platforms NumPy's long
    double is a float64, so a long double id and an integer one past 2**53
    compare as equal when they are not); a decimal or fraction; a date or
    duration, which NumPy stores as an integer count of its ticks; a
    string; a missing value. microcosm-frame's unit builders assign int64
    ids, so a frame they build passes."""
    values = _column_values(column)
    kind = values.dtype.kind
    if kind in "iu":
        return values
    if kind == "O":
        bad = [value for value in values if not _is_integer(value)]
        if not bad:
            return _object_array([int(value) for value in values])
        shown = ", ".join(_typed(value) for value in bad[:3])
        raise BackcastInputError(
            f"{name} holds ids that are not integers: {shown}. Ids and "
            "memberships are Python or NumPy integers."
        )
    raise BackcastInputError(
        f"{name} holds ids that are not integers: its values are "
        f"{values.dtype}. Ids and memberships are Python or NumPy integers."
    )


def _same_ids(first: pd.Series, second: pd.Series) -> bool:
    """Whether two id or membership columns hold the same values in the same
    order, compared exactly: by NumPy when NumPy stores both with one type,
    otherwise value by value as :func:`_id_values` reads them, so an integer
    id never equals another integer that rounds to the same float. A column
    whose ids are not integers is refused (:func:`_id_values`), which the
    caller reads as not the same ids."""
    ours = _id_values(first, f"Id column {_shown(first.name)}")
    theirs = _id_values(second, f"Id column {_shown(second.name)}")
    if len(ours) != len(theirs):
        return False
    if ours.dtype == theirs.dtype and ours.dtype.kind != "O":
        return bool(np.array_equal(ours, theirs))
    try:
        return all(
            bool(one == other)
            for one, other in zip(
                ours.astype(object), theirs.astype(object), strict=True
            )
        )
    except TypeError:
        # A missing id (pd.NA) compares as missing, which is not equal.
        return False


def _group_positions(frame: Frame, group: str) -> np.ndarray:
    """Each person's row position in ``group``'s table (:func:`_row_positions`),
    the ids and memberships read exactly as integers (:func:`_id_values`)."""
    schema = frame.schema
    column = schema.membership_column(group)
    membership = _id_values(frame.person[column], f"Membership column {column!r}")
    column = schema.id_column(group)
    ids = _id_values(frame.table(group)[column], f"The {group} id column {column!r}")
    return _row_positions(ids, membership, group)


def _require_exact_membership(frame: Frame) -> None:
    """Refuse ``frame`` when its own weights would join a person to the wrong
    group row. microcosm-frame places a group's weights on its members, and
    derives a group's weights from its members', by matching ids as NumPy
    compares them: an int64 with a uint64, or a pandas column converted to
    floats, through floats, where ids past 2**53 can round together. Where
    that match differs from the exact one (:func:`_group_positions`) for
    any group, the weights the frame places or derives through that group
    are wrong, so the frame is refused, even where the caller reads only
    stored weights or another group's: the harness does not track which of
    the frame's operations go through which group. Ids and memberships must
    be integers (:func:`_id_values`): any other value is refused, a float
    included. Ids and memberships NumPy stores as integers of types with an
    integer common type (int32 with int64, say) match exactly and need no
    further check."""
    schema = frame.schema
    for group in schema.group_entities:
        members = frame.person[schema.membership_column(group)]
        ids = frame.table(group)[schema.id_column(group)]
        if isinstance(members.dtype, np.dtype) and isinstance(ids.dtype, np.dtype):
            kinds = members.dtype.kind + ids.dtype.kind
            if (
                set(kinds) <= set("iu")
                and np.result_type(members.dtype, ids.dtype).kind in "iu"
            ):
                continue
        exact = _group_positions(frame, group)
        if not np.array_equal(frame._group_positions(group), exact):
            raise BackcastInputError(
                f"The frame matches persons to {group} rows through floats, "
                f"which joins some to the wrong {group}, so the weights it "
                f"places or derives would be wrong: its {group} ids and memberships "
                "hold values past 2**53 of two integer types, or of a pandas "
                "type converted to floats. Store them as one NumPy integer "
                "type."
            )


def _require_full_growths(
    inputs: ProjectionInputs, base_year: int, target_year: int, method: str
) -> None:
    """Refuse a mapped series whose growth between the two years is not a
    finite factor above the least normal float, 2**-1022, as
    :meth:`ProjectionInputs.require_years` refuses one before
    :func:`backcast` runs any method. Static aging applies the growth within
    each column's factor (as the factor itself for a column mapped to an
    index), and below a float's normal range the growth may have rounded by
    more than a score can read; a method called on its own checks it here,
    as uniform growth checks its own ratios. A stored level the harness could
    not read as a number (an :class:`_Unread`: a boolean, a string, None) is
    refused here by series and year, as ``require_years`` refuses it on a
    run, before the series reads it as a float."""
    for series_name in dict.fromkeys(inputs.column_series.values()):
        table = inputs.series.totals.get(series_name) or inputs.series.indices.get(
            series_name
        )
        for year in (base_year, target_year):
            if table is not None and year in table and not _is_number(table[year]):
                raise BackcastInputError(
                    f"Method {method!r}: series {series_name!r} in {year} is "
                    f"{_shown(table[year])}, not a real number a float can hold "
                    f"{_NOT_A_NUMBER}."
                )
        try:
            base = inputs.series.value(series_name, base_year)
            target = inputs.series.value(series_name, target_year)
        except (KeyError, ValueError) as error:
            raise BackcastInputError(str(error)) from error
        if not _full_factor(_ratio(target, base)):
            raise BackcastInputError(
                f"Method {method!r}: input {series_name!r} grows from {base!r} "
                f"in {base_year} to {target!r} in {target_year}, a factor that "
                "is not finite and above the least normal float (2**-1022)."
            )


def _require_unscaled_keys(frame: Frame, columns: Iterable[str], method: str) -> None:
    """Refuse a series mapping that names an id or membership column of the
    frame's schema: a method scaling it would turn ids into floats (2 times
    each), and the harness refuses to measure a frame whose ids are not
    integers."""
    schema = frame.schema
    keys = {schema.entity_id_column(entity) for entity in schema.entities}
    keys |= {schema.membership_column(group) for group in schema.group_entities}
    named = sorted(set(columns) & keys)
    if named:
        raise BackcastInputError(
            f"Method {method!r} would scale {named}, the frame's ids or group "
            "memberships, which the inputs map to a series; ids are not "
            "amounts, and a scaled id would no longer join its rows."
        )


def _frame_weights(frame: Frame, entity: str) -> np.ndarray:
    """``frame``'s weights for ``entity``, once its join of persons to every
    group is checked (:func:`_require_exact_membership`): a frame whose join
    to any group goes through floats is refused, stored weights included."""
    _require_exact_membership(frame)
    return frame.resolve_weights(entity).values


def _entity_terms(
    frame: Frame, column: str, entity: str
) -> tuple[np.ndarray, np.ndarray]:
    """``column`` as terms of ``entity`` rows: each term's row position and
    value. A row's amount is the sum of its terms: one for a column of the
    entity (or, for persons, of their group), one per member for a person
    column read for a group. Values a float does not hold exactly are
    refused (:func:`_float_values`)."""
    try:
        owner = frame.column_entity(column)
    except (KeyError, ValueError) as error:
        raise BackcastInputError(
            f"The frame has no column {column!r}: {error}"
        ) from error
    person = frame.schema.person_entity
    if owner == entity:
        values = _float_values(_column_values(frame.table(entity)[column]), column)
        rows = np.arange(len(values))
    elif entity == person:
        # Broadcast here, not by the frame, which converts the column whole.
        group_values = _column_values(frame.table(owner)[column])
        values = _float_values(group_values[_group_positions(frame, owner)], column)
        rows = np.arange(len(values))
    elif owner == person:
        values = _float_values(_column_values(frame.person[column]), column)
        rows = _group_positions(frame, entity)
    else:
        raise BackcastInputError(
            f"Column {column!r} lives on {owner!r}; a {entity!r} quantity can "
            "read only its own, person or (for persons) group columns."
        )
    return rows, values


def _exact_sum(values: np.ndarray) -> float:
    """The sum of finite floats, rounded once: ``math.fsum``, or, when a
    partial sum overflows, exact integer arithmetic. It is infinite only
    when the sum itself is past a float's range."""
    terms = values.tolist()
    try:
        return math.fsum(terms)
    except OverflowError:
        return _rounded(sum(map(_scaled, terms)), _FLOAT_SCALE_BITS)


def _weighted_sum(weights: np.ndarray, values: np.ndarray) -> tuple[float, bool]:
    """``sum(weights * values)`` rounded once, and whether rounding kept a
    finite sum within :data:`MEASUREMENT_RTOL` of the exact sum. A sum past
    a float's range rounds to infinity and is flagged True: the flag records
    the rounding of a finite amount. Callers refuse an infinite base or
    observed amount as not finite, and score an infinite prediction as an
    unscorable held-out row.

    Each product's own rounding error is computed exactly
    (``math.fma(w, v, -w * v)``) and summed with the products
    (:func:`_exact_sum`), so values of both signs that cancel keep their
    precision. When a product is below :data:`_EXACT_PRODUCT_FLOOR`, where
    its rounding error may itself round, or past a float's range, the
    products are summed exactly as integers instead. Either way the result
    is the exact sum rounded once. A sum of floats in a float's subnormal
    range is itself a float, so only the integer path can round a sum by
    more than one part in 2**53 of it, and only for a sum below a float's
    normal range; the flag says whether it did by more than
    :data:`MEASUREMENT_RTOL`, computed exactly.
    """
    used = (weights != 0) & (values != 0)
    weights, values = weights[used], values[used]
    with np.errstate(over="ignore", under="ignore"):
        products = weights * values
    if (
        np.isfinite(products).all()
        and not (np.abs(products) < _EXACT_PRODUCT_FLOOR).any()
    ):
        errors = np.fromiter(
            map(math.fma, weights.tolist(), values.tolist(), (-products).tolist()),
            dtype=float,
            count=len(products),
        )
        return _exact_sum(np.concatenate([products, errors])), True
    exact = sum(
        _scaled(weight) * _scaled(value)
        for weight, value in zip(weights.tolist(), values.tolist(), strict=True)
    )
    total = _rounded(exact, 2 * _FLOAT_SCALE_BITS)
    if not math.isfinite(total):
        return total, True
    error = abs(exact - (_scaled(total) << _FLOAT_SCALE_BITS))
    return total, error <= Fraction(MEASUREMENT_RTOL) * abs(exact)


def _row_amounts(rows: np.ndarray, values: np.ndarray, n_rows: int) -> np.ndarray:
    """Each row's amount, the sum of its terms, of exact sign: a row whose
    terms could cancel to within their rounding, or whose sum overflows, is
    summed again exactly (:func:`_exact_sum`). Only the sign is read."""
    amounts = np.bincount(rows, weights=values, minlength=n_rows)
    sizes = np.bincount(rows, minlength=n_rows)
    magnitudes = np.bincount(rows, weights=np.abs(values), minlength=n_rows)
    # Comparisons with NaN or infinity are false, so a row whose sum or
    # magnitude overflows is unsure too.
    sure = np.abs(amounts) > 2.0 * sizes * 2.0**-53 * magnitudes
    unsure = (sizes > 1) & (magnitudes > 0) & ~sure
    if unsure.any():
        chosen = unsure[rows]
        order = np.argsort(rows[chosen], kind="stable")
        chosen_rows = rows[chosen][order]
        chosen_values = values[chosen][order]
        starts = np.flatnonzero(np.r_[True, chosen_rows[1:] != chosen_rows[:-1]])
        for begin, stop in zip(starts, [*starts[1:], len(chosen_rows)], strict=True):
            amounts[chosen_rows[begin]] = _exact_sum(chosen_values[begin:stop])
    return amounts


def _measure(
    frame: Frame, quantity: Quantity
) -> tuple[dict[str, float], frozenset[str]]:
    """The quantity's metrics on ``frame``, and those a float cannot measure
    at full precision (see :func:`measure_quantity`)."""
    weights = _frame_weights(frame, quantity.entity)
    keep = np.ones(len(weights), dtype=bool)
    for condition in quantity.filters:
        owner = frame.column_entity(condition.column)
        if owner != quantity.entity:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} filters on {condition.column!r}, "
                f"which lives on {owner!r}, not {quantity.entity!r}."
            )
        column = _column_values(frame.table(owner)[condition.column])
        missing = int(np.count_nonzero(_missing(column)))
        if missing:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} filters on {condition.column!r}, "
                f"which is missing for {missing} rows; a filter "
                "would silently drop them."
            )
        keep &= condition.mask(column)
    if not quantity.amount_columns:
        return {COUNT: _exact_sum(weights[keep])}, frozenset()
    terms = [
        _entity_terms(frame, column, quantity.entity)
        for column in quantity.amount_columns
    ]
    rows = np.concatenate([row for row, _ in terms])
    values = np.concatenate([value for _, value in terms])
    amounts = _row_amounts(rows, values, len(weights))
    count = _exact_sum(weights[keep & (amounts > 0)])
    kept = keep[rows]
    total, precise = _weighted_sum(weights[rows][kept], values[kept])
    result = {COUNT: count, AMOUNT: total}
    result[AVERAGE] = total / count if count > 0 else math.nan
    return result, frozenset(() if precise else {AMOUNT, AVERAGE})


def measure_quantity(frame: Frame, quantity: Quantity) -> dict[str, float]:
    """The quantity's metrics on ``frame``, under the frame's own weights.

    A count is the sum of the weights, and an amount the sum of each weight
    times each value, each exact and then rounded once to the nearest float
    (infinite past a float's range), so values of both signs that cancel
    keep their precision; a unit counts as a recipient when the exact sum of
    its values is positive. A column must hold values a float holds exactly
    (floats, booleans, and integers a float holds: every one up to 2**53 in
    magnitude and some past it); one that does not
    is refused. Rounding once moves a level by at most one part in 2**53 of
    it, except an amount below a float's normal range: one that rounding
    moves by more than :data:`MEASUREMENT_RTOL` of it is not measured at
    full precision, and it, and the average read from it, are NaN.
    """
    if type(quantity) is not Quantity:
        raise BackcastInputError(
            f"measure_quantity measures a Quantity, not a {type(quantity).__name__}."
        )
    values, imprecise = _measure(frame, quantity)
    return {
        metric: math.nan if metric in imprecise else value
        for metric, value in values.items()
    }


# --------------------------------------------------------------------------
# Actuals
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """Where an actual comes from.

    Attributes:
        url: The publication's https URL.
        retrieved: ISO date the bytes were fetched.
        sha256: Digest of the fetched bytes the value was read from.
        locator: Table, row and column within the source.
        publisher: The agency.
        archive_url: An archived copy, when the original refuses fetches.
    """

    url: str
    retrieved: str
    sha256: str
    locator: str
    publisher: str = ""
    archive_url: str = ""

    def __post_init__(self) -> None:
        for label in (
            "url",
            "retrieved",
            "sha256",
            "locator",
            "publisher",
            "archive_url",
        ):
            value = getattr(self, label)
            if not isinstance(value, str):
                raise BackcastInputError(
                    f"Source {label} is a string, not {_shown(value)}."
                )
            # Kept as a plain string, so a subclass's own methods (a failing
            # repr, say) never run in a refusal or a report.
            object.__setattr__(self, label, str.__str__(value))
        if not self.url.startswith("https://"):
            raise BackcastInputError(f"Source URL {_shown(self.url)} is not https.")
        try:
            date.fromisoformat(self.retrieved)
        except (TypeError, ValueError) as error:
            raise BackcastInputError(
                f"Source retrieval date {_shown(self.retrieved)} is not an ISO date."
            ) from error
        if not _SHA256.match(self.sha256):
            raise BackcastInputError(
                f"Source sha256 {_shown(self.sha256)} is not 64 lower-case hex digits."
            )
        if not self.locator:
            raise BackcastInputError(f"Source {_shown(self.url)} has no locator.")
        if self.archive_url and not self.archive_url.startswith("https://"):
            raise BackcastInputError(
                f"Archive URL {_shown(self.archive_url)} is not https."
            )


#: What :func:`_is_number` refuses, for the refusals that name it.
_NOT_A_NUMBER = (
    "(a string, a boolean, None, a complex number, a date or a duration, a "
    "subclass of a number type or a value of any type other than a Python or "
    "NumPy integer or float, a Fraction or a Decimal, or a value a float "
    "holds only past its range or rounded below its normal range)"
)


class _Unread:
    """A series value the harness could not read as a number, kept in its year
    so that the check needing that year refuses it by name. It holds only the
    value's description, not the value, whose own conversions could give a
    method any number: no method can read it as one."""

    __slots__ = ("shown",)

    def __init__(self, shown: str) -> None:
        self.shown = shown

    def __repr__(self) -> str:
        return self.shown


def _checked_floats(name: str, table: Any) -> dict[int, Any]:
    """A series table read once: each year as a plain integer, each value
    :func:`_as_float` reads as that float, and every other value as an
    :class:`_Unread` that names it, for the checks that refuse it by name.
    A year that is not an integer (:func:`_is_integer`), or one given twice,
    is refused."""
    if not isinstance(table, Mapping):
        raise BackcastInputError(
            f"Series {name!r} maps years to values, not {_shown(table)}."
        )
    checked: dict[int, Any] = {}
    for year, value in list(table.items()):
        if not _is_integer(year):
            raise BackcastInputError(
                f"Series {name!r} has a year that is not an integer: {_typed(year)}."
            )
        key = int(year)
        if key in checked:
            raise BackcastInputError(f"Series {name!r} gives {key} more than once.")
        held = _as_float(value)
        checked[key] = _Unread(_shown(value)) if held is None else held
    return checked


def _checked_tables(tables: Any, kind: str) -> dict[str, dict[int, Any]]:
    """Series tables read once: each name as a plain string (a subclass's
    comparison never decides a lookup), each table by
    :func:`_checked_floats`."""
    checked: dict[str, dict[int, Any]] = {}
    for name, table in list(tables.items()):
        if not isinstance(name, str):
            raise BackcastInputError(
                f"Series {kind} are named by strings, not {_shown(name)}."
            )
        plain = str.__str__(name)
        if plain in checked:
            raise BackcastInputError(f"Series {kind} name {plain!r} more than once.")
        checked[plain] = _checked_floats(plain, table)
    return checked


def _check_demographic_counts(projection: Any, what: str) -> None:
    """Refuse a projection holding a nonzero cell count below a float's
    normal range. The projection holds its counts as floats, so the harness
    cannot tell whether such a count was rounded on the way in (3e-324 and
    7e-324 both read as 5e-324, and would grow by 1, not 7/3): it refuses
    every one, one a float holds exactly included."""
    try:
        counts = np.asarray(projection.counts[CELL_COUNT], dtype=float)
    except (TypeError, ValueError) as error:
        raise BackcastInputError(
            f"{what} has a cell count that is not a real number: {error}"
        ) from error
    below = int(np.count_nonzero((counts != 0) & (np.abs(counts) < sys.float_info.min)))
    if below:
        raise BackcastInputError(
            f"{what} has {below} nonzero cell counts below a float's normal "
            "range. A float holds such a count with fewer than 53 bits, so "
            "the harness cannot establish its original precision, and growth "
            "from it could be rounded."
        )


def _read_projection(projection: Any, what: str) -> DemographicProjection:
    """A demographic projection as the harness reads one: of its class
    exactly, its cell columns plain strings (the projection rebuilt with
    them, when any was given as a subclass), and no nonzero cell count below
    a float's normal range (:func:`_check_demographic_counts`), and every
    year carrying exactly the same cells in the same order
    (:func:`_check_same_cells`)."""
    if type(projection) is not DemographicProjection:
        raise BackcastInputError(
            f"{what} must be a DemographicProjection, not a {type(projection).__name__}."
        )
    given = tuple(projection.cells)
    cells = tuple(_text(cell) for cell in given)
    if not all(cells):
        raise BackcastInputError(
            f"{what} names a cell column that is not a non-empty string: "
            f"{', '.join(_shown(cell) for cell, plain in zip(given, cells, strict=True) if not plain)}."
        )
    repeated = sorted({cell for cell in cells if cells.count(cell) > 1})
    if repeated:
        raise BackcastInputError(
            f"{what} names a cell column more than once: {repeated}."
        )
    if any(type(cell) is not str for cell in given):
        projection = replace(projection, cells=cells)
    _check_demographic_counts(projection, what)
    _check_same_cells(projection, what)
    return projection


def _check_same_cells(projection: DemographicProjection, what: str) -> None:
    """Refuse a projection whose years do not carry exactly the same cells
    in the same order.

    The projection's own constructor compares each year's set of cells as
    NumPy converts the cell columns together: a uint64 key beside a float
    column becomes a float, so the keys 2**53 and 2**53 + 1 pass for one
    cell. Readers then read different years: coverage under the frame
    anchor reads the base year's cells, while static aging and
    :func:`_require_exact_cells` read the first year's, and static aging
    reads the base year's counts by position. A cell the base year carries
    and the first year does not would be covered and fitted nowhere. Each
    year's cells are read in ``for_year``'s order (sorted by the cell
    columns), each value as :func:`_member_key` reads it, and compared with
    the first year's; the first difference is named."""
    cells = list(projection.cells)
    first_year: int | None = None
    first: list[tuple[Any, ...]] = []
    first_keys: list[tuple[Any, ...]] = []
    for year in projection.years:
        try:
            rows = [
                tuple(row)
                for row in projection.for_year(year)[cells].itertuples(index=False)
            ]
            keys = [tuple(_member_key(value) for value in row) for row in rows]
        except TypeError as error:
            raise BackcastInputError(
                f"{what}: a cell of {cells} in {year} cannot be compared: {error}"
            ) from error
        if first_year is None:
            first_year, first, first_keys = year, rows, keys
            continue
        if keys == first_keys:
            continue
        for index in range(max(len(keys), len(first_keys))):
            theirs = rows[index] if index < len(rows) else None
            ours = first[index] if index < len(first) else None
            if (keys[index] if index < len(keys) else None) != (
                first_keys[index] if index < len(first_keys) else None
            ):
                break
        raise BackcastInputError(
            f"{what} carries different cells in {year} than in {first_year}: "
            f"in cell order, {year} has {_cell_text(cells, theirs)} where "
            f"{first_year} has {_cell_text(cells, ours)}. Every year must carry "
            "exactly the same cells: the harness and static aging read "
            "different years."
        )


def _cell_text(cells: list[str], row: tuple[Any, ...] | None) -> str:
    """One cell's values named by their columns, or "no cell"."""
    if row is None:
        return "no cell"
    named = ", ".join(
        f"{column!r}: {_shown(value)}" for column, value in zip(cells, row, strict=True)
    )
    return "{" + named + "}"


def _identifier(value: Any) -> str | None:
    """``value`` as a series identifier: a non-empty plain string with no
    surrounding spaces, read as its characters before it is checked, so a
    subclass's own comparison can neither pass the check nor match another
    series later. None for anything else."""
    if not isinstance(value, str):
        return None
    plain = str.__str__(value)
    return plain if plain and plain == plain.strip() else None


#: Marks an exact value not yet read (:func:`_as_float`).
_NOT_READ = object()


def _as_float(value: Any, exact: Any = _NOT_READ) -> float | None:
    """``value`` as a float, when it is a real number a float holds to one
    part in 2**53 of it; None otherwise. Only a number of a type
    :func:`_exact` reads, and not a boolean, is read, once: the float is
    its exact value rounded once, so a subclass that converts 2 to 1, or
    gives another value on a later read, is refused.

    Below a float's normal range rounding is not relative: decimals 3e-324
    and 7e-324 both read as 5e-324 and would grow by 1, not 7/3. Decided on
    the exact value: a value in the normal range passes (rounding moves it
    by at most one part in 2**53), and one below it only when its float is
    within one part in 2**53 of it (one the float holds exactly, say). A
    value past a float's range is refused. NaN and infinity given as such
    (a float, a NumPy float or a decimal) are returned as themselves, for
    the checks that name them. ``exact`` is ``value``'s exact value when the
    caller has already read it (:func:`_exact`), so it is read once."""
    kind = type(value)
    if kind is bool or kind is np.bool_:
        return None
    if exact is _NOT_READ:
        exact = _exact(value)
    if exact is None:
        # NaN and infinity of a float or decimal type pass as themselves (a
        # signalling NaN converts to none). Any other value whose exact
        # value is unknown is refused: a NumPy duration, whose float is its
        # count of ticks with the unit dropped; a decimal far past a float's
        # range or below its least subnormal; a subclass of a number type; or
        # a real type the harness does not know, whose float may round it
        # unseen.
        if kind is Decimal:
            if value.is_finite() or value.is_snan():
                return None
            return float(value)
        if kind is float or _is_one_of(kind, _NUMPY_FLOAT_TYPES):
            return float(value)
        return None
    try:
        held = float(exact)
    except OverflowError:
        return None
    if abs(exact) >= _MIN_NORMAL:
        return held
    # Below the least normal float the value passes only when its float is
    # within one part in 2**53 of it: one the float holds exactly, or one
    # just below the least normal float that rounds up to it by less. The
    # midpoint 2**-1022 - 2**-1075 rounds up by 1 / (2**53 - 1): refused.
    return held if abs(Fraction(held) - exact) * 2**53 <= abs(exact) else None


def _is_number(value: Any) -> bool:
    """Whether ``value`` is a real number a float holds to one part in 2**53
    of it, or NaN or infinity given as such (:func:`_as_float`)."""
    return _as_float(value) is not None


@dataclass(frozen=True)
class Actual:
    """One published value set for a quantity in one year.

    Attributes:
        quantity: The :class:`Quantity` name.
        year: The year the value describes.
        period: Period type (``"december"``, ``"calendar_year"``,
            ``"fiscal_year"``, ``"tax_year"``, ``"july_1"``). The base-year
            and target-year actuals of a quantity must share it.
        values: ``metric -> value``. An ``average`` missing here is derived
            from ``amount / count`` when both are present.
        source: Provenance.
        series: Keyword only. A stable identifier of the statistical series
            the value belongs to (``"cbo.historical_budget.social_security"``),
            the same in every edition and year, never a URL. The base-year and
            target-year actuals of a quantity must share it, and a row is
            targeted only when the method fits this same series.
        kind: Keyword only. :data:`OUTTURN` for a published outturn,
            :data:`PROJECTION` for a projection of the year (a CBO baseline, say).
            A row whose base-year or target-year actual is a projection is a
            comparison with that projection, not evidence about the method,
            and stays out of the outturn summaries.
        level_comparable: False when the published concept differs from the
            frame's in level (a December count against an annual one, a
            monthly benefit against an annual one). Growth still compares.
        note: Free text.
    """

    quantity: str
    year: int
    period: str
    values: Mapping[str, float]
    source: Source
    level_comparable: bool = True
    note: str = ""
    series: str = field(kw_only=True)
    kind: str = field(kw_only=True)

    def __post_init__(self) -> None:
        quantity = _text(self.quantity)
        if not quantity:
            raise BackcastInputError(
                f"An actual names no quantity (a non-empty string): "
                f"{_typed(self.quantity if quantity is None else quantity)}."
            )
        # A plain string, so a subclass's own repr never reaches a message.
        object.__setattr__(self, "quantity", quantity)
        series = _identifier(self.series)
        if series is None:
            raise BackcastInputError(
                f"Actual for {self.quantity!r} names no series identifier (a "
                f"non-empty string with no surrounding spaces): {_shown(self.series)}."
            )
        object.__setattr__(self, "series", series)
        # Checked as its characters: a string subclass's own comparison
        # could pass a kind it does not hold.
        if not isinstance(self.kind, str) or str.__str__(self.kind) not in ACTUAL_KINDS:
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has kind {_shown(self.kind)}, not one of "
                f"{ACTUAL_KINDS}."
            )
        object.__setattr__(self, "kind", str.__str__(self.kind))
        if not _is_integer(self.year):
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has a non-integer year "
                f"{_shown(self.year)}."
            )
        object.__setattr__(self, "year", int(self.year))
        # Read as its characters: the period type is compared across years.
        period = _identifier(self.period)
        if period is None:
            raise BackcastInputError(
                f"Actual for {self.quantity!r} names no period type (a non-empty "
                f"string with no surrounding spaces): {_shown(self.period)}."
            )
        object.__setattr__(self, "period", period)
        note = _text(self.note)
        if note is None:
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has a note that is not a string: "
                f"{_shown(self.note)}."
            )
        object.__setattr__(self, "note", note)
        if type(self.source) is not Source:
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has a source that is not a Source: "
                f"a {type(self.source).__name__}."
            )
        if not isinstance(self.level_comparable, bool):
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has level_comparable "
                f"{_shown(self.level_comparable)}, not True or False."
            )
        if not isinstance(self.values, Mapping):
            raise BackcastInputError(
                f"Actual for {self.quantity!r} values maps metrics to numbers."
            )
        # Read once: each metric as its characters, not its own __str__,
        # and each value as the float of its exact value.
        # Each pair unpacked once, so a pair's own iteration runs once.
        items = [(metric, value) for metric, value in self.values.items()]
        metrics = [_text(metric) for metric, _ in items]
        if any(metric is None for metric in metrics):
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has a metric name that is not a string."
            )
        repeated = sorted({metric for metric in metrics if metrics.count(metric) > 1})
        if repeated:
            # Two keys that read as one name: the later would silently win.
            raise BackcastInputError(
                f"Actual for {self.quantity!r} names metrics {repeated} more than once."
            )
        exacts = [_exact(value) for _, value in items]
        # The float is the exact value just read, rounded once.
        converted = [
            _as_float(value, exact)
            for (_, value), exact in zip(items, exacts, strict=True)
        ]
        bad = [
            f"{_shown(metric)}: {_typed(value)}"
            for metric, (_, value), held in zip(metrics, items, converted, strict=True)
            if held is None
        ]
        if bad:
            raise BackcastInputError(
                f"Actual for {self.quantity!r} {self.year} has a value that is not "
                f"a real number a float can hold {_NOT_A_NUMBER}: {', '.join(bad)}."
            )
        values = dict(zip(metrics, converted, strict=True))
        exact = dict(zip(metrics, exacts, strict=True))
        unknown = sorted(set(values) - set(METRICS))
        if unknown:
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has unknown metrics {unknown}."
            )
        if not values:
            raise BackcastInputError(f"Actual for {self.quantity!r} has no values.")
        if any(not math.isfinite(value) for value in values.values()):
            raise BackcastInputError(
                f"Actual for {self.quantity!r} {self.year} has a non-finite value."
            )
        if AVERAGE not in values and COUNT in values and AMOUNT in values:
            if values[COUNT] <= 0:
                raise BackcastInputError(
                    f"Actual for {self.quantity!r} {self.year} has a non-positive count."
                )
            # The exact quotient of the values as given, rounded once. One
            # that underflows to zero or below a float's full precision would
            # score a rounded growth, or none; decided on the exact quotient,
            # since one just below the least normal float can round up to it.
            quotient = exact[AMOUNT] / exact[COUNT]
            try:
                values[AVERAGE] = float(quotient)
            except OverflowError:
                values[AVERAGE] = math.inf
            if not math.isfinite(values[AVERAGE]) or (
                quotient != 0 and abs(quotient) < _MIN_NORMAL
            ):
                raise BackcastInputError(
                    f"Actual for {self.quantity!r} {self.year} has an amount per "
                    f"count, {values[AMOUNT]!r} / {values[COUNT]!r}, that a float "
                    "cannot hold at full precision."
                )
        object.__setattr__(self, "values", MappingProxyType(values))


class ActualSet:
    """Actuals keyed by ``(quantity, year)``; duplicates are refused."""

    def __init__(self, actuals: Iterable[Actual]):
        table: dict[tuple[str, int], Actual] = {}
        for actual in _read_collection(
            actuals, "actuals", BackcastInputError, names=False
        ):
            # Of the class exactly: a subclass's methods could read
            # otherwise than its fields.
            if type(actual) is not Actual:
                raise BackcastInputError(
                    f"actuals holds a value that is not an Actual: {_shown(actual)}."
                )
            key = (actual.quantity, actual.year)
            if key in table:
                raise BackcastInputError(
                    f"Two actuals for {actual.quantity!r} in {actual.year}."
                )
            table[key] = actual
        self._table = table

    def __iter__(self):
        return iter(self._table.values())

    def __len__(self) -> int:
        return len(self._table)

    def get(self, quantity: str, year: int) -> Actual:
        name = _text(quantity)
        if name is None or not _is_integer(year):
            raise BackcastInputError(
                "Actuals are looked up by a quantity's name and an integer year, "
                f"not {_shown(quantity)} and {_typed(year)}."
            )
        quantity, year = name, int(year)
        try:
            return self._table[(quantity, year)]
        except KeyError:
            years = sorted(y for q, y in self._table if q == quantity)
            raise BackcastInputError(
                f"No actual for {quantity!r} in {year}; it has years {years}."
            ) from None

    def years(self, quantity: str) -> tuple[int, ...]:
        return tuple(sorted(y for q, y in self._table if q == quantity))


def actuals_from_frame(
    frame: Frame,
    quantities: Sequence[Quantity],
    *,
    year: int,
    period: str,
    series: str,
    source: Source,
    level_comparable: bool = True,
    note: str = "",
) -> list[Actual]:
    """Each quantity measured on an observed frame, as that year's actuals.

    This makes a survey-to-survey backcast: project one survey year, then
    score it against the same quantities measured on a later year of the
    same survey. Pass the result for both years: the base frame measured as
    the base-year actuals, the later frame as the target-year ones. Growth
    then compares like with like, and the levels match by construction in
    the base year.

    ``series`` names the observed frames' series (one survey on one
    processing) and must be the same for both years. A frame whose metadata
    declares a year must declare ``year``, and a projected frame (one that
    carries a projection year) is refused: a projection is not an observation.
    An average is passed as its amount and count, so :class:`Actual` derives
    it and refuses one a float cannot hold at full precision; an amount the
    frame cannot measure at full precision (:func:`measure_quantity`) is
    refused.
    """
    if not _is_integer(year):
        raise BackcastInputError(
            f"The observed year must be an integer: {_typed(year)}."
        )
    year = int(year)
    projected = [key for key in PROJECTION_YEAR_KEYS if key in frame.metadata]
    if projected:
        raise BackcastInputError(
            f"The observed frame carries {projected}; a projected frame is not "
            "an observation."
        )
    declared = _frame_year(frame, BASE_YEAR_KEYS)
    if declared is not None and declared != year:
        raise BackcastInputError(
            f"The observed frame describes {declared}, not {year}."
        )
    actuals = []
    for quantity in _read_collection(
        quantities, "quantities", BackcastInputError, names=False
    ):
        if type(quantity) is not Quantity:
            raise BackcastInputError(
                f"quantities holds a value that is not a Quantity: a "
                f"{type(quantity).__name__}."
            )
        measured, imprecise = _measure(frame, quantity)
        given = set(quantity.metrics)
        if AVERAGE in given:
            given = (given - {AVERAGE}) | {COUNT, AMOUNT}
        if given & imprecise:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} sums, on the observed frame for "
                f"{year}, to an amount below a float's normal range that one "
                f"rounding moves by more than {MEASUREMENT_RTOL:g} of it, so its "
                f"{sorted(given & imprecise)} is not measured to "
                f"{MEASUREMENT_RTOL:g} and cannot stand as an actual."
            )
        actuals.append(
            Actual(
                quantity.name,
                year,
                period,
                {metric: measured[metric] for metric in METRICS if metric in given},
                source,
                level_comparable,
                note,
                series=series,
                kind=OUTTURN,
            )
        )
    return actuals


# --------------------------------------------------------------------------
# Inputs and methods
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectionInputs:
    """What every method projects with.

    Every input other than an index names the statistical series it comes
    from, in the same identifiers :attr:`Actual.series` uses, and every
    input, indices included, says whether its target-year value is an
    outturn or a projection. A method that fits an input fits
    that series and no other: a row scored against another series is held
    out, however close the two are. A method that fits a projection does not
    fit the outturn of the same series, so no row is targeted through one.

    Attributes:
        demographics: Person counts by cell and year (for reweighting).
        population: Total population by year. Uniform growth multiplies every
            weight by its growth; per-capita uprating divides series growth by
            it. Pass the series the comparator uses (for policyengine-us, its
            own population parameter), not the demographic cells' sum, unless
            they are the same series.
        vintage: ``"realized"`` when the target year's inputs are outturns,
            ``"forecast"`` when they are projections made from the base year,
            ``"mixed"`` when they mix outturns with projections, or are
            projections made later than the base year (each input then
            projected). It labels the run; ``projected_inputs`` says which
            input is which.
        series: National totals and indices by year.
        column_series: ``column -> series`` for the columns that follow one.
        source: Free-text provenance of the inputs.
        demographics_series: Keyword only. The series the demographic cells
            come from.
        population_series: Keyword only. The series the population comes from.
        series_ids: Keyword only. ``total name -> series identifier``, a
            non-empty string, for exactly the national totals in ``series``.
            Indices need none: no method fits a quantity to an index.
        total_columns: Keyword only. ``total name -> columns``: the columns
            whose sum the total measures, when that is not every column
            ``column_series`` maps to it (SOI's wage total, which several
            wage-like columns follow, measures one of them). Each must map to
            that total. A total left out measures every column that follows
            it. An amount is fitted to a total only when it sums exactly
            these columns: a series identifier names a table, not one
            statistic, so part of a total is another statistic.
        projected_inputs: Keyword only. The inputs whose target-year values
            are projections, by slot: :data:`DEMOGRAPHICS_INPUT`,
            :data:`POPULATION_INPUT`, or the name of a total or an index in
            ``series``. An index moves projected amounts, so it has a vintage
            too, though it fits no quantity.
            A slot, not a series identifier, so a realized demographic input
            and a projected population from the same series stay apart.
            Under ``"forecast"`` every input is a projection: name every slot,
            or none to mean all of them. A forecast that names some slots and
            not others calls the others outturns, which a forecast has none
            of, so it is refused rather than relabelled. ``"mixed"`` inputs
            must name theirs here and ``"realized"`` ones name none.
    """

    demographics: DemographicProjection
    population: Mapping[int, float]
    vintage: str
    series: SeriesProjection = field(default_factory=SeriesProjection)
    column_series: Mapping[str, str] = field(default_factory=dict)
    source: str = ""
    demographics_series: str = field(kw_only=True)
    population_series: str = field(kw_only=True)
    series_ids: Mapping[str, str] = field(default_factory=dict, kw_only=True)
    total_columns: Mapping[str, Sequence[str]] = field(
        default_factory=dict, kw_only=True
    )
    projected_inputs: frozenset[str] = field(default_factory=frozenset, kw_only=True)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.vintage, str)
            or str.__str__(self.vintage) not in VINTAGES
        ):
            raise BackcastInputError(
                f"vintage must be one of {VINTAGES}, got {_shown(self.vintage)}."
            )
        object.__setattr__(self, "vintage", str.__str__(self.vintage))
        # The series are read once, before any check, and stored as read:
        # names as plain strings, years as integers, each value a float holds
        # as the float of its exact value, so a method reads the float the
        # checks read, never a second conversion of the value given. Any
        # other value, in any year, is kept only as a description of it
        # (:class:`_Unread`), for the checks that refuse it. The projections
        # are read only as their own classes.
        if type(self.series) is not SeriesProjection:
            raise BackcastInputError(
                f"ProjectionInputs.series must be a SeriesProjection, not a "
                f"{type(self.series).__name__}."
            )
        object.__setattr__(
            self,
            "series",
            replace(
                self.series,
                totals=_checked_tables(self.series.totals, "totals"),
                indices=_checked_tables(self.series.indices, "indices"),
            ),
        )
        object.__setattr__(
            self,
            "demographics",
            _read_projection(self.demographics, "The demographic projection"),
        )
        source = _text(self.source)
        if source is None:
            raise BackcastInputError(
                f"ProjectionInputs.source is a string, not {_shown(self.source)}."
            )
        object.__setattr__(self, "source", source)
        for label, value in (
            ("demographics_series", self.demographics_series),
            ("population_series", self.population_series),
        ):
            plain = _identifier(value)
            if plain is None:
                raise BackcastInputError(
                    f"ProjectionInputs.{label} is empty or not a series identifier "
                    f"(a non-empty string with no surrounding spaces): {_shown(value)}."
                )
            object.__setattr__(self, label, plain)
        cells = tuple(self.demographics.cells)
        if len(set(cells)) != len(cells):
            raise BackcastInputError(
                f"The demographic projection names a cell column more than once: "
                f"{list(cells)}."
            )
        if not all(
            isinstance(value, Mapping)
            for value in (self.population, self.column_series, self.series_ids)
        ):
            raise BackcastInputError(
                "population maps years to totals, column_series maps columns "
                "to series names, and series_ids maps totals to identifiers."
            )
        # Read once: each total checked and stored from one snapshot.
        given = [
            (year, value, _as_float(value)) for year, value in self.population.items()
        ]
        bad = [
            f"{_typed(year)}: {_typed(value)}"
            for year, value, held in given
            if held is None
        ]
        if bad:
            raise BackcastInputError(
                "Population totals must be real numbers a float can hold, which "
                f"these are not {_NOT_A_NUMBER}: {', '.join(bad)}."
            )
        if any(not _is_integer(year) for year, _, _ in given):
            raise BackcastInputError(
                "Population years must be integers: "
                f"{', '.join(_typed(year) for year, _, _ in given)}."
            )
        population = {int(year): held for year, _, held in given}
        if len(population) != len(given):
            raise BackcastInputError("The population series gives a year twice.")
        if any(not math.isfinite(v) or v <= 0 for v in population.values()):
            raise BackcastInputError("Population totals must be finite and positive.")
        # Column and series names, and series identifiers, as plain strings.
        column_series = {}
        for column, name in list(self.column_series.items()):
            if not isinstance(column, str) or not isinstance(name, str):
                raise BackcastInputError(
                    "column_series maps column names to series names, both "
                    f"strings: {_shown(column)}: {_shown(name)}."
                )
            plain = str.__str__(column)
            if plain in column_series:
                # Two keys that read as one column: the later would win.
                raise BackcastInputError(f"column_series names {plain!r} twice.")
            column_series[plain] = str.__str__(name)
        object.__setattr__(self, "column_series", MappingProxyType(column_series))
        series_ids = {}
        for name, value in list(self.series_ids.items()):
            plain = _identifier(value)
            if not isinstance(name, str) or plain is None:
                raise BackcastInputError(
                    "series_ids maps each total's name to a non-empty string "
                    "identifier with no surrounding spaces; it holds another value."
                )
            key = str.__str__(name)
            if key in series_ids:
                raise BackcastInputError(f"series_ids names {key!r} twice.")
            series_ids[key] = plain
        totals = set(self.series.totals)
        unnamed = sorted(totals - set(series_ids))
        if unnamed:
            raise BackcastInputError(
                f"Series totals {unnamed} name no series identifier in series_ids."
            )
        extra = sorted(set(series_ids) - totals)
        if extra:
            raise BackcastInputError(
                f"series_ids names {extra}, which are not totals in series."
            )
        reserved = sorted(
            {DEMOGRAPHICS_INPUT, POPULATION_INPUT} & (totals | set(self.series.indices))
        )
        if reserved:
            raise BackcastInputError(
                f"Series totals and indices may not be named {reserved}: those "
                "names are the demographic and population input slots."
            )
        total_columns = self._total_columns(totals)
        # Read once: a one-shot iterable is validated as what is stored. A
        # mapping of flags would read as its keys, its False values ignored.
        named = _read_collection(
            self.projected_inputs,
            "projected_inputs (a set of input slots)",
            BackcastInputError,
            names=False,
        )
        if not all(isinstance(value, str) for value in named):
            shown = ", ".join(
                _shown(value) for value in named if not isinstance(value, str)
            )
            raise BackcastInputError(
                f"projected_inputs holds a slot that is not a string: {shown}."
            )
        projected = frozenset(named)
        slots = {DEMOGRAPHICS_INPUT, POPULATION_INPUT, *totals, *self.series.indices}
        unknown = sorted(projected - slots)
        if unknown:
            raise BackcastInputError(
                f"projected_inputs names {unknown}, which are not input slots "
                f"({sorted(slots)})."
            )
        if self.vintage == REALIZED and projected:
            raise BackcastInputError(
                f"Realized inputs are outturns; projected_inputs names {sorted(projected)}."
            )
        if self.vintage == MIXED and not projected:
            raise BackcastInputError(
                "Mixed inputs must name their projected inputs in projected_inputs."
            )
        if self.vintage == FORECAST:
            outturns = sorted(slots - projected)
            if projected and outturns:
                raise BackcastInputError(
                    f"Forecast inputs are projections made from the base year, "
                    f"but projected_inputs leaves out {outturns}, which makes "
                    "them outturns. Name them as projected, or use the "
                    f"{MIXED!r} vintage."
                )
            projected = frozenset(slots)
        object.__setattr__(self, "projected_inputs", projected)
        object.__setattr__(self, "population", MappingProxyType(population))
        object.__setattr__(self, "series_ids", MappingProxyType(series_ids))
        object.__setattr__(self, "total_columns", MappingProxyType(total_columns))

    def _total_columns(self, totals: set[str]) -> dict[str, frozenset[str]]:
        declared: dict[str, frozenset[str]] = {}
        if not isinstance(self.total_columns, Mapping):
            raise BackcastInputError(
                "total_columns maps total names to lists of column names."
            )
        for given, columns in list(self.total_columns.items()):
            # Read as its characters before it is checked or stored.
            name = _text(given)
            if name is None or name not in totals:
                raise BackcastInputError(
                    f"total_columns names {_shown(given if name is None else name)}, "
                    "which is not a total in series."
                )
            if name in declared:
                raise BackcastInputError(f"total_columns names {name!r} twice.")
            # A total's statistic sums each column once.
            listed = _read_collection(
                columns, f"total_columns[{name!r}]", BackcastInputError
            )
            if not listed:
                raise BackcastInputError(f"total_columns[{name!r}] is empty.")
            chosen = frozenset(listed)
            strays = sorted(c for c in chosen if self.column_series.get(c) != name)
            if strays:
                raise BackcastInputError(
                    f"total_columns[{name!r}] names {strays}, which column_series "
                    f"does not map to {name!r}; a total measures only columns "
                    "that follow it."
                )
            declared[name] = chosen
        return declared

    def statistic_columns(self, name: str) -> frozenset[str]:
        """The columns whose sum total ``name`` measures: those declared in
        ``total_columns``, else every column that follows it."""
        declared = self.total_columns.get(name)
        if declared is not None:
            return frozenset(declared)
        return frozenset(c for c, s in self.column_series.items() if s == name)

    def described(self) -> dict[str, Any]:
        """The series, statistic and vintage of every input, for the report."""
        return {
            "demographics": self.demographics_series,
            "population": self.population_series,
            "totals": dict(self.series_ids),
            "total_columns": {
                name: sorted(self.statistic_columns(name))
                for name in sorted(self.series_ids)
            },
            "indices": sorted(self.series.indices),
            "projected": sorted(self.projected_inputs),
        }

    def input_series(self, slot: str) -> str:
        """The series identifier of input ``slot``."""
        if slot == DEMOGRAPHICS_INPUT:
            return self.demographics_series
        if slot == POPULATION_INPUT:
            return self.population_series
        return self.series_ids[slot]

    def require_years(self, base_year: int, target_year: int) -> None:
        for year in (base_year, target_year):
            if year not in self.demographics.years:
                raise BackcastInputError(
                    f"The demographic projection has no year {year}; it has "
                    f"{self.demographics.years}."
                )
            if year not in self.population:
                raise BackcastInputError(f"The population series has no year {year}.")
        # Every value of every series in the two years, mapped or not, is a
        # finite real number a float holds to one part in 2**53, and its own
        # conversion gives that float, which the series reads.
        for table_name, table in (
            *self.series.totals.items(),
            *self.series.indices.items(),
        ):
            for year in (base_year, target_year):
                if year not in table:
                    continue
                if not _is_number(table[year]):
                    raise BackcastInputError(
                        f"Series {table_name!r} in {year} is {_shown(table[year])}, "
                        f"not a real number a float can hold {_NOT_A_NUMBER}."
                    )
                if not math.isfinite(_as_float(table[year])):
                    raise BackcastInputError(
                        f"Series {table_name!r} in {year} is "
                        f"{_shown(table[year])}, which is not finite."
                    )
        for column, name in self.column_series.items():
            if name not in self.series.totals and name not in self.series.indices:
                raise BackcastInputError(
                    f"Column {column!r} maps to series {name!r}, which the inputs "
                    "do not carry."
                )
            for year in (base_year, target_year):
                try:
                    self.series.value(name, year)
                except (KeyError, ValueError) as error:
                    raise BackcastInputError(str(error)) from error
        # Every method that preserves a series total, or follows an index,
        # applies its growth to the columns mapped to it (uniform growth as
        # the factor itself, static aging within each column's factor): one
        # that is not a finite positive number (from zero, across a sign
        # change, or out of a float's range) scales nothing. One below a
        # float's normal range is refused too, conservatively: a float holds
        # it with fewer than 53 bits, so it may have rounded by more than a
        # score can read (some, such as 2**-1023, are exact and are refused
        # all the same). The population, which a method need not read, is
        # checked by the method that applies it.
        for name in dict.fromkeys(self.column_series.values()):
            base = self.series.value(name, base_year)
            target = self.series.value(name, target_year)
            factor = _ratio(target, base)
            if not _full_factor(factor):
                raise BackcastInputError(
                    f"Input {name!r} grows from {base!r} in {base_year} to "
                    f"{target!r} in {target_year}, a factor that is not finite and "
                    "above the least normal float (2**-1022); the harness refuses "
                    "it, since a method applying it to the columns mapped to it "
                    "could move them by more than a score can read."
                )

    def population_growth(self, base_year: int, target_year: int) -> float:
        return self.population[target_year] / self.population[base_year]


@dataclass(frozen=True)
class MethodOutput:
    """A method's projected frame and any diagnostics it reports."""

    frame: Frame
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


ProjectFunction = Callable[[Frame, int, int, ProjectionInputs], "Frame | MethodOutput"]


@dataclass(frozen=True)
class ProjectionMethod:
    """A named way to project a base frame to a target year.

    Attributes:
        name: Unique name in the report.
        project: ``project(frame, base_year, target_year, inputs)`` returns
            the target year's frame (or a :class:`MethodOutput`). Its metadata
            must name the target year under ``projection_year`` or
            ``static_aging_year``.
        reweights_to: Person cell columns the method fits weights to, as
            joint cells. ``None`` means the inputs' demographic cells. No
            count is targeted through them (see :func:`backcast`): a count of
            fitted cells is held out, and marked ``constituents_fitted`` when
            the method fits each cell's growth (``fits_cell_growth``), the
            cells are of the actual's series and kind and every person it
            counts is in a selected cell.
        preserves_series_totals: True when the columns mapped to a total
            series together grow by exactly the series' growth, summed over
            their own entity's weights. An unfiltered amount over exactly the
            columns the total measures, when they are every frame column
            mapped to it, on that entity, scored against that series, is then
            targeted, when the method's predicted growth for it is the
            total's (within :data:`SAME_SERIES_GROWTH_RTOL` in log growth).
        preserves_each_column: True when, further, each column mapped to a
            total grows by exactly the total's growth on its own (uniform
            growth per capita; static aging, which solves one factor per
            column, or one for each sign in a column of both signs). A total
            that declares fewer columns than follow it
            (``ProjectionInputs.total_columns``) is then fitted too. Requires
            ``preserves_series_totals``. It never targets part of what a
            total measures: that part is another statistic, held out.
        targets_population: True when the weighted person count grows by
            exactly the inputs' population growth, so the unfiltered person
            count scored against the population's series is targeted, when
            the method's predicted growth for it is that growth (log
            growths within :data:`SAME_SERIES_GROWTH_RTOL`).
        description: Free text for the report.
        cell_series: The series of the cells in ``reweights_to``, required
            when they are not the inputs' cells: one identifier, or, for a
            margin set built from several sources, ``margin columns ->
            identifier`` (``{("age", "is_female"): census, ("receives",): ssa}``).
            A count margin takes the series of the smallest margin that
            contains it, and none when those disagree.
        scales_weights_uniformly: True when every stored weight, of every
            entity, grows by the same one factor.
        scales_columns_uniformly: True when, further, each column mapped to a
            total is multiplied by one factor on every record, and every
            record keeps its identity and every person their groups, so no
            amount moves between records. With ``scales_weights_uniformly``,
            each column then grows by the same factor under any aggregation
            (a household amount broadcast to persons) as on its own entity.
            Uniform weights alone do not ensure that: a method can move
            amounts, or persons, between households of different sizes and
            keep their household total. The harness relies on the two only
            where the weights fix no aggregation multiplier, and then checks
            them against the base and projected frames; a declaration the
            frames contradict fits nothing.
        fits_cell_growth: True when the method fits each cell's growth from
            the frame's own base count. False when it fits target-year levels
            (static aging's ``anchor="projection"``): a cell count's growth
            then carries the frame's base-year gap, so a count of its cells
            is not flagged.
        cells_projected: Whether the method's own cells hold projections for
            the target year, not outturns: one flag, or, with a margin
            mapping in ``cell_series``, a flag for each of its margins.
            Required when ``reweights_to`` names cells; the inputs'
            demographics carry their own (``projected_inputs``).
        cell_projection: The projection behind the method's own cells,
            required when ``reweights_to`` names cells. A count is shown to
            be a count of fitted cells from it.
    """

    name: str
    project: ProjectFunction
    reweights_to: tuple[str, ...] | None = ()
    preserves_series_totals: bool = False
    targets_population: bool = False
    description: str = ""
    cell_series: str | Mapping[tuple[str, ...], str] | None = None
    scales_weights_uniformly: bool = False
    fits_cell_growth: bool = True
    cells_projected: bool | Mapping[tuple[str, ...], bool] | None = None
    cell_projection: DemographicProjection | None = None
    preserves_each_column: bool = False
    scales_columns_uniformly: bool = False

    def __post_init__(self) -> None:
        name = _text(self.name)
        if not name:
            raise ValueError(
                "A method's name must be a non-empty string: "
                f"{_typed(self.name if name is None else name)}."
            )
        # A plain string, so a subclass's own repr never reaches a message.
        object.__setattr__(self, "name", name)
        description = _text(self.description)
        if description is None:
            raise ValueError(
                f"Method {self.name!r} description is a string, not "
                f"{_shown(self.description)}."
            )
        object.__setattr__(self, "description", description)
        flags = (
            "preserves_series_totals",
            "targets_population",
            "scales_weights_uniformly",
            "fits_cell_growth",
            "preserves_each_column",
            "scales_columns_uniformly",
        )
        coerced = [name for name in flags if not isinstance(getattr(self, name), bool)]
        if coerced:
            raise ValueError(
                f"Method {self.name!r} declares {coerced} with values that are not "
                "True or False; a declaration is never read by truthiness."
            )
        if self.reweights_to is not None:
            object.__setattr__(
                self,
                "reweights_to",
                _read_collection(
                    self.reweights_to, f"Method {self.name!r} reweights_to"
                ),
            )
        if self.cells_projected is not None and not isinstance(
            self.cells_projected, (bool, Mapping)
        ):
            raise ValueError(
                f"Method {self.name!r} cells_projected is True, False or a "
                f"mapping of margins to them: {_shown(self.cells_projected)}."
            )
        if self.preserves_each_column and not self.preserves_series_totals:
            raise ValueError(
                f"Method {self.name!r} preserves each column's total but not "
                "the series totals; a method that keeps every column's growth "
                "keeps their sum's."
            )
        if self.scales_columns_uniformly and not self.scales_weights_uniformly:
            raise ValueError(
                f"Method {self.name!r} scales each column uniformly but not every "
                "weight; the declaration adds to scales_weights_uniformly."
            )
        if not self.reweights_to and any(
            value is not None
            for value in (self.cell_series, self.cells_projected, self.cell_projection)
        ):
            # Without cells of its own the method fits the inputs' cells, or
            # none, and the inputs carry their series and vintage: a second
            # declaration would be ignored, or contradict them.
            given = [
                label
                for label, value in (
                    ("cell_series", self.cell_series),
                    ("cells_projected", self.cells_projected),
                    ("cell_projection", self.cell_projection),
                )
                if value is not None
            ]
            raise ValueError(
                f"Method {self.name!r} names no cells of its own in reweights_to "
                "(None fits the inputs' cells), so it takes no cell_series, "
                f"cells_projected or cell_projection; it sets {given}."
            )
        if self.reweights_to and self.cell_series is None:
            raise ValueError(
                f"Method {self.name!r} reweights to its own cells "
                f"{list(self.reweights_to)}; name their series in cell_series."
            )
        if self.reweights_to and self.cells_projected is None:
            raise ValueError(
                f"Method {self.name!r} reweights to its own cells "
                f"{list(self.reweights_to)}; say in cells_projected whether "
                "they are projections or outturns."
            )
        if self.cell_projection is not None:
            object.__setattr__(
                self,
                "cell_projection",
                _read_projection(
                    self.cell_projection, f"Method {self.name!r} cell_projection"
                ),
            )
        projection_cells = (
            () if self.cell_projection is None else tuple(self.cell_projection.cells)
        )
        if self.cell_projection is not None and (
            len(set(projection_cells)) != len(projection_cells)
            or set(projection_cells) != set(self.reweights_to or ())
        ):
            # Cells are a set of columns, in any order, each named once.
            raise ValueError(
                f"Method {self.name!r} cell_projection has cells "
                f"{list(self.cell_projection.cells)}, not its own "
                f"{list(self.reweights_to or ())}."
            )
        # A string is read as one name before any Mapping test: a string
        # type that is also a Mapping would otherwise be read as margins.
        if self.cell_series is not None and (
            isinstance(self.cell_series, str)
            or not isinstance(self.cell_series, Mapping)
        ):
            plain = _identifier(self.cell_series)
            if plain is None:
                raise ValueError(
                    f"Method {self.name!r} cell_series is not a series identifier (a "
                    f"non-empty string with no surrounding spaces): "
                    f"{_shown(self.cell_series)}."
                )
            object.__setattr__(self, "cell_series", plain)
        if isinstance(self.cell_series, Mapping):
            margins = {}
            for margin, series in list(self.cell_series.items()):
                key = self._margin(margin, "cell_series", margins)
                outside = sorted(set(key) - set(self.reweights_to or ()))
                if not key or outside:
                    raise ValueError(
                        f"Method {self.name!r} names a cell_series margin {key} "
                        f"outside its cells {list(self.reweights_to or ())}."
                    )
                plain = _identifier(series)
                if plain is None:
                    raise ValueError(
                        f"Method {self.name!r} names an empty series for {key}, or "
                        f"one with surrounding spaces: {_shown(series)}."
                    )
                margins[key] = plain
            if self.reweights_to and not margins:
                raise ValueError(
                    f"Method {self.name!r} reweights to its own cells "
                    f"{list(self.reweights_to)}; name their series in cell_series."
                )
            object.__setattr__(self, "cell_series", MappingProxyType(margins))
        if isinstance(self.cells_projected, Mapping):
            if not isinstance(self.cell_series, Mapping):
                raise ValueError(
                    f"Method {self.name!r} gives cells_projected by margin, but "
                    "its cell_series names one series for every cell; give one "
                    "flag."
                )
            flags = {}
            for margin, flag in list(self.cells_projected.items()):
                key = self._margin(margin, "cells_projected", flags)
                if not isinstance(flag, bool):
                    raise ValueError(
                        f"Method {self.name!r} cells_projected[{key}] is "
                        f"{_shown(flag)}, not True or False."
                    )
                flags[frozenset(key)] = flag
            margins = {frozenset(key): key for key in self.cell_series}
            if set(flags) != set(margins):
                raise ValueError(
                    f"Method {self.name!r} cells_projected names margins "
                    f"{sorted(sorted(key) for key in flags)}; its cell_series "
                    f"names {sorted(sorted(key) for key in margins)}."
                )
            # Keyed as cell_series names each margin, in whatever order the
            # flags named its columns.
            object.__setattr__(
                self,
                "cells_projected",
                MappingProxyType({margins[key]: flags[key] for key in margins}),
            )
        if self.reweights_to and self.cell_projection is None:
            raise ValueError(
                f"Method {self.name!r} reweights to its own cells "
                f"{list(self.reweights_to)}; pass the projection behind them in "
                "cell_projection, so a count of its cells can be marked as one."
            )

    def _margin(
        self, margin: Any, label: str, seen: Mapping[tuple[str, ...], Any]
    ) -> tuple[str, ...]:
        """A margin key as a tuple of column names, refusing one that repeats
        a column or names the same margin as an earlier key: a margin is a
        set of columns, so ``"age"`` and ``("age",)``, or ``("age", "sex")``
        and ``("sex", "age")``, name one margin, and a second key would
        silently overwrite or contradict the first. Each column is read as
        its characters before anything compares it."""
        if isinstance(margin, str):
            columns: tuple[Any, ...] = (margin,)
        elif isinstance(margin, Iterable) and not isinstance(
            margin, (bytes, bytearray, memoryview, Mapping)
        ):
            columns = tuple(margin)
        else:
            raise ValueError(
                f"Method {self.name!r} names a {label} margin that is not a "
                f"tuple of column names: {_shown(margin)}."
            )
        plain = tuple(_text(column) for column in columns)
        if not all(plain):
            raise ValueError(
                f"Method {self.name!r} names a {label} margin that is not a "
                f"tuple of column names: {_shown(margin)}."
            )
        # An unordered margin is named in a fixed order, so the report names
        # it the same way on every run.
        key = tuple(sorted(plain)) if isinstance(margin, (set, frozenset)) else plain
        if len(set(key)) != len(key):
            raise ValueError(
                f"Method {self.name!r} names a {label} margin {key} that repeats "
                "a column."
            )
        if frozenset(key) in {frozenset(other) for other in seen}:
            raise ValueError(
                f"Method {self.name!r} names the {label} margin {key} twice."
            )
        return key

    def cells(self, inputs: ProjectionInputs) -> tuple[str, ...]:
        if self.reweights_to is None:
            return tuple(inputs.demographics.cells)
        return tuple(self.reweights_to)

    def fitted_cell_series(
        self, inputs: ProjectionInputs, margin: Sequence[str] = ()
    ) -> str | None:
        """The series of the fitted cells a count over ``margin`` sums, or
        ``None`` (see :meth:`fitted_cells`)."""
        return self.fitted_cells(inputs, margin)[0]

    def fitted_cells(
        self, inputs: ProjectionInputs, margin: Sequence[str] = ()
    ) -> tuple[str | None, bool]:
        """The series of the cells the method fits that a count over
        ``margin`` sums, and whether those cells are a projection.
        ``(None, True)`` when no one series fits them. The count itself is
        never fitted through them; :func:`backcast` holds it out."""
        if self.reweights_to is None:
            return (
                inputs.demographics_series,
                DEMOGRAPHICS_INPUT in inputs.projected_inputs,
            )
        if not self.reweights_to:
            return None, True
        if isinstance(self.cell_series, str):
            return self.cell_series, self._projected(None)
        holding = [key for key in self.cell_series if set(margin) <= set(key)]
        if not holding:
            return None, True
        smallest = min(len(key) for key in holding)
        keys = [key for key in holding if len(key) == smallest]
        found = {self.cell_series[key] for key in keys}
        if len(found) != 1:
            return None, True
        return next(iter(found)), any(self._projected(key) for key in keys)

    def _projected(self, margin: tuple[str, ...] | None) -> bool:
        if isinstance(self.cells_projected, Mapping):
            return True if margin is None else self.cells_projected[margin]
        # A flag, never None, once the method reweights to its own cells.
        return bool(self.cells_projected)

    def projection(self, inputs: ProjectionInputs) -> DemographicProjection | None:
        """The projection behind the cells the method fits, if known."""
        if self.reweights_to is None:
            return inputs.demographics
        return self.cell_projection

    def described(self) -> dict[str, Any]:
        """The method's own cell inputs, for the report."""
        if self.reweights_to is None:
            return {"cells": "inputs' demographics"}
        if not self.reweights_to:
            return {"cells": None}
        series = self.cell_series
        projected = self.cells_projected
        # Each margin as a list of its columns: joined into one string,
        # ("x,y",) and ("x", "y") would report as one key, the later
        # margin's series overwriting the earlier's.
        return {
            "cells": list(self.reweights_to),
            "cell_series": series
            if isinstance(series, str)
            else [{"cells": list(k), "series": v} for k, v in series.items()],
            "cells_projected": projected
            if isinstance(projected, bool)
            else [{"cells": list(k), "projected": v} for k, v in projected.items()],
        }


def _rebuilt(frame: Frame, tables: Mapping[str, pd.DataFrame], year: int) -> Frame:
    weights = {entity: frame.weights_for(entity) for entity in frame.weighted_entities}
    return Frame(
        tables,
        frame.schema,
        weights,
        frame.strata,
        mass_log=frame.mass_log,
        metadata={**frame.metadata, "projection_year": int(year)},
    )


def uniform_growth(
    *, per_capita: bool = True, name: str | None = None
) -> ProjectionMethod:
    """The engine's projection: one population factor for every weight.

    Every stored weight grows by total population growth. A column mapped to
    a national total grows by the total's growth divided by population growth
    when ``per_capita`` (policyengine-us with per-capita uprating, as in
    2.145.3: ``policyengine_us/tools/per_capita_uprating.py``), or by the
    total's full growth otherwise (policyengine-us before per-capita
    uprating). A column mapped to an
    index grows by the index ratio. Unmapped columns carry over.
    """

    def project(
        frame: Frame, base_year: int, target_year: int, inputs: ProjectionInputs
    ) -> MethodOutput:
        # The frame's weights are read only once its join of persons to
        # every group is exact (:func:`_require_exact_membership`).
        _require_exact_membership(frame)
        _require_unscaled_keys(frame, inputs.column_series, label)
        _require_full_growths(inputs, base_year, target_year, label)
        growth = inputs.population_growth(base_year, target_year)
        if not _full_factor(growth):
            raise BackcastInputError(
                f"Uniform growth would scale every weight by {growth!r}, the "
                f"population's growth from {inputs.population[base_year]!r} in "
                f"{base_year} to {inputs.population[target_year]!r} in "
                f"{target_year}, not a finite factor above the least normal "
                "float (2**-1022)."
            )
        aged = frame
        for entity in frame.weighted_entities:
            current = frame.weights_for(entity)
            with np.errstate(over="ignore", under="ignore"):
                scaled = current.values * growth
                total = float(scaled.sum())
            positive = current.values > 0
            # A weight scaled below the least normal float is refused; one at
            # it is refused when its exact product is below it and rounded up.
            low = np.flatnonzero(positive & (scaled <= sys.float_info.min))
            if not (
                np.isfinite(scaled).all()
                and math.isfinite(total)
                and all(
                    Fraction(float(current.values[i])) * Fraction(growth) >= _MIN_NORMAL
                    for i in low
                )
            ):
                raise BackcastInputError(
                    f"Uniform growth would scale the {entity} weights by the "
                    f"population's growth, {growth!r}, past a float's range or "
                    "below its normal range, or their total past its range."
                )
            aged = aged.with_weights(
                entity,
                Weights(values=scaled, kind=current.kind),
                mass=MassChange(
                    factor=growth,
                    reason=f"uniform growth: {target_year} total population",
                ),
            )
        tables = {entity: aged.table(entity).copy() for entity in aged.entities}
        tables.update({link: aged.link(link).copy() for link in aged.links})
        factors = {}
        for column, series_name in inputs.column_series.items():
            base_level = inputs.series.value(series_name, base_year)
            target_level = inputs.series.value(series_name, target_year)
            if series_name in inputs.series.totals and per_capita:
                # T_t·P_b/(T_b·P_t) from the four checked levels, rounded
                # once: dividing the total's rounded growth by the
                # population's rounded growth would round three times. A
                # factor past a float's range reads as infinite, and is
                # refused below by name.
                try:
                    ratio = float(
                        Fraction(target_level)
                        * Fraction(inputs.population[base_year])
                        / (
                            Fraction(base_level)
                            * Fraction(inputs.population[target_year])
                        )
                    )
                except OverflowError:
                    ratio = math.inf
            else:
                ratio = target_level / base_level
            if not _full_factor(ratio):
                per_person = (
                    f", its growth over the population's growth of {growth!r}"
                    if series_name in inputs.series.totals and per_capita
                    else ""
                )
                raise BackcastInputError(
                    f"Uniform growth would scale column {column!r} by {ratio!r} "
                    f"from series {series_name!r}{per_person}, not a finite "
                    "factor above the least normal float (2**-1022)."
                )
            entity = aged.column_entity(column)
            factors[column] = ratio
            if ratio == 1.0:
                # A factor of 1 leaves the column as stored, its type and
                # every value: read as floats, an integer past 2**53 would
                # round, and a filter on the column would select other units.
                continue
            # Scaling reads the column as floats, so a value a float does not
            # hold exactly (an integer past 2**53, say) is refused by name, as
            # is one that is not finite. A value scaled past a float's range,
            # or rounded below its normal range, where rounding is not
            # relative, would carry the scaling's own rounding into the
            # method's prediction; refused as weights are. A value the
            # scaling leaves exact passes, and one at the least normal float
            # passes when its exact product is not below it.
            given = _float_values(
                _column_values(tables[entity][column]),
                column,
                "uniform growth would scale the rounded value",
            )
            if _scaling_loses(given, ratio):
                raise BackcastInputError(
                    f"Uniform growth would scale column {column!r} by {ratio!r} "
                    f"from series {series_name!r}, taking a value past a "
                    "float's range or rounding one below its normal range."
                )
            tables[entity][column] = apply_scale(given, ratio)
        return MethodOutput(
            frame=_rebuilt(aged, tables, target_year),
            diagnostics={"population_growth": growth, "factors": factors},
        )

    if not isinstance(per_capita, bool):
        raise ValueError(
            f"uniform_growth per_capita is True or False: {_shown(per_capita)}."
        )
    # Read as its characters before its emptiness decides the label.
    plain = None if name is None else _text(name)
    if name is not None and plain is None:
        raise ValueError(f"uniform_growth's name is a string, not {_shown(name)}.")
    label = plain or ("uniform_per_capita" if per_capita else "uniform_aggregate")
    return ProjectionMethod(
        name=label,
        project=project,
        reweights_to=(),
        preserves_series_totals=per_capita,
        preserves_each_column=per_capita,
        targets_population=True,
        scales_weights_uniformly=True,
        scales_columns_uniformly=True,
        description=(
            "Weights times total population growth; amounts times series growth"
            + (" per person." if per_capita else " (full aggregate growth).")
        ),
    )


def require_cell_coverage(
    frame: Frame,
    projection: DemographicProjection,
    base_year: int,
    method: str,
    *,
    anchor: str = "frame",
) -> None:
    """Refuse a weighted person a reweighting method cannot place.

    Static aging matches cells by equality, so a person whose cell values
    the projection does not carry (an age of 82 against cells banded at 80)
    is left out of every fitted cell: refused under either anchor. Under
    ``anchor="frame"``, static aging's default, a cell's target is the
    frame's base-year count grown as the projection grows it, so a cell
    whose base-year count is zero gets no growth from the projection
    (static aging raises if the cell's count turns positive and otherwise
    keeps the frame's count): a person in one is refused too. Under
    ``anchor="projection"`` static aging fits each cell to the projection's
    count for the target year, so such a cell is fitted like any other and
    a person in it is not refused. Examples are named. Under
    ``anchor="frame"`` the projection must carry the base year, as static
    aging requires; under ``anchor="projection"`` it need not, and its cells
    are read from its first year, as static aging reads them (a projection
    carries the same cells every year).
    The method and the anchor are named by strings (an anchor other than
    ``"projection"`` is read as ``"frame"``; static aging refuses one it does
    not know), the projection read as the harness reads one
    (:func:`_read_projection`) and the base year as an integer.
    """
    plain = _text(method)
    if plain is None:
        raise BackcastInputError(
            f"require_cell_coverage names its method by a string, not {_typed(method)}."
        )
    method = plain
    plain = _text(anchor)
    if plain is None:
        raise BackcastInputError(
            f"require_cell_coverage names its anchor by a string, not {_typed(anchor)}."
        )
    levels = plain == "projection"
    projection = _read_projection(projection, f"Method {method!r} cell projection")
    if not _is_integer(base_year):
        raise BackcastInputError(
            f"Method {method!r}: the base year must be an integer, not "
            f"{_typed(base_year)}."
        )
    base_year = int(base_year)
    person = frame.person
    columns = list(projection.cells)
    missing = [column for column in columns if column not in person.columns]
    if missing:
        raise BackcastInputError(
            f"Method {method!r} reweights to cells {columns}; the frame has no "
            f"person columns {missing}."
        )
    weights = _frame_weights(frame, frame.schema.person_entity)
    occupied = person.loc[weights > 0, columns].reset_index(drop=True)
    if any(_missing(_column_values(occupied[column])).any() for column in columns):
        raise BackcastInputError(
            f"Method {method!r}: weighted persons have missing cell values in "
            f"{columns}."
        )
    if levels:
        # A projection carries the same cells in every year; static aging
        # reads them from its first year.
        held = projection.for_year(projection.years[0])
    else:
        if base_year not in projection.years:
            raise BackcastInputError(
                f"Method {method!r}: anchor='frame' needs the base year "
                f"{base_year} in the projection, whose years are "
                f"{list(projection.years)}."
            )
        base = projection.for_year(base_year)
        held = base.loc[base[CELL_COUNT] > 0]
    placed = [tuple(row) for row in held[columns].itertuples(index=False)]
    # Compared exactly, as provenance compares them (:func:`_in_cells`): an
    # int64 2**53 + 1 is in no cell coded as the float 2**53.
    unmatched = ~_in_cells(occupied, columns, placed)
    if unmatched.any():
        examples = (
            occupied[unmatched].drop_duplicates().head(5).to_dict(orient="records")
        )
        where = (
            "the projection carries" if levels else f"with a positive {base_year} count"
        )
        raise BackcastInputError(
            f"Method {method!r}: {int(unmatched.sum())} weighted persons fall in "
            f"no cell {where} (for example {examples}). "
            "Code the frame's cell columns as the projection codes them."
        )


def _cell_codes(
    table: pd.DataFrame, columns: Sequence[str], cells: Sequence[tuple[Any, ...]]
) -> tuple[np.ndarray, list[int]]:
    """Each row's code for the cell whose values it holds in ``columns``,
    each compared exactly (:func:`_member_key`, as :func:`_in_cells`
    compares them), or -1 for a row in no cell; and each cell's code. Cells
    holding exactly the same values share a code; a cell holding a missing
    value has code -2, which no row has. A value that cannot be compared
    raises TypeError, naming it."""
    columns = list(columns)
    cell_keys = [tuple(_member_key(value) for value in cell) for cell in cells]
    distinct = list(dict.fromkeys(key for key in cell_keys if None not in key))
    code_of = {key: code for code, key in enumerate(distinct)}
    cell_codes = [code_of.get(key, -2) for key in cell_keys]
    rows = np.full(len(table), -1, dtype=np.int64)
    if not distinct or not len(table):
        return rows, cell_codes
    known = np.ones(len(table), dtype=bool)
    per_column = []
    for at, column in enumerate(columns):
        keys = list(dict.fromkeys(key[at] for key in distinct))
        codes = _member_codes(_column_values(table[column]), keys)
        known &= codes >= 0
        per_column.append((codes, {key: position for position, key in enumerate(keys)}))
    lookup = {
        tuple(positions[key[at]] for at, (_, positions) in enumerate(per_column)): code
        for key, code in code_of.items()
    }
    held = np.flatnonzero(known)
    if len(held):
        stacked = np.stack([codes[held] for codes, _ in per_column], axis=1)
        rows[held] = [lookup.get(tuple(each), -1) for each in stacked.tolist()]
    return rows, cell_codes


def _require_exact_cells(
    frame: Frame, projection: DemographicProjection, method: str
) -> None:
    """Refuse ``frame`` when static aging would place a person in a cell
    other than the one whose values the person holds exactly. Static aging
    reads the cells from the projection's first year and matches every
    person row, whatever its weight, to each cell by NumPy's equality,
    column by column (its ``_cell_masks``), which compares an integer past
    2**53 with a float, or a uint64 column pandas converts to floats, as
    floats, so where values past 2**53 collide a person can match two cells
    or the wrong one; and which raises on a pandas NA that reaches it as
    itself (in an object or nullable boolean column) and on a decimal
    signalling NaN. Its masks are computed here as it computes them and
    compared with the exact ones (:func:`_cell_codes`); where they differ,
    or the comparison raises, the frame is refused, naming the first such
    cell. A projection cell holding a missing value (None, NaN, NaT, a
    pandas NA) is refused: the exact comparison never matches it, and
    static aging's can (None equals None). In the frame, a NaN, None or
    pandas NaT, or a nullable numeric column's NA, which pandas gives static
    aging as NaN, matches no cell under both, so a zero-weight person
    holding one is not refused."""
    cells = projection.for_year(projection.years[0])
    columns = list(projection.cells)
    rows = [tuple(row) for row in cells[columns].itertuples(index=False)]
    try:
        theirs = _cell_masks(frame, projection, cells)
    except (TypeError, ValueError, ArithmeticError) as error:
        raise BackcastInputError(
            f"Method {method!r}: static aging cannot compare the frame's cell "
            f"columns {columns} with the projection's cells: {error}"
        ) from error
    try:
        codes, cell_codes = _cell_codes(frame.person, columns, rows)
    except TypeError as error:
        raise BackcastInputError(
            f"Method {method!r}: a cell of {columns} cannot be compared: {error}"
        ) from error
    for row, code in zip(rows, cell_codes, strict=True):
        if code == -2:
            raise BackcastInputError(
                f"Method {method!r}: the projection's cell "
                f"{dict(zip(columns, row, strict=True))} holds a missing value, "
                "which the exact comparison never matches and static aging's "
                "can (None equals None). Each cell holds a value."
            )
    for row, mask, code in zip(rows, theirs, cell_codes, strict=True):
        mask = np.asarray(mask)
        if mask.dtype != bool or not np.array_equal(mask, codes == code):
            raise BackcastInputError(
                f"Method {method!r}: static aging would match persons to the "
                f"cell {dict(zip(columns, row, strict=True))} by NumPy's "
                "comparison, which differs from the exact one: an integer "
                "past 2**53 compared with a float, say, or a pandas column "
                "converted to floats. Store the cell columns as NumPy "
                "integers, floats, booleans or strings, coded as the "
                "projection codes its cells."
            )


def _scaling_loses(given: np.ndarray, factor: Any) -> bool:
    """Whether scaling the floats ``given`` by ``factor`` (a float, or a
    :class:`~microcosm.frame.SignedScale` applying one factor to negative
    values and another to the rest, as
    :func:`~microcosm.frame.apply_scale` applies it) takes a value past a
    float's range, or rounds a nonzero value below the normal range, where
    rounding is not relative (to zero, say). A value at the least normal
    float rounds when its exact product is below it. Such a value would
    carry the scaling's own rounding into the method's prediction."""
    if isinstance(factor, SignedScale):
        scales = np.where(given < 0, float(factor.negative), float(factor.positive))
    else:
        scales = np.full(len(given), float(factor))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        moved = given * scales
    if (~np.isfinite(moved)).any():
        return True
    low = np.flatnonzero((given != 0) & (np.abs(moved) <= sys.float_info.min))
    for i in low:
        exact = Fraction(float(given[i])) * Fraction(float(scales[i]))
        if abs(exact) < _MIN_NORMAL and Fraction(float(moved[i])) != exact:
            return True
    return False


def _require_normal_factors(
    frame: Frame,
    aged: Frame,
    factors: Mapping[str, Any],
    inputs: ProjectionInputs,
    base_year: int,
    target_year: int,
    method: str,
) -> None:
    """Refuse a static-aging factor for a total whose arithmetic left a
    float's normal range.

    For a column mapped to a total, static aging computes each sign's factor
    in floats as ``growth * base_total / aged_total``, each total a sum of
    weights times values. A sign's values share a sign, so its sums do not
    cancel, and in a float's normal range every step rounds relatively, by
    at most a few parts in 2**53 per step (a same-sign sum of n terms by at
    most n of them). Below that range a float rounds by an absolute amount:
    two payments of 2**-1074 on weights of 0.5 summed to 0 and gave a factor
    of 1 where the total doubled. Underflow enters at four places, each
    refused by name: a weight (base or aged) times a value whose exact
    product is below 2**-1022, the growth times the base total below it,
    or a factor not above it (as :func:`_full_factor` reads a factor). The
    growth itself is refused below that range before static aging runs
    (:meth:`ProjectionInputs.require_years` on a run,
    :func:`_require_full_growths` on a method called on its own). The
    totals need no check of their own: a same-sign sum of products in the
    normal range is at least its largest term."""
    for column, factor in factors.items():
        name = inputs.column_series.get(column)
        if name is None or name not in inputs.series.totals:
            continue
        entity = frame.column_entity(column)
        values = frame.table(entity)[column].to_numpy(dtype=float)
        base_weights = frame.resolve_weights(entity).values
        aged_weights = aged.resolve_weights(entity).values
        growth = inputs.series.value(name, target_year) / inputs.series.value(
            name, base_year
        )
        if isinstance(factor, SignedScale):
            sides = (
                ("positive", values > 0, factor.positive),
                ("negative", values < 0, factor.negative),
            )
        else:
            # One sign: static aging sums every row, zeros included.
            sides = (("", np.ones(len(values), dtype=bool), factor),)
        for sign, chosen, given in sides:
            if not chosen.any():
                continue
            label = f" ({sign} values)" if sign else ""
            place = None
            for weights, which in ((base_weights, "a base"), (aged_weights, "an aged")):
                if _product_below_normal(weights[chosen], values[chosen]):
                    place = f"{which} weight times a value, below"
                    break
            if place is None:
                # The base total as static aging sums it, in its order.
                base_total = float((base_weights[chosen] * values[chosen]).sum())
                if (
                    base_total != 0
                    and abs(Fraction(growth) * Fraction(base_total)) < _MIN_NORMAL
                ):
                    place = (
                        f"the growth {growth!r} times the base total "
                        f"{base_total!r}, below"
                    )
                elif not _full_factor(abs(float(given))):
                    place = f"the factor {float(given)!r} itself, not above"
            if place is not None:
                raise BackcastInputError(
                    f"Method {method!r}: static aging's factor for column "
                    f"{column!r}{label} passes through {place} a float's least "
                    "normal value (2**-1022), where a float rounds by an absolute "
                    "amount, not a relative one: the factor may be off by more "
                    "than a score can read."
                )


def _product_below_normal(weights: np.ndarray, values: np.ndarray) -> bool:
    """Whether a nonzero weight times a nonzero value has an exact product
    below the least normal float, 2**-1022."""
    used = (weights != 0) & (values != 0)
    weights, values = weights[used], values[used]
    with np.errstate(under="ignore", over="ignore"):
        products = np.abs(weights * values)
    for i in np.flatnonzero(products <= sys.float_info.min):
        if abs(Fraction(float(weights[i])) * Fraction(float(values[i]))) < _MIN_NORMAL:
            return True
    return False


#: Marks static_aging_method's name as not given positionally.
_NO_NAME = object()


def _static_aging_setting(name: str, value: Any) -> Any:
    """One static-aging setting, read once as the value both the fit and the
    method's description use: a string as its characters, None, True or
    False as themselves, an integer of a Python or NumPy integer type as a
    Python integer, and any other real number of a type :func:`_exact`
    reads as its nearest float (:func:`_as_float`: an infinity or NaN as
    itself, for the fitter to judge; a value no float holds to one part in
    2**53, a signalling decimal NaN among them, is refused). Anything else
    is refused, with one message: a
    subclass of a number type, or an object of another type, could show
    one value in the description and act as another in the fit (a ratio
    that formats as 1.0 and multiplies as 3.0, say)."""
    text = _text(value)
    if text is not None:
        return text
    if value is None or type(value) is bool:
        return value
    if type(value) is np.bool_:
        return bool(value)
    if _is_integer(value):
        return int(value)
    if _is_number_type(type(value)):
        held = _as_float(value)
        if held is None:
            raise ValueError(
                f"static_aging_method's {name} is {_typed(value)}, which no "
                "float holds to one part in 2**53."
            )
        return held
    raise ValueError(
        f"static_aging_method's {name} is {_typed(value)}; a setting is a "
        "string, a real number of a Python or NumPy number type (not a "
        "subclass of one), True, False or None."
    )


def _with_checked_columns(frame: Frame, columns: Iterable[str], purpose: str) -> Frame:
    """``frame`` with each of ``columns`` replaced by its values read as
    floats (:func:`_float_values`): a value a float does not hold exactly
    (an integer past 2**53, say), or one that is not finite, is refused by
    name. Static aging reads every column it scales as floats, at a factor
    of 1 too, so it is given the values the harness checked. The other
    columns and tables are shared with ``frame`` when pandas copies on write
    (pandas 3), as :meth:`Frame.with_columns` does."""
    checked: dict[str, dict[str, np.ndarray]] = {}
    for column in columns:
        try:
            entity = frame.column_entity(column)
        except (KeyError, ValueError) as error:
            raise BackcastInputError(
                f"The frame has no column {column!r}: {error}"
            ) from error
        checked.setdefault(entity, {})[column] = _float_values(
            _column_values(frame.table(entity)[column]), column, purpose
        )
    for entity, values in checked.items():
        frame = frame.with_columns(entity, **values)
    return frame


def static_aging_method(name: Any = _NO_NAME, /, **options: Any) -> ProjectionMethod:
    """Static aging with the given settings, as a backcast method.

    Keywords: ``name`` (also the one positional argument; default
    ``"static_aging"``), ``demographics``, ``demographics_series``,
    ``demographics_projected``, ``description``, and settings.
    ``demographics`` replaces the inputs' projection, for a different margin
    set (marital status, a recipient indicator); ``demographics_series`` then
    names the series its cells come from (see
    :attr:`ProjectionMethod.cell_series`) and ``demographics_projected``
    whether they are projections (:attr:`ProjectionMethod.cells_projected`).
    Every other keyword is a setting passed to
    :func:`~microcosm.calibrate.static_aging.static_aging`, so a scalar
    distance or bound added there needs no change here. Settings are
    scalars (below): static aging's ``nested`` margins and its ladder's
    ``pooling`` are objects, so they are refused, and a variant with
    ``ratio_bounds="ladder"`` runs without the pooling step the annual
    builder adds to its raking ladder.

    Every keyword is collected before any is bound, its name read as its
    characters (a name given twice is refused): Python binds a named
    parameter by the keyword's own equality, so a keyword whose characters
    are ``anchor`` could otherwise bind ``description``. Each setting is
    read once (:func:`_static_aging_setting`): a string, a real number of a
    Python or NumPy number type (one no float holds to one part in 2**53 is
    refused), True, False or None, the fit and the description using the
    same value. A setting of any other type is refused. The description and a
    single ``demographics_series`` name are read as their characters.

    The projection must carry the target year, and under
    ``anchor="frame"`` the base year too, as static aging requires; under
    ``anchor="projection"`` a method's own ``demographics`` may carry the
    target year alone (the scorecard reads a projection's base year only
    for a method that fits cell growth, which this one does only under
    ``anchor="frame"``). Before fitting, every weighted person must fall in
    a cell the projection carries, one with a positive base-year count
    unless ``anchor`` is ``"projection"`` (:func:`require_cell_coverage`),
    and static aging's own match of every person to the cells must be the
    exact one (:func:`_require_exact_cells`): a frame whose cell columns
    NumPy compares with the cells as floats (integers past 2**53 against a
    float cell, a sparse uint64 column pandas converts to floats) is refused
    where that comparison matches a person to a cell other than the exact
    one, or where it raises, and a projection cell holding a missing value
    is refused. Every column the inputs
    map to a series is read as floats first, and a value that is not
    finite, or that a float does not hold exactly, is refused, whatever its
    factor: static aging scales each such column as floats, at a factor of
    1 too, where uniform growth leaves a column at factor 1 as stored. After
    fitting, a column whose factor would take a value past a float's range,
    or round a nonzero one below its normal range, is refused, each sign of
    a signed factor checked, as uniform growth refuses one
    (:func:`_scaling_loses`). A factor for a column mapped to a total is
    refused when static aging's arithmetic computing it left a float's
    normal range, where a float rounds by an absolute amount: a weight (base
    or aged) times a value or the growth times the base total below
    2**-1022, or the factor itself not above it
    (:func:`_require_normal_factors`).
    """
    # Every keyword collected first, each name read as its characters.
    given: dict[str, Any] = {}
    for key, value in list(options.items()):
        plain = str.__str__(key)
        if plain in given:
            raise ValueError(f"static_aging_method is given {plain!r} more than once.")
        given[plain] = value
    if "name" in given and name is not _NO_NAME:
        raise ValueError("static_aging_method is given 'name' more than once.")
    if "name" in given:
        name = given.pop("name")
    elif name is _NO_NAME:
        name = "static_aging"
    demographics = given.pop("demographics", None)
    demographics_series = given.pop("demographics_series", None)
    demographics_projected = given.pop("demographics_projected", None)
    description = given.pop("description", "")
    # Read once, as the method will use them: the name, the description, a
    # single series name, each setting, and the projection as the harness
    # reads one.
    if isinstance(name, str):
        name = str.__str__(name)
    if not isinstance(description, str):
        raise ValueError(
            f"static_aging_method's description is a string, not {_shown(description)}."
        )
    description = str.__str__(description)
    if isinstance(demographics_series, str):
        demographics_series = str.__str__(demographics_series)
    reserved = {"base_year", "years", "demographics", "series", "column_series"}
    clash = sorted(reserved & set(given))
    if clash:
        raise ValueError(
            f"static_aging_method sets {clash} itself; pass them through the "
            "inputs or the demographics argument."
        )
    static_aging_kwargs = {
        plain: _static_aging_setting(plain, value) for plain, value in given.items()
    }
    anchor = static_aging_kwargs.get("anchor", "frame")
    if type(anchor) is not str:
        raise ValueError(
            f"static_aging_method's anchor is a string, not {_shown(anchor)}."
        )
    if demographics is not None:
        demographics = _read_projection(
            demographics, f"Method {_shown(name)} cell_projection"
        )
    if not (
        (demographics is None)
        == (demographics_series is None)
        == (demographics_projected is None)
    ):
        raise ValueError(
            "static_aging_method takes demographics, demographics_series and "
            "demographics_projected together, or none of them."
        )

    def project(
        frame: Frame, base_year: int, target_year: int, inputs: ProjectionInputs
    ) -> MethodOutput:
        projection = demographics if demographics is not None else inputs.demographics
        # Static aging reads the base year's counts only under the frame
        # anchor; under the projection anchor it fits the target year's.
        needed = (target_year,) if anchor == "projection" else (base_year, target_year)
        for year in needed:
            if year not in projection.years:
                raise BackcastInputError(
                    f"Method {name!r} demographics have no year {year}."
                )
        _require_unscaled_keys(frame, inputs.column_series, name)
        _require_full_growths(inputs, base_year, target_year, name)
        # The mapped columns read as floats first, and these floats are what
        # static aging scales (:func:`_with_checked_columns`).
        frame = _with_checked_columns(
            frame, inputs.column_series, "static aging would scale the rounded value"
        )
        # Static aging matches members to groups as the frame does.
        _require_exact_membership(frame)
        require_cell_coverage(frame, projection, base_year, name, anchor=anchor)
        _require_exact_cells(frame, projection, name)
        result = static_aging(
            frame,
            base_year=base_year,
            years=(target_year,),
            demographics=projection,
            series=inputs.series,
            column_series=dict(inputs.column_series),
            **static_aging_kwargs,
        )
        year = result.year(target_year)
        # Scaled as uniform growth scales a column, a value the factor takes
        # past a float's range, or rounds below its normal range, is refused.
        for column, factor in year.factors.items():
            entity = frame.column_entity(column)
            given = _float_values(
                _column_values(frame.table(entity)[column]),
                column,
                "static aging would scale the rounded value",
            )
            if _scaling_loses(given, factor):
                shown = (
                    f"{factor.positive!r} (its positive values) and "
                    f"{factor.negative!r} (its negative ones)"
                    if isinstance(factor, SignedScale)
                    else repr(factor)
                )
                raise BackcastInputError(
                    f"Static aging would scale column {column!r} by {shown}, "
                    "taking a value past a float's range or rounding one below "
                    "its normal range."
                )
        aged = result.frame_for(frame, target_year)
        _require_normal_factors(
            frame, aged, year.factors, inputs, base_year, target_year, name
        )
        weight_entity = result.weight_entity
        base_weights = frame.weights_for(weight_entity).values
        ratio = np.divide(
            year.weights.values,
            base_weights,
            out=np.full(len(base_weights), np.nan),
            where=base_weights > 0,
        )
        fit = year.demographic_fit
        relative = (fit["achieved"] - fit["target"]) / fit["target"].where(
            fit["target"] > 0
        )
        diagnostics = {
            "fraction_within_10pct": float(year.fraction_within_10pct),
            "max_abs_cell_error": float(np.nanmax(np.abs(relative.to_numpy())))
            if len(fit)
            else 0.0,
            "weight_ratio_quantiles": {
                f"p{q:g}": float(np.nanpercentile(ratio, q)) for q in (1, 5, 50, 95, 99)
            },
        }
        return MethodOutput(frame=aged, diagnostics=diagnostics)

    return ProjectionMethod(
        name=name,
        project=project,
        reweights_to=None if demographics is None else tuple(demographics.cells),
        cell_series=demographics_series,
        cells_projected=demographics_projected,
        cell_projection=demographics,
        preserves_series_totals=True,
        preserves_each_column=True,
        fits_cell_growth=anchor == "frame",
        description=description
        or (
            "Static aging"
            + (
                f" ({', '.join(f'{k}={v}' for k, v in sorted(static_aging_kwargs.items()))})"
                if static_aging_kwargs
                else ""
            )
            + "."
        ),
    )


# --------------------------------------------------------------------------
# Running and scoring
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BackcastResult:
    """The scorecard of one backcast.

    Attributes:
        base_year, target_year, vintage: The run's settings.
        table: One row per method, quantity and metric (:data:`TABLE_COLUMNS`).
        diagnostics: ``method -> diagnostics`` the methods reported.
        methods: ``method -> description``.
        quantities: ``quantity -> description``.
        actuals: The base- and target-year actuals used, as records.
        inputs_source: The inputs' provenance.
        input_series: The series identifiers and vintages of the inputs.
        method_inputs: ``method -> its own cell inputs`` (series, vintage).
    """

    base_year: int
    target_year: int
    vintage: str
    table: pd.DataFrame
    diagnostics: Mapping[str, Mapping[str, Any]]
    methods: Mapping[str, str]
    quantities: Mapping[str, str]
    actuals: tuple[Mapping[str, Any], ...]
    inputs_source: str = ""
    input_series: Mapping[str, Any] = field(default_factory=dict)
    method_inputs: Mapping[str, Any] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        """Mean absolute log growth error of each method's held-out rows
        scored against outturns.

        A row with no growth error (a predicted target-year level that is
        zero, negative, not finite or not measured at full precision, for
        an average its amount or count;
        the error is a difference of logs of the levels, and every other
        level is checked finite and positive
        before any method runs) is a failure, not a gap, whatever its role
        or comparator (a targeted row cannot be one: its predicted log
        growth is within :data:`SAME_SERIES_GROWTH_RTOL` of its input's):
        ``n_unscorable`` counts every such row of the method and metric,
        ``complete`` turns false and the mean and maximum are NaN, so a
        method is never ranked on fewer rows than it was asked to predict.
        Methods target different rows, so these means can cover different
        quantities; :meth:`common_summary` compares them on the same ones.
        A method with no held-out outturn row for a metric is not complete
        either: nothing scored it. Rows against projections are in
        :meth:`projection_summary`.
        """
        table = self.table
        outturn = table[table["actual_kind"] == OUTTURN]
        return _summarize(outturn[outturn["role"] == HELD_OUT], table, outturn)

    def common_summary(self) -> pd.DataFrame:
        """The summary over outturn rows every method holds out.

        Each method's mean then covers the same quantities and metrics, so
        the methods compare on equal evidence. ``n_targeted`` still counts
        each method's own targeted outturn rows, and ``n_unscorable`` each
        method's own failed predictions on any row, so a method that failed
        anywhere is not complete here either.
        """
        table = self.table
        outturn = table[table["actual_kind"] == OUTTURN]
        key = ["quantity", "metric"]
        everywhere = (
            outturn.assign(_held=outturn["role"] == HELD_OUT)
            .groupby(key, sort=False)["_held"]
            .all()
            .loc[lambda flags: flags]
            .index
        )
        common = outturn[pd.MultiIndex.from_frame(outturn[key]).isin(everywhere)]
        return _summarize(common, table, outturn)

    def projection_summary(self) -> pd.DataFrame:
        """The same summary over held-out rows scored against projections.

        These compare a method with another projection of the year (a CBO
        baseline, say), not with what happened: agreement is not accuracy. Only
        the methods and metrics with a row against a projection appear, so a
        run with none gives an empty summary, not incomplete ones.
        """
        table = self.table
        projected = table[table["actual_kind"] == PROJECTION]
        return _summarize(
            projected[projected["role"] == HELD_OUT],
            table,
            projected,
            groups=projected,
        )


SUMMARY_COLUMNS = (
    "method",
    "metric",
    "n_held_out",
    "n_constituents_fitted",
    "n_targeted",
    "n_unscorable",
    "complete",
    "mean_abs_log_growth_error",
    "max_abs_log_growth_error",
)


def _summarize(
    held: pd.DataFrame,
    table: pd.DataFrame,
    scope: pd.DataFrame,
    *,
    groups: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score ``held`` by method and metric; count failures over ``table``.

    ``n_unscorable`` counts every row of the method and metric in the whole
    table with no growth error (targeted rows and rows against projections
    included), so a failed prediction never drops out of a summary.
    ``n_targeted`` counts the targeted rows in ``scope``, the rows of the
    summary's kind. ``n_constituents_fitted`` counts the held-out rows whose
    constituent cells' growth the method fits, of the actual's series and
    kind, when every person a row counts is in a selected cell: evidence,
    but not independent of the fit. There is one row for each method and
    metric in ``groups`` (default: the whole table).
    """
    rows = []
    keys = (table if groups is None else groups)[["method", "metric"]]
    for method, metric in keys.drop_duplicates().itertuples(index=False):
        group = table[(table["method"] == method) & (table["metric"] == metric)]
        rows_held = held[(held["method"] == method) & (held["metric"] == metric)]
        in_scope = scope[(scope["method"] == method) & (scope["metric"] == metric)]
        errors = rows_held["log_growth_error"]
        unscorable = int(group["log_growth_error"].isna().sum())
        complete = unscorable == 0 and bool(len(errors))
        rows.append(
            {
                "method": method,
                "metric": metric,
                "n_held_out": int(len(rows_held)),
                "n_constituents_fitted": int(
                    rows_held["constituents_fitted"].astype(bool).sum()
                ),
                "n_targeted": int((in_scope["role"] == TARGETED).sum()),
                "n_unscorable": unscorable,
                "complete": complete,
                "mean_abs_log_growth_error": float(errors.abs().mean())
                if complete
                else math.nan,
                "max_abs_log_growth_error": float(errors.abs().max())
                if complete
                else math.nan,
            }
        )
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


_YEAR_TEXT = re.compile(r"(\d{4})(?:-\d{2}(?:-\d{2})?)?")


def _year_value(value: Any, key: str = "year") -> int | None:
    """A metadata year: an integer, or text such as ``2024`` or ``2024-07-01``.

    A missing value is None; any other value is refused rather than skipped,
    so a frame cannot pass a year check by carrying an unreadable year.
    """
    if value is None:
        return None
    if _is_integer(value):
        return int(value)
    if isinstance(value, str):
        match = _YEAR_TEXT.fullmatch(str.__str__(value).strip())
        if match is not None:
            return int(match.group(1))
    raise BackcastInputError(f"Frame metadata {key}={_shown(value)} is not a year.")


def _frame_year(frame: Frame, keys: Sequence[str]) -> int | None:
    """The year a frame's metadata declares under ``keys``.

    Every key present must hold a readable year and all of them the same one:
    a frame that declares two years is refused, not read by its first key.
    """
    years = {}
    for key in keys:
        year = _year_value(frame.metadata.get(key), key)
        if year is not None:
            years[key] = year
    if len(set(years.values())) > 1:
        raise BackcastInputError(f"Frame metadata declares different years {years}.")
    return next(iter(years.values()), None)


def _projected_year(
    base: Frame, projected: Frame, method: str, target_year: int
) -> None:
    """Require the method to stamp the target year, and nothing else.

    Only keys the method set or changed count, so a year the base frame
    already carried cannot pass for the projection's. Each stamp is read as a
    year (:func:`_year_value`) before the two are compared, once on each
    frame, so a value's own comparison never decides whether it changed; the
    base frame's were read as years when the run began.
    """
    stamped = {}
    for key in PROJECTION_YEAR_KEYS:
        year = _year_value(projected.metadata.get(key), key)
        if year != _year_value(base.metadata.get(key), key):
            stamped[key] = year
    if not stamped:
        raise BackcastInputError(
            f"Method {method!r} returned a frame that declares no projection "
            f"year; set its projection_year metadata to {target_year}."
        )
    wrong = {key: year for key, year in stamped.items() if year != target_year}
    if wrong:
        raise BackcastInputError(
            f"Method {method!r} returned a frame for {wrong}, not {target_year}."
        )


def _weights_nest(frame: Frame, group: str) -> bool:
    """Whether every person carries their ``group`` row's weight: within a
    relative 1e-9 of the person's weight, in exact arithmetic (``np.allclose``
    reads the tolerance's product as a float, so it passes a difference one
    subnormal unit past it).

    Then a person column summed to the group, under the group's weights,
    equals the column's person-weighted total.
    """
    schema = frame.schema
    person = schema.person_entity
    positions = _group_positions(frame, group)
    group_weights = _frame_weights(frame, group)[positions]
    person_weights = _frame_weights(frame, person)
    if np.array_equal(group_weights, person_weights):
        return True
    if not (np.isfinite(group_weights).all() and np.isfinite(person_weights).all()):
        return False
    # Decided in floats where rounding cannot change the answer: a margin of
    # 2**-40 of the allowed difference, far past the few units of 2**-53 that
    # the difference and the product round by while the product is normal.
    # Every other person is decided exactly.
    tolerance = 1e-9
    gap = np.abs(group_weights - person_weights)
    allowed = tolerance * np.abs(person_weights)
    normal = allowed >= 2.0**-1000
    if (normal & (gap >= allowed * (1 + 2.0**-40))).any():
        return False
    inside = normal & (gap <= allowed * (1 - 2.0**-40))
    for index in np.flatnonzero(~inside):
        group_weight = Fraction(float(group_weights[index]))
        person_weight = Fraction(float(person_weights[index]))
        if abs(group_weight - person_weight) > Fraction(tolerance) * abs(person_weight):
            return False
    return True


def _within_tolerance(logs: np.ndarray, error: float = _LOG_ERROR) -> bool:
    """Whether logs (of growths or factors) are finite and lie within
    :data:`SAME_SERIES_GROWTH_RTOL` of each other in exact arithmetic: the
    greatest less the least, so their order never matters, plus twice
    ``error``, a bound on each log's rounding (:data:`_LOG_ERROR` for a log
    of a ratio of two floats), is at most the tolerance."""
    logs = np.asarray(logs, dtype=float)
    if not np.isfinite(logs).all():
        return False
    return (
        logs.size == 0
        or float(logs.max() - logs.min()) + 2 * error <= SAME_SERIES_GROWTH_RTOL
    )


def _member_weight_logs(frame: Frame, group: str) -> tuple[np.ndarray, float] | None:
    """The logs of each ``group`` row's summed person weights over its own
    weight, and a bound on each log's rounding, when they are one ratio
    (:func:`_within_tolerance`), or ``None`` when groups differ. A group's
    weights are non-negative and added in ascending order, so its sum is
    within a relative (k - 1) * 2**-53 or so of the exact sum for a group of
    k persons, whatever the order of the person rows; the bound adds
    k * 2**-52, for the largest group, to :data:`_LOG_ERROR`.

    When there is one ratio k, a group column broadcast to persons sums to k
    times its group-weighted total. Ratios are read as differences of logs
    of the weights, never divided, so ratios more than the tolerance apart in
    log never pass for one merely because dividing would round them alike
    (all overflowing to infinity, say), while ratios within it pass; a ratio
    whose log is not finite fixes none.
    """
    schema = frame.schema
    ids = frame.table(group)[schema.id_column(group)].to_numpy()
    positions = _group_positions(frame, group)
    person_weights = _frame_weights(frame, schema.person_entity)
    # Each group's weights are added in ascending order, so its sum, and the
    # role that sum decides, depend on the group's weights and not on the
    # order of the person rows.
    canonical = np.lexsort((person_weights, positions))
    sums = np.bincount(
        positions[canonical], weights=person_weights[canonical], minlength=len(ids)
    )
    sizes = np.bincount(positions, minlength=len(ids))
    error = _LOG_ERROR + float(sizes.max(initial=0)) * 2.0**-52
    group_weights = _frame_weights(frame, group)
    empty = (group_weights == 0) & (sums == 0)
    if (group_weights[~empty] <= 0).any() or not (~empty).any():
        return None
    with np.errstate(divide="ignore"):
        logs = np.log(sums[~empty]) - np.log(group_weights[~empty])
    return (logs, error) if _within_tolerance(logs, error) else None


def _aggregation_logs(
    frames: Sequence[Frame], quantity: Quantity, column: str
) -> tuple[np.ndarray, float] | None:
    """The logs of the one factor k by which ``column``'s total on the
    quantity's entity is k times its total on its own entity, the same in
    every frame, from the weights alone, and a bound on each log's rounding,
    or ``None`` when the weights fix none. Every log, from every frame, lies
    within :data:`SAME_SERIES_GROWTH_RTOL` of every other
    (:func:`_within_tolerance`).

    A column on the quantity's own entity has k = 1. A person column summed
    to a group has k = 1 when, in every frame, each person carries their
    group's weight. A group column broadcast to persons has k equal to each
    group's summed person weights over its own weight, when that is one
    ratio for every group and the same in every frame (single-person groups,
    say); with groups of varying size there is none. Each frame is measured
    on its own weights and membership, so a method that moves persons
    between groups changes k, not the rule. A column that lives on another
    entity in another frame has none.
    """
    owners = {each.column_entity(column) for each in frames}
    if len(owners) != 1:
        return None
    (owner,) = owners
    person = frames[0].schema.person_entity
    if owner == quantity.entity:
        return np.zeros(1), 0.0
    try:
        if owner == person and all(
            _weights_nest(each, quantity.entity) for each in frames
        ):
            return np.zeros(1), 0.0
        if quantity.entity == person and owner != person:
            found = [_member_weight_logs(each, owner) for each in frames]
            if all(each is not None for each in found):
                joined = np.concatenate([logs for logs, _ in found])
                error = max(error for _, error in found)
                if _within_tolerance(joined, error):
                    return joined, error
    except ValueError:
        # Weights the frame cannot derive for an entity the quantity does
        # not read (person weights that differ within a household, say) fix
        # no multiplier.
        return None
    return None


def _one_factor_logs(old: np.ndarray, new: np.ndarray) -> np.ndarray | None:
    """The logs of each row's positive factor r with ``new == r * old``, when
    they are one factor (:func:`_within_tolerance`), or ``None``. Rows where
    ``old`` is zero must stay zero and give no log; all-zero ``old`` gives
    none. A row that changes sign, or a value that is not finite, fixes no
    factor; factors are read as differences of logs, never divided, so
    factors more than the tolerance apart in log never pass for one merely
    because dividing would round them alike."""
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    if old.shape != new.shape or not np.array_equal(old == 0, new == 0):
        return None
    moving = old != 0
    before, after = old[moving], new[moving]
    if not (np.isfinite(before).all() and np.isfinite(after).all()):
        return None
    if (np.sign(before) != np.sign(after)).any():
        return None
    logs = np.log(np.abs(after)) - np.log(np.abs(before))
    return logs if _within_tolerance(logs) else None


def _scales_uniformly(frames: Sequence[Frame], column: str) -> bool:
    """Whether the projected frame is the base frame with every stored weight
    of every entity times one factor and ``column`` times one factor on
    every record: the same rows of every entity in the same order, every
    person in the same groups, ``column`` on the same entity.

    Then any aggregation of the column (a group amount broadcast to its
    persons, a person amount summed to its groups) grows by the product of
    the two factors, as its own-entity total does. Equal weight growth alone
    does not ensure that: a method can move amounts, or persons, between
    groups of different sizes and keep every own-entity total.
    """
    base = frames[0]
    schema = base.schema
    owner = base.column_entity(column)
    for each in frames[1:]:
        if each.column_entity(column) != owner:
            return False
        try:
            # Ids compared exactly (:func:`_same_ids`): converted whole, a
            # sparse id column rounds ids past 2**53, and two different ids
            # would pass for one.
            for entity in schema.entities:
                key = schema.entity_id_column(entity)
                if not _same_ids(base.table(entity)[key], each.table(entity)[key]):
                    return False
            for group in schema.group_entities:
                key = schema.membership_column(group)
                if not _same_ids(base.person[key], each.person[key]):
                    return False
        except (KeyError, ValueError, TypeError):
            return False
        if set(base.weighted_entities) != set(each.weighted_entities):
            return False
        factors = [
            _one_factor_logs(
                base.weights_for(entity).values, each.weights_for(entity).values
            )
            for entity in base.weighted_entities
        ]
        if any(factor is None for factor in factors) or not _within_tolerance(
            np.concatenate([np.zeros(0), *factors])
        ):
            return False
        if (
            _one_factor_logs(
                _float_values(_column_values(base.table(owner)[column]), column),
                _float_values(_column_values(each.table(owner)[column]), column),
            )
            is None
        ):
            return False
    return True


def _aggregation_preserves(
    method: ProjectionMethod, quantity: Quantity, frames: Sequence[Frame]
) -> bool:
    """Whether the quantity's amount, aggregated to its entity, grows as the
    preserved total does.

    The method keeps the total on each column's own entity. Aggregation
    multiplies a column's total by a factor the weights fix
    (:func:`_aggregation_logs`); a factor the same in both frames
    leaves that column's growth unchanged. Without one, a column keeps its
    growth only under a method that declares it scales every weight by one
    factor and every column by one factor on every record
    (``scales_weights_uniformly`` and ``scales_columns_uniformly``), and
    whose frames show it (:func:`_scales_uniformly`): uniform weights alone
    let a method move amounts or persons between groups of different sizes
    and keep their own-entity totals, while the broadcast total moves. A
    declaration the frames contradict fits nothing.

    Each column keeping its growth keeps the sum's growth when every column
    grows by the total (``preserves_each_column``) or the quantity has one
    column. A method that preserves only the columns' combined total keeps
    an aggregated sum's growth only when every column carries the same
    multiplier, which the weights must fix; otherwise columns growing at
    different rates are reweighted by the aggregation, and the row is held
    out.
    """
    multipliers = [
        _aggregation_logs(frames, quantity, column)
        for column in quantity.amount_columns
    ]
    unfixed = [
        column
        for column, multiplier in zip(quantity.amount_columns, multipliers, strict=True)
        if multiplier is None
    ]
    if unfixed and not (
        method.scales_weights_uniformly
        and method.scales_columns_uniformly
        and all(_scales_uniformly(frames, column) for column in unfixed)
    ):
        return False
    if method.preserves_each_column or len(multipliers) == 1:
        return True
    if unfixed:
        return False
    return _within_tolerance(
        np.concatenate([logs for logs, _ in multipliers]),
        max(error for _, error in multipliers),
    )


def _selected_cells(
    projection: DemographicProjection, quantity: Quantity, year: int
) -> list[tuple[Any, ...]]:
    """The projection cells a count's filters select.

    Every cell the filters pass counts, a zero one included.
    """
    cells = projection.for_year(year)
    keep = np.ones(len(cells), dtype=bool)
    for condition in quantity.filters:
        keep &= condition.mask(_column_values(cells[condition.column]))
    columns = list(projection.cells)
    return [tuple(row) for row in cells.loc[keep, columns].itertuples(index=False)]


def _only_cell_persons(
    frames: Sequence[Frame],
    projection: DemographicProjection,
    quantity: Quantity,
    cells: Sequence[tuple[Any, ...]],
) -> bool:
    """Whether every weighted person the count's filters pass, in every
    frame, carries the values of one of ``cells``, and the filters pass at
    least one in the first (the base) frame: then the count is the sum of
    those cells' counts. A base frame whose filters pass no weighted person
    supports no cell, so none was fitted (static aging skips a cell no
    record supports); a projected frame that has emptied a fitted cell
    still counts that cell, as zero.

    The filters select cells of the projection, but on a frame they can
    also pass persons whose values are in no selected cell (an age the
    cells leave out), whose weights a cell fit does not fix. Static aging
    refuses such a frame (:func:`require_cell_coverage`); another method
    may not.
    """
    columns = list(projection.cells)
    for position, frame in enumerate(frames):
        person = frame.person
        if not cells or any(column not in person.columns for column in columns):
            return False
        keep = _frame_weights(frame, frame.schema.person_entity) > 0
        for condition in quantity.filters:
            keep &= condition.mask(_column_values(person[condition.column]))
        if position == 0 and not keep.any():
            return False
        # Compared exactly, as the filters select the cells: an age of 30
        # matches a cell coded 30.0, and 2**53 + 1 never matches 2**53.
        if not _in_cells(person.loc[keep, columns], columns, cells).all():
            return False
    return True


def _in_cells(
    table: pd.DataFrame, columns: Sequence[str], cells: Sequence[tuple[Any, ...]]
) -> np.ndarray:
    """Whether each row of ``table`` holds, in ``columns``, the values of one
    of ``cells``, each compared exactly (:func:`_member_key`): pandas
    compares an integer with a float as floats, so 2**53 + 1 would match a
    cell coded 2**53. Each column is looked up once among its cells' values
    (:func:`_member_codes`), and each row's codes once among the cells'."""
    found = np.zeros(len(table), dtype=bool)
    if not len(cells) or not len(table):
        return found
    columns = list(columns)
    try:
        cell_keys = [tuple(_member_key(value) for value in cell) for cell in cells]
    except TypeError as error:
        raise BackcastInputError(
            f"A cell of {columns} cannot be compared: {error}"
        ) from error
    known = np.ones(len(table), dtype=bool)
    row_codes = []
    cell_codes = []
    sizes = []
    for at, column in enumerate(columns):
        keys = list(dict.fromkeys(key[at] for key in cell_keys))
        try:
            codes = _member_codes(_column_values(table[column]), keys)
        except TypeError as error:
            raise BackcastInputError(
                f"Cell column {column!r} cannot be compared with a cell: {error}"
            ) from error
        known &= codes >= 0
        row_codes.append(codes)
        position = {key: index for index, key in enumerate(keys)}
        cell_codes.append([position[key[at]] for key in cell_keys])
        sizes.append(len(keys))
    # A cell holding a missing value matches no row.
    wanted = {
        codes
        for codes, keys in zip(zip(*cell_codes, strict=True), cell_keys, strict=True)
        if None not in keys
    }
    rows = np.flatnonzero(known)
    if not len(rows) or not wanted:
        return found
    if math.prod(sizes) < 2**62:
        # Each row's codes as one integer, in mixed radix, looked up at once.
        index = np.zeros(len(rows), dtype=np.int64)
        for codes, size in zip(row_codes, sizes, strict=True):
            index = index * size + codes[rows]
        targets = []
        for codes in wanted:
            number = 0
            for code, size in zip(codes, sizes, strict=True):
                number = number * size + code
            targets.append(number)
        found[rows] = np.isin(index, np.array(targets, dtype=np.int64))
    else:
        stacked = np.stack([codes[rows] for codes in row_codes], axis=1)
        found[rows] = [tuple(each) in wanted for each in stacked.tolist()]
    return found


def _cell_growth(
    projection: DemographicProjection,
    cell: tuple[Any, ...],
    base_year: int,
    target_year: int,
) -> float:
    values = []
    for year in (base_year, target_year):
        cells = projection.for_year(year)
        match = _in_cells(cells, projection.cells, (cell,))
        if np.count_nonzero(match) != 1:
            raise BackcastInputError(
                f"The demographic projection holds {np.count_nonzero(match)} "
                f"cells with the values {cell!r} in {year}, not one."
            )
        values.append(float(cells.loc[match, CELL_COUNT].sum()))
    return _log_growth(values[0], values[1])


def _log_growth(base: float, target: float) -> float:
    """``log(target / base)``, taken as ``log(target) - log(base)`` so that a
    growth factor too small or too large for a float keeps its precision.

    NaN unless both are finite, nonzero and of one sign, that is unless the
    growth factor is a finite positive number in exact arithmetic. A total of
    negative values in both years grows by the ratio of their magnitudes; it
    still measures another statistic than a positive amount, so it never
    targets one (:func:`_role`).
    """
    if not (math.isfinite(base) and math.isfinite(target)):
        return math.nan
    if (base > 0 and target > 0) or (base < 0 and target < 0):
        return math.log(abs(target)) - math.log(abs(base))
    return math.nan


def _same_growth(first: float, second: float, *, possibly: bool = False) -> bool:
    """Whether two log growths agree within :data:`SAME_SERIES_GROWTH_RTOL`
    in exact arithmetic; never when either is NaN. Each is read from floats,
    so their difference may be off by up to :data:`_GROWTH_ERROR`. A fit or
    an identity passes only when the difference is within the tolerance less
    that bound; with ``possibly``, for a flag that asks a reader to check
    provenance, it passes whenever the difference could be within the
    tolerance, up to that bound past it."""
    if not (math.isfinite(first) and math.isfinite(second)):
        return False
    gap = abs(first - second)
    if possibly:
        return gap <= SAME_SERIES_GROWTH_RTOL + _GROWTH_ERROR
    return gap <= SAME_SERIES_GROWTH_RTOL - _GROWTH_ERROR


def _growth_factor(log_growth: float) -> float:
    """``exp(log_growth)``: infinite past a float's range, zero below it and
    NaN for NaN, so a factor that cannot be shown never hides the error."""
    try:
        return math.exp(log_growth)
    except OverflowError:
        return math.inf


def _factor_text(log_growth: float) -> str:
    """A log growth shown as its factor, or as ``exp(...)`` when the factor
    is out of a float's range."""
    factor = _growth_factor(log_growth)
    if math.isnan(log_growth) or (0 < factor < math.inf):
        return f"{factor:.9g}"
    return f"exp({log_growth:.9g})"


def _require_same_growth(
    input_growth: float, actual_growth: float, series: str, what: str
) -> None:
    """Refuse an input and an actual that name one series of one kind unless
    their log growths are shown to agree (:func:`_same_growth`, which passes
    only when the computed difference plus a bound on its rounding is within
    the tolerance)."""
    if not _same_growth(input_growth, actual_growth):
        raise BackcastInputError(
            f"{what}: the input and the actual both name series {series!r}, but "
            f"the input grows by {_factor_text(input_growth)} and the actual by "
            f"{_factor_text(actual_growth)} ({_log_gap(input_growth, actual_growth)}), "
            "so they cannot be shown to grow alike, as one statistic of one "
            "series must. Check that both are the same vintage of the series."
        )


def _log_gap(first: float, second: float) -> str:
    """Two log growths, their difference and the tolerance, as text."""
    return (
        f"log growths {first:.9g} and {second:.9g}, {abs(first - second):.3g} "
        f"apart against a tolerance of {SAME_SERIES_GROWTH_RTOL:g}, less "
        f"{_GROWTH_ERROR:g} for rounding"
    )


def _shows_fit(
    predicted_growth: float | None, input_growth: float, *, possibly: bool = False
) -> bool:
    """Whether the method's own prediction grows as the input it is declared
    to fit: their log growths agree within :data:`SAME_SERIES_GROWTH_RTOL`.

    Read for the population and for a total. The population's identity
    rests on the method's ``targets_population`` declaration, which no
    frame check reads; a total's the frames establish only approximately:
    weights that nest to a relative 1e-9 or scale by one factor within 1e-9
    in log, signed amounts that
    cancel, a column the method creates, a column whose own total is zero.
    Each can leave a declared fit unmet, and no check of the frames bounds
    the aggregated sum in every case, so the prediction itself is checked:
    the bound is on the aggregated prediction, whatever the nesting, member
    ratio or column multiplier. A row that fails it is held out and its
    error scored. No count is targeted through cells, so none is checked
    against a cell's growth. The comparison is between the method's
    prediction and the input, never the actual: no role depends on the
    outcome scored. Both are log growths (:func:`_log_growth`), NaN when a
    level is zero or not finite, when the two levels differ in sign, or when
    the frame cannot measure a level at full precision; NaN never matches,
    as it never scores.
    """
    return predicted_growth is not None and _same_growth(
        predicted_growth, input_growth, possibly=possibly
    )


def _fits_input(
    projected: bool,
    kind: str,
    input_growth: float,
    actual_growth: float,
    series: str,
    what: str,
) -> tuple[bool, bool]:
    """Whether a row whose statistic is an input's own fits its actual, and
    whether, not fitting, it grows as an input of the other kind (log
    growths that could be within :data:`SAME_SERIES_GROWTH_RTOL`, allowing
    for rounding).

    Called only once the row is shown to measure the input's statistic: the
    same series, and the population or exactly the columns a total
    declares. The role then follows from the kinds alone. An input
    of the actual's kind fits it, and the two must be shown to grow alike
    (within the tolerance after allowing for rounding), or the run is
    refused. Growth corroborates the
    identity; it never establishes one.

    An input of the other kind does not fit: a projection is scored against
    the outturn, and an outturn against a projection. When the two could
    grow alike (log growths that could be within
    :data:`SAME_SERIES_GROWTH_RTOL`, allowing for rounding) the row stays
    held out and is flagged: an independent forecast can be right, and an
    input mislabelled by kind looks the same, so a reader checks the
    flagged rows' provenance.
    """
    if projected != (kind == PROJECTION):
        return False, _same_growth(input_growth, actual_growth, possibly=True)
    _require_same_growth(input_growth, actual_growth, series, what)
    return True, False


def _growth(base: Actual, target: Actual, metric: str) -> float:
    """The actual's log growth in ``metric`` (:func:`_log_growth`). An average
    derived from an amount and a count is refused below a normal float
    (:class:`Actual`), so its level is the quotient to within rounding."""
    return _log_growth(base.values[metric], target.values[metric])


def _measured_log_growth(
    base: Mapping[str, float], target: Mapping[str, float], metric: str
) -> float:
    """The log growth of ``metric`` between two :func:`measure_quantity`
    results. An average grows as its amount less its count, each a
    difference of logs of the levels: the quotient a frame's average holds
    can round, below a float's full precision, to the same value in both
    years while its amount grows."""
    if metric == AVERAGE:
        return _log_growth(base[AMOUNT], target[AMOUNT]) - _log_growth(
            base[COUNT], target[COUNT]
        )
    return _log_growth(base[metric], target[metric])


def _role(
    method: ProjectionMethod,
    inputs: ProjectionInputs,
    quantity: Quantity,
    metric: str,
    actuals: tuple[Actual, Actual],
    frames: Sequence[Frame],
    series_members: Mapping[str, frozenset[str]],
    predicted: Mapping[str, float],
) -> tuple[str, bool, bool, bool]:
    """Whether ``method`` fits this row by construction, whether it fits the
    row's constituent cells (from the actual's series and kind) without
    fitting the row, whether the row, held out, grows as an input of the
    other kind that it measures, and whether
    the row, held out as part of a total's statistic, is predicted to grow
    and grows as the total under a method that grows each column by it,
    aggregated where the method keeps each column's growth (each flag on
    log growths that could be within :data:`SAME_SERIES_GROWTH_RTOL`,
    allowing for rounding).

    It fits the row only when the statistic it fits is the one the row
    scores, and that is decided from declarations, never from the actual's
    growth. Every branch first requires that the method grows the row by an
    input of the actual's own series and that the row measures the input's
    statistic; :func:`_fits_input` then decides by kind, using growth only
    to refuse an input and an actual that claim one statistic but grow
    apart. A count is fitted only when it counts persons (the person entity
    of both frames), it is the unfiltered person count, the method grows
    persons by the population input and its predicted growth is that
    input's (:func:`_shows_fit`); a count of households or tax units is
    never fitted. A count of cells the method fits cell growth to, one or
    several, is never fitted: several grow with the frame's own base
    composition, which can differ from the published one, and one is sure
    to grow as the cell's fit only when the method keeps each person, their
    cell values and the weights the fit set, which the frames cannot show:
    moving persons between cells removes that guarantee, though a swap of
    equal weights can keep the count. When every person it counts, in both
    frames, is in a selected cell (:func:`_only_cell_persons`) and the
    cells are of the actual's kind, it is held out and marked as having
    fitted constituents; a mark never moves a row out of a summary. A count
    of one such cell of the other kind is flagged instead when it grows as
    the cell's input. An amount is fitted when it is the unfiltered sum of
    exactly the columns a preserved total measures
    (:meth:`ProjectionInputs.statistic_columns`), aggregated to an entity on
    which the method keeps the sum's growth (:func:`_aggregation_preserves`),
    and its predicted growth is the total's (:func:`_shows_fit`); when other
    columns follow the total too, in either frame, the method must also
    grow each column by the total. Part of a total's statistic is another
    statistic, held out. Under a method that grows each column by the
    total, aggregated where the method keeps each column's growth, a part
    whose predicted growth and actual growth could both be the total's
    (within :data:`SAME_SERIES_GROWTH_RTOL`, of the same kind, allowing for
    rounding) would have an error of about zero by the method's algebra, so
    it is flagged: the total may measure that part alone, undeclared. The
    flag says the growths could match, not that they do. An average is never fitted: its count is of
    units with a positive amount, which is not the population. ``actuals``
    are the base- and target-year actuals, ``frames`` the base and the
    projected frame.
    """
    base, target = actuals
    series, kind = target.series, target.kind
    # A count of persons counts the person entity of every frame: a
    # projected frame that names another entity so counts something else.
    persons = all(quantity.entity == each.schema.person_entity for each in frames)

    def count() -> tuple[bool, bool, bool]:
        alike = False
        if (
            method.targets_population
            and inputs.input_series(POPULATION_INPUT) == series
            and persons
            and not quantity.filters
            and not quantity.amount_columns
        ):
            population_growth = _log_growth(
                inputs.population[base.year], inputs.population[target.year]
            )
            fitted, alike = _fits_input(
                POPULATION_INPUT in inputs.projected_inputs,
                kind,
                population_growth,
                _growth(base, target, COUNT),
                series,
                f"{method.name} population for {quantity.name}",
            )
            if fitted and _shows_fit(predicted.get(COUNT), population_growth):
                return True, False, False
        cell_series, projected = method.fitted_cells(inputs, quantity.count_margin)
        if not (
            quantity.count_margin
            and persons
            and method.fits_cell_growth
            and cell_series == series
            and set(quantity.count_margin) <= set(method.cells(inputs))
        ):
            return False, False, alike
        same_kind = projected == (kind == PROJECTION)
        projection = method.projection(inputs)
        if projection is None:
            return False, False, alike
        cells = _selected_cells(projection, quantity, base.year)
        if not _only_cell_persons(frames, projection, quantity, cells):
            # The count selects no fitted cell, or also takes in persons
            # outside the selected cells, whose weights the fit does not fix.
            return False, False, alike
        # A count of fitted cells, one or several, is held out and marked.
        # Several grow with the frame's base composition. One is sure to grow
        # as the cell's fit only when the method keeps each person, their
        # cell values and the weights the fit set, which the frames cannot
        # show; moving persons between cells removes that guarantee.
        if not same_kind and len(cells) == 1:
            # Fitted to the other kind: the error is evidence, flagged when
            # the actual grows as the cell's input (an input mislabelled by
            # kind looks the same).
            (cell,) = cells
            cell_alike = _same_growth(
                _cell_growth(projection, cell, base.year, target.year),
                _growth(base, target, COUNT),
                possibly=True,
            )
            return False, False, alike or cell_alike
        return False, same_kind, alike

    def amount() -> tuple[bool, bool, bool]:
        names = {inputs.column_series.get(c) for c in quantity.amount_columns}
        name = next(iter(names)) if len(names) == 1 else None
        if not (
            method.preserves_series_totals
            and not quantity.filters
            and name is not None
            and name in inputs.series.totals
            and inputs.input_series(name) == series
            # The row's amount and its actuals are positive; a total that
            # is not measures another statistic, whatever its growth.
            and inputs.series.value(name, base.year) > 0
            and _aggregation_preserves(method, quantity, frames)
        ):
            return False, False, False
        projected = name in inputs.projected_inputs
        total_growth = _log_growth(
            inputs.series.value(name, base.year),
            inputs.series.value(name, target.year),
        )
        statistic = inputs.statistic_columns(name)
        if set(quantity.amount_columns) != statistic:
            # Part of the total's statistic: another statistic, held out.
            # When a method that grows each column by the total predicts
            # the part to grow as the total, and the part's actual grows so
            # too (within the tolerance), the error is about zero by the
            # method's algebra. That is evidence when the total measures
            # every column, and a fit when it measures this part alone and
            # its statistic is undeclared; growth cannot say which, so the
            # row is flagged for the declaration to be checked.
            part = (
                set(quantity.amount_columns) < statistic
                and method.preserves_each_column
                and projected == (kind == PROJECTION)
                and _shows_fit(predicted.get(AMOUNT), total_growth, possibly=True)
                and _same_growth(
                    total_growth, _growth(base, target, AMOUNT), possibly=True
                )
            )
            return False, False, part
        if statistic != series_members.get(name) and not method.preserves_each_column:
            return False, False, False
        fitted, alike = _fits_input(
            projected,
            kind,
            total_growth,
            _growth(base, target, AMOUNT),
            series,
            f"{method.name} total {name!r} for {quantity.name}",
        )
        return fitted and _shows_fit(predicted.get(AMOUNT), total_growth), alike, False

    if metric == COUNT:
        fitted, constituents, alike = count()
        return (TARGETED if fitted else HELD_OUT), constituents, alike, False
    if metric == AMOUNT:
        fitted, alike, part = amount()
        return (TARGETED if fitted else HELD_OUT), False, alike, part
    # An average's count is of units with a positive amount, which is not
    # the population, so no method fits an average.
    return HELD_OUT, False, False, False


def _series_members(
    inputs: ProjectionInputs, frames: Sequence[Frame]
) -> dict[str, frozenset[str]]:
    """Each total's mapped columns present in any of ``frames``.

    A method that keeps only a total's combined growth keeps a sum's growth
    only over every column that follows the total, in the base frame and
    in the frame it projects: a column the method creates takes a share of
    the total too.
    """
    present = {
        column
        for each in frames
        for entity in each.entities
        for column in each.table(entity).columns
    }
    members: dict[str, frozenset[str]] = {}
    for column, name in inputs.column_series.items():
        if column in present:
            members[name] = members.get(name, frozenset()) | {column}
    return members


def _ratio(numerator: float, denominator: float) -> float:
    if (
        not (math.isfinite(numerator) and math.isfinite(denominator))
        or denominator == 0
    ):
        return math.nan
    return numerator / denominator


def _full_factor(factor: float) -> bool:
    """Whether a growth factor is finite, positive and in a float's normal
    range, where a float holds it with its full 53 bits. A conservative
    test: below that range a float holds a factor with fewer bits, so it may
    have rounded by more than a score can read, and a method applying it
    would carry that rounding into every level it scales; a factor there
    that happens to be exact (2**-1023, say) is refused all the same, as is
    the least normal float itself, to which a factor just below it rounds."""
    return math.isfinite(factor) and factor > sys.float_info.min


def _check_quantities(
    frame: Frame,
    quantities: Sequence[Quantity],
    actuals: ActualSet,
    years: Sequence[int],
) -> None:
    names = [q.name for q in quantities]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise BackcastInputError(f"Duplicate quantity names {duplicates}.")
    if not quantities:
        raise BackcastInputError("A backcast needs at least one quantity.")
    for quantity in quantities:
        if quantity.entity not in frame.entities:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} counts {quantity.entity!r}, which the "
                "frame does not have."
            )
        if quantity.count_margin and quantity.entity != frame.schema.person_entity:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} counts {quantity.entity!r} but names "
                "a person count margin; person cells do not decide a group count."
            )
        for column in quantity.columns():
            try:
                frame.column_entity(column)
            except (KeyError, ValueError) as error:
                raise BackcastInputError(
                    f"Quantity {quantity.name!r} needs column {column!r}, which the "
                    "frame lacks."
                ) from error
        found = [actuals.get(quantity.name, year) for year in years]
        periods = {actual.period for actual in found}
        if len(periods) != 1:
            raise BackcastInputError(
                f"Actuals for {quantity.name!r} mix period types {sorted(periods)} "
                f"across {list(years)}; growth needs one series."
            )
        series = {actual.series for actual in found}
        if len(series) != 1:
            raise BackcastInputError(
                f"Actuals for {quantity.name!r} come from different series "
                f"{sorted(series)} across {list(years)}; growth needs one series."
            )
        kinds = {actual.kind for actual in found}
        if len(kinds) != 1:
            raise BackcastInputError(
                f"Actuals for {quantity.name!r} mix outturns and projections "
                f"across {list(years)}; growth needs one kind, so a projected "
                "year cannot score against an outturn of another."
            )
        for actual in found:
            missing = sorted(set(quantity.metrics) - set(actual.values))
            if missing:
                raise BackcastInputError(
                    f"Actual for {quantity.name!r} in {actual.year} lacks {missing}."
                )
            non_positive = sorted(
                metric for metric in quantity.metrics if actual.values[metric] <= 0
            )
            if non_positive:
                raise BackcastInputError(
                    f"Actual for {quantity.name!r} in {actual.year} has non-positive "
                    f"{non_positive}; growth from or to zero is undefined."
                )
        comparable = {actual.level_comparable for actual in found}
        if len(comparable) != 1:
            raise BackcastInputError(
                f"Actuals for {quantity.name!r} disagree on level comparability."
            )


def backcast(
    frame: Frame,
    *,
    base_year: int,
    target_year: int,
    methods: Sequence[ProjectionMethod],
    inputs: ProjectionInputs,
    quantities: Sequence[Quantity],
    actuals: ActualSet | Iterable[Actual],
) -> BackcastResult:
    """Project ``frame`` with each method and score it against actuals.

    Args:
        frame: The base-year frame.
        base_year: The year the frame describes. A year the frame's metadata
            declares must equal it.
        target_year: A later year with published actuals.
        methods: Methods to compare; names must be unique.
        inputs: Demographics, population and series for both years.
        quantities: What to score.
        actuals: Base- and target-year actuals for every quantity.

    Returns:
        A :class:`BackcastResult`.

    Raises:
        BackcastInputError: On a missing or non-positive actual, or one
            whose amount per count a float cannot hold at full precision, a
            series value, population or actual value that is not a real
            number a float holds to one part in 2**53, a series value that
            is not finite, a column value a float does not hold exactly, a base frame whose amount the harness cannot measure at
            full precision, a period-type or series mismatch between the
            years, a frame or projection for the wrong year, inputs that
            miss a year or map a column to a total or index whose growth
            between the years is not a finite factor above the least
            normal float, 2**-1022 (uniform growth refuses such a population growth,
            weights it would scale past a float's range or below its normal
            range, amounts it would scale past its range or round below its
            normal range, and a column to scale with a value a float does not
            hold exactly), a filter column value a bound cannot be compared
            with, an input and an actual of one statistic and kind not shown to
            grow alike, a
            quantity column the frame lacks, or a filter column with missing
            values.
    """
    if any(not _is_integer(year) for year in (base_year, target_year)):
        raise BackcastInputError(
            f"Base and target years must be integers: {_typed(base_year)}, "
            f"{_typed(target_year)}."
        )
    base_year, target_year = int(base_year), int(target_year)
    # Read once: a one-shot iterable is checked and then scored as stored.
    methods = _read_collection(methods, "methods", BackcastInputError, names=False)
    quantities = _read_collection(
        quantities, "quantities", BackcastInputError, names=False
    )
    for label, given, kind in (
        ("methods", methods, ProjectionMethod),
        ("quantities", quantities, Quantity),
    ):
        stray = [
            (index, type(item).__name__)
            for index, item in enumerate(given)
            if type(item) is not kind
        ]
        if stray:
            raise BackcastInputError(
                f"{label} holds a value that is not a {kind.__name__}: "
                f"(position, type) {stray}."
            )
    if type(inputs) is not ProjectionInputs:
        raise BackcastInputError(
            f"inputs must be a ProjectionInputs, not a {type(inputs).__name__}."
        )
    if target_year <= base_year:
        raise BackcastInputError(
            f"Target year {target_year} must follow base year {base_year}."
        )
    declared = _frame_year(frame, BASE_YEAR_KEYS)
    if declared is not None and declared != base_year:
        raise BackcastInputError(
            f"The base frame describes {declared}, not base year {base_year}."
        )
    method_names = [m.name for m in methods]
    if not methods or len(set(method_names)) != len(method_names):
        raise BackcastInputError(f"Methods need unique names; got {method_names}.")
    inputs.require_years(base_year, target_year)
    # Read once into an ActualSet of the class exactly: a subclass is read
    # through its iteration, once, and its own methods never run again.
    actual_set = actuals if type(actuals) is ActualSet else ActualSet(actuals)
    _check_quantities(frame, quantities, actual_set, (base_year, target_year))

    base_measured = {q.name: _measure(frame, q) for q in quantities}
    base_values = {name: values for name, (values, _) in base_measured.items()}
    for quantity in quantities:
        imprecise = sorted(set(quantity.metrics) & base_measured[quantity.name][1])
        if imprecise:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} sums, on the base frame, to an "
                f"amount below a float's normal range that one rounding moves by "
                f"more than {MEASUREMENT_RTOL:g} of it, so its {imprecise} is not "
                f"measured to {MEASUREMENT_RTOL:g}; growth from it would carry "
                "that rounding. "
                "That is a gap in the base frame."
            )
        # An average grows as its amount less its count, so those are the
        # levels its growth reads; the quotient may round out of range.
        levels = {
            level
            for metric in quantity.metrics
            for level in ((AMOUNT, COUNT) if metric == AVERAGE else (metric,))
        }
        for level in sorted(levels):
            value = base_values[quantity.name][level]
            if not math.isfinite(value) or value <= 0:
                raise BackcastInputError(
                    f"Quantity {quantity.name!r} measures {level} {value} on the "
                    "base frame; growth from it is undefined, so it would score "
                    "no method. That is a gap in the base frame."
                )
    rows = []
    diagnostics: dict[str, Mapping[str, Any]] = {}
    for method in methods:
        output = method.project(frame, base_year, target_year, inputs)
        if isinstance(output, Frame):
            output = MethodOutput(frame=output)
        # Read once, as the harness's own class: the year check, the
        # measurements and the roles all read this one frame.
        if type(output) is not MethodOutput or not isinstance(output.frame, Frame):
            raise BackcastInputError(
                f"Method {method.name!r} returned {type(output).__name__}, not a "
                "frame or a MethodOutput holding one."
            )
        projected = output.frame
        _projected_year(frame, projected, method.name, target_year)
        diagnostics[method.name] = dict(output.diagnostics)
        series_members = _series_members(inputs, (frame, projected))
        for quantity in quantities:
            base_actual = actual_set.get(quantity.name, base_year)
            target_actual = actual_set.get(quantity.name, target_year)
            # Measured once on the projected frame: every metric's predicted
            # level and log growth, read by both the score and the check that
            # a declared fit shows in the frame.
            base_measured = base_values[quantity.name]
            measured = measure_quantity(projected, quantity)
            predicted_growths = {
                metric: _measured_log_growth(base_measured, measured, metric)
                for metric in quantity.metrics
            }
            for metric in quantity.metrics:
                predicted = measured[metric]
                actual = target_actual.values[metric]
                predicted_base = base_measured[metric]
                actual_base = base_actual.values[metric]
                # A difference of logs of the levels (of an average's amount
                # and count), so a growth factor, or a ratio of two, out of a
                # float's range keeps its error. Both actual levels and the
                # predicted base are finite and positive (refused otherwise),
                # so only a predicted level that is not leaves a row without
                # one.
                actual_growth = _growth(base_actual, target_actual, metric)
                log_growth_error = predicted_growths[metric] - actual_growth
                role, constituents, alike, part = _role(
                    method,
                    inputs,
                    quantity,
                    metric,
                    (base_actual, target_actual),
                    (frame, projected),
                    series_members,
                    predicted_growths,
                )
                kind = (
                    PROJECTION
                    if PROJECTION in (base_actual.kind, target_actual.kind)
                    else OUTTURN
                )
                rows.append(
                    {
                        "method": method.name,
                        "quantity": quantity.name,
                        "family": quantity.family,
                        "entity": quantity.entity,
                        "metric": metric,
                        "role": role,
                        "base_year": base_year,
                        "target_year": target_year,
                        "predicted_base": predicted_base,
                        "actual_base": actual_base,
                        "predicted": predicted,
                        "actual": actual,
                        "level_ratio_base": _ratio(predicted_base, actual_base),
                        "level_ratio": _ratio(predicted, actual),
                        "predicted_growth": _growth_factor(predicted_growths[metric]),
                        "actual_growth": _growth_factor(actual_growth),
                        "growth_ratio": _growth_factor(log_growth_error),
                        "log_growth_error": log_growth_error,
                        "constituents_fitted": constituents,
                        "same_growth_other_kind": alike,
                        "same_growth_part_of_total": part,
                        "actual_kind": kind,
                        "level_comparable": target_actual.level_comparable,
                        "period": target_actual.period,
                        "series": target_actual.series,
                        "vintage": inputs.vintage,
                        "source_url": target_actual.source.url,
                    }
                )
    used = [
        actual_set.get(q.name, year)
        for q in quantities
        for year in (base_year, target_year)
    ]
    return BackcastResult(
        base_year=base_year,
        target_year=target_year,
        vintage=inputs.vintage,
        table=pd.DataFrame(rows, columns=list(TABLE_COLUMNS)),
        diagnostics=diagnostics,
        methods={m.name: m.description for m in methods},
        quantities={q.name: q.description for q in quantities},
        actuals=tuple(_actual_record(actual) for actual in used),
        inputs_source=inputs.source,
        input_series=inputs.described(),
        method_inputs={m.name: m.described() for m in methods},
    )


def _actual_record(actual: Actual) -> dict[str, Any]:
    source = actual.source
    return {
        "quantity": actual.quantity,
        "year": actual.year,
        "period": actual.period,
        "series": actual.series,
        "kind": actual.kind,
        "values": dict(actual.values),
        "level_comparable": actual.level_comparable,
        "note": actual.note,
        "source": {
            "url": source.url,
            "retrieved": source.retrieved,
            "sha256": source.sha256,
            "locator": source.locator,
            "publisher": source.publisher,
            "archive_url": source.archive_url,
        },
    }


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------

REPORT_SCHEMA_VERSION = 4


def _json_safe(value: Any) -> Any:
    """Strict-JSON values: NaN and infinities become null, numpy becomes Python.

    Mapping keys become text; two keys with the same text are refused rather
    than one silently replacing the other.
    """
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            text = str(key)
            if text in result:
                raise BackcastInputError(
                    f"A report mapping has two keys that read {text!r}."
                )
            result[text] = _json_safe(item)
        return result
    if type(value) is np.ndarray and value.dtype.kind == "V":
        # A structured array's fields would be written as bare tuples, a
        # date or duration field among them as its tick count; a void
        # array's raw bytes as bytes.
        held = (
            f"a structured NumPy array (fields {list(value.dtype.names)})"
            if value.dtype.names
            else f"a void NumPy array (raw bytes, {value.dtype})"
        )
        raise BackcastInputError(
            f"A report value is {held}; methods report plain arrays of numbers or text."
        )
    if isinstance(value, (np.datetime64, np.timedelta64)) or (
        type(value) is np.ndarray and value.dtype.kind in "mM"
    ):
        # NumPy's durations are integers to isinstance, and would be written
        # as their bare tick counts.
        raise BackcastInputError(
            f"A report value is a NumPy date or duration ({_shown(value)}), "
            "which JSON holds only as a number without its unit; methods "
            "report numbers, text, lists, arrays and mappings of them."
        )
    if type(value) is np.ndarray:
        return _json_safe(value.tolist())
    if isinstance(value, np.ndarray):
        raise BackcastInputError(
            f"A report value is a {type(value).__name__}, a subclass of NumPy's "
            "array (a masked array's masked values would be written as null); "
            "methods report plain arrays."
        )
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, str):
        return value
    raise BackcastInputError(
        f"A report value of type {type(value).__name__} is not JSON; methods "
        "report numbers, text, lists, arrays and mappings of them."
    )


def backcast_report(result: BackcastResult) -> dict[str, Any]:
    """The result as a strict-JSON document."""
    return _json_safe(
        {
            "schema_version": REPORT_SCHEMA_VERSION,
            "kind": "static_aging_backcast",
            "base_year": result.base_year,
            "target_year": result.target_year,
            "vintage": result.vintage,
            "inputs_source": result.inputs_source,
            "input_series": dict(result.input_series),
            "scoring": (
                "growth error: log(predicted target / predicted base) - "
                "log(actual target / actual base), each a difference of logs of "
                "the levels (a frame's average: its amount's less its count's), "
                "per quantity and metric; held_out rows against "
                "outturns only in the summary, rows against projections in the "
                "projection summary; a row is targeted only when the method "
                "fits the series and kind the actual reports, with an absolute "
                "log growth error of at most 2e-9 give or take rounding, a "
                "count only "
                "when it is the population (never through fitted cells: a "
                "count of fitted cells is held out, and constituents_fitted "
                "marks it when the method fits each cell's growth, the cells "
                "are of the actual's series and kind, and every person it "
                "counts is in a selected cell), "
                "an amount only when it sums exactly the columns a positive "
                "total measures (input_series.total_columns), on an entity where "
                "the frames keep its growth, and an average never; never by "
                "the actual's growth; the population count and an amount "
                "only when the method's predicted growth is also the input's "
                "(log growths within 1e-9); same_growth_other_kind flags a "
                "held-out row that grows as an input of the other kind that the "
                "method grows it by (log growths that could be within 1e-9, "
                "allowing for rounding; for a count of "
                "one fitted cell of the other kind, its actual compared with "
                "the cell's input); "
                "same_growth_part_of_total flags a held-out part of a total's "
                "statistic that is predicted to grow and grows as the total "
                "(log growths that could be within 1e-9), under a method "
                "that grows each column by it, aggregated where the method "
                "keeps each column's growth; flags never move a row; any "
                "unscorable row (a predicted target-year level that is zero, "
                "negative, not finite or not measured at full precision; for an "
                "average, its amount or count) "
                "makes the summaries of its method and metric incomplete"
            ),
            "methods": dict(result.methods),
            "method_inputs": dict(result.method_inputs),
            "quantities": dict(result.quantities),
            "summary": result.summary().to_dict(orient="records"),
            "common_summary": result.common_summary().to_dict(orient="records"),
            "projection_summary": result.projection_summary().to_dict(orient="records"),
            "rows": result.table.to_dict(orient="records"),
            "diagnostics": {k: dict(v) for k, v in result.diagnostics.items()},
            "actuals": [dict(record) for record in result.actuals],
        }
    )


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    if isinstance(value, float):
        if value != 0 and not 1e-3 <= abs(value) < 1e6:
            return f"{value:.{digits}g}"
        return f"{value:.{digits}f}"
    return str(value)


_VINTAGE_NOTES = {
    REALIZED: " (target-year outturns: scores the method alone).",
    FORECAST: " (projected from the base year: scores method and forecast together).",
    MIXED: (
        " (outturns mixed with projections, or projections made after the base "
        "year: neither the method alone nor a real-time forecast)."
    ),
}


def _summary_lines(summary: pd.DataFrame) -> list[str]:
    lines = [
        "| Method | Metric | Held out | Of which constituent cells fitted | Targeted | Unscorable | Mean abs log growth error | Max |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        incomplete = "incomplete" if not row["complete"] else None
        lines.append(
            f"| {row['method']} | {row['metric']} | {row['n_held_out']} | "
            f"{row['n_constituents_fitted']} | "
            f"{row['n_targeted']} | {row['n_unscorable']} | "
            f"{incomplete or _fmt(row['mean_abs_log_growth_error'])} | "
            f"{incomplete or _fmt(row['max_abs_log_growth_error'])} |"
        )
    return lines


def _row_lines(rows: pd.DataFrame, actual: str = "Actual growth") -> list[str]:
    lines = [
        "| Method | Quantity | Metric | Predicted growth | "
        f"{actual} | Growth ratio | Log growth error | Level ratio (target) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows.to_dict(orient="records"):
        level = (
            _fmt(row["level_ratio"]) if row["level_comparable"] else "not comparable"
        )
        quantity = row["quantity"] + (
            " (constituent cells fitted)" if row["constituents_fitted"] else ""
        )
        lines.append(
            f"| {row['method']} | {quantity} | {row['metric']} | "
            f"{_fmt(row['predicted_growth'])} | {_fmt(row['actual_growth'])} | "
            f"{_fmt(row['growth_ratio'])} | {_fmt(row['log_growth_error'])} | "
            f"{level} |"
        )
    return lines


def backcast_markdown(result: BackcastResult) -> str:
    """A short Markdown report: summaries by metric, then the rows."""
    table = result.table
    outturn = table["actual_kind"] == OUTTURN
    held = table["role"] == HELD_OUT
    lines = [
        f"# Static aging backcast: {result.base_year} to {result.target_year}",
        "",
        f"Inputs vintage: **{result.vintage}**" + _VINTAGE_NOTES[result.vintage],
        "",
        "Each row compares predicted growth from the base year with actual growth "
        "from the same series. `growth ratio` above 1 means the method grew the "
        "quantity faster than it actually grew. A row is targeted, and excluded "
        "from the method's summary, when the method fits an input of the series "
        "and kind (outturn or projection) the row's actual reports; a count is "
        "targeted only when it is the population. A count "
        "of cells the method fits is held out. It is marked, its error not "
        "independent of the fit, when the method fits each cell's growth, the "
        "cells are of the actual's series and kind, and every person it counts "
        "is in a selected cell; a count of one such cell of the other kind is "
        "flagged instead when its actual grows as the cell's input. "
        "An amount is targeted only when it sums exactly the columns its "
        "positive input total measures, on an entity where the frames keep its "
        "growth; the "
        "population count and an amount are targeted only when the method's "
        "predicted growth is also the input's (log growths within 1e-9). An "
        "average is "
        "never targeted. Part of a total is another statistic and held out, "
        "whatever its growth. Marks and flags never move a row. An unscorable "
        "row (a predicted target-year level that is zero, negative, not "
        "finite or not measured at full precision; for an average, its "
        "amount or count) makes its method's "
        "summaries for that metric incomplete.",
        "",
        "## Summary (held-out rows against outturns)",
        "",
        *_summary_lines(result.summary()),
        "",
        "## Common summary (outturn rows every method holds out)",
        "",
        *_summary_lines(result.common_summary()),
        "",
        "## Held-out rows against outturns",
        "",
        *_row_lines(table[held & outturn]),
    ]
    projected = table[~outturn]
    if len(projected):
        lines += [
            "",
            "## Comparisons with projections",
            "",
            "These rows score a method against another projection of the year "
            "(a CBO baseline, say), not against what happened. Agreement is not "
            "accuracy, so they stay out of the summaries above.",
            "",
            *_summary_lines(result.projection_summary()),
            "",
            *_row_lines(projected[projected["role"] == HELD_OUT], "Projected growth"),
        ]
    targeted = table[table["role"] == TARGETED]
    if len(targeted):
        lines += [
            "",
            "## Targeted rows",
            "",
            "Fitted by construction, so not evidence. Each one's predicted "
            "log growth is within 1e-9 of its input's, and its input's within "
            "1e-9 of its actual's, so its absolute log growth error is at most "
            "2e-9, give or take rounding.",
        ]
        for kind, heading, actual in (
            (OUTTURN, "Against outturns", "Actual growth"),
            (PROJECTION, "Against projections", "Projected growth"),
        ):
            rows = targeted[targeted["actual_kind"] == kind]
            if len(rows):
                lines += ["", f"### {heading}", "", *_row_lines(rows, actual)]
    alike = table[table["same_growth_other_kind"]]
    if len(alike):
        lines += [
            "",
            "## Held out, growing as an input of the other kind",
            "",
            "Each row's actual is of one kind (outturn or projection) and the "
            "input the method fits is of the other, so the row is held out. "
            "The population and a total measure the input's own statistic. A "
            "count of one cell the method fits is flagged on the cell's growth "
            "alone, which does not show the method kept the persons the fit "
            "set. Its actual grows as that input does (log growths that "
            "could be within 1e-9, allowing for rounding): an independent "
            "forecast that was right, or an "
            "input whose vintage is mislabelled. Check its provenance before "
            "reading the row as evidence.",
        ]
        for kind, heading, actual in (
            (OUTTURN, "Against outturns", "Actual growth"),
            (PROJECTION, "Against projections", "Projected growth"),
        ):
            rows = alike[alike["actual_kind"] == kind]
            if len(rows):
                lines += ["", f"### {heading}", "", *_row_lines(rows, actual)]
    parts = table[table["same_growth_part_of_total"]]
    if len(parts):
        lines += [
            "",
            "## Held out, part of a total growing as the total",
            "",
            "Each row sums some of the columns that one input total measures, "
            "so it is another statistic and held out. The method grows each "
            "column by the total, on an entity where it keeps each column's "
            "growth, and both the prediction and the actual grow as the total "
            "(log growths that could be within 1e-9, allowing for rounding), "
            "so the error is about zero by "
            "construction. That is evidence if the "
            "total measures every column, and a fit if it measures only this "
            "row's: then declare its columns in total_columns.",
        ]
        for kind, heading, actual in (
            (OUTTURN, "Against outturns", "Actual growth"),
            (PROJECTION, "Against projections", "Projected growth"),
        ):
            rows = parts[parts["actual_kind"] == kind]
            if len(rows):
                lines += ["", f"### {heading}", "", *_row_lines(rows, actual)]
    failed = table[table["log_growth_error"].isna()]
    if len(failed):
        lines += [
            "",
            "## Unscorable rows",
            "",
            "A predicted target-year level that is zero, negative, not finite "
            "or not measured at full precision, for an average its amount or "
            "count (the base frame's levels are checked positive before any "
            "method runs). Each one makes its "
            "method's summaries for that metric incomplete.",
            "",
            "| Method | Quantity | Metric | Role | Predicted base | Predicted |",
            "|---|---|---|---|---:|---:|",
            *(
                f"| {row['method']} | {row['quantity']} | {row['metric']} | "
                f"{row['role']} | {_fmt(row['predicted_base'])} | "
                f"{_fmt(row['predicted'])} |"
                for row in failed.to_dict(orient="records")
            ),
        ]
    lines += ["", "## Actual sources", ""]
    seen = set()
    for record in result.actuals:
        source = record["source"]
        key = (source["url"], source["sha256"])
        if key in seen:
            continue
        seen.add(key)
        archive = (
            f", archived at {source['archive_url']}" if source["archive_url"] else ""
        )
        lines.append(
            f"- {source['url']}{archive} (retrieved {source['retrieved']}, sha256 "
            f"`{source['sha256'][:12]}…`)"
        )
    return "\n".join(lines) + "\n"
