"""AI-exposure scores for UK SOC 2020 occupation codes.

This module ships a pre-built crosswalk
(``ai_exposure_data/uk_soc2020_ai_exposure.csv``) that attaches occupation-level
AI-exposure measures to every SOC 2020 unit group (4-digit), plus an aggregated
major-group (1-digit) table weighted by ASHE employment. Lookups fall back from
4-digit to 3-digit to 2-digit parent means so that partially coded microdata
still receives a score.

Measures
--------
``c_aioe`` (primary)
    Complementarity-adjusted AI occupational exposure,
    ``AIOE * (1 - (theta - theta_min))``, following Pizzinelli et al. (2023,
    IMF WP/23/216) and its UK/Ireland application in Williamson et al. (2025,
    J Labour Market Res 59:30). AIOE is Felten, Raj and Seamans (2021). The
    packaged values are reproduced by composing at US SOC 2010 and averaging
    onto UK codes afterwards, with ``theta_min`` = 0.348403, the lowest theta
    over the 759 US SOC 2018 occupations (51-9031). So the column is not the
    formula applied to this table's own ``felten_aioe`` and theta.
``complementarity`` / ``complementarity_theta``
    The AI complementarity score theta in [0, 1], computed from O*NET 27.3 on
    the recipe in IMF WP/23/216: 11 work contexts and the Job Zone, grouped
    into six equally weighted components. The lowest and highest occupations
    are the paper's (US SOC 51-9031 and 29-1022). The levels are about 0.04
    higher: 0.348, 0.614 and 0.818 for the minimum, median and maximum,
    against about 0.31, 0.58 and 0.78. A different O*NET release may explain
    that; it has not been tested. The paper names outdoor exposure without an
    O*NET element, and "Outdoors, Exposed to Weather" is used for it.
``dsit_aioe`` / ``dsit_llm``
    Standardised AIOE and LLM-only exposure on UK SOC 2010 4-digit codes from
    the DSIT/DfE report "The impact of AI on UK jobs and training" (Nov 2023),
    Annex 1, mapped SOC 2010 -> SOC 2020 with the ONS coding index. These are
    the official UK mappings of the Felten scores.
``eloundou_beta``
    Eloundou et al. (2023) "GPTs are GPTs" beta, as rated by people:
    ``E1 + 0.5 * E2``. E1 is the share of an occupation's tasks a language
    model alone can halve the time of, and E2 the share that also needs
    software built on it, which counts half. In [0, 1].
``felten_aioe``
    Felten, Raj and Seamans (2021) standardised AIOE.

Crosswalk construction
----------------------
US-based measures go US SOC 2018 -> US SOC 2010 (BLS crosswalk, Nov 2017) ->
ISCO-08 (BLS ISCO-08/SOC 2010 crosswalk, 2012) -> SOC 2020 (ONS SOC 2020
Volume 2 coding index, version 14 without the entries new in it). Felten's
scores are published on SOC 2010 and join there. Several links to one code are
averaged without weights. A measure with no link is filled from its 3-digit,
then 2-digit, sibling mean and named in ``filled_measures``.

``mapping_quality`` describes the whole row: ``imputed-from-parent`` if any
measure was filled, ``direct`` if every step followed a single scored
occupation, else ``chained``. The major-group table weights unit groups by
ASHE Table 14 (2025) employee-job counts on SOC 2020 4-digit codes.

:mod:`~microcosm.build.uk_runtime.ai_exposure_sources` rebuilds every column
from the published files.

Sources and licences
--------------------
- Eloundou et al. (2023), github.com/openai/GPTs-are-GPTs (MIT licence).
- Felten, Raj and Seamans (2021), github.com/AIOE-Data/AIOE (public GitHub
  release accompanying the paper).
- Pizzinelli et al. (2023), IMF Working Paper WP/23/216 (methodology).
- O*NET 27.3 Database by the US Department of Labor, Employment and Training
  Administration (USDOL/ETA), used under CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/). PolicyEngine modified it:
  work-context ratings and Job Zones were rescaled, averaged to six-digit
  occupations and combined into theta. USDOL/ETA has not approved, endorsed
  or tested these modifications.
- DSIT/DfE (2023), "The impact of AI on UK jobs and training", Annex 1,
  gov.uk (Open Government Licence v3.0).
- ONS SOC 2020 Volumes 1-2 and ASHE Table 14 (Open Government Licence v3.0).
- BLS SOC crosswalks (US public domain).
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from importlib import resources as importlib_resources

import numpy as np
import pandas as pd

MEASURE_TO_COLUMN = {
    "c_aioe": "c_aioe",
    "complementarity": "complementarity_theta",
    "complementarity_theta": "complementarity_theta",
    "dsit_aioe": "dsit_aioe",
    "dsit_llm": "dsit_llm",
    "eloundou_beta": "eloundou_beta",
    "felten_aioe": "felten_aioe",
}
MAPPING_QUALITIES = ("direct", "chained", "imputed-from-parent")

_DATA_DIR = "ai_exposure_data"
_UNIT_GROUP_FILE = "uk_soc2020_ai_exposure.csv"
_MAJOR_GROUP_FILE = "uk_soc2020_major_group_ai_exposure.csv"


def _data_path(filename: str):
    return importlib_resources.files("microcosm.build.uk_runtime").joinpath(
        _DATA_DIR, filename
    )


@lru_cache(maxsize=1)
def load_ai_exposure_table() -> pd.DataFrame:
    """SOC 2020 unit-group (4-digit) AI-exposure crosswalk."""

    with importlib_resources.as_file(_data_path(_UNIT_GROUP_FILE)) as path:
        table = pd.read_csv(path, dtype={"soc2020_code": str})
    # Blank means no measure was filled, not that the value is missing.
    table["filled_measures"] = table["filled_measures"].fillna("")
    return table.set_index("soc2020_code")


@lru_cache(maxsize=1)
def load_major_group_ai_exposure_table() -> pd.DataFrame:
    """SOC 2020 major-group (1-digit) employment-weighted AI-exposure table."""

    with importlib_resources.as_file(_data_path(_MAJOR_GROUP_FILE)) as path:
        table = pd.read_csv(path, dtype={"soc2020_major_group": str})
    return table.set_index("soc2020_major_group")


def _measure_column(measure: str) -> str:
    if measure not in MEASURE_TO_COLUMN:
        raise ValueError(
            f"Unknown measure {measure!r}; expected one of {sorted(MEASURE_TO_COLUMN)}"
        )
    return MEASURE_TO_COLUMN[measure]


def _normalise_codes(codes) -> np.ndarray:
    values = pd.Series(np.asarray(codes, dtype=object)).astype("string")
    values = values.str.strip().str.replace(r"\.0$", "", regex=True)
    values = values.where(values.str.fullmatch(r"\d{1,4}"))
    return values.to_numpy(dtype=object)


@lru_cache(maxsize=len(MEASURE_TO_COLUMN) * 4)
def _prefix_means(column: str, length: int) -> dict[str, float]:
    table = load_ai_exposure_table()
    grouped = table[column].groupby(table.index.str[:length]).mean()
    return grouped.to_dict()


def exposure_for_soc(codes, measure: str = "c_aioe") -> np.ndarray:
    """AI-exposure scores for an array of SOC 2020 codes.

    Parameters
    ----------
    codes:
        Array-like of SOC 2020 codes (strings or integers). 4-digit unit
        groups are matched exactly; 3-digit and 2-digit codes (and 4-digit
        codes missing from the table) resolve to unweighted means over the
        matching unit groups, falling back 4-digit -> 3-digit -> 2-digit.
    measure:
        One of ``MEASURE_TO_COLUMN`` keys, e.g. ``"c_aioe"``,
        ``"complementarity"``, ``"eloundou_beta"``, ``"felten_aioe"``,
        ``"dsit_aioe"``, ``"dsit_llm"``.

    Returns
    -------
    numpy.ndarray of float, NaN where no code (or parent code) matches; a
    warning lists unmatched codes.
    """

    column = _measure_column(measure)
    table = load_ai_exposure_table()
    exact = table[column].to_dict()
    normalised = _normalise_codes(codes)

    result = np.full(len(normalised), np.nan, dtype=float)
    unmatched: list[str] = []
    for position, code in enumerate(normalised):
        if code is None or code is pd.NA:
            unmatched.append(str(np.asarray(codes, dtype=object)[position]))
            continue
        value = exact.get(code) if len(code) == 4 else None
        if value is None:
            for length in (3, 2):
                if len(code) < length:
                    continue
                value = _prefix_means(column, length).get(code[:length])
                if value is not None:
                    break
        if value is None or np.isnan(value):
            unmatched.append(code)
        else:
            result[position] = value
    if unmatched:
        warnings.warn(
            "No SOC 2020 AI-exposure match (returning NaN) for codes: "
            + ", ".join(sorted(set(unmatched))),
            stacklevel=2,
        )
    return result


def exposure_for_major_group(groups, measure: str = "c_aioe") -> np.ndarray:
    """Employment-weighted AI-exposure scores for SOC 2020 major groups (1-9).

    Uses the shipped major-group table (ASHE Table 14 2025 employee-job
    weights). Unknown groups return NaN with a warning.

    Accepts both codings of the 1-digit major group: plain ``1``-``9``
    (string or integer) and the FRS adult.tab convention, which stores the
    major group in thousands (``1000``-``9000``). Any 4-digit code that is
    an exact multiple of 1000 is normalised to its leading digit, so both
    codings return identical scores.
    """

    column = _measure_column(measure)
    table = load_major_group_ai_exposure_table()
    lookup = table[column].to_dict()
    normalised = _normalise_codes(groups)
    normalised = np.array(
        [
            code[0]
            if isinstance(code, str) and len(code) == 4 and code.endswith("000")
            else code
            for code in normalised
        ],
        dtype=object,
    )

    result = np.full(len(normalised), np.nan, dtype=float)
    unmatched: list[str] = []
    for position, group in enumerate(normalised):
        value = None if group is None or group is pd.NA else lookup.get(group)
        if value is None or np.isnan(value):
            unmatched.append(str(np.asarray(groups, dtype=object)[position]))
        else:
            result[position] = value
    if unmatched:
        warnings.warn(
            "No SOC 2020 major-group AI-exposure match (returning NaN) for: "
            + ", ".join(sorted(set(unmatched))),
            stacklevel=2,
        )
    return result
