"""Official-source builders for the packaged UK AI-exposure tables.

The lookup module (:mod:`microcosm.build.uk_runtime.ai_exposure`) ships
pre-built CSVs. This module rebuilds them from eight published files, each
pinned by URL and SHA-256 in :data:`AI_EXPOSURE_SOURCES`:

1. ``build_complementarity_theta`` computes the complementarity score theta
   (IMF WP/23/216) from the O*NET 27.3 database.
2. ``build_us_measure_chain`` composes ``c_aioe`` at US SOC 2010 and takes the
   US measures US SOC 2018 -> US SOC 2010 -> ISCO-08 -> UK SOC 2020.
3. ``build_dsit_soc2010_to_soc2020`` maps the DSIT/DfE (Nov 2023) Annex 1
   scores from SOC 2010 to SOC 2020.
4. ``build_ai_exposure_table`` joins 2 and 3 into the unit-group (4-digit)
   table and fills gaps from parent means.
5. ``build_major_group_ai_exposure`` aggregates that table to 1-digit major
   groups, weighted by packaged ASHE Table 14 employee jobs. It runs from
   packaged data alone.

**What the rebuild shows.** Steps 1-4 reproduce all six measures and
``n_isco_links`` in ``uk_soc2020_ai_exposure.csv`` for all 412 unit groups to
six decimals. The steps, the index filter and the ``c_aioe`` order were
recovered by matching that table, first in a review of microcosm#325; the
original build's own code and ONS index release are not recorded. So they are a
method that gives the packaged numbers, not proof of the method first used.

**Running it.** Pass ``source_dir`` to read the files from a local folder,
under the names in :data:`AI_EXPOSURE_SOURCES`; otherwise they are downloaded.
Either way a file with a different SHA-256 is refused. bls.gov refuses
automated downloads, so its two crosswalks need saving from a browser, and the
older ``.xls`` one needs the ``xlrd`` package, which this project does not
install.
"""

from __future__ import annotations

import hashlib
import io
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.ai_exposure import (
    MEASURE_TO_COLUMN,
    load_ai_exposure_table,
)

# --------------------------------------------------------------------------
# Pinned sources
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PinnedSource:
    """One published file: where it is, and which bytes are meant."""

    filename: str
    url: str
    sha256: str


#: The eight published files the unit-group table is built from.
AI_EXPOSURE_SOURCES: Mapping[str, PinnedSource] = {
    # O*NET 27.3 Database, US Department of Labor, Employment and Training
    # Administration (CC BY 4.0).
    "onet_work_context": PinnedSource(
        "work_context_27_3.txt",
        "https://www.onetcenter.org/dl_files/database/db_27_3_text/Work%20Context.txt",
        "38cc78d265be5b68734b4aa336c45270dd0f4f03b4c3d6570d5437c130d14e2a",
    ),
    "onet_job_zones": PinnedSource(
        "job_zones_27_3.txt",
        "https://www.onetcenter.org/dl_files/database/db_27_3_text/Job%20Zones.txt",
        "dc22108a08b959c81028b7b0283b377daeb72658083a4e71836a31bd653b5c08",
    ),
    # BLS crosswalks (US public domain): Nov 2017 and 2012 releases.
    "bls_soc2010_soc2018": PinnedSource(
        "soc_2010_to_2018_crosswalk.xlsx",
        "https://www.bls.gov/soc/2018/soc_2010_to_2018_crosswalk.xlsx",
        "f3a847561562d3e5a30eb848f2902a5f7b02e9c48b3d7f2cc8879899fbc242a7",
    ),
    "bls_isco08_soc2010": PinnedSource(
        "isco_soc_crosswalk.xls",
        "https://www.bls.gov/soc/isco_soc_crosswalk.xls",
        "0936c78c4ab2cb0b61d7cfe3dcf0f94d943a4e30b11dade1f11676307e2c0aae",
    ),
    # ONS SOC 2020 Volume 2 coding index, version 14 (OGL v3.0).
    "ons_coding_index": PinnedSource(
        "ons_index_v14.xlsx",
        "https://www.ons.gov.uk/file?uri=/methodology/classificationsandstandards/"
        "standardoccupationalclassificationsoc/soc2020/soc2020volume2codingrules"
        "andconventions/soc2020volume2thecodingindexexcel20260827v4.xlsx",
        "866d56eea29e14d9a4fc23f8734577c363009f1818bd91697f29b72add97a67a",
    ),
    # DSIT/DfE (Nov 2023), "The impact of AI on UK jobs and training", Annex 1
    # (OGL v3.0).
    "dsit_annex1": PinnedSource(
        "dsit_annex1.xlsx",
        "https://assets.publishing.service.gov.uk/media/65575c92046ed400148b9ad1/"
        "Annex_1_-_Impact_of_AI_on_UK_jobs_and_training_data_sources.xlsx",
        "148d95fae0052e83fe39efa0fb1d1405f5fb91dc0bd1cea97e3d9ab0422f0be9",
    ),
    # Felten, Raj and Seamans (2021), the paper's public data appendix.
    "felten_aioe": PinnedSource(
        "AIOE_DataAppendix.xlsx",
        "https://raw.githubusercontent.com/AIOE-Data/AIOE/"
        "3a893105b5e3f975a414d1416c5910b39b673de3/AIOE_DataAppendix.xlsx",
        "c123b4c64840aff3568ae6c97256678719b88a74d45b6362dbefb5af34667b95",
    ),
    # Eloundou et al. (2023), "GPTs are GPTs" (MIT licence).
    "eloundou": PinnedSource(
        "occ_level.csv",
        "https://raw.githubusercontent.com/openai/GPTs-are-GPTs/"
        "9ed4148d15f4c4a2666f45bf0006e56b3a3b9f70/data/occ_level.csv",
        "40c74f53de40aec91c0017d80690cbba915f83a8bb414bcf2f884692f1749acb",
    ),
}

#: Entries ONS added in version 14. Leaving these 292 rows out reproduces the
#: packaged ISCO link counts and DSIT scores for all 412 unit groups; keeping
#: them does not.
ONS_INDEX_EXCLUDED_VERSION = "V14 new"

#: The occupations at the ends of theta, as IMF WP/23/216 reports them.
THETA_MIN_SOC2018 = "51-9031"  # Cutters and trimmers, hand.
THETA_MAX_SOC2018 = "29-1022"  # Oral and maxillofacial surgeons.

#: The five work-context components of theta: 11 O*NET elements on the CX scale
#: (1-5), each put on [0, 1] as ``(x - 1) / 4``. The Job Zone is the sixth.
#: ``True`` marks an element that enters as ``1 - value``: more automated work
#: is less AI-complementary. The grouping follows WP/23/216 section 2.3:
#: physical conditions are outdoor exposure and proximity, and criticality is
#: the consequence of error, freedom to decide and frequency of decisions. The
#: paper names outdoor exposure without giving an O*NET element; "Outdoors,
#: Exposed to Weather" is this module's reading, and the one that reproduces
#: the packaged theta.
THETA_WORK_CONTEXT_COMPONENTS: dict[str, tuple[tuple[str, bool], ...]] = {
    "communication": (
        ("Public Speaking", False),
        ("Face-to-Face Discussions", False),
    ),
    "responsibility": (
        ("Responsibility for Outcomes and Results", False),
        ("Responsible for Others' Health and Safety", False),
    ),
    "physical_conditions": (
        ("Physical Proximity", False),
        ("Outdoors, Exposed to Weather", False),
    ),
    "criticality": (
        ("Consequence of Error", False),
        ("Freedom to Make Decisions", False),
        ("Frequency of Decision Making", False),
    ),
    "routine": (
        ("Degree of Automation", True),
        ("Structured versus Unstructured Work", False),
    ),
}

#: Packaged ASHE Table 14 tidy CSV used to weight the major-group table
#: (see microcosm.build.uk_runtime.occupation_targets).
PACKAGED_ASHE_TABLE14_CSV = "ashe_table14_2025_soc4.csv"
MAJOR_GROUP_WEIGHTING_LABEL = "ashe_2025_table14_jobs"

SOC2020_MAJOR_GROUP_TITLES = {
    "1": "Managers, Directors And Senior Officials",
    "2": "Professional Occupations",
    "3": "Associate Professional Occupations",
    "4": "Administrative And Secretarial Occupations",
    "5": "Skilled Trades Occupations",
    "6": "Caring, Leisure And Other Service Occupations",
    "7": "Sales And Customer Service Occupations",
    "8": "Process, Plant And Machine Operatives",
    "9": "Elementary Occupations",
}

MAJOR_GROUP_TABLE_COLUMNS = (
    "soc2020_major_group",
    "major_group_title",
    "c_aioe",
    "complementarity_theta",
    "felten_aioe",
    "eloundou_beta",
    "dsit_aioe",
    "dsit_llm",
    "weighting",
    "employment_jobs_thousands",
    "n_unit_groups",
    "n_unit_groups_weighted",
)


# --------------------------------------------------------------------------
# 1. Complementarity theta from O*NET 27.3 (IMF WP/23/216 recipe)
# --------------------------------------------------------------------------


def build_complementarity_theta(
    work_context: pd.DataFrame | None = None,
    job_zones: pd.DataFrame | None = None,
    *,
    source_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Compute the IMF WP/23/216 complementarity score theta from O*NET 27.3.

    Theta is the unweighted mean of six components: the five in
    :data:`THETA_WORK_CONTEXT_COMPONENTS` and skills, the Job Zone (1-5) over
    5. O*NET detail codes are averaged to six-digit US SOC 2018, and a Job Zone
    counts only for a detail code that also has work-context ratings.

    The lowest theta must fall at 51-9031 and the highest at 29-1022, the
    occupations WP/23/216 reports. The levels differ from the paper's: here
    0.348, 0.614 (median) and 0.818, there about 0.31, 0.58 and 0.78.

    Args:
        work_context: The O*NET Work Context table.
        job_zones: The O*NET Job Zones table.
        source_dir: Where to read an omitted table from, instead of
            downloading it.

    Returns:
        DataFrame with ``soc2018_code``, one column per component and
        ``complementarity_theta``.

    Raises:
        ValueError: If an element is missing or an extreme falls elsewhere.
    """

    if work_context is None:
        work_context = pd.read_csv(
            read_source("onet_work_context", source_dir), sep="\t"
        )
    if job_zones is None:
        job_zones = pd.read_csv(read_source("onet_job_zones", source_dir), sep="\t")

    context = work_context[work_context["Scale ID"] == "CX"].copy()
    context["soc2018_code"] = context["O*NET-SOC Code"].str[:7]
    context["value"] = (pd.to_numeric(context["Data Value"]) - 1.0) / 4.0
    element_means = (
        context.groupby(["soc2018_code", "Element Name"])["value"]
        .mean()
        .unstack("Element Name")
    )

    components = pd.DataFrame(index=element_means.index)
    for component, elements in THETA_WORK_CONTEXT_COMPONENTS.items():
        parts = []
        for element_name, reverse in elements:
            if element_name not in element_means.columns:
                raise ValueError(
                    f"O*NET Work Context is missing element {element_name!r} "
                    f"needed for theta component {component!r}."
                )
            values = element_means[element_name]
            parts.append(1.0 - values if reverse else values)
        components[component] = pd.concat(parts, axis=1).mean(axis=1)

    zones = job_zones[
        job_zones["O*NET-SOC Code"].isin(context["O*NET-SOC Code"])
    ].copy()
    zones["soc2018_code"] = zones["O*NET-SOC Code"].str[:7]
    zones["value"] = pd.to_numeric(zones["Job Zone"]) / 5.0
    components["skills"] = (
        zones.groupby("soc2018_code")["value"].mean().reindex(components.index)
    )

    theta = components.mean(axis=1).dropna()
    if theta.idxmin() != THETA_MIN_SOC2018 or theta.idxmax() != THETA_MAX_SOC2018:
        raise ValueError(
            "Theta's extremes do not fall where IMF WP/23/216 reports them: "
            f"expected the minimum at {THETA_MIN_SOC2018} and the maximum at "
            f"{THETA_MAX_SOC2018}, found {theta.idxmin()} and {theta.idxmax()}."
        )
    return components.assign(complementarity_theta=theta).reset_index()


# --------------------------------------------------------------------------
# 2. Crosswalks onto UK SOC 2020
# --------------------------------------------------------------------------


def build_dsit_soc2010_to_soc2020(
    dsit_annex1: pd.DataFrame | None = None,
    coding_index: pd.DataFrame | None = None,
    *,
    source_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Map DSIT Annex 1 exposure scores from SOC 2010 to SOC 2020.

    Each ONS index entry carries a SOC 2010 and a SOC 2020 unit group. A
    SOC 2020 group gets the unweighted mean over the scored SOC 2010 groups its
    entries link to.

    Args:
        dsit_annex1: Output of :func:`read_dsit_annex1`.
        coding_index: Output of :func:`read_ons_coding_index`.
        source_dir: Where to read an omitted table from, instead of
            downloading it.

    Returns:
        DataFrame with ``soc2020_code``, ``dsit_aioe``, ``dsit_llm`` and
        ``n_soc2010_links``, the number of SOC 2010 groups averaged.
    """

    if dsit_annex1 is None:
        dsit_annex1 = read_dsit_annex1(read_source("dsit_annex1", source_dir))
    if coding_index is None:
        coding_index = read_ons_coding_index(
            read_source("ons_coding_index", source_dir)
        )
    pairs = coding_index[["soc2010_code", "soc2020_code"]]
    pairs = pairs[pairs["soc2010_code"].str.fullmatch(r"\d{4}")].drop_duplicates()
    return (
        pairs.merge(dsit_annex1, on="soc2010_code", validate="many_to_one")
        .groupby("soc2020_code")
        .agg(
            dsit_aioe=("dsit_aioe", "mean"),
            dsit_llm=("dsit_llm", "mean"),
            n_soc2010_links=("soc2010_code", "nunique"),
        )
        .reset_index()
    )


#: The measures that travel the US chain.
_US_MEASURES = ["c_aioe", "complementarity_theta", "felten_aioe", "eloundou_beta"]


def build_us_measure_chain(
    theta: pd.DataFrame | None = None,
    felten_aioe: pd.DataFrame | None = None,
    eloundou: pd.DataFrame | None = None,
    soc2010_soc2018: pd.DataFrame | None = None,
    isco08_soc2010: pd.DataFrame | None = None,
    coding_index: pd.DataFrame | None = None,
    *,
    source_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Take the US measures onto UK SOC 2020 unit groups.

    Theta and the Eloundou beta are on US SOC 2018 and are averaged to US SOC
    2010. Felten's scores are published on SOC 2010 and join there. At that
    step ``c_aioe = felten_aioe * (1 - (theta - theta_min))``, with
    ``theta_min`` the lowest theta over the US SOC 2018 occupations. All four
    then go SOC 2010 -> ISCO-08 -> SOC 2020 by unweighted means.

    Composing before averaging is why ``c_aioe`` cannot be recomputed from the
    UK columns: the mean of a product is not the product of the means.

    Args:
        theta: Output of :func:`build_complementarity_theta`.
        felten_aioe: Output of :func:`read_felten_aioe`.
        eloundou: Output of :func:`read_eloundou_beta`.
        soc2010_soc2018: Output of :func:`read_bls_soc2010_soc2018`.
        isco08_soc2010: Output of :func:`read_bls_isco08_soc2010`.
        coding_index: Output of :func:`read_ons_coding_index`.
        source_dir: Where to read an omitted table from, instead of
            downloading it.

    Returns:
        DataFrame with ``soc2020_code``, the four measures, ``n_isco_links``
        (ISCO-08 codes the index links to the group, scored or not),
        ``n_us_paths`` (distinct scored ISCO-08 / SOC 2010 / SOC 2018 paths)
        and ``mapping_quality``: ``direct`` for one path, else ``chained``.
    """

    if theta is None:
        theta = build_complementarity_theta(source_dir=source_dir)
    if felten_aioe is None:
        felten_aioe = read_felten_aioe(read_source("felten_aioe", source_dir))
    if eloundou is None:
        eloundou = read_eloundou_beta(read_source("eloundou", source_dir))
    if soc2010_soc2018 is None:
        soc2010_soc2018 = read_bls_soc2010_soc2018(
            read_source("bls_soc2010_soc2018", source_dir)
        )
    if isco08_soc2010 is None:
        isco08_soc2010 = read_bls_isco08_soc2010(
            read_source("bls_isco08_soc2010", source_dir)
        )
    if coding_index is None:
        coding_index = read_ons_coding_index(
            read_source("ons_coding_index", source_dir)
        )

    theta = theta[["soc2018_code", "complementarity_theta"]].dropna()
    theta_min = theta["complementarity_theta"].min()
    on_2018 = theta.merge(
        eloundou, on="soc2018_code", how="outer", validate="one_to_one"
    )
    scored_2018 = soc2010_soc2018.merge(on_2018, on="soc2018_code")
    on_2010 = (
        scored_2018.groupby("soc2010_code")[["complementarity_theta", "eloundou_beta"]]
        .mean()
        .reset_index()
        .merge(felten_aioe, on="soc2010_code", how="outer", validate="one_to_one")
    )
    on_2010["c_aioe"] = on_2010["felten_aioe"] * (
        1.0 - (on_2010["complementarity_theta"] - theta_min)
    )
    # A SOC 2010 code Felten scores but no 2018 score reaches is still one path.
    on_2010["n_paths"] = (
        on_2010["soc2010_code"]
        .map(scored_2018.groupby("soc2010_code")["soc2018_code"].nunique())
        .fillna(1)
    )
    on_isco = (
        isco08_soc2010.merge(on_2010, on="soc2010_code")
        .groupby("isco08_code")
        .agg({**dict.fromkeys(_US_MEASURES, "mean"), "n_paths": "sum"})
        .reset_index()
    )
    links = coding_index[["soc2020_code", "isco08_code"]]
    links = links[links["isco08_code"].str.fullmatch(r"\d{4}")].drop_duplicates()
    result = (
        links.merge(on_isco, on="isco08_code", how="left")
        .groupby("soc2020_code")
        .agg(
            {
                **dict.fromkeys(_US_MEASURES, "mean"),
                "isco08_code": "nunique",
                "n_paths": "sum",
            }
        )
        .rename(columns={"isco08_code": "n_isco_links", "n_paths": "n_us_paths"})
        .astype({"n_us_paths": int})
        .reset_index()
    )
    result["mapping_quality"] = np.where(result["n_us_paths"] == 1, "direct", "chained")
    return result


# --------------------------------------------------------------------------
# 3. The packaged unit-group table
# --------------------------------------------------------------------------


def build_ai_exposure_table(
    us_chain: pd.DataFrame | None = None,
    dsit: pd.DataFrame | None = None,
    all_soc2020_codes: Sequence[str] | None = None,
    *,
    source_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Compose the packaged SOC 2020 unit-group AI-exposure table.

    A measure a unit group lacks is filled with the mean of its 3-digit
    siblings, then of its 2-digit ones. ``filled_measures`` names the filled
    measures, joined by ``;``. ``mapping_quality`` describes the whole row:

    - ``imputed-from-parent``: at least one measure was filled;
    - ``direct``: nothing was filled, and exactly one scored occupation was
      followed at every step of both the US and the DSIT mapping;
    - ``chained``: nothing was filled, and some step averaged several.

    Args:
        us_chain: Output of :func:`build_us_measure_chain`.
        dsit: Output of :func:`build_dsit_soc2010_to_soc2020`.
        all_soc2020_codes: The SOC 2020 unit groups to cover. Defaults to the
            packaged table's 412, which are also the codes in the ONS index.
        source_dir: Where to read the published files from, instead of
            downloading them.

    Returns:
        DataFrame with the packaged table's columns, indexed by
        ``soc2020_code``. ``soc_title`` comes from the packaged table.

    Raises:
        ValueError: If a gap has no sibling to fill it from.
    """

    if us_chain is None:
        us_chain = build_us_measure_chain(source_dir=source_dir)
    if dsit is None:
        dsit = build_dsit_soc2010_to_soc2020(source_dir=source_dir)
    packaged = load_ai_exposure_table()
    if all_soc2020_codes is None:
        all_soc2020_codes = packaged.index
    index = pd.Index(
        sorted(str(code) for code in all_soc2020_codes), name="soc2020_code"
    )

    table = pd.concat(
        [
            us_chain.set_index("soc2020_code").reindex(index),
            dsit.set_index("soc2020_code").reindex(index),
        ],
        axis=1,
    )
    measures = [column for column in packaged.columns if column in _MEASURE_COLUMNS]
    gaps = table[measures].isna()
    for length in (3, 2):
        parent_means = (
            table[measures].groupby(table.index.str[:length]).transform("mean")
        )
        table[measures] = table[measures].fillna(parent_means)
    unfilled = table[measures].isna()
    if unfilled.any(axis=None):
        listing = "; ".join(
            f"{code}: {', '.join(unfilled.columns[row])}"
            for code, row in zip(
                unfilled.index[unfilled.any(axis=1)],
                unfilled[unfilled.any(axis=1)].to_numpy(),
                strict=True,
            )
        )
        raise ValueError(
            f"No 3-digit or 2-digit sibling has a score to fill these from: {listing}."
        )

    table["filled_measures"] = [
        ";".join(gaps.columns[row]) for row in gaps.to_numpy(dtype=bool)
    ]
    single_path = (table["n_us_paths"] == 1) & (table["n_soc2010_links"] == 1)
    table["mapping_quality"] = np.select(
        [gaps.any(axis=1), single_path], ["imputed-from-parent", "direct"], "chained"
    )
    table["n_isco_links"] = table["n_isco_links"].fillna(0).astype(int)
    table["soc_title"] = packaged["soc_title"].reindex(index)
    return table[list(packaged.columns)]


_MEASURE_COLUMNS = frozenset(MEASURE_TO_COLUMN.values())


# --------------------------------------------------------------------------
# 4. Major-group aggregation (runs from packaged data)
# --------------------------------------------------------------------------


def build_major_group_ai_exposure(
    ashe_csv: str | Path | None = None,
    *,
    weighting_label: str = MAJOR_GROUP_WEIGHTING_LABEL,
) -> pd.DataFrame:
    """ASHE-employment-weighted major-group (1-digit) AI-exposure table.

    Aggregates the packaged 4-digit unit-group exposure table to SOC 2020
    major groups 1-9, weighting each unit group by its ASHE Table 14
    employee-job count. Unit groups whose ASHE cell is suppressed (blank in
    the tidy CSV) carry no weight and are excluded from the weighted means.

    Args:
        ashe_csv: Tidy ASHE Table 14 CSV with ``soc_code`` and
            ``employment_jobs`` columns. Defaults to the packaged
            ``occupation_targets_data/ashe_table14_2025_soc4.csv``.
        weighting_label: Value recorded in the output ``weighting`` column.

    Returns:
        DataFrame with one row per major group, matching the packaged
        ``uk_soc2020_major_group_ai_exposure.csv`` schema.
    """

    if ashe_csv is None:
        resource = importlib_resources.files("microcosm.build.uk_runtime").joinpath(
            "occupation_targets_data", PACKAGED_ASHE_TABLE14_CSV
        )
        with importlib_resources.as_file(resource) as path:
            ashe = pd.read_csv(path, dtype={"soc_code": str})
    else:
        ashe = pd.read_csv(ashe_csv, dtype={"soc_code": str})
    if not {"soc_code", "employment_jobs"}.issubset(ashe.columns):
        raise ValueError(
            "ASHE CSV must include 'soc_code' and 'employment_jobs' columns."
        )
    ashe = ashe.copy()
    ashe["soc_code"] = ashe["soc_code"].astype(str).str.strip()
    ashe = ashe[ashe["soc_code"].str.fullmatch(r"\d{4}")]
    ashe["employment_jobs"] = pd.to_numeric(ashe["employment_jobs"], errors="coerce")
    weights = ashe.set_index("soc_code")["employment_jobs"]

    table = load_ai_exposure_table().copy()
    table["weight"] = weights.reindex(table.index)
    table["major_group"] = table.index.str[0]

    measure_columns = [
        "c_aioe",
        "complementarity_theta",
        "felten_aioe",
        "eloundou_beta",
        "dsit_aioe",
        "dsit_llm",
    ]
    rows = []
    for group in sorted(table["major_group"].unique()):
        subset = table[table["major_group"] == group]
        weighted = subset[subset["weight"].notna() & (subset["weight"] > 0)]
        if weighted.empty:
            raise ValueError(f"Major group {group} has no ASHE-weighted unit groups.")
        row: dict[str, Any] = {
            "soc2020_major_group": group,
            "major_group_title": SOC2020_MAJOR_GROUP_TITLES.get(group, ""),
        }
        for column in measure_columns:
            row[column] = float(
                np.average(weighted[column], weights=weighted["weight"])
            )
        row["weighting"] = weighting_label
        row["employment_jobs_thousands"] = float(weighted["weight"].sum()) / 1000.0
        row["n_unit_groups"] = int(len(subset))
        row["n_unit_groups_weighted"] = int(len(weighted))
        rows.append(row)
    return pd.DataFrame(rows, columns=list(MAJOR_GROUP_TABLE_COLUMNS))


def write_major_group_ai_exposure(table: pd.DataFrame, path: str | Path) -> None:
    """Write the major-group table to CSV in the packaged format."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False, float_format="%.6f")


# --------------------------------------------------------------------------
# Reading the published files
# --------------------------------------------------------------------------

_US_SOC = r"\d{2}-\d{4}"


def read_source(name: str, source_dir: str | Path | None = None) -> io.BytesIO:
    """The bytes of one pinned file, checked against its SHA-256.

    Args:
        name: A key of :data:`AI_EXPOSURE_SOURCES`.
        source_dir: A folder holding the file under its pinned filename.
            ``None`` downloads it.

    Raises:
        ValueError: If the bytes are not the pinned ones.
    """

    source = AI_EXPOSURE_SOURCES[name]
    if source_dir is None:
        origin = source.url
        content = _read_url_bytes(source.url)
    else:
        path = Path(source_dir) / source.filename
        origin = str(path)
        content = path.read_bytes()
    found = hashlib.sha256(content).hexdigest()
    if found != source.sha256:
        raise ValueError(
            f"{origin} is not the pinned {name} file: SHA-256 {found}, expected "
            f"{source.sha256}. The publisher may have replaced it."
        )
    return io.BytesIO(content)


def _columns(frame: pd.DataFrame, names: Mapping[str, str], label: str) -> pd.DataFrame:
    """Exactly these source columns, renamed and stripped, all as text."""

    missing = [column for column in names if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing column(s) {missing}.")
    out = frame[list(names)].rename(columns=dict(names))
    return out.apply(lambda column: column.astype("string").str.strip().fillna(""))


def read_ons_coding_index(content: Any) -> pd.DataFrame:
    """SOC 2010, SOC 2020 and ISCO-08 codes of each ONS index entry.

    Entries marked :data:`ONS_INDEX_EXCLUDED_VERSION` are left out.
    """

    raw = pd.read_excel(content, sheet_name="SOC2020 coding index", dtype=str)
    index = _columns(
        raw,
        {
            "SOC_2010": "soc2010_code",
            "SOC_2020": "soc2020_code",
            "ISCO-08 code based on SOC2020": "isco08_code",
            "VERSNO": "version",
        },
        "ONS SOC 2020 coding index",
    )
    keep = (index["version"] != ONS_INDEX_EXCLUDED_VERSION) & index[
        "soc2020_code"
    ].str.fullmatch(r"\d{4}")
    return index[keep].drop(columns="version").drop_duplicates().reset_index(drop=True)


def read_dsit_annex1(content: Any) -> pd.DataFrame:
    """DSIT's standardised AI and LLM exposure on SOC 2010 unit groups."""

    raw = pd.read_excel(
        content, sheet_name="AIOE by education level", header=2, dtype=str
    )
    annex = _columns(
        raw,
        {"SOC": "soc2010_code", "All AI": "dsit_aioe", "LLM": "dsit_llm"},
        "DSIT Annex 1",
    )
    annex = annex[annex["soc2010_code"].str.fullmatch(r"\d{4}")]
    return _numeric(annex, ["dsit_aioe", "dsit_llm"])


def read_felten_aioe(content: Any) -> pd.DataFrame:
    """Felten, Raj and Seamans' AIOE on US SOC 2010 (Appendix A)."""

    raw = pd.read_excel(content, sheet_name="Appendix A", dtype=str)
    felten = _columns(
        raw, {"SOC Code": "soc2010_code", "AIOE": "felten_aioe"}, "Felten Appendix A"
    )
    felten = felten[felten["soc2010_code"].str.fullmatch(_US_SOC)]
    return _numeric(felten, ["felten_aioe"])


def read_eloundou_beta(content: Any) -> pd.DataFrame:
    """Eloundou et al.'s human-rated beta, averaged to six-digit US SOC 2018.

    The file also has the ratings a model gave (``dv_rating_beta``); the
    packaged column uses the human ones.
    """

    raw = pd.read_csv(content, dtype=str)
    ratings = _columns(
        raw,
        {"O*NET-SOC Code": "soc2018_code", "human_rating_beta": "eloundou_beta"},
        "Eloundou occ_level.csv",
    )
    ratings["soc2018_code"] = ratings["soc2018_code"].str[:7]
    return (
        _numeric(ratings, ["eloundou_beta"])
        .groupby("soc2018_code")["eloundou_beta"]
        .mean()
        .reset_index()
    )


def read_bls_soc2010_soc2018(content: Any) -> pd.DataFrame:
    """The BLS US SOC 2010 to SOC 2018 pairs."""

    raw = pd.read_excel(content, header=8, dtype=str)
    pairs = _columns(
        raw,
        {"2010 SOC Code": "soc2010_code", "2018 SOC Code": "soc2018_code"},
        "BLS SOC 2010 to 2018 crosswalk",
    )
    return _us_soc_pairs(pairs)


def read_bls_isco08_soc2010(content: Any) -> pd.DataFrame:
    """The BLS US SOC 2010 to ISCO-08 pairs, ISCO codes as four digits."""

    try:
        raw = pd.read_excel(
            content,
            sheet_name="2010 SOC to ISCO-08",
            header=None,
            dtype=str,
            engine="xlrd",
        )
    except ImportError as error:
        raise ImportError(
            "Reading the BLS ISCO-08 crosswalk (.xls) needs xlrd, which this "
            "project does not install: uv run --with xlrd ..."
        ) from error
    # The header sits below a few note rows; the codes are columns 0 and 3.
    pairs = _columns(
        raw, {0: "soc2010_code", 3: "isco08_code"}, "BLS ISCO-08 crosswalk"
    )
    pairs = pairs[pairs["isco08_code"].str.fullmatch(r"\d{1,4}")]
    return _us_soc_pairs(pairs.assign(isco08_code=pairs["isco08_code"].str.zfill(4)))


def _us_soc_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    keep = pairs["soc2010_code"].str.fullmatch(_US_SOC)
    return pairs[keep].drop_duplicates().reset_index(drop=True)


def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.reset_index(drop=True)
    for column in columns:
        out[column] = pd.to_numeric(out[column]).astype(float)
    return out


def _read_url_bytes(
    url: str,
    *,
    timeout: int = 300,
    retries: int = 3,
    retry_delay: float = 1.0,
) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PolicyEngine-Microcosm/0.1"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            should_retry = error.code in {429, 500, 502, 503, 504}
            if not should_retry or attempt == retries - 1:
                raise
        except (urllib.error.URLError, OSError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(retry_delay * (2**attempt))
    raise RuntimeError(f"Could not download {url}.")
