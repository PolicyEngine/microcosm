#!/usr/bin/env python3
"""Score a release's SOI income tax after credits rows before and after #1539.

Before microcosm#1539 the release tool built SOI's A06500 amount rows as
``max(income_tax, 0)`` per tax unit and the N06500 return rows as
``income_tax > 0``. After it, both read Form 1040 line 22 through the
register the release tool reads (``SOI_DIFFERENCE_CONCEPTS``):
``income_tax_before_credits`` less ``income_tax_non_refundable_credits``,
floored at zero and rounded to whole dollars
(``soi_difference_concept_values``). The first head of microcosm#1539
subtracted ``income_tax_capped_non_refundable_credits`` without rounding; the
script scores that definition too and counts the tax units whose float32
residues it counted as returns. It scores the definitions on a release H5 with
the installed policyengine-us, in batches of whole households, under the
release's final household weights, and under its initial weights when the
release folder holds the calibration npz. It covers every income tax after
credits row the release's calibration diagnostics list (all-AGI,
all-filing-status rows, national or one state) and writes aggregates only:
weighted sums and counts, never a record.

It first rebuilds the old definition's estimates and compares them with the
ones the diagnostics record, which checks the reconstruction against the
release tool's. When the installed policyengine-us did not build the release,
the check also measures what changed between the two engines. The release
tool on main counts SOI rows over the filers of ``SOI_FILER_VARIABLE``
(microcosm#1644); a release built before that scored every tax unit, so the
script scores line 22 both ways.

``--ht2`` adds the evidence the ``soi_difference_concepts`` register cites from
SOI's Historic Table 2 files: how far A05800 less A07100 lands from A06500 in
each cell, and the two gaps between the engine's line 22 and SOI's (A05780,
and the credits A07100 holds beyond the ones the file itemizes).

    uv run --no-sync python experiments/1539-soi-income-tax-after-credits.py \\
        --release-dir <release folder> \\
        --ht2 <chronicle>/db/data/irs_soi/historic_table_2/22in55cmcsv.csv \\
        --ht2 <chronicle>/db/data/irs_soi/historic_table_2/23in55cmcsv.csv \\
        --output experiments/1539-soi-income-tax-after-credits.json

The release folder holds ``release_manifest.json`` and the artifacts it names:
``microcosm_us_2024.h5``, ``calibration_diagnostics.json`` and, optionally,
``microcosm_us_2024_calibration.npz``. The script checks each against the
manifest's SHA-256. ``--summarize <json> --output <md>`` renders the receipts
from a finished run without the engine.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

PERIOD = 2024
BATCH_HOUSEHOLDS = 2_000
ENTITIES = ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")
VARIABLES = (
    "income_tax",
    "income_tax_before_credits",
    "income_tax_capped_non_refundable_credits",
    "income_tax_non_refundable_credits",
    "income_tax_refundable_credits",
    "net_investment_income_tax",
    "income_tax_before_refundable_credits",
)
#: The release folder's artifacts, as its release manifest names them.
DATASET_ARTIFACT = "microcosm_us_2024"
DIAGNOSTICS_ARTIFACT = "calibration_diagnostics"
WEIGHTS_ARTIFACT = "microcosm_us_2024_calibration"
STATE_FIPS = {
    "al": 1, "ak": 2, "az": 4, "ar": 5, "ca": 6, "co": 8, "ct": 9, "de": 10,
    "dc": 11, "fl": 12, "ga": 13, "hi": 15, "id": 16, "il": 17, "in": 18,
    "ia": 19, "ks": 20, "ky": 21, "la": 22, "me": 23, "md": 24, "ma": 25,
    "mi": 26, "mn": 27, "ms": 28, "mo": 29, "mt": 30, "ne": 31, "nv": 32,
    "nh": 33, "nj": 34, "nm": 35, "ny": 36, "nc": 37, "nd": 38, "oh": 39,
    "ok": 40, "or": 41, "pa": 42, "ri": 44, "sc": 45, "sd": 46, "tn": 47,
    "tx": 48, "ut": 49, "vt": 50, "va": 51, "wa": 53, "wv": 54, "wi": 55,
    "wy": 56,
}  # fmt: skip
HT2_URL = "https://www.irs.gov/pub/irs-soi/{yy}in55cmcsv.csv"
#: The credits each tax year's Historic Table 2 itemizes within total tax
#: credits (A07100).
HT2_ITEMIZED_CREDITS = {
    2022: ("A07300", "A07180", "A07230", "A07240", "A07225", "A07260"),
    2023: ("A07300", "A07180", "A07230", "A07240", "A07225", "A07262", "A07265"),
}
#: The file rounds each amount to the nearest thousand dollars, so A05800 less
#: A07100 less A06500 carries up to $1,500 of rounding.
HT2_ROUNDING = 1_500.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(diagnostics: dict) -> list[dict]:
    """The income tax after credits rows, with the slice each one selects."""

    rows = []
    for target in diagnostics["targets"]:
        metadata_ = target.get("metadata") or {}
        if metadata_.get("source_measure_id") not in {
            "income_tax_liability_amount",
            "income_tax_liability_returns",
        }:
            continue
        if (
            metadata_.get("agi_lower_bound") != "-inf"
            or metadata_.get("agi_upper_bound") != "inf"
            or metadata_.get("filing_status") != "All"
        ):
            raise ValueError(f"{target['name']}: not an all-AGI, all-status row")
        state = metadata_.get("state_fips")
        rows.append(
            {
                "name": target["name"],
                "state_fips": None if state is None else int(state),
                "indicator": metadata_.get("measure_mode") == "indicator_sum",
                "source_variable": metadata_.get("source_variable"),
                "source_period": metadata_.get("source_period"),
                "target": float(target["target"]),
                "recorded_initial_estimate": float(target["initial_estimate"]),
                "recorded_final_estimate": float(target["final_estimate"]),
            }
        )
    return rows


def _batches(tables: dict, household_ids: np.ndarray):
    person = tables["person"]
    for start in range(0, len(household_ids), BATCH_HOUSEHOLDS):
        ids = household_ids[start : start + BATCH_HOUSEHOLDS]
        people = person.loc[person["person_household_id"].isin(ids)]
        batch = {"person": people.reset_index(drop=True)}
        for group in ENTITIES[1:]:
            frame = tables[group]
            members = people[f"person_{group}_id"].unique()
            batch[group] = frame.loc[frame[f"{group}_id"].isin(members)].reset_index(
                drop=True
            )
        yield batch


def _tax_unit_values(dataset_path: Path, max_batches: int | None):
    """Each tax unit's engine values and household id, and the H5's tables."""

    from policyengine_us import Microsimulation
    from policyengine_us.data import USSingleYearDataset

    from microcosm.build.us_runtime.reform_validation import US_RELEASE_SPM_SELECTION
    from microcosm.data.us_engine_variables import SOI_FILER_VARIABLE

    data = USSingleYearDataset(file_path=str(dataset_path))
    tables = {entity: getattr(data, entity) for entity in ENTITIES}
    household_ids = tables["household"]["household_id"].to_numpy()
    names = (*VARIABLES, SOI_FILER_VARIABLE)
    out: dict[str, list[np.ndarray]] = {name: [] for name in (*names, "household_id")}
    for index, batch in enumerate(_batches(tables, household_ids)):
        if max_batches is not None and index >= max_batches:
            break
        simulation = Microsimulation(
            dataset=USSingleYearDataset(**batch, time_period=PERIOD),
            spm=dict(US_RELEASE_SPM_SELECTION),
        )
        table_units = batch["tax_unit"]["tax_unit_id"].to_numpy()
        engine_units = np.asarray(simulation.calculate("tax_unit_id", PERIOD))
        engine_units = engine_units.astype(table_units.dtype)
        if not np.array_equal(engine_units, table_units):
            raise ValueError("engine tax unit order differs from the batch table")
        person = batch["person"]
        unit_household = (
            person.drop_duplicates("person_tax_unit_id")
            .set_index("person_tax_unit_id")["person_household_id"]
            .reindex(engine_units)
            .to_numpy()
        )
        out["household_id"].append(unit_household)
        for variable in names:
            out[variable].append(
                np.asarray(simulation.calculate(variable, PERIOD), dtype=np.float64)
            )
        del simulation
        gc.collect()
        print(f"batch {index + 1}: {len(engine_units)} tax units", file=sys.stderr)
    return {name: np.concatenate(parts) for name, parts in out.items()}, tables


def score_release(
    release_dir: Path, release_id: str | None, max_batches: int | None
) -> dict:
    """Score every income tax after credits row of one release folder."""

    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    artifacts = manifest["artifacts"]

    def artifact(key: str, *, optional: bool = False):
        path = release_dir / artifacts[key]["path"]
        if optional and not path.exists():
            return None, None
        sha = _sha256(path)
        if sha != artifacts[key]["sha256"]:
            raise ValueError(f"{path.name} is not the release manifest's {key}")
        return path, sha

    dataset_path, dataset_sha = artifact(DATASET_ARTIFACT)
    diagnostics_path, diagnostics_sha = artifact(DIAGNOSTICS_ARTIFACT)
    weights_path, weights_sha = artifact(WEIGHTS_ARTIFACT, optional=True)
    diagnostics = json.loads(diagnostics_path.read_text())
    rows = _rows(diagnostics)

    values, tables = _tax_unit_values(dataset_path, max_batches)
    household = tables["household"]
    household_ids = household["household_id"].to_numpy()
    covered = None
    if max_batches is not None:
        covered = np.isin(household_ids, values["household_id"])
        household = household.loc[covered].reset_index(drop=True)
        household_ids = household["household_id"].to_numpy()
    final_weight = household["household_weight"].to_numpy(np.float64)
    initial_weight = npz_final = None
    if weights_path is not None:
        weights = np.load(weights_path, allow_pickle=False)
        initial_weight = np.asarray(weights["initial_household_weight"], np.float64)
        npz_final = np.asarray(weights["household_weight"], np.float64)
        if len(initial_weight) != len(tables["household"]):
            raise ValueError("the npz weights do not cover the H5 households")
        if covered is not None:
            initial_weight = initial_weight[covered]
            npz_final = npz_final[covered]
    position = {value: index for index, value in enumerate(household_ids)}
    unit_position = np.asarray([position[h] for h in values["household_id"]])
    unit_state = household["state_fips"].to_numpy()[unit_position].astype(int)
    from microcosm.build.us_runtime import (
        SOI_DIFFERENCE_CONCEPTS,
        soi_difference_concept_values,
    )
    from microcosm.data.us_engine_variables import SOI_FILER_VARIABLE

    minuend, subtrahend = SOI_DIFFERENCE_CONCEPTS[
        "income_tax_after_nonrefundable_credits"
    ]
    line_22 = soi_difference_concept_values(values[minuend], values[subtrahend])
    tax = values["income_tax_before_credits"]
    credits = values["income_tax_non_refundable_credits"]
    filers = values[SOI_FILER_VARIABLE] > 0
    first_head = np.maximum(
        tax - values["income_tax_capped_non_refundable_credits"], 0.0
    )
    definitions = {
        "before": np.maximum(values["income_tax"], 0.0),
        "first_head": first_head,
        "after": line_22,
        "after_filers": np.where(filers, line_22, 0.0),
    }
    weightings = {"final": final_weight[unit_position]}
    if initial_weight is not None:
        weightings = {"initial": initial_weight[unit_position], **weightings}

    scored = []
    for row in rows:
        mask = (
            np.ones(len(unit_state), dtype=bool)
            if row["state_fips"] is None
            else unit_state == row["state_fips"]
        )
        entry = {key: row[key] for key in row}
        for definition, component in definitions.items():
            value = (
                (component > 0).astype(np.float64) if row["indicator"] else component
            )
            for weighting, unit_weight in weightings.items():
                entry[f"{definition}_{weighting}"] = float(
                    np.dot(unit_weight, value * mask)
                )
        scored.append(entry)

    def total(name):
        return float(np.dot(weightings["final"], name))

    def block(mask):
        return {
            "tax_units": int(mask.sum()),
            "weighted": float(weightings["final"][mask].sum()),
        }

    residue = tax - credits  # float64 differences of the engine's float32 values
    within_one_dollar = (residue > 0) & (residue < 1.0)
    cap = (first_head > 0) & (tax <= credits)
    under_50_cents = (residue > 0) & (residue < 0.5)
    under_one_cent = (residue > 0) & (residue < 0.01)

    def largest_in_float32_steps(gap, of, mask):
        """The largest gap in float32 steps of ``of``: for each unit, the
        distance from its value of ``of`` to the next float32 above it."""

        if not mask.any():
            return 0.0
        step = np.spacing(of[mask].astype(np.float32)).astype(np.float64)
        return float((gap[mask] / step).max())

    float32_residues = {
        "first_head_returns": block(first_head > 0),
        "after_returns": block(line_22 > 0),
        "cap_residue": block(cap),
        "largest_cap_residue_in_float32_steps_of_the_credits": (
            largest_in_float32_steps(first_head, credits, cap)
        ),
        "residue_under_50_cents": block(under_50_cents),
        "residue_from_one_to_50_cents": block(under_50_cents & ~under_one_cent),
        "largest_residue_under_one_cent_in_float32_steps_of_the_tax": (
            largest_in_float32_steps(residue, tax, under_one_cent)
        ),
        "rounded_up_to_one_dollar": block((residue >= 0.5) & (residue < 1.0)),
        "after_only": block((line_22 > 0) & ~(first_head > 0)),
        "within_one_dollar_above_2_09m": block(within_one_dollar & (tax > 2.09e6)),
    }
    soi_filers = {
        "variable": SOI_FILER_VARIABLE,
        "tax_unit_table_has_would_file_taxes_voluntarily": (
            "would_file_taxes_voluntarily" in tables["tax_unit"].columns
        ),
        "filers": block(filers),
        "line_22_returns_outside_the_filers": block((line_22 > 0) & ~filers),
        "line_22_amount_outside_the_filers": total(np.where(filers, 0.0, line_22)),
    }

    national_identity = {variable: total(values[variable]) for variable in VARIABLES}
    built_with = {
        "policyengine_us": (manifest.get("built_with_model_package") or {}).get(
            "version"
        ),
        "policyengine_core": (manifest.get("built_with_core_package") or {}).get(
            "version"
        ),
    }
    return {
        "release_id": release_id or release_dir.name,
        "dataset_sha256": dataset_sha,
        "diagnostics_sha256": diagnostics_sha,
        "weights_npz_sha256": weights_sha,
        "npz_final_equals_h5_weight_max_abs_difference": (
            None
            if npz_final is None
            else float(np.max(np.abs(npz_final - final_weight)))
        ),
        "built_with": built_with,
        "policyengine_us": metadata.version("policyengine-us"),
        "policyengine_core": metadata.version("policyengine-core"),
        "period": PERIOD,
        "target_tax_years": sorted({row["source_period"] for row in rows}),
        "weightings": list(weightings),
        "tax_units": int(len(line_22)),
        "households": int(len(household_ids)),
        "final_weighted_national_totals": national_identity,
        "float32_residues": float32_residues,
        "soi_filers": soi_filers,
        "rows": scored,
    }


def ht2_evidence(path: Path) -> dict:
    """One Historic Table 2 file's line 22 identity and the engine's two gaps."""

    year = 2000 + int(path.name[:2])
    with path.open(newline="") as handle:
        cells = list(csv.DictReader(handle))

    def number(cell, column):
        return float(str(cell[column]).replace(",", ""))

    def amount(cell, column):
        return number(cell, column) * 1_000  # the file's amounts are $ thousands

    def gap(cell):
        """A05800 less A07100 less A06500: negative where it falls short."""

        return amount(cell, "A05800") - amount(cell, "A07100") - amount(cell, "A06500")

    def where(cell):
        return {"state": cell["STATE"], "agi_stub": int(cell["AGI_STUB"])}

    us = next(c for c in cells if c["STATE"] == "US" and int(c["AGI_STUB"]) == 0)
    classes = [c for c in cells if c["STATE"] == "US" and int(c["AGI_STUB"]) > 0]
    areas = [c for c in cells if c["STATE"] != "US" and int(c["AGI_STUB"]) == 0]
    itemized = HT2_ITEMIZED_CREDITS[year]
    above = sorted((cell for cell in cells if gap(cell) > 0), key=gap, reverse=True)
    return {
        "tax_year": year,
        "file": path.name,
        "url": HT2_URL.format(yy=path.name[:2]),
        "sha256": _sha256(path),
        "cells": len(cells),
        "areas": sorted({cell["STATE"] for cell in cells}),
        "agi_stubs": sorted({int(cell["AGI_STUB"]) for cell in cells}),
        "A06500": amount(us, "A06500"),
        "N06500": number(us, "N06500"),
        "A05800": amount(us, "A05800"),
        "A07100": amount(us, "A07100"),
        "A05780": amount(us, "A05780"),
        "A85300": amount(us, "A85300"),
        "itemized_credits": list(itemized),
        "A07100_less_itemized_credits": amount(us, "A07100")
        - sum(amount(us, column) for column in itemized),
        "us_gap": gap(us),
        "largest_shortfall_by_agi_class": max(0.0, *(-gap(c) for c in classes)),
        "largest_shortfall_by_area": max(0.0, *(-gap(c) for c in areas)),
        "cells_above": len(above),
        "cells_above_beyond_rounding": sum(gap(c) > HT2_ROUNDING for c in above),
        "largest_cells_above": [
            {**where(cell), "gap": gap(cell)} for cell in above[:5]
        ],
    }


_POSTAL = {fips: postal.upper() for postal, fips in STATE_FIPS.items()}


def _relative(value: float, target: float) -> str:
    return f"{(value - target) / target:+.2%}"


def _release_lines(report: dict) -> list[str]:
    """The release receipts: national rows, residues, engine totals, states."""

    rows = report["rows"]
    national = {row["indicator"]: row for row in rows if row["state_fips"] is None}
    weightings = report["weightings"]
    built = report["built_with"]
    same_engine = (
        built["policyengine_us"] == report["policyengine_us"]
        and built["policyengine_core"] == report["policyengine_core"]
    )
    engines = (
        f"with policyengine-us {report['policyengine_us']} and policyengine-core "
        f"{report['policyengine_core']}"
        + (
            ", the versions that built the release"
            if same_engine
            else f", the installed versions (policyengine-us "
            f"{built['policyengine_us']} and policyengine-core "
            f"{built['policyengine_core']} built the release)"
        )
    )
    weights = (
        "**Initial** and **final** are the release's calibration weights before "
        "and after fitting."
        if "initial" in weightings
        else "**Final** is the release's calibrated household weight in the H5; "
        "the release folder holds no calibration npz, so the run has no initial "
        "weights."
    )
    years = " and ".join(f"TY{year}" for year in report["target_tax_years"])
    filers = report["soi_filers"]
    lines = [
        "This run scores the Microcosm US release "
        f"`{report['release_id']}`, whose H5 SHA-256 begins "
        f"`{report['dataset_sha256'][:12]}` (calibration diagnostics "
        f"`{report['diagnostics_sha256'][:12]}`), {engines}, over "
        f"{report['households']:,} households and {report['tax_units']:,} tax "
        f"units for {report['period']}. "
        "**Before** is the old row definition, `max(income_tax, 0)` per tax "
        "unit (`income_tax > 0` for return rows). **After** is Form 1040 line "
        "22 as the release tool now builds it: `income_tax_before_credits` "
        "less `income_tax_non_refundable_credits`, floored at zero and rounded "
        "to whole dollars, so a return row counts units with $1 or more. "
        f"**After, filers** counts line 22 over the filers of `{filers['variable']}` "
        "only, as the release tool on main counts every SOI row "
        "(microcosm#1644). **First head** is the first definition of "
        "microcosm#1539, `max(income_tax_before_credits - "
        "income_tax_capped_non_refundable_credits, 0)`, which its review found "
        "counting float32 residues. **Target** is the release's 2024 target for "
        f"the row, which the build makes from SOI's {years} Historic Table 2. "
        f"{weights} The release fit its weights to the old definition, so the "
        "other definitions are read at weights that were never fit to them. "
        "All figures are weighted sums; no record leaves the run.",
        "",
        "## Reconstruction check",
        "",
    ]
    gaps = {
        weighting: max(
            abs(row[f"before_{weighting}"] / row[f"recorded_{weighting}_estimate"] - 1)
            for row in rows
        )
        for weighting in weightings
    }
    lines += [
        "On the release H5, the old definition comes within "
        + " and ".join(
            f"{gaps[weighting]:.2%} of every {weighting} estimate"
            for weighting in weightings
        )
        + " the release's diagnostics record (national amount "
        f"{_relative(national[False]['before_final'], national[False]['recorded_final_estimate'])}, "
        f"national returns {_relative(national[True]['before_final'], national[True]['recorded_final_estimate'])} "
        "at final weights). "
        + (
            ""
            if same_engine
            else "The diagnostics come from the engine that built the release, so "
            "these gaps also hold what changed between the two engines. "
        )
        + "Every definition below comes from the same H5 run, so their "
        "differences compare like with like.",
        "",
        "## National rows",
        "",
        "| Row | Target | Weights | Before | Error | First head | Error | After "
        "| Error | After, filers | Error | After / before |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for indicator, label, scale, unit in (
        (False, "A06500 amount", 1e9, "$B"),
        (True, "N06500 returns", 1e6, "M"),
    ):
        row = national[indicator]
        for weighting in weightings:
            before = row[f"before_{weighting}"]
            first = row[f"first_head_{weighting}"]
            after = row[f"after_{weighting}"]
            after_filers = row[f"after_filers_{weighting}"]
            lines.append(
                f"| {label} ({unit}) | {row['target'] / scale:,.2f} | {weighting} | "
                f"{before / scale:,.2f} | {_relative(before, row['target'])} | "
                f"{first / scale:,.2f} | {_relative(first, row['target'])} | "
                f"{after / scale:,.2f} | {_relative(after, row['target'])} | "
                f"{after_filers / scale:,.2f} | "
                f"{_relative(after_filers, row['target'])} | "
                f"{after / before - 1:+.2%} |"
            )
    outside = filers["line_22_returns_outside_the_filers"]
    lines += [
        "",
        f"At final weights {filers['filers']['weighted'] / 1e6:,.2f}M weighted tax "
        f"units are filers; {outside['tax_units']:,} tax units "
        f"({outside['weighted'] / 1e6:,.3f}M weighted) owe line 22 tax outside "
        f"them, with ${filers['line_22_amount_outside_the_filers'] / 1e9:,.2f}B of "
        "it. "
        + (
            "The H5's tax unit table holds `would_file_taxes_voluntarily`."
            if filers["tax_unit_table_has_would_file_taxes_voluntarily"]
            else "The H5 predates `would_file_taxes_voluntarily`, which the release "
            "tool on main requires in the tax unit table, so the engine reads its "
            "default for it."
        ),
    ]
    noise = report["float32_residues"]

    def units(key):
        block = noise[key]
        weighted = block["weighted"]
        shown = f"{weighted / 1e6:,.3f}M" if weighted >= 1e3 else f"{weighted:,.1f}"
        return f"{block['tax_units']:,} tax units ({shown} weighted)"

    first_count = noise["first_head_returns"]["weighted"]
    lines += [
        "",
        "## Float32 residues",
        "",
        "policyengine-us computes these variables in float32. At final "
        f"weights the first head counts {units('first_head_returns')} as "
        f"returns with income tax after credits, and line 22 counts "
        f"{units('after_returns')}. The first head's extra returns fall in "
        f"two groups. {units('cap_residue')} have credits that reach their "
        "tax, yet their tax less the capped credits comes out above zero, by "
        "at most "
        f"{noise['largest_cap_residue_in_float32_steps_of_the_credits']:.2f} of "
        "a float32 step of their credits: the cap's float32 residue. "
        f"{units('residue_under_50_cents')} have tax that exceeds their "
        "credits by less than 50 cents, which rounding clears. "
        + (
            "All of them"
            if noise["residue_from_one_to_50_cents"]["tax_units"] == 0
            else f"Of these, {units('residue_from_one_to_50_cents')} exceed "
            "their credits by a cent or more and may owe real tax under 50 "
            "cents; the rest"
        )
        + " fall within "
        f"{noise['largest_residue_under_one_cent_in_float32_steps_of_the_tax']:,.0f} "
        "float32 steps of their tax, the size of a float32 residue. "
        "Together the two groups make "
        f"{(noise['cap_residue']['weighted'] + noise['residue_under_50_cents']['weighted']) / first_count:.2%} "
        "of the first head's weighted returns. Line 22 adds "
        f"{noise['after_only']['tax_units']:,} units the first head left out. "
        f"Rounding raises {units('rounded_up_to_one_dollar')} from 50 to 99 "
        "cents above their credits to $1. "
        + (
            "No unit with more than $2.09M of tax falls within $1 of its credits"
            if noise["within_one_dollar_above_2_09m"]["tax_units"] == 0
            else f"{units('within_one_dollar_above_2_09m')} with more than "
            "$2.09M of tax fall within $1 of their credits"
        )
        + ". Below $2.09M, 50 cents is at least three float32 steps of the tax.",
    ]
    totals = report["final_weighted_national_totals"]
    lines += [
        "",
        "## Engine totals at final weights ($B)",
        "",
        "| Variable | Total |",
        "|---|---:|",
        *(f"| `{name}` | {totals[name] / 1e9:,.2f} |" for name in sorted(totals)),
        "",
        "Line 22 is `income_tax_before_credits` less "
        "`income_tax_non_refundable_credits`, floored at zero and rounded to "
        "whole dollars. Up to rounding and float32 residues it equals the tax "
        "before credits less `income_tax_capped_non_refundable_credits`; "
        "`income_tax_before_refundable_credits` adds the net investment "
        "income tax and three other Schedule 2 Part II taxes (the recapture "
        "of investment credit, unreported payroll tax and the qualified "
        "retirement penalty) to that, and `income_tax` subtracts the "
        "refundable credits.",
        "",
        "## States at final weights",
        "",
        "| State | Amount target ($B) | Before | After | Returns target (M) | Before | After |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    states = {}
    for row in rows:
        if row["state_fips"] is not None:
            states.setdefault(row["state_fips"], {})[row["indicator"]] = row
    for fips in sorted(states, key=lambda code: _POSTAL[code]):
        amount, count = states[fips][False], states[fips][True]
        lines.append(
            f"| {_POSTAL[fips]} | {amount['target'] / 1e9:,.2f} | "
            f"{_relative(amount['before_final'], amount['target'])} | "
            f"{_relative(amount['after_final'], amount['target'])} | "
            f"{count['target'] / 1e6:,.3f} | "
            f"{_relative(count['before_final'], count['target'])} | "
            f"{_relative(count['after_final'], count['target'])} |"
        )
    return lines


def _ht2_lines(evidence: list[dict]) -> list[str]:
    """The Historic Table 2 evidence the soi_difference_concepts register cites."""

    lines = [
        "## Historic Table 2",
        "",
        "Form 1040 line 22 is line 18 (A05800) less line 21 (A07100), floored at "
        "zero, so in each cell of SOI's Historic Table 2 A05800 less A07100 "
        "should fall short of A06500 or match it. **Shortfall** is how far it "
        "falls short; **cells above** count the state and AGI-class cells where "
        "it exceeds A06500, and **beyond rounding** those where it does so by "
        f"more than the file's rounding (${HT2_ROUNDING:,.0f}). A05780 is the "
        "excess advance premium tax credit repayment, which line 18 includes and "
        "the engine has no variable for. **A07100 less itemized** is total tax "
        "credits less the credits the file itemizes, an upper bound on the "
        "credits line 21 holds and the engine's nonrefundable credits leave out.",
        "",
        "| Tax year | A06500 ($B) | N06500 (M) | US shortfall ($M) | Largest "
        "shortfall, AGI class ($M) | Largest shortfall, state or area ($M) | "
        "Cells above | Beyond rounding | A05780 ($B) | A07100 less itemized ($B) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for year in evidence:
        a06500 = year["A06500"]
        lines.append(
            f"| TY{year['tax_year']} | {a06500 / 1e9:,.2f} | "
            f"{year['N06500'] / 1e6:,.2f} | {-year['us_gap'] / 1e6:,.2f} | "
            f"{year['largest_shortfall_by_agi_class'] / 1e6:,.2f} | "
            f"{year['largest_shortfall_by_area'] / 1e6:,.2f} | "
            f"{year['cells_above']:,} of {year['cells']:,} | "
            f"{year['cells_above_beyond_rounding']:,} | "
            f"{year['A05780'] / 1e9:,.2f} ({year['A05780'] / a06500:.2%}) | "
            f"{year['A07100_less_itemized_credits'] / 1e9:,.2f} "
            f"({year['A07100_less_itemized_credits'] / a06500:.2%}) |"
        )
    lines.append("")
    for year in evidence:
        largest = [
            f"{cell['state']} AGI_STUB {cell['agi_stub']} (${cell['gap'] / 1e3:,.0f}K)"
            for cell in year["largest_cells_above"]
            if cell["gap"] > HT2_ROUNDING
        ]
        beyond = year["cells_above_beyond_rounding"]
        lines.append(
            f"TY{year['tax_year']} (`{year['file']}`, SHA-256 "
            f"`{year['sha256'][:12]}`, {year['url']}): the itemized credits are "
            f"{', '.join(year['itemized_credits'])}. "
            + (
                f"A05800 less A07100 exceeds A06500 beyond rounding in {beyond} "
                + ("cells, the largest in " if beyond > len(largest) else "cells: ")
                + ", ".join(largest)
                + "."
                if beyond
                else "No cell exceeds A06500 beyond rounding."
            )
        )
        lines.append("")
    return lines


def summarize(report: dict) -> str:
    """The receipts: the release's rows, then the Historic Table 2 evidence."""

    lines = [
        "# SOI income tax after credits on a Microcosm US release (microcosm#1539)",
        "",
    ]
    if "rows" in report:
        lines += [*_release_lines(report), ""]
    if report.get("historic_table_2"):
        lines += _ht2_lines(report["historic_table_2"])
    if lines[-1] != "":
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summarize", type=Path, help="a finished run's JSON")
    parser.add_argument(
        "--release-dir",
        type=Path,
        help="a release folder: release_manifest.json and the artifacts it names",
    )
    parser.add_argument("--release-id", help="the release's id (default: the folder)")
    parser.add_argument(
        "--ht2",
        type=Path,
        action="append",
        default=[],
        help="a Historic Table 2 CSV (once per tax year)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="smoke test: score only this many household batches",
    )
    args = parser.parse_args(argv)
    if args.summarize is not None:
        args.output.write_text(summarize(json.loads(args.summarize.read_text())))
        return 0
    if args.release_dir is None and not args.ht2:
        parser.error("give --release-dir, --ht2 or both")

    report: dict = {}
    if args.release_dir is not None:
        report.update(
            score_release(
                args.release_dir.expanduser(), args.release_id, args.max_batches
            )
        )
    if args.ht2:
        report["historic_table_2"] = [
            ht2_evidence(path.expanduser())
            for path in sorted(args.ht2, key=lambda path: path.name)
        ]
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
