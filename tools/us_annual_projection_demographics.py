"""Measure annual age, sex and optional marital cells from the H5 tables."""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build import us_annual_static_aging as aging
from microcosm.calibrate import (
    MARITAL_AGE_BANDS,
    DemographicProjection,
    age_band,
    cbo_marital_projection,
    cbo_population_projection,
    ssa_marital_projection,
    ssa_population_projection,
)
from microcosm.calibrate.static_aging import _anchored_counts, _zero_source


def _population_file(
    inputs: dict, source: str, root: Path | None, evidence: dict
) -> bytes:
    """Check all declared population files and parse only the weights' source."""
    checked = evidence["inputs"] = {}
    chronicle = inputs.get("chronicle")
    supplied = {}
    if chronicle:
        pins = aging.SS_AREA_POPULATION_PINS
        if (
            chronicle["repository"] != pins["repository"]
            or chronicle["pin_commit"] != pins["commit"]
        ):
            raise ValueError("Candidate uses a different Chronicle pin")
        registered = aging._chronicle_inputs(root or Path(chronicle["root"]))
        for key, record in chronicle["registrations"].items():
            item = registered[key]
            if any(record[k] != v for k, v in item["record"].items()):
                raise ValueError(f"{key} registration differs from the Chronicle pin")
            for argument in record["used_as"]:
                if argument != f"{key}_csv" and not (
                    key == "cbo" and argument == "vintage_cbo_csv"
                ):
                    raise ValueError(f"Unexpected Chronicle use: {key} as {argument}")
                supplied[argument.removesuffix("_csv")] = item

    files = {}
    for name in ("ssa", "cbo", "vintage_cbo"):
        if name != "ssa" and name not in inputs:
            continue
        pin = inputs[name]
        if name in supplied:
            path, data = supplied[name]["path"], supplied[name]["bytes"]
        else:
            path = Path(pin["path"])
            data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        checked[name] = {
            "path": str(path),
            "sha256": digest,
            "expected_sha256": pin["sha256"],
        }
        if digest != pin["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
        if name == "vintage_cbo" and pin["sha256"] != aging.CBO_JANUARY_2026_SHA256:
            raise ValueError(
                "The comparison CBO file differs from its January 2026 pin"
            )
        files[name] = data
    return files[source]


def _counts(tables: dict[str, pd.DataFrame], cells: pd.DataFrame) -> np.ndarray:
    """Count each person at the weight of their household, in stored row order."""
    person, household = tables["person"], tables["household"]
    weights = pd.Series(
        household["household_weight"].to_numpy(dtype=float),
        index=household["household_id"],
    )
    values = person["person_household_id"].map(weights).to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
        raise ValueError("Every person needs a household with a valid weight")
    if not person["is_female"].isin([True, False]).all():
        raise ValueError("Every person needs a sex cell")
    female = person["is_female"].to_numpy(dtype=bool)
    if aging._MARITAL_COLUMN in cells:
        columns = aging.marital_cells(person)
        included = columns[aging._MARITAL_BAND_COLUMN] >= 0
    else:
        columns = {cells.columns[0]: aging.age_cells(person["age"])}
        included = np.ones(len(person), dtype=bool)
    members = pd.MultiIndex.from_arrays(
        [female if key == "is_female" else columns[key] for key in cells]
    )
    positions = pd.MultiIndex.from_frame(cells).get_indexer(members)
    if ((positions >= 0) != included).any():
        raise ValueError("Person outside the projection's demographic cells")
    # One mask at a time. Multiplying before summing keeps the builder's exact
    # reduction order, so checking the receipt needs no rounding tolerance.
    counts = np.array([(values * (positions == i)).sum() for i in range(len(cells))])
    if not np.isfinite(counts).all():
        raise ValueError("Non-finite weighted population")
    return counts


def _fit(
    projection: DemographicProjection,
    base: dict[str, pd.DataFrame],
    annual: dict[str, pd.DataFrame],
    base_year: int,
    year: int,
) -> pd.DataFrame:
    source = projection.for_year(year)
    cells = source[list(projection.cells)].copy()
    counts = _counts(base, cells)
    achieved = _counts(annual, cells)
    original = projection.for_year(base_year)["count"].to_numpy()
    projected = source["count"].to_numpy()
    # Share the calibration library's rules for zero and unsupported cells.
    arguments = dict(
        supported=counts > 0,
        base_projection=original,
        projected=projected,
        labels=[str(row) for row in cells.itertuples(index=False, name=None)],
        base_year=base_year,
        year=year,
        what=projection.source,
    )
    _zero_source(**arguments)
    return cells.assign(
        source_base=original,
        source_year=projected,
        base=counts,
        target=_anchored_counts(base_counts=counts, **arguments),
        achieved=achieved,
    )


def _scale_marital(fit: pd.DataFrame, marital: pd.DataFrame) -> None:
    """Split each age-band and sex target by its anchored marital counts."""
    bands = age_band(fit.iloc[:, 0].to_numpy(), MARITAL_AGE_BANDS)
    groups = marital.groupby([aging._MARITAL_BAND_COLUMN, "is_female"])
    targets = marital["target"].to_numpy(copy=True)
    for (band, female), rows in groups.indices.items():
        group = (bands == band) & (fit["is_female"] == female)
        total = math.fsum(fit.loc[group, "target"])
        raw = targets[rows]
        denominator = raw.sum()
        if not math.isfinite(denominator) or (total > 0 and denominator == 0):
            raise ValueError(
                f"Undefined marital split for band {band}, female {female}"
            )
        if denominator:
            targets[rows] = total * (raw / denominator)
    marital["target"] = targets


def _relative_error(observed: float, target: float) -> float:
    if not target:
        return 0.0 if not observed else math.inf
    return abs(observed - target) / target


def _age_groups(fit: pd.DataFrame, limit: float, evidence: dict) -> list[str]:
    """Sum the original age-by-sex cells once, excluding the marital margin."""
    # Only 80–84 and 85+ are pooled. Refuse a future band across a cutoff.
    for boundary in (18, 65):
        if aging._SSA_AGE_TOP < boundary or any(
            lo < boundary <= hi for lo, hi in aging._SSA_AGE_BANDS.items()
        ):
            raise ValueError(f"Demographic cell crosses age {boundary}")
    ages = fit.iloc[:, 0]
    failures = []
    for group, keep in (
        ("under_18", ages < 18),
        ("18_to_64", (ages >= 18) & (ages < 65)),
        ("65_plus", ages >= 65),
        ("total", slice(None)),
    ):
        observed = math.fsum(fit.loc[keep, "achieved"])
        target = math.fsum(fit.loc[keep, "target"])
        error = _relative_error(observed, target)
        evidence[group] = {
            "observed": observed,
            "target": target,
            "relative_error": error if math.isfinite(error) else None,
        }
        if not error <= limit:
            failures.append(
                f"Age group {group} achieved {observed} for target {target}"
            )
    evidence["status"] = "failed" if failures else "passed"
    return failures


def check_demographics(
    base: dict[str, pd.DataFrame],
    annual: dict[str, pd.DataFrame],
    manifest: dict,
    year: int,
    receipt: dict | None,
    tolerance: float,
    evidence: dict,
    chronicle_root: Path | None,
    *,
    max_age_group_relative_error: float | None = None,
    require_no_skipped_cells: bool = False,
) -> None:
    """Replay frame anchoring for all original cells, including zero targets."""
    settings = manifest["settings"]
    base_year = manifest["base"]["year"]
    failures = []
    age_groups = evidence["age_groups"] = {"status": "not_run"}
    coverage = evidence["no_skipped_cells"] = {"status": "not_run"}
    if year == base_year:
        evidence["comparison"] = (
            "Base compared with itself. Targets are the base's own weighted "
            "counts. This does not test the base's fit to SSA or CBO."
        )
    else:
        for name in ("skipped_cells", "zero_source_cells"):
            cells = evidence[name] = receipt.get(name) if receipt else None
            if require_no_skipped_cells and cells != []:
                failures.append(f"Expected an empty list for {name}")
        if require_no_skipped_cells:
            coverage["status"] = "failed" if failures else "passed"
    source = evidence["source"] = settings["demographic_source"]
    if (
        source not in aging.DEMOGRAPHIC_SOURCES
        or settings["anchor"] != "frame"
        or settings["age_top"] != aging._SSA_AGE_TOP
        or settings["age_bands"] != {str(k): v for k, v in aging._SSA_AGE_BANDS.items()}
    ):
        raise ValueError("Expected frame-anchored SSA or CBO demographics")
    data = _population_file(manifest["inputs"], source, chronicle_root, evidence)
    label = Path(evidence["inputs"][source]["path"]).name
    cbo = source == aging.CBO_SOURCE
    read = cbo_population_projection if cbo else ssa_population_projection
    local = manifest.get("layout") == aging.LOCAL_LAYOUT
    projection = read(
        io.BytesIO(data),
        label=label,
        age_column=aging._AGE_CELL_COLUMN if local else "age",
        age_top=aging._SSA_AGE_TOP,
        age_bands=aging._SSA_AGE_BANDS,
    )
    fit = _fit(projection, base, annual, base_year, year)
    if max_age_group_relative_error is not None:
        failures.extend(_age_groups(fit, max_age_group_relative_error, age_groups))
    fits = {"demographic_fit": (projection.cells, fit)}
    if receipt and ("marital_fit" in receipt) != ("marital_margin" in settings):
        raise ValueError("Receipt marital margin differs from the candidate's settings")
    if "marital_margin" in settings:
        read_marital = cbo_marital_projection if cbo else ssa_marital_projection
        margin = read_marital(
            io.BytesIO(data),
            label=label,
            band_column=aging._MARITAL_BAND_COLUMN,
            marital_column=aging._MARITAL_COLUMN,
        ).projection
        marital = _fit(margin, base, annual, base_year, year)
        if year != base_year:
            _scale_marital(fit, marital)
        fits["marital_fit"] = (margin.cells, marital)

    errors = []
    for name, (keys, frame) in fits.items():
        rows = evidence[name] = frame.to_dict(orient="records")
        reported = receipt.get(name, []) if receipt else []
        records = {tuple(row[k] for k in keys): row for row in reported}
        if year != base_year and (
            len(records) != len(rows) or len(reported) != len(rows)
        ):
            failures.append(f"{name} receipt has different cell coverage")
        for row in rows:
            cell = tuple(row[k] for k in keys)
            expected, actual = row["target"], row["achieved"]
            error = _relative_error(actual, expected)
            errors.append(error)
            row["relative_error"] = error if math.isfinite(error) else None
            if not error <= tolerance:
                failures.append(
                    f"{name} {cell} achieved {actual} for target {expected}"
                )
            if year != base_year:
                record = row["receipt"] = records.get(cell, {})
                for field in ("base", "target", "achieved"):
                    if (
                        type(record.get(field)) not in (int, float)
                        or record[field] != row[field]
                    ):
                        failures.append(f"{name} {cell} differs from receipt {field}")
    maximum = max(errors)
    evidence["max_relative_error"] = (
        maximum if all(math.isfinite(error) for error in errors) else None
    )
    if failures:
        raise ValueError(", ".join(failures[:5]))
