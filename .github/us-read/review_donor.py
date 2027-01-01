#!/usr/bin/env python3
"""Print the figures a US national donor's lineage review is judged on.

The ACS local release (``tools/build_us_acs_local_release.py``) refuses a
staging whose donor is a national build published into a build folder until
``REVIEWED_DONOR_LINEAGES`` holds an entry for that build (microcosm#1661).
The entry maps each of the five inherited limitations of the Build O lineage
that holds for the donor to the reason the donor's own evidence gives, and
``DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE`` lists the donors checked free of
the microcosm#1178 erasure.

This command reads one national build folder (its manifests, its calibration
diagnostics and its H5) and prints, for each of the five, the figures the
review in ``docs/us-county-files-final-build.md`` compares. A certified build
that is not yet published keeps its H5 in its artifact root, beside the
folder of its manifests rather than in it; ``--h5`` names it there. Either
way the H5's bytes must be the manifests' digest.

- ``ssi_aged_band_collapse_inherited``: the weighted SSI recipients aged 65
  and over against SSA's count, from the manifests' ``ssi_take_up_delivery``
  gate;
- ``miscellaneous_income_loss_side_donor_defect``: the weighted tax units
  whose ``miscellaneous_income`` nets a loss, against SOI's Table 1.4 count of
  returns with an "other income" net loss, and the column's weighted total;
- ``tips_return_count_carrier_deficit_inherited``: the weighted tax units
  with ``tip_income``, against SOI's Form W-2 Box 7 number of returns, and the
  tips amount target in the calibration diagnostics;
- ``donor_sparse_selection_training_set``: whether the manifests record a
  sparse or a dense default dataset, with its household counts;
- ``social_security_cps_reporters_erased_inherited``: microcosm#1186's own
  measure, the weighted share of people aged 65 and over who receive Social
  Security in the model against the share who reported it on the CPS
  (``SS_VAL > 0``), and the CPS reporters with no positive Social Security
  component, each by support role where the H5 marks its PUF-support rows.

The two SOI counts come from the pinned Chronicle feed (``--feed``), never
from this file. Without ``--feed`` the donor's own figures are printed
without them.

The command rules on nothing. A person reads the figures and rules on each
limitation. With one ``--holds`` for each limitation ruled to hold, it also
prints the donor's ``REVIEWED_DONOR_LINEAGES`` entry, ready to paste, with a
draft of each of those reasons built from the figures. A release publishes
the reason as its own text, so the reviewer edits the draft as needed.

Every figure is a count, a weighted total or a share over the whole build.
The output holds no record ID and no row's value. A cell of one or two
records beside its weighted total can still reveal a record's weight, so keep
the printed figures and the JSON under the same access rules as the H5.

Exit status: 0 when every figure was read; 2 when the folder, the H5 or the
feed is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TOOL = "tools/review_us_national_donor_lineage.py"
SCHEMA_VERSION = 1

#: The inherited limitations a lineage review rules on, in the order of
#: ``BUILD_O_LINEAGE_LIMITATIONS`` in ``tools/build_us_acs_local_release.py``
#: (a test pins that the two tuples are equal).
LIMITATIONS = (
    "ssi_aged_band_collapse_inherited",
    "miscellaneous_income_loss_side_donor_defect",
    "tips_return_count_carrier_deficit_inherited",
    "donor_sparse_selection_training_set",
    "social_security_cps_reporters_erased_inherited",
)

#: What each limitation's ruling compares, as the County Files runbook words
#: it (``docs/us-county-files-final-build.md``, "The donor's lineage review").
TESTS: Mapping[str, str] = {
    "ssi_aged_band_collapse_inherited": (
        "microcosm#507. It holds if the weighted SSI recipients aged 65 and "
        "over still fall well short of SSA's count."
    ),
    "miscellaneous_income_loss_side_donor_defect": (
        "microcosm#393. It holds while a negative miscellaneous_income is far "
        "more common than SOI's loss returns."
    ),
    "tips_return_count_carrier_deficit_inherited": (
        "It holds if the build still misses the tip-return count by a material margin."
    ),
    "donor_sparse_selection_training_set": (
        "It holds only for a sparse selection, and drops for a dense full-row donor."
    ),
    "social_security_cps_reporters_erased_inherited": (
        "microcosm#1178. It drops when the build's PUF-support records keep "
        "their CPS-reported Social Security (microcosm#1186)."
    ),
}

RELEASE_MANIFEST = "release_manifest.json"
BUILD_MANIFEST = "build_manifest.json"
DIAGNOSTICS = "calibration_diagnostics.json"

SSI_GATE = "ssi_take_up_delivery"
SSI_AGED_BAND = "65_plus"

_TABLE_1_4 = re.compile(r"irs_soi\.ty(\d{4})\.table_1_4")
_W2_TIPS = re.compile(r"irs_soi\.ty(\d{4})\.form_w2_social_security_tips")
_LOSS_RETURNS_MEASURE = "other_income_net_loss_returns"
_ALL_RETURNS_ROW = "all"
_TIP_RETURNS_MEASURE = "return_count"
_TIP_RETURNS_ROW = "box_7_social_security_tips"
#: A calibration target on the Form W-2 tips table carries this in its name.
_TIPS_TARGET_MARK = "form_w2_social_security_tips"

SOCIAL_SECURITY_COMPONENTS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_dependents",
    "social_security_survivors",
)
_REPORTED = "SS_VAL"
_AGED_MINIMUM = 65
_ASEC_ROLE = "asec"
_PUF_ROLE = "puf_tax_detail"
_PRIMARY_PUF_CLONE = 1

_HOUSEHOLD_COLUMNS = ("household_id", "household_weight")
_PERSON_COLUMNS = (
    "person_household_id",
    "person_tax_unit_id",
    "age",
    _REPORTED,
    *SOCIAL_SECURITY_COMPONENTS,
    "miscellaneous_income",
    "tip_income",
)
#: The person columns that decide a support role, read when the H5 has them.
_SUPPORT_CHANNEL = "person_support_channel"
_SUPPORT_CLONE_INDEX = "person_support_clone_index"
_SUPPORT_COLUMNS = (
    _SUPPORT_CHANNEL,
    _SUPPORT_CLONE_INDEX,
    "person_source_id",
    "person_spine_source_id",
)
_PERSON_CHUNK_ROWS = 100_000

_PINNED_FEED = (
    Path.cwd()  # The laptop's copy lies outside the checkout, which is the current folder.
    / "packages"
    / "microcosm-build"
    / "src"
    / "microcosm"
    / "build"
    / "us"
    / "chronicle_feed.json"
)


class LineageReviewError(Exception):
    """The folder, the H5 or the feed cannot be reviewed as given."""


# -- the build folder ------------------------------------------------------


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LineageReviewError(
            f"Cannot read {path}: {type(error).__name__}."
        ) from None


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 22), b""):
                digest.update(block)
    except OSError as error:
        raise LineageReviewError(
            f"Cannot read {path}: {type(error).__name__}."
        ) from None
    return digest.hexdigest()


def _one_value(name: str, values: Iterable[Any]) -> Any:
    """The single value the manifests give for ``name``, or a refusal."""

    found = [value for value in values if value]
    if not found:
        raise LineageReviewError(f"The manifests record no {name}.")
    if any(value != found[0] for value in found):
        raise LineageReviewError(f"The manifests disagree on the {name}: {found}.")
    return found[0]


def _microdata_artifact(release: Mapping[str, Any]) -> dict[str, str] | None:
    artifacts = release.get("artifacts")
    if not isinstance(artifacts, Mapping):
        return None
    microdata = [
        entry
        for entry in artifacts.values()
        if isinstance(entry, Mapping) and entry.get("kind") == "microdata"
    ]
    if len(microdata) != 1:
        raise LineageReviewError(
            f"{RELEASE_MANIFEST} lists {len(microdata)} microdata artifacts; a "
            "donor has exactly one."
        )
    return {
        "path": str(microdata[0].get("path")),
        "sha256": str(microdata[0].get("sha256")),
    }


def _require_recorded_diagnostics(release: Mapping[str, Any], found: str) -> None:
    """Refuse diagnostics that aren't the ones the release manifest records.

    A national build records the digest twice, with its artifacts and with the
    outcome of writing the file. Older manifests have the artifact alone.
    """

    name = "calibration_diagnostics"
    artifacts = release.get("artifacts")
    records = [artifacts.get(name) if isinstance(artifacts, Mapping) else None]
    if name in release:
        outcome = release[name]
        records.append(outcome)
        status = outcome.get("status") if isinstance(outcome, Mapping) else None
        if status != "available":
            raise LineageReviewError(
                f"{RELEASE_MANIFEST} gives its {DIAGNOSTICS} the status {status!r}."
            )
    for record in records:
        recorded = record.get("sha256") if isinstance(record, Mapping) else None
        if recorded != found:
            raise LineageReviewError(
                f"{DIAGNOSTICS} has sha256 {found}; "
                f"{RELEASE_MANIFEST} records {recorded}."
            )


def read_build_folder(folder: Path, h5: Path | None = None) -> dict[str, Any]:
    """The build's identity, manifests and diagnostics, with the H5 verified.

    The H5 is the folder's file of the name the manifests record, or ``h5``
    when given: a certified build that is not yet published keeps it in its
    artifact root. Refuses a folder with no manifest, manifests that disagree
    on the build, the release or the H5's digest, an H5 whose bytes are not
    that digest, and a folder without its calibration diagnostics. Refuses
    diagnostics too whose digest isn't the release manifest's. The build
    manifest records none, so a folder without a release manifest can't show
    that they are the build's own, and the report says so.
    """

    if not folder.is_dir():
        raise LineageReviewError(f"{folder} is not a folder.")
    release_path = folder / RELEASE_MANIFEST
    build_path = folder / BUILD_MANIFEST
    release = _read_json(release_path) if release_path.is_file() else {}
    build = _read_json(build_path) if build_path.is_file() else {}
    if not release and not build:
        raise LineageReviewError(
            f"{folder} holds neither {RELEASE_MANIFEST} nor {BUILD_MANIFEST}."
        )
    if not isinstance(release, Mapping) or not isinstance(build, Mapping):
        raise LineageReviewError(f"A manifest in {folder} is not a JSON object.")

    artifact = _microdata_artifact(release) if release else None
    dataset = build.get("dataset") if isinstance(build.get("dataset"), Mapping) else {}
    h5_name = _one_value(
        "H5 file name",
        [artifact["path"] if artifact else None, dataset.get("filename")],
    )
    h5_sha256 = _one_value(
        "H5 sha256", [artifact["sha256"] if artifact else None, dataset.get("sha256")]
    )
    h5_path = folder / str(h5_name) if h5 is None else Path(h5)
    if not h5_path.is_file():
        raise LineageReviewError(
            f"{folder} has no {h5_name}; a build not yet published keeps it in "
            "its artifact root, which --h5 names."
            if h5 is None
            else f"--h5 {h5_path} is not a file."
        )
    found = _sha256_of(h5_path)
    if found != h5_sha256:
        raise LineageReviewError(
            f"{h5_path.name} has sha256 {found}; the manifests record {h5_sha256}."
        )

    diagnostics_path = folder / DIAGNOSTICS
    if not diagnostics_path.is_file():
        raise LineageReviewError(f"{folder} has no {DIAGNOSTICS}.")
    diagnostics_sha256 = _sha256_of(diagnostics_path)
    if release_path.is_file():
        _require_recorded_diagnostics(release, diagnostics_sha256)
    code = build.get("code") if isinstance(build.get("code"), Mapping) else {}
    return {
        "release": _one_value(
            "release", [release.get("release"), build.get("release")]
        ),
        "build": _one_value("build ID", [release.get("build"), build.get("build")]),
        "code_commit": code.get("git_commit"),
        "h5_path": h5_path,
        "h5_sha256": found,
        "h5_size_bytes": h5_path.stat().st_size,
        "release_manifest": dict(release),
        "build_manifest": dict(build),
        "diagnostics": _read_json(diagnostics_path),
        "diagnostics_sha256": diagnostics_sha256,
    }


# -- the feed --------------------------------------------------------------


def pinned_feed_sha256() -> str:
    """The digest of the feed this checkout pins."""

    return str(_read_json(_PINNED_FEED)["facts_sha256"])


def _feed_value(
    rows: list[tuple[int, Any]], *, what: str, tax_year: int | None
) -> dict[str, Any]:
    if not rows:
        raise LineageReviewError(f"The feed has no row for {what}.")
    by_year: dict[int, set[float]] = {}
    for year, value in rows:
        by_year.setdefault(year, set()).add(float(value))
    year = max(by_year) if tax_year is None else tax_year
    if year not in by_year:
        raise LineageReviewError(
            f"The feed has no row for {what} in tax year {year}; it has "
            f"{sorted(by_year)}."
        )
    if len(by_year[year]) != 1:
        raise LineageReviewError(f"The feed gives more than one value for {what}.")
    return {"tax_year": year, "value": by_year[year].pop()}


def read_feed_references(
    feed: Path, *, expected_sha256: str, soi_tax_year: int | None = None
) -> dict[str, Any]:
    """SOI's two counts from the Chronicle feed, whose bytes are checked first.

    The loss returns are Table 1.4's all-returns count of returns with an
    "other income" net loss, for ``soi_tax_year`` or the feed's latest year.
    The tip returns are the Form W-2 Box 7 number of returns of the feed's
    latest year.
    """

    found = _sha256_of(feed)
    if found != expected_sha256:
        raise LineageReviewError(
            f"{feed} has sha256 {found}, not {expected_sha256}. Pass the feed "
            "the checkout pins, or the digest of the one you mean with "
            "--feed-sha256."
        )
    loss_rows: list[tuple[int, Any]] = []
    tip_rows: list[tuple[int, Any]] = []
    with feed.open(encoding="utf-8") as handle:
        for line in handle:
            if "table_1_4" not in line and _TIPS_TARGET_MARK not in line:
                continue
            row = json.loads(line)
            layout = row.get("layout") or {}
            record_set = str(layout.get("record_set_id"))
            measure = layout.get("measure_id")
            source_row = layout.get("source_row_id")
            table = _TABLE_1_4.fullmatch(record_set)
            if (
                table
                and measure == _LOSS_RETURNS_MEASURE
                and source_row == _ALL_RETURNS_ROW
            ):
                loss_rows.append((int(table.group(1)), row.get("value")))
            tips = _W2_TIPS.fullmatch(record_set)
            if (
                tips
                and measure == _TIP_RETURNS_MEASURE
                and source_row == _TIP_RETURNS_ROW
            ):
                tip_rows.append((int(tips.group(1)), row.get("value")))
    return {
        "path": str(feed),
        "sha256": found,
        "is_the_pinned_feed": found == pinned_feed_sha256(),
        "soi_other_income_loss_returns": _feed_value(
            loss_rows,
            what="SOI Table 1.4 returns with an other-income net loss",
            tax_year=soi_tax_year,
        ),
        "soi_w2_tip_returns": _feed_value(
            tip_rows, what="SOI Form W-2 Box 7 number of returns", tax_year=None
        ),
    }


# -- the H5 ----------------------------------------------------------------


def _stored_columns(store: pd.HDFStore, key: str) -> list[str] | None:
    """A table's column names, or ``None`` when it is not in table format."""

    storer = store.get_storer(key)
    if not storer.is_table:
        return None
    return [str(column) for column in storer.attrs.non_index_axes[0][1]]


def _read_columns(
    store: pd.HDFStore,
    key: str,
    *,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> pd.DataFrame:
    """``required`` and the stored ``optional`` columns of one table."""

    if key not in store:
        raise LineageReviewError(f"The H5 has no {key} table.")
    stored = _stored_columns(store, key)
    if stored is None:
        # A fixed-format table can only be read whole.
        table = store.get(key)
        stored = [str(column) for column in table.columns]
    else:
        table = None
    missing = [column for column in required if column not in stored]
    if missing:
        raise LineageReviewError(f"The H5's {key} table has no column(s) {missing}.")
    wanted = [*required, *(column for column in optional if column in stored)]
    if table is not None:
        return table[wanted].reset_index(drop=True)
    rows = int(store.get_storer(key).nrows)
    parts = [
        store.select(
            key, columns=wanted, start=start, stop=min(rows, start + _PERSON_CHUNK_ROWS)
        )
        for start in range(0, rows, _PERSON_CHUNK_ROWS)
    ]
    if not parts:
        return store.select(key, columns=wanted)
    return pd.concat(parts, ignore_index=True)


def read_donor_tables(h5_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The household and person columns the review reads, every row."""

    with pd.HDFStore(h5_path, mode="r") as store:
        household = _read_columns(store, "household", required=_HOUSEHOLD_COLUMNS)
        person = _read_columns(
            store, "person", required=_PERSON_COLUMNS, optional=_SUPPORT_COLUMNS
        )
    return household, person


def _numbers(table: pd.DataFrame, column: str) -> np.ndarray:
    """A numeric column as float64, refusing anything that is not a number."""

    values = table[column]
    if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise LineageReviewError(f"Column {column!r} is not stored as numbers.")
    return values.to_numpy(dtype=np.float64, na_value=np.nan)


def person_weights(household: pd.DataFrame, person: pd.DataFrame) -> np.ndarray:
    """Each person's household weight, refusing an unusable weight or ID."""

    ids = household["household_id"]
    if ids.isna().any() or ids.duplicated().any():
        raise LineageReviewError("A household ID is missing or repeats.")
    weights = pd.Series(_numbers(household, "household_weight"), index=ids.to_numpy())
    if not np.isfinite(weights.to_numpy()).all() or (weights.to_numpy() < 0).any():
        raise LineageReviewError("A household weight is missing, infinite or negative.")
    mapped = person["person_household_id"].map(weights).to_numpy(dtype=np.float64)
    if np.isnan(mapped).any():
        raise LineageReviewError("A person's household has no weight.")
    return mapped


def support_roles(person: pd.DataFrame) -> dict[str, Any]:
    """Each person's support role, where the H5 marks its PUF-support rows.

    The role is resolved as the build resolves it
    (``support_provenance.support_role_series``): a native record is ``asec``
    and every donor-detail copy ``puf_tax_detail``. Without the metadata, or
    when it is refused, the figures are build-wide only.
    """

    from microcosm.build.us_runtime.support_provenance import (
        has_support_role_metadata,
        support_role_series,
    )

    if not has_support_role_metadata(person, entity="person"):
        return {"available": False, "why": "The H5 has no support-role columns."}
    try:
        roles = support_role_series(person, entity="person").to_numpy(dtype=object)
    except ValueError:
        # The resolver's message can quote stored values, so it is not passed on.
        return {
            "available": False,
            "why": "The H5's support-role metadata is incomplete or inconsistent.",
        }
    primary = None
    if _SUPPORT_CLONE_INDEX in person:
        primary = (
            person[_SUPPORT_CLONE_INDEX].to_numpy(dtype=np.float64)
            == _PRIMARY_PUF_CLONE
        )
    return {"available": True, "roles": roles, "primary_puf": primary}


# -- the figures -----------------------------------------------------------


def _relative(value: float, reference: float) -> float | None:
    return None if not reference else value / reference - 1.0


def ssi_aged_band(folder: Mapping[str, Any]) -> dict[str, Any]:
    """The aged SSI band of the manifests' ``ssi_take_up_delivery`` gate."""

    sources = (
        (RELEASE_MANIFEST, folder["release_manifest"].get(SSI_GATE)),
        (BUILD_MANIFEST, (folder["build_manifest"].get("gates") or {}).get(SSI_GATE)),
    )
    for source, gate in sources:
        if not isinstance(gate, Mapping):
            continue
        details = (
            gate.get("details") if isinstance(gate.get("details"), Mapping) else {}
        )
        for treatment in ("enforced_bands", "fenced_bands"):
            for band in details.get(treatment) or ():
                if isinstance(band, Mapping) and band.get("age_band") == SSI_AGED_BAND:
                    recipients = float(band["selected_recipient_weight"])
                    target = float(band["target"])
                    return {
                        "available": True,
                        "source": f"{source}, {SSI_GATE}, band {SSI_AGED_BAND}",
                        "band_is": treatment.removesuffix("_bands"),
                        "gate_passed": gate.get("passed"),
                        "recipients_aged_65_and_over": recipients,
                        "ssa_count": target,
                        "relative_difference": _relative(recipients, target),
                    }
    return {
        "available": False,
        "why": f"No manifest carries a {SSI_AGED_BAND} band under {SSI_GATE}.",
    }


def _tax_unit_frame(person: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    """One row per tax unit: its weight and its members' two summed columns."""

    frame = pd.DataFrame(
        {
            "tax_unit": person["person_tax_unit_id"].to_numpy(),
            "household": person["person_household_id"].to_numpy(),
            "weight": weights,
            "miscellaneous_income": _numbers(person, "miscellaneous_income"),
            "tip_income": _numbers(person, "tip_income"),
        }
    )
    if frame["tax_unit"].isna().any():
        raise LineageReviewError("A person has no tax unit ID.")
    if np.isnan(frame[["miscellaneous_income", "tip_income"]].to_numpy()).any():
        raise LineageReviewError(
            "miscellaneous_income or tip_income has a missing value."
        )
    grouped = frame.groupby("tax_unit", sort=False)
    if (grouped["household"].nunique() > 1).any():
        raise LineageReviewError("A tax unit spans more than one household.")
    return pd.DataFrame(
        {
            "weight": grouped["weight"].first(),
            "miscellaneous_income": grouped["miscellaneous_income"].sum(),
            "tip_income": grouped["tip_income"].sum(),
        }
    )


def miscellaneous_income_loss_side(
    tax_units: pd.DataFrame, references: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Tax units whose ``miscellaneous_income`` nets a loss, and the column."""

    weight = tax_units["weight"].to_numpy()
    amount = tax_units["miscellaneous_income"].to_numpy()
    loss = amount < 0
    gain = amount > 0
    figures: dict[str, Any] = {
        "weighted_tax_units_with_a_net_loss": float(weight[loss].sum()),
        "tax_unit_records_with_a_net_loss": int(loss.sum()),
        "weighted_tax_units_with_net_income": float(weight[gain].sum()),
        "weighted_loss_total": float((weight * amount)[loss].sum()),
        "weighted_income_total": float((weight * amount)[gain].sum()),
        "weighted_net_total": float((weight * amount).sum()),
    }
    if references is not None:
        soi = references["soi_other_income_loss_returns"]
        figures["soi_loss_returns"] = soi["value"]
        figures["soi_tax_year"] = soi["tax_year"]
        figures["times_soi_loss_returns"] = (
            figures["weighted_tax_units_with_a_net_loss"] / soi["value"]
            if soi["value"]
            else None
        )
    return figures


def _tips_targets(diagnostics: Any) -> list[dict[str, Any]]:
    targets = diagnostics.get("targets") if isinstance(diagnostics, Mapping) else None
    found = []
    for target in targets or ():
        if not isinstance(target, Mapping):
            continue
        name = str(target.get("name"))
        if _TIPS_TARGET_MARK in name:
            found.append(
                {
                    "name": name,
                    "target": target.get("target"),
                    "final_estimate": target.get("final_estimate"),
                    "relative_error": target.get("relative_error"),
                }
            )
    return found


#: The band the calibration diagnostics summarise their own fit by
#: (``fraction_within_10pct``).
_DIAGNOSTICS_BAND = 0.10


def _within_the_diagnostics_band(target: Mapping[str, Any]) -> bool:
    error = target.get("relative_error")
    return isinstance(error, int | float) and abs(error) <= _DIAGNOSTICS_BAND


def tip_return_count(
    tax_units: pd.DataFrame,
    references: Mapping[str, Any] | None,
    diagnostics: Any,
) -> dict[str, Any]:
    """Tax units that carry tips, and the diagnostics' Form W-2 tips targets."""

    weight = tax_units["weight"].to_numpy()
    amount = tax_units["tip_income"].to_numpy()
    carriers = amount > 0
    targets = _tips_targets(diagnostics)
    amounts = [target for target in targets if ".amount" in target["name"]]
    figures: dict[str, Any] = {
        "weighted_tax_units_with_tips": float(weight[carriers].sum()),
        "tax_unit_records_with_tips": int(carriers.sum()),
        "weighted_tip_income_total": float((weight * amount).sum()),
        "calibration_targets": targets,
        "amount_target": amounts[0] if len(amounts) == 1 else None,
    }
    if references is not None:
        soi = references["soi_w2_tip_returns"]
        figures["soi_tip_returns"] = soi["value"]
        figures["soi_tax_year"] = soi["tax_year"]
        figures["relative_difference"] = _relative(
            figures["weighted_tax_units_with_tips"], soi["value"]
        )
    return figures


def dataset_selection(folder: Mapping[str, Any], households: int) -> dict[str, Any]:
    """Whether the manifests record a sparse or a dense default dataset."""

    dataset = folder["build_manifest"].get("dataset")
    sources = (
        (RELEASE_MANIFEST, folder["release_manifest"].get("default_dataset")),
        (
            BUILD_MANIFEST,
            dataset.get("default") if isinstance(dataset, Mapping) else None,
        ),
    )
    for source, record in sources:
        if isinstance(record, Mapping) and "sparse" in record:
            return {
                "available": True,
                "source": source,
                "sparse": bool(record["sparse"]),
                "method": record.get("method"),
                "candidate_households": record.get("n_candidate_households"),
                "exported_households": record.get("n_exported_households"),
                "h5_households": households,
            }
    return {
        "available": False,
        "why": "No manifest records whether the default dataset is sparse.",
        "h5_households": households,
    }


def _social_security_group(
    weights: np.ndarray,
    aged: np.ndarray,
    reported: np.ndarray,
    modelled: np.ndarray,
    rows: np.ndarray,
) -> dict[str, Any]:
    aged_weight = float(weights[rows & aged].sum())

    def share(mask: np.ndarray) -> float | None:
        return (
            float(weights[rows & aged & mask].sum()) / aged_weight
            if aged_weight
            else None
        )

    erased = rows & reported & ~modelled
    return {
        "person_records": int(rows.sum()),
        "weighted_people_aged_65_and_over": aged_weight,
        "share_aged_65_and_over_with_modelled_receipt": share(modelled),
        "share_aged_65_and_over_with_cps_reported_receipt": share(reported),
        "cps_reporters": {
            "records": int((rows & reported).sum()),
            "weighted": float(weights[rows & reported].sum()),
        },
        "erased_reporters": {
            "records": int(erased.sum()),
            "weighted": float(weights[erased].sum()),
        },
    }


def social_security(person: pd.DataFrame, weights: np.ndarray) -> dict[str, Any]:
    """microcosm#1186's measure and the erased CPS reporters, by support role.

    A person reports Social Security on the CPS when ``SS_VAL > 0`` and
    receives it in the model when any of the four engine components is
    positive. A reporter with no positive component is erased, the
    microcosm#1178 symptom. A missing ``SS_VAL`` is no report and a missing
    component counts as zero. These are the definitions of the per-record
    check of microcosm#2111.
    """

    components = np.column_stack(
        [
            np.nan_to_num(_numbers(person, c), nan=0.0)
            for c in SOCIAL_SECURITY_COMPONENTS
        ]
    )
    modelled = (components > 0).any(axis=1)
    reported = np.nan_to_num(_numbers(person, _REPORTED), nan=0.0) > 0
    age = _numbers(person, "age")
    if np.isnan(age).any():
        raise LineageReviewError("A person's age is missing.")
    aged = age >= _AGED_MINIMUM
    everyone = np.ones(len(person), dtype=bool)
    figures: dict[str, Any] = {
        "build_wide": _social_security_group(
            weights, aged, reported, modelled, everyone
        )
    }
    roles = support_roles(person)
    figures["support_roles_marked"] = roles["available"]
    if not roles["available"]:
        figures["support_roles_note"] = roles["why"]
        return figures
    figures["by_support_role"] = {
        role: _social_security_group(
            weights, aged, reported, modelled, roles["roles"] == role
        )
        for role in (_ASEC_ROLE, _PUF_ROLE)
    }
    if roles["primary_puf"] is not None:
        figures["primary_puf_copies"] = _social_security_group(
            weights, aged, reported, modelled, roles["primary_puf"]
        )
    return figures


def review_figures(
    folder: Mapping[str, Any],
    household: pd.DataFrame,
    person: pd.DataFrame,
    references: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The figures of the five limitations, keyed by limitation ID."""

    weights = person_weights(household, person)
    tax_units = _tax_unit_frame(person, weights)
    return {
        "rows": {
            "households": int(len(household)),
            "people": int(len(person)),
            "tax_units": int(len(tax_units)),
            "household_weight_total": float(
                _numbers(household, "household_weight").sum()
            ),
        },
        "limitations": {
            "ssi_aged_band_collapse_inherited": ssi_aged_band(folder),
            "miscellaneous_income_loss_side_donor_defect": (
                miscellaneous_income_loss_side(tax_units, references)
            ),
            "tips_return_count_carrier_deficit_inherited": tip_return_count(
                tax_units, references, folder["diagnostics"]
            ),
            "donor_sparse_selection_training_set": dataset_selection(
                folder, int(len(household))
            ),
            "social_security_cps_reporters_erased_inherited": social_security(
                person, weights
            ),
        },
    }


# -- the wording -----------------------------------------------------------


def _count(value: float) -> str:
    return f"{round(value):,}"


def _millions(value: float) -> str:
    return f"{value / 1e6:.2f}M"


def _billions(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value) / 1e9:.2f}B"


def _percent(value: float | None) -> str:
    return "not read" if value is None else f"{value * 100:+.1f}%"


def _share(value: float | None) -> str:
    return "not read" if value is None else f"{value * 100:.1f}%"


def draft_reasons(
    limitations: Mapping[str, Mapping[str, Any]],
) -> dict[str, str | None]:
    """A draft of each limitation's reason, were it ruled to hold.

    The miscellaneous-income and tip-return drafts keep the wording of the
    entry of the national built at 12693b9db. The other three have no
    earlier entry to follow. A draft is ``None`` when a figure it needs was
    not read. Each is for the reviewer to edit: a release publishes the
    reason as its own text.
    """

    drafts: dict[str, str | None] = dict.fromkeys(LIMITATIONS)

    ssi = limitations["ssi_aged_band_collapse_inherited"]
    if ssi.get("available"):
        drafts["ssi_aged_band_collapse_inherited"] = (
            "The donor's aged SSI band falls short of SSA's count "
            f"(microcosm#507): {_count(ssi['recipients_aged_65_and_over'])} "
            "weighted recipients aged 65 and over against "
            f"{_count(ssi['ssa_count'])} "
            f"({_percent(ssi['relative_difference'])}). Donor rows enter this "
            "artifact as they are."
        )

    misc = limitations["miscellaneous_income_loss_side_donor_defect"]
    if misc.get("times_soi_loss_returns") is not None:
        drafts["miscellaneous_income_loss_side_donor_defect"] = (
            "The donor's miscellaneous_income loss side remains distorted "
            "(microcosm#393, open): "
            f"{_millions(misc['weighted_tax_units_with_a_net_loss'])} weighted "
            "tax units carry a net loss, "
            f"{misc['times_soi_loss_returns']:.1f} times SOI's "
            f"{_count(misc['soi_loss_returns'])} TY{misc['soi_tax_year']} loss "
            "returns before aging, and the column nets "
            f"{_billions(misc['weighted_net_total'])}. The QRF transfer "
            "replicates the donor distribution onto the ACS spine."
        )

    tips = limitations["tips_return_count_carrier_deficit_inherited"]
    if tips.get("relative_difference") is not None:
        amount = tips.get("amount_target")
        if amount is None:
            amount_clause = ""
        else:
            figures = (
                f"({_billions(amount['final_estimate'])} against "
                f"{_billions(amount['target'])})"
            )
            amount_clause = (
                f", while the tips amount is calibrated {figures}"
                if _within_the_diagnostics_band(amount)
                else f", and the tips amount misses its target {figures}"
            )
        drafts["tips_return_count_carrier_deficit_inherited"] = (
            "The donor under-carries tip-return counts: "
            f"{_millions(tips['weighted_tax_units_with_tips'])} weighted tax "
            "units carry tips against SOI's "
            f"{_millions(tips['soi_tip_returns'])} Form W-2 Box 7 returns "
            f"({_percent(tips['relative_difference'])}){amount_clause}. Donor "
            "rows keep their tips, but pooling and calibration change their "
            "weights. ACS tips come from the SIPP in a step of their own "
            "(microcosm#1720), so this count doesn't describe the whole file."
        )

    selection = limitations["donor_sparse_selection_training_set"]
    if selection.get("available") and selection.get("exported_households") is not None:
        candidates = selection.get("candidate_households")
        of_candidates = (
            "" if candidates is None else f" of {_count(candidates)} candidate"
        )
        drafts["donor_sparse_selection_training_set"] = (
            "The QRF transfer donor is a sparse selection: "
            f"{_count(selection['exported_households'])}{of_candidates} "
            "households rather than a dense full-row donor. The conditioning "
            "set is thinner; per-fit donor row counts are recorded in the "
            "staging provenance."
        )

    security = limitations["social_security_cps_reporters_erased_inherited"]
    group = (security.get("by_support_role") or {}).get(_PUF_ROLE)
    where = "PUF-support " if group else ""
    group = group or security["build_wide"]
    drafts["social_security_cps_reporters_erased_inherited"] = (
        "The donor carries the microcosm#1178 erasure of CPS-reported Social "
        f"Security: {_count(group['erased_reporters']['records'])} of its "
        f"{_count(group['cps_reporters']['records'])} {where}CPS reporters have "
        "no Social Security component, and "
        f"{_share(group['share_aged_65_and_over_with_modelled_receipt'])} of "
        f"its weighted {where}people aged 65 and over receive it against "
        f"{_share(group['share_aged_65_and_over_with_cps_reported_receipt'])} "
        "CPS-reported. Donor rows enter this artifact as they are, and the "
        "ACS transfer learns the Social Security components from those donor "
        "rows."
    )
    return drafts


#: The indentation of an entry in ``REVIEWED_DONOR_LINEAGES``.
_ENTRY_INDENT = " " * 8
_ENTRY_TEXT_WIDTH = 60


def _string_pieces(text: str) -> list[str]:
    """``text`` cut at spaces into pieces a source line holds."""

    pieces: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = word if not current else f"{current} {word}"
        if current and len(candidate) + 1 > _ENTRY_TEXT_WIDTH:
            pieces.append(current + " ")
            current = word
        else:
            current = candidate
    pieces.append(current)
    return pieces


def register_entry_source(build: str, reasons: Mapping[str, str]) -> str:
    """The donor's ``REVIEWED_DONOR_LINEAGES`` entry as Python source."""

    inner = _ENTRY_INDENT + " " * 4
    if not reasons:
        return f"{_ENTRY_INDENT}{json.dumps(build)}: MappingProxyType({{}}),"
    lines = [f"{_ENTRY_INDENT}{json.dumps(build)}: MappingProxyType(", f"{inner}{{"]
    for limitation in LIMITATIONS:
        if limitation not in reasons:
            continue
        lines.append(f"{inner}    {json.dumps(limitation)}: (")
        lines += [
            f"{inner}        {json.dumps(piece)}"
            for piece in _string_pieces(reasons[limitation])
        ]
        lines.append(f"{inner}    ),")
    lines += [f"{inner}}}", f"{_ENTRY_INDENT}),"]
    return "\n".join(lines)


# -- the report ------------------------------------------------------------


def _social_security_lines(figures: Mapping[str, Any]) -> list[str]:
    def line(label: str, group: Mapping[str, Any]) -> str:
        reporters = group["cps_reporters"]["records"]
        erased = group["erased_reporters"]["records"]
        return (
            f"   {label}: of weighted people aged 65 and over, "
            f"{_share(group['share_aged_65_and_over_with_modelled_receipt'])} "
            "receive Social Security in the model and "
            f"{_share(group['share_aged_65_and_over_with_cps_reported_receipt'])} "
            f"reported it on the CPS; {_count(erased)} of {_count(reporters)} "
            "CPS reporters have no Social Security component"
        )

    lines = [line("Build-wide", figures["build_wide"])]
    if not figures["support_roles_marked"]:
        lines.append(f"   By support role: not read. {figures['support_roles_note']}")
        return lines
    by_role = figures["by_support_role"]
    lines.append(line("Native records (asec)", by_role[_ASEC_ROLE]))
    lines.append(line("PUF-support records (puf_tax_detail)", by_role[_PUF_ROLE]))
    if "primary_puf_copies" in figures:
        lines.append(
            line("Primary PUF copies (support clone 1)", figures["primary_puf_copies"])
        )
    return lines


def render(report: Mapping[str, Any]) -> str:
    """The report as text for a person to read."""

    donor = report["donor"]
    rows = report["rows"]
    limitations = report["limitations"]
    lines = [
        "National donor lineage review (microcosm#1661)",
        f"Donor: {donor['release']} / {donor['build']}",
        f"H5: {Path(donor['h5']['path']).name}, sha256 {donor['h5']['sha256']}, "
        f"{_count(rows['households'])} households, {_count(rows['people'])} people, "
        f"{_count(rows['tax_units'])} tax units",
    ]
    feed = report["feed"]
    if feed is None:
        lines.append("Feed: none given, so SOI's two counts are not read.")
    else:
        pinned = (
            "the checkout's pin"
            if feed["is_the_pinned_feed"]
            else "not the checkout's pin"
        )
        lines.append(f"Feed: sha256 {feed['sha256']} ({pinned})")

    def heading(number: int, limitation: str) -> None:
        lines.extend(["", f"{number}. {limitation}", f"   Test: {TESTS[limitation]}"])

    heading(1, LIMITATIONS[0])
    ssi = limitations[LIMITATIONS[0]]
    if ssi["available"]:
        lines.append(
            f"   {_count(ssi['recipients_aged_65_and_over'])} weighted SSI "
            f"recipients aged 65 and over against SSA's {_count(ssi['ssa_count'])} "
            f"({_percent(ssi['relative_difference'])}); the band is "
            f"{ssi['band_is']} ({ssi['source']})"
        )
    else:
        lines.append(f"   Not read. {ssi['why']}")

    heading(2, LIMITATIONS[1])
    misc = limitations[LIMITATIONS[1]]
    lines.append(
        f"   {_count(misc['weighted_tax_units_with_a_net_loss'])} weighted tax "
        "units carry a net loss "
        f"({_count(misc['tax_unit_records_with_a_net_loss'])} tax-unit records)"
    )
    if "soi_loss_returns" in misc:
        lines.append(
            f"   SOI Table 1.4, tax year {misc['soi_tax_year']}: "
            f"{_count(misc['soi_loss_returns'])} returns with an other-income "
            f"net loss, so the build has {misc['times_soi_loss_returns']:.1f} "
            "times as many"
        )
    lines.append(
        f"   Losses {_billions(misc['weighted_loss_total'])}, income "
        f"{_billions(misc['weighted_income_total'])}, net "
        f"{_billions(misc['weighted_net_total'])}"
    )

    heading(3, LIMITATIONS[2])
    tips = limitations[LIMITATIONS[2]]
    lines.append(
        f"   {_count(tips['weighted_tax_units_with_tips'])} weighted tax units "
        f"carry tips ({_count(tips['tax_unit_records_with_tips'])} tax-unit records)"
    )
    if "soi_tip_returns" in tips:
        lines.append(
            f"   SOI Form W-2 Box 7, tax year {tips['soi_tax_year']}: "
            f"{_count(tips['soi_tip_returns'])} returns "
            f"({_percent(tips['relative_difference'])})"
        )
    if not tips["calibration_targets"]:
        lines.append("   The calibration diagnostics hold no Form W-2 tips target.")
    for target in tips["calibration_targets"]:
        lines.append(
            f"   Target {target['name']}: estimate {target['final_estimate']:,.0f} "
            f"against {target['target']:,.0f} "
            f"({target['relative_error'] * 100:+.2f}%)"
        )

    heading(4, LIMITATIONS[3])
    selection = limitations[LIMITATIONS[3]]
    if selection["available"]:
        lines.append(
            f"   sparse: {selection['sparse']} (method {selection['method']}); "
            f"{selection['candidate_households']:,} candidate and "
            f"{selection['exported_households']:,} exported households; the H5 "
            f"has {_count(selection['h5_households'])} ({selection['source']})"
        )
    else:
        lines.append(f"   Not read. {selection['why']}")

    heading(5, LIMITATIONS[4])
    lines += _social_security_lines(limitations[LIMITATIONS[4]])
    lines.append(
        "   This is microcosm#1186's measure and microcosm#1178's count. It "
        "does not test whether each PUF copy's components cover the reported "
        "amount: that is tools/check_us_donor_social_security.py "
        "(microcosm#2111), whose pass the register asks for."
    )

    rulings = report["rulings"]
    if rulings is None:
        lines += [
            "",
            "No ruling was given. Run again with one --holds for each limitation "
            "ruled to hold (or --holds none) to print the register entry.",
        ]
        return "\n".join(lines)
    lines += [
        "",
        "REVIEWED_DONOR_LINEAGES entry (tools/build_us_acs_local_release.py), "
        f"with {len(rulings['holds'])} limitation(s) ruled to hold:",
        "",
        report["register_entry"],
        "",
    ]
    if rulings["add_to_donors_without_social_security_erasure"]:
        lines.append(
            f'Add "{donor["build"]}" to DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE as '
            "well, once tools/check_us_donor_social_security.py has passed on its "
            "H5: the erasure is ruled absent."
        )
    else:
        lines.append(
            "Leave the build out of DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE: the "
            "erasure is ruled to hold."
        )
    return "\n".join(lines)


def _holds(values: Sequence[str] | None) -> list[str] | None:
    if values is None:
        return None
    named = [value for value in values if value != "none"]
    if len(named) != len(values) and named:
        raise LineageReviewError("--holds none cannot be combined with a limitation.")
    unknown = sorted(set(named) - set(LIMITATIONS))
    if unknown:
        raise LineageReviewError(
            f"--holds names no inherited limitation: {unknown}. They are "
            f"{', '.join(LIMITATIONS)}."
        )
    return [limitation for limitation in LIMITATIONS if limitation in named]


def build_report(
    release_dir: Path,
    *,
    h5: Path | None = None,
    feed: Path | None = None,
    feed_sha256: str | None = None,
    soi_tax_year: int | None = None,
    holds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read the build folder and return the review's report."""

    ruled = _holds(holds)
    folder = read_build_folder(release_dir, h5)
    references = None
    if feed is not None:
        references = read_feed_references(
            feed,
            expected_sha256=feed_sha256 or pinned_feed_sha256(),
            soi_tax_year=soi_tax_year,
        )
    household, person = read_donor_tables(folder["h5_path"])
    figures = review_figures(folder, household, person, references)
    drafts = draft_reasons(figures["limitations"])
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL,
        "donor": {
            "release": folder["release"],
            "build": folder["build"],
            "code_commit": folder["code_commit"],
            "h5": {
                "path": str(folder["h5_path"]),
                "sha256": folder["h5_sha256"],
                "size_bytes": folder["h5_size_bytes"],
            },
            "diagnostics": {
                "sha256": folder["diagnostics_sha256"],
                "recorded_by_the_release_manifest": bool(folder["release_manifest"]),
            },
        },
        "feed": references,
        "rows": figures["rows"],
        "limitations": figures["limitations"],
        "rulings": None,
        "register_entry": None,
    }
    if ruled is not None:
        missing = [limitation for limitation in ruled if drafts[limitation] is None]
        if missing:
            raise LineageReviewError(
                f"No reason can be drafted for {missing}: a figure it needs was "
                "not read. Pass --feed for SOI's counts."
            )
        reasons = {limitation: str(drafts[limitation]) for limitation in ruled}
        report["rulings"] = {
            "holds": ruled,
            "draft_reasons": reasons,
            "add_to_donors_without_social_security_erasure": (
                "social_security_cps_reporters_erased_inherited" not in ruled
            ),
        }
        report["register_entry"] = register_entry_source(folder["build"], reasons)
    return report


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Print the figures a US national donor's lineage review is judged "
            "on (microcosm#1661). Rules on nothing."
        )
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        required=True,
        help=(
            "The national build's folder: release_manifest.json or "
            "build_manifest.json, calibration_diagnostics.json and, unless "
            "--h5 names it elsewhere, the H5."
        ),
    )
    parser.add_argument(
        "--h5",
        type=Path,
        help=(
            "The build's H5, when it is not in --release-dir: a certified build "
            "not yet published keeps it in its artifact root. Its SHA-256 must "
            "be the one the manifests record."
        ),
    )
    parser.add_argument(
        "--feed",
        type=Path,
        help=(
            "The Chronicle consumer facts file, for SOI's two counts. Its bytes "
            "must be the feed the checkout pins, or --feed-sha256."
        ),
    )
    parser.add_argument(
        "--feed-sha256", help="The digest of --feed, when it is not the pinned feed."
    )
    parser.add_argument(
        "--soi-tax-year",
        type=int,
        help="Table 1.4's tax year. Defaults to the feed's latest.",
    )
    parser.add_argument(
        "--holds",
        action="append",
        metavar="LIMITATION",
        help=(
            "A limitation ruled to hold; repeat for each, or pass 'none'. With "
            "it the command prints the donor's REVIEWED_DONOR_LINEAGES entry."
        ),
    )
    parser.add_argument("--out", type=Path, help="Write the report as JSON here.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report = build_report(
            args.release_dir,
            h5=args.h5,
            feed=args.feed,
            feed_sha256=args.feed_sha256,
            soi_tax_year=args.soi_tax_year,
            holds=args.holds,
        )
    except LineageReviewError as refusal:
        print(f"Refused: {refusal}", file=sys.stderr)
        return 2
    if args.out is not None:
        args.out.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
