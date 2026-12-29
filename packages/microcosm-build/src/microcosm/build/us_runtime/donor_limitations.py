"""The five limitations a US local-area build inherits from its national donor.

The ACS local release (``tools/build_us_acs_local_release.py``) transfers
columns from a national donor build. Five limitations of that donor ride into
the release: the aged SSI take-up band (microcosm#507), the
``miscellaneous_income`` loss side (microcosm#393), the tip-return count, a
sparse donor selection, and the microcosm#1178 erasure of CPS-reported Social
Security. A person used to rule on each by hand for every new donor
(microcosm#1661). This module measures them instead (tracker task 3.1 · 8):

- :func:`read_donor_build` reads the donor a staging summary names: its H5,
  verified against the digest staging recorded, and the release manifest,
  build manifest and calibration diagnostics beside it.
- :func:`soi_reference_counts` reads SOI's two counts from the Chronicle feed.
- :func:`donor_limitation_figures` computes each limitation's figures.
- The five checks grade the figures against the thresholds of
  ``us/checks.json``. Each check's entry is ``diagnostic``, so it never stops a
  build: a limitation whose check does not pass stays in the release's
  register, with :func:`donor_limitation_reason` as its reason. A figure that
  could not be measured reaches its check as the reason it was not, and the
  check records ``evidence_absent`` with that reason.

Every figure is a count of records, a weighted count or total, or a share,
over the whole build, a support role or the primary PUF copies, or a figure
the donor's manifests and calibration diagnostics record. No record ID and no
row's value is read out.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gate_battery import EvidenceAbsent
from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.social_security_erasure_check import (
    US_SOCIAL_SECURITY_COMPONENTS,
)
from microcosm.build.us_runtime.ssi_take_up import (
    US_SSI_TAKE_UP_BAND_DELIVERY_RELATIVE_TOLERANCE,
)
from microcosm.build.us_runtime.support_provenance import (
    support_role_metadata_columns,
)

__all__ = [
    "DONOR_LIMITATION_ENTRIES",
    "DONOR_LIMITATION_EVIDENCE",
    "NOT_MEASURED",
    "DonorBuild",
    "DonorLimitationFigures",
    "DonorReadError",
    "SOIReferenceCounts",
    "donor_aged_ssi_check",
    "donor_dense_selection_check",
    "donor_limitation_figures",
    "donor_limitation_reason",
    "donor_miscellaneous_loss_check",
    "donor_social_security_check",
    "donor_tip_returns_check",
    "read_donor_build",
    "soi_reference_counts",
]

#: Each inherited limitation's register ID, mapped to the ID of the ``local``
#: part's entry that measures it, in the order the register lists them.
DONOR_LIMITATION_ENTRIES: Mapping[str, str] = MappingProxyType(
    {
        "ssi_aged_band_collapse_inherited": "us_local_donor_aged_ssi",
        "miscellaneous_income_loss_side_donor_defect": (
            "us_local_donor_miscellaneous_loss"
        ),
        "tips_return_count_carrier_deficit_inherited": "us_local_donor_tip_returns",
        "donor_sparse_selection_training_set": "us_local_donor_sparse_selection",
        "social_security_cps_reporters_erased_inherited": (
            "us_local_donor_social_security"
        ),
    }
)

_AGED_SSI = "donor_aged_ssi_band"
_MISCELLANEOUS_LOSS = "donor_miscellaneous_loss"
_TIP_RETURNS = "donor_tip_returns"
_DATASET_SELECTION = "donor_dataset_selection"
_SOCIAL_SECURITY = "donor_social_security"

#: Each entry's ID, mapped to the name of the figures it grades: the artifact
#: materialize hands its stage.
DONOR_LIMITATION_EVIDENCE: Mapping[str, str] = MappingProxyType(
    {
        "us_local_donor_aged_ssi": _AGED_SSI,
        "us_local_donor_miscellaneous_loss": _MISCELLANEOUS_LOSS,
        "us_local_donor_tip_returns": _TIP_RETURNS,
        "us_local_donor_sparse_selection": _DATASET_SELECTION,
        "us_local_donor_social_security": _SOCIAL_SECURITY,
    }
)

RELEASE_MANIFEST = "release_manifest.json"
BUILD_MANIFEST = "build_manifest.json"
CALIBRATION_DIAGNOSTICS = "calibration_diagnostics.json"

_SSI_GATE = "ssi_take_up_delivery"
_SSI_AGED_BAND = "65_plus"

_TABLE_1_4 = re.compile(r"irs_soi\.ty(\d{4})\.table_1_4")
_W2_TIPS = re.compile(r"irs_soi\.ty(\d{4})\.form_w2_social_security_tips")
_LOSS_RETURNS_MEASURE = "other_income_net_loss_returns"
_ALL_RETURNS_ROW = "all"
_TIP_RETURNS_MEASURE = "return_count"
_TIP_RETURNS_ROW = "box_7_social_security_tips"
#: A calibration target on the Form W-2 tips table carries this in its name.
_TIPS_TARGET_MARK = "form_w2_social_security_tips"
#: The band the calibration diagnostics summarise their own fit by
#: (``fraction_within_10pct``).
_DIAGNOSTICS_BAND = 0.10

_SOCIAL_SECURITY_COMPONENTS = US_SOCIAL_SECURITY_COMPONENTS
_REPORTED = "SS_VAL"
_AGED_MINIMUM = 65
_ASEC_ROLE = "asec"
_PUF_ROLE = "puf_tax_detail"
_PRIMARY_PUF_CLONE = 1
_SUPPORT_CLONE_INDEX = "person_support_clone_index"

#: The key of the artifact materialize hands a stage whose figures were not
#: measured: why they were not.
NOT_MEASURED = "not_measured"
#: Rows read at a time from a table-format H5 table: pandas reads every column
#: of the rows it selects, so a whole national person table would be held at
#: once.
_TABLE_READ_ROWS = 100_000

_HOUSEHOLD_COLUMNS = ("household_id", "household_weight")
_PERSON_COLUMNS = (
    "person_household_id",
    "person_tax_unit_id",
    "age",
    _REPORTED,
    *_SOCIAL_SECURITY_COMPONENTS,
    "miscellaneous_income",
    "tip_income",
    # Every column support-role resolution reads, from the module that owns
    # support provenance.
    *support_role_metadata_columns("person"),
)


class DonorReadError(Exception):
    """The donor a staging names is present but cannot be read as recorded
    (its bytes are not the recorded digest, or a file beside it is
    unreadable), or one of its values cannot give a figure (a missing value, a
    repeated household ID). :func:`read_donor_build` raises the first kind;
    :func:`donor_limitation_figures` turns the second into an unmeasured
    figure. The message names files and columns by name and quotes no stored
    value."""


# -- reading the donor -----------------------------------------------------


@dataclass(frozen=True)
class DonorBuild:
    """The donor's tables and records, as far as they are on this machine.

    ``household`` and ``person`` hold the columns the figures read (the four
    Social Security amounts under their build names), or ``None`` when the H5
    is not here. A manifest or the diagnostics is ``None`` when it is not
    here. ``not_read`` says why, by part: ``h5``, ``manifest``,
    ``build_manifest`` or ``diagnostics``.
    """

    h5_sha256: str | None
    household: pd.DataFrame | None
    person: pd.DataFrame | None
    release_manifest: Mapping[str, Any] | None
    build_manifest: Mapping[str, Any] | None
    diagnostics: Mapping[str, Any] | None
    not_read: Mapping[str, str] = field(default_factory=dict)


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json_object(path: Path, *, what: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DonorReadError(
            f"Cannot read the donor's {what} {path.name}: {type(error).__name__}."
        ) from None
    if not isinstance(value, Mapping):
        raise DonorReadError(f"The donor's {what} {path.name} is not a JSON object.")
    return value


def _stored_columns(store: pd.HDFStore, key: str) -> list[str]:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    storer = store.get_storer(key)
    if storer.is_table:
        return [str(column) for column in storer.attrs.non_index_axes[0][1]]
    return [str(column) for column in FixedFrameTableReader(store, key).columns]


def _read_table(
    store: pd.HDFStore, key: str, wanted: Sequence[str]
) -> pd.DataFrame | None:
    """The ``wanted`` columns the table stores, under their build names.

    A release file stores the four Social Security amounts under their
    ``_reported`` names; a donor written before that stores the build names.
    Either is read. ``None`` when the H5 has no such table.
    """

    from microcosm.build.fixed_frame_tables import FixedFrameTableReader
    from microcosm.data.us_stored_names import build_columns

    if f"/{key}" not in store.keys():
        return None
    stored = _stored_columns(store, key)
    names = [str(name) for name in build_columns(stored)]
    stored_of = dict(zip(names, stored, strict=True))
    present = [column for column in wanted if column in stored_of]
    columns = [stored_of[column] for column in present]
    if store.get_storer(key).is_table:
        chunks = list(store.select(key, columns=columns, chunksize=_TABLE_READ_ROWS))
        table = (
            pd.concat(chunks, ignore_index=True)
            if chunks
            else store.select(key, columns=columns)
        )
    else:
        table = pd.DataFrame(FixedFrameTableReader(store, key).read_columns(columns))
    table = table.reset_index(drop=True)
    table.columns = present
    return table


def _read_h5(path: Path, recorded: str, *, consumer: str):
    from microcosm.build.us_runtime.h5_io import (
        H5RefusalError,
        assert_h5_unchanged,
        refuse_denied_pool_h5,
    )

    try:
        found = refuse_denied_pool_h5(path, consumer=consumer)
    except H5RefusalError as error:
        raise DonorReadError(str(error)) from None
    if found != recorded:
        raise DonorReadError(
            f"The donor H5 {path.name} has sha256 {found}; the staging summary "
            f"records {recorded}."
        )
    try:
        with pd.HDFStore(path, mode="r") as store:
            household = _read_table(store, "household", _HOUSEHOLD_COLUMNS)
            person = _read_table(store, "person", _PERSON_COLUMNS)
    except DonorReadError:
        raise
    except Exception as error:  # noqa: BLE001 - any unreadable H5 is refused
        raise DonorReadError(
            f"Cannot read the donor H5 {path.name}: {type(error).__name__}."
        ) from None
    try:
        assert_h5_unchanged(path, found, consumer=consumer)
    except H5RefusalError as error:
        raise DonorReadError(str(error)) from None
    return found, household, person


def _microdata_sha256(release: Mapping[str, Any], *, name: str) -> object:
    artifacts = release.get("artifacts")
    microdata = [
        entry
        for entry in (artifacts.values() if isinstance(artifacts, Mapping) else ())
        if isinstance(entry, Mapping) and entry.get("kind") == "microdata"
    ]
    if len(microdata) != 1:
        raise DonorReadError(
            f"The donor's {name} lists {len(microdata)} microdata artifacts; a "
            "donor has exactly one."
        )
    return microdata[0].get("sha256")


def _given(path: Path | None, *, what: str) -> Path | None:
    """A donor file given in place of the recorded one: it must be there."""

    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        raise DonorReadError(f"The donor {what} given, {path.name}, is not a file.")
    return path


def read_donor_build(
    base: Mapping[str, Any] | None,
    *,
    consumer: str,
    h5: Path | None = None,
    release_manifest: Path | None = None,
    build_manifest: Path | None = None,
    calibration_diagnostics: Path | None = None,
) -> DonorBuild:
    """Read the donor that a staging summary's ``base`` block names.

    The block is staging's record of its donor: the H5's ``path`` and
    ``sha256``, and its ``donor_release``, whose ``manifest_path`` names the
    release manifest; the build manifest and calibration diagnostics are read
    from beside it. Each file given (``h5``, ``release_manifest``,
    ``build_manifest``, ``calibration_diagnostics``) is read in place of the
    recorded one, for a run whose files are elsewhere: a Modal container, or
    a release manifest from the Hugging Face cache, which staging recorded
    as the cache's content-named file. A given file is checked as the
    recorded one is, and must be there.

    A recorded file that is not on this machine leaves the figures it gives
    unmeasured; ``not_read`` says why, by part (``h5``, ``manifest``,
    ``build_manifest``, ``diagnostics``). A file that is here but is not what
    staging recorded is refused: an H5 whose bytes are not the recorded
    digest (after the refusal check on denied pool files), a manifest whose
    microdata digest is not it, a build manifest whose dataset digest is not
    it, and an unreadable file.

    Raises:
        DonorReadError: As above, and for a given file that is not there.
    """

    h5 = _given(h5, what="H5")
    release_manifest = _given(release_manifest, what=RELEASE_MANIFEST)
    build_manifest = _given(build_manifest, what=BUILD_MANIFEST)
    calibration_diagnostics = _given(
        calibration_diagnostics, what=CALIBRATION_DIAGNOSTICS
    )
    if base is None:
        why = "The staging summary records no donor base."
        return DonorBuild(
            None,
            None,
            None,
            None,
            None,
            None,
            MappingProxyType(
                dict.fromkeys(("h5", "manifest", "build_manifest", "diagnostics"), why)
            ),
        )
    if not isinstance(base, Mapping):
        raise DonorReadError("The staging summary's donor base is not an object.")
    not_read: dict[str, str] = {}
    recorded = base.get("sha256")

    def require_recorded() -> str:
        if not isinstance(recorded, str) or not recorded:
            raise DonorReadError(
                "The staging summary records no sha256 for its donor H5."
            )
        return recorded

    h5_sha256 = household = person = None
    if h5 is None and base.get("path"):
        h5 = Path(str(base["path"]))
    if h5 is None:
        not_read["h5"] = "The staging summary names no donor H5."
    elif not h5.is_file():
        not_read["h5"] = f"The donor H5 {h5.name} is not on this machine."
    else:
        h5_sha256, household, person = _read_h5(
            h5, require_recorded(), consumer=consumer
        )

    release = build = diagnostics = None
    if release_manifest is None:
        donor_release = base.get("donor_release")
        recorded_manifest = (
            donor_release.get("manifest_path")
            if isinstance(donor_release, Mapping)
            else None
        )
        release_manifest = Path(str(recorded_manifest)) if recorded_manifest else None
    if release_manifest is None:
        not_read["manifest"] = (
            "The staging summary names no release manifest for its donor."
        )
    elif not release_manifest.is_file():
        not_read["manifest"] = (
            f"The donor's {release_manifest.name} is not on this machine."
        )
    else:
        release = _read_json_object(release_manifest, what="release manifest")
        named = _microdata_sha256(release, name="release manifest")
        if named != require_recorded():
            raise DonorReadError(
                "The donor's release manifest records sha256 "
                f"{named!r} for its microdata artifact; the staging summary "
                f"records {recorded}."
            )
    beside = None if release is None else release_manifest.parent

    if build_manifest is None and beside is not None:
        build_manifest = beside / BUILD_MANIFEST
    if build_manifest is not None and build_manifest.is_file():
        build = _read_json_object(build_manifest, what="build manifest")
        dataset = build.get("dataset")
        dataset_sha256 = dataset.get("sha256") if isinstance(dataset, Mapping) else None
        if dataset_sha256 is not None and dataset_sha256 != require_recorded():
            raise DonorReadError(
                f"The donor's {BUILD_MANIFEST} records sha256 "
                f"{dataset_sha256!r} for its dataset; the staging summary "
                f"records {recorded}."
            )
    else:
        not_read["build_manifest"] = (
            f"The donor's {BUILD_MANIFEST} is not beside its release manifest."
            if beside is not None
            else not_read["manifest"]
        )

    if calibration_diagnostics is None and beside is not None:
        calibration_diagnostics = beside / CALIBRATION_DIAGNOSTICS
    if calibration_diagnostics is not None and calibration_diagnostics.is_file():
        diagnostics = _read_json_object(
            calibration_diagnostics, what="calibration diagnostics"
        )
    else:
        not_read["diagnostics"] = (
            f"The donor's {CALIBRATION_DIAGNOSTICS} is not beside its release manifest."
            if beside is not None
            else not_read["manifest"]
        )
    return DonorBuild(
        h5_sha256=h5_sha256,
        household=household,
        person=person,
        release_manifest=release,
        build_manifest=build,
        diagnostics=diagnostics,
        not_read=MappingProxyType(not_read),
    )


# -- the feed --------------------------------------------------------------


@dataclass(frozen=True)
class SOIReferenceCounts:
    """SOI's two counts the checks compare with, each ``{"tax_year",
    "value"}`` or ``None`` (``not_read`` says why), and the feed's digest."""

    feed_sha256: str | None
    loss_returns: Mapping[str, Any] | None
    tip_returns: Mapping[str, Any] | None
    not_read: Mapping[str, str] = field(default_factory=dict)


def _latest(rows: list[tuple[int, float]], *, what: str):
    if not rows:
        return None, f"The feed has no row for {what}."
    by_year: dict[int, set[float]] = {}
    for year, value in rows:
        by_year.setdefault(year, set()).add(value)
    year = max(by_year)
    if len(by_year[year]) != 1:
        return None, f"The feed gives more than one value for {what} in {year}."
    return {"tax_year": year, "value": next(iter(by_year[year]))}, None


def soi_reference_counts(feed: Path | None) -> SOIReferenceCounts:
    """SOI's Table 1.4 count of returns with an "other income" net loss (its
    all-returns row) and its Form W-2 Box 7 number of returns, each of the
    feed's latest tax year, from the Chronicle consumer facts file ``feed``.

    A count the feed lacks, or gives two values for, is left out.

    Raises:
        DonorReadError: When the feed is here but a row of the two tables is
            not JSON.
    """

    if feed is None or not Path(feed).is_file():
        why = "No Chronicle feed file is on this machine."
        return SOIReferenceCounts(
            None,
            None,
            None,
            MappingProxyType({"loss_returns": why, "tip_returns": why}),
        )
    path = Path(feed)
    loss_rows: list[tuple[int, float]] = []
    tip_rows: list[tuple[int, float]] = []
    with path.open(encoding="utf-8") as handle:
        for text in handle:
            if "table_1_4" not in text and _TIPS_TARGET_MARK not in text:
                continue
            try:
                row = json.loads(text)
            except ValueError:
                raise DonorReadError(
                    f"The feed {path.name} holds a row that is not JSON."
                ) from None
            layout = row.get("layout") if isinstance(row, Mapping) else None
            if not isinstance(layout, Mapping):
                continue
            record_set = str(layout.get("record_set_id"))
            measure = layout.get("measure_id")
            source_row = layout.get("source_row_id")
            value = row.get("value")
            if isinstance(value, bool) or not isinstance(value, int | float):
                continue
            table = _TABLE_1_4.fullmatch(record_set)
            if (
                table
                and measure == _LOSS_RETURNS_MEASURE
                and source_row == _ALL_RETURNS_ROW
            ):
                loss_rows.append((int(table.group(1)), float(value)))
            tips = _W2_TIPS.fullmatch(record_set)
            if (
                tips
                and measure == _TIP_RETURNS_MEASURE
                and source_row == _TIP_RETURNS_ROW
            ):
                tip_rows.append((int(tips.group(1)), float(value)))
    not_read: dict[str, str] = {}
    loss, why = _latest(
        loss_rows, what="SOI Table 1.4 returns with an other-income net loss"
    )
    if why:
        not_read["loss_returns"] = why
    tip, why = _latest(tip_rows, what="SOI Form W-2 Box 7 number of returns")
    if why:
        not_read["tip_returns"] = why
    return SOIReferenceCounts(_sha256_of(path), loss, tip, MappingProxyType(not_read))


# -- the figures -----------------------------------------------------------


@dataclass(frozen=True)
class DonorLimitationFigures:
    """The figures each check grades, by evidence name, and why the others
    were not measured."""

    figures: Mapping[str, Mapping[str, Any]]
    unmeasured: Mapping[str, str]

    def artifacts(self) -> dict[str, Mapping[str, Any]]:
        """What materialize hands each stage, by evidence name: its figures,
        or ``{NOT_MEASURED: why}``."""

        return {
            evidence: (
                self.figures[evidence]
                if evidence in self.figures
                else {NOT_MEASURED: self.unmeasured[evidence]}
            )
            for evidence in DONOR_LIMITATION_EVIDENCE.values()
        }


def _plain(value: Any) -> Any:
    """``value`` as plain JSON: a saved stage rebuilds its outcomes exactly
    from it. A non-finite number is ``None``."""

    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(value) if math.isfinite(value) else None
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"{type(value).__name__} is not a donor figure.")


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _relative(value: float, reference: float) -> float | None:
    return None if not reference else value / reference - 1.0


def _numbers(table: pd.DataFrame, column: str) -> np.ndarray:
    values = table[column]
    if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise DonorReadError(f"The donor's {column} is not stored as numbers.")
    return values.to_numpy(dtype=np.float64, na_value=np.nan)


def _person_weights(household: pd.DataFrame, person: pd.DataFrame) -> np.ndarray:
    ids = household["household_id"]
    if ids.isna().any() or ids.duplicated().any():
        raise DonorReadError("A donor household ID is missing or repeats.")
    weights = _numbers(household, "household_weight")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise DonorReadError(
            "A donor household weight is missing, infinite or negative."
        )
    mapped = (
        person["person_household_id"]
        .map(pd.Series(weights, index=ids.to_numpy()))
        .to_numpy(dtype=np.float64)
    )
    if np.isnan(mapped).any():
        raise DonorReadError("A donor person's household has no weight.")
    return mapped


def _missing(table: pd.DataFrame | None, columns: Sequence[str], *, entity: str):
    absent = [column for column in columns if table is None or column not in table]
    if not absent:
        return None
    return f"The donor H5's {entity} table has no column(s) {absent}."


def _ssi_aged_band(donor: DonorBuild) -> tuple[dict | None, str]:
    """The aged band of the manifests' ``ssi_take_up_delivery`` gate."""

    gates = (donor.build_manifest or {}).get("gates")
    sources = (
        (RELEASE_MANIFEST, (donor.release_manifest or {}).get(_SSI_GATE)),
        (BUILD_MANIFEST, gates.get(_SSI_GATE) if isinstance(gates, Mapping) else None),
    )
    for source, gate in sources:
        if not isinstance(gate, Mapping):
            continue
        details = gate.get("details")
        for treatment in ("enforced_bands", "fenced_bands"):
            bands = details.get(treatment) if isinstance(details, Mapping) else None
            for band in bands if isinstance(bands, list) else ():
                if not isinstance(band, Mapping):
                    continue
                if band.get("age_band") != _SSI_AGED_BAND:
                    continue
                recipients = band.get("selected_recipient_weight")
                target = band.get("target")
                if not all(_is_number(value) for value in (recipients, target)):
                    return None, (
                        f"The donor's {source} records its {_SSI_AGED_BAND} band "
                        f"under {_SSI_GATE} without a number for its recipients "
                        "or its target."
                    )
                recipients = float(recipients)
                target = float(target)
                return {
                    "source": f"{source}, {_SSI_GATE}, band {_SSI_AGED_BAND}",
                    "band_is": treatment.removesuffix("_bands"),
                    "gate_passed": gate.get("passed"),
                    "recipients_aged_65_and_over": recipients,
                    "ssa_count": target,
                    "relative_difference": _relative(recipients, target),
                }, ""
    return None, f"No donor manifest records a {_SSI_AGED_BAND} band under {_SSI_GATE}."


def _dataset_selection(donor: DonorBuild) -> tuple[dict | None, str]:
    dataset = (donor.build_manifest or {}).get("dataset")
    sources = (
        (RELEASE_MANIFEST, (donor.release_manifest or {}).get("default_dataset")),
        (
            BUILD_MANIFEST,
            dataset.get("default") if isinstance(dataset, Mapping) else None,
        ),
    )
    for source, record in sources:
        if isinstance(record, Mapping) and "sparse" in record:
            return {
                "source": source,
                "sparse": bool(record["sparse"]),
                "method": record.get("method"),
                "candidate_households": record.get("n_candidate_households"),
                "exported_households": record.get("n_exported_households"),
                "h5_households": (
                    None if donor.household is None else int(len(donor.household))
                ),
            }, ""
    return None, "No donor manifest records whether its default dataset is sparse."


def _tax_unit_totals(
    person: pd.DataFrame, weights: np.ndarray, column: str
) -> pd.DataFrame:
    """One row per tax unit: its weight and its members' summed ``column``."""

    frame = pd.DataFrame(
        {
            "tax_unit": person["person_tax_unit_id"].to_numpy(),
            "household": person["person_household_id"].to_numpy(),
            "weight": weights,
            "amount": _numbers(person, column),
        }
    )
    if frame["tax_unit"].isna().any():
        raise DonorReadError("A donor person has no tax unit ID.")
    if frame["amount"].isna().any():
        raise DonorReadError(f"The donor's {column} has a missing value.")
    grouped = frame.groupby("tax_unit", sort=False)
    if (grouped["household"].nunique() > 1).any():
        raise DonorReadError("A donor tax unit spans more than one household.")
    return pd.DataFrame(
        {"weight": grouped["weight"].first(), "amount": grouped["amount"].sum()}
    )


def _miscellaneous_loss(
    person: pd.DataFrame, weights: np.ndarray, soi: SOIReferenceCounts
) -> dict:
    tax_units = _tax_unit_totals(person, weights, "miscellaneous_income")
    weight = tax_units["weight"].to_numpy()
    amount = tax_units["amount"].to_numpy()
    loss = amount < 0
    gain = amount > 0
    count = soi.loss_returns
    weighted_loss = float(weight[loss].sum())
    return {
        "weighted_tax_units_with_a_net_loss": weighted_loss,
        "tax_unit_records_with_a_net_loss": int(loss.sum()),
        "weighted_tax_units_with_net_income": float(weight[gain].sum()),
        "weighted_loss_total": float((weight * amount)[loss].sum()),
        "weighted_income_total": float((weight * amount)[gain].sum()),
        "weighted_net_total": float((weight * amount).sum()),
        "soi_loss_returns": count["value"],
        "soi_tax_year": count["tax_year"],
        "times_soi_loss_returns": (
            weighted_loss / count["value"] if count["value"] else None
        ),
        "feed_sha256": soi.feed_sha256,
    }


def _tips_amount_target(diagnostics: Mapping[str, Any] | None) -> dict | None:
    """The diagnostics' one Form W-2 tips amount target, or ``None``."""

    targets = (diagnostics or {}).get("targets")
    amounts = [
        {
            "name": str(target.get("name")),
            "target": target.get("target"),
            "final_estimate": target.get("final_estimate"),
            "relative_error": target.get("relative_error"),
        }
        for target in (targets if isinstance(targets, list) else ())
        if isinstance(target, Mapping)
        and _TIPS_TARGET_MARK in str(target.get("name"))
        and ".amount" in str(target.get("name"))
    ]
    return amounts[0] if len(amounts) == 1 else None


def _tip_returns(
    person: pd.DataFrame,
    weights: np.ndarray,
    soi: SOIReferenceCounts,
    diagnostics: Mapping[str, Any] | None,
) -> dict:
    tax_units = _tax_unit_totals(person, weights, "tip_income")
    weight = tax_units["weight"].to_numpy()
    amount = tax_units["amount"].to_numpy()
    carriers = amount > 0
    count = soi.tip_returns
    weighted = float(weight[carriers].sum())
    return {
        "weighted_tax_units_with_tips": weighted,
        "tax_unit_records_with_tips": int(carriers.sum()),
        "weighted_tip_income_total": float((weight * amount).sum()),
        "amount_target": _tips_amount_target(diagnostics),
        "soi_tip_returns": count["value"],
        "soi_tax_year": count["tax_year"],
        "relative_difference": _relative(weighted, count["value"]),
        "feed_sha256": soi.feed_sha256,
    }


def _social_security_group(
    weights: np.ndarray,
    aged: np.ndarray,
    reported: np.ndarray,
    modelled: np.ndarray,
    rows: np.ndarray,
) -> dict:
    aged_weight = float(weights[rows & aged].sum())

    def share(mask: np.ndarray) -> float | None:
        if not aged_weight:
            return None
        return float(weights[rows & aged & mask].sum()) / aged_weight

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
        # A count only: the erased reporters can be a few records, whose
        # weighted total would give a record's weight.
        "erased_reporters": {"records": int(erased.sum())},
    }


def _erasure_check(person: pd.DataFrame, household: pd.DataFrame) -> dict:
    """The per-record check of ``tools/check_us_donor_social_security.py``
    (microcosm#2111): its status and its counts of erased, short and
    undetermined reporters.

    Only record counts are kept. The check results ship with a verified
    build, and the check's weighted totals of a few reporters would give
    their weights and reported amounts.
    """

    from microcosm.build.us_runtime.social_security_erasure_check import (
        ErasureCheckError,
        us_social_security_erasure_check,
    )

    weights = pd.Series(
        household["household_weight"].to_numpy(),
        index=household["household_id"].to_numpy(),
    )
    try:
        result = us_social_security_erasure_check(person, weights)
    except ErasureCheckError as error:
        return {"status": "error", "why": str(error)}
    primary = result["primary_puf_copies"]
    checked: dict[str, Any] = {"status": result["status"]}
    if result["status"] == "inconclusive":
        undetermined = primary["undetermined_reporters"]["records"]
        checked["why"] = (
            f"{undetermined} reporters on primary PUF copies are undetermined."
            if undetermined
            else "No primary PUF copy reports Social Security."
        )
    return {
        **checked,
        "erased_reporters": {
            role: tallies["erased_reporters"]["records"]
            for role, tallies in result["by_support_role"].items()
        },
        "primary_puf_copies": {
            group: tally["records"] for group, tally in primary.items()
        },
    }


def _social_security(
    person: pd.DataFrame, household: pd.DataFrame, weights: np.ndarray
) -> dict:
    """microcosm#1186's measure and the erased CPS reporters, by support role.

    A person reports Social Security on the CPS when ``SS_VAL > 0`` and
    receives it in the model when any of the four components is positive. A
    reporter with no positive component is erased. A missing ``SS_VAL`` is no
    report and a missing component counts as zero. Where the H5 marks its
    PUF-support rows, the per-record check runs too.
    """

    from microcosm.build.us_runtime.support_provenance import (
        has_support_role_metadata,
        support_role_series,
    )

    components = np.column_stack(
        [
            np.nan_to_num(_numbers(person, column), nan=0.0)
            for column in _SOCIAL_SECURITY_COMPONENTS
        ]
    )
    modelled = (components > 0).any(axis=1)
    reported = np.nan_to_num(_numbers(person, _REPORTED), nan=0.0) > 0
    age = _numbers(person, "age")
    if np.isnan(age).any():
        raise DonorReadError("A donor person's age is missing.")
    aged = age >= _AGED_MINIMUM
    everyone = np.ones(len(person), dtype=bool)
    figures: dict[str, Any] = {
        "build_wide": _social_security_group(
            weights, aged, reported, modelled, everyone
        )
    }
    if not has_support_role_metadata(person, entity="person"):
        figures["support_roles_note"] = "The donor H5 marks no PUF-support rows."
        figures["support_roles_marked"] = False
        return figures
    # The H5 marks its support roles, so the per-record check decides, even
    # when the marks cannot be resolved (support_provenance: a table that has
    # lost its provenance never takes the path of a table without it).
    figures["support_roles_marked"] = True
    try:
        roles = support_role_series(person, entity="person").to_numpy(dtype=object)
    except ValueError:
        # The resolver's message can quote stored values: not passed on.
        figures["erasure_check"] = {
            "status": "error",
            "why": (
                "The donor H5's support-role metadata is incomplete or "
                "inconsistent, so the per-record check cannot run."
            ),
        }
        return figures
    figures["by_support_role"] = {
        role: _social_security_group(weights, aged, reported, modelled, roles == role)
        for role in (_ASEC_ROLE, _PUF_ROLE)
    }
    if _SUPPORT_CLONE_INDEX in person:
        primary = person[_SUPPORT_CLONE_INDEX].to_numpy(dtype=np.float64) == (
            _PRIMARY_PUF_CLONE
        )
        figures["primary_puf_copies"] = _social_security_group(
            weights, aged, reported, modelled, primary
        )
    figures["erasure_check"] = _erasure_check(person, household)
    return figures


def donor_limitation_figures(
    donor: DonorBuild, soi: SOIReferenceCounts
) -> DonorLimitationFigures:
    """Each limitation's figures, by evidence name, as plain JSON.

    A figure needs its parts: the aged SSI band and the dataset selection a
    manifest that records them; the loss side and the tip-return count the
    H5's person columns and SOI's count; Social Security the H5's person
    columns. Without one, or when its values cannot be used (a missing value,
    a repeated household ID), the figure is left out and ``unmeasured`` says
    why.
    """

    figures: dict[str, Mapping[str, Any]] = {}
    unmeasured: dict[str, str] = {}
    manifest_why = donor.not_read.get("manifest")
    h5_why = donor.not_read.get("h5")

    for evidence, measure in (
        (_AGED_SSI, _ssi_aged_band),
        (_DATASET_SELECTION, _dataset_selection),
    ):
        if manifest_why:
            unmeasured[evidence] = manifest_why
            continue
        found, why = measure(donor)
        if found is None:
            unmeasured[evidence] = why
        else:
            figures[evidence] = found

    weights = None
    if h5_why:
        for evidence in (_MISCELLANEOUS_LOSS, _TIP_RETURNS, _SOCIAL_SECURITY):
            unmeasured[evidence] = h5_why
    else:
        why = _missing(donor.household, _HOUSEHOLD_COLUMNS, entity="household") or (
            _missing(donor.person, ("person_household_id",), entity="person")
        )
        if why is None:
            try:
                weights = _person_weights(donor.household, donor.person)
            except DonorReadError as error:
                why = str(error)
        if why is not None:
            for evidence in (_MISCELLANEOUS_LOSS, _TIP_RETURNS, _SOCIAL_SECURITY):
                unmeasured[evidence] = why

    if weights is not None:
        person = donor.person
        for evidence, why, measure in (
            (
                _MISCELLANEOUS_LOSS,
                _missing(
                    person,
                    ("person_tax_unit_id", "miscellaneous_income"),
                    entity="person",
                )
                or soi.not_read.get("loss_returns"),
                lambda: _miscellaneous_loss(person, weights, soi),
            ),
            (
                _TIP_RETURNS,
                _missing(person, ("person_tax_unit_id", "tip_income"), entity="person")
                or soi.not_read.get("tip_returns"),
                lambda: _tip_returns(person, weights, soi, donor.diagnostics),
            ),
            (
                _SOCIAL_SECURITY,
                _missing(
                    person,
                    ("age", _REPORTED, *_SOCIAL_SECURITY_COMPONENTS),
                    entity="person",
                ),
                lambda: _social_security(person, donor.household, weights),
            ),
        ):
            if why:
                unmeasured[evidence] = why
                continue
            try:
                figures[evidence] = measure()
            except DonorReadError as error:
                unmeasured[evidence] = str(error)

    ordered = {
        evidence: _plain(figures[evidence])
        for evidence in DONOR_LIMITATION_EVIDENCE.values()
        if evidence in figures
    }
    return DonorLimitationFigures(
        figures=MappingProxyType(ordered),
        unmeasured=MappingProxyType(
            {
                evidence: unmeasured[evidence]
                for evidence in DONOR_LIMITATION_EVIDENCE.values()
                if evidence in unmeasured
            }
        ),
    )


# -- the checks ------------------------------------------------------------


def _verdict(
    check: str,
    figures: Mapping[str, Any],
    *,
    passed: bool,
    failure: str,
    threshold: Mapping[str, Any],
    compared: Mapping[str, Any],
) -> GateResult:
    return GateResult(
        name=check,
        passed=passed,
        failures=() if passed else (failure,),
        details={
            "figures": _plain(figures),
            "threshold": dict(threshold),
            "compared": _plain(compared),
        },
    )


def _measured(figures: Mapping[str, Any]) -> Mapping[str, Any]:
    """``figures``, or :class:`EvidenceAbsent` with the reason materialize
    gives when it could not measure them."""

    if NOT_MEASURED in figures:
        raise EvidenceAbsent(f"not measured: {figures[NOT_MEASURED]}")
    return figures


def _figure(figures: Mapping[str, Any], key: str) -> float:
    value = figures.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"The donor figures give no number for {key}.")
    return float(value)


def donor_aged_ssi_check(figures: Mapping[str, Any]) -> GateResult:
    """microcosm#507's aged SSI band holds while the donor's weighted SSI
    recipients aged 65 and over fall short of SSA's count by more than the
    SSI take-up delivery tolerance (5%). The check passes when they do not."""

    figures = _measured(figures)
    tolerance = US_SSI_TAKE_UP_BAND_DELIVERY_RELATIVE_TOLERANCE
    recipients = _figure(figures, "recipients_aged_65_and_over")
    ssa = _figure(figures, "ssa_count")
    shortfall = (ssa - recipients) / ssa if ssa else None
    passed = shortfall is not None and shortfall <= tolerance
    return _verdict(
        "us_donor_aged_ssi_band",
        figures,
        passed=passed,
        failure=(
            f"The donor's weighted SSI recipients aged 65 and over "
            f"({recipients:,.0f}) fall short of SSA's {ssa:,.0f} by more than "
            f"{tolerance:.0%}."
        ),
        threshold={"us_ssi_take_up_band_delivery_relative_tolerance": tolerance},
        compared={"relative_shortfall": shortfall},
    )


def donor_miscellaneous_loss_check(
    figures: Mapping[str, Any], *, loss_return_ratio_ceiling: float
) -> GateResult:
    """microcosm#393's loss side holds while the donor's weighted tax units
    whose ``miscellaneous_income`` nets a loss are more than
    ``loss_return_ratio_ceiling`` times SOI's loss returns."""

    figures = _measured(figures)
    weighted = _figure(figures, "weighted_tax_units_with_a_net_loss")
    soi = _figure(figures, "soi_loss_returns")
    ratio = weighted / soi if soi else None
    passed = ratio is not None and ratio <= loss_return_ratio_ceiling
    return _verdict(
        "us_donor_miscellaneous_loss_returns",
        figures,
        passed=passed,
        failure=(
            f"The donor's {weighted:,.0f} weighted tax units with a net "
            f"miscellaneous-income loss are more than {loss_return_ratio_ceiling} "
            f"times SOI's {soi:,.0f} loss returns."
        ),
        threshold={"loss_return_ratio_ceiling": loss_return_ratio_ceiling},
        compared={"times_soi_loss_returns": ratio},
    )


def donor_tip_returns_check(
    figures: Mapping[str, Any], *, relative_shortfall_tolerance: float
) -> GateResult:
    """The tip-return deficit holds while the donor's weighted tax units with
    tips fall short of SOI's Form W-2 Box 7 returns by more than
    ``relative_shortfall_tolerance``."""

    figures = _measured(figures)
    weighted = _figure(figures, "weighted_tax_units_with_tips")
    soi = _figure(figures, "soi_tip_returns")
    shortfall = (soi - weighted) / soi if soi else None
    passed = shortfall is not None and shortfall <= relative_shortfall_tolerance
    return _verdict(
        "us_donor_tip_return_count",
        figures,
        passed=passed,
        failure=(
            f"The donor's {weighted:,.0f} weighted tax units with tips fall "
            f"short of SOI's {soi:,.0f} Form W-2 Box 7 returns by more than "
            f"{relative_shortfall_tolerance:.0%}."
        ),
        threshold={"relative_shortfall_tolerance": relative_shortfall_tolerance},
        compared={"relative_shortfall": shortfall},
    )


def donor_dense_selection_check(figures: Mapping[str, Any]) -> GateResult:
    """The sparse-selection limitation holds for a donor whose manifest
    records a sparse default dataset; the check passes on a dense one."""

    figures = _measured(figures)
    sparse = figures.get("sparse")
    if not isinstance(sparse, bool):
        raise ValueError("The donor figures do not say whether it is sparse.")
    return _verdict(
        "us_donor_dense_selection",
        figures,
        passed=not sparse,
        failure="The donor's manifest records a sparse default dataset.",
        threshold={"sparse": False},
        compared={"sparse": sparse},
    )


def donor_social_security_check(
    figures: Mapping[str, Any], *, aged_receipt_share_floor: float
) -> GateResult:
    """microcosm#1178's erasure holds unless the donor shows it is gone.

    Where the H5 marks its PUF-support rows, the per-record check
    (microcosm#2111) decides: it must pass. Where it marks none, microcosm#1186's
    own measure decides, with the per-record check's standard for erased
    reporters: the weighted share of people aged 65 and over who receive
    Social Security in the model must reach ``aged_receipt_share_floor``, CPS's
    reported share on the erasing donor's PUF-support records (77.9%), and no
    CPS reporter in the whole build may have lost every component.

    Raises:
        ValueError: When the figures give no share or no count of erased
            reporters, so the check run records it as not evaluated.
    """

    figures = _measured(figures)
    threshold = {"aged_receipt_share_floor": aged_receipt_share_floor}
    if figures.get("support_roles_marked") is True:
        check = figures.get("erasure_check")
        status = check.get("status") if isinstance(check, Mapping) else None
        return _verdict(
            "us_donor_social_security_erasure",
            figures,
            passed=status == "pass",
            failure=(
                "The per-record Social Security check on the donor's "
                f"PUF-support rows gives {status!r}, not 'pass'."
            ),
            threshold={**threshold, "erasure_check_status": "pass"},
            compared={"erasure_check_status": status},
        )
    build_wide = figures.get("build_wide")
    build_wide = build_wide if isinstance(build_wide, Mapping) else {}
    share = _figure(build_wide, "share_aged_65_and_over_with_modelled_receipt")
    erased_reporters = build_wide.get("erased_reporters")
    erased = (
        erased_reporters.get("records")
        if isinstance(erased_reporters, Mapping)
        else None
    )
    if isinstance(erased, bool) or not isinstance(erased, int | float):
        raise ValueError(
            "The donor figures give no count of erased CPS reporters "
            "(build_wide.erased_reporters.records)."
        )
    failures = []
    if share < aged_receipt_share_floor:
        failures.append(
            f"{share:.1%} of the donor's weighted people aged 65 and over "
            "receive Social Security, below the "
            f"{aged_receipt_share_floor:.1%} floor."
        )
    if erased:
        failures.append(
            f"{erased:,.0f} of the donor's CPS reporters have no Social "
            "Security component."
        )
    return _verdict(
        "us_donor_social_security_erasure",
        figures,
        passed=not failures,
        failure=" ".join(failures),
        threshold={**threshold, "erased_reporters": 0},
        compared={
            "share_aged_65_and_over_with_modelled_receipt": share,
            "erased_reporters": erased,
        },
    )


# -- the register's reasons ------------------------------------------------


#: How a reason gives a figure the donor's files do not record.
_NOT_READ = "not read"


def _count(value: float | None) -> str:
    return f"{round(value):,}" if _is_number(value) else _NOT_READ


def _millions(value: float | None) -> str:
    return f"{value / 1e6:.2f}M" if _is_number(value) else _NOT_READ


def _billions(value: float | None) -> str:
    if not _is_number(value):
        return _NOT_READ
    return f"{'-' if value < 0 else ''}${abs(value) / 1e9:.2f}B"


def _percent(value: float | None) -> str:
    return f"{value * 100:+.1f}%" if _is_number(value) else _NOT_READ


def _share(value: float | None) -> str:
    return f"{value * 100:.1f}%" if _is_number(value) else _NOT_READ


def _ssi_reason(figures: Mapping[str, Any]) -> str:
    return (
        "The donor's aged SSI band falls short of SSA's count (microcosm#507): "
        f"{_count(figures.get('recipients_aged_65_and_over'))} weighted recipients "
        f"aged 65 and over against {_count(figures.get('ssa_count'))} "
        f"({_percent(figures.get('relative_difference'))}). Donor rows enter "
        "this artifact as they are."
    )


def _miscellaneous_reason(figures: Mapping[str, Any]) -> str:
    times = figures.get("times_soi_loss_returns")
    against = f"{times:.1f} times SOI's" if _is_number(times) else "against SOI's"
    return (
        "The donor's miscellaneous_income loss side remains distorted "
        "(microcosm#393, open): "
        f"{_millions(figures.get('weighted_tax_units_with_a_net_loss'))} weighted "
        f"tax units carry a net loss, {against} "
        f"{_count(figures.get('soi_loss_returns'))} "
        f"TY{figures.get('soi_tax_year')} loss returns before aging, and the "
        f"column nets {_billions(figures.get('weighted_net_total'))}. The QRF "
        "transfer replicates the donor distribution onto the ACS spine."
    )


def _tips_reason(figures: Mapping[str, Any]) -> str:
    amount = figures.get("amount_target")
    clause = ""
    if isinstance(amount, Mapping) and all(
        _is_number(amount.get(key)) for key in ("final_estimate", "target")
    ):
        compared = (
            f"({_billions(amount['final_estimate'])} against "
            f"{_billions(amount['target'])})"
        )
        error = amount.get("relative_error")
        if not _is_number(error) and amount["target"]:
            error = amount["final_estimate"] / amount["target"] - 1.0
        within = _is_number(error) and abs(error) <= _DIAGNOSTICS_BAND
        clause = (
            f", while the tips amount is calibrated {compared}"
            if within
            else f", and the tips amount misses its target {compared}"
        )
    return (
        "The donor under-carries tip-return counts: "
        f"{_millions(figures.get('weighted_tax_units_with_tips'))} weighted tax "
        f"units carry tips against SOI's {_millions(figures.get('soi_tip_returns'))} "
        "Form "
        f"W-2 Box 7 returns ({_percent(figures.get('relative_difference'))})"
        f"{clause}. Tip columns transfer from the donor, so the deficit rides "
        "this artifact too."
    )


def _selection_reason(figures: Mapping[str, Any]) -> str:
    exported = figures.get("exported_households")
    candidates = figures.get("candidate_households")
    households = (
        "an unrecorded number of"
        if exported is None
        else _count(exported)
        + ("" if candidates is None else f" of {_count(candidates)} candidate")
    )
    return (
        f"The QRF transfer donor is a sparse selection: {households} households "
        "rather than a dense full-row donor. The conditioning set is thinner; "
        "per-fit donor row counts are recorded in the staging provenance."
    )


def _in_brackets(why: object) -> str:
    """`` (why)``, without the explanation's own full stop, or nothing."""

    return f" ({str(why).rstrip('.')})" if why else ""


def _social_security_reason(figures: Mapping[str, Any]) -> str:
    group = (figures.get("by_support_role") or {}).get(_PUF_ROLE)
    where = "PUF-support " if group else ""
    group = group or figures.get("build_wide") or {}
    reporters = (group.get("cps_reporters") or {}).get("records")
    erased = (group.get("erased_reporters") or {}).get("records")
    counted = (
        f"{_count(erased)} of its {_count(reporters)} {where}CPS reporters have no "
        "Social Security component, and "
        if erased is not None and reporters is not None
        else ""
    )
    check = figures.get("erasure_check")
    check = check if isinstance(check, Mapping) else {}
    status = check.get("status")
    if status is not None and status != "fail":
        why = check.get("why")
        return (
            "The per-record check of the donor's PUF-support rows could not "
            "decide whether the donor keeps its CPS reporters' Social Security "
            "(microcosm#1178): "
            f"it gives {status!r}"
            f"{_in_brackets(why)}. The limitation stays until a check "
            "passes. Donor rows enter this artifact as they are."
        )
    erased_by_role = check.get("erased_reporters")
    primary = check.get("primary_puf_copies")
    if (
        status == "fail"
        and isinstance(erased_by_role, Mapping)
        and isinstance(primary, Mapping)
    ):
        # The check fails on erased reporters in either role and on short
        # primary PUF copies: its own counts say which.
        return (
            "The donor's per-record Social Security check fails "
            f"(microcosm#1178): {_count(erased_by_role.get(_ASEC_ROLE))} ASEC and "
            f"{_count(erased_by_role.get(_PUF_ROLE))} PUF-support CPS reporters "
            "have no Social Security component, and "
            f"{_count(primary.get('short_reporters'))} reporters on primary PUF "
            "copies fall short of their reported amount. "
            f"{_share(group.get('share_aged_65_and_over_with_modelled_receipt'))} "
            f"of its weighted {where}people aged 65 and over receive it against "
            f"{_share(group.get('share_aged_65_and_over_with_cps_reported_receipt'))} "
            "CPS-reported. Donor rows enter this artifact as they are, and the ACS "
            "transfer learns the Social Security components from those donor rows."
        )
    if status is None and erased == 0 and reporters is not None:
        # Without role marks the check compares the modelled share with the
        # floor; a donor whose reporters all keep a component can still fall
        # below it, as when its CPS-reported share is itself below it.
        return (
            "The donor's CPS reporters keep a Social Security component "
            f"(0 of its {_count(reporters)} {where}CPS reporters have none), but "
            f"{_share(group.get('share_aged_65_and_over_with_modelled_receipt'))} "
            f"of its weighted {where}people aged 65 and over receive it against "
            f"{_share(group.get('share_aged_65_and_over_with_cps_reported_receipt'))} "
            "CPS-reported, below the share its check requires, so the "
            "microcosm#1178 erasure is not shown absent. Donor rows enter this "
            "artifact as they are."
        )
    checked = f" The per-record check gives {status!r}." if status is not None else ""
    return (
        "The donor carries the microcosm#1178 erasure of CPS-reported Social "
        f"Security: {counted}"
        f"{_share(group.get('share_aged_65_and_over_with_modelled_receipt'))} of "
        f"its weighted {where}people aged 65 and over receive it against "
        f"{_share(group.get('share_aged_65_and_over_with_cps_reported_receipt'))} "
        f"CPS-reported.{checked} Donor rows enter this artifact as they are, and "
        "the ACS transfer learns the Social Security components from those donor "
        "rows."
    )


_FAILED_REASONS = MappingProxyType(
    {
        "ssi_aged_band_collapse_inherited": _ssi_reason,
        "miscellaneous_income_loss_side_donor_defect": _miscellaneous_reason,
        "tips_return_count_carrier_deficit_inherited": _tips_reason,
        "donor_sparse_selection_training_set": _selection_reason,
        "social_security_cps_reporters_erased_inherited": _social_security_reason,
    }
)

#: What each limitation's check measures, for a reason that says it was not
#: measured.
_MEASURES = MappingProxyType(
    {
        "ssi_aged_band_collapse_inherited": (
            "the donor's weighted SSI recipients aged 65 and over against "
            "SSA's count (microcosm#507)"
        ),
        "miscellaneous_income_loss_side_donor_defect": (
            "the donor's tax units with a net miscellaneous_income loss against "
            "SOI's loss returns (microcosm#393)"
        ),
        "tips_return_count_carrier_deficit_inherited": (
            "the donor's tax units with tips against SOI's Form W-2 Box 7 returns"
        ),
        "donor_sparse_selection_training_set": (
            "whether the donor's default dataset is a sparse selection"
        ),
        "social_security_cps_reporters_erased_inherited": (
            "whether the donor keeps its CPS reporters' Social Security "
            "(microcosm#1178)"
        ),
    }
)


def donor_limitation_reason(limitation_id: str, outcome: Any) -> str | None:
    """The register's reason for ``limitation_id``, from its check's outcome.

    ``None`` when the check passed: the limitation leaves the register. A
    failed check's reason gives the figures it measured, or, for a check
    that raised before it could compare them, its failure. A check that
    measured nothing, or that the run recorded no outcome for (``outcome``
    ``None``), keeps the limitation with a reason saying it was not measured,
    and why.
    """

    from microcosm.build.gate_battery import GateStatus

    if limitation_id not in DONOR_LIMITATION_ENTRIES:
        raise KeyError(limitation_id)
    measures = _MEASURES[limitation_id]
    if outcome is None:
        return (
            f"The donor's limitation is kept as not measured: the check of "
            f"{measures} recorded no outcome in this build."
        )
    if outcome.status is GateStatus.PASSED:
        return None
    if outcome.status is GateStatus.FAILED and outcome.result is not None:
        figures = outcome.result.details.get("figures")
        if isinstance(figures, Mapping):
            try:
                return _FAILED_REASONS[limitation_id](figures)
            except (KeyError, TypeError, ValueError):
                pass
        failures = "; ".join(outcome.result.failures) or "no failure recorded"
        return (
            f"The donor's limitation is kept: the check of {measures} could not "
            f"be evaluated ({failures})."
        )
    return (
        f"The donor's limitation is kept as not measured: the check of "
        f"{measures} gave {outcome.status.value}{_in_brackets(outcome.reason)}."
    )
