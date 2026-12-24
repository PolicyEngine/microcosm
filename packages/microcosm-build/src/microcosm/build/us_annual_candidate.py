"""Open explicitly selected years from a trusted local US annual candidate."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib.metadata import version
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import pandas as pd
from pandas.api.types import is_bool

from microcosm.build.pinned_inputs import sha256_of_file
from microcosm.data.contract import US_LOCAL_RELEASE_ID
from microcosm.data.us_stored_names import stored_columns, stored_tables
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from microcosm.frame.bundle import validate_entity_column_names

if TYPE_CHECKING:
    from policyengine_us.data import USMultiYearDataset, USSingleYearDataset

__all__ = [
    "UncertifiedUSAnnualCandidate",
    "USAnnualCandidateArtifact",
    "load_uncertified_us_annual_candidate",
]


@dataclass(frozen=True)
class USAnnualCandidateArtifact:
    """The manifest key, local path and verified digest of one selected H5."""

    key: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class UncertifiedUSAnnualCandidate:
    """Native yearly inputs and provenance for an uncertified experiment."""

    dataset: USMultiYearDataset
    years: tuple[int, ...]
    manifest_path: Path
    manifest_sha256: str
    base_dataset: str
    parent_release: str
    artifacts: Mapping[int, USAnnualCandidateArtifact]
    builder_version: str
    builder_engine_version: str
    installed_engine_version: str


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key {key!r}")
        result[key] = value
    return result


def _object(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value


def _local_file(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(
            f"{path} must be a regular file inside the candidate directory"
        )


def _read_manifest(path: Path) -> tuple[dict, str]:
    _local_file(path)
    try:
        contents = path.read_bytes()
        manifest = _object(
            json.loads(contents, object_pairs_hook=_unique_object), path.name
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    schema = manifest.get("schema_version")
    if type(schema) is not int or schema != 1:
        raise ValueError(f"{path} must use schema version 1")
    if (
        manifest.get("kind") != "us_annual_static_aging_candidate"
        or manifest.get("status") != "complete"
    ):
        raise ValueError(f"{path} must describe a complete US annual candidate")
    return manifest, hashlib.sha256(contents).hexdigest()


def _selected_years(years: Iterable[int]) -> tuple[int, ...]:
    try:
        chosen = tuple(years)
    except TypeError as error:
        raise ValueError("select a nonempty set of distinct integer years") from error
    if (
        not chosen
        or any(
            not isinstance(year, Integral) or isinstance(year, bool) for year in chosen
        )
        or len(set(chosen)) != len(chosen)
    ):
        raise ValueError("select a nonempty set of distinct integer years")
    return tuple(sorted(int(year) for year in chosen))


def _year_key(key: str) -> int:
    try:
        year = int(key)
    except ValueError as error:
        raise ValueError(f"invalid dataset year key {key!r}") from error
    if str(year) != key:
        raise ValueError(f"invalid dataset year key {key!r}")
    return year


def _check_year_settings(manifest: dict, base_year: int, names: dict[int, str]) -> None:
    settings = _object(manifest.get("settings"), "settings")
    end_year = settings.get("end_year")
    recorded_base = settings.get("base_year")
    if (
        type(recorded_base) is not int
        or recorded_base != base_year
        or type(end_year) is not int
        or not base_year < max(names) <= end_year
        or min(names) != base_year
    ):
        raise ValueError("dataset_years disagree with the candidate base or end year")
    if "years" in settings:
        projected = settings["years"]
        if (
            not isinstance(projected, list)
            or any(type(year) is not int for year in projected)
            or projected != sorted(names)[1:]
        ):
            raise ValueError("dataset_years disagree with settings.years")
    elif len(names) != end_year - base_year + 1:
        raise ValueError("dataset_years are incomplete for the candidate's year range")


def _check_entity_metadata(entry: dict) -> None:
    rows = _object(entry.get("rows"), "base artifact rows")
    columns = _object(entry.get("columns"), "base artifact columns")
    entities = set(US_SCHEMA.entities)
    if rows.keys() != entities or columns.keys() != entities:
        raise ValueError("base artifact must describe all six US entities")
    for entity in US_SCHEMA.entities:
        count, fields = rows[entity], columns[entity]
        if (
            type(count) is not int
            or count < 0
            or not isinstance(fields, list)
            or any(not isinstance(field, str) for field in fields)
            or US_SCHEMA.entity_id_column(entity) not in fields
        ):
            raise ValueError(f"invalid base artifact rows or columns for {entity}")
    person_fields = columns[US_SCHEMA.person_entity]
    if (
        any(
            US_SCHEMA.membership_column(group) not in person_fields
            for group in US_SCHEMA.group_entities
        )
        or "household_weight" not in columns["household"]
    ):
        raise ValueError("base artifact lacks person memberships or household_weight")
    validate_entity_column_names(US_SCHEMA, columns, ("household",))


def _year_artifacts(
    manifest: dict, base: dict, base_key: str
) -> dict[int, tuple[str, dict]]:
    base_year = base.get("year")
    metadata = _object(manifest.get("metadata"), "metadata")
    families = _object(metadata.get("dataset_years"), "metadata.dataset_years")
    if type(base_year) is not int or set(families) != {base_key}:
        raise ValueError(
            "metadata.dataset_years must describe the manifest's base family"
        )
    names = {
        _year_key(key): _text(value, f"artifact key for {key}")
        for key, value in _object(families[base_key], "year mapping").items()
    }
    if names.get(base_year) != base_key:
        raise ValueError(
            "the mapped base year must use the manifest's base dataset key"
        )
    _check_year_settings(manifest, base_year, names)
    artifacts = _object(manifest.get("artifacts"), "artifacts")
    if set(artifacts) != set(names.values()):
        raise ValueError("artifact keys must match the dataset_years mapping")
    base_artifact = _object(artifacts[base_key], f"base artifact {base_key}")
    if base.get("sha256") != base_artifact.get("sha256"):
        raise ValueError("the base SHA256 must match the mapped base artifact")
    _check_entity_metadata(base_artifact)

    layout = manifest.get("layout")
    local = layout == "fixed_nullable"
    if (layout is not None and not local) or local != (
        base.get("release") == US_LOCAL_RELEASE_ID
    ):
        raise ValueError("candidate layout and base release disagree")

    paths = set()
    result = {}
    for year, key in names.items():
        entry = _object(artifacts[key], f"artifact {key}")
        if type(entry.get("year")) is not int or entry["year"] != year:
            raise ValueError(f"artifact {key} must declare integer year {year}")
        rows = entry.get("rows")
        # A year written since the ``_reported`` names stores the four Social
        # Security amounts under them, over a base that may store the build
        # names; each year's record names its own file's columns.
        if (
            rows != base_artifact["rows"]
            or any(type(count) is not int for count in rows.values())
            or entry.get("columns")
            not in (base_artifact["columns"], _stored_layout(base_artifact["columns"]))
        ):
            raise ValueError(
                f"artifact {key} must describe the same entity rows and columns as the base"
            )
        digest = _text(entry.get("sha256"), f"artifact {key} SHA256")
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"invalid SHA256 for artifact {key}")
        external = local and year == base_year
        if entry.get("source") != ("base_build" if external else None):
            raise ValueError(f"invalid base source for artifact {key}")
        if not external:
            # A colon is refused because Windows reads "D:name.h5" as a path
            # on another drive.
            name = _text(entry.get("path"), f"artifact {key} path")
            if any(c in name for c in ("/", "\\", ":", "\x00")):
                raise ValueError(f"artifact {key} path must be a bare filename")
            if not name.endswith(".h5"):
                raise ValueError(f"artifact {key} path must end in .h5")
            if name in paths:
                raise ValueError(
                    f"artifact path {name!r} is assigned to more than one year"
                )
            paths.add(name)
        result[year] = (key, entry)
    return result


def _read_year(path: Path, year: int) -> USSingleYearDataset:
    """Read one year's tables, whatever the file is called.

    The engine's own reader accepts only names that end in ``.h5``, and the
    annual builder accepts a local-area base under any name.
    """
    from policyengine_us.data import USSingleYearDataset

    with pd.HDFStore(path, "r") as store:
        if "/_time_period" not in store:
            raise ValueError(f"{path} must have explicit _time_period metadata")
        period = store.get_storer("_time_period")
        if not period.is_table or period.nrows != 1:
            raise ValueError(f"{path} must have one table-format _time_period value")
        values = store["_time_period"]
        if (
            not isinstance(values, pd.Series)
            or not isinstance(values.iloc[0], Integral)
            or values.iloc[0] != year
        ):
            raise ValueError(f"{path} _time_period must be exactly {year}")
        if any(f"/{entity}" not in store for entity in US_SCHEMA.entities):
            raise ValueError(f"{path} must contain all six US entity tables")
        tables = {entity: store[entity] for entity in US_SCHEMA.entities}
    # A base build written before the ``_reported`` names keeps the build
    # names; every year handed to policyengine-us uses the ``_reported`` ones.
    return USSingleYearDataset(**stored_tables(tables), time_period=year)


def _same_values(values: pd.Series, reference: pd.Series) -> bool:
    """Whether two id columns hold the same values in the same order.

    The local-area builder stores text ids in its canonical string dtype and
    leaves the base file as it was, so the two files' dtypes can differ.
    Python counts True as 1, so Boolean ids never match numeric ones here.
    """
    found, expected = values.tolist(), reference.tolist()
    return (
        not values.hasnans
        and found == expected
        and [is_bool(value) for value in found]
        == [is_bool(value) for value in expected]
    )


def _check_builder_id_rules(native: USSingleYearDataset, path: Path) -> None:
    """Hold one year's ids and memberships to the builders' own rules.

    Both annual builders validate their base by making a ``Frame`` of it, so
    this makes one from the same columns. ``Frame`` refuses missing, repeated
    or unsorted ids, and group ids that differ from the ones persons use.
    """
    tables = {
        entity: getattr(native, entity)[[US_SCHEMA.entity_id_column(entity)]]
        for entity in US_SCHEMA.group_entities
    }
    tables[US_SCHEMA.person_entity] = native.person[
        [
            US_SCHEMA.person_id_column,
            *(US_SCHEMA.membership_column(group) for group in US_SCHEMA.group_entities),
        ]
    ]
    weights = native.household["household_weight"].to_numpy(dtype=float)
    try:
        Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.CALIBRATED)})
    except ValueError as error:
        raise ValueError(f"{path} breaks the builder's rules: {error}") from error


def _stored_layout(columns: dict) -> dict:
    """An artifact's columns record with the person table's four Social
    Security amounts under their ``_reported`` names."""
    return {
        entity: stored_columns(names) if entity == US_SCHEMA.person_entity else names
        for entity, names in columns.items()
    }


def _check_alignment(
    native: USSingleYearDataset,
    reference: USSingleYearDataset | None,
    entry: dict,
    path: Path,
) -> None:
    """Check one year against the manifest and the first selected year.

    The first year has no reference, so it must meet the builder's own rules.
    Each later year must repeat the first year's ids and memberships.
    """
    # ``_read_year`` hands every year to the engine under the ``_reported``
    # names, so the record is compared under them too.
    expected_columns = _stored_layout(entry["columns"])
    for entity in US_SCHEMA.entities:
        table = getattr(native, entity)
        if (
            len(table) != entry["rows"][entity]
            or list(table) != expected_columns[entity]
        ):
            raise ValueError(f"{path} has unexpected {entity} rows or columns")
    if reference is None:
        _check_builder_id_rules(native, path)
        return
    columns = [
        (entity, US_SCHEMA.entity_id_column(entity)) for entity in US_SCHEMA.entities
    ] + [
        (US_SCHEMA.person_entity, US_SCHEMA.membership_column(group))
        for group in US_SCHEMA.group_entities
    ]
    for entity, column in columns:
        if not _same_values(
            getattr(native, entity)[column], getattr(reference, entity)[column]
        ):
            raise ValueError(f"{path} fails alignment for {column}")


def load_uncertified_us_annual_candidate(
    candidate_dir: str | Path,
    *,
    years: Iterable[int],
    base_h5: str | Path | None = None,
) -> UncertifiedUSAnnualCandidate:
    """Load only the requested year files into the engine's native dataset.

    Use a trusted local candidate directory and keep its files stable during
    loading. If the selection includes a local-area base, supply its local
    H5 as `base_h5`. The manifest's historical source paths are provenance.
    File integrity and row alignment checks apply to the selected files.
    """
    selected = _selected_years(years)
    directory = Path(candidate_dir).expanduser().resolve()
    manifest_path = directory / "annual_manifest.json"
    manifest, manifest_sha256 = _read_manifest(manifest_path)
    base = _object(manifest.get("base"), "base")
    base_key = _text(base.get("dataset"), "base.dataset")
    parent_release = _text(base.get("parent_release"), "base.parent_release")
    year_artifacts = _year_artifacts(manifest, base, base_key)
    if unavailable := sorted(set(selected) - set(year_artifacts)):
        raise ValueError(f"unavailable candidate years {unavailable}")

    model = _object(manifest.get("model"), "model")
    runtime = _object(manifest.get("runtime"), "runtime")
    versions = _object(runtime.get("versions"), "runtime.versions")
    builder_version = _text(
        versions.get("microcosm-build"), "Microcosm builder version"
    )
    builder_engine = _text(model.get("version"), "builder engine version")
    if builder_engine != versions.get("policyengine-us"):
        raise ValueError("builder engine version disagrees with runtime.versions")

    from policyengine_us.data import USMultiYearDataset

    datasets = []
    sources = {}
    for year in selected:
        key, entry = year_artifacts[year]
        if entry.get("source") == "base_build":
            if base_h5 is None:
                raise ValueError(f"local-area base year {year} requires base_h5")
            path = Path(base_h5).expanduser().absolute()
            if not path.is_file():
                raise ValueError(f"base_h5 must name a local file: {path}")
        else:
            path = directory / entry["path"]
            _local_file(path)
        digest = entry["sha256"]
        if sha256_of_file(path) != digest:
            raise ValueError(f"SHA256 mismatch for {path}")
        native = _read_year(path, year)
        _check_alignment(native, datasets[0] if datasets else None, entry, path)
        datasets.append(native)
        sources[year] = USAnnualCandidateArtifact(key=key, path=path, sha256=digest)

    return UncertifiedUSAnnualCandidate(
        dataset=USMultiYearDataset(datasets=datasets),
        years=selected,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        base_dataset=base_key,
        parent_release=parent_release,
        artifacts=MappingProxyType(sources),
        builder_version=builder_version,
        builder_engine_version=builder_engine,
        installed_engine_version=version("policyengine-us"),
    )
