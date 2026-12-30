"""Accept a local US annual projection only after measuring every declared year.

Run on a trusted, stationary local copy of a build and its candidate. Fixed
pandas H5s may contain pickled object blocks. Check the digests before opening
them, then check again after the engine finishes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import pandas as pd

from microcosm.build import us_annual_candidate as candidate
from microcosm.build import us_annual_static_aging as aging
from microcosm.build.pinned_inputs import sha256_of_file
from microcosm.data.annual_projections import _CHECKS, _native_year
from microcosm.frame import US_SCHEMA

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import us_household_measures as measures
from tools.us_annual_projection_aggregates import (
    SOCIAL_SECURITY_COLUMNS,
    check_aggregates,
    reported_names,
)
from tools.us_annual_projection_demographics import check_demographics
from tools.us_annual_projection_runtime import check_runtime

_REQUIRED_LIMITS = {
    "max_state_share_change": "largest absolute change in any state's household share",
    "max_county_share_change": "largest absolute change in any county's household share",
    "max_demographic_relative_error": "largest relative error in a population cell",
    "max_total_relative_error": (
        "largest relative error in any factored row or weighted total, "
        "also used for index factors unless overridden"
    ),
}
_OPTIONAL_LIMITS = {
    "max_index_factor_relative_error": (
        "largest relative error of an index factor against its index ratio "
        "(0 requires exact equality)"
    ),
    "max_age_group_relative_error": (
        "largest relative error for under 18, ages 18 to 64, 65 and over or all ages"
    ),
    "min_effective_sample_size_ratio": (
        "minimum projected household effective sample size as a fraction of 2024"
    ),
    "max_state_share_relative_change": (
        "largest change in any state's household share relative to its 2024 share"
    ),
    "max_weight_ratio_ceiling": (
        "absolute ceiling on both the builder's cap and observed household weight ratios"
    ),
}
_COUNTY_LIMITS = {
    "max_demographic_relative_error": 0.03,
    "max_age_group_relative_error": 0.005,
    "min_effective_sample_size_ratio": 0.90,
    "max_state_share_change": 0.0023,
    "max_state_share_relative_change": 0.02,
    "max_county_share_change": 0.0005,
    "max_total_relative_error": 0.0001,
    "max_index_factor_relative_error": 0.0,
    "max_weight_ratio_ceiling": 5.0,
    "require_no_skipped_cells": True,
}
_REPORT = "us_annual_projection_acceptance"


def _tolerance(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        super().error(f"runner_error: {message}")

    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        coverage = "require_no_skipped_cells"
        known = set(_REQUIRED_LIMITS) | set(_OPTIONAL_LIMITS) | {coverage}
        if known != _COUNTY_LIMITS.keys():
            self.error(
                f"county-files limits mismatch: missing {sorted(known - _COUNTY_LIMITS.keys())}, "
                f"unknown {sorted(_COUNTY_LIMITS.keys() - known)}"
            )
        if parsed.limits is None:
            for name in _REQUIRED_LIMITS:
                if getattr(parsed, name) is None:
                    self.error(
                        f"--{name.replace('_', '-')} is required without --limits"
                    )
            parsed.require_no_skipped_cells = bool(parsed.require_no_skipped_cells)
            return parsed

        for name, bound in _COUNTY_LIMITS.items():
            value = getattr(parsed, name)
            if value is None:
                setattr(parsed, name, bound)
                continue
            floor = name.startswith("min_") or name == coverage
            looser = value < bound if floor else value > bound
            if looser:
                self.error(
                    f"--{name.replace('_', '-')} {value} is looser than "
                    f"the county-files limit {bound}."
                )
        return parsed


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--base-build-dir", required=True, type=Path)
    parser.add_argument("--base-artifact-root", type=Path)
    parser.add_argument("--candidate-dir", required=True, type=Path)
    parser.add_argument(
        "--require-household-measures",
        action="store_true",
        help="require a verified household measures pair for every year, including 2024",
    )
    parser.add_argument(
        "--household-measures",
        action="append",
        nargs=3,
        metavar=("YEAR", "CSV_GZ", "RECEIPT"),
        help="compare shipped household measures with the runtime, once per declared year including 2024",
    )
    parser.add_argument(
        "--chronicle-root", type=Path, help="relocated Chronicle checkout"
    )
    parser.add_argument("--out-report", required=True, type=Path)
    parser.add_argument("--out-evidence", required=True, type=Path)
    parser.add_argument("--limits", choices=["county-files"])
    parser.add_argument(
        "--require-no-skipped-cells",
        action="store_true",
        default=None,
        help="require empty skipped_cells and zero_source_cells lists for every projection",
    )
    for name, help_text in (_REQUIRED_LIMITS | _OPTIONAL_LIMITS).items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=_tolerance,
            help=help_text,
        )
    return parser


def _object(path: Path) -> dict:
    return candidate._object(
        json.loads(path.read_bytes(), object_pairs_hook=candidate._unique_object),
        path.name,
    )


def _check_output(path: Path, kind: str) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to replace a symlink at {path}")
    if not path.exists():
        return
    # Never read a whole H5 into memory if an input is given as an output.
    if path.is_file():
        with path.open("rb") as stream:
            if stream.read(1) == b"{" and _object(path).get("kind") == kind:
                return
    raise ValueError(f"refusing to replace unrelated output {path}")


def _write(path: Path, data: dict) -> str:
    contents = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
        stream.write(contents)
        stream.close()
        Path(stream.name).replace(path)
    return hashlib.sha256(contents).hexdigest()


def _model_identity(model: dict) -> dict:
    identity = {key: model[key] for key in ("version", "commit", "source_tree_sha256")}
    if not (
        isinstance(identity["version"], str)
        and identity["version"]
        and re.fullmatch("[0-9a-f]{40}", identity["commit"])
        and re.fullmatch("[0-9a-f]{64}", identity["source_tree_sha256"])
    ):
        raise ValueError("Invalid candidate model identity")
    return identity


@contextmanager
def _check(checks: dict, name: str):
    """Keep partial measurements on failure. Only normal completion can pass."""
    record = checks[name] = {}
    try:
        yield record
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    else:
        record["status"] = "passed"


def _receipt(
    directory: Path, year: int, base_year: int, entry: dict, evidence: dict
) -> dict:
    pin = entry["projection_receipt"]
    if pin["path"] != f"projection_{year}.json":
        raise ValueError(f"Invalid receipt name for {year}")
    path = directory / pin["path"]
    candidate._local_file(path)
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    evidence["receipt"] = {
        "path": str(path),
        "sha256": digest,
        "expected": pin["sha256"],
    }
    if digest != pin["sha256"]:
        raise ValueError(f"{path.name} SHA-256 mismatch")
    receipt = json.loads(contents, object_pairs_hook=candidate._unique_object)
    # A non-finite receipt must never reach the evidence JSON.
    json.dumps(receipt, allow_nan=False)
    # 2026.0 equals 2026, but it would select the levels recorded under "2026.0".
    years = receipt["year"], receipt["base_year"]
    if any(type(at) is not int for at in years) or years != (year, base_year):
        raise ValueError(f"{path.name} year/base_year mismatch")
    for field in ("column_series", "factors"):
        values = receipt[field]
        names = reported_names(values, require_all=False)
        receipt[field] = dict(zip(names, values.values(), strict=True))
    return receipt


def _base_build(args, reference, entry, evidence):
    base = aging.read_base_build(args.base_build_dir, args.base_artifact_root)
    evidence["base"] = {
        "release": base.release,
        "build": base.build,
        "dataset": base.dataset,
        "path": str(base.path),
        "sha256": base.sha256,
    }
    if (
        reference["release"],
        reference["parent_release"],
        reference["dataset"],
        reference["sha256"],
        entry["path"],
    ) != (base.release, base.build, base.dataset, base.sha256, base.file_name):
        raise ValueError("Candidate base reference differs from base build or its H5")
    build = _object(args.base_build_dir / "build_manifest.json")
    dataset = build.get("dataset", {})
    for field, value in (("key", base.dataset), ("sha256", base.sha256)):
        if field in dataset and dataset[field] != value:
            raise ValueError(f"Base build dataset.{field} differs from the release")
    return base


def _check_measures_receipt(
    receipt: dict, year: int, h5: Path, h5_sha256: str, sidecar: Path, versions: dict
) -> None:
    """Require the measures tool's receipt for the authenticated annual H5."""
    source = receipt["source_h5"]
    if source["sha256"] != h5_sha256:
        raise ValueError("Household measures receipt H5 SHA-256 mismatch")
    if (
        receipt["kind"] != measures.SIDECAR_KIND
        or receipt["schema_version"] != measures.SIDECAR_SCHEMA_VERSION
        or receipt["year"] != year
        or source["time_period"] != year
        or source["name"] != h5.name
        or receipt["sidecar"]["name"] != sidecar.name
    ):
        raise ValueError(f"Invalid household measures receipt for {year}")
    for package in ("policyengine-us", "policyengine-core"):
        field = package.replace("-", "_")
        version = receipt["engine"].get(field)
        if not isinstance(version, str) or not version or version != versions[package]:
            raise ValueError(
                f"Household measures engine.{field} {version!r} differs from "
                f"candidate runtime {versions[package]!r}"
            )


def _measures_source(
    year: int,
    h5: Path,
    h5_sha256: str,
    sidecar: Path,
    receipt_path: Path,
    versions: dict,
    evidence: dict,
) -> None:
    for path in (sidecar, receipt_path):
        candidate._local_file(path)
    contents = receipt_path.read_bytes()
    evidence["receipt"] = {
        "path": str(receipt_path),
        "sha256": hashlib.sha256(contents).hexdigest(),
    }
    receipt = json.loads(contents, object_pairs_hook=candidate._unique_object)
    _check_measures_receipt(receipt, year, h5, h5_sha256, sidecar, versions)
    evidence["engine"] = {
        name: receipt["engine"][name]
        for name in ("policyengine_us", "policyengine_core")
    }
    evidence.update(path=str(sidecar), sha256=sha256_of_file(sidecar))
    if evidence["sha256"] != receipt["sidecar"]["sha256"]:
        raise ValueError("Household measures sidecar SHA-256 mismatch")


def _comparison_columns(columns: dict) -> dict:
    """Keep the stored inventory for evidence and compare only person aliases."""
    if not isinstance(columns.get("person"), list):
        raise ValueError("Expected a list of person columns")
    return {**columns, "person": reported_names(columns["person"])}


def _sources(args, manifest, evidence):
    """Authenticate the external base and each candidate before reading H5s."""
    reference = manifest["base"]
    base_year = reference["year"]
    if manifest.get("layout") != aging.LOCAL_LAYOUT or base_year != 2024:
        raise ValueError("Expected a fixed_nullable local family based on 2024")
    # The shared validator compares every artifact's columns with the base
    # before opening any files. Give it the same names as the H5 comparisons.
    artifacts = {
        key: {**entry, "columns": _comparison_columns(entry["columns"])}
        for key, entry in manifest["artifacts"].items()
    }
    entries = candidate._year_artifacts(
        {**manifest, "artifacts": artifacts}, reference, reference["dataset"]
    )
    if any(not 1000 <= year <= 9999 for year in entries):
        raise ValueError("Expected four-digit annual years")
    sidecars = {}
    for key, sidecar, receipt in args.household_measures or []:
        year = candidate._year_key(key)
        if year in sidecars or year not in entries:
            raise ValueError(f"Duplicate or undeclared household measures year {year}")
        sidecars[year] = (Path(sidecar), Path(receipt))
    if (
        args.require_household_measures or sidecars
    ) and sidecars.keys() != entries.keys():
        raise ValueError(
            f"Missing household measures for {sorted(entries.keys() - sidecars.keys())}"
        )
    status = _object(args.candidate_dir / "build_status.json")
    projected = sorted(entries)[1:]
    if status.get("status") != "complete" or status.get("completed_years") != projected:
        raise ValueError("build_status.json must complete every projected year")
    paths, receipts = {}, {}
    for year, (key, entry) in sorted(entries.items()):
        checks = {name: {"status": "not_run"} for name in sorted(_CHECKS)}
        evidence["years"][str(year)] = {
            "dataset": key,
            "sha256": entry["sha256"],
            "checks": checks,
        }
        with _check(checks, "source_identity") as measurement:
            measurement["expected"] = entry["sha256"]
            if year == base_year:
                base = _base_build(args, reference, entry, evidence)
                path, actual = base.path, base.sha256
                if "projection_receipt" in entry:
                    raise ValueError("The base has no projection receipt")
            else:
                path = args.candidate_dir / entry["path"]
                candidate._local_file(path)
                actual = sha256_of_file(path)
            measurement.update(path=str(path), sha256=actual)
            if actual != entry["sha256"]:
                raise ValueError(f"{path.name} SHA-256 mismatch")
            if year != base_year:
                receipts[year] = _receipt(
                    args.candidate_dir, year, base_year, entry, measurement
                )
            if year in sidecars:
                measurement["household_measures"] = {}
                _measures_source(
                    year,
                    path,
                    actual,
                    *sidecars[year],
                    evidence["runtime"],
                    measurement["household_measures"],
                )
            paths[year] = path
    return paths, receipts, sidecars


def _base_schema(args, base, schema):
    """Check declarations in the base manifests and any declared schema sidecar."""
    build = _object(args.base_build_dir / "build_manifest.json")
    release = _object(args.base_build_dir / "release_manifest.json")
    dataset = build.get("dataset", {})
    for field, actual in (
        ("period", schema["period"]),
        ("households", schema["rows"]["household"]),
    ):
        if field in dataset and dataset[field] != actual:
            raise ValueError(f"Base build dataset.{field} differs from the H5")
    for record in (dataset, release["artifacts"][base["dataset"]]):
        if "columns" in record and _comparison_columns(
            record["columns"]
        ) != _comparison_columns(schema["columns"]):
            raise ValueError("Base build's declared columns differ from the H5")
        for field in ("rows", "dtypes"):
            if field in record and record[field] != schema[field]:
                raise ValueError(f"Base build's declared {field} differ from the H5")

    for key, entry in release["artifacts"].items():
        if key != "schema_manifest" and entry["path"] != "schema_manifest.json":
            continue
        if Path(entry["path"]).name != entry["path"]:
            raise ValueError("Base schema manifest requires a bare filename")
        path = args.base_build_dir / entry["path"]
        if not path.is_file() and args.base_artifact_root:
            path = args.base_artifact_root / entry["path"]
        if sha256_of_file(path) != entry["sha256"]:
            raise ValueError("Base schema manifest SHA-256 mismatch")
        (declared,) = [
            f for f in _object(path)["files"] if f["name"] == Path(base["path"]).name
        ]
        tables = {table["name"]: table for table in declared["tables"]}
        if (
            declared["sha256"] != base["sha256"]
            or len(tables) != len(declared["tables"])
            or set(tables) != set(US_SCHEMA.entities)
        ):
            raise ValueError("Base schema manifest names another H5 or table inventory")
        columns = {
            name: [c["name"] for c in table["columns"]]
            for name, table in tables.items()
        }
        if _comparison_columns(columns) != _comparison_columns(schema["columns"]):
            raise ValueError("Base columns differ from schema manifest")
        for name, table in tables.items():
            if (
                table["storage"] != "fixed"
                or table["rows"] != schema["rows"][name]
                or [c["dtype"] for c in table["columns"]] != schema["dtypes"][name]
            ):
                raise ValueError(f"Base {name} differs from schema manifest")


def _model_uprating(columns: dict, base_year: int, year: int) -> dict[str, dict]:
    """The growth the installed model gives the builder, in the receipt's fields.

    ``_simulate`` compares the installed package versions with the
    projection's. It can't see an edited checkout that keeps its version.
    """
    totals, indices, mapping = aging.uprating_series(
        [name for names in _comparison_columns(columns).values() for name in names],
        (base_year, year),
        system=None,
    )
    return {
        "column_series": mapping,
        **{
            field: {
                name: {str(at): level for at, level in levels.items()}
                for name, levels in series.items()
            }
            for field, series in (("totals", totals), ("indices", indices))
        },
    }


def _check_uprating(receipt: dict, model: dict, base_year: int, year: int) -> None:
    """Require the model's series, their categories and both years' levels.

    A total grows a column's weighted sum and an index grows each amount, so a
    receipt that moves a series between the two changes the formula.
    """
    for field, expected in model.items():
        recorded = receipt.get(field)
        if field != "column_series" and isinstance(recorded, dict):
            recorded = {
                name: {str(at): levels.get(str(at)) for at in (base_year, year)}
                for name, levels in recorded.items()
            }
        if recorded != expected:
            raise ValueError(f"Receipt {field} differs from the installed model's")


def _check_dtypes(schema: dict, original: dict, uprated: dict) -> None:
    """Require the base's dtypes, with float64 for each column the model uprates.

    The builder scales through ``apply_scale``, which returns float64 whatever
    the base stores. ``uprated`` comes from the model, never from the receipt,
    so a receipt can't excuse any other change of dtype.
    """
    schema["promoted"] = promoted = []
    wrong = []
    for entity, columns in schema["columns"].items():
        for name, stored, base in zip(
            columns, schema["dtypes"][entity], original["dtypes"][entity], strict=True
        ):
            key = (
                SOCIAL_SECURITY_COLUMNS.get(name, name) if entity == "person" else name
            )
            expected = "float64" if key in uprated else base
            if stored != expected:
                wrong.append(f"{entity}.{name} is {stored}, expected {expected}")
            elif stored != base:
                promoted.append({"entity": entity, "column": name, "base": base})
    if wrong:
        raise ValueError(
            f"Stored dtypes are wrong in {len(wrong)} columns, "
            f"starting with {', '.join(wrong[:5])}"
        )


def _schema(
    path: Path,
    year: int,
    entry: dict,
    schema: dict,
    original: dict | None,
    uprated: dict | None = None,
):
    from microcosm.build.us_runtime import h5_io

    schema["metadata"] = h5_io.read_nullable_us_h5_metadata(path)
    if schema["metadata"] != aging.LOCAL_BASE_METADATA:
        raise ValueError("Invalid local H5 metadata row")
    with pd.HDFStore(path, "r") as store:
        if not store.get_storer(h5_io._METADATA_KEY).is_table:
            raise ValueError("Local H5 metadata row must use table format")
        schema["root_attributes"] = aging.local_root_attributes(store)
        schema["period"] = int(store["_time_period"].iloc[0])
        aging._period(store, year)
        schema["columns"] = {
            entity: aging._stored_columns(store, entity)
            for entity in US_SCHEMA.entities
        }
        schema["social_security_columns"] = [
            name
            for name in schema["columns"]["person"]
            if name in SOCIAL_SECURITY_COLUMNS
            or name in SOCIAL_SECURITY_COLUMNS.values()
        ]
        columns = _comparison_columns(schema["columns"])
        if columns != _comparison_columns(entry["columns"]) or (
            original is not None and columns != _comparison_columns(original["columns"])
        ):
            raise ValueError("Stored column names or order differ from the base")
        tables = {
            entity: store[entity].reset_index(drop=True)
            for entity in US_SCHEMA.entities
        }
    schema["rows"] = {name: len(table) for name, table in tables.items()}
    schema["dtypes"] = {
        name: list(map(str, table.dtypes)) for name, table in tables.items()
    }
    if "dtypes" in entry and entry["dtypes"] != schema["dtypes"]:
        raise ValueError("Stored dtypes differ from the manifest")
    if schema["rows"] != entry["rows"]:
        raise ValueError("Stored row counts differ from the manifest")
    if original is not None:
        for field in ("root_attributes", "rows"):
            if schema[field] != original[field]:
                raise ValueError(f"Stored {field} differ from the base")
        _check_dtypes(schema, original, uprated or {})
    return tables


def native_year(path: Path) -> int:
    from policyengine_us.data import USSingleYearDataset

    return int(USSingleYearDataset(file_path=str(path)).time_period)


def _measure_files(args, manifest, paths, receipts, evidence):
    """Hold at most the base and one projection. Return before the engine pass."""
    base_year = manifest["base"]["year"]
    base_columns = {
        name
        for receipt in receipts.values()
        if isinstance(receipt.get("factors"), dict)
        for name in receipt["factors"]
    }
    base_tables = base_schema = None
    limits = evidence["tolerances"]
    for year, path in paths.items():
        row = evidence["years"][str(year)]
        checks = row["checks"]
        with _check(checks, "year") as result:
            with h5py.File(path, "r") as h5:
                result["stored"] = _native_year(h5)
            result["native"] = native_year(path)
            if result["stored"] != year or result["native"] != year:
                raise ValueError(
                    f"Expected {year}, stored {result['stored']}, native {result['native']}"
                )

        uprating = None
        with _check(checks, "schema") as schema:
            if base_schema is not None:
                uprating = _model_uprating(base_schema["columns"], base_year, year)
            tables = _schema(
                path,
                year,
                manifest["artifacts"][row["dataset"]],
                schema,
                base_schema,
                uprating and uprating["column_series"],
            )
            if year == base_year:
                _base_schema(args, evidence["base"], schema)
                base_tables, base_schema = tables, schema
            elif base_schema is None:
                raise ValueError("No verified base schema")
        if schema["status"] != "passed":
            tables = None
            continue
        receipt = receipts.get(year)
        with _check(checks, "demographics") as result:
            check_demographics(
                base_tables,
                tables,
                manifest,
                year,
                receipt,
                limits["max_demographic_relative_error"],
                result,
                args.chronicle_root,
                max_age_group_relative_error=args.max_age_group_relative_error,
                require_no_skipped_cells=args.require_no_skipped_cells,
            )
        with _check(checks, "input_aggregates") as result:
            if receipt is not None:
                _check_uprating(receipt, uprating, base_year, year)
            check_aggregates(
                base_tables,
                tables,
                receipt,
                base_columns,
                manifest["settings"],
                limits,
                result,
            )
        del tables


def _simulate(args, paths, sidecars, evidence):
    release = _object(args.base_build_dir / "release_manifest.json")
    versions = evidence["runtime"]
    for year in paths:
        checks = evidence["years"][str(year)]["checks"]
        if any(
            row["checks"][name]["status"] != "passed"
            for prior, row in evidence["years"].items()
            if int(prior) <= year
            for name in ("source_identity", "schema", "year")
        ):
            continue
        with _check(checks, "runtime") as result:
            if versions["policyengine-us"] != evidence["model"]["version"]:
                raise ValueError("Projection model and runtime versions differ")
            for name, field in (
                ("policyengine-us", "built_with_model_package"),
                ("policyengine-core", "built_with_core_package"),
            ):
                built = release[field]
                if built["name"] != name or built["version"] != versions[name]:
                    raise ValueError(f"{name} differs from the local base build")
            check_runtime(
                paths,
                year,
                versions,
                result,
                sidecar_path=sidecars[year][0] if sidecars else None,
            )


def _run(args, evidence):
    path = args.candidate_dir / "annual_manifest.json"
    manifest, digest = candidate._read_manifest(path)
    json.dumps(manifest, allow_nan=False)
    evidence.update(
        projection_manifest_sha256=digest,
        model=_model_identity(manifest["model"]),
        runtime=manifest["runtime"]["versions"],
    )
    paths, receipts, sidecars = _sources(args, manifest, evidence)
    _measure_files(args, manifest, paths, receipts, evidence)
    _simulate(args, paths, sidecars, evidence)
    if sha256_of_file(path) != digest:
        raise ValueError("annual_manifest.json changed during acceptance")
    for year in paths:
        row = evidence["years"][str(year)]
        source = row["checks"]["source_identity"]
        sidecar = source.get("household_measures", {})
        for pin in (source, source.get("receipt"), sidecar, sidecar.get("receipt")):
            if pin and sha256_of_file(pin["path"]) != pin["sha256"]:
                source.update(
                    status="failed", error=f"{pin['path']} changed during acceptance"
                )
    if sidecars and all(
        row["checks"]["source_identity"]["status"] == "passed"
        and row["checks"]["runtime"].get("household_measures", {}).get("status")
        == "recorded"
        for row in evidence["years"].values()
    ):
        evidence["household_measures"]["status"] = "passed"


def _passed(evidence: dict) -> bool:
    years = evidence["years"]
    comparison = evidence["household_measures"]
    return (
        (
            comparison["status"] == "passed"
            or (comparison["status"] == "not_run" and not comparison["required"])
        )
        and "2024" in years
        and len(years) > 1
        and all(
            row["checks"].get(name, {}).get("status") == "passed"
            for row in years.values()
            for name in _CHECKS
        )
    )


def _report(evidence: dict, digest: str) -> dict:
    if not _passed(evidence) or evidence["status"] != "passed":
        raise ValueError("Acceptance requires every check of every year")
    return {
        "schema_version": 1,
        "kind": _REPORT,
        "status": "passed",
        "projection_manifest_sha256": evidence["projection_manifest_sha256"],
        "model": evidence["model"],
        "runtime": evidence["runtime"],
        "household_measures": evidence["household_measures"],
        "require_no_skipped_cells": evidence["require_no_skipped_cells"],
        **({"limits": evidence["limits"]} if "limits" in evidence else {}),
        "tolerances": evidence["tolerances"],
        "evidence_sha256": digest,
        "years": {
            year: {
                "dataset": row["dataset"],
                "sha256": row["sha256"],
                "checks": {
                    name: check["status"] for name, check in row["checks"].items()
                },
            }
            for year, row in evidence["years"].items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _accept(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


def _accept(args: argparse.Namespace) -> int:
    report, output = args.out_report, args.out_evidence
    if report.resolve() == output.resolve():
        raise ValueError("report and evidence need distinct paths")
    _check_output(report, _REPORT)
    _check_output(output, _REPORT + "_evidence")
    # Invalidate a previous pass at this output path even on a failed rerun.
    report.unlink(missing_ok=True)
    evidence = {
        "schema_version": 1,
        "kind": _REPORT + "_evidence",
        "status": "failed",
        "years": {},
        "household_measures": {
            "required": args.require_household_measures,
            "status": "failed"
            if args.household_measures or args.require_household_measures
            else "not_run",
        },
        "require_no_skipped_cells": args.require_no_skipped_cells,
        "tolerances": {
            name: getattr(args, name)
            for name in _REQUIRED_LIMITS | _OPTIONAL_LIMITS
            if getattr(args, name) is not None
        },
    }
    if args.limits:
        evidence["limits"] = args.limits
    try:
        _run(args, evidence)
    except Exception as error:
        evidence["error"] = f"runner_error: {type(error).__name__}: {error}"
        print(evidence["error"], file=sys.stderr)
    else:
        if _passed(evidence):
            evidence["status"] = "passed"
    digest = _write(output, evidence)
    if evidence["status"] != "passed":
        for year, row in evidence["years"].items():
            for name, result in row["checks"].items():
                if result["status"] == "failed":
                    print(f"{year} {name}: {result['error']}", file=sys.stderr)
        return 1
    _write(report, _report(evidence, digest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
