"""Local projection acceptance using the real builder with engine stand-ins."""

import argparse
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from microcosm.data.annual_projections import validate_annual_projection_extension
from microcosm.data.contract import US_LOCAL_ANNUAL_RELEASE_ID
from test_support.microcosm_build.annual_acceptance import (
    acceptance_inputs,
    signed_uprating,
)
from test_support.microcosm_data.local_annual import (
    ACCEPTANCE_CHECKS,
    LOCAL_DATASET_KEY,
    projected_key,
    read_json,
    sha256,
    write_json,
)
from tools import assemble_us_annual_release_dir as assembler
from tools import us_annual_projection_acceptance as runner
from tools import us_annual_projection_aggregates as aggregates
from tools import us_annual_projection_runtime as runtime_impl
from tools import us_household_measures as measures


@pytest.fixture(scope="module")
def sample(tmp_path_factory, request):
    # Build once. Each corruption gets its own files and output paths.
    with pytest.MonkeyPatch.context() as patch:
        return acceptance_inputs(
            tmp_path_factory.mktemp("county"),
            patch,
            **getattr(request, "param", {}),
        )


@pytest.fixture
def inputs(tmp_path, monkeypatch, sample):
    home = sample["root"].parent
    shutil.copytree(home, tmp_path, dirs_exist_ok=True)
    files = {
        name: tmp_path / value.relative_to(home)
        for name, value in sample.items()
        if name != "argv"
    }
    files["argv"] = [arg.replace(str(home), str(tmp_path)) for arg in sample["argv"]]
    calls = []

    def runtime(paths, year, versions, evidence, *, sidecar_path):
        calls.append(year)
        evidence["versions"] = versions
        if sidecar_path:
            tables, stored = measures.read_h5_tables(paths[year])
            assert stored == year
            runtime_impl._score_batches(
                tables, year, _calculate, 2, sidecar_path, evidence
            )

    monkeypatch.setattr(runner, "check_runtime", runtime)
    monkeypatch.setattr(runner.aging, "uprating_series", signed_uprating)
    monkeypatch.setattr(
        runner,
        "native_year",
        lambda path: int(pd.read_hdf(path, "_time_period").iloc[0]),
    )
    return {**files, "runtime_years": calls}


def _calculate(batch, year):
    ids = batch["household"]["household_id"].to_numpy()
    values = {
        name: np.zeros(len(ids))
        for name in (*measures.EARNINGS_VARIABLES, *measures.COMPONENT_VARIABLES)
    }
    values["employment_income"] = ids * 100.0
    values["household_market_income"] = values["household_net_income"] = ids * -10.0
    return values


@pytest.fixture
def sidecars(inputs, tmp_path):
    paths = {}
    manifest = read_json(inputs["candidate"] / "annual_manifest.json")
    for artifact in manifest["artifacts"].values():
        year = artifact["year"]
        directory = inputs["root"] if year == 2024 else inputs["candidate"]
        h5 = directory / artifact["path"]
        tables, _ = measures.read_h5_tables(h5)
        table, info = measures.compute_household_measures(
            tables, year, calculate=_calculate, batch_households=2
        )
        # Put the maxima in different batches and reverse the shipped order.
        table.loc[0, "earnings"] += 200
        table.loc[4, "earnings"] += 400
        table.loc[2, ["gross_income", "net_income", "household_benefits"]] += 10
        sidecar, receipt = paths[year] = measures.sidecar_paths(h5, tmp_path)
        measures.write_sidecar(table.iloc[::-1], sidecar)
        write_json(
            receipt,
            measures.build_receipt(
                h5_path=h5,
                h5_sha256=sha256(h5),
                year=year,
                sidecar_path=sidecar,
                table=table,
                run_info=info,
                engine={
                    key.replace("-", "_"): manifest["runtime"]["versions"][key]
                    for key in ("policyengine-us", "policyengine-core")
                },
                timing={},
            ),
        )
        inputs["argv"].extend(
            ["--household-measures", str(year), str(sidecar), str(receipt)]
        )
    return paths


@pytest.fixture
def all_options(inputs, sidecars):
    inputs["argv"].extend(
        [
            "--require-household-measures",
            "--require-no-skipped-cells",
            "--max-index-factor-relative-error",
            "0",
            "--max-age-group-relative-error",
            "0.2",
            "--min-effective-sample-size-ratio",
            "0.8",
            "--max-state-share-relative-change",
            "0.1",
            "--max-weight-ratio-ceiling",
            "5",
        ]
    )
    return inputs["argv"]


@pytest.mark.parametrize(
    "sample", [{"full_support": True}], indirect=True, ids=["all-cells"]
)
def test_report_passes_the_assembler_and_annual_validator(
    inputs, tmp_path, sidecars, all_options
):
    assert runner.main(all_options) == 0
    manifest_path = inputs["candidate"] / "annual_manifest.json"
    manifest = read_json(manifest_path)
    report = read_json(inputs["report"])
    evidence = read_json(inputs["evidence"])
    assert report["status"] == "passed"
    assert (
        report["require_no_skipped_cells"]
        is evidence["require_no_skipped_cells"]
        is True
    )
    assert (
        report["household_measures"]
        == evidence["household_measures"]
        == {
            "required": True,
            "status": "passed",
        }
    )
    assert report["projection_manifest_sha256"] == sha256(manifest_path)
    assert report["evidence_sha256"] == sha256(inputs["evidence"])
    assert (
        report["tolerances"]
        == evidence["tolerances"]
        == {
            "max_state_share_change": 0.1,
            "max_county_share_change": 0.1,
            "max_demographic_relative_error": 0.2,
            "max_total_relative_error": 1e-10,
            "max_index_factor_relative_error": 0,
            "max_age_group_relative_error": 0.2,
            "min_effective_sample_size_ratio": 0.8,
            "max_state_share_relative_change": 0.1,
            "max_weight_ratio_ceiling": 5,
        }
    )
    assert {"source", "source_files"} <= manifest["model"].keys()
    assert report["model"] == {
        name: manifest["model"][name]
        for name in ("version", "commit", "source_tree_sha256")
    }
    assert report["runtime"] == manifest["runtime"]["versions"]
    assert sorted(inputs["runtime_years"]) == [2024, 2026, 2027]
    family = manifest["metadata"]["dataset_years"][LOCAL_DATASET_KEY]
    assert set(report["years"]) == set(family)
    for year, key in family.items():
        record = report["years"][year]
        assert record["checks"] == dict.fromkeys(ACCEPTANCE_CHECKS, "passed")
        assert record["dataset"] == key
        assert record["sha256"] == manifest["artifacts"][key]["sha256"]
        checks = evidence["years"][year]["checks"]
        demographics = checks["demographics"]
        aggregates = checks["input_aggregates"]
        weights = aggregates["household_weight"]
        assert demographics["age_groups"]["status"] == "passed"
        assert aggregates["state_share_relative_change"]["status"] == "passed"
        projected_check = "not_run" if year == "2024" else "passed"
        assert demographics["no_skipped_cells"]["status"] == projected_check
        assert weights["max_weight_ratio_ceiling"]["status"] == projected_check
        assert weights["min_effective_sample_size_ratio"]["status"] == projected_check
        if year != "2024":
            assert (
                demographics["skipped_cells"] == demographics["zero_source_cells"] == []
            )
            assert weights["effective_sample_size_ratio"] == pytest.approx(
                weights["reported_effective_sample_size_ratio"], rel=1e-9
            )
        binding = checks["source_identity"]["household_measures"]
        sidecar, receipt = sidecars[int(year)]
        assert binding["sha256"] == sha256(sidecar)
        assert binding["receipt"]["sha256"] == sha256(receipt)
        assert binding["engine"] == read_json(receipt)["engine"]
        comparison = checks["runtime"]["household_measures"]
        assert comparison["status"] == "recorded"
        assert comparison["differences_gated"] is False
        maxima = comparison["measures"]
        assert set(maxima) == {*measures.MEASURES, *measures.COMPONENT_VARIABLES}
        assert maxima["earnings"]["max_absolute_difference"] == {"value": 400}
        assert maxima["earnings"]["max_relative_difference"] == {"value": 2}
        for name in ("gross_income", "net_income", "household_benefits"):
            assert maxima[name]["max_absolute_difference"] == {"value": 10}
        assert maxima["gross_income"]["max_relative_difference"]["value"] == 1 / 3
        assert maxima["household_benefits"]["max_relative_difference"] == {
            "value": None
        }
        assert maxima["household_health_costs"]["max_relative_difference"]["value"] == 0

    out = tmp_path / "assembled"
    assert (
        assembler.main(
            [
                "--base-build-dir",
                str(inputs["base"]),
                "--base-artifact-root",
                str(inputs["root"]),
                "--candidate-dir",
                str(inputs["candidate"]),
                "--acceptance",
                str(inputs["report"]),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    release = out / "releases" / US_LOCAL_ANNUAL_RELEASE_ID
    extension = validate_annual_projection_extension(
        release,
        read_json(release / "release_manifest.json"),
        artifact_root=out / "artifacts",
    )
    assert extension is not None
    assert extension.projected_artifacts == set(family.values()) - {LOCAL_DATASET_KEY}


def _refused(inputs, capsys, check, reason, year="2026"):
    assert runner.main(inputs["argv"]) != 0
    assert not inputs["report"].exists()
    evidence = read_json(inputs["evidence"])
    assert evidence["status"] == "failed"
    result = evidence["years"][year]["checks"][check]
    assert result["status"] == "failed"
    assert reason in result["error"]
    assert f"{year} {check}" in capsys.readouterr().err
    return evidence


def _repin(inputs, *, receipt=False):
    path = inputs["candidate"] / "annual_manifest.json"
    manifest = read_json(path)
    record = manifest["artifacts"][projected_key(2026)]
    if receipt:
        record = record["projection_receipt"]
    record["sha256"] = sha256(path.parent / record["path"])
    write_json(path, manifest)


_LADDER = {"full_support": True, "raking": "ladder"}


@pytest.mark.parametrize(
    ("sample", "margin"),
    [(_LADDER, 1e-12), ({"full_support": True, "raking": "fixed"}, 0)],
    indirect=["sample"],
    scope="module",
    ids=["ladder", "fixed"],
)
def test_raking_passes_with_all_options_and_records_bounds(inputs, all_options, margin):
    assert runner.main(all_options) == 0
    assert read_json(inputs["report"])["status"] == "passed"
    settings = read_json(inputs["candidate"] / "annual_manifest.json")["settings"]
    assert settings["aging_method"] == "raking"
    evidence = read_json(inputs["evidence"])
    for year in ("2026", "2027"):
        checks = evidence["years"][year]["checks"]
        weights = checks["input_aggregates"]["household_weight"]
        assert weights["bounds_margin"] == margin
        receipt = read_json(inputs["candidate"] / f"projection_{year}.json")
        if margin:
            assert receipt["bounds"]["bounds"] == "unbounded"
            expected = receipt["bounds"]["box"]
        else:
            assert receipt["bounds"] is None
            expected = [0, 5]
        assert [weights["min_weight_ratio"], weights["max_weight_ratio"]] == expected


@pytest.mark.parametrize("sample", [_LADDER], indirect=True, ids=["ladder"])
def test_raking_rejects_repinned_bounds_below_observed_weights(inputs, capsys):
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    receipt["bounds"]["box"][1] = 1.0
    write_json(path, receipt)
    _repin(inputs, receipt=True)
    _refused(inputs, capsys, "input_aggregates", "household weight ratio exceeds 1.0")


@settings(deadline=None)
@given(st.binary(min_size=32, max_size=32), st.binary(min_size=32, max_size=32))
def test_sidecar_bound_to_another_h5_is_always_refused(bound, other):
    assume(bound != other)
    h5 = Path("base.h5")
    sidecar, _ = measures.sidecar_paths(h5)
    versions = {"policyengine-us": "1.0", "policyengine-core": "2.0"}
    receipt = {
        "engine": {"policyengine_us": "1.0", "policyengine_core": "2.0"},
        "kind": measures.SIDECAR_KIND,
        "schema_version": measures.SIDECAR_SCHEMA_VERSION,
        "source_h5": {"name": h5.name, "sha256": bound.hex(), "time_period": 2024},
        "year": 2024,
        "sidecar": {"name": sidecar.name, "sha256": "c" * 64},
    }
    runner._check_measures_receipt(receipt, 2024, h5, bound.hex(), sidecar, versions)
    with pytest.raises(ValueError, match="H5 SHA-256 mismatch"):
        runner._check_measures_receipt(
            receipt, 2024, h5, other.hex(), sidecar, versions
        )


def test_sidecars_can_only_be_omitted_when_optional(inputs, capsys):
    assert runner.main(inputs["argv"]) == 0
    for key in ("evidence", "report"):
        assert read_json(inputs[key])["household_measures"] == {
            "required": False,
            "status": "not_run",
        }
    assert inputs["runtime_years"] == [2024, 2026, 2027]
    assert runner.main([*inputs["argv"], "--require-household-measures"]) == 1
    assert not inputs["report"].exists()
    failure = read_json(inputs["evidence"])
    assert failure["household_measures"] == {"required": True, "status": "failed"}
    assert failure["error"].startswith("runner_error:")
    assert (
        "Missing household measures for [2024, 2026, 2027]" in capsys.readouterr().err
    )


def test_unset_optional_limits_leave_a_sparse_projection_eligible(inputs):
    assert runner.main(inputs["argv"]) == 0
    evidence = read_json(inputs["evidence"])
    assert evidence["require_no_skipped_cells"] is False
    assert set(evidence["tolerances"]) == set(runner._REQUIRED_LIMITS)
    for year, row in evidence["years"].items():
        demographics = row["checks"]["demographics"]
        aggregates = row["checks"]["input_aggregates"]
        weights = aggregates["household_weight"]
        assert demographics["age_groups"]["status"] == "not_run"
        assert demographics["no_skipped_cells"]["status"] == "not_run"
        assert aggregates["state_share_relative_change"]["status"] == "not_run"
        assert weights["min_effective_sample_size_ratio"]["status"] == "not_run"
        assert weights["max_weight_ratio_ceiling"]["status"] == "not_run"
        if year != "2024":
            assert demographics["skipped_cells"]
            assert demographics["zero_source_cells"] == []


@pytest.mark.parametrize("field", ["policyengine_us", "policyengine_core"])
@pytest.mark.parametrize("version", [None, "unrelated"])
def test_even_optional_sidecars_must_match_the_runtime(
    inputs, sidecars, capsys, field, version
):
    _, path = sidecars[2026]
    receipt = read_json(path)
    if version is None:
        del receipt["engine"][field]
    else:
        receipt["engine"][field] = version
    write_json(path, receipt)
    evidence = _refused(inputs, capsys, "source_identity", f"engine.{field}")
    assert evidence["household_measures"]["status"] == "failed"
    assert inputs["runtime_years"] == [2024]


@pytest.mark.parametrize("damage", ["sidecar", "source", "year", "coverage"])
def test_invalid_measures_refuse_the_year(inputs, sidecars, capsys, damage):
    sidecar, path = sidecars[2026]
    receipt = read_json(path)
    check = "source_identity"
    if damage == "sidecar":
        with sidecar.open("ab") as stream:
            stream.write(b"x")
        reason = "sidecar SHA-256"
    elif damage == "source":
        receipt["source_h5"]["sha256"] = read_json(sidecars[2024][1])["source_h5"][
            "sha256"
        ]
        reason = "H5 SHA-256"
    elif damage == "year":
        receipt["year"] = 2024
        reason = "Invalid household measures receipt"
    else:
        table = measures.read_sidecar(sidecar)
        table.loc[0, "household_id"] = table.loc[1, "household_id"]
        sidecar.unlink()
        measures.write_sidecar(table, sidecar)
        receipt["sidecar"]["sha256"] = sha256(sidecar)
        check, reason = "runtime", "appear more than once"
    write_json(path, receipt)
    evidence = _refused(inputs, capsys, check, reason)
    assert evidence["household_measures"]["status"] == "failed"
    if check == "source_identity":
        assert inputs["runtime_years"] == [2024]


@pytest.mark.parametrize("damage", ["missing", "duplicate", "extra"])
def test_measures_require_one_pair_per_declared_year(inputs, sidecars, damage):
    argv = inputs["argv"]
    if damage == "missing":
        index = argv.index("--household-measures")
        del argv[index : index + 4]
    else:
        argv.extend(
            [
                "--household-measures",
                "2024" if damage == "duplicate" else "2025",
                *map(str, sidecars[2024]),
            ]
        )
    assert runner.main(argv) == 1
    assert not inputs["report"].exists()
    evidence = read_json(inputs["evidence"])
    assert "household measures" in evidence["error"]
    assert evidence["error"].startswith("runner_error:")
    assert evidence["household_measures"]["status"] == "failed"
    assert not inputs["runtime_years"]


@pytest.mark.parametrize("index", [0, 1])
def test_recheck_both_measures_files_after_simulation(
    inputs, sidecars, monkeypatch, capsys, index
):
    def replace_contents(paths, year, versions, evidence, *, sidecar_path):
        if year == 2027:
            with sidecars[2026][index].open("ab") as stream:
                stream.write(b" ")

    monkeypatch.setattr(runner, "check_runtime", replace_contents)
    _refused(inputs, capsys, "source_identity", "changed during acceptance")


@pytest.mark.parametrize(
    ("edit", "check", "reason"),
    [
        ("reorder", "schema", "order"),
        ("retype", "schema", "person.age is float64, expected int64"),
        ("narrow", "schema", "_before_lsr is float32, expected float64"),
        ("period", "year", "2025"),
        ("attribute", "schema", "root_attributes"),
        ("weight", "demographics", "achieved"),
        ("income", "input_aggregates", "employment_income_before_lsr net total"),
        ("loss", "input_aggregates", "negative total"),
        ("carried", "input_aggregates", "worked_last_year"),
    ],
)
def test_repinned_h5_still_has_to_pass_its_checks(inputs, capsys, edit, check, reason):
    h5 = inputs["candidate"] / f"{projected_key(2026)}.h5"
    with pd.HDFStore(h5, "a") as store:
        if edit == "period":
            store.put("_time_period", pd.Series([2025]), format="table")
        elif edit == "attribute":
            store.get_node("/")._v_attrs.populace_location_seed = "99"
        elif edit == "weight":
            table = store["household"]
            table.loc[0, "household_weight"] *= 2
            store.put("household", table, format="fixed")
        else:
            people = store["person"]
            if edit == "reorder":
                people = people[people.columns[::-1]]
            elif edit == "retype":
                people["age"] = people.age.astype("float64")
            elif edit == "narrow":
                column = "employment_income_before_lsr"
                people[column] = people[column].astype("float32")
            elif edit == "income":
                people["employment_income_before_lsr"] *= 2
            elif edit == "loss":
                column = "self_employment_income_before_lsr"
                people.loc[people[column] < 0, column] *= 2
            elif edit == "carried":
                people["worked_last_year"] = ~people.worked_last_year
            store.put("person", people, format="fixed")
    _repin(inputs)
    _refused(inputs, capsys, check, reason)


_PROMOTED = {
    "employment_income_before_lsr": "float32",
    "self_employment_income_before_lsr": "int64",
}


@pytest.mark.parametrize(
    "sample", [{"person_dtypes": _PROMOTED}], indirect=True, ids=["float32-int64"]
)
def test_factored_columns_may_only_widen_to_float64(inputs, capsys):
    assert runner.main(inputs["argv"]) == 0
    years = read_json(inputs["evidence"])["years"]
    assert "promoted" not in years["2024"]["checks"]["schema"]
    for year in ("2026", "2027"):
        assert years[year]["checks"]["schema"]["promoted"] == [
            {"entity": "person", "column": name, "base": dtype}
            for name, dtype in _PROMOTED.items()
        ]

    # The base's own dtype is no longer enough once the column is factored.
    with pd.HDFStore(inputs["candidate"] / f"{projected_key(2026)}.h5", "a") as store:
        people = store["person"]
        store.put("person", people.astype(_PROMOTED), format="fixed")
    _repin(inputs)
    evidence = _refused(inputs, capsys, "schema", "in 2 columns")
    assert (
        "is int64, expected float64"
        in (evidence["years"]["2026"]["checks"]["schema"]["error"])
    )
    assert evidence["years"]["2027"]["checks"]["schema"]["status"] == "passed"


@pytest.mark.parametrize(
    "sample",
    [
        {"person_dtypes": {"source_year": "int64"}},
        {"person_dtypes": {"source_year": "float64"}},
    ],
    indirect=True,
    ids=["int64", "float64"],
)
def test_receipt_cannot_make_a_column_scalable(inputs, capsys):
    """The model decides what scales, however consistent the receipt is."""
    column = "source_year"
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    levels = receipt["indices"]["cpi"]
    factor = levels["2026"] / levels["2024"]
    receipt["factors"][column] = factor
    receipt["column_series"][column] = "cpi"
    write_json(path, receipt)
    with pd.HDFStore(inputs["candidate"] / f"{projected_key(2026)}.h5", "a") as store:
        people = store["person"]
        widened = people[column].dtype != "float64"
        people[column] = people[column].astype("float64") * factor
        store.put("person", people, format="fixed")
    _repin(inputs)
    _repin(inputs, receipt=True)
    if widened:
        _refused(
            inputs, capsys, "schema", f"person.{column} is float64, expected int64"
        )
    else:
        _refused(inputs, capsys, "input_aggregates", "column_series differs from")


@pytest.mark.parametrize(
    ("claim", "field"),
    [("category", "totals"), ("series", "column_series"), ("levels", "indices")],
)
def test_receipt_cannot_change_how_a_column_grows(
    inputs, capsys, monkeypatch, claim, field
):
    """The files match the receipt, so only the installed model can refuse it."""
    column = "employment_income_before_lsr"
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    factor, people_factor = receipt["factors"][column], 1.0
    if claim == "category":
        # Grow each amount by a series that should grow the weighted sum.
        column = "self_employment_income_before_lsr"
        levels = receipt["indices"]["wages"] = receipt["totals"].pop("wages")
        by_sign = receipt["factors"][column]
        factor = receipt["factors"][column] = levels["2026"] / levels["2024"]
        people_factor = {sign: factor / by_sign[sign] for sign in by_sign}
    elif claim == "series":
        receipt["indices"]["other"] = dict(receipt["indices"]["cpi"])
        receipt["column_series"][column] = "other"
    else:
        receipt["indices"]["cpi"]["2026"] *= 1.1
        receipt["factors"][column] = factor * 1.1
        people_factor = 1.1
    write_json(path, receipt)
    with pd.HDFStore(inputs["candidate"] / f"{projected_key(2026)}.h5", "a") as store:
        people = store["person"]
        if isinstance(people_factor, dict):
            people_factor = np.where(
                people[column] < 0, people_factor["negative"], people_factor["positive"]
            )
        people[column] *= people_factor
        store.put("person", people, format="fixed")
    _repin(inputs)
    _repin(inputs, receipt=True)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_check_uprating", lambda *_: None)
        assert runner.main(inputs["argv"]) == 0
    _refused(inputs, capsys, "input_aggregates", f"Receipt {field} differs from")


@pytest.mark.parametrize("field", ["year", "base_year"])
def test_receipt_year_must_be_an_integer(inputs, capsys, field):
    """A float year equals the integer but selects another level in the receipt."""
    column = "employment_income_before_lsr"
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    year = receipt[field]
    receipt[field] = float(year)
    growth = 2.0 if field == "year" else 0.5
    followed = receipt["column_series"][column]
    for name, levels in (*receipt["totals"].items(), *receipt["indices"].items()):
        # Only this column's series moves, so nothing else refuses the receipt.
        levels[str(float(year))] = levels[str(year)] * (
            growth if name == followed else 1
        )
    receipt["factors"][column] *= 2
    write_json(path, receipt)
    with pd.HDFStore(inputs["candidate"] / f"{projected_key(2026)}.h5", "a") as store:
        people = store["person"]
        people[column] *= 2
        store.put("person", people, format="fixed")
    _repin(inputs)
    _repin(inputs, receipt=True)

    result = aggregates._series(receipt, column)
    assert result["factor_relative_error"] == pytest.approx(0)
    _refused(inputs, capsys, "source_identity", "year/base_year mismatch")


@pytest.mark.parametrize("limit", [0.5, math.nextafter(0.5, 0)])
def test_row_limit_catches_transfers_that_preserve_weighted_totals(
    inputs, capsys, limit
):
    column = "employment_income_before_lsr"
    h5 = inputs["candidate"] / f"{projected_key(2026)}.h5"
    with pd.HDFStore(h5, "a") as store:
        people = store["person"]
        weights = store["household"].set_index("household_id")["household_weight"]
        person_weights = people.person_household_id.map(weights)
        # Move half the second worker's wages to the larger earner.
        people.loc[1, column] /= 2
        people.loc[0, column] += (
            people.loc[1, column] * person_weights[1] / person_weights[0]
        )
        store.put("person", people, format="fixed")
    _repin(inputs)
    argv = inputs["argv"]
    argv[argv.index("--max-total-relative-error") + 1] = str(limit)
    if limit == 0.5:
        assert runner.main(argv) == 0
        evidence = read_json(inputs["evidence"])
    else:
        evidence = _refused(
            inputs, capsys, "input_aggregates", "maximum row relative error"
        )
    checks = evidence["years"]["2026"]["checks"]
    wages = checks["input_aggregates"]["totals"][column]
    assert wages["net"]["relative_error"] < 1e-10
    assert wages["max_row_relative_error"] == 0.5


@pytest.mark.parametrize(("row", "error"), [(0, 2.0), (2, None)])
def test_changed_sign_or_zero_still_records_row_errors(inputs, capsys, row, error):
    column = "employment_income_before_lsr"
    h5 = inputs["candidate"] / f"{projected_key(2026)}.h5"
    with pd.HDFStore(h5, "a") as store:
        people = store["person"]
        people.loc[row, column] = -people.loc[row, column] if row == 0 else 1
        store.put("person", people, format="fixed")
    _repin(inputs)
    argv = inputs["argv"]
    argv[argv.index("--max-total-relative-error") + 1] = "10"
    evidence = _refused(inputs, capsys, "input_aggregates", "changed sign or zero")
    totals = evidence["years"]["2026"]["checks"]["input_aggregates"]["totals"]
    assert totals[column]["max_row_relative_error"] == error
    assert not totals[column]["signs_preserved"]
    assert totals["self_employment_income_before_lsr"]["signs_preserved"]


@pytest.mark.parametrize("limit", [1.0, 2.0])
def test_household_ratios_use_the_recorded_cap(inputs, capsys, limit):
    path = inputs["candidate"] / "annual_manifest.json"
    manifest = read_json(path)
    manifest["settings"]["max_weight_ratio"] = limit
    write_json(path, manifest)
    if limit == 1.0:
        evidence = _refused(inputs, capsys, "input_aggregates", "weight ratio exceeds")
    else:
        assert runner.main(inputs["argv"]) == 0
        evidence = read_json(inputs["evidence"])
    base = pd.read_hdf(inputs["root"] / f"{LOCAL_DATASET_KEY}.h5", "household")
    for year, row in evidence["years"].items():
        checks = row["checks"]
        weights = checks["input_aggregates"]["household_weight"]
        for name in ("demographics", "input_aggregates"):
            if year == "2024":
                assert "Base compared with itself" in checks[name]["comparison"]
                assert "SSA or CBO" in checks[name]["comparison"]
            else:
                assert "comparison" not in checks[name]
        if year == "2024":
            assert weights["min_ratio"] == weights["max_ratio"] == 1
            continue
        annual = pd.read_hdf(inputs["candidate"] / f"{row['dataset']}.h5", "household")
        ratios = annual.household_weight / base.household_weight
        assert weights["min_ratio"] == ratios.min()
        assert weights["max_ratio"] == ratios.max()
        assert weights["max_weight_ratio"] == limit


@pytest.mark.parametrize("name", [f"{projected_key(2026)}.h5", "projection_2026.json"])
def test_damaged_bytes_never_reach_the_engine(inputs, capsys, name):
    with (inputs["candidate"] / name).open("ab") as stream:
        stream.write(b"x")
    evidence = _refused(inputs, capsys, "source_identity", "SHA-256")
    assert inputs["runtime_years"] == [2024]
    assert evidence["years"]["2026"]["checks"]["schema"]["status"] == "not_run"


@pytest.mark.parametrize("level", ["state", "county"])
def test_share_limits_apply_independently(inputs, capsys, level):
    argv = inputs["argv"]
    argv[argv.index(f"--max-{level}-share-change") + 1] = "0"
    evidence = _refused(inputs, capsys, "input_aggregates", level + "_fips")
    shares = evidence["years"]["2026"]["checks"]["input_aggregates"]["geography_shares"]
    assert set(shares) == {"state_fips", "county_fips_2023"}
    assert all(row["max_abs_share_change"] > 0 for row in shares.values())


@pytest.mark.parametrize(
    ("flag", "limit", "reason"),
    [
        ("--min-effective-sample-size-ratio", "2", "effective sample size ratio"),
        ("--max-weight-ratio-ceiling", "2", "exceeds ceiling"),
        ("--max-state-share-relative-change", "0", "relative share change"),
    ],
)
def test_optional_weight_limits_can_refuse_a_valid_receipt(
    inputs, capsys, flag, limit, reason
):
    inputs["argv"].extend([flag, limit])
    _refused(inputs, capsys, "input_aggregates", reason)


def test_repinned_sample_size_ratio_must_match_even_without_a_floor(inputs, capsys):
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    receipt["weight_shift"]["effective_sample_size_ratio"] *= 1.01
    write_json(path, receipt)
    _repin(inputs, receipt=True)
    _refused(inputs, capsys, "input_aggregates", "effective_sample_size_ratio")


@pytest.mark.parametrize("column", ["state_fips", "county_fips_2023"])
def test_share_replay_rejects_one_ulp_even_with_matching_hash(inputs, capsys, column):
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    shares = receipt["geography_shares"][column]["values"]
    code = next(iter(shares))
    actual = shares[code]["projected_share"]
    shares[code]["projected_share"] = math.nextafter(actual, 1.0)
    write_json(path, receipt)
    _repin(inputs, receipt=True)
    evidence = _refused(inputs, capsys, "input_aggregates", "geography_shares differ")
    result = evidence["years"]["2026"]["checks"]["input_aggregates"]
    assert (
        result["geography_shares"][column]["values"][code]["projected_share"] == actual
    )
    assert result["reported_geography_shares"] == receipt["geography_shares"]


def test_unmodified_projection_must_meet_cell_limit_and_stale_pass_is_removed(
    inputs, capsys
):
    argv = inputs["argv"]
    argv[argv.index("--max-demographic-relative-error") + 1] = "0"
    write_json(
        inputs["report"],
        {"kind": "us_annual_projection_acceptance", "status": "passed"},
    )
    evidence = _refused(inputs, capsys, "demographics", "achieved")
    for year, row in evidence["years"].items():
        fit = row["checks"]["demographics"]
        assert (fit["max_relative_error"] == 0) == (year == "2024")


def test_false_demographic_receipt_fails_even_with_matching_hash(inputs, capsys):
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    cell = next(row for row in receipt["demographic_fit"] if row["target"] > 0)
    cell["target"] = math.nextafter(cell["target"], math.inf)
    write_json(path, receipt)
    _repin(inputs, receipt=True)
    _refused(inputs, capsys, "demographics", "receipt target")


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (["--require-no-skipped-cells"], "skipped_cells"),
        (["--max-age-group-relative-error", "0"], "Age group"),
    ],
)
def test_optional_demographic_checks_can_fail_a_valid_cell_replay(
    inputs, capsys, options, reason
):
    inputs["argv"].extend(options)
    _refused(inputs, capsys, "demographics", reason)


@pytest.mark.parametrize("package", ["policyengine-us", "policyengine-core"])
def test_installed_runtime_version_must_match_even_on_the_base(
    inputs, monkeypatch, capsys, package
):
    versions = read_json(inputs["candidate"] / "annual_manifest.json")["runtime"][
        "versions"
    ]
    monkeypatch.setattr(runner, "check_runtime", runtime_impl.check_runtime)

    def version(name):
        if name == "policyengine":
            if package == "policyengine-core":
                raise runtime_impl.metadata.PackageNotFoundError(name)
            return "1.2.3"
        return "0.0" if name == package else versions[name]

    monkeypatch.setattr(runtime_impl.metadata, "version", version)
    evidence = _refused(inputs, capsys, "runtime", "installed versions", "2024")
    for row in evidence["years"].values():
        installed = row["checks"]["runtime"]["installed_versions"]
        assert installed[package] == "0.0"
        assert installed["policyengine"] == (
            "1.2.3" if package == "policyengine-us" else None
        )


def test_base_compared_with_its_build_schema(inputs, capsys):
    path = inputs["base"] / "build_manifest.json"
    build = read_json(path)
    build["dataset"] = {"period": 2024, "households": 100}
    write_json(path, build)
    _refused(inputs, capsys, "schema", "households", "2024")


def test_cannot_drop_base_from_year_map(inputs, capsys):
    path = inputs["candidate"] / "annual_manifest.json"
    manifest = read_json(path)
    del manifest["metadata"]["dataset_years"][LOCAL_DATASET_KEY]["2024"]
    write_json(path, manifest)
    assert runner.main(inputs["argv"]) != 0
    error = capsys.readouterr().err
    assert "base year" in error and "runner_error:" in error
    assert not inputs["report"].exists()
    assert read_json(inputs["evidence"])["status"] == "failed"


def test_output_failure_has_a_runner_label_and_leaves_no_pass(inputs, capsys):
    # A file where the output directory belongs makes the write fail after
    # measurement, outside the per-year checks.
    path = inputs["candidate"] / "annual_manifest.json" / "evidence.json"
    with pytest.raises(SystemExit) as error:
        runner.main([*inputs["argv"], "--out-evidence", str(path)])
    assert error.value.code == 2
    assert "runner_error:" in capsys.readouterr().err
    assert not inputs["report"].exists()


@pytest.mark.parametrize(
    "flag",
    [
        "--max-state-share-change",
        "--max-county-share-change",
        "--max-demographic-relative-error",
        "--max-total-relative-error",
    ],
)
def test_each_missing_limit_stops_argument_parsing(inputs, flag, capsys):
    argv = inputs["argv"]
    index = argv.index(flag)
    del argv[index : index + 2]
    with pytest.raises(SystemExit) as error:
        runner.main(argv)
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert flag in message and "runner_error:" in message
    assert not inputs["report"].exists()


@pytest.mark.parametrize("name", ["max_total_relative_error", *runner._OPTIONAL_LIMITS])
@pytest.mark.parametrize("limit", ["NaN", "inf", "-1"])
def test_rejects_nonfinite_and_negative_tolerances(inputs, name, limit):
    inputs["argv"].extend(["--" + name.replace("_", "-"), limit])
    with pytest.raises(SystemExit) as error:
        runner.main(inputs["argv"])
    assert error.value.code == 2


@given(st.dictionaries(st.text(), st.integers(), max_size=8))
def test_model_identity_excludes_any_extra_fields(extra):
    identity = {"version": "2.2.1", "commit": "c" * 40, "source_tree_sha256": "a" * 64}
    assert runner._model_identity(extra | identity) == identity


@given(
    years=st.sets(st.integers(2025, 2036), min_size=1, max_size=6),
    check=st.sampled_from(ACCEPTANCE_CHECKS),
    status=st.sampled_from(["failed", "not_run", "passed", None]),
    required=st.booleans(),
    comparison=st.sampled_from(["passed", "failed", "not_run"]),
    data=st.data(),
)
def test_pass_requires_every_year_and_check(
    years, check, status, required, comparison, data
):
    years = sorted({2024, *years})
    records = {
        str(year): {
            "dataset": projected_key(year),
            "sha256": "a" * 64,
            "checks": {name: {"status": "passed"} for name in ACCEPTANCE_CHECKS},
        }
        for year in years
    }
    target = str(data.draw(st.sampled_from(years)))
    if status is None:
        del records[target]["checks"][check]
    else:
        records[target]["checks"][check]["status"] = status
    evidence = {
        "status": "passed",
        "years": records,
        "household_measures": {"required": required, "status": comparison},
        "require_no_skipped_cells": False,
        "model": {},
        "runtime": {},
        "projection_manifest_sha256": "a" * 64,
        "tolerances": {},
    }
    passes = status == "passed" and (
        comparison == "passed" or (not required and comparison == "not_run")
    )
    assert runner._passed(evidence) is passes
    if passes:
        report = runner._report(evidence, "b" * 64)
        assert report["status"] == "passed"
        assert set(report["years"]) == set(records)
    else:
        with pytest.raises(ValueError):
            runner._report(evidence, "b" * 64)
    del records["2024"]
    with pytest.raises(ValueError):
        runner._report(evidence, "b" * 64)


@pytest.mark.parametrize("damage", ["base bytes", "base reference", "build dataset"])
def test_base_identity_failure_blocks_all_simulations(inputs, capsys, damage):
    if damage == "base bytes":
        with (inputs["root"] / f"{LOCAL_DATASET_KEY}.h5").open("ab") as stream:
            stream.write(b"x")
        reason = "sha256"
    elif damage == "base reference":
        path = inputs["candidate"] / "annual_manifest.json"
        manifest = read_json(path)
        manifest["base"]["parent_release"] = "another-build"
        write_json(path, manifest)
        reason = "base reference"
    else:
        path = inputs["base"] / "build_manifest.json"
        build = read_json(path)
        build["dataset"] = {"key": "another_dataset"}
        write_json(path, build)
        reason = "dataset.key"
    _refused(inputs, capsys, "source_identity", reason, "2024")
    assert inputs["runtime_years"] == []


def test_base_schema_manifest_binds_each_column(inputs, capsys):
    from tools import us_release_schema_manifest as schemas

    h5 = inputs["root"] / f"{LOCAL_DATASET_KEY}.h5"
    schema = schemas.build_manifest([schemas.describe_h5(h5)])
    schema["files"][0]["tables"][0]["columns"][0]["dtype"] = "wrong"
    sidecar = inputs["base"] / "schema_manifest.json"
    write_json(sidecar, schema)
    path = inputs["base"] / "release_manifest.json"
    release = read_json(path)
    release["artifacts"]["schema_manifest"] = {
        "path": sidecar.name,
        "sha256": sha256(sidecar),
    }
    write_json(path, release)
    _refused(inputs, capsys, "schema", "differs from schema manifest", "2024")


def test_native_loader_wrong_year_fails_even_when_stored_year_is_right(
    inputs, capsys, monkeypatch
):
    monkeypatch.setattr(runner, "native_year", lambda path: 2023)
    evidence = _refused(inputs, capsys, "year", "native 2023", "2024")
    assert evidence["years"]["2024"]["checks"]["year"]["stored"] == 2024
    assert inputs["runtime_years"] == []


def test_failure_inside_one_batch_cannot_pass(inputs, capsys, monkeypatch):
    def simulate(paths, year, versions, evidence, *, sidecar_path):
        if year == 2027:
            raise RuntimeError("household_net_income could not be calculated")

    monkeypatch.setattr(runner, "check_runtime", simulate)
    _refused(inputs, capsys, "runtime", "household_net_income", "2027")


def test_check_again_after_runtime(inputs, capsys, monkeypatch):
    def replace_contents(paths, year, versions, evidence, *, sidecar_path):
        if year == 2027:
            with paths[2026].open("ab") as stream:
                stream.write(b"x")

    monkeypatch.setattr(runner, "check_runtime", replace_contents)
    _refused(inputs, capsys, "source_identity", "changed during acceptance")


def test_exact_index_factor_rejects_one_ulp_within_total_limit(inputs, capsys):
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    column = "employment_income_before_lsr"
    factor = receipt["factors"][column]
    receipt["factors"][column] = math.nextafter(factor, math.inf)
    write_json(path, receipt)
    _repin(inputs, receipt=True)

    assert runner.main(inputs["argv"]) == 0
    report = read_json(inputs["report"])
    assert "max_index_factor_relative_error" not in report["tolerances"]
    inputs["argv"].extend(["--max-index-factor-relative-error", "0"])
    evidence = _refused(inputs, capsys, "input_aggregates", f"{column} index factor")
    assert evidence["tolerances"]["max_index_factor_relative_error"] == 0
    totals = evidence["years"]["2026"]["checks"]["input_aggregates"]["totals"]
    error = totals[column]["series"]["factor_relative_error"]
    assert error == math.ulp(factor) / factor
    assert 0 < error < report["tolerances"]["max_total_relative_error"]


@pytest.mark.parametrize(
    ("kind", "total_limit", "index_limit", "passes"),
    [
        ("total", 0.9, None, False),
        ("total", 1.1, None, True),
        ("index", 0.9, None, False),
        ("index", 1.1, None, True),
        ("index", 0.9, 1.0, True),
        ("total", 0.9, 2.0, False),
    ],
)
def test_wrong_factor_applied_to_every_row_is_checked_against_series(
    inputs, capsys, kind, total_limit, index_limit, passes
):
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    if kind == "index":
        column = "employment_income_before_lsr"
        receipt["factors"][column] *= 2
        reason = "index factor"
    else:
        column = "self_employment_income_before_lsr"
        for sign in ("positive", "negative"):
            receipt["factors"][column][sign] *= 2
        reason = "series target"
    write_json(path, receipt)
    _repin(inputs, receipt=True)
    h5 = inputs["candidate"] / f"{projected_key(2026)}.h5"
    with pd.HDFStore(h5, "a") as store:
        people = store["person"]
        people[column] *= 2
        store.put("person", people, format="fixed")
    _repin(inputs)
    argv = inputs["argv"]
    argv[argv.index("--max-total-relative-error") + 1] = str(total_limit)
    if index_limit is not None:
        argv.extend(["--max-index-factor-relative-error", str(index_limit)])
    if passes:
        assert runner.main(argv) == 0
        evidence = read_json(inputs["evidence"])
    else:
        evidence = _refused(inputs, capsys, "input_aggregates", reason)
    totals = evidence["years"]["2026"]["checks"]["input_aggregates"]["totals"]
    result = totals[column]
    assert result["max_row_relative_error"] == result["net"]["relative_error"] == 0
    series = result["series"]
    assert series["kind"] == kind
    assert series["name"] == receipt["column_series"][column]
    assert series["growth"] == series["projected"] / series["base"]
    if kind == "index":
        assert series["factor_relative_error"] == 1
    else:
        for sign in ("positive", "negative"):
            part = result[sign]
            assert part["relative_error"] == 0
            assert part["series_expected"] == part["base"] * series["growth"]
            assert part["series_relative_error"] == pytest.approx(1)


@pytest.mark.parametrize("values", [[1.0, -1.0], [1.0, 0.0], [-1.0, 0.0]])
def test_scalar_cannot_hide_wrong_growth_even_when_gains_cancel_losses(values):
    original = pd.Series(values, name="income")
    parts, _, _ = aggregates._totals(
        original, original, np.ones(2), np.ones(2), 1.0, {"kind": "total", "growth": 2}
    )
    assert parts["net"]["relative_error"] == 0
    signs = ("positive", "negative") if sum(values) == 0 else ("net",)
    for sign in signs:
        assert parts[sign]["series_relative_error"] == 0.5


@pytest.mark.parametrize("damage", ["ambiguous", "missing", "zero", "negative"])
def test_projection_needs_unambiguous_series_and_positive_growth(
    inputs, capsys, damage
):
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    index = receipt["indices"]["cpi"]
    if damage == "ambiguous":
        receipt["totals"]["cpi"] = index
    elif damage == "missing":
        del index["2026"]
    elif damage == "zero":
        index["2024"] = 0
    else:
        index["2026"] = -1
    with pytest.raises(ValueError, match="series"):
        aggregates._series(receipt, "employment_income_before_lsr")

    # In a whole run the installed model's series refuse the receipt first.
    write_json(path, receipt)
    _repin(inputs, receipt=True)
    field = "totals" if damage == "ambiguous" else "indices"
    _refused(inputs, capsys, "input_aggregates", f"Receipt {field} differs from")


_COUNTY = {
    "max_demographic_relative_error": 0.03,
    "max_age_group_relative_error": 0.005,
    "min_effective_sample_size_ratio": 0.9,
    "max_state_share_change": 0.0023,
    "max_state_share_relative_change": 0.02,
    "max_county_share_change": 0.0005,
    "max_total_relative_error": 0.0001,
    "max_index_factor_relative_error": 0.0,
    "max_weight_ratio_ceiling": 5.0,
    "require_no_skipped_cells": True,
}


def _county_args(inputs):
    argv = inputs["argv"]
    return [*argv[: argv.index("--max-state-share-change")], "--limits", "county-files"]


@pytest.mark.parametrize(
    "sample",
    [{"full_support": True, "raking": "fixed", "older_growth": 1.0}],
    indirect=True,
)
def test_county_defaults(inputs):
    assert runner.main(_county_args(inputs)) == 0
    for path in (inputs["report"], inputs["evidence"]):
        data = read_json(path)
        assert data["limits"] == "county-files"
        assert data["require_no_skipped_cells"] is True
        assert data["tolerances"] == {
            key: value
            for key, value in _COUNTY.items()
            if key != "require_no_skipped_cells"
        }


@pytest.mark.parametrize("name", [*_COUNTY, "unknown_limit"])
def test_county_table_mismatch(inputs, monkeypatch, name, capsys):
    if name in _COUNTY:
        monkeypatch.delitem(runner._COUNTY_LIMITS, name)
    else:
        monkeypatch.setitem(runner._COUNTY_LIMITS, name, 1)
    with pytest.raises(SystemExit):
        runner._parser().parse_args(_county_args(inputs))
    assert name in capsys.readouterr().err


@pytest.mark.parametrize("name,bound", _COUNTY.items())
def test_county_overrides(inputs, name, bound, capsys):
    parser = runner._parser()
    argv = _county_args(inputs)
    option = "--" + name.replace("_", "-")
    if name == "require_no_skipped_cells":
        # The CLI can only assert this flag. Exercise an explicit false
        # through argparse's namespace as well.
        assert parser.parse_args([*argv, option]).require_no_skipped_cells is True
        loose = False
    else:
        floor = name == "min_effective_sample_size_ratio"
        strict = bound + 0.01 if floor else bound / 2  # Exact zero is already strict.
        loose = bound - 0.01 if floor else bound + 0.01
        assert getattr(parser.parse_args([*argv, option, str(strict)]), name) == strict
        argv.extend([option, str(loose)])
    with pytest.raises(SystemExit):
        parser.parse_args(argv, argparse.Namespace(**{name: loose}))
    assert (
        f"{option} {loose} is looser than the county-files limit {bound}."
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("sample", [{"id_offset": 900_000_000}], indirect=True)
@pytest.mark.parametrize("damage", [None, "coverage", "person"])
def test_no_record_ids(inputs, sidecars, capsys, damage):
    if damage == "coverage":
        path, receipt_path = sidecars[2026]
        table = measures.read_sidecar(path)
        table.loc[0, "household_id"] = table.loc[1, "household_id"]
        path.unlink()
        measures.write_sidecar(table, path)
        receipt = read_json(receipt_path)
        receipt["sidecar"]["sha256"] = sha256(path)
        write_json(receipt_path, receipt)
    elif damage == "person":
        path = inputs["candidate"] / f"{projected_key(2026)}.h5"
        with pd.HDFStore(path, "a") as store:
            people = store["person"]
            people.loc[0, "person_id"] = people.loc[1, "person_id"]
            store.put("person", people, format="fixed")
        _repin(inputs)
        receipt_path = sidecars[2026][1]
        receipt = read_json(receipt_path)
        receipt["source_h5"]["sha256"] = sha256(path)
        write_json(receipt_path, receipt)
    assert runner.main(inputs["argv"]) == int(damage is not None)
    evidence = inputs["evidence"].read_text()
    if damage == "coverage":
        assert "appear more than once" in evidence
    elif damage == "person":
        assert "Invalid entity IDs" in evidence
    else:
        evidence += inputs["report"].read_text()
    output = capsys.readouterr()
    assert "90000000" not in evidence + output.err + output.out


@pytest.mark.parametrize("size", [3, 1, 2, 5])
def test_weighted_differences(inputs, tmp_path, size):
    tables, year = measures.read_h5_tables(inputs["root"] / f"{LOCAL_DATASET_KEY}.h5")
    households = tables["household"]
    households["household_weight"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    reference = np.array([10.0, 20.0, 0.0, 10.0, 10.0])

    def calculate(batch, year):
        values = _calculate(batch, year)
        ids = batch["household"]["household_id"].to_numpy()
        values["employment_income"] = reference[ids - 1]
        return values

    table = measures.assemble_household_measures(
        households["household_id"].to_numpy(), year, calculate(tables, year)
    )
    table["earnings"] += [2, 0, 3, 1, -4]
    path = tmp_path / "published.csv.gz"
    measures.write_sidecar(table.iloc[::-1], path)
    evidence = {}
    runtime_impl._score_batches(tables, year, calculate, size, path, evidence)
    assert evidence["batches"] == math.ceil(5 / size)
    comparison = evidence["household_measures"]
    assert comparison["differences_gated"] is False
    records = comparison["measures"]
    # Reference = 10 + 40 + 0 + 40 + 50. Weighted differences are
    # 2, 0, 9, 4, -20. The fourth contributes to sums only.
    assert records["earnings"] == {
        "max_absolute_difference": {"value": 4.0000},
        "max_relative_difference": {"value": None},
        "households_over_one_dollar": 3,
        "weight_over_one_dollar": 9,
        "weighted_share_over_one_dollar": 9 / 15,
        "weighted_reference_total": 140.0000,
        "weighted_difference": -5.0000,
        "weighted_absolute_difference": 35.0000,
        "weighted_difference_share": -5 / 140,
        "weighted_absolute_difference_share": 35 / 140,
    }
    benefits = records["household_benefits"]
    assert benefits["weighted_reference_total"] == 0
    assert benefits["weighted_difference_share"] is None
    assert benefits["weighted_absolute_difference_share"] is None


_BENEFITS = tuple(
    f"social_security_{component}"
    for component in ("retirement", "disability", "survivors", "dependents")
)
_REPORTED = tuple(f"{name}_reported" for name in _BENEFITS)
_OLD_SAMPLE = {"benefits": _BENEFITS}


def _rewrite_projections(inputs, *, years=(2026, 2027), rename=True, grow=None):
    """Reproduce a newer export, with a grown benefit under either spelling."""
    path = inputs["candidate"] / "annual_manifest.json"
    manifest = read_json(path)
    for year in years:
        entry = manifest["artifacts"][projected_key(year)]
        h5 = path.parent / entry["path"]
        with pd.HDFStore(h5, "a") as store:
            people = store["person"]
            if rename:
                people = people.rename(
                    columns=dict(zip(_BENEFITS, _REPORTED, strict=True))
                )
            if grow:
                pin = entry["projection_receipt"]
                receipt_path = path.parent / pin["path"]
                receipt = read_json(receipt_path)
                factor = receipt["factors"]["employment_income_before_lsr"]
                # Exercise receipts in each spelling against the same base.
                name = grow if year == 2026 else grow.removesuffix("_reported")
                receipt["column_series"][name] = "cpi"
                receipt["factors"][name] = factor
                write_json(receipt_path, receipt)
                pin["sha256"] = sha256(receipt_path)
                stored = grow if rename else grow.removesuffix("_reported")
                people[stored] = people[stored].astype("float64") * factor
            store.put("person", people, format="fixed")
        entry["columns"]["person"] = list(people)
        entry["sha256"] = sha256(h5)
    write_json(path, manifest)


@pytest.mark.parametrize(
    ("sample", "renamed"),
    [
        (_OLD_SAMPLE, ()),
        (_OLD_SAMPLE, (2026, 2027)),
        (_OLD_SAMPLE, (2027,)),
        ({"benefits": _REPORTED}, ()),
    ],
    indirect=["sample"],
    ids=["old", "renamed", "one-renamed", "reported"],
)
def test_accepts_social_security_names(inputs, renamed):
    _rewrite_projections(inputs, years=renamed)
    assert runner.main(inputs["argv"]) == 0
    assert read_json(inputs["report"])["status"] == "passed"
    base = read_json(inputs["candidate"] / "annual_manifest.json")["artifacts"][
        LOCAL_DATASET_KEY
    ]
    original = _BENEFITS if _BENEFITS[0] in base["columns"]["person"] else _REPORTED
    for year, row in read_json(inputs["evidence"])["years"].items():
        names = _REPORTED if int(year) in renamed else original
        checks = row["checks"]
        assert checks["schema"]["social_security_columns"] == list(names)
        for name in _REPORTED:
            assert checks["input_aggregates"]["carried"]["person"][name] is True


@pytest.mark.parametrize(
    "sample",
    [_OLD_SAMPLE, {"benefits": _REPORTED}],
    indirect=True,
    ids=["old", "reported"],
)
@pytest.mark.parametrize(
    ("record", "year", "reason"),
    [
        ("projection", "2026", "differ from the manifest"),
        ("base", "2024", "differ from the manifest"),
        ("build", "2024", "Base build's declared columns differ from the H5"),
        ("schema manifest", "2024", "Base person differs from schema manifest"),
    ],
)
def test_a_record_names_its_own_file_s_columns(inputs, capsys, record, year, reason):
    from tools import us_release_schema_manifest as schemas

    other = dict(zip(_BENEFITS + _REPORTED, _REPORTED + _BENEFITS, strict=True))
    path = inputs["candidate"] / "annual_manifest.json"
    manifest = read_json(path)
    key = projected_key(2026) if record == "projection" else LOCAL_DATASET_KEY
    columns = manifest["artifacts"][key]["columns"]
    columns["person"] = [other.get(name, name) for name in columns["person"]]
    if record in {"projection", "base"}:
        write_json(path, manifest)
    elif record == "build":
        path = inputs["base"] / "build_manifest.json"
        write_json(path, {**read_json(path), "dataset": {"columns": columns}})
    else:
        schema = schemas.build_manifest(
            [schemas.describe_h5(inputs["root"] / f"{LOCAL_DATASET_KEY}.h5")]
        )
        (people,) = (t for t in schema["files"][0]["tables"] if t["name"] == "person")
        for column in people["columns"]:
            column["name"] = other.get(column["name"], column["name"])
        sidecar = inputs["base"] / "schema_manifest.json"
        write_json(sidecar, schema)
        path = inputs["base"] / "release_manifest.json"
        release = read_json(path)
        release["artifacts"]["schema_manifest"] = {
            "path": sidecar.name,
            "sha256": sha256(sidecar),
        }
        write_json(path, release)
    _refused(inputs, capsys, "schema", reason, year)


@pytest.mark.parametrize("sample", [_OLD_SAMPLE], indirect=True)
def test_renamed_lookback_keeps_only_changed_inputs(inputs):
    _rewrite_projections(inputs)
    current, _ = measures.read_h5_tables(
        inputs["candidate"] / f"{projected_key(2026)}.h5"
    )
    earlier = inputs["root"] / f"{LOCAL_DATASET_KEY}.h5"
    original = current["person"][_REPORTED[0]].copy()
    current["person"][_REPORTED[0]] *= 2
    changed = runtime_impl._earlier_inputs(earlier, 2024, current)
    assert changed["person"][_REPORTED[0]].equals(original)
    assert set(changed["person"]).isdisjoint((*_BENEFITS, *_REPORTED[1:]))


@pytest.mark.parametrize("sample", [_OLD_SAMPLE], indirect=True)
@pytest.mark.parametrize("name", _BENEFITS)
@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("both", "Both names are present for the same Social Security amount."),
        ("mixed", "The Social Security columns mix old and reported names."),
        ("missing", "A Social Security column is missing."),
    ],
)
def test_refuses_invalid_social_security_names(inputs, capsys, name, damage, reason):
    with pd.HDFStore(inputs["candidate"] / f"{projected_key(2026)}.h5", "a") as store:
        people = store["person"]
        if damage == "both":
            people[f"{name}_reported"] = people[name]
        elif damage == "mixed":
            people = people.rename(columns={name: f"{name}_reported"})
        else:
            people = people.drop(columns=name)
        store.put("person", people, format="fixed")
    _repin(inputs)
    _refused(inputs, capsys, "schema", reason)


@pytest.mark.parametrize("sample", [_OLD_SAMPLE], indirect=True)
@pytest.mark.parametrize("damage", ["renamed", "missing", "additional", "order"])
def test_only_the_four_person_names_can_change(inputs, capsys, damage):
    _rewrite_projections(inputs)
    with pd.HDFStore(inputs["candidate"] / f"{projected_key(2026)}.h5", "a") as store:
        people = store["person"]
        if damage == "renamed":
            people = people.rename(columns={"age": "age_reported"})
        elif damage == "missing":
            people = people.drop(columns="age")
        elif damage == "additional":
            people["age_reported"] = people.age
        else:
            people = people.rename(
                columns={_REPORTED[0]: _REPORTED[1], _REPORTED[1]: _REPORTED[0]}
            )
        store.put("person", people, format="fixed")
    _repin(inputs)
    _refused(
        inputs, capsys, "schema", "Stored column names or order differ from the base"
    )


@pytest.mark.parametrize("sample", [_OLD_SAMPLE], indirect=True)
@pytest.mark.parametrize("name", _REPORTED)
def test_renamed_carried_value_is_checked(inputs, capsys, name):
    _rewrite_projections(inputs)
    with pd.HDFStore(inputs["candidate"] / f"{projected_key(2026)}.h5", "a") as store:
        people = store["person"]
        people[name] *= 2
        store.put("person", people, format="fixed")
    _repin(inputs)
    _refused(
        inputs, capsys, "input_aggregates", f"carried person.{name} differs from base"
    )


def _let_the_model_grow(monkeypatch, name):
    def uprating(columns, years, *, system):
        totals, indices, mapping = signed_uprating(columns, years, system=system)
        if name in columns:
            mapping[name] = "cpi"
        return totals, indices, mapping

    monkeypatch.setattr(runner.aging, "uprating_series", uprating)


@pytest.mark.parametrize("sample", [_OLD_SAMPLE], indirect=True)
@pytest.mark.parametrize("name", _REPORTED)
def test_a_family_that_keeps_the_old_names_can_grow(inputs, monkeypatch, name):
    _let_the_model_grow(monkeypatch, name)
    _rewrite_projections(inputs, rename=False, grow=name)
    assert runner.main(inputs["argv"]) == 0
    old = name.removesuffix("_reported")
    for year in ("2026", "2027"):
        schema = read_json(inputs["evidence"])["years"][year]["checks"]["schema"]
        assert schema["social_security_columns"] == list(_BENEFITS)
        assert schema["promoted"] == [
            {"entity": "person", "column": old, "base": "float32"}
        ]


@pytest.mark.parametrize("sample", [_OLD_SAMPLE], indirect=True)
@pytest.mark.parametrize("name", _REPORTED)
def test_renamed_growth_and_dtype_are_checked(inputs, capsys, monkeypatch, name):
    _let_the_model_grow(monkeypatch, name)
    _rewrite_projections(inputs, grow=name)
    assert runner.main(inputs["argv"]) == 0
    for year, row in read_json(inputs["evidence"])["years"].items():
        checks = row["checks"]
        assert name in checks["input_aggregates"]["totals"]
        if year != "2024":
            assert checks["schema"]["promoted"] == [
                {"entity": "person", "column": name, "base": "float32"}
            ]
    path = inputs["candidate"] / "projection_2026.json"
    receipt = read_json(path)
    receipt["factors"][name] *= 2
    write_json(path, receipt)
    _repin(inputs, receipt=True)
    evidence = _refused(inputs, capsys, "input_aggregates", f"{name} index factor")
    result = evidence["years"]["2026"]["checks"]["input_aggregates"]
    assert f"{name} maximum row relative error" in result["error"]
    with pd.HDFStore(inputs["candidate"] / f"{projected_key(2026)}.h5", "a") as store:
        store.put("person", store["person"].astype({name: "float32"}), format="fixed")
    _repin(inputs)
    _refused(inputs, capsys, "schema", f"{name} is float32, expected float64")


@pytest.mark.parametrize(
    ("damage", "fault"),
    [
        ("missing", "missing households"),
        ("extra", "households that the H5 lacks"),
        ("year", "another year"),
        ("infinite", "values that aren't finite"),
        ("gross", "gross income that differs from its parts"),
        ("net", "net income that differs from its parts"),
        (
            "missing and net",
            "missing households, net income that differs from its parts",
        ),
    ],
)
def test_invalid_measures_name_the_kind_of_fault(
    inputs, sidecars, capsys, damage, fault
):
    path, receipt_path = sidecars[2026]
    table = measures.read_sidecar(path)
    if damage == "extra":
        added = table.iloc[[0]].assign(household_id=987654321)
        table = pd.concat([table, added], ignore_index=True)
    elif damage == "year":
        table.loc[0, "year"] = 2025
    elif damage == "infinite":
        table.loc[0, "earnings"] = math.inf
    elif damage == "gross":
        table.loc[0, "gross_income"] += 1234567.0
    if "net" in damage:
        table.loc[0, "net_income"] += 1234567.0
    if "missing" in damage:
        table = table.iloc[:-1]
    path.unlink()
    measures.write_sidecar(table, path)
    receipt = read_json(receipt_path)
    receipt["sidecar"]["sha256"] = sha256(path)
    write_json(receipt_path, receipt)
    expected = f"Invalid household measures, with {fault} (HouseholdMeasuresError)"
    assert runner.main(inputs["argv"]) == 1
    captured = capsys.readouterr()
    for output in (inputs["evidence"].read_text(), captured.out + captured.err):
        assert expected in output
        assert "987654321" not in output
        assert "1.23457e+06" not in output and "1234567" not in output


@pytest.mark.parametrize("error", [RecursionError, ValueError])
def test_calculation_error_exposes_only_type(
    inputs, sidecars, capsys, monkeypatch, error
):
    def fail(*_):
        raise error("private household 987654321")

    monkeypatch.setitem(globals(), "_calculate", fail)
    assert runner.main(inputs["argv"]) == 1
    assert not inputs["report"].exists()
    captured = capsys.readouterr()
    expected = f"Household batch calculation failed ({error.__name__})"
    for output in (inputs["evidence"].read_text(), captured.out + captured.err):
        assert expected in output
        assert "987654321" not in output
        assert "private household" not in output


@pytest.mark.parametrize(
    ("site", "expected"),
    [
        ("Frame", "Invalid entity IDs, memberships or weights"),
        ("resolve_weights", "Cannot resolve person weights"),
        ("household_batches", "Cannot form whole-household batches"),
        ("read_sidecar", "Invalid household measures file"),
        ("check_household_measures", "Invalid household measures"),
    ],
)
def test_redacted_failures_keep_the_exception_type(
    inputs, sidecars, monkeypatch, capsys, site, expected
):
    def fail(*args, **kwargs):
        raise measures.HouseholdMeasuresError("private household 987654321")

    if site == "Frame":
        monkeypatch.setattr(aggregates, site, fail)
    elif site == "resolve_weights":
        monkeypatch.setattr(aggregates.Frame, site, fail)
    else:
        monkeypatch.setattr(measures, site, fail)
    assert runner.main(inputs["argv"]) == 1
    captured = capsys.readouterr()
    for output in (inputs["evidence"].read_text(), captured.out + captured.err):
        assert f"{expected} (HouseholdMeasuresError)" in output
        assert "987654321" not in output
        assert "private household" not in output
