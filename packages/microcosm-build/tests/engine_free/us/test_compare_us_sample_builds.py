"""The before-and-after comparison of two 5% national runs, without an engine.

``tools/compare_us_sample_builds.py`` compares the builds two
``route_a.sh --sample`` runs left on the same sample: every H5 dataset and
attribute, the weight files and every JSON file, value by value and bit for
bit, except the run metadata and build fingerprints it names. It refuses two
runs on different samples, thread counts, operating systems or CPU
architectures, and reports the size of each difference without any
household's values.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from test_support.microcosm_build.sample_builds import (
    DATASET_FILENAME,
    default_households,
    default_persons,
    default_targets,
    write_sample_side,
)
from test_support.paths import paths_for

TOOL_PATH = (
    paths_for("microcosm-build").repository / "tools" / "compare_us_sample_builds.py"
)
BEFORE_COMMIT = "a1b2c3d4e5f6" + "0" * 28
AFTER_COMMIT = "f6e5d4c3b2a1" + "9" * 28


def _load_tool():
    spec = importlib.util.spec_from_file_location("compare_us_sample_builds", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class Comparison:
    exit_code: int
    out: Path

    @property
    def report(self) -> dict[str, Any]:
        return json.loads((self.out / "comparison.json").read_text())

    @property
    def summary(self) -> str:
        return (self.out / "comparison.md").read_text()

    @property
    def report_text(self) -> str:
        return (self.out / "comparison.json").read_text() + self.summary


def _sides(
    tmp_path: Path,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    before_root = tmp_path / "before"
    after_root = tmp_path / "after"
    write_sample_side(
        before_root,
        commit=BEFORE_COMMIT,
        built_at="2026-12-01T10:00:00+00:00",
        **(before or {}),
    )
    write_sample_side(
        after_root,
        commit=AFTER_COMMIT,
        built_at="2026-12-02T18:30:00+00:00",
        package_versions={"policyengine-us": "2.145.3", "numpy": "2.4.7"},
        **(after or {}),
    )
    return before_root, after_root


def _compare(
    tmp_path: Path, before_root: Path, after_root: Path, *options: str
) -> Comparison:
    out = tmp_path / "comparison"
    exit_code = _load_tool().main(
        [str(before_root), str(after_root), "--out", str(out), *options]
    )
    return Comparison(exit_code=exit_code, out=out)


def _difference(report: dict[str, Any], file: str, location: str) -> dict[str, Any]:
    differences = report["files"][file]["differences"]
    found = [record for record in differences if record["location"] == location]
    assert len(found) == 1, (location, differences)
    return found[0]


def _changed(column: str, row: int, value: Any) -> dict[str, list[Any]]:
    table = default_households()
    table[column] = list(table[column])
    table[column][row] = value
    return table


# --- What compares as identical ---------------------------------------------


def test_builds_that_differ_only_in_run_metadata_and_folders_are_identical(
    tmp_path: Path,
) -> None:
    """Two runs of the same data at two commits, in two folders, at two
    times, with two release IDs and other package versions, compare as
    identical; the report lists the ignored fields that differed."""
    before_root, after_root = _sides(tmp_path)
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 0, comparison.out
    report = comparison.report
    assert report["verdict"] == "identical"
    assert report["exit_code"] == 0
    assert report["refusals"] == []
    assert all(entry["status"] == "identical" for entry in report["files"].values()), (
        report["files"]
    )
    assert set(report["files"]) == {
        "build_record.json",
        "calibration_diagnostics.json",
        "us_ssi_take_up.json",
        f"build/{DATASET_FILENAME}",
        "build/microcosm_us_2024_calibration.npz",
        "build/final_household_weights.npy",
        "build/final_household_weight_ids.npy",
    }
    ignored = {
        (entry["file"], entry["field"]) for entry in report["ignored_differences"]
    }
    assert ("build_record.json", "runtime") in ignored
    assert ("build_record.json", "built_at") in ignored
    assert ("calibration_diagnostics.json", "target_surface.sha256") in ignored
    runtime = next(
        entry for entry in report["ignored_differences"] if entry["field"] == "runtime"
    )
    assert "2.4.6" in json.dumps(runtime) and "2.4.7" in json.dumps(runtime)
    assert report["before"]["commit"] == BEFORE_COMMIT
    assert report["after"]["commit"] == AFTER_COMMIT
    assert "identical" in comparison.summary.lower()


def test_h5_files_whose_bytes_differ_but_whose_datasets_match_are_identical(
    tmp_path: Path,
) -> None:
    """The H5 is compared by its datasets and attributes, not its bytes: a
    file with its tables written in another order holds the same data."""
    before_root, after_root = _sides(tmp_path, after={"tables_in_reverse_order": True})
    before_h5 = next(before_root.rglob(DATASET_FILENAME)).read_bytes()
    after_h5 = next(after_root.rglob(DATASET_FILENAME)).read_bytes()
    assert before_h5 != after_h5
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 0, comparison.report_text
    assert comparison.report["files"][f"build/{DATASET_FILENAME}"]["status"] == (
        "identical"
    )


# --- What differs, and how it is reported -----------------------------------


def test_a_changed_household_value_is_reported_by_column_with_its_household_id(
    tmp_path: Path,
) -> None:
    """One household's changed value is one difference in its column, with
    the household's ID, the largest differences and both sides' column
    totals, and neither side's value of that household anywhere in the
    report."""
    before_root, after_root = _sides(
        tmp_path, after={"households": _changed("employment_income", 0, 1234.75)}
    )
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    report = comparison.report
    assert report["verdict"] == "different"
    entry = report["files"][f"build/{DATASET_FILENAME}"]
    assert entry["status"] == "different"
    difference = _difference(
        report, f"build/{DATASET_FILENAME}", "/household:employment_income"
    )
    assert difference["values_compared"] == 4
    assert difference["values_different"] == 1
    assert difference["largest_absolute_difference"] == pytest.approx(0.25)
    assert difference["largest_relative_difference"] == pytest.approx(0.25 / 1234.5)
    assert difference["before_total"] == pytest.approx(71235.0)
    assert difference["after_total"] == pytest.approx(71235.25)
    assert difference["differing_rows"] == [101]
    assert difference["row_label"] == "household_id"
    assert difference["within_tolerance"] is None
    for value in ("1234.5", "1234.75"):
        assert value not in comparison.report_text
    # No other column, table or attribute differs; the PyTables index of
    # the column is not reported apart from the column.
    assert [record["location"] for record in entry["differences"]] == [
        "/household:employment_income"
    ]


@pytest.mark.parametrize(
    ("before_value", "after_value"),
    [
        (0.0, -0.0),
        (1000.25, float(np.nextafter(1000.25, np.inf))),
    ],
    ids=["sign_of_zero", "last_bit"],
)
def test_values_are_compared_bit_for_bit(
    tmp_path: Path, before_value: float, after_value: float
) -> None:
    """Values equal as numbers but not in their bits differ: the rule is
    byte identity, with no tolerance unless one is asked for."""
    before_root, after_root = _sides(
        tmp_path,
        before={"households": _changed("employment_income", 2, before_value)},
        after={"households": _changed("employment_income", 2, after_value)},
    )
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    difference = _difference(
        comparison.report,
        f"build/{DATASET_FILENAME}",
        "/household:employment_income",
    )
    assert difference["values_different"] == 1
    assert difference["differing_rows"] == [103]


def test_a_tolerance_splits_the_differing_count_but_never_changes_the_verdict(
    tmp_path: Path,
) -> None:
    """A tolerance is for diagnosis: it splits each differing count into
    within and outside, and the run still differs, with exit 1."""
    households = _changed("employment_income", 0, 1235.0)
    households["state_fips"] = [6, 36, 48, 12]
    before_root, after_root = _sides(tmp_path, after={"households": households})
    comparison = _compare(
        tmp_path,
        before_root,
        after_root,
        "--absolute-tolerance",
        "1.0",
        "--relative-tolerance",
        "0",
    )
    assert comparison.exit_code == 1
    report = comparison.report
    assert report["verdict"] == "different"
    assert report["tolerance"] == {"absolute": 1.0, "relative": 0.0}
    state = _difference(report, f"build/{DATASET_FILENAME}", "/household:state_fips")
    assert (state["within_tolerance"], state["outside_tolerance"]) == (0, 1)
    income = _difference(
        report, f"build/{DATASET_FILENAME}", "/household:employment_income"
    )
    assert (income["within_tolerance"], income["outside_tolerance"]) == (1, 0)
    assert report["summary"]["values_within_tolerance"] == 1


def test_a_relative_tolerance_scales_with_the_before_value(tmp_path: Path) -> None:
    before_root, after_root = _sides(
        tmp_path, after={"households": _changed("employment_income", 1, 52010.0)}
    )
    comparison = _compare(
        tmp_path, before_root, after_root, "--relative-tolerance", "0.001"
    )
    assert comparison.exit_code == 1
    difference = _difference(
        comparison.report,
        f"build/{DATASET_FILENAME}",
        "/household:employment_income",
    )
    assert (difference["within_tolerance"], difference["outside_tolerance"]) == (1, 0)


@pytest.mark.parametrize("option", ["--absolute-tolerance", "--relative-tolerance"])
def test_a_negative_tolerance_is_refused(tmp_path: Path, option: str) -> None:
    before_root, after_root = _sides(tmp_path)
    with pytest.raises(SystemExit) as refused:
        _compare(tmp_path, before_root, after_root, option, "-0.5")
    assert refused.value.code == 2


@pytest.mark.parametrize(
    ("column", "row", "value"),
    [("wage_income", 1, 500.5), ("occupation_label", 4, "z")],
)
def test_a_changed_person_value_in_a_fixed_format_table_names_its_column(
    tmp_path: Path, column: str, row: int, value: Any
) -> None:
    """A table PyTables stores in blocks is reported by the column the block
    holds, a string column included, with the person's ID."""
    persons = default_persons()
    persons[column] = list(persons[column])
    persons[column][row] = value
    before_root, after_root = _sides(tmp_path, after={"persons": persons})
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    differences = comparison.report["files"][f"build/{DATASET_FILENAME}"]["differences"]
    found = [
        record for record in differences if record["location"] == f"/person:{column}"
    ]
    assert len(found) == 1, differences
    assert found[0]["values_different"] == 1
    assert found[0]["differing_rows"] == [persons["person_id"][row]]
    assert found[0]["row_label"] == "person_id"


def test_weight_files_are_compared_with_household_ids(tmp_path: Path) -> None:
    weights = [1250.5, 980.25, 0.0, 2010.125]
    before_root, after_root = _sides(tmp_path, after={"weights": weights})
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    report = comparison.report
    final = _difference(
        report, "build/final_household_weights.npy", "final_household_weights"
    )
    assert final["values_different"] == 1
    assert final["differing_rows"] == [104]
    assert final["row_label"] == "household_id"
    assert final["largest_absolute_difference"] == pytest.approx(0.125)
    stored = _difference(
        report, "build/microcosm_us_2024_calibration.npz", "household_weight"
    )
    assert stored["values_different"] == 1
    assert stored["differing_rows"] == [104]
    assert report["files"]["build/final_household_weight_ids.npy"]["status"] == (
        "identical"
    )


def test_a_changed_target_value_is_reported_by_field_with_target_names(
    tmp_path: Path,
) -> None:
    targets = default_targets()
    targets[1]["final_estimate"] = 1991.5
    before_root, after_root = _sides(tmp_path, after={"targets": targets})
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    report = comparison.report
    estimate = _difference(
        report, "calibration_diagnostics.json", "targets[*].final_estimate"
    )
    assert estimate["values_compared"] == 3
    assert estimate["values_different"] == 1
    assert estimate["differing_rows"] == ["irs_soi/amount_1@2024"]
    assert estimate["largest_absolute_difference"] == pytest.approx(0.5)
    fit = _difference(report, "build_record.json", "in_sample_fit[*][*]")
    assert fit["values_different"] == 1
    assert fit["differing_rows"] == ["irs_soi/amount_1@2024"]


def test_an_h5_root_attribute_difference_is_reported(tmp_path: Path) -> None:
    before_root, after_root = _sides(
        tmp_path,
        after={
            "root_attributes": {
                "populace_congressional_district_vintage_target": "cd118"
            }
        },
    )
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    difference = _difference(
        comparison.report,
        f"build/{DATASET_FILENAME}",
        "/@populace_congressional_district_vintage_target",
    )
    assert difference["kind"] == "attribute"


def test_a_file_on_one_side_only_is_a_difference(tmp_path: Path) -> None:
    before_root, after_root = _sides(
        tmp_path, after={"extra_files": {"us_new_check.json": "{}"}}
    )
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    assert comparison.report["files"]["us_new_check.json"]["status"] == "only_after"


def test_a_field_on_one_side_only_is_a_difference(tmp_path: Path) -> None:
    def add_field(evidence: dict[str, Any]) -> None:
        evidence["households_checked"] = 4

    before_root, after_root = _sides(tmp_path, after={"evidence_changes": add_field})
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    difference = _difference(
        comparison.report, "us_ssi_take_up.json", "households_checked"
    )
    assert difference["kind"] == "only_after"


# --- What is ignored ----------------------------------------------------------


def _set(path: tuple[str | int, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def change(payload: dict[str, Any]) -> None:
        node: Any = payload
        for key in path[:-1]:
            node = node.setdefault(key, {}) if isinstance(key, str) else node[key]
        node[path[-1]] = value

    return change


@dataclass(frozen=True)
class IgnoredCase:
    rule: str
    side_option: str
    path: tuple[str | int, ...]
    field: str
    file: str


#: One case per ignored field: the field changed on the after side alone.
IGNORED_CASES = (
    IgnoredCase(
        "build", "build_record_changes", ("build",), "build", "build_record.json"
    ),
    IgnoredCase(
        "built_at",
        "build_record_changes",
        ("built_at",),
        "built_at",
        "build_record.json",
    ),
    IgnoredCase(
        "code.git_commit",
        "build_record_changes",
        ("code", "git_commit"),
        "code.git_commit",
        "build_record.json",
    ),
    IgnoredCase(
        "runtime",
        "build_record_changes",
        ("runtime", "torch"),
        "runtime",
        "build_record.json",
    ),
    IgnoredCase(
        "timing",
        "build_record_changes",
        ("timing", "release"),
        "timing",
        "build_record.json",
    ),
    IgnoredCase(
        "staging",
        "build_record_changes",
        ("staging", "upload_attempts"),
        "staging",
        "build_record.json",
    ),
    IgnoredCase(
        "staging_settings",
        "build_record_changes",
        ("staging_settings", "enabled"),
        "staging_settings",
        "build_record.json",
    ),
    IgnoredCase(
        "record_sha256",
        "build_record_changes",
        ("record_sha256",),
        "record_sha256",
        "build_record.json",
    ),
    IgnoredCase(
        "post_export_scoring_plan",
        "build_record_changes",
        ("post_export_scoring_plan", "workers"),
        "post_export_scoring_plan",
        "build_record.json",
    ),
    IgnoredCase(
        "manifest.calibration_runtime",
        "build_record_changes",
        ("manifest", "calibration_runtime", "torch"),
        "manifest.calibration_runtime",
        "build_record.json",
    ),
    IgnoredCase(
        "manifest.target_surface.sha256",
        "build_record_changes",
        ("manifest", "target_surface", "sha256"),
        "manifest.target_surface.sha256",
        "build_record.json",
    ),
    IgnoredCase(
        "files.*.sha256",
        "build_record_changes",
        ("files", "dataset", "sha256"),
        "files.dataset.sha256",
        "build_record.json",
    ),
    IgnoredCase(
        "files.*.path",
        "build_record_changes",
        ("files", "dataset", "path"),
        "files.dataset.path",
        "build_record.json",
    ),
    IgnoredCase(
        "manifest.diagnostics_outcome.sha256",
        "build_record_changes",
        ("manifest", "diagnostics_outcome", "sha256"),
        "manifest.diagnostics_outcome.sha256",
        "build_record.json",
    ),
    IgnoredCase(
        "layout.*",
        "build_record_changes",
        ("layout", "build_dir"),
        "layout.build_dir",
        "build_record.json",
    ),
    IgnoredCase(
        "build.target_compilation.target_materialization_cache",
        "diagnostics_changes",
        ("build", "target_compilation", "target_materialization_cache", "hits"),
        "build.target_compilation.target_materialization_cache",
        "calibration_diagnostics.json",
    ),
    IgnoredCase(
        "build.target_compilation.target_frame_checkpoint",
        "diagnostics_changes",
        ("build", "target_compilation", "target_frame_checkpoint", "status"),
        "build.target_compilation.target_frame_checkpoint",
        "calibration_diagnostics.json",
    ),
    IgnoredCase(
        "build.target_compilation.target_frame_materializer_identity_sha256",
        "diagnostics_changes",
        ("build", "target_compilation", "target_frame_materializer_identity_sha256"),
        "build.target_compilation.target_frame_materializer_identity_sha256",
        "calibration_diagnostics.json",
    ),
    IgnoredCase(
        "**.target_surface.sha256",
        "evidence_changes",
        ("check", "target_surface", "sha256"),
        "check.target_surface.sha256",
        "us_ssi_take_up.json",
    ),
    IgnoredCase(
        "key built_at",
        "evidence_changes",
        ("check", "built_at"),
        "check.built_at",
        "us_ssi_take_up.json",
    ),
    IgnoredCase(
        "key created_at",
        "evidence_changes",
        ("check", "created_at"),
        "check.created_at",
        "us_ssi_take_up.json",
    ),
    IgnoredCase(
        "key generated_at",
        "evidence_changes",
        ("check", "generated_at"),
        "check.generated_at",
        "us_ssi_take_up.json",
    ),
    IgnoredCase(
        "key git_commit",
        "evidence_changes",
        ("check", "git_commit"),
        "check.git_commit",
        "us_ssi_take_up.json",
    ),
    IgnoredCase(
        "key build_commit",
        "evidence_changes",
        ("check", "build_commit"),
        "check.build_commit",
        "us_ssi_take_up.json",
    ),
    IgnoredCase(
        "key source_build_commit",
        "evidence_changes",
        ("check", "source_build_commit"),
        "check.source_build_commit",
        "us_ssi_take_up.json",
    ),
    IgnoredCase(
        "key run_id",
        "evidence_changes",
        ("check", "run_id"),
        "check.run_id",
        "us_ssi_take_up.json",
    ),
    IgnoredCase(
        "key ending _seconds",
        "evidence_changes",
        ("check", "solve_seconds"),
        "check.solve_seconds",
        "us_ssi_take_up.json",
    ),
)


def _rule_names(tool) -> set[str]:
    return (
        {rule.path for rule in tool.IGNORED_FIELDS}
        | {f"key {name}" for name in tool.IGNORED_KEY_NAMES}
        | {f"key ending {suffix}" for suffix in tool.IGNORED_KEY_SUFFIXES}
    )


def test_every_ignored_field_has_a_case() -> None:
    """The ignored fields live in one place in the tool, and each has a case
    below; a field added there without a case fails here."""
    tool = _load_tool()
    assert {case.rule for case in IGNORED_CASES} == _rule_names(tool)
    assert set(tool.IGNORED_KEY_NAMES) == {
        "built_at",
        "created_at",
        "generated_at",
        "git_commit",
        "build_commit",
        "source_build_commit",
        "run_id",
    }
    assert tuple(tool.IGNORED_KEY_SUFFIXES) == ("_seconds",)
    for rule in tool.IGNORED_FIELDS:
        assert rule.reason


@pytest.mark.parametrize(
    "case", IGNORED_CASES, ids=lambda case: case.rule.replace(" ", "_")
)
def test_each_ignored_field_is_ignored_and_listed(
    tmp_path: Path, case: IgnoredCase
) -> None:
    before_root, after_root = _sides(
        tmp_path,
        before={case.side_option: _set(case.path, "before-value")},
        after={case.side_option: _set(case.path, "after-value")},
    )
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 0, comparison.report_text
    listed = [
        entry
        for entry in comparison.report["ignored_differences"]
        if entry["file"] == case.file and entry["field"] == case.field
    ]
    assert len(listed) == 1, comparison.report["ignored_differences"]
    assert listed[0]["rule"] == case.rule
    assert listed[0]["reason"]


def test_a_time_under_another_name_is_compared(tmp_path: Path) -> None:
    """Only the named fields are ignored: a time under any other name is a
    difference until someone names it."""
    before_root, after_root = _sides(
        tmp_path,
        before={"evidence_changes": _set(("check", "finished_at"), "10:00")},
        after={"evidence_changes": _set(("check", "finished_at"), "18:30")},
    )
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    difference = _difference(
        comparison.report, "us_ssi_take_up.json", "check.finished_at"
    )
    assert difference["values_different"] == 1


def test_paths_compare_after_each_side_s_folders_become_placeholders(
    tmp_path: Path,
) -> None:
    """A path into a side's own run folder, build folder or worktree, or
    holding its release ID, compares equal; a path to another input does
    not."""
    before_root, after_root = _sides(
        tmp_path,
        after={"evidence_changes": _set(("check", "feed"), "/inputs/feed-v2.jsonl")},
        before={"evidence_changes": _set(("check", "feed"), "/inputs/feed-v1.jsonl")},
    )
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    report = comparison.report
    differences = report["files"]["us_ssi_take_up.json"]["differences"]
    assert [record["location"] for record in differences] == ["check.feed"]
    assert report["files"]["calibration_diagnostics.json"]["status"] == "identical"


# --- What is refused ----------------------------------------------------------


def test_two_runs_on_different_samples_are_refused(tmp_path: Path) -> None:
    before_root, after_root = _sides(tmp_path, after={"sample_sha256": "7" * 64})
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 2
    report = comparison.report
    assert report["verdict"] == "refused"
    assert any("sample" in refusal for refusal in report["refusals"])
    assert report["files"] == {}


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ({"threads": 4}, {"threads": 8}, "thread"),
        (
            {"threads": 4, "side_record": False},
            {"threads": 8, "side_record": False},
            "thread",
        ),
        (
            {},
            {"build_record_changes": _set(("manifest", "calibration_runtime"), None)},
            "thread",
        ),
    ],
    ids=["side_records", "build_records", "unrecorded"],
)
def test_thread_settings_that_differ_or_are_unrecorded_are_refused(
    tmp_path: Path, before: dict[str, Any], after: dict[str, Any], reason: str
) -> None:
    before_root, after_root = _sides(tmp_path, before=before, after=after)
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 2
    assert any(reason in refusal for refusal in comparison.report["refusals"])


@pytest.mark.parametrize(
    ("after", "refused"),
    [
        ({"operating_system": "Linux"}, True),
        ({"architecture": "x86_64"}, True),
        ({"cpu_model": "Apple M4"}, False),
    ],
    ids=["operating_system", "architecture", "cpu_model"],
)
def test_runs_on_other_systems_are_refused_and_another_cpu_model_is_a_warning(
    tmp_path: Path, after: dict[str, Any], refused: bool
) -> None:
    before_root, after_root = _sides(tmp_path, after=after)
    comparison = _compare(tmp_path, before_root, after_root)
    report = comparison.report
    if refused:
        assert comparison.exit_code == 2
        assert report["refusals"]
    else:
        assert comparison.exit_code == 0, comparison.report_text
        assert any("CPU model" in warning for warning in report["warnings"])


def test_a_side_without_its_record_is_compared_with_a_warning(tmp_path: Path) -> None:
    """A run this tool did not start has no side record: its thread count is
    read from its build record, and its system is unknown."""
    before_root, after_root = _sides(tmp_path, before={"side_record": False})
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 0, comparison.report_text
    assert any(
        "before_after_side.json" in warning for warning in comparison.report["warnings"]
    )


def test_a_build_that_failed_its_release_checks_is_compared_with_a_warning(
    tmp_path: Path,
) -> None:
    before_root, after_root = _sides(tmp_path, after={"release_gates_failed": True})
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 0, comparison.report_text
    assert any("release" in warning for warning in comparison.report["warnings"])


def test_a_side_without_a_sample_record_is_refused(tmp_path: Path) -> None:
    before_root, after_root = _sides(tmp_path)
    (after_root / "ROUTE_A_SAMPLED.json").unlink()
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 2
    assert any(
        "ROUTE_A_SAMPLED.json" in refusal for refusal in comparison.report["refusals"]
    )


# --- The summary --------------------------------------------------------------


def test_the_summary_names_what_differs(tmp_path: Path) -> None:
    targets = default_targets()
    targets[0]["final_estimate"] = 996.0
    before_root, after_root = _sides(
        tmp_path,
        after={
            "households": _changed("employment_income", 0, 1234.75),
            "targets": targets,
        },
    )
    comparison = _compare(tmp_path, before_root, after_root)
    assert comparison.exit_code == 1
    summary = comparison.summary
    assert "different" in summary.lower()
    assert f"build/{DATASET_FILENAME}" in summary
    assert "/household:employment_income" in summary
    assert "targets[*].final_estimate" in summary
    assert "runtime" in summary
