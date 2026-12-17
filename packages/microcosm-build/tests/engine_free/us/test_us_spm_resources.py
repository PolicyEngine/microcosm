import json

import pandas as pd
import pytest

from microcosm.build.us_runtime.spm_resources import (
    spm_resource_diagnostics,
    write_spm_resource_diagnostics,
)


def test_spm_resource_diagnostics_reports_validation_only_payload() -> None:
    frame = pd.DataFrame(
        {
            "resources": [9_000.0, 40_000.0, -500.0],
            "threshold": [15_000.0, 30_000.0, 10_000.0],
            "weight": [2.0, 3.0, 1.0],
            "state": ["CA", "CA", "NY"],
        }
    )

    diagnostics = spm_resource_diagnostics(
        frame,
        resource_column="resources",
        threshold_column="threshold",
        weight_column="weight",
        group_columns=("state",),
        validation_references={"census_cps_spm": {"classification": "validation_only"}},
    )

    assert diagnostics["classification"] == "validation_only"
    assert diagnostics["population"] == 6.0
    assert diagnostics["below_spm_threshold_count"] == 3.0
    assert diagnostics["below_spm_threshold_rate"] == pytest.approx(0.5)
    assert diagnostics["negative_resources"]["count"] == 1.0
    assert diagnostics["negative_resources"]["minimum"] == -500.0
    assert diagnostics["groups"]["state"]["CA"]["below_spm_threshold_count"] == 2.0
    assert diagnostics["validation_references"]["census_cps_spm"] == {
        "classification": "validation_only"
    }


def test_spm_resource_diagnostics_requires_positive_finite_rows() -> None:
    frame = pd.DataFrame({"resources": [1.0], "threshold": [2.0], "weight": [0.0]})
    with pytest.raises(ValueError, match="positive-weight finite rows"):
        spm_resource_diagnostics(
            frame,
            resource_column="resources",
            threshold_column="threshold",
            weight_column="weight",
        )


def test_spm_resource_diagnostics_ignores_invalid_rows_in_counts() -> None:
    frame = pd.DataFrame(
        {
            "resources": [9_000.0, 40_000.0, 1_000.0, 2_000.0],
            "threshold": [15_000.0, 30_000.0, 10_000.0, float("nan")],
            "weight": [2.0, 3.0, float("nan"), 5.0],
        }
    )

    diagnostics = spm_resource_diagnostics(
        frame,
        resource_column="resources",
        threshold_column="threshold",
        weight_column="weight",
    )

    assert diagnostics["population"] == 5.0
    assert diagnostics["below_spm_threshold_count"] == 2.0
    assert diagnostics["below_spm_threshold_rate"] == pytest.approx(0.4)
    assert diagnostics["negative_resources"]["count"] == 0.0


@pytest.mark.parametrize(
    "invalid_row",
    [
        pytest.param(None, id="valid-only"),
        pytest.param((-200.0, float("nan"), 1.0), id="nan-threshold"),
        pytest.param((-200.0, float("inf"), 1.0), id="infinite-threshold"),
        pytest.param((-200.0, 50.0, 0.0), id="zero-weight"),
        pytest.param((-200.0, 50.0, -1.0), id="negative-weight"),
        pytest.param((-200.0, 50.0, float("nan")), id="nan-weight"),
        pytest.param((-200.0, 50.0, float("inf")), id="infinite-weight"),
    ],
)
def test_spm_resource_diagnostics_weights_valid_negative_resources(
    invalid_row: tuple[float, float, float] | None,
) -> None:
    frame = pd.DataFrame(
        {
            "resources": [-100.0, -40.0, 0.0, 200.0],
            "threshold": [50.0, 50.0, 50.0, 50.0],
            "weight": [2.0, 3.0, 5.0, 10.0],
        }
    )
    if invalid_row is not None:
        frame.loc[len(frame)] = invalid_row

    diagnostics = spm_resource_diagnostics(
        frame,
        resource_column="resources",
        threshold_column="threshold",
        weight_column="weight",
    )

    assert diagnostics["classification"] == "validation_only"
    assert diagnostics["population"] == 20.0
    negative = diagnostics["negative_resources"]
    assert negative["count"] == 5.0
    assert negative["share"] == 0.25
    assert negative["minimum"] == -100.0
    assert negative["total_negative_mass"] == -320.0


def test_spm_resource_diagnostics_excludes_zero_from_negative_resources() -> None:
    frame = pd.DataFrame(
        {
            "resources": [0.0, 200.0],
            "threshold": [50.0, 50.0],
            "weight": [5.0, 10.0],
        }
    )

    diagnostics = spm_resource_diagnostics(
        frame,
        resource_column="resources",
        threshold_column="threshold",
        weight_column="weight",
    )

    negative = diagnostics["negative_resources"]
    assert negative["count"] == 0.0
    assert negative["share"] == 0.0
    assert negative["total_negative_mass"] == 0.0


def test_write_spm_resource_diagnostics_writes_strict_json(tmp_path) -> None:
    payload = {"schema_version": 1, "classification": "validation_only"}
    path = write_spm_resource_diagnostics(payload, tmp_path / "spm.json")
    assert json.loads(path.read_text()) == payload
