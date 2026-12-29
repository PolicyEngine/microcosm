"""The UK releases' stored-build readers: each one's weights, cap and target set."""

from __future__ import annotations

import json
from importlib.resources import files

import numpy as np
import pytest

from microcosm.build.stored_target_comparison import (
    StoredComparisonInputs,
    compare_stored_builds,
)
from microcosm.build.uk_runtime import stored_builds
from microcosm.build.uk_runtime.ledger_targets import (
    UK_CALIBRATION_LINES,
    uk_contract_target_calibration_lines,
    uk_off_calibration_line_target_ids,
    uk_registry_on_calibration_line,
)
from microcosm.build.uk_runtime.local_doctrine import (
    UK_LOCAL_TARGET_LOSS_CAP,
    UK_LOCAL_TARGET_WEIGHT_RULE,
)
from microcosm.build.uk_runtime.national_doctrine import (
    UK_NATIONAL_TARGET_LOSS_CAP,
    UK_NATIONAL_TARGET_WEIGHT_RULE,
    uk_national_target_loss_weights,
)
from microcosm.build.uk_runtime.target_weights import (
    uk_target_loss_weights_for_rows,
    uk_target_rows,
)
from microcosm.calibrate import TargetRegistry, TargetSpec
from test_support.microcosm_build.stored_build_fixtures import (
    UK_LOCAL_ONLY_TARGET,
    UK_NATIONAL_ONLY_TARGET,
    uk_local_area_rows,
    uk_national_rows,
    write_uk_local_area_build,
    write_uk_national_build,
)

NATIONAL_CURRENT = "uk-national-20261101T000000Z"
NATIONAL_CANDIDATE = "uk-national-20261201T000000Z"
LOCAL_CURRENT = "uk-dense-20261101T000000Z"
LOCAL_CANDIDATE = "uk-dense-20261201T000000Z"
LOCAL_AREA_TYPES = ("constituency", "la", "brma")


def _compare(inputs):
    return compare_stored_builds(
        inputs.candidate,
        inputs.reference,
        weigh=inputs.weigh,
        weighting=inputs.weighting,
        loss_cap=inputs.loss_cap,
        blocking_subset=inputs.blocking_subset,
        sensitivity_caps=inputs.sensitivity_caps,
        limits=inputs.limits,
        run_metadata=inputs.run_metadata,
    )


def _stored_rows(folder):
    return json.loads((folder / "calibration_diagnostics.json").read_text())["targets"]


def _national_pair(tmp_path, *, candidate_rows=None):
    current = write_uk_national_build(
        tmp_path, NATIONAL_CURRENT, uk_national_rows(0.03)
    )
    candidate = write_uk_national_build(
        tmp_path,
        NATIONAL_CANDIDATE,
        uk_national_rows(0.01) if candidate_rows is None else candidate_rows,
    )
    return candidate, current


def _local_pair(tmp_path, *, candidate_rows=None, candidate_levels=None):
    current = write_uk_local_area_build(
        tmp_path, LOCAL_CURRENT, uk_local_area_rows(0.03)
    )
    candidate = write_uk_local_area_build(
        tmp_path,
        LOCAL_CANDIDATE,
        uk_local_area_rows(0.01) if candidate_rows is None else candidate_rows,
        geography_levels=candidate_levels,
    )
    return candidate, current


def _contract_targets():
    document = json.loads(
        files("microcosm.build.uk").joinpath("uk_population_targets.json").read_text()
    )
    return document["targets"]


def test_off_calibration_line_target_ids_agree_with_the_registry_selection():
    targets = _contract_targets()
    restricted = sorted(
        target["target_id"] for target in targets if target.get("calibration_lines")
    )
    unrestricted = [
        target["target_id"] for target in targets if not target.get("calibration_lines")
    ][:3]
    registry = TargetRegistry(
        [
            TargetSpec(
                name=target_id,
                entity="household",
                value=1.0,
                measure="fixture",
                period=2025,
                source="fixture",
                family="fixture",
                metadata={"contract_target_id": target_id},
            )
            for target_id in [*restricted, *unrestricted]
        ],
        country="uk",
    )

    for mode in UK_CALIBRATION_LINES:
        expected = frozenset(
            target["target_id"]
            for target in targets
            if mode not in uk_contract_target_calibration_lines(target)
        )
        off = uk_off_calibration_line_target_ids(mode)
        _, receipt = uk_registry_on_calibration_line(registry, line=mode)

        assert isinstance(off, frozenset)
        assert off == expected
        assert receipt["dropped_target_ids"] == sorted(off & set(restricted))
        assert not off & set(unrestricted)
    assert UK_LOCAL_ONLY_TARGET in uk_off_calibration_line_target_ids("national")
    assert UK_NATIONAL_ONLY_TARGET in uk_off_calibration_line_target_ids("local")
    with pytest.raises(ValueError, match="unknown UK calibration line"):
        uk_off_calibration_line_target_ids("regional")


def test_national_reader_weighs_by_loss_family_and_caps_at_ten(tmp_path):
    candidate, current = _national_pair(tmp_path)

    inputs = stored_builds.uk_national_comparison_inputs(candidate, current)
    weights = inputs.weigh(inputs.candidate.targets)

    rows = _stored_rows(candidate)
    expected = uk_national_target_loss_weights(
        [row["registry"]["family"] for row in rows],
        rule=UK_NATIONAL_TARGET_WEIGHT_RULE,
        contract_target_ids=[row["metadata"]["contract_target_id"] for row in rows],
    )
    assert isinstance(inputs, StoredComparisonInputs)
    np.testing.assert_array_equal(weights, expected)
    described = inputs.weighting()
    assert described["rule"] == UK_NATIONAL_TARGET_WEIGHT_RULE
    assert described["same_weights_from_reference_rows"] is True
    assert inputs.loss_cap == UK_NATIONAL_TARGET_LOSS_CAP == 10.0
    assert inputs.sensitivity_caps == ()
    assert _compare(inputs)["surface"]["compared"] == len(rows)


def test_national_reader_keeps_the_national_mode_of_the_calibration_line_product(
    tmp_path,
):
    candidate, current = _national_pair(tmp_path)

    inputs = stored_builds.uk_national_comparison_inputs(candidate, current)

    assert inputs.blocking_subset["product"] == "calibration_line"
    assert inputs.blocking_subset["mode"] == "national"
    for row in inputs.candidate.targets:
        contract_target = row.name.rsplit(".", 1)[0]
        assert row.level in {"country", "region"}
        assert row.area == row.name.rsplit(".", 1)[1]
        assert row.parent_area is None
        assert row.blocking_clause == (
            None if contract_target == UK_LOCAL_ONLY_TARGET else "compiled:on_line"
        )


def test_local_area_reader_weighs_local_and_national_rows_by_the_local_rule(
    tmp_path,
):
    candidate, current = _local_pair(tmp_path)

    inputs = stored_builds.uk_local_area_comparison_inputs(candidate, current)
    weights = inputs.weigh(inputs.candidate.targets)

    rows = _stored_rows(candidate)
    local = ["area_type" in row["metadata"] for row in rows]
    expected = uk_target_loss_weights_for_rows(
        uk_target_rows(
            [row["name"] for row in rows],
            [
                row["metadata"]
                if is_local
                else {**row["metadata"], "family": row["registry"]["family"]}
                for row, is_local in zip(rows, local, strict=True)
            ],
            [row["target"] for row in rows],
            local=local,
        ),
        rule=UK_LOCAL_TARGET_WEIGHT_RULE,
    )
    np.testing.assert_allclose(weights, expected, rtol=0, atol=0)
    described = inputs.weighting()
    assert described["rule"] == UK_LOCAL_TARGET_WEIGHT_RULE
    assert described["same_weights_from_reference_rows"] is True
    assert inputs.loss_cap == UK_LOCAL_TARGET_LOSS_CAP == 10.0
    assert _compare(inputs)["surface"]["compared"] == len(rows)


def test_local_area_reader_tests_a_local_row_at_the_level_its_area_type_names(
    tmp_path,
):
    candidate, current = _local_pair(tmp_path)

    inputs = stored_builds.uk_local_area_comparison_inputs(candidate, current)

    assert inputs.blocking_subset["product"] == "full"
    assert inputs.blocking_subset["mode"] == "levels"
    by_name = {row.name: row for row in inputs.candidate.targets}
    for row in _stored_rows(candidate):
        stored = by_name[row["target_name"]]
        metadata = row["metadata"]
        assert stored.parent_area is None
        if metadata.get("area_type") in LOCAL_AREA_TYPES:
            assert stored.level == metadata["area_type"]
            assert stored.area == metadata["area_code"]
            assert stored.blocking_clause == f"compiled:{metadata['area_type']}"
            continue
        assert stored.level == metadata["ledger_geography_level"]
        assert stored.area == metadata["ledger_geography_id"]
        # The national rows the calibration_line product's mode local keeps.
        assert stored.blocking_clause == (
            None
            if metadata["contract_target_id"] == UK_NATIONAL_ONLY_TARGET
            else f"compiled:{stored.level}"
        )


def test_local_area_reader_keeps_only_the_levels_the_build_requested(tmp_path):
    candidate, current = _local_pair(
        tmp_path, candidate_levels=("constituency", "country", "region")
    )

    inputs = stored_builds.uk_local_area_comparison_inputs(candidate, current)

    kept = {
        row.level for row in inputs.candidate.targets if row.blocking_clause is not None
    }
    left_out = {
        row.level for row in inputs.candidate.targets if row.blocking_clause is None
    }
    assert kept == {"constituency", "country", "region"}
    assert {"la", "brma"} <= left_out
    assert inputs.blocking_subset["geography_levels"] == [
        "constituency",
        "country",
        "region",
    ]


def _without_model_figures(rows, index):
    rows = [dict(row) for row in rows]
    rows[index] = {**rows[index], "final_estimate": None, "relative_error": None}
    return rows


@pytest.mark.parametrize("release", ["national", "local_area"])
def test_a_row_stored_without_model_figures_is_left_out_and_listed(tmp_path, release):
    if release == "national":
        rows = _without_model_figures(uk_national_rows(0.01), 3)
        candidate, current = _national_pair(tmp_path, candidate_rows=rows)
        inputs = stored_builds.uk_national_comparison_inputs(candidate, current)
    else:
        rows = _without_model_figures(uk_local_area_rows(0.01), 0)
        candidate, current = _local_pair(tmp_path, candidate_rows=rows)
        inputs = stored_builds.uk_local_area_comparison_inputs(candidate, current)
    withheld = next(row for row in rows if row["final_estimate"] is None)

    names = {row.name for row in inputs.candidate.targets}
    assert withheld["target_name"] not in names
    assert len(names) == len(rows) - 1
    assert len(inputs.reference.targets) == len(rows)
    listed = [limit for limit in inputs.limits if "without model figures" in limit]
    assert len(listed) == 1
    assert "candidate" in listed[0]
    assert withheld["name"] in listed[0]
    payload = _compare(inputs)
    assert payload["surface"]["only_in_reference"]["count"] == 1


def _change_digest(folder):
    path = folder / "calibration_diagnostics.json"
    path.write_bytes(path.read_bytes() + b"\n")


def test_readers_refuse_a_pair_they_cannot_read(tmp_path):
    candidate, current = _national_pair(tmp_path / "national")
    local_candidate, local_current = _local_pair(tmp_path / "local")

    assert issubclass(stored_builds.ComparisonInputError, ValueError)
    with pytest.raises(stored_builds.ComparisonInputError, match="belongs to release"):
        stored_builds.uk_national_comparison_inputs(local_candidate, current)
    with pytest.raises(stored_builds.ComparisonInputError, match="belongs to release"):
        stored_builds.uk_local_area_comparison_inputs(candidate, local_current)
    with pytest.raises(stored_builds.ComparisonInputError, match="both"):
        stored_builds.uk_national_comparison_inputs(candidate, candidate)
    with pytest.raises(stored_builds.ComparisonInputError, match="both"):
        stored_builds.uk_local_area_comparison_inputs(local_candidate, local_candidate)
    _change_digest(candidate)
    _change_digest(local_candidate)
    with pytest.raises(stored_builds.ComparisonInputError, match="release manifest"):
        stored_builds.uk_national_comparison_inputs(candidate, current)
    with pytest.raises(stored_builds.ComparisonInputError, match="release manifest"):
        stored_builds.uk_local_area_comparison_inputs(local_candidate, local_current)
