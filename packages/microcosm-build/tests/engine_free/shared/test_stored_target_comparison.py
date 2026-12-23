"""The country-neutral comparison of two builds' stored per-target results."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from microcosm.build.stored_target_comparison import (
    LEFT_OUT_IDENTITY_DIFFERS,
    LEFT_OUT_TARGET_VALUE_DIFFERS,
    NO_ROW_OF_THIS_NAME,
    NO_ROWS_AT_FAMILY_AND_LEVEL,
    AreaEffectiveSampleSize,
    HeldOutResults,
    HeldOutTarget,
    StoredBuild,
    StoredTarget,
    compare_stored_builds,
    render_markdown,
)
from microcosm.calibrate import relative_error_loss


def _row(
    name,
    target,
    estimate,
    *,
    family="soi",
    level="state",
    area="01",
    parent="01",
    clause="compiled:soi",
):
    return StoredTarget(
        name=name,
        period=2024,
        family=family,
        level=level,
        area=area,
        parent_area=parent,
        target=float(target),
        estimate=float(estimate),
        blocking_clause=clause,
    )


def _equal_weights(rows):
    return np.ones(len(rows))


def _compare(
    candidate_rows, reference_rows, *, candidate=None, reference=None, **kwargs
):
    options = {
        "weigh": _equal_weights,
        "weighting": {"name": "equal weights"},
        "loss_cap": 1.0,
        "blocking_subset": {"mode": "test"},
    }
    options.update(kwargs)
    return compare_stored_builds(
        candidate or StoredBuild("candidate-build", tuple(candidate_rows)),
        reference or StoredBuild("reference-build", tuple(reference_rows)),
        **options,
    )


def test_every_row_is_compared_or_listed_with_its_reason():
    candidate = [
        _row("a", 100, 105),
        _row("b", 200, 190),
        _row("changed", 50, 50),
        _row("moved", 10, 10, level="district", area="0101"),
        _row("new_name", 7, 7),
        _row("new_cell", 9, 9, family="acs", level="county", area="01001"),
    ]
    reference = [
        _row("a", 100, 110),
        _row("b", 200, 200),
        _row("changed", 60, 59),
        _row("moved", 10, 10),
        _row("old_name", 8, 8),
    ]

    payload = _compare(candidate, reference)
    surface = payload["surface"]

    assert surface["compared"] == 2
    assert surface["left_out"]["by_reason"] == {
        LEFT_OUT_IDENTITY_DIFFERS: 1,
        LEFT_OUT_TARGET_VALUE_DIFFERS: 1,
    }
    changed = next(
        row for row in surface["left_out"]["rows"] if row["name"] == "changed"
    )
    assert (changed["candidate_target"], changed["reference_target"]) == (50.0, 60.0)
    assert surface["only_in_candidate"]["by_reason"] == {
        NO_ROW_OF_THIS_NAME: 1,
        NO_ROWS_AT_FAMILY_AND_LEVEL: 1,
    }
    assert [row["name"] for row in surface["only_in_reference"]["rows"]] == ["old_name"]
    for side, rows in (("candidate", candidate), ("reference", reference)):
        accounted = (
            surface["compared"]
            + surface["left_out"]["count"]
            + surface[f"only_in_{side}"]["count"]
        )
        assert accounted == len(rows)


def test_a_row_set_aside_for_its_identity_says_whether_its_values_match():
    candidate = [
        _row("a", 100, 105),
        _row("moved", 10, 10, level="district", area="0101"),
        _row("moved_and_changed", 10, 10, level="district", area="0102"),
    ]
    reference = [
        _row("a", 100, 110),
        _row("moved", 10, 10),
        _row("moved_and_changed", 12, 12),
    ]

    rows = {
        row["name"]: row
        for row in _compare(candidate, reference)["surface"]["left_out"]["rows"]
    }

    assert {row["reason"] for row in rows.values()} == {LEFT_OUT_IDENTITY_DIFFERS}
    assert rows["moved"]["target_values_match"] is True
    assert rows["moved_and_changed"]["target_values_match"] is False


def test_both_builds_are_scored_on_one_yardstick_from_the_compared_rows():
    seen = []

    def weigh(rows):
        seen.append([row.name for row in rows])
        return np.asarray([1.0 if row.target == 100 else 3.0 for row in rows])

    candidate = [_row("a", 100, 105), _row("b", 200, 190), _row("only", 5, 5)]
    reference = [_row("a", 100, 110), _row("b", 200, 200)]

    payload = _compare(candidate, reference, weigh=weigh)
    loss = payload["comparison"]["weighted_loss"]

    assert seen == [["a", "b"]]
    targets = np.asarray([100.0, 200.0])
    weights = np.asarray([1.0, 3.0])
    assert loss["candidate"] == pytest.approx(
        relative_error_loss(
            np.asarray([105.0, 190.0]),
            targets,
            target_loss_weights=weights,
            target_loss_cap=1.0,
        )
    )
    assert loss["reference"] == pytest.approx(
        relative_error_loss(
            np.asarray([110.0, 200.0]),
            targets,
            target_loss_weights=weights,
            target_loss_cap=1.0,
        )
    )
    assert loss["candidate"] == pytest.approx(0.05)
    assert loss["reference"] == pytest.approx(0.025)
    per_target = payload["comparison"]["per_target_absolute_relative_error"]
    assert (
        per_target["candidate_lower_count"],
        per_target["reference_lower_count"],
    ) == (
        1,
        1,
    )
    assert payload["comparison"]["candidate_worse_on"]["levels"][0]["group"] == "state"


@pytest.mark.parametrize(
    "weights",
    [np.ones(3), np.zeros(2), np.asarray([1.0, -1.0]), np.asarray([1.0, math.nan])],
)
def test_weights_must_be_nonnegative_finite_aligned_and_have_mass(weights):
    rows = [_row("a", 100, 105), _row("b", 200, 190)]
    with pytest.raises(ValueError, match="nonnegative finite weight"):
        _compare(rows, rows, weigh=lambda _rows: weights)


def test_comparison_counts_zero_weight_rows_apart():
    candidate = [_row("a", 100, 105), _row("b", 100, 140), _row("c", 0, 4)]
    reference = [_row("a", 100, 120), _row("b", 100, 100), _row("c", 0, 4)]
    payload = _compare(candidate, reference, weigh=lambda rows: np.array([1, 0, 1]))
    assert payload["schema_version"] == 2
    assert "Training rows are in-sample for both builds" in render_markdown(payload)
    comparison = payload["comparison"]
    totals = comparison["entire_compared_surface"]
    assert totals["within_tolerance_share"]["candidate"] == 1
    assert totals["within_tolerance_share"]["reference"] == 0
    assert totals["weighted_loss"]["candidate"] == pytest.approx(0.525)
    family = comparison["by_family"]["soi"]
    assert family["candidate_within_tolerance_share"] == 1
    assert family["zero_target_count"] == 1
    assert family["candidate_median_absolute_relative_error"] == pytest.approx(0.05)
    assert family["reference_median_absolute_relative_error"] == pytest.approx(0.2)
    for scope in (totals, comparison["blocking_subset"]["totals"], family):
        assert scope["training_target_count"] == 2
        assert scope["within_tolerance_target_count"] == 1
        assert scope["candidate_lower_count"] == scope["equal_count"] == 1
        assert scope["reference_lower_count"] == 0
        measured = scope["zero_weight"]
        assert measured["target_count"] == measured["reference_lower_count"] == 1
        assert measured["candidate_within_tolerance_share"] == 0
        assert measured["reference_within_tolerance_share"] == 1
    per_target = comparison["per_target_absolute_relative_error"]
    assert per_target["reference_lower_count"] == 0
    assert per_target["zero_weight"]["reference_lower_count"] == 1
    assert len(per_target["targets"]) == 3
    rules = {
        r["rule"]: r for r in comparison["candidate_rules"]["entire_compared_surface"]
    }
    assert rules["within_tolerance_share_not_lower"]["judged_on_rows"] == 1
    assert rules["majority_of_rows_closer"]["judged_on_rows"] == 2
    assert rules["majority_of_rows_closer"]["would_pass"]
    assert "1 zero-weight" in render_markdown(payload)


def test_a_zero_weight_subset_reports_fit_without_a_loss_or_verdict():
    rows = [
        _row("a", 100, 100, clause=None),
        _row("b", 100, 100, family="jct", area="02", parent="02"),
    ]
    payload = _compare(
        rows, rows, weigh=lambda rows: np.array([1, 0]), sensitivity_caps=(2,)
    )
    comparison = payload["comparison"]
    totals = comparison["blocking_subset"]["totals"]
    assert totals["weighted_loss"]["candidate"] is None
    assert totals["zero_weight"]["equal_count"] == 1
    assert comparison["candidate_rules"]["blocking_subset"] == []
    group = comparison["by_family"]["jct"]
    assert group["candidate_loss"] is None
    assert group["candidate_median_absolute_relative_error"] is None
    assert group["reference_median_absolute_relative_error"] is None
    markdown = render_markdown(payload)
    assert "No training rows" in markdown
    assert "equal in 1, no loss in 1" in markdown


def test_weighting_description_may_be_read_after_the_weights():
    state = {}

    def weigh(rows):
        state["rows"] = len(rows)
        return np.ones(len(rows))

    rows = [_row("a", 100, 105)]
    payload = _compare(
        rows, rows, weigh=weigh, weighting=lambda: {"rows": state["rows"]}
    )

    assert payload["yardstick"]["weighting"] == {"rows": 1}


def test_the_blocking_subset_keeps_its_own_totals_and_disagreements():
    candidate = [
        _row("kept", 100, 120),
        _row("not_kept", 100, 101, clause=None),
        _row("disputed", 100, 100, clause=None),
        _row("kept_only_here", 5, 5),
    ]
    reference = [
        _row("kept", 100, 110),
        _row("not_kept", 100, 150, clause=None),
        _row("disputed", 100, 100),
    ]

    blocking = _compare(candidate, reference)["comparison"]["blocking_subset"]

    assert blocking["compared"] == 1
    assert blocking["not_in_subset_compared"] == 2
    assert blocking["totals"]["weighted_loss"]["candidate"] == pytest.approx(0.2)
    assert blocking["totals"]["weighted_loss"]["reference"] == pytest.approx(0.1)
    assert blocking["not_comparable"] == {
        "left_out": 0,
        "only_in_candidate": 1,
        "only_in_reference": 0,
    }
    assert [row["name"] for row in blocking["membership_disagreements"]] == ["disputed"]


def test_candidate_rules_are_recorded_and_none_is_applied():
    payload = _compare([_row("a", 100, 110.3)], [_row("a", 100, 110)])
    comparison = payload["comparison"]

    assert comparison["decision"] == "owner_decides"
    assert comparison["no_threshold_applied"] is True
    assert comparison["candidate_rules"]["applied"] is False
    rules = {
        rule["rule"]: rule["would_pass"]
        for rule in comparison["candidate_rules"]["entire_compared_surface"]
    }
    assert rules == {
        "strictly_lower_total_loss": False,
        "total_loss_within_1pct": False,
        "total_loss_within_2pct": False,
        "total_loss_within_5pct": True,
        "total_loss_within_10pct": True,
        "within_tolerance_share_not_lower": False,
        "majority_of_rows_closer": False,
        "no_family_worse": False,
        "no_level_worse": False,
    }
    # A verdict names the rows it is judged on, not rows it fails on.
    assert (
        "- `strictly_lower_total_loss`: would not pass, judged on 1 of the 1 rows "
        "that either build has (100.0%). It passes when"
    ) in render_markdown(payload)


def test_each_rule_verdict_shows_the_rows_it_rests_on():
    candidate = [
        _row("a", 100, 105),
        _row("b", 200, 190),
        _row("changed", 50, 50),
        _row("new", 10, 10),
        _row("outside", 30, 30, clause=None),
    ]
    reference = [
        _row("a", 100, 110),
        _row("b", 200, 210),
        _row("changed", 60, 60),
        _row("old", 20, 20),
        _row("outside", 30, 31, clause=None),
    ]

    payload = _compare(candidate, reference)

    base = payload["comparison"]["candidate_rules"]["compared_share"]
    # Compared: a, b and outside; left out: changed; held by one build: new, old.
    assert base["entire_compared_surface"] == {"compared": 3, "rows": 6, "share": 0.5}
    # The declared set holds all of them but outside.
    assert base["blocking_subset"] == {"compared": 2, "rows": 5, "share": 0.4}
    rules = payload["comparison"]["candidate_rules"]
    # With no zero target, every verdict is judged on all the compared rows.
    assert {rule["judged_on_rows"] for rule in rules["blocking_subset"]} == {2}
    assert {rule["judged_on_rows"] for rule in rules["entire_compared_surface"]} == {3}
    markdown = render_markdown(payload)
    assert (
        "- `strictly_lower_total_loss`: would pass, judged on 2 of the 5 rows of "
        "the declared set that either build has (40.0%)."
    ) in markdown
    assert (
        "- `strictly_lower_total_loss`: would pass, judged on 3 of the 6 rows that "
        "either build has (50.0%)."
    ) in markdown
    verdicts = [line for line in markdown.splitlines() if line.startswith("- `")]
    assert len(verdicts) == len(rules["blocking_subset"]) + len(
        rules["entire_compared_surface"]
    )
    assert all(", judged on " in line for line in verdicts)
    assert all("). It passes when " in line for line in verdicts)


def test_zero_target_rows_stay_out_of_the_shares_and_medians():
    # A zero target's error is the raw delta: 0.05 here, which a share within
    # 10% would count if it were a relative error.
    candidate = [_row("a", 100, 105), _row("zero", 0, 0.05), _row("b", 100, 150)]
    reference = [_row("a", 100, 130), _row("zero", 0, 0.5), _row("b", 100, 104)]

    payload = _compare(candidate, reference)

    comparison = payload["comparison"]
    totals = comparison["entire_compared_surface"]
    assert totals["target_count"] == 3
    assert totals["zero_target_count"] == 1
    assert totals["within_tolerance_share"]["candidate"] == pytest.approx(0.5)
    assert totals["within_tolerance_share"]["reference"] == pytest.approx(0.5)
    (level,) = comparison["by_level"].values()
    assert level["zero_target_count"] == 1
    assert level["candidate_median_absolute_relative_error"] == pytest.approx(0.275)
    assert level["reference_median_absolute_relative_error"] == pytest.approx(0.17)
    # The loss keeps the row, scaled by max(|target|, 1).
    expected = relative_error_loss(
        np.array([105.0, 0.05, 150.0]),
        np.array([100.0, 0.0, 100.0]),
        target_loss_weights=np.ones(3),
        target_loss_cap=1.0,
    )
    assert totals["weighted_loss"]["candidate"] == pytest.approx(expected)
    # The rule on the share within 10% is judged on the two nonzero targets;
    # the others on all three compared rows.
    judged = {
        rule["rule"]: rule["judged_on_rows"]
        for rule in comparison["candidate_rules"]["entire_compared_surface"]
    }
    assert judged["within_tolerance_share_not_lower"] == 2
    assert judged["majority_of_rows_closer"] == 3
    assert judged["strictly_lower_total_loss"] == 3
    markdown = render_markdown(payload)
    assert "(of the rows with a nonzero target; zero-target rows left out: 1)" in (
        markdown
    )
    assert (
        "- `within_tolerance_share_not_lower`: would pass, judged on 2 of the 3 "
        "rows that either build has (66.7%; zero-target rows left out: 1)."
    ) in markdown
    assert (
        "- `majority_of_rows_closer`: would pass, judged on 3 of the 3 rows that "
        "either build has (100.0%)."
    ) in markdown


def test_held_out_zero_target_rows_stay_out_of_the_errors_and_shares():
    # Row z's error is its raw delta, 0.05, which a share within 10% would count.
    held_out = _held_out(
        _held_row("a", 100, 105, baseline=130),
        _held_row("z", 0, 0.05, baseline=0.5),
        _held_row("b", 100, 150, baseline=104),
    )
    rows = [_row("r", 100, 100)]

    payload = _compare(
        rows,
        rows,
        candidate=StoredBuild("candidate-build", tuple(rows), held_out=held_out),
    )

    side = payload["held_out"]["candidate"]
    assert (side["n_targets"], side["zero_target_count"]) == (3, 1)
    calibrated = side["calibrated"]
    assert calibrated["fraction_within_10pct"] == pytest.approx(0.5)
    assert calibrated["mean_abs_rel_error"] == pytest.approx(0.275)
    assert calibrated["median_abs_rel_error"] == pytest.approx(0.275)
    assert calibrated["max_abs_rel_error"] == pytest.approx(0.5)
    assert side["baseline_errors"]["fraction_within_10pct"] == pytest.approx(0.5)
    # The capped loss keeps the row, as the build's own summary does.
    assert calibrated["capped_loss"] == pytest.approx(
        relative_error_loss(
            np.array([105.0, 0.05, 150.0]),
            np.array([100.0, 0.0, 100.0]),
            target_loss_cap=1.0,
        )
    )
    # Closer than the baseline is judged within each row: a and z, not b.
    assert side["calibrated_beats_baseline_share"] == pytest.approx(2 / 3)
    (level,) = side["by_level"].values()
    assert level["zero_target_count"] == 1
    assert level["calibrated_within_tolerance_share"] == pytest.approx(0.5)
    assert level["calibrated_mean_absolute_relative_error"] == pytest.approx(0.275)
    assert level["baseline_mean_absolute_relative_error"] == pytest.approx(0.17)
    assert level["calibrated_beats_baseline_share"] == pytest.approx(2 / 3)
    assert (
        "are of the rows with a nonzero target (zero-target rows left out: 1)."
    ) in render_markdown(payload)


def test_held_out_rows_without_a_zero_target_keep_the_builds_own_summary():
    from microcosm.build.target_holdouts import error_summary

    held_out = _held_out(
        _held_row("a", 100, 105, baseline=130), _held_row("b", 100, 150, baseline=104)
    )
    rows = [_row("r", 100, 100)]

    side = _compare(
        rows,
        rows,
        candidate=StoredBuild("candidate-build", tuple(rows), held_out=held_out),
    )["held_out"]["candidate"]

    assert side["zero_target_count"] == 0
    targets = np.array([100.0, 100.0])
    assert side["calibrated"] == error_summary(
        np.array([105.0, 150.0]), targets, cap=1.0
    )
    assert side["baseline_errors"] == error_summary(
        np.array([130.0, 104.0]), targets, cap=1.0
    )


def test_another_cap_is_reported_with_the_rows_it_cuts():
    candidate = [_row("a", 100, 400), _row("b", 100, 110)]
    reference = [_row("a", 100, 150), _row("b", 100, 250)]

    comparison = _compare(candidate, reference, sensitivity_caps=(10.0,))["comparison"]

    totals = comparison["entire_compared_surface"]
    assert totals["weighted_loss"]["candidate"] == pytest.approx(0.55)
    assert totals["weighted_loss"]["reference"] == pytest.approx(0.75)
    assert totals["rows_beyond_cap"] == {"cap": 1.0, "candidate": 1, "reference": 1}
    (entry,) = comparison["loss_cap_sensitivity"]
    surface = entry["entire_compared_surface"]
    assert surface["candidate"] == pytest.approx(1.55)
    assert surface["reference"] == pytest.approx(1.0)
    assert surface["strictly_lower_total_loss"] is False
    assert surface["rows_beyond_cap"] == {"cap": 10.0, "candidate": 0, "reference": 0}


def _held_out(*rows):
    return HeldOutResults(targets=tuple(rows), baseline="pro rata", source="test")


def _held_row(name, target, calibrated, baseline=None):
    return HeldOutTarget(
        name=name,
        level="county",
        area="01001",
        parent_area="01",
        family="soi",
        target=target,
        calibrated=calibrated,
        baseline=baseline,
    )


def test_held_out_rows_are_compared_only_where_both_builds_hold_the_same_row():
    rows = [_row("a", 100, 100)]
    one_side = _compare(
        rows,
        rows,
        candidate=StoredBuild(
            "candidate-build",
            tuple(rows),
            held_out=_held_out(_held_row("h", 10, 11, baseline=13)),
        ),
    )["held_out"]
    assert one_side["candidate"]["calibrated_beats_baseline_share"] == 1.0
    assert one_side["comparison"] == {
        "comparable": False,
        "reason": "no held-out rows stored for the reference build",
    }

    both = _compare(
        rows,
        rows,
        candidate=StoredBuild(
            "candidate-build", tuple(rows), held_out=_held_out(_held_row("h", 10, 11))
        ),
        reference=StoredBuild(
            "reference-build", tuple(rows), held_out=_held_out(_held_row("h", 10, 12))
        ),
    )["held_out"]["comparison"]
    assert both["comparable"] is True
    assert (both["candidate_lower_count"], both["reference_lower_count"]) == (1, 0)


def test_effective_sample_size_is_compared_only_on_one_basis():
    rows = [_row("a", 100, 100)]

    def build(name, basis, values):
        return StoredBuild(
            name,
            tuple(rows),
            effective_sample_size=AreaEffectiveSampleSize(
                basis=basis, by_level={"district": values}, source="test"
            ),
        )

    same = _compare(
        rows,
        rows,
        candidate=build("candidate-build", "kish", {"0101": 40.0, "0102": 10.0}),
        reference=build("reference-build", "kish", {"0101": 20.0, "0102": 20.0}),
    )["effective_sample_size"]["comparison"]
    assert same["comparable"] is True
    district = same["by_level"]["district"]
    assert (district["candidate_higher_count"], district["reference_higher_count"]) == (
        1,
        1,
    )
    assert district["candidate_over_reference_ratio"]["median"] == pytest.approx(1.25)

    different = _compare(
        rows,
        rows,
        candidate=build("candidate-build", "kish", {"0101": 40.0}),
        reference=build("reference-build", "distinct households", {"0101": 20.0}),
    )["effective_sample_size"]["comparison"]
    assert different["comparable"] is False
    assert "different bases" in different["reason"]


@pytest.mark.parametrize(
    ("candidate", "reference", "message"),
    [
        ([_row("a", 1, 1), _row("a", 1, 1)], [_row("a", 1, 1)], "twice"),
        ([_row("a", 1, math.inf)], [_row("a", 1, 1)], "non-finite"),
        ([_row("a", 1, 1)], [_row("a", 2, 1)], "nothing can be compared"),
    ],
)
def test_refuses_what_cannot_be_compared(candidate, reference, message):
    with pytest.raises(ValueError, match=message):
        _compare(candidate, reference)


def test_markdown_has_totals_and_no_per_row_values():
    candidate = [_row("a", 100, 123.456789), _row("b", 200, 190)]
    reference = [_row("a", 100, 110), _row("b", 200, 200)]
    payload = _compare(candidate, reference)

    markdown = render_markdown(
        payload,
        parent_area_heading="State",
        extra_sections=(("Adapter notes", ["- a note"]),),
    )
    assert "owner_decides" in markdown
    assert "123.45" not in markdown
    assert markdown.index("## Adapter notes") < markdown.index("## Surface")
    assert "## By state" in markdown

    without_areas = render_markdown(
        payload, parent_area_heading="State", area_breakdowns=False
    )
    assert "## By state" not in without_areas
    assert "## By area" not in without_areas
    assert "Lowest area" not in without_areas

    assert "| soi\\|unassigned | 2 |" in markdown
    without_groups = render_markdown(payload, group_breakdowns=False)
    assert "Family and group |" not in without_groups
    assert "Groups within a family" not in without_groups


def test_every_markdown_table_row_has_a_cell_for_each_heading():
    # Families and levels join into one group name with a "|", which Markdown
    # reads as the end of a cell unless it is escaped.
    candidate = [
        _row("a", 100, 150, family="soi", level="state"),
        _row("b", 200, 190, family="snap", level="county", area="01001"),
    ]
    reference = [
        _row("a", 100, 110, family="soi", level="state"),
        _row("b", 200, 200, family="snap", level="county", area="01001"),
    ]

    markdown = render_markdown(_compare(candidate, reference))

    def cells(line):
        return re.split(r"(?<!\\)\|", line.strip().strip("|"))

    tables = [
        block.splitlines()
        for block in markdown.split("\n\n")
        if block.lstrip().startswith("|")
    ]
    headings = [cells(table[0])[0].strip() for table in tables]
    assert {"Family and level", "Family and group"} <= set(headings)
    for table in tables:
        assert {len(cells(line)) for line in table} == {len(cells(table[0]))}
    by_family_and_level = dict(zip(headings, tables, strict=True))["Family and level"]
    assert [cells(line)[0].strip() for line in by_family_and_level[2:]] == [
        "snap\\|county",
        "soi\\|state",
    ]
