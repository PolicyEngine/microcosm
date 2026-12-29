"""The promotion check that compares a build with its release's current build.

Each of the four releases declares one promotion entry (2.1 · 5): the US
entries name the check ``us_current_build_comparison`` and the UK entries
``uk_current_build_comparison``, and both names call
:func:`microcosm.build.current_build_comparison.current_build_comparison`.
The check reads both builds' stored per-target rows through its release's
reader and passes when the build's total loss on the release's declared
target set is at most ``1 + tolerance`` times the current build's. Each
promotion entry also requires that the build store at least 80% of the current
build's targets in that set with the same value; with fewer, the check records
missing evidence (Anthony, 2026-12-24: "A, but minimum 0.8").

Most of these tests give the check a stand-in reader, so they run on rows
written here. ``TestEachRelease`` gives it build folders written as each
release stores them, and the check reads them through the release's own
reader.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build import current_build_comparison as comparison_module
from microcosm.build.check_registry import all_check_bindings, check_bindings
from microcosm.build.country_spec import load_country_spec
from microcosm.build.current_build_comparison import current_build_comparison
from microcosm.build.gate_battery import (
    EvidenceAbsent,
    EvidenceContext,
    GateStatus,
    blocking_outcomes,
    evaluate_entries,
    part_manifest,
)
from microcosm.build.stored_target_comparison import StoredBuild, StoredTarget
from test_support.microcosm_build.stored_build_fixtures import (
    uk_local_area_rows,
    uk_national_rows,
    us_local_area_rows,
    us_national_rows,
    write_uk_local_area_build,
    write_uk_national_build,
    write_us_local_area_build,
    write_us_national_build,
)

#: The release ids each promotion entry names, by check file and part.
_RELEASES = {
    ("us", "national_promotion"): "microcosm-us-2024-national",
    ("us", "local_promotion"): "microcosm-us-2024-local",
    ("uk", "national_promotion"): "microcosm-uk-2024-25-national",
    ("uk", "local_promotion"): "microcosm-uk-2024-25-dense",
}


def _rows(estimates: dict[str, float], *, target: float = 100.0) -> tuple:
    """One state row per name, each with the same target, in the declared set."""

    return tuple(
        StoredTarget(
            name=name,
            period=2024,
            family="income",
            level="state",
            area=f"{index:02d}",
            parent_area=None,
            target=target,
            estimate=estimate,
            blocking_clause="compiled:states",
        )
        for index, (name, estimate) in enumerate(sorted(estimates.items()), start=1)
    )


def _inputs(candidate: dict[str, float], current: dict[str, float]):
    """What a reader returns for two builds whose rows hold these estimates."""

    return _inputs_from_rows(_rows(candidate), _rows(current))


def _inputs_from_rows(candidate_rows: tuple, current_rows: tuple):
    """What a reader returns for two builds that store these rows."""

    return SimpleNamespace(
        candidate=StoredBuild(build="candidate-build", targets=candidate_rows),
        reference=StoredBuild(build="current-build", targets=current_rows),
        weigh=lambda rows: np.ones(len(rows)),
        weighting={"name": "equal", "rule": "one weight per row"},
        loss_cap=10.0,
        blocking_subset={"product": "test", "mode": "states"},
        sensitivity_caps=(),
        limits=("a stand-in reader",),
        run_metadata=None,
    )


@pytest.fixture
def reader(monkeypatch):
    """Make every release's reader return the inputs the test sets, and
    record the folders it was given."""

    calls: list[tuple[str, Path, Path]] = []
    state = SimpleNamespace(inputs=None, error=None)

    def resolve(release: str):
        def read(candidate_folder, current_build_folder):
            calls.append((release, Path(candidate_folder), Path(current_build_folder)))
            if state.error is not None:
                raise state.error
            return state.inputs

        return read

    monkeypatch.setattr(comparison_module, "_reader_of", resolve)
    state.calls = calls
    return state


#: The current build misses each of its three targets by 10%.
_CURRENT = {"a": 110.0, "b": 110.0, "c": 110.0}
#: A current build of ten targets, each missed by 10%.
_TEN = dict.fromkeys("abcdefghij", 110.0)
#: The promotion entries' minimum share of the current build's targets.
_MINIMUM = {"minimum_current_target_share": 0.8}


def _compare(tmp_path, **parameters):
    arguments = {"release": "microcosm-us-2024-national", "tolerance": 0.02}
    arguments.update(parameters)
    return current_build_comparison(
        candidate_folder=tmp_path / "candidate",
        current_build_folder=tmp_path / "current",
        **arguments,
    )


class TestTheRule:
    def test_zero_weight_declared_rows_have_no_loss_to_compare(self, tmp_path, reader):
        rows = _rows(_CURRENT)
        # Only the first row is in the declared set. It is scored only.
        rows = (rows[0], *(replace(row, blocking_clause=None) for row in rows[1:]))
        reader.inputs = _inputs_from_rows(rows, rows)
        reader.inputs.weigh = lambda rows: np.array([0.0, 1.0, 1.0])
        with pytest.raises(EvidenceAbsent, match="only zero-weight targets"):
            _compare(tmp_path)

    @pytest.mark.parametrize(
        ("estimate", "passes"),
        [
            pytest.param(105.0, True, id="better"),
            pytest.param(110.0, True, id="equal"),
            pytest.param(110.15, True, id="worse-within-2pct"),
            pytest.param(110.3, False, id="worse-beyond-2pct"),
            pytest.param(130.0, False, id="much-worse"),
        ],
    )
    def test_a_build_passes_within_tolerance_of_the_current_builds_loss(
        self, tmp_path, reader, estimate, passes
    ):
        reader.inputs = _inputs(dict.fromkeys(_CURRENT, estimate), _CURRENT)
        result = _compare(tmp_path)
        assert result.name == "current_build_comparison"
        assert result.passed is passes
        loss = result.details["weighted_loss"]
        assert loss["current"] == pytest.approx(0.1)
        assert loss["candidate"] == pytest.approx(abs(estimate - 100.0) / 100.0)
        assert result.details["rule"]["bound"] == pytest.approx(0.1 * 1.02)
        if passes:
            assert result.failures == ()
        else:
            (line,) = result.failures
            assert "at most 1.02 times" in line
            assert "current-build" in line

    def test_the_details_name_both_builds_their_folders_and_the_rule(
        self, tmp_path, reader
    ):
        reader.inputs = _inputs({"a": 105.0, "b": 110.0, "c": 115.0}, _CURRENT)
        result = _compare(tmp_path, release="microcosm-us-2024-local")
        details = result.details
        assert reader.calls == [
            (
                "microcosm-us-2024-local",
                tmp_path / "candidate",
                tmp_path / "current",
            )
        ]
        assert details["release"] == "microcosm-us-2024-local"
        assert details["candidate"] == {
            "build": "candidate-build",
            "folder": str(tmp_path / "candidate"),
        }
        assert details["current"] == {
            "build": "current-build",
            "folder": str(tmp_path / "current"),
        }
        assert details["rule"] == {
            "rule": "total_loss_within_tolerance",
            "tolerance": 0.02,
            "bound": pytest.approx(0.102),
            "strictly_lower": False,
            "same_target_rows": False,
            "scope": "blocking_subset",
        }
        assert details["compared_rows"] == 3
        assert details["compared_share"]["share"] == pytest.approx(1.0)
        assert details["loss_ratio"] == pytest.approx(1.0)
        assert "a stand-in reader" in details["limits"]
        # The scorecard's effective sample sizes, which the US local-area
        # reader fills from each build's local part file; none here.
        assert "effective_sample_size" in details

    def test_the_frozen_register_rule_needs_a_strictly_lower_loss_on_the_same_rows(
        self, tmp_path, reader
    ):
        """The exact-k entry's parameters: the build's loss strictly below the
        current build's, and both builds storing the same rows."""

        frozen = {"strictly_lower": True, "same_target_rows": True, "tolerance": 0.0}
        reader.inputs = _inputs(dict.fromkeys(_CURRENT, 108.0), _CURRENT)
        assert _compare(tmp_path, **frozen).passed is True
        reader.inputs = _inputs(dict(_CURRENT), _CURRENT)
        equal = _compare(tmp_path, **frozen)
        assert equal.passed is False
        assert "lower than" in equal.failures[0]
        reader.inputs = _inputs(
            {**dict.fromkeys(_CURRENT, 108.0), "d": 100.0}, _CURRENT
        )
        extra = _compare(tmp_path, **frozen)
        assert extra.passed is False
        assert any("same target rows" in line for line in extra.failures)

    def test_a_tolerance_that_is_not_a_finite_nonnegative_number_is_refused(
        self, tmp_path, reader
    ):
        reader.inputs = _inputs(dict(_CURRENT), _CURRENT)
        for tolerance in (-0.01, float("nan"), True):
            with pytest.raises(ValueError, match="tolerance"):
                _compare(tmp_path, tolerance=tolerance)

    @pytest.mark.parametrize(
        "shared",
        [
            pytest.param(8, id="8-of-10-at-the-minimum"),
            pytest.param(10, id="all-10"),
        ],
    )
    def test_a_build_that_stores_enough_of_the_current_builds_targets_is_judged(
        self, tmp_path, reader, shared
    ):
        reader.inputs = _inputs(dict.fromkeys(sorted(_TEN)[:shared], 105.0), _TEN)
        result = _compare(tmp_path, **_MINIMUM)
        assert result.passed is True
        assert result.details["current_targets_shared"] == {
            "current_targets": 10,
            "shared": shared,
            "share": pytest.approx(shared / 10),
            "minimum": 0.8,
        }

    def test_a_build_that_stores_too_few_of_the_current_builds_targets_has_no_verdict(
        self, tmp_path, reader
    ):
        """A build that stores 7 of the current build's 10 targets has a lower
        loss on those 7, so the loss rule alone passes it; below the minimum
        share the check records missing evidence instead, which blocks the
        promotion."""

        reader.inputs = _inputs(dict.fromkeys(sorted(_TEN)[:7], 105.0), _TEN)
        assert _compare(tmp_path).passed is True
        with pytest.raises(
            EvidenceAbsent,
            match=(
                r"candidate-build stores 7 of the current build current-build's "
                r"10 targets .* a share of 70\.00%, below the minimum of 80%"
            ),
        ):
            _compare(tmp_path, **_MINIMUM)

    def test_only_the_current_builds_declared_targets_count_toward_the_share(
        self, tmp_path, reader
    ):
        """Targets only the build adds, and the current build's targets outside
        the declared set, don't count; a target whose value differs between
        the builds counts as one the build doesn't store."""

        current_declared = _rows(_TEN)
        current_outside = tuple(
            replace(row, name=f"outside_{row.name}", blocking_clause=None)
            for row in current_declared[:5]
        )
        added = tuple(
            replace(row, name=f"added_{row.name}", estimate=100.0)
            for row in current_declared
        )
        candidate = tuple(replace(row, estimate=105.0) for row in current_declared)
        reader.inputs = _inputs_from_rows(
            candidate + added, current_declared + current_outside
        )
        result = _compare(tmp_path, **_MINIMUM)
        assert result.passed is True
        assert result.details["current_targets_shared"]["current_targets"] == 10
        assert result.details["current_targets_shared"]["shared"] == 10

        revised = tuple(replace(row, target=120.0) for row in candidate[:3])
        reader.inputs = _inputs_from_rows(
            revised + candidate[3:] + added, current_declared + current_outside
        )
        with pytest.raises(EvidenceAbsent, match=r"stores 7 of .* 10 targets"):
            _compare(tmp_path, **_MINIMUM)

    def test_the_message_never_rounds_a_share_up_to_the_minimum(self, tmp_path, reader):
        """Vahid's second review: 3,999 of 5,000 targets is 79.98%, which three
        figures round to the minimum. The message cuts the share at hundredths
        of a percent, so a share below the minimum reads below it."""

        current = {f"target_{index:04d}": 110.0 for index in range(5000)}
        reader.inputs = _inputs(dict.fromkeys(sorted(current)[:3999], 105.0), current)
        with pytest.raises(
            EvidenceAbsent,
            match=r"3999 of .* 5000 targets .* a share of 79\.98%, below the minimum of 80%",
        ):
            _compare(tmp_path, **_MINIMUM)

    def test_a_current_build_with_no_declared_target_leaves_no_share_to_judge(
        self, tmp_path, reader
    ):
        candidate = _rows(dict.fromkeys(_CURRENT, 105.0))
        current = tuple(replace(row, blocking_clause=None) for row in _rows(_CURRENT))
        reader.inputs = _inputs_from_rows(candidate, current)
        with pytest.raises(
            EvidenceAbsent,
            match=(
                r"current build current-build stores no target in the release's "
                r"declared target set"
            ),
        ):
            _compare(tmp_path, **_MINIMUM)

    def test_a_minimum_share_outside_zero_to_one_is_refused(self, tmp_path, reader):
        reader.inputs = _inputs(dict(_CURRENT), _CURRENT)
        for minimum in (-0.1, 1.5, float("nan"), True, "0.8"):
            with pytest.raises(ValueError, match="minimum_current_target_share"):
                _compare(tmp_path, minimum_current_target_share=minimum)


def _us_entry(entry_id: str):
    gates = load_country_spec("us").gates
    (entry,) = [entry for entry in gates.gates if entry.id == entry_id]
    return gates, entry


class TestThroughTheRunner:
    def test_a_pair_with_no_comparable_row_records_missing_evidence(
        self, tmp_path, reader
    ):
        """``compare_stored_builds`` raises ``ValueError`` when the builds share
        no row; the check records ``evidence_absent`` with its message, which
        blocks the promotion on every run."""

        reader.inputs = _inputs({"x": 100.0}, {"y": 100.0})
        gates, entry = _us_entry("us_national_current_build_comparison")
        promotion = part_manifest(gates, "national_promotion")
        (outcome,) = evaluate_entries(
            promotion,
            [entry.id],
            EvidenceContext(
                artifacts={
                    "candidate_build_folder": tmp_path / "candidate",
                    "current_build_folder": tmp_path / "current",
                    "current_build_absent_reason": None,
                    "build_check_results": None,
                }
            ),
            registry=check_bindings("us", checks=["us_current_build_comparison"]),
            conditions={"exact_k_arm": False},
        )
        assert outcome.status is GateStatus.EVIDENCE_ABSENT
        assert "share no target with the same name" in outcome.reason
        assert blocking_outcomes([outcome], release_candidate=False) == (outcome,)

    @pytest.mark.parametrize(
        ("country", "part"),
        [
            pytest.param("us", "national_promotion", id="us-national"),
            pytest.param("us", "local_promotion", id="us-local"),
            pytest.param("uk", "national_promotion", id="uk-national"),
            pytest.param("uk", "local_promotion", id="uk-local"),
        ],
    )
    def test_a_build_judged_on_few_of_the_current_builds_targets_is_not_promoted(
        self, tmp_path, reader, country, part
    ):
        """Vahid's review of #2317: a build that stores 1 of the current
        build's 5 targets with the same value, and fits it better, records
        missing evidence through each promotion entry, which blocks it."""

        reader.inputs = _inputs(
            {"a": 100.5, "v": 100.0, "w": 100.0, "x": 100.0, "y": 100.0},
            dict.fromkeys("abcde", 101.0),
        )
        gates = load_country_spec(country).gates
        entry_id = (
            f"{country}_{part.removesuffix('_promotion')}_current_build_comparison"
        )
        (outcome,) = evaluate_entries(
            part_manifest(gates, part),
            [entry_id],
            EvidenceContext(
                artifacts={
                    "candidate_build_folder": tmp_path / "candidate",
                    "current_build_folder": tmp_path / "current",
                    "current_build_absent_reason": None,
                    "build_check_results": None,
                }
            ),
            registry=check_bindings(
                country, checks=[f"{country}_current_build_comparison"]
            ),
            **(
                {"conditions": {"exact_k_arm": False}}
                if (country, part) == ("us", "national_promotion")
                else {}
            ),
        )
        assert outcome.status is GateStatus.EVIDENCE_ABSENT
        assert (
            "stores 1 of the current build current-build's 5 targets" in outcome.reason
        )
        assert blocking_outcomes([outcome], release_candidate=False) == (outcome,)

    @pytest.mark.parametrize(
        ("country", "part"),
        [
            pytest.param("us", "national_promotion", id="us-national"),
            pytest.param("us", "local_promotion", id="us-local"),
            pytest.param("uk", "national_promotion", id="uk-national"),
            pytest.param("uk", "local_promotion", id="uk-local"),
        ],
    )
    def test_each_promotion_entry_records_the_current_build_it_compared_with(
        self, tmp_path, reader, country, part
    ):
        """Vahid's third review of #2317: the promotion step (3.1 · 4) and the
        verification command (3.1 · 1) read the current build a report was
        compared with from the comparison's ``details["current_build"]``."""

        reader.inputs = _inputs(dict.fromkeys(_CURRENT, 105.0), _CURRENT)
        gates = load_country_spec(country).gates
        entry_id = (
            f"{country}_{part.removesuffix('_promotion')}_current_build_comparison"
        )
        (outcome,) = evaluate_entries(
            part_manifest(gates, part),
            [entry_id],
            EvidenceContext(
                artifacts={
                    "candidate_build_folder": tmp_path / "candidate",
                    "current_build_folder": tmp_path / "current",
                    "current_build_absent_reason": None,
                    "build_check_results": None,
                }
            ),
            registry=check_bindings(
                country, checks=[f"{country}_current_build_comparison"]
            ),
            **(
                {"conditions": {"exact_k_arm": False}}
                if (country, part) == ("us", "national_promotion")
                else {}
            ),
        )
        assert outcome.status is GateStatus.PASSED
        assert outcome.result.details["current_build"] == "current-build"

    def test_a_release_without_a_reader_fails_naming_it(self, tmp_path):
        result = current_build_comparison(
            candidate_folder=tmp_path / "candidate",
            current_build_folder=tmp_path / "current",
            release="microcosm-xx-2024",
            tolerance=0.02,
        )
        assert result.passed is False
        assert "no reader for release 'microcosm-xx-2024'" in result.failures[0]

    def test_a_reader_that_cannot_read_a_build_fails_the_check(self, tmp_path, reader):
        reader.error = ValueError("current has no calibration_diagnostics.json")
        gates, entry = _us_entry("us_local_current_build_comparison")
        (outcome,) = evaluate_entries(
            part_manifest(gates, "local_promotion"),
            [entry.id],
            EvidenceContext(
                artifacts={
                    "candidate_build_folder": tmp_path / "candidate",
                    "current_build_folder": tmp_path / "current",
                    "current_build_absent_reason": None,
                    "build_check_results": None,
                }
            ),
            registry=check_bindings("us", checks=["us_current_build_comparison"]),
        )
        assert outcome.status is GateStatus.FAILED
        assert outcome.result.details["evaluation_error"]["message"] == (
            "current has no calibration_diagnostics.json"
        )

    def test_a_uk_entry_evaluates_through_the_uk_binding(self, tmp_path, reader):
        reader.inputs = _inputs(dict.fromkeys(_CURRENT, 105.0), _CURRENT)
        gates = load_country_spec("uk").gates
        (outcome,) = evaluate_entries(
            part_manifest(gates, "local_promotion"),
            ["uk_local_current_build_comparison"],
            EvidenceContext(
                artifacts={
                    "candidate_build_folder": tmp_path / "candidate",
                    "current_build_folder": tmp_path / "current",
                    "current_build_absent_reason": None,
                    "build_check_results": None,
                }
            ),
            registry=check_bindings("uk", checks=["uk_current_build_comparison"]),
        )
        assert outcome.status is GateStatus.PASSED
        assert outcome.result.name == "uk_current_build_comparison"
        assert reader.calls[0][0] == "microcosm-uk-2024-25-dense"


#: Each release's writer of a stored build and the rows it stores.
_STORED_BUILDS = {
    "microcosm-us-2024-national": (write_us_national_build, us_national_rows),
    "microcosm-us-2024-local": (write_us_local_area_build, us_local_area_rows),
    "microcosm-uk-2024-25-national": (write_uk_national_build, uk_national_rows),
    "microcosm-uk-2024-25-dense": (write_uk_local_area_build, uk_local_area_rows),
}
#: The current build's relative error on every row.
_CURRENT_ERROR = 0.04
#: Each candidate's relative error on every row, and whether it passes at
#: the check files' tolerance of 0.02.
_CANDIDATES = {
    "better": (0.02, True),
    "equal": (0.04, True),
    "a_little_worse": (0.0401, True),
    "much_worse": (0.08, False),
}


class TestEachRelease:
    @pytest.mark.parametrize("release", sorted(_STORED_BUILDS))
    def test_each_release_compares_on_its_own_stored_files(self, tmp_path, release):
        """The check reads two build folders of the release through its own
        reader. A build whose total loss is lower, equal or at most 2% higher
        than the current build's passes, one with a higher loss fails, and a
        pair that shares no comparable target row leaves the check without
        evidence."""

        write, rows = _STORED_BUILDS[release]
        current = write(tmp_path, "current", rows(_CURRENT_ERROR))
        for case, (error, passes) in _CANDIDATES.items():
            candidate = write(tmp_path, f"candidate_{case}", rows(error))
            result = current_build_comparison(
                candidate_folder=candidate,
                current_build_folder=current,
                release=release,
                tolerance=0.02,
            )
            ratio = result.details["loss_ratio"]
            assert result.passed is passes, (case, ratio, result.failures)
            assert bool(result.failures) is not passes, case
            assert result.details["compared_rows"] > 0, case
            if case == "equal":
                assert ratio == pytest.approx(1.0)
            else:
                assert (ratio < 1.0) is (case == "better"), (case, ratio)

        unrelated = write(
            tmp_path, "candidate_unrelated", rows(_CURRENT_ERROR, target_scale=2.0)
        )
        with pytest.raises(EvidenceAbsent):
            current_build_comparison(
                candidate_folder=unrelated,
                current_build_folder=current,
                release=release,
                tolerance=0.02,
            )


class TestTheCheckFiles:
    def test_comparison_check_names_are_bound_once(self):
        bound = all_check_bindings()
        assert "us_current_build_comparison" in bound
        assert "uk_current_build_comparison" in bound
        assert "uk_current_build_comparison" not in check_bindings("us")
        assert "us_current_build_comparison" not in check_bindings("uk")

    def test_each_release_declares_its_comparison_in_a_promotion_part(self):
        for (country, part), release in _RELEASES.items():
            gates = load_country_spec(country).gates
            stage = f"{part}.current_build"
            assert stage in gates.promotion_phases, (country, stage)
            entries = [entry for entry in gates.gates if entry.phase == stage]
            comparisons = [
                entry
                for entry in entries
                if entry.gate == f"{country}_current_build_comparison"
                and entry.applies_when is None
            ]
            (entry,) = comparisons
            assert entry.id == (
                f"{country}_{part.removesuffix('_promotion')}_current_build_comparison"
            )
            assert dict(entry.parameters) == {
                "release": release,
                "tolerance": 0.02,
                "minimum_current_target_share": 0.8,
            }
            assert entry.criticality == "release_blocking"
            assert entry.evidence_absent_blocks is True
        for country in ("us", "uk"):
            gates = load_country_spec(country).gates
            # Only the promotion parts' stages are in the promotion group.
            assert {stage.split(".")[0] for stage in gates.promotion_phases} == {
                "national_promotion",
                "local_promotion",
            }
            assert gates.phases[-4:] == (
                "national_promotion.provenance",
                "national_promotion.current_build",
                "local_promotion.provenance",
                "local_promotion.current_build",
            )

    def test_the_exact_k_frozen_register_fit_moves_to_national_promotion(self):
        gates, entry = _us_entry("us_national_exact_k_frozen_register_fit")
        assert entry.phase == "national_promotion.current_build"
        assert entry.gate == "us_current_build_comparison"
        assert dict(entry.parameters) == {
            "release": "microcosm-us-2024-national",
            "tolerance": 0.0,
            "strictly_lower": True,
            "same_target_rows": True,
        }
        assert entry.applies_when is not None
        assert entry.applies_when.condition == "exact_k_arm"
        assert entry.criticality == "release_blocking"
        assert entry.evidence_absent_blocks is True
        assert "national.exact_k_frozen_register_fit" not in gates.phases
