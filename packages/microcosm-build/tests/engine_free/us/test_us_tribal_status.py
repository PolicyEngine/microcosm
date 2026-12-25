"""US tribal-status tests on made-up people (microcosm#1657)."""

from __future__ import annotations

import ast
import dataclasses
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime import tribal_status
from microcosm.build.us_runtime.l0_refit_export import (
    US_RELEASE_REQUIRED_PERSON_SOURCE_COLUMNS,
)
from microcosm.build.us_runtime.source_runtime import us_source_operation_handlers
from microcosm.build.us_runtime.tribal_status import (
    US_TRIBAL_STATUS_AIAN_RACE_CODES,
    US_TRIBAL_STATUS_OUTPUT_COLUMNS,
    US_TRIBAL_STATUS_REQUIRED_SOURCE_COLUMNS,
    assign_us_tribal_status,
    derive_us_tribal_status_from_manifest,
    us_tribal_status_draw_rates,
    us_tribal_status_groups,
    us_tribal_status_medicaid_by_state,
    us_tribal_status_signal_gate,
    us_tribal_status_stage_spec,
    us_tribal_status_targets,
    us_tribal_status_totals_gate,
    with_us_tribal_status_inputs,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_declared_thresholds import at_declared_thresholds
from test_support.paths import paths_for

# The battery calls it at the thresholds us/checks.json declares.
us_tribal_status_totals_gate = at_declared_thresholds(
    us_tribal_status_totals_gate, "us_national_tribal_status_totals"
)

_REPOSITORY = paths_for("microcosm-build").repository
_MEDICAID_INPUT, _SNAP_INPUT = US_TRIBAL_STATUS_OUTPUT_COLUMNS
_RACE, _HISPANIC, _IHS = US_TRIBAL_STATUS_REQUIRED_SOURCE_COLUMNS
_REPORTS_MEDICAID = "has_medicaid_health_coverage_at_interview"

#: What the status is not. Every text about the status says it in these words.
_STATEMENT = (
    "This is a drawn stand-in for exemption rules. It is not a statement about "
    "anyone's tribal membership, and it shouldn't be used to describe tribes."
)

#: A race code of each group, with the Hispanic code that puts it there. White
#: only, code 1, is no group.
_GROUP_CODES = {"A": (3, 0), "M": (7, 0), "H": (3, 1), "none": (1, 0)}


def _codes(groups: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    race, hispanic = zip(*(_GROUP_CODES[group] for group in groups), strict=True)
    return np.array(race), np.array(hispanic)


def _person(
    group: str = "none",
    *,
    weight: float = 1.0,
    ihs: bool = False,
    status: bool | None = None,
    **columns: object,
) -> dict[str, object]:
    """One made-up person, in a household of one unless ``household`` says."""

    race, hispanic = _GROUP_CODES[group]
    person: dict[str, object] = {
        "weight": weight,
        _RACE: race,
        _HISPANIC: hispanic,
        _IHS: ihs,
    }
    if status is not None:
        person.update(dict.fromkeys(US_TRIBAL_STATUS_OUTPUT_COLUMNS, status))
    return {**person, **columns}


def _frame(people: Sequence[dict[str, object]]) -> Frame:
    """A US frame of these people. ``weight`` and ``state_fips`` are their
    household's."""

    person = pd.DataFrame(list(people))
    ids = np.arange(1, len(person) + 1)
    if "household" not in person:
        person["household"] = ids + 100
    person = person.rename(columns={"household": "person_household_id"})
    if "person_id" not in person:
        person.insert(0, "person_id", ids)
    households = person.drop_duplicates("person_household_id").sort_values(
        "person_household_id"
    )
    household = pd.DataFrame({"household_id": households["person_household_id"]})
    if "state_fips" in person:
        household["state_fips"] = households["state_fips"]
        person = person.drop(columns="state_fips")
    weights = households["weight"].to_numpy(dtype=np.float64)
    person = person.drop(columns="weight")
    tables = {
        "person": person,
        "household": household.reset_index(drop=True),
    }
    for entity, offset in (
        ("tax_unit", 1_000_000),
        ("spm_unit", 2_000_000),
        ("family", 3_000_000),
        ("marital_unit", 4_000_000),
    ):
        person[f"person_{entity}_id"] = person["person_household_id"] + offset
        tables[entity] = pd.DataFrame(
            {f"{entity}_id": household["household_id"].to_numpy() + offset}
        )
    return Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.DESIGN)})


def _status(frame: Frame) -> np.ndarray:
    """Both columns' answer, which must be the same one."""

    person = frame.table("person")
    for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS:
        assert person[column].dtype == bool, column
    medicaid, snap = (
        person[column].to_numpy() for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS
    )
    assert medicaid.tolist() == snap.tolist()
    return medicaid


def _draw(frame: Frame, *, seed: int = 0) -> Frame:
    return with_us_tribal_status_inputs(frame, seed=seed, time_period=2024)


@pytest.fixture
def set_targets(monkeypatch) -> Callable[..., None]:
    """Put made-up targets in the manifest stage the module reads."""

    def set_(**targets: float) -> None:
        spec = us_tribal_status_stage_spec()
        read, derive = spec.operations
        declared = {
            group: {"value": value, "source": "https://example.com"}
            for group, value in targets.items()
        }
        changed = dataclasses.replace(
            derive, parameters={**derive.parameters, "group_targets": declared}
        )
        monkeypatch.setattr(
            tribal_status,
            "us_tribal_status_stage_spec",
            lambda: dataclasses.replace(spec, operations=(read, changed)),
        )

    return set_


class TestTheDraw:
    def test_each_group_is_drawn_at_its_own_rate(self) -> None:
        people = pd.DataFrame(
            [
                ("a1", "A", 50, True, 0.90, True),
                ("a2", "A", 100, False, 0.20, True),
                ("a3", "A", 100, False, 0.30, False),
                ("m1", "M", 200, False, 0.12, False),
                ("m2", "M", 40, True, 0.90, True),
                ("h1", "H", 300, False, 0.04, False),
                ("h2", "H", 10, True, 0.90, True),
                ("h3", "H", 100, False, 0.02, True),
                ("w1", "none", 500, False, 0.00, False),
                ("w2", "none", 30, True, 0.00, False),
            ],
            columns=["person", "group", "weight", "ihs", "u", "status"],
        )
        race, hispanic = _codes(people["group"].tolist())
        targets = {"A": 100, "M": 60, "H": 20}

        assert us_tribal_status_draw_rates(
            us_tribal_status_groups(race, hispanic),
            people["ihs"].to_numpy(),
            people["weight"].to_numpy(dtype=np.float64),
            targets,
        ) == pytest.approx({"A": 0.25, "M": 0.10, "H": 0.025})
        status = assign_us_tribal_status(
            race=race,
            hispanic=hispanic,
            reports_ihs=people["ihs"].to_numpy(),
            weights=people["weight"].to_numpy(),
            u=people["u"].to_numpy(),
            targets=targets,
        )
        assert dict(zip(people["person"], status.tolist(), strict=True)) == dict(
            zip(people["person"], people["status"], strict=True)
        )

    @pytest.mark.parametrize(
        ("reports_ihs", "weights", "rate", "expected"),
        [
            # 120 of 300 report IHS coverage, more than the target: nobody else.
            ([False, True], [180, 120], 0.0, [False, True]),
            # The group's 80 people are fewer than the target: everybody.
            ([False, True], [60, 20], 1.0, [True, True]),
            # All 50 report IHS coverage, so nobody is left to draw.
            ([True, True], [25, 25], 0.0, [True, True]),
        ],
    )
    def test_a_rate_stays_between_0_and_1(
        self,
        reports_ihs: list[bool],
        weights: list[int],
        rate: float,
        expected: list[bool],
    ) -> None:
        race, hispanic = _codes(["A", "A"])
        targets = {"A": 100, "M": 60, "H": 20}
        rates = us_tribal_status_draw_rates(
            us_tribal_status_groups(race, hispanic),
            np.array(reports_ihs),
            np.array(weights, dtype=np.float64),
            targets,
        )
        # Groups M and H are empty.
        assert rates == {"A": rate, "M": 0.0, "H": 0.0}
        status = assign_us_tribal_status(
            race=race,
            hispanic=hispanic,
            reports_ihs=np.array(reports_ihs),
            weights=np.array(weights),
            # The draw any rate above 0 takes, and one only a rate of 1 takes.
            u=np.array([np.nextafter(1.0, 0.0) if rate else 0.0, 0.5]),
            targets=targets,
        )
        assert status.tolist() == expected

    def test_the_stage_draws_with_the_frames_weights(self, set_targets) -> None:
        # The person with IHS coverage alone fills the target, so nobody else is
        # drawn. Counted as records, 1 of 21, they would leave everybody else.
        set_targets(A=100, M=60, H=20)
        people = [_person("A", weight=100, ihs=True)] + [_person("A")] * 20
        assert _status(_draw(_frame(people))).tolist() == [True] + [False] * 20


#: The race codes that mention American Indian or Alaska Native, with the Census
#: Bureau's labels, copied from the ASEC's list of codes:
#: https://api.census.gov/data/2025/cps/asec/mar/variables/PRDTRACE.json. Written
#: out here so that a wrong code in the stage's own list fails.
_AIAN_CODE_LABELS = {
    3: "American Indian, Alaskan Native Only",
    7: "White-AI",
    10: "Black-AI",
    13: "AI-Asian",
    14: "AI-HP",
    16: "W-B-AI",
    19: "W-AI-A",
    20: "W-AI-HP",
    22: "B-AI-A",
    23: "W-B-AI-A",
    24: "W-AI-A-HP",
    # These two don't say which races. Most of what they cover includes AIAN.
    25: "Other 3 Race Combinations",
    26: "Other 4 and 5 Race Combinations",
}


class TestRaceCodes:
    def test_every_code_has_its_group(self) -> None:
        race = np.arange(1, 27)
        aian = set(_AIAN_CODE_LABELS)
        assert set(US_TRIBAL_STATUS_AIAN_RACE_CODES) == aian

        not_hispanic = us_tribal_status_groups(race, np.zeros(26, dtype=int))
        assert set(race[not_hispanic == "A"].tolist()) == {3}
        assert set(race[not_hispanic == "M"].tolist()) == aian - {3}
        assert set(race[not_hispanic == ""].tolist()) == set(range(1, 27)) - aian

        # The ASEC gives Hispanic origins the codes 1 to 8.
        for origin in range(1, 9):
            hispanic = us_tribal_status_groups(race, np.full(26, origin))
            assert set(race[hispanic == "H"].tolist()) == aian, origin
            assert set(race[hispanic == ""].tolist()) == set(range(1, 27)) - aian

    def test_the_stage_reads_every_published_code(self) -> None:
        # The packaged targets are far above these weights, so each rate is 1:
        # everyone who reports the race has the status, and nobody else.
        codes = [(race, origin) for race in range(1, 27) for origin in range(9)]
        people = [_person(**{_RACE: race, _HISPANIC: origin}) for race, origin in codes]
        assert _status(_draw(_frame(people))).tolist() == [
            race in _AIAN_CODE_LABELS for race, _origin in codes
        ]


class TestHouseholdDraws:
    def test_a_household_shares_one_draw(self, set_targets) -> None:
        set_targets(A=500, M=1, H=1)
        people = [
            _person("A", household=household)
            for household in range(1, 1_001)
            for _parent_or_child in range(2)
        ]
        pairs = _status(_draw(_frame(people))).reshape(1_000, 2)
        assert (pairs[:, 0] == pairs[:, 1]).all()
        # The rate is 500 / 2,000.
        assert 200 <= pairs[:, 0].sum() <= 300

    def test_a_survey_record_and_its_tax_file_copy_share_one_draw(self) -> None:
        persons = pd.DataFrame(
            {
                "person_id": [1, 9_001, 2],
                "person_household_id": [1, 9_001, 2],
                "source_year": [2023, 2023, 2024],
                "source_household_id": [17, 17, 17],
            }
        )
        draws = tribal_status._stable_household_draws(persons, seed=5)
        assert draws[0] == draws[1]
        assert draws[0] != draws[2]
        assert draws.tolist() == (
            stable_identity_uniforms(
                ["2023:17", "2023:17", "2024:17"], seed=5, salt="tribal_status"
            ).tolist()
        )

    @pytest.mark.parametrize("missing", ["source_year", "source_household_id"])
    def test_without_the_survey_identity_the_household_id_is_the_key(
        self, missing: str
    ) -> None:
        persons = pd.DataFrame(
            {
                "person_household_id": [4, 4, 5],
                "source_year": [2023, 2023, 2023],
                "source_household_id": [17, 18, 17],
            }
        ).drop(columns=missing)
        assert tribal_status._stable_household_draws(persons, seed=5).tolist() == (
            stable_identity_uniforms([4, 4, 5], seed=5, salt="tribal_status").tolist()
        )

    @pytest.mark.parametrize(
        "salt", ["snap_abawd_discretionary_exemption", "pregnancy"]
    )
    def test_the_draw_has_a_salt_of_its_own(self, salt: str) -> None:
        persons = pd.DataFrame({"person_household_id": np.arange(10_000)})
        own = tribal_status._stable_household_draws(persons, seed=0)
        other = stable_identity_uniforms(
            persons["person_household_id"], seed=0, salt=salt
        )
        assert abs(np.corrcoef(own, other)[0, 1]) < 0.05


class TestBadInput:
    @pytest.mark.parametrize(
        ("column", "value"),
        [
            (_RACE, None),
            (_RACE, np.nan),
            (_RACE, ""),
            (_RACE, 0),
            (_RACE, 27),
            (_HISPANIC, None),
            (_HISPANIC, -1),
            (_IHS, None),
            (_IHS, 2),
        ],
    )
    def test_one_blank_cell_stops_the_stage(self, column: str, value: object) -> None:
        people = [_person("A"), _person("none"), _person("A", ihs=True)]
        people[1][column] = value
        frame = _frame(people)
        with pytest.raises(SourceRuntimeError, match=rf"{column} .* 1 of 3 row"):
            _draw(frame)

    @pytest.mark.parametrize("column", US_TRIBAL_STATUS_REQUIRED_SOURCE_COLUMNS)
    def test_a_missing_column_stops_the_stage(self, column: str) -> None:
        people = [_person("A"), _person("none")]
        for person in people:
            del person[column]
        with pytest.raises(SourceRuntimeError, match=rf"{column} is missing on all 2"):
            _draw(_frame(people))


class TestSecondRun:
    @pytest.fixture
    def people(self, set_targets) -> list[dict[str, object]]:
        set_targets(A=50, M=1, H=1)
        return [_person("A", ihs=index == 0) for index in range(100)]

    def test_a_frame_with_the_status_comes_back_unchanged(self, people) -> None:
        drawn = _draw(_frame(people))
        assert _draw(drawn, seed=1) is drawn
        # The other seed would have drawn other people.
        assert _status(_draw(_frame(people), seed=1)).tolist() != (
            _status(drawn).tolist()
        )

    @pytest.mark.parametrize(
        "constant",
        [
            dict.fromkeys(US_TRIBAL_STATUS_OUTPUT_COLUMNS, False),
            {_MEDICAID_INPUT: True, _SNAP_INPUT: False},
            {_SNAP_INPUT: False},
        ],
    )
    def test_constant_columns_are_drawn(self, people, constant) -> None:
        expected = _status(_draw(_frame(people)))
        assert 1 < expected.sum() < 100
        frame = _frame([{**person, **constant} for person in people])
        assert _status(_draw(frame)).tolist() == expected.tolist()

    @pytest.mark.parametrize("fault", ["differs", "constant", "missing", "blank"])
    @pytest.mark.parametrize("column", US_TRIBAL_STATUS_OUTPUT_COLUMNS)
    def test_columns_that_disagree_stop_the_stage(
        self, people, column: str, fault: str
    ) -> None:
        person = _draw(_frame(people)).table("person")
        if fault == "missing":
            changed = person.drop(columns=column)
        else:
            changed = person.copy()
            if fault == "constant":
                changed[column] = False
            else:
                values = changed[column].astype(object).to_numpy(copy=True)
                values[3] = None if fault == "blank" else not values[3]
                changed[column] = values
        frame = _draw(_frame(people)).replace_tables(person=changed)
        with pytest.raises(SourceRuntimeError, match="must read one status"):
            _draw(frame)


class TestNothingElseMoves:
    def test_the_stage_adds_two_columns_at_the_end(self, set_targets) -> None:
        set_targets(A=5, M=2, H=1)
        people = [
            _person(
                ["A", "M", "H", "none"][index % 4],
                weight=1.5 + index,
                household=50 - index // 2,
                state_fips=40,
                note=f"person {index}",
                amount=index / 7,
                reports_a_disability=index % 3 == 0,
            )
            for index in range(40)
        ]
        frame = _frame(people)
        before = {entity: frame.table(entity).copy() for entity in frame.entities}
        after = _draw(frame)

        assert after.entities == frame.entities
        for entity, table in before.items():
            result = after.table(entity)
            if entity == "person":
                assert list(result.columns) == [
                    *table.columns,
                    *US_TRIBAL_STATUS_OUTPUT_COLUMNS,
                ]
                result = result[list(table.columns)]
            pd.testing.assert_frame_equal(result, table, check_exact=True)
            pd.testing.assert_frame_equal(frame.table(entity), table, check_exact=True)
        for entity in ("household", "person"):
            assert (
                after.resolve_weights(entity).values.tolist()
                == frame.resolve_weights(entity).values.tolist()
            )
        assert set(_status(after).tolist()) == {True, False}

    def test_the_stage_declares_exactly_its_two_outputs(self) -> None:
        spec = us_tribal_status_stage_spec()
        assert (
            spec.outputs
            == US_TRIBAL_STATUS_OUTPUT_COLUMNS
            == (
                "is_american_indian_or_alaska_native_for_medicaid_ce",
                "is_snap_abawd_indian_exempt",
            )
        )
        assert [operation.kind for operation in spec.operations] == [
            "read_table",
            "derive_tribal_status",
        ]
        assert (
            us_source_operation_handlers()["derive_tribal_status"]
            is derive_us_tribal_status_from_manifest
        )
        assert set(spec.outputs) <= set(US_RELEASE_REQUIRED_PERSON_SOURCE_COLUMNS)

    def test_the_stage_reads_three_survey_columns(self) -> None:
        # Written out here, so that another real column in place of one fails.
        assert US_TRIBAL_STATUS_REQUIRED_SOURCE_COLUMNS == (
            "PRDTRACE",
            "PRDTHSP",
            "has_indian_health_service_coverage_at_interview",
        )

    def test_the_build_draws_before_it_joins_the_acs_race_codes(self) -> None:
        # The join gives race code 3 to Pacific Islander, other-race and
        # multiracial ACS people. The stage and its checks are statements of
        # _main itself, so no arm of the build skips them.
        tool = _REPOSITORY / "tools" / "build_us_fiscal_refresh_release.py"
        (main,) = (
            node
            for node in ast.parse(tool.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef) and node.name == "_main"
        )
        calls = [
            statement.value
            for statement in main.body
            if isinstance(statement, ast.Assign | ast.Expr)
            and isinstance(statement.value, ast.Call)
        ]
        places = []
        for call in calls:
            name = ast.unparse(call.func)
            if name == "_national_check":
                name = ast.literal_eval(call.args[0])
            if name in {
                "national.snap_discretionary_exemption",
                "with_us_tribal_status_inputs",
                "national.tribal_status",
                "national.tribal_status_totals",
                "join_acs_release_predictors",
            }:
                places.append(name)
        assert places == [
            "national.snap_discretionary_exemption",
            "with_us_tribal_status_inputs",
            "national.tribal_status",
            "national.tribal_status_totals",
            "join_acs_release_predictors",
        ]
        # The draw takes the build's own seed, and the build goes on with its frame.
        (stage,) = (
            text
            for text in map(ast.unparse, main.body)
            if "with_us_tribal_status_inputs(" in text
        )
        assert stage == (
            "base_frame = with_us_tribal_status_inputs("
            "base_frame, seed=args.seed, time_period=PERIOD)"
        )


class TestTheStrictCheck:
    _PEOPLE = (
        _person("A", ihs=True, status=True),
        _person("A", status=False),
        _person("M", status=True),
        _person("H", status=False),
        _person("none", ihs=True, status=False),
        _person("none", status=False),
    )

    def _changed(self, position: int, **columns: object) -> Frame:
        people = [dict(person) for person in self._PEOPLE]
        people[position].update(columns)
        return _frame(people)

    def test_a_frame_that_follows_the_rule_passes(self) -> None:
        gate = us_tribal_status_signal_gate(_frame(self._PEOPLE))
        assert gate.passed, gate.failures
        # The check run refuses a result under any other name.
        assert gate.name == "tribal_status_signal"
        assert gate.details["records_with_the_status"] == 2
        assert gate.details["records_that_report_the_race"] == 4

    @pytest.mark.parametrize("position", [4, 5])
    @pytest.mark.parametrize("column", US_TRIBAL_STATUS_OUTPUT_COLUMNS)
    def test_the_status_without_the_race_fails(
        self, column: str, position: int
    ) -> None:
        both = dict.fromkeys(US_TRIBAL_STATUS_OUTPUT_COLUMNS, True)
        gate = us_tribal_status_signal_gate(self._changed(position, **both))
        assert not gate.passed
        assert (
            f"{column}: true for 1 person row(s) that don't report the race."
            in gate.failures
        )

    def test_the_race_and_ihs_coverage_without_the_status_fails(self) -> None:
        neither = dict.fromkeys(US_TRIBAL_STATUS_OUTPUT_COLUMNS, False)
        gate = us_tribal_status_signal_gate(self._changed(0, **neither))
        assert len(gate.failures) == 2
        assert all("race and IHS coverage" in line for line in gate.failures)

    @pytest.mark.parametrize("value", [True, None])
    def test_columns_that_differ_fail(self, value: object) -> None:
        gate = us_tribal_status_signal_gate(self._changed(1, **{_SNAP_INPUT: value}))
        assert gate.failures == ("the two columns differ on 1 row(s).",)

    def test_a_constant_column_fails(self) -> None:
        people = [_person("A", status=False), _person("none", status=False)]
        gate = us_tribal_status_signal_gate(_frame(people))
        assert len(gate.failures) == 2
        assert all("constant column" in line for line in gate.failures)

    @pytest.mark.parametrize("rate", [-0.01, 1.01, float("nan")])
    def test_a_rate_outside_0_to_1_fails(self, monkeypatch, rate: float) -> None:
        monkeypatch.setattr(
            tribal_status,
            "us_tribal_status_draw_rates",
            lambda *args: {"A": 0.5, "M": rate, "H": 0.5},
        )
        gate = us_tribal_status_signal_gate(_frame(self._PEOPLE))
        assert gate.failures == (f"group M: the rate {rate!r} is outside 0 to 1.",)

    @pytest.mark.parametrize("check", [us_tribal_status_signal_gate, None])
    @pytest.mark.parametrize("column", US_TRIBAL_STATUS_OUTPUT_COLUMNS)
    def test_a_missing_output_fails_both_checks(self, column: str, check) -> None:
        people = [dict(person) for person in self._PEOPLE]
        for person in people:
            del person[column]
        gate = (check or us_tribal_status_totals_gate)(_frame(people))
        assert gate.failures == (f"person column(s) missing: {column}.",)

    @pytest.mark.parametrize("check", [us_tribal_status_signal_gate, None])
    def test_a_blank_race_code_fails_both_checks(self, check) -> None:
        frame = self._changed(5, **{_RACE: None})
        gate = (check or us_tribal_status_totals_gate)(frame)
        assert not gate.passed
        assert f"{_RACE} is blank" in gate.failures[0]


class TestTheTotalsCheck:
    @pytest.fixture(autouse=True)
    def targets(self, set_targets) -> None:
        set_targets(A=100, M=60, H=20)

    @staticmethod
    def _on_target(*groups: str) -> list[dict[str, object]]:
        """One person with IHS coverage for each group, who fills its target."""

        weights = {"A": 100, "M": 60, "H": 20}
        return [
            _person(group, weight=weights[group], ihs=True, status=True)
            for group in groups
        ]

    @pytest.mark.parametrize(
        ("group", "others", "total", "passes"),
        [
            ("A", ("M", "H"), 100, True),
            ("A", ("M", "H"), 114, True),
            ("A", ("M", "H"), 116, False),
            ("A", ("M", "H"), 84, False),
            ("M", ("A", "H"), 68, True),
            ("M", ("A", "H"), 70, False),
            ("M", ("A", "H"), 50, False),
        ],
    )
    def test_groups_a_and_m_may_miss_by_15_percent(
        self, group: str, others: tuple[str, ...], total: float, passes: bool
    ) -> None:
        people = [
            _person(group, weight=total, status=True),
            _person(group, weight=500, status=False),
            *self._on_target(*others),
        ]
        gate = us_tribal_status_totals_gate(_frame(people))
        assert gate.passed is passes, gate.failures
        assert [line[:7] for line in gate.failures] == (
            [] if passes else [f"group {group}"]
        )
        measured = gate.details["groups"][group]
        target = {"A": 100, "M": 60}[group]
        assert measured == pytest.approx(
            {
                "records": 2,
                "weight": total + 500,
                "weight_with_ihs_coverage": 0,
                "rate": target / (total + 500),
                "target": target,
                "base": target,
                "total_with_status": total,
                "allowed_distance": 0.15 * target,
            }
        )

    def test_the_total_is_held_to_ihs_reporters_where_they_exceed_the_target(
        self,
    ) -> None:
        people = [
            _person("A", weight=130, ihs=True, status=True),
            _person("A", weight=500, status=False),
            *self._on_target("M", "H"),
        ]
        gate = us_tribal_status_totals_gate(_frame(people))
        assert gate.passed, gate.failures
        assert gate.name == "tribal_status_totals"
        assert gate.details["groups"]["A"]["base"] == 130
        assert gate.details["groups"]["A"]["rate"] == 0

    def test_an_empty_group_fails(self) -> None:
        gate = us_tribal_status_totals_gate(
            _frame([*self._on_target("A", "M"), _person(status=False)])
        )
        assert gate.failures == (
            "group H: 0 weighted people have the status, more than 3 away from 20.",
        )

    @pytest.mark.parametrize(
        ("share_a_draw", "drawn", "passes", "standard_error", "allowed"),
        [
            # 100 people without IHS coverage, weight 4 each, so the rate is
            # 10 / 400. Alone, each is a draw: 0.025 x 0.975 x 100 x 4 squared.
            ("nobody", 7, True, 39**0.5, 18.7),
            ("nobody", 8, False, 39**0.5, 18.7),
            # In pairs, a draw weighs 8: 0.025 x 0.975 x 50 x 8 squared.
            ("household", 4, True, 78**0.5, 26.5),
            ("household", 5, False, 78**0.5, 26.5),
            ("tax-file copy", 4, True, 78**0.5, 26.5),
            ("tax-file copy", 5, False, 78**0.5, 26.5),
        ],
    )
    def test_group_h_may_miss_by_three_standard_errors_of_its_draws(
        self,
        share_a_draw: str,
        drawn: int,
        passes: bool,
        standard_error: float,
        allowed: float,
    ) -> None:
        people = []
        for index in range(100):
            pair = index if share_a_draw == "nobody" else index // 2
            identity: dict[str, object] = {"household": 1_000 + index}
            if share_a_draw == "household":
                identity["household"] = 1_000 + pair
            people.append(
                _person(
                    "H",
                    weight=4,
                    status=pair < drawn,
                    source_year=2024,
                    source_household_id=pair,
                    **identity,
                )
            )
        for index, person in enumerate(
            [
                _person("H", weight=10, ihs=True, status=True),
                *self._on_target("A", "M"),
            ]
        ):
            people.append(
                {
                    **person,
                    "household": index + 1,
                    "source_year": 2023,
                    "source_household_id": index,
                }
            )
        gate = us_tribal_status_totals_gate(_frame(people))
        measured = gate.details["groups"]["H"]
        assert measured["rate"] == pytest.approx(0.025)
        assert measured["standard_error"] == pytest.approx(standard_error)
        assert measured["allowed_distance"] == pytest.approx(allowed, abs=0.05)
        drawn_weight = 4 if share_a_draw == "nobody" else 8
        assert measured["total_with_status"] == 10 + drawn * drawn_weight
        assert gate.passed is passes, gate.failures
        # The 10 with IHS coverage are within 18.7 of the target alone.
        assert measured["would_pass_with_nobody_drawn"] is True

    @pytest.mark.parametrize(
        ("ihs_weight", "people", "weight", "would_pass"),
        [
            # The target is 20. Three standard errors are 18.7, then 13.3.
            (10, 100, 4, True),
            (0, 1_000, 1, False),
            # Three standard errors are under 1 here, so the 15% decides: 3.
            (18, 1_000, 0.01, True),
            (16, 1_000, 0.01, False),
        ],
    )
    def test_it_says_whether_group_h_would_pass_with_nobody_drawn(
        self, ihs_weight: float, people: int, weight: float, would_pass: bool
    ) -> None:
        frame = _frame(
            [
                *[_person("H", weight=ihs_weight, ihs=True, status=True)]
                * bool(ihs_weight),
                *[_person("H", weight=weight, status=False)] * people,
                *self._on_target("A", "M"),
            ]
        )
        gate = us_tribal_status_totals_gate(frame)
        details = gate.details["groups"]
        assert details["H"]["would_pass_with_nobody_drawn"] is would_pass
        # Nobody in group H is drawn here, so the check itself must agree.
        assert gate.passed is would_pass, gate.failures
        assert "would_pass_with_nobody_drawn" not in details["A"]

    def test_only_group_h_has_the_wider_band(self) -> None:
        # Group A is 60 away from its target of 100: inside three standard errors,
        # 116, and outside 15%.
        people = [_person("A", weight=20, status=index < 2) for index in range(20)]
        frame = _frame([*people, *self._on_target("M", "H")])
        gate = us_tribal_status_totals_gate(frame)
        assert [line[:7] for line in gate.failures] == ["group A"]
        assert "standard_error" not in gate.details["groups"]["A"]


class TestTheReportByState:
    _PEOPLE = (
        ("04", "A", 30, True, True),
        ("04", "A", 10, True, True),
        ("04", "A", 25, True, False),
        ("04", "none", 50, False, True),
        ("02", "A", 60, True, True),
        ("48", "A", 70, False, True),
    )

    def _frame(self, *, without: str | None = None) -> Frame:
        people = [
            _person(
                group,
                weight=weight,
                status=status,
                state_fips=int(state),
                **{_REPORTS_MEDICAID: medicaid},
            )
            for state, group, weight, status, medicaid in self._PEOPLE
        ]
        for person in people:
            person.pop(without, None)
        return _frame(people)

    def test_it_counts_people_with_the_status_who_report_medicaid(self) -> None:
        report = us_tribal_status_medicaid_by_state(self._frame())
        states = report["states"]
        assert set(states) == {"02", "04", "06", "35", "40", "48"}
        assert states["04"] == {
            "state": "Arizona",
            "people": 40,
            "share": 0.4,
            "published_people": 159_375,
            "published_share": 0.169,
            "ratio": 40 / 159_375,
        }
        assert states["02"]["people"] == 60
        # Texas has no published number here, and nobody with the status.
        assert states["48"] == {"state": "Texas", "people": 0, "share": 0}
        assert report["united_states"] == {
            "people": 100,
            "published_people": 941_168,
            "ratio": 100 / 941_168,
        }
        assert "aren't the same thing" in report["what_is_compared"]
        assert "https://www.nihb.org/" in report["published_source"]

    def test_the_published_shares_are_the_reports(self) -> None:
        states = us_tribal_status_medicaid_by_state(self._frame())["states"]
        assert {
            state["state"]: (state["published_people"], state["published_share"])
            for state in states.values()
            if "published_people" in state
        } == {
            "Oklahoma": (160_339, 0.170),
            "Arizona": (159_375, 0.169),
            "New Mexico": (104_700, 0.111),
            "California": (71_304, 0.076),
            "Alaska": (66_825, 0.071),
        }

    @pytest.mark.parametrize("without", [_REPORTS_MEDICAID, "state_fips", None])
    def test_it_never_fails_the_totals_check(self, set_targets, without) -> None:
        # Group A's 125 weighted people with the status, and nobody else's.
        set_targets(A=125, M=1, H=1)
        frame = self._frame(without=without)
        gate = us_tribal_status_totals_gate(frame)
        assert [line[:7] for line in gate.failures] == ["group M", "group H"]
        report = gate.details["medicaid_by_state"]
        if without is None:
            # Nobody lives in Oklahoma.
            assert report["states"]["40"]["people"] == 0
            assert report["states"]["40"]["ratio"] == 0
        else:
            assert report["missing_columns"] == [without]
            assert "states" not in report

    def test_nobody_on_medicaid_is_a_report_too(self) -> None:
        frame = _frame([_person("A", status=True, state_fips=40)])
        person = frame.table("person").assign(**{_REPORTS_MEDICAID: [None]})
        report = us_tribal_status_medicaid_by_state(frame.replace_tables(person=person))
        assert report["states"]["40"]["share"] == 0
        assert report["united_states"]["people"] == 0


class TestTheNumbersAndTheWords:
    def test_the_targets_follow_from_the_published_shares(self) -> None:
        stand_in = 2_800_000
        alone, with_another = 0.386, 0.383
        hispanic = round(0.070 * (alone + with_another), 3)
        assert us_tribal_status_targets() == pytest.approx(
            {
                "A": alone * stand_in,
                "M": (with_another - hispanic) * stand_in,
                "H": hispanic * stand_in,
            }
        )
        assert sum(us_tribal_status_targets().values()) == 2_153_200

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"H": None}, "one target for each of the groups"),
            ({"H": {"value": 20}}, "target H requires a value and a source"),
            ({"H": {"value": 0, "source": "https://x"}}, "must be a positive number"),
        ],
    )
    def test_a_target_needs_a_value_and_a_source(
        self, change: dict[str, object], message: str
    ) -> None:
        (derive,) = us_tribal_status_stage_spec().operations[1:]
        declared = {**derive.parameters["group_targets"], **change}
        declared = {key: value for key, value in declared.items() if value}
        operation = dataclasses.replace(
            derive, parameters={**derive.parameters, "group_targets": declared}
        )
        with pytest.raises(SourceRuntimeError, match=message):
            tribal_status._group_targets(operation)

    def test_the_texts_say_what_the_status_is_not(self) -> None:
        change_note = _REPOSITORY / "changelog.d" / "1657-tribal-status.added.md"
        for text in (
            tribal_status.__doc__ or "",
            us_tribal_status_stage_spec().notes,
            change_note.read_text(encoding="utf-8"),
        ):
            assert _STATEMENT in " ".join(text.split())
