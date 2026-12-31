"""Tests split from packages/microcosm-build/tests/test_release_input_coverage.py."""

# ruff: noqa: F403, F405
import functools
from collections import Counter

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.release_input_coverage as coverage_module
from microcosm.build.us_runtime.post_export_requests import RECORDS_REQUESTS_ONLY
from microcosm.build.us_runtime.release_input_coverage import (
    US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION,
    ListParameterEdit,
    resolve_probe_parameter_changes,
)
from microcosm.frame import VariableMetadata
from test_support.microcosm_build.release_input_coverage import *

_TAX_YEAR_2024 = "2024-01-01.2024-12-31"
_TAX_YEAR_2026 = "2026-01-01.2026-12-31"
_ALD_DEDUCTIONS = "gov.irs.ald.deductions"
_QBI_INCOME_DEFINITION = "gov.irs.deductions.qbi.income_definition"
_SNAP_UNEARNED_SOURCES = "gov.usda.snap.income.sources.unearned"
_SNAP_ALLOWED_DEDUCTIONS = "gov.usda.snap.income.deductions.allowed"

# The H.R.1 restoration probes (#767) restore an immigration-status list to its
# pre-H.R.1 set, so each declares exactly the statuses it restores: added back
# to the Medicaid and SNAP eligible lists, removed from the ACA ineligible list.
_HUMANITARIAN_STATUSES = (
    "REFUGEE",
    "ASYLEE",
    "DEPORTATION_WITHHELD",
    "CONDITIONAL_ENTRANT",
    "PAROLED_ONE_YEAR",
)
_HR1_RESTORATION_EDITS = {
    "hr1_medicaid_humanitarian_eligibility_restoration": (
        "gov.hhs.medicaid.eligibility.eligible_immigration_statuses",
        (),
        _HUMANITARIAN_STATUSES,
    ),
    "hr1_aca_lawful_presence_restoration": (
        "gov.aca.ineligible_immigration_statuses",
        ("TPS", "REFUGEE", "ASYLEE", "DEPORTATION_WITHHELD", "PAROLED_ONE_YEAR"),
        (),
    ),
    "hr1_snap_humanitarian_eligibility_restoration": (
        "gov.usda.snap.eligibility.eligible_immigration_statuses",
        (),
        _HUMANITARIAN_STATUSES,
    ),
}

# The shipped probes that change a list-valued parameter. Each declares only
# the items it removes or adds; the rest of the list is the installed engine's.
# A source or deduction probe changes one item; an H.R.1 restoration probe
# changes the statuses in _HR1_RESTORATION_EDITS.
_SHIPPED_LIST_EDIT_PROBE_IDS = frozenset(
    {
        "qbi_farm_operations_income_exclusion",
        "qbi_farm_rent_income_exclusion",
        "domestic_production_ald_reactivation",
        "child_support_received_snap_exclusion",
        "child_support_expense_snap_deduction_abolition",
        "disability_benefits_snap_exclusion",
        "workers_compensation_snap_exclusion",
        "educator_expense_ald_abolition",
        "alimony_expense_ald_abolition",
        "niit_passive_pass_through_exclusion",
        *_HR1_RESTORATION_EDITS,
    }
)

_MUTATED_MANIFEST_NAME = "release_input_coverage_manifest.json"

# Scalar parameter values a probe may pin: never a list or a tuple.
_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False),
    st.text(max_size=8),
)
# Dotted paths of at most five segments, so none collides with the list-edit
# probe's six-segment SNAP path.
_PATHS = st.from_regex(r"gov(\.[a-z_]{1,10}){1,4}", fullmatch=True)
_PERIOD_KEYS = st.from_regex(r"20[0-9]{2}-01-01\.20[0-9]{2}-12-31", fullmatch=True)


@st.composite
def _valid_list_edits(draw) -> ListParameterEdit:
    """Any valid edit: a bounded period and disjoint, unique, non-empty items."""
    start = draw(st.dates())
    stop = draw(st.dates(min_value=start))
    items = draw(st.lists(st.text(min_size=1, max_size=12), min_size=1, unique=True))
    removed = draw(st.lists(st.booleans(), min_size=len(items), max_size=len(items)))
    return ListParameterEdit(
        period=f"{start.isoformat()}.{stop.isoformat()}",
        remove=tuple(item for item, drop in zip(items, removed, strict=True) if drop),
        add=tuple(item for item, drop in zip(items, removed, strict=True) if not drop),
    )


def _list_edit_probe(**overrides) -> ReformCoverageProbe:
    """A SNAP source exclusion declared only as a list edit."""
    kwargs = {
        "id": "workers_compensation_snap_exclusion",
        "name": "Workers' compensation excluded from SNAP unearned income",
        "parameter_changes": {},
        "list_edits": {
            _SNAP_UNEARNED_SOURCES: ListParameterEdit(
                _TAX_YEAR_2024, remove=("workers_compensation",)
            )
        },
        "budget_measure": "snap",
        "binding_inputs": ("workers_compensation",),
        "min_abs_effect": 1_000_000.0,
        "reason": "The exclusion binds only through workers' compensation.",
        "issue": "PolicyEngine/microcosm#32",
        "period": 2024,
    }
    kwargs.update(overrides)
    return ReformCoverageProbe(**kwargs)


@functools.cache
def _shipped_manifest_text() -> str:
    return (
        files("microcosm.build.us")
        .joinpath(US_RELEASE_INPUT_COVERAGE_RESOURCE)
        .read_text(encoding="utf-8")
    )


def _shipped_payload() -> dict:
    """A fresh, mutable copy of the committed manifest JSON."""
    return json.loads(_shipped_manifest_text())


def _raw_probe(payload: dict, probe_id: str) -> dict:
    return next(
        raw for raw in payload["reform_coverage_probes"] if raw["id"] == probe_id
    )


def _holds_a_list(value: object) -> bool:
    if isinstance(value, list):
        return True
    if isinstance(value, dict):
        return any(_holds_a_list(item) for item in value.values())
    return False


def _load_mutated_manifest(tmp_path: Path, mutate) -> ReleaseInputCoverageManifest:
    """Load the committed manifest JSON after ``mutate(payload)`` edits it."""
    payload = _shipped_payload()
    mutate(payload)
    path = tmp_path / _MUTATED_MANIFEST_NAME
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_release_input_coverage_manifest(str(path))


def _with_list_edits(probe_id: str, list_edits: object):
    def mutate(payload: dict) -> None:
        _raw_probe(payload, probe_id)["list_edits"] = list_edits

    return mutate


@functools.cache
def _shipped_manifest() -> ReleaseInputCoverageManifest:
    return load_release_input_coverage_manifest()


@functools.cache
def _shipped_known_gaps() -> tuple[str, ...]:
    return tuple(gap.variable for gap in load_ecps_parity_known_gaps())


def _shipped_list_edits() -> list[tuple[str, str, ListParameterEdit]]:
    """``(probe id, path, edit)`` for every list edit the shipped manifest declares."""
    return [
        (probe.id, path, edit)
        for probe in _shipped_manifest().probes
        for path, edit in probe.list_edits.items()
    ]


def _fitting_baselines() -> dict[str, list[str]]:
    """Per path, a synthetic baseline every shipped list edit fits.

    It holds each item a shipped edit removes, none that one adds, and one
    unrelated item, so it copies no engine list.
    """
    baselines: dict[str, list[str]] = {}
    for _, path, edit in _shipped_list_edits():
        baseline = baselines.setdefault(path, ["unrelated_item"])
        baseline.extend(item for item in edit.remove if item not in baseline)
    return baselines


def _recording_baseline(baselines: dict[str, list[str]], calls: list):
    def baseline(path: str, edit: ListParameterEdit) -> list[str]:
        calls.append((path, edit))
        return list(baselines[path])

    return baseline


def _refusing_baseline(calls: list):
    def baseline(path: str, edit: ListParameterEdit) -> list[str]:
        calls.append((path, edit))
        raise ValueError(f"{path}: this baseline must not be read.")

    return baseline


class _GraphEngine:
    """The engine-graph surface the manifest check reads: ``variables()``, and
    ``variable_metadata``/``variable_unit`` for the probes' budget measures.

    Each name in ``measures`` answers as the unit its probe declares (a
    person-level boolean for ``persons``, a ``currency-USD`` unit for ``usd``),
    so the measure-unit check (microcosm#767) finds nothing and only the
    findings a test sets up remain.
    """

    def __init__(self, variables, measures: dict[str, str] | None = None) -> None:
        self._variables = frozenset(variables)
        self._measures = dict(measures or {})

    def variables(self) -> list[str]:
        return sorted(self._variables)

    def _measure_unit(self, name: str) -> str:
        if name not in self._measures:
            raise ValueError(f"{name!r} is not a variable of this engine.")
        return self._measures[name]

    def variable_metadata(self, name: str) -> VariableMetadata:
        if self._measure_unit(name) == "persons":
            return VariableMetadata(name, "person", "bool", "year")
        # The usd check reads only the unit.
        return VariableMetadata(name, "household", "float", "year")

    def variable_unit(self, name: str) -> str | None:
        return None if self._measure_unit(name) == "persons" else "currency-USD"


class _GraphlessEngine:
    """An adapter whose country package is missing, as in the engine-free job."""

    def variables(self) -> list[str]:
        raise ImportError("policyengine-us is not installed.")


def _shipped_graph_engine(*, drop: str | None = None) -> _GraphEngine:
    """Every declared column and probe binding input, as live input leaves,
    and every probe's budget measure in the unit the probe declares."""
    manifest = _shipped_manifest()
    names = set(manifest.declared_columns)
    for probe in manifest.probes:
        names.update(probe.binding_inputs)
    names.discard(drop)
    measures = {probe.budget_measure: probe.measure_unit for probe in manifest.probes}
    return _GraphEngine(names, measures)


def _check_shipped_manifest(**kwargs) -> None:
    kwargs.setdefault("manifest", _shipped_manifest())
    kwargs.setdefault("parity_known_gaps", _shipped_known_gaps())
    assert_release_input_coverage_manifest_current(**kwargs)


def test_reform_probe_requires_exactly_one_reform_kind() -> None:
    kwargs = {
        "id": "form_4952",
        "name": "Form 4952 neutralization",
        "budget_measure": "income_tax",
        "binding_inputs": ("investment_income_elected_form_4952",),
        "min_abs_effect": 1_000_000.0,
        "reason": "The neutralization binds only through the input.",
        "issue": "PolicyEngine/microcosm#274",
    }
    with pytest.raises(ValueError, match="exactly one"):
        ReformCoverageProbe(parameter_changes={}, **kwargs)
    with pytest.raises(ValueError, match="exactly one"):
        ReformCoverageProbe(
            parameter_changes={"some.parameter": {"2024-01-01": 0}},
            neutralized_variable="investment_income_elected_form_4952",
            **kwargs,
        )
    with pytest.raises(ValueError, match="binding_inputs"):
        ReformCoverageProbe(
            parameter_changes={},
            neutralized_variable="different_input",
            **kwargs,
        )


class TestReformProbeListEdits:
    """A probe declares a list change as an edit and never pins the whole list."""

    def test_list_edits_only_probe_is_valid(self) -> None:
        probe = _list_edit_probe()

        assert probe.parameter_changes == {}
        assert probe.neutralized_variable is None
        assert probe.list_edits == {
            _SNAP_UNEARNED_SOURCES: ListParameterEdit(
                _TAX_YEAR_2024, remove=("workers_compensation",)
            )
        }

    def test_list_edits_with_neutralized_variable_is_refused(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            _list_edit_probe(neutralized_variable="workers_compensation")

    @pytest.mark.parametrize(
        "pinned",
        [
            {_TAX_YEAR_2024: ["ssi", "social_security"]},
            {_TAX_YEAR_2024: ("ssi", "social_security")},
            {"2023-01-01.2023-12-31": 0, _TAX_YEAR_2024: ["ssi"]},
            ["ssi", "social_security"],
            ("ssi", "social_security"),
            [],
        ],
        ids=[
            "period_list",
            "period_tuple",
            "list_beside_a_scalar_period",
            "shorthand_list",
            "shorthand_tuple",
            "empty_shorthand_list",
        ],
    )
    def test_pinned_list_in_parameter_changes_points_to_list_edits(
        self, pinned
    ) -> None:
        with pytest.raises(ValueError, match="pins a whole list") as raised:
            _list_edit_probe(
                parameter_changes={_SNAP_UNEARNED_SOURCES: pinned}, list_edits={}
            )

        assert _SNAP_UNEARNED_SOURCES in str(raised.value)
        assert "list_edits" in str(raised.value)

    def test_path_in_both_parameter_changes_and_list_edits_is_refused(self) -> None:
        with pytest.raises(
            ValueError, match="both parameter_changes and list_edits"
        ) as raised:
            _list_edit_probe(
                parameter_changes={_SNAP_UNEARNED_SOURCES: {_TAX_YEAR_2024: 0}}
            )

        assert _SNAP_UNEARNED_SOURCES in str(raised.value)

    @pytest.mark.parametrize(
        "edit",
        [
            {"period": _TAX_YEAR_2024, "remove": ["workers_compensation"]},
            ("workers_compensation",),
            None,
        ],
        ids=["json_shape", "bare_items", "none"],
    )
    def test_list_edit_value_must_be_a_list_parameter_edit(self, edit) -> None:
        with pytest.raises(ValueError, match="must be a ListParameterEdit"):
            _list_edit_probe(list_edits={_SNAP_UNEARNED_SOURCES: edit})

    def test_scalar_and_list_changes_on_different_paths_are_valid(self) -> None:
        probe = _list_edit_probe(
            parameter_changes={"gov.example.switch": {_TAX_YEAR_2024: 0}}
        )

        assert set(probe.parameter_changes) == {"gov.example.switch"}
        assert set(probe.list_edits) == {_SNAP_UNEARNED_SOURCES}
        # Resolution keeps the scalar change as declared and applies the edit
        # to the injected baseline, without touching the probe's own mapping.
        resolved = resolve_probe_parameter_changes(
            probe,
            lambda path, edit: ["ssi", "workers_compensation", "social_security"],
        )
        assert resolved == {
            "gov.example.switch": {_TAX_YEAR_2024: 0},
            _SNAP_UNEARNED_SOURCES: {_TAX_YEAR_2024: ["ssi", "social_security"]},
        }
        assert probe.parameter_changes == {"gov.example.switch": {_TAX_YEAR_2024: 0}}

    # Invariant: a probe refuses any list or tuple in parameter_changes, as a
    # scalar shorthand or under any period, and the refusal names the path and
    # points to list_edits.
    @settings(max_examples=60, deadline=None)
    @given(
        path=_PATHS,
        items=st.lists(st.text(min_size=1, max_size=10), max_size=4),
        as_tuple=st.booleans(),
        shorthand=st.booleans(),
        other_periods=st.dictionaries(_PERIOD_KEYS, _SCALARS, max_size=3),
    )
    def test_any_pinned_list_is_refused(
        self, path, items, as_tuple, shorthand, other_periods
    ) -> None:
        pinned = tuple(items) if as_tuple else list(items)
        periods = pinned if shorthand else {**other_periods, _TAX_YEAR_2024: pinned}

        with pytest.raises(ValueError, match="pins a whole list") as raised:
            _list_edit_probe(parameter_changes={path: periods}, list_edits={})

        assert path in str(raised.value)
        assert "list_edits" in str(raised.value)

    # Invariant: scalar period values (null, booleans, numbers, strings) beside
    # a list edit on another path are never mistaken for a pinned list.
    @settings(max_examples=60, deadline=None)
    @given(
        path=_PATHS,
        periods=st.dictionaries(_PERIOD_KEYS, _SCALARS, min_size=1, max_size=4),
    )
    def test_scalar_parameter_changes_beside_a_list_edit_are_accepted(
        self, path, periods
    ) -> None:
        probe = _list_edit_probe(parameter_changes={path: periods})

        assert probe.parameter_changes == {path: periods}
        assert set(probe.list_edits) == {_SNAP_UNEARNED_SOURCES}


class TestReformCoverageSmokeGate:
    @pytest.mark.parametrize("flag", [True, False], ids=["recording", "scoring"])
    def test_recording_simulate_gets_probes_and_builds_no_reform(
        self, monkeypatch, flag
    ) -> None:
        # Sol review of microcosm#1197, finding 3: the post-export plan dry run
        # flags its simulate as RECORDS_REQUESTS_ONLY, so the gate builds no
        # reform (and resolves no list edit) while recording; a simulate
        # without the flag still gets each probe's built reform.
        built: list[str] = []

        def build(probe):
            built.append(probe.id)
            return f"REFORM:{probe.id}"

        monkeypatch.setattr(smoke_module, "_build_reform", build)
        received: list[object] = []

        def simulate(reform):
            received.append(reform)
            return _Sim(4.16e10 if reform is not None else 4.0e10)

        if flag:
            setattr(simulate, RECORDS_REQUESTS_ONLY, True)
        probes = [_probe(), _list_edit_probe()]
        result = us_reform_coverage_smoke_gate(
            simulate=simulate, probes=probes, period=2024
        )

        assert received[0] is None
        if flag:
            assert built == []
            assert received[1:] == probes
            recorded = result.details["results"][_list_edit_probe().id]
            assert recorded["list_edits"][_SNAP_UNEARNED_SOURCES]["resolved"] is None
        else:
            assert built == [probe.id for probe in probes]
            assert received[1:] == [f"REFORM:{probe.id}" for probe in probes]

    def test_zero_bound_reform_fails(self, monkeypatch) -> None:
        # Case 5: with the asset inputs absent, everyone already passes the SSI
        # resource test, so raising the limit moves nothing — baseline and reform
        # score the same total and the bound reform reads as a coverage hole.
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")

        def simulate(reform):  # noqa: ARG001 - baseline == reform on purpose
            return _Sim(4.0e10)

        result = us_reform_coverage_smoke_gate(
            simulate=simulate, probes=[_probe()], period=2024
        )
        assert not result.passed
        assert result.details["results"]["ssi_probe"]["effect"] == 0.0
        assert "did not bind" in result.failures[0]
        assert "bank_account_assets" in result.failures[0]

    def test_bound_reform_with_effect_passes(self, monkeypatch) -> None:
        # The green counterpart: when the assets are carried, the same reform
        # moves SSI by ~$1.6B (the dense-native reference), clearing the floor.
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")

        def simulate(reform):
            return _Sim(4.16e10 if reform == "REFORM" else 4.0e10)

        result = us_reform_coverage_smoke_gate(
            simulate=simulate, probes=[_probe()], period=2024
        )
        assert result.passed
        assert result.details["results"]["ssi_probe"]["effect"] == pytest.approx(1.6e9)

    def test_wrong_signed_effect_fails(self, monkeypatch) -> None:
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")

        def simulate(reform):
            return _Sim(3.0e10 if reform == "REFORM" else 4.0e10)

        result = us_reform_coverage_smoke_gate(
            simulate=simulate, probes=[_probe()], period=2024
        )
        assert not result.passed
        assert result.details["results"]["ssi_probe"]["effect"] == -1.0e10
        assert "expected a positive effect" in result.failures[0]
        # |effect| clears the floor, so the reform binds: the message points at
        # the probe definition, not at absent inputs.
        assert "binds, but in the opposite direction" in result.failures[0]
        assert "absent or degenerate" not in result.failures[0]

    def test_wrong_signed_effect_below_floor_reads_as_not_binding(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")

        def simulate(reform):
            return _Sim(4.0e10 - 1.0 if reform == "REFORM" else 4.0e10)

        result = us_reform_coverage_smoke_gate(
            simulate=simulate, probes=[_probe()], period=2024
        )
        assert not result.passed
        assert "did not bind" in result.failures[0]
        assert "opposite direction" not in result.failures[0]

    def test_negative_tip_effect_uses_probe_period_and_passes(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")
        periods: list[int] = []

        class RecordingSim(_Sim):
            def calculate(self, measure: str, period):
                periods.append(period)
                return super().calculate(measure, period)

        def simulate(reform):
            return RecordingSim(10.5e9 if reform == "REFORM" else 10.0e9)

        result = us_reform_coverage_smoke_gate(
            simulate=simulate,
            probes=[_tips_probe()],
            period=2024,
        )

        assert result.passed
        assert periods == [2026, 2026]
        assert result.details["default_period"] == 2024
        tip_result = result.details["results"]["tips_probe"]
        assert tip_result["period"] == 2026
        assert tip_result["effect"] == pytest.approx(-0.5e9)
        assert tip_result["expected_sign"] == "negative"

    def test_negative_overtime_effect_passes_and_wrong_sign_fails(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")

        passing = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(10.5e9 if reform else 10.0e9),
            probes=[_overtime_probe()],
        )
        assert passing.passed
        assert passing.details["results"]["obbba_no_tax_on_overtime"][
            "effect"
        ] == pytest.approx(-0.5e9)

        wrong_sign = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(9.5e9 if reform else 10.0e9),
            probes=[_overtime_probe()],
        )
        assert not wrong_sign.passed
        assert "expected a negative effect" in wrong_sign.failures[0]

    def test_either_sign_probe_passes_both_directions_and_keeps_floor_teeth(
        self, monkeypatch
    ) -> None:
        # A signed, two-channel input (e.g. farm_operations_income: measured
        # ASEC leg plus donor-pinned PUF leg) proves COVERAGE by moving the
        # measure at all — the aggregate direction is a property of the frame
        # mix, not of coverage. "either" accepts the floor in both directions
        # while a structural (sub-floor) effect still fails.
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")
        probe = ReformCoverageProbe(
            id="either_probe",
            name="Signed two-channel leaf exclusion",
            parameter_changes={"gov.example.switch": {"2026-01-01.2026-12-31": 0}},
            budget_measure="income_tax",
            binding_inputs=("farm_operations_income",),
            min_abs_effect=1_000_000.0,
            reason="The exclusion binds through a signed leaf.",
            issue="PolicyEngine/microcosm#298",
            effect_direction="baseline_minus_reform",
            expected_sign="either",
        )

        positive = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(9.0e9 if reform else 10.0e9),
            probes=[probe],
        )
        assert positive.passed

        negative = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(11.0e9 if reform else 10.0e9),
            probes=[probe],
        )
        assert negative.passed

        structural_zero = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(10.0e9 + (1.0e5 if reform else 0.0)),
            probes=[probe],
        )
        assert not structural_zero.passed
        assert "an effect in either direction" in structural_zero.failures[0]

    def test_dollar_probe_states_its_floor_in_dollars(self, monkeypatch) -> None:
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")
        result = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(10.0e9), probes=[_probe()]
        )
        assert not result.passed
        assert (
            "scores +0 on ssi for 2024; expected a positive effect with "
            "magnitude at least $1,000,000,000." in result.failures[0]
        )
        assert result.details["results"]["ssi_probe"]["measure_unit"] == "usd"

    def test_people_count_probe_states_effect_and_floor_in_people(
        self, monkeypatch
    ) -> None:
        # A person-level boolean measure (medicaid_enrolled) sums weighted
        # people, so the gate must state the effect and floor as people, not
        # print a dollar floor (microcosm#767).
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")
        probe = ReformCoverageProbe(
            id="enrollment_probe",
            name="Status-list restoration",
            parameter_changes={},
            list_edits={
                "gov.example.statuses": ListParameterEdit(
                    "2027-01-01.2100-12-31", add=("REFUGEE",)
                )
            },
            budget_measure="medicaid_enrolled",
            binding_inputs=("immigration_status_str",),
            min_abs_effect=10_000.0,
            reason="The restoration binds through the status leaf.",
            issue="PolicyEngine/microcosm#767",
            period=2027,
            measure_unit="persons",
        )

        undersized = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(2_000.0 if reform else 0.0),
            probes=[probe],
        )
        assert not undersized.passed
        failure = undersized.failures[0]
        assert "scores +2,000 persons on medicaid_enrolled for 2027" in failure
        assert "magnitude at least 10,000 persons." in failure
        assert "$" not in failure
        result = undersized.details["results"]["enrollment_probe"]
        assert result["measure_unit"] == "persons"

        passing = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(250_000.0 if reform else 0.0),
            probes=[probe],
        )
        assert passing.passed

    def test_probe_rejects_unknown_measure_unit(self) -> None:
        with pytest.raises(ValueError, match="measure_unit must be one of"):
            ReformCoverageProbe(
                id="bad_unit",
                name="Bad unit",
                parameter_changes={"gov.example.switch": {"2026": 0}},
                budget_measure="medicaid_enrolled",
                binding_inputs=("x",),
                min_abs_effect=1.0,
                reason="r.",
                issue="PolicyEngine/microcosm#1",
                measure_unit="households",
            )

    def test_probe_rejects_unknown_expected_sign(self) -> None:
        with pytest.raises(ValueError, match="expected_sign must be"):
            ReformCoverageProbe(
                id="bad_sign",
                name="Bad sign",
                parameter_changes={"gov.example.switch": {"2026": 0}},
                budget_measure="income_tax",
                binding_inputs=("x",),
                min_abs_effect=1.0,
                reason="r.",
                issue="PolicyEngine/microcosm#1",
                expected_sign="sideways",
            )

    def test_negative_auto_loan_effect_passes_and_wrong_sign_fails(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(smoke_module, "_build_reform", lambda changes: "REFORM")

        passing = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(10.5e9 if reform else 10.0e9),
            probes=[_auto_loan_probe()],
        )
        assert passing.passed
        result = passing.details["results"]["obbba_auto_loan_interest"]
        assert result["effect"] == pytest.approx(-0.5e9)
        assert result["period"] == 2026

        wrong_sign = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(9.5e9 if reform else 10.0e9),
            probes=[_auto_loan_probe()],
        )
        assert not wrong_sign.passed
        assert "expected a negative effect" in wrong_sign.failures[0]

    def test_probeless_gate_is_refused(self) -> None:
        # A probe-less smoke gate would pass vacuously — refuse it.
        with pytest.raises(ValueError, match="at least one probe"):
            us_reform_coverage_smoke_gate(simulate=lambda reform: _Sim(0.0), probes=[])

    def test_list_edit_probe_records_its_declared_and_resolved_lists(
        self, monkeypatch
    ) -> None:
        # The evidence names exactly the list each edit resolved to on the
        # installed engine, next to the edit the manifest declares.
        resolved = ["ssi", "social_security"]

        class _ResolvedReform:
            resolved_list_edits = {_SNAP_UNEARNED_SOURCES: resolved}

        built: list[ReformCoverageProbe] = []

        def build(probe):
            built.append(probe)
            return _ResolvedReform

        monkeypatch.setattr(smoke_module, "_build_reform", build)
        probe = _list_edit_probe()

        result = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(10.5e9 if reform else 10.0e9),
            probes=[probe],
        )

        assert result.passed
        assert len(built) == 1
        assert built[0] is probe
        assert result.details["results"][probe.id]["list_edits"] == {
            _SNAP_UNEARNED_SOURCES: {
                "period": _TAX_YEAR_2024,
                "remove": ["workers_compensation"],
                "add": [],
                "resolved": resolved,
            }
        }

    def test_list_edit_without_a_resolved_reform_records_none(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(smoke_module, "_build_reform", lambda probe: "REFORM")
        probe = _list_edit_probe()

        result = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(10.5e9 if reform else 10.0e9),
            probes=[probe],
        )

        assert result.details["results"][probe.id]["list_edits"] == {
            _SNAP_UNEARNED_SOURCES: {
                "period": _TAX_YEAR_2024,
                "remove": ["workers_compensation"],
                "add": [],
                "resolved": None,
            }
        }

    def test_each_edited_path_records_its_own_resolution(self, monkeypatch) -> None:
        # A path the reform did not resolve records None rather than borrowing
        # another path's list, and an added item is recorded under "add".
        resolved = ["ssi", "social_security"]

        class _PartlyResolvedReform:
            resolved_list_edits = {_SNAP_UNEARNED_SOURCES: resolved}

        monkeypatch.setattr(
            smoke_module, "_build_reform", lambda probe: _PartlyResolvedReform
        )
        probe = _list_edit_probe(
            list_edits={
                _SNAP_UNEARNED_SOURCES: ListParameterEdit(
                    _TAX_YEAR_2024, remove=("workers_compensation",)
                ),
                _ALD_DEDUCTIONS: ListParameterEdit(
                    _TAX_YEAR_2024, add=("domestic_production_ald",)
                ),
            }
        )

        result = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(10.5e9 if reform else 10.0e9),
            probes=[probe],
        )

        recorded = result.details["results"][probe.id]["list_edits"]
        assert recorded[_SNAP_UNEARNED_SOURCES]["resolved"] == resolved
        assert recorded[_ALD_DEDUCTIONS] == {
            "period": _TAX_YEAR_2024,
            "remove": [],
            "add": ["domestic_production_ald"],
            "resolved": None,
        }

    def test_probe_without_list_edits_records_no_list_edits(self, monkeypatch) -> None:
        class _ResolvedReform:
            resolved_list_edits = {_SNAP_UNEARNED_SOURCES: ["ssi"]}

        monkeypatch.setattr(
            smoke_module,
            "_build_reform",
            lambda probe: _ResolvedReform if probe.list_edits else "REFORM",
        )

        result = us_reform_coverage_smoke_gate(
            simulate=lambda reform: _Sim(10.5e9 if reform else 10.0e9),
            probes=[_probe(min_abs_effect=1.0), _list_edit_probe()],
        )

        results = result.details["results"]
        assert "list_edits" not in results["ssi_probe"]
        assert set(results["workers_compensation_snap_exclusion"]["list_edits"]) == {
            _SNAP_UNEARNED_SOURCES
        }


class TestShippedManifest:
    def test_manifest_is_current(self) -> None:
        # The checked-in-facts half runs everywhere (no engine in this env): the
        # declared surface must equal the reference eCPS populated columns and the
        # SSI assets must stay hard requirements.
        assert_release_input_coverage_manifest_current()

    def test_medicare_part_b_plural_names_are_deliberate_nonrequirements(
        self,
    ) -> None:
        manifest = load_release_input_coverage_manifest()
        assert {
            "medicare_part_b_premiums",
            "medicare_part_b_premiums_reported",
        }.isdisjoint(manifest.declared_columns)

    def test_deprecated_marketplace_leaf_is_a_deliberate_nonrequirement(
        self,
    ) -> None:
        manifest = load_release_input_coverage_manifest()
        assert "has_marketplace_health_coverage" not in manifest.declared_columns
        assert (
            "has_marketplace_health_coverage_at_interview" in manifest.required_columns
        )

    def test_reference_wic_layer_projects_verified_successor(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert REFERENCE_ECPS_LAYER_RENAMES == {
            "would_claim_wic": "takes_up_wic_if_eligible"
        }
        assert "would_claim_wic" not in manifest.declared_columns
        assert "takes_up_wic_if_eligible" in manifest.required_columns

    def test_ssi_assets_are_required_without_exclusion(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for asset in SSI_COUNTABLE_RESOURCE_ASSETS:
            assert asset in manifest.required_columns
            assert asset not in manifest.reviewed_exclusions

    def test_every_reform_probe_binding_input_is_required(self) -> None:
        """The reform-coverage smoke is a diagnostic (microcosm#2088), so this
        gate is the structural check of every probe's binding inputs: each
        must be required here, where an absent or all-zero column stops the
        build on the base and on the export."""
        manifest = load_release_input_coverage_manifest()
        binding = {name for probe in manifest.probes for name in probe.binding_inputs}
        assert sorted(binding - set(manifest.required_columns)) == []

    def test_restored_investment_interest_is_required_without_exclusion(self) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "investment_interest_expense"
        assert column in RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions

    def test_post_reference_ssi_disability_criterion_has_unique_probe(self) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "meets_ssi_disability_criteria"
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions

        probe = next(
            probe
            for probe in manifest.probes
            if probe.id == "ssi_disability_criteria_neutralization"
        )
        assert probe.parameter_changes == {}
        assert probe.neutralized_variable == column
        assert probe.budget_measure == "ssi"
        assert probe.period == 2024
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.expected_sign == "positive"
        assert probe.binding_inputs == (column,)
        assert probe.min_abs_effect == 100_000_000.0

    def test_restored_ssi_take_up_has_unique_probe(self) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "takes_up_ssi_if_eligible"
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions

        matches = [
            probe
            for probe in manifest.probes
            if probe.id == "ssi_take_up_neutralization"
        ]
        assert len(matches) == 1
        probe = matches[0]
        assert probe.parameter_changes == {}
        assert probe.neutralized_variable == column
        assert probe.budget_measure == "ssi"
        assert probe.period == 2024
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.expected_sign == "positive"
        assert probe.binding_inputs == (column,)
        assert probe.min_abs_effect == 10_000_000_000.0

    def test_restored_head_start_take_up_has_unique_probe(self) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "takes_up_head_start_if_eligible"
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions

        matches = [
            probe
            for probe in manifest.probes
            if probe.id == "head_start_take_up_neutralization"
        ]
        assert len(matches) == 1
        probe = matches[0]
        assert probe.parameter_changes == {}
        assert probe.neutralized_variable == column
        assert probe.budget_measure == "head_start"
        assert probe.period == 2024
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.expected_sign == "positive"
        assert probe.binding_inputs == (column,)
        assert probe.min_abs_effect > 0.0

    def test_post_reference_obbba_inputs_are_hard_requirements(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in (
            "fsla_overtime_premium",
            "qualified_passenger_vehicle_loan_interest",
        ):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_legacy_auto_loan_columns_are_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in ("auto_loan_balance", "auto_loan_interest"):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_sipp_vehicle_family_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in ("household_vehicles_owned", "household_vehicles_value"):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_signed_scf_net_worth_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert "net_worth" in manifest.required_columns
        assert "net_worth" not in manifest.reviewed_exclusions

    def test_typed_household_weight_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert "household_weight" in manifest.required_columns
        assert "household_weight" not in manifest.reviewed_exclusions

    def test_education_input_family_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in (
            "qualified_tuition_expenses",
            "educational_assistance",
            "is_pursuing_credential_for_american_opportunity_credit",
            "attends_eligible_educational_institution_for_american_opportunity_credit",
            "is_enrolled_at_least_half_time_for_american_opportunity_credit",
            "has_american_opportunity_credit_1098_t_or_exception",
            "has_american_opportunity_credit_institution_ein",
        ):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_retirement_contribution_family_is_a_hard_requirement(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in (
            "traditional_401k_contributions_desired",
            "roth_401k_contributions_desired",
            "traditional_ira_contributions_desired",
            "roth_ira_contributions_desired",
            "self_employed_pension_contributions_desired",
        ):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_casualty_loss_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert "casualty_loss" in manifest.required_columns
        assert "casualty_loss" not in manifest.reviewed_exclusions

    def test_alimony_family_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in ("alimony_income", "alimony_expense"):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_misc_itemized_input_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "unreimbursed_business_employee_expenses"
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions

    def test_childcare_input_is_a_hard_requirement(self) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "spm_unit_pre_subsidy_childcare_expenses"
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions

    def test_energy_subsidy_is_promoted_with_unique_probe(self) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "spm_unit_energy_subsidy"
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions

        probe = next(
            probe
            for probe in manifest.probes
            if probe.id == "spm_unit_energy_subsidy_neutralization"
        )
        assert probe.parameter_changes == {}
        assert probe.neutralized_variable == column
        assert probe.budget_measure == "spm_unit_benefits"
        assert probe.period == 2024
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.expected_sign == "positive"
        assert probe.binding_inputs == (column,)
        assert probe.min_abs_effect == 100_000_000.0

    def test_voluntary_filing_is_promoted_with_aca_ptc_probe(self) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "would_file_taxes_voluntarily"
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions

        probe = next(
            probe
            for probe in manifest.probes
            if probe.id == "voluntary_filing_aca_ptc_neutralization"
        )
        assert probe.parameter_changes == {}
        assert probe.neutralized_variable == column
        assert probe.budget_measure == "aca_ptc"
        assert probe.period == 2024
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.expected_sign == "positive"
        assert probe.binding_inputs == (column,)
        assert probe.min_abs_effect == 100_000_000.0

    def test_child_support_family_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in ("child_support_received", "child_support_expense"):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_disability_benefits_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert "disability_benefits" in manifest.required_columns
        assert "disability_benefits" not in manifest.reviewed_exclusions

    def test_educator_expense_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert "educator_expense" in manifest.required_columns
        assert "educator_expense" not in manifest.reviewed_exclusions

    def test_other_health_insurance_premiums_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert "other_health_insurance_premiums" in manifest.required_columns
        assert "other_health_insurance_premiums" not in manifest.reviewed_exclusions

    def test_prior_year_income_family_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in (
            "self_employment_income_last_year",
            "previous_year_income_available",
        ):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

        probe = next(
            probe
            for probe in manifest.probes
            if probe.id == "prior_year_self_employment_neutralization"
        )
        assert probe.period == 2024
        assert probe.neutralized_variable == "self_employment_income_last_year"
        assert probe.parameter_changes == {}
        assert probe.binding_inputs == ("self_employment_income_last_year",)
        assert probe.budget_measure == "tax_unit_earned_income_last_year"
        assert probe.effect_direction == "baseline_minus_reform"

    def test_weeks_unemployed_is_required_without_a_self_referential_probe(
        self,
    ) -> None:
        manifest = load_release_input_coverage_manifest()
        column = "weeks_unemployed"

        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions
        # PolicyEngine-US 2.2.1 consumes this leaf through the AL, NY, OK,
        # and PA unemployment-benefit formulas. A direct neutralization would
        # test the column against itself rather than an independent policy
        # path, so this family deliberately adds no such probe.
        assert all(
            column not in probe.binding_inputs and probe.neutralized_variable != column
            for probe in manifest.probes
        )

    def test_signed_farm_business_income_family_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in ("farm_operations_income", "farm_rent_income"):
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_qbi_input_family_is_promoted(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in US_QBI_OUTPUT_COLUMNS:
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    def test_domestic_production_ald_is_promoted_separately_from_qbi(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert "domestic_production_ald" in manifest.required_columns
        assert "domestic_production_ald" not in manifest.reviewed_exclusions

    def test_form_4952_election_is_promoted_with_unique_probe(self) -> None:
        manifest = load_release_input_coverage_manifest()
        output = "investment_income_elected_form_4952"
        assert output in manifest.required_columns
        assert output not in manifest.reviewed_exclusions

        probe = next(
            probe
            for probe in manifest.probes
            if probe.id == "form_4952_election_neutralization"
        )
        assert probe.parameter_changes == {}
        assert probe.neutralized_variable == output
        assert probe.binding_inputs == (output,)

    def test_only_the_hr1_medicaid_probe_counts_people(self) -> None:
        # The household-batched post-export scorer refuses Medicaid dollars,
        # which PolicyEngine-US prices through a file-wide state denominator
        # (microcosm#956), so the H.R.1 Medicaid probe counts enrollees. Every
        # other probe sums dollars, the loader's default unit.
        counted = {
            probe.id: (probe.budget_measure, probe.min_abs_effect)
            for probe in us_release_reform_coverage_probes()
            if probe.measure_unit != "usd"
        }
        assert counted == {
            "hr1_medicaid_humanitarian_eligibility_restoration": (
                "medicaid_enrolled",
                10_000.0,
            )
        }

    def test_shipped_ssi_probe_binds_through_the_assets(self) -> None:
        probes = us_release_reform_coverage_probes()
        assert probes, "the shipped manifest must pin at least one reform probe"
        ssi = next(probe for probe in probes if probe.id == "ssi_asset_limit_10k_20k")
        assert set(SSI_COUNTABLE_RESOURCE_ASSETS) <= set(ssi.binding_inputs)
        assert ssi.budget_measure == "ssi"
        assert ssi.min_abs_effect > 0
        assert ssi.expected_sign == "positive"

    def test_shipped_tip_probe_has_2026_period_sign_and_inputs(self) -> None:
        tip = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "obbba_no_tax_on_tips"
        )
        assert tip.period == 2026
        assert tip.expected_sign == "negative"
        assert tip.effect_direction == "baseline_minus_reform"
        assert tip.budget_measure == "income_tax"
        assert set(tip.binding_inputs) == {
            "tip_income",
            "treasury_tipped_occupation_code",
        }

    def test_shipped_aotc_probe_binds_through_education_inputs(self) -> None:
        aotc = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "aotc_abolition"
        )
        assert aotc.period == 2024
        assert aotc.expected_sign == "positive"
        assert aotc.effect_direction == "baseline_minus_reform"
        assert aotc.budget_measure == "american_opportunity_credit"
        assert set(aotc.binding_inputs) == {
            "qualified_tuition_expenses",
            "is_pursuing_credential_for_american_opportunity_credit",
            "attends_eligible_educational_institution_for_american_opportunity_credit",
            "is_enrolled_at_least_half_time_for_american_opportunity_credit",
            "has_american_opportunity_credit_1098_t_or_exception",
            "has_american_opportunity_credit_institution_ein",
        }
        assert aotc.min_abs_effect > 0
        assert set(aotc.parameter_changes) == {
            "gov.irs.credits.education.american_opportunity_credit.abolition"
        }

    def test_shipped_savers_credit_probe_binds_through_contributions(self) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "savers_credit_abolition"
        )
        assert probe.period == 2024
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.budget_measure == "savers_credit"
        assert set(probe.binding_inputs) == {
            "traditional_401k_contributions_desired",
            "roth_401k_contributions_desired",
            "traditional_ira_contributions_desired",
            "roth_ira_contributions_desired",
            "self_employed_pension_contributions_desired",
        }
        assert probe.min_abs_effect == 100_000_000.0
        assert set(probe.parameter_changes) == {
            "gov.irs.credits.retirement_saving.contributions_cap"
        }

    def test_shipped_casualty_probe_has_2026_period_sign_and_input(self) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "obbba_casualty_loss_limit"
        )
        assert probe.period == 2026
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.budget_measure == "income_tax"
        assert probe.binding_inputs == ("casualty_loss",)
        assert probe.min_abs_effect == 1_000_000.0
        assert set(probe.parameter_changes) == {
            "gov.irs.deductions.itemized.casualty.active"
        }

    def test_shipped_alimony_probe_has_sign_period_and_expense_input(self) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "alimony_expense_ald_abolition"
        )
        assert probe.period == 2024
        assert probe.expected_sign == "negative"
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.budget_measure == "income_tax"
        assert probe.binding_inputs == ("alimony_expense",)
        assert probe.min_abs_effect == 1_000_000.0
        # The edit removes alimony_expense_ald from the ALD list rather than
        # moving the divorce-year bracket: the bracket also gates recipients'
        # taxable_alimony_income.
        assert probe.parameter_changes == {}
        assert probe.list_edits == {
            _ALD_DEDUCTIONS: ListParameterEdit(
                _TAX_YEAR_2024, remove=("alimony_expense_ald",)
            )
        }

    def test_shipped_misc_itemized_probe_has_2026_period_sign_and_input(self) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "obbba_misc_itemized_deductions"
        )
        assert probe.period == 2026
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.budget_measure == "income_tax"
        assert probe.binding_inputs == ("unreimbursed_business_employee_expenses",)
        assert probe.min_abs_effect == 100_000_000.0
        assert set(probe.parameter_changes) == {
            "gov.irs.deductions.itemized.misc.applies"
        }

    def test_shipped_cdcc_probe_has_2026_period_sign_and_input(self) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "obbba_cdcc"
        )
        assert probe.period == 2026
        assert probe.expected_sign == "negative"
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.budget_measure == "income_tax"
        assert probe.binding_inputs == ("spm_unit_pre_subsidy_childcare_expenses",)
        assert probe.min_abs_effect == 1_000_000.0
        assert set(probe.parameter_changes) == {
            "gov.irs.credits.cdcc.phase_out.max",
            "gov.irs.credits.cdcc.phase_out.min",
            "gov.irs.credits.cdcc.phase_out.amended_structure.applies",
        }

    def test_shipped_child_support_received_probe_removes_only_snap_source(
        self,
    ) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "child_support_received_snap_exclusion"
        )
        assert probe.period == 2024
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "reform_minus_baseline"
        assert probe.budget_measure == "snap"
        assert probe.binding_inputs == ("child_support_received",)
        assert probe.min_abs_effect == 1_000_000.0
        assert probe.parameter_changes == {}
        assert probe.list_edits == {
            _SNAP_UNEARNED_SOURCES: ListParameterEdit(
                _TAX_YEAR_2024, remove=("child_support_received",)
            )
        }

    def test_shipped_child_support_expense_probe_removes_only_snap_deduction(
        self,
    ) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "child_support_expense_snap_deduction_abolition"
        )
        assert probe.period == 2024
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.budget_measure == "snap"
        assert probe.binding_inputs == ("child_support_expense",)
        assert probe.min_abs_effect == 1_000_000.0
        assert probe.parameter_changes == {}
        assert probe.list_edits == {
            _SNAP_ALLOWED_DEDUCTIONS: ListParameterEdit(
                _TAX_YEAR_2024, remove=("snap_child_support_deduction",)
            )
        }

    def test_shipped_disability_probe_removes_only_snap_unearned_source(
        self,
    ) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "disability_benefits_snap_exclusion"
        )
        assert probe.period == 2024
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "reform_minus_baseline"
        assert probe.budget_measure == "snap"
        assert probe.binding_inputs == ("disability_benefits",)
        assert probe.min_abs_effect == 1_000_000.0
        assert probe.parameter_changes == {}
        assert probe.list_edits == {
            _SNAP_UNEARNED_SOURCES: ListParameterEdit(
                _TAX_YEAR_2024, remove=("disability_benefits",)
            )
        }

    def test_shipped_workers_compensation_probe_removes_only_snap_unearned_source(
        self,
    ) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "workers_compensation_snap_exclusion"
        )
        assert probe.period == 2024
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "reform_minus_baseline"
        assert probe.budget_measure == "snap"
        assert probe.binding_inputs == ("workers_compensation",)
        assert probe.min_abs_effect == 10_000_000.0
        assert probe.parameter_changes == {}
        assert probe.list_edits == {
            _SNAP_UNEARNED_SOURCES: ListParameterEdit(
                _TAX_YEAR_2024, remove=("workers_compensation",)
            )
        }

    def test_shipped_educator_expense_probe_removes_only_its_ald(self) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "educator_expense_ald_abolition"
        )

        assert probe.period == 2024
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "reform_minus_baseline"
        assert probe.budget_measure == "income_tax"
        assert probe.binding_inputs == ("educator_expense",)
        assert probe.min_abs_effect == 1_000_000.0
        assert probe.parameter_changes == {}
        assert probe.list_edits == {
            _ALD_DEDUCTIONS: ListParameterEdit(
                _TAX_YEAR_2024, remove=("educator_expense_ald",)
            )
        }

    def test_shipped_qbi_probes_cover_reit_and_wage_property_inputs(self) -> None:
        probes = {probe.id: probe for probe in us_release_reform_coverage_probes()}
        reit = probes["qbi_reit_ptp_rate_abolition"]
        assert reit.period == 2024
        assert reit.expected_sign == "positive"
        assert reit.effect_direction == "baseline_minus_reform"
        assert reit.budget_measure == "qualified_business_income_deduction"
        assert reit.binding_inputs == ("qualified_reit_and_ptp_income",)
        assert set(reit.parameter_changes) == {
            "gov.irs.deductions.qbi.max.reit_ptp_rate"
        }

        guardrails = probes["qbi_wage_property_guardrails_zeroed"]
        assert guardrails.period == 2024
        assert guardrails.expected_sign == "positive"
        assert guardrails.effect_direction == "baseline_minus_reform"
        assert guardrails.budget_measure == "qualified_business_income_deduction"
        assert set(guardrails.binding_inputs) == {
            "w2_wages_from_qualified_business",
            "unadjusted_basis_qualified_property",
        }
        assert set(guardrails.parameter_changes) == {
            "gov.irs.deductions.qbi.max.w2_wages.rate",
            "gov.irs.deductions.qbi.max.w2_wages.alt_rate",
            "gov.irs.deductions.qbi.max.business_property.rate",
        }

    def test_shipped_farm_probes_each_remove_only_the_bound_qbi_leaf(self) -> None:
        probes = {probe.id: probe for probe in us_release_reform_coverage_probes()}
        cases = {
            # "either": the leaf is signed and two-channel (measured ASEC FRSE
            # plus donor-pinned PUF Schedule F, microcosm#435) — the aggregate
            # QBID direction is a frame property, not a coverage property.
            "qbi_farm_operations_income_exclusion": (
                "farm_operations_income",
                "either",
            ),
            "qbi_farm_rent_income_exclusion": ("farm_rent_income", "positive"),
        }

        for probe_id, (removed_input, expected_sign) in cases.items():
            probe = probes[probe_id]
            assert probe.period == 2026
            assert probe.expected_sign == expected_sign
            assert probe.effect_direction == "baseline_minus_reform"
            assert probe.budget_measure == "qualified_business_income_deduction"
            assert probe.binding_inputs == (removed_input,)
            assert probe.min_abs_effect == 1_000_000.0
            # Each probe removes only its own leaf; the rest of the income
            # definition is whatever the installed engine carries for 2026.
            assert probe.parameter_changes == {}
            assert probe.list_edits == {
                _QBI_INCOME_DEFINITION: ListParameterEdit(
                    _TAX_YEAR_2026, remove=(removed_input,)
                )
            }

    def test_shipped_domestic_production_probe_reactivates_only_its_ald(self) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "domestic_production_ald_reactivation"
        )
        assert probe.period == 2024
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.budget_measure == "income_tax"
        assert probe.binding_inputs == ("domestic_production_ald",)
        assert probe.min_abs_effect == 1_000_000.0
        # Reactivation adds only this ALD to the installed engine's 2024 list.
        assert probe.parameter_changes == {}
        assert probe.list_edits == {
            _ALD_DEDUCTIONS: ListParameterEdit(
                _TAX_YEAR_2024, add=("domestic_production_ald",)
            )
        }

    def test_shipped_overtime_probe_has_2026_period_sign_and_input(self) -> None:
        overtime = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "obbba_no_tax_on_overtime"
        )
        assert overtime.period == 2026
        assert overtime.expected_sign == "negative"
        assert overtime.effect_direction == "baseline_minus_reform"
        assert overtime.budget_measure == "income_tax"
        assert overtime.binding_inputs == ("fsla_overtime_premium",)
        assert overtime.min_abs_effect > 0
        assert set(overtime.parameter_changes) == {
            "gov.irs.deductions.overtime_income.cap.JOINT",
            "gov.irs.deductions.overtime_income.cap.SINGLE",
            "gov.irs.deductions.overtime_income.cap.HEAD_OF_HOUSEHOLD",
            "gov.irs.deductions.overtime_income.cap.SURVIVING_SPOUSE",
            "gov.irs.deductions.overtime_income.cap.SEPARATE",
        }

    def test_shipped_overtime_probes_cite_the_jct_ledger_anchor(self) -> None:
        by_id = {probe.id: probe for probe in us_release_reform_coverage_probes()}
        for probe_id in (
            "obbba_no_tax_on_overtime",
            "fsla_overtime_premium_neutralization",
        ):
            reason = by_id[probe_id].reason
            assert "JCX-35-25" in reason
            assert (
                "jct.obbba_title_vii.fy2026.no_tax_on_overtime.revenue_effect" in reason
            )
            assert "-$32.806 billion" in reason
        neutralization = by_id["fsla_overtime_premium_neutralization"].reason
        assert "certified Build N" in neutralization
        assert "-$16.86 billion" in neutralization
        assert "$114.79 billion weighted" in neutralization
        assert "over 29 million filers" in neutralization
        assert "over $3,100" in neutralization
        assert "approximately $90 billion claimed floor" in neutralization
        assert "sb0517" in neutralization

    def test_shipped_tips_probes_cite_the_jct_ledger_anchor(self) -> None:
        by_id = {probe.id: probe for probe in us_release_reform_coverage_probes()}
        for probe_id in ("obbba_no_tax_on_tips", "tip_income_neutralization"):
            reason = by_id[probe_id].reason
            assert "JCX-35-25" in reason
            assert "jct.obbba_title_vii.fy2026.no_tax_on_tips.revenue_effect" in reason
            assert "-$10.121 billion" in reason
        neutralization = by_id["tip_income_neutralization"].reason
        assert "certified Build N" in neutralization
        assert "-$1.63 billion" in neutralization
        assert "$34.28 billion weighted" in neutralization
        assert "$26.79 billion" in neutralization
        assert "over 7.5 million filers" in neutralization
        assert "over $7,000" in neutralization
        assert "sb0517" in neutralization

    def test_shipped_auto_loan_probe_has_2026_period_sign_and_input(self) -> None:
        auto = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "obbba_auto_loan_interest"
        )
        assert auto.period == 2026
        assert auto.expected_sign == "negative"
        assert auto.effect_direction == "baseline_minus_reform"
        assert auto.budget_measure == "income_tax"
        assert auto.binding_inputs == ("qualified_passenger_vehicle_loan_interest",)
        assert set(auto.parameter_changes) == {
            "gov.irs.deductions.auto_loan_interest.cap"
        }

    def test_shipped_vehicle_asset_probe_binds_through_both_inputs(self) -> None:
        probe = next(
            probe
            for probe in us_release_reform_coverage_probes()
            if probe.id == "tx_snap_additional_vehicle_exemption_abolition"
        )
        assert probe.period == 2026
        assert probe.expected_sign == "positive"
        assert probe.effect_direction == "baseline_minus_reform"
        assert probe.budget_measure == "snap"
        assert set(probe.binding_inputs) == {
            "household_vehicles_owned",
            "household_vehicles_value",
        }
        assert probe.min_abs_effect == 1_000_000.0
        assert set(probe.parameter_changes) == {
            "gov.hhs.tanf.non_cash.tx_additional_vehicle_exemption"
        }

    def test_shipped_manifest_is_schema_two_with_exactly_thirteen_list_edit_probes(
        self,
    ) -> None:
        raw = _shipped_payload()
        manifest = load_release_input_coverage_manifest()

        assert raw["schema_version"] == US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION == 2
        assert manifest.schema_version == US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION
        assert len(_SHIPPED_LIST_EDIT_PROBE_IDS) == 13
        assert {
            probe["id"]
            for probe in raw["reform_coverage_probes"]
            if "list_edits" in probe
        } == _SHIPPED_LIST_EDIT_PROBE_IDS
        list_edit_probes = [probe for probe in manifest.probes if probe.list_edits]
        assert {probe.id for probe in list_edit_probes} == _SHIPPED_LIST_EDIT_PROBE_IDS
        for probe in list_edit_probes:
            # Each probe edits one list and pins nothing else, so the reform
            # changes nothing the probe does not bind through.
            assert probe.parameter_changes == {}, probe.id
            assert len(probe.list_edits) == 1, probe.id
            ((path, edit),) = probe.list_edits.items()
            if probe.id in _HR1_RESTORATION_EDITS:
                # An H.R.1 restoration declares exactly the statuses it restores.
                assert (path, edit.remove, edit.add) == _HR1_RESTORATION_EDITS[
                    probe.id
                ], probe.id
            else:
                # A source or deduction probe changes exactly one item.
                assert len(edit.remove) + len(edit.add) == 1, probe.id

    def test_no_shipped_probe_pins_a_list_in_parameter_changes(self) -> None:
        # The 2026-09-28 failure mode: a pinned list silently reverts any later
        # engine change to it. Nothing in any probe's parameter_changes, at any
        # depth, may be a list.
        for raw_probe in _shipped_payload()["reform_coverage_probes"]:
            assert not _holds_a_list(raw_probe["parameter_changes"]), raw_probe["id"]

    def test_demoting_an_ssi_asset_to_exclusion_is_rejected(self) -> None:
        # The #368 red-gate guarantee cannot be quietly undone: turning an SSI
        # asset into a reviewed exclusion must fail the anti-rot assertion.
        manifest = load_release_input_coverage_manifest()
        tampered_columns = tuple(
            ReleaseInputColumn(
                column.name,
                "reviewed_exclusion",
                reason="pretend this gap is tracked",
                issue="PolicyEngine/microcosm#000",
            )
            if column.name == "stock_assets"
            else column
            for column in manifest.columns
        )
        tampered = ReleaseInputCoverageManifest(
            reference=manifest.reference,
            columns=tampered_columns,
            probes=manifest.probes,
        )
        with pytest.raises(ValueError, match="stock_assets"):
            assert_release_input_coverage_manifest_current(
                manifest=tampered, engine=None
            )

    def test_duplicate_probe_ids_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="Duplicate reform coverage probe id"):
            _manifest(_CONTRACT.columns, probes=(_probe(), _probe()))


class TestManifestLoaderListEdits:
    """Schema version 2 loads list-valued probe changes as declared edits."""

    _PROBE_ID = "alimony_expense_ald_abolition"

    @pytest.mark.parametrize("version", [1, None], ids=["version_1", "missing"])
    def test_schema_version_one_is_refused_with_the_regeneration_hint(
        self, tmp_path, version
    ) -> None:
        # A missing schema_version reads as version 1, which pinned lists.
        def mutate(payload: dict) -> None:
            if version is None:
                del payload["schema_version"]
            else:
                payload["schema_version"] = version

        with pytest.raises(
            ValueError, match="schema_version 1 is no longer read"
        ) as raised:
            _load_mutated_manifest(tmp_path, mutate)

        assert (
            "Regenerate the manifest with "
            "tools/build_us_release_input_coverage_manifest.py"
        ) in str(raised.value)

    def test_later_schema_version_is_refused_as_unsupported(self, tmp_path) -> None:
        def mutate(payload: dict) -> None:
            payload["schema_version"] = 3

        with pytest.raises(ValueError, match="unsupported schema_version 3") as raised:
            _load_mutated_manifest(tmp_path, mutate)

        assert "no longer read" not in str(raised.value)

    @pytest.mark.parametrize(
        "version",
        [True, False, "2", 2.0, None],
        ids=["true", "false", "string", "float", "null"],
    )
    def test_non_integer_schema_version_is_refused(self, tmp_path, version) -> None:
        # JSON true is Python's 1 and 2.0 equals 2; neither may pass as a version.
        def mutate(payload: dict) -> None:
            payload["schema_version"] = version

        with pytest.raises(ValueError, match="'schema_version' must be an integer"):
            _load_mutated_manifest(tmp_path, mutate)

    # Invariant: the loader reads exactly schema_version 2. Every other integer
    # is refused, and version 1 always carries the regeneration hint.
    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        version=st.integers(min_value=-(10**12), max_value=10**12).filter(
            lambda version: version != US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION
        )
    )
    def test_every_other_integer_schema_version_is_refused(
        self, tmp_path, version
    ) -> None:
        def mutate(payload: dict) -> None:
            payload["schema_version"] = version

        with pytest.raises(ValueError) as raised:
            _load_mutated_manifest(tmp_path, mutate)

        if version == 1:
            assert "tools/build_us_release_input_coverage_manifest.py" in str(
                raised.value
            )
        else:
            assert f"unsupported schema_version {version};" in str(raised.value)

    def test_list_edits_parse_into_declared_edits_with_tuples(self, tmp_path) -> None:
        manifest = _load_mutated_manifest(
            tmp_path,
            _with_list_edits(
                self._PROBE_ID,
                {
                    _ALD_DEDUCTIONS: {
                        "period": _TAX_YEAR_2024,
                        "remove": ["alimony_expense_ald", "educator_expense"],
                        "add": ["domestic_production_ald"],
                    }
                },
            ),
        )

        probe = next(probe for probe in manifest.probes if probe.id == self._PROBE_ID)
        assert probe.parameter_changes == {}
        edit = probe.list_edits[_ALD_DEDUCTIONS]
        assert edit == ListParameterEdit(
            _TAX_YEAR_2024,
            remove=("alimony_expense_ald", "educator_expense"),
            add=("domestic_production_ald",),
        )
        assert type(edit.remove) is tuple
        assert type(edit.add) is tuple
        assert (edit.start, edit.stop) == ("2024-01-01", "2024-12-31")

    @pytest.mark.parametrize(
        ("raw_edit", "message"),
        [
            (
                {"period": _TAX_YEAR_2024, "removes": ["alimony_expense_ald"]},
                "has unknown key(s) ['removes']",
            ),
            (
                {"period": _TAX_YEAR_2024, "remove": "alimony_expense_ald"},
                ".remove must be a JSON array",
            ),
            (
                {"period": _TAX_YEAR_2024, "add": {"domestic_production_ald": True}},
                ".add must be a JSON array",
            ),
            ({"period": "2024", "remove": ["alimony_expense_ald"]}, "bounded"),
            ({"period": "2024-01-01", "remove": ["alimony_expense_ald"]}, "bounded"),
            (
                {"period": "2024-01-01.", "remove": ["alimony_expense_ald"]},
                "bounded",
            ),
            (
                {"period": "2024-02-30.2024-12-31", "remove": ["alimony_expense_ald"]},
                "bounded",
            ),
            ({"remove": ["alimony_expense_ald"]}, "bounded"),
            (
                {"period": "2024-12-31.2024-01-01", "remove": ["alimony_expense_ald"]},
                "starts after it stops",
            ),
            (
                {
                    "period": _TAX_YEAR_2024,
                    "remove": ["alimony_expense_ald", "alimony_expense_ald"],
                },
                "repeats ['alimony_expense_ald']",
            ),
            ({"period": _TAX_YEAR_2024, "remove": [""]}, "non-empty strings"),
            ({"period": _TAX_YEAR_2024, "remove": [7]}, "non-empty strings"),
            ({"period": _TAX_YEAR_2024}, "at least one item"),
            (
                {
                    "period": _TAX_YEAR_2024,
                    "remove": ["alimony_expense_ald"],
                    "add": ["alimony_expense_ald"],
                },
                "both removes and adds ['alimony_expense_ald']",
            ),
            (["alimony_expense_ald"], "must be a JSON object"),
        ],
        ids=[
            "unknown_key",
            "string_remove",
            "object_add",
            "year_period",
            "instant_period",
            "open_period",
            "impossible_date",
            "missing_period",
            "reversed_period",
            "duplicate_item",
            "empty_item",
            "non_string_item",
            "no_items",
            "remove_and_add_overlap",
            "array_edit",
        ],
    )
    def test_malformed_list_edit_is_refused_naming_resource_probe_and_path(
        self, tmp_path, raw_edit, message
    ) -> None:
        with pytest.raises(ValueError) as raised:
            _load_mutated_manifest(
                tmp_path, _with_list_edits(self._PROBE_ID, {_ALD_DEDUCTIONS: raw_edit})
            )

        text = str(raised.value)
        assert message in text
        assert str(tmp_path / _MUTATED_MANIFEST_NAME) in text
        assert f"probe {self._PROBE_ID!r}" in text
        assert f"list_edits[{_ALD_DEDUCTIONS!r}]" in text

    def test_non_object_list_edits_are_refused(self, tmp_path) -> None:
        with pytest.raises(
            ValueError, match="list_edits must be a JSON object"
        ) as raised:
            _load_mutated_manifest(
                tmp_path, _with_list_edits(self._PROBE_ID, [_ALD_DEDUCTIONS])
            )

        assert f"probe {self._PROBE_ID!r}" in str(raised.value)

    @pytest.mark.parametrize("scalar", [False, True], ids=["list_only", "mixed"])
    def test_null_list_edits_are_refused(self, tmp_path, scalar) -> None:
        # Sol review of microcosm#1197, finding 4: an omitted list_edits means
        # none, but null is malformed. Read as {}, a mixed probe would load
        # with only its scalar changes and silently drop its list edit.
        def mutate(payload: dict) -> None:
            raw_probe = _raw_probe(payload, self._PROBE_ID)
            raw_probe["list_edits"] = None
            if scalar:
                raw_probe["parameter_changes"] = {
                    "gov.irs.deductions.standard.amount.SINGLE": {_TAX_YEAR_2024: 1.0}
                }

        with pytest.raises(
            ValueError, match="list_edits must be a JSON object"
        ) as raised:
            _load_mutated_manifest(tmp_path, mutate)

        assert f"probe {self._PROBE_ID!r}" in str(raised.value)

    def test_omitted_list_edits_load_as_none(self, tmp_path) -> None:
        def mutate(payload: dict) -> None:
            raw_probe = _raw_probe(payload, self._PROBE_ID)
            del raw_probe["list_edits"]
            raw_probe["parameter_changes"] = {
                "gov.irs.deductions.standard.amount.SINGLE": {_TAX_YEAR_2024: 1.0}
            }

        manifest = _load_mutated_manifest(tmp_path, mutate)
        (probe,) = [probe for probe in manifest.probes if probe.id == self._PROBE_ID]
        assert probe.list_edits == {}

    def test_schema_two_manifest_that_pins_a_list_is_refused(self, tmp_path) -> None:
        # Bumping the version by hand without converting a pinned list to an
        # edit must not load.
        def mutate(payload: dict) -> None:
            raw_probe = _raw_probe(payload, self._PROBE_ID)
            del raw_probe["list_edits"]
            raw_probe["parameter_changes"] = {
                _ALD_DEDUCTIONS: {_TAX_YEAR_2024: ["loss_ald", "educator_expense"]}
            }

        with pytest.raises(ValueError, match="pins a whole list") as raised:
            _load_mutated_manifest(tmp_path, mutate)

        assert self._PROBE_ID in str(raised.value)

    # Invariant: any valid list edit survives the manifest JSON round trip
    # unchanged, with remove and add as tuples in declared order, whether an
    # empty side is written as [] or omitted.
    @settings(
        max_examples=50,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        edit=_valid_list_edits(),
        path=st.text(min_size=1, max_size=40),
        omit_empty=st.booleans(),
    )
    def test_any_valid_list_edit_round_trips_through_the_manifest(
        self, tmp_path, edit, path, omit_empty
    ) -> None:
        raw_edit: dict[str, object] = {"period": edit.period}
        for kind in ("remove", "add"):
            items = list(getattr(edit, kind))
            if items or not omit_empty:
                raw_edit[kind] = items

        manifest = _load_mutated_manifest(
            tmp_path, _with_list_edits(self._PROBE_ID, {path: raw_edit})
        )

        probe = next(probe for probe in manifest.probes if probe.id == self._PROBE_ID)
        assert probe.list_edits == {path: edit}
        loaded = probe.list_edits[path]
        assert type(loaded.remove) is tuple
        assert type(loaded.add) is tuple


class TestManifestListEditResolution:
    """The manifest check resolves every list edit before calibration."""

    def test_fitting_baselines_pass_and_resolve_every_list_edit_once(self) -> None:
        calls: list = []

        _check_shipped_manifest(
            engine=_shipped_graph_engine(),
            list_baseline=_recording_baseline(_fitting_baselines(), calls),
        )

        assert Counter(calls) == Counter(
            (path, edit) for _, path, edit in _shipped_list_edits()
        )
        assert len(calls) == len(_SHIPPED_LIST_EDIT_PROBE_IDS)

    def test_baseline_lacking_a_removed_item_names_the_probe_and_item(self) -> None:
        baselines = _fitting_baselines()
        baselines[_SNAP_UNEARNED_SOURCES].remove("workers_compensation")

        with pytest.raises(ValueError, match="has drifted") as raised:
            _check_shipped_manifest(
                engine=_shipped_graph_engine(),
                list_baseline=lambda path, edit: baselines[path],
            )

        message = str(raised.value)
        assert "reform-coverage probe 'workers_compensation_snap_exclusion'" in message
        assert "removes ['workers_compensation'], which the baseline lacks" in message
        # The other edits to the same list still fit, so no other probe is named.
        assert message.count("reform-coverage probe") == 1

    def test_baseline_already_holding_an_added_item_names_the_probe_and_item(
        self,
    ) -> None:
        baselines = _fitting_baselines()
        baselines[_ALD_DEDUCTIONS].append("domestic_production_ald")

        with pytest.raises(ValueError, match="has drifted") as raised:
            _check_shipped_manifest(
                engine=_shipped_graph_engine(),
                list_baseline=lambda path, edit: baselines[path],
            )

        message = str(raised.value)
        assert "reform-coverage probe 'domestic_production_ald_reactivation'" in message
        assert (
            "adds ['domestic_production_ald'], which the baseline already has"
        ) in message
        assert message.count("reform-coverage probe") == 1

    def test_list_edit_findings_join_the_other_graph_findings(self) -> None:
        # A list edit that no longer fits is one more finding, not a
        # replacement for the input-leaf findings of the same pass.
        baselines = _fitting_baselines()
        baselines[_QBI_INCOME_DEFINITION].remove("farm_rent_income")

        with pytest.raises(ValueError) as raised:
            _check_shipped_manifest(
                engine=_shipped_graph_engine(drop="casualty_loss"),
                list_baseline=lambda path, edit: baselines[path],
            )

        message = str(raised.value)
        assert "not PolicyEngine-US input leaves" in message
        assert "casualty_loss" in message
        assert "reform-coverage probe 'qbi_farm_rent_income_exclusion'" in message

    def test_injected_engine_without_list_baseline_skips_list_edits(
        self, monkeypatch
    ) -> None:
        # An explicitly injected engine proves nothing about the installed
        # PolicyEngine-US, so the check never falls back to its baselines.
        installed_calls: list = []
        monkeypatch.setattr(
            coverage_module,
            "installed_list_parameter_baseline",
            _refusing_baseline(installed_calls),
        )

        _check_shipped_manifest(engine=_shipped_graph_engine())

        assert installed_calls == []

    def test_discovered_engine_resolves_against_the_installed_baselines(
        self, monkeypatch
    ) -> None:
        baselines = _fitting_baselines()
        calls: list = []
        monkeypatch.setattr(coverage_module, "_coverage_engine", _shipped_graph_engine)
        monkeypatch.setattr(
            coverage_module,
            "installed_list_parameter_baseline",
            _recording_baseline(baselines, calls),
        )

        _check_shipped_manifest()

        assert Counter(calls) == Counter(
            (path, edit) for _, path, edit in _shipped_list_edits()
        )

        baselines[_SNAP_ALLOWED_DEDUCTIONS].remove("snap_child_support_deduction")
        with pytest.raises(
            ValueError,
            match="reform-coverage probe 'child_support_expense_snap_deduction_abolition'",
        ):
            _check_shipped_manifest()

    def test_discovered_engine_prefers_an_injected_list_baseline(
        self, monkeypatch
    ) -> None:
        installed_calls: list = []
        injected_calls: list = []
        monkeypatch.setattr(coverage_module, "_coverage_engine", _shipped_graph_engine)
        monkeypatch.setattr(
            coverage_module,
            "installed_list_parameter_baseline",
            _refusing_baseline(installed_calls),
        )

        _check_shipped_manifest(
            list_baseline=_recording_baseline(_fitting_baselines(), injected_calls)
        )

        assert installed_calls == []
        assert len(injected_calls) == len(_SHIPPED_LIST_EDIT_PROBE_IDS)

    def test_engine_without_a_graph_skips_list_edits(self) -> None:
        # The engine-free CI job: the adapter imports, but its country package
        # does not, so the whole engine-graph half is a no-op.
        calls: list = []

        _check_shipped_manifest(
            engine=_GraphlessEngine(), list_baseline=_refusing_baseline(calls)
        )

        assert calls == []

    def test_no_discoverable_engine_skips_the_installed_baselines(
        self, monkeypatch
    ) -> None:
        installed_calls: list = []
        monkeypatch.setattr(coverage_module, "_coverage_engine", lambda: None)
        monkeypatch.setattr(
            coverage_module,
            "installed_list_parameter_baseline",
            _refusing_baseline(installed_calls),
        )

        _check_shipped_manifest()

        assert installed_calls == []

    # Invariant (differential against an independent statement of fit): for
    # any baselines, the check fails exactly the probes whose edit removes an
    # item the baseline lacks or adds one it already has, names each such item
    # on that probe's own line, and reports nothing else.
    @settings(max_examples=60, deadline=None)
    @given(data=st.data())
    def test_check_fails_exactly_the_list_edits_that_do_not_fit(self, data) -> None:
        edits = _shipped_list_edits()
        universe: dict[str, list[str]] = {}
        for _, path, edit in edits:
            names = universe.setdefault(path, ["unrelated_item"])
            names.extend(
                item for item in (*edit.remove, *edit.add) if item not in names
            )
        baselines = {
            path: data.draw(
                st.lists(st.sampled_from(names), unique=True),
                label=path,
            )
            for path, names in sorted(universe.items())
        }
        expected: dict[str, tuple[list[str], list[str]]] = {}
        for probe_id, path, edit in edits:
            missing = [item for item in edit.remove if item not in baselines[path]]
            present = [item for item in edit.add if item in baselines[path]]
            if missing or present:
                expected[probe_id] = (missing, present)

        def check() -> None:
            _check_shipped_manifest(
                engine=_shipped_graph_engine(),
                list_baseline=lambda path, edit: baselines[path],
            )

        if not expected:
            check()
            return
        with pytest.raises(ValueError) as raised:
            check()
        lines = str(raised.value).split("\n  - ")[1:]
        assert all(line.startswith("reform-coverage probe '") for line in lines)
        by_probe = {line.split("'")[1]: line for line in lines}
        assert len(lines) == len(by_probe) == len(expected)
        assert set(by_probe) == set(expected)
        for probe_id, (missing, present) in expected.items():
            line = by_probe[probe_id]
            assert (f"removes {missing}, which the baseline lacks" in line) == bool(
                missing
            )
            assert (f"adds {present}, which the baseline already has" in line) == bool(
                present
            )


class TestManifestGeneratorSync:
    def test_committed_manifest_matches_regeneration(self) -> None:
        # The committed manifest is derivable purely from the checked-in eCPS
        # parity reference + known-gaps register, so it cannot drift from them:
        # regenerating must reproduce the committed file byte-for-value.
        generator = _load_manifest_generator()
        committed = json.loads(
            files("microcosm.build.us")
            .joinpath(US_RELEASE_INPUT_COVERAGE_RESOURCE)
            .read_text(encoding="utf-8")
        )
        assert generator.build_manifest() == committed

    def test_generated_manifest_names_no_retired_data_package(self) -> None:
        # The manifest is not on the incumbent-reference allow-list, so its
        # provenance block must not name the retired data package (the guard
        # test_us_plan.test_no_incumbent_data_package_references_in_live_tree
        # enforces on the committed file; this pins the generator too).
        generator = _load_manifest_generator()
        rendered = json.dumps(generator.build_manifest())
        # Build the needles by concatenation so this test file does not itself
        # trip the live-tree guard it mirrors (test_us_plan does the same).
        assert ("policyengine-" + "us-data") not in rendered
        assert ("policyengine_" + "us_data") not in rendered


_WIC_SPELLINGS = ("would_claim_wic", "takes_up_wic_if_eligible")
_WIC_GAP_ENTRY = {
    "reason": "pretend the WIC take-up stage regressed",
    "issue": "PolicyEngine/microcosm#994",
}


def _generator_with_extra_gaps(monkeypatch, extra_gaps: dict[str, dict]):
    """The manifest generator reading the shipped register plus ``extra_gaps``."""
    generator = _load_manifest_generator()
    real_load = generator._load

    def _load(name: str) -> dict:
        payload = real_load(name)
        if name == "ecps_parity_known_gaps.json":
            payload["known_gaps"] = {**payload["known_gaps"], **extra_gaps}
        return payload

    monkeypatch.setattr(generator, "_load", _load)
    return generator


class TestParityKnownGapRenameProjection:
    """Known-gap names resolve through the one rename register everywhere.

    Gate peer P2 on PolicyEngine/microcosm#994: once the parity gate graded a
    ``would_claim_wic`` entry as an exemption of ``takes_up_wic_if_eligible``,
    the coverage-manifest generator's restored-input guard still read register
    keys raw and could not see it. Every consumer now projects register names
    through ``REFERENCE_ECPS_LAYER_RENAMES`` via one shared helper.
    """

    def test_projection_resolves_historical_names_and_keeps_the_spelling(
        self,
    ) -> None:
        assert project_ecps_parity_known_gap_names(
            ["would_claim_wic", "survivor_benefits"]
        ) == {
            "takes_up_wic_if_eligible": "would_claim_wic",
            "survivor_benefits": "survivor_benefits",
        }

    @pytest.mark.parametrize(
        "names",
        (
            _WIC_SPELLINGS,
            _WIC_SPELLINGS[::-1],
            ("survivor_benefits", "survivor_benefits"),
        ),
    )
    def test_projection_refuses_two_entries_for_one_live_layer(self, names) -> None:
        with pytest.raises(ValueError, match="would merge two exemptions"):
            project_ecps_parity_known_gap_names(names)

    def test_shipped_register_projects_onto_its_own_names(self) -> None:
        names = [gap.variable for gap in load_ecps_parity_known_gaps()]

        projected = project_ecps_parity_known_gap_names(names)

        assert list(projected) == [
            REFERENCE_ECPS_LAYER_RENAMES.get(name, name) for name in names
        ]

    def test_generator_uses_the_runtime_rename_register(self) -> None:
        generator = _load_manifest_generator()

        assert generator.REFERENCE_ECPS_LAYER_RENAMES is REFERENCE_ECPS_LAYER_RENAMES
        assert not hasattr(generator, "REFERENCE_LAYER_RENAMES")

    @pytest.mark.parametrize("spelling", _WIC_SPELLINGS)
    def test_generator_refuses_a_restored_input_gap_under_either_spelling(
        self, monkeypatch, spelling
    ) -> None:
        # takes_up_wic_if_eligible is restored (US_WIC_CLAIM_OUTPUT_COLUMNS).
        # Filed under the reference's retired name it used to slip past this
        # guard, leaving the committed manifest unchanged while the parity gate
        # exempted the empty live layer.
        generator = _generator_with_extra_gaps(
            monkeypatch, {spelling: dict(_WIC_GAP_ENTRY)}
        )

        with pytest.raises(
            ValueError, match="Restored reference inputs cannot remain"
        ) as raised:
            generator.build_manifest()

        assert "takes_up_wic_if_eligible" in str(raised.value)
        if spelling == "would_claim_wic":
            assert "registered as 'would_claim_wic'" in str(raised.value)

    def test_generator_refuses_one_column_excluded_under_both_spellings(
        self, monkeypatch
    ) -> None:
        generator = _generator_with_extra_gaps(
            monkeypatch,
            {spelling: dict(_WIC_GAP_ENTRY) for spelling in _WIC_SPELLINGS},
        )

        with pytest.raises(ValueError, match="would merge two exemptions"):
            generator.build_manifest()

    @pytest.mark.parametrize("spelling", _WIC_SPELLINGS)
    def test_generator_excludes_the_live_column_under_either_spelling(
        self, monkeypatch, spelling
    ) -> None:
        # Were WIC not restored, a historical-name gap must exclude the live
        # column (never declare the retired name) and say where it was filed.
        generator = _generator_with_extra_gaps(
            monkeypatch, {spelling: dict(_WIC_GAP_ENTRY)}
        )
        monkeypatch.setattr(
            generator,
            "RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS",
            tuple(
                name
                for name in generator.RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS
                if name != "takes_up_wic_if_eligible"
            ),
        )

        columns = generator.build_manifest()["columns"]

        assert "would_claim_wic" not in columns
        column = columns["takes_up_wic_if_eligible"]
        assert column["status"] == "reviewed_exclusion"
        assert column["reason"] == _WIC_GAP_ENTRY["reason"]
        assert column["issue"] == _WIC_GAP_ENTRY["issue"]
        if spelling == "would_claim_wic":
            assert "'would_claim_wic'" in column["note"]
        else:
            assert "note" not in column

    @pytest.mark.parametrize("spelling", _WIC_SPELLINGS)
    def test_anti_rot_refuses_a_restored_input_gap_under_either_spelling(
        self, spelling
    ) -> None:
        # The build preflight re-checks the register itself, so a register
        # edited without regenerating the manifest still fails before staging.
        with pytest.raises(
            ValueError, match="cannot return to the parity known-gap register"
        ) as raised:
            assert_release_input_coverage_manifest_current(
                engine=None, parity_known_gaps=(spelling,)
            )

        assert "takes_up_wic_if_eligible" in str(raised.value)
        if spelling == "would_claim_wic":
            assert "registered as 'would_claim_wic'" in str(raised.value)

    def test_anti_rot_refuses_one_layer_exempted_under_both_spellings(self) -> None:
        with pytest.raises(ValueError, match="would merge two exemptions"):
            assert_release_input_coverage_manifest_current(
                engine=None, parity_known_gaps=_WIC_SPELLINGS
            )

    def test_anti_rot_accepts_the_shipped_register(self) -> None:
        assert_release_input_coverage_manifest_current(
            engine=None,
            parity_known_gaps=tuple(
                gap.variable for gap in load_ecps_parity_known_gaps()
            ),
        )


class TestCapitalGainDistributionRouteGuarantee:
    """microcosm#462 / #361 remedy: BOTH capital-gain-distribution route legs
    are export-guarded. The Build M live default shipped the direct-route leg
    (``non_sch_d_capital_gains``) 7.3x over its SOI dollar target while the
    Schedule-D route (``schedule_d_capital_gain_distributions``) was absent
    from the export entirely — and the coverage manifest guarded neither
    against demotion."""

    def test_route_constant_names_both_legs(self) -> None:
        assert US_CGD_ROUTE_REQUIRED_INPUTS == (
            "non_sch_d_capital_gains",
            "schedule_d_capital_gain_distributions",
        )

    def test_both_route_variables_are_required_without_exclusion(self) -> None:
        manifest = load_release_input_coverage_manifest()
        for column in US_CGD_ROUTE_REQUIRED_INPUTS:
            assert column in manifest.required_columns
            assert column not in manifest.reviewed_exclusions

    @pytest.mark.parametrize(
        "column",
        [
            "non_sch_d_capital_gains",
            "schedule_d_capital_gain_distributions",
        ],
    )
    def test_route_variable_cannot_regress_to_reviewed_exclusion(
        self, column: str
    ) -> None:
        manifest = load_release_input_coverage_manifest()
        assert column in manifest.declared_columns
        demoted = ReleaseInputCoverageManifest(
            reference=manifest.reference,
            columns=tuple(
                ReleaseInputColumn(
                    name=entry.name,
                    status="reviewed_exclusion",
                    reason="regression attempt",
                    issue="PolicyEngine/microcosm#462",
                )
                if entry.name == column
                else entry
                for entry in manifest.columns
            ),
            probes=manifest.probes,
            schema_version=manifest.schema_version,
        )

        with pytest.raises(ValueError, match=column):
            assert_release_input_coverage_manifest_current(manifest=demoted)


def test_clearing_the_installed_parameter_cache_frees_the_cached_system(
    monkeypatch,
) -> None:
    """The release tool clears the cache after its start-up check, so the
    tax-benefit system the check built is not kept for the whole run; the next
    caller builds it again. The real cached function runs, on stand-ins for the
    engine packages."""
    import gc
    import sys
    import types
    import weakref

    class ParameterTree:
        """A stand-in for the reformed system's parameter tree."""

    trees_built: list[weakref.ref] = []

    class CountryTaxBenefitSystem:
        def __init__(self, reform=()):
            self.parameters = ParameterTree()
            trees_built.append(weakref.ref(self.parameters))

    class Reform:
        """A stand-in for policyengine-core's reform base class."""

    engine = types.ModuleType("policyengine_us")
    engine.CountryTaxBenefitSystem = CountryTaxBenefitSystem
    core = types.ModuleType("policyengine_core")
    reforms = types.ModuleType("policyengine_core.reforms")
    reforms.Reform = Reform
    core.reforms = reforms
    monkeypatch.setitem(sys.modules, "policyengine_us", engine)
    monkeypatch.setitem(sys.modules, "policyengine_core", core)
    monkeypatch.setitem(sys.modules, "policyengine_core.reforms", reforms)
    cached = coverage_module._installed_parameter_stages
    cached.cache_clear()
    try:
        first = cached()
        assert cached() is first
        del first
        gc.collect()
        assert len(trees_built) == 1 and trees_built[0]() is not None

        coverage_module.clear_installed_list_parameter_baseline_cache()
        gc.collect()

        assert trees_built[0]() is None
        cached()
        assert len(trees_built) == 2
    finally:
        # No stand-in system stays cached for a later test.
        cached.cache_clear()


@pytest.mark.parametrize("last", [np.nan, 1.0])
def test_blank_required_without_default(small_frame, last):
    person = small_frame.table("person")
    person["stock_assets"] = [np.nan, np.nan, np.nan, last]
    person["employment_income"] = [1.0, 0.0, 0.0, np.nan]
    gate = coverage_module.us_release_input_coverage_gate(
        small_frame.replace_tables(person=person),
        _StubEngine({"employment_income": 0.0}),
        manifest=_CONTRACT,
    )
    assert gate.passed == bool(np.isfinite(last))
    blanks = gate.details["required_blanks"]
    assert blanks["employment_income"]["blank_weight_share"] == 2000 / 6000
    assert blanks["stock_assets"] == {
        "column": "stock_assets",
        "table": "person",
        "blank_records": 4 if np.isnan(last) else 3,
        "blank_weight": 6000 if np.isnan(last) else 4000,
        "blank_weight_share": 1 if np.isnan(last) else 4000 / 6000,
    }
