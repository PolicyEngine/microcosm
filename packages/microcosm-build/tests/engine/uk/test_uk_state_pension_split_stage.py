"""Acceptance of the UK spine writer against policyengine-uk's cap split."""

import json
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from policyengine_core.reforms import Reform
from policyengine_uk import Microsimulation
from policyengine_uk.data import UKSingleYearDataset
from policyengine_uk.model_api import YEAR, Person, Variable

from microcosm.build.uk_runtime.frs_release import resolve_uk_year_rule
from microcosm.build.uk_runtime.frs_spine import WEEKS_IN_YEAR
from microcosm.build.uk_runtime.national_frame import (
    uk_release_export_frame,
    write_uk_national_frame,
)
from microcosm.build.uk_runtime.state_pension_split import (
    STATE_PENSION_SPLIT_PAIR,
    STATE_PENSION_SPLIT_TYPE,
)
from microcosm.build.uk_runtime.state_pension_split_stage import (
    PREDICTORS,
    REPORT,
    REPORT_EXCLUDING_AGE_ADDITION,
    TYPE,
    UKStatePensionSplitStageTransform,
)
from microcosm.build.uk_runtime.terminal_gates import STATE_PENSION_SPLIT_COLUMNS
from microcosm.frame.adapters.policyengine_uk import PolicyEngineUKEngine
from test_support.microcosm_build.uk_state_pension_split import (
    check_split_landing,
    require_split_input,
    state_pension_frame,
    state_pension_stage,
)


@pytest.fixture(scope="module", autouse=True)
def require_split_inputs():
    require_split_input(PolicyEngineUKEngine())


def _locked_version():
    lock = Path(__file__).resolve().parents[5] / "uv.lock"
    with lock.open("rb") as stream:
        packages = tomllib.load(stream)["package"]
    (engine,) = (
        package for package in packages if package["name"] == "policyengine-uk"
    )
    return engine["version"]


D = resolve_uk_year_rule("survey_year")
CALIBRATION = resolve_uk_year_rule("calibration_year")
YEARS = (D, CALIBRATION, 2027, 2030, 2033, 2040)
SHARE, ADDON = STATE_PENSION_SPLIT_PAIR
COMPONENTS = ("basic_state_pension", "new_state_pension", "additional_state_pension")
TOTALS = (
    "state_pension",
    "overlapping_state_pension",
    "carers_allowance",
    "carer_support_payment",
)
OUTPUTS = (*COMPONENTS, *TOTALS)
MALE_AGE = "gov.dwp.state_pension.age.male.age"
NEW_ACTIVE = "gov.dwp.state_pension.new_state_pension.active"


class RedefineStatePensionAgeEligibility(Reform):
    def apply(self):
        class is_SP_age(Variable):  # noqa: N801 - engine variable name
            value_type = bool
            entity = Person
            definition_period = YEAR

            def formula(person, period, parameters):  # noqa: N805 - model formula
                months = person("months_since_state_pension_age", period)
                return months >= 0

        self.update_variable(is_SP_age)


def _record(age, annual, *, gender="MALE", region="LONDON", carer=False, months=3.0):
    return (
        {
            "age": age,
            REPORT: annual,
            "gender": gender,
            "months_since_last_birthday": months,
            "care_hours": 35.0 if carer else 0.0,
            "would_claim_carers_allowance": carer,
        },
        {"region": region},
    )


def _rates():
    from policyengine_uk.utils.state_pension import current_law_state_pension

    rates = current_law_state_pension()
    return {
        "BASIC": rates.basic_state_pension.amount(D),
        "NEW": rates.new_state_pension.amount(D),
        "NONE": 0.0,
    }


def _stage(engine, frame):
    for name in STATE_PENSION_SPLIT_COLUMNS:
        assert engine.variable_metadata(name).entity == "person"
    transform = UKStatePensionSplitStageTransform(state_pension_stage(), engine)
    written = transform(frame)
    receipt = transform.checkpoint_metadata()
    install = receipt["engine"]
    assert install["version"] == version("policyengine-uk") == _locked_version()
    assert install["verified_revision"]
    assert receipt["data_year"] == D
    return uk_release_export_frame(written)


def _write(frame, path):
    write_uk_national_frame(uk_release_export_frame(frame), path)
    return path


def _microsimulation(path, reform=None):
    sim = Microsimulation(dataset=UKSingleYearDataset(file_path=path), reform=reform)
    assert min(sim.dataset.years) == D
    return sim


def _read(sim, names, year):
    answers = {}
    for name in names:
        value = sim.calculate(name, year)
        if name in (TYPE, STATE_PENSION_SPLIT_TYPE):
            if hasattr(value, "decode_to_str"):
                value = value.decode_to_str()
            else:
                value = [getattr(item, "name", item) for item in value]
        answers[name] = np.asarray(value)
    return answers


def _differences(label, actual, expected, rows, ok, result):
    for i in np.flatnonzero(rows & ~ok):
        result.append(f"{label}, {i=}: supplied={actual[i]!r}, cap={expected[i]!r}")


def test_stage_reproduces_current_law_components_and_carer_payments(tmp_path):
    rates = _rates()
    records = []
    for kind, age in (("BASIC", 77), ("NEW", 71)):
        annual_cap = np.float32(WEEKS_IN_YEAR * rates[kind])
        upper = np.nextafter(annual_cap, np.float32(np.inf))
        records.extend(
            _record(age, amount) for amount in (4400, annual_cap, upper, 16000)
        )
    records.extend(
        (
            _record(40, 900),  # NONE with a positive report
            _record(71, 0),  # zero report
            _record(85, 3000),  # BASIC with the age addition
            _record(85, 13),
            _record(86, 5.2),
            _record(86, WEEKS_IN_YEAR * rates["BASIC"] + 5),
            _record(66, 3000, months=0.25),  # near State Pension age
            _record(85, 40 * WEEKS_IN_YEAR, carer=True),
            _record(
                85, 40 * WEEKS_IN_YEAR, gender="FEMALE", region="SCOTLAND", carer=True
            ),
        )
    )
    england, scotland = len(records) - 2, len(records) - 1
    frame = state_pension_frame(records)
    engine = PolicyEngineUKEngine()
    written = _stage(engine, frame)
    baseline = uk_release_export_frame(frame)
    base_person = baseline.table("person")
    np.testing.assert_array_equal(written.table("person")[REPORT], base_person[REPORT])
    assert not set(COMPONENTS) & set(written.table("person"))
    data = engine.materialize(baseline, list(PREDICTORS), D)
    kinds = data[TYPE]
    reported = data[REPORT_EXCLUDING_AGE_ADDITION]
    annual_caps = WEEKS_IN_YEAR * np.array([rates[kind] for kind in kinds])
    paid_type = kinds != "NONE"
    side = np.where(
        reported < annual_caps,
        "below",
        np.where(reported == annual_caps, "at", "above"),
    )
    below = paid_type & (side == "below")
    for start, kind in ((0, "BASIC"), (4, "NEW")):
        cap = WEEKS_IN_YEAR * rates[kind]
        assert (kinds[start : start + 4] == kind).all()
        assert reported[start] < cap
        assert reported[start + 1] == np.float32(cap)
        assert reported[start + 2] == np.nextafter(np.float32(cap), np.float32(np.inf))
        assert reported[start + 3] > cap
    assert kinds[8] == "NONE" and reported[8] > 0
    assert reported[9] == 0
    assert kinds[10] == kinds[11] == kinds[12] == kinds[13] == "BASIC"
    assert reported[10] > 0 and reported[11] == reported[12] == 0
    assert reported[13] < annual_caps[13] <= base_person[REPORT].iloc[13]
    assert paid_type[14] and base_person["age"].iloc[14] == 66
    assert paid_type[england] and paid_type[scotland]

    cap_sim = _microsimulation(_write(baseline, tmp_path / "cap.h5"))
    path = _write(written, tmp_path / "split.h5")
    check_split_landing(path, engine)
    split_sim = _microsimulation(path)
    np.testing.assert_array_equal(
        written.table("person")[STATE_PENSION_SPLIT_TYPE], kinds
    )
    np.testing.assert_array_equal(written.table("person")[ADDON], data[ADDON])
    assert set(STATE_PENSION_SPLIT_COLUMNS) <= set(split_sim.input_variables)
    assert not set(STATE_PENSION_SPLIT_COLUMNS) & set(cap_sim.input_variables)
    for column in STATE_PENSION_SPLIT_COLUMNS:
        np.testing.assert_array_equal(
            _read(split_sim, [column], D)[column], written.table("person")[column]
        )
    group_masks = {
        f"{kind}/{position}": (kinds == kind) & (side == position)
        for kind in rates
        for position in ("below", "at", "above")
    }
    print(
        "Data-year group sizes",
        json.dumps({key: int(mask.sum()) for key, mask in group_masks.items()}),
    )
    failures = []
    type_changes = []
    for year in YEARS:
        names = [*OUTPUTS, TYPE]
        if year in YEARS[:4]:
            expected = engine.materialize(baseline, names, year, dataset_period=D)
            actual = engine.materialize(written, names, year, dataset_period=D)
        else:
            expected = _read(cap_sim, names, year)
            actual = _read(split_sim, names, year)
        np.testing.assert_array_equal(actual[TYPE], expected[TYPE])
        type_changes.append(expected[TYPE])
        if year == D:
            assert expected["carers_allowance"][england] > 0
            assert expected["overlapping_state_pension"][england] > 0
        if year == CALIBRATION:
            # The pinned model starts Carer Support Payment in 2025.
            assert expected["carer_support_payment"][scotland] > 0
            assert expected["overlapping_state_pension"][scotland] > 0
        for output in OUTPUTS:
            a, b = actual[output], expected[output]
            different = a != b
            counts = {
                key: int((mask & different).sum()) for key, mask in group_masks.items()
            }
            print(f"Parity {year} {output} {json.dumps(counts)}")
            _differences(
                f"{year} {output}",
                a,
                b,
                np.ones(len(a), dtype=bool),
                a == b if year == D else np.isclose(a, b, rtol=1e-6, atol=0.01),
                failures,
            )
            if output in COMPONENTS:
                _differences(
                    f"{year} {output} below cap", a, b, below, a == b, failures
                )
            if output == "additional_state_pension":
                _differences(
                    f"{year} {output} zero below cap",
                    a,
                    np.zeros_like(b),
                    below,
                    (a == 0) & (b == 0),
                    failures,
                )
    assert any(((kinds == "BASIC") & (types == "NEW")).any() for types in type_changes)
    assert any((paid_type & (types == "NONE")).any() for types in type_changes)
    assert not failures, "\n".join(failures)


@pytest.fixture(scope="module")
def reform_frames(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("state-pension-reforms")
    # Each parameter reform leaves one control woman at her current-law type.
    frame = state_pension_frame(
        [
            _record(85, 5213),
            _record(70, 5200, gender="FEMALE"),
            _record(85, 5213, gender="FEMALE"),
        ]
    )
    engine = PolicyEngineUKEngine()
    data = engine.materialize(frame, list(PREDICTORS), D)
    written = _stage(engine, frame)
    np.testing.assert_array_equal(data[TYPE], ["BASIC", "NEW", "BASIC"])
    assert (written.table("person")[SHARE] > 0).all()
    return tmp_path, frame, written, data


def _positive_control(written, data, row, *, invalid=False):
    share = written.table("person")[SHARE].to_numpy(copy=True)
    addon = written.table("person")[ADDON].to_numpy(copy=True)
    share[row] = np.float32(share[row] * 0.5)
    addon[row] = np.float32(
        float(data[REPORT_EXCLUDING_AGE_ADDITION][row]) / WEEKS_IN_YEAR
        - share[row] * _rates()[data[TYPE][row]]
    )
    if invalid:
        addon[row] += 100
    return written.with_columns("person", **{SHARE: share, ADDON: addon})


@pytest.mark.parametrize(
    "reform, control_row, retypes",
    [
        ({MALE_AGE: 1080}, 1, True),
        ({NEW_ACTIVE: {"2000-01-01.2100-12-31": False}}, 2, True),
        (RedefineStatePensionAgeEligibility, 0, False),
    ],
    ids=["male-age", "new-pension-start", "is-sp-age-redefinition"],
)
def test_reforms_fall_back_only_for_retyped_people(
    reform_frames,
    reform,
    control_row,
    retypes,
    request,
):
    """An unchanged control keeps its nondefault split under the reform."""
    path, frame, written, data = reform_frames
    suffix = request.node.callspec.id
    cap = _microsimulation(_write(frame, path / f"{suffix}-cap.h5"), reform)
    split = _microsimulation(_write(written, path / f"{suffix}-split.h5"), reform)
    positive = _positive_control(written, data, control_row)
    control_path = _write(positive, path / f"{suffix}-control.h5")
    control = _microsimulation(control_path, reform)
    types = _read(cap, [TYPE], D)[TYPE]
    assert bool((types != data[TYPE]).any()) is retypes
    assert types[control_row] == data[TYPE][control_row]
    current_law = _microsimulation(control_path)
    assert _read(current_law, [COMPONENTS[2]], D)[COMPONENTS[2]][control_row] > 0
    changed = types != data[TYPE]
    for year in YEARS:
        expected = _read(cap, OUTPUTS, year)
        writer = _read(split, OUTPUTS, year)
        actual = _read(control, OUTPUTS, year)
        for output in OUTPUTS:
            np.testing.assert_array_equal(
                actual[output][changed], expected[output][changed]
            )
            np.testing.assert_array_equal(
                writer[output][changed], expected[output][changed]
            )
        if year == D:
            assert (
                actual[COMPONENTS[2]][control_row]
                > expected[COMPONENTS[2]][control_row]
            )


def test_a_reform_starting_after_d_keeps_the_data_year_split(reform_frames):
    path, frame, written, data = reform_frames
    reform = {MALE_AGE: {"2026-01-01.2100-12-31": 1080}}
    control = _positive_control(written, data, 0)
    control_path = _write(control, path / "later-control.h5")
    current_law = _microsimulation(control_path)
    changed = _microsimulation(control_path, reform)
    cap = _microsimulation(_write(frame, path / "later-cap.h5"), reform)
    expected = _read(current_law, [TYPE, *COMPONENTS], D)
    actual = _read(changed, [TYPE, *OUTPUTS], D)
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values, err_msg=name)
    cap_at_d = _read(cap, OUTPUTS, D)
    np.testing.assert_array_equal(actual["state_pension"], cap_at_d["state_pension"])
    assert actual[COMPONENTS[2]][0] != cap_at_d[COMPONENTS[2]][0]
    for year in (2026, 2027, 2030, 2033, 2040):
        names = [TYPE, *OUTPUTS]
        print(
            f"After-d reform {year} (BASIC man) "
            + json.dumps(
                {
                    label: {
                        name: np.asarray(value[0]).item()
                        for name, value in _read(sim, names, year).items()
                    }
                    for label, sim in (
                        ("split", changed),
                        ("cap", cap),
                        ("current_law", current_law),
                    )
                }
            )
        )


def test_controls_show_the_engine_reads_and_checks_a_supplied_split(reform_frames):
    path, frame, written, data = reform_frames
    cap = _microsimulation(_write(frame, path / "positive-cap.h5"))
    positive = _positive_control(written, data, 0)
    valid = _microsimulation(_write(positive, path / "positive-control.h5"))
    output = COMPONENTS[2]
    assert _read(valid, [output], D)[output][0] > _read(cap, [output], D)[output][0]
    invalid = _positive_control(written, data, 0, invalid=True)
    from policyengine_uk.utils.state_pension import StatePensionSplitIgnoredWarning

    with pytest.warns(StatePensionSplitIgnoredWarning):
        sim = _microsimulation(_write(invalid, path / "infeasible.h5"))
        fallback = _read(sim, OUTPUTS, D)
    for name, values in _read(cap, OUTPUTS, D).items():
        np.testing.assert_array_equal(fallback[name], values)
