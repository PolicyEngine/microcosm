"""The State Pension writer, survey year, aggregate receipt and copy gate."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.gate_battery import EvidenceContext, GateStatus, evaluate_phase
from microcosm.build.stage_evidence import (
    encode_stage_evidence,
    snapshot_stage_evidence,
)
from microcosm.build.uk_runtime.battery_bindings import UK_GATE_REGISTRY
from microcosm.build.uk_runtime.frs_release import resolve_uk_year_rule
from microcosm.build.uk_runtime.frs_spine import TIME_PERIOD, WEEKS_IN_YEAR
from microcosm.build.uk_runtime.full_gates import uk_full_gate_manifest
from microcosm.build.uk_runtime.graph_terminal import UKExportPrepareKernel
from microcosm.build.uk_runtime.national_frame import (
    load_uk_national_frame,
    uk_release_export_frame,
    uk_time_period,
    write_uk_national_frame,
)
from microcosm.build.uk_runtime.rowwise_dataset import expand_uk_geographic_pool
from microcosm.build.uk_runtime.state_pension_split_stage import (
    PREDICTORS,
    REPORT,
    STAGE,
    TYPE,
    UKStatePensionSplitStageTransform,
)
from microcosm.build.uk_runtime.terminal_gates import (
    STATE_PENSION_COPY_KEY,
    STATE_PENSION_SPLIT_COLUMNS,
)
from test_support.microcosm_build.uk_state_pension_split import (
    state_pension_frame,
    state_pension_stage,
)

SHARE, ADDON = STATE_PENSION_SPLIT_COLUMNS
D = resolve_uk_year_rule("survey_year")
CAPS = {"BASIC": 169.5, "NEW": 221.2, "NONE": 0.0}
GATE = "uk_state_pension_copy_lineage"
COMPONENTS = {"basic_state_pension", "new_state_pension", "additional_state_pension"}


class FakeEngine:
    def __init__(self, names, reports):
        names = np.asarray(names)
        annual = np.asarray(reports, dtype=np.float32)
        cap = np.asarray([CAPS[name] for name in names])
        weekly = annual / WEEKS_IN_YEAR
        cap32 = cap.astype(np.float32)
        share = np.divide(
            np.minimum(weekly, cap32), cap32, out=np.zeros_like(weekly), where=cap > 0
        )
        below = (cap > 0) & (annual < WEEKS_IN_YEAR * cap)
        addon = np.where(below, 0, np.maximum(weekly - cap, 0)).astype(np.float32)
        self.answers = dict(zip(PREDICTORS, (names, annual, share, addon), strict=True))
        self.calls = []

    def materialize(self, frame, variables, period):
        assert not set(STATE_PENSION_SPLIT_COLUMNS) & set(frame.table("person"))
        self.calls.append((tuple(variables), period))
        return self.answers

    def enum_domain(self, name):
        assert name == TYPE
        return SimpleNamespace(encode=lambda names: ("encoded", tuple(names)))


def _caps(encoded, names, year):
    assert encoded == ("encoded", tuple(names))
    assert year == D
    return tuple(np.array([CAPS[name] for name in names]) for _ in range(2))


def _transform(engine):
    return UKStatePensionSplitStageTransform(state_pension_stage(), engine, _caps)


def _cap_edges(cap):
    at = np.float32(WEEKS_IN_YEAR * cap)
    down, up = np.float32(-np.inf), np.float32(np.inf)
    lo, hi = np.nextafter(at, down), np.nextafter(at, up)
    return [np.nextafter(lo, down), lo, at, hi, np.nextafter(hi, up)]


def test_store_every_engine_default_and_preserve_the_survey_year():
    annual_basic = [0, 0, 52e-12, 5200, *_cap_edges(CAPS["BASIC"]), 20000]
    annual_new = [0, 52e-12, 5200, *_cap_edges(CAPS["NEW"]), 20000]
    annual = [*annual_basic, *annual_new, 0, 150]
    names = ["BASIC"] * len(annual_basic) + ["NEW"] * len(annual_new) + ["NONE"] * 2
    records = [({REPORT: value}, {}) for value in annual]
    records[0] = ({"age": 85, REPORT: 13.0}, {})
    records[1] = ({"age": 85, REPORT: 5.2}, {})
    records[-1][1]["region"] = "NORTHERN_IRELAND"
    frame = state_pension_frame(records)
    engine = FakeEngine(names, annual)
    stage = _transform(engine)
    out = stage(frame)
    assert engine.calls == [(PREDICTORS, str(D))]
    assert set(out.table("person")) - set(frame.table("person")) == set(
        STATE_PENSION_SPLIT_COLUMNS
    )
    pd.testing.assert_series_equal(
        out.table("person")[REPORT], frame.table("person")[REPORT]
    )
    for column in STATE_PENSION_SPLIT_COLUMNS:
        values = out.table("person")[column]
        assert values.dtype == np.float64
        np.testing.assert_array_equal(values, engine.answers[column])
        assert (values.iloc[:2] == 0).all()
    assert out.mass_log[:-1] == frame.mass_log
    assert out.mass_log[-1].declared_factor == 1.0
    assert out.mass_log[-1].old_total == out.mass_log[-1].new_total
    receipt = stage.checkpoint_metadata()
    assert receipt["data_year"] == int(TIME_PERIOD) == D
    assert receipt["prior_family"] == "none (s = 1)"
    assert receipt["seed"] == 0 and receipt["salt"] == SHARE
    assert set(receipt["fit_groups"]) == {"NEW/GB", "NONE/GB", "NONE/NI", "BASIC/GB"}
    assert all(
        set(fit) == {"count", "flags", "parameter"}
        for fit in receipt["fit_groups"].values()
    )
    assert len(receipt["type_cap_report_sha256"]) == 64
    assert receipt["none_counts"] == {"all": "<3", "positive_report": "<3"}
    assert receipt["spi_clone_share"] == 0
    assert "omitted" in receipt["retyped_counts"]

    release = uk_release_export_frame(out)
    assert not COMPONENTS.intersection(release.table("person"))
    assert int(uk_time_period(release)) == receipt["data_year"]
    np.testing.assert_array_equal(
        release.table("person")[list(STATE_PENSION_SPLIT_COLUMNS)],
        out.table("person")[list(STATE_PENSION_SPLIT_COLUMNS)],
    )


def test_h5_stores_both_inputs_at_the_receipt_data_year(tmp_path):
    pytest.importorskip("tables")
    frame = state_pension_frame([({REPORT: 5200}, {}), ({REPORT: 13000}, {})])
    stage = _transform(FakeEngine(["BASIC", "NEW"], [5200, 13000]))
    out = stage(frame)
    release = uk_release_export_frame(out)
    path = write_uk_national_frame(release, tmp_path / "state-pension.h5")
    readback, _ = load_uk_national_frame(path)
    assert int(uk_time_period(readback)) == stage.checkpoint_metadata()["data_year"]
    with pd.HDFStore(path) as store:
        assert store["time_period"].tolist() == [str(D)]
    np.testing.assert_array_equal(
        readback.table("person")[list(STATE_PENSION_SPLIT_COLUMNS)],
        out.table("person")[list(STATE_PENSION_SPLIT_COLUMNS)],
    )
    assert not COMPONENTS & set(readback.table("person"))


@pytest.mark.parametrize("column", PREDICTORS)
def test_refuses_engine_outputs_off_the_person_axis(column):
    engine = FakeEngine(["NEW"], [5500])
    engine.answers[column] = np.r_[engine.answers[column], engine.answers[column]]
    with pytest.raises(ValueError, match=f"{column} must align"):
        _transform(engine)(state_pension_frame([({REPORT: 5500}, {})]))


def test_refuses_wrong_period_missing_birthday_and_nonunique_slot_key():
    engine = FakeEngine(["NEW"], [5500])
    transform = _transform(engine)
    frame = state_pension_frame([({REPORT: 5500}, {})], period=D + 1)
    with pytest.raises(ValueError, match="expects survey_year"):
        transform(frame)

    frame = state_pension_frame([({REPORT: 5500}, {})])
    with pytest.raises(ValueError, match="finite stored months_since_last_birthday"):
        transform(
            frame.replace_tables(
                person=frame.table("person").drop(
                    columns=["months_since_last_birthday"]
                )
            )
        )
    with pytest.raises(ValueError, match="finite stored months_since_last_birthday"):
        transform(frame.with_columns("person", months_since_last_birthday=np.inf))

    records = [({REPORT: 5500, "person_source_id": 1}, {})] * 2
    with pytest.raises(ValueError, match="unique SPI lineage key"):
        transform(state_pension_frame(records))
    assert not engine.calls


@pytest.mark.parametrize("column", sorted(COMPONENTS))
def test_refuses_a_source_frame_that_stores_a_state_pension_component(column):
    engine = FakeEngine(["NEW"], [5500])
    frame = state_pension_frame([({REPORT: 5500, column: 0.0}, {})])
    with pytest.raises(ValueError, match="stores State Pension component columns"):
        _transform(engine)(frame)
    assert not engine.calls


def test_refuses_a_cap_that_disagrees_with_the_parameter_leaf():
    def wrong_cap(encoded, names, year):
        cap, leaf = _caps(encoded, names, year)
        return cap + 0.05, leaf

    transform = replace(_transform(FakeEngine(["NEW"], [5500])), cap_reader=wrong_cap)
    with pytest.raises(ValueError, match="parameter leaf"):
        transform(state_pension_frame([({REPORT: 5500}, {})]))


@pytest.mark.parametrize(
    "kind,annual,column,value,reason",
    [
        ("NEW", 5500, SHARE, np.nan, "non-finite"),
        ("NEW", 5500, ADDON, np.inf, "non-finite"),
        ("NEW", 5500, SHARE, 0.123456789, "float32-exact"),
        ("BASIC", 5500, ADDON, 1.0, "non-zero add-on below"),
        ("NEW", 5500, SHARE, None, "float32 quotient below"),
        ("BASIC", 52 * CAPS["BASIC"], SHARE, 0.5, "one at or above"),
        ("NEW", 13000, SHARE, 0.5, "one at or above"),
        ("NONE", 52, ADDON, 2.0, "NONE pair"),
        ("BASIC", 0, ADDON, 1.0, "non-zero pair for a zero report"),
        ("NEW", 13000, ADDON, 100.0, "feasibility tolerance"),
        ("NEW", 13000, ADDON, -1.0, "feasibility tolerance"),
    ],
)
def test_refuses_an_engine_pair_that_breaks_the_writer_contract(
    kind, annual, column, value, reason
):
    engine = FakeEngine([kind], [annual])
    if value is None:
        value = np.nextafter(engine.answers[column][0], np.float32(np.inf))
    engine.answers[column] = np.array([value])
    with pytest.raises(ValueError, match=reason):
        _transform(engine)(state_pension_frame([({REPORT: annual}, {})]))


def test_copy_lineage_on_release_and_dense_geographic_clones():
    records = [
        ({REPORT: 5200}, {}),
        (
            {
                REPORT: 10400,
                "person_source_id": 1,
                "person_support_channel": "spi",
                "person_support_clone_index": 1,
            },
            {"source_household_id": 1},
        ),
        (
            {
                REPORT: 12500,
                "person_source_id": 1,
                "person_support_channel": "spi",
                "person_support_clone_index": 2,
            },
            {"source_household_id": 1},
        ),
    ]
    frame = state_pension_frame(records)
    transform = _transform(FakeEngine(["BASIC"] * 3, [5200, 10400, 12500]))
    out = transform(frame)
    assert out.table("person")[ADDON].nunique() == 3
    assert transform.checkpoint_metadata()["spi_clone_share"] == "<3"

    manifest = uk_full_gate_manifest()
    entry = next(entry for entry in manifest.gates if entry.id == GATE)
    assert (entry.phase, entry.criticality) == ("terminal", "release_blocking")
    manifest = replace(manifest, gates=(entry,))

    def check(frame):
        (result,) = evaluate_phase(
            manifest,
            phase="terminal",
            context=EvidenceContext(frame=frame),
            registry=UK_GATE_REGISTRY,
        ).outcomes
        return result

    assert check(uk_release_export_frame(out)).status is GateStatus.PASSED
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    tables["household"]["household_weight"] = out.weights_for("household").values
    clones = expand_uk_geographic_pool(
        **tables,
        n_clones=3,
        time_period=D,
        source_year=D,
        household_weight_kind=out.weights_for("household").kind,
        mass_log=out.mass_log,
    ).frame
    clone_keys = clones.table("person")[list(STATE_PENSION_COPY_KEY)]
    assert clone_keys.duplicated().sum() == 6
    assert check(clones).status is GateStatus.PASSED
    assert check(uk_release_export_frame(clones)).status is GateStatus.PASSED
    for column in (
        *STATE_PENSION_SPLIT_COLUMNS,
        REPORT,
        "age",
        "gender",
        "months_since_last_birthday",
    ):
        changed = clones.table("person")[column].copy()
        changed.iloc[-1] = "FEMALE" if column == "gender" else changed.iloc[-1] + 1
        assert (
            check(clones.with_columns("person", **{column: changed})).status
            is GateStatus.FAILED
        )


@pytest.mark.parametrize("imported", [False, True], ids=["in-graph", "checkpoint"])
def test_export_prepare_asserts_the_actual_stage_receipt_year(monkeypatch, imported):
    from microcosm.build.uk_runtime import graph_terminal

    frame = state_pension_frame([({REPORT: 5200}, {})])
    transform = _transform(FakeEngine(["BASIC"], [5200]))
    written = transform(frame)
    stage = snapshot_stage_evidence(STAGE, transform)
    alias, payload = (
        ("spine_provenance", json.dumps({"stage_evidence": {STAGE: stage}}).encode())
        if imported
        else (STAGE, encode_stage_evidence(stage))
    )
    context = SimpleNamespace(
        artifacts={
            alias: SimpleNamespace(payload=payload, key="stage-artifact", type=None)
        },
        params={"bindings": "{}", "solve_year": D + 1},
    )
    monkeypatch.setattr(graph_terminal, "context_frame", lambda _: written)
    monkeypatch.setattr(
        graph_terminal,
        "describe_uk_export",
        lambda frame, **_: {"time_period": uk_time_period(frame)},
    )
    descriptor = json.loads(
        UKExportPrepareKernel().run(context).artifacts["export_descriptor"]
    )
    assert int(descriptor["time_period"]) == stage["checkpoint_metadata"]["data_year"]
    monkeypatch.setattr(
        graph_terminal,
        "context_frame",
        lambda _: state_pension_frame([({}, {})], period=D + 1),
    )
    with pytest.raises(
        ValueError, match="differs from the State Pension split data year"
    ):
        UKExportPrepareKernel().run(context)


@pytest.mark.parametrize("column", sorted(COMPONENTS))
def test_export_prepare_refuses_a_state_pension_component(monkeypatch, column):
    from microcosm.build.uk_runtime import graph_terminal

    frame = state_pension_frame([({REPORT: 5200}, {})])
    written = _transform(FakeEngine(["BASIC"], [5200]))(frame)
    context = SimpleNamespace(
        artifacts={}, params={"bindings": "{}", "solve_year": D + 1}
    )
    monkeypatch.setattr(
        graph_terminal,
        "describe_uk_export",
        lambda frame, **_: {"time_period": uk_time_period(frame)},
    )
    monkeypatch.setattr(graph_terminal, "context_frame", lambda _: written)
    UKExportPrepareKernel().run(context)
    monkeypatch.setattr(
        graph_terminal,
        "context_frame",
        lambda _: written.with_columns("person", **{column: 0.0}),
    )
    with pytest.raises(ValueError, match="stores State Pension component columns"):
        UKExportPrepareKernel().run(context)


def test_diagnostic_shares_suppress_the_lowest_weight_complement_within_type():
    ages = [72, 72, 77, 77, 77, 86, 86, 86, 71, 71, 71]
    annual = [5200, 10400, *([5200] * 9)]
    records = [
        ({"age": age, REPORT: report}, {})
        for age, report in zip(ages, annual, strict=True)
    ]
    records[1][0].update(
        person_source_id=1, person_support_channel="spi", person_support_clone_index=1
    )
    records[1][1]["source_household_id"] = 1
    engine = FakeEngine(["BASIC"] * 8 + ["NEW"] * 3, annual)
    stage = _transform(engine)
    stage(state_pension_frame(records))
    receipt = stage.checkpoint_metadata()
    cells = receipt["diagnostic_cells"]
    withheld = {"status": "withheld"}
    assert cells["BASIC/below/MALE/70_74"] == withheld
    assert cells["BASIC/above/MALE/70_74"] == withheld
    assert cells["BASIC/below/MALE/75_79"] == withheld
    assert cells["BASIC/below/MALE/85_89"] == {"support": "3-9", "share": 21 / 36}
    assert cells["NEW/below/MALE/70_74"] == {"support": "3-9", "share": 1.0}
    assert cells["NEW/at/FEMALE/66_69"] == {"support": 0, "share": 0.0}
    denominating_mass = np.dot(np.arange(1, 9, dtype=float), annual[:8])
    assert receipt["c_today"] == pytest.approx(
        2 * WEEKS_IN_YEAR * engine.answers[ADDON][1] / denominating_mass
    )
