"""FirmRulesEngine: a FirmRules on a root firm Frame, materialize-only (#2090, B1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.firms import FirmRuleOutputs, FirmRulesEngine, align_rule_outputs
from microcosm.frame import EntitySchema, Frame
from microcosm.frame.rules import RulesEngine, assert_rules_engine_country
from microcosm.frame.weights import WeightKind, Weights


class _Rules:
    """Rules double: tax = 10% of turnover, rebate = 1, returned in reverse order."""

    def __init__(self) -> None:
        self.seen: list[pd.DataFrame] = []

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> FirmRuleOutputs:
        self.seen.append(firms)
        firms["turnover"] = -1.0  # must not reach the frame
        order = slice(None, None, -1)
        return FirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy()[order],
            values={
                "tax": 0.1 * np.arange(len(firms), dtype=float)[order] + period,
                "rebate": np.ones(len(firms)),
            },
            provenance={"rules": "double", "period": str(period)},
        )


def _engine(rules: _Rules | None = None) -> FirmRulesEngine:
    return FirmRulesEngine(
        rules=rules or _Rules(),
        country="uk",
        inputs=("turnover", "firm_id", "turnover"),
        outputs=("tax", "rebate"),
    )


def _frame(ids=(30, 10, 20)) -> Frame:
    n = len(ids)
    return Frame(
        {
            "firm": pd.DataFrame(
                {"firm_id": list(ids), "turnover": np.arange(n, dtype=float)}
            )
        },
        EntitySchema.root("firm"),
        {"firm": Weights(np.ones(n), kind=WeightKind.DESIGN)},
    )


def test_it_is_a_rules_engine_for_its_country() -> None:
    engine = _engine()
    assert isinstance(engine, RulesEngine)
    assert_rules_engine_country(engine, "uk")
    with pytest.raises(ValueError, match="does not match"):
        assert_rules_engine_country(engine, "us")
    assert engine.entity_schema() == EntitySchema.root("firm")


def test_it_declares_inputs_and_output_metadata() -> None:
    engine = _engine()
    assert engine.variables() == ("firm_id", "turnover")
    meta = engine.variable_metadata("tax")
    assert (meta.name, meta.entity, meta.dtype, meta.period) == (
        "tax",
        "firm",
        "float",
        "year",
    )
    with pytest.raises(ValueError, match="'turnover'"):
        engine.variable_metadata("turnover")
    with pytest.raises(ValueError, match="'nope'"):
        engine.variable_metadata("nope")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"country": ""}, "country"),
        ({"outputs": ()}, "at least one"),
        ({"outputs": ("tax", "tax")}, "repeat"),
        ({"outputs": ("turnover",)}, "both input and output"),
    ],
)
def test_it_refuses_bad_declarations(change, match) -> None:
    fields = {
        "rules": _Rules(),
        "country": "uk",
        "inputs": ("turnover",),
        "outputs": ("tax",),
    }
    fields.update(change)
    with pytest.raises(ValueError, match=match):
        FirmRulesEngine(**fields)


def test_materialize_equals_the_array_seam_bit_for_bit() -> None:
    rules = _Rules()
    engine = _engine(rules)
    frame = _frame()
    before = frame.table("firm").copy()
    got = engine.materialize(frame, ["tax", "rebate"], 2024)
    table = frame.table("firm")
    expected = align_rule_outputs(
        _Rules().evaluate(table.copy(), period=2024), table["firm_id"].to_numpy()
    )
    assert list(got) == ["tax", "rebate"]
    for name in ("tax", "rebate"):
        assert got[name].dtype == np.float64
        assert got[name].tobytes() == expected[name].tobytes()
    pd.testing.assert_frame_equal(frame.table("firm"), before)
    assert rules.seen[0] is not table


def test_materialize_returns_only_what_was_asked() -> None:
    got = _engine().materialize(_frame(), ["rebate"], 2024)
    assert list(got) == ["rebate"]


@pytest.mark.parametrize(
    ("variables", "period", "match"),
    [
        (["tax", "tax"], 2024, "repeat"),
        (["nope"], 2024, "declares no output"),
        (["tax"], "2024", "integer period"),
        (["tax"], 2024.0, "integer period"),
        (["tax"], True, "integer period"),
    ],
)
def test_materialize_refuses_bad_requests(variables, period, match) -> None:
    with pytest.raises(ValueError, match=match):
        _engine().materialize(_frame(), variables, period)


def test_materialize_refuses_a_frame_that_is_not_a_root_firm_frame() -> None:
    household = Frame(
        {
            "person": pd.DataFrame({"person_id": [1], "person_household_id": [1]}),
            "household": pd.DataFrame({"household_id": [1]}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.ones(1), kind=WeightKind.DESIGN)},
    )
    with pytest.raises(ValueError, match="root"):
        _engine().materialize(household, ["tax"], 2024)
    other_root = Frame(
        {"plant": pd.DataFrame({"plant_id": [1]})},
        EntitySchema.root("plant"),
        {"plant": Weights(np.ones(1), kind=WeightKind.DESIGN)},
    )
    with pytest.raises(ValueError, match="root"):
        _engine().materialize(other_root, ["tax"], 2024)


def test_materialize_refuses_an_output_the_rules_did_not_produce() -> None:
    engine = FirmRulesEngine(
        rules=_Rules(), country="uk", inputs=("turnover",), outputs=("tax", "levy")
    )
    with pytest.raises(ValueError, match="produced no \\['levy'\\]"):
        engine.materialize(_frame(), ["levy"], 2024)


def test_materialize_refuses_misaligned_outputs() -> None:
    class _Short(_Rules):
        def evaluate(self, firms, *, period):
            return FirmRuleOutputs(
                firm_id=firms["firm_id"].to_numpy()[:1],
                values={"tax": np.zeros(1)},
                provenance={},
            )

    with pytest.raises(ValueError, match="miss 2 firm ids"):
        _engine(_Short()).materialize(_frame(), ["tax"], 2024)


def test_export_is_refused_not_faked(tmp_path) -> None:
    engine = _engine()
    with pytest.raises(NotImplementedError, match="materialize-only"):
        engine.export_contract()
    with pytest.raises(NotImplementedError, match="materialize-only"):
        engine.write_dataset(_frame(), tmp_path / "x.h5", 2024)
    assert not (tmp_path / "x.h5").exists()


def _turnover_frame() -> Frame:
    return Frame(
        {"firm": pd.DataFrame({"firm_id": [30, 10, 20], "turnover": [3.0, 1.0, 2.0]})},
        EntitySchema.root("firm"),
        {"firm": Weights(np.ones(3), kind=WeightKind.DESIGN)},
    )


def _tax_is_turnover(firms: pd.DataFrame) -> FirmRuleOutputs:
    return FirmRuleOutputs(
        firm_id=firms["firm_id"].to_numpy(),
        values={"tax": firms["turnover"].to_numpy()},
        provenance={},
    )


def test_rules_that_sort_their_copy_do_not_reorder_the_outputs() -> None:
    class _Sorting:
        def evaluate(self, firms, *, period):
            firms.sort_values("firm_id", inplace=True)
            return _tax_is_turnover(firms)

    engine = FirmRulesEngine(
        rules=_Sorting(), country="uk", inputs=("turnover",), outputs=("tax",)
    )
    got = engine.materialize(_turnover_frame(), ["tax"], 2024)
    assert got["tax"].tolist() == [3.0, 1.0, 2.0]


def test_rules_that_relabel_their_copy_are_refused() -> None:
    class _Relabelling:
        def evaluate(self, firms, *, period):
            firms["firm_id"] = np.arange(1, len(firms) + 1)
            return _tax_is_turnover(firms)

    engine = FirmRulesEngine(
        rules=_Relabelling(), country="uk", inputs=("turnover",), outputs=("tax",)
    )
    with pytest.raises(ValueError, match="miss 3 firm ids"):
        engine.materialize(_turnover_frame(), ["tax"], 2024)


def test_a_bare_string_of_variables_is_refused() -> None:
    with pytest.raises(ValueError, match="sequence of names"):
        _engine().materialize(_frame(), "tax", 2024)
