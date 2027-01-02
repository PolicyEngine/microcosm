"""``transport.quantile_map@3``: ``@2`` with a flag and a fill column.

Every band, count and person is made up.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.build.tail_estimators import GROUPED_PARETO_MLE_REF
from microcosm.build.transport import compose, flagged_quantile_kernels
from microcosm.build.transport.artifact_types import TARGET_SURFACE_TYPE
from microcosm.build.transport.flagged_quantile_kernels import (
    QUANTILE_MAP_V3_REF,
    TRANSPORT_QUANTILE_MAP_V3,
)
from microcosm.build.transport.quantile_kernels import (
    QUANTILE_MAP_V2_REF,
    TRANSPORT_QUANTILE_MAP_V2,
)
from microcosm.build.transport.registry import register_transport_population_kernels
from microcosm.build.transport.target_kernels import compile_target_surface
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.graph import (
    ArtifactInput,
    KernelRegistry,
    KernelResult,
    Node,
    Owned,
    Population,
    Slice,
)
from microcosm.graph.canonical import canonical_json
from microcosm.graph.executor import _project_context
from microcosm.graph.kernel import ArtifactValue, NumericScope
from test_support.microcosm_build.money_normalization import graph_declaration
from test_support.microcosm_build.transport_graph import (
    COUNTRY,
    reference_document,
    reference_row,
    toy_fact,
    write_facts,
)
from test_support.microcosm_build.transport_population import digest

KEY = ("person", "employment_income")
BAND_ROWS = (
    ("toy_wage_0", 0.0, 1000.0, 500.0),
    ("toy_wage_1", 1000.0, 2000.0, 300.0),
    ("toy_wage_2", 2000.0, 3000.0, 120.0),
    ("toy_wage_top", 3000.0, None, 60.0),
)
BANDS = {
    "bands": [
        {"lower": lower, "upper": upper, "reference": name}
        for name, lower, upper, _ in BAND_ROWS
    ]
}
INTERPOLATION = {
    "method": "pareto",
    "estimator": {
        "id": GROUPED_PARETO_MLE_REF,
        "anchor_references": ["toy_wage_1", "toy_wage_2", "toy_wage_top"],
        "bracket": ["1.00000095367431640625", "64"],
        "iterations": 64,
    },
}


def _surface(root, entity) -> ArtifactValue:
    document = reference_document(
        [
            reference_row(name, entity=entity, measure=f"{entity}_count")
            for name, *_ in BAND_ROWS
        ]
    )
    facts = write_facts(
        root / "facts.jsonl",
        [toy_fact(name, count, entity=entity) for name, _, _, count in BAND_ROWS],
    )
    payload, _ = compile_target_surface(
        facts, document, country=COUNTRY, references_sha256=digest(document)
    )
    return ArtifactValue(
        payload, TARGET_SURFACE_TYPE, "a" * 64, "b" * 64, NumericScope()
    )


@pytest.fixture(scope="module")
def surface(tmp_path_factory) -> ArtifactValue:
    return _surface(Path(tmp_path_factory.mktemp("bands")), "person")


@pytest.fixture(scope="module")
def household_surface(tmp_path_factory) -> ArtifactValue:
    return _surface(Path(tmp_path_factory.mktemp("bands")), "household")


def _amounts(seed=7, size=60):
    rng = np.random.default_rng(seed)
    values = np.round(rng.lognormal(7, 1, size), 2)
    values[rng.random(size) < 0.3] = 0
    values[0] = 100.0
    return values


def _run(
    kernel,
    surface,
    amounts,
    flag=None,
    fill=None,
    order=None,
    size=1,
    sex=None,
    **params,
):
    """Run ``@2`` (no flag) or ``@3`` on households of ``size`` people."""
    count = len(amounts)
    ids = np.arange(1, count + 1, dtype=np.int64)
    homes = (ids - 1) // size + 1
    columns = {"employment_income": amounts}
    if sex is not None:
        columns["sex"] = sex
    if flag is not None:
        columns.update(works=flag, expected_pay=fill)
        params = {
            "flag_column": "works",
            "fill_column": "expected_pay",
            **params,
        }
    person = pd.DataFrame({"person_id": ids, "person_household_id": homes, **columns})
    if order is not None:
        person = person.iloc[order].reset_index(drop=True)
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": np.unique(homes)}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.linspace(1, 3, homes[-1]), WeightKind.DESIGN)},
    )
    node = Node(
        "toy.wage.map",
        kernel.ref,
        inputs=(Slice("person", tuple(columns)),),
        outputs=(Owned(*KEY, "float64", rewrite=True),),
        params={
            "entity": "person",
            "column": "employment_income",
            "bands": canonical_json(BANDS).decode(),
            "interpolation": canonical_json(INTERPOLATION).decode(),
            "bands_sha256": digest(BANDS),
            **params,
        },
        artifact_inputs=(
            ArtifactInput("surface", "toy.bands", "surface", TARGET_SURFACE_TYPE),
        ),
    )
    return kernel.run(
        _project_context(
            node,
            Population.from_frame(frame, "toy.population"),
            key="0" * 64,
            sources={},
            tolerances={},
            numerics={},
            artifacts={"surface": surface},
        )
    )


def _v3(surface, amounts, flag, fill=None, **kwargs):
    fill = np.full(len(amounts), 900.0) if fill is None else fill
    return _run(TRANSPORT_QUANTILE_MAP_V3, surface, amounts, flag, fill, **kwargs)


def test_first_band_capacity_counts_the_entire_tie(surface):
    # The first band holds 500/980. The heavier person alone exceeds it,
    # even though the tied block's midpoint would be inside the band.
    flag = np.ones(2, bool)
    _v3(surface, [1, 2], flag, first_band_below=2)
    with pytest.raises(ValueError, match="capacity"):
        _v3(surface, [2, 1], flag, first_band_below=2)
    with pytest.raises(ValueError, match="capacity"):
        _v3(surface, [1, 1], flag, first_band_below=2)
    with pytest.raises(ValueError, match="single distribution"):
        _v3(surface, [1, 1], flag, first_band_below=2, component_column="sex")


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(seed=st.integers(0, 2**32 - 1))
def test_property_a_flag_on_every_positive_amount_is_v2_byte_for_byte(surface, seed):
    amounts = _amounts(seed)
    # Nobody needs a fill value here, so an unusable one is never read.
    v3 = _v3(surface, amounts, amounts > 0, np.full(len(amounts), np.nan))
    v2 = _run(TRANSPORT_QUANTILE_MAP_V2, surface, amounts)
    assert set(v3.columns) == set(v2.columns) == {KEY}
    assert v3.columns[KEY].to_numpy().tobytes() == v2.columns[KEY].to_numpy().tobytes()
    pd.testing.assert_series_equal(v3.columns[KEY], v2.columns[KEY])
    assert v3.receipt["tail_estimator"] == v2.receipt["tail_estimator"]
    assert v3.receipt["flagged"]["rows_filled"] == 0
    assert v3.receipt["flagged"]["rows_zeroed"] == 0


def _same_as_v2_and_unlike_no_option(surface, plain_surface, **options):
    amounts = _amounts()
    v3 = _v3(surface, amounts, amounts > 0, **options).columns[KEY].to_numpy()
    v2 = _run(TRANSPORT_QUANTILE_MAP_V2, surface, amounts, **options).columns[KEY]
    assert v3.tobytes() == v2.to_numpy().tobytes()
    # The option matters here, so dropping it could not pass.
    options = {k: v for k, v in options.items() if k in {"size", "sex"}}
    plain = _v3(plain_surface, amounts, amounts > 0, **options).columns[KEY]
    assert v3.tobytes() != plain.to_numpy().tobytes()


def test_ranking_within_a_component_is_v2_byte_for_byte(surface):
    sex = np.arange(60) % 2
    _same_as_v2_and_unlike_no_option(surface, surface, sex=sex, component_column="sex")


def test_ranking_household_totals_is_v2_byte_for_byte(surface, household_surface):
    _same_as_v2_and_unlike_no_option(
        household_surface, surface, size=2, aggregate_entity="household"
    )


def test_a_negative_zero_keeps_its_bytes(surface):
    amounts = _amounts()
    amounts[np.flatnonzero(amounts == 0)[0]] = -0.0
    v3 = _v3(surface, amounts, amounts > 0).columns[KEY].to_numpy()
    v2 = _run(TRANSPORT_QUANTILE_MAP_V2, surface, amounts).columns[KEY].to_numpy()
    assert v3.tobytes() == v2.tobytes()


def _mixed(seed=7):
    """Some flagged people have no amount; some amounts are not flagged."""
    amounts = _amounts(seed)
    rng = np.random.default_rng(seed + 1)
    flag = rng.random(len(amounts)) < 0.5
    fill = np.round(rng.lognormal(7, 1, len(amounts)), 2) + 0.005
    assert (flag & (amounts == 0)).any()
    assert (~flag & (amounts > 0)).any()
    return amounts, flag, fill


def test_exactly_the_flagged_people_end_with_an_amount(surface):
    amounts, flag, fill = _mixed()
    result = _v3(surface, amounts, flag, fill)
    mapped = result.columns[KEY].to_numpy()
    assert ((mapped > 0) == flag).all()
    assert (mapped[~flag] == 0).all()
    assert result.receipt["flagged"] == {
        "rows": len(amounts),
        "rows_flagged": int(flag.sum()),
        "rows_filled": int((flag & (amounts == 0)).sum()),
        "rows_zeroed": int((~flag & (amounts > 0)).sum()),
    }


def test_a_fill_value_is_a_place_in_the_order(surface):
    amounts, flag, fill = _mixed()
    mapped = _v3(surface, amounts, flag, fill).columns[KEY].to_numpy()
    place = np.where(amounts > 0, amounts, fill)
    # Mapped amounts rise with the amount or the fill value, whichever applies.
    order = np.argsort(place[flag])
    assert (np.diff(mapped[flag][order]) > 0).all()
    # A person's own amount wins over their fill value.
    has_amount = flag & (amounts > 0)
    other = np.where(has_amount, fill * 100, fill)
    again = _v3(surface, amounts, flag, other).columns[KEY].to_numpy()
    assert again.tobytes() == mapped.tobytes()


def test_doubling_amounts_and_fill_values_changes_nothing(surface):
    amounts, flag, fill = _mixed()
    first = _v3(surface, amounts, flag, fill).columns[KEY]
    second = _v3(surface, amounts * 2, flag, fill * 2).columns[KEY]
    pd.testing.assert_series_equal(first, second)


def test_shuffled_rows_change_nothing(surface):
    amounts, flag, fill = _mixed()
    first = _v3(surface, amounts, flag, fill).columns[KEY]
    order = np.random.default_rng(1).permutation(len(amounts))
    second = _v3(surface, amounts, flag, fill, order=order).columns[KEY]
    assert second.index.tolist() != first.index.tolist()
    pd.testing.assert_series_equal(first, second.sort_index())


def _set(values, index, value):
    values = values.copy()
    values[index] = value
    return values


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_a_needed_fill_value_must_be_finite_and_above_zero(surface, bad):
    amounts, flag, fill = _mixed()
    needed = np.flatnonzero(flag & (amounts == 0))[0]
    with pytest.raises(ValueError, match="fill value above zero"):
        _v3(surface, amounts, flag, _set(fill, needed, bad))
    unused = np.flatnonzero(~flag)[0]
    _v3(surface, amounts, flag, _set(fill, unused, bad))


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_an_amount_must_be_finite_and_not_negative(surface, bad):
    amounts, flag, fill = _mixed()
    for row in (np.flatnonzero(flag)[0], np.flatnonzero(~flag)[0]):
        with pytest.raises(ValueError, match="finite, non-negative amounts"):
            _v3(surface, _set(amounts, row, bad), flag, fill)


@pytest.mark.parametrize(
    ("params", "flag", "message"),
    [
        ({"flag_column": "expected_pay"}, None, "three different"),
        ({"fill_column": "employment_income"}, None, "three different"),
        ({"fill_column": "missing"}, None, "cannot read"),
        ({}, "integers", "true or false flag"),
        ({}, "missing", "true or false flag"),
        ({"other": 1}, None, "unknown parameter"),
    ],
)
def test_a_node_that_does_not_fit_refuses(surface, params, flag, message):
    amounts, flags, fill = _mixed()
    if flag == "integers":
        flags = flags.astype(np.int64)
    elif flag == "missing":
        flags = pd.array(flags, dtype="boolean")
        flags[0] = pd.NA
    with pytest.raises(ValueError, match=message):
        _v3(surface, amounts, flags, fill, **params)


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        # One wrong person is enough.
        (lambda flag, mapped: _set(mapped, np.argmax(flag), 0.0), "left a flagged"),
        (lambda flag, mapped: _set(mapped, np.argmin(flag), 1.0), "to a person not"),
    ],
)
def test_a_map_that_breaks_the_flag_refuses(surface, monkeypatch, wrong, message):
    """The check after the map does not trust the map."""
    amounts, flag, fill = _mixed()
    real = TRANSPORT_QUANTILE_MAP_V2.run

    class Broken:
        def run(self, context):
            result = real(context)
            column = result.columns[KEY]
            values = wrong(flag, column.to_numpy())
            return KernelResult(
                columns={KEY: pd.Series(values, index=column.index)},
                receipt=result.receipt,
            )

    monkeypatch.setattr(flagged_quantile_kernels, "TRANSPORT_QUANTILE_MAP_V2", Broken())
    with pytest.raises(ValueError, match=message):
        _v3(surface, amounts, flag, fill)


def test_v3_is_listed_wherever_v2_is():
    registry = register_transport_population_kernels(KernelRegistry())
    assert registry.get(QUANTILE_MAP_V3_REF) is TRANSPORT_QUANTILE_MAP_V3
    assert registry.get(QUANTILE_MAP_V2_REF) is TRANSPORT_QUANTILE_MAP_V2
    for refs in (
        compose.SKELETON_KERNELS,
        compose._QUANTILE_MAPS,
        compose._MONEY_PRODUCERS,
        compose._SUPPORT_PRODUCERS,
    ):
        assert {QUANTILE_MAP_V2_REF, QUANTILE_MAP_V3_REF} <= set(refs)
    assert compose._SUPPORT_PRODUCERS[QUANTILE_MAP_V3_REF] == "quantile_mapped"
    source = Path(compose.__file__).read_text()
    assert source.count(QUANTILE_MAP_V2_REF) == source.count(QUANTILE_MAP_V3_REF)


def _spec_with_map(kernel, column="employment_income"):
    """A made-up spec: one map writes a money column that a later node reads."""
    cells = [{"entity": "person", "columns": [column]}]
    output = {"entity": "person", "column": column, "rewrite": True}
    nodes = [
        {"id": "c", "kernel": "transport.create@1", "structural": "create"},
        {
            "id": "open",
            "kernel": "transport.boundary@1",
            "structural": "filter",
            "base": "c",
        },
        {"id": "map", "kernel": kernel, "inputs": cells, "outputs": [output]},
        {"id": "read", "kernel": "concepts.encode@1", "inputs": cells},
    ]
    for node in nodes[2:]:
        node["population"] = "open"
    return {
        "country": "xx",
        "resources": {
            "money_normalization": graph_declaration(),
            "transport_graph": {"nodes": nodes},
        },
    }


def test_composition_accepts_v3_as_a_quantile_mapped_money_producer():
    assert compose._money_producer_gaps(_spec_with_map(QUANTILE_MAP_V3_REF)) == []
    # It is held to the route the declaration gives, as v2 is.
    (gap,) = compose._money_producer_gaps(
        _spec_with_map(QUANTILE_MAP_V3_REF, "interest_income")
    )
    assert "declared normalized but produced by transport.quantile_map@3" in gap
    (gap,) = compose._money_producer_gaps(_spec_with_map("transport.currency@1"))
    assert "transport.quantile_map@3" in gap
    assert "transport.quantile_map@2 may produce it" in gap
