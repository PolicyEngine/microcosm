"""``takeup.draw@1``, ``measure.prorate@1`` and ``pensions.boundary@1``.

Everyone here is made up. Expected values are worked out by hand, beside the
test that uses them. ``_refuses`` checks every message for ids and amounts.
"""

from __future__ import annotations

import json
import math
from hashlib import blake2b

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport import compose
from microcosm.build.transport.pension_kernels import (
    MEASURE_PRORATE,
    MEASURE_PRORATE_REF,
    PENSIONS_BOUNDARY,
    PENSIONS_BOUNDARY_REF,
    TAKEUP_DRAW,
    TAKEUP_DRAW_REF,
)
from microcosm.build.transport.receipt_contract import receipt_draw_key
from microcosm.build.transport.registry import register_transport_population_kernels
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.frame.concepts import derive_take_up_draws
from microcosm.graph import KernelRegistry, Node, Owned, Population, SeedSource, Slice
from microcosm.graph.executor import _project_context
from test_support.microcosm_build.transport_graph import canonical_text
from test_support.microcosm_build.transport_population import digest

FLAG = "receives_legal_pension"
RECEIPT_SOURCE = "legal_pension_receipt_source"
TYPE = "legal_pension_type"
MONTHLY = "legal_pension_gross_monthly_cents"
ANNUAL = "legal_pension_gross_annual_cents"
AMOUNT_SOURCE = "legal_pension_amount_source"
FACTOR = "12.2198"


def _context(ref, columns, reads, outputs, params, *, entity="person", ids=None):
    """A node over made-up ``columns``, with one person in each household."""
    count = len(next(iter(columns.values())))
    ids = np.arange(count) + 91001 if ids is None else np.asarray(ids)
    tables = {
        "person": pd.DataFrame({"person_id": ids, "person_household_id": ids}),
        "household": pd.DataFrame({"household_id": np.sort(ids)}),
    }
    tables[entity] = tables[entity].assign(**columns)
    frame = Frame(
        tables,
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.ones(count), WeightKind.DESIGN)},
    )
    return _project_context(
        Node(
            "toy.node",
            ref,
            inputs=(Slice(entity, tuple(reads)),),
            outputs=tuple(outputs),
            params=params,
        ),
        Population.from_frame(frame, "toy.population"),
        key="0" * 64,
        sources={},
        tolerances={},
        numerics={},
        artifacts={},
    )


def _private(context):
    """Every id, and every number of the tables but ages, as text."""
    for table in context.tables.values():
        for name, column in table.items():
            if name == "age" or not pd.api.types.is_numeric_dtype(column.dtype):
                continue
            for value in column.dropna().tolist():
                if not isinstance(value, bool) and value not in (0, 1):
                    yield str(value)
                    if math.isfinite(value) and abs(value) >= 100:
                        yield str(int(value))


def _refuses(kernel, context, message, error=ValueError):
    before = {name: table.copy(deep=True) for name, table in context.tables.items()}
    with pytest.raises(error, match=message) as caught:
        kernel.run(context)
    for secret in _private(context):
        if secret not in {"inf", "-inf"}:
            assert secret not in str(caught.value)
    for name, table in before.items():
        pd.testing.assert_frame_equal(context.tables[name], table)


def _run(kernel, context):
    """The new columns, after checking dtype, ids, inputs and receipt."""
    before = {name: table.copy(deep=True) for name, table in context.tables.items()}
    result = kernel.run(context)
    for name, table in before.items():
        pd.testing.assert_frame_equal(context.tables[name], table)
    owned = context.node.outputs
    assert set(result.columns) == {(item.entity, item.column) for item in owned}
    for item in owned:
        column = result.columns[item.entity, item.column]
        ids = context.tables[item.entity][f"{item.entity}_id"]
        assert column.index.tolist() == ids.tolist()
        if item.dtype != "string":
            assert str(column.dtype) == item.dtype
    text = json.dumps(result.receipt)
    for secret in _private(context):
        assert secret not in text
    columns = {name: values.tolist() for (_, name), values in result.columns.items()}
    return columns, result.receipt


# ---------------------------------------------------------------------------
# takeup.draw@1
# ---------------------------------------------------------------------------

SEEDS = [0.0, 0.125, 0.3, 0.71, 0.999]


def _draw(seeds=SEEDS, *, ids=None, reads=("take_up_seed",), outputs=None, **params):
    return _context(
        TAKEUP_DRAW_REF,
        {"take_up_seed": seeds, "age": [70] * len(seeds)},
        reads,
        outputs or (Owned("person", "rank_draw", "float64"),),
        {
            "seed_column": "take_up_seed",
            "stream": "xx.pension_amount",
            "seed": 7,
            "output": "rank_draw",
            **params,
        },
        ids=ids,
    )


def _draws(*args, **kwargs):
    return _run(TAKEUP_DRAW, _draw(*args, **kwargs))[0]["rank_draw"]


def test_the_draw_is_the_shared_derivation_under_the_stream_and_seed():
    draws, receipt = _run(TAKEUP_DRAW, _draw())
    expected = derive_take_up_draws(
        SEEDS, receipt_draw_key("xx.pension_amount", str(7))
    )
    assert draws["rank_draw"] == expected.tolist()
    # The same from the definition: a hash of the seed's bits and the key.
    key = b'["xx.pension_amount","7"]'
    for seed, draw in zip(SEEDS, draws["rank_draw"], strict=True):
        bits = np.array([seed]).astype(">f8").tobytes()
        hashed = blake2b(bits + b"\x00" + key, digest_size=8).digest()
        assert draw == int.from_bytes(hashed, "big") / 2**64
        assert 0 <= draw < 1
    assert receipt == {"stream": "xx.pension_amount", "seed": 7, "rows": 5}


def test_the_draw_follows_the_person_and_not_the_row():
    order = [3, 0, 4, 2, 1]
    moved = _draws([SEEDS[row] for row in order], ids=[91001 + row for row in order])
    straight = _draws()
    assert moved == [straight[row] for row in order]


@pytest.mark.parametrize("change", [{"stream": "xx.pension"}, {"seed": 8}])
def test_another_stream_or_seed_gives_other_draws(change):
    assert not set(_draws(**change)) & set(_draws())


@pytest.mark.parametrize(
    ("seeds", "message"),
    [
        ([0.1, math.nan, 0.3, math.nan, 0.5], "found 2 missing values in take_up_seed"),
        ([0.1, 0.2, 0.3, 0.4, math.inf], "found 1 non-finite values in take_up_seed"),
        (["0.1"] * 5, "needs numbers in take_up_seed"),
        ([0.1, 0.2, 0.3, 0.4, 1.0], r"seeds must lie on \[0, 1\)"),
    ],
)
def test_a_seed_that_is_missing_or_no_number_refuses(seeds, message):
    _refuses(TAKEUP_DRAW, _draw(seeds), message)


@pytest.mark.parametrize("seed", [True, 7.0, "7", None])
def test_the_seed_parameter_must_be_an_integer(seed):
    _refuses(TAKEUP_DRAW, _draw(seed=seed), "'seed' must be an integer", TypeError)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reads": ("take_up_seed", "age")}, "reads exactly"),
        ({"reads": ("age",)}, "reads exactly"),
        ({"outputs": (Owned("person", "other", "float64"),)}, "must own exactly"),
        (
            {
                "outputs": (
                    Owned("person", "rank_draw", "float64"),
                    Owned("person", "other", "float64"),
                )
            },
            "must own exactly",
        ),
        ({"outputs": (Owned("person", "rank_draw", "float32"),)}, "only new columns"),
        (
            {
                "output": "take_up_seed",
                "outputs": (Owned("person", "take_up_seed", "float64", rewrite=True),),
            },
            "only new columns",
        ),
        ({"unknown": 1}, "unknown parameter"),
    ],
)
def test_a_draw_node_with_other_columns_refuses(change, message):
    _refuses(TAKEUP_DRAW, _draw(**change), message)


# ---------------------------------------------------------------------------
# measure.prorate@1
# ---------------------------------------------------------------------------


def _prorate(
    tax,
    pension,
    income,
    *,
    entity="person",
    reads=("tax", "pension", "income"),
    outputs=None,
    **params,
):
    return _context(
        MEASURE_PRORATE_REF,
        {"tax": tax, "pension": pension, "income": income, "other": 1.0},
        reads,
        outputs or (Owned(entity, "pension_tax", "float64"),),
        {
            "entity": entity,
            "amount": "tax",
            "numerator": "pension",
            "denominator": "income",
            "output": "pension_tax",
            **params,
        },
        entity=entity,
    )


@pytest.mark.parametrize("entity", ["person", "household"])
def test_the_part_of_an_amount_that_goes_with_a_part(entity):
    columns, receipt = _run(
        MEASURE_PRORATE,
        _prorate(
            # A half, a quarter, all of it, no part, no amount.
            [3001.0, 8000.0, 512.5, 777.0, 0.0],
            [1500.0, 5000.0, 640.0, 0.0, 250.0],
            [3000.0, 20000.0, 640.0, 900.0, 500.0],
            entity=entity,
        ),
    )
    assert columns["pension_tax"] == [1500.5, 2000.0, 512.5, 0.0, 0.0]
    assert receipt == {
        "entity": entity,
        "output": "pension_tax",
        "rows": 5,
        "rows_without_denominator": 0,
    }


def test_a_denominator_of_zero_or_less_gives_zero():
    """The numerator may even be above it: income can be a net loss."""
    columns, receipt = _run(
        MEASURE_PRORATE,
        _prorate(
            [3001.0, 3001.0, 3001.0, 3001.0, 200.0],
            [0.0, 1500.0, 0.0, 1500.0, 250.0],
            [0.0, 0.0, -400.0, -400.0, 500.0],
        ),
    )
    assert columns["pension_tax"] == [0.0, 0.0, 0.0, 0.0, 100.0]
    assert receipt["rows_without_denominator"] == 4


def test_a_numerator_may_pass_its_denominator_by_rounding_alone():
    # One part in 10**9 of 4000 is 0.000004.
    columns, _ = _run(MEASURE_PRORATE, _prorate([200.0], [4000.0000039], [4000.0]))
    assert columns["pension_tax"] == pytest.approx([200.0], rel=1.1e-9)
    message = "found 2 rows whose pension is above their income"
    _refuses(
        MEASURE_PRORATE,
        _prorate([200.0] * 3, [4000.0000041, 4000.0, 5000.0], [4000.0] * 3),
        message,
    )


@pytest.mark.parametrize(
    ("place", "bad", "message"),
    [
        *((place, math.nan, "missing") for place in range(3)),
        *((place, math.inf, "non-finite") for place in range(3)),
        *((place, -math.inf, "non-finite") for place in range(3)),
        # A negative denominator gives 0.
        *((place, -5.5, "negative") for place in range(2)),
    ],
)
def test_a_bad_value_refuses_by_column_and_count(place, bad, message):
    values = [[4321.5] * 4, [150.5] * 4, [4300.5] * 4]
    values[place][1] = values[place][3] = bad
    name = ("tax", "pension", "income")[place]
    _refuses(
        MEASURE_PRORATE, _prorate(*values), f"found 2 {message} values in {name}\\."
    )


def test_a_bad_value_refuses_even_where_the_denominator_is_zero():
    _refuses(MEASURE_PRORATE, _prorate([math.nan], [0.0], [0.0]), "missing.* tax")
    _refuses(MEASURE_PRORATE, _prorate([1.5], [-2.5], [0.0]), "negative.* pension")


@pytest.mark.filterwarnings("ignore:overflow")
def test_a_product_too_big_for_a_float_refuses():
    _refuses(
        MEASURE_PRORATE,
        _prorate([1e200], [1e200], [1e200]),
        "1 non-finite values for pension_tax",
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reads": ("tax", "pension", "income", "other")}, "reads exactly"),
        ({"reads": ("tax", "pension")}, "reads exactly"),
        ({"numerator": "income"}, "three different columns"),
        ({"outputs": (Owned("person", "tax_part", "float64"),)}, "must own exactly"),
        ({"outputs": (Owned("person", "pension_tax", "int64"),)}, "only new columns"),
        (
            {
                "output": "tax",
                "outputs": (Owned("person", "tax", "float64", rewrite=True),),
            },
            "only new columns",
        ),
        ({"unknown": "x"}, "unknown parameter"),
    ],
)
def test_a_prorate_node_with_other_columns_refuses(change, message):
    _refuses(MEASURE_PRORATE, _prorate([10.5], [20.5], [40.5], **change), message)


@pytest.mark.parametrize("bad", ["1", True])
def test_prorate_needs_numbers(bad):
    _refuses(MEASURE_PRORATE, _prorate([bad], [2.5], [4.5]), "needs numbers in tax")


# ---------------------------------------------------------------------------
# pensions.boundary@1: what a declaration may say
# ---------------------------------------------------------------------------

DTYPES = {
    FLAG: "bool",
    RECEIPT_SOURCE: "string",
    TYPE: "string",
    MONTHLY: "int64",
    ANNUAL: "int64",
    AMOUNT_SOURCE: "string",
}
RECEIPT_READS = ("is_chosen", "record", "age")
AMOUNT_READS = ("euros", "us_order", FLAG, RECEIPT_SOURCE, TYPE, "age")


def _receipt_group(name="law", member="in_law", **supplies):
    return {
        "name": name,
        "member_column": member,
        "supplies": supplies or {FLAG: f"{name}_flag"},
    }


def _amount_group(name="law", member="in_law", **supplies):
    cents = {MONTHLY: f"{name}_month", ANNUAL: f"{name}_year"}
    return {"name": name, "member_column": member, "supplies": cents | supplies}


def _boundary(stage, people, *, groups=(), reads=None, owns=None, declare=None):
    """One stage's node over ``people``, a mapping of column to values.

    ``declare`` replaces fields of a good declaration. ``...`` drops one.
    """
    groups = list(groups)
    if stage == "receipt":
        fields = {
            "flag": "is_chosen",
            "record": "record",
            "record_values": ["retirement", "survivor", "no_reason"],
            "age": "age",
            "minimum_age": 60,
        }
        writes, base = [FLAG, RECEIPT_SOURCE, TYPE], RECEIPT_READS
    else:
        fields = {
            "monthly_euros": "euros",
            "order_is_us": "us_order",
            "annual_factor": FACTOR,
        }
        writes, base = [MONTHLY, ANNUAL, AMOUNT_SOURCE], AMOUNT_READS
        if any(TYPE in group["supplies"] for group in groups):
            writes.append(TYPE)
    declaration = {
        "stage": stage,
        **fields,
        "groups": groups,
        "outputs": writes,
        **(declare or {}),
    }
    declaration = {
        name: value for name, value in declaration.items() if value is not ...
    }
    if reads is None:
        reads = list(base)
        for group in groups:
            reads += [group["member_column"], *group["supplies"].values()]
    if owns is None:
        owns = [
            Owned(
                "person",
                name,
                DTYPES[name],
                rewrite=stage == "amount" and name == TYPE,
            )
            for name in writes
        ]
    return _context(
        PENSIONS_BOUNDARY_REF,
        people,
        dict.fromkeys(reads),
        owns,
        {
            "declaration": canonical_text(declaration),
            "declaration_sha256": digest(declaration),
        },
    )


def _receipt_people(**changes):
    """Six people: four with a stand-in pension, two without."""
    return {
        "is_chosen": [True, True, True, True, False, False],
        "record": [
            "retirement",
            "survivor",
            "no_reason",
            "disability",
            "retirement",
            "nothing",
        ],
        "age": [70, 60, 65, 61, 70, 30],
        **changes,
    }


def _amount_people(**changes):
    return {
        FLAG: [True, True, True, False],
        RECEIPT_SOURCE: ["us_record", "belgian_rate_fill", "us_record", "none"],
        TYPE: ["not_known", "not_known", "not_known", "none"],
        "age": [70, 60, 65, 30],
        "euros": [2000.0, 1500.5, 1000.01, 0.0],
        "us_order": [True, False, True, True],
        **changes,
    }


STAGES = {"receipt": _receipt_people, "amount": _amount_people}


@pytest.mark.parametrize(
    ("stage", "change", "message"),
    [
        ("receipt", {"stage": "both"}, "stage must be"),
        ("receipt", {"stage": ...}, "stage must be"),
        ("receipt", {"stage": ["receipt"]}, "stage must be"),
        ("receipt", {"extra": 1}, "declares exactly"),
        ("amount", {"extra": 1}, "declares exactly"),
        # The amount stage's age is not the declaration's to choose.
        ("amount", {"age": "age"}, "declares exactly"),
        ("amount", {"annual_factor": ...}, "declares exactly"),
        ("receipt", {"record_values": ...}, "declares exactly"),
        ("receipt", {"minimum_age": 59}, "minimum_age must be 60"),
        ("receipt", {"minimum_age": 61}, "minimum_age must be 60"),
        ("receipt", {"minimum_age": 60.0}, "minimum_age must be 60"),
        ("receipt", {"minimum_age": "60"}, "minimum_age must be 60"),
        ("receipt", {"record_values": []}, "distinct labels"),
        ("receipt", {"record_values": "retirement"}, "distinct labels"),
        ("receipt", {"record_values": ["survivor"] * 2}, "distinct labels"),
        ("receipt", {"record_values": ["survivor", 1]}, "distinct labels"),
        ("receipt", {"flag": ""}, "flag must name a column"),
        ("receipt", {"record": 1}, "record must name a column"),
        ("receipt", {"age": None}, "age must name a column"),
        ("amount", {"monthly_euros": ""}, "monthly_euros must name a column"),
        ("amount", {"order_is_us": True}, "order_is_us must name a column"),
        ("receipt", {"groups": {}}, "groups must be a list"),
        ("receipt", {"outputs": [RECEIPT_SOURCE, FLAG, TYPE]}, "in this order"),
        ("receipt", {"outputs": [FLAG, RECEIPT_SOURCE]}, "in this order"),
        ("amount", {"outputs": [ANNUAL, MONTHLY, AMOUNT_SOURCE]}, "in this order"),
        # Without a group that supplies it, the type is not this stage's.
        ("amount", {"outputs": [MONTHLY, ANNUAL, AMOUNT_SOURCE, TYPE]}, "this order"),
        *(
            ("amount", {"annual_factor": bad}, "a positive decimal in text")
            for bad in ("1/3", 12.2198, 12, "NaN", "Infinity", "0", "-1.5", "", "x", 0)
            + (" 12.2198 ", "1_2.2", "1.2e1", "+12", "0.0", "12.", "1\n")
        ),
    ],
)
def test_a_malformed_declaration_refuses(stage, change, message):
    _refuses(
        PENSIONS_BOUNDARY, _boundary(stage, STAGES[stage](), declare=change), message
    )


@pytest.mark.parametrize(
    ("stage", "group", "message"),
    [
        ("receipt", _receipt_group(**{TYPE: "t"}), "supplies exactly"),
        ("receipt", _receipt_group(**{FLAG: "f", MONTHLY: "m"}), "supplies exactly"),
        ("receipt", _receipt_group(**{FLAG: "f", RECEIPT_SOURCE: "s"}), "supplies"),
        ("receipt", _receipt_group() | {"supplies": {}}, "supplies exactly"),
        ("receipt", _receipt_group() | {"supplies": [FLAG]}, "supplies exactly"),
        ("amount", _receipt_group(**{MONTHLY: "m"}), "supplies exactly"),
        ("amount", _receipt_group(**{ANNUAL: "y"}), "supplies exactly"),
        ("amount", _receipt_group(**{MONTHLY: "m", TYPE: "t"}), "supplies exactly"),
        ("amount", _amount_group(**{FLAG: "f"}), "supplies exactly"),
        ("amount", _amount_group(**{AMOUNT_SOURCE: "s"}), "supplies exactly"),
        ("receipt", _receipt_group() | {"extra": 1}, "a group declares"),
        ("receipt", {"name": "law", "supplies": {FLAG: "f"}}, "a group declares"),
        ("receipt", "law", "a group declares"),
        ("receipt", _receipt_group() | {"name": ""}, "name must name"),
        ("receipt", _receipt_group() | {"member_column": 1}, "member_column must"),
        ("receipt", _receipt_group(**{FLAG: ""}), "supplies must name"),
        ("receipt", _receipt_group(**{FLAG: "in_law"}), "one column for two things"),
        (
            "amount",
            _amount_group(**{MONTHLY: "cents", ANNUAL: "cents"}),
            "one column for two things",
        ),
    ],
)
def test_a_malformed_group_refuses(stage, group, message):
    context = _boundary(stage, STAGES[stage](), declare={"groups": [group]})
    _refuses(PENSIONS_BOUNDARY, context, message)


def test_two_groups_of_one_name_refuse():
    people = _receipt_people(
        in_law=[False] * 6, also=[False] * 6, law_flag=[False] * 6, f=[False] * 6
    )
    alike = [_receipt_group(), _receipt_group(member="also", **{FLAG: "f"})]
    _refuses(
        PENSIONS_BOUNDARY,
        _boundary("receipt", people, groups=alike),
        "group names must be distinct",
    )
    alike[1]["name"] = "other"
    _run(PENSIONS_BOUNDARY, _boundary("receipt", people, groups=alike))


def _owned(names, **changes):
    return [Owned("person", name, changes.get(name, DTYPES[name])) for name in names]


@pytest.mark.parametrize(
    ("stage", "outputs", "message"),
    [
        ("receipt", _owned([FLAG, RECEIPT_SOURCE]), "must own exactly"),
        ("receipt", _owned([FLAG, TYPE, RECEIPT_SOURCE]), "must own exactly"),
        ("receipt", _owned([FLAG, RECEIPT_SOURCE, TYPE, MONTHLY]), "must own exactly"),
        (
            "receipt",
            _owned([FLAG, RECEIPT_SOURCE, TYPE], **{FLAG: "int64"}),
            f"writes {FLAG} as bool",
        ),
        (
            "receipt",
            _owned([FLAG, RECEIPT_SOURCE, TYPE], **{TYPE: "bool"}),
            f"writes {TYPE} as string",
        ),
        (
            "amount",
            _owned([MONTHLY, ANNUAL, AMOUNT_SOURCE], **{MONTHLY: "float64"}),
            f"writes {MONTHLY} as int64",
        ),
        (
            "amount",
            _owned([MONTHLY, ANNUAL, AMOUNT_SOURCE], **{ANNUAL: "float64"}),
            f"writes {ANNUAL} as int64",
        ),
        (
            "amount",
            [
                *_owned([MONTHLY, ANNUAL, AMOUNT_SOURCE]),
                Owned("person", TYPE, "string", rewrite=True),
            ],
            "must own exactly",
        ),
    ],
)
def test_the_node_owns_the_stages_columns_in_their_dtypes(stage, outputs, message):
    context = _boundary(stage, STAGES[stage](), owns=outputs)
    _refuses(PENSIONS_BOUNDARY, context, message)


def test_the_receipt_stage_refuses_to_rewrite_a_boundary_column():
    owns = _owned([FLAG, RECEIPT_SOURCE, TYPE])
    owns[0] = Owned("person", FLAG, "bool", rewrite=True)
    people = _receipt_people()
    people[FLAG] = people.pop("is_chosen")
    context = _boundary(
        "receipt",
        people,
        owns=owns,
        reads=[FLAG, "record", "age"],
        declare={"flag": FLAG},
    )
    _refuses(PENSIONS_BOUNDARY, context, f"writes {FLAG} as bool, new")


@pytest.mark.parametrize("stage", ["receipt", "amount"])
def test_the_node_reads_exactly_what_it_declares(stage):
    base = {"receipt": RECEIPT_READS, "amount": AMOUNT_READS}[stage]
    people = STAGES[stage]()
    people["other"] = [1.5] * len(people["age"])
    for reads in ([*base, "other"], [name for name in base if name != "age"]):
        _refuses(
            PENSIONS_BOUNDARY, _boundary(stage, people, reads=reads), "reads exactly"
        )


def test_the_boundary_needs_its_declarations_digest():
    context = _boundary("receipt", _receipt_people())
    for change, message in (
        ({"declaration_sha256": "abc"}, "SHA-256"),
        ({"extra": 1}, "unknown parameter"),
    ):
        changed = _context(
            PENSIONS_BOUNDARY_REF,
            _receipt_people(),
            RECEIPT_READS,
            context.node.outputs,
            dict(context.node.params) | change,
        )
        _refuses(PENSIONS_BOUNDARY, changed, message)


# ---------------------------------------------------------------------------
# pensions.boundary@1: the receipt stage
# ---------------------------------------------------------------------------


def test_the_receipt_stage_labels_each_person():
    columns, receipt = _run(PENSIONS_BOUNDARY, _boundary("receipt", _receipt_people()))
    assert columns == {
        FLAG: [True, True, True, True, False, False],
        RECEIPT_SOURCE: [
            "us_record",
            "us_record",
            "us_record",
            "belgian_rate_fill",
            "none",
            "none",
        ],
        TYPE: ["not_known"] * 4 + ["none"] * 2,
    }
    assert receipt == {
        "stage": "receipt",
        "rows": 6,
        "rows_by_source": {"belgian_rate_fill": 1, "none": 2, "us_record": 3},
        "rows_by_type": {"none": 2, "not_known": 4},
    }


def test_a_stand_in_under_60_refuses_and_a_person_without_one_may_be_any_age():
    _refuses(
        PENSIONS_BOUNDARY,
        _boundary("receipt", _receipt_people(age=[59, 60, 65, 59.5, 20, 30])),
        f"found 2 rows under 60 with a stand-in pension in {RECEIPT_SOURCE}",
    )


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("is_chosen", [True, None] * 3, "found 3 missing values in is_chosen"),
        ("is_chosen", [1, 0] * 3, "needs true-or-false values in is_chosen"),
        ("record", ["survivor", None] * 3, "found 3 missing values in record"),
        ("record", [1, 2] * 3, "needs text in record"),
        ("age", [70, math.nan] * 3, "found 3 missing values in age"),
    ],
)
def test_a_receipt_input_that_cannot_be_read_refuses(column, values, message):
    people = _receipt_people(**{column: values})
    _refuses(PENSIONS_BOUNDARY, _boundary("receipt", people), message)


def _law(flag, types=None, *, member=(0, 1, 4, 5)):
    """People 0, 1, 4 and 5 are in a group. Two of them have a stand-in."""
    people = _receipt_people(
        age=[70, 60, 65, 61, 40, 30],
        in_law=[row in member for row in range(6)],
        law_flag=flag,
    )
    supplies = {FLAG: "law_flag"}
    if types is not None:
        people["law_type"] = types
        supplies[TYPE] = "law_type"
    return _boundary("receipt", people, groups=[_receipt_group(**supplies)])


def test_a_group_supplies_the_flag_and_only_to_its_members():
    # Person 1 loses a stand-in, 4 gains a pension at 40, 5 stays without.
    columns, receipt = _run(
        PENSIONS_BOUNDARY, _law([True, False, None, None, True, False])
    )
    assert columns == {
        FLAG: [True, False, True, True, True, False],
        RECEIPT_SOURCE: [
            "computed",
            "none",
            "us_record",
            "belgian_rate_fill",
            "computed",
            "none",
        ],
        TYPE: ["not_known", "none", "not_known", "not_known", "not_known", "none"],
    }
    assert receipt["rows_by_source"] == {
        "belgian_rate_fill": 1,
        "computed": 2,
        "none": 2,
        "us_record": 1,
    }


def test_a_group_may_supply_the_type_and_only_to_its_members():
    columns, receipt = _run(
        PENSIONS_BOUNDARY,
        _law(
            [True, True, None, None, True, False],
            [
                "retirement",
                "retirement_and_survivor",
                None,
                "survivor",
                "survivor",
                "none",
            ],
        ),
    )
    assert columns[TYPE] == [
        "retirement",
        "retirement_and_survivor",
        "not_known",
        "not_known",
        "survivor",
        "none",
    ]
    assert receipt["rows_by_type"] == {
        "none": 1,
        "not_known": 2,
        "retirement": 1,
        "retirement_and_survivor": 1,
        "survivor": 1,
    }


FLAGS = [True, True, None, None, True, False]
TYPES = ["retirement", "survivor", None, None, "not_known", "none"]


@pytest.mark.parametrize(
    ("flag", "types", "message"),
    [
        ([True, None, None, None, None, True], None, "2 missing values in law_flag"),
        ([1, 1, 0, 0, 1, 0], None, "true-or-false values in law_flag"),
        (FLAGS, [None, *TYPES[1:]], "1 missing values in law_type"),
        (FLAGS, ["none", *TYPES[1:]], f"1 rows where {TYPE} disagrees with {FLAG}"),
        (FLAGS, [*TYPES[:5], "survivor"], f"1 rows where {TYPE} disagrees"),
        (FLAGS, ["old_age", *TYPES[1:]], f"1 rows with an unknown label in {TYPE}"),
    ],
)
def test_a_groups_receipt_must_be_whole_and_agree(flag, types, message):
    _refuses(PENSIONS_BOUNDARY, _law(flag, types), message)


def test_a_groups_types_agree_where_the_same_values_pass():
    columns, _ = _run(PENSIONS_BOUNDARY, _law(FLAGS, TYPES))
    assert columns[TYPE][0] == "retirement"


@pytest.mark.parametrize("stage", ["receipt", "amount"])
def test_two_groups_that_share_a_member_refuse(stage):
    make = {"receipt": _receipt_group, "amount": _amount_group}[stage]
    groups = [make(), make("other", "in_other")]
    people = STAGES[stage]()
    rows = len(people["age"])
    for group in groups:
        for column, name in group["supplies"].items():
            people[name] = [True if column == FLAG else 4567] * rows
    people["in_law"] = [row in (0, 1) for row in range(rows)]
    people["in_other"] = [row in (1, 2) for row in range(rows)]
    _refuses(
        PENSIONS_BOUNDARY,
        _boundary(stage, people, groups=groups),
        "found 1 rows that are in two groups",
    )
    people["in_other"] = [row == 2 for row in range(rows)]
    columns, _ = _run(PENSIONS_BOUNDARY, _boundary(stage, people, groups=groups))
    source = {"receipt": RECEIPT_SOURCE, "amount": AMOUNT_SOURCE}[stage]
    assert columns[source][:3] == ["computed"] * 3


@pytest.mark.parametrize("stage", ["receipt", "amount"])
def test_membership_must_be_known_for_everyone(stage):
    make = {"receipt": _receipt_group, "amount": _amount_group}[stage]
    people = STAGES[stage]()
    rows = len(people["age"])
    for name in make()["supplies"].values():
        people[name] = [True] * rows if stage == "receipt" else [4567] * rows
    people["in_law"] = [None, *[False] * (rows - 1)]
    _refuses(
        PENSIONS_BOUNDARY,
        _boundary(stage, people, groups=[make()]),
        "found 1 missing values in in_law",
    )


# ---------------------------------------------------------------------------
# pensions.boundary@1: the amount stage
# ---------------------------------------------------------------------------


def test_the_amount_stage_writes_cents_and_labels_each_person():
    columns, receipt = _run(PENSIONS_BOUNDARY, _boundary("amount", _amount_people()))
    assert columns == {
        MONTHLY: [200000, 150050, 100001, 0],
        # 200000 * 12.2198 = 2443960 exactly, 150050 * 12.2198 = 1833580.99
        # and 100001 * 12.2198 = 1221992.2198.
        ANNUAL: [2443960, 1833581, 1221992, 0],
        AMOUNT_SOURCE: [
            "belgian_bands_us_order",
            "belgian_bands_random_order",
            "belgian_bands_us_order",
            "none",
        ],
    }
    assert receipt == {
        "stage": "amount",
        "rows": 4,
        "rows_by_source": {
            "belgian_bands_random_order": 1,
            "belgian_bands_us_order": 2,
            "none": 1,
        },
        "rows_by_type": {"none": 1, "not_known": 3},
    }


def _cents(euros, factor=FACTOR):
    """Each amount's monthly and annual cents, for people with a pension."""
    rows = len(euros)
    people = {
        FLAG: [True] * rows,
        RECEIPT_SOURCE: ["us_record"] * rows,
        TYPE: ["not_known"] * rows,
        "age": [70] * rows,
        "euros": euros,
        "us_order": [True] * rows,
    }
    columns, _ = _run(
        PENSIONS_BOUNDARY,
        _boundary("amount", people, declare={"annual_factor": factor}),
    )
    return columns[MONTHLY], columns[ANNUAL]


def test_half_a_cent_rounds_to_the_even_cent():
    # In binary these are exactly 12.5, 37.5, 62.5 and 87.5 cents.
    monthly, _ = _cents([0.125, 0.375, 0.625, 0.875])
    assert monthly == [12, 38, 62, 88]


def test_cents_are_exact_where_a_float_product_is_not():
    # The float 1.115 lies just below 1.115, and so do 2.675 and 1.005.
    # Times 100 in floats, the first two round up to a half or past it.
    assert (round(1.115 * 100), round(2.675 * 100)) == (112, 268)
    monthly, _ = _cents([1.115, 2.675, 1.005])
    assert monthly == [111, 267, 100]


def test_the_year_rounds_half_to_even_in_exact_arithmetic():
    # 2500 * 12.2198 = 30549.5 and 7500 * 12.2198 = 91648.5.
    assert _cents([25.0, 75.0])[1] == [30550, 91648]
    # 300 * 1.005 = 301.5 exactly, and a hair less in floats.
    assert round(300 * 1.005) == 301
    assert _cents([3.0], "1.005")[1] == [302]


def test_the_year_comes_from_the_rounded_cents_and_not_from_the_euros():
    # 100012.5 cents a month become 100012, and a year of 1222126.6376.
    # From the euros it would be 1222132.7475, six cents more.
    assert _cents([1000.125]) == ([100012], [1222127])


def test_a_big_stand_in_amount_keeps_every_cent():
    # 2**50 + 0.25 euros is 2**50 * 100 + 25 cents, past a float's integers.
    monthly, annual = _cents([2.0**50 + 0.25], "2")
    assert monthly == [112589990684262425]
    assert annual == [225179981368524850]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"euros": [0.0, 1500.5, 0.0, 0.0]},
            f"found 2 rows where {FLAG} disagrees with {MONTHLY}",
        ),
        # Under half a cent there is no monthly amount.
        (
            {"euros": [0.004, 1500.5, 1000.01, 0.0]},
            f"found 1 rows where {FLAG} disagrees with {MONTHLY}",
        ),
        (
            {"euros": [2000.0, 1500.5, 1000.01, 777.25]},
            "found 1 rows with an amount in euros and no pension",
        ),
        (
            {"euros": [2000.0, 1500.5, 1000.01, 0.004]},
            "found 1 rows with an amount in euros and no pension",
        ),
        (
            {RECEIPT_SOURCE: ["none", "belgian_rate_fill", "none", "none"]},
            f"found 2 rows where {RECEIPT_SOURCE} disagrees with {FLAG}",
        ),
        (
            {RECEIPT_SOURCE: ["us_record"] * 4},
            f"found 1 rows where {RECEIPT_SOURCE} disagrees with {FLAG}",
        ),
        (
            {RECEIPT_SOURCE: ["survey", "us_record", "us_record", "none"]},
            f"found 1 rows with an unknown label in {RECEIPT_SOURCE}",
        ),
        (
            {TYPE: ["none", "not_known", "not_known", "none"]},
            f"found 1 rows where {TYPE} disagrees with {FLAG}",
        ),
        (
            {TYPE: ["not_known"] * 4},
            f"found 1 rows where {TYPE} disagrees with {FLAG}",
        ),
        (
            {TYPE: ["old_age", "not_known", "not_known", "none"]},
            f"found 1 rows with an unknown label in {TYPE}",
        ),
        (
            # One amount is in the US order, the other in a random one.
            {"age": [59, 59.5, 65, 30]},
            f"found 2 rows under 60 with a stand-in amount in {AMOUNT_SOURCE}",
        ),
        (
            {RECEIPT_SOURCE: ["computed", "computed", "us_record", "none"]},
            f"found 2 rows where {RECEIPT_SOURCE} is computed and the amount is a "
            "stand-in",
        ),
        (
            {"euros": [2000.0, math.nan, 1000.01, 0.0]},
            "found 1 missing values in euros",
        ),
        (
            {"euros": [2000.0, math.inf, 1000.01, 0.0]},
            "found 1 non-finite values in euros",
        ),
        (
            {"euros": [2000.0, 1500.5, 1000.01, -3.5]},
            "found 1 negative values in euros",
        ),
        (
            {"us_order": [True, None, True, True]},
            "found 1 missing values in us_order",
        ),
        ({FLAG: [True, True, None, False]}, f"found 1 missing values in {FLAG}"),
        ({"age": [70, 60, math.nan, 30]}, "found 1 missing values in age"),
    ],
)
def test_each_amount_stop_broken_one_at_a_time(changes, message):
    _refuses(PENSIONS_BOUNDARY, _boundary("amount", _amount_people(**changes)), message)


def test_a_year_that_rounds_to_nothing_refuses():
    """A factor so small that 200000 cents a month make under half a cent."""
    _refuses(
        PENSIONS_BOUNDARY,
        _boundary("amount", _amount_people(), declare={"annual_factor": "0.000001"}),
        f"found 3 rows where only one of {MONTHLY} and {ANNUAL} is above zero",
    )


BIG = 2**53 + 1


def _mixed(types=None, **changes):
    """Persons 0, 3 and 4 are in a group. Persons 1 and 2 have a stand-in amount.

    Person 0 has a stand-in receipt, which a computed amount may follow.
    Person 4 is under 60, and the receipt is computed too.
    Person 3 has a stand-in amount left over, which the group replaces by 0.
    """
    people = {
        FLAG: [True, True, True, False, True],
        RECEIPT_SOURCE: [
            "us_record",
            "belgian_rate_fill",
            "us_record",
            "none",
            "computed",
        ],
        TYPE: ["not_known", "not_known", "not_known", "none", "not_known"],
        "age": [70, 60, 65, 30, 45],
        "euros": [2000.0, 1500.5, 1000.125, 640.25, 0.0],
        "us_order": [True, False, True, True, False],
        "in_law": [True, False, False, True, True],
        "law_month": [BIG, 31, 32, 0, 98765],
        # No multiple of the month: a computed year stands on its own.
        "law_year": [BIG + 2, 33, 34, 0, 1111111],
        **changes,
    }
    supplies = {}
    if types is not None:
        people["law_type"] = types
        supplies[TYPE] = "law_type"
    return _boundary("amount", people, groups=[_amount_group(**supplies)])


def test_a_computed_amount_does_not_excuse_a_stand_in_receipt_under_60():
    _refuses(
        PENSIONS_BOUNDARY,
        _mixed(age=[59, 60, 65, 30, 45]),
        f"found 1 rows under 60 with a stand-in pension in {RECEIPT_SOURCE}",
    )


def test_an_amount_too_large_for_cents_is_named_by_column():
    _refuses(
        PENSIONS_BOUNDARY,
        _boundary("amount", _amount_people(euros=[1e18, 1500.5, 1000.01, 0.0])),
        "found 1 rows too large for cents in euros",
    )


def test_computed_people_get_their_cents_and_the_others_keep_theirs():
    columns, receipt = _run(PENSIONS_BOUNDARY, _mixed())
    assert columns == {
        # 9007199254740993 and 9007199254740995 are not floats.
        MONTHLY: [9007199254740993, 150050, 100012, 0, 98765],
        ANNUAL: [9007199254740995, 1833581, 1222127, 0, 1111111],
        AMOUNT_SOURCE: [
            "computed",
            "belgian_bands_random_order",
            "belgian_bands_us_order",
            "none",
            "computed",
        ],
    }
    assert receipt["rows_by_source"] == {
        "belgian_bands_random_order": 1,
        "belgian_bands_us_order": 1,
        "computed": 2,
        "none": 1,
    }


def test_a_group_changes_nothing_for_the_people_outside_it():
    with_group, _ = _run(PENSIONS_BOUNDARY, _mixed())
    people = _mixed().tables["person"].iloc[[1, 2]]
    alone = {name: people[name].tolist() for name in AMOUNT_READS}
    without, _ = _run(PENSIONS_BOUNDARY, _boundary("amount", alone))
    for name, values in without.items():
        assert with_group[name][1:3] == values


def test_a_group_may_change_the_type_in_the_amount_stage():
    types = ["survivor", "retirement", None, "none", "retirement_and_survivor"]
    columns, receipt = _run(PENSIONS_BOUNDARY, _mixed(types))
    assert columns[TYPE] == [
        "survivor",
        "not_known",
        "not_known",
        "none",
        "retirement_and_survivor",
    ]
    assert columns[MONTHLY] == [BIG, 150050, 100012, 0, 98765]
    assert receipt["rows_by_type"] == {
        "none": 1,
        "not_known": 2,
        "retirement_and_survivor": 1,
        "survivor": 1,
    }


def test_the_type_is_rewritten_exactly_when_a_group_supplies_it():
    people = _amount_people(
        in_law=[True, False, False, False],
        law_month=[1234] * 4,
        law_year=[5678] * 4,
        law_type=["survivor"] * 4,
    )
    plain = _owned([MONTHLY, ANNUAL, AMOUNT_SOURCE])
    rewritten = [*plain, Owned("person", TYPE, "string", rewrite=True)]
    silent, typed = _amount_group(), _amount_group(**{TYPE: "law_type"})
    _run(PENSIONS_BOUNDARY, _boundary("amount", people, groups=[silent], owns=plain))
    _run(
        PENSIONS_BOUNDARY,
        _boundary("amount", people, groups=[typed], owns=rewritten),
    )
    for group, outputs in ((silent, rewritten), (typed, plain)):
        _refuses(
            PENSIONS_BOUNDARY,
            _boundary("amount", people, groups=[group], owns=outputs),
            "must own exactly",
        )


def _with(values, row, value):
    return [value if place == row else old for place, old in enumerate(values)]


MONTH, YEAR = [5000, 31, 32, 0, 98765], [60001, 33, 34, 0, 1111111]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"law_month": _with(MONTH, 0, None)}, "1 members with no value in law_month"),
        ({"law_year": _with(YEAR, 4, None)}, "1 members with no value in law_year"),
        ({"law_month": _with(MONTH, 0, 5000.5)}, "1 values in law_month that are not"),
        ({"law_year": _with(YEAR, 0, -60001)}, "1 values in law_year that are not"),
        ({"law_year": _with(YEAR, 0, math.inf)}, "1 values in law_year that are not"),
        ({"law_month": ["5000"] * 5}, "needs numbers in law_month"),
        ({"law_month": [True] * 5}, "needs numbers in law_month"),
        ({"law_month": _with(MONTH, 0, 0)}, f"1 rows where {FLAG} disagrees"),
        ({"law_month": _with(MONTH, 3, 5000)}, f"1 rows where {FLAG} disagrees"),
        ({"law_year": _with(YEAR, 0, 0)}, "1 rows where only one of"),
        ({"law_year": _with(YEAR, 3, 60001)}, "1 rows where only one of"),
        # Person 1 is outside the group, so only a stand-in follows.
        (
            {
                RECEIPT_SOURCE: [
                    "us_record",
                    "computed",
                    "us_record",
                    "none",
                    "computed",
                ]
            },
            f"1 rows where {RECEIPT_SOURCE} is computed and the amount is a stand-in",
        ),
        (
            {"types": ["none", None, None, "none", "survivor"]},
            f"1 rows where {TYPE} disagrees",
        ),
        (
            {"types": ["survivor", None, None, "survivor", "survivor"]},
            f"1 rows where {TYPE} disagrees",
        ),
        (
            {"types": [None, None, None, "none", "survivor"]},
            "1 missing values in law_type",
        ),
    ],
)
def test_a_groups_amounts_must_be_whole_and_agree(changes, message):
    changes = {"law_month": MONTH, "law_year": YEAR} | changes
    _refuses(PENSIONS_BOUNDARY, _mixed(**changes), message)


def test_a_missing_supplied_value_outside_the_group_is_no_matter():
    columns, _ = _run(
        PENSIONS_BOUNDARY,
        _mixed(law_month=_with(MONTH, 1, None), law_year=_with(YEAR, 2, None)),
    )
    assert columns[MONTHLY] == [5000, 150050, 100012, 0, 98765]
    assert columns[ANNUAL] == [60001, 1833581, 1222127, 0, 1111111]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "kernel", "seed_source"),
    [
        ("takeup.draw@1", TAKEUP_DRAW, SeedSource.KEYED),
        ("measure.prorate@1", MEASURE_PRORATE, SeedSource.NONE),
        ("pensions.boundary@1", PENSIONS_BOUNDARY, SeedSource.NONE),
    ],
)
def test_each_kernel_is_registered_and_allowed_in_a_skeleton(ref, kernel, seed_source):
    registry = register_transport_population_kernels(KernelRegistry())
    assert registry.get(ref) is kernel
    assert ref in compose.SKELETON_KERNELS
    assert kernel.capabilities.seed_source is seed_source
