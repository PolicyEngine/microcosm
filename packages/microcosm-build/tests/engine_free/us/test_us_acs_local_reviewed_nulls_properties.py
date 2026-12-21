"""For every frame and register, the reviewed-null fill never defaults the role.

Each test draws a null pattern over ``is_spm_independent_minor_role`` and an
ordinary input, and a register over both, and checks the complete outcome
against an oracle:

- an empty register is refused outright;
- a register naming the role, or any null role, raises
  ``DeclaredSourceInputNullError`` and leaves every role value as it was;
- otherwise an unregistered null ordinary input raises the plain
  ``UnregisteredNullError``;
- otherwise the fill succeeds, fills only the ordinary input, and never
  touches the role.

A second test splits each drawn frame into batches, counts the nulls batch by
batch, decides the fills once and fills each batch: it ends as the fill of
the whole frame does, refusals and manifest included.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE  # noqa: E402
from test_support.microcosm_build.us_acs_local_reviewed_nulls import (  # noqa: E402
    RENT,
    FakeEngine,
    FakeSystem,
    load_tool_module,
    reviewed_null_frame,
    write_summary,
)

_MODULE = load_tool_module()


@st.composite
def _cases(draw):
    n = draw(st.integers(min_value=1, max_value=6))
    role = draw(st.lists(st.sampled_from([True, False, None]), min_size=n, max_size=n))
    rent = draw(st.lists(st.sampled_from([0.0, 150.0, np.nan]), min_size=n, max_size=n))
    spines = draw(
        st.lists(st.sampled_from(["asec_puf", "acs_2024_1yr"]), min_size=n, max_size=n)
    )
    register = draw(
        st.dictionaries(
            st.sampled_from([RENT, NATIVE_SPM_ROLE, "age"]), st.integers(0, 6)
        )
    )
    declares = draw(st.sampled_from([None, frozenset({NATIVE_SPM_ROLE})]))
    return role, rent, spines, register, declares


@settings(max_examples=200, deadline=None)
@given(case=_cases())
def test_the_role_is_never_default_filled(case, tmp_path_factory) -> None:
    role, rent, spines, register, declares = case
    frame = reviewed_null_frame(role=role, rent=rent, spines=spines)
    summary = write_summary(tmp_path_factory.mktemp("summary") / "s.json", register)
    role_is_null = any(value is None for value in role)
    rent_is_null = any(np.isnan(value) for value in rent)

    def fill():
        return _MODULE.fill_reviewed_nulls(
            frame, summary, engine=FakeEngine(declares=declares), system=FakeSystem()
        )

    if not register:
        with pytest.raises(ValueError, match="carries no reviewed_engine_input_nulls"):
            fill()
    elif NATIVE_SPM_ROLE in register or role_is_null:
        with pytest.raises(_MODULE.DeclaredSourceInputNullError):
            fill()
    elif rent_is_null and RENT not in register:
        with pytest.raises(_MODULE.UnregisteredNullError) as exc:
            fill()
        assert not isinstance(exc.value, _MODULE.DeclaredSourceInputNullError)
    else:
        frame, fills, _ = fill()
        assert {item["column"] for item in fills} <= {RENT}
        assert not frame.person[RENT].isna().any()
    assert frame.person[NATIVE_SPM_ROLE].tolist() == role


class _IntegerAgeSystem:
    """``FakeSystem`` with an integer ``age``, which can't hold an infinite
    value, so that filling the column can fail."""

    variables = {
        **FakeSystem.variables,
        "age": SimpleNamespace(default_value=40, value_type=int),
    }


@st.composite
def _batched_cases(draw):
    role, rent, spines, register, declares = draw(_cases())
    if draw(st.booleans()):
        # Most drawn cases stop at the role or at an empty register; half are
        # made to reach the fill: a complete role that no register names.
        role = [True if value is None else value for value in role]
        register = {
            column: rows
            for column, rows in register.items()
            if column != NATIVE_SPM_ROLE
        } or {RENT: draw(st.integers(0, 6))}
        declares = None
    n = len(role)
    age = draw(
        st.lists(st.sampled_from([30.0, np.nan, np.inf]), min_size=n, max_size=n)
    )
    batch = draw(st.lists(st.integers(0, 2), min_size=n, max_size=n))
    return (role, rent, spines, register, declares), age, np.asarray(batch)


@settings(max_examples=200, deadline=None)
@given(batched_case=_batched_cases())
def test_batches_end_as_the_fill_of_the_whole_frame(
    batched_case, tmp_path_factory
) -> None:
    (role, rent, spines, register, declares), age, batch = batched_case
    whole = reviewed_null_frame(role=role, rent=rent, spines=spines).with_columns(
        "person", age=age
    )
    selections = [batch == number for number in np.unique(batch)]
    batches = [whole.select(selected) for selected in selections]
    folder = tmp_path_factory.mktemp("batches")
    summary = write_summary(folder / "s.json", register)
    engine = {"engine": FakeEngine(declares=declares), "system": _IntegerAgeSystem()}

    def fill_batches():
        rules = _MODULE.read_reviewed_null_rules(summary, **engine)
        counts = [
            _MODULE.count_reviewed_nulls(
                entity,
                frame.table(entity),
                _MODULE.reviewed_null_origin_tags(entity, frame.table(entity)),
                rules,
            )
            for frame in batches
            for entity in frame.entities
        ]
        decision = _MODULE.decide_reviewed_fills(
            counts, rules, manifest_path=folder / "batches.json"
        )
        filled_batches = []
        for frame in batches:
            tables = {entity: frame.table(entity) for entity in frame.entities}
            for entity, table in tables.items():
                _MODULE.apply_reviewed_fills(table, decision.fills_of(entity))
            filled_batches.append(frame.replace_tables(**tables))
        return filled_batches, decision.entries, decision.drift_warnings

    def outcome(fill):
        """The refusal (``None`` for none) and the result."""

        try:
            return None, fill()
        except ValueError as error:  # every refusal these frames can meet
            return (type(error), str(error)), None

    in_batches, batches_result = outcome(fill_batches)
    in_one_frame, whole_result = outcome(
        lambda: _MODULE.fill_reviewed_nulls(
            whole, summary, folder / "whole.json", **engine
        )
    )

    assert in_batches == in_one_frame
    filled_batches, filled_whole = batches, whole
    if whole_result is not None:
        filled_batches, *batch_records = batches_result
        filled_whole, *whole_records = whole_result
        assert batch_records == whole_records
    assert (folder / "batches.json").exists() == (folder / "whole.json").exists()
    if (folder / "whole.json").exists():
        assert (folder / "batches.json").read_bytes() == (
            folder / "whole.json"
        ).read_bytes()
    for frame, selected in zip(filled_batches, selections, strict=True):
        expected = filled_whole.select(selected)
        for entity in whole.entities:
            pd.testing.assert_frame_equal(
                frame.table(entity), expected.table(entity), check_exact=True
            )
