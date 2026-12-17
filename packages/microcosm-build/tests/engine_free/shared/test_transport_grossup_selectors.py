"""[BE] The skeleton admits only the settled two-key binding selector."""

from types import SimpleNamespace

import pytest

from microcosm.build.transport import entitlement
from microcosm.build.transport.compose import SKELETON_KERNELS, _param

ROW = {"id": "tax", "period": "test-period"}
REFS = {"tax": "prepared-tax"}


def _spec(rows=(ROW,)):
    return {"resources": {"axiom_rules_bindings": {"bindings": list(rows)}}}


def _outcome(select, *args):
    try:
        return select(*args)
    except (KeyError, ValueError) as error:
        return type(error)


@pytest.mark.parametrize(
    "field,expected", [("engine_ref", "prepared-tax"), ("period", "test-period")]
)
def test_binding_selector_resolves_only_the_selected_field(field, expected):
    assert (
        _param(_spec(), {"binding": "tax", "field": field}, {"tax": "prepared-tax"})
        == expected
    )


@pytest.mark.parametrize(
    "selection",
    [
        {"binding": "tax", "field": "engine_ref", "extra": 1},
        {"binding": "tax"},
        {"binding": 1, "field": "engine_ref"},
        {"binding": [], "field": "engine_ref"},
        {"binding": "", "field": "engine_ref"},
        {"binding": " ", "field": "engine_ref"},
        {"binding": "tax", "field": 1},
        {"binding": "tax", "field": []},
        {"binding": "tax", "field": "variables"},
    ],
)
def test_binding_selector_refuses_every_unsettled_shape(selection):
    with pytest.raises(ValueError, match="binding selection"):
        _param(_spec(), selection, {"tax": "prepared-tax"})


@pytest.mark.parametrize("refs", [None, {}, {"other": "prepared-tax"}])
def test_binding_selector_requires_the_declared_prepared_reference(refs):
    with pytest.raises(ValueError, match="needs one prepared reference"):
        _param(_spec(), {"binding": "tax", "field": "engine_ref"}, refs)


@pytest.mark.parametrize(
    "selection,rows,refs,expected",
    [
        ({"binding": "tax", "field": "engine_ref"}, (ROW,), REFS, "prepared-tax"),
        ({"binding": "tax", "field": "period"}, (ROW,), REFS, "test-period"),
        ({"binding": "tax", "field": "variables"}, (ROW,), REFS, ValueError),
        ({"binding": "tax", "field": "engine_ref", "x": 1}, (ROW,), REFS, ValueError),
        ({"binding": "tax"}, (ROW,), REFS, ValueError),
        ({"binding": "other", "field": "engine_ref"}, (ROW,), REFS, ValueError),
        ({"binding": "tax", "field": "engine_ref"}, (ROW,), {}, ValueError),
        ({"binding": "tax", "field": "engine_ref"}, (ROW, ROW), REFS, ValueError),
        ({"binding": "tax", "field": "period"}, ({"id": "tax"},), REFS, KeyError),
    ],
)
def test_skeleton_selector_matches_the_entitlement_selector(
    selection, rows, refs, expected
):
    skeleton = _outcome(_param, _spec(rows), selection, refs)
    extension = _outcome(
        entitlement._binding,
        _spec(rows),
        SimpleNamespace(engine_refs=refs),
        selection,
    )
    assert skeleton == extension == expected


@pytest.mark.parametrize("binding", [" ", 5], ids=["blank", "non_text"])
def test_only_the_skeleton_selector_needs_a_text_binding_id(binding):
    """The text rule is the one intended difference between the two selectors."""
    selection = {"binding": binding, "field": "engine_ref"}
    rows = ({"id": binding, "period": "test-period"},)
    refs = {binding: "prepared-binding"}
    with pytest.raises(ValueError, match="binding selection"):
        _param(_spec(rows), selection, refs)
    assert (
        entitlement._binding(_spec(rows), SimpleNamespace(engine_refs=refs), selection)
        == "prepared-binding"
    )


def test_only_the_new_nonstructural_kernels_enter_the_skeleton():
    assert {
        "simulate.solve_zero@1",
        "money.minor_units@1",
        "money.annual_transfers@1",
    } <= SKELETON_KERNELS
    assert "simulate.counterfactual@1" not in SKELETON_KERNELS
