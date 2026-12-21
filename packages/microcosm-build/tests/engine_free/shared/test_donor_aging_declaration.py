"""The shared reader of declared donor-aging plans (invented donors only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.donor_aging import (
    DONOR_AGING_ATTR,
    LEG_SIGNED,
    POSITIVE_PART_OF_SUM,
    AnchorLeg,
    ComponentFollowRule,
    DonorAgingError,
    FollowRule,
    IndexLeg,
    RatioFollowRule,
    age_donor,
)
from microcosm.build.donor_aging_declaration import (
    HELPER_PREFIX,
    declaration_problems,
    drop_helper_columns,
    helper_column,
    read_donor_aging_plan,
)

_KINDS = ("structural", "held")
_FACTORS = {"house": 1.5, "money": 2.0}


def _declaration() -> dict:
    return {
        "groups": [
            {
                "name": "house",
                "members": ["home", "remainder"],
                "legs": [{"leg": "signed", "basis": "invented", "index": "house"}],
            },
            {
                "name": "money",
                "members": ["land", "cash"],
                "legs": [{"leg": "signed", "basis": "invented", "index": "money"}],
            },
        ],
        "helpers": ["home", "land", "remainder"],
        "term_sets": {"cash_terms": [{"bases": ["cash"], "flag": "has_cash"}]},
        "follows": [
            {
                "column": "property",
                "rule": "components",
                "components": [
                    ["home", "home"],
                    ["land", "land"],
                    ["remainder", "remainder"],
                ],
                "note": "the sum of its parts",
            },
            {"column": "cash_copy", "rule": "follow", "base": "cash"},
            {
                "column": "cash_share",
                "rule": "positive_part_ratio",
                "terms": "cash_terms",
                "positive_part": POSITIVE_PART_OF_SUM,
            },
        ],
        "unaged": {
            "rooms": {"kind": "structural", "reason": "a count"},
            "has_cash": {"kind": "structural", "reason": "a flag"},
        },
    }


def _resolve(group: str, leg: dict) -> IndexLeg:
    return IndexLeg(leg["leg"], _FACTORS[leg["index"]], {"group": group})


def test_reads_groups_follows_and_unaged_into_kernel_types() -> None:
    seen: list[str] = []

    def resolve(group: str, leg: dict) -> IndexLeg:
        seen.append(group)
        return _resolve(group, leg)

    plan = read_donor_aging_plan(
        _declaration(),
        plan_id="invented",
        to_period=2024,
        resolve_leg=resolve,
        unaged_kinds=_KINDS,
    )

    assert seen == ["house", "money"]
    assert [group.name for group in plan.groups] == ["house", "money"]
    assert plan.groups[0].legs == (IndexLeg(LEG_SIGNED, 1.5, {"group": "house"}),)
    components, follow, ratio = plan.follows
    assert components == ComponentFollowRule(
        "property",
        (
            (f"{HELPER_PREFIX}home", "home"),
            (f"{HELPER_PREFIX}land", "land"),
            (f"{HELPER_PREFIX}remainder", "remainder"),
        ),
        "the sum of its parts",
    )
    assert follow == FollowRule("cash_copy", "cash", "")
    assert isinstance(ratio, RatioFollowRule)
    # A flag the plan leaves unaged is an output the rule reads, not a helper.
    assert ratio.terms[0].flag == "has_cash"
    assert plan.unaged == {
        "rooms": "structural: a count",
        "has_cash": "structural: a flag",
    }
    assert plan.to_period == 2024


def test_a_declared_plan_ages_parts_and_their_total_together() -> None:
    plan = read_donor_aging_plan(
        _declaration(),
        plan_id="invented",
        to_period=2024,
        resolve_leg=_resolve,
        unaged_kinds=_KINDS,
    )
    donor = pd.DataFrame(
        {
            "home": [100.0, 0.0, 50.0],
            "land": [10.0, 20.0, 0.0],
            "remainder": [5.0, 0.0, -1.0],
            "cash": [1.0, 0.0, 3.0],
            "cash_copy": [1.0, 0.0, 3.0],
            "cash_share": [0.5, 0.0, 0.25],
            "rooms": [3, 2, 4],
            "has_cash": [True, False, True],
        }
    )
    donor["property"] = donor["home"] + donor["land"] + donor["remainder"]
    for name in ("home", "land", "remainder"):
        donor[helper_column(name)] = donor[name]
    outputs = [column for column in donor if not column.startswith(HELPER_PREFIX)]

    aged, receipt = age_donor(donor, weights=np.ones(3), plan=plan, columns=outputs)

    np.testing.assert_allclose(aged["home"], donor["home"] * 1.5)
    np.testing.assert_allclose(aged["land"], donor["land"] * 2.0)
    np.testing.assert_allclose(
        aged["property"], aged["home"] + aged["land"] + aged["remainder"]
    )
    assert aged["rooms"].tolist() == [3, 2, 4]
    assert receipt["plan"] == "invented"
    cleaned = drop_helper_columns(aged)
    assert not any(column.startswith(HELPER_PREFIX) for column in cleaned)
    assert cleaned.attrs[DONOR_AGING_ATTR] == "invented"


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (lambda d: d["groups"][0]["legs"][0].update(leg="both"), "names none of"),
        (lambda d: d["groups"].append(dict(d["groups"][0])), "more than once"),
        (lambda d: d["groups"][1].update(members=[]), "member columns"),
        (lambda d: d["unaged"]["rooms"].update(reason=" "), "needs a reason"),
        (lambda d: d["unaged"]["rooms"].update(kind="other"), "has kind 'other'"),
        (lambda d: d["helpers"].remove("land"), "declared helper"),
        (lambda d: d["follows"][2].update(terms="missing"), "unknown term set"),
        (lambda d: d["follows"][1].pop("base"), "needs a base"),
        (lambda d: d["follows"][0].update(rule="sum"), "has rule 'sum'"),
    ],
)
def test_malformed_declarations_are_refused_with_their_problem(
    edit, problem: str
) -> None:
    declaration = _declaration()
    edit(declaration)

    assert any(
        problem in item
        for item in declaration_problems(declaration, unaged_kinds=_KINDS)
    )
    with pytest.raises(DonorAgingError, match="malformed"):
        read_donor_aging_plan(
            declaration,
            plan_id="invented",
            to_period=2024,
            resolve_leg=_resolve,
            unaged_kinds=_KINDS,
        )


def test_a_leg_resolved_to_another_sign_or_type_is_refused() -> None:
    with pytest.raises(DonorAgingError, match="declared a signed leg"):
        read_donor_aging_plan(
            _declaration(),
            plan_id="invented",
            to_period=2024,
            resolve_leg=lambda group, leg: IndexLeg("pos", 1.0),
            unaged_kinds=_KINDS,
        )
    with pytest.raises(DonorAgingError, match="resolved a leg to float"):
        read_donor_aging_plan(
            _declaration(),
            plan_id="invented",
            to_period=2024,
            resolve_leg=lambda group, leg: 1.0,
            unaged_kinds=_KINDS,
        )
    plan = read_donor_aging_plan(
        _declaration(),
        plan_id="invented",
        to_period=2024,
        resolve_leg=lambda group, leg: AnchorLeg(leg["leg"], 10.0),
        unaged_kinds=_KINDS,
    )
    assert all(isinstance(group.legs[0], AnchorLeg) for group in plan.groups)


def test_drop_helper_columns_returns_a_frame_without_helpers_unchanged() -> None:
    frame = pd.DataFrame({"a": [1.0]})
    assert drop_helper_columns(frame) is frame
