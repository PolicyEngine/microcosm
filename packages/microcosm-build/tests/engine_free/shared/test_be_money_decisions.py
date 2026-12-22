"""Belgium's money choices against their decision records.

``tests/fixtures/be_money_decisions.json`` is kept by hand. The generator
neither reads nor writes it, so a change to a money file fails here until
someone records the decision behind it.
"""

from __future__ import annotations

import copy
import json
from decimal import Decimal

import pytest

from microcosm.build.money_normalization import (
    normalized_column_families,
    validate_money_normalization,
)
from test_support.paths import paths_for

_BUILD = paths_for("microcosm-build").package
_SPEC = _BUILD / "src/microcosm/build/be"
_RECORDS = _BUILD / "tests/fixtures/be_money_decisions.json"
_MAIN = "money_normalization"
_HELD = "money_normalization_hold_fixed"
_SESSION = "session_decision_2026-12-22"
_REVIEW = "1153b6ca0abf5404c187bed2d49ac7ca39295386b71af162d5d46a7bddbd10ea"
# The rows of a money file that hold a choice, below the top level.
_ROSTERS = ("quantile_mapped", "pending")


def _load(name):
    return json.loads((_SPEC / f"{name}.json").read_text())


def _records():
    return json.loads(_RECORDS.read_text())


def _entries(money):
    return {
        ("rate",),
        ("donor_money_period",),
        *(("index_family_factors", family) for family in money["index_family_factors"]),
        *(
            (roster, entity, column)
            for roster in _ROSTERS
            for entity, columns in money[roster].items()
            for column in columns
        ),
    }


def _at(document, path):
    for key in path:
        document = document[key]
    return document


def record_problems(money, aging, records):
    """Every way a money file and its decision records disagree."""
    problems = []
    listed = [tuple(row["entry"]) for row in records["entries"]]
    if len(listed) != len(set(listed)):
        problems.append("listed twice")
    for path in sorted(_entries(money) ^ set(listed)):
        problems.append(f"{'.'.join(path)}: entry and record don't match")
    declaration = validate_money_normalization(copy.deepcopy(money))
    families = {}
    for (entity, column), family in normalized_column_families(declaration).items():
        families.setdefault(family, set()).add(f"{entity}.{column}")
    factors = {row["declaration"]["id"]: row for row in aging["factors"]}
    year = records["policy_year"]
    for row in records["entries"]:
        path = tuple(row["entry"])
        if path not in _entries(money):
            continue
        name, entry = ".".join(path), _at(money, path)
        for field in ("choices", "scope", "gap", "review_verdict"):
            if not row.get(field):
                problems.append(f"{name}: no {field}")
        if path == ("rate",):
            if row["facts"] != [entry["selector"]["aggregate_fact_key"]]:
                problems.append(f"{name}: another fact")
            continue
        if path[0] in _ROSTERS:
            opened = row.get("open_with")
            label = f"pending_{opened['card']}" if opened else _SESSION
            if not entry["reason"].startswith(f"{label}, choice "):
                problems.append(f"{name}: wrong label")
            continue
        if path[0] != "index_family_factors":
            continue
        if set(row["columns"]) != families.get(path[1], set()):
            problems.append(f"{name}: other columns")
        text = entry.get("disclosure", entry.get("reason"))
        if not text.startswith(f"{_SESSION}, choice "):
            problems.append(f"{name}: wrong label")
        factor = row["factor"]
        if (None if factor is None else factor["factor_id"]) != entry.get("factor_id"):
            problems.append(f"{name}: another factor")
        elif factor is not None:
            bound = factors[factor["factor_id"]]
            slots = [
                *bound["declaration"]["source_schedule"],
                *bound["declaration"]["target_schedule"],
            ]
            ratio = bound["operational_factor"]
            if factor["facts"] != [
                slot["selector"]["aggregate_fact_key"] for slot in slots
            ]:
                problems.append(f"{name}: other source facts")
            if Decimal(factor["ratio"]) * ratio["denominator"] != ratio["numerator"]:
                problems.append(f"{name}: another ratio")
            ends = slots[-1]["validation"]["period_coverage"]["end_date"]
            if factor["to"] != year or ends != f"{year}-12-31":
                problems.append(f"{name}: factor ends outside {year}")
    return problems


def test_every_money_choice_has_its_decision_record():
    records = _records()
    assert record_problems(_load(_MAIN), _load("reference_aging"), records) == []
    assert records["decided_by"] == "Belgium session"
    assert records["review"]["sha256"] == _REVIEW
    # Max decides these two, and has decided neither.
    opened = [
        row["open_with"]
        for row in [*records["entries"], *records["left_out"]]
        if "open_with" in row
    ]
    assert opened == [
        {"card": "d4552", "who": "Max"},
        {"card": "d4553", "who": "Max"},
    ]
    validity = records["factor_validity"]
    (factor,) = [
        row["declaration"]
        for row in _load("reference_aging")["factors"]
        if row["declaration"]["id"] == validity["factor_id"]
    ]
    for field in ("declared_on", "valid_until"):
        assert factor["validity"][field] == validity[field]
    # Choice 11 covers only the two RSZ factors, so this end date has its own decision.
    assert validity["valid_until"] == "2027-06-30"
    assert validity["valid_until_decision"] == {
        "decided_by": "Belgium session",
        "decided_on": "2026-12-22",
    }
    assert "valid_until_note" not in validity


def _drop_record(money, aging, records):
    records["entries"].pop(0)


def _age_rent(money, aging, records):
    money["index_family_factors"]["rents"] = copy.deepcopy(
        money["index_family_factors"]["pensions"]
    )


def _hold_profits(money, aging, records):
    money["index_family_factors"]["mixed_income"] = {
        "identity": True,
        "reason": f"{_SESSION}, choice 20: held",
    }


def _factor_to_2026(money, aging, records):
    slot = aging["factors"][-1]["declaration"]["target_schedule"][-1]
    slot["validation"]["period_coverage"]["end_date"] = "2026-12-31"


def _other_fact(money, aging, records):
    slot = aging["factors"][-1]["declaration"]["source_schedule"][0]
    slot["selector"]["aggregate_fact_key"] = "ledger.aggregate_fact.v2:" + "0" * 24


def _pay_decided(money, aging, records):
    pay = money["quantile_mapped"]["person"]["employment_income"]
    pay["reason"] = pay["reason"].replace("pending_d4552", _SESSION)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            _drop_record,
            "index_family_factors.mixed_income: entry and record don't match",
        ),
        (_age_rent, "index_family_factors.rents: another factor"),
        (_hold_profits, "index_family_factors.mixed_income: another factor"),
        (
            _factor_to_2026,
            "index_family_factors.mixed_income: factor ends outside 2025",
        ),
        (_other_fact, "index_family_factors.mixed_income: other source facts"),
        (_pay_decided, "quantile_mapped.person.employment_income: wrong label"),
    ],
)
def test_a_changed_choice_is_caught(change, problem):
    parts = _load(_MAIN), _load("reference_aging"), _records()
    change(*parts)
    assert problem in record_problems(*parts)


def test_the_no_ageing_file_differs_only_in_ageing():
    main, held = _load(_MAIN), _load(_HELD)
    validate_money_normalization(copy.deepcopy(held))
    families = held.pop("index_family_factors")
    assert set(families) == set(main.pop("index_family_factors"))
    for entry in families.values():
        assert entry["identity"] is True
        assert entry["reason"].startswith(f"{_SESSION}, choice M12: ")
    texts = ("description", "status", "notes")
    assert {key: value for key, value in held.items() if key not in texts} == {
        key: value for key, value in main.items() if key not in texts
    }
