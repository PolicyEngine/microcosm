"""Belgium's money choices against their decision records.

``tests/fixtures/be_money_decisions.json`` is kept by hand. The generator
neither reads nor writes it, so a change to a money file fails here until
someone records the decision behind it.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import date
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
_VALIDITY_FIELDS = ("declared_on", "valid_from", "valid_until")
# The rows of a money file that hold a choice, below the top level.
_ROSTERS = ("quantile_mapped", "pending")
# These choices have no text of their own, so the notes cite them. Each sentence
# is found by its first words.
_NOTED = {("rate",): "The rate is ", ("donor_money_period",): "Calendar "}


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


def _is_date(value):
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def _choices(text):
    """Every choice number in a text: "10, 20 and M4" gives 10, 20 and M4."""
    return re.findall(r"\bM?\d+\b", text)


def _spelled_out(text):
    """The same, with ranges filled in: "18 to 20 and M4" gives 18, 19, 20 and M4."""
    return [
        f"{prefix}{number}"
        for prefix, first, last in re.findall(r"\b(M?)(\d+)(?: to M?(\d+))?\b", text)
        for number in range(int(first), int(last or first) + 1)
    ]


def _labelled(text, label):
    """The choices a text opens with, or None without this label."""
    opening = f"{label}, choice "
    if not text.startswith(opening):
        return None
    return _choices(text.removeprefix(opening).partition(": ")[0])


def _noted(money, opening):
    """The choices cited in brackets by the one sentence of the notes."""
    (sentence,) = [
        text
        for text in re.split(r"(?<=\.) ", money["notes"])
        if text.startswith(opening)
    ]
    return _choices(re.search(r"\(choices? ([^)]*)\)", sentence).group(1))


def _covered(slots):
    first, last = (slots[index]["validation"]["period_coverage"] for index in (0, -1))
    return first["start_date"], last["end_date"]


def _whole_year(year):
    return f"{year}-01-01", f"{year}-12-31"


def _file_problems(money, held, records):
    """Compare the no-ageing file with its record and with the main file."""
    name = f"{_HELD}.json"
    rows = [row for row in records["files"] if row["file"] == name]
    if len(rows) != 1 or len(records["files"]) != 1:
        return [f"{name}: needs the one file record"]
    (row,) = rows
    problems = [
        f"{name}: no {field}"
        for field in ("choices", "sensitivity", "scope", "review_verdict")
        if not row.get(field)
    ]
    # The file says "For the no-ageing run only."
    if f"{str(row.get('sensitivity')).replace('_', '-')} run" not in held["status"]:
        problems.append(f"{name}: another sensitivity")
    label = f"session_decision_{records['decided_on']}"
    texts = [
        held["description"],
        # The status puts a colon after the date.
        held["status"].replace(f"{label}: ", f"{label}, ", 1).replace(". ", ": ", 1),
        *(entry["reason"] for entry in held["index_family_factors"].values()),
    ]
    if any(_labelled(text, label) != row["choices"] for text in texts):
        problems.append(f"{name}: other choices or date")
    # Both files convert the same donor year at the same rate.
    if held["notes"] != money["notes"]:
        problems.append(f"{name}: other notes")
    return problems


def _status_problems(money, records):
    """Compare the choices the file's status lists with every recorded choice."""
    (listed,) = re.findall(r"\(choices ([^)]*)\)", money["status"])
    recorded = {
        choice
        for row in [
            *records["entries"],
            *records["files"],
            *records["left_out"],
            records["disclosure_rule"],
        ]
        for choice in row["choices"]
    }
    return [] if set(_spelled_out(listed)) == recorded else ["status: other choices"]


def _validity_problems(aging, records):
    """Compare the factor's dates, and the choices its evidence cites."""
    validity = records["factor_validity"]
    declared = [
        row["declaration"]
        for row in aging["factors"]
        if row["declaration"]["id"] == validity["factor_id"]
    ]
    if len(declared) != 1:
        return ["factor_validity: another factor"]
    (declaration,) = declared
    problems = [
        f"factor_validity: another {field}"
        for field in _VALIDITY_FIELDS
        if declaration["validity"][field] != validity[field]
    ]
    decided = date.fromisoformat(records["decided_on"])
    if validity["valid_until_decision"]["decided_on"] != records["decided_on"]:
        problems.append("factor_validity: another decision date")
    cited = [
        text.partition(": ")
        for text in declaration["decision_references"]
        if text.startswith("Session decisions, ")
    ]
    if [row[0] for row in cited] != [
        f"Session decisions, {decided.day} {decided:%B %Y}"
    ]:
        return [*problems, "factor_validity: another decision date in the evidence"]
    used = {
        choice
        for row in records["entries"]
        if (row["factor"] or {}).get("factor_id") == validity["factor_id"]
        for choice in row["choices"]
    }
    used |= {*validity["edition_choices"], *records["disclosure_rule"]["choices"]}
    if set(_choices(cited[0][2])) != used:
        problems.append("factor_validity: other choices in the evidence")
    return problems


def _left_out_problems(money, records):
    """Compare each column the money file leaves out with the notes."""
    problems = []
    for row in records["left_out"]:
        entity, column = row["column"].split(".")
        if any(
            column in money[route].get(entity, ())
            for route in ("columns", "quantile_mapped", "pending")
        ):
            problems.append(f"{row['column']}: declared but recorded as left out")
        if _noted(money, f"{column} is ") != row["choices"]:
            problems.append(f"{row['column']}: other choices")
    return problems


def record_problems(money, aging, records, held):
    """Every way the packaged money files and their decision records disagree."""
    problems = [
        *_file_problems(money, held, records),
        *_status_problems(money, records),
        *_validity_problems(aging, records),
        *_left_out_problems(money, records),
    ]
    rule = records["disclosure_rule"]
    for field in ("choices", "scope", "review_verdict"):
        if not rule.get(field):
            problems.append(f"disclosure rule: no {field}")
    for row in records["left_out"]:
        if not row.get("review_verdict"):
            problems.append(f"{row['column']}: no review_verdict")
    session = f"session_decision_{records['decided_on']}"
    runs = [row.get("sensitivity") for row in records["files"]]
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
        # The no-ageing file is the sensitivity run for every aged entry.
        if [row["sensitivity"]] != (runs if row["factor"] else [None]):
            problems.append(f"{name}: another sensitivity")
        if path in _NOTED and _noted(money, _NOTED[path]) != row["choices"]:
            problems.append(f"{name}: other choices")
        if path == ("rate",):
            if row["facts"] != [entry["selector"]["aggregate_fact_key"]]:
                problems.append(f"{name}: another fact")
            continue
        if path[0] in _ROSTERS:
            opened, ruled = row.get("open_with"), row.get("decision")
            if opened and ruled:
                problems.append(f"{name}: open and decided")
            if ruled and (
                ruled.get("decided_by") != "Max"
                or not _is_date(ruled.get("decided_on"))
            ):
                problems.append(f"{name}: no ruling by Max")
            label = (
                f"pending_{opened['card']}"
                if opened
                else f"adopted_{ruled['card']}"
                if ruled
                else session
            )
            cited = _labelled(entry["reason"], label)
            if cited is None:
                problems.append(f"{name}: wrong label")
            elif cited != row["choices"]:
                problems.append(f"{name}: other choices")
            if row["columns"] != [".".join(path[1:])]:
                problems.append(f"{name}: other columns")
            continue
        if path[0] != "index_family_factors":
            continue
        if set(row["columns"]) != families.get(path[1], set()):
            problems.append(f"{name}: other columns")
        text = entry.get("disclosure", entry.get("reason"))
        cited = _labelled(text, session)
        if cited is None:
            problems.append(f"{name}: wrong label")
        elif cited != row["choices"]:
            problems.append(f"{name}: other choices")
        factor = row["factor"]
        if (None if factor is None else factor["factor_id"]) != entry.get("factor_id"):
            problems.append(f"{name}: another factor")
        elif factor is not None:
            bound = factors[factor["factor_id"]]
            source = bound["declaration"]["source_schedule"]
            target = bound["declaration"]["target_schedule"]
            slots = [*source, *target]
            ratio = bound["operational_factor"]
            if factor["facts"] != [
                slot["selector"]["aggregate_fact_key"] for slot in slots
            ]:
                problems.append(f"{name}: other source facts")
            if Decimal(factor["ratio"]) * ratio["denominator"] != ratio["numerator"]:
                problems.append(f"{name}: another ratio")
            donor_year = money["donor_money_period"]["value"]
            if factor["from"] != donor_year or _covered(source) != _whole_year(
                donor_year
            ):
                problems.append(f"{name}: factor starts outside {donor_year}")
            if factor["to"] != year or _covered(target) != _whole_year(year):
                problems.append(f"{name}: factor ends outside {year}")
    return problems


def _parts():
    return _load(_MAIN), _load("reference_aging"), _records(), _load(_HELD)


def test_every_money_choice_has_its_decision_record():
    records = _records()
    assert record_problems(*_parts()) == []
    assert records["decided_by"] == "Belgium session"
    assert records["decided_on"] == "2026-12-22"
    assert records["review"]["sha256"] == _REVIEW
    # Max decided pay. Max decided legal pensions too, but that step isn't built, so
    # the column stays out and its record stays open.
    ruled = [row["decision"] for row in records["entries"] if "decision" in row]
    assert ruled == [{"card": "d4552", "decided_by": "Max", "decided_on": "2026-12-23"}]
    opened = [
        row["open_with"]
        for row in [*records["entries"], *records["left_out"]]
        if "open_with" in row
    ]
    assert opened == [
        {"card": "d4553", "who": "Max"},
    ]
    assert [row["column"] for row in records["left_out"]] == [
        "person.public_pension_income"
    ]
    validity = records["factor_validity"]
    (factor,) = [
        row["declaration"]
        for row in _load("reference_aging")["factors"]
        if row["declaration"]["id"] == validity["factor_id"]
    ]
    for field in _VALIDITY_FIELDS:
        assert factor["validity"][field] == validity[field]
    # Choice 11 covers only the two RSZ factors, so this end date has its own decision.
    assert validity["valid_from"] == "2026-12-22"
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
    pay["reason"] = pay["reason"].replace("adopted_d4552", _SESSION)


def _pay_record(records):
    return _record(records, "quantile_mapped", "person", "employment_income")


def _pay_decided_by_the_session(money, aging, records):
    _pay_record(records)["decision"]["decided_by"] = "Belgium session"


def _pay_decided_on_no_date(money, aging, records):
    del _pay_record(records)["decision"]["decided_on"]


def _pay_decided_and_open(money, aging, records):
    _pay_record(records)["open_with"] = {"card": "d4552", "who": "Max"}


def _pay_still_open(money, aging, records):
    row = _pay_record(records)
    del row["decision"]
    row["open_with"] = {"card": "d4552", "who": "Max"}


def _capital_income_cites_m7(money, aging, records):
    entry = money["index_family_factors"]["capital_income"]
    entry["disclosure"] = entry["disclosure"].replace("choice M6:", "choice M7:")


def _record(records, *entry):
    return next(row for row in records["entries"] if row["entry"] == list(entry))


def _profits_lose_choice_10(money, aging, records):
    _record(records, "index_family_factors", "mixed_income")["choices"].remove("10")


def _rate_record_cites_18(money, aging, records):
    _record(records, "rate")["choices"] = ["18"]


def _donor_year_notes_cite_m12(money, aging, records):
    money["notes"] = money["notes"].replace("(choice M13)", "(choice M12)")


def _pay_record_cites_21(money, aging, records):
    pay = _record(records, "quantile_mapped", "person", "employment_income")
    pay["choices"] = ["21"]


def _pension_record_cites_m7(money, aging, records):
    records["left_out"][0]["choices"] = ["M7"]


def _factor_recorded_from_2023(money, aging, records):
    _record(records, "index_family_factors", "mixed_income")["factor"]["from"] = 2023


def _factor_measured_from_2023(money, aging, records):
    slot = aging["factors"][-1]["declaration"]["source_schedule"][0]
    slot["validation"]["period_coverage"]["start_date"] = "2023-01-01"


def _factor_recorded_to_2026(money, aging, records):
    _record(records, "index_family_factors", "mixed_income")["factor"]["to"] = 2026


def _decided_a_day_earlier(money, aging, records):
    records["decided_on"] = "2026-12-21"


def _end_date_decided_a_day_earlier(money, aging, records):
    records["factor_validity"]["valid_until_decision"]["decided_on"] = "2026-12-21"


def _factor_valid_longer(money, aging, records):
    records["factor_validity"]["valid_until"] = "2027-12-31"


def _factor_valid_earlier(money, aging, records):
    records["factor_validity"]["valid_from"] = "2026-11-01"


def _factor_file_valid_earlier(money, aging, records):
    aging["factors"][-1]["declaration"]["validity"]["valid_from"] = "2026-11-01"


def _edition_cites_12(money, aging, records):
    records["factor_validity"]["edition_choices"] = ["12"]


def _evidence_loses(aging, old, new):
    references = aging["factors"][-1]["declaration"]["decision_references"]
    assert old in references[0]
    references[0] = references[0].replace(old, new)


def _evidence_loses_choice_10(money, aging, records):
    _evidence_loses(aging, "items 10, 13 and 20", "items 13 and 20")


def _evidence_loses_m14(money, aging, records):
    _evidence_loses(aging, "M7, M10 and M14", "M7 and M10")


def _status_loses_choice_10(money, aging, records):
    assert "(choices 10, 18 to 20" in money["status"]
    money["status"] = money["status"].replace("(choices 10, ", "(choices ")


def _status_loses_m14(money, aging, records):
    assert "M6 to M15)" in money["status"]
    money["status"] = money["status"].replace("M6 to M15)", "M6 to M13 and M15)")


def _disclosure_rule_loses_its_scope(money, aging, records):
    records["disclosure_rule"]["scope"] = ""


def _disclosure_rule_loses_its_verdict(money, aging, records):
    del records["disclosure_rule"]["review_verdict"]


def _pension_record_loses_its_verdict(money, aging, records):
    del records["left_out"][0]["review_verdict"]


def _disclosure_rule_cites_m13(money, aging, records):
    records["disclosure_rule"]["choices"] = ["M13"]


def _aged_entry_loses_its_sensitivity(money, aging, records):
    _record(records, "index_family_factors", "pensions")["sensitivity"] = None


def _held_entry_gains_a_sensitivity(money, aging, records):
    _record(records, "index_family_factors", "rents")["sensitivity"] = "no_ageing"


def _sensitivity_names_no_file(money, aging, records):
    records["files"][0]["sensitivity"] = "other_run"


def _sensitivity_renamed_everywhere(money, aging, records):
    for row in [*records["entries"], *records["files"]]:
        if row["sensitivity"]:
            row["sensitivity"] = "other_run"


def _pay_record_names_rental_income(money, aging, records):
    pay = _record(records, "quantile_mapped", "person", "employment_income")
    pay["columns"] = ["person.rental_income"]


def _principal_record_names_interest(money, aging, records):
    row = _record(records, "pending", "household", "mortgage_principal")
    row["columns"] = ["household.mortgage_interest"]


def _drop_file_record(money, aging, records):
    records["files"].clear()


def _file_record_names_another_file(money, aging, records):
    records["files"][0]["file"] = "money_normalization.json"


def _file_record_cites_m11(money, aging, records):
    records["files"][0]["choices"] = ["M11"]


_HELD_FILE = "money_normalization_hold_fixed.json"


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
        (
            _pay_decided_by_the_session,
            "quantile_mapped.person.employment_income: no ruling by Max",
        ),
        (
            _pay_decided_on_no_date,
            "quantile_mapped.person.employment_income: no ruling by Max",
        ),
        (
            _pay_decided_and_open,
            "quantile_mapped.person.employment_income: open and decided",
        ),
        (_pay_still_open, "quantile_mapped.person.employment_income: wrong label"),
        (
            _capital_income_cites_m7,
            "index_family_factors.capital_income: other choices",
        ),
        (_profits_lose_choice_10, "index_family_factors.mixed_income: other choices"),
        (_rate_record_cites_18, "rate: other choices"),
        (_donor_year_notes_cite_m12, "donor_money_period: other choices"),
        (
            _pay_record_cites_21,
            "quantile_mapped.person.employment_income: other choices",
        ),
        (_pension_record_cites_m7, "person.public_pension_income: other choices"),
        (
            _factor_recorded_from_2023,
            "index_family_factors.mixed_income: factor starts outside 2024",
        ),
        (
            _factor_measured_from_2023,
            "index_family_factors.mixed_income: factor starts outside 2024",
        ),
        (
            _factor_recorded_to_2026,
            "index_family_factors.mixed_income: factor ends outside 2025",
        ),
        (_decided_a_day_earlier, "index_family_factors.rents: wrong label"),
        (_decided_a_day_earlier, f"{_HELD_FILE}: other choices or date"),
        (
            _decided_a_day_earlier,
            "factor_validity: another decision date in the evidence",
        ),
        (_end_date_decided_a_day_earlier, "factor_validity: another decision date"),
        (_factor_valid_longer, "factor_validity: another valid_until"),
        (_factor_valid_earlier, "factor_validity: another valid_from"),
        (_factor_file_valid_earlier, "factor_validity: another valid_from"),
        (_edition_cites_12, "factor_validity: other choices in the evidence"),
        (_evidence_loses_choice_10, "factor_validity: other choices in the evidence"),
        (_evidence_loses_m14, "factor_validity: other choices in the evidence"),
        (_status_loses_choice_10, "status: other choices"),
        (_status_loses_m14, "status: other choices"),
        (_disclosure_rule_cites_m13, "status: other choices"),
        (_disclosure_rule_loses_its_scope, "disclosure rule: no scope"),
        (_disclosure_rule_loses_its_verdict, "disclosure rule: no review_verdict"),
        (
            _pension_record_loses_its_verdict,
            "person.public_pension_income: no review_verdict",
        ),
        (
            _aged_entry_loses_its_sensitivity,
            "index_family_factors.pensions: another sensitivity",
        ),
        (
            _held_entry_gains_a_sensitivity,
            "index_family_factors.rents: another sensitivity",
        ),
        (
            _sensitivity_names_no_file,
            "index_family_factors.pensions: another sensitivity",
        ),
        (_sensitivity_renamed_everywhere, f"{_HELD_FILE}: another sensitivity"),
        (
            _pay_record_names_rental_income,
            "quantile_mapped.person.employment_income: other columns",
        ),
        (
            _principal_record_names_interest,
            "pending.household.mortgage_principal: other columns",
        ),
        (_drop_file_record, f"{_HELD_FILE}: needs the one file record"),
        (_file_record_names_another_file, f"{_HELD_FILE}: needs the one file record"),
        (_file_record_cites_m11, f"{_HELD_FILE}: other choices or date"),
    ],
)
def test_a_changed_choice_is_caught(change, problem):
    money, aging, records, held = _parts()
    change(money, aging, records)
    assert problem in record_problems(money, aging, records, held)


@pytest.mark.parametrize(
    ("field", "old", "new", "problem"),
    [
        ("status", "choice M12", "choice M11", "other choices or date"),
        ("status", "2026-12-22", "2026-12-21", "other choices or date"),
        ("description", "choice M12", "choice M11", "other choices or date"),
        ("notes", "(choice M13)", "(choice M12)", "other notes"),
    ],
)
def test_a_changed_no_ageing_file_is_caught(field, old, new, problem):
    money, aging, records, held = _parts()
    assert old in held[field]
    held[field] = held[field].replace(old, new)
    assert f"{_HELD_FILE}: {problem}" in record_problems(money, aging, records, held)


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
