"""Transport steps keep only the facts they can read, and lose nothing by it.

Each step that loads a Chronicle feed passes the loader a filter built from its
own references and factors. The tests run a step with that filter and again with
no filter built or passed, and compare the two outcomes: the same value, or the
same refusal with the same message. A filter could get two kinds of case wrong.
One is a refusal that depends on facts nobody asked for by key: a reference that
matches nothing, one that matches two facts, and a factor period published twice
in different source vintages. The other is a malformed input, which building the
filter must neither refuse first nor refuse when the step accepts it.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build import ledger_targets
from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.ledger_targets import (
    fact_matches_selector,
    selector_field_is_supported,
)
from microcosm.build.reference_factors import (
    factor_document_sha256,
    factor_fact_selectors,
    operand_fact_selectors,
    resolve_reference_factor,
    validate_factor_context,
)
from microcosm.build.transport import (
    codecs,
    fact_filters,
    money_kernels,
    target_kernels,
)
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.chronicle_feed import write_pinned_artifact
from test_support.microcosm_build.money_normalization import (
    money_factor_context,
    money_feed_facts,
    published_projection_money_context,
    rate_feed_form,
)
from test_support.microcosm_build.transport_graph import (
    COUNTRY,
    reference_document,
    reference_row,
    toy_fact,
    write_facts,
)

SHA = "0" * 64
#: Every selector field that pins values a fact holds.
PINNED_FIELDS = frozenset(
    {
        "aggregate_fact_key",
        "semantic_fact_key",
        "legacy_fact_key",
        "source_record_id",
        "source_name",
        "source_table",
        "source_measure_id",
        "source_concept",
        "period_type",
        "period_value",
        "geography_level",
        "geography_id",
        "geography_vintage",
        "entity_name",
        "record_set_id",
        "layout_record_set_id",
        "record_set_spec_id",
        "layout_record_set_spec_id",
        "groupby_dimension",
        "layout_groupby_dimension",
        "layout_groupby_value_id",
        "layout_measure_id",
        "domain",
        "assertion",
    }
)
DECIMAL_RATE = {"form": "decimal_text", "text": "1", "citation": {}}


def _outcome(run):
    try:
        return "value", run()
    except ValueError as error:
        return "refused", str(error)


def _filtered_and_not(monkeypatch, module, run):
    """``run``'s outcome with the step's filter and without it, and rows kept.

    Without it, the filter isn't even built, so a refusal that building one
    raises shows up as a difference.
    """

    kept = []

    def loader(*, filtered):
        def load(*args, keep_fact=None, **options):
            artifact = load_ledger_consumer_artifact(
                *args, keep_fact=keep_fact if filtered else None, **options
            )
            kept.append((len(artifact.facts), artifact.fact_row_count))
            return artifact

        return load

    outcomes = []
    for filtered in (True, False):
        with monkeypatch.context() as patch:
            patch.setattr(
                module, "load_ledger_consumer_artifact", loader(filtered=filtered)
            )
            if not filtered and hasattr(module, "fact_filter"):
                patch.setattr(module, "fact_filter", lambda _collect: None)
            outcomes.append(_outcome(run))
    return (*outcomes, kept)


# ---------------------------------------------------------------------------
# Target compilation
# ---------------------------------------------------------------------------


def _by_selector(name, **selector):
    """A reference that finds its fact by selector, not by key."""

    row = reference_row(name, entity="person", measure=name)
    del row["ledger_fact_key"]
    return {
        **row,
        "ledger_selector": {
            "source_name": "toy_statistics",
            "source_measure_id": name,
            **selector,
        },
    }


def _compile(path, rows, labels=None):
    document = reference_document(rows)
    if labels:
        document["hierarchy"]["target_labels"] = labels
    return lambda: target_kernels.compile_target_surface(
        path, document, country=COUNTRY, references_sha256=SHA
    )[0]


def _toy_feed(tmp_path, *names, extra=()):
    facts = [
        toy_fact(name, index + 1.0, entity="person") for index, name in enumerate(names)
    ]
    return write_facts(tmp_path / "facts.jsonl", [*facts, *extra])


def test_a_surface_is_the_same_bytes_and_counts_the_whole_file(tmp_path, monkeypatch):
    path = _toy_feed(tmp_path, "adults", "stray", "children", "other_stray")
    run = _compile(path, [_by_selector("adults"), _by_selector("children")])
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, target_kernels, run)
    assert filtered[0] == "value"
    assert filtered == unfiltered
    assert kept == [(2, 4), (4, 4)]
    assert json.loads(filtered[1])["facts"]["n_facts"] == 4


def test_a_reference_without_a_fact_still_refuses(tmp_path, monkeypatch):
    path = _toy_feed(tmp_path, "adults", "stray")
    run = _compile(path, [_by_selector("adults"), _by_selector("children")])
    filtered, unfiltered, _ = _filtered_and_not(monkeypatch, target_kernels, run)
    assert filtered[0] == "refused"
    assert "children" in filtered[1]
    assert filtered == unfiltered


def test_a_reference_that_matches_nothing_in_a_file_still_refuses(
    tmp_path, monkeypatch
):
    """No row is kept, which the loader allows; the compile must refuse it."""

    path = _toy_feed(tmp_path, "stray")
    run = _compile(path, [_by_selector("adults")])
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, target_kernels, run)
    assert kept[0] == (0, 1)
    assert filtered[0] == "refused"
    assert filtered == unfiltered


def test_a_reference_with_two_facts_still_refuses(tmp_path, monkeypatch):
    twin = toy_fact("adults", 9.0, entity="person")
    twin["aggregate_fact_key"] += ":twin"
    twin["semantic_fact_key"] += ":twin"
    twin["lineage"]["source_record_id"] += ".twin"
    path = _toy_feed(tmp_path, "adults", "stray", extra=[twin])
    run = _compile(path, [_by_selector("adults")])
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, target_kernels, run)
    assert kept[0] == (2, 3)
    assert filtered[0] == "refused"
    assert filtered == unfiltered


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ledger_fact_key", "toy.aggregate_fact.v1:children"),
        ("ledger_source_record_id", "toy.record.children"),
    ],
)
def test_a_reference_by_key_keeps_every_fact(tmp_path, monkeypatch, field, value):
    """No selector covers a lookup by key, so that surface is not filtered."""

    path = _toy_feed(tmp_path, "adults", "stray", "children")
    by_key = reference_row("children", entity="person", measure="children")
    del by_key["ledger_fact_key"]
    by_key[field] = value
    run = _compile(path, [_by_selector("adults"), by_key])
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, target_kernels, run)
    assert filtered[0] == "value"
    assert filtered == unfiltered
    assert kept == [(3, 3), (3, 3)]


def test_a_ratio_reads_operands_outside_its_own_selector(tmp_path, monkeypatch):
    row = {
        **_by_selector("region"),
        "value_operation": "scaled_by_ratio",
        "value_operands": [
            {"role": "base"},
            {"role": "numerator", "source_measure_id": "part"},
            {"role": "denominator", "source_measure_id": "whole"},
        ],
    }
    row["metadata"] = {**row["metadata"], "contract_target_id": "region"}
    path = _toy_feed(tmp_path, "region", "stray", "part", "whole")
    run = _compile(path, [row], labels={"region": "Region, restated"})
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, target_kernels, run)
    assert filtered[0] == "value", filtered[1]
    assert filtered == unfiltered
    assert kept == [(3, 4), (4, 4)]


def test_a_placeholder_with_a_malformed_selector_is_refused_as_a_placeholder(
    tmp_path, monkeypatch
):
    row = _by_selector("adults", source_name=[])
    row["metadata"] = {"activation_status": "requires_review"}
    path = _toy_feed(tmp_path, "adults", "stray")
    filtered, unfiltered, _ = _filtered_and_not(
        monkeypatch, target_kernels, _compile(path, [row])
    )
    assert filtered[0] == "refused"
    assert "non-executable placeholder" in filtered[1]
    assert filtered == unfiltered


# ---------------------------------------------------------------------------
# Factors and the exchange rate
# ---------------------------------------------------------------------------


def _other_vintage(fact):
    """The same published period again, under another key and record set."""

    return {
        **fact,
        "aggregate_fact_key": f"{fact['aggregate_fact_key']}:other-vintage",
        "layout": {"record_set_id": "toy.other_vintage"},
    }


def _stray(index):
    return {
        "aggregate_fact_key": f"stray-{index}",
        "value": 1.0,
        "period": {"type": "year", "value": "1999"},
        "source": {"source_name": "nobody_reads_this"},
    }


def _key_first_operand(declaration):
    """Pin the first operand to its fact, so its own selector misses a twin."""

    declaration["source_schedule"][0]["selector"]["aggregate_fact_key"] = "source-0"


def _malform_unpublished_operand(declaration):
    """An empty list on a target period the feed doesn't publish."""

    selector = declaration["target_schedule"][1]["selector"]
    del selector["source_name"]
    selector["source_name"] = []  # last, so the period is compared first


def _money(
    tmp_path,
    *,
    rate=None,
    projections=False,
    twin=None,
    edit=None,
    tamper=None,
    rate_selector=None,
    extra=(),
    once=False,
):
    """A run of the money step's fact read, on the toy feed plus stray rows.

    ``twin`` names the fact that is published twice. The factors are resolved
    from the clean facts and carry this feed's identity, so only the read can
    notice the second one. ``edit`` changes each declaration before its factor
    is resolved, so the receipts match it; ``tamper`` changes a resolved entry.
    ``rate_selector`` replaces the rate's selector, and ``extra`` adds rows.
    ``once`` passes the entries as a one-shot iterator.
    """

    clean = money_feed_facts(
        rate="1.25" if rate else None, published_projections=projections
    )
    facts = [*clean, _stray(1), _stray(2), *extra]
    if twin is not None:
        (original,) = (row for row in clean if row["aggregate_fact_key"] == twin)
        facts.append(_other_vintage(original))
    path, pin = write_pinned_artifact(tmp_path / "feed", facts)
    pin["source_commit"] = "c" * 40
    loaded = load_ledger_consumer_artifact(path, feed_pin=pin, lexical_floats=True)
    identity = money_kernels.chronicle_feed_identity(pin)
    resolve = (
        published_projection_money_context if projections else money_factor_context
    )
    clean = loaded.facts[: len(clean)]
    document = resolve(identity, clean)
    entries = document["factors"]
    if edit is not None:
        for entry in entries:
            entry["declaration"] = copy.deepcopy(entry["declaration"])
            edit(entry["declaration"])
            entry["operational_factor"], entry["receipt"] = resolve_reference_factor(
                entry["declaration"], clean, identity
            )
    if tamper is not None:
        for entry in entries:
            tamper(entry)
    validate_factor_context(document)
    declared = rate_feed_form(identity, "1.25") if rate else DECIMAL_RATE
    if rate_selector is not None:
        declared["selector"] = rate_selector
    context = SimpleNamespace(
        params={"chronicle_feed_pin": canonical_json(pin).decode()},
        sources={"money_facts": path},
        node=SimpleNamespace(sources=("money_facts",)),
    )

    def run():
        facts, feed = money_kernels._authenticated_facts(
            context, iter(entries) if once else entries, declared
        )
        if not rate:
            return feed
        return feed, money_kernels.resolve_money_rate(
            {"rate": declared}, facts, feed["identity"]
        )

    return run, len(facts)


@pytest.mark.parametrize("projections", [False, True])
@pytest.mark.parametrize("rate", [False, True])
def test_factors_and_the_rate_read_the_same_facts(
    tmp_path, monkeypatch, rate, projections
):
    run, rows = _money(tmp_path, rate=rate, projections=projections)
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, money_kernels, run)
    assert filtered[0] == "value"
    assert filtered == unfiltered
    assert kept[0][0] < rows
    assert kept[1] == (rows, rows)


@pytest.mark.parametrize(
    ("twin", "options"),
    [
        ("source-0", {}),
        ("source-0", {"edit": _key_first_operand}),
        ("anchor-0", {}),
        ("projection-1", {"projections": True}),
        ("toy-rate", {"rate": True}),
    ],
)
def test_a_period_published_in_two_vintages_still_refuses(
    tmp_path, monkeypatch, twin, options
):
    run, _ = _money(tmp_path, twin=twin, **options)
    filtered, unfiltered, _ = _filtered_and_not(monkeypatch, money_kernels, run)
    assert filtered == (
        "refused",
        "Duplicate factor period across source vintages or facts.",
    )
    assert filtered == unfiltered


def test_a_malformed_operand_no_fact_reaches_is_still_projected(tmp_path, monkeypatch):
    """The period fails first on every fact, so the empty list is never read."""

    run, rows = _money(tmp_path, edit=_malform_unpublished_operand)
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, money_kernels, run)
    assert filtered[0] == "value"
    assert filtered == unfiltered
    assert kept[0] == (rows, rows)


def _malform_schedule(entry):
    """A schedule that is no list, under digests that match it."""

    entry["declaration"]["target_schedule"] = 1
    receipt = {k: v for k, v in entry["receipt"].items() if k != "receipt_sha256"}
    receipt["declaration_sha256"] = factor_document_sha256(entry["declaration"])
    entry["receipt"] = {**receipt, "receipt_sha256": factor_document_sha256(receipt)}


def test_a_malformed_schedule_is_refused_by_the_replay(tmp_path, monkeypatch):
    run, _ = _money(tmp_path, tamper=_malform_schedule)
    filtered, unfiltered, _ = _filtered_and_not(monkeypatch, money_kernels, run)
    assert filtered[0] == "refused"
    assert "factor schedule" in filtered[1]
    assert filtered == unfiltered


def test_a_row_whose_period_cannot_be_read_is_still_refused(tmp_path, monkeypatch):
    """The opening-year map is read first, and raises on another source's row."""

    odd = {
        **_stray(3),
        "period": {"type": "year", "value": "2024-1\N{SUPERSCRIPT TWO}"},
    }
    run, rows = _money(
        tmp_path,
        rate=True,
        extra=[odd],
        rate_selector={
            "source_measure_id_by_opening_year": {"2024": "toy_rate"},
            "source_name": "toy_bank",
        },
    )
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, money_kernels, run)
    assert filtered[0] == "refused"
    assert "invalid literal for int()" in filtered[1]
    assert filtered == unfiltered
    assert kept[0] == (rows, rows)


def test_the_fact_read_takes_its_entries_once(tmp_path, monkeypatch):
    """A one-shot iterable still has every factor replayed."""

    replayed = []
    monkeypatch.setattr(
        money_kernels,
        "replay_reference_factor",
        lambda *args, **options: replayed.append(args),
    )
    run, _ = _money(tmp_path, once=True)
    _outcome(run)
    assert replayed


def test_an_operand_reads_through_its_own_and_its_duplicate_checks_selector():
    selector = {
        "aggregate_fact_key": "k",
        "record_set_id": "r",
        "source_name": "s",
        "period_value": "2024",
    }
    assert operand_fact_selectors(selector) == (
        selector,
        {"source_name": "s", "period_value": "2024"},
    )
    del selector["period_value"]
    assert operand_fact_selectors(selector) == (selector,)


# ---------------------------------------------------------------------------
# The fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "declaration",
    [
        {"source_schedule": None},
        {"target_schedule": 1},
        {"target_schedule": ["x"]},
        {"source_schedule": [{}]},
        {"growth": {}},
    ],
)
def test_a_malformed_declaration_builds_no_filter(declaration):
    """No filter keeps every fact, which leaves the refusal to the step."""

    assert fact_filters.fact_filter(lambda: factor_fact_selectors(declaration)) is None


def test_a_declaration_without_growth_still_has_selectors():
    """``growth`` may be null: nothing is projected when all is published."""

    slot = {"selector": {"source_name": "s", "period_value": "2024"}}
    declaration = {"source_schedule": [slot], "target_schedule": [], "growth": None}
    assert factor_fact_selectors(declaration) == (slot["selector"],) * 2


@pytest.mark.parametrize(
    "selectors",
    [
        None,
        [{"source_name": []}],
        [{"source_name": "a"}, {"no_such_field": "b"}],
        [{"dimensions": "age"}],
        [{"source_measure_id_by_opening_year": {"2024": "m"}, "source_name": "s"}],
        [{"source_table_by_opening_year": {"2024": "t"}}],
        ["source_name"],
    ],
)
def test_an_unusable_selector_builds_no_filter(selectors):
    assert fact_filters.fact_filter(lambda: selectors) is None


def test_long_lists_build_no_filter(monkeypatch):
    """The filter holds one lookup key per combination of the lists' members."""

    names = [str(index) for index in range(10)]
    # ``dimensions`` is matched, not looked up: its empty list changes nothing.
    selectors = [{"source_name": names, "source_measure_id": names, "dimensions": []}]
    monkeypatch.setattr(fact_filters, "MAX_FILTER_KEYS", 100)
    assert fact_filters.fact_filter(lambda: selectors) is not None
    assert fact_filters.fact_filter(lambda: [*selectors, {"source_name": "a"}]) is None


_TEXT = st.sampled_from(["", "a", "b", "2024", "2024-1\N{SUPERSCRIPT TWO}"])
_JSON = st.recursive(
    st.none() | st.booleans() | st.integers(-3, 3) | st.floats() | _TEXT,
    lambda child: (
        st.lists(child, max_size=2)
        | st.dictionaries(
            st.sampled_from(
                ["type", "value", "name", "id", "source_name", "domain", "a"]
            ),
            child,
            max_size=3,
        )
    ),
    max_leaves=6,
)
#: Every path a selector field reads on a row, by the row's own key.
READ_PATHS = {
    "aggregate_fact_key": (),
    "semantic_fact_key": (),
    "legacy_fact_key": (),
    "source_record_id": (),
    "lineage": ("source_record_id",),
    "source": ("source_name", "source_table"),
    "observed_measure": (
        "source_name",
        "source_table",
        "source_measure_id",
        "source_concept",
    ),
    "measure": ("concept", "source_concept"),
    "concept_alignment": ("canonical_concept",),
    "period": ("type", "value"),
    "geography": ("level", "id", "vintage"),
    "entity": ("name",),
    "layout": (
        "measure_id",
        "record_set_id",
        "record_set_spec_id",
        "groupby_dimension",
        "groupby_value_id",
    ),
    "domain": (),
    "universe_constraints": ("domain",),
    "assertion": (),
    "filters": (),
    "dimensions": (),
}


def _section(keys):
    """What a row may hold at one key: the paths read there, or any JSON."""

    if not keys:
        return _TEXT | _JSON
    return st.fixed_dictionaries({}, optional={k: _TEXT | _JSON for k in keys}) | _JSON


_FACT = st.fixed_dictionaries(
    {}, optional={key: _section(paths) for key, paths in READ_PATHS.items()}
)
_PIN = _TEXT | st.none() | st.integers(0, 2) | st.lists(_TEXT, min_size=1, max_size=2)
#: At most three pins, so a selector adds at most eight keys to the filter.
_SELECTOR = st.builds(
    lambda pins, dimensions: {**pins, **dimensions},
    st.dictionaries(st.sampled_from(sorted(PINNED_FIELDS)), _PIN, max_size=3),
    st.fixed_dictionaries(
        {},
        optional={
            "dimensions": st.lists(_TEXT, max_size=2)
            | st.dictionaries(_TEXT, _TEXT, max_size=2),
            "dimension_values": st.dictionaries(
                _TEXT, _TEXT | st.lists(_TEXT, min_size=1, max_size=2), max_size=2
            ),
        },
    ),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(_SELECTOR, max_size=3), _FACT)
def test_a_built_filter_reads_any_row_and_never_raises(selectors, fact):
    """Neither does matching the row, so leaving one out hides no refusal."""

    keep = fact_filters.fact_filter(lambda: selectors)
    assert keep is not None
    assert keep(fact) == any(fact_matches_selector(fact, s) for s in selectors)


def test_the_property_covers_every_selector_field():
    """A new selector field must join the property or keep every fact."""

    source = inspect.getsource(ledger_targets._selector_candidates)
    named = {
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and selector_field_is_supported(node.value)
    }
    assert named == PINNED_FIELDS


def test_the_property_covers_every_path_a_selector_reads(monkeypatch):
    """An empty row makes each field try every path it can read."""

    read = set()
    monkeypatch.setattr(ledger_targets, "_at", lambda fact, *path: read.add(path))
    for name in PINNED_FIELDS:
        ledger_targets._selector_candidates({}, name)
    ledger_targets._dimensions({})
    declared = {
        (key, *rest)
        for key, paths in READ_PATHS.items()
        for rest in ([(path,) for path in paths] or [()])
    }
    assert read == declared


def test_no_selectors_keep_nothing():
    assert fact_filters.fact_filter(list)({"aggregate_fact_key": "k"}) is False


# ---------------------------------------------------------------------------
# The byte codec
# ---------------------------------------------------------------------------


def test_the_byte_codec_checks_every_row_and_keeps_none(tmp_path, monkeypatch):
    path = _toy_feed(tmp_path, "adults", "children")
    filtered, unfiltered, kept = _filtered_and_not(
        monkeypatch, codecs, lambda: codecs.load_ledger_consumer_bytes(path)
    )
    assert filtered == unfiltered == ("value", path.read_bytes())
    assert kept == [(0, 2), (2, 2)]
    path.write_bytes(path.read_bytes() + b"[]\n")
    filtered, unfiltered, _ = _filtered_and_not(
        monkeypatch, codecs, lambda: codecs.load_ledger_consumer_bytes(path)
    )
    assert filtered[0] == "refused"
    assert filtered == unfiltered
