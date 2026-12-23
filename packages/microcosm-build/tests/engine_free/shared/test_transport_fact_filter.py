"""Transport steps keep only the facts they can read, and lose nothing by it.

Each step that loads a Chronicle feed passes the loader a filter built from its
own references and factors. The tests run a step with that filter and again with
the filter taken off, and compare the two outcomes: the same bytes, or the same
refusal with the same message. The cases a filter could get wrong are the
refusals that depend on facts nobody asked for by key: a reference that matches
nothing, one that matches two facts, and a factor period published twice in
different source vintages.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.reference_factors import (
    factor_fact_selectors,
    operand_fact_selectors,
)
from microcosm.build.transport import codecs, money_kernels, target_kernels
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
DECIMAL_RATE = {"form": "decimal_text", "text": "1", "citation": {}}


def _outcome(run):
    try:
        return "value", run()
    except ValueError as error:
        return "refused", str(error)


def _filtered_and_not(monkeypatch, module, run):
    """``run``'s outcome with the step's filter and without it, and rows kept."""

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


def _compile(path, rows):
    document = reference_document(rows)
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


def test_a_reference_by_key_keeps_every_fact(tmp_path, monkeypatch):
    """No selector covers a lookup by key, so that surface is not filtered."""

    path = _toy_feed(tmp_path, "adults", "stray", "children")
    by_key = reference_row("children", entity="person", measure="children")
    run = _compile(path, [_by_selector("adults"), by_key])
    filtered, unfiltered, kept = _filtered_and_not(monkeypatch, target_kernels, run)
    assert filtered[0] == "value"
    assert filtered == unfiltered
    assert kept == [(3, 3), (3, 3)]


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


def _money(tmp_path, *, rate=None, projections=False, twin=None, keyed=False):
    """A run of the money step's fact read, on the toy feed plus stray rows.

    ``twin`` names the fact that is published twice. The factors are resolved
    from the clean facts and carry this feed's identity, so only the read can
    notice the second one. ``keyed`` pins every factor's first operand to its
    fact, so only the duplicate check's wider selector can find the twin.
    """

    clean = money_feed_facts(
        rate="1.25" if rate else None, published_projections=projections
    )
    facts = [*clean, _stray(1), _stray(2)]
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
    entries = resolve(identity, loaded.facts[: len(clean)])["factors"]
    declared = rate_feed_form(identity, "1.25") if rate else DECIMAL_RATE
    if keyed:
        for entry in entries:
            for slot in entry["declaration"]["source_schedule"]:
                if slot["selector"]["period_value"] == "2024-H1":
                    slot["selector"]["aggregate_fact_key"] = "source-0"
    context = SimpleNamespace(
        params={"chronicle_feed_pin": canonical_json(pin).decode()},
        sources={"money_facts": path},
        node=SimpleNamespace(sources=("money_facts",)),
    )

    def run():
        facts, feed = money_kernels._authenticated_facts(context, entries, declared)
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
        ("source-0", {"keyed": True}),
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


def test_a_malformed_declaration_has_no_selectors_here():
    assert factor_fact_selectors({}) == ()
    assert (
        factor_fact_selectors(
            {"source_schedule": None, "target_schedule": ["x", {}], "growth": None}
        )
        == ()
    )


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
