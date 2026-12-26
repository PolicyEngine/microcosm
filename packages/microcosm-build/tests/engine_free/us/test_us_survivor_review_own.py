"""Reviewer's own proofs for us-survivor-and-family-money. NEVER RUN YET (written 26 December while the disk hold stood).
Run from the worktree at 747cd29ec2: short_test.zsh "$PWD" "review own proofs" <this file>. Shares no helper with the builder's tests."""

import itertools

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.puf_support import clone_us_frame_for_puf_support
from microcosm.build.us_runtime.snap_fill_asset_propensity import SNAP_FILL_INCOME_COLUMNS
from microcosm.build.us_runtime.survivor_income import (
    derive_us_survivor_and_assistance_inputs,
    split_us_survivor_income,
    us_inputs_older_files_lack,
    with_us_survivor_income_by_source,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

RAW = ["FIN_VAL", "SRVS_VAL", "SUR_SC1", "SUR_SC2", "SUR_VAL1", "SUR_VAL2"]
LINES = ["taxable_private_pension_income", "tax_exempt_private_pension_income", "taxable_public_pension_income",
         "tax_exempt_public_pension_income", "taxable_federal_pension_income", "estate_income"]
WHERE = {1: "private", 9: "private", 2: "public", 3: "public", 4: "public", 5: "public", 8: "estate", 6: "benefit", 7: "benefit", 10: "benefit"}


def by_hand(total, c1, c2, v1, v2):
    """One person, one rule after another, as RULES.md and Census's list say it."""
    out = dict.fromkeys(("benefit", "private", "public", "estate", "federal"), 0.0)
    told = v1 + v2
    shrink = total / told if told > total else 1.0
    for code, amount in ((c1, v1 * shrink), (c2, v2 * shrink)):
        if amount:
            out[WHERE[code or 10]] += amount
            out["federal"] += amount if code == 2 else 0.0
    out["benefit"] += max(total - told, 0)
    return out


def people():
    rows = [(0, v1 + v2 + gap, c1, c2, v1, v2) for c1, c2 in itertools.product(range(11), repeat=2)
            for v1, v2, gap in ((0, 0, 0), (900, 0, 0), (0, 700, 0), (900, 700, 0), (900, 700, 50), (900, 700, -300), (0, 0, 400))]
    table = pd.DataFrame(rows, columns=RAW)
    table["FIN_VAL"] = np.arange(len(table)) % 5 * 1_000
    return table


def test_every_pair_of_codes_by_hand():
    table = people()
    split = split_us_survivor_income(table)
    for i, row in enumerate(table.itertuples(index=False)):
        hand = by_hand(*row[1:])
        got = split.iloc[i]
        assert [got["survivor_benefits"], got["private_pension"], got["public_pension"], got["estate_income"], got["federal_pension"]] == pytest.approx(list(hand.values())), row


def frame(table):
    n = len(table)
    ids = np.arange(1, n + 1)
    groups = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
    person = pd.DataFrame({"person_id": ids, **{f"person_{g}_id": ids for g in groups}, "veterans_benefits": 0.0})
    person = pd.concat([person, table.reset_index(drop=True)], axis=1).assign(**derive_us_survivor_and_assistance_inputs(table))
    return Frame({"person": person, **{g: pd.DataFrame({f"{g}_id": ids}) for g in groups}}, US_SCHEMA, {"household": Weights(np.ones(n), WeightKind.DESIGN)})


def test_the_survey_half_gets_the_hand_amounts_and_the_copies_nothing():
    table = people()
    both = clone_us_frame_for_puf_support(frame(table))
    rng = np.random.default_rng(11)
    before = both.with_columns("person", **{c: rng.uniform(1, 9_999, len(both.table("person"))) / 7 for c in LINES})
    after = with_us_survivor_income_by_source(before, diagnostics={})
    old, new = before.table("person"), after.table("person")
    copy = old["person_support_clone_index"].eq(1).to_numpy()
    for c in new.columns:
        a, b = new.loc[copy, c].to_numpy(), old.loc[copy, c].to_numpy()
        assert a.dtype == b.dtype and (a.tolist() == b.tolist() if a.dtype.hasobject else a.tobytes() == b.tobytes()), c
    hand = pd.DataFrame([by_hand(*row[1:]) for row in table.itertuples(index=False)])
    want = [hand["private"] * 0.59, hand["private"] * 0.41, hand["public"] * 0.59, hand["public"] * 0.41, hand["federal"] * 0.59, hand["estate"]]
    source = old.loc[~copy, "person_source_id"].to_numpy() - 1 if "person_source_id" in old else np.arange(len(table))
    for c, amount in zip(LINES, want, strict=True):
        np.testing.assert_allclose((new.loc[~copy, c] - old.loc[~copy, c]).to_numpy(), amount.to_numpy()[source], atol=1e-9)
    assert (new["taxable_federal_pension_income"][~copy] - old["taxable_federal_pension_income"][~copy] <= new["taxable_public_pension_income"][~copy] - old["taxable_public_pension_income"][~copy] + 1e-9).all()


def test_older_means_none_of_the_eight_names():
    whole = frame(people())
    person = whole.table("person")
    eight = [*RAW, "financial_assistance", "survivor_benefits"]
    assert set(us_inputs_older_files_lack(whole.replace_tables(person=person.drop(columns=eight)))) == set(eight[-2:])
    for name in eight:
        assert us_inputs_older_files_lack(whole.replace_tables(person=person.drop(columns=[x for x in eight if x != name]))) == {}


def test_point_1_the_snap_fill_adds_up_every_money_income_the_file_carries():
    """Fails at 747cd29ec2, by reading: this is the P2."""
    assert {"financial_assistance", "survivor_benefits"} <= set(SNAP_FILL_INCOME_COLUMNS)
