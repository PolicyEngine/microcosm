"""The county rows on the cross-grain model are the rows the tool made.

microcosm#1760 runs three county passes of the ACS local release on the
shared cross-grain operator (``microcosm.build.cross_grain``), through
``microcosm.build.us_runtime.target_nesting``: the county populations
(the tool's ``with_county_populations``), and the county SOI rows and the
county household rows, which the compile's one call makes from the county
facts (the county tier of ``nest_soi_levels``). These tests hold them to
verbatim copies of the code they replace
(``test_support/microcosm_build/us_target_nesting_reference.py``) on seeded
random blocks: the same specs in the same order, the same parent, value before
and members under the operator's metadata keys, and the same receipt. Where
the old code refused, the new code refuses: with the same text when the
adapter refuses, and with the operator's text when the operator does.

The county tier reads its counties from the facts' ACS households table and
makes the SOI rows and the households rows together, where the old code read
the ladder's counties and made each family alone. So the tier runs here on
the old inputs through ``test_support/microcosm_build/us_county_tier.py``,
which adds only what the tier reads in addition. The old rows carried the
ladder populations of the county hold-out's baseline; the tool now adds them
to the hold-out records (``attach_county_populations``), and a test below
holds those to the old values.

Until the feed re-pin (microcosm#1760, step 3) each pass kept the old code's
summation and residual steps through a declared allocator, so the values were
the same bit for bit. The allocators went with the re-pin, as ruled: the
operator's own rule divides every control (each row times the control over
the rows' sum). So a value, and a float the receipt computes from values, is
held to the old one within a relative 1e-12 (the last bits); every other field
is held exactly.

The seeded blocks are synthetic. Two tests at the end read the real inputs:
the pinned feed, the pinned PUMA ladder and the pinned county facts file
(``us/chronicle_county_facts.json``). They hold the county rows of those
inputs to the old code in the same way, and they pin the bytes of the rows.
They run only
when ``MICROCOSM_US_CHRONICLE_FACTS``, ``MICROCOSM_US_PUMA_LADDER_ARTIFACT``
and ``MICROCOSM_US_CHRONICLE_COUNTY_FACTS`` name those files, because the
county facts file (922 MB) is not a test input on every machine.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build.cross_grain import (
    CONTROL_KEY,
    MEMBERS_KEY,
    PARENT_KEY,
    VALUE_BEFORE_KEY,
)
from microcosm.build.us_runtime import cross_grain_declarations as declarations
from microcosm.build.us_runtime import target_nesting
from microcosm.calibrate import (
    CalibrationHierarchy,
    HierarchyCategory,
    HierarchyGeography,
    HierarchyNode,
    TargetSpec,
)
from test_support.microcosm_build import us_county_tier as tier
from test_support.microcosm_build import us_population_tier
from test_support.microcosm_build import us_target_nesting_reference as reference
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
SEEDS = range(120)
#: County SOI measures: the two every state must carry, and two optional ones.
_SOI_MEASURES = (
    "return_count",
    "adjusted_gross_income",
    "wages_salaries_amount",
    "taxable_interest_amount",
)


@pytest.fixture(scope="module")
def local_tool():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_acs_local_release_nesting_county", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def county(local_tool):
    return local_tool.county_surface


#: How far a value may move from the old code's: its last bits.
_REL = 1e-12


def _close(new, old) -> bool:
    """Equal, but a float within ``_REL`` of the other (recursively)."""

    if isinstance(new, float) and isinstance(old, float):
        if math.isnan(new) or math.isnan(old):
            return math.isnan(new) and math.isnan(old)
        return math.isclose(new, old, rel_tol=_REL, abs_tol=1e-300)
    if isinstance(new, dict) and isinstance(old, dict):
        return list(new) == list(old) and all(_close(new[key], old[key]) for key in new)
    if isinstance(new, list | tuple) and isinstance(old, list | tuple):
        return len(new) == len(old) and all(
            _close(a, b) for a, b in zip(new, old, strict=True)
        )
    return new == old


_OLD_KEYS = "state_county_"
_NEW_KEYS = "cross_grain_"
#: The ladder populations that an old county row carried, for the county
#: hold-out's baseline. The tool adds them to the hold-out records now.
_POPULATION_KEYS = ("county_population", "state_population")


def _plain_image(spec, prefix: str) -> tuple:
    """Everything a saved spec holds but its nesting keys, with its value.

    The fields are a plain target's: a row of the one call also holds its
    source value and its rescales, which the saved registry does not
    (:func:`microcosm.build.target_adjustments.saved`).
    """

    fields = {
        field.name: getattr(spec, field.name)
        for field in dataclasses.fields(TargetSpec)
    }
    return (
        float(spec.value),
        [
            item
            for item in spec.metadata.items()
            if not item[0].startswith(prefix) and item[0] not in _POPULATION_KEYS
        ],
        {
            name: value
            for name, value in fields.items()
            if name not in ("value", "metadata")
        },
    )


def _old_nesting(spec) -> tuple | None:
    """What the old keys say: (parent, value before, members)."""

    metadata = spec.metadata
    if "state_county_parent_target_name" not in metadata:
        assert not any(key.startswith(_OLD_KEYS) for key in metadata), spec.name
        return None
    return (
        metadata["state_county_parent_target_name"],
        metadata["state_county_source_value"],
        metadata.get("state_county_cell_members"),
    )


def _new_nesting(spec) -> tuple | None:
    """The same three things from the operator's keys."""

    metadata = spec.metadata
    if CONTROL_KEY not in metadata:
        assert not any(key.startswith(_NEW_KEYS) for key in metadata), spec.name
        return None
    return (
        metadata[PARENT_KEY],
        metadata[VALUE_BEFORE_KEY],
        metadata.get(MEMBERS_KEY),
    )


def _receipt_image(receipt: dict, *, old: bool) -> dict:
    """The receipt without what only one side writes.

    The old blocks hold ``share_sum``, the float sum of the shares (one, or
    one bit from it), and the old SOI receipt names the mode (``soi_mode``),
    which the tool's receipt adds now. The new receipt names its declared
    bridge, its bound and the legs it unbound under ``bridge``.
    """

    image = {
        key: value
        for key, value in receipt.items()
        if key != "bridge" and not (old and key == "soi_mode")
    }
    if old:
        image["blocks"] = [
            {key: value for key, value in block.items() if key != "share_sum"}
            for block in receipt["blocks"]
        ]
    return json.loads(json.dumps(image))


def _assert_same_surface(new, old, pass_id: str, seed: int) -> None:
    assert _close(
        [(_plain_image(spec, _NEW_KEYS), _new_nesting(spec)) for spec in new.specs],
        [(_plain_image(spec, _OLD_KEYS), _old_nesting(spec)) for spec in old.specs],
    ), seed
    assert _close(
        _receipt_image(new.receipt, old=False), _receipt_image(old.receipt, old=True)
    ), seed
    assert new.receipt["bridge"]["bridge_id"] == pass_id
    assert new.receipt["bridge"]["unbound"] == []


def _assert_same_refusal(new: tuple, old: tuple, seed: int) -> bool:
    """Both refuse. True when the text is the old text.

    The operator checks the members of a block after the adapter's own
    checks. So for inputs with two defects, where the old code named the
    block that is not complete, the new code can name the other defect.
    """

    assert new[0] == old[0] == "refused", (seed, new[1], old[1])
    if new[1] == old[1]:
        return True
    assert new[1].startswith("cross-grain ") or old[1].startswith(
        "Incomplete county SOI block"
    ), (seed, new[1], old[1])
    return False


def _outcome(function, *args, **kwargs):
    try:
        result = function(*args, **kwargs)
    except ValueError as error:
        return ("refused", str(error))
    return ("result", result)


def _county_codes(rng, *, hawaii: bool) -> dict[int, float]:
    """Counties of one to four states with their ladder populations."""

    populations: dict[int, float] = {}
    # State codes with a Census name. Hawaii (15) enters only as the
    # declared combined-cell case below.
    candidates = np.setdiff1d(np.arange(1, 57), [3, 7, 14, 15, 43, 52])
    states = sorted(rng.choice(candidates, size=int(rng.integers(1, 5)), replace=False))
    for state in states:
        for index in range(int(rng.integers(1, 9))):
            populations[int(state) * 1000 + 2 * index + 1] = float(
                rng.lognormal(mean=10.0, sigma=1.5)
            )
    if hawaii:
        populations.update({15001: 200.0, 15003: 1000.0, 15005: 80.0, 15009: 160.0})
    return dict(sorted(populations.items()))


# ---------------------------------------------------------------------------
# County populations (issue row 8)
# ---------------------------------------------------------------------------


def _ladder(seed: int):
    rng = np.random.default_rng(seed)
    populations = _county_codes(rng, hawaii=False)
    overlap_county, overlap_population, overlap_puma = [], [], []
    for code in populations:
        for piece in range(int(rng.integers(1, 5))):
            overlap_county.append(code)
            overlap_puma.append(code * 100 + piece)
            value = float(rng.lognormal(mean=8.0, sigma=2.0))
            if rng.random() < 0.3:
                value = float(round(value))
            if rng.random() < 0.05:
                value = 0.0
            overlap_population.append(value)
    states = sorted({code // 1000 for code in populations})
    hazard = rng.random()
    if hazard > 0.95:
        # A county whose state has no total, or a state with no county.
        overlap_county.append(57001)
        overlap_puma.append(5700100)
        overlap_population.append(10.0)
    puma = np.asarray([state * 100_000 + 1 for state in states])
    puma_population = rng.lognormal(mean=13.0, sigma=1.0, size=len(states))
    if 0.90 < hazard <= 0.95:
        puma_population[0] = 0.0
    order = rng.permutation(len(overlap_county))
    ladder = SimpleNamespace(
        puma=puma,
        puma_population=puma_population,
        county_overlap_puma=np.asarray(overlap_puma)[order],
        county_overlap_county=np.asarray(overlap_county)[order],
        county_overlap_population=np.asarray(overlap_population)[order],
    )
    given = (
        {}
        if rng.random() < 0.5
        else {
            "state": {
                int(state): float(rng.lognormal(mean=13.0, sigma=1.0))
                for state in states
            },
            "cd": {int(states[0]) * 100 + 1: 5.0},
        }
    )
    return ladder, given


def test_county_populations_are_the_ladder_overlaps_on_random_ladders(county) -> None:
    """The tool gives the compile the ladder's own county counts: each county
    is the sum of its overlaps (decision 4 of microcosm#1760). The compile
    divides each state's Census total by them."""

    cells = 0
    for seed in SEEDS:
        ladder, given = _ladder(seed)
        codes = np.asarray(ladder.county_overlap_county)
        values = np.asarray(ladder.county_overlap_population, dtype=float)
        result = county.with_county_populations(ladder, given, ["county"])
        assert result["county"] == {
            int(code): math.fsum(values[codes == code]) for code in np.unique(codes)
        }, seed
        # The other levels pass through, and the given ones do not change.
        assert {key: cells for key, cells in result.items() if key != "county"} == (
            given
        )
        assert "county" not in given
        cells += len(result["county"])
        # Without the county level the populations pass through untouched.
        assert county.with_county_populations(ladder, given, ["state", "cd"]) is given
    assert cells >= 1_000


def test_the_compiled_county_populations_are_the_old_rows_on_random_ladders(
    county,
) -> None:
    """The old code gave each county its ladder share of a state total. The
    compile gives it the same share of the state's Census total (decision 4
    of microcosm#1760), so on the same state totals its county rows are the
    old rows, to the last bits. Each state total here is the state's ladder
    total times a factor near one, inside the declared band of the
    population bridges."""

    compared = cells = 0
    for seed in SEEDS:
        ladder, _given = _ladder(seed)
        raw = county.with_county_populations(ladder, {}, ["county"])["county"]
        blocks = defaultdict(list)
        for code, value in raw.items():
            blocks[code // 1000].append(value)
        # County 57001 names no state, and a state of no population has no
        # share: the old code refused both, and the compile refuses them too.
        if 57 in blocks or any(math.fsum(block) <= 0 for block in blocks.values()):
            continue
        rng = np.random.default_rng(seed + len(SEEDS))
        totals = {
            state: math.fsum(block) * float(rng.uniform(0.85, 1.15))
            for state, block in sorted(blocks.items())
        }
        old = reference.with_county_populations(ladder, {"state": totals}, ["county"])
        rows = us_population_tier.population_rows(totals, counties=raw)
        new = {code: rows[("county", code)].value for code in old["county"]}
        assert set(new) == set(raw)
        for code, value in old["county"].items():
            assert math.isclose(new[code], value, rel_tol=_REL), (seed, code)
        compared += 1
        cells += len(new)
    assert compared >= 90 and cells >= 1_000


# ---------------------------------------------------------------------------
# County SOI shares (issue row 6)
# ---------------------------------------------------------------------------


def _hierarchy(name: str, state: str) -> CalibrationHierarchy:
    provider = HierarchyNode("irs_soi", "IRS Statistics of Income")
    return CalibrationHierarchy(
        provider=provider,
        category=HierarchyCategory("irs_soi.returns", "Returns", provider.id),
        geography=HierarchyGeography(f"0400000US{state}", f"State {state}", "state"),
        dimensions=(),
        target=HierarchyNode(name, f"State {state} {name}"),
    )


def _state_spec(measure, value, *, state, with_hierarchy, **metadata):
    variable = "count" if measure == "return_count" else measure
    name = f"state.{state}.{measure}"
    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=value,
        period=2024,
        source="fixture state SOI",
        family="irs_soi",
        metadata={
            "ledger_geography_level": "state",
            "ledger_layout_record_set_spec_id": (
                "irs_soi.historic_table_2.state_broad_totals.v1"
            ),
            "state_fips": state,
            "source_measure_id": measure,
            "source_period": "2022",
            "ledger_measure_unit": "count" if measure == "return_count" else "usd",
            "variable": variable,
            "source_variable": variable,
            "measure_mode": "sum",
            "agi_lower_bound": "-inf",
            "agi_upper_bound": "inf",
            "filing_status": "All",
            **metadata,
        },
        hierarchy=_hierarchy(name, state) if with_hierarchy else None,
    )


def _soi_fact(code: int, measure: str, value: float, *, unit=None, with_layout=True):
    fact = {
        "geography": {
            "id": f"0500000US{code:05d}",
            "level": "county",
            "name": f"County {code:05d}",
            "vintage": "2022",
        },
        "period": {"type": "tax_year", "value": 2022},
        "observed_measure": {
            "source_measure_id": measure,
            "source_name": "irs_soi",
            "unit": unit or ("count" if measure == "return_count" else "usd"),
        },
        "dimensions": {"filing_status": "all", "income_range": "all"},
        "value": value,
    }
    if with_layout:
        fact["layout"] = {
            "record_set_spec_id": "irs_soi.county_totals.v1",
            "groupby_value_id": f"{code:05d}",
        }
    return fact


def _soi_inputs(seed: int):
    """State parents, county facts and populations, with the hard cases."""

    rng = np.random.default_rng(seed)
    hawaii = rng.random() < 0.25
    populations = _county_codes(rng, hawaii=hawaii)
    states = sorted({code // 1000 for code in populations})
    measures = list(_SOI_MEASURES[:2]) + [
        measure for measure in _SOI_MEASURES[2:] if rng.random() < 0.6
    ]
    hazard = rng.random()
    parents, facts = [], []
    for state in states:
        codes = [code for code in populations if code // 1000 == state]
        for measure in measures:
            if measure not in _SOI_MEASURES[:2] and rng.random() < 0.2:
                continue  # an optional measure with no state parent here
            parents.append(
                _state_spec(
                    measure,
                    float(rng.lognormal(mean=14.0, sigma=1.0)),
                    state=f"{state:02d}",
                    with_hierarchy=rng.random() < 0.7,
                )
            )
            values = rng.lognormal(mean=9.0, sigma=2.0, size=len(codes))
            if rng.random() < 0.4:
                values = np.round(values)
            if len(codes) > 2 and rng.random() < 0.3:
                values[int(rng.integers(len(codes)))] = values.max()  # a tie
            if rng.random() < 0.2:
                values[int(rng.integers(len(codes)))] = 0.0
            if 0.86 < hazard <= 0.89 and rng.random() < 0.3:
                values[:] = 0.0  # no positive share denominator
            for code, value in zip(codes, values.tolist(), strict=True):
                if code == 15005:
                    continue  # absent from the SOI file: a declared combined cell
                unit = (
                    "returns" if 0.89 < hazard <= 0.92 and rng.random() < 0.05 else None
                )
                facts.append(
                    _soi_fact(
                        code, measure, value, unit=unit, with_layout=rng.random() < 0.9
                    )
                )
        # An AGI-band parent is no broad parent: it is passed over.
        if rng.random() < 0.3:
            parents.append(
                _state_spec(
                    "return_count",
                    7.0,
                    state=f"{state:02d}",
                    with_hierarchy=False,
                    agi_lower_bound="100000",
                )
            )
    if 0.92 < hazard <= 0.95 and facts:
        del facts[int(rng.integers(len(facts)))]  # a county absent from a block
    if 0.95 < hazard <= 0.97 and facts:
        facts.append(dict(facts[0]))  # a duplicate fact
    if hazard > 0.97:
        parents = [spec for spec in parents if "adjusted_gross" not in spec.name][:-1]
    # A fact of another source is not a county SOI fact.
    facts.append({"observed_measure": {"source_name": "census_acs"}})
    order = rng.permutation(len(facts))
    return parents, [facts[index] for index in order], populations


def test_the_county_soi_surface_is_the_old_surface_on_random_blocks(county) -> None:
    outcomes = {"result": 0, "refused": 0}
    texts = {True: 0, False: 0}
    refusals: set[str] = set()
    rows = combined = 0
    for seed in SEEDS:
        parents, facts, populations = _soi_inputs(seed)
        # The old code had no bound, and the draws make random factors: the
        # bound is off here and has its own test below.
        new = _outcome(
            tier.soi_surface,
            parents,
            facts,
            populations,
            factor_band=math.inf,
        )
        old = _outcome(reference.state_county_soi_surface, parents, facts, populations)
        assert new[0] == old[0], (seed, new[1], old[1])
        outcomes[new[0]] += 1
        if new[0] == "refused":
            texts[_assert_same_refusal(new, old, seed)] += 1
            refusals.add(" ".join(old[1].split(" ")[:3]))
            continue
        _assert_same_surface(new[1], old[1], declarations.COUNTY_SOI, seed)
        rows += new[1].receipt["county_targets"]
        combined += len(new[1].receipt["combined_cells"])
    assert outcomes["result"] >= 80 and outcomes["refused"] >= 10
    assert len(refusals) >= 4
    # A county absent from a block is the operator's refusal. The others are
    # the adapter's, with their old text.
    assert min(texts.values()) >= 2
    assert rows >= 2_000 and combined >= 10


def test_a_combined_cell_other_than_the_declared_one_is_the_old_refusal(county) -> None:
    parents, facts, populations = _soi_inputs(3)
    for cells in ({1001: 1001}, {1001: 2001}, {1003: 1001, 1001: 1005}):
        new = _outcome(
            tier.soi_surface,
            parents,
            facts,
            populations,
            combined_cells=cells,
        )
        old = _outcome(
            reference.state_county_soi_surface,
            parents,
            facts,
            populations,
            combined_cells=cells,
        )
        assert new == old and new[0] == "refused"


def _banded_case(factors: dict[str, tuple[float, float]]):
    """States with two counties each; a state's factors for the two measures."""

    parents, facts, populations = [], [], {}
    for state, by_measure in factors.items():
        codes = [int(state) * 1000 + 1, int(state) * 1000 + 3]
        populations.update(dict.fromkeys(codes, 50.0))
        for measure, factor in zip(_SOI_MEASURES[:2], by_measure, strict=True):
            parents.append(
                _state_spec(measure, 100.0 * factor, state=state, with_hierarchy=False)
            )
            facts += [
                _soi_fact(codes[0], measure, 30.0),
                _soi_fact(codes[1], measure, 70.0),
            ]
    return parents, facts, dict(sorted(populations.items()))


def test_a_state_off_the_median_factor_loses_its_county_rows(county) -> None:
    """The bound of the county bridge is the district bridge's: 1.25, unbind."""

    assert county.COUNTY_SOI_FACTOR_BAND == 1.25
    # Every state is 1.12 times its county file, as an aged amount is. State
    # 05 is 2.0 times it for adjusted gross income only.
    factors = {state: (1.0, 1.12) for state in ("01", "02", "04", "05", "06")}
    factors["05"] = (1.0, 2.0)
    parents, facts, populations = _banded_case(factors)
    surface = tier.soi_surface(parents, facts, populations)
    bridge = surface.receipt["bridge"]
    assert bridge["bridge_id"] == declarations.COUNTY_SOI
    assert (bridge["max_factor_shift"], bridge["min_factor_shift"]) == (0.25, -0.2)
    assert (bridge["shift_around"], bridge["out_of_bound"]) == ("median", "unbind")
    (unbound,) = bridge["unbound"]
    assert unbound == {
        "state_fips": "05",
        "concept": "adjusted_gross_income",
        "parent": "state.05.adjusted_gross_income",
        "factor": pytest.approx(2.0),
        "counties": 2,
    }
    # The leg's county rows are off the surface. Every other row is bound,
    # and a shared factor of 1.12 is no shift at all.
    by_parent: dict[str, list[float]] = {}
    for spec in surface.specs:
        by_parent.setdefault(spec.metadata[PARENT_KEY], []).append(spec.value)
    assert "state.05.adjusted_gross_income" not in by_parent
    assert len(by_parent) == 2 * 5 - 1 and len(surface.specs) == 2 * (2 * 5 - 1)
    assert by_parent["state.05.return_count"] == pytest.approx([30.0, 70.0])
    assert by_parent["state.06.adjusted_gross_income"] == pytest.approx([33.6, 78.4])
    assert surface.receipt["county_targets"] == 18
    assert len(surface.receipt["blocks"]) == 9

    # A state that is off in both measures loses all its county rows. Its
    # counties are named in the receipt, so the surface is not refused.
    factors["05"] = (0.5, 2.0)
    parents, facts, populations = _banded_case(factors)
    surface = tier.soi_surface(parents, facts, populations)
    assert [
        (row["state_fips"], row["concept"])
        for row in surface.receipt["bridge"]["unbound"]
    ] == [("05", "adjusted_gross_income"), ("05", "return_count")]
    assert not [spec for spec in surface.specs if spec.metadata["state_fips"] == "05"]

    # With the bound off, every leg is divided from its state row.
    surface = tier.soi_surface(parents, facts, populations, factor_band=math.inf)
    assert surface.receipt["bridge"]["unbound"] == []
    assert surface.receipt["bridge"]["max_factor_shift"] is None
    assert len(surface.specs) == 2 * 2 * 5


def test_a_state_row_at_a_newer_national_level_pairs_by_its_own_tax_year(
    county,
) -> None:
    """A state row that took the level of a newer national control sits at
    that control's period (decision 2 of microcosm#1760). Its shares are of
    its own tax year, so that year pairs it with the county file."""

    factors = {state: (1.0, 1.12) for state in ("01", "02", "04")}
    parents, facts, populations = _banded_case(factors)
    plain = tier.soi_surface(parents, facts, populations)

    def at_2023(spec, **more):
        metadata = {**spec.metadata, "source_period": "2023", **more}
        return dataclasses.replace(spec, metadata=metadata)

    moved = [
        at_2023(spec, uprating_from_period="2022", uprating_to_period="2023")
        for spec in parents
    ]
    surface = tier.soi_surface(moved, facts, populations)
    assert [(spec.name, spec.value) for spec in surface.specs] == [
        (spec.name, spec.value) for spec in plain.specs
    ]
    assert len(surface.specs) == 2 * 2 * 3
    # A state row of 2023 with no older tax year of its own is a row of
    # another year than the county file: no county row is made from it.
    with pytest.raises(ValueError, match="2023"):
        tier.soi_surface([at_2023(spec) for spec in parents], facts, populations)


# ---------------------------------------------------------------------------
# County households (issue row 7)
# ---------------------------------------------------------------------------


def _acs_fact(code: int, measure: str, value, *, statistic=None, name=None):
    return {
        "geography": {
            "id": f"0500000US{code:05d}",
            "level": "county",
            **({} if name is None else {"name": name}),
            "vintage": "2024",
        },
        "observed_measure": {
            "source_measure_id": measure,
            "source_name": "census_acs",
            "unit": "count",
        },
        "dimensions": {
            "statistic": statistic
            or ("estimate" if measure.endswith("E") else "margin_of_error")
        },
        "period": {"type": "calendar_year", "value": 2024},
        "value": value,
        "layout": {"groupby_value_id": f"{code:05d}"},
    }


def _acs_inputs(seed: int):
    rng = np.random.default_rng(seed)
    populations = _county_codes(rng, hawaii=False)
    hazard = rng.random()
    facts = []
    for code in populations:
        households = float(round(rng.lognormal(mean=8.0, sigma=2.0)))
        if rng.random() < 0.1:
            households = 0.0
        if 0.90 < hazard <= 0.94:
            households = 0.0  # no positive share denominator
        name = None if rng.random() < 0.2 else f"Fixture County {code:05d}"
        facts.append(_acs_fact(code, "B11001_001E", households, name=name))
        if rng.random() < 0.7:
            facts.append(_acs_fact(code, "B11001_001M", max(1.0, households * 0.05)))
        # Another ACS measure is not the households measure.
        facts.append(_acs_fact(code, "B01003_001E", households * 2.5))
    if 0.94 < hazard <= 0.97:
        del facts[0]  # an incomplete inventory
    if 0.97 < hazard <= 0.985:
        facts.append(_acs_fact(56999, "B11001_001E", 5.0))  # outside the ladder
    if hazard > 0.985:
        # A state code with no Census name, between two states that have one.
        populations[14001] = 10.0
        populations = dict(sorted(populations.items()))
        facts.append(_acs_fact(14001, "B11001_001E", 5.0))
    order = rng.permutation(len(facts))
    return [facts[index] for index in order], populations


def _households(county, facts, populations, **kwargs):
    """The tier's households rows, after the tool's check of the ladder."""

    return tier.households_surface(
        facts,
        populations,
        require_boundaries=county.require_county_boundaries,
        **kwargs,
    )


def test_the_county_household_surface_is_the_old_surface_on_random_blocks(
    county,
) -> None:
    outcomes = {"result": 0, "refused": 0}
    rows = 0
    for seed in SEEDS:
        facts, populations = _acs_inputs(seed)
        period = 2024 if seed % 3 else 2026
        new = _outcome(_households, county, facts, populations, period=period)
        old = _outcome(
            reference.acs_household_surface, facts, populations, period=period
        )
        assert new[0] == old[0], (seed, new[1], old[1])
        outcomes[new[0]] += 1
        if new[0] == "refused":
            # Each household refusal is the old text: the tier's, or the
            # tool's check of the ladder for an incomplete inventory.
            assert _assert_same_refusal(new, old, seed), seed
            continue
        _assert_same_surface(new[1], old[1], declarations.COUNTY_ACS_HOUSEHOLDS, seed)
        rows += new[1].receipt["county_targets"]
    assert outcomes["result"] >= 90 and outcomes["refused"] >= 5
    assert rows >= 1_000


def test_household_refusals_come_in_state_order_as_before(county) -> None:
    """A state with no Census name is refused before a later state's zero sum."""

    populations = {14001: 10.0, 34001: 10.0}
    facts = [
        _acs_fact(14001, "B11001_001E", 5.0),
        _acs_fact(34001, "B11001_001E", 0.0),
    ]
    new = _outcome(_households, county, facts, populations)
    old = _outcome(reference.acs_household_surface, facts, populations)
    assert new == old == ("refused", "State 14 has no Census state name.")
    # The other way round, the zero sum of the earlier state comes first.
    populations = {1001: 10.0, 14001: 10.0}
    facts = [
        _acs_fact(1001, "B11001_001E", 0.0),
        _acs_fact(14001, "B11001_001E", 5.0),
    ]
    new = _outcome(_households, county, facts, populations)
    old = _outcome(reference.acs_household_surface, facts, populations)
    assert new == old and "no positive share denominator" in new[1]


# ---------------------------------------------------------------------------
# What the wrappers keep, and the operator's receipts
# ---------------------------------------------------------------------------


def test_the_helpers_the_tool_keeps_by_name_are_the_adapters(county) -> None:
    assert (
        county.COUNTY_PREFIX == target_nesting.COUNTY_PREFIX == reference.COUNTY_PREFIX
    )
    assert county.PUERTO_RICO_STATE == reference.PUERTO_RICO_STATE
    assert county._hierarchy is target_nesting.county_hierarchy
    assert county.cell_members is target_nesting.cell_members
    assert county.county_code_of is target_nesting.county_code_of
    assert county._broad_parent is target_nesting.is_broad_state_parent
    # The moved helpers give what the old ones gave.
    spec = _state_spec("return_count", 5.0, state="06", with_hierarchy=True)
    assert county._hierarchy("n", "06001", parent=spec) == reference._hierarchy(
        "n", "06001", parent=spec
    )
    assert county._hierarchy("n", "06001") == reference._hierarchy("n", "06001")
    assert county.acs_households_parent_name(6) == reference.acs_households_parent_name(
        6
    )
    assert county.cell_members({"county_fips": "15009"}) == [15009]
    # The members of a combined cell, under the operator's key.
    combined = {"county_fips": "15009", MEMBERS_KEY: "15005,15009"}
    assert county.cell_members(combined) == reference.cell_members(
        {"county_fips": "15009", "state_county_cell_members": "15005,15009"}
    )


def test_the_tool_gives_the_hold_out_records_the_old_populations(county) -> None:
    """The old rows carried the ladder populations of the hold-out baseline.

    The tool adds them to the role records of the compiled rows now
    (``attach_county_populations``): the same floats for each SOI row (a
    combined cell sums its counties) and each households county row, and
    none for a households state row, as before.
    """

    args = SimpleNamespace(soi_mode=county.SOI_MODE)
    checked = 0
    for seed in SEEDS[:40]:
        parents, facts, populations = _soi_inputs(seed)
        old = _outcome(reference.state_county_soi_surface, parents, facts, populations)
        if old[0] == "refused":
            continue
        acs_facts = [
            tier.households_fact(code, float(code % 97 + 1)) for code in populations
        ]
        old_acs = reference.acs_household_surface(acs_facts, populations)
        new_soi, new_acs = tier.tier(
            parents, [*facts, *acs_facts], factor_band=math.inf
        )
        for old_rows, new_rows in (
            (old[1].specs, new_soi.specs),
            (old_acs.specs, new_acs.specs),
        ):
            records = [county.target_record(spec) for spec in new_rows]
            county.attach_county_populations(records, {"county": populations}, args)
            for record, spec in zip(records, old_rows, strict=True):
                assert record["name"] == spec.name
                for key in _POPULATION_KEYS:
                    old_value = spec.metadata.get(key)
                    assert record.get(key) == (
                        None if old_value is None else float(old_value)
                    ), (seed, spec.name, key)
                    checked += old_value is not None
    assert checked >= 1_000
    # Another mode's records are left as they are.
    records = [{"geography_level": "county", PARENT_KEY: "p", "county_fips": "01001"}]
    county.attach_county_populations(
        records, {"county": {}}, SimpleNamespace(soi_mode="state")
    )
    assert "county_population" not in records[0]


def test_each_county_pass_records_the_operators_receipt(county) -> None:
    """The one call with both county bridges."""

    def first_accepted(inputs, function):
        """The first seeded inputs that are accepted."""

        for seed in SEEDS:
            arguments = inputs(seed)
            if _outcome(function, *arguments)[0] == "result":
                return arguments
        raise AssertionError("no seed was accepted")

    ladder, given = _ladder(0)
    parents, facts, populations = first_accepted(_soi_inputs, tier.soi_surface)
    recorded = target_nesting.start_nesting_receipts()
    try:
        # The tool's county populations run no pass: the compile divides the
        # state totals by them (microcosm#1760, decision 4).
        county.with_county_populations(ladder, given, ["county"])
        soi, households = tier.tier(
            parents,
            [*facts, *(tier.households_fact(code) for code in populations)],
        )
    finally:
        target_nesting.stop_nesting_receipts()
    assert [entry["pass"] for entry in recorded] == [target_nesting.SOI_LEVELS]
    # Every pass divides its controls by the operator's own rule.
    assert not [entry for entry in recorded if "allocator" in entry]
    groups = recorded[0]["operator_receipt"]["groups"]
    legs = {
        bridge: [
            leg
            for group in groups
            if group["bridge_id"].split(":")[0] == bridge
            for leg in group["legs"]
        ]
        for bridge in (declarations.COUNTY_SOI, declarations.COUNTY_ACS_HOUSEHOLDS)
    }
    # One leg for each block of each family, and no group of another bridge.
    assert sum(map(len, legs.values())) == sum(len(group["legs"]) for group in groups)
    assert len(legs[declarations.COUNTY_SOI]) == len(soi.receipt["blocks"])
    assert len(legs[declarations.COUNTY_ACS_HOUSEHOLDS]) == len(
        households.receipt["blocks"]
    )
    assert {group["winning_grain"] for group in groups} == {"state"}
    # Each leg closed on its control.
    for leg in [leg for family in legs.values() for leg in family]:
        assert leg["new_total"] == pytest.approx(
            leg["old_total"] * leg["declared_factor"], rel=1e-12
        )
    # The surfaces' receipts do not hold the operator's receipt.
    assert "groups" not in soi.receipt and "groups" not in households.receipt


# ---------------------------------------------------------------------------
# The real inputs: the pinned feed, ladder and county facts
# ---------------------------------------------------------------------------

#: The household county columns: 2020 counties, and the 2023 county-equivalents
#: of the county facts (Connecticut's planning regions), which a full run uses.
_COUNTY_COLUMNS = ("county_fips", "county_fips_2023")
_COUNTY_FACTS_ENV = "MICROCOSM_US_CHRONICLE_COUNTY_FACTS"

#: The county rows on the pinned inputs: their counts, and the sha256 of the
#: rows as a registry file writes them (keys in insertion order), of the
#: populations (county code and the bits of the value) and of the receipts.
#: Measured on the code of microcosm#1760 after the feed re-pin, when the
#: allocators went, and again for decision 2: the state rows of the return
#: count and of adjusted gross income take the level of the newer national
#: control, so the county SOI rows under them move by the same factor.
#: Measured again for the move of the SOI state and county rows to tax year
#: 2023 (microcosm#1760): the county SOI rows are shares of the county file of
#: tax year 2023 times the state rows of that year, so their values and their
#: receipt move. The populations and the households keep their bytes.
#: Measured again when the county rows joined the compile's one call
#: (microcosm#1760): ``soi`` and ``households`` are the compile's rows and
#: receipts now. The SOI rows are divided from their state row before aging
#: and take its period keys as a district row does, so their values move in
#: the last bits, and their factor, uprating factor and key order are the
#: compile's. The households rows carry the aging keys of every compiled
#: target. They carry no population. The counts do not move.
#: The populations were measured again when the compile made the population
#: rows (decision 4 of microcosm#1760): each county row is the ladder's share
#: of its state's Census Vintage 2024 total, where it was a share of the
#: ladder's own 2020 state total. ``soi`` and ``households`` keep their bytes.
#: And again at the merge of main (microcosm#1528): the local compile holds
#: the Census Vintage 2025 state age groups, the newest estimate, so each state
#: total is their sum. ``soi`` and ``households`` keep their bytes.
#: Measured again for microcosm#1248 (16 December 2026): the version of
#: aging model 1.3.0 is in the aged rows' metadata, so the ``soi`` rows'
#: bytes move. Their count and receipt, the populations and the households
#: keep their bytes.
#: And again for aging model 1.4.0 (23 December 2026), for the same reason.
#: ``test_the_pinned_county_rows_are_the_old_rows`` holds the tier's rows to
#: the code before microcosm#1760, to the last bits, and
#: ``test_the_compiled_county_rows_are_the_tier_rows`` holds these rows to the
#: tier's.
PINNED_COUNTY_ROWS: dict[str, object] = {
    "population_county_fips": {
        "counties": 3143,
        "sha256": "c58ae29b40124c4411feec46f4f23018910cdbe320a36026bb229177dbcdd27c",
    },
    "population_county_fips_2023": {
        "counties": 3144,
        "sha256": "b9a4034dbef0a3cbbb80c2cac109f55ebf7829202fbfcea03d59107ae3ba0b42",
    },
    "soi": {
        "rows": 6286,
        "rows_sha256": "8c00beddbce897a8ae7267740be3a2fa76ea4a3c763c5953f06be24bd78b7425",
        "receipt_sha256": "b0c157ff2a0c4d193e333e3127381f23dc211903a9363aa0ae722974883c9387",
    },
    "households": {
        "rows": 3195,
        "rows_sha256": "8570623b3b2fd5e4eb405efd5d03c9815405b0253bd9b77058f92d89a2fa9d9c",
        "receipt_sha256": "8646315a07cb55789cb3a4d0c37fef0776d25d19f91096018a64fcc3fd73c01d",
    },
}
#: What the compile gives a county row that the tier alone, run on the
#: compiled state rows, does not: the factor of the one call, which is before
#: aging (the tier divides the aged state row); the child's own uprating
#: factor and no share-total record, as a district row
#: (``children_take_parent_periods``), where the tier copies its parent's;
#: and the aging keys of every compiled target, which the tier's households
#: rows lack.
_COMPILE_KEYS = frozenset(
    {
        "cross_grain_factor",
        "uprating_factor",
        "soi_share_total_source_record_id",
        "basis",
        "aged_to",
        "aging_factor",
        "aging_factor_source",
    }
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _rows_sha256(specs) -> str:
    return _sha256(json.dumps([spec.to_dict() for spec in specs], indent=1))


def _population_sha256(cells) -> str:
    return _sha256(
        json.dumps([[int(code), float(value).hex()] for code, value in cells.items()])
    )


def _at_their_own_tax_year(specs) -> list:
    """The state rows as the code before microcosm#1760 can read them.

    A state row that took the level of a newer national control (decision 2
    of microcosm#1760) sits at that control's period and carries the
    operator's keys of that pass. The old code pairs a state row with the
    county file by the row's period, and it knows no key of the operator. So
    such a row names the tax year of its own data here and carries none of
    those keys. Its value is the new one.
    """

    def plain(spec):
        metadata = {
            key: value
            for key, value in spec.metadata.items()
            if not key.startswith(_NEW_KEYS)
        }
        metadata["source_period"] = spec.metadata["uprating_from_period"]
        return dataclasses.replace(spec, metadata=metadata)

    return [
        plain(spec)
        if str(spec.metadata.get(CONTROL_KEY, "")).startswith(declarations.NATIONAL_SOI)
        else spec
        for spec in specs
    ]


@pytest.fixture(scope="module")
def pinned_county(local_tool):
    """The county rows on the pinned inputs: the compile's, the tier's and the old code's.

    The population rows of each county column are the population tier's on
    the run's Census state totals, beside the old code's on the same totals.
    """

    paths = {}
    for name, what in (
        ("MICROCOSM_US_CHRONICLE_FACTS", "the pinned feed"),
        ("MICROCOSM_US_PUMA_LADDER_ARTIFACT", "the pinned PUMA ladder"),
        (_COUNTY_FACTS_ENV, "the pinned county facts file"),
    ):
        value = os.environ.get(name, "")
        if not value or not Path(value).exists():
            pytest.skip(f"set {name} to {what}")
        paths[name] = Path(value)
    from microcosm.build.us_runtime.county_facts import load_us_county_facts
    from microcosm.build.us_runtime.puma_ladder import load_us_puma_ladder

    county = local_tool.county_surface
    ladder_path = paths["MICROCOSM_US_PUMA_LADDER_ARTIFACT"]
    ladder = load_us_puma_ladder(ladder_path)
    ladder_inputs = {
        column: local_tool.population_ladder_input(
            ladder_path, ["state", "county"], county_column=column
        )
        for column in _COUNTY_COLUMNS
    }
    # The loader refuses a file that is not the pinned one.
    loaded = load_us_county_facts(paths[_COUNTY_FACTS_ENV])
    # A run passes the ladder on the county facts' counties, and the compile
    # makes the population rows too (decision 4 of microcosm#1760).
    surface = local_tool.state_admin_surface(
        str(paths["MICROCOSM_US_CHRONICLE_FACTS"]),
        ["snap", "medicaid", "soi"],
        soi_mode=county.SOI_MODE,
        county_facts=loaded,
        population_ladder=ladder_inputs["county_fips_2023"],
        geographies=["state", "county"],
    )
    totals = surface.populations["state"]
    populations = {}
    for column in _COUNTY_COLUMNS:
        counties = ladder_inputs[column].counties
        # The population tier alone, on each state's Census total in the run
        # and the ladder's populations of this county column.
        rows = us_population_tier.population_rows(
            totals, districts=ladder_inputs[column].districts, counties=counties
        )
        new = {
            "state": {code: rows[("state", code)].value for code in sorted(totals)},
            "county": {code: rows[("county", code)].value for code in sorted(counties)},
        }
        # The code before microcosm#1760 on the same state totals.
        old = reference.with_county_populations(
            ladder, {"state": totals}, ["state", "county"], county_column=column
        )
        populations[column] = (new, old)
    state_specs, compiled = county.engine_and_county_specs(surface.registry.specs)
    facts = loaded.rows
    counties = surface.populations["county"]
    plain = _at_their_own_tax_year(state_specs)
    return SimpleNamespace(
        populations=populations,
        compiled_populations=surface.populations,
        # Old against new on the same state rows, which the old code can read.
        soi=(
            tier.soi_surface(plain, facts, counties),
            reference.state_county_soi_surface(plain, facts, counties),
        ),
        acs=(
            tier.households_surface(
                facts, counties, require_boundaries=county.require_county_boundaries
            ),
            reference.acs_household_surface(facts, counties),
        ),
        # The tier alone under the state rows as the compile gives them.
        tier=tier.tier(state_specs, facts),
        # The rows of a run: the compile's.
        compiled_soi=tuple(spec for spec in compiled if spec.family == "irs_soi"),
        compiled_acs=tuple(
            spec for spec in compiled if spec.family == county.ACS_HOUSEHOLDS_FAMILY
        ),
        receipts=surface.county_receipts,
    )


def test_the_pinned_county_rows_are_the_old_rows(pinned_county) -> None:
    """On the real inputs: the old rows and values, under the new keys."""

    # The population rows: the old values on each state's Census total.
    for column in _COUNTY_COLUMNS:
        new, old = pinned_county.populations[column]
        assert {level: set(cells) for level, cells in new.items()} == {
            level: set(cells) for level, cells in old.items()
        }, column
        assert _close(
            {
                level: {code: new[level][code] for code in cells}
                for level, cells in old.items()
            },
            old,
        ), column
    # A run's state and county population rows are the tier's on the county
    # facts' counties. The compile makes the district rows too.
    compiled = pinned_county.compiled_populations
    assert set(compiled) == {"state", "cd", "county"}
    assert {level: compiled[level] for level in ("state", "county")} == (
        pinned_county.populations["county_fips_2023"][0]
    )
    _assert_same_surface(*pinned_county.soi, declarations.COUNTY_SOI, 0)
    _assert_same_surface(*pinned_county.acs, declarations.COUNTY_ACS_HOUSEHOLDS, 0)
    # The declared bound of the county bridge unbinds no leg on these inputs
    # (``_assert_same_surface`` holds ``bridge.unbound`` empty).
    # Kalawao has no IRS row: one Maui cell stands for both counties in each
    # of the two measures, so the SOI rows are two fewer than two per county.
    soi, acs = pinned_county.soi[0], pinned_county.acs[0]
    combined = [spec for spec in soi.specs if MEMBERS_KEY in spec.metadata]
    assert {spec.metadata[MEMBERS_KEY] for spec in combined} == {"15005,15009"}
    assert len(soi.specs) == 2 * 3_144 - len(combined) == 6_286
    assert len(acs.specs) == 51 + 3_144


def test_the_compiled_county_rows_are_the_tier_rows(pinned_county) -> None:
    """A run's county rows are the tier's, to the last bits of their values.

    The compile divides each state row before aging, and aging moves the
    state row and its county rows by one factor. So each compiled row has the
    value of the tier's row under the aged state row within the last bits,
    the same parent, value before and members, and the same metadata but the
    keys that the compile computes (``_COMPILE_KEYS``).
    """

    tier_soi, tier_acs = pinned_county.tier
    for compiled, alone in (
        (pinned_county.compiled_soi, tier_soi.specs),
        (pinned_county.compiled_acs, tier_acs.specs),
    ):
        assert [spec.name for spec in compiled] == [spec.name for spec in alone]
        for new, old in zip(compiled, alone, strict=True):
            assert math.isclose(new.value, old.value, rel_tol=_REL), new.name
            assert _new_nesting(new) == _new_nesting(old), new.name

            def kept(spec):
                return {
                    key: value
                    for key, value in spec.metadata.items()
                    if key not in _COMPILE_KEYS
                }

            assert kept(new) == kept(old), new.name
            assert dataclasses.replace(
                new, value=old.value, metadata=old.metadata
            ) == dataclasses.replace(old), new.name
    # The receipts are the tier's, but the sums of the SOI blocks, which the
    # compile takes before aging.
    assert pinned_county.receipts["households"] == tier_acs.receipt
    compiled_receipt = pinned_county.receipts["soi"]
    assert {
        key: value for key, value in compiled_receipt.items() if key != "blocks"
    } == {key: value for key, value in tier_soi.receipt.items() if key != "blocks"}
    assert _close(
        [
            {key: value for key, value in block.items() if key != "target_sum"}
            for block in compiled_receipt["blocks"]
        ],
        [
            {key: value for key, value in block.items() if key != "target_sum"}
            for block in tier_soi.receipt["blocks"]
        ],
    )


def test_the_pinned_county_rows_have_their_pinned_bytes(pinned_county) -> None:
    soi, acs = pinned_county.compiled_soi, pinned_county.compiled_acs
    measured = {
        **{
            f"population_{column}": {
                "counties": len(pinned_county.populations[column][0]["county"]),
                "sha256": _population_sha256(
                    pinned_county.populations[column][0]["county"]
                ),
            }
            for column in _COUNTY_COLUMNS
        },
        "soi": {
            "rows": len(soi),
            "rows_sha256": _rows_sha256(soi),
            "receipt_sha256": _sha256(
                json.dumps(pinned_county.receipts["soi"], indent=1)
            ),
        },
        "households": {
            "rows": len(acs),
            "rows_sha256": _rows_sha256(acs),
            "receipt_sha256": _sha256(
                json.dumps(pinned_county.receipts["households"], indent=1)
            ),
        },
    }
    assert measured == PINNED_COUNTY_ROWS
