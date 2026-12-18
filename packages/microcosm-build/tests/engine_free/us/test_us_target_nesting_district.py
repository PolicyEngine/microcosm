"""The district SOI rows on the cross-grain model follow the ruled rule.

The compile nests the IRS SOI rows of every level in one call of the shared
cross-grain operator (``microcosm.build.cross_grain``), through
``target_nesting.nest_soi_levels`` (microcosm#1760); every mode then only
selects. ``target_nesting.district_soi_surface`` runs the district tier of
that call alone, and the small cases here drive it. Since the feed re-pin to
Chronicle 13294b93 (step 3) the rule of 27 Nov 2026 holds:

- The Historic Table 2 state row is the parent of a district row on every
  surface that binds district rows (``state_cd`` and ``full``). The operator
  divides it among the district rows with its own rule: each row times the
  parent over the rows' sum. No allocator, and no sibling-ratio bridge.
- A concept that Historic Table 2 lacks in every state keeps the district
  file's own state row as its parent. A concept takes its parent from one
  source in every state.
- Historic Table 2 names the QBI deduction ``qbi_amount``/``qbi_claims``. The
  declared bridge selector pairs those ids with the district file's.
- A district row that is not of the district file has no bridge, and the
  call refuses it.

Until the re-pin these tests held the pass to the code it replaced, bit for
bit. The re-pin moves values by design, so they hold the rule itself: on
seeded random surfaces, on the hard cases, and on the pinned feed.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.cross_grain import (
    CONTROL_KEY,
    FACTOR_KEY,
    PARENT_KEY,
    VALUE_BEFORE_KEY,
)
from microcosm.build.us_runtime import cross_grain_declarations as declarations
from microcosm.build.us_runtime import target_nesting
from microcosm.calibrate import TargetSpec
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
_HT2 = "irs_soi.historic_table_2.state_broad_totals.v1"
_CD_FILE = "irs_soi.congressional_district_2022.all_returns.v1"
#: Measure -> (engine variable, measure mode).
_MEASURES = {
    "return_count": ("count", "sum"),
    "adjusted_gross_income": ("adjusted_gross_income", "sum"),
    "itemized_deductions_amount": ("itemized_deductions", "sum"),
    "net_capital_gain_amount": ("net_capital_gain", "sum"),
    "charitable_amount": ("charitable_deduction", "sum"),
    "qualified_business_income_deduction_amount": (
        "qualified_business_income_deduction",
        "sum",
    ),
    "qbi_amount": ("qualified_business_income_deduction", "sum"),
    "tax_filer_individual_count": ("count", "sum"),
}
#: The measure that some draws declare in the register of district measures
#: with no state parent. The declared register is empty since 7 December 2026
#: (microcosm#1760), so the draws declare their own entry: a measure in the
#: register leaves, and any other district concept with no parent refuses.
_UNPARENTED = "tax_filer_individual_count"
#: A concept that Historic Table 2 lacks in every state of a draw: its parent
#: is the district file's own state row.
_DISTRICT_FILE_ONLY = "charitable_amount"
#: The district file's id of the QBI deduction, and Historic Table 2's.
_QBI = ("qualified_business_income_deduction_amount", "qbi_amount")
SEEDS = range(160)
_REL = 1e-12


@pytest.fixture(scope="module")
def tool():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_acs_local_release_nesting_district", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _soi_spec(name, measure, value, *, level, record_set, state=None, district=None):
    variable, mode = _MEASURES[measure]
    metadata = {
        "ledger_geography_level": level,
        "ledger_layout_record_set_spec_id": record_set,
        "source_measure_id": measure,
        "variable": variable,
        "source_variable": variable,
        "measure_mode": mode,
        "agi_lower_bound": "-inf",
        "agi_upper_bound": "inf",
        "filing_status": "All",
    }
    if state is not None:
        metadata["state_fips"] = state
    if district is not None:
        metadata["congressional_district_geoid"] = district
    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=value,
        source="property",
        family="irs_soi",
        signed=value < 0,
        metadata=metadata,
    )


def _inputs(seed: int):
    """Compiled-looking SOI specs, a crosswalk, a band and a register, with
    the hard cases.

    Some draws are refused: an incomplete plan, a zero sum under a nonzero
    parent, a sign conflict. Some declare ``_UNPARENTED`` in the register of
    measures with no state parent, and give it no state row.
    """

    rng = np.random.default_rng(seed)
    states = [f"{10 + index:02d}" for index in range(int(rng.integers(1, 7)))]
    measures = ["return_count", "adjusted_gross_income", "itemized_deductions_amount"]
    measures += [
        measure
        for measure in (
            "net_capital_gain_amount",
            _DISTRICT_FILE_ONLY,
            _QBI[0],
            "tax_filer_individual_count",
        )
        if rng.random() < 0.6
    ]
    register = frozenset(
        [_UNPARENTED] if _UNPARENTED in measures and rng.random() < 0.5 else []
    )
    specs, crosswalk = [], []
    hazard = rng.random()
    for state in states:
        n_target = int(rng.integers(1, 6))
        roll = rng.random()
        if n_target <= 2 and roll < 0.3:
            # At-large on the source plan: the district rows stay off.
            source = [f"{state}00"]
        elif n_target == 1:
            # One current district made from two source districts: a kept
            # block of one row.
            source = [f"{state}01", f"{state}02"]
        else:
            source = [f"{state}{index + 1:02d}" for index in range(n_target)]
        districts = [f"{state}{index + 1:02d}" for index in range(n_target)]
        for position, target in enumerate(districts):
            origins = source if len(source) != n_target else [source[position]]
            crosswalk += [
                {
                    "source_geography_id": f"5001700US{origin}",
                    "target_geography_id": f"5001900US{target}",
                }
                for origin in origins
            ]
        for measure in measures:
            signed = measure == "net_capital_gain_amount"
            values = rng.lognormal(mean=10.0, sigma=1.5, size=n_target)
            if rng.random() < 0.3:
                values = np.round(values)
            if signed and rng.random() < 0.6:
                values[int(rng.integers(n_target))] *= -0.2
            district_sum = math.fsum(values.tolist())
            # The state level of the other file: a common gap, a small state
            # part, and now and then a state the two files disagree on.
            gap = 1.02 * float(rng.uniform(0.97, 1.03))
            if rng.random() < 0.08:
                gap *= float(rng.choice([0.5, 2.0]))
            ht2_value = district_sum * gap
            if hazard > 0.97 and rng.random() < 0.2:
                ht2_value = -abs(ht2_value) - 1.0  # a sign conflict
            unparented = measure in register
            if measure == _DISTRICT_FILE_ONLY:
                # Historic Table 2 lacks it: the district file's own state row.
                specs.append(
                    _soi_spec(
                        f"cdfile.{state}_total.{measure}",
                        measure,
                        district_sum * float(rng.uniform(0.99, 1.01)),
                        level="state",
                        record_set=_CD_FILE,
                        state=state,
                    )
                )
            elif not unparented:
                ht2_measure = _QBI[1] if measure == _QBI[0] else measure
                specs.append(
                    _soi_spec(
                        f"ht2.{state}.{ht2_measure}",
                        ht2_measure,
                        ht2_value,
                        level="state",
                        record_set=_HT2,
                        state=state,
                    )
                )
            kept_districts = districts
            if 0.90 < hazard <= 0.94 and n_target > 1 and rng.random() < 0.1:
                kept_districts = districts[:-1]  # an incomplete plan
            for district, value in zip(districts, values.tolist(), strict=True):
                if district in kept_districts:
                    specs.append(
                        _soi_spec(
                            f"cdfile.{district}.{measure}",
                            measure,
                            value,
                            level="congressional_district",
                            record_set=_CD_FILE,
                            state=state,
                            district=district,
                        )
                    )
    order = rng.permutation(len(specs))
    band = math.inf if rng.random() < 0.3 else 1.25
    return [specs[index] for index in order], pd.DataFrame(crosswalk), band, register


def _run(specs, crosswalk, band, predicate, register=frozenset()):
    nesting = dataclasses.replace(
        declarations.us_district_soi_nesting(),
        unparented_lower_measures=dict.fromkeys(register, "declared by the draw"),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(target_nesting, "us_district_soi_nesting", lambda: nesting)
        try:
            surface = target_nesting.district_soi_surface(
                specs,
                state_surface_predicate=predicate,
                crosswalk=crosswalk,
                crosswalk_sha256="0" * 64,
                factor_band=band,
            )
        except ValueError as error:
            return ("refused", str(error))
    return ("surface", surface)


def _check_rule(surface, inputs, crosswalk, register=frozenset()) -> Counter:
    """Every district row is a share of its parent; returns what it saw."""

    seen: Counter = Counter()
    by_name = {spec.name: spec for spec in surface.specs}
    given = {spec.name: spec for spec in inputs}
    blocks: dict[str, list] = {}
    for spec in surface.specs:
        metadata = spec.metadata
        if metadata["ledger_geography_level"] != "congressional_district":
            assert PARENT_KEY not in metadata, spec.name
            continue
        parent = by_name[metadata[PARENT_KEY]]
        blocks.setdefault(parent.name, []).append(spec)
        assert metadata["state_fips"] == parent.metadata["state_fips"]
        assert float(metadata[VALUE_BEFORE_KEY]) == given[spec.name].value
        if parent.metadata["ledger_layout_record_set_spec_id"] == _HT2:
            seen["historic_table_2"] += 1
            assert metadata[CONTROL_KEY].startswith(f"{declarations.DISTRICT_SOI}:")
        else:
            seen["district_file_state"] += 1
            assert metadata["source_measure_id"] == _DISTRICT_FILE_ONLY
        if metadata["source_measure_id"] == _QBI[0]:
            assert parent.metadata["source_measure_id"] == _QBI[1]
            seen["qbi"] += 1
        seen["signed"] += spec.value < 0
    at_large = {
        source[-4:-2]
        for source in crosswalk["source_geography_id"]
        if source.endswith("00")
    }
    for parent_name, children in blocks.items():
        parent = by_name[parent_name]
        before = math.fsum(given[spec.name].value for spec in children)
        after = math.fsum(spec.value for spec in children)
        assert math.isclose(after, parent.value, rel_tol=1e-9, abs_tol=1e-9)
        factor = float(children[0].metadata[FACTOR_KEY])
        assert {spec.metadata[FACTOR_KEY] for spec in children} == {repr(factor)}
        assert math.isclose(factor, parent.value / before, rel_tol=_REL)
        for spec in children:
            assert spec.value == given[spec.name].value * factor
        assert parent.metadata["state_fips"] not in at_large
        seen["single"] += len(children) == 1
    # A measure in the register leaves, with all its district rows.
    assert not [
        spec for spec in surface.specs if spec.metadata["source_measure_id"] in register
    ]
    seen["unparented"] += sum(
        spec.metadata["source_measure_id"] in register
        and spec.metadata["ledger_geography_level"] == "congressional_district"
        for spec in inputs
    )
    seen["unbound"] += len(surface.receipt["bridge"]["unbound"])
    return seen


def test_random_surfaces_follow_the_rule(tool) -> None:
    predicate = tool.soi_surface_predicate("state")
    outcomes: Counter = Counter()
    seen: Counter = Counter()
    for seed in SEEDS:
        specs, crosswalk, band, register = _inputs(seed)
        kind, result = _run(specs, crosswalk, band, predicate, register)
        outcomes[kind] += 1
        if kind == "refused":
            continue
        seen += _check_rule(result, specs, crosswalk, register)
        for row in result.receipt["bridge"]["unbound"]:
            assert not [
                spec
                for spec in result.specs
                if spec.metadata.get(PARENT_KEY) == row["parent"]
            ], seed
    # The draws reach every case of the rule.
    assert outcomes["surface"] >= 100 and outcomes["refused"] >= 3
    assert seen["historic_table_2"] >= 2_000
    assert (
        min(
            seen["district_file_state"],
            seen["qbi"],
            seen["signed"],
            seen["single"],
            seen["unbound"],
            seen["unparented"],
        )
        >= 5
    ), seen


def _two_district_case(parent_value: float, values: tuple[float, float]):
    crosswalk = pd.DataFrame(
        {
            "source_geography_id": ["5001700US1001", "5001700US1002"],
            "target_geography_id": ["5001900US1001", "5001900US1002"],
        }
    )
    specs = [
        _soi_spec(
            "ht2.10.adjusted_gross_income",
            "adjusted_gross_income",
            parent_value,
            level="state",
            record_set=_HT2,
            state="10",
        ),
        *(
            _soi_spec(
                f"cdfile.100{index}.adjusted_gross_income",
                "adjusted_gross_income",
                value,
                level="congressional_district",
                record_set=_CD_FILE,
                state="10",
                district=f"100{index}",
            )
            for index, value in enumerate(values, start=1)
        ),
    ]
    return specs, crosswalk


@pytest.mark.parametrize(
    ("parent_value", "values", "expected"),
    [
        (100.0, (5.0, 15.0), (25.0, 75.0)),  # a plain division
        (0.0, (0.0, 0.0), (0.0, 0.0)),  # an all-zero block under a zero parent
        (10.0, (-5.0, 15.0), (-5.0, 15.0)),  # a signed row, factor one
    ],
)
def test_the_hard_cases_follow_the_rule(tool, parent_value, values, expected) -> None:
    specs, crosswalk = _two_district_case(parent_value, values)
    specs = [
        dataclasses.replace(spec, signed=True) if spec.value < 0 else spec
        for spec in specs
    ]
    kind, surface = _run(specs, crosswalk, 1.25, tool.soi_surface_predicate("state"))
    assert kind == "surface"
    assert tuple(spec.value for spec in surface.specs[1:]) == expected


@pytest.mark.parametrize(
    ("parent_value", "values", "message"),
    [
        (100.0, (0.0, 0.0), "vanishing lower-leg total"),
        (-100.0, (5.0, 15.0), "opposite-signed"),
    ],
)
def test_the_operators_refusals_hold(tool, parent_value, values, message) -> None:
    specs, crosswalk = _two_district_case(parent_value, values)
    with pytest.raises(ValueError, match=message):
        target_nesting.district_soi_surface(
            specs,
            state_surface_predicate=tool.soi_surface_predicate("state"),
            crosswalk=crosswalk,
            factor_band=math.inf,
        )


def test_the_qbi_ids_pair_through_the_declared_selector(tool) -> None:
    nesting = declarations.us_district_soi_nesting()
    assert nesting.paired_measure_ids == {
        "qbi_amount": "qualified_business_income_deduction_amount",
        "qbi_claims": "qualified_business_income_deduction_returns",
    }
    specs, crosswalk = _two_district_case(100.0, (5.0, 15.0))
    specs = [
        dataclasses.replace(
            spec,
            metadata={
                **spec.metadata,
                "source_measure_id": _QBI[1]
                if spec.metadata["ledger_geography_level"] == "state"
                else _QBI[0],
                "source_variable": "qualified_business_income_deduction",
                "variable": "qualified_business_income_deduction",
            },
        )
        for spec in specs
    ]
    surface = target_nesting.district_soi_surface(
        specs,
        state_surface_predicate=tool.soi_surface_predicate("state"),
        crosswalk=crosswalk,
    )
    assert [spec.value for spec in surface.specs] == [100.0, 25.0, 75.0]
    assert {spec.metadata.get(PARENT_KEY) for spec in surface.specs[1:]} == {
        "ht2.10.adjusted_gross_income"
    }
    assert surface.receipt["paired_measure_ids"] == dict(nesting.paired_measure_ids)


def test_a_concept_takes_its_parent_from_one_source(tool) -> None:
    specs, crosswalk = _two_district_case(100.0, (5.0, 15.0))
    other = [
        dataclasses.replace(
            spec,
            name=spec.name.replace("10", "11", 1).replace(".100", ".110"),
            metadata={
                **spec.metadata,
                "state_fips": "11",
                **(
                    {
                        "congressional_district_geoid": spec.metadata[
                            "congressional_district_geoid"
                        ].replace("10", "11", 1)
                    }
                    if "congressional_district_geoid" in spec.metadata
                    else {"ledger_layout_record_set_spec_id": _CD_FILE}
                ),
            },
        )
        for spec in specs
    ]
    crosswalk = pd.concat(
        [crosswalk, crosswalk.replace({r"US10": "US11"}, regex=True)],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="one concept has one parent source"):
        target_nesting.district_soi_surface(
            [*specs, *other],
            state_surface_predicate=tool.soi_surface_predicate("state"),
            crosswalk=crosswalk,
        )


def test_the_district_pass_records_the_operators_receipt(tool) -> None:
    specs, crosswalk = _two_district_case(100.0, (5.0, 15.0))
    recorded = target_nesting.start_nesting_receipts()
    try:
        surface = target_nesting.district_soi_surface(
            specs,
            state_surface_predicate=tool.soi_surface_predicate("state"),
            crosswalk=crosswalk,
        )
    finally:
        target_nesting.stop_nesting_receipts()
    (entry,) = recorded
    assert entry["pass"] == target_nesting.SOI_LEVELS
    assert "allocator" not in entry
    (group,) = entry["operator_receipt"]["groups"]
    (leg,) = group["legs"]
    assert (group["winning_grain"], group["lower_grain"]) == (
        "state",
        "congressional_district",
    )
    # The bridge that the declared selector makes for this measure.
    bridge_id = f"{declarations.DISTRICT_SOI}:lower_file|adjusted_gross_income|-inf|inf|all|None"
    assert group["bridge_id"] == bridge_id
    assert (leg["old_total"], leg["declared_factor"], leg["new_total"]) == (
        20.0,
        5.0,
        100.0,
    )
    assert "allocator" not in leg
    # A district row names the same bridge, factor and parent.
    district = surface.specs[-1]
    assert district.metadata[CONTROL_KEY] == bridge_id
    assert district.metadata[FACTOR_KEY] == repr(leg["declared_factor"])
    assert district.metadata[PARENT_KEY] == "ht2.10.adjusted_gross_income"
    assert district.metadata[VALUE_BEFORE_KEY] == repr(15.0)
    # The surface's receipt does not hold the operator's receipt.
    assert "groups" not in surface.receipt


def test_a_district_row_that_is_not_of_the_district_file_is_refused(tool) -> None:
    """A district row of another file has no bridge to a state row: the call
    refuses it, where an earlier surface dropped it as an at-large copy of a
    state row."""

    specs, crosswalk = _two_district_case(100.0, (5.0, 15.0))
    copy = _soi_spec(
        "ht2.1000.adjusted_gross_income",
        "adjusted_gross_income",
        100.0,
        level="congressional_district",
        record_set=_HT2,
        state="10",
        district="1000",
    )
    with pytest.raises(ValueError, match="are not of the congressional-district file"):
        target_nesting.district_soi_surface(
            [*specs, copy],
            state_surface_predicate=tool.soi_surface_predicate("state"),
            crosswalk=crosswalk,
        )


#: The district surface of the pinned feed (Chronicle 00151520; the same
#: counts as on e24e290e), as the
#: compile's receipt counts it.
#: Since 7 December 2026 the filer count nests too: its 51 state rows and 427
#: district rows are in, and its nine at-large rows leave with the others'
#: (4,431, 20,879 and 25,310 before; 441 at-large rows and 436 with no state
#: parent).
#: Since the move of the SOI rows to tax year 2023 (microcosm#1760) the state
#: AGI-band package splits the top band of taxable interest (102 state rows
#: more), and the district file is on the 118th Congress's plan with 49
#: measures (no EITC amount). Seven states are at large there, one seat each
#: (Montana's two districts nest), and the band unbinds three legs, not five
#: (4,482, 21,306 and 25,788 before; 450 at-large rows and 44 out of band).
#: Since microcosm#1720 the CMS 2024 ACA rows supersede the 102 state SOI
#: premium tax credit rows in the local compile too (4,584 and 25,571 before).
#: Since microcosm#1731 the district rows of ten more measures compile (wages,
#: taxable income, the child tax credit, real estate taxes and limited state
#: and local taxes, returns and amounts): 429 each, and their at-large rows
#: leave with the others' (20,987 and 25,469 before; 343 at-large rows).
#: Since microcosm#1731 the district rows count the 2,574 rows of the district
#: file's AGI classes from $100,000 up (25,277 and 29,759 before).
#: Since microcosm#1731 the returns with itemized deductions compile too: 51
#: state rows and 429 district rows (4,482, 27,851 and 32,333 before).
PINNED_COUNTS = {
    "historic_table_2_state": 4_533,
    "cd_file_state": 0,
    "congressional_district": 28_280,
    "congressional_district_by_parent_basis": {"historic_table_2": 28_280},
    "total": 32_813,
}
#: The seven at-large districts leave in each of the 60 measures and, since
#: microcosm#1731, in each of the six AGI-class rows (413 before the AGI
#: classes, and 455 before the returns with itemized deductions).
PINNED_DROPPED = {
    "at_large_on_source_plan": 462,
    "rebase_out_of_band:net_capital_gains_amount": 8,
    "rebase_out_of_band:rental_royalty_income_amount": 26,
}
#: The legs that the band unbinds: (state, concept).
PINNED_UNBOUND = {
    ("05", "net_capital_gains_amount"),
    ("19", "net_capital_gains_amount"),
    ("36", "rental_royalty_income_amount"),
}


def test_the_pinned_feed_surface_follows_the_rule(tool) -> None:
    """On the pinned feed: the compile nests every district row in its
    Historic Table 2 state row, and the counts, drops and unbound legs of its
    receipt are pinned. The compile's state surface is the state rows that
    the local ``state`` mode selects."""

    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip("set MICROCOSM_US_CHRONICLE_FACTS to the pinned feed")
    with target_nesting.nesting_record() as receipts:
        registry, _substitutions = tool._compiled_fiscal_registry(feed)
    receipt = target_nesting.last_pass_receipt(receipts, declarations.DISTRICT_SOI)
    assert receipt["counts"] == PINNED_COUNTS
    assert receipt["dropped"] == PINNED_DROPPED
    assert {
        (row["state_fips"], row["concept"]) for row in receipt["bridge"]["unbound"]
    } == PINNED_UNBOUND
    soi = registry.select(family="irs_soi").specs
    state_mode = tool.soi_surface_predicate("state")
    assert [
        spec.name for spec in soi if target_nesting.is_state_surface_spec(spec)
    ] == [spec.name for spec in soi if state_mode(spec)]
    by_name = {spec.name: spec for spec in registry.specs}
    # A district row names one state row, or, in the top AGI class, the two
    # state bands whose sum is its control (microcosm#1731).
    blocks: dict[tuple[str, ...], list] = {}
    for spec in soi:
        if spec.metadata["ledger_geography_level"] != "congressional_district":
            continue
        names = target_nesting.parents_of(spec)
        assert names, spec.name
        for name in names:
            assert target_nesting.is_state_surface_spec(by_name[name]), spec.name
        blocks.setdefault(names, []).append(spec)
    for names, children in blocks.items():
        after = math.fsum(spec.value for spec in children)
        control = math.fsum(by_name[name].value for name in names)
        assert math.isclose(after, control, rel_tol=1e-9)
        assert len({spec.metadata[FACTOR_KEY] for spec in children}) == 1
    measures = Counter(
        (
            spec.metadata["source_measure_id"],
            by_name[target_nesting.parents_of(spec)[0]].metadata["source_measure_id"],
        )
        for spec in soi
        if spec.metadata["ledger_geography_level"] == "congressional_district"
    )
    # A state row of the thirty-four quantities of the national-to-state tier
    # (twenty-six until the re-pin to Chronicle 00151520, thirty-one until the
    # returns with itemized deductions, microcosm#1731, and thirty-two until
    # tax-exempt interest, microcosm#2147) names a parent too: its national
    # control, a country row. A state AGI band names its
    # state's all-returns row, the parent of its partition.
    parents: dict[bool, set[str]] = {True: set(), False: set()}
    for spec in soi:
        if (
            spec.metadata["ledger_geography_level"] == "state"
            and PARENT_KEY in spec.metadata
        ):
            band = str(spec.metadata[CONTROL_KEY]).startswith(
                f"{declarations.STATE_AGI_BANDS}#"
            )
            parents[band].add(spec.metadata[PARENT_KEY])
    national, band_parents = parents[False], parents[True]
    assert len(national) == 34
    assert {by_name[name].metadata["ledger_geography_level"] for name in national} == {
        "country"
    }
    assert len(band_parents) == 51 * 2
    assert {
        by_name[name].metadata["ledger_geography_level"] for name in band_parents
    } == {"state"}
    # The QBI deduction pairs across the two files' ids; every other district
    # measure pairs with its own id.
    assert {pair for pair in measures if pair[0] != pair[1]} == {
        ("qualified_business_income_deduction_amount", "qbi_amount"),
        ("qualified_business_income_deduction_returns", "qbi_claims"),
    }
    assert sum(measures.values()) == 28_280
