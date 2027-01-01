"""The US compile registers read from declared data as the old literals did.

microcosm#1728 moved the reviewed registers of the US fiscal target compile
from Python literals in ``us_runtime/fiscal_targets.py`` and
``us_runtime/source_vintage.py`` to ``us/fiscal_target_registers.json``, read
by the shared ``microcosm.build.declared_registers``. The digests below were
measured on the literals at ``904a46d86``, before the move. A digest covers
the keys, the values, their Python types (a tuple is not a list) and the entry
order, so an equal digest is the same register.

Four registers moved with the feed re-pin to Chronicle 13294b93
(microcosm#1760), and their digests with them: the two SOI measure maps take
Historic Table 2's QBI ids, the restamp register is empty (no fact of that
feed is restamped), and ``deferred_district_measures`` is new. The support
exclusions moved again when the SOI state, US and district rows moved to tax
year 2023 (microcosm#1760): their 19 Historic Table 2 entries name the tax
year 2023 cells. ``scored_only_district_measures`` is new with microcosm#1731
and had no literal before it; the compile does not read it, so no compile pin
moves with it. With microcosm#1731 ten measures left
``deferred_district_measures`` (wages, taxable income, the child tax credit,
real estate taxes and limited state and local taxes, returns and amounts):
its digest moved, and so do the compiles that bind their district rows.
The SOI return-measure map gained two entries with microcosm#1731, the
returns with itemized deductions of Historic Table 2 and the district file
(column N04470) and the number of returns of Table 2.1: its digest moved,
and so do the compiles, which bind those rows. microcosm#1228 binds six
HT2 and district measures to three signed concepts and includes SSTB
income in both business legs, changing the two measure maps and the SOI
variable map; the return-measure map carries both changes. microcosm#1539 binds
SOI's income tax after credits (A06500, N06500) to Form 1040 line 22, which
the new ``soi_difference_concepts`` register declares as tax before credits
less the nonrefundable credits: the two measure maps take that concept and
``income_tax`` leaves the SOI variable map. The new register's digest is that
of the literal microcosm#1539's draft held in ``fiscal_targets.py``.
The net capital loss rows of Table 1.4 bind the engine's limited loss, which
moves the two measure maps and the SOI variable map. CBO's gains row counts
positive net gains by tax unit, which moves the direct targets.

The pinned-feed tests compile the pinned feed under four flag sets and pin
the full registry JSON, and pin the exclusion receipt; they were measured
again on the feed at 13294b93. They run only when
``MICROCOSM_US_CHRONICLE_FACTS`` names the pinned feed.
The feed's scope has since taken the Census Vintage 2025 state age rows
(microcosm#1528); none of the four compiles reads them, and the pins hold.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import pytest

from microcosm.build.declared_registers import package_registers
from microcosm.build.us_runtime import fiscal_targets, source_vintage
from microcosm.build.us_runtime.fiscal_target_registers import (
    US_FISCAL_TARGET_REGISTERS_RESOURCE,
    us_fiscal_target_register,
)

#: (module, name) -> digest of the literal it replaced.
PINNED_REGISTERS = {
    ("fiscal_targets", "SOI_AMOUNT_MEASURE_VARIABLES"): (
        "6a840647f398f48bff1c5b7fc91eaa73d461729c31754f4a1ef4cd68942fe562"
    ),
    # The returns with itemized deductions joined it with microcosm#1731
    # (7f1b84c2... before), beside the signed measures of microcosm#1228, and
    # the income tax after credits returns took Form 1040 line 22 with the
    # merge of main with microcosm#2121 (bb0e67fa... before; ba5b252b... on
    # main).
    ("fiscal_targets", "SOI_RETURN_MEASURE_VARIABLES"): (
        "84550ef7eda9c388c21232f91af8605930408aeff277eb4537d97fbfb8d09d4d"
    ),
    ("fiscal_targets", "SOI_VARIABLE_MAP"): (
        "79a2a7292625c066137a99efd5ae9244a829229acc93212d0f5cc79a78af4841"
    ),
    ("fiscal_targets", "_SOI_BASE_VARIABLE_OVERRIDES"): (
        "a5a2c8154207b01bcb519d89435868a28e85f18b9318bce532cc92647dc1d808"
    ),
    ("fiscal_targets", "SOI_SUM_CONCEPTS"): (
        "c36be25627a32dc8992d8a2d4dc15e26e0844af1e285390f2fc2f9d632352455"
    ),
    # The literal of microcosm#1539's draft, declared in the file.
    ("fiscal_targets", "SOI_DIFFERENCE_CONCEPTS"): (
        "2eebf3b3be9806126eaaadf03687614a2cfab11157e2997ebe202410e35dc0e3"
    ),
    ("fiscal_targets", "DIRECT_LEDGER_TARGETS"): (
        "125bceddb650525cc89ae41552c5facdee67660b876a4e07c5df6aaa3e6766cc"
    ),
    ("fiscal_targets", "INDICATOR_LEDGER_TARGETS"): (
        "7fad4f1eea00c49b3624797bdad437c0861f222a60ce0b87897a4d112b856a75"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_SUPPORT_EXCLUSIONS"): (
        "91ea81c11459b013713ba441f3bc884483eeeca450f92f6ce355c51cc249da35"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS"): (
        "8bf5ae5682a618737d7d2868e72a2f0433b3febc6d63741cbaa4a59074019444"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES"): (
        "42adf0d3280d340b19fe97e4e275dfe458029cfa2c8f287e44f0099b444fed47"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS"): (
        "0209724942fcbafcd460630749e066fe46d0efdf2d44f61b18a8ce6279e63ed4"
    ),
    # Ten measures left it with microcosm#1731, and the premium tax credit's
    # reason says what the local aca family of microcosm#1994 binds.
    ("fiscal_targets", "US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES"): (
        "1dff447042ae91dfb3a16693fdda31824e93483892484f8e887d8aef60281a07"
    ),
    # No literal before it: the district rows that never train (microcosm#1731).
    # The return count's reason said that its AGI-class rows train
    # (e6657f2e... before). Eight measures left it when microcosm#1230 and
    # microcosm#2098 closed their gaps (c4568c3c... before), and the two
    # income tax liability measures when microcosm#2121 bound their rows to
    # Form 1040 line 22 (7db81d21... before). The net capital gains returns'
    # entry names microcosm#2136 beside its document (e383fdd6... before).
    ("fiscal_targets", "US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES"): (
        "05b000f81483658be0d9764346109652dbefbe7a8891cd29231076230b6004c4"
    ),
    # No literal before it: the register of fix 3 (microcosm#1760).
    ("fiscal_targets", "US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS"): (
        "7332f11c4ef3d6acc4884e6d4ed78929244cbf53beabd07a6d6e21b00e8d6685"
    ),
    # Oregon joined with policyengine-us 2.239.23 (c952168e... before).
    ("fiscal_targets", "_M_CHIP_STATE_FIPS"): (
        "6435950455d11f162327acc1ccf12597c0fb356344a8eaa50256aa365e59045a"
    ),
    ("source_vintage", "US_RESTAMPED_SOURCE_PACKAGES"): (
        "42adf0d3280d340b19fe97e4e275dfe458029cfa2c8f287e44f0099b444fed47"
    ),
    ("source_vintage", "US_LATER_PERIOD_OBSERVATION_EXEMPTIONS"): (
        "42adf0d3280d340b19fe97e4e275dfe458029cfa2c8f287e44f0099b444fed47"
    ),
}

#: The compile of the pinned feed under four flag sets: (targets,
#: TargetRegistry.version, sha256 of the registry JSON). Measured on the feed
#: at Chronicle 13294b93 (microcosm#1760), and again for decision 2 of that
#: issue: fifteen national rows stop binding, and the state rows of fourteen
#: quantities take the level of the newer national control (microcosm#1243).
#: Measured again for the shared rule of one target for each calibration cell
#: (review of microcosm#1791): Table 1.2's TY2023 national return count and
#: adjusted gross income equal Table 1.1's, so each cell keeps one target.
#: Measured again for the re-pin to Chronicle e24e290e (microcosm#1760): the
#: Historic Table 2 US rows of SALT and real estate taxes stop binding beside
#: Table 2.1 (four rows), and those of the charitable deduction, new in the
#: feed, stop binding at once; 306 state values and 872 district values move.
#: Measured again for the one call of microcosm#1760 over the SOI country,
#: state and district rows: every district row nests in its state row, and
#: 921 district rows leave (441 in the states at-large on the source plan, the
#: 436 rows of the filer count, and 44 rows outside the bridge's band).
#: Measured again when the compile kept the filer count's Historic Table 2
#: state rows and its US row (ruled 7 December 2026; 27,173 and 27,303
#: before): 479 rows more, the 52 rows and the 427 district rows that nest in
#: the state rows. Every other target keeps its value.
#: Measured again for the move of the SOI state, US and district rows to tax
#: year 2023 (microcosm#1760; 27,652 and 27,782 before): 102 state rows more
#: (the split taxable-interest band) and 319 district rows fewer (no EITC
#: amount in the district file, Montana's two districts nest, 34 rows outside
#: the band, not 44), and the SOI values move.
#: Measured again when rows 1 to 3 of microcosm#1760 joined the one call (the
#: capital-gains and taxable-interest pairs, the state AGI band partition):
#: the counts hold, the taxable-interest slices move in the last bits (5.6e-16
#: at most), and the metadata of those rows and of the bands moves.
#: Measured again after the merge of microcosm#1905: 53 CMS ACA rows come in,
#: and the 104 stale SOI premium tax credit rows that the newer CMS ACA rows
#: replace go out (51 targets fewer under each flag set).
#: Measured again when the earned income credit took the level of Table 2.5
#: (fix 3 of microcosm#1760; 27,384 and 27,514 before): the 34 filing-season
#: rows and the 2 Historic Table 2 US rows of the credit leave, the 102 state
#: rows and 429 district counts of the credit take its Table 2.5 pairs'
#: factors, and the Table 2.5 cells take the Table 2.5 total.
#: Measured again when one national row holds each column (fixes 1, 3 and 4
#: of microcosm#1760; 27,348 and 27,478 before): the 7 Table 4.3 rows of the
#: returns excluding dependents, the US row of the credit for three or more
#: children and the Table 2.1 itemized total leave, and no value moves.
#: Measured again for the re-pin to Chronicle 00151520 (microcosm#1760): the
#: Table 1.4 rows of chronicle#463 control taxable interest (in place of the
#: two Table 4.3 rows) and five more pairs (in place of five Historic Table 2
#: US rows). No count moves; the state, band and district rows of the seven
#: quantities take the level of their Table 1.4 rows.
#: Measured again when ten district measures left the deferred register
#: (microcosm#1731; 27,339 and 27,469 before): the 4,290 district rows of
#: wages, taxable income, the child tax credit, real estate taxes and limited
#: state and local taxes (429 each) nest in their Historic Table 2 state rows.
#: No other target moves.
#: Measured again on the district feed (microcosm#1731; 31,629 and 31,759
#: before): the 2,574 rows of the district file's AGI classes from $100,000 up
#: (three classes in 429 districts, returns and AGI) nest in the state bands.
#: No other target moves, and the exclusion receipt holds.
#: Measured again for the returns with itemized deductions (microcosm#1731;
#: 34,203 and 34,333 before): the Table 2.1 national row, the 51 Historic
#: Table 2 state rows, which take its level, and the 429 district rows that
#: nest in them. No other target moves, and the exclusion receipt holds.
#: Measured again for the merge of main with the SNAP households counted by
#: average month (microcosm#1713): the 52 SNAP household rows carry
#: ``indicator_months``, so the versions move. No count or value moves, and
#: the exclusion receipt holds.
#: Measured again for the FNS average monthly SNAP persons of microcosm#1850,
#: with microcosm#1994 merged in (34,684 and 34,814 before): its 51 state
#: rows and its US row join under each flag set, tied by the subset relation
#: that ``us/cross_grain_declarations.json`` declares for them.
#: Measured again for the merge of main with microcosm#1228 (the signed
#: net-income rows): the six measures bind their signed concepts on 312
#: Historic Table 2 rows and 2,548 district rows. All four compiles keep their
#: counts (34,736 targets, or 34,866 with student loans).
#: Measured again for the merge of main with microcosm#2121 (microcosm#1539):
#: the rows of SOI's income tax after credits under each flag set (A06500 and
#: N06500) bind Form 1040 line 22 in place of ``income_tax``, which changes
#: their metadata and hierarchy. All four compiles keep their counts.
#: Measured again for microcosm#1248 (16 December 2026): aging model 1.3.0
#: ages the four TY2023 Table 1.4 partnership and S corporation rows on CBO
#: net business income (ruling R6), and its version stamps the metadata of
#: every aged row. The two aged compiles move; the two unaged ones keep their
#: bytes. All four keep their counts.
#: Measured again for the re-pin to Chronicle b3e7b412 (microcosm#2147; 34,736
#: and 34,866 before): tax-exempt interest takes the level of its Table 1.4
#: rows, so its 2 Historic Table 2 US rows stop binding beside the 2 Table 1.4
#: rows, and its 102 state rows and 858 district rows move by the pair's
#: factor; the age 0 population row joins. One target more under each flag
#: set.
#: Measured again for policyengine-us 2.239.23 (22 December 2026; 34,737
#: and 34,867 before): Oregon is an M-CHIP state from 2024, so its CHIP
#: enrollment row stops binding. No other target moves.
PINNED_COMPILES = {
    "unaged": (
        34_823,
        "268849de4147",
        "5ca63c6c1b1c234ef740fc4edb94b1e437bbe41a99e2055e048fc998e6cc865c",
    ),
    "aged": (
        34_823,
        "f20c050d53bb",
        "5cd67928da8bf83441b5a522c12a3f7d083d81d0969ea46155147881fa18e7ba",
    ),
    "unaged_student_loans": (
        34_953,
        "83516f403d30",
        "b38f6253ba54993877c0b1dbae85a7d6650cdc222e1ce4c6c54d0cf150f4c04e",
    ),
    "aged_student_loans": (
        34_953,
        "a905e99ddd3a",
        "1682b979fada57eafae85af8fd8d37f4fdd6f302b15d36f4cbdba009559ef959",
    ),
}
COMPILE_FLAGS = {
    "unaged": {"allow_unaged_dollar_targets": True},
    "aged": {"age_targets": True},
    "unaged_student_loans": {
        "allow_unaged_dollar_targets": True,
        "student_loan_targets": True,
    },
    "aged_student_loans": {"age_targets": True, "student_loan_targets": True},
}
#: Measured again for the move to tax year 2023 (``b5db31d9…`` before): the
#: receipt names the excluded cells and the deferred district rows of tax year
#: 2023. Measured again for fix 3 of microcosm#1760 (``72920b18…`` before):
#: the receipt names the filing-season rows that the partial-year rule drops.
#: Measured again for microcosm#1731 (``2f524a3e…`` before): the receipt names
#: the deferred district facts of four measures, not fourteen. Measured
#: again for the merge of microcosm#1994 (``4632475…`` before): the
#: deferral reason of the premium tax credit says what the local ``aca``
#: family binds. Measured again for policyengine-us 2.239.23
#: (``2e3c63c2…`` before): the receipt names Oregon's two CHIP ids.
PINNED_EXCLUSION_RECEIPT_SHA256 = (
    "ae999d689d68d749b988fbef650274d74a46b7ea58dbc38fa7812600b2832b55"
)

#: The register sections of the file, and the names the code gives them.
SECTIONS = {
    "support_exclusions": "US_FISCAL_TARGET_SUPPORT_EXCLUSIONS",
    "all_vintage_support_exclusions": "US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS",
    "exclusion_vintage_bypasses": "US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES",
    "source_column_exclusions": "US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS",
    "deferred_district_measures": "US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES",
    "scored_only_district_measures": "US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES",
    "partial_year_record_sets": "US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS",
    "soi_amount_measure_variables": "SOI_AMOUNT_MEASURE_VARIABLES",
    "soi_return_measure_variables": "SOI_RETURN_MEASURE_VARIABLES",
    "soi_variables": "SOI_VARIABLE_MAP",
    "soi_base_variable_overrides": "_SOI_BASE_VARIABLE_OVERRIDES",
    "soi_difference_concepts": "SOI_DIFFERENCE_CONCEPTS",
    "soi_sum_concepts": "SOI_SUM_CONCEPTS",
    "direct_targets": "DIRECT_LEDGER_TARGETS",
    "indicator_targets": "INDICATOR_LEDGER_TARGETS",
    "m_chip_state_fips": "_M_CHIP_STATE_FIPS",
    "restamped_source_packages": "US_RESTAMPED_SOURCE_PACKAGES",
    "later_period_observation_exemptions": "US_LATER_PERIOD_OBSERVATION_EXEMPTIONS",
}


def _canon(value):
    """Keys, values, Python types and order, as JSON (the baseline's encoding)."""

    if isinstance(value, dict) or (
        hasattr(value, "items") and not isinstance(value, (str, bytes))
    ):
        return ["<map>", [[_canon(k), _canon(v)] for k, v in value.items()]]
    if isinstance(value, (frozenset, set)):
        return ["<set>", sorted(_canon(v) for v in value)]
    if isinstance(value, (tuple, list)):
        kind = "<tuple>" if isinstance(value, tuple) else "<list>"
        return [kind, [_canon(v) for v in value]]
    if dataclasses.is_dataclass(value):
        return [
            "<dc:" + type(value).__name__ + ">",
            [
                [field.name, _canon(getattr(value, field.name))]
                for field in dataclasses.fields(value)
            ],
        ]
    return [type(value).__name__, value]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(_canon(value), default=str).encode()).hexdigest()


@pytest.mark.parametrize(
    ("module", "name"), sorted(PINNED_REGISTERS), ids=lambda part: str(part)
)
def test_each_register_reads_back_as_the_literal_it_replaced(
    module: str, name: str
) -> None:
    """The declared register equals the literal: content, types and order.

    A ``fiscal_targets`` register is read fresh from the file, because other
    tests patch the module's dict in place, and ``monkeypatch.delitem``
    restores a key at the end, which changes the order but not the content.
    The module's object must hold the same content. The ``source_vintage``
    registers are read-only mapping proxies, so the module's objects are read.
    """

    if module == "fiscal_targets":
        section = {value: key for key, value in SECTIONS.items()}[name]
        declared = us_fiscal_target_register(section)
        assert getattr(fiscal_targets, name) == declared
    else:
        declared = getattr(source_vintage, name)
    assert _digest(declared) == PINNED_REGISTERS[(module, name)]


def test_the_file_declares_exactly_the_registers_the_code_reads() -> None:
    registers = package_registers(
        "microcosm.build.us", US_FISCAL_TARGET_REGISTERS_RESOURCE
    )
    assert set(registers) == set(SECTIONS)
    assert sorted(SECTIONS.values()) == sorted(
        name for _module, name in PINNED_REGISTERS
    )


def test_each_scored_only_district_measure_compiles_with_its_reason() -> None:
    """A scored-only measure's district rows compile (microcosm#1731): the
    measure binds a variable and is not deferred. Each entry says why it never
    trains and where the question is held."""

    scored_only = fiscal_targets.US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES
    mapped = set(fiscal_targets.SOI_AMOUNT_MEASURE_VARIABLES) | set(
        fiscal_targets.SOI_RETURN_MEASURE_VARIABLES
    )
    assert scored_only
    assert set(scored_only) <= mapped
    assert not set(scored_only) & set(
        fiscal_targets.US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES
    )
    for measure, (reason, references) in scored_only.items():
        assert reason.strip(), measure
        assert references and all(reference.strip() for reference in references)


def _pinned_feed() -> str:
    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip("set MICROCOSM_US_CHRONICLE_FACTS to the pinned feed")
    return feed


@pytest.fixture(scope="module")
def pinned_facts():
    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )

    facts = load_ledger_consumer_artifact(_pinned_feed()).facts
    crosswalk = load_congressional_district_vintage_crosswalk(
        default_congressional_district_vintage_crosswalk_path()
    )
    return facts, crosswalk


@pytest.mark.parametrize("label", sorted(PINNED_COMPILES))
def test_pinned_feed_compiles_are_unchanged(pinned_facts, label: str, tmp_path) -> None:
    facts, crosswalk = pinned_facts
    registry = fiscal_targets.compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        congressional_district_vintage_crosswalk=crosswalk,
        **COMPILE_FLAGS[label],
    )
    path = registry.to_json(tmp_path / f"{label}.json")
    assert (
        len(registry.specs),
        registry.version,
        hashlib.sha256(path.read_bytes()).hexdigest(),
    ) == PINNED_COMPILES[label]


def test_pinned_feed_exclusion_receipt_is_unchanged(pinned_facts) -> None:
    facts, crosswalk = pinned_facts
    receipt = fiscal_targets.us_fiscal_target_exclusion_receipt(
        facts, target_period=2024, congressional_district_vintage_crosswalk=crosswalk
    )
    digest = hashlib.sha256(
        json.dumps(receipt, indent=1, default=str).encode()
    ).hexdigest()
    assert digest == PINNED_EXCLUSION_RECEIPT_SHA256
