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
year 2023 cells. Both support exclusion registers took the two national
Historic Table 2 credit cells (``ctc_claims`` and ``ctc_amount``) that SOI
Table 1.3's four filing statuses supersede (microcosm#880); without those two
entries the registers are the ones pinned before.
microcosm#1228 binds six HT2 and district measures to
three signed concepts and includes SSTB income in both business legs,
changing the two measure maps and the SOI variable map.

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
        "04706dcfb37e1108e137906871852ff1a00a3c8977a39e8e384decd19871628a"
    ),
    ("fiscal_targets", "SOI_RETURN_MEASURE_VARIABLES"): (
        "1df63dbe165e85d00f1af7a9afd38b7b01e11d23fd12c171fefcfbe5a2fb3982"
    ),
    ("fiscal_targets", "SOI_VARIABLE_MAP"): (
        "fe04d4884888b6181ab80244a43aa4a2099b51dbcb441b0ed4606794291a392a"
    ),
    ("fiscal_targets", "_SOI_BASE_VARIABLE_OVERRIDES"): (
        "3104dff5c88f8de11c3f80c9e362da7e7c6d2a4dfe5102b7a063a22142b93a17"
    ),
    ("fiscal_targets", "DIRECT_LEDGER_TARGETS"): (
        "c991f34caf1e9bde876777a2785f42f736b0331013ce0a72c4e25c627863e9e5"
    ),
    ("fiscal_targets", "INDICATOR_LEDGER_TARGETS"): (
        "7fad4f1eea00c49b3624797bdad437c0861f222a60ce0b87897a4d112b856a75"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_SUPPORT_EXCLUSIONS"): (
        "461e7d6618cdce8d6f1d1b81e0e0b0be74b52115d699b7bbba1fa016951709d8"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS"): (
        "8f508542d38a82b9ff74270ca482bfa18f0a8f8b361aed12d7b99589712a6853"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES"): (
        "42adf0d3280d340b19fe97e4e275dfe458029cfa2c8f287e44f0099b444fed47"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS"): (
        "0209724942fcbafcd460630749e066fe46d0efdf2d44f61b18a8ce6279e63ed4"
    ),
    ("fiscal_targets", "US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES"): (
        "f2e1133cbe06fc576fb22068403331d6be310732c7a3f5cbd545f06831cbe9be"
    ),
    # No literal before it: the register of fix 3 (microcosm#1760).
    ("fiscal_targets", "US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS"): (
        "7332f11c4ef3d6acc4884e6d4ed78929244cbf53beabd07a6d6e21b00e8d6685"
    ),
    ("fiscal_targets", "_M_CHIP_STATE_FIPS"): (
        "c952168ebc0e0c1d346306e248ff51a570e163a8bc5b26cdbecdaf8ec99346e8"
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
#: Measured again for the FNS average monthly SNAP persons of microcosm#1850
#: (27,339 and 27,469 before): its 51 state rows and its US row join under
#: each flag set, tied by the subset relation that
#: ``us/cross_grain_declarations.json`` declares for them.
#: Measured again for the household-type and filing-status targets of
#: microcosm#880 (27,391 and 27,521 before), on its feed, Chronicle 00151520
#: with their pairs: 22 rows more under each flag set. The 8 national ACS
#: household-type rows and the 16 Table 1.3 cells come in, and the 2 Historic
#: Table 2 US credit rows that Table 1.3 supersedes go out.
#: Measured again for microcosm#1228 (the signed net-income rows): the six
#: measures change bindings and labels on 312 Historic Table 2 rows and
#: 2,548 district rows. All four compiles keep every target and value
#: (27,391 targets, or 27,521 with student loans).
#: Measured again for the merge of microcosm#880 and microcosm#1228:
#: on the feed of microcosm#880, the six signed measures change bindings
#: and labels on 312 Historic Table 2 rows and 2,548 district rows. All
#: four compiles keep every value and the counts of 27,413 targets, or
#: 27,543 with student loans.
PINNED_COMPILES = {
    "unaged": (
        27_413,
        "4a48ab93fb58",
        "062cf44346fcb4c6c70a03a51143f0c979a5fd0c861fff96001613ecdcbc15c4",
    ),
    "aged": (
        27_413,
        "300c6a1ba3ae",
        "1fff6ddfe55130b00028fc6bcda72752a0e98b663c6369aee13309717628ed18",
    ),
    "unaged_student_loans": (
        27_543,
        "c34ef0a04fe6",
        "37317d44fee67cd6b5df69f86f38cf80dfcd1197cadf7d7854524a48853ac966",
    ),
    "aged_student_loans": (
        27_543,
        "4738368bdd63",
        "c641ccd425873c320597290a1ed78f7be0035854d9e3cc57ed36e18b1df1cadd",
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
#: Measured again for the merge of microcosm#880 (``2f524a3e…`` before): the
#: all-vintage rule names the two Historic Table 2 US credit rows that Table
#: 1.3 supersedes.
PINNED_EXCLUSION_RECEIPT_SHA256 = (
    "b9221d38a8cae7654cf6a82e191a589650df12424490eaa215323fb5626175ab"
)

#: The register sections of the file, and the names the code gives them.
SECTIONS = {
    "support_exclusions": "US_FISCAL_TARGET_SUPPORT_EXCLUSIONS",
    "all_vintage_support_exclusions": "US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS",
    "exclusion_vintage_bypasses": "US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES",
    "source_column_exclusions": "US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS",
    "deferred_district_measures": "US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES",
    "partial_year_record_sets": "US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS",
    "soi_amount_measure_variables": "SOI_AMOUNT_MEASURE_VARIABLES",
    "soi_return_measure_variables": "SOI_RETURN_MEASURE_VARIABLES",
    "soi_variables": "SOI_VARIABLE_MAP",
    "soi_base_variable_overrides": "_SOI_BASE_VARIABLE_OVERRIDES",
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
