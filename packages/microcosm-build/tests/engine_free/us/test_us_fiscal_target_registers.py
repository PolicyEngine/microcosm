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
year 2023 cells.

The pinned-feed tests compile the pinned feed under four flag sets and pin
the full registry JSON, and pin the exclusion receipt; they were measured
again on the feed at 13294b93. They run only when
``MICROCOSM_US_CHRONICLE_FACTS`` names the pinned feed.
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
        "df27609fc66510eb3f6bee034d83d8e6d2412c789c5e20ac5a8f02dd0048e192"
    ),
    ("fiscal_targets", "SOI_RETURN_MEASURE_VARIABLES"): (
        "7f1b84c262b57c8b652b613884f5c89657b43309216702161877040d85834134"
    ),
    ("fiscal_targets", "SOI_VARIABLE_MAP"): (
        "fdadeab36c1c42177bc57d8987395e6628944c182c8cb30a63cf92e564ac121e"
    ),
    ("fiscal_targets", "_SOI_BASE_VARIABLE_OVERRIDES"): (
        "3104dff5c88f8de11c3f80c9e362da7e7c6d2a4dfe5102b7a063a22142b93a17"
    ),
    ("fiscal_targets", "DIRECT_LEDGER_TARGETS"): (
        "c991f34caf1e9bde876777a2785f42f736b0331013ce0a72c4e25c627863e9e5"
    ),
    ("fiscal_targets", "INDICATOR_LEDGER_TARGETS"): (
        "dbe04076e64d03cd561a0ce2087db3d36e87e93d7f7b1405633d23267e098d49"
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
    ("fiscal_targets", "US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES"): (
        "f2e1133cbe06fc576fb22068403331d6be310732c7a3f5cbd545f06831cbe9be"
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
PINNED_COMPILES = {
    "unaged": (
        27_384,
        "815743fca568",
        "f5d2995f31b7cc6c03f18570340e40516ecd3db091d559f3892c8e3118254d96",
    ),
    "aged": (
        27_384,
        "cfb00b9e5677",
        "ba72c5eeee86bd0d2f4d8771c0353b7bc04a5b5cbb5199853fba39f03d863485",
    ),
    "unaged_student_loans": (
        27_514,
        "625544ea154e",
        "6fd967daf75cd1b2f825ce0ce62842f9c7bbc02248095bba96a5501219c57578",
    ),
    "aged_student_loans": (
        27_514,
        "076476920045",
        "f68a67741e05a06c7d223685877c5277f0cb303efe12d656fc12e2e0b2154220",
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
#: 2023.
PINNED_EXCLUSION_RECEIPT_SHA256 = (
    "72920b188768c229e9fc434f2c90f1800ec8148c94127c4341225dcca7ce081f"
)

#: The register sections of the file, and the names the code gives them.
SECTIONS = {
    "support_exclusions": "US_FISCAL_TARGET_SUPPORT_EXCLUSIONS",
    "all_vintage_support_exclusions": "US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS",
    "exclusion_vintage_bypasses": "US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES",
    "source_column_exclusions": "US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS",
    "deferred_district_measures": "US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES",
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
        pytest.skip("set MICROCOSM_US_CHRONICLE_FACTS to the pinned e24e290 feed")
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
