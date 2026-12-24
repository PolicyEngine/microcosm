"""The UK loss-family declaration against the national register it splits.

The declaration is reviewed data: each test here is a property of the whole
declaration over the register's contract, so a new target, a renamed table or
a misplaced id fails here before a build weights it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from importlib import resources as importlib_resources

import pytest

from microcosm.build.uk_runtime.loss_families import (
    UK_LOSS_FAMILIES,
    uk_loss_families,
)

_UC = "dwp_universal_credit"


def _register() -> tuple[list[tuple[str, str]], set[str]]:
    """Each reference's (family, contract target), and the excluded targets."""

    uk = importlib_resources.files("microcosm.build.uk")
    references = json.loads((uk / "target_references.json").read_text())[
        "target_references"
    ]
    excluded = {
        entry["name"]
        for entry in json.loads(
            (uk / "calibration_measure_exclusions.json").read_text()
        )["exclusions"]
    }
    rows = [
        (str(reference.get("family")), reference["metadata"]["contract_target_id"])
        for reference in references
    ]
    return rows, excluded


def _contracts() -> dict[str, set[str]]:
    rows, _ = _register()
    contract: dict[str, set[str]] = defaultdict(set)
    for family, target in rows:
        contract[family].add(target)
    return contract


@pytest.mark.parametrize("family", sorted(UK_LOSS_FAMILIES))
def test_a_declared_family_lists_its_whole_bound_contract(family) -> None:
    _, excluded = _register()
    contract = _contracts()[family]
    listed = [
        target for targets in UK_LOSS_FAMILIES[family].values() for target in targets
    ]
    assert len(listed) == len(set(listed))
    # Every listed target is in the family's contract, and every target the
    # declaration leaves out is one the national register excludes, so a
    # bound row of the family always has a loss family.
    assert set(listed) <= contract
    assert contract - set(listed) <= excluded


def test_universal_credit_keeps_the_ruled_three_loss_families() -> None:
    # María's ruling (2026-11-25, microcosm#1710).
    splits = UK_LOSS_FAMILIES[_UC]
    assert [len(targets) for targets in splits.values()] == [4, 11, 8]
    listed = {target for targets in splits.values() for target in targets}
    assert _contracts()[_UC] - listed == {
        "dwp.uc.households_housing_element",
        "dwp.uc.people_aged_16_to_24",
        "dwp.uc.people_aged_16_to_21_no_work_requirements",
        "dwp.uc.people_aged_16_to_21_other_regimes",
        "dwp.uc.people_aged_22_to_24_no_work_requirements",
        "dwp.uc.people_aged_22_to_24_other_regimes",
    }


def _income_source(target: str) -> str:
    """The SPI income source a contract target measures."""

    if target.startswith("hmrc.spi_scotland_property."):
        return "property_income"
    assert target.startswith("hmrc.spi."), target
    return target.split(".")[2]


@pytest.mark.parametrize("family", ["hmrc_spi", "hmrc_spi_scotland_property"])
def test_each_spi_loss_family_holds_one_income_source(family) -> None:
    for loss_family, targets in UK_LOSS_FAMILIES[family].items():
        sources = {_income_source(target) for target in targets}
        assert sources == {loss_family.removeprefix("hmrc_spi_")}, loss_family


def test_every_spi_income_source_is_one_loss_family() -> None:
    sources = {_income_source(target) for target in _contracts()["hmrc_spi"]}
    assert set(UK_LOSS_FAMILIES["hmrc_spi"]) == {
        f"hmrc_spi_{source}" for source in sources
    }


def test_no_loss_family_takes_the_name_of_another_register_family() -> None:
    declared = {name for splits in UK_LOSS_FAMILIES.values() for name in splits}
    others = set(_contracts()) - set(UK_LOSS_FAMILIES)
    assert not declared & others


def test_every_bound_register_row_takes_a_loss_family() -> None:
    rows, excluded = _register()
    bound = [(family, target) for family, target in rows if target not in excluded]
    labels = uk_loss_families(
        [family for family, _ in bound], [target for _, target in bound]
    )
    assert len(labels) == len(bound)
    declared = {name for splits in UK_LOSS_FAMILIES.values() for name in splits}
    assert declared <= set(labels)
    for (family, _), label in zip(bound, labels, strict=True):
        if family not in UK_LOSS_FAMILIES:
            assert label == family
