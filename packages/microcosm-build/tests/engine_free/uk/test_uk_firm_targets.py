"""The UK firm target registry: its facts, order, sources and hierarchy."""

from __future__ import annotations

import numpy as np
import pytest

from microcosm.build.uk_runtime.firm_generation import (
    UKFirmGenerationConfig,
    load_uk_firms_contract,
    read_uk_firm_source_data,
    uk_firm_target_values,
)
from microcosm.build.uk_runtime.firm_targets import (
    UK_FIRM_TARGET_FAMILIES,
    uk_firm_target_loss_weights,
    uk_firm_target_registry,
)
from microcosm.calibrate.registry import TargetRegistry
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
VINTAGE = "2024-25"

#: Family -> (``uk_firms_targets.json`` target, provider, dimension, targets).
EXPECTED = {
    "hmrc_vat_population": (
        "hmrc.vat.registered_trader_count.turnover_bands",
        "hmrc",
        "uk.firm.annual_turnover",
        8,
    ),
    "ons_firm_population": (
        "ons.uk_business.enterprise_count.sic_turnover_bands",
        "ons",
        None,
        1,
    ),
    "hmrc_vat_population_sector": (
        "hmrc.vat.registered_trader_count.sic_sectors",
        "hmrc",
        "uk.firm.sic_code",
        88,
    ),
    "ons_firm_employment": (
        "ons.uk_business.enterprise_count.sic_employment_bands",
        "ons",
        "uk.firm.employment_band",
        7,
    ),
    "hmrc_vat_liability_sector": (
        "hmrc.vat.net_liability.sic_sectors",
        "hmrc",
        "uk.firm.sic_code",
        88,
    ),
    "hmrc_vat_liability": (
        "hmrc.vat.net_liability.turnover_bands",
        "hmrc",
        "uk.firm.annual_turnover",
        6,
    ),
}


def _config(**options) -> UKFirmGenerationConfig:
    return UKFirmGenerationConfig(**options).with_vintage(VINTAGE)


def _registry(config: UKFirmGenerationConfig) -> TargetRegistry:
    data = read_uk_firm_source_data(FIXTURES / "firm_2024_25")
    return uk_firm_target_registry(uk_firm_target_values(config, data), period=VINTAGE)


@pytest.fixture(scope="module")
def registry() -> TargetRegistry:
    """Every family: net VAT by sector needs its option."""

    return _registry(_config(calibrate_vat_liability_sector=True))


def test_the_families_run_in_the_solves_row_order(registry) -> None:
    runs = [spec.family for spec in registry]
    assert list(dict.fromkeys(runs)) == list(EXPECTED) == list(UK_FIRM_TARGET_FAMILIES)
    assert {family: runs.count(family) for family in EXPECTED} == {
        family: row[3] for family, row in EXPECTED.items()
    }
    assert runs == sorted(runs, key=list(EXPECTED).index)
    default = [spec for spec in registry if spec.family != "hmrc_vat_liability_sector"]
    assert list(_registry(_config())) == default


def test_every_target_names_its_source_and_contract_target(registry) -> None:
    contract = {
        target["target_id"]: target for target in load_uk_firms_contract()["targets"]
    }
    for spec in registry:
        target_id, provider, dimension, _ = EXPECTED[spec.family]
        assert spec.source and spec.period == VINTAGE
        assert dict(spec.metadata) == {"contract_target_id": target_id}
        selector = contract[target_id]["ledger_selector"]
        assert selector["source_name"] == provider
        tree = spec.hierarchy
        assert tree.provider.id == tree.category.provider_id == provider
        assert (tree.geography.id, tree.geography.level) == ("K02000001", "country")
        assert tree.target.id == spec.name
        assert [value.id for value in tree.dimensions] == (
            [] if dimension is None else [dimension]
        )
        if dimension is not None:
            assert dimension in (
                selector.get("groupby_dimension"),
                *selector.get("dimensions", ()),
            )


def test_one_identifier_never_has_two_labels(registry) -> None:
    """The diagnostics writer refuses a file where one does."""

    labels: dict[tuple[str, str], set[tuple[str, int | None]]] = {}
    for spec in registry:
        for value in spec.hierarchy.dimensions:
            labels.setdefault(("dimension", value.id), set()).add((value.label, None))
            labels.setdefault((value.id, value.value_id), set()).add(
                (value.value_label, value.value_rank)
            )
    assert all(len(found) == 1 for found in labels.values())


def test_only_net_vat_may_be_negative(registry) -> None:
    negative = {spec.family for spec in registry if spec.value < 0}
    assert negative == {"hmrc_vat_liability_sector"}
    assert {spec.family for spec in registry if spec.signed} == {
        "hmrc_vat_liability",
        "hmrc_vat_liability_sector",
    }


def test_each_family_takes_its_own_loss_weight(registry) -> None:
    importances = {
        family.importance: float(position)
        for position, family in enumerate(UK_FIRM_TARGET_FAMILIES.values(), start=1)
    }
    weights = uk_firm_target_loss_weights(registry, _config(**importances))
    expected = [1.0 + list(EXPECTED).index(spec.family) for spec in registry]
    np.testing.assert_array_equal(weights, expected)


def test_the_registry_survives_its_json_file(registry, tmp_path) -> None:
    again = TargetRegistry.from_json(registry.to_json(tmp_path / "targets.json"))
    assert again.version == registry.version
    assert again.specs == registry.specs
