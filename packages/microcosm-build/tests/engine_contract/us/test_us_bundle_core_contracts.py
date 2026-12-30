"""Tests split from packages/microcosm-build/tests/test_us_bundle_core_contracts.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_bundle_core_contracts import *


def test_us_catalog_has_complete_explicit_contracts() -> None:
    __import__("policyengine_us")
    catalog = build_catalogs()
    columns = catalog["columns"]
    # One derived disability subset adds one dollar column.
    assert len(columns) == 188
    assert len({row["key"] for row in columns}) == 188
    assert "metadata_waivers" not in catalog
    for row in columns:
        contract = row["contract"]
        assert row["key"].startswith(f"{contract['entity']}.")
        assert contract["domain"]
        assert contract["public_stability"] == "internal"
        assert "unit_waiver" not in contract
    assert Counter(row["contract"]["unit"] for row in columns) == {
        "usd": 86,
        "hours": 2,
        "weeks": 1,
        "years": 1,
        "calendar_year": 2,
        "boolean": 59,
        "count": 28,
        "categorical": 9,
    }
    assert {
        row["key"] for row in columns if row["key"].endswith(".@resolved_weight")
    } == {
        f"{entity}.@resolved_weight"
        for entity in (
            "family",
            "household",
            "marital_unit",
            "person",
            "spm_unit",
            "tax_unit",
        )
    }
    load_schema_registry().validate(catalog, "catalogs.schema.json")

    resolved = _resolve_vintages(
        {
            **_vintage_resources(),
            "catalogs": catalog,
        }
    )
    assert len(resolved.columns) == 188
    by_key = {row["key"]: row["contract"] for row in columns}
    for column in resolved.columns:
        contract = by_key[column.key]
        assert column.entity.id == contract["entity"]
        assert column.dtype == contract["dtype"]
        assert column.unit == contract["unit"]
        assert column.period == contract["definition_period"]
        assert column.vintage == contract["vintage"]
        assert column.nullable is contract["nullable"]
        assert column.domain == contract["domain"]
        assert column.public_stability == contract["public_stability"]
        assert column.unit_waiver == contract.get("unit_waiver")


@pytest.mark.parametrize("field", ["unit", "domain", "public_stability"])
def test_catalog_schema_requires_complete_contract_fields(field: str) -> None:
    __import__("policyengine_us")
    catalog = build_catalogs()
    del catalog["columns"][0]["contract"][field]
    with pytest.raises(SpecValidationError, match=field):
        load_schema_registry().validate(catalog, "catalogs.schema.json")
