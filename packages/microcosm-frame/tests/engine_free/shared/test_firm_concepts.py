"""The firm concept registry (#2090, step B1) and its separation from households."""

import pytest

from microcosm.frame.concept_mapping import ConceptMapping, InputDeclaration
from microcosm.frame.concepts import (
    CONCEPT_ENTITIES,
    CONCEPTS,
    ProvenanceClass,
    TemporalBasis,
    TransportRule,
    canonical_concept_kind,
    concept,
    concept_schema_sha256,
    concepts_for_entity,
)
from microcosm.frame.firm_concepts import (
    FIRM_CONCEPT_SCHEMA_VERSION,
    FIRM_CONCEPTS,
    ISIC_REV4_DIVISIONS,
    LEGAL_FORMS,
    FirmConcept,
    FirmIndexFamily,
    FirmMonetaryHandling,
    FirmUnit,
    firm_concept,
    firm_concept_schema_sha256,
)

#: Pinned. A change to any firm concept's contract moves it; bump
#: FIRM_CONCEPT_SCHEMA_VERSION and re-pin on purpose.
FIRM_SCHEMA_SHA256 = "bb029bf17862d3fb7115cff8d66154e3eae13540cb49d105406ce2fbf7a67bd0"


def test_the_firm_registry_hash_is_pinned() -> None:
    assert FIRM_CONCEPT_SCHEMA_VERSION == 1
    assert firm_concept_schema_sha256() == FIRM_SCHEMA_SHA256


def test_the_firm_hash_is_not_a_household_hash() -> None:
    assert firm_concept_schema_sha256() != concept_schema_sha256()
    assert firm_concept_schema_sha256(()) != concept_schema_sha256(())


def test_the_registry_holds_the_six_b1_concepts() -> None:
    assert [item.name for item in FIRM_CONCEPTS] == [
        "turnover",
        "input_costs",
        "employment",
        "paybill",
        "industry_division",
        "legal_form",
    ]
    assert all(item.entity == "firm" for item in FIRM_CONCEPTS)
    assert firm_concept("fact:firm.paybill").monetary.index_family is (
        FirmIndexFamily.EARNINGS
    )
    with pytest.raises(KeyError, match="Unknown firm concept"):
        firm_concept("fact:firm.profit")


def test_isic_divisions_are_the_88_rev4_divisions() -> None:
    assert len(ISIC_REV4_DIVISIONS) == 88
    assert len(set(ISIC_REV4_DIVISIONS)) == 88
    assert ISIC_REV4_DIVISIONS[0] == "d01" and ISIC_REV4_DIVISIONS[-1] == "d99"
    for gap in (
        "d04",
        "d34",
        "d40",
        "d44",
        "d48",
        "d54",
        "d57",
        "d67",
        "d76",
        "d83",
        "d89",
    ):
        assert gap not in ISIC_REV4_DIVISIONS
    domain = firm_concept("fact:firm.industry_division").domain
    assert domain == (*ISIC_REV4_DIVISIONS, "unknown")


def test_legal_forms_follow_ons_status_codes() -> None:
    assert LEGAL_FORMS == (
        "company",
        "sole_proprietor",
        "partnership",
        "public_corporation",
        "central_government",
        "local_government",
        "non_profit",
    )


def _count(**change: object) -> FirmConcept:
    fields: dict[str, object] = {
        "id": "fact:firm.sites",
        "label": "Sites",
        "definition": "Local units.",
        "dtype": "int",
        "unit": FirmUnit.COUNT,
        "period": "point",
        "temporal_basis": TemporalBasis.REFERENCE_STATE,
        "provenance": ProvenanceClass.OBSERVED,
        "transport": TransportRule.CARRY,
        "lower": 0,
    }
    fields.update(change)
    return FirmConcept(**fields)


def test_firm_concepts_are_validated() -> None:
    assert _count().name == "sites"
    with pytest.raises(ValueError, match="fact:firm"):
        _count(id="fact:person.sites")
    with pytest.raises(ValueError, match="int with lower bound 0"):
        _count(dtype="float")
    with pytest.raises(ValueError, match="int with lower bound 0"):
        _count(lower=None)
    with pytest.raises(ValueError, match="snake_case"):
        _count(dtype="str", unit=FirmUnit.CATEGORY, lower=None, domain=("01",))
    with pytest.raises(ValueError, match="monetary handling"):
        _count(dtype="float", unit=FirmUnit.BASE_CURRENCY, lower=0.0)
    with pytest.raises(ValueError, match="quantile-mapped"):
        _count(transport=TransportRule.QUANTILE_MAP)
    with pytest.raises(ValueError, match="period is year"):
        _count(temporal_basis=TemporalBasis.ANNUAL_FLOW)
    with pytest.raises(ValueError, match="lower bound 0"):
        _count(
            dtype="float",
            unit=FirmUnit.BASE_CURRENCY,
            lower=None,
            monetary=FirmMonetaryHandling(FirmIndexFamily.NOMINAL_OUTPUT),
        )


def test_the_household_schema_still_refuses_firm_ids() -> None:
    assert CONCEPT_ENTITIES == ("person", "household")
    assert not any(item.id.startswith("fact:firm.") for item in CONCEPTS)
    with pytest.raises(KeyError):
        concept("fact:firm.turnover")
    with pytest.raises(ValueError):
        concepts_for_entity("firm")
    with pytest.raises(ValueError, match="Malformed primitive"):
        canonical_concept_kind("fact:firm.turnover")
    with pytest.raises(ValueError, match="entity_correspondence"):
        ConceptMapping(
            engine="test",
            engine_version="0",
            entity_correspondence={
                "person": "person",
                "household": "household",
                "firm": "firm",
            },
            input_declaration=InputDeclaration.ENGINE_TYPED,
            bindings=(),
            unmapped={},
        )
