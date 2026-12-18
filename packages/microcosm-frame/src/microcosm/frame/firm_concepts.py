"""Firm concepts: engine-neutral primitive facts about firms (#2090, step B1).

The household concept schema (:mod:`microcosm.frame.concepts`) is fixed to
persons and households: its id grammar, ``CONCEPT_ENTITIES``,
``ConceptMapping`` and ``validate_concept_tables`` admit only those two
entities, and its hash is pinned by stored artifacts. Firms therefore get a
registry of their own here, with its own id grammar (``fact:firm.<name>``),
its own units and index families, and its own hash
(:func:`firm_concept_schema_sha256`). Nothing in the household schema reads
this module, and this module never passes a firm concept to
:func:`microcosm.frame.concepts.concept_schema_sha256`.

Firm concepts live on the root entity of a root frame
(:meth:`microcosm.frame.EntitySchema.root`, entity ``"firm"``). No code reads
them yet: they declare what the firm columns mean, for the firm sources and
the firm ``ConceptMapping`` that come later.

Amounts follow the household convention: whole units of the frame's declared
currency (never thousands), nominal, at the prices of the concept's period.

**Industry.** ``industry_division`` uses ISIC Rev. 4 divisions: 21 sections
and 88 two-digit divisions (UNSD, "International Standard Industrial
Classification of All Economic Activities (ISIC) Revision 4", classification
detail page, "Classification Structure"). UK SIC 2007 is "the national
version of NACE Rev. 2" and "both systems are identical down to the 4 digit
'class' level" (Government Analysis Function, "Review of UK Standard
Industrial Classifications 2007", section "What is NACE?"). NACE Rev. 2's
sections and two-digit divisions are each "identical to ISIC" (Eurostat,
"Statistical Classification of Economic Activities in the European
Community", Interoperable Europe Portal, "Long description"; the four levels
are set by Regulation (EC) No 1893/2006, Article 2(1)). So a UK SIC 2007
division code is an ISIC Rev. 4 division code with no mapping. A later
revision (ISIC Rev. 5, NACE Rev. 2.1, UK SIC 2026) is a new concept, not a
new domain for this one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256

from microcosm.frame.concepts import ProvenanceClass, TemporalBasis, TransportRule

__all__ = [
    "FIRM_CONCEPTS",
    "FIRM_CONCEPT_BY_ID",
    "FIRM_CONCEPT_ENTITY",
    "FIRM_CONCEPT_SCHEMA_VERSION",
    "FirmConcept",
    "FirmIndexFamily",
    "FirmMonetaryHandling",
    "FirmUnit",
    "ISIC_REV4_DIVISIONS",
    "LEGAL_FORMS",
    "firm_concept",
    "firm_concept_schema_sha256",
]

#: Bumped whenever the hashed contract of any firm concept changes.
FIRM_CONCEPT_SCHEMA_VERSION = 1

#: The entity firm concepts live on: the root entity of a firm frame.
FIRM_CONCEPT_ENTITY = "firm"

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_FIRM_ID = re.compile(r"^fact:firm\.([a-z][a-z0-9_]*)$")
_DTYPE_KINDS: tuple[str, ...] = ("float", "int", "bool", "str")
_PERIOD_SEMANTICS: tuple[str, ...] = ("year", "month", "point")


class FirmUnit(StrEnum):
    """The unit a firm concept's values are expressed in."""

    #: Whole units of the frame's declared currency.
    BASE_CURRENCY = "base_currency"
    #: A non-negative whole number of things (persons, sites).
    COUNT = "count"
    CATEGORY = "category"
    BOOLEAN = "boolean"


class FirmIndexFamily(StrEnum):
    """The index family that moves a firm amount across years.

    A declaration for aging and transport, not an index series. Kept apart
    from the household ``IndexFamily`` so the household hash does not move.
    """

    #: Nominal output: sales and purchases move with output prices and volume.
    NOMINAL_OUTPUT = "nominal_output"
    #: Average earnings.
    EARNINGS = "earnings"


@dataclass(frozen=True)
class FirmMonetaryHandling:
    """Price-level handling for a firm amount.

    Every amount is nominal, in whole units of the frame's currency.

    Attributes:
        index_family: The index family that moves the amount across years.
        signed: Whether the amount may be negative.
    """

    index_family: FirmIndexFamily
    signed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "index_family", FirmIndexFamily(self.index_family))

    @property
    def price_basis(self) -> str:
        """Always ``"nominal"``: prices of the concept's own period."""
        return "nominal"


@dataclass(frozen=True, kw_only=True)
class FirmConcept:
    """One engine-neutral primitive fact about a firm.

    Attributes:
        id: ``fact:firm.<name>``.
        label: A short human label.
        definition: What the value includes and excludes.
        dtype: Kernel dtype kind: ``float``, ``int``, ``bool`` or ``str``.
        unit: The unit values are expressed in.
        period: Kernel period semantics: ``year``, ``month`` or ``point``.
        temporal_basis: What the value measures over its period.
        provenance: How values come to exist.
        transport: What transport does with the column.
        monetary: Set exactly when the unit is ``base_currency``.
        domain: The closed category set; set exactly when the unit is
            ``category``. Values are snake_case.
        lower: Inclusive lower bound for numeric values, if any.
        upper: Upper bound for numeric values, if any.
        upper_inclusive: Whether :attr:`upper` itself is allowed.
        standard: The classification or definition the concept follows.

    No firm concept is nullable: a firm whose value is not known needs an
    explicit domain value (``unknown``) or is refused.
    """

    id: str
    label: str
    definition: str
    dtype: str
    unit: FirmUnit
    period: str
    temporal_basis: TemporalBasis
    provenance: ProvenanceClass
    transport: TransportRule
    monetary: FirmMonetaryHandling | None = None
    domain: tuple[str, ...] = ()
    lower: float | None = None
    upper: float | None = None
    upper_inclusive: bool = True
    standard: str | None = None

    def __post_init__(self) -> None:
        for name, enum in (
            ("unit", FirmUnit),
            ("temporal_basis", TemporalBasis),
            ("provenance", ProvenanceClass),
            ("transport", TransportRule),
        ):
            object.__setattr__(self, name, enum(getattr(self, name)))
        if _FIRM_ID.match(self.id) is None:
            raise ValueError(
                f"Firm concept id {self.id!r} must have the form 'fact:firm.<name>'."
            )
        if not self.label or not self.definition:
            raise ValueError(
                f"Firm concept {self.id!r} needs a label and a definition."
            )
        if self.dtype not in _DTYPE_KINDS:
            raise ValueError(
                f"Firm concept {self.id!r} dtype must be one of {_DTYPE_KINDS}."
            )
        if self.period not in _PERIOD_SEMANTICS:
            raise ValueError(
                f"Firm concept {self.id!r} period must be one of {_PERIOD_SEMANTICS}."
            )
        if self.temporal_basis is TemporalBasis.ANNUAL_FLOW and self.period != "year":
            raise ValueError(
                f"Firm concept {self.id!r}: an annual flow's period is year, "
                f"not {self.period}."
            )
        self._validate_unit_contract()
        self._validate_bounds()
        self._validate_transport()

    def _validate_unit_contract(self) -> None:
        is_money = self.unit is FirmUnit.BASE_CURRENCY
        if is_money != (self.monetary is not None):
            raise ValueError(
                f"Firm concept {self.id!r}: monetary handling is required "
                "exactly for base_currency amounts."
            )
        if is_money and self.dtype != "float":
            raise ValueError(f"Firm amount {self.id!r} must be float.")
        if self.unit is FirmUnit.COUNT and (self.dtype != "int" or self.lower != 0):
            raise ValueError(f"Firm count {self.id!r} must be int with lower bound 0.")
        is_category = self.unit is FirmUnit.CATEGORY
        if is_category != bool(self.domain):
            raise ValueError(
                f"Firm concept {self.id!r}: a domain is required exactly for "
                "category concepts."
            )
        if is_category:
            if self.dtype != "str":
                raise ValueError(f"Firm category {self.id!r} must be str.")
            if len(set(self.domain)) != len(self.domain):
                raise ValueError(f"Firm concept {self.id!r} has duplicate categories.")
            bad = [value for value in self.domain if not _NAME_PATTERN.match(value)]
            if bad:
                raise ValueError(
                    f"Firm concept {self.id!r} categories must be snake_case: {bad}."
                )
        if (self.unit is FirmUnit.BOOLEAN) != (self.dtype == "bool"):
            raise ValueError(
                f"Firm concept {self.id!r}: the boolean unit and bool dtype "
                "go together."
            )

    def _validate_bounds(self) -> None:
        numeric = self.dtype in ("float", "int")
        if not numeric and (self.lower is not None or self.upper is not None):
            raise ValueError(
                f"Non-numeric firm concept {self.id!r} cannot have bounds."
            )
        if self.lower is not None and self.upper is not None:
            if not self.lower < self.upper:
                raise ValueError(f"Firm concept {self.id!r} bounds are empty.")
        if self.monetary is not None:
            if self.monetary.signed and self.lower is not None:
                raise ValueError(
                    f"Signed firm amount {self.id!r} cannot be bounded below."
                )
            if not self.monetary.signed and self.lower != 0.0:
                raise ValueError(
                    f"Unsigned firm amount {self.id!r} must have lower bound 0."
                )

    def _validate_transport(self) -> None:
        if self.transport is TransportRule.QUANTILE_MAP and self.monetary is None:
            raise ValueError(
                f"Only amounts can be quantile-mapped; {self.id!r} is not one."
            )
        if self.provenance is ProvenanceClass.GENERATED and (
            self.transport is not TransportRule.CARRY
        ):
            raise ValueError(f"Generated firm concept {self.id!r} must carry.")

    @property
    def entity(self) -> str:
        """Always ``"firm"``."""
        return FIRM_CONCEPT_ENTITY

    @property
    def name(self) -> str:
        """The short name, also the column's name on the firm table."""
        return self.id.split(".", 1)[1]

    def contract(self) -> dict[str, object]:
        """The concept's declared contract as canonical JSON-ready data."""
        return {
            "id": self.id,
            "label": self.label,
            "definition": self.definition,
            "dtype": self.dtype,
            "unit": self.unit.value,
            "period": self.period,
            "temporal_basis": self.temporal_basis.value,
            "provenance": self.provenance.value,
            "transport": self.transport.value,
            "monetary": None
            if self.monetary is None
            else {
                "price_basis": self.monetary.price_basis,
                "index_family": self.monetary.index_family.value,
                "signed": self.monetary.signed,
            },
            "domain": list(self.domain),
            "lower": self.lower,
            "upper": self.upper,
            "upper_inclusive": self.upper_inclusive,
            "standard": self.standard,
        }


def _division_codes() -> tuple[str, ...]:
    ranges = (
        (1, 3), (5, 9), (10, 33), (35, 35), (36, 39), (41, 43), (45, 47),
        (49, 53), (55, 56), (58, 63), (64, 66), (68, 68), (69, 75), (77, 82),
        (84, 84), (85, 85), (86, 88), (90, 93), (94, 96), (97, 98), (99, 99),
    )  # fmt: skip
    return tuple(
        f"d{code:02d}" for low, high in ranges for code in range(low, high + 1)
    )


#: The 88 ISIC Rev. 4 divisions (01-99 with gaps) as ``d01`` ... ``d99``.
ISIC_REV4_DIVISIONS: tuple[str, ...] = _division_codes()

#: Legal forms, one to one with ONS legal status codes 1 to 7 on the
#: Inter-Departmental Business Register, in code order.
LEGAL_FORMS: tuple[str, ...] = (
    "company",  # 1
    "sole_proprietor",  # 2
    "partnership",  # 3
    "public_corporation",  # 4
    "central_government",  # 5
    "local_government",  # 6 (ONS: local authority)
    "non_profit",  # 7
)

_ISIC = "ISIC Rev. 4 divisions (UN); equal to NACE Rev. 2 and UK SIC 2007 divisions"

FIRM_CONCEPTS: tuple[FirmConcept, ...] = (
    FirmConcept(
        id="fact:firm.turnover",
        label="Turnover",
        definition=(
            "Sales of goods and services invoiced by the firm in the year, "
            "excluding VAT and other taxes on products charged to customers. "
            "Whole units of the frame's currency, never thousands."
        ),
        dtype="float",
        unit=FirmUnit.BASE_CURRENCY,
        period="year",
        temporal_basis=TemporalBasis.ANNUAL_FLOW,
        provenance=ProvenanceClass.OBSERVED,
        transport=TransportRule.QUANTILE_MAP,
        monetary=FirmMonetaryHandling(FirmIndexFamily.NOMINAL_OUTPUT),
        lower=0.0,
    ),
    FirmConcept(
        id="fact:firm.input_costs",
        label="Input costs",
        definition=(
            "Purchases of goods, materials and services in the year, "
            "excluding VAT and excluding employment costs (wages, salaries "
            "and employer social contributions)."
        ),
        dtype="float",
        unit=FirmUnit.BASE_CURRENCY,
        period="year",
        temporal_basis=TemporalBasis.ANNUAL_FLOW,
        provenance=ProvenanceClass.OBSERVED,
        transport=TransportRule.QUANTILE_MAP,
        monetary=FirmMonetaryHandling(FirmIndexFamily.NOMINAL_OUTPUT),
        lower=0.0,
    ),
    FirmConcept(
        id="fact:firm.employment",
        label="Employment",
        definition=(
            "Persons working for the firm at the reference date: employees "
            "plus working proprietors and partners, as a business register "
            "counts them. Not the count of payrolled employees."
        ),
        dtype="int",
        unit=FirmUnit.COUNT,
        period="point",
        temporal_basis=TemporalBasis.REFERENCE_STATE,
        provenance=ProvenanceClass.OBSERVED,
        transport=TransportRule.CARRY,
        lower=0,
    ),
    FirmConcept(
        id="fact:firm.paybill",
        label="Paybill",
        definition=(
            "Gross wages and salaries paid to the firm's employees in the "
            "year, before income tax and employee social contributions. "
            "Excludes employer social contributions (employer national "
            "insurance and employer pension contributions) and pay to "
            "working proprietors who are not employees."
        ),
        dtype="float",
        unit=FirmUnit.BASE_CURRENCY,
        period="year",
        temporal_basis=TemporalBasis.ANNUAL_FLOW,
        provenance=ProvenanceClass.OBSERVED,
        transport=TransportRule.QUANTILE_MAP,
        monetary=FirmMonetaryHandling(FirmIndexFamily.EARNINGS),
        lower=0.0,
    ),
    FirmConcept(
        id="fact:firm.industry_division",
        label="Industry division",
        definition=(
            "The firm's main economic activity as an ISIC Rev. 4 division, "
            "written d01 to d99. 'unknown' when the source records no "
            "classifiable activity."
        ),
        dtype="str",
        unit=FirmUnit.CATEGORY,
        period="point",
        temporal_basis=TemporalBasis.REFERENCE_STATE,
        provenance=ProvenanceClass.OBSERVED,
        transport=TransportRule.CARRY,
        domain=(*ISIC_REV4_DIVISIONS, "unknown"),
        standard=_ISIC,
    ),
    FirmConcept(
        id="fact:firm.legal_form",
        label="Legal form",
        definition=(
            "The firm's legal form, one value per ONS legal status code 1 to "
            "7: company (1), sole_proprietor (2), partnership (3), "
            "public_corporation (4), central_government (5), local_government "
            "(6, ONS 'local authority'), non_profit (7)."
        ),
        dtype="str",
        unit=FirmUnit.CATEGORY,
        period="point",
        temporal_basis=TemporalBasis.REFERENCE_STATE,
        provenance=ProvenanceClass.OBSERVED,
        transport=TransportRule.CARRY,
        domain=LEGAL_FORMS,
        standard="ONS legal status, Inter-Departmental Business Register",
    ),
)

FIRM_CONCEPT_BY_ID: dict[str, FirmConcept] = {item.id: item for item in FIRM_CONCEPTS}
if len(FIRM_CONCEPT_BY_ID) != len(FIRM_CONCEPTS):  # pragma: no cover - import guard
    raise ValueError("Firm concept ids must be unique.")


def firm_concept(concept_id: str) -> FirmConcept:
    """Return the firm concept with id ``concept_id``.

    Raises:
        KeyError: If no firm concept has that id.
    """

    try:
        return FIRM_CONCEPT_BY_ID[concept_id]
    except KeyError:
        raise KeyError(f"Unknown firm concept {concept_id!r}.") from None


def firm_concept_schema_sha256(concepts: Iterable[FirmConcept] = FIRM_CONCEPTS) -> str:
    """SHA-256 of the firm registry's declared contracts.

    The payload names its registry (``"firm"``) and carries its own version,
    so it can never equal a household concept-schema hash.
    """

    payload = {
        "registry": "firm",
        "version": FIRM_CONCEPT_SCHEMA_VERSION,
        "concepts": [item.contract() for item in concepts],
    }
    encoded = json.dumps(
        payload, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sha256(encoded).hexdigest()
