"""Canada's TRANSPORT package (ruling d3930) is value-free, 2022 and P3-clear.

PR 1 adds ``build/ca/`` as a data-only spec package: six parked calibration
series (680 cells) in ``target_references.json`` and one parked CREATE mass
fact in ``mass_references.json``. Invariants:

- Inventory: the six series ids, each with its own cell count (60, 240, 120,
  120, 120 and 20), and one mass fact.
- Products: each row is bound to its reviewed eight-digit product id. Every
  field that names a product (the row name, ``source_measure_id``,
  ``record_set_id``, ``product_id``, ``table_id``, ``metadata_request`` and
  the landing-page pid) names that product. ``metadata_url`` is the one
  reviewed metadata endpoint, each series' landing URL is the reviewed page
  for its own pid, and no other string in a row, read raw or URL-decoded
  once, names a second product in the cube, table or pid spelling.
- P1: every reference row in both documents is reference year 2022, as its
  period and as its metadata ``reference_year``.
- P3: no row names a product id on the forbidden list below, in
  ``metadata_url`` or any of the fields that carry one, and every row records
  ``p3_status`` "clear"; no string of a row, read the same way, names one
  either. The list lives here, not under ``build/ca/``,
  because a transport run's ``build-status.json`` records the SHA-256 of each
  JSON resource the package declares, and a stub there would read as frozen.
  Subject code 110402 and the nine patterns have no machine rule or row
  field, so each kept table was checked at table level by review; the rows
  record that check. An exhaustive test plants every forbidden id, in each
  spelling, into each of those fields of each row (all but ``metadata_url``,
  which the product test pins exactly), the landing pid also percent-encoded,
  and requires the scan to catch every one of the 2,016 plants in the field
  it was planted in.
- Value-free: no document in the package carries a ``value``, ``values``,
  ``observed`` or ``observed_value`` key at any depth, except the ``value``
  of a vintage authority in ``spec/sources.yaml``, which names a vintage.
  Each reference document (the target document's hierarchy and profile at
  every depth), each row, the mass row's hierarchy and each row's selector
  and metadata hold only reviewed keys. Each selector and row field has its
  reviewed type (``dimensions`` a list of names, every other field a
  scalar), and the metadata values and the mass hierarchy's leaves are
  strings, so a key nested anywhere in a row fails. Observed values live only
  in Ledger.
- Parked: every row carries an explicit activation status that is a
  ``requires_`` marker, and the Ledger compiler refuses each one as a
  placeholder. The compiler does not refuse a row with no status, so an
  omitted status fails here.
- Donor: the support artifact holds exactly its reviewed keys and values, so
  a revision, digest, size or filename field, or a moving ref inside a URL,
  fails, and its stage holds exactly its reviewed keys, values and
  operations, so a stage-level fallback or a moving revision written into its
  notes fails; no run may start before a donor release
  carrying microcosm#1910 and microcosm#1952 is pinned.
- Receipts: ``spec/sources.yaml`` records the sha256 and byte size of
  ``source_stages.json`` and ``geography_spine.json`` (a differential check
  of two records of one fact).
- Gates: no entry can stop a run. Every entry is diagnostic except
  ``reported_cell_support``, which is release_blocking only because the
  loader requires one such entry, and is not_applicable, so it never runs.

The snapshot pins among these hold the package as PR 1 ships it, before
activation:
- the document and series inventory and the per-series cell counts;
- the row, selector and metadata key sets, and each field's type;
- the parked statuses;
- the donor artifact, stage and vintage-authority values.

PR 2 must replace them with frozen-manifest, explicit-active and
exact-donor-pin assertions, and must not loosen them. Fanning out references
means adding a typed entry for each new selector field. P1, P3 and
value-free stay as they are.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
from collections.abc import Iterator, Mapping
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.ledger_targets import (
    LedgerTargetReference,
    compile_ledger_target_references,
)
from microcosm.build.spec_engine import load_yaml12
from test_support.paths import paths_for

_BUILD = paths_for("microcosm-build")
CA_ROOT = _BUILD.package / "src/microcosm/build/ca"
REFERENCE_FILES = ("target_references.json", "mass_references.json")
#: Every document the package ships: its manifest and the 11 resources the
#: manifest declares.
PACKAGE_DOCUMENTS = (
    "country_package.json",
    "checks.json",
    "geography_spine.json",
    "mass_references.json",
    "source_stages.json",
    "spec/bundle.yaml",
    "spec/catalogs.yaml",
    "spec/geography.yaml",
    "spec/sources.yaml",
    "spec/spine.yaml",
    "spec/vintages.yaml",
    "target_references.json",
)
FORBIDDEN_VALUE_KEYS = {"value", "values", "observed", "observed_value"}
#: The vintages ``spec/sources.yaml``'s vintage authorities name in their
#: ``value`` key, the one reviewed use of that key in the package.
VINTAGE_AUTHORITY_VALUES = ("2021_province", "2021_province_roster", "HARVEST_REQUIRED")

#: Each row's reviewed Statistics Canada product, as an eight-digit cube id.
REVIEWED_PRODUCT_IDS = {
    "CA22-R01": "17100005",
    "CA22-R02": "14100327",
    "CA22-R03C": "11100239",
    "CA22-R03A": "11100239",
    "CA22-R05C": "11100239",
    "CA22-R07": "46100083",
    "CA22-M01": "17100005",
}
MASS_ROW = "CA22-M01"
#: The one reviewed metadata endpoint every row cites.
METADATA_URL = "https://www150.statcan.gc.ca/t1/wds/rest/getCubeMetadata"

#: Each series' planned cells before suppression, from its listed breakdown.
SERIES_CELL_COUNTS = {
    "CA22-R01": 3 * 2 * 10,  # ages 0-5, 6-9, 10-14; 2 genders; 10 provinces
    "CA22-R02": 12 * 2 * 10,  # 12 age bands from 15-19 to 70 and over
    "CA22-R03C": 6 * 2 * 10,  # 6 age bands from 15-24 to 65 and over
    "CA22-R03A": 6 * 2 * 10,
    "CA22-R05C": 6 * 2 * 10,
    "CA22-R07": 2 * 10,  # owner and renter
}

#: Each reference document's reviewed top-level keys. A document-level
#: ``harvested_count`` or ``harvested_totals`` fails until review adds it.
DOCUMENT_KEYS = {
    "target_references.json": frozenset(
        {
            "country",
            "description",
            "allowed_value_operations",
            "schema_version",
            "hierarchy",
            "target_profile",
            "target_references",
        }
    ),
    "mass_references.json": frozenset(
        {"country", "reference_set", "description", "target_references"}
    ),
}
#: The path to each key inside the target document's ``hierarchy`` and
#: ``target_profile``, so a key added at any depth of either fails.
TARGET_DOCUMENT_KEY_PATHS = {
    "hierarchy": frozenset(
        {
            ("categories",),
            ("categories", "statcan.demography"),
            ("categories", "statcan.demography", "label"),
            ("categories", "statcan.demography", "provider_id"),
            ("categories", "statcan.housing"),
            ("categories", "statcan.housing", "label"),
            ("categories", "statcan.housing", "provider_id"),
            ("categories", "statcan.income"),
            ("categories", "statcan.income", "label"),
            ("categories", "statcan.income", "provider_id"),
            ("providers",),
            ("providers", "statcan"),
            ("providers", "statcan", "label"),
        }
    ),
    "target_profile": frozenset({("hierarchy_reconciliations",), ("schema_version",)}),
}
#: The top-level keys every reference row carries.
_COMMON_ROW_KEYS = frozenset(
    {
        "name",
        "ledger_selector",
        "entity",
        "measure",
        "period",
        "period_match_policy",
        "assertion_policy",
        "family",
        "metadata",
        "notes",
    }
)
#: Each row's reviewed top-level keys: the common keys plus the category,
#: filter, sign or hierarchy that row has. A row-level ``se``,
#: ``expected_member_count`` or ``ledger_fact_key`` fails until review adds it.
ROW_KEYS = {
    "CA22-R01": _COMMON_ROW_KEYS | {"category_id"},
    "CA22-R02": _COMMON_ROW_KEYS | {"category_id"},
    "CA22-R03C": _COMMON_ROW_KEYS | {"category_id", "filter"},
    "CA22-R03A": _COMMON_ROW_KEYS | {"category_id", "signed"},
    "CA22-R05C": _COMMON_ROW_KEYS | {"category_id", "filter"},
    "CA22-R07": _COMMON_ROW_KEYS | {"category_id", "filter"},
    "CA22-M01": _COMMON_ROW_KEYS | {"hierarchy"},
}
#: The path to each key of the mass row's ``hierarchy``, so a key added at any
#: depth of it fails.
MASS_HIERARCHY_KEY_PATHS = frozenset(
    {
        ("provider",),
        ("provider", "id"),
        ("provider", "label"),
        ("category",),
        ("category", "id"),
        ("category", "label"),
        ("category", "provider_id"),
        ("target_label",),
    }
)
#: The two of those paths that hold a mapping; every other path holds a string.
MASS_HIERARCHY_CONTAINERS = frozenset({("provider",), ("category",)})
#: The reviewed ``ledger_selector`` keys, the same on every row, and each
#: one's type. ``dimensions`` is a list of names; nothing else nests.
SELECTOR_TYPES = {
    "source_name": str,
    "source_measure_id": str,
    "source_concept": str,
    "entity_name": str,
    "record_set_id": str,
    "period_type": str,
    "period_value": int,
    "geography_level": str,
    "geography_vintage": str,
    "dimensions": list,
}
SELECTOR_KEYS = frozenset(SELECTOR_TYPES)
#: The type of each row field other than the selector, the metadata (whose
#: values are all strings) and the mass row's hierarchy (whose leaves are).
ROW_SCALAR_TYPES = {
    "name": str,
    "entity": str,
    "measure": str,
    "period": int,
    "period_match_policy": str,
    "assertion_policy": str,
    "family": str,
    "notes": str,
    "category_id": str,
    "filter": str,
    "signed": bool,
}
_SERIES_METADATA_KEYS = frozenset(
    {
        "contract_target_id",
        "activation_status",
        "target_role",
        "criticality",
        "measure_kind",
        "publisher",
        "table_id",
        "product_id",
        "series",
        "cells",
        "cell_count",
        "geography",
        "universe",
        "unit",
        "reference_year",
        "reference_period",
        "release_vintage",
        "metadata_url",
        "metadata_request",
        "metadata_read_utc",
        "landing_url",
        "licence_name",
        "licence_url",
        "p3_status",
        "holdout_overlap",
        "rule_outputs_needed",
        "imputed_transfers_needed",
        "frame_column",
        "frame_column_without_rule",
        "method_row",
    }
)
#: Each row's reviewed metadata keys. Any other key, ``harvested_count`` say,
#: fails until review adds it here.
REVIEWED_METADATA_KEYS = {
    "CA22-R01": _SERIES_METADATA_KEYS,
    "CA22-R02": _SERIES_METADATA_KEYS,
    "CA22-R03C": _SERIES_METADATA_KEYS
    | {"cis_concept", "replaces", "count_convention"},
    "CA22-R03A": _SERIES_METADATA_KEYS | {"cis_concept", "replaces"},
    "CA22-R05C": _SERIES_METADATA_KEYS | {"aggregate_row", "count_convention"},
    "CA22-R07": _SERIES_METADATA_KEYS | {"conditional_on"},
    "CA22-M01": frozenset(
        {
            "contract_target_id",
            "activation_status",
            "criticality",
            "measure_kind",
            "publisher",
            "target_role",
            "reference_set",
            "method_card_row",
            "fact_aggregation",
            "ageing",
            "table_id",
            "product_id",
            "reference_year",
            "reference_period",
            "release_vintage",
            "p3_status",
            "metadata_url",
            "metadata_request",
            "licence_name",
            "licence_url",
        }
    ),
}

#: The support artifact's reviewed declaration, its ``integrity_note``
#: included.
DONOR_ARTIFACT = {
    "kind": "public_microdata",
    "format": "hdf5",
    "vintage": "HARVEST_REQUIRED",
    "locator": "policyengine/populace-us",
    "source": "https://huggingface.co/datasets/policyengine/populace-us",
    "repository": {
        "provider": "huggingface",
        "owner": "policyengine",
        "name_parts": ["populace-us"],
        "repo_type": "dataset",
    },
    "integrity_note": (
        "Execution must receive an exact certified revision, filename, SHA-256 "
        "and byte size from a release that carries microcosm#1910 and "
        "microcosm#1952. Those artifact coordinates are a harvest item, and no "
        "fallback to a moving revision is allowed."
    ),
}
#: The support stage's reviewed keys. A stage-level ``base_candidate`` or other
#: fallback fails until review adds it.
DONOR_STAGE_KEYS = frozenset(
    {
        "stage",
        "survey",
        "source",
        "grain",
        "artifacts",
        "operations",
        "outputs",
        "nonnegative_outputs",
        "notes",
    }
)
#: The support stage's reviewed values apart from its artifact and operation,
#: so a moving revision written into its notes or survey fails.
DONOR_STAGE_VALUES = {
    "stage": "load_populace_us_support_pool",
    "survey": (
        "Microcosm US support population (US donor support records), "
        "release not yet pinned"
    ),
    "grain": "person",
    "outputs": [
        "person_id",
        "household_id",
        "person_household_id",
        "source_household_id",
        "household_weight",
        "support_stratum",
        "donor_country_code",
        "age",
        "sex",
    ],
    "nonnegative_outputs": ["household_weight", "age"],
    "notes": (
        "HARVEST_REQUIRED is an explicit refusal marker, not a claimed donor "
        "vintage. The weight gates aggregate on source_household_id. This "
        "stage declares only the donor columns the Frame carries; the "
        "census-family builder and the money and tenure transport steps "
        "arrive with the TRANSPORT text, before it is frozen."
    ),
}
#: The support stage's one reviewed operation.
DONOR_OPERATIONS = [
    {
        "kind": "read_tables",
        "tables": ["person", "household"],
        "weight": "household_weight",
    }
]

#: The P3 forbidden list (settlement D12): Statistics Canada tables that
#: publish an H4, H5, H8 or H9 cell or are computed from the CIS PUMF. PR 2's
#: transport_preregistration.json carries the same list, and a PR 2 test
#: asserts the two are equal.
P3_FORBIDDEN_PRODUCT_IDS = frozenset(
    {
        "11100135",
        "11100136",
        "11100232",
        "11100190",
        "11100009",
        "11100012",
        "11100017",
        "11100018",
        "11100020",
    }
)
P3_FORBIDDEN_SUBJECT_CODE = "110402"
P3_FORBIDDEN_PATTERNS = (
    "cis_low_income_any",
    "gis_sa_or_income_tax_by_family_type",
    "tax_by_income_and_age",
    "employment_or_earnings_by_family_role_or_youngest_child_age",
    "persons_by_age_and_family_role",
    "dual_or_single_earner_couple_families",
    "young_adults_living_with_parents",
    "rent_or_rent_to_income_by_tenure_2022",
    "computed_from_cis_pumf",
)
HOLDOUT_IDENTITY = "72M0003X2024001"

#: A Statistics Canada product id as an eight-digit cube number, a hyphenated
#: table number with or without its two-digit view suffix, or a ten-digit pid.
_PRODUCT_ID = re.compile(r"(?<!\d)(\d{2})-?(\d{2})-?(\d{4})(?:-?\d{2})?(?!\d)")
_LANDING_PAGE = "https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid="
#: The spellings the P3 test writes a forbidden id in: the cube number, the
#: table number with and without its view suffix, and the ten-digit pid.
_SPELLINGS = ("cube", "table", "table_bare", "pid")
#: The row fields the P3 test plants a forbidden id into: every field the scan
#: reads but ``metadata_url``, which the product test pins exactly.
#: ``landing_url_encoded`` writes the landing pid percent-encoded.
_PLANTED_FIELDS = (
    "name",
    "source_measure_id",
    "record_set_id",
    "product_id",
    "table_id",
    "metadata_request",
    "landing_url",
    "landing_url_encoded",
)


def _load(name: str) -> dict[str, Any]:
    return json.loads((CA_ROOT / name).read_text(encoding="utf-8"))


def _document(relative: str) -> Any:
    text = (CA_ROOT / relative).read_text(encoding="utf-8")
    if relative.endswith(".yaml"):
        return load_yaml12(text, source=f"ca/{relative}")
    return json.loads(text)


def _rows(name: str) -> list[dict[str, Any]]:
    return _load(name)["target_references"]


def _all_rows() -> list[dict[str, Any]]:
    return [row for name in REFERENCE_FILES for row in _rows(name)]


def _key_paths(value: object, path: tuple = ()) -> Iterator[tuple]:
    """The path to every mapping key in a document, the key last."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            yield (*path, key)
            yield from _key_paths(child, (*path, key))
    elif isinstance(value, list | tuple):
        for index, child in enumerate(value):
            yield from _key_paths(child, (*path, index))


def _at(document: object, path: tuple) -> object:
    for step in path:
        document = document[step]
    return document


def _names_a_vintage(relative: str, path: tuple) -> bool:
    """Whether ``path`` is a vintage authority's ``value`` in sources.yaml."""

    return (
        relative == "spec/sources.yaml"
        and len(path) == 5
        and path[0] == "sources"
        and path[2] == "vintage_authorities"
        and path[4] == "value"
    )


def _nested_strings(value: object) -> Iterator[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield str(key)
            yield from _nested_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _nested_strings(child)
    elif isinstance(value, str):
        yield value


def _product_id_fields(row: Mapping[str, Any]) -> dict[str, str]:
    """Every field of a row that names, or could name, a Statistics Canada product."""

    selector = row.get("ledger_selector", {})
    metadata = row.get("metadata", {})
    landing = str(metadata.get("landing_url", ""))
    pids = parse_qs(urlsplit(landing).query).get("pid", [])
    return {
        "name": str(row.get("name", "")),
        "source_measure_id": str(selector.get("source_measure_id", "")),
        "record_set_id": str(selector.get("record_set_id", "")),
        "product_id": str(metadata.get("product_id", "")),
        "table_id": str(metadata.get("table_id", "")),
        "metadata_request": str(metadata.get("metadata_request", "")),
        "metadata_url": str(metadata.get("metadata_url", "")),
        "landing_url": landing,
        "landing_pid": " ".join(pids),
    }


def _product_ids(text: str) -> set[str]:
    return {"".join(match.groups()) for match in _PRODUCT_ID.finditer(text)}


def _product_ids_raw_or_decoded(text: str) -> set[str]:
    """The product ids a string names, read raw or URL-decoded."""

    return _product_ids(text) | _product_ids(unquote(text))


def _row_products(row: Mapping[str, Any]) -> set[str]:
    """Every product id any string of a row names, read raw or URL-decoded."""

    return {
        product
        for text in _nested_strings(row)
        for product in _product_ids_raw_or_decoded(text)
    }


def _row_shape_problems(row: Mapping[str, Any]) -> list[str]:
    """How a reference row departs from its reviewed keys and field types."""

    target = row["metadata"]["contract_target_id"]
    problems = []
    if set(row) != ROW_KEYS[target]:
        problems.append("row keys")
    selector = row["ledger_selector"]
    if set(selector) != SELECTOR_KEYS:
        problems.append("selector keys")
    for key, kind in SELECTOR_TYPES.items():
        if type(selector.get(key)) is not kind:
            problems.append(f"selector {key} type")
    if not all(type(name) is str for name in selector.get("dimensions") or ()):
        problems.append("selector dimensions members")
    if set(row["metadata"]) != REVIEWED_METADATA_KEYS[target]:
        problems.append("metadata keys")
    if not all(type(text) is str for text in row["metadata"].values()):
        problems.append("metadata value type")
    for key in set(row) - {"ledger_selector", "metadata", "hierarchy"}:
        if type(row[key]) is not ROW_SCALAR_TYPES.get(key):
            problems.append(f"{key} type")
    if target == MASS_ROW:
        hierarchy = row["hierarchy"]
        if set(_key_paths(hierarchy)) != MASS_HIERARCHY_KEY_PATHS:
            problems.append("hierarchy keys")
        for path in MASS_HIERARCHY_KEY_PATHS & set(_key_paths(hierarchy)):
            value = _at(hierarchy, path)
            if path in MASS_HIERARCHY_CONTAINERS:
                reviewed = isinstance(value, Mapping)
            else:
                reviewed = type(value) is str
            if not reviewed:
                problems.append(f"hierarchy {'.'.join(path)} type")
    return problems


def _document_with_row(target: str, mutate: Any) -> tuple[str, dict[str, Any]]:
    """The reference document holding ``target``'s row, that row mutated."""

    name = "mass_references.json" if target == MASS_ROW else "target_references.json"
    document = _load(name)
    (row,) = [
        row
        for row in document["target_references"]
        if row["metadata"]["contract_target_id"] == target
    ]
    assert _row_shape_problems(row) == [], target
    mutate(row)
    return name, document


def _p3_hits(rows: list[Mapping[str, Any]]) -> list[tuple[str, str, str]]:
    return sorted(
        (str(row.get("name", "")), field, product_id)
        for row in rows
        for field, text in _product_id_fields(row).items()
        for product_id in _product_ids(text) & P3_FORBIDDEN_PRODUCT_IDS
    )


def _table(product: str) -> str:
    return f"{product[:2]}-{product[2:4]}-{product[4:]}-01"


def _reference(row: Mapping[str, Any]) -> LedgerTargetReference:
    # category_id and hierarchy are document-level authoring fields the
    # package loader resolves; the compiler's refusal reads only metadata.
    return LedgerTargetReference(
        **{
            key: value
            for key, value in row.items()
            if key not in {"category_id", "hierarchy"}
        }
    )


class TestCanadaTransportReferences:
    def test_the_inventory_is_six_series_of_680_cells_and_one_mass_fact(self) -> None:
        targets = _rows("target_references.json")
        mass = _rows("mass_references.json")
        # Each series keeps its own count, so compensating changes fail.
        assert {
            row["metadata"]["contract_target_id"]: row["metadata"]["cell_count"]
            for row in targets
        } == {target: str(cells) for target, cells in SERIES_CELL_COUNTS.items()}
        assert [row["metadata"]["contract_target_id"] for row in targets] == list(
            SERIES_CELL_COUNTS
        )
        assert sum(SERIES_CELL_COUNTS.values()) == 680
        assert [row["metadata"]["contract_target_id"] for row in mass] == [MASS_ROW]
        names = [row["name"] for row in _all_rows()]
        assert len(set(names)) == len(names)
        assert {row["metadata"]["target_role"] for row in targets} == {"calibration"}
        assert mass[0]["metadata"]["target_role"] == "pre_calibration"
        assert _load("mass_references.json")["reference_set"] == "mass"

    def test_the_loader_reads_every_calibration_row(self) -> None:
        spec = load_country_spec("ca")
        assert [reference.name for reference in spec.target_references] == [
            row["name"] for row in _rows("target_references.json")
        ]

    def test_each_row_names_only_its_reviewed_product(self) -> None:
        rows = _all_rows()
        assert [row["metadata"]["contract_target_id"] for row in rows] == list(
            REVIEWED_PRODUCT_IDS
        )
        for row in rows:
            target = row["metadata"]["contract_target_id"]
            product = REVIEWED_PRODUCT_IDS[target]
            selector, metadata = row["ledger_selector"], row["metadata"]
            assert row["name"].startswith(f"ca22_statcan_{product}_"), target
            assert selector["source_measure_id"] == product, target
            assert selector["record_set_id"].startswith(
                f"statcan.{_table(product)}.ref2022."
            ), target
            assert metadata["product_id"] == product, target
            assert metadata["table_id"] == _table(product), target
            assert metadata["metadata_request"] == f"POST productId {product}", target
            assert metadata["metadata_url"] == METADATA_URL, target
            if target == MASS_ROW:
                # The mass row cites the cube's metadata request only.
                assert "landing_url" not in metadata
            else:
                # Scheme, host, path and pid are all fixed.
                assert metadata["landing_url"] == f"{_LANDING_PAGE}{product}01", target
            # Each field that names a product names this one; metadata_url,
            # pinned above, names none.
            for field, text in _product_id_fields(row).items():
                if text and field != "metadata_url":
                    assert _product_ids(text) == {product}, (target, field)
            # No other string of the row (notes, series and source_concept
            # among them), read raw or URL-decoded, names a second product.
            assert _row_products(row) == {product}, target

    @pytest.mark.parametrize("name", REFERENCE_FILES)
    def test_p1_every_row_is_reference_year_2022(self, name: str) -> None:
        rows = _rows(name)
        assert rows
        for row in rows:
            assert row["period"] == 2022
            assert row["period_match_policy"] == "exact"
            assert row["ledger_selector"]["period_value"] == 2022
            assert row["metadata"]["reference_year"] == "2022"

    @pytest.mark.parametrize("name", REFERENCE_FILES)
    def test_p3_no_row_names_a_forbidden_product_and_each_is_clear(
        self, name: str
    ) -> None:
        # test_each_row_names_only_its_reviewed_product shows the scanned
        # fields carry real ids (metadata_url, which names none, it pins
        # exactly), so this scan does not pass on empty fields.
        rows = _rows(name)
        assert _p3_hits(rows) == []
        for row in rows:
            assert row["metadata"]["p3_status"] == "clear"
            # No string of the row, read raw or URL-decoded, names one.
            assert not _row_products(row) & P3_FORBIDDEN_PRODUCT_IDS, row["name"]
        text = " ".join(_nested_strings(_load(name)))
        assert HOLDOUT_IDENTITY not in text

    def test_p3_scan_catches_every_planted_forbidden_product(self) -> None:
        """Every forbidden id, in each spelling, in each planted field of each row."""

        base = _all_rows()
        assert _p3_hits(base) == []
        cases = list(
            itertools.product(
                sorted(P3_FORBIDDEN_PRODUCT_IDS),
                _SPELLINGS,
                _PLANTED_FIELDS,
                range(len(base)),
            )
        )
        # 9 ids, 4 spellings, 8 planted fields and 7 rows.
        assert len(cases) == 2016
        for product, spelling, field, index in cases:
            case = f"{product} in {spelling} spelling in {field} of row {index}"
            rows = list(base)
            row = rows[index] = copy.deepcopy(base[index])
            pid = {
                "cube": product,
                "table": _table(product),
                "table_bare": _table(product).removesuffix("-01"),
                "pid": f"{product}01",
            }[spelling]
            written = f"pid={pid}" if spelling == "pid" else pid
            if field == "landing_url":
                row["metadata"][field] = _LANDING_PAGE + pid
            elif field == "landing_url_encoded":
                # Every character percent-encoded: only the decoded pid names it.
                encoded = "".join(f"%{byte:02X}" for byte in pid.encode("ascii"))
                row["metadata"]["landing_url"] = _LANDING_PAGE + encoded
                assert not _product_ids(_LANDING_PAGE + encoded), case
            elif field == "name":
                row["name"] = f"ca22_statcan_{written}_planted"
            elif field in {"source_measure_id", "record_set_id"}:
                row["ledger_selector"][field] = f"statcan.{written}.ref2022"
            elif field == "metadata_request":
                row["metadata"][field] = f"POST productId {written}"
            else:
                row["metadata"][field] = written
            # The hit must name the planted field: a raw landing URL is caught
            # as landing_url (not only through its pid), an encoded one as
            # landing_pid.
            caught_as = "landing_pid" if field == "landing_url_encoded" else field
            hit = (row["name"], caught_as, product)
            assert hit in _p3_hits(rows), f"the scan missed {case}"

    def test_p3_lists_are_the_settlement_s(self) -> None:
        # The ids again, in table spelling, so replacing one entry of the
        # constant with another eight-digit id fails here.
        settlement_tables = (
            "11-10-0135",
            "11-10-0136",
            "11-10-0232",
            "11-10-0190",
            "11-10-0009",
            "11-10-0012",
            "11-10-0017",
            "11-10-0018",
            "11-10-0020",
        )
        assert {
            product for table in settlement_tables for product in _product_ids(table)
        } == P3_FORBIDDEN_PRODUCT_IDS
        assert len(P3_FORBIDDEN_PRODUCT_IDS) == len(settlement_tables) == 9
        assert all(re.fullmatch(r"\d{8}", value) for value in P3_FORBIDDEN_PRODUCT_IDS)
        assert P3_FORBIDDEN_SUBJECT_CODE == "110402"
        # The patterns again, so replacing or reordering one fails here.
        assert P3_FORBIDDEN_PATTERNS == (
            "cis_low_income_any",
            "gis_sa_or_income_tax_by_family_type",
            "tax_by_income_and_age",
            "employment_or_earnings_by_family_role_or_youngest_child_age",
            "persons_by_age_and_family_role",
            "dual_or_single_earner_couple_families",
            "young_adults_living_with_parents",
            "rent_or_rent_to_income_by_tenure_2022",
            "computed_from_cis_pumf",
        )
        assert len(P3_FORBIDDEN_PATTERNS) == len(set(P3_FORBIDDEN_PATTERNS)) == 9

    def test_the_package_ships_exactly_these_documents(self) -> None:
        on_disk = sorted(
            path.relative_to(CA_ROOT).as_posix()
            for path in CA_ROOT.rglob("*")
            if path.suffix in {".json", ".yaml"}
        )
        declared = sorted(
            [
                "country_package.json",
                *(row["path"] for row in _load("country_package.json")["resources"]),
            ]
        )
        assert on_disk == declared == sorted(PACKAGE_DOCUMENTS)

    @pytest.mark.parametrize("relative", PACKAGE_DOCUMENTS)
    def test_every_document_is_value_free(self, relative: str) -> None:
        document = _document(relative)
        hits = [
            path for path in _key_paths(document) if path[-1] in FORBIDDEN_VALUE_KEYS
        ]
        vintages = [path for path in hits if _names_a_vintage(relative, path)]
        assert hits == vintages
        assert sorted(str(_at(document, path)) for path in vintages) == (
            list(VINTAGE_AUTHORITY_VALUES) if relative == "spec/sources.yaml" else []
        )

    @pytest.mark.parametrize("name", REFERENCE_FILES)
    def test_rows_hold_only_reviewed_keys(self, name: str) -> None:
        # A document-level harvested_count or harvested_totals fails.
        document = _load(name)
        assert set(document) == DOCUMENT_KEYS[name]
        if name == "target_references.json":
            # A key added at any depth of the hierarchy or profile fails.
            for part, paths in TARGET_DOCUMENT_KEY_PATHS.items():
                assert set(_key_paths(document[part])) == paths, part
        for row in _rows(name):
            # A row-level se or ledger_fact_key, an aggregate_fact_key or
            # other unreviewed selector key, a key nested in any selector or
            # row field, or a field of another type fails.
            target = row["metadata"]["contract_target_id"]
            assert _row_shape_problems(row) == [], target

    @pytest.mark.parametrize(
        ("target", "mutate", "problem"),
        [
            (
                "CA22-R01",
                lambda row: row["ledger_selector"]["dimensions"].append(
                    {"harvested_count": 123}
                ),
                "selector dimensions members",
            ),
            (
                "CA22-R01",
                lambda row: row["ledger_selector"].update(period_value="2022"),
                "selector period_value type",
            ),
            (
                "CA22-R03C",
                lambda row: row.update(filter={"harvested_count": 1}),
                "filter type",
            ),
            ("CA22-R01", lambda row: row.update(measure=38929902), "measure type"),
            (
                MASS_ROW,
                lambda row: row["hierarchy"].update(target_label=[38929902]),
                "hierarchy target_label type",
            ),
            (
                MASS_ROW,
                lambda row: row["hierarchy"].update(target_label={}),
                "hierarchy target_label type",
            ),
            (
                MASS_ROW,
                lambda row: row["hierarchy"]["provider"].update(id={}),
                "hierarchy provider.id type",
            ),
        ],
    )
    def test_row_shape_check_catches_a_nested_or_retyped_field(
        self, monkeypatch: pytest.MonkeyPatch, target: str, mutate: Any, problem: str
    ) -> None:
        """Round 2's nested selector key, and its kin, fail the reviewed-keys test."""

        name, document = _document_with_row(target, mutate)
        (row,) = [
            row
            for row in document["target_references"]
            if row["metadata"]["contract_target_id"] == target
        ]
        assert problem in _row_shape_problems(row)
        load = _load
        monkeypatch.setitem(
            globals(),
            "_load",
            lambda n: copy.deepcopy(document) if n == name else load(n),
        )
        with pytest.raises(AssertionError):
            self.test_rows_hold_only_reviewed_keys(name)

    @pytest.mark.parametrize("product", ["11100135", "98100001"])
    def test_row_scan_reads_a_percent_encoded_product_in_notes(
        self, monkeypatch: pytest.MonkeyPatch, product: str
    ) -> None:
        """Round 2's encoded citation in notes, of a forbidden or any second product."""

        encoded = "".join(f"%{byte:02X}" for byte in f"{product}01".encode("ascii"))

        def cite(row: dict[str, Any]) -> None:
            row["notes"] += f" {_LANDING_PAGE}{encoded}"

        name, document = _document_with_row("CA22-R01", cite)
        (row,) = [
            row
            for row in document["target_references"]
            if row["metadata"]["contract_target_id"] == "CA22-R01"
        ]
        own = REVIEWED_PRODUCT_IDS["CA22-R01"]
        assert not _product_ids(row["notes"]) - {own}
        assert _row_products(row) == {own, product}
        load = _load
        monkeypatch.setitem(
            globals(),
            "_load",
            lambda n: copy.deepcopy(document) if n == name else load(n),
        )
        with pytest.raises(AssertionError):
            self.test_each_row_names_only_its_reviewed_product()
        if product in P3_FORBIDDEN_PRODUCT_IDS:
            with pytest.raises(AssertionError):
                self.test_p3_no_row_names_a_forbidden_product_and_each_is_clear(name)

    @pytest.mark.parametrize("name", REFERENCE_FILES)
    def test_every_row_is_parked_and_the_compiler_refuses_it(self, name: str) -> None:
        """Each row's explicit status is a ``requires_`` marker the compiler refuses.

        The compiler refuses a nonempty status other than ``active`` but does
        not refuse a row with no status, so an omitted or empty status fails
        here rather than reaching the compiler.
        """

        for row in _rows(name):
            status = row["metadata"].get("activation_status")
            assert isinstance(status, str), row["name"]
            assert status.startswith("requires_"), row["name"]
            assert status != "requires_", row["name"]
            with pytest.raises(ValueError, match="non-executable placeholder"):
                compile_ledger_target_references([], [_reference(row)], country="ca")


class TestCanadaTransportPackage:
    def test_the_donor_is_unpinned_with_no_moving_fallback(self) -> None:
        stages = load_country_spec("ca").sources.stage_map()
        assert tuple(stages) == ("load_populace_us_support_pool",)
        stage = stages["load_populace_us_support_pool"]
        assert stage.source == DONOR_ARTIFACT["source"]
        (artifact,) = stage.artifacts
        (declared_stage,) = _load("source_stages.json")["stages"]
        (declared,) = declared_stage["artifacts"]
        sources = load_yaml12(
            (CA_ROOT / "spec/sources.yaml").read_text(encoding="utf-8"),
            source="ca/spec/sources.yaml",
        )
        (typed_stage,) = sources["stages"]
        (typed,) = typed_stage["artifacts"]
        # The stage's own keys and operations, in both records: a stage-level
        # base_candidate or an extra operation key fails.
        for record in (declared_stage, typed_stage):
            assert set(record) == DONOR_STAGE_KEYS
            assert record["operations"] == DONOR_OPERATIONS
            assert {key: record[key] for key in DONOR_STAGE_VALUES} == (
                DONOR_STAGE_VALUES
            )
            assert record["source"] == DONOR_ARTIFACT["source"]
        # The artifact's exact key set and values, its integrity note
        # included: a revision, digest, size or filename field, or a moving
        # ref inside a URL, fails.
        assert set(artifact) == set(DONOR_ARTIFACT)
        assert artifact["vintage"] == "HARVEST_REQUIRED"
        assert artifact["source"] == DONOR_ARTIFACT["source"]
        assert declared == DONOR_ARTIFACT
        assert typed == DONOR_ARTIFACT
        (support,) = [
            row
            for row in sources["sources"]
            if row["id"] == "ca_populace_us_support_contract"
        ]
        assert support["vintage_authorities"] == [
            {
                "id": "ca_support_pool_unpinned",
                "kind": "survey_period",
                "value": "HARVEST_REQUIRED",
            }
        ]

    def test_support_contract_receipts_match_the_package_files(self) -> None:
        # Differential: sources.yaml records the bytes of the two contracts.
        sources = load_yaml12(
            (CA_ROOT / "spec/sources.yaml").read_text(encoding="utf-8"),
            source="ca/spec/sources.yaml",
        )
        contracts = {
            "ca_populace_us_support_contract": "source_stages.json",
            "ca_province_assignment_contract": "geography_spine.json",
        }
        rows = {row["id"]: row for row in sources["sources"]}
        assert set(rows) == set(contracts)
        for source_id, name in contracts.items():
            raw = (CA_ROOT / name).read_bytes()
            assert rows[source_id]["sha256"] == hashlib.sha256(raw).hexdigest()
            assert rows[source_id]["byte_size"] == len(raw)

    def test_no_gate_can_stop_a_run(self) -> None:
        gates = load_country_spec("ca").gates
        assert gates.phases == ("build.end",)
        payload = _load("checks.json")
        blocking = [
            entry["id"]
            for entry in payload["checks"]
            if entry["criticality"] == "release_blocking"
        ]
        assert blocking == ["reported_cell_support"]
        (cell_support,) = [
            entry
            for entry in payload["checks"]
            if entry["id"] == "reported_cell_support"
        ]
        assert cell_support["not_applicable"].strip()
        assert "parameters" not in cell_support
        for entry in payload["checks"]:
            if entry["criticality"] == "diagnostic":
                assert entry["evidence_absent_blocks"] is False

    def test_fit_gates_cover_exactly_the_calibration_families(self) -> None:
        families = {row["family"] for row in _rows("target_references.json")}
        gates = {entry["id"]: entry for entry in _load("checks.json")["checks"]}
        assert set(gates["calibration_per_family_fit"]["parameters"]["families"]) == (
            families
        )
        assert gates["demography_per_family_fit"]["parameters"]["families"] == [
            "demography"
        ]
        assert (
            gates["weight_effective_sample_size"]["parameters"][
                "minimum_effective_sample_size"
            ]
            == 11 * 100
        )

    def test_the_package_ships_no_release_contract_and_no_python(self) -> None:
        assert load_country_spec("ca").release_contract is None
        assert not (CA_ROOT / "release_contract.json").exists()
        assert not any(path.suffix == ".py" for path in CA_ROOT.rglob("*"))
