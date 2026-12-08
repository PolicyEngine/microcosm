"""Canada's TRANSPORT package (ruling d3930) is value-free, 2022 and P3-clear.

PR 1 adds ``build/ca/`` as a data-only spec package: six parked calibration
series (680 cells) in ``target_references.json`` and one parked CREATE mass
fact in ``mass_references.json``. Invariants:

- P1: every reference row in both documents is reference year 2022, as its
  period and as its metadata ``reference_year``.
- P3: no row names a product id on the forbidden list below, in any of the
  fields that carry one, and every row records ``p3_status`` "clear". The
  list lives here, not under ``build/ca/``, because every resource there is
  hashed into a run's status file and a stub would read as frozen. Subject
  code 110402 and the nine patterns have no machine rule or row field, so
  each kept table was checked at table level by review; the rows record that
  check. A Hypothesis property plants a forbidden id, in each spelling, into
  each field of a copied row and requires the scan to catch it.
- Value-free: no row carries a ``value``, ``values``, ``observed`` or
  ``observed_value`` key at any depth. Observed values live only in Ledger.
- Parked: every row's activation status is a ``requires_`` marker, and the
  Ledger compiler refuses each one as a placeholder.
- Donor: the support stage pins no revision, digest or size, and nothing in
  its artifact falls back to a moving revision; no run may start before a
  donor release carrying microcosm#1910 and microcosm#1952 is pinned.
- Receipts: ``spec/sources.yaml`` records the sha256 and byte size of
  ``source_stages.json`` and ``geography_spine.json`` (a differential check
  of two records of one fact).
- Gates: no entry can stop a run. Every entry is diagnostic except
  ``reported_cell_support``, which is release_blocking only because the
  loader requires one such entry, and is not_applicable, so it never runs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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
FORBIDDEN_VALUE_KEYS = {"value", "values", "observed", "observed_value"}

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


def _load(name: str) -> dict[str, Any]:
    return json.loads((CA_ROOT / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, Any]]:
    return _load(name)["target_references"]


def _all_rows() -> list[dict[str, Any]]:
    return [row for name in REFERENCE_FILES for row in _rows(name)]


def _nested_keys(value: object) -> Iterator[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield key
            yield from _nested_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _nested_keys(child)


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
    """Every field of a row that names a Statistics Canada product."""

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
        "landing_url": landing,
        "landing_pid": " ".join(pids),
    }


def _product_ids(text: str) -> set[str]:
    return {"".join(match.groups()) for match in _PRODUCT_ID.finditer(text)}


def _p3_hits(rows: list[Mapping[str, Any]]) -> list[tuple[str, str, str]]:
    return sorted(
        (str(row.get("name", "")), field, product_id)
        for row in rows
        for field, text in _product_id_fields(row).items()
        for product_id in _product_ids(text) & P3_FORBIDDEN_PRODUCT_IDS
    )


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
        assert [row["metadata"]["contract_target_id"] for row in targets] == [
            "CA22-R01",
            "CA22-R02",
            "CA22-R03C",
            "CA22-R03A",
            "CA22-R05C",
            "CA22-R07",
        ]
        assert sum(int(row["metadata"]["cell_count"]) for row in targets) == 680
        assert [row["metadata"]["contract_target_id"] for row in mass] == ["CA22-M01"]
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
        rows = _rows(name)
        assert _p3_hits(rows) == []
        for row in rows:
            assert row["metadata"]["p3_status"] == "clear"
            # Every row names its own product in each id field, so the scan
            # reads real ids rather than passing on empty fields.
            fields = _product_id_fields(row)
            product = row["metadata"]["product_id"]
            for field in ("source_measure_id", "record_set_id", "table_id"):
                assert product in _product_ids(fields[field]), field
            # The mass row cites the cube's metadata request, not a landing page.
            if name == "target_references.json":
                assert product in _product_ids(fields["landing_pid"])
        text = " ".join(_nested_strings(_load(name)))
        assert HOLDOUT_IDENTITY not in text

    @settings(max_examples=60, deadline=None)
    @given(
        product=st.sampled_from(["11100135", "11100136"]),
        spelling=st.sampled_from(["cube", "table", "pid"]),
        field=st.sampled_from(
            [
                "source_measure_id",
                "record_set_id",
                "product_id",
                "table_id",
                "landing_url",
            ]
        ),
        index=st.integers(min_value=0, max_value=6),
    )
    def test_p3_scan_catches_a_planted_forbidden_product(
        self, product: str, spelling: str, field: str, index: int
    ) -> None:
        rows = copy.deepcopy(_all_rows())
        row = rows[index % len(rows)]
        written = {
            "cube": product,
            "table": f"{product[:2]}-{product[2:4]}-{product[4:]}-01",
            "pid": f"pid={product}01",
        }[spelling]
        if field == "landing_url":
            query = written if spelling == "pid" else f"pid={written}"
            row["metadata"][field] = (
                f"https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?{query}"
            )
        elif field in {"source_measure_id", "record_set_id"}:
            row["ledger_selector"][field] = f"statcan.{written}.ref2022"
        else:
            row["metadata"][field] = written
        assert _p3_hits(_all_rows()) == []
        assert (row["name"], product) in {
            (name, hit) for name, _, hit in _p3_hits(rows)
        }

    def test_p3_lists_are_the_settlement_s(self) -> None:
        assert len(P3_FORBIDDEN_PRODUCT_IDS) == 9
        assert all(re.fullmatch(r"\d{8}", value) for value in P3_FORBIDDEN_PRODUCT_IDS)
        assert P3_FORBIDDEN_SUBJECT_CODE == "110402"
        assert len(P3_FORBIDDEN_PATTERNS) == len(set(P3_FORBIDDEN_PATTERNS)) == 9

    @pytest.mark.parametrize("name", REFERENCE_FILES)
    def test_rows_are_value_free(self, name: str) -> None:
        rows = _rows(name)
        assert FORBIDDEN_VALUE_KEYS.isdisjoint(_nested_keys(rows))
        for row in rows:
            assert "aggregate_fact_key" not in row["ledger_selector"]

    @pytest.mark.parametrize("name", REFERENCE_FILES)
    def test_every_row_is_parked_and_the_compiler_refuses_it(self, name: str) -> None:
        for row in _rows(name):
            assert row["metadata"]["activation_status"].startswith("requires_")
            with pytest.raises(ValueError, match="non-executable placeholder"):
                compile_ledger_target_references([], [_reference(row)], country="ca")


class TestCanadaTransportPackage:
    def test_the_donor_is_unpinned_with_no_moving_fallback(self) -> None:
        stages = load_country_spec("ca").sources.stage_map()
        assert tuple(stages) == ("load_populace_us_support_pool",)
        (artifact,) = stages["load_populace_us_support_pool"].artifacts
        assert artifact["vintage"] == "HARVEST_REQUIRED"
        assert {"revision", "sha256", "size_bytes", "filename"}.isdisjoint(artifact)
        assert not {"main", "latest"} & set(_nested_strings(artifact))
        assert "microcosm#1910 and microcosm#1952" in artifact["integrity_note"]
        sources = load_yaml12(
            (CA_ROOT / "spec/sources.yaml").read_text(encoding="utf-8"),
            source="ca/spec/sources.yaml",
        )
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
        assert gates.phases == ("terminal",)
        payload = _load("gates.json")
        blocking = [
            entry["id"]
            for entry in payload["gates"]
            if entry["criticality"] == "release_blocking"
        ]
        assert blocking == ["reported_cell_support"]
        (cell_support,) = [
            entry
            for entry in payload["gates"]
            if entry["id"] == "reported_cell_support"
        ]
        assert cell_support["not_applicable"].strip()
        assert "parameters" not in cell_support
        for entry in payload["gates"]:
            if entry["criticality"] == "diagnostic":
                assert entry["evidence_absent_blocks"] is False

    def test_fit_gates_cover_exactly_the_calibration_families(self) -> None:
        families = {row["family"] for row in _rows("target_references.json")}
        gates = {entry["id"]: entry for entry in _load("gates.json")["gates"]}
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
