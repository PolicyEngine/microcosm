from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from microcosm.build.ledger_targets import LedgerFactIndex, selected_fact_filter
from microcosm.build.target_reference_authoring import (
    AreaSignedDeferral,
    AreaTargetReferenceAuthoringConfig,
    TargetReferenceAuthoringConfig,
    area_authoring_fact_selectors,
    author_area_target_references,
    author_target_references,
    authoring_fact_selectors,
    target_references_resource,
)
from microcosm.calibrate import TargetRegistry
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def test_author_area_target_references_fans_out_roster_and_resolves_operations() -> (
    None
):
    contract = _contract()
    facts = [
        _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-age-0"),
        _area_fact("ons", "population", 20.0, area_id="A1", fact_key="a1-age-1"),
        _area_fact("ons", "population", 30.0, area_id="A2", fact_key="a2-age-0"),
        _area_fact("ons", "population", 40.0, area_id="A2", fact_key="a2-age-1"),
        _area_fact(
            "hmrc",
            "employment_income_count",
            2.0,
            area_id="A1",
            fact_key="a1-employment-count",
        ),
        _area_fact(
            "hmrc",
            "employment_income_mean",
            100.0,
            area_id="A1",
            fact_key="a1-employment-mean",
            aggregation="mean",
        ),
        _area_fact(
            "hmrc",
            "employment_income_count",
            3.0,
            area_id="A2",
            fact_key="a2-employment-count",
        ),
        _area_fact(
            "hmrc",
            "employment_income_mean",
            200.0,
            area_id="A2",
            fact_key="a2-employment-mean",
            aggregation="mean",
        ),
    ]
    for fact in facts:
        fact["period"]["value"] = 2024

    authored = author_area_target_references(
        contract,
        facts,
        _area_config(
            areas=("A1", "A2"),
            value_operation_by_target_id={
                "ons.age.0_10": "sum",
                "hmrc.employment_income.amount": "count_x_mean",
            },
        ),
    )

    assert [reference["name"] for reference in authored.references] == [
        "ons.age.0_10@A1",
        "ons.age.0_10@A2",
        "hmrc.employment_income.amount@A1",
        "hmrc.employment_income.amount@A2",
    ]
    assert authored.status_counts == {"active": 4}
    assert (
        _candidate(authored.membership_report, "ons.age.0_10", "A1")["resolved_value"]
        == 30.0
    )
    assert (
        _candidate(
            authored.membership_report,
            "hmrc.employment_income.amount",
            "A2",
        )["resolved_value"]
        == 600.0
    )
    amount_reference = authored.references[2]
    assert amount_reference["measure"] == "hmrc/employment_income/amount"
    assert amount_reference["ledger_selector"]["geography_id"] == "A1"
    assert amount_reference["value_operation"] == "count_x_mean"
    assert amount_reference["hierarchy"]["target_label"] == "Employment income"
    assert authored.membership_report["uprating_holds"] == [
        {
            "name": "ons.age.0_10@A1",
            "target_id": "ons.age.0_10",
            "geography_level": "constituency",
            "geography_id": "A1",
            "from": "2024",
            "to": "2025",
        },
        {
            "name": "ons.age.0_10@A2",
            "target_id": "ons.age.0_10",
            "geography_level": "constituency",
            "geography_id": "A2",
            "from": "2024",
            "to": "2025",
        },
        {
            "name": "hmrc.employment_income.amount@A1",
            "target_id": "hmrc.employment_income.amount",
            "geography_level": "constituency",
            "geography_id": "A1",
            "from": "2024",
            "to": "2025",
        },
        {
            "name": "hmrc.employment_income.amount@A2",
            "target_id": "hmrc.employment_income.amount",
            "geography_level": "constituency",
            "geography_id": "A2",
            "from": "2024",
            "to": "2025",
        },
    ]
    assert authored.membership_report["holds_by_target"] == {
        "hmrc.employment_income.amount": 2,
        "ons.age.0_10": 2,
    }

    resource = target_references_resource(
        country="uk",
        description="synthetic",
        authored=authored,
        hierarchy=contract["hierarchy"],
    )
    assert resource["hierarchy"]["target_labels"] == {
        "hmrc.employment_income.amount": "Employment income",
        "ons.age.0_10": "People aged 0 to 9",
    }


def test_authoring_refuses_target_without_a_declared_category() -> None:
    contract = _single_age_contract()
    contract["targets"][0].pop("category_id")

    with pytest.raises(ValueError, match="references unknown hierarchy category"):
        author_area_target_references(
            contract,
            [],
            _area_config(areas=("A1",)),
        )


def test_authoring_refuses_target_without_a_chronicle_selector() -> None:
    contract = _single_age_contract()
    contract["targets"][0].pop("ledger_selector")

    with pytest.raises(ValueError, match="must declare a non-empty ledger_selector"):
        author_area_target_references(
            contract,
            [],
            _area_config(areas=("A1",)),
        )


def test_authoring_refuses_transformed_target_without_an_explicit_label() -> None:
    contract = _single_age_contract()
    contract["targets"][0].pop("label")
    fact = _area_fact(
        "ons",
        "population",
        10.0,
        area_id="A1",
        fact_key="a1-age-0",
    )

    with pytest.raises(ValueError, match="require an explicit Microcosm target label"):
        author_area_target_references(
            contract,
            [fact],
            _area_config(
                areas=("A1",),
                value_operation_by_target_id={"ons.age.0_10": "sum"},
            ),
        )


def test_authoring_refuses_target_materialization() -> None:
    contract = _single_age_contract()
    contract["targets"][0]["materialization"] = {"kind": "synthetic_runtime_value"}

    with pytest.raises(ValueError, match="declares unsupported materialization"):
        author_area_target_references(
            contract,
            [],
            _area_config(areas=("A1",)),
        )


def test_author_area_target_references_refuses_unsigned_absence() -> None:
    contract = _single_age_contract()
    facts = [
        _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-age-0"),
    ]

    with pytest.raises(ValueError, match="Unsigned local target absence"):
        author_area_target_references(
            contract,
            facts,
            _area_config(
                areas=("A1", "A2"),
                value_operation_by_target_id={"ons.age.0_10": "sum"},
            ),
        )


def test_author_area_target_references_records_signed_no_fact_for_area() -> None:
    contract = _single_age_contract()
    facts = [
        _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-age-0"),
    ]

    authored = author_area_target_references(
        contract,
        facts,
        _area_config(
            areas=("A1", "A2"),
            value_operation_by_target_id={"ons.age.0_10": "sum"},
            area_signed_deferrals=(
                AreaSignedDeferral(
                    target_id="ons.age.0_10",
                    geography_level="constituency",
                    reason_id="test_absence",
                    rationale="Synthetic area A2 has no fact by construction.",
                    area_ids=("A2",),
                ),
            ),
        ),
    )

    assert [reference["name"] for reference in authored.references] == [
        "ons.age.0_10@A1"
    ]
    assert authored.status_counts == {"active": 1, "no_fact_for_area": 1}
    candidate = _candidate(authored.membership_report, "ons.age.0_10", "A2")
    assert candidate["status"] == "no_fact_for_area"
    assert candidate["signed_reason_id"] == "test_absence"


def test_author_area_target_references_refuses_stale_signing() -> None:
    contract = _single_age_contract()
    facts = [
        _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-age-0"),
    ]

    with pytest.raises(ValueError, match="Stale area signed deferral"):
        author_area_target_references(
            contract,
            facts,
            _area_config(
                areas=("A1",),
                value_operation_by_target_id={"ons.age.0_10": "sum"},
                area_signed_deferrals=(
                    AreaSignedDeferral(
                        target_id="ons.age.0_10",
                        geography_level="constituency",
                        reason_id="stale",
                        rationale="This signing should fail once the fact exists.",
                        area_ids=("A1",),
                    ),
                ),
            ),
        )


def test_author_area_target_references_records_signed_compilable_deferral() -> None:
    contract = _single_age_contract()
    facts = [
        _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-age-0"),
    ]

    authored = author_area_target_references(
        contract,
        facts,
        _area_config(
            areas=("A1",),
            value_operation_by_target_id={"ons.age.0_10": "sum"},
            area_signed_deferrals=(
                AreaSignedDeferral(
                    target_id="ons.age.0_10",
                    geography_level="constituency",
                    reason_id="separate_adjudication",
                    rationale=(
                        "The local fact compiles but a separately adjudicated "
                        "constraint prevents it from binding."
                    ),
                    area_ids=("A1",),
                    defer_if_compiles=True,
                ),
            ),
        ),
    )

    assert authored.references == ()
    assert authored.status_counts == {"signed_deferred": 1}
    candidate = _candidate(authored.membership_report, "ons.age.0_10", "A1")
    assert candidate["status"] == "signed_deferred"
    assert candidate["signed_reason_id"] == "separate_adjudication"
    assert (
        authored.membership_report["signed_deferrals"][0]["defer_if_compiles"] is True
    )


def test_author_area_target_references_refuses_signed_area_outside_roster() -> None:
    contract = _single_age_contract()

    with pytest.raises(ValueError, match="outside the roster"):
        author_area_target_references(
            contract,
            [],
            _area_config(
                areas=("A1",),
                area_signed_deferrals=(
                    AreaSignedDeferral(
                        target_id="ons.age.0_10",
                        geography_level="constituency",
                        reason_id="outside",
                        rationale="A3 is not in the declared roster.",
                        area_ids=("A3",),
                    ),
                ),
            ),
        )


def test_generate_uk_local_target_references_cli_refuses_incomplete_contract(
    tmp_path: Path,
) -> None:
    repo = _TEST_PATHS.repository
    contract_path = tmp_path / "contract.json"
    facts_path = tmp_path / "facts.jsonl"
    crosswalk_path = tmp_path / "crosswalk.json"
    output_path = tmp_path / "local_target_references.json"
    membership_path = tmp_path / "membership.json"
    contract_path.write_text(json.dumps(_single_age_contract()), encoding="utf-8")
    facts_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-0"),
                _area_fact("ons", "population", 20.0, area_id="A1", fact_key="a1-1"),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    # The council-tax country masks refuse a local-authority roster that does
    # not carry the declared 32 Scottish, 11 Northern Irish, 22 Welsh, and
    # 296 English authorities
    # (covered by test_council_tax_country_masks_refuse_roster_count_drift),
    # and the high-value homes constituency deferral one that does not carry
    # the 575 England and Wales seats (microcosm#1301, covered in
    # test_uk_high_value_homes_local_cells.py). This test is about the
    # *contract* refusal, so give it a roster those masks accept and let the
    # missing target id be what fails.
    crosswalk_path.write_text(
        json.dumps(
            {
                "levels": {
                    "constituency": {
                        "area_ids": ["A1"]
                        + [f"E14{index:06d}" for index in range(543)]
                        + [f"W07{index:06d}" for index in range(32)]
                    },
                    "local_authority": {
                        "area_ids": [f"S{index:08d}" for index in range(32)]
                        + [f"N{index:08d}" for index in range(11)]
                        + [f"W{index:08d}" for index in range(22)]
                        + [f"E{index:08d}" for index in range(294)]
                        + ["E06000053", "E09000001"]
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "tools/generate_uk_local_target_references.py",
            "--contract",
            str(contract_path),
            "--ledger-facts",
            str(facts_path),
            "--crosswalk",
            str(crosswalk_path),
            "--output",
            str(output_path),
            "--membership-report",
            str(membership_path),
        ],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "dwp.uc.households_by_area" in result.stderr
    assert "absent from the local contract" in result.stderr
    assert not output_path.exists()
    assert not membership_path.exists()


@pytest.mark.parametrize(
    "tool",
    [
        "tools/generate_uk_local_target_references.py",
        "tools/generate_uk_target_references.py",
    ],
)
def test_uk_reference_generators_refuse_rows_on_an_undeclared_row_contract(
    tmp_path: Path, tool: str
) -> None:
    """The generators read every row of the feed, keep the rows their
    selectors match, and check the row contract of every row read.

    Every row's ``schema_version`` must be a row contract that
    ``microcosm.build.chronicle_epoch`` declares and the committed UK pin
    lists; the refusal comes before any reference is authored or written.
    """
    repo = _TEST_PATHS.repository
    contract_path = tmp_path / "contract.json"
    facts_path = tmp_path / "facts.jsonl"
    output_path = tmp_path / "references.json"
    membership_path = tmp_path / "membership.json"
    contract_path.write_text(json.dumps(_single_age_contract()), encoding="utf-8")
    facts_path.write_text(
        "\n".join(
            json.dumps({**row, "schema_version": "chronicle.consumer_fact.v6"})
            for row in (
                _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-0"),
                _area_fact("ons", "population", 20.0, area_id="A1", fact_key="a1-1"),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    arguments = [
        sys.executable,
        tool,
        "--contract",
        str(contract_path),
        "--ledger-facts",
        str(facts_path),
        "--output",
        str(output_path),
        "--membership-report",
        str(membership_path),
    ]
    if "local" in tool:
        # The roster carries the contract's level: the selectors of the rows
        # to keep are built, from the contract and the roster, before the read.
        crosswalk_path = tmp_path / "crosswalk.json"
        crosswalk_path.write_text(
            json.dumps({"levels": {"constituency": {"area_ids": ["A1"]}}}),
            encoding="utf-8",
        )
        arguments += ["--crosswalk", str(crosswalk_path)]

    result = subprocess.run(
        arguments, cwd=repo, text=True, capture_output=True, check=False
    )

    assert result.returncode != 0
    assert "['chronicle.consumer_fact.v6']" in result.stderr
    assert "microcosm.build.chronicle_epoch" in result.stderr
    assert not output_path.exists()
    assert not membership_path.exists()


def _candidate(report: dict, target_id: str, area_id: str) -> dict:
    candidates = report["targets"][target_id]["geography_levels"]["constituency"][
        "candidates"
    ]
    for candidate in candidates:
        if candidate["geography_id"] == area_id:
            return candidate
    raise AssertionError(f"Missing candidate {target_id}@{area_id}.")


def _area_config(
    *,
    areas: tuple[str, ...],
    value_operation_by_target_id: dict[str, str] | None = None,
    area_signed_deferrals: tuple[AreaSignedDeferral, ...] = (),
) -> AreaTargetReferenceAuthoringConfig:
    return AreaTargetReferenceAuthoringConfig(
        target_period=2025,
        areas_by_geography_level={"constituency": areas},
        area_signed_deferrals=area_signed_deferrals,
        value_operation_by_target_id=value_operation_by_target_id or {},
        source_fact_feed="synthetic",
    )


def _contract() -> dict:
    contract = _single_age_contract()
    contract["targets"].append(
        {
            "target_id": "hmrc.employment_income.amount",
            "label": "Employment income",
            "family": "hmrc",
            "category_id": "hmrc.employment",
            "geography_levels": ["constituency"],
            "ledger_selector": {
                "source_name": "hmrc",
                "source_measure_id": [
                    "employment_income_count",
                    "employment_income_mean",
                ],
                "record_set_spec_id": "uk.local_geography.spi_income.by_constituency.v1",
            },
            "measurement": {"entity": "person", "concept": "uk.income.employment"},
            "bindings": {
                "policyengine": {
                    "metric_name": "hmrc/employment_income/amount",
                    "value_variable": "employment_income",
                    "from_entity": "person",
                }
            },
        }
    )
    return contract


def _single_age_contract() -> dict:
    return {
        "schema_version": 2,
        "country": "uk",
        "hierarchy": {
            "providers": {
                "hmrc": {"label": "HM Revenue and Customs"},
                "ons": {"label": "Office for National Statistics"},
            },
            "categories": {
                "hmrc.employment": {
                    "provider_id": "hmrc",
                    "label": "Employment income",
                },
                "ons.population": {
                    "provider_id": "ons",
                    "label": "Population",
                },
            },
        },
        "targets": [
            {
                "target_id": "ons.age.0_10",
                "label": "People aged 0 to 9",
                "family": "ons_population",
                "category_id": "ons.population",
                "geography_levels": ["constituency"],
                "ledger_selector": {
                    "source_name": "ons",
                    "source_measure_id": "population",
                    "record_set_spec_id": "uk.local_geography.population.age_0_10.v1",
                },
                "measurement": {"entity": "person", "concept": "uk.person.count"},
                "bindings": {
                    "policyengine": {
                        "metric_name": "age/0_10",
                        "value_variable": "person_count",
                        "from_entity": "person",
                    }
                },
            }
        ],
    }


def _area_fact(
    source_name: str,
    measure_id: str,
    value: float,
    *,
    area_id: str,
    fact_key: str,
    aggregation: str = "sum",
) -> dict:
    if source_name == "ons":
        record_set_spec_id = "uk.local_geography.population.age_0_10.v1"
        record_set_id = "ons.population.local_age"
        dimensions = {"synthetic_band": fact_key}
        groupby_dimension = "synthetic_band"
        groupby_value_id = fact_key
    else:
        record_set_spec_id = "uk.local_geography.spi_income.by_constituency.v1"
        record_set_id = "hmrc.spi.local_income"
        dimensions = {}
        groupby_dimension = ""
        groupby_value_id = ""
    return {
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{fact_key}",
        "legacy_fact_key": f"ledger.fact.v1:{fact_key}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{fact_key}",
        "lineage": {"source_record_id": f"{source_name}.{fact_key}"},
        "label": f"{source_name.upper()} {measure_id.replace('_', ' ')}",
        "value": value,
        "period": {"type": "calendar_year", "value": 2025},
        "geography": {
            "level": "constituency",
            "id": area_id,
            "name": f"Area {area_id}",
            "vintage": "pcon_2024",
        },
        "entity": {"name": "person"},
        "observed_measure": {
            "source_name": source_name,
            "source_measure_id": measure_id,
            "source_concept": f"{source_name}.{measure_id}",
            "unit": "count",
        },
        "aggregation": {"method": aggregation},
        "source": {
            "source_name": source_name,
            "source_table": "synthetic",
            "source_file": "synthetic.csv",
            "vintage": "synthetic",
        },
        "dimensions": dimensions,
        "dimension_labels": (
            {"synthetic_band": "Synthetic age band"} if dimensions else {}
        ),
        "dimension_value_labels": (
            {"synthetic_band": {fact_key: f"Synthetic band {fact_key}"}}
            if dimensions
            else {}
        ),
        "layout": {
            "record_set_id": record_set_id,
            "record_set_spec_id": record_set_spec_id,
            "groupby_dimension": groupby_dimension,
            "groupby_value_id": groupby_value_id,
            "groupby_dimension_label": (
                "Synthetic age band" if groupby_dimension else ""
            ),
            "groupby_value_label": (
                f"Synthetic band {fact_key}" if groupby_value_id else ""
            ),
            "measure_id": measure_id,
        },
    }


_REGION_TIER_CELLS = (
    ("region", "E12000007"),
    ("region", "E12000001"),
    ("country", "W92000004"),
)


def _tier_fact(level: str, area_id: str, value: float, fact_key: str) -> dict:
    fact = _area_fact("ons", "population", value, area_id=area_id, fact_key=fact_key)
    fact["geography"] = {"level": level, "id": area_id, "vintage": "gss_2024"}
    return fact


def _two_level_contract() -> dict:
    contract = _single_age_contract()
    target = contract["targets"][0]
    target["target_id"] = "ons.age.0_10_by_region"
    target["geography_levels"] = ["country", "region"]
    return contract


def _tier_metadata(
    target: dict, geography_level: str, geography_id: str, entity: str
) -> dict[str, str]:
    del target, geography_level
    return {
        "geography_predicate": json.dumps(
            {
                "variable": "region",
                "operator": "==",
                "value": geography_id,
                "map_to": entity,
            }
        ),
        "cross_grain_grain": "region",
    }


def _tier_facts() -> list[dict]:
    return [
        _tier_fact("region", "E12000007", 10.0, "london"),
        _tier_fact("region", "E12000001", 20.0, "north-east"),
        _tier_fact("country", "W92000004", 30.0, "wales"),
        _tier_fact("country", "K02000001", 60.0, "uk"),
    ]


def test_author_target_references_fans_out_over_a_geography_roster() -> None:
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={"ons.age.0_10_by_region": _REGION_TIER_CELLS},
        geography_fanout_metadata=_tier_metadata,
        source_fact_feed="synthetic",
    )
    authored = author_target_references(_two_level_contract(), _tier_facts(), config)
    names = [row["name"] for row in authored.references]
    assert names == [
        "ons.age.0_10_by_region@E12000007",
        "ons.age.0_10_by_region@E12000001",
        "ons.age.0_10_by_region@W92000004",
    ]
    london = authored.references[0]
    # Each cell is its own measure column, never the shared metric name.
    assert london["measure"] == london["name"]
    assert london["entity"] == "person"
    assert london["ledger_selector"]["geography_level"] == "region"
    assert london["ledger_selector"]["geography_id"] == "E12000007"
    assert london["metadata"]["contract_target_id"] == "ons.age.0_10_by_region"
    assert london["metadata"]["geography_level"] == "region"
    assert london["metadata"]["geography_id"] == "E12000007"
    assert json.loads(london["metadata"]["geography_predicate"]) == {
        "variable": "region",
        "operator": "==",
        "value": "E12000007",
        "map_to": "person",
    }
    assert london["metadata"]["cross_grain_grain"] == "region"
    wales = authored.references[2]
    assert wales["ledger_selector"]["geography_level"] == "country"
    # The UK-wide fact is no cell of the roster: nothing binds it.
    assert "K02000001" not in json.dumps(authored.references)

    report = authored.membership_report
    assert report["active_reference_count"] == 3
    assert report["status_counts"] == {"active": 3}
    assert report["geography_pins"]["ons.age.0_10_by_region"] == {
        "geography_fanout": [
            {"geography_level": level, "geography_id": area_id}
            for level, area_id in _REGION_TIER_CELLS
        ]
    }
    candidates = report["targets"]["ons.age.0_10_by_region"]["candidates"]
    assert [
        (
            entry["geography_level"],
            entry["geography_id"],
            entry["status"],
            entry["resolved_value"],
        )
        for entry in candidates
    ] == [
        ("region", "E12000007", "active", 10.0),
        ("region", "E12000001", "active", 20.0),
        ("country", "W92000004", "active", 30.0),
    ]


def test_a_row_level_signed_exclusion_takes_out_one_geography_cell() -> None:
    """Keyed on ``geography_id``, a row-level sign-out takes one cell out of a
    geography fan-out (the high-value homes region rows below the local
    small-cell floor, microcosm#1301) and leaves the other cells active."""
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={"ons.age.0_10_by_region": _REGION_TIER_CELLS},
        geography_fanout_metadata=_tier_metadata,
        signed_row_exclusions_by_target_id={
            "ons.age.0_10_by_region": {
                ("geography_id", '"E12000001"'): "below the floor",
                ("geography_id", '"W92000004"'): "below the floor",
            }
        },
        source_fact_feed="synthetic",
    )
    authored = author_target_references(_two_level_contract(), _tier_facts(), config)
    assert [row["name"] for row in authored.references] == [
        "ons.age.0_10_by_region@E12000007"
    ]
    target = authored.membership_report["targets"]["ons.age.0_10_by_region"]
    assert target["status"] == "active"
    assert [(entry["name"], entry["status"]) for entry in target["candidates"]] == [
        ("ons.age.0_10_by_region@E12000007", "active"),
        ("ons.age.0_10_by_region@E12000001", "signed_excluded"),
        ("ons.age.0_10_by_region@W92000004", "signed_excluded"),
    ]
    assert target["candidates"][1]["signed_row"] == {
        "dimension": "geography_id",
        "value": "E12000001",
    }


def test_geography_fanout_refuses_an_absent_roster_cell() -> None:
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={"ons.age.0_10_by_region": _REGION_TIER_CELLS},
        source_fact_feed="synthetic",
    )
    facts = [fact for fact in _tier_facts() if fact["geography"]["id"] != "W92000004"]
    with pytest.raises(ValueError, match="Unsigned geography fan-out absence") as info:
        author_target_references(_two_level_contract(), facts, config)
    assert "W92000004" in str(info.value)


def test_geography_fanout_refuses_a_pin_on_the_same_target() -> None:
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_pins={
            "ons.age.0_10_by_region": {
                "geography_level": "country",
                "geography_id": "K02000001",
            }
        },
        geography_fanout_by_target_id={"ons.age.0_10_by_region": _REGION_TIER_CELLS},
        source_fact_feed="synthetic",
    )
    with pytest.raises(ValueError, match="both a geography pin"):
        author_target_references(_two_level_contract(), _tier_facts(), config)


def test_geography_fanout_refuses_duplicate_cells_and_non_string_metadata() -> None:
    duplicated = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={
            "ons.age.0_10_by_region": (("region", "E12000007"), ("region", "E12000007"))
        },
        source_fact_feed="synthetic",
    )
    with pytest.raises(ValueError, match="twice"):
        author_target_references(_two_level_contract(), _tier_facts(), duplicated)

    non_string = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={"ons.age.0_10_by_region": _REGION_TIER_CELLS},
        geography_fanout_metadata=lambda *args: {"cross_grain_grain": 1},
        source_fact_feed="synthetic",
    )
    with pytest.raises(ValueError, match="must be a string"):
        author_target_references(_two_level_contract(), _tier_facts(), non_string)


def test_area_scope_limits_a_target_to_its_declared_roster_areas() -> None:
    contract = _contract()
    facts = [
        _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-age-0"),
        _area_fact("ons", "population", 30.0, area_id="A2", fact_key="a2-age-0"),
        _area_fact("hmrc", "employment_income_count", 2.0, area_id="A1", fact_key="c1"),
        _area_fact(
            "hmrc",
            "employment_income_mean",
            100.0,
            area_id="A1",
            fact_key="m1",
            aggregation="mean",
        ),
    ]
    config = AreaTargetReferenceAuthoringConfig(
        target_period=2025,
        areas_by_geography_level={"constituency": ("A1", "A2")},
        value_operation_by_target_id={
            "ons.age.0_10": "sum",
            "hmrc.employment_income.amount": "count_x_mean",
        },
        area_scope_by_target_id={
            "hmrc.employment_income.amount": {"constituency": frozenset({"A1"})}
        },
        source_fact_feed="synthetic",
    )

    authored = author_area_target_references(contract, facts, config)

    assert [row["name"] for row in authored.references] == [
        "ons.age.0_10@A1",
        "ons.age.0_10@A2",
        "hmrc.employment_income.amount@A1",
    ]
    report = authored.membership_report
    assert report["candidate_count"] == 3
    assert report["area_scope_by_target_id"] == {
        "hmrc.employment_income.amount": {"constituency": ["A1"]}
    }


def test_area_scope_naming_an_area_outside_the_roster_refuses() -> None:
    config = AreaTargetReferenceAuthoringConfig(
        target_period=2025,
        areas_by_geography_level={"constituency": ("A1",)},
        area_scope_by_target_id={"ons.age.0_10": {"constituency": frozenset({"Z9"})}},
        source_fact_feed="synthetic",
    )
    with pytest.raises(ValueError, match="names areas the roster does not carry"):
        author_area_target_references(_contract(), [], config)


def test_area_id_aliases_select_the_publisher_recoding_and_keep_the_roster_code() -> (
    None
):
    contract = _contract()
    contract["targets"] = [
        target
        for target in contract["targets"]
        if target["target_id"] == "ons.age.0_10"
    ]
    old = _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-old")
    old["period"]["value"] = 2024
    new = _area_fact("ons", "population", 12.0, area_id="A1X", fact_key="a1-new")
    new["geography"]["name"] = "Area A1"
    other = _area_fact("ons", "population", 30.0, area_id="A2", fact_key="a2")
    config = AreaTargetReferenceAuthoringConfig(
        target_period=2025,
        areas_by_geography_level={"constituency": ("A1", "A2")},
        value_operation_by_target_id={"ons.age.0_10": "sum"},
        area_id_aliases={"constituency": {"A1": ("A1X",)}},
        source_fact_feed="synthetic",
    )

    authored = author_area_target_references(contract, [old, new, other], config)

    row = authored.references[0]
    assert row["name"] == "ons.age.0_10@A1"
    assert row["ledger_selector"]["geography_id"] == ["A1", "A1X"]
    assert row["metadata"]["geography_id"] == "A1"
    assert row["metadata"]["geography_id_aliases"] == "A1X"
    # The 2025 row filed under the alias wins over the 2024 row under the
    # roster code: the alias is a spelling of the same area, not a new one.
    assert (
        _candidate(authored.membership_report, "ons.age.0_10", "A1")["resolved_value"]
        == 12.0
    )
    assert authored.membership_report["uprating_holds"] == []


def test_geography_composition_sums_member_rows_into_the_declared_cell() -> None:
    contract = _two_level_contract()
    contract["targets"][0]["value_operation"] = "sum"
    facts = [
        _tier_fact("local_authority", "L1", 4.0, "l1"),
        _tier_fact("local_authority", "L2", 6.0, "l2"),
        _tier_fact("local_authority", "L2X", 7.0, "l2x"),
        _tier_fact("local_authority", "L3", 9.0, "l3"),
    ]
    facts[2]["period"]["value"] = 2025
    for fact in facts[:2] + facts[3:]:
        fact["period"]["value"] = 2025
    facts[1]["period"]["value"] = 2024  # L2's row under the roster code is stale
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={
            "ons.age.0_10_by_region": (("region", "E12000007"),)
        },
        geography_fanout_metadata=_tier_metadata,
        geography_composition_by_target_id={
            "ons.age.0_10_by_region": {
                "E12000007": ("local_authority", ("L1", "L2", "L2X"))
            }
        },
        geography_composition_aliases={"local_authority": {"L2": ("L2X",)}},
        value_operation_by_target_id={"ons.age.0_10_by_region": "sum"},
        source_fact_feed="synthetic",
    )

    authored = author_target_references(contract, facts, config)

    row = authored.references[0]
    assert row["name"] == "ons.age.0_10_by_region@E12000007"
    assert row["ledger_selector"] == {
        "source_name": "ons",
        "source_measure_id": "population",
        "record_set_spec_id": "uk.local_geography.population.age_0_10.v1",
        "geography_level": "local_authority",
        "geography_id": ["L1", "L2", "L2X"],
    }
    assert row["expected_member_count"] == 2
    assert row["metadata"]["geography_level"] == "region"
    assert row["metadata"]["geography_id"] == "E12000007"
    assert row["metadata"]["composed_from_level"] == "local_authority"
    assert row["metadata"]["composed_member_count"] == "2"
    assert row["metadata"]["cross_grain_grain"] == "region"
    candidates = authored.membership_report["targets"]["ons.age.0_10_by_region"][
        "candidates"
    ]
    assert candidates[0]["status"] == "active"
    assert candidates[0]["resolved_value"] == 4.0 + 7.0
    assert authored.membership_report["geography_pins"]["ons.age.0_10_by_region"][
        "geography_composition"
    ] == {"E12000007": {"member_level": "local_authority", "member_count": 2}}


def test_geography_composition_refuses_a_non_aggregating_operation() -> None:
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={
            "ons.age.0_10_by_region": (("region", "E12000007"),)
        },
        geography_fanout_metadata=_tier_metadata,
        geography_composition_by_target_id={
            "ons.age.0_10_by_region": {"E12000007": ("local_authority", ("L1",))}
        },
        source_fact_feed="synthetic",
    )
    with pytest.raises(ValueError, match="needs an aggregating operation"):
        author_target_references(
            _two_level_contract(),
            [_tier_fact("local_authority", "L1", 4.0, "l1")],
            config,
        )


def _ratio_tier_contract() -> dict:
    contract = _two_level_contract()
    target = contract["targets"][0]
    target["value_operation"] = "scaled_by_ratio"
    target["value_operands"] = [
        {"role": "base"},
        {
            "role": "numerator",
            "source_measure_id": "population_individuals",
            "geography_level": "country",
            "geography_id": "K02000001",
        },
        {
            "role": "denominator",
            "source_measure_id": "population_total",
            "geography_level": "country",
            "geography_id": "K02000001",
        },
    ]
    return contract


def _national_fact(measure_id: str, value: float, fact_key: str) -> dict:
    fact = _tier_fact("country", "K02000001", value, fact_key)
    fact["observed_measure"]["source_measure_id"] = measure_id
    fact["layout"]["measure_id"] = measure_id
    return fact


def test_geography_fanout_cells_scale_by_a_national_ratio() -> None:
    # The quotient's facts sit outside every cell's own selector (national
    # rows for region cells); authoring must hand them to the compile or no
    # cell can resolve.
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={"ons.age.0_10_by_region": _REGION_TIER_CELLS},
        geography_fanout_metadata=_tier_metadata,
        value_operation_by_target_id={"ons.age.0_10_by_region": "scaled_by_ratio"},
        source_fact_feed="synthetic",
    )
    facts = [
        *_tier_facts(),
        _national_fact("population_individuals", 55.0, "uk-individuals"),
        _national_fact("population_total", 110.0, "uk-total"),
    ]
    authored = author_target_references(_ratio_tier_contract(), facts, config)

    london = authored.references[0]
    assert london["value_operation"] == "scaled_by_ratio"
    assert [operand["role"] for operand in london["value_operands"]] == [
        "base",
        "numerator",
        "denominator",
    ]
    report = authored.membership_report
    assert report["status_counts"] == {"active": 3}
    candidates = report["targets"]["ons.age.0_10_by_region"]["candidates"]
    assert [
        (entry["geography_id"], entry["status"], entry["resolved_value"])
        for entry in candidates
    ] == [
        ("E12000007", "active", 5.0),
        ("E12000001", "active", 10.0),
        ("W92000004", "active", 15.0),
    ]


def test_geography_fanout_ratio_without_the_national_facts_refuses() -> None:
    # A cell whose quotient cannot resolve is a hole in the declared
    # partition, refused like any other non-compiling roster cell.
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_fanout_by_target_id={"ons.age.0_10_by_region": _REGION_TIER_CELLS},
        geography_fanout_metadata=_tier_metadata,
        value_operation_by_target_id={"ons.age.0_10_by_region": "scaled_by_ratio"},
        source_fact_feed="synthetic",
    )
    with pytest.raises(ValueError, match="Unsigned geography fan-out absence"):
        author_target_references(_ratio_tier_contract(), _tier_facts(), config)


def _banded_contract() -> dict:
    contract = _single_age_contract()
    target = contract["targets"][0]
    target["target_id"] = "ons.age.by_band"
    target["geography_levels"] = ["country"]
    target["ledger_selector"] = {
        "source_name": "ons",
        "source_measure_id": "population",
        "groupby_dimension": "synthetic_band",
    }
    return contract


def _banded_facts() -> list[dict]:
    return [
        _tier_fact("country", "K02000001", 10.0, "band_a"),
        _tier_fact("country", "K02000001", 20.0, "band_b"),
    ]


def _banded_config(**overrides) -> TargetReferenceAuthoringConfig:
    values = {
        "target_period": 2025,
        "geography_pins": {
            "ons.age.by_band": {
                "geography_level": "country",
                "geography_id": "K02000001",
            }
        },
        "source_fact_feed": "synthetic",
    }
    values.update(overrides)
    return TargetReferenceAuthoringConfig(**values)


def test_row_level_signed_exclusion_skips_one_fanout_row_and_keeps_the_target_active() -> (
    None
):
    # HMRC's CGT age table has a 0-15 band the frame cannot carry; signing
    # out that one row must not turn the whole target partial or hide it.
    config = _banded_config(
        signed_row_exclusions_by_target_id={
            "ons.age.by_band": {("synthetic_band", '"band_b"'): "no under-16 carriers"}
        }
    )
    authored = author_target_references(_banded_contract(), _banded_facts(), config)

    assert [row["name"] for row in authored.references] == ["ons.age.by_band.band_a"]
    target = authored.membership_report["targets"]["ons.age.by_band"]
    assert target["status"] == "active"
    assert [(entry["name"], entry["status"]) for entry in target["candidates"]] == [
        ("ons.age.by_band.band_a", "active"),
        ("ons.age.by_band.band_b", "signed_excluded"),
    ]
    signed = target["candidates"][1]
    assert signed["signed_row"] == {"dimension": "synthetic_band", "value": "band_b"}
    assert signed["signed_rationale"] == "no under-16 carriers"
    assert signed["matched_fact_count_overall"] == 1
    assert authored.membership_report["status_counts"] == {
        "active": 1,
        "signed_excluded": 1,
    }


def test_row_level_signed_exclusion_that_matches_no_row_is_stale() -> None:
    config = _banded_config(
        signed_row_exclusions_by_target_id={
            "ons.age.by_band": {("synthetic_band", '"band_c"'): "gone"}
        }
    )
    with pytest.raises(ValueError, match="Stale row-level signed exclusion"):
        author_target_references(_banded_contract(), _banded_facts(), config)


def test_row_level_signed_exclusion_over_every_row_marks_the_target_signed_excluded() -> (
    None
):
    config = _banded_config(
        signed_row_exclusions_by_target_id={
            "ons.age.by_band": {
                ("synthetic_band", '"band_a"'): "a",
                ("synthetic_band", '"band_b"'): "b",
            }
        }
    )
    authored = author_target_references(_banded_contract(), _banded_facts(), config)
    assert authored.references == ()
    assert authored.membership_report["targets"]["ons.age.by_band"]["status"] == (
        "signed_excluded"
    )


def test_native_groupby_pin_takes_the_lower_edge_of_a_two_edged_band() -> None:
    """HMRC's Table 2.5 rows state both edges of a band; the fan-out pins on the
    lower edge (the key the band-edge derivation reads), and the open top band,
    which states the lower edge alone, pins the same way. Any other two-dimension
    row stays unpinned, as before."""
    from microcosm.build.target_reference_authoring import _native_groupby_pin

    two_edged = {
        "dimensions": {
            "total_income_lower_bound": 30_000,
            "total_income_upper_bound": 50_000,
        }
    }
    open_top = {"dimensions": {"total_income_lower_bound": 2_000_000}}
    unrelated = {"dimensions": {"age_lower_bound": 16, "sex": "female"}}

    assert _native_groupby_pin(two_edged, "hmrc.total_income_band") == (
        "total_income_lower_bound",
        30_000,
    )
    assert _native_groupby_pin(open_top, "hmrc.total_income_band") == (
        "total_income_lower_bound",
        2_000_000,
    )
    assert _native_groupby_pin(unrelated, "hmrc.total_income_band") == ("", None)
    assert _native_groupby_pin(
        two_edged,
        "hmrc.total_income_band",
        pinned_dimension_names=frozenset({"total_income_lower_bound"}),
    ) == ("total_income_upper_bound", 50_000)


def _uprated_age_inputs() -> tuple[dict, list[dict]]:
    contract = _single_age_contract()
    contract["targets"][0]["uprating_index"] = "synthetic.growth"
    facts = [
        _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-age-0"),
        _area_fact("ons", "population", 30.0, area_id="A2", fact_key="a2-age-0"),
    ]
    for fact in facts:
        fact["period"]["value"] = 2024
    return contract, facts


def _times_one_point_one(reference, registry: TargetRegistry) -> TargetRegistry:
    return TargetRegistry(
        [
            replace(
                spec,
                value=spec.value * 1.1,
                metadata={**spec.metadata, "uprating_factor": "1.1"},
            )
            for spec in registry.specs
        ],
        country=registry.country,
    )


def test_an_area_target_declaring_an_index_is_uprated_at_authoring() -> None:
    contract, facts = _uprated_age_inputs()
    config = replace(
        _area_config(areas=("A1", "A2")),
        uprating_appliers={"synthetic.growth": _times_one_point_one},
    )

    authored = author_area_target_references(contract, facts, config)

    assert [ref["uprating_index"] for ref in authored.references] == [
        "synthetic.growth",
        "synthetic.growth",
    ]
    candidate = _candidate(authored.membership_report, "ons.age.0_10", "A1")
    assert candidate["resolved_value"] == pytest.approx(11.0)
    assert authored.membership_report["uprating_holds"][0] == {
        "name": "ons.age.0_10@A1",
        "target_id": "ons.age.0_10",
        "geography_level": "constituency",
        "geography_id": "A1",
        "from": "2024",
        "to": "2025",
        "index": "synthetic.growth",
        "factor": "1.1",
        "value_before_uprating": "10.0",
    }


def test_an_area_index_without_an_applier_is_refused() -> None:
    contract, facts = _uprated_age_inputs()

    with pytest.raises(ValueError, match="supplies no applier"):
        author_area_target_references(contract, facts, _area_config(areas=("A1", "A2")))


def test_a_list_source_name_prefilters_to_its_sources_in_feed_order() -> None:
    # A family whose published and derived facts sit under two sources
    # (microcosm#1095) scans both, in the feed's order, and nothing else.
    from microcosm.build import target_reference_authoring as authoring

    facts = (
        {"source": {"source_name": "desnz"}, "id": 1},
        {"source": {"source_name": "ons"}, "id": 2},
        {"source": {"source_name": "microcosm"}, "id": 3},
        {"observed_measure": {"source_name": "desnz"}, "id": 4},
    )
    fact_index = LedgerFactIndex.build(facts)
    listed = {"ledger_selector": {"source_name": ["microcosm", "desnz"]}}
    assert [fact["id"] for fact in authoring._source_prefilter(fact_index, listed)] == [
        1,
        3,
        4,
    ]
    single = {"ledger_selector": {"source_name": "desnz"}}
    assert [fact["id"] for fact in authoring._source_prefilter(fact_index, single)] == [
        1,
        4,
    ]
    unnamed = {"ledger_selector": {"source_measure_id": "population"}}
    assert [
        fact["id"] for fact in authoring._source_prefilter(fact_index, unnamed)
    ] == [1, 2, 3, 4]


def test_a_declared_value_must_be_finite_and_non_negative() -> None:
    # A no-network area's zero (microcosm#1095); a negative or NaN value would
    # move its leg's control.
    deferral = AreaSignedDeferral(
        target_id="t",
        geography_level="local_authority",
        reason_id="r",
        rationale="no network",
        area_ids=("A",),
        declared_value=0.0,
    )
    assert deferral.declared_value == 0.0
    for value in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="declared_value"):
            AreaSignedDeferral(
                target_id="t",
                geography_level="local_authority",
                reason_id="r",
                rationale="no network",
                area_ids=("A",),
                declared_value=value,
            )


def test_a_geography_pin_cannot_override_the_selector_s_declared_geography() -> None:
    from types import SimpleNamespace

    from microcosm.build.target_reference_authoring import _target_selector

    config = SimpleNamespace(selector_pins_by_target_id={})
    target = {
        "target_id": "x.total",
        "ledger_selector": {"source_name": "x", "geography_id": "W92000004"},
    }
    agreeing = {"geography_level": "country", "geography_id": "W92000004"}
    assert _target_selector(target, agreeing, config) == {
        "source_name": "x",
        "geography_id": "W92000004",
        "geography_level": "country",
    }
    with pytest.raises(ValueError, match="declared geography wins"):
        _target_selector(
            target, {"geography_level": "country", "geography_id": "K03000001"}, config
        )


@pytest.mark.parametrize(("period", "observed"), [(2025, "2026-01"), (2026, "2027-01")])
def test_authored_observation_period_moves_with_the_authored_period(
    period, observed
) -> None:
    """A contract's observation period is written for a base period, and a row
    authored at another period keeps the offset, as restamp_reference_period
    does (the re-review of microcosm#1422)."""
    from microcosm.build.target_reference_authoring import (
        _authored_observation_period,
    )

    target = {"observation_period": "2026-01"}
    config = TargetReferenceAuthoringConfig(
        target_period=period, observation_period_base=2025
    )
    assert _authored_observation_period(target, {}, config) == observed
    # Without a declared base the period is copied as written.
    plain = TargetReferenceAuthoringConfig(target_period=period)
    assert _authored_observation_period(target, {}, plain) == "2026-01"


def test_authored_observation_period_reads_it_as_the_row_s_policy_does() -> None:
    """Under an exact fiscal-year match "2011-12" is a fiscal year, so authoring
    a year later moves both ends, as the restamp does (the fourth review of
    microcosm#1422). The default latest_not_after cutoff reads it untyped, as
    December 2011, so without a selector type it moves as a month, and under
    a fiscal-year one, which reads it otherwise, it refuses. So does an
    untyped exact match, which reads it either way (the fifth review)."""
    from microcosm.build.target_reference_authoring import (
        _authored_observation_period,
    )

    config = TargetReferenceAuthoringConfig(
        target_period=2026, observation_period_base=2025
    )
    fiscal = {"period_type": "fiscal_year"}
    exact = {"observation_period": "2011-12", "period_match_policy": "exact"}
    assert _authored_observation_period(exact, fiscal, config) == "2012-13"
    default = {"observation_period": "2011-12"}
    assert _authored_observation_period(default, {}, config) == "2012-12"
    with pytest.raises(ValueError, match="reads it otherwise"):
        _authored_observation_period(default, fiscal, config)
    with pytest.raises(ValueError, match="as a month or as an annual range"):
        _authored_observation_period(exact, {}, config)
    # Under the default policy a fiscal-year selector's January cutoff moves.
    january = {"observation_period": "2026-01"}
    assert _authored_observation_period(january, fiscal, config) == "2027-01"


# --------------------------------------------------------------------------- #
# The facts the authoring reads, and the selectors that name them              #
# --------------------------------------------------------------------------- #

#: A value no selector of these tests names.
_UNSELECTED = "unselected"

#: One field of a fact a selector can pin, and how to move a fact off it. The
#: source and the measure are each read from two places, so both move.
_ONE_FIELD_CHANGES = {
    "source_name": (("source", "source_name"), ("observed_measure", "source_name")),
    "source_measure_id": (
        ("observed_measure", "source_measure_id"),
        ("layout", "measure_id"),
    ),
    "record_set_spec_id": (("layout", "record_set_spec_id"),),
    "geography_level": (("geography", "level"),),
    "geography_id": (("geography", "id"),),
    "entity_name": (("entity", "name"),),
}


def _rows_one_field_away(facts: list[dict]) -> list[dict]:
    """For each fact, one copy per field of ``_ONE_FIELD_CHANGES``, differing
    from it in that field alone and carrying its own fact keys."""

    rows: list[dict] = []
    for index, fact in enumerate(facts):
        for field_name, places in _ONE_FIELD_CHANGES.items():
            row = json.loads(json.dumps(fact))
            for outer, inner in places:
                row[outer][inner] = _UNSELECTED
            suffix = f"{field_name}-{index}"
            for key in ("aggregate_fact_key", "legacy_fact_key", "semantic_fact_key"):
                row[key] = f"{row[key]}:{suffix}"
            row["lineage"]["source_record_id"] = f"{_UNSELECTED}.{suffix}"
            rows.append(row)
    return rows


def _authored_json(authored, contract: dict) -> str:
    """Everything a generator writes from an authoring: references and report."""

    resource = target_references_resource(
        country="uk",
        description="synthetic",
        authored=authored,
        hierarchy=contract["hierarchy"],
    )
    return json.dumps(
        {"references": resource, "membership": authored.membership_report},
        sort_keys=True,
    )


def _spec_fact(
    record_set_spec_id: str,
    level: str,
    area_id: str,
    value: float,
    fact_key: str,
    *,
    source_name: str = "ons",
    measure_id: str = "population",
) -> dict:
    fact = _tier_fact(level, area_id, value, fact_key)
    fact["layout"]["record_set_spec_id"] = record_set_spec_id
    fact["source"]["source_name"] = source_name
    fact["observed_measure"]["source_name"] = source_name
    fact["observed_measure"]["source_measure_id"] = measure_id
    fact["layout"]["measure_id"] = measure_id
    return fact


def _national_target(target_id: str, ledger_selector: dict, **declared) -> dict:
    target = json.loads(json.dumps(_single_age_contract()["targets"][0]))
    target.update(
        {
            "target_id": target_id,
            "geography_levels": ["country"],
            "ledger_selector": {**ledger_selector, "entity_name": "person"},
            **declared,
        }
    )
    return target


_UK = {"geography_level": "country", "geography_id": "K02000001"}


def _ratio_operands(record_set_spec_id: str) -> list[dict]:
    """Operands scaling a target by a ratio of two of another source's UK
    facts, which no selector of the target itself matches."""

    return [
        {"role": "base"},
        *(
            {
                "role": role,
                "source_name": "dwp",
                "source_measure_id": measure_id,
                "record_set_spec_id": record_set_spec_id,
                "entity_name": "person",
                **_UK,
            }
            for role, measure_id in (
                ("numerator", "population_individuals"),
                ("denominator", "population_total"),
            )
        ),
    ]


def _ratio_facts(record_set_spec_id: str, numerator: float, denominator: float):
    return [
        _spec_fact(
            record_set_spec_id,
            "country",
            "K02000001",
            value,
            f"{record_set_spec_id}-{measure_id}",
            source_name="dwp",
            measure_id=measure_id,
        )
        for measure_id, value in (
            ("population_individuals", numerator),
            ("population_total", denominator),
        )
    ]


def _every_read_contract() -> tuple[dict, TargetReferenceAuthoringConfig, list[dict]]:
    """A national contract whose targets read facts each way the authoring
    does, its configuration, and the facts they read.

    One source; a list of sources; no source; a reviewed exclusion; a fan-out
    by a dimension's values with one row excluded; a geography roster scaled
    by a ratio of another source's national facts; the same ratio scaling on
    a pinned target and on a fan-out by a dimension's values; and a roster
    cell composed from authorities, one of them under an alias code.
    """

    population = {"source_name": "ons", "source_measure_id": "population"}
    contract = _single_age_contract()
    contract["targets"] = [
        _national_target("one_source", {**population, "record_set_spec_id": "one"}),
        _national_target(
            "two_sources",
            {
                "source_name": ["ons", "microcosm"],
                "source_measure_id": "population",
                "record_set_spec_id": "two",
            },
        ),
        _national_target(
            "no_source",
            {"source_measure_id": "population", "record_set_spec_id": "none"},
        ),
        _national_target("excluded", {**population, "record_set_spec_id": "excluded"}),
        _national_target(
            "banded",
            {
                **population,
                "record_set_spec_id": "banded",
                "groupby_dimension": "synthetic_band",
            },
        ),
        _national_target(
            "by_region",
            {**population, "record_set_spec_id": "by_region"},
            geography_levels=["country", "region"],
            value_operation="scaled_by_ratio",
            value_operands=[
                {"role": "base"},
                *(
                    {
                        "role": role,
                        "source_name": "dwp",
                        "source_measure_id": measure_id,
                        "record_set_spec_id": "ratio",
                        "geography_level": "country",
                        "geography_id": "K02000001",
                        "entity_name": "person",
                    }
                    for role, measure_id in (
                        ("numerator", "population_individuals"),
                        ("denominator", "population_total"),
                    )
                ),
            ],
        ),
        _national_target(
            "scaled",
            {**population, "record_set_spec_id": "scaled"},
            value_operation="scaled_by_ratio",
            value_operands=_ratio_operands("scaled_ratio"),
        ),
        _national_target(
            "banded_scaled",
            {
                **population,
                "record_set_spec_id": "banded_scaled",
                "groupby_dimension": "synthetic_band",
            },
            value_operation="scaled_by_ratio",
            value_operands=_ratio_operands("banded_ratio"),
        ),
        _national_target(
            "composed",
            {**population, "record_set_spec_id": "composed"},
            geography_levels=["country", "region"],
        ),
    ]
    config = TargetReferenceAuthoringConfig(
        target_period=2025,
        geography_pins={
            target_id: _UK
            for target_id in (
                "one_source",
                "two_sources",
                "no_source",
                "excluded",
                "banded",
                "scaled",
                "banded_scaled",
            )
        },
        geography_fanout_by_target_id={
            "by_region": _REGION_TIER_CELLS,
            "composed": (("region", "E12000007"),),
        },
        geography_fanout_metadata=_tier_metadata,
        geography_composition_by_target_id={
            "composed": {"E12000007": ("local_authority", ("L1", "L2", "L2X"))}
        },
        geography_composition_aliases={"local_authority": {"L2": ("L2X",)}},
        value_operation_by_target_id={
            "by_region": "scaled_by_ratio",
            "scaled": "scaled_by_ratio",
            "banded_scaled": "scaled_by_ratio",
            "composed": "sum",
        },
        signed_exclusions_by_target_id={"excluded": "reviewed"},
        signed_row_exclusions_by_target_id={
            "banded": {("synthetic_band", '"band_c"'): "reviewed"}
        },
        source_fact_feed="synthetic",
    )
    stale_member = _spec_fact("composed", "local_authority", "L2", 6.0, "l2")
    stale_member["period"]["value"] = 2024
    facts = [
        _spec_fact("one", "country", "K02000001", 1.0, "one"),
        # From the second source of the list: the facts of each listed source
        # are read, not only the first's.
        _spec_fact(
            "two", "country", "K02000001", 3.0, "two-microcosm", source_name="microcosm"
        ),
        _spec_fact("none", "country", "K02000001", 4.0, "none"),
        _spec_fact("excluded", "country", "K02000001", 5.0, "excluded-a"),
        _spec_fact("excluded", "country", "K02000001", 6.0, "excluded-b"),
        _spec_fact("banded", "country", "K02000001", 7.0, "band_a"),
        _spec_fact("banded", "country", "K02000001", 8.0, "band_b"),
        _spec_fact("banded", "country", "K02000001", 9.0, "band_c"),
        _spec_fact("by_region", "region", "E12000007", 10.0, "london"),
        _spec_fact("by_region", "region", "E12000001", 20.0, "north-east"),
        _spec_fact("by_region", "country", "W92000004", 30.0, "wales"),
        _spec_fact(
            "ratio",
            "country",
            "K02000001",
            55.0,
            "uk-individuals",
            source_name="dwp",
            measure_id="population_individuals",
        ),
        _spec_fact(
            "ratio",
            "country",
            "K02000001",
            110.0,
            "uk-total",
            source_name="dwp",
            measure_id="population_total",
        ),
        _spec_fact("scaled", "country", "K02000001", 40.0, "scaled"),
        *_ratio_facts("scaled_ratio", 1.0, 4.0),
        _spec_fact("banded_scaled", "country", "K02000001", 60.0, "band_a"),
        _spec_fact("banded_scaled", "country", "K02000001", 90.0, "band_b"),
        *_ratio_facts("banded_ratio", 2.0, 3.0),
        _spec_fact("composed", "local_authority", "L1", 4.0, "l1"),
        stale_member,
        _spec_fact("composed", "local_authority", "L2X", 7.0, "l2x"),
        _spec_fact("composed", "local_authority", "L3", 9.0, "l3"),
    ]
    return contract, config, facts


def test_the_authoring_writes_the_same_from_the_rows_its_selectors_keep() -> None:
    """Each way the national authoring reads facts finds them among the rows
    that :func:`authoring_fact_selectors` keeps, so a generator that reads only
    those rows writes what it writes from every row. The file holds, beside
    the facts the targets read, rows one field away from each of them."""

    contract, config, facts = _every_read_contract()
    every_row = [*facts, *_rows_one_field_away(facts)]
    keep_fact = selected_fact_filter(authoring_fact_selectors(contract, config))
    kept = [fact for fact in every_row if keep_fact(fact)]

    from_every_row = author_target_references(contract, every_row, config)
    from_kept_rows = author_target_references(contract, kept, config)

    assert _authored_json(from_kept_rows, contract) == _authored_json(
        from_every_row, contract
    )
    # The authoring reads each way: every target compiles or is reviewed out,
    # the ratio from the other source's national facts, and the composed cell
    # from its alias code's row.
    report = from_every_row.membership_report
    assert {
        target_id: target["status"] for target_id, target in report["targets"].items()
    } == {
        "one_source": "active",
        "two_sources": "active",
        # The row one source away from this target's fact still matches its
        # selector, which names no source: it is kept, and the target
        # resolves two facts at one period, from both reads alike.
        "no_source": "multi_fact",
        "excluded": "signed_excluded",
        "banded": "active",
        "by_region": "active",
        "scaled": "active",
        "banded_scaled": "active",
        "composed": "active",
    }
    assert [
        entry["resolved_value"]
        for entry in report["targets"]["by_region"]["candidates"]
    ] == [5.0, 10.0, 15.0]
    assert report["targets"]["composed"]["candidates"][0]["resolved_value"] == 11.0
    # The operands of a target pinned to one area, and of each row of a
    # fan-out by a dimension's values, are read from the other source's rows.
    assert [
        entry["resolved_value"] for entry in report["targets"]["scaled"]["candidates"]
    ] == [10.0]
    assert [
        entry["resolved_value"]
        for entry in report["targets"]["banded_scaled"]["candidates"]
    ] == [40.0, 60.0]
    assert (
        report["targets"]["excluded"]["candidates"][0]["matched_fact_count_overall"]
        == 2
    )
    # Of the facts, only the authority outside the composition is dropped; of
    # the rows one field away, only the copy of the unsourced target's fact
    # under another source is kept.
    assert kept == [
        *facts[:-1],
        *(
            row
            for row in _rows_one_field_away(facts)
            if row["layout"]["record_set_spec_id"] == "none"
            and row["source"]["source_name"] == _UNSELECTED
        ),
    ]


def _alias_fact(fact: dict) -> dict:
    """A fact filed under the alias code ``A1X``, with the publisher's name
    for the roster area ``A1``."""

    fact["geography"]["name"] = "Area A1"
    return fact


def test_the_area_authoring_writes_the_same_from_the_rows_its_selectors_keep() -> None:
    """The cells of the area authoring find their facts among the rows that
    :func:`area_authoring_fact_selectors` keeps, alias codes and a target's
    scope included, beside rows one field away from each fact."""

    contract = _contract()
    for target in contract["targets"]:
        target["ledger_selector"]["entity_name"] = "person"
    config = AreaTargetReferenceAuthoringConfig(
        target_period=2025,
        areas_by_geography_level={"constituency": ("A1", "A2", "A3")},
        value_operation_by_target_id={
            "ons.age.0_10": "sum",
            "hmrc.employment_income.amount": "count_x_mean",
        },
        area_scope_by_target_id={
            "hmrc.employment_income.amount": {"constituency": frozenset({"A1", "A2"})}
        },
        area_id_aliases={"constituency": {"A1": ("A1X",)}},
        source_fact_feed="synthetic",
    )
    facts = [
        _area_fact("ons", "population", 10.0, area_id="A1", fact_key="a1-age-0"),
        _alias_fact(
            _area_fact("ons", "population", 12.0, area_id="A1X", fact_key="a1x-age-1")
        ),
        _area_fact("ons", "population", 30.0, area_id="A2", fact_key="a2-age-0"),
        _area_fact("ons", "population", 40.0, area_id="A3", fact_key="a3-age-0"),
        _area_fact(
            "hmrc", "employment_income_count", 2.0, area_id="A1X", fact_key="c1"
        ),
        _area_fact(
            "hmrc",
            "employment_income_mean",
            100.0,
            area_id="A1X",
            fact_key="m1",
            aggregation="mean",
        ),
        _area_fact("hmrc", "employment_income_count", 3.0, area_id="A2", fact_key="c2"),
        _area_fact(
            "hmrc",
            "employment_income_mean",
            200.0,
            area_id="A2",
            fact_key="m2",
            aggregation="mean",
        ),
        # Outside the income target's scope: no cell reads it.
        _area_fact("hmrc", "employment_income_count", 4.0, area_id="A3", fact_key="c3"),
    ]
    every_row = [*facts, *_rows_one_field_away(facts)]
    keep_fact = selected_fact_filter(area_authoring_fact_selectors(contract, config))
    kept = [fact for fact in every_row if keep_fact(fact)]

    from_every_row = author_area_target_references(contract, every_row, config)
    from_kept_rows = author_area_target_references(contract, kept, config)

    assert _authored_json(from_kept_rows, contract) == _authored_json(
        from_every_row, contract
    )
    assert [row["name"] for row in from_every_row.references] == [
        "ons.age.0_10@A1",
        "ons.age.0_10@A2",
        "ons.age.0_10@A3",
        "hmrc.employment_income.amount@A1",
        "hmrc.employment_income.amount@A2",
    ]
    assert (
        _candidate(from_every_row.membership_report, "ons.age.0_10", "A1")[
            "resolved_value"
        ]
        == 22.0
    )
    assert kept == facts[:-1]


def test_a_reviewed_exclusion_selects_its_target_s_facts_alone() -> None:
    """A target the review takes out compiles nothing: its report counts the
    facts its own selector matches, so its operands' facts are not read."""

    contract, config, _ = _every_read_contract()
    contract["targets"] = [
        target for target in contract["targets"] if target["target_id"] == "by_region"
    ]
    config = replace(
        config,
        geography_fanout_by_target_id={},
        geography_pins={"by_region": _UK},
        signed_exclusions_by_target_id={"by_region": "reviewed"},
    )

    assert authoring_fact_selectors(contract, config) == (
        {
            "source_name": "ons",
            "source_measure_id": "population",
            "record_set_spec_id": "by_region",
            "entity_name": "person",
            **_UK,
        },
    )


def test_a_roster_target_selects_each_cell_and_its_operands() -> None:
    contract, config, _ = _every_read_contract()
    contract["targets"] = [
        target for target in contract["targets"] if target["target_id"] == "by_region"
    ]

    selectors = authoring_fact_selectors(contract, config)

    operands = [
        {
            "source_name": "dwp",
            "source_measure_id": measure_id,
            "record_set_spec_id": "ratio",
            "geography_level": "country",
            "geography_id": "K02000001",
            "entity_name": "person",
        }
        for measure_id in ("population_individuals", "population_total")
    ]
    assert list(selectors) == [
        selector
        for level, area_id in _REGION_TIER_CELLS
        for selector in (
            {
                "source_name": "ons",
                "source_measure_id": "population",
                "record_set_spec_id": "by_region",
                "entity_name": "person",
                "geography_level": level,
                "geography_id": area_id,
            },
            *operands,
        )
    ]


def test_area_selectors_name_each_scoped_cell_with_its_alias_codes() -> None:
    contract = _contract()
    config = AreaTargetReferenceAuthoringConfig(
        target_period=2025,
        areas_by_geography_level={"constituency": ("A1", "A2")},
        area_scope_by_target_id={
            "hmrc.employment_income.amount": {"constituency": frozenset({"A2"})}
        },
        area_id_aliases={"constituency": {"A1": ("A1X",)}},
        source_fact_feed="synthetic",
    )

    selectors = area_authoring_fact_selectors(contract, config)

    population, income = (target["ledger_selector"] for target in contract["targets"])
    assert list(selectors) == [
        {
            **population,
            "geography_level": "constituency",
            "geography_id": ["A1", "A1X"],
        },
        {**population, "geography_level": "constituency", "geography_id": "A2"},
        {**income, "geography_level": "constituency", "geography_id": "A2"},
    ]


def test_the_selectors_refuse_what_the_authoring_refuses_before_any_fact() -> None:
    """Built before the feed is read, the selectors refuse a contract the
    authoring would refuse: a roster level the crosswalk lacks, a scope outside
    the roster, and a target with both a pin and a roster."""

    area_config = AreaTargetReferenceAuthoringConfig(
        target_period=2025,
        areas_by_geography_level={"local_authority": ("L1",)},
        source_fact_feed="synthetic",
    )
    with pytest.raises(ValueError, match="which the area roster does not carry"):
        area_authoring_fact_selectors(_contract(), area_config)
    scoped = replace(
        area_config,
        areas_by_geography_level={"constituency": ("A1",)},
        area_scope_by_target_id={"ons.age.0_10": {"constituency": frozenset({"Z9"})}},
    )
    with pytest.raises(ValueError, match="names areas the roster does not carry"):
        area_authoring_fact_selectors(_contract(), scoped)

    contract, config, _ = _every_read_contract()
    pinned = replace(config, geography_pins={**config.geography_pins, "by_region": _UK})
    with pytest.raises(ValueError, match="both a geography pin"):
        authoring_fact_selectors(contract, pinned)
