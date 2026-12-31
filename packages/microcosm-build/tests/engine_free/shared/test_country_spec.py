"""The declarative country spec: loading, refusals, and country packages.

Belgium is the first full consumer of the country-spec schema
(microcosm#261): its package declares sources, geography spine, target
references, gates, and release contract as pure data. The golden-file test
pins each greenfield package's loaded spec — stage order, gate selection,
release contract, and the sha256 of every resource — so any byte change is a
reviewed golden diff, never an accident.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import FrozenInstanceError, replace
from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from microcosm.build import (
    CountryResourceRow,
    CountrySpec,
    ResolvedCountrySpec,
    country_stage_plan,
    load_country_spec,
)
from microcosm.build.country_spec import GateSelectionSpec, SizeDependence
from microcosm.build.ledger_targets import compile_ledger_target_references
from microcosm.build.spec_engine import SpecValidationError, load_bundle
from microcosm.build.spec_engine.compiler_ir import compile_spec
from microcosm.build.trace import canonical_json_bytes
from microcosm.build.uk_runtime import terminal_gates, weighted_integrity
from microcosm.data.contract import publishes_to_build_folder, required_release_files
from test_support.microcosm_build.packaged_bundles import packaged_bundle
from test_support.microcosm_data.build_folders import BE_RELEASE_IDS
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

COUNTRY_PACKAGE_ROOT = _TEST_PATHS.package / "src/microcosm/build"
GOLDEN_ROOT = _TEST_PATHS.tests / "golden"
GOLDEN_COUNTRIES = ("am", "be", "ca", "nz")
FORBIDDEN_TARGET_VALUE_KEYS = {"value", "values", "observed", "observed_value"}


def _loaded_spec_summary(country: str) -> dict[str, object]:
    spec = load_country_spec(country)
    return {
        "country": spec.country,
        "fingerprint": spec.fingerprint,
        "resources": list(spec.resources),
        "resource_hashes": dict(spec.resource_hashes),
        "stage_names": [stage.stage for stage in spec.sources.stages],
        "geography_spine_stage": spec.geography_spine.geography_spine.stage,
        "target_reference_names": [
            reference.name for reference in spec.target_references
        ],
        "gate_ids": [gate.id for gate in spec.gates.gates],
        # Canada's TRANSPORT package (d3930) declares no release contract.
        "release": None
        if spec.release_contract is None
        else {
            "builder": spec.release_contract.builder,
            "artifact_repo": spec.release_contract.artifact_repo,
            "staging_repo": spec.release_contract.staging_repo,
            "dataset_filename_template": (
                spec.release_contract.dataset_filename_template
            ),
            "required_release_files": list(
                spec.release_contract.required_release_files
            ),
        },
    }


def _nested_mapping_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {
            key for child in value.values() for key in _nested_mapping_keys(child)
        }
    if isinstance(value, list):
        return {key for child in value for key in _nested_mapping_keys(child)}
    return set()


# B1's schema-2 target document, kept so the schema-2 target-profile contract
# (typed vintage aliases, exact periods) stays exercised on Belgian geography
# after B3 moved the packaged references to a schema-1 profile.
BE_SCHEMA2_TARGETS = _TEST_PATHS.tests / "fixtures/be_schema2_target_references.json"


def _be_package_with_schema2_profile(package_dir: Path) -> Path:
    shutil.copytree(COUNTRY_PACKAGE_ROOT / "be", package_dir)
    shutil.copyfile(BE_SCHEMA2_TARGETS, package_dir / "target_references.json")
    return package_dir


def _armenia_scalar_ledger_fact(
    reference,
    ordinal: int,
    *,
    dimensions: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build one synthetic scalar Ledger fact for an AM selector probe."""
    selector = reference.ledger_selector
    source_name = str(selector["source_name"])
    source_measure_id = str(selector["source_measure_id"])
    geography_level = str(selector["geography_level"])
    cell_id = f"cell-{ordinal}"
    dimension_values = dimensions or {}
    dimension_labels = {
        dimension_id: dimension_id.replace("_", " ").title()
        for dimension_id in dimension_values
    }
    dimension_value_labels = {
        dimension_id: {str(value): str(value).replace("_", " ").title()}
        for dimension_id, value in dimension_values.items()
    }
    return {
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:am-scalar-{ordinal}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:am-scalar-{ordinal}",
        "label": f"{reference.name} fixture",
        "lineage": {
            "source_record_id": f"ledger_am.scalar_fixture.{reference.name}.{cell_id}",
            "source_cell_keys": [f"ledger.source_cell.v1:am-{ordinal}"],
            "source_row_keys": [],
        },
        "value": ordinal + 1,
        "period": {"type": "year", "value": reference.period},
        "geography": {
            "level": geography_level,
            "id": "AM" if geography_level == "country" else "AM-01",
            "name": "Armenia selector fixture",
            "vintage": "2022_census",
        },
        "entity": {"name": reference.entity},
        "observed_measure": {
            "source_name": source_name,
            "source_table": "Synthetic Armenia scalar selector fixture",
            "source_measure_id": source_measure_id,
            "source_concept": f"ledger-am:{source_measure_id}",
            "unit": "count",
        },
        "concept_alignment": {
            "source_concept": f"ledger-am:{source_measure_id}",
            "canonical_concept": f"ledger-am:{source_measure_id}",
            "relation": "exact",
            "authority": "ledger-am",
            "legal_vintage": "2024",
        },
        "aggregation": {"method": "sum"},
        "source": {
            "source_name": source_name,
            "source_table": "Synthetic Armenia scalar selector fixture",
            "source_file": "synthetic_am_selector_fixture.jsonl",
            "url": "https://statbank.armstat.am/",
            "vintage": "2024",
        },
        "dimensions": dimension_values,
        "dimension_labels": dimension_labels,
        "dimension_value_labels": dimension_value_labels,
        "universe_constraints": {
            "domain": "all households"
            if reference.entity == "household"
            else "population"
        },
        "layout": {
            "record_set_id": f"{source_name}.2024.synthetic_scalar_fixture",
            "groupby_dimension": "fixture_cell",
            "groupby_value_id": cell_id,
            "groupby_dimension_label": "Fixture cell",
            "groupby_value_label": f"Cell {ordinal}",
            "measure_id": source_measure_id,
        },
    }


def _write_package(root: Path, files: dict[str, dict]) -> Path:
    package_dir = root / "xx"
    package_dir.mkdir()
    for name, payload in files.items():
        (package_dir / name).write_text(json.dumps(payload), encoding="utf-8")
    return package_dir


def _minimal_package(**overrides) -> dict[str, dict]:
    files = {
        "country_package.json": {
            "schema_version": 1,
            "country": "xx",
            "policy": "spec-only test package",
            "resources": ["checks.json"],
        },
        "checks.json": {
            "version": 1,
            "country": "xx",
            "policy": "test gates",
            "stages": [{"name": "build.end"}],
            "checks": [
                {
                    "id": "fit",
                    "check": "per_family_fit",
                    "stage": "build.end",
                    "criticality": "release_blocking",
                }
            ],
        },
    }
    files.update(overrides)
    return files


def _schema2_target_resource() -> dict[str, object]:
    return {
        "country": "xx",
        "allowed_value_operations": ["identity"],
        "target_references": [
            {
                "name": "population_anchor",
                "ledger_selector": {
                    "source_name": "official_population",
                    "source_measure_id": "people",
                    "period_type": "calendar_year",
                    "geography_level": "country",
                },
                "entity": "person",
                "measure": "people",
                "period": 2023,
                "family": "demography",
                "assertion_policy": "allow_source_projection",
                "period_match_policy": "exact",
                "metadata": {
                    "basis_period": "population_2023",
                    "criticality": "release_blocking",
                    "criticality_tier": "demography_release",
                    "publisher": "Official statistics office",
                    "target_role": "calibration",
                },
            }
        ],
        "target_profile": {
            "schema_version": 2,
            "required_families": ["demography"],
            "criticality_tiers": {
                "demography_release": {
                    "criticality": "release_blocking",
                    "relative_tolerance": 0.02,
                    "description": "Population cells.",
                }
            },
            "basis_periods": {
                "population_2023": {
                    "period": 2023,
                    "basis": "reference_date",
                    "fact_period_type": "calendar_year",
                    "mismatch_policy": "requires_source_projection",
                    "description": "Population reference year.",
                }
            },
            "hierarchy_reconciliations": [],
        },
    }


def _package_with_schema2_targets() -> dict[str, dict]:
    files = _minimal_package()
    files["country_package.json"]["resources"].append("target_references.json")
    files["target_references.json"] = _schema2_target_resource()
    return files


class TestArmenianPackage:
    @pytest.fixture(scope="class")
    def spec(self):
        return load_country_spec("am")

    def test_loads_with_every_declared_resource(self, spec) -> None:
        assert spec.country == "am"
        assert set(spec.resources) == {
            "spec/bundle.yaml",
            "spec/catalogs.yaml",
            "spec/geography.yaml",
            "spec/sources.yaml",
            "spec/spine.yaml",
            "spec/vintages.yaml",
            "source_stages.json",
            "geography_spine.json",
            "target_references.json",
            "checks.json",
            "release_contract.json",
        }
        assert set(spec.resource_hashes) == set(spec.resources) | {
            "country_package.json"
        }

    def test_source_stages_keep_us_donors_distinct_from_armenia(self, spec) -> None:
        stages = spec.sources.stage_map()
        assert tuple(stages) == (
            "load_populace_us_support_pool",
            "assign_am_marz",
        )

        support = stages["load_populace_us_support_pool"]
        assert support.grain == "person"
        assert {artifact["kind"] for artifact in support.artifacts} == {
            "public_microdata"
        }
        assert {"donor_country_code", "support_stratum"} <= set(support.outputs)
        assert "marz_code" not in support.outputs
        assert "US donor support records" in support.survey

        marz = stages["assign_am_marz"]
        assert marz.outputs == ("marz_code",)
        assert {artifact["kind"] for artifact in marz.artifacts} == {
            "public_aggregated_counts"
        }
        assert [operation.kind for operation in marz.operations] == [
            "sample_categorical_from_count_table"
        ]

    def test_geography_spine_is_census_vintage_aware(self, spec) -> None:
        spine = spec.geography_spine.geography_spine
        assert spine.stage == "clone_assign_communities"
        assert spine.method == "clone_assign_uniform"
        assert spine.clones_per_record == 1
        assert spine.geography_level == "community"
        assert spine.code_system == "am_census_community"
        assert spine.vintage == "2022"
        assert spine.vintage_policy == "error"
        assert spine.collision_avoidance is True
        assert spine.constrain_to_column == "marz_code"

    def test_targets_are_engine_free_ledger_references_without_values(
        self, spec
    ) -> None:
        references = {reference.name: reference for reference in spec.target_references}
        expected_names = {
            "armstat_population_by_age_sex_marz",
            "armstat_ilcs_households_by_size_marz",
            "armstat_ilcs_households_by_consumption_band_marz",
            "armstat_lfs_employed_by_age_sex_marz",
            "armstat_lfs_employees_by_industry_sex_marz",
            "armstat_src_payroll_employees_by_industry_sex_marz",
            "armstat_pensioner_caseload",
            "armstat_family_social_benefit_families",
        }
        assert set(references) == expected_names
        table_placeholders = expected_names - {
            "armstat_pensioner_caseload",
            "armstat_family_social_benefit_families",
        }
        assert {
            references[name].metadata["activation_status"]
            for name in table_placeholders
        } == {"requires_harvested_cell_references"}
        assert {
            references[name].metadata["activation_status"]
            for name in expected_names - table_placeholders
        } == {"requires_harvested_fact_reference"}
        assert all(
            reference.metadata.get("ledger_am_key") for reference in references.values()
        )
        assert {
            reference.metadata["target_role"] for reference in references.values()
        } == {"calibration"}
        assert {
            reference.metadata["measure_kind"] for reference in references.values()
        } == {"prepared_column"}
        assert {reference.value_operation for reference in references.values()} == {
            "identity"
        }
        assert {reference.measure for reference in references.values()} <= {
            "households",
            "is_employed",
            "is_employee",
            "is_payroll_employee",
            "people",
            "receives_family_benefit",
            "receives_pension",
        }
        assert {
            "employment_income",
            "household_consumption",
            "household_income",
            "pension_income",
        }.isdisjoint(reference.measure for reference in references.values())
        assert not any(
            token in name for name in references for token in ("poverty", "tax")
        )

        target_payload = json.loads(
            (COUNTRY_PACKAGE_ROOT / "am/target_references.json").read_text(
                encoding="utf-8"
            )
        )
        assert FORBIDDEN_TARGET_VALUE_KEYS.isdisjoint(
            _nested_mapping_keys(target_payload["target_references"])
        )
        assert spec.support_spine is None
        assert not {
            "battery",
            "calibration",
            "imputation",
            "take_up",
        } & {row.kind for row in spec.resource_rows}

    def test_target_selector_vocabulary_resolves_scalar_facts(self, spec) -> None:
        references = tuple(spec.target_references)
        assert all(not reference.ledger_fact_key for reference in references)
        assert all(not reference.ledger_source_record_id for reference in references)
        assert all(
            set(reference.ledger_selector)
            == {"source_name", "source_measure_id", "geography_level"}
            for reference in references
        )

        # Isolate each scalar probe: this exercises the real closed resolver
        # vocabulary through the shape a harvested replacement would carry,
        # without activating the packaged authoring placeholder.
        for ordinal, reference in enumerate(references, start=1):
            active_reference = replace(
                reference,
                metadata={
                    key: value
                    for key, value in reference.metadata.items()
                    if key != "activation_status"
                },
            )
            registry = compile_ledger_target_references(
                [_armenia_scalar_ledger_fact(active_reference, ordinal)],
                [active_reference],
                country="am",
            )
            assert len(registry.specs) == 1
            assert registry.specs[0].name == reference.name
            assert registry.specs[0].value > 0

    @pytest.mark.parametrize("fact_count", [1, 2])
    def test_table_placeholder_refuses_compilation_before_cell_fanout(
        self, spec, fact_count
    ) -> None:
        reference = next(
            reference
            for reference in spec.target_references
            if reference.name == "armstat_population_by_age_sex_marz"
        )
        facts = [
            _armenia_scalar_ledger_fact(
                reference,
                1,
                dimensions={"age_band": "0_to_4", "sex": "female"},
            ),
            _armenia_scalar_ledger_fact(
                reference,
                2,
                dimensions={"age_band": "5_to_9", "sex": "female"},
            ),
        ]

        with pytest.raises(ValueError, match="non-executable placeholder"):
            compile_ledger_target_references(
                facts[:fact_count], [reference], country="am"
            )

    def test_gates_use_greenfield_and_weight_health_posture(self, spec) -> None:
        selected = {gate.gate for gate in spec.gates.gates}
        assert {
            "aggregate_admin",
            "calibration_reference_coverage",
            "macro_realism",
            "per_family_fit",
            "support",
            "target_profile_coverage",
            "weight_ess",
            "weight_ratio",
            "weights_audit",
        } <= selected
        assert {"export_surface", "parity", "target_surface"}.isdisjoint(selected)
        active_blockers = {
            gate.id
            for gate in spec.gates.gates
            if gate.criticality == "release_blocking" and gate.not_applicable is None
        }
        assert {
            "calibration_weights_audit",
            "donor_support_bounds",
            "target_profile_coverage",
        } <= active_blockers
        reference_coverage = [
            gate
            for gate in spec.gates.gates
            if gate.gate == "calibration_reference_coverage"
        ]
        assert len(reference_coverage) == 1
        assert reference_coverage[0].criticality == "release_blocking"
        assert reference_coverage[0].not_applicable is None
        assert reference_coverage[0].evidence_absent_blocks is True

    def test_release_contract_is_public_and_ordinal_free(self, spec) -> None:
        contract = spec.release_contract
        assert contract.builder == "populace-am"
        assert contract.artifact_repo == "policyengine/populace-am"
        assert contract.artifact_repo_private is False
        assert contract.licence_restricted is False
        assert contract.dataset_filename_template == "populace_am_{year}.h5"
        assert contract.private_artifacts == ()
        assert set(contract.required_release_files) <= set(contract.public_artifacts)
        assert "source_coverage.json" in contract.required_release_files
        assert "validation_bands.json" in contract.required_release_files

    def test_fingerprint_is_stable_across_loads(self, spec) -> None:
        assert load_country_spec("am").fingerprint == spec.fingerprint


@pytest.mark.parametrize("country", ["am", "nz"])
def test_an_unpublished_country_contract_names_build_folders_and_releases_json(
    country: str,
) -> None:
    """Armenia and New Zealand have no release repository yet. Their builds
    will publish into ``releases/<release>/<build>/`` folders that
    ``releases.json`` lists, as BE's do, so their contracts name no pointer
    file and no Hugging Face revision as a build's identity."""
    contract = load_country_spec(country).release_contract
    assert "latest.json" not in contract.public_artifacts
    assert "releases.json" in contract.public_artifacts
    assert "releases/<release>/<build>/" in contract.policy
    assert "releases.json" in contract.policy
    assert "Hugging Face revision" not in contract.policy
    assert "latest.json" not in contract.notes
    assert "no pointer file names a build" in contract.notes


class TestBelgianPackage:
    @pytest.fixture(scope="class")
    def spec(self):
        return load_country_spec("be")

    def test_loads_with_every_declared_resource(self, spec) -> None:
        assert spec.country == "be"
        assert set(spec.resources) == {
            "spec/bundle.yaml",
            "spec/catalogs.yaml",
            "spec/geography.yaml",
            "spec/sources.yaml",
            "spec/spine.yaml",
            "spec/vintages.yaml",
            "source_stages.json",
            "geography_spine.json",
            "additional_tax_rates.json",
            "axiom_input_closure.json",
            "axiom_rules_bindings.json",
            "chronicle_feed.json",
            "target_references.json",
            "precal_references.json",
            "holdout_references.json",
            "diagnostic_references.json",
            "money_normalization.json",
            "money_normalization_hold_fixed.json",
            "quantile_surfaces.json",
            "receipt_contract.json",
            "reference_aging.json",
            "reference_intervals.json",
            "reference_inventory.json",
            "reference_profiles.json",
            "checks.json",
            "release_contract.json",
            "unit_declarations.json",
            "mass_references.json",
            "transport_inputs.json",
            "geography_assignment.json",
            "transport_atomic_geography_support.json",
            "calibration_bindings.json",
            "calibration_settings.json",
            "concept_mapping.json",
            "donor_profile.json",
            "earnings_bands.json",
            "reference_selection.json",
            "scenarios.json",
            "self_employment_bands.json",
            "transport_graph.json",
        }
        assert set(spec.resource_hashes) == set(spec.resources) | {
            "country_package.json"
        }

    def test_source_stage_pins_the_us_donor_support_contract(self, spec) -> None:
        from microcosm.frame.transport import _PROFILE_COLUMNS

        assert tuple(spec.sources.stage_map()) == ("load_populace_us_support_pool",)
        stage = spec.sources.stage_map()["load_populace_us_support_pool"]
        assert stage.grain == "person"
        assert [operation.kind for operation in stage.operations] == ["read_tables"]
        assert stage.operations[0].parameters["weight"] == "household_weight"
        # The stage declares every donor table the profile reader opens.
        tables = stage.operations[0].parameters["tables"]
        assert tables == ["person", "household", "spm_unit"]
        assert set(_PROFILE_COLUMNS) <= set(tables)
        assert len(stage.artifacts) == 3
        artifact = stage.artifacts[0]
        assert artifact["kind"] == "public_microdata"
        assert artifact["format"] == "hdf5"
        assert artifact["vintage"] == "2024"
        assert artifact["locator"] == (
            "releases/microcosm-us-2024-national/"
            "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/"
            "microcosm_us_2024.h5"
        )
        assert artifact["revision"] == "03f441158180d89646a2c0c20df16aa959bd8284"
        assert artifact["sha256"] == (
            "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864"
        )
        assert artifact["size_bytes"] == 2594251268
        repository = artifact["repository"]
        assert repository["provider"] == "huggingface"
        assert repository["owner"] == "policyengine"
        assert tuple(repository["name_parts"]) == ("populace-us",)
        assert repository["repo_type"] == "dataset"
        assert [(row["kind"], row["role"]) for row in stage.artifacts[1:]] == [
            (
                "public_aggregate_reference",
                "destination_chronicle_consumer_artifact",
            ),
            ("public_parameter_reference", "rulespec_be_tree_pinned"),
        ]
        assert {"donor_country_code", "support_stratum"} <= set(stage.outputs)
        assert {"household_weight", "age"} <= set(stage.nonnegative_outputs)
        assert {"commune_nis", "region_nuts1"}.isdisjoint(stage.outputs)

    def test_geography_spine_is_vintage_aware(self, spec) -> None:
        spine = spec.geography_spine.geography_spine
        assert spine.geography_level == "commune"
        assert spine.code_system == "be_nis"
        assert spine.vintage == "2025"
        assert spine.vintage_policy == "error"
        assert spine.clones_per_record == 1
        assert spine.collision_avoidance is True
        assert spine.constrain_to_column == ""
        geography = spec.resolved_spec.domain("geography").to_wire()
        assignment = geography["assignment"]
        assert assignment["draw"]["commune"]["universe"] == "commune_nationally"
        assert set(assignment["derive"]) == {
            "commune_nis",
            "province_nis",
            "region_nuts1",
            "community_code",
        }
        assert "assigned_commune_complete" in assignment["assertions"]
        assert "source_nuts1_preserved" not in assignment["assertions"]

    def test_observed_region_geography_compatibility_still_requires_preservation(
        self, tmp_path
    ) -> None:
        package_dir = tmp_path / "be"
        shutil.copytree(COUNTRY_PACKAGE_ROOT / "be", package_dir)
        legacy_path = package_dir / "geography_spine.json"
        legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
        legacy["geography_spine"]["constrain_to_column"] = "region_nuts1"
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        typed_path = package_dir / "spec/geography.yaml"
        typed = typed_path.read_text(encoding="utf-8")
        assert typed.count("universe: commune_nationally") == 1
        assert typed.count("- assigned_commune_complete") == 1
        observed = typed.replace(
            "universe: commune_nationally", "universe: commune_within_nuts1"
        ).replace("- assigned_commune_complete", "- source_nuts1_preserved")
        typed_path.write_text(observed, encoding="utf-8")

        loaded = load_country_spec(package_dir)
        assert loaded.geography_spine.geography_spine.constrain_to_column == (
            "region_nuts1"
        )

        typed_path.write_text(
            observed.replace("- source_nuts1_preserved", "- source_nuts1_warning"),
            encoding="utf-8",
        )
        with pytest.raises(
            ValueError, match="assignment/assertions/source_nuts1_preserved"
        ):
            load_country_spec(package_dir)

    def test_targets_arrive_by_reference_with_no_values(self, spec) -> None:
        assert {
            reference.metadata["contract_target_id"]
            for reference in spec.target_references
        } == {
            "statbel_population_by_region_sex_age",
            "statbel_a1_standin_declarations_by_band",
            "statbel_a1_standin_taxable_income_by_band",
            "statbel_b4_declarations_by_type",
            "statbel_b1_enrolled_tax_by_rank_group",
            "onem_complete_unemployment_recipients",
            "fpb_unemployment_benefit_expenditure",
            "fpb_grapa_expenditure",
        }
        for name in (
            "target_references.json",
            "precal_references.json",
            "holdout_references.json",
            "diagnostic_references.json",
            "reference_intervals.json",
            "reference_profiles.json",
        ):
            payload = json.loads(
                (COUNTRY_PACKAGE_ROOT / "be" / name).read_text(encoding="utf-8")
            )
            assert FORBIDDEN_TARGET_VALUE_KEYS.isdisjoint(
                _nested_mapping_keys(payload)
            ), name

    def test_target_selectors_declare_the_intended_chronicle_vocabulary(
        self, spec
    ) -> None:
        statbel = "statbel_fiscal_income_distribution"
        rolled = "rolled_forward_by_ratio"
        expected = {
            "statbel_population_by_region_sex_age": (
                "statbel_population_structure",
                "people",
                "calendar_year",
                2025,
                "nuts1",
                "identity",
            ),
            "statbel_a1_standin_declarations_by_band": (
                statbel,
                "declarations",
                "tax_year",
                2023,
                "country",
                rolled,
            ),
            "statbel_a1_standin_taxable_income_by_band": (
                statbel,
                "taxable_income_eur",
                "tax_year",
                2023,
                "country",
                rolled,
            ),
            "statbel_b4_declarations_by_type": (
                statbel,
                "declarations",
                "tax_year",
                2023,
                "country",
                rolled,
            ),
            "statbel_b1_enrolled_tax_by_rank_group": (
                statbel,
                "total_tax_eur",
                "tax_year",
                2023,
                "country",
                "identity",
            ),
            "onem_complete_unemployment_recipients": (
                "onem_rva_unemployment",
                "receives_unemployment_benefit",
                "calendar_year",
                2025,
                "country",
                "identity",
            ),
            **{
                contract: (
                    "fpb_economic_outlook",
                    "amount_meur",
                    "calendar_year",
                    2025,
                    "country",
                    "identity",
                )
                for contract in (
                    "fpb_unemployment_benefit_expenditure",
                    "fpb_grapa_expenditure",
                )
            },
        }
        for reference in spec.target_references:
            (
                source_name,
                source_measure_id,
                period_type,
                source_period,
                geography_level,
                operation,
            ) = expected[reference.metadata["contract_target_id"]]
            selector = reference.ledger_selector
            assert selector["source_name"] == source_name
            assert selector["source_measure_id"] == source_measure_id
            assert selector["period_type"] == period_type
            assert selector["period_value"] == source_period
            assert selector["geography_level"] == geography_level
            assert reference.value_operation == operation
            if operation == rolled:
                assert reference.period == 2025
                assert reference.period_match_policy == "latest_not_after"
                assert reference.assertion_policy == "observed_only"
            else:
                # Identity rows never relabel a period: the 2025 cells and FPB
                # levels are 2025 observations, and other parked rows keep
                # their source periods.
                assert reference.period == source_period
                assert reference.period_match_policy == "exact"
                assert reference.assertion_policy == "observed_only"

    def test_target_profile_is_schema_one_with_schema_two_hierarchies(
        self, spec
    ) -> None:
        # A schema-2 target profile requires exact period matching, which
        # refuses rolled_forward_by_ratio; NZ uses the same schema-1 profile.
        assert dict(spec.target_profile) == {
            "schema_version": 1,
            "hierarchy_reconciliations": (),
        }
        payload = json.loads(
            (COUNTRY_PACKAGE_ROOT / "be/target_references.json").read_text(
                encoding="utf-8"
            )
        )
        assert payload["schema_version"] == 2
        assert set(payload["hierarchy"]) == {
            "providers",
            "categories",
            "target_labels",
        }
        tolerances = {
            reference.family: reference.metadata["fit_tolerance"]
            for reference in spec.target_references
        }
        assert tolerances.pop("demography") == "0.02"
        assert set(tolerances.values()) == {"0.05"}
        assert {
            reference.metadata["target_role"] for reference in spec.target_references
        } == {"calibration"}
        assert {
            reference.metadata["method_card_status"]
            for reference in spec.target_references
        } == {"adopted_d3517", "pending_d4553", "pending_session_decision"}

    def test_target_tolerances_and_roles_are_declaration_only(self, spec) -> None:
        assert all(reference.tolerance is None for reference in spec.target_references)
        description = json.loads(
            (COUNTRY_PACKAGE_ROOT / "be/target_references.json").read_text(
                encoding="utf-8"
            )
        )["description"]
        assert "Selectors only" in description
        assert "pending_d4553" in description
        assert "pending_session_decision" in description
        assert "BE-MC6 was adopted (Max, 2026-12-07, d3517)" in description
        assert "Belgian terminal gate posture" in spec.gates.policy
        assert "not implemented here" in spec.gates.policy

    def test_parked_references_refuse_direct_compilation(self, spec) -> None:
        parked = [
            reference
            for reference in spec.target_references
            if reference.metadata["activation_status"] != "active"
        ]
        assert len(parked) == 40
        for reference in parked:
            with pytest.raises(
                ValueError,
                match="non-executable placeholder|requires reference profile",
            ):
                compile_ledger_target_references([], [reference], country="be")

    @pytest.mark.parametrize(
        ("reference_name", "aliases"),
        [
            (
                "statbel_population_by_age_sex_region",
                ("be_nuts1_2025", "nuts1_2025", "2025_nuts1"),
            ),
            (
                "statbel_fiscal_income_by_commune",
                ("be_nis_2025", "nis_2025", "2025_nis"),
            ),
        ],
    )
    def test_schema2_subnational_targets_accept_only_declared_typed_vintage_aliases(
        self, tmp_path, reference_name, aliases
    ) -> None:
        for index, alias in enumerate(aliases):
            package_dir = _be_package_with_schema2_profile(
                tmp_path / f"case-{index}" / "be"
            )
            target_path = package_dir / "target_references.json"
            payload = json.loads(target_path.read_text(encoding="utf-8"))
            reference = next(
                row
                for row in payload["target_references"]
                if row["name"] == reference_name
            )
            reference["ledger_selector"]["geography_vintage"] = alias
            reference["metadata"]["geography_vintage"] = alias
            target_path.write_text(json.dumps(payload), encoding="utf-8")

            loaded = load_country_spec(package_dir)
            loaded_reference = next(
                row for row in loaded.target_references if row.name == reference_name
            )
            assert loaded_reference.ledger_selector["geography_vintage"] == alias

    @pytest.mark.parametrize(
        ("reference_name", "invalid_vintage"),
        [
            ("statbel_population_by_age_sex_region", "NUTS_2024"),
            ("statbel_fiscal_income_by_commune", "nis_2024"),
        ],
    )
    def test_schema2_subnational_targets_refuse_vintages_outside_typed_registry(
        self, tmp_path, reference_name, invalid_vintage
    ) -> None:
        package_dir = _be_package_with_schema2_profile(tmp_path / "be")
        target_path = package_dir / "target_references.json"
        payload = json.loads(target_path.read_text(encoding="utf-8"))
        reference = next(
            row for row in payload["target_references"] if row["name"] == reference_name
        )
        reference["ledger_selector"]["geography_vintage"] = invalid_vintage
        reference["metadata"]["geography_vintage"] = invalid_vintage
        target_path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="not an exact typed authority alias"):
            load_country_spec(package_dir)

    def test_schema2_subnational_target_requires_a_typed_geography_layer(
        self, tmp_path
    ) -> None:
        package_dir = _be_package_with_schema2_profile(tmp_path / "be")
        target_path = package_dir / "target_references.json"
        payload = json.loads(target_path.read_text(encoding="utf-8"))
        reference = payload["target_references"][0]
        reference["ledger_selector"]["geography_level"] = "district"
        target_path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="does not declare it"):
            load_country_spec(package_dir)

    @pytest.mark.parametrize(
        "reference_name",
        [
            "statbel_population_by_age_sex_region",
            "statbel_fiscal_income_by_commune",
        ],
    )
    def test_schema2_multicell_placeholders_cannot_compile_before_fanout(
        self, tmp_path, reference_name
    ) -> None:
        loaded = load_country_spec(_be_package_with_schema2_profile(tmp_path / "be"))
        reference = next(
            row for row in loaded.target_references if row.name == reference_name
        )

        with pytest.raises(ValueError, match="non-executable placeholder"):
            compile_ledger_target_references([], [reference], country="be")

    def test_gates_select_no_incumbent_comparison(self, spec) -> None:
        selected = {gate.gate for gate in spec.gates.gates}
        assert "parity" not in selected  # no incumbent; #264 remains separate
        assert "export_surface" not in selected
        assert "per_family_fit" in selected
        assert "formula_owned_export" in selected
        blocking = [
            gate.id
            for gate in spec.gates.gates
            if gate.criticality == "release_blocking"
        ]
        assert "target_profile_coverage" in blocking
        diagnostic = [
            gate.id for gate in spec.gates.gates if gate.criticality == "diagnostic"
        ]
        assert "commune_fiscal_income_fit" in diagnostic

    def test_release_contract_is_private_and_ordinal_free(self, spec) -> None:
        contract = spec.release_contract
        assert contract.artifact_repo == "policyengine/populace-be-private"
        assert contract.artifact_repo_private is True
        assert contract.licence_restricted is False
        assert contract.public_artifacts == ()
        assert set(contract.required_release_files) <= set(contract.private_artifacts)
        assert contract.dataset_filename_template == "populace_be_{year}.h5"
        assert "source_coverage.json" in contract.required_release_files
        assert "reform_validation.json" in contract.required_release_files

    def test_release_contract_names_build_folders_and_releases_json(self, spec) -> None:
        """BE's builds publish into ``releases/<release>/<build>/`` folders,
        which ``releases.json`` lists, through the emitter; no pointer file
        names a build."""
        contract = spec.release_contract
        assert "latest.json" not in contract.private_artifacts
        assert "releases.json" in contract.private_artifacts
        assert "releases/<release>/<build>/" in contract.policy
        assert "releases.json" in contract.policy
        assert "microcosm-publish-release-build" in contract.policy
        assert "latest.json" not in contract.notes
        assert "authorizes no publication" not in contract.policy

    @pytest.mark.parametrize("release_id", BE_RELEASE_IDS)
    def test_release_contract_requires_the_files_publication_checks(
        self, spec, release_id
    ) -> None:
        """The data contract keys BE's file list on BE's release names, as it
        does each UK release's, and checks it before a build is handed to the
        emitter."""
        assert publishes_to_build_folder(release_id)
        assert required_release_files(release_id) == tuple(
            spec.release_contract.required_release_files
        )

    def test_gates_declare_their_phase_order(self, spec) -> None:
        # The build part runs in the graph; the release part as the folder is
        # assembled; the promotion part when the build is verified.
        after_the_graph = (
            "national_release.final",
            "national_promotion.provenance",
            "national_promotion.current_build",
        )
        assert spec.gates.phases == ("build.end", *after_the_graph)
        assert {
            gate.id: gate.phase
            for gate in spec.gates.gates
            if gate.phase != "build.end"
        } == dict(
            zip(
                (
                    "be_national_source_coverage",
                    "be_national_build_commit_on_main",
                    "be_national_current_build_comparison",
                ),
                after_the_graph,
                strict=True,
            )
        )

    def test_fingerprint_is_stable_across_loads(self, spec) -> None:
        assert load_country_spec("be").fingerprint == spec.fingerprint


class TestGoldenCountrySpecs:
    @pytest.mark.parametrize("country", GOLDEN_COUNTRIES)
    def test_loaded_spec_matches_the_golden_file_byte_for_byte(
        self, country: str
    ) -> None:
        golden = GOLDEN_ROOT / f"{country}_country_spec.json"
        summary = _loaded_spec_summary(country)
        rendered = canonical_json_bytes(summary)
        assert golden.exists(), (
            "Golden file missing. Generate it after reviewing the spec:\n"
            f'  python -c "..." > {golden}'
        )
        assert rendered == golden.read_bytes(), (
            f"The {country!r} country spec changed. If intentional, regenerate "
            f"tests/golden/{country}_country_spec.json from the loaded spec and "
            "review the diff; resource hashes pin every spec byte."
        )


class TestCountryStagePlan:
    def test_compiles_with_noop_implementations_in_declared_order(self) -> None:
        spec = load_country_spec("be")
        names = [stage.stage for stage in spec.sources.stages] + [
            spec.geography_spine.geography_spine.stage
        ]
        plan = country_stage_plan(spec, {name: (lambda frame: frame) for name in names})
        assert [stage.name for stage in plan.stages] == [
            "load_populace_us_support_pool",
            "clone_assign_communes",
        ]
        donors = dict(plan.donors())
        assert donors["load_populace_us_support_pool"].source == (
            "https://huggingface.co/datasets/policyengine/populace-us"
        )
        assert donors["clone_assign_communes"].survey.startswith("Statbel")

    def test_missing_stage_refuses_to_assemble(self) -> None:
        spec = load_country_spec("be")
        with pytest.raises(ValueError, match="missing \\['clone_assign_communes'\\]"):
            country_stage_plan(
                spec, {"load_populace_us_support_pool": lambda frame: frame}
            )

    def test_unknown_stage_is_refused(self) -> None:
        spec = load_country_spec("be")
        names = [stage.stage for stage in spec.sources.stages] + [
            spec.geography_spine.geography_spine.stage,
            "load_microcosm_us_support_pool_fallback",
        ]
        with pytest.raises(ValueError, match="Unknown stage implementation"):
            country_stage_plan(spec, {name: (lambda frame: frame) for name in names})

    def test_default_stage_selection_still_requires_all_declared_stages(self) -> None:
        spec = load_country_spec("be")

        with pytest.raises(ValueError, match="missing \\['clone_assign_communes'\\]"):
            country_stage_plan(
                spec, {"load_populace_us_support_pool": lambda frame: frame}
            )

    def test_explicit_stage_subset_uses_manifest_order(self) -> None:
        spec = load_country_spec("be")
        plan = country_stage_plan(
            spec,
            {
                "load_populace_us_support_pool": lambda frame: frame,
                "clone_assign_communes": lambda frame: frame,
            },
            stage_names=("clone_assign_communes", "load_populace_us_support_pool"),
        )

        assert [stage.name for stage in plan.stages] == [
            "load_populace_us_support_pool",
            "clone_assign_communes",
        ]

    def test_explicit_stage_subset_refuses_empty_or_unknown_names(self) -> None:
        spec = load_country_spec("be")
        implementations = {
            "load_populace_us_support_pool": lambda frame: frame,
            "clone_assign_communes": lambda frame: frame,
        }

        with pytest.raises(ValueError, match="stage_names must not be empty"):
            country_stage_plan(spec, implementations, stage_names=())

        with pytest.raises(ValueError, match="Unknown stage selection"):
            country_stage_plan(
                spec,
                implementations,
                stage_names=(
                    "load_populace_us_support_pool",
                    "load_microcosm_us_support_pool_fallback",
                ),
            )


class TestUKCountryPackage:
    def test_spi_spine_adds_no_country_package_resources(self) -> None:
        # The name records the #717 question this was written to answer; what
        # it does now is pin the whole legacy-JSON resource list, so any
        # increment that ships a new country-package resource lands here.
        # spine_swap_signed_differences.json is #686's deliberate addition.
        spec = load_country_spec("uk")

        legacy_rows = tuple(
            row.path for row in spec.resource_rows if row.kind == "legacy_json"
        )
        assert legacy_rows == (
            "degenerate_reviewed_exclusions.json",
            "target_fit_reviewed_exclusions.json",
            "local_target_fit_reviewed_exclusions.json",
            "efrs_parity_known_gaps.json",
            "efrs_parity_reference.json",
            "frs_release.json",
            # microcosm#1765: the FRS year ager's declaration and its pinned
            # engine levels.
            "frs_record_aging.json",
            "frs_record_aging_engine_pins.json",
            # The declared aging of every UK imputation donor.
            "donor_aging.json",
            "chronicle_feed.json",
            "checks.json",
            "brma_private_rented_households.json",
            "calibration_measure_exclusions.json",
            "hmrc_cgt_conditioning_facts.json",
            "hmrc_cgt_asset_type_facts.json",
            "hmrc_property_rental_income_facts.json",
            "hmrc_stamp_tax_facts.json",
            # microcosm#1521: HMRC's purchases by the purchaser's age and by
            # region, which the purchase probability leaf reads after the solve.
            "hmrc_stamp_tax_purchaser_facts.json",
            "hmrc_isa_statistics_facts.json",
            "hmrc_benefits_in_kind_facts.json",
            # microcosm#1095: no spine stage reads it since the dense band node
            # retired (#931); the stock-cell tool reads its Scottish totals.
            "scotgov_chargeable_dwellings_by_band.json",
            # microcosm#1095 S2(a): frs_council_tax's Scottish level.
            "scotgov_band_d_liability_facts.json",
            # microcosm#931: read through uk_runtime.council_tax_band_d.
            "scotgov_band_d_council_tax_2024_25.json",
            "dwp_move_to_uc_facts.json",
            "dwp_uc_award_band_facts.json",
            # microcosm#1095 Y4: uc_take_up's age fit.
            "dwp_uc_people_by_age_facts.json",
            # microcosm#1095 B3: uc_take_up's LCWRA fit.
            "dwp_uc_lcwra_households_facts.json",
            # PolicyEngine/microcosm#1663 part 3: uc_take_up's young LCWRA fit.
            "dwp_uc_young_lcwra_people_facts.json",
            # microcosm#1095 P1: pip_points' Pathways to Work tables.
            "dwp_pip_points_facts.json",
            "obr_hvcts_costing_facts.json",
            "hmrc_itl_taxpayer_counts.json",
            "hmrc_uprating_engine_pins.json",
            "advani_summers_capital_gains_distribution.json",
            "salary_sacrifice_anchor.json",
            "bonus_sacrifice_anchor.json",
            "obr_salary_sacrifice_costing_facts.json",
            "obr_savings_income_growth_facts.json",
            "hmrc_spi_table_3_7_savings_rows.json",
            "slc_liable_stocks.json",
            "ofgem_region_crosswalk.json",
            "etb_policy_anchors.json",
            "etb_services_anchors.json",
            "dwp_uc_deduction_distributions.json",
            "nhs_consumption_by_age_gender.json",
            "ons_age_tail_band_populations.json",
            "ashe_employer_pension_contribution_rates.json",
            "ons_single_year_age_populations.json",
            # microcosm#1095: report-only, uk_runtime.single_year_ages.
            "ons_mid2025_single_year_age_by_sex.json",
            "hmrc_child_benefit_statistics.json",
            # The UK reform validation's HMRC ready-reckoner changes, read
            # after the build by uk_runtime.reform_validation.
            "hmrc_ready_reckoner_reforms.json",
            "lcfs_consumption_support_bounds.json",
            "etb_vat_support_bounds.json",
            "etb_services_support_bounds.json",
            "regional_land_values.json",
            "high_value_home_stock_facts.json",
            "centax_childcare_parent_facts.json",
            "high_value_home_value_knots.json",
            "high_value_home_stock.provenance.json",
            "voa_council_tax_band_mix_lsoa.json",
            "brma_area_layer.json",
            "brma_area_layer.provenance.json",
            "brma_rent_quantiles.json",
            "scotland_brma_la_overlap.json",
            "rfdr_area_layer.json",
            "rfdr_area_layer.provenance.json",
            # microcosm#931: read through uk_runtime.council_tax_band_d.
            "council_tax_band_d_england_wales_2024_25.json",
            "price_paid_property_support_bounds.json",
            # microcosm#1524: the stock cells; the land side is post-solve.
            "stock_cells_value.json",
            "stock_cells_structure.json",
            "la_land_shares.json",
            "constituency_land_totals.json",
            "stock_cells.provenance.json",
            "source_stages.json",
            "take_up_contract.json",
            "target_reference_signed_exclusions.json",
            "input_mass_reviewed_exclusions.json",
            "reference_unresolvable_measures.json",
            "spine_swap_signed_differences.json",
            "spine_candidate_acceptance.json",
            "ledger_compile_parity_incumbent_2025_signed_differences.json",
            "ledger_compile_parity_local_incumbent_2025_signed_differences.json",
            "release_input_coverage_manifest.json",
            "registry_parity_fixture_2025.json",
            "local_registry_parity_fixture_2025.json",
            "was_wealth_support_bounds.json",
            "uc_deduction_support_bounds.json",
            "nts_bus_travel_support_bounds.json",
            "was_lisa_support_bounds.json",
            "local_binding_adjudications.json",
            "local_area_support_exclusions.json",
            "uk_local_target_census.json",
            "uk_data_target_parity.json",
            "uk_data_target_inventory.json",
            "local_validation_levels.json",
            "uk_population_targets.json",
            "uk_firms_targets.json",
            "local_area_crosswalk.json",
            "local_authority_names.json",
            "uk_atomic_area_supports.provenance.json",
            "uk_atomic_area_conditioned_supports.provenance.json",
            "target_references.json",
            "target_reference_membership.json",
            "local_target_references.json",
            "local_target_reference_membership.json",
            "ledger_fact_vendor_selections.json",
            "dft_bus_value_anchors.json",
            "road_fuel_anchors.json",
            "licensed_cars_fuel_type.json",
            "need_energy_facts.json",
            "ofgem_price_cap_facts.json",
            "desnz_domestic_energy_facts.json",
            "qep_energy_prices.json",
            "nts_bus_use_frequency.json",
            "devolved_bus_finance.json",
            "orr_rail_facts.json",
            "ons_household_expenditure_facts.json",
            "ons_family_spending_income_decile_facts.json",
            "desnz_road_fuel_by_vehicle.json",
            "excise_facts.json",
            "gambling_participation_facts.json",
            "dft_bus_journeys.json",
            "nts_trip_rates.json",
            "nts_car_availability.json",
            "cross_grain_declarations.json",
            "uprating_holds.json",
            "ons_spree_tenure_dwellings.json",
            "desnz_local_energy_facts.json",
            "desnz_constituency_energy_facts.json",
            "local_small_cell_rule.json",
            "hmrc_spi_table_3_11_uk_rows.json",
            "hmrc_spi_table_3_11_regional_top_range_rows.json",
            "hmrc_spi_scotland_property_band_shares.json",
        )

    def test_uk_source_manifest_contains_only_canonical_spine_stages(self) -> None:
        spec = load_country_spec("uk")

        assert spec.sources is not None
        # 35 spine stages (uc_reporter_redraw #832, uc_deduction_attributes
        # #685, frs_relationships #791, hmrc_cgt_asset_type_spine #725,
        # cgt_incidence_anchor #970, nts_bus_travel #930, then
        # spi_income_band_donors (PolicyEngine/chronicle#280 lane), the SPI
        # housing shell (#1012), was_lisa (#1003), pension_credit_take_up
        # (microcosm#1069) and child_benefit_take_up (microcosm#1063) as the
        # newest); the frs_hmrc_retained_leaves / hmrc_spi_income pair is
        # retired (#901).
        # microcosm#1063 also adds cgt_residential_split after the anchor, and
        # microcosm#1106 property_components after the regional uprating;
        # microcosm#1240 high_value_home_support between them, microcosm#1112
        # regional_home_values after it, and microcosm#1095 property_purchases
        # after property_components and uc_legacy_closure_take_up after
        # uc_capital_coherence; microcosm#1319 carers_allowance_take_up, after
        # salary_sacrifice since microcosm#1095 B5; childcare_copy_take_up last, after every copy
        # stage; microcosm#1334 uc_take_up after uc_capital_coherence and
        # frs_annual_income_spells after frs_hmrc_spine_leaves; microcosm#1428
        # trading_allowance_receipts last; company_cars right after
        # hmrc_spi_income_spine (PolicyEngine/uk-autumn-budget-dashboard-2026#316);
        # microcosm#1490 spi_employment_shell after it and aps_occupation next;
        # microcosm#1095 (P1) pip_points just before trading_allowance_receipts;
        # microcosm#1095 (Y1) uc_limited_capability just before uc_take_up;
        # microcosm#931 geographic_expand and geographic_identity after
        # frs_annual_income_spells, before frs_take_up, then the area stages
        # (atomic_area_assign, local_authority and rfdr) after them, area_brma
        # in frs_brma's place, spi_copy_areas after spi_income_band_donors and
        # private_rent after spi_housing_shell; and microcosm#931 retires
        # regional_home_values, whose England and Wales home values was_wealth
        # reads off each owner's constituency; and microcosm#931 adds
        # council_tax_localise after private_rent, just before was_wealth;
        # microcosm#1095 uc_new_claimant_draw last, after
        # trading_allowance_receipts; B1 of microcosm#1710 uc_housing_costs_claim
        # after uc_limited_capability; microcosm#1765 frs_year_aging after
        # frs_annual_income_spells, and scottish_council_tax_level after it;
        # microcosm#2040 tv_licence_holding after pension_credit_take_up.
        assert len(spec.sources.stages) == 68
        assert not {
            "frs_hmrc_retained_leaves",
            "hmrc_spi_income",
            "regional_home_values",
        }.intersection(stage.stage for stage in spec.sources.stages)


class TestExistingPackagesGeneralize:
    """The loader is country-neutral: the US and UK packages load unchanged."""

    def test_us_package_loads(self) -> None:
        spec = load_country_spec("us")
        assert spec.country == "us"
        assert spec.sources is not None
        assert spec.support_spine is not None
        # US target references live in fiscal_target_references.json (an
        # untyped resource its runtime interprets); Belgium and the UK use the
        # typed target_references.json convention.
        assert spec.target_references == ()

    def test_uk_package_loads(self) -> None:
        spec = load_country_spec("uk")
        assert spec.country == "uk"
        assert spec.resources == (
            "spec/bundle.yaml",
            "spec/catalogs.yaml",
            "spec/geography.yaml",
            "spec/sources.yaml",
            "spec/spine.yaml",
            # microcosm#1759: the UK level rule, the full build's selection
            # by level and the calibration lines, as a typed resource.
            "spec/target_sets.yaml",
            "spec/vintages.yaml",
            "degenerate_reviewed_exclusions.json",
            "target_fit_reviewed_exclusions.json",
            "local_target_fit_reviewed_exclusions.json",
            "efrs_parity_known_gaps.json",
            "efrs_parity_reference.json",
            "frs_release.json",
            # microcosm#1765: the FRS year ager's declaration and its pinned
            # engine levels.
            "frs_record_aging.json",
            "frs_record_aging_engine_pins.json",
            # The declared aging of every UK imputation donor.
            "donor_aging.json",
            "chronicle_feed.json",
            "checks.json",
            "brma_private_rented_households.json",
            "calibration_measure_exclusions.json",
            "hmrc_cgt_conditioning_facts.json",
            "hmrc_cgt_asset_type_facts.json",
            "hmrc_property_rental_income_facts.json",
            "hmrc_stamp_tax_facts.json",
            # microcosm#1521: HMRC's purchases by the purchaser's age and by
            # region, which the purchase probability leaf reads after the solve.
            "hmrc_stamp_tax_purchaser_facts.json",
            "hmrc_isa_statistics_facts.json",
            "hmrc_benefits_in_kind_facts.json",
            # microcosm#1095: no spine stage reads it since the dense band node
            # retired (#931); the stock-cell tool reads its Scottish totals.
            "scotgov_chargeable_dwellings_by_band.json",
            # microcosm#1095 S2(a): frs_council_tax's Scottish level.
            "scotgov_band_d_liability_facts.json",
            # microcosm#931: read through uk_runtime.council_tax_band_d.
            "scotgov_band_d_council_tax_2024_25.json",
            "dwp_move_to_uc_facts.json",
            "dwp_uc_award_band_facts.json",
            # microcosm#1095 Y4: uc_take_up's age fit.
            "dwp_uc_people_by_age_facts.json",
            # microcosm#1095 B3: uc_take_up's LCWRA fit.
            "dwp_uc_lcwra_households_facts.json",
            # PolicyEngine/microcosm#1663 part 3: uc_take_up's young LCWRA fit.
            "dwp_uc_young_lcwra_people_facts.json",
            # microcosm#1095 P1: pip_points' Pathways to Work tables.
            "dwp_pip_points_facts.json",
            "obr_hvcts_costing_facts.json",
            "hmrc_itl_taxpayer_counts.json",
            "hmrc_uprating_engine_pins.json",
            "advani_summers_capital_gains_distribution.json",
            "salary_sacrifice_anchor.json",
            "bonus_sacrifice_anchor.json",
            "obr_salary_sacrifice_costing_facts.json",
            "obr_savings_income_growth_facts.json",
            "hmrc_spi_table_3_7_savings_rows.json",
            "slc_liable_stocks.json",
            "ofgem_region_crosswalk.json",
            "etb_policy_anchors.json",
            "etb_services_anchors.json",
            "dwp_uc_deduction_distributions.json",
            "nhs_consumption_by_age_gender.json",
            "ons_age_tail_band_populations.json",
            "ashe_employer_pension_contribution_rates.json",
            "ons_single_year_age_populations.json",
            # microcosm#1095: report-only, uk_runtime.single_year_ages.
            "ons_mid2025_single_year_age_by_sex.json",
            "hmrc_child_benefit_statistics.json",
            # The UK reform validation's HMRC ready-reckoner changes, read
            # after the build by uk_runtime.reform_validation.
            "hmrc_ready_reckoner_reforms.json",
            "lcfs_consumption_support_bounds.json",
            "etb_vat_support_bounds.json",
            "etb_services_support_bounds.json",
            "regional_land_values.json",
            "high_value_home_stock_facts.json",
            "centax_childcare_parent_facts.json",
            "high_value_home_value_knots.json",
            "high_value_home_stock.provenance.json",
            "voa_council_tax_band_mix_lsoa.json",
            "brma_area_layer.json",
            "brma_area_layer.provenance.json",
            "brma_rent_quantiles.json",
            "scotland_brma_la_overlap.json",
            "rfdr_area_layer.json",
            "rfdr_area_layer.provenance.json",
            # microcosm#931: read through uk_runtime.council_tax_band_d.
            "council_tax_band_d_england_wales_2024_25.json",
            "price_paid_property_support_bounds.json",
            # microcosm#1524: the stock cells; the land side is post-solve.
            "stock_cells_value.json",
            "stock_cells_structure.json",
            "la_land_shares.json",
            "constituency_land_totals.json",
            "stock_cells.provenance.json",
            "source_stages.json",
            "take_up_contract.json",
            "target_reference_signed_exclusions.json",
            "input_mass_reviewed_exclusions.json",
            "reference_unresolvable_measures.json",
            "spine_swap_signed_differences.json",
            "spine_candidate_acceptance.json",
            "ledger_compile_parity_incumbent_2025_signed_differences.json",
            "ledger_compile_parity_local_incumbent_2025_signed_differences.json",
            "release_input_coverage_manifest.json",
            "registry_parity_fixture_2025.json",
            "local_registry_parity_fixture_2025.json",
            "was_wealth_support_bounds.json",
            "uc_deduction_support_bounds.json",
            "nts_bus_travel_support_bounds.json",
            "was_lisa_support_bounds.json",
            "local_binding_adjudications.json",
            "local_area_support_exclusions.json",
            "uk_local_target_census.json",
            "uk_data_target_parity.json",
            "uk_data_target_inventory.json",
            "local_validation_levels.json",
            "uk_population_targets.json",
            "uk_firms_targets.json",
            "local_area_crosswalk.json",
            "local_authority_names.json",
            "uk_atomic_area_supports.provenance.json",
            "uk_atomic_area_conditioned_supports.provenance.json",
            "target_references.json",
            "target_reference_membership.json",
            "local_target_references.json",
            "local_target_reference_membership.json",
            "ledger_fact_vendor_selections.json",
            "dft_bus_value_anchors.json",
            "road_fuel_anchors.json",
            "licensed_cars_fuel_type.json",
            "need_energy_facts.json",
            "ofgem_price_cap_facts.json",
            "desnz_domestic_energy_facts.json",
            "qep_energy_prices.json",
            "nts_bus_use_frequency.json",
            "devolved_bus_finance.json",
            "orr_rail_facts.json",
            "ons_household_expenditure_facts.json",
            "ons_family_spending_income_decile_facts.json",
            "desnz_road_fuel_by_vehicle.json",
            "excise_facts.json",
            "gambling_participation_facts.json",
            "dft_bus_journeys.json",
            "nts_trip_rates.json",
            "nts_car_availability.json",
            "cross_grain_declarations.json",
            "uprating_holds.json",
            "ons_spree_tenure_dwellings.json",
            "desnz_local_energy_facts.json",
            "desnz_constituency_energy_facts.json",
            "local_small_cell_rule.json",
            "hmrc_spi_table_3_11_uk_rows.json",
            "hmrc_spi_table_3_11_regional_top_range_rows.json",
            "hmrc_spi_scotland_property_band_shares.json",
        )

    def test_uk_target_references_accept_regenerated_contract_fields(self) -> None:
        spec = load_country_spec("uk")

        references = {reference.name: reference for reference in spec.target_references}
        # The national count is pinned once, in test_uk_target_references.py;
        # here the packaged spec only has to load every active reference of
        # the committed membership.
        membership = json.loads(
            files("microcosm.build.uk")
            .joinpath("target_reference_membership.json")
            .read_text(encoding="utf-8")
        )
        assert len(references) == membership["active_reference_count"]
        assert references["obr.esa"].value_operation == "calendar_year_window"
        assert references["dwp.uc.households"].value_operation == (
            "monthly_window_sum_average"
        )
        assert references["dwp.uc.households"].period_match_policy == "source_window"
        assert len(references["dwp.uc.households"].value_operands) == 10
        assert (
            references["obr.income_tax"].assertion_policy == "allow_source_projection"
        )

        fanout = references["hmrc/employment_income_income_band_100_000_to_150_000"]
        assert fanout.metadata == {
            "contract_target_id": (
                "hmrc.spi.employment_income.amount_by_total_income_band"
            ),
            "measure_kind": "prepared_column",
        }
        assert fanout.uprating_from_period == "2023"
        assert fanout.uprating_to_period == 2025


class TestResolvedCountrySpecSeam:
    def test_country_spec_is_the_exact_resolved_alias(self) -> None:
        assert CountrySpec is ResolvedCountrySpec

    def test_generation_one_rows_retain_explicit_legacy_evidence(self) -> None:
        spec = load_country_spec("be")
        assert spec.resources == tuple(row.path for row in spec.resource_rows)
        typed = [row for row in spec.resource_rows if row.kind != "legacy_json"]
        legacy = [row for row in spec.resource_rows if row.kind == "legacy_json"]
        assert {row.kind for row in typed} == {
            "bundle",
            "catalogs",
            "geography",
            "sources",
            "spine",
            "vintages",
        }
        assert all(
            row.kind == "legacy_json" and row.schema_id == "legacy_json"
            for row in legacy
        )
        assert spec.resolved_spec is not None

    def test_resource_rows_are_frozen(self) -> None:
        row = CountryResourceRow(
            path="spec/bundle.yaml",
            kind="bundle",
            schema_id="bundle.schema.json",
        )
        with pytest.raises(FrozenInstanceError):
            row.path = "spec/changed.yaml"

    def test_typed_json_and_yaml_descriptors_load_together(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"] = [
            {
                "path": "checks.json",
                "kind": "legacy_json",
                "schema_id": "legacy_json",
            },
            {
                "path": "spec/bundle.yaml",
                "kind": "bundle",
                "schema_id": "bundle.schema.json",
            },
        ]
        del files["country_package.json"]["policy"]
        package_dir = _write_package(tmp_path, files)
        spec_dir = package_dir / "spec"
        spec_dir.mkdir()
        (spec_dir / "bundle.yaml").write_text(
            "country: xx\nidentity_generation: 1\nseed_protocol: legacy-v1\n",
            encoding="utf-8",
        )

        spec = load_country_spec(package_dir)

        assert spec.resources == ("checks.json", "spec/bundle.yaml")
        assert spec.gates is not None
        assert spec.resource_rows[1] == CountryResourceRow(
            path="spec/bundle.yaml",
            kind="bundle",
            schema_id="bundle.schema.json",
        )
        assert set(spec.resource_hashes) == {
            "country_package.json",
            "checks.json",
            "spec/bundle.yaml",
        }
        assert spec.resolved_spec is not None

    def test_generation_one_manifest_does_not_require_legacy_policy(
        self, tmp_path
    ) -> None:
        package_dir = tmp_path / "xx"
        package_dir.mkdir()
        (package_dir / "country_package.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "country": "xx",
                    "resources": [
                        {
                            "path": "bundle.yaml",
                            "kind": "bundle",
                            "schema_id": "bundle.schema.json",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (package_dir / "bundle.yaml").write_text(
            "country: xx\nidentity_generation: 1\nseed_protocol: legacy-v1\n",
            encoding="utf-8",
        )

        spec = load_country_spec(package_dir)

        assert spec.policy == ""
        assert spec.sources is None
        assert spec.gates is None
        assert spec.resolved_spec is not None
        assert spec.resolved_spec.country == "xx"

    def test_generated_locks_are_admitted_but_excluded_from_authority_hashes(
        self, tmp_path
    ) -> None:
        files = _minimal_package()
        files.update(
            {
                "bundle.lock.json": {},
                "engine_abi.lock.json": {},
                "plan.lock.json": {},
            }
        )
        spec = load_country_spec(_write_package(tmp_path, files))

        assert set(spec.resource_hashes) == {"country_package.json", "checks.json"}
        assert all("lock.json" not in resource for resource in spec.resources)

    @pytest.mark.parametrize(
        ("row", "message"),
        [
            (
                {
                    "path": "../escape.yaml",
                    "kind": "bundle",
                    "schema_id": "bundle.schema.json",
                },
                "normalized local POSIX path",
            ),
            (
                {
                    "path": "bundle.yaml",
                    "kind": "executable",
                    "schema_id": "bundle.schema.json",
                },
                "unknown kind",
            ),
            (
                {
                    "path": "bundle.yaml",
                    "kind": "bundle",
                    "schema_id": "bundle.schema.json",
                    "entrypoint": "microcosm.build:run",
                },
                "closed-world",
            ),
            (
                {
                    "path": "engine_abi.lock.json",
                    "kind": "legacy_json",
                    "schema_id": "legacy_json",
                },
                "generated locks cannot be authored",
            ),
        ],
    )
    def test_invalid_typed_resource_rows_are_refused(
        self, tmp_path, row, message
    ) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"] = [row]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match=message):
            load_country_spec(package_dir)

    def test_duplicate_typed_paths_are_refused(self, tmp_path) -> None:
        files = _minimal_package()
        row = {
            "path": "checks.json",
            "kind": "legacy_json",
            "schema_id": "legacy_json",
        }
        files["country_package.json"]["resources"] = [row, dict(row)]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="duplicate resource path"):
            load_country_spec(package_dir)


class TestUKGatesManifest:
    """The UK battery declared as data (microcosm#611 increment 1).

    Every threshold in ``uk/checks.json`` is pinned against the module
    constant the legacy battery still runs on, so spec and code cannot
    drift apart during the migration window (the constants retire when
    the national build swaps onto the battery executor).
    """

    @pytest.fixture(scope="class")
    def manifest(self):
        return load_country_spec("uk").gates

    def test_declares_the_uk_stages_in_order(self, manifest) -> None:
        assert manifest is not None
        assert manifest.phases == (
            "spine.assembled",
            "spine.transferred",
            # 2.1 · 1: the household base's admission checks, run before the
            # graph, and the certifier's own checks.
            "calibration.household_base",
            "calibration.end",
            # 2.1 · 4: the national build's feed pin, which
            # --allow-unpinned-feed waives.
            "national_feed.pin",
            "national.preflight",
            "national.end",
            "national_release.final",
            "local.end",
            "local_diagnostic.end",
            "local_release.final",
            # 2.1 · 5: the promotion parts, run when a build is verified;
            # 3.1 · 1: each checks the build's provenance first.
            "national_promotion.provenance",
            "national_promotion.current_build",
            "local_promotion.provenance",
            "local_promotion.current_build",
        )
        assert manifest.promotion_phases == (
            "national_promotion.provenance",
            "national_promotion.current_build",
            "local_promotion.provenance",
            "local_promotion.current_build",
        )

    def test_declares_the_full_june_battery(self, manifest) -> None:
        assert [gate.id for gate in manifest.gates] == [
            "uk_release_input_coverage_manifest_current",
            "uk_release_family_build_stages",
            "uk_ledger_compile_parity_incumbent_2025",
            "uk_ledger_compile_parity_local_incumbent_2025",
            "uk_target_surface_local_default_2025",
            "uk_stage_was_wealth_support",
            "uk_stage_was_wealth_coherence",
            "uk_stage_was_lisa_support",
            "uk_stage_was_lisa_anchor",
            "uk_stage_property_components",
            "uk_stage_nts_bus_travel_support",
            "uk_stage_nts_bus_travel_facts",
            "uk_stage_uc_deduction_attributes",
            "uk_stage_lcfs_consumption_support",
            "uk_stage_lcfs_consumption_energy_rake",
            "uk_stage_lcfs_consumption_bus_pricing",
            "uk_stage_lcfs_consumption_road_fuel_incidence",
            "uk_stage_lcfs_consumption_road_fuel_level",
            "uk_stage_lcfs_consumption_recomposed_totals",
            "uk_stage_lcfs_consumption_excise_quantities",
            "uk_stage_lcfs_consumption_gambling_participation",
            "uk_stage_lcfs_consumption_basis",
            "uk_stage_lcfs_consumption_decile_fit",
            "uk_stage_etb_vat_support",
            "uk_stage_etb_services_support",
            "uk_stage_etb_services_support_pricing",
            "uk_stage_frs_hmrc_spine_leaves_signal",
            "uk_stage_frs_annual_income_spells",
            "uk_stage_spi_support_channel_mass",
            "uk_stage_hmrc_spi_income_spine_identity",
            "uk_stage_hmrc_spi_income_spine_hourly_pay",
            "uk_stage_spi_benefit_coherence",
            "uk_stage_uc_take_up",
            "uk_stage_pension_credit_take_up",
            "uk_stage_child_benefit_take_up",
            "uk_stage_cgt_incidence_clone_mass",
            "uk_stage_high_value_home_support_mass",
            "uk_stage_cgt_support_split_mass",
            "uk_stage_spi_income_band_donors_support",
            "uk_stage_hmrc_cgt_gains_spine_summary",
            "uk_stage_cgt_residential_split_mass",
            "uk_stage_hmrc_cgt_asset_type_spine_summary",
            "uk_stage_cgt_incidence_anchor_composition",
            "uk_stage_salary_sacrifice_realization",
            "uk_stage_student_loans_realization",
            "uk_stage_age_tail_targets",
            "uk_stage_frs_relationships_composition",
            "uk_stage_area_home_values_ranking",
            # microcosm#931: the spine geography gates, then each household's
            # council-tax reductions within its bill once they are localised.
            "uk_atomic_area_mapping_integrity",
            "uk_spi_copy_area_mapping_integrity",
            "uk_high_value_copy_area_mapping_integrity",
            "uk_copy_area_agreement",
            "uk_council_tax_reduction_within_bill",
            "uk_stage_property_purchases_fit",
            "uk_stage_uc_legacy_closure_take_up_contract",
            "uk_stage_frs_person_draws_apprentices",
            "uk_stage_frs_take_up_signal",
            "uk_stage_frs_person_draws_take_up_signal",
            "uk_stage_property_purchases_take_up_signal",
            "uk_stage_childcare_copy_take_up_signal",
            "uk_stage_isa_subscriptions_invariants",
            "uk_stage_isa_subscriptions",
            "uk_stage_company_cars_invariants",
            "uk_stage_spi_employment_shell_fit",
            "uk_stage_aps_occupation_fit",
            "uk_release_input_coverage",
            "uk_degenerate_release_surface",
            "uk_zero_weight_strata",
            "uk_weight_ess",
            "uk_weight_ratio",
            "uk_weights_audit",
            "uk_nonnegative_columns",
            "uk_uc_capital_coherence",
            "uk_support",
            "uk_aggregate_admin",
            "uk_calibration_aggregate_admin",
            "uk_export_surface",
            "uk_take_up_signal",
            "uk_brma_enum_domain",
            "uk_local_authority_enum_domain",
            "uk_geography_ladder",
            "uk_ons_household_type_enum_domain",
            "uk_capital_gains_asset_type_enum_domain",
            "uk_council_tax_band_domain",
            "uk_uc_deduction_combination_enum_domain",
            "uk_student_loan_plan_enum_domain",
            "uk_soc2020_major_group_enum_domain",
            "uk_soc2020_sub_major_group_enum_domain",
            "uk_council_tax_band_domain_terminal",
            "uk_calibration_reference_coverage",
            "uk_target_surface",
            "uk_target_fit",
            "uk_universal_credit_coverage",
            "uk_cgt_projection_entrants",
            "uk_input_mass_parity",
            # 2.1 · 1: the household base's admission checks.
            "uk_household_base_spine_checks_passed",
            "uk_household_base_roster",
            "uk_household_base_national_shape",
            "uk_household_base_isa_income_contract",
            "uk_national_area_basis_exclusion_signed",
            # 2.1 · 2: a local-area release candidate's household base.
            "uk_local_household_base_release_candidate",
            # 2.1 · 4: the national build's feed pin.
            "uk_national_ledger_feed_pin",
            # 2.1 · 1: the certifier's own checks.
            "uk_national_household_base_geography",
            "uk_national_household_base_package",
            "uk_national_reform_validation_complete",
            "uk_national_no_clone_index",
            "uk_national_score_receipt",
            "uk_local_geography_ladder_post_calibration",
            "uk_local_area_support",
            "uk_local_target_fit",
            "uk_local_per_family_fit",
            "uk_local_weight_ratio",
            "uk_local_weight_ess",
            # microcosm#1240: the two report-only high-value homes gates.
            "uk_high_value_homes_benchmarks",
            "uk_high_value_homes_support",
            # The local-area release candidate's data checks, which the
            # candidate preflight decides on the finished build.
            "uk_local_doctrine",
            "uk_local_size_doctrine",
            "uk_local_measure_resolution",
            "uk_local_holdout_record",
            "uk_local_census_uprating",
            "uk_local_measure_exclusions_in_force",
            # 2.1 · 2: the candidate's household-base geography.
            "uk_local_household_base_geography",
            # 2.1 · 5: each release's comparison with its current build,
            # after 3.1 · 1's provenance entries.
            "uk_national_build_commit_on_main",
            "uk_national_reference_is_current_build",
            "uk_national_current_build_comparison",
            "uk_local_build_commit_on_main",
            "uk_local_current_build_comparison",
        ]
        # PR #870 review: the four local fit/weight gates are release-blocking
        # like the rest of the battery; the only diagnostic entries are the
        # microcosm#1240 high-value homes benchmarks and support reports,
        # the microcosm#1717 decile fit of the LCFS spending and the
        # microcosm#1521 take-up check of the two main-home purchase flags
        # (María's ruling of 2026-12-21).
        diagnostic: set[str] = {
            "uk_high_value_homes_benchmarks",
            "uk_high_value_homes_support",
            "uk_stage_lcfs_consumption_decile_fit",
            "uk_stage_property_purchases_take_up_signal",
        }
        assert {
            gate.id for gate in manifest.gates if gate.criticality == "diagnostic"
        } == diagnostic
        assert all(
            gate.criticality == "release_blocking"
            for gate in manifest.gates
            if gate.id not in diagnostic
        )

    def test_ledger_compile_parity_gates_pin_their_fixture_periods(
        self, manifest
    ) -> None:
        params = {gate.id: gate.parameters for gate in manifest.gates}

        # The comparison with the 2023 production surface is retired (María's
        # ruling of 2026-10-13): no build reads a 2023 target, and all but 11
        # of its 149 rows were signed differences.
        assert "uk_ledger_compile_parity_production_2023" not in params
        assert (
            params["uk_ledger_compile_parity_incumbent_2025"]["target_period"] == 2025
        )
        assert (
            params["uk_ledger_compile_parity_local_incumbent_2025"]["target_period"]
            == 2025
        )
        assert (
            params["uk_ledger_compile_parity_local_incumbent_2025"]["registry_artifact"]
            == "uk_ledger_compiled_local_registries"
        )
        assert (
            params["uk_target_surface_local_default_2025"]["expected"]
            == "local_default_surface"
        )
        assert (
            params["uk_target_surface_local_default_2025"]["registry_artifact"]
            == "uk_ledger_compiled_local_registries"
        )

    def test_strict_absent_evidence_entries_are_declared(self, manifest) -> None:
        # "An absent audit is not a passing audit" — the retired schema-3
        # path blocked every posture on a missing fit-weight audit, and the
        # battery keeps that strictness via the entry flag (#654, #691
        # review). Stage-health gates also block on absent receipts because
        # the spine build cannot silently skip a checkpoint's own evidence.
        flagged = [g.id for g in manifest.gates if g.evidence_absent_blocks]
        assert flagged == [
            "uk_stage_was_wealth_support",
            "uk_stage_was_wealth_coherence",
            "uk_stage_was_lisa_support",
            "uk_stage_was_lisa_anchor",
            "uk_stage_property_components",
            "uk_stage_nts_bus_travel_support",
            "uk_stage_nts_bus_travel_facts",
            "uk_stage_uc_deduction_attributes",
            "uk_stage_lcfs_consumption_support",
            "uk_stage_lcfs_consumption_energy_rake",
            "uk_stage_lcfs_consumption_bus_pricing",
            "uk_stage_lcfs_consumption_road_fuel_incidence",
            "uk_stage_lcfs_consumption_road_fuel_level",
            "uk_stage_lcfs_consumption_recomposed_totals",
            "uk_stage_lcfs_consumption_excise_quantities",
            "uk_stage_lcfs_consumption_gambling_participation",
            "uk_stage_lcfs_consumption_basis",
            "uk_stage_etb_vat_support",
            "uk_stage_etb_services_support",
            "uk_stage_etb_services_support_pricing",
            "uk_stage_frs_hmrc_spine_leaves_signal",
            "uk_stage_frs_annual_income_spells",
            "uk_stage_spi_support_channel_mass",
            "uk_stage_hmrc_spi_income_spine_identity",
            "uk_stage_hmrc_spi_income_spine_hourly_pay",
            "uk_stage_spi_benefit_coherence",
            "uk_stage_uc_take_up",
            "uk_stage_pension_credit_take_up",
            "uk_stage_child_benefit_take_up",
            "uk_stage_cgt_incidence_clone_mass",
            "uk_stage_high_value_home_support_mass",
            "uk_stage_cgt_support_split_mass",
            "uk_stage_spi_income_band_donors_support",
            "uk_stage_hmrc_cgt_gains_spine_summary",
            "uk_stage_cgt_residential_split_mass",
            "uk_stage_hmrc_cgt_asset_type_spine_summary",
            "uk_stage_cgt_incidence_anchor_composition",
            "uk_stage_salary_sacrifice_realization",
            "uk_stage_student_loans_realization",
            "uk_stage_age_tail_targets",
            "uk_stage_frs_relationships_composition",
            "uk_stage_area_home_values_ranking",
            "uk_atomic_area_mapping_integrity",
            "uk_spi_copy_area_mapping_integrity",
            "uk_high_value_copy_area_mapping_integrity",
            "uk_copy_area_agreement",
            "uk_council_tax_reduction_within_bill",
            "uk_stage_property_purchases_fit",
            "uk_stage_uc_legacy_closure_take_up_contract",
            "uk_stage_frs_person_draws_apprentices",
            "uk_stage_frs_take_up_signal",
            "uk_stage_frs_person_draws_take_up_signal",
            # uk_stage_property_purchases_take_up_signal is a diagnostic
            # (microcosm#1521), so an absent receipt does not block it.
            "uk_stage_childcare_copy_take_up_signal",
            "uk_stage_isa_subscriptions_invariants",
            "uk_stage_isa_subscriptions",
            "uk_stage_company_cars_invariants",
            "uk_stage_spi_employment_shell_fit",
            "uk_stage_aps_occupation_fit",
            "uk_weights_audit",
            # The #970 projection fence: a seam that cannot project cannot
            # certify the candidate's sub-exempt gainers.
            "uk_cgt_projection_entrants",
            # 2.1 · 1: a household base whose own check results are missing
            # is refused, whatever the build.
            "uk_household_base_spine_checks_passed",
            # 2.1 · 5: a build with no target row to compare with the
            # release's current build is not promoted; 3.1 · 1: nor one
            # whose provenance can't be read.
            "uk_national_build_commit_on_main",
            "uk_national_reference_is_current_build",
            "uk_national_current_build_comparison",
            "uk_local_build_commit_on_main",
            "uk_local_current_build_comparison",
        ]
        assert all(g.not_applicable is None for g in manifest.gates)

    def test_the_area_domains_are_checked_at_the_spines_transferred_boundary(
        self, manifest
    ) -> None:
        """spi_copy_areas, the last spine stage that writes brma and
        local_authority, gives the SPI copies and income band donors their own,
        so both domains are checked at the transferred boundary. The BRMA gate
        replaces the local battery's recheck of the dense line's own rewrite,
        which retired with it and is named in the gate's notes (microcosm#931)."""

        entries = {gate.id: gate for gate in manifest.gates}
        assert "uk_local_brma_enum_domain" not in entries
        for gate_id, column in (
            ("uk_brma_enum_domain", "brma"),
            ("uk_local_authority_enum_domain", "local_authority"),
        ):
            entry = entries[gate_id]
            assert entry.phase == "spine.transferred"
            assert entry.gate == "uk_enum_domain"
            assert entry.parameters == {"columns": (column,)}
            assert entry.criticality == "release_blocking"
        assert "uk_local_brma_enum_domain" in entries["uk_brma_enum_domain"].notes
        ladder = entries["uk_geography_ladder"]
        assert (ladder.gate, ladder.phase) == (
            "uk_spine_agreement",
            "spine.transferred",
        )
        assert ladder.population_fact_check is True

    def test_every_check_name_carries_the_country_prefix(self, manifest) -> None:
        """Each UK entry names a UK check, ``uk_<name>``, and says which
        receipt check or coverage mode it runs by that name alone, never by a
        ``check`` parameter."""

        by_id = {gate.id: gate.gate for gate in manifest.gates}
        assert all(name.startswith("uk_") for name in by_id.values())
        assert by_id["uk_release_input_coverage"] == "uk_release_input_coverage"
        assert (
            by_id["uk_release_input_coverage_manifest_current"]
            == "uk_release_input_coverage_manifest_current"
        )
        assert by_id["uk_stage_uc_take_up"] == "uk_stage_uc_take_up"
        assert not any("check" in gate.parameters for gate in manifest.gates)

    def test_thresholds_match_the_schema4_manifest(self, manifest) -> None:
        params = {gate.id: gate.parameters for gate in manifest.gates}
        assert params["uk_weight_ess"]["minimum_ess_fraction"] == 0.01
        assert (
            params["uk_weight_ratio"]["maximum_max_to_median_ratio"]
            == 1_151.2542195939373
        )
        # The a6299504 -> eeb6093e pair's exact maximum (microcosm#1095).
        assert (
            params["uk_input_mass_parity"]["relative_tolerance"] == 5.9984285545209834
        )
        assert params["uk_input_mass_parity"]["minimum_reference_total"] == 0.0
        assert (
            params["uk_target_fit"]["max_abs_relative_error"]
            == terminal_gates.UK_MAX_TARGET_ABS_RELATIVE_ERROR
        )
        assert params["uk_support"]["support_bounds_resources"] == (
            "was_wealth_support_bounds.json",
            "lcfs_consumption_support_bounds.json",
            "etb_vat_support_bounds.json",
            "etb_services_support_bounds.json",
            "uc_deduction_support_bounds.json",
            "nts_bus_travel_support_bounds.json",
            "was_lisa_support_bounds.json",
            "price_paid_property_support_bounds.json",
        )
        aggregate = params["uk_aggregate_admin"]
        assert aggregate["default_rtol"] == 0.15
        assert [anchor["name"] for anchor in aggregate["anchors"]] == [
            "nhs_spending_total",
        ]
        energy_rake = params["uk_stage_lcfs_consumption_energy_rake"]
        checks = {gate.id: gate.gate for gate in manifest.gates}
        assert checks["uk_stage_lcfs_consumption_energy_rake"] == (
            "uk_stage_energy_rake"
        )
        assert list(energy_rake["margins"]) == [
            "income",
            "tenure",
            "accommodation",
            "region",
        ]
        # María's ruling of 2026-12-07 (microcosm#1815); 3.5 % since 2026-10-12.
        assert energy_rake["maximum_relative_deviation"] == 0.045
        assert energy_rake["convergence_window_sweeps"] == 10
        assert energy_rake["maximum_residual_change_over_window"] == 0.001

    def test_zero_weight_declarations_match_the_reviewed_strata(self, manifest) -> None:
        params = {gate.id: gate.parameters for gate in manifest.gates}
        declared = params["uk_zero_weight_strata"]["declarations"]
        strata = terminal_gates.UK_DEFAULT_ZERO_WEIGHT_STRATA
        assert len(declared) == len(strata)
        for entry, stratum in zip(declared, strata, strict=True):
            assert entry["name"] == stratum.name
            assert dict(entry["selector"]) == stratum.selector
            assert entry["maximum_zero_weight_rows"] == (
                stratum.maximum_zero_weight_rows
            )
            assert entry["reason"] == stratum.reason

    def test_export_surface_registers_match_the_reviewed_constants(
        self, manifest
    ) -> None:
        params = {gate.id: gate.parameters for gate in manifest.gates}
        export = params["uk_export_surface"]
        assert (
            export["allowed_extra_columns"]
            == terminal_gates.UK_ALLOWED_EXTRA_EXPORT_COLUMNS
        )
        assert (
            dict(export["reviewed_exclusions"])
            == terminal_gates.UK_REVIEWED_EXPORT_EXCLUSIONS
        )

    def test_input_mass_reference_is_a_declared_pinned_input(self, manifest) -> None:
        # The microcosm#327 rule: a parity gate's reference and exclusion
        # register are declared per-country inputs, never implicit code.
        params = {gate.id: gate.parameters for gate in manifest.gates}
        input_mass = params["uk_input_mass_parity"]
        assert input_mass["reference"] in input_mass["reference_registry"]
        expected_registry = {
            name: descriptor.spec_payload()
            for name, descriptor in (
                weighted_integrity.UK_INPUT_MASS_REFERENCE_REGISTRY.items()
            )
        }
        assert input_mass["reference_registry"] == expected_registry
        assert (
            input_mass["reviewed_exclusions_resource"]
            == weighted_integrity.UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
        )
        degenerate = params["uk_degenerate_release_surface"]
        assert (
            degenerate["reviewed_exclusions_resource"]
            == weighted_integrity.UK_DEGENERATE_EXCLUSION_REGISTER_RESOURCE
        )


_SIZE_REASON = "Decided by the count of households in the smallest state."


class TestSizeDependentEntries:
    """An entry declares whether its check's result depends on the number of
    households (``size_dependent``), so a reduced build can record its
    measured failure instead of stopping (tracker task 1.1 · 1)."""

    @staticmethod
    def _load_entry(tmp_path, size_dependent, **entry_keys) -> GateSelectionSpec:
        files = _minimal_package()
        entry = files["checks.json"]["checks"][0]
        entry["size_dependent"] = size_dependent
        entry.update(entry_keys)
        (loaded,) = load_country_spec(_write_package(tmp_path, files)).gates.gates
        return loaded

    @pytest.mark.parametrize("classification", ["size_dependent", "unclear"])
    def test_an_entry_declares_its_class_and_reason(
        self, tmp_path, classification
    ) -> None:
        declared = {"classification": classification, "reason": _SIZE_REASON}

        entry = self._load_entry(tmp_path, declared)

        assert entry.size_dependent == SizeDependence(
            classification=classification, reason=_SIZE_REASON
        )
        assert entry.size_dependent.to_payload() == declared

    def test_an_entry_without_the_key_declares_none(self, tmp_path) -> None:
        (entry,) = load_country_spec(
            _write_package(tmp_path, _minimal_package())
        ).gates.gates

        assert entry.size_dependent is None

    @pytest.mark.parametrize(
        ("size_dependent", "message"),
        [
            pytest.param("size_dependent", "must be a JSON object", id="a_string"),
            pytest.param(True, "must be a JSON object", id="a_boolean"),
            pytest.param(None, "must be a JSON object", id="null"),
            pytest.param(
                ["size_dependent", _SIZE_REASON], "must be a JSON object", id="a_list"
            ),
            pytest.param(
                {"classification": "size_dependent"},
                r"missing \['reason'\]",
                id="no_reason",
            ),
            pytest.param(
                {"reason": _SIZE_REASON}, r"missing \['classification'\]", id="no_class"
            ),
            pytest.param(
                {
                    "classification": "size_dependent",
                    "reason": _SIZE_REASON,
                    "checks": ["small_states"],
                },
                r"unknown \['checks'\]",
                id="an_unknown_key",
            ),
            pytest.param(
                {"classification": "sample_only", "reason": _SIZE_REASON},
                "classification must be one of",
                id="another_class",
            ),
            pytest.param(
                {"classification": "size_dependent", "reason": "  "},
                "reason must be a non-empty string",
                id="a_blank_reason",
            ),
            pytest.param(
                {"classification": "size_dependent", "reason": 3},
                "reason must be a non-empty string",
                id="a_reason_that_is_not_text",
            ),
        ],
    )
    def test_any_other_form_is_refused(self, tmp_path, size_dependent, message) -> None:
        with pytest.raises(ValueError, match=f"gate 'fit': size_dependent.*{message}"):
            self._load_entry(tmp_path, size_dependent)

    def test_an_entry_declared_not_applicable_cannot_declare_it(self, tmp_path) -> None:
        with pytest.raises(
            ValueError, match="size_dependent and not_applicable are mutually exclusive"
        ):
            self._load_entry(
                tmp_path,
                {"classification": "unclear", "reason": _SIZE_REASON},
                not_applicable="reviewed: no surface yet",
            )

    def test_the_dataclasses_refuse_the_same_forms(self) -> None:
        with pytest.raises(ValueError, match="classification must be one of"):
            SizeDependence(classification="sample_only", reason=_SIZE_REASON)
        with pytest.raises(ValueError, match="reason must be a non-empty string"):
            SizeDependence(classification="unclear", reason="")
        with pytest.raises(
            TypeError, match="size_dependent must be a SizeDependence or None"
        ):
            GateSelectionSpec(
                id="fit",
                gate="per_family_fit",
                phase="build.end",
                criticality="release_blocking",
                size_dependent={"classification": "unclear", "reason": _SIZE_REASON},
            )
        with pytest.raises(ValueError, match="not_applicable excludes"):
            GateSelectionSpec(
                id="fit",
                gate="per_family_fit",
                phase="build.end",
                criticality="release_blocking",
                not_applicable="reviewed: no surface yet",
                size_dependent=SizeDependence(
                    classification="unclear", reason=_SIZE_REASON
                ),
            )


class TestRefusals:
    def test_undeclared_file_on_disk_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        package_dir = _write_package(tmp_path, files)
        (package_dir / "stray.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="stray.json"):
            load_country_spec(package_dir)

    def test_missing_declared_resource_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"] = ["checks.json", "absent.json"]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(FileNotFoundError, match="absent.json"):
            load_country_spec(package_dir)

    def test_country_mismatch_in_a_resource_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["country"] = "yy"
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="declares country 'yy'"):
            load_country_spec(package_dir)

    def test_non_bool_evidence_absent_blocks_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["checks"][0]["evidence_absent_blocks"] = "yes"
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="evidence_absent_blocks must be"):
            load_country_spec(package_dir)

    def test_evidence_absent_blocks_on_an_excused_entry_is_refused(
        self, tmp_path
    ) -> None:
        files = _minimal_package()
        entry = files["checks.json"]["checks"][0]
        entry.pop("parameters", None)
        entry["not_applicable"] = "reviewed: no surface yet"
        entry["evidence_absent_blocks"] = True
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="mutually exclusive"):
            load_country_spec(package_dir)

    def test_all_diagnostic_gates_are_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["checks"][0]["criticality"] = "diagnostic"
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="release_blocking"):
            load_country_spec(package_dir)

    def test_check_without_a_stage_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        del files["checks.json"]["checks"][0]["stage"]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="stage must be a non-empty string"):
            load_country_spec(package_dir)

    def test_a_stage_name_without_its_part_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["checks"][0]["stage"] = "someday"
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="stage name 'someday' must be part.step"):
            load_country_spec(package_dir)

    def test_missing_stage_order_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        del files["checks.json"]["stages"]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="stages must be a non-empty list"):
            load_country_spec(package_dir)

    def test_check_stage_outside_the_declared_order_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["checks"][0]["stage"] = "build.preflight"
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="not in the declared stages"):
            load_country_spec(package_dir)

    def test_duplicate_stages_are_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["stages"] = [{"name": "build.end"}, {"name": "build.end"}]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="duplicate stage"):
            load_country_spec(package_dir)

    def test_a_stage_declares_its_group(self, tmp_path) -> None:
        """A stage is in the build group unless it declares ``promotion``;
        the manifest lists its promotion stages in declared order."""
        files = _minimal_package()
        files["checks.json"]["stages"] = [
            {"name": "build.end"},
            {"name": "build_promotion.current_build", "group": "promotion"},
            {"name": "later.end", "group": "build"},
        ]
        package_dir = _write_package(tmp_path, files)
        gates = load_country_spec(package_dir).gates
        assert gates.phases == (
            "build.end",
            "build_promotion.current_build",
            "later.end",
        )
        assert gates.promotion_phases == ("build_promotion.current_build",)
        assert gates.group_of("build.end") == "build"
        assert gates.group_of("build_promotion.current_build") == "promotion"
        assert gates.group_of("later.end") == "build"

    def test_a_stage_group_outside_build_and_promotion_is_refused(
        self, tmp_path
    ) -> None:
        files = _minimal_package()
        files["checks.json"]["stages"] = [{"name": "build.end", "group": "release"}]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="group must be 'build' or 'promotion'"):
            load_country_spec(package_dir)

    def test_a_stage_key_other_than_name_and_group_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["stages"] = [{"name": "build.end", "mode": "report"}]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="a name and, optionally, a group"):
            load_country_spec(package_dir)

    def test_a_part_whose_stages_are_in_two_groups_is_refused(self, tmp_path) -> None:
        """A promotion stage is in a part of its own: a part's stages share
        one group, because the part's run closes every stage it holds."""
        files = _minimal_package()
        files["checks.json"]["stages"] = [
            {"name": "build.end"},
            {"name": "build.current_build", "group": "promotion"},
        ]
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="part 'build' has stages in both"):
            load_country_spec(package_dir)

    def test_unknown_gate_entry_key_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["checks"][0]["paramters"] = {"within": 0.1}
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(
            ValueError,
            match=r"checks.json entry 'fit' has unknown keys \['paramters'\]",
        ):
            load_country_spec(package_dir)

    def test_not_applicable_with_parameters_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["checks"][0]["not_applicable"] = "no surface yet"
        files["checks.json"]["checks"][0]["parameters"] = {"within": 0.1}
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="mutually exclusive"):
            load_country_spec(package_dir)

    def test_empty_not_applicable_reason_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["checks.json"]["checks"][0]["not_applicable"] = "  "
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(
            ValueError, match="not_applicable must be a non-empty string"
        ):
            load_country_spec(package_dir)

    def test_target_reference_carrying_a_value_is_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].append("target_references.json")
        files["target_references.json"] = {
            "country": "xx",
            "target_references": [
                {
                    "name": "smuggled",
                    "ledger_selector": {"source_name": "somewhere"},
                    "entity": "person",
                    "measure": "people",
                    "value": 123.0,
                }
            ],
        }
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="values live in Ledger"):
            load_country_spec(package_dir)

    def test_target_reference_carrying_a_nested_value_is_refused(
        self, tmp_path
    ) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].append("target_references.json")
        files["target_references.json"] = {
            "country": "xx",
            "target_references": [
                {
                    "name": "smuggled_nested",
                    "ledger_selector": {"source_name": "somewhere", "value": 123.0},
                    "entity": "person",
                    "measure": "people",
                }
            ],
        }
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="values live in Ledger"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_loads_as_value_free_policy(self, tmp_path) -> None:
        files = _package_with_schema2_targets()
        package_dir = _write_package(tmp_path, files)

        spec = load_country_spec(package_dir)

        assert spec.target_profile["schema_version"] == 2
        assert (
            spec.target_profile["criticality_tiers"]["demography_release"][
                "relative_tolerance"
            ]
            == 0.02
        )
        assert spec.target_references[0].period_match_policy == "exact"

    @pytest.mark.parametrize("schema_version", [True, 1.0])
    def test_target_profile_refuses_non_integer_schema_version(
        self, tmp_path, schema_version
    ) -> None:
        files = _package_with_schema2_targets()
        files["target_references.json"]["target_profile"]["schema_version"] = (
            schema_version
        )
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="schema_version must be an integer"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_refuses_invalid_tolerance(self, tmp_path) -> None:
        files = _package_with_schema2_targets()
        files["target_references.json"]["target_profile"]["criticality_tiers"][
            "demography_release"
        ]["relative_tolerance"] = 0.0
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="finite number in \\(0, 1\\]"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_refuses_unknown_reference_tier(
        self, tmp_path
    ) -> None:
        files = _package_with_schema2_targets()
        files["target_references.json"]["target_references"][0]["metadata"][
            "criticality_tier"
        ] = "undeclared"
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="unknown criticality_tier"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_refuses_income_offset_drift(self, tmp_path) -> None:
        files = _package_with_schema2_targets()
        basis = files["target_references.json"]["target_profile"]["basis_periods"][
            "population_2023"
        ]
        basis["survey_year"] = 2023
        basis["income_reference_offset_years"] = -1
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="does not equal survey_year"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_refuses_reference_period_drift(
        self, tmp_path
    ) -> None:
        files = _package_with_schema2_targets()
        files["target_references.json"]["target_references"][0]["period"] = 2022
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="does not match basis period"):
            load_country_spec(package_dir)

    @pytest.mark.parametrize(
        ("reference_period", "basis_period"),
        [
            ("academic_year_2023_24", "ay2023_24"),
            ("ay_2023_24", "academic-year-2023-2024"),
            ("academic_year_1999_00", "ay1999_2000"),
        ],
    )
    def test_schema2_target_profile_uses_shared_academic_period_semantics(
        self, tmp_path, reference_period, basis_period
    ) -> None:
        files = _package_with_schema2_targets()
        reference = files["target_references.json"]["target_references"][0]
        reference["period"] = reference_period
        reference["ledger_selector"]["period_type"] = "academic_year"
        basis = files["target_references.json"]["target_profile"]["basis_periods"][
            "population_2023"
        ]
        basis["period"] = basis_period
        basis["fact_period_type"] = "academic_year"
        package_dir = _write_package(tmp_path, files)

        spec = load_country_spec(package_dir)

        assert spec.target_references[0].period == reference_period

    @pytest.mark.parametrize(
        ("reference_period", "basis_period"),
        [
            ("academic_year_2023_24", "ay2023_25"),
            ("academic_year_2023_24", "ay2023_04"),
            ("academic_year_2023_24", "ay2023"),
            ("academic_year_2023_25", "academic_year_2023_25"),
        ],
    )
    def test_schema2_target_profile_preserves_academic_period_range_end(
        self, tmp_path, reference_period, basis_period
    ) -> None:
        files = _package_with_schema2_targets()
        reference = files["target_references.json"]["target_references"][0]
        reference["period"] = reference_period
        reference["ledger_selector"]["period_type"] = "academic_year"
        basis = files["target_references.json"]["target_profile"]["basis_periods"][
            "population_2023"
        ]
        basis["period"] = basis_period
        basis["fact_period_type"] = "academic_year"
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="does not match basis period"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_refuses_typed_period_kind_drift(
        self, tmp_path
    ) -> None:
        files = _package_with_schema2_targets()
        files["target_references.json"]["target_references"][0]["period"] = "ay2023_24"
        basis = files["target_references.json"]["target_profile"]["basis_periods"][
            "population_2023"
        ]
        basis["period"] = "academic_year_2023_24"
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="implies period type 'academic_year'"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_refuses_fact_period_type_drift(
        self, tmp_path
    ) -> None:
        files = _package_with_schema2_targets()
        files["target_references.json"]["target_references"][0]["ledger_selector"][
            "period_type"
        ] = "tax_year"
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="fact_period_type"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_requires_explicit_projection_policy(
        self, tmp_path
    ) -> None:
        files = _package_with_schema2_targets()
        files["target_references.json"]["target_references"][0]["assertion_policy"] = (
            "observed_only"
        )
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="allow_source_projection"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_requires_subnational_vintage_binding(
        self, tmp_path
    ) -> None:
        files = _package_with_schema2_targets()
        reference = files["target_references.json"]["target_references"][0]
        reference["ledger_selector"]["geography_level"] = "nuts1"
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="same non-empty geography_vintage"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_refuses_subnational_vintage_drift(
        self, tmp_path
    ) -> None:
        files = _package_with_schema2_targets()
        reference = files["target_references.json"]["target_references"][0]
        reference["ledger_selector"].update(
            {"geography_level": "nuts1", "geography_vintage": "NUTS_2024"}
        )
        reference["metadata"]["geography_vintage"] = "NUTS_2021"
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="same non-empty geography_vintage"):
            load_country_spec(package_dir)

    def test_schema2_target_profile_requires_every_calibration_family(
        self, tmp_path
    ) -> None:
        files = _package_with_schema2_targets()
        files["target_references.json"]["target_profile"]["required_families"].append(
            "income_tax"
        )
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="no calibration reference"):
            load_country_spec(package_dir)

    def test_sum_target_reference_roundtrips(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].append("target_references.json")
        files["target_references.json"] = {
            "country": "xx",
            "target_references": [
                {
                    "name": "summed",
                    "ledger_selector": {"source_name": "somewhere"},
                    "value_operation": "sum",
                    "entity": "person",
                    "measure": "people",
                }
            ],
        }
        package_dir = _write_package(tmp_path, files)

        spec = load_country_spec(package_dir)

        assert spec.target_references[0].value_operation == "sum"

    def test_local_target_reference_roundtrips_with_crosswalk_roster(
        self, tmp_path
    ) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].extend(
            ["local_area_crosswalk.json", "local_target_references.json"]
        )
        files["local_area_crosswalk.json"] = {
            "country": "xx",
            "levels": {
                "constituency": {
                    "expected_vintage": "test_vintage",
                    "area_ids": ["A1"],
                }
            },
        }
        files["local_target_references.json"] = {
            "country": "xx",
            "target_references": [
                {
                    "name": "ons.age.0_10@A1",
                    "ledger_selector": {
                        "source_name": "ons",
                        "source_measure_id": "population",
                        "geography_level": "constituency",
                        "geography_id": "A1",
                    },
                    "value_operation": "sum",
                    "entity": "person",
                    "measure": "age/0_10",
                    "metadata": {"contract_target_id": "ons.age.0_10"},
                }
            ],
        }
        package_dir = _write_package(tmp_path, files)

        spec = load_country_spec(package_dir)

        assert spec.target_references == ()
        assert len(spec.local_target_references) == 1
        assert spec.local_target_references[0].name == "ons.age.0_10@A1"

    def test_local_target_reference_refuses_unknown_roster_area(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].extend(
            ["local_area_crosswalk.json", "local_target_references.json"]
        )
        files["local_area_crosswalk.json"] = {
            "country": "xx",
            "levels": {
                "constituency": {
                    "expected_vintage": "test_vintage",
                    "area_ids": ["A1"],
                }
            },
        }
        files["local_target_references.json"] = {
            "country": "xx",
            "target_references": [
                {
                    "name": "ons.age.0_10@A2",
                    "ledger_selector": {
                        "source_name": "ons",
                        "source_measure_id": "population",
                        "geography_level": "constituency",
                        "geography_id": "A2",
                    },
                    "entity": "person",
                    "measure": "age/0_10",
                    "metadata": {"contract_target_id": "ons.age.0_10"},
                }
            ],
        }
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="test_vintage"):
            load_country_spec(package_dir)

    def test_local_target_reference_refuses_unpinned_name(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].extend(
            ["local_area_crosswalk.json", "local_target_references.json"]
        )
        files["local_area_crosswalk.json"] = {
            "country": "xx",
            "levels": {
                "constituency": {
                    "expected_vintage": "test_vintage",
                    "area_ids": ["A1"],
                }
            },
        }
        files["local_target_references.json"] = {
            "country": "xx",
            "target_references": [
                {
                    "name": "ons.age.0_10",
                    "ledger_selector": {
                        "source_name": "ons",
                        "source_measure_id": "population",
                        "geography_level": "constituency",
                        "geography_id": "A1",
                    },
                    "entity": "person",
                    "measure": "age/0_10",
                    "metadata": {"contract_target_id": "ons.age.0_10"},
                }
            ],
        }
        package_dir = _write_package(tmp_path, files)

        with pytest.raises(ValueError, match="target_id@geography_id"):
            load_country_spec(package_dir)

    def test_restricted_licence_requires_a_private_repo(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].append("release_contract.json")
        files["release_contract.json"] = {
            "version": 1,
            "country": "xx",
            "policy": "test",
            "builder": "microcosm-xx",
            "hf": {
                "artifact_repo": "policyengine/populace-xx",
                "private": False,
                "staging_repo": "policyengine/populace-xx-staging",
            },
            "dataset_filename_template": "microcosm_xx_{year}.h5",
            "required_release_files": ["release_manifest.json"],
            "boundary": {"private": ["microcosm_xx_{year}.h5"], "public": []},
            "licence": {"name": "restricted survey", "restricted": True},
        }
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="requires a private artifact repo"):
            load_country_spec(package_dir)

    def test_ordinal_version_tokens_are_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].append("release_contract.json")
        files["release_contract.json"] = {
            "version": 1,
            "country": "xx",
            "policy": "test",
            "builder": "microcosm-xx-v2",
            "hf": {
                "artifact_repo": "policyengine/populace-xx-private",
                "private": True,
                "staging_repo": "policyengine/populace-xx-staging",
            },
            "dataset_filename_template": "microcosm_xx_{year}.h5",
            "required_release_files": ["release_manifest.json"],
            "boundary": {"private": ["microcosm_xx_{year}.h5"], "public": []},
            "licence": {"name": "restricted survey", "restricted": True},
        }
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="ordinal version token"):
            load_country_spec(package_dir)

    def test_embedded_ordinal_version_tokens_are_refused(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].append("release_contract.json")
        files["release_contract.json"] = {
            "version": 1,
            "country": "xx",
            "policy": "test",
            "builder": "microcosm_xx_v2_staging",
            "hf": {
                "artifact_repo": "policyengine/populace-xx-private",
                "private": True,
                "staging_repo": "policyengine/populace-xx-staging",
            },
            "dataset_filename_template": "microcosm_xx_{year}.h5",
            "required_release_files": ["release_manifest.json"],
            "boundary": {"private": ["microcosm_xx_{year}.h5"], "public": []},
            "licence": {"name": "restricted survey", "restricted": True},
        }
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="ordinal version token"):
            load_country_spec(package_dir)

    def test_version_like_substrings_without_ordinal_tokens_load(
        self, tmp_path
    ) -> None:
        # "sha-v2x" is not an ordinal token: the digits run into a letter.
        files = _minimal_package()
        files["country_package.json"]["resources"].append("release_contract.json")
        files["release_contract.json"] = {
            "version": 1,
            "country": "xx",
            "policy": "test",
            "builder": "microcosm-xx-sha-v2x",
            "hf": {
                "artifact_repo": "policyengine/populace-xx-private",
                "private": True,
                "staging_repo": "policyengine/populace-xx-staging",
            },
            "dataset_filename_template": "microcosm_xx_{year}.h5",
            "required_release_files": ["release_manifest.json"],
            "boundary": {"private": ["microcosm_xx_{year}.h5"], "public": []},
            "licence": {"name": "restricted survey", "restricted": True},
        }
        package_dir = _write_package(tmp_path, files)
        spec = load_country_spec(package_dir)
        assert spec.release_contract is not None

    def test_geography_vintage_policy_must_be_error(self, tmp_path) -> None:
        files = _minimal_package()
        files["country_package.json"]["resources"].append("geography_spine.json")
        files["geography_spine.json"] = {
            "version": 1,
            "country": "xx",
            "policy": "test",
            "geography_spine": {
                "stage": "clone_assign",
                "method": "clone_assign_uniform",
                "geography_level": "area",
                "code_system": "xx_codes",
                "code_column": "area_code",
                "vintage": "2025",
                "vintage_policy": "warn",
                "clones_per_record": 2,
                "collision_avoidance": True,
                "constrain_to_column": "",
                "assignment_source": {
                    "survey": "Test census",
                    "source": "https://example.test/census",
                },
            },
        }
        package_dir = _write_package(tmp_path, files)
        with pytest.raises(ValueError, match="vintage_policy"):
            load_country_spec(package_dir)


@pytest.mark.parametrize(
    ("period_type", "invalid_period"),
    [
        ("academic_year", "2023_25"),
        ("academic_year", "2023_2025"),
        ("academic_year", "2023_04"),
        ("tax_year", "2023_25"),
        ("calendar_year", "2023_2025"),
        ("fiscal_year", "2023_00"),
        ("month", "2023_00"),
        ("month", "2023_13"),
        ("month", "2023_24"),
        ("month", "2023_2024"),
        ("month", "2023"),
    ],
)
def test_schema2_period_contract_refuses_equal_malformed_untyped_labels(
    tmp_path, period_type, invalid_period
) -> None:
    files = _package_with_schema2_targets()
    reference = files["target_references.json"]["target_references"][0]
    reference["period"] = invalid_period
    reference["ledger_selector"]["period_type"] = period_type
    basis = files["target_references.json"]["target_profile"]["basis_periods"][
        "population_2023"
    ]
    basis["period"] = invalid_period
    basis["fact_period_type"] = period_type
    package_dir = _write_package(tmp_path, files)

    with pytest.raises(ValueError, match="does not match basis period"):
        load_country_spec(package_dir)


@pytest.mark.parametrize(
    ("period_type", "reference_period", "basis_period"),
    [
        ("tax_year", 2023, "ty2023"),
        ("calendar_year", "2023", "calendar_year_2023"),
        ("fiscal_year", "2023_24", "fy2023_2024"),
        ("academic_year", "2003_04", "ay2003_04"),
        ("academic_year", "1999_00", "academic_year_1999_2000"),
        ("academic_year", 2023, "ay2023"),
        ("month", "2003_04", "month_2003_04"),
        ("month", "2023_1", "month_2023_01"),
        ("academic_year", "publisher_revision_a", "publisher_revision_a"),
        ("reporting_window", "publisher_release_a", "publisher_release_a"),
    ],
)
def test_schema2_period_contract_preserves_valid_aliases_and_opaque_labels(
    tmp_path, period_type, reference_period, basis_period
) -> None:
    files = _package_with_schema2_targets()
    reference = files["target_references.json"]["target_references"][0]
    reference["period"] = reference_period
    reference["ledger_selector"]["period_type"] = period_type
    basis = files["target_references.json"]["target_profile"]["basis_periods"][
        "population_2023"
    ]
    basis["period"] = basis_period
    basis["fact_period_type"] = period_type
    package_dir = _write_package(tmp_path, files)

    loaded = load_country_spec(package_dir)

    assert loaded.target_references[0].period == reference_period


@pytest.mark.parametrize(
    "identifier_field", ["ledger_fact_key", "ledger_source_record_id"]
)
@pytest.mark.parametrize("fact_vintage", ["nis_2025", "nis_2024", None])
def test_schema2_be_geography_vintage_contract_survives_identifier_resolution(
    tmp_path, identifier_field, fact_vintage
) -> None:
    package_dir = _be_package_with_schema2_profile(tmp_path / "be")
    target_path = package_dir / "target_references.json"
    payload = json.loads(target_path.read_text(encoding="utf-8"))
    raw_reference = next(
        row
        for row in payload["target_references"]
        if row["name"] == "statbel_fiscal_income_by_commune"
    )
    raw_reference["metadata"]["activation_status"] = "active"
    raw_reference["ledger_selector"]["geography_id"] = "21004"
    fact_key = "ledger.aggregate_fact.v2:synthetic-be-commune"
    record_id = "statbel_fiscal_income.synthetic-commune"
    raw_reference[identifier_field] = (
        fact_key if identifier_field == "ledger_fact_key" else record_id
    )
    target_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_country_spec(package_dir)
    reference = next(
        row
        for row in loaded.target_references
        if row.name == "statbel_fiscal_income_by_commune"
    )
    fact = {
        "aggregate_fact_key": fact_key,
        "label": "Taxable income in Brussels",
        "lineage": {"source_record_id": record_id},
        "value": 10.0,  # Synthetic resolver probe, not a Belgian source value.
        "period": {"type": "tax_year", "value": 2022},
        "geography": {
            "level": "commune",
            "id": "21004",
            "name": "Brussels",
        },
        "entity": {"name": "household"},
        "observed_measure": {
            "source_name": "statbel_fiscal_income",
            "source_measure_id": "taxable_income",
            "unit": "eur",
        },
        "aggregation": {"method": "sum"},
    }
    if fact_vintage is not None:
        fact["geography"]["vintage"] = fact_vintage

    if fact_vintage != "nis_2025":
        with pytest.raises(ValueError, match="vintage"):
            compile_ledger_target_references([fact], [reference], country="be")
    else:
        (spec,) = compile_ledger_target_references(
            [fact], [reference], country="be"
        ).specs
        assert spec.metadata["ledger_geography_vintage"] == "nis_2025"
        assert spec.value == 10.0


def _package_with_catalog_unit(tmp_path: Path, country: str, unit: str) -> Path:
    """Copy a typed package and give its first count column another unit."""
    package_dir = tmp_path / country
    shutil.copytree(COUNTRY_PACKAGE_ROOT / country, package_dir)
    catalog_path = package_dir / "spec/catalogs.yaml"
    authored = catalog_path.read_text(encoding="utf-8")
    assert "unit: count" in authored
    catalog_path.write_text(
        authored.replace("unit: count", f"unit: {unit}", 1), encoding="utf-8"
    )
    return package_dir


@pytest.mark.parametrize(("country", "unit"), [("be", "eur"), ("nz", "nzd")])
def test_catalog_carries_a_country_currency_into_the_compiled_inventory(
    tmp_path, country, unit
) -> None:
    def units(spec) -> dict[str, str]:
        return {
            row["key"]: row["unit"]
            for row in compile_spec(spec).to_wire()["typed_inventory"]["columns"]
        }

    shipped = units(packaged_bundle(country))
    changed = units(load_bundle(_package_with_catalog_unit(tmp_path, country, unit)))
    # The helper edits the first authored count column; bind the compiled
    # change to that source key, so a wrong-row edit cannot pass.
    authored = yaml.safe_load(
        (COUNTRY_PACKAGE_ROOT / country / "spec/catalogs.yaml").read_text(
            encoding="utf-8"
        )
    )["columns"]
    edited = next(row["key"] for row in authored if row["contract"]["unit"] == "count")

    # Belgium ships euro money columns (B3); New Zealand ships none yet.
    assert list(shipped.values()).count(unit) == {"be": 2, "nz": 0}[country]
    assert [key for key in shipped if shipped[key] != changed[key]] == [edited]
    assert (shipped[edited], changed[edited]) == ("count", unit)
    assert list(changed.values()).count(unit) == list(shipped.values()).count(unit) + 1


@pytest.mark.parametrize("unit", ["EUR", "NZD", "euro", "eur_cents"])
def test_catalog_refuses_a_currency_spelling_outside_the_closed_list(
    tmp_path, unit
) -> None:
    with pytest.raises(SpecValidationError, match="/contract/unit"):
        load_bundle(_package_with_catalog_unit(tmp_path, "be", unit))
