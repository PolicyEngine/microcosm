"""Tests split from packages/microcosm-build/tests/test_spec_engine_country_bundles.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.packaged_bundles import packaged_bundle
from test_support.microcosm_build.spec_engine_country_bundles import *
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


@pytest.mark.parametrize(
    ("country", "expected_period", "expected_columns", "expected_entities"),
    [
        (
            "am",
            2024,
            {
                "household.household_id",
                "person.age",
                "person.marz_code",
                "person.person_id",
                "person.sex",
            },
            {"household", "person"},
        ),
        (
            "ca",
            2022,
            {
                "household.household_id",
                "household.household_weight",
                "household.province_code",
                "person.age",
                "person.donor_country_code",
                "person.person_household_id",
                "person.person_id",
                "person.province_code",
                "person.sex",
                "person.support_stratum",
            },
            {"household", "person"},
        ),
        (
            "be",
            2025,
            {
                "household.commune_nis",
                "household.community_code",
                "household.household_id",
                "household.household_weight",
                "household.province_nis",
                "household.region_nuts1",
                "person.age",
                "person.commune_nis",
                "person.community_code",
                "person.donor_country_code",
                "person.employment_income",
                "person.nonfarm_self_employment_income",
                "person.person_household_id",
                "person.person_id",
                "person.province_nis",
                "person.region_nuts1",
                "person.sex",
                "person.support_stratum",
            },
            {"household", "person"},
        ),
        (
            "nz",
            2026,
            {
                "family.family_household_id",
                "family.family_id",
                "household.household_id",
                "household.household_weight",
                "person.age",
                "person.donor_country_code",
                "person.person_family_id",
                "person.person_household_id",
                "person.person_id",
                "person.region_code",
                "person.sex",
                "person.support_stratum",
            },
            {"family", "household", "person"},
        ),
        (
            "uk",
            2025,
            {
                "benunit.benunit_id",
                "household.household_id",
                "household.region",
                "person.person_id",
            },
            {"benunit", "household", "person"},
        ),
    ],
)
def test_country_bundle_loads_once_and_compiles_through_the_shared_core(
    country: str,
    expected_period: int,
    expected_columns: set[str],
    expected_entities: set[str],
) -> None:
    direct = load_bundle(country)
    country_spec = load_country_spec(country)

    assert country_spec.resolved_spec is not None
    assert country_spec.resolved_spec.spec_sha256 == direct.spec_sha256

    compiled = compile_spec(direct)
    # The UK also declares its target sets as a typed resource (microcosm#1759).
    declared_target_sets = {"target_sets"} if country == "uk" else set()
    assert set(compiled.resources_wire()) == EXPECTED_RESOURCES | declared_target_sets
    assert not compiled.producer_graph.present
    assert compiled.nodes == ()
    assert {column.key for column in direct.columns} == expected_columns
    assert {column.entity.id for column in direct.columns} == expected_entities
    bundle = compiled.resource("bundle")
    assert {key: bundle[key] for key in bundle if key != "status"} == {
        "country": country,
        "dataset_run": {"target_period": expected_period},
        "identity_generation": 1,
        "seed_protocol": "legacy-v1",
    }
    assert isinstance(bundle["status"], str) and bundle["status"].strip()


def test_country_bundles_exercise_distinct_support_and_geography_kinds() -> None:
    am = compile_spec(packaged_bundle("am"))
    be = compile_spec(packaged_bundle("be"))
    ca = compile_spec(packaged_bundle("ca"))
    nz = compile_spec(packaged_bundle("nz"))
    uk = compile_spec(packaged_bundle("uk"))

    assert am.resource("spine")["support_roles"] == [
        {"id": "populace_us_donor_base", "kind": "none"}
    ]
    assert be.resource("spine")["support_roles"] == [
        {"id": "populace_us_donor_base", "kind": "none"}
    ]
    assert ca.resource("spine")["support_roles"] == [
        {"id": "populace_us_donor_base", "kind": "none"}
    ]
    assert nz.resource("spine")["support_roles"] == [
        {"id": "populace_us_donor_base", "kind": "none"}
    ]
    assert uk.resource("spine")["support_roles"] == [
        {
            "id": "spi_income_support",
            "kind": "synthetic_prior_replacement",
            "clone_index": 1,
        }
    ]
    assert am.resource("geography")["assignment"]["kernels"] == {
        "assign": "kernel:clone_assign_communities",
        "validate": "kernel:am_community_geography_gate",
    }
    assert be.resource("geography")["assignment"]["kernels"] == {
        "assign": "kernel:clone_assign_communes",
        "validate": "kernel:be_commune_geography_gate",
    }
    assert ca.resource("geography")["assignment"]["kernels"] == {
        "assign": "kernel:assign_ca_provinces",
        "validate": "kernel:ca_province_geography_gate",
    }
    assert nz.resource("geography")["assignment"]["kernels"] == {
        "assign": "kernel:assign_nz_regions",
        "validate": "kernel:nz_region_geography_gate",
    }
    assert uk.resource("geography")["assignment"]["kernels"] == {
        "assign": "kernel:assign_uk_geography_ladder",
        "validate": "kernel:uk_geography_ladder_gate",
    }


def test_country_kernel_contract_ids_are_closed_in_the_compiler_registry() -> None:
    country_contract_ids = {
        "am_community_geography_gate",
        "assign_am_marz",
        "assign_ca_provinces",
        "assign_nz_regions",
        "ca_province_geography_gate",
        "clone_assign_communities",
        "load_populace_us_support_pool",
        "silc_load",
        "clone_assign_communes",
        "be_commune_geography_gate",
        "load_uk_national_frame",
        "nz_region_geography_gate",
        "build_uk_frs_spine",
        "assign_uk_geography_ladder",
        "uk_geography_ladder_gate",
        "load_uk_atomic_area_support",
    }

    assert country_contract_ids == F0_CONTRACT_ONLY_KERNEL_IDS
    assert country_contract_ids <= F0_KERNEL_REGISTRY.ids
    assert all(F0_KERNEL_REGISTRY.contains(value) for value in country_contract_ids)
    assert not any(
        F0_KERNEL_REGISTRY.has_implementation(value) for value in country_contract_ids
    )


def test_country_contract_ids_do_not_change_the_implementation_digest() -> None:
    implemented_only = KernelRegistry.from_ids(F0_IMPLEMENTED_KERNEL_IDS)

    assert F0_KERNEL_REGISTRY.implemented_ids == implemented_only.ids
    assert (
        F0_KERNEL_REGISTRY.implementation_sha256
        == implemented_only.implementation_sha256
    )


def test_am_generation_zero_views_come_from_the_country_spec_seam() -> None:
    spec = load_country_spec("am")

    assert spec.sources is not None
    assert tuple(spec.sources.stage_map()) == (
        "load_populace_us_support_pool",
        "assign_am_marz",
    )
    assert spec.geography_spine is not None
    assert spec.geography_spine.geography_spine.stage == "clone_assign_communities"
    assert spec.gates is not None
    assert spec.release_contract is not None
    assert not spec.release_contract.artifact_repo_private
    assert {row.path for row in spec.resource_rows if row.kind == "legacy_json"} == {
        "checks.json",
        "geography_spine.json",
        "release_contract.json",
        "source_stages.json",
        "target_references.json",
    }


def test_ca_generation_zero_views_come_from_the_country_spec_seam() -> None:
    spec = load_country_spec("ca")

    assert spec.sources is not None
    assert tuple(spec.sources.stage_map()) == ("load_populace_us_support_pool",)
    assert spec.geography_spine is not None
    assert spec.geography_spine.geography_spine.stage == "assign_ca_provinces"
    assert spec.gates is not None
    # PR 1 of the d3930 TRANSPORT test ships no release contract.
    assert spec.release_contract is None
    assert {row.path for row in spec.resource_rows if row.kind == "legacy_json"} == {
        "checks.json",
        "geography_spine.json",
        "mass_references.json",
        "source_stages.json",
        "target_references.json",
    }


def test_be_generation_zero_views_still_come_from_the_country_spec_seam() -> None:
    spec = load_country_spec("be")

    assert spec.sources is not None
    assert tuple(spec.sources.stage_map()) == ("load_populace_us_support_pool",)
    assert spec.geography_spine is not None
    assert spec.geography_spine.geography_spine.stage == "clone_assign_communes"
    assert spec.gates is not None
    assert spec.release_contract is not None
    assert spec.release_contract.artifact_repo_private
    assert spec.release_contract.artifact_repo == "policyengine/populace-be-private"
    assert not spec.release_contract.licence_restricted
    assert spec.release_contract.public_artifacts == ()
    assert {row.path for row in spec.resource_rows if row.kind == "legacy_json"} == {
        "additional_tax_rates.json",
        "axiom_input_closure.json",
        "axiom_rules_bindings.json",
        "calibration_bindings.json",
        "calibration_settings.json",
        "chronicle_feed.json",
        "concept_mapping.json",
        "diagnostic_references.json",
        "donor_profile.json",
        "earnings_bands.json",
        "checks.json",
        "geography_assignment.json",
        "geography_spine.json",
        "holdout_references.json",
        "mass_references.json",
        "money_normalization.json",
        "money_normalization_hold_fixed.json",
        "precal_references.json",
        "quantile_surfaces.json",
        "receipt_contract.json",
        "reference_aging.json",
        "reference_intervals.json",
        "reference_inventory.json",
        "reference_profiles.json",
        "reference_selection.json",
        "release_contract.json",
        "scenarios.json",
        "source_stages.json",
        "target_references.json",
        "transport_atomic_geography_support.json",
        "transport_graph.json",
        "transport_inputs.json",
        "unit_declarations.json",
    }


def test_nz_generation_zero_views_come_from_the_country_spec_seam() -> None:
    spec = load_country_spec("nz")

    assert spec.sources is not None
    assert tuple(spec.sources.stage_map()) == ("load_populace_us_support_pool",)
    assert spec.geography_spine is not None
    assert spec.geography_spine.geography_spine.stage == "assign_nz_regions"
    assert spec.gates is not None
    assert spec.release_contract is not None
    assert not spec.release_contract.artifact_repo_private
    assert {row.path for row in spec.resource_rows if row.kind == "legacy_json"} == {
        "as_area_crosswalk.json",
        "as_encoding.json",
        "as_rate_bridge.json",
        "atomic_geography_support.json",
        "axiom_input_closure.json",
        "axiom_rules_bindings.json",
        "benefit_gross_up.json",
        "benefit_unit_rule.json",
        "calibration_bindings.json",
        "calibration_settings.json",
        "chronicle_feed.json",
        "concept_mapping.json",
        "currency_bridge.json",
        "donor_profile.json",
        "earnings_bands.json",
        "entitlement_comparators.json",
        "entitlement_graph.json",
        "export_contract.json",
        "export_replay_bindings.json",
        "family_reconciliation.json",
        "gap_annualisation.json",
        "checks.json",
        "geography_assignment.json",
        "geography_spine.json",
        "holdout_comparator_bindings.json",
        "holdout_references.json",
        "income_diagnostic_references.json",
        "income_measurements.json",
        "mass_references.json",
        "money_normalization.json",
        "money_normalization_hold_fixed.json",
        "msd_benefit_rates_20260401.json",
        "msd_pre_activation_reconciliation.json",
        "precal_references.json",
        "precalibration_stages.json",
        "reference_aging.json",
        "reference_intervals.json",
        "reference_inventory.json",
        "reference_profiles.json",
        "reference_selection.json",
        "receipt_contract.json",
        "release_contract.json",
        "rent_bands.json",
        "reporting_classifiers.json",
        "scenarios.json",
        "source_stages.json",
        "target_references.json",
        "transport_atomic_geography_support.json",
        "transport_graph.json",
        "transport_inputs.json",
    }


@pytest.mark.parametrize(
    ("before", "after", "field"),
    [
        ("phase: legacy", "phase: f3", "phase"),
        (
            "kernel:clone_assign_communes",
            "kernel:assign_uk_geography_ladder",
            "assignment/kernels/assign",
        ),
        ("anchor: commune", "anchor: municipality", "assignment/anchor"),
        ("- commune_nis", "- municipality_nis", "assignment/derive"),
        (
            "commune: vintage:be_nis_2025",
            "commune: vintage:be_nuts1_2025",
            "assignment/layer_vintages",
        ),
        (
            "- geography_vintage_exact",
            "- geography_vintage_warning",
            "assignment/assertions/geography_vintage_exact",
        ),
        (
            "- vintage_refusal",
            "- vintage_warning",
            "assignment/validation/vintage_refusal",
        ),
        (
            "universe: commune_nationally",
            "universe: commune_within_nuts1",
            "assignment/draw/universe",
        ),
        (
            "- assigned_commune_complete",
            "- source_nuts1_preserved",
            "assignment/assertions/source_nuts1_preserved",
        ),
    ],
)
def test_be_typed_geography_drift_from_legacy_evidence_refuses(
    tmp_path: Path,
    before: str,
    after: str,
    field: str,
) -> None:
    package = tmp_path / "be"
    source = _TEST_PATHS.package / "src/microcosm/build/be"
    shutil.copytree(source, package)
    geography = package / "spec/geography.yaml"
    authored = geography.read_text(encoding="utf-8")
    assert authored.count(before) == 1
    geography.write_text(authored.replace(before, after), encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_country_spec(package)
    assert "typed geography compatibility drift" in str(error.value)
    assert field in str(error.value)


def test_be_smoke_build_refuses_without_pinned_inputs_and_stage_bindings() -> None:
    """Compile succeeds, but the repository has no honest runnable BE stage map."""

    spec = load_country_spec("be")
    compiled = compile_spec(spec.resolved_spec)
    assert compiled.spec_binding.country == "be"

    donor_stage = spec.sources.stage_map()["load_populace_us_support_pool"]
    assert {artifact["kind"] for artifact in donor_stage.artifacts} == {
        "public_microdata",
        "public_aggregate_reference",
        "public_parameter_reference",
    }
    build_package = _TEST_PATHS.package / "src/microcosm/build"
    assert not (build_package / "be_runtime").exists()

    with pytest.raises(
        ValueError,
        match=(
            r"missing \['load_populace_us_support_pool', 'clone_assign_communes'\].*"
            r"There are no stubs or fallbacks"
        ),
    ):
        country_stage_plan(spec, {})


def test_am_smoke_build_refuses_without_harvests_and_stage_bindings() -> None:
    """Compile succeeds, but engine-free v1 has no runnable AM stage map."""

    spec = load_country_spec("am")
    compiled = compile_spec(spec.resolved_spec)
    assert compiled.spec_binding.country == "am"

    stages = spec.sources.stage_map()
    assert {
        artifact["kind"]
        for artifact in stages["load_populace_us_support_pool"].artifacts
    } == {"public_microdata"}
    assert {artifact["kind"] for artifact in stages["assign_am_marz"].artifacts} == {
        "public_aggregated_counts"
    }
    build_package = _TEST_PATHS.package / "src/microcosm/build"
    assert not (build_package / "am_runtime").exists()

    with pytest.raises(
        ValueError,
        match=(
            r"missing \['load_populace_us_support_pool', 'assign_am_marz', "
            r"'clone_assign_communities'\].*There are no stubs or fallbacks"
        ),
    ):
        country_stage_plan(spec, {})


def test_ca_stage_plan_refuses_without_stage_bindings() -> None:
    """Compile succeeds, and the stage plan refuses without CA stage bindings.

    This proves the bindings are missing, not that the donor pin is enforced:
    ``country_stage_plan`` does not read the donor coordinates. PR 2 tests
    donor-pin enforcement when it binds the executable loader.
    """

    spec = load_country_spec("ca")
    compiled = compile_spec(spec.resolved_spec)
    assert compiled.spec_binding.country == "ca"
    assert not compiled.producer_graph.present
    assert compiled.nodes == ()

    stages = spec.sources.stage_map()
    assert {
        artifact["kind"]
        for artifact in stages["load_populace_us_support_pool"].artifacts
    } == {"public_microdata"}
    build_package = _TEST_PATHS.package / "src/microcosm/build"
    assert not (build_package / "ca_runtime").exists()

    with pytest.raises(
        ValueError,
        match=(
            r"missing \['load_populace_us_support_pool', 'assign_ca_provinces'\].*"
            r"There are no stubs or fallbacks"
        ),
    ):
        country_stage_plan(spec, {})


def test_nz_smoke_build_refuses_without_evidenced_inputs_and_stage_bindings() -> None:
    """A valid spec package must not turn missing NZ runtime bindings into stubs."""

    spec = load_country_spec("nz")
    compiled = compile_spec(spec.resolved_spec)
    assert compiled.spec_binding.country == "nz"
    assert not compiled.producer_graph.present
    assert compiled.nodes == ()

    stages = spec.sources.stage_map()
    assert {
        artifact["kind"]
        for artifact in stages["load_populace_us_support_pool"].artifacts
    } == {"public_microdata"}
    build_package = _TEST_PATHS.package / "src/microcosm/build"
    assert not (build_package / "nz_runtime").exists()

    with pytest.raises(
        ValueError,
        match=(
            r"missing \['load_populace_us_support_pool', 'assign_nz_regions'\].*"
            r"There are no stubs or fallbacks"
        ),
    ):
        country_stage_plan(spec, {})
