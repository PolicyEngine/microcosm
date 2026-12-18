"""Tests split from packages/microcosm-build/tests/test_us_bundle_core_contracts.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_bundle_core_contracts import *


def test_source_surface_classification_is_complete() -> None:
    sources = build_sources()
    _, _, surfaces = _source_surface_hashes(sources)
    normative = surfaces["normative"]
    operational = surfaces["operational"]
    first_pin = normative["sources"][0]
    assert first_pin == {
        "byte_size": sources["sources"][0]["byte_size"],
        "id": "asec_raw_stage",
        "loader": "kernel:load_asec_raw_stage_checkpoint",
        "role": "asec_raw_stage",
        "sha256": sources["sources"][0]["sha256"],
        "vintages": ["vintage:asec_2024", "vintage:asec_2023"],
        "vintage_authorities": [
            {"id": "asec_2022", "kind": "survey_period", "value": 2022},
            {"id": "asec_2023", "kind": "survey_period", "value": 2023},
            {"id": "asec_2024", "kind": "survey_period", "value": 2024},
        ],
    }
    assert normative["stage_asset"] == {
        "id": "source_stages",
        "sha256": '87bc82558a1fff08f7bc13c0e1d5ecd8adb3a23425c315e7b920ee4d003a15eb',  # HUB-REPIN
    }
    assert operational["stage_asset"] == {
        "path": "microcosm.build.us/source_stages.json"
    }
    assert normative["stages"][0]["stage"] == "puf_tax_detail"
    assert normative["stages"][0]["artifacts"][0]["kind"] == ("public_microdata")

    operational_names = {
        "access",
        "documentation_url",
        "filename",
        "locator",
        "official_household_source",
        "official_person_source",
        "report_source",
        "repository",
        "repository_name_parts",
        "repository_owner",
        "revision",
    }
    leaked_bindings = [
        path
        for path, _ in _walk_values(normative)
        if path.rsplit("/", 1)[-1] in operational_names
        or path.rsplit("/", 1)[-1].endswith("_path_parts")
    ]
    leaked_urls = [
        path
        for path, value in _walk_values(normative)
        if isinstance(value, str) and "://" in value
    ]
    assert leaked_bindings == []
    assert leaked_urls == []
    assert any(
        isinstance(value, str) and "://" in value
        for _, value in _walk_values(operational)
    )


def test_source_schema_rejects_non_hex_content_digests() -> None:
    sources = build_sources()
    sources["sources"][0]["sha256"] = "x" * 64
    with pytest.raises(SpecValidationError, match="sha256"):
        load_schema_registry().validate(sources, "sources.schema.json")


def test_cd_vintage_crosswalk_source_and_geography_authority_are_pinned() -> None:
    crosswalk_source = next(
        row
        for row in build_sources()["sources"]
        if row["id"] == "us_congressional_district_vintage_crosswalk_117_to_119"
    )
    assert crosswalk_source == {
        "id": "us_congressional_district_vintage_crosswalk_117_to_119",
        "role": "congressional_district_vintage_crosswalk",
        "sha256": ("a347303fff3fea145f758488c43cb94355df5a8cb5e512552b2ee3791d2aa233"),
        "byte_size": 78_202,
        "loader": "kernel:load_congressional_district_vintage_crosswalk",
        "vintages": ["vintage:cd_117", "vintage:cd_119"],
        "vintage_authorities": [
            {
                "id": "cd_117",
                "kind": "geography_vintage",
                "value": "117th_congress",
            }
        ],
    }

    assignment = build_geography()["assignment"]
    assert assignment["order"] == "before_gap_fill"
    assert assignment["congressional_district_vintage_crosswalk"] == {
        "source_ref": ("source:us_congressional_district_vintage_crosswalk_117_to_119"),
        "source_vintage": "vintage:cd_117",
        "target_vintage": "vintage:cd_119",
    }
    load_schema_registry().validate(build_geography(), "geography.schema.json")


def test_cd_vintage_crosswalk_source_reference_is_resolved() -> None:
    resources = {**_vintage_resources(), "geography": build_geography()}
    _resolve_vintages(resources)

    resources["geography"]["assignment"]["congressional_district_vintage_crosswalk"][
        "source_ref"
    ] = "source:missing_crosswalk"
    with pytest.raises(SpecResolutionError, match="dangling source reference"):
        _resolve_vintages(resources)


def test_source_operational_locator_is_outside_spec_hash() -> None:
    sources = build_sources()
    original_hash, _, original_surfaces = _source_surface_hashes(sources)
    mutated_sources = copy.deepcopy(sources)
    mutated_sources["stages"][0]["source"] = "https://operational.invalid/moved"
    mutated_sources["stages"][0]["artifacts"][0]["locator"] = (
        "https://operational.invalid/rebound"
    )
    mutated_hash, _, mutated_surfaces = _source_surface_hashes(mutated_sources)

    assert mutated_hash == original_hash
    assert mutated_surfaces["operational"] != original_surfaces["operational"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda sources: sources["sources"][0].update({"sha256": "f" * 64}),
        lambda sources: sources["sources"][0].update(
            {"role": "reviewed_semantic_role_mutation"}
        ),
        lambda sources: sources["sources"][0].update(
            {"vintages": ["vintage:asec_2024"]}
        ),
    ],
)
def test_source_normative_pin_mutation_changes_spec_hash(
    mutation: Mutation,
) -> None:
    sources = build_sources()
    original_hash, _, _ = _source_surface_hashes(sources)
    mutated_sources = copy.deepcopy(sources)
    mutation(mutated_sources)
    mutated_hash, _, _ = _source_surface_hashes(mutated_sources)

    assert mutated_hash != original_hash


def test_source_prose_is_documentation_only() -> None:
    sources = build_sources()
    original_hash, original_docs_hash, _ = _source_surface_hashes(sources)
    mutated_sources = copy.deepcopy(sources)
    mutated_sources["stage_manifest"]["policy"] += " Documentation-only edit."
    mutated_hash, mutated_docs_hash, _ = _source_surface_hashes(mutated_sources)

    assert mutated_hash == original_hash
    assert mutated_docs_hash != original_docs_hash


def test_all_us_vintages_have_reciprocal_reviewed_compatibility() -> None:
    sources = build_sources()
    vintages = build_vintages()
    records = vintages["records"]
    assert len(records) == 17
    by_id = {record["id"]: record for record in records}
    assert set(by_id) == {
        "acs_2022",
        "acs_2024",
        "asec_2022",
        "asec_2023",
        "asec_2024",
        "cd_117",
        "cd_119",
        "census_2020",
        "org_2024",
        "policyengine_us_surface",
        "puma_2020",
        "release_us_2024",
        "scf_2022",
        "scf_2025",
        "sipp_2023",
        "target_2024",
        "tax_2015",
    }
    for record_id, record in by_id.items():
        assert "value" not in record
        assert set(record) == {"id", "kind", "authority_ref", "compatible_with"}
        assert record["compatible_with"]
        for reference in record["compatible_with"]:
            target_id = reference.removeprefix("vintage:")
            assert f"vintage:{record_id}" in by_id[target_id]["compatible_with"]

    resolved = _resolve_vintages(
        {
            **_vintage_resources(),
            "sources": sources,
            "vintages": vintages,
        }
    )
    resolved_wire = thaw_json(resolved.vintage_authorities)
    assert len(resolved_wire["records"]) == 17
    assert (
        resolved_wire["records"]["policyengine_us_surface"]["value"]
        == (ENGINE_LOCK["engine"]["version"])
    )
    assert resolved_wire["engine_abi_lock_sha256"]


def test_release_target_and_engine_vintages_point_to_single_authorities() -> None:
    records = {row["id"]: row for row in build_vintages()["records"]}

    assert build_bundle()["dataset_run"] == {"target_period": 2024}
    assert records["target_2024"]["authority_ref"] == {
        "kind": "dataset_run",
        "pointer": "/dataset_run/target_period",
    }
    assert build_publication()["release"]["line"]["value"] == "microcosm-us-2024"
    assert records["release_us_2024"]["authority_ref"] == {
        "kind": "publication_release",
        "pointer": "/release/line/value",
    }
    assert records["policyengine_us_surface"]["authority_ref"] == {
        "kind": "engine_abi_lock",
        "pointer": "/engine/version",
    }


def test_vintage_schema_rejects_a_reintroduced_literal_authority() -> None:
    vintages = build_vintages()
    record = vintages["records"][0]
    del record["authority_ref"]
    record["value"] = 2022

    with pytest.raises(SpecValidationError, match="authority_ref"):
        load_schema_registry().validate(vintages, "vintages.schema.json")


def test_vintage_authority_value_mutation_changes_resolved_spec_identity() -> None:
    resources = _vintage_resources()
    before = _resolve_vintages(resources)
    before_binding = thaw_json(before.vintage_authorities)
    before_hash = sha256_json(
        spec_envelope(
            country="us",
            schema_version=1,
            normative_files={},
            resolved_bindings={"vintage_authorities": before_binding},
        )
    )

    mutated = copy.deepcopy(resources)
    source = next(
        row for row in mutated["sources"]["sources"] if row["id"] == "acs_rent_donor"
    )
    source["vintage_authorities"][0]["value"] = 2021
    after = _resolve_vintages(mutated)
    after_binding = thaw_json(after.vintage_authorities)
    after_hash = sha256_json(
        spec_envelope(
            country="us",
            schema_version=1,
            normative_files={},
            resolved_bindings={"vintage_authorities": after_binding},
        )
    )

    assert build_vintages() == resources["vintages"]
    assert before_binding["records"]["acs_2022"]["value"] == 2022
    assert after_binding["records"]["acs_2022"]["value"] == 2021
    assert after_hash != before_hash


def test_vintage_authority_requires_a_lowercase_hex_content_digest() -> None:
    resources = _vintage_resources()
    source = next(
        row for row in resources["sources"]["sources"] if row["id"] == "acs_rent_donor"
    )
    source["sha256"] = "g" * 64
    with pytest.raises(SpecResolutionError, match="must be content-pinned"):
        _resolve_vintages(resources)


def test_engine_lock_version_and_digest_are_spec_identity_bindings() -> None:
    resources = _vintage_resources()
    before = thaw_json(_resolve_vintages(resources).vintage_authorities)
    mutated_lock = copy.deepcopy(ENGINE_LOCK)
    mutated_lock["engine"]["version"] = "9.9.9"
    after = thaw_json(
        _resolve_vintages(resources, engine_lock=mutated_lock).vintage_authorities
    )

    assert (
        before["records"]["policyengine_us_surface"]["value"]
        != after["records"]["policyengine_us_surface"]["value"]
    )
    assert before["engine_abi_lock_sha256"] != after["engine_abi_lock_sha256"]
    assert sha256_json(before) != sha256_json(after)


def test_duplicate_normalized_vintage_authority_is_refused() -> None:
    resources = _vintage_resources()
    duplicate = copy.deepcopy(
        next(
            row
            for row in resources["sources"]["sources"]
            if row["id"] == "acs_rent_donor"
        )["vintage_authorities"][0]
    )
    resources["sources"]["sources"][0].setdefault("vintage_authorities", []).append(
        duplicate
    )

    with pytest.raises(
        SpecResolutionError,
        match="duplicate normalized vintage authority 'acs_2022'",
    ):
        _resolve_vintages(resources)


def test_dangling_or_kind_incompatible_vintage_authority_is_refused() -> None:
    resources = _vintage_resources()
    record = next(
        row for row in resources["vintages"]["records"] if row["id"] == "acs_2022"
    )
    record["authority_ref"]["authority"] = "missing"
    with pytest.raises(SpecResolutionError, match="dangling authority 'missing'"):
        _resolve_vintages(resources)

    resources = _vintage_resources()
    record = next(
        row for row in resources["vintages"]["records"] if row["id"] == "acs_2022"
    )
    record["kind"] = "tax_period_ref"
    with pytest.raises(SpecResolutionError, match="disagrees with source authority"):
        _resolve_vintages(resources)
