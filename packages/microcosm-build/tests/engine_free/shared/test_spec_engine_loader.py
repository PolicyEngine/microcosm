"""Tests split from packages/microcosm-build/tests/test_spec_engine_loader.py."""

# ruff: noqa: F403, F405
from microcosm.build.spec_engine.canonical import canonical_json_bytes
from test_support.microcosm_build.spec_engine_loader import *


def test_semantic_hash_has_golden_vector_and_surface_separation(tmp_path) -> None:
    first = load_bundle(
        _rich_minimal(tmp_path / "xx", note="first", store="local:a"),
        kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS),
    )
    # Pin the domain separator, normalization rules, schema-set receipt, and
    # exact normative projection as one reviewable golden vector. The seed
    # protocol inside it attests microcosm.calibrate.solve's bytes, so
    # microcosm#1124's opt-in retain_best_objective and microcosm#1301's
    # budget_search_bracket move it, and the fit kernels' bytes, so the QRF
    # chain step's caller-owned uniforms move it too. microcosm#1380's
    # self-employment feature in the imputation schema moves the schema-set
    # receipt, and its post-transfer step moves acs_transfer's attested bytes.
    # The ACS local lane's immigration stage (microcosm#1020) moves the
    # immigration stage's attested bytes.
    # The ACS local income pass's predictor extensions (microcosm#1022) move
    # acs_transfer's attested bytes again.
    # The ACS SSI disability-criteria stage (microcosm#1022) moves
    # ssi_disability_criteria's attested bytes.
    # The opt-in cross-fitted gate calibration moves the fit kernels' bytes.
    # The hierarchy value ranks move medicaid_take_up's attested bytes.
    # microcosm#1096's exact softmax cap projection in solve moves it too.
    # microcosm#1387's SEMP-covered partnership step moves acs_transfer's
    # attested bytes.
    # The fit input checks from the microimpute bug-parity audit move the fit
    # kernels' bytes too.
    # microcosm#1641's docstring and comment wording in solve and ssi_take_up
    # moves it again.
    # The in-place QRF leaf array moves the fit kernels' bytes again.
    # The ACS transfer fitting and drawing one QRF target at a time moves it
    # again (acs_transfer's attested bytes; no draw changes).
    # The QRF draw's default thread count, joblib.cpu_count() in
    # microcosm.fit.qrf, moves the fit kernels' bytes again.
    # calibrate's return_frame option in solve moves it again.
    # microcosm#1686's shared SIPP person-file read moves it again.
    # The SIPP 2023 donor download tag and the financial-asset cache lookup
    # move it again.
    # Importing torch inside the solve functions that use it, and the QRF chain
    # passing its workers a lock-file check record, move it again.
    # #931's additions to stochastic_assignment move it again.
    # Merging the policyengine-us 2.145.3 engine refresh (#1676) moves it again.
    # Pinning the SCF 2022 reissue and caching SCF members by digest moves it
    # again.
    # microcosm#1841's helpers for the QRF chain's target order and each
    # target's profile record name move puf_qrf_chain's attested bytes.
    # microcosm#1883's two exact-k target-set inputs (target names and target
    # values in place of the full target-set hash) move it again.
    # microcosm#1943's per-batch premium function in other_health_insurance,
    # for the input runs' worker pool, moves it again through the seed protocol.
    # Calibration from stored target rows (the target_rows argument of
    # microcosm.calibrate.solve's entries) moves it again.
    # microcosm#1893's lock move to scikit-learn 1.9.1 moves it again through
    # the seed protocol: each QRF seed site's rng_version names the installed
    # scikit-learn.
    # microcosm#1691's lock move to quantile-forest 1.5.0 moves it again the
    # same way, and through microcosm.fit.qrf's attested bytes.
    # Counting own children within person_household_id in scf_wealth and
    # scf_auto_loans moves it again through the seed protocol.
    # The US runtime stage functions building their results without
    # copying every table move the attested us_runtime modules' bytes again.
    # microcosm#2040's positive_probability in microcosm.fit.qrf moves it
    # again through the module's attested bytes; no draw changes.
    # microcosm#1712 part B's SNAP state stage moves it again through the
    # seed protocol; without its three new arguments no draw changes.
    # microcosm#453's child-disability stage moves it again through the seed
    # protocol: it edits source_runtime and ssi_take_up, which legacy-v1
    # attests. Its two draws join only legacy-v1.1, which this fixture doesn't
    # select.
    # The immigration stage's entry clock and its new seed site,
    # immigration_arrival_year_draw (microcosm#776), move the immigration
    # stage's attested bytes and the seed protocol, and the clock's years
    # catalog unit moves the schema-set receipt.
    # Taking the national gates' thresholds from us/checks.json alone
    # (microcosm#1585 item 11) moves it again through the seed protocol.
    # microcosm#2040's regularised sign gate, with microcosm.fit.categorical
    # now attested, moves it again through the seed protocol.
    # microcosm#1928's adult-band fence for the L0+refit arm, in ssi_take_up's
    # docstring, moves it again through the seed protocol.
    # The capital-gains tail reading its input tables without copying them moves
    # it again through the seed protocol; no draw changes.
    # One check file per country (microcosm#2174) moves it again: the package
    # declares us/checks.json, and attested modules name it.
    # Caching the sparse constraint transpose in microcosm.calibrate.solve moves it
    # again through its attested bytes; no draw or solve changes.
    # microcosm#2239's lock move to scikit-learn 1.10.0 moves it again through
    # the seed protocol: each QRF seed site's rng_version names the installed
    # scikit-learn.
    # Multiplying the sparse constraint matrix by a vector in
    # microcosm.calibrate.solve moves it again through its attested bytes. No
    # draw changes. Calibrations on macOS arm64 keep their bytes. On Linux
    # x86_64, where torch multiplies through MKL, weights move in their last
    # bits and loss histories by at most 1e-5 of their largest value, which
    # Anthony accepted on 2026-12-22.
    # microcosm#2285's removal of the relaxed SSI fences from ssi_take_up moves
    # it again through the seed protocol; no draw changes.
    # Taking the log of the weight caps once per solve, and building the sparse
    # transpose with SciPy, in microcosm.calibrate.solve (microcosm#2431) moves
    # it again through its attested bytes; no draw or solve changes.
    # Querying quantile-forest with the QRF's recipient rows sorted by their
    # feature values, in microcosm.fit.qrf (microcosm#2453), moves it again: the
    # seed protocol hashes that module's source. No imputed value changes.
    # The SSI screen in ssi_disability_criteria reading policyengine-us's own
    # current-law system (tracker task 6.2 · 3) moves it again through the seed
    # protocol; no draw changes.
    # Putting the caller's warning filters back after a fit or draw on several
    # threads, in microcosm.fit.qrf and microcosm.fit.categorical, moves it again:
    # the seed protocol hashes those modules' source. No imputed value changes.
    assert first.spec_sha256 == (
        "4eedd35cbc152497560873c7f9a8b392f7176bc7a2939882c83e8c29c4b6e470"
    )

    second_root = _rich_minimal(tmp_path / "xy", note="second", store="local:b")
    manifest_path = second_root / "country_package.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["country"] = "xx"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (second_root / "bundle.yaml").write_text(
        (second_root / "bundle.yaml")
        .read_text(encoding="utf-8")
        .replace("country: xx", "country: xx"),
        encoding="utf-8",
    )
    # Directory name is part of the CountrySpec seam, but load_bundle's typed
    # manifest is the country authority and supports fixture locations.
    second = load_bundle(
        second_root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS)
    )
    assert second.spec_sha256 == first.spec_sha256
    assert second.documentation_sha256 != first.documentation_sha256
    assert second.package_fingerprint != first.package_fingerprint
    assert second.surfaces.operational != first.surfaces.operational


def test_loads_typed_domains_injects_defaults_and_emits_valid_lock(tmp_path) -> None:
    root = _rich_minimal(tmp_path / "xx")
    spec = load_bundle(
        root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS)
    )

    assert spec.country == "xx"
    assert (
        spec.resource(ResourceKind.CATALOGS).domain.to_wire()["columns"][0]["contract"][
            "entity"
        ]
        == "person"
    )
    selection = spec.resource(ResourceKind.SELECTION).domain.to_wire()
    assert selection["exact_k"]["k"]["precedence"] == ("run_request_overrides_default")
    assert spec.columns[0].key == "person.age"
    assert spec.spec_binding.attestation == "mirror-attested"
    lock = bundle_lock_payload(spec)
    load_schema_registry().validate(lock, "locks.schema.json#/$defs/bundle_lock")
    emitted = bundle_lock_bytes(spec)
    assert emitted == canonical_json_bytes(lock)
    assert bundle_lock_bytes(spec) == emitted
    assert spec.seed_protocol is LEGACY_V1_PROTOCOL
    assert lock["seed_protocol"] == spec.seed_protocol.to_wire()


def test_resolved_selector_drives_lock_and_derived_v2_fails_closed(tmp_path) -> None:
    root = _rich_minimal(tmp_path / "xx")
    spec = load_bundle(
        root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS)
    )
    first = spec.seed_protocol.sites[0]
    changed = SeedProtocol(
        id=spec.seed_protocol.id,
        implementation_id=spec.seed_protocol.implementation_id,
        kernels=spec.seed_protocol.kernels,
        sites=(
            replace(first, reset_boundary="test_only_changed_boundary"),
            *spec.seed_protocol.sites[1:],
        ),
    )
    changed_spec = replace(spec, seed_protocol=changed)
    changed_lock = bundle_lock_payload(changed_spec)
    assert changed_lock["seed_protocol"] == changed.to_wire()
    assert (
        changed_lock["seed_protocol"]["implementation_sha256"]
        != bundle_lock_payload(spec)["seed_protocol"]["implementation_sha256"]
    )

    bundle_path = root / "bundle.yaml"
    bundle_path.write_text(
        bundle_path.read_text(encoding="utf-8").replace("legacy-v1", "derived-v2"),
        encoding="utf-8",
    )
    with pytest.raises(
        SpecResolutionError, match="unsupported F0 protocol 'derived-v2'"
    ):
        load_bundle(root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS))


def test_resolved_seed_protocol_expansion_is_spec_normative(
    tmp_path, monkeypatch
) -> None:
    root = _rich_minimal(tmp_path / "xx")
    first = load_bundle(
        root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS)
    )
    original_resolver = loader_module.resolve_cross_references

    def changed_resolver(*args, **kwargs):
        resolved = original_resolver(*args, **kwargs)
        protocol = resolved.seed_protocol
        changed = SeedProtocol(
            id=protocol.id,
            implementation_id=protocol.implementation_id,
            kernels=protocol.kernels,
            sites=(
                replace(
                    protocol.sites[0],
                    reset_boundary="test_only_normative_protocol_mutation",
                ),
                *protocol.sites[1:],
            ),
        )
        return replace(resolved, seed_protocol=changed)

    monkeypatch.setattr(loader_module, "resolve_cross_references", changed_resolver)
    second = load_bundle(
        root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS)
    )

    assert second.package_fingerprint == first.package_fingerprint
    assert second.spec_sha256 != first.spec_sha256
    assert (
        second.seed_protocol.implementation_sha256
        != first.seed_protocol.implementation_sha256
    )


def test_manifest_declared_set_reordering_does_not_change_spec_hash(tmp_path) -> None:
    first_root = _rich_minimal(tmp_path / "xx")
    first = load_bundle(
        first_root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS)
    )
    second_root = _rich_minimal(tmp_path / "xy")
    manifest_path = second_root / "country_package.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["country"] = "xx"
    manifest["resources"] = list(reversed(manifest["resources"]))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    second = load_bundle(
        second_root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS)
    )
    assert second.spec_sha256 == first.spec_sha256
    assert second.package_fingerprint != first.package_fingerprint


def test_legacy_json_resources_load_through_the_strict_json_path(tmp_path) -> None:
    root = _rich_minimal(tmp_path / "xx")
    _append_legacy_json(root, "extras.json", '{"rows": [1, 2]}\n')
    spec = load_bundle(
        root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS)
    )
    assert spec.resource(ResourceKind.LEGACY_JSON).domain.to_wire() == {"rows": [1, 2]}


def test_legacy_json_resource_in_yaml_syntax_refuses(tmp_path) -> None:
    root = _rich_minimal(tmp_path / "xx")
    _append_legacy_json(root, "extras.json", "rows: [1, 2]\n")
    with pytest.raises(SpecParseError, match=r"extras\.json.*invalid JSON"):
        load_bundle(root, kernel_registry=KernelRegistry.from_ids(SELECTION_KERNEL_IDS))


def test_cross_reference_resolution_accepts_selected_registry(tmp_path) -> None:
    spec = load_bundle(
        _cross_ref_bundle(tmp_path / "xx"),
        kernel_registry=KernelRegistry.from_ids(
            ["survey_loader", "geo_assign", "geo_validate", "unused_library_kernel"]
        ),
    )
    assert {reference.namespace for reference in spec.references} == {
        "kernel",
        "source",
        "stream",
        "vintage",
    }


@pytest.mark.parametrize(
    ("source_ref", "message"),
    [("missing", "dangling source reference")],
)
def test_dangling_cross_reference_refuses(
    tmp_path, source_ref: str, message: str
) -> None:
    with pytest.raises(SpecResolutionError, match=message):
        load_bundle(
            _cross_ref_bundle(tmp_path / "xx", source_ref=source_ref),
            kernel_registry=KernelRegistry.from_ids(
                ["survey_loader", "geo_assign", "geo_validate"]
            ),
        )


def test_manifest_path_traversal_refuses_before_io(tmp_path) -> None:
    root = _write_bundle(
        tmp_path / "xx",
        {
            "bundle.yaml": "country: xx\nidentity_generation: 1\nseed_protocol: legacy-v1\n"
        },
        [
            {
                "path": "../bundle.yaml",
                "kind": "bundle",
                "schema_id": "bundle.schema.json",
            }
        ],
    )
    with pytest.raises(
        SpecValidationError, match="normalized and relative|invalid portable"
    ):
        load_bundle(root)
