"""Tests split from packages/microcosm-build/tests/test_uk_release_input_coverage.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.uk_release_input_coverage import *


class TestUKReleaseInputCoverageGate:
    def test_full_required_set_with_signal_passes(self) -> None:
        frame = _person_frame(
            {
                "employment_income": np.asarray([0.0, 52_000.0, 12_000.0]),
                "dividend_income": np.asarray([0.0, 500.0, 0.0]),
            }
        )
        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine(_DEFAULTS),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=_CONTRACT,
        )
        assert result.passed
        assert result.failures == ()
        assert result.details["dormant_exclusions"] == ["property_income"]

    def test_missing_required_column_fails_and_names_the_reference(self) -> None:
        frame = _person_frame({"employment_income": np.asarray([0.0, 52_000.0])})
        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine(_DEFAULTS),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=_CONTRACT,
        )
        assert not result.passed
        assert result.details["missing"] == ["dividend_income"]
        assert any(
            "dividend_income" in failure
            and "reference input column is absent" in failure
            for failure in result.failures
        )

    def test_formula_owned_persisted_override_is_a_hard_requirement(self) -> None:
        contract = _manifest(
            (UKReleaseInputColumn("state_pension_reported", "required"),)
        )
        engine = _StubEngine({"state_pension_reported": 0.0})

        absent = uk_release_input_coverage_gate(
            _person_frame({"age": np.asarray([40, 70])}),
            engine,
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )
        default_only = uk_release_input_coverage_gate(
            _person_frame({"state_pension_reported": np.asarray([0.0, 0.0])}),
            engine,
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )
        populated = uk_release_input_coverage_gate(
            _person_frame({"state_pension_reported": np.asarray([0.0, 12_000.0])}),
            engine,
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert not absent.passed
        assert not default_only.passed
        assert populated.passed

    def test_default_only_required_column_fails(self) -> None:
        frame = _person_frame(
            {
                "employment_income": np.asarray([0.0, 52_000.0]),
                "dividend_income": np.asarray([0.0, 0.0]),
            }
        )
        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine(_DEFAULTS),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=_CONTRACT,
        )
        assert not result.passed
        assert result.details["degenerate_required"] == ["dividend_income"]
        assert any("every value equals" in failure for failure in result.failures)

    def test_required_column_on_wrong_entity_fails(self) -> None:
        frame = _person_frame({"dividend_income": np.asarray([500.0])})
        frame.table("household")["employment_income"] = np.asarray([52_000.0])

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine(_DEFAULTS),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=_CONTRACT,
        )

        assert not result.passed
        assert result.details["wrong_entity_columns"] == {
            "employment_income": {"actual": "household", "expected": "person"}
        }
        assert any(
            "same-named column on the wrong table" in failure
            for failure in result.failures
        )

    @pytest.mark.parametrize(
        "values",
        [
            np.asarray([np.nan, np.nan]),
            np.asarray(["", "  "], dtype=object),
            np.asarray(["", 0.0], dtype=object),
            np.asarray(["  ", 0.0], dtype=object),
            np.asarray([b"", 0.0], dtype=object),
        ],
    )
    def test_required_column_without_valid_observations_fails(self, values) -> None:
        frame = _person_frame(
            {
                "employment_income": np.asarray([0.0, 52_000.0]),
                "dividend_income": values,
            }
        )
        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine(_DEFAULTS),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=_CONTRACT,
        )
        assert not result.passed
        assert result.details["degenerate_required"] == ["dividend_income"]

    def test_stale_reviewed_exclusion_fails(self) -> None:
        frame = _person_frame(
            {
                "employment_income": np.asarray([0.0, 52_000.0]),
                "dividend_income": np.asarray([0.0, 500.0]),
                "property_income": np.asarray([0.0, 1_200.0]),
            }
        )
        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine(_DEFAULTS),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=_CONTRACT,
        )
        assert not result.passed
        assert result.details["stale_exclusions"] == ["property_income"]
        assert any(
            "Stale reviewed exclusions" in failure for failure in result.failures
        )

    def test_absent_or_default_only_exclusion_passes(self) -> None:
        frame = _person_frame(
            {
                "employment_income": np.asarray([0.0, 52_000.0]),
                "dividend_income": np.asarray([0.0, 500.0]),
                "property_income": np.asarray([0.0, 0.0]),
            }
        )
        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine(_DEFAULTS),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=_CONTRACT,
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            "property_income": (
                "not yet ported from enhanced FRS pipeline — pending review"
            )
        }

    def test_signal_only_on_zero_weight_rows_fails_effective_mass(self) -> None:
        contract = _manifest((UKReleaseInputColumn("gift_aid", "required"),))
        frame = _weighted_person_frame(
            {"gift_aid": np.asarray([900.0, 0.0])},
            np.asarray([0.0, 1_000.0]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0}),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert not result.passed
        assert result.details["insufficient_effective_mass"] == ["gift_aid"]
        diagnostic = result.details["effective_mass_by_column"]["gift_aid"]
        assert diagnostic["signal_rows"] == 1
        assert diagnostic["positive_mass_signal_rows"] == 0
        assert diagnostic["effective_signal_mass_share"] == 0.0
        assert any("zero-weight support" in failure for failure in result.failures)

    def test_positive_but_dust_mass_below_reviewed_floor_fails(self) -> None:
        contract = _manifest((UKReleaseInputColumn("gift_aid", "required"),))
        frame = _weighted_person_frame(
            {"gift_aid": np.asarray([900.0, 0.0])},
            np.asarray([0.5, 999_999.5]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0}),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert not result.passed
        assert result.details["effective_mass_policy"][
            "minimum_nondefault_mass_share"
        ] == pytest.approx(1e-6)
        assert result.details["effective_mass_by_column"]["gift_aid"][
            "effective_signal_mass_share"
        ] == pytest.approx(5e-7)

    def test_signal_above_reviewed_effective_mass_floor_passes(self) -> None:
        contract = _manifest((UKReleaseInputColumn("gift_aid", "required"),))
        frame = _weighted_person_frame(
            {"gift_aid": np.asarray([900.0, 0.0])},
            np.asarray([2.0, 999_998.0]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0}),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert result.passed
        assert result.details["effective_mass_by_column"]["gift_aid"][
            "effective_signal_mass_share"
        ] == pytest.approx(2e-6)

    def test_explicit_person_weights_cannot_override_household_mass(self) -> None:
        ids = np.asarray([1, 2], dtype="int64")
        frame = Frame(
            {
                "person": pd.DataFrame(
                    {
                        "person_id": ids,
                        "person_benunit_id": ids,
                        "person_household_id": ids,
                        "gift_aid": [100.0, 0.0],
                    }
                ),
                "benunit": pd.DataFrame({"benunit_id": ids}),
                "household": pd.DataFrame({"household_id": ids}),
            },
            EntitySchema(group_entities=("benunit", "household")),
            {
                "person": Weights(
                    np.asarray([1_000.0, 0.0]),
                    WeightKind.IMPORTANCE,
                ),
                "household": Weights(
                    np.asarray([0.0, 1_000.0]),
                    WeightKind.CALIBRATED,
                ),
            },
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0}),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=_manifest((UKReleaseInputColumn("gift_aid", "required"),)),
        )

        assert not result.passed
        assert (
            result.details["effective_mass_by_column"]["gift_aid"][
                "effective_signal_mass_share"
            ]
            == 0.0
        )

    def test_base_signal_cannot_satisfy_spi_distributional_family(self) -> None:
        contract = _manifest(
            (UKReleaseInputColumn("gift_aid", "required"),),
            family_coverage=_hmrc_family_coverage(),
        )
        frame = _weighted_person_frame(
            {
                "gift_aid": np.asarray([100.0, 0.0]),
                "person_support_channel": np.asarray(["frs", "spi"]),
            },
            np.asarray([1_000.0, 1_000.0]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0}),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert not result.passed
        assert any("base-channel signal does not restore" in f for f in result.failures)

    def test_positive_spi_signal_satisfies_distributional_family(self) -> None:
        contract = _manifest(
            (UKReleaseInputColumn("gift_aid", "required"),),
            family_coverage=_hmrc_family_coverage(),
        )
        frame = _weighted_person_frame(
            {
                "gift_aid": np.asarray([0.0, 100.0]),
                "person_support_channel": np.asarray(["frs", "spi"]),
            },
            np.asarray([1_000.0, 1_000.0]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0}),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert result.passed
        assert result.details["family_effective_mass"]["hmrc_spi_income"]["gift_aid"][
            "effective_signal_mass_share"
        ] == pytest.approx(0.5)

    def test_family_requires_reviewed_weight_kind_and_mass_record(self) -> None:
        family = _hmrc_family_coverage()
        family["hmrc_spi_income"].update(
            {
                "output_weight_kind": "calibrated",
                "required_mass_change_reason": "reviewed SPI allocation",
            }
        )
        contract = _manifest(
            (UKReleaseInputColumn("gift_aid", "required"),),
            family_coverage=family,
        )
        frame = _weighted_person_frame(
            {
                "gift_aid": np.asarray([0.0, 100.0]),
                "person_support_channel": np.asarray(["frs", "spi"]),
            },
            np.asarray([1_000.0, 1_000.0]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0}),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert not result.passed
        assert any("expected reviewed kind" in failure for failure in result.failures)
        assert any("MassChangeRecord" in failure for failure in result.failures)

    def test_family_accepts_reviewed_calibrated_mass_state(self) -> None:
        family = _hmrc_family_coverage()
        family["hmrc_spi_income"].update(
            {
                "output_weight_kind": "calibrated",
                "required_mass_change_reason": "reviewed SPI allocation",
            }
        )
        contract = _manifest(
            (UKReleaseInputColumn("gift_aid", "required"),),
            family_coverage=family,
        )
        frame = _weighted_person_frame(
            {
                "gift_aid": np.asarray([0.0, 100.0]),
                "person_support_channel": np.asarray(["frs", "spi"]),
            },
            np.asarray([1_000.0, 1_000.0]),
            weight_kind=WeightKind.CALIBRATED,
            mass_log=(
                MassChangeRecord(
                    entity="household",
                    old_total=2_000.0,
                    new_total=2_000.0,
                    declared_factor=1.0,
                    reason="reviewed SPI allocation",
                ),
            ),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0}),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert result.passed
        assert (
            result.details["family_build_state"]["hmrc_spi_income"][
                "valid_mass_change_records"
            ]
            == 1
        )

    def test_integer_encoded_enum_default_is_not_signal(self) -> None:
        contract = _manifest((UKReleaseInputColumn("gender", "required"),))
        frame = _weighted_person_frame(
            {"gender": np.asarray([0, 0], dtype=np.int16)},
            np.asarray([1.0, 1.0]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            PolicyEngineUKCoverageEngine(),
            reference_surface=NO_REFERENCE_INPUTS,
            manifest=contract,
        )

        assert not result.passed
        assert result.details["degenerate_required"] == ["gender"]

    def test_zero_mass_signal_does_not_stale_a_reviewed_exclusion(self) -> None:
        contract = _manifest((_reviewed_gift_aid_exclusion(),))
        frame = _weighted_person_frame(
            {
                "gift_aid": np.asarray([900.0, 0.0]),
                "employment_income": np.asarray([0.0, 30_000.0]),
            },
            np.asarray([0.0, 1_000.0]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0, "employment_income": 0.0}),
            reference_surface=reference_surface("employment_income"),
            manifest=contract,
        )

        assert result.passed
        assert result.details["stale_exclusions"] == []

    def test_deferred_family_does_not_enforce_future_distributional_gate(self) -> None:
        family = _hmrc_family_coverage()
        family["hmrc_spi_income"].update(
            {
                "status": "deferred_until_restored",
                "restoration_status": "blocked_pending_reviewed_frs_decomposition",
            }
        )
        contract = _manifest(
            (_reviewed_gift_aid_exclusion(),),
            family_coverage=family,
        )
        frame = _weighted_person_frame(
            {
                "gift_aid": np.asarray([900.0, 0.0]),
                "employment_income": np.asarray([0.0, 30_000.0]),
            },
            np.asarray([0.0, 1_000.0]),
        )

        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({"gift_aid": 0.0, "employment_income": 0.0}),
            reference_surface=reference_surface("employment_income"),
            manifest=contract,
        )

        assert result.passed
        assert result.details["family_effective_mass"] == {}
        assert result.details["family_build_state"] == {}


class TestUKManifest:
    def test_shipped_manifest_is_current(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        assert_uk_release_input_coverage_manifest_current(
            engine=_StubEngine({}, set(manifest.declared_columns))
        )
        # microcosm#1095: the required inputs come from the cut's reference
        # build, so the manifest declares only the reviewed exclusions.
        # property_wealth is formula-owned in policyengine-uk, so the release
        # leaves it to the engine (microcosm#1106); so is
        # tax_free_savings_income under the additive ISA income contract
        # (microcosm#1360), and so are the PIP categories, which the engine
        # derives from the points the release stores (microcosm#1095, P1), and
        # so is the tax credit severe disability flag, which the engine
        # derives from the disability categories (microcosm#1095, A4).
        engine_derived = [
            "is_severely_disabled_for_benefits",
            "pip_dl_category",
            "pip_m_category",
            "property_wealth",
            "tax_free_savings_income",
        ]
        assert manifest.required_columns == frozenset()
        # And the gross receipts microcosm#1550 stops writing, which the
        # current builds still carry (María's signature of 2026-11-10).
        assert set(manifest.reviewed_exclusions) == set(engine_derived) | {
            "self_employment_gross_receipts"
        }
        assert load_efrs_parity_known_gaps() == ()
        assert [
            gap.variable for gap in load_efrs_engine_derived_exclusions()
        ] == engine_derived
        assert manifest.reference["kind"] == "current_build"
        assert manifest.schema_version == 4
        assert manifest.required_build_stages == frozenset(
            {
                "frs_hmrc_spine_leaves",
                "frs_annual_income_spells",
                "geographic_expand",
                "spi_support_channel",
                "spi_income_band_donors",
                "hmrc_spi_income_spine",
                "cgt_support_split",
                "cgt_incidence_clone",
                "hmrc_cgt_gains_spine",
                "cgt_incidence_anchor",
                "cgt_residential_split",
                "hmrc_cgt_asset_type_spine",
                "salary_sacrifice",
                "student_loans",
                "private_school_attendance",
                "private_rent",
                "council_tax_localise",
                "was_wealth",
                "was_lisa",
                "isa_subscriptions",
                "uc_limited_capability",
                "state_pension_split",
                "uc_housing_costs_claim",
                "pip_points",
                "trading_allowance_receipts",
                "uc_new_claimant_draw",
                "company_cars",
                "regional_property_uprating",
                "high_value_home_support",
                "property_components",
                "property_purchases",
                "nts_bus_travel",
                "lcfs_consumption",
                # The TV licence inputs, drawn from the LCFS gate after
                # Pension Credit take-up (microcosm#2040).
                "tv_licence_holding",
                "etb_vat",
                "etb_services",
            }
        )
        assert RESTORED_REFERENCE_EFRS_REQUIRED_INPUTS == frozenset(
            {"charitable_investment_gifts", "gift_aid"}
        )

    def test_manifest_refuses_another_schema_or_reference(self, tmp_path) -> None:
        payload = {
            "schema_version": 4,
            "reference": {"kind": "current_build"},
            "candidate_evidence": {"tier": "frs"},
            "effective_mass_coverage": {
                "weight_source": "household_weight",
                "minimum_nondefault_mass_share": 1e-6,
                "reviewed_on": "2026-07-11",
                "rationale": "reviewed test floor",
            },
            "columns": {},
        }
        bad = tmp_path / "manifest.json"
        # No declared column is fine: the reference supplies the required
        # inputs, and the gate refuses an empty required set itself.
        bad.write_text(json.dumps(payload))
        assert load_uk_release_input_coverage_manifest(str(bad)).columns == ()
        bad.write_text(json.dumps({**payload, "schema_version": 3}))
        with pytest.raises(ValueError, match="schema_version must be 4"):
            load_uk_release_input_coverage_manifest(str(bad))
        bad.write_text(json.dumps({**payload, "reference": {"filename": "x.h5"}}))
        with pytest.raises(ValueError, match="reference.kind must be"):
            load_uk_release_input_coverage_manifest(str(bad))

    def test_distributional_family_requires_channel_denominator(self, tmp_path) -> None:
        source = (
            _REPO_ROOT
            / "packages"
            / "microcosm-build"
            / "src"
            / "microcosm"
            / "build"
            / "uk"
            / "release_input_coverage_manifest.json"
        )
        payload = json.loads(source.read_text(encoding="utf-8"))
        requirement = payload["family_coverage"]["hmrc_spi_income"][
            "effective_mass_requirements"
        ]["gift_aid"]
        requirement.pop("mass_share_denominator", None)
        bad = tmp_path / "missing_family_denominator.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="mass_share_denominator"):
            load_uk_release_input_coverage_manifest(str(bad))

    @pytest.mark.parametrize("tier", [None, "public"])
    def test_candidate_tier_must_be_present_and_ratified(
        self,
        tmp_path: Path,
        tier: str | None,
    ) -> None:
        source = (
            _REPO_ROOT
            / "packages"
            / "microcosm-build"
            / "src"
            / "microcosm"
            / "build"
            / "uk"
            / "release_input_coverage_manifest.json"
        )
        payload = json.loads(source.read_text(encoding="utf-8"))
        if tier is None:
            payload["candidate_evidence"].pop("tier", None)
        else:
            payload["candidate_evidence"]["tier"] = tier
        bad = tmp_path / "bad_candidate_tier.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="candidate_evidence.tier"):
            load_uk_release_input_coverage_manifest(str(bad))

    def test_receipted_family_requires_a_reason(self, tmp_path) -> None:
        payload = json.loads(_SHIPPED_MANIFEST.read_text(encoding="utf-8"))
        family = payload["family_coverage"]["hmrc_spi_income"]
        # The loader defaults an absent semantics key to mass_conserving.
        assert family.get("mass_change_semantics", "mass_conserving") == (
            "mass_conserving"
        )
        family.pop("required_mass_change_reason")
        bad = tmp_path / "receipted_without_reason.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="needs a reviewed"):
            load_uk_release_input_coverage_manifest(str(bad))

    def test_deferred_family_requires_restoration_status(self, tmp_path) -> None:
        payload = json.loads(_SHIPPED_MANIFEST.read_text(encoding="utf-8"))
        payload["family_coverage"]["hmrc_spi_income"]["status"] = (
            "deferred_until_restored"
        )
        payload["family_coverage"]["hmrc_spi_income"].pop("restoration_status", None)
        bad = tmp_path / "deferred_without_blocker.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="needs a restoration_status"):
            load_uk_release_input_coverage_manifest(str(bad))

    def test_required_family_stage_cannot_be_omitted(self) -> None:
        manifest = _manifest(
            (UKReleaseInputColumn("gift_aid", "required"),),
            family_coverage=_hmrc_family_coverage(),
        )

        with pytest.raises(ValueError, match="hmrc_spi_income"):
            assert_uk_release_input_coverage_build_stages((), manifest=manifest)

        result = assert_uk_release_input_coverage_build_stages(
            ("hmrc_spi_income_spine",),
            manifest=manifest,
        )
        assert result is None

    def test_canonical_producers_and_predecessors_satisfy_required_families(
        self,
    ) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        assert_uk_release_input_coverage_build_stages(
            tuple(manifest.required_build_stages), manifest=manifest
        )
        assert {
            "frs_hmrc_spine_leaves",
            "spi_support_channel",
            "spi_income_band_donors",
            "hmrc_spi_income_spine",
        } <= manifest.required_build_stages
        assert {"hmrc_spi_income", "hmrc_cgt_gains"}.isdisjoint(
            manifest.required_build_stages
        )
        assert "hmrc_cgt_gains" not in manifest.family_coverage
        assert all(
            "superseded_by" not in family
            for family in manifest.family_coverage.values()
        )

    @pytest.mark.parametrize(
        "missing_stage",
        [
            "frs_hmrc_spine_leaves",
            "spi_support_channel",
            "spi_income_band_donors",
            "hmrc_spi_income_spine",
            "student_loans",
        ],
    )
    def test_each_canonical_family_dependency_is_required(self, missing_stage) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        with pytest.raises(ValueError, match="hmrc_spi_income|student_loans"):
            assert_uk_release_input_coverage_build_stages(
                tuple(manifest.required_build_stages - {missing_stage}),
                manifest=manifest,
            )

    def test_deferred_family_stage_is_not_required(self) -> None:
        family = _hmrc_family_coverage()
        family["hmrc_spi_income"].update(
            {
                "status": "deferred_until_restored",
                "restoration_status": "blocked_pending_reviewed_frs_decomposition",
            }
        )
        manifest = _manifest(
            (_reviewed_gift_aid_exclusion(),),
            family_coverage=family,
        )

        assert_uk_release_input_coverage_build_stages((), manifest=manifest)
        assert manifest.required_build_stages == frozenset()

    def test_effective_mass_policy_rejects_zero_floor(self) -> None:
        with pytest.raises(ValueError, match=r"in \(0, 1\]"):
            UKEffectiveMassCoveragePolicy(minimum_nondefault_mass_share=0.0)

    def test_reviewed_exclusion_requires_tracking_note(self) -> None:
        with pytest.raises(ValueError, match="tracking note"):
            UKReleaseInputColumn(
                "property_income",
                "reviewed_exclusion",
                reason="not yet ported from enhanced FRS pipeline — pending review",
            )

    def test_engine_graph_drift_is_rejected(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        graph = set(manifest.declared_columns) - {"property_wealth"}
        with pytest.raises(ValueError, match="property_wealth"):
            assert_uk_release_input_coverage_manifest_current(
                engine=_StubEngine({}, graph)
            )

    def test_unresolvable_owning_entity_is_rejected(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()

        class _NoEntities(_StubEngine):
            def variable_entities(self, names):
                return {}

        with pytest.raises(ValueError, match="property_wealth"):
            assert_uk_release_input_coverage_manifest_current(
                engine=_NoEntities({}, set(manifest.declared_columns))
            )

    def test_manifest_cannot_exclude_a_restored_input(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        demoted = replace(
            manifest,
            columns=(
                *manifest.columns,
                UKReleaseInputColumn(
                    "charitable_investment_gifts",
                    "reviewed_exclusion",
                    reason="not yet ported from enhanced FRS pipeline — pending review",
                    tracking_note="Tracked in UK_COVERAGE_PROGRESS.md.",
                ),
            ),
        )
        with pytest.raises(ValueError, match="charitable_investment_gifts.*restored"):
            assert_uk_release_input_coverage_manifest_current(
                engine=_StubEngine({}, set(demoted.declared_columns)),
                manifest=demoted,
            )

    def test_manifest_pins_hmrc_source_contract_hash(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        families = {
            name: dict(family) for name, family in manifest.family_coverage.items()
        }
        families["hmrc_spi_income"]["source_manifest_sha256"] = "0" * 64
        drifted = replace(manifest, family_coverage=families)

        with pytest.raises(ValueError, match="changed without regenerating"):
            assert_uk_release_input_coverage_manifest_current(
                engine=_StubEngine({}, set(manifest.declared_columns)),
                manifest=drifted,
            )

    def test_manifest_candidate_tier_must_match_hmrc_source_lineage(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        families = {
            name: dict(family) for name, family in manifest.family_coverage.items()
        }
        families["hmrc_spi_income"]["base_candidate_tier"] = "cps-transfer"
        drifted = replace(manifest, family_coverage=families)

        with pytest.raises(ValueError, match="base_candidate_tier.*disagrees"):
            assert_uk_release_input_coverage_manifest_current(
                engine=_StubEngine({}, set(manifest.declared_columns)),
                manifest=drifted,
            )

    def test_deferred_family_columns_must_remain_reviewed_exclusions(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        families = {
            name: dict(family) for name, family in manifest.family_coverage.items()
        }
        families["hmrc_spi_income"]["status"] = "deferred_until_restored"

        with pytest.raises(ValueError, match="deferred distributional requirement"):
            assert_uk_release_input_coverage_manifest_current(
                engine=_StubEngine({}, set(manifest.declared_columns)),
                manifest=replace(manifest, family_coverage=families),
            )

    def test_promoted_family_columns_cannot_be_excluded(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        columns = (*manifest.columns, _reviewed_gift_aid_exclusion())

        with pytest.raises(ValueError, match="required_at_build"):
            assert_uk_release_input_coverage_manifest_current(
                engine=_StubEngine({}, {*manifest.declared_columns, "gift_aid"}),
                manifest=replace(manifest, columns=columns),
            )

    def test_loader_aliases_are_required_when_the_reference_carries_them(
        self,
    ) -> None:
        # The required inputs come from the reference (microcosm#1095): an
        # alias column the reference build carries is required of the
        # candidate like any other input, and no alias is ever excluded.
        manifest = load_uk_release_input_coverage_manifest()
        assert set(UK_LOADER_INPUT_ALIASES).isdisjoint(manifest.reviewed_exclusions)
        frame = _person_frame({"employment_income": np.asarray([0.0, 52_000.0])})
        result = uk_release_input_coverage_gate(
            frame,
            _StubEngine({name: 0.0 for name in UK_LOADER_INPUT_ALIASES}),
            reference_surface=reference_surface(*UK_LOADER_INPUT_ALIASES),
            manifest=_manifest(()),
        )
        assert not result.passed
        assert result.details["missing"] == sorted(
            set(UK_LOADER_INPUT_ALIASES) - {"employment_income"}
        )
        assert result.details["required_from_reference"] == len(UK_LOADER_INPUT_ALIASES)

    def test_engine_derived_exclusions_are_the_only_excluded_overrides(self) -> None:
        manifest = load_uk_release_input_coverage_manifest()
        # The exceptions are declared: property_wealth, whose persisted copy
        # overrides the engine's component sum and is never uprated, so the
        # release leaves it to the formula (microcosm#1106), and
        # tax_free_savings_income, the engine's sum of the ISA interest the
        # additive contract stores apart (microcosm#1360). Every other
        # formula-owned override the reference carries is required.
        #
        # The PIP categories are engine-derived since the enhanced FRS: its
        # engine (2.89.0) read them as plain inputs, but the pinned engine
        # derives them from the points the release stores (microcosm#1095, P1).
        since_reference = {"pip_dl_category", "pip_m_category"}
        engine_derived = {gap.variable for gap in load_efrs_engine_derived_exclusions()}
        assert engine_derived == (
            {
                "is_severely_disabled_for_benefits",
                "property_wealth",
                "tax_free_savings_income",
            }
            | since_reference
        )
        from policyengine_uk import CountryTaxBenefitSystem

        variables = CountryTaxBenefitSystem().variables
        assert not any(variables[name].is_input_variable() for name in since_reference)
        # Beside them, the one input retired since the current builds.
        assert set(manifest.reviewed_exclusions) == engine_derived | {
            "self_employment_gross_receipts"
        }

    def test_live_uk_adapter_recognises_loader_aliases(self) -> None:
        engine = PolicyEngineUKCoverageEngine()
        assert set(UK_LOADER_INPUT_ALIASES) <= set(engine.variables())
        defaults = engine.default_values(UK_LOADER_INPUT_ALIASES)
        assert defaults == {name: 0 for name in UK_LOADER_INPUT_ALIASES}
        assert engine.variable_entities(UK_LOADER_INPUT_ALIASES) == {
            name: "person" for name in UK_LOADER_INPUT_ALIASES
        }

    def test_live_uk_adapter_recognises_formula_owned_overrides(self) -> None:
        engine = PolicyEngineUKCoverageEngine()
        names = ("state_pension_reported", "student_loan_repayments")
        assert set(names) <= set(engine.variables())
        assert engine.variable_entities(names) == {
            "state_pension_reported": "person",
            "student_loan_repayments": "person",
        }
        assert engine.default_values(names) == {
            "state_pension_reported": 0,
            "student_loan_repayments": 0,
        }


def test_coverage_engine_resolves_enum_domains_for_the_release_cut() -> None:
    """The certifier arms this engine; the terminal enum gates read it."""

    from microcosm.build.uk_runtime.release_input_coverage import (
        PolicyEngineUKCoverageEngine,
    )

    engine = PolicyEngineUKCoverageEngine()
    plans = engine.enum_domain("student_loan_plan")
    combinations = engine.enum_domain("uc_deduction_combination")
    assert {"NONE", "PLAN_1", "PLAN_2"} <= set(plans.__members__)
    assert {"NONE", "ADVANCE_ONLY", "ALL_THREE"} <= set(combinations.__members__)
    with pytest.raises(ValueError, match="Unknown PolicyEngine-UK variable"):
        engine.enum_domain("not_a_variable")
