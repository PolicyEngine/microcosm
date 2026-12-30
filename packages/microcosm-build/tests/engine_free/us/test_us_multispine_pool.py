"""Tests split from packages/microcosm-build/tests/test_us_multispine_pool.py."""

# ruff: noqa: F403, F405
from microcosm.build.check_run import StageBlockedError
from microcosm.build.us_runtime import spine_agreement as spine_agreement_module
from microcosm.build.us_runtime.education_tuition import EDUCATION_FACTS
from test_support.microcosm_build.us_multispine_pool import *
from test_support.microcosm_build.us_pool_check_run import open_pool_check_run


@pytest.mark.parametrize("tail_index", [2, 3])
def test_source_overlap_finalizer_checks_retirement_copies(tail_index) -> None:
    before = _overlap_person_table()
    targets = [
        "traditional_ira_contributions_desired",
        "self_employed_pension_contributions_desired",
    ]
    before.loc[2, "person_support_clone_index"] = tail_index
    before.loc[2, targets] = before.loc[1, targets]
    after = before.copy()
    after.loc[0, targets] = 42.0
    operator = "with_us_retirement_contribution_inputs"
    finalize = multispine_pool_module._finalize_source_overlap_output
    finalized, receipt = finalize(before, after, operator_name=operator)
    pd.testing.assert_frame_equal(finalized, after, check_exact=True)
    assert receipt["passed"]
    for target in targets:
        assert (
            finalized.loc[[2], target].to_numpy().tobytes()
            == before.loc[[1], target].to_numpy().tobytes()
        )
        detail = receipt["targets"][f"person.{target}"]
        assert detail["action"] == "consume_only_byte_exact_noop"
        assert detail["verified_rows"] == 3
        for index in (1, 2):
            changed = after.copy()
            changed.loc[index, target] += 1
            with pytest.raises(ValueError, match=f"{target}.*byte identity"):
                finalize(before, changed, operator_name=operator)
        broken = before.copy()
        broken.loc[2, target] += 1
        with pytest.raises(ValueError, match=f"{target}.*clone-1 inheritance"):
            finalize(broken, broken, operator_name=operator)


@pytest.mark.parametrize("mutation", ["value", "dtype"])
def test_source_overlap_finalizer_rejects_education_tuition_write(
    mutation: str,
) -> None:
    before = _overlap_person_table()
    after = before.copy(deep=True)
    if mutation == "value":
        after.loc[0, "qualified_tuition_expenses"] += 1.0
    else:
        after["qualified_tuition_expenses"] = after[
            "qualified_tuition_expenses"
        ].astype(np.float32)

    with pytest.raises(ValueError, match="qualified_tuition_expenses.*byte identity"):
        multispine_pool_module._finalize_source_overlap_output(
            before,
            after,
            operator_name="with_us_education_inputs",
        )


def test_source_overlap_finalizer_keeps_education_facts_on_copies() -> None:
    before = _overlap_person_table()
    copies = before["person_support_clone_index"].to_numpy() > 0
    assert copies.any() and not copies.all()
    for fact in EDUCATION_FACTS:
        before[fact] = pd.array([None] * len(before), dtype="boolean")
        before.loc[copies, fact] = np.arange(copies.sum()) % 2 == 0
    after = before.copy()
    for fact in EDUCATION_FACTS:
        after[fact] = after[fact].fillna(True).to_numpy(dtype=bool)
    operator = "with_us_education_inputs"
    finalize = multispine_pool_module._finalize_source_overlap_output
    _, receipt = finalize(before, after, operator_name=operator)
    row = before.index[copies][0]
    for fact in EDUCATION_FACTS:
        assert receipt["targets"][f"person.{fact}"] == {
            "action": "keep_placed_values_on_copies",
            "verified_rows": int(copies.sum()),
        }
        changed = after.copy()
        changed.loc[row, fact] = not changed.loc[row, fact]
        for broken in (changed, after.drop(columns=fact)):
            with pytest.raises(ValueError, match=f"{fact} changed on copies"):
                finalize(before, broken, operator_name=operator)
        # Text and numbers are not facts, even where they read as true.
        for wrong in ("True", 1):
            changed = after.astype({fact: object})
            changed.loc[row, fact] = wrong
            with pytest.raises(ValueError, match=f"{fact} changed on copies"):
                finalize(before, changed, operator_name=operator)
        with pytest.raises(ValueError, match=f"{fact} changed on copies"):
            finalize(before.drop(columns=fact), after, operator_name=operator)


def test_postclone_chain_receipts_education_tuition_passthrough_noop() -> None:
    asec = _source_frame()
    asec_tables = {entity: asec.table(entity).copy() for entity in asec.entities}
    asec_tables["person"]["PERIDNUM"] = ["asec-1", "asec-2"]
    asec_tables["person"]["qualified_tuition_expenses"] = np.asarray(
        [125.5, -0.0], dtype=np.float64
    )
    asec = Frame(
        asec_tables,
        asec.schema,
        {"household": asec.weights_for("household")},
        asec.strata,
    )
    acs = _source_frame(offset=100.0)
    assembled = assemble_spines(
        {"asec": asec, "acs": acs},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    cloned = clone_us_frame_for_puf_support(assembled)
    # The primary draw sets every fact on the copies before this step.
    people = cloned.table("person")
    copies = people["person_support_clone_index"] > 0
    cloned = _replace_person(
        cloned, people.assign(**dict.fromkeys(EDUCATION_FACTS, copies))
    )

    def education(available: Frame) -> Frame:
        person = available.table("person").copy()
        person["educational_assistance"] = 0.0
        return _replace_person(available, person)

    completed = multispine_pool_module._run_source_operator_chain(
        cloned,
        phase="post_clone",
        operator_names=("with_us_education_inputs",),
        operators={"with_us_education_inputs": education},
        output_families={
            "education_inputs": {
                "person": frozenset({"educational_assistance"}),
            }
        },
    )

    source = cloned.table("person")["qualified_tuition_expenses"]
    observed = completed.frame.table("person")["qualified_tuition_expenses"]
    assert observed.dtype == source.dtype
    assert observed.to_numpy().tobytes() == source.to_numpy().tobytes()
    suboperator = completed.receipt["suboperators"][0]
    assert suboperator["output_columns"] == {"person": ["educational_assistance"]}
    overlap = suboperator["overlap_ownership"]
    assert overlap["targets"]["person.qualified_tuition_expenses"]["action"] == (
        "consume_only_byte_exact_noop"
    )


def test_postclone_chain_rejects_education_omitting_tuition_passthrough() -> None:
    asec = _source_frame()
    asec_tables = {entity: asec.table(entity).copy() for entity in asec.entities}
    asec_tables["person"]["PERIDNUM"] = ["asec-1", "asec-2"]
    asec_tables["person"]["qualified_tuition_expenses"] = np.asarray(
        [125.5, -0.0], dtype=np.float64
    )
    asec = Frame(
        asec_tables,
        asec.schema,
        {"household": asec.weights_for("household")},
        asec.strata,
    )
    acs = _source_frame(offset=100.0)
    cloned = clone_us_frame_for_puf_support(
        assemble_spines(
            {"asec": asec, "acs": acs},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )
    )

    def education_omitting_passthrough(available: Frame) -> Frame:
        person = available.table("person").drop(columns="qualified_tuition_expenses")
        person["educational_assistance"] = 0.0
        return _replace_person(available, person)

    with pytest.raises(
        ValueError,
        match="education overlap target.*qualified_tuition_expenses.*absent",
    ):
        multispine_pool_module._run_source_operator_chain(
            cloned,
            phase="post_clone",
            operator_names=("with_us_education_inputs",),
            operators={
                "with_us_education_inputs": education_omitting_passthrough,
            },
            output_families={
                "education_inputs": {
                    "person": frozenset({"educational_assistance"}),
                }
            },
        )


def test_full_operator_path_is_ordered_and_keeps_simulation_out_of_pool() -> None:
    order: list[str] = []
    impute = _operator(
        "impute",
        order,
        lambda person: person.__setitem__("transferred", person["age"]),
    )
    derive = _operator(
        "derive",
        order,
        lambda person: person.__setitem__("derived", person["transferred"] * 2),
    )
    seed = _operator(
        "seed",
        order,
        lambda person: person.__setitem__("seeded", person["age"] >= 40),
    )
    simulate = _operator(
        "simulate",
        order,
        lambda person: person.__setitem__("ssi", person["derived"]),
    )

    result = run_multispine_pool_path(
        _source_frame(),
        _source_frame(),
        impute=impute,
        derive=derive,
        seed=seed,
        simulate=simulate,
        agreement_gate=lambda frame: spine_agreement_gate(
            frame,
            registry=_fixture_registry(),
        ),
    )

    assert tuple(["assemble", "clone", *order, "agreement"]) == POOL_OPERATOR_ORDER
    assert order == ["impute", "derive", "seed", "simulate"]
    assert result.agreement_gate.passed
    assert result.simulation_ready
    assert "ssi" not in result.frame.table("person")
    assert result.assembly_receipt["channels"] == ["asec", "acs"]
    assert result.assembly_receipt["native_row_counts"]["person"] == {
        "asec": 2,
        "acs": 2,
    }
    assert result.provenance_counts["person"] == {
        "rows": 8,
        "by_source_channel": {"asec": 4, "acs": 4},
        "by_clone_index": {"0": 4, "1": 4},
        "by_source_channel_and_clone_index": {
            "asec": {"0": 2, "1": 2},
            "acs": {"0": 2, "1": 2},
        },
    }
    assert result.stage_receipts == {
        "impute": {"operator": "impute"},
        "derive": {"operator": "derive"},
        "seed": {"operator": "seed"},
        "simulate": {"operator": "simulate"},
    }


def test_pool_checkpoint_callbacks_capture_each_fixed_boundary() -> None:
    order: list[str] = []
    checkpoints: list[MultispinePoolCheckpoint] = []

    result = run_multispine_pool_path(
        _source_frame(),
        _source_frame(),
        **_fixture_pool_operators(order),
        agreement_gate=lambda _frame: GateResult("fixture", True),
        checkpoint=checkpoints.append,
    )

    assert tuple(item.stage for item in checkpoints) == POOL_CHECKPOINT_STAGE_ORDER
    assert checkpoints[0].stage_receipts == {}
    assert set(checkpoints[1].stage_receipts) == {"impute"}
    assert set(checkpoints[2].stage_receipts) == {
        "impute",
        "derive",
        "seed",
        "simulate",
    }
    assert checkpoints[0].simulation_frame is None
    assert checkpoints[1].simulation_frame is None
    assert checkpoints[2].simulation_frame is not None
    assert "transferred" not in checkpoints[0].frame.table("person")
    assert "transferred" in checkpoints[1].frame.table("person")
    assert "ssi" not in checkpoints[2].frame.table("person")
    assert "ssi" in checkpoints[2].simulation_frame.table("person")
    for checkpoint in checkpoints:
        assert checkpoint.assembly_receipt == result.assembly_receipt


def test_pool_checkpoint_emission_requires_qbi_receipt() -> None:
    order: list[str] = []
    operators = _fixture_pool_operators(order)
    operators["derive"] = _operator(
        "derive",
        order,
        lambda person: person.__setitem__(
            "derived",
            person["transferred"] * 2,
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "multispine pool simulated checkpoint emission: derive receipt "
            "has no QBI reconciliation object"
        ),
    ):
        run_multispine_pool_path(
            _source_frame(),
            _source_frame(),
            **operators,
            agreement_gate=lambda _frame: GateResult("fixture", True),
            checkpoint=lambda _checkpoint: None,
        )


def test_legacy_runtime_qbi_route_rejects_present_stacked_none() -> None:
    with pytest.raises(
        ValueError,
        match="legacy checkpoint used the stacked derive receipt route",
    ):
        multispine_pool_module._qbi_receipt_from_stage_receipts(
            {
                "derive": {
                    "qbi_input_reconciliation": {"fixture": "legacy"},
                    "pool_derivation": None,
                }
            },
            boundary="ambiguous legacy QBI route test",
        )


def test_pool_simulated_resume_rejects_forged_qbi_receipt() -> None:
    checkpoints: list[MultispinePoolCheckpoint] = []
    run_multispine_pool_path(
        _source_frame(),
        _source_frame(),
        **_fixture_pool_operators([]),
        agreement_gate=lambda _frame: GateResult("fixture", True),
        checkpoint=checkpoints.append,
    )
    simulated = checkpoints[-1]
    stage_receipts = copy.deepcopy(simulated.stage_receipts)
    stage_receipts["derive"]["qbi_input_reconciliation"]["sha256"] = "0" * 64
    forged = MultispinePoolCheckpoint(
        stage="simulated",
        frame=simulated.frame,
        assembly_receipt=simulated.assembly_receipt,
        stage_receipts=stage_receipts,
        simulation_frame=simulated.simulation_frame,
        qbi_transition_authority_sha256=(simulated.qbi_transition_authority_sha256),
    )

    with pytest.raises(
        ValueError,
        match=(
            "multispine pool simulated checkpoint resume: QBI reconciliation "
            "receipt SHA-256"
        ),
    ):
        run_multispine_pool_path(
            None,
            None,
            **_fixture_pool_operators([]),
            agreement_gate=lambda _frame: GateResult("fixture", True),
            resume=forged,
        )


def test_pool_simulated_resume_rejects_reissued_qbi_receipt() -> None:
    checkpoints: list[MultispinePoolCheckpoint] = []
    run_multispine_pool_path(
        _source_frame(),
        _source_frame(),
        **_fixture_pool_operators([]),
        agreement_gate=lambda _frame: GateResult("fixture", True),
        checkpoint=checkpoints.append,
    )
    simulated = checkpoints[-1]
    persistent_person = simulated.frame.table("person").copy()
    persistent_person["non_qualified_dividend_income"] = 100.0
    persistent_person["qualified_bdc_income"] = 50.0
    persistent = _replace_person(simulated.frame, persistent_person)
    simulation_person = simulated.simulation_frame.table("person").copy()
    simulation_person["non_qualified_dividend_income"] = 100.0
    simulation_person["qualified_bdc_income"] = 50.0
    simulation = _replace_person(simulated.simulation_frame, simulation_person)
    receipts = copy.deepcopy(simulated.stage_receipts)
    receipts["derive"]["qbi_input_reconciliation"] = (
        us_qbi_reconciliation_change_receipt(persistent, persistent)
    )
    forged = MultispinePoolCheckpoint(
        stage="simulated",
        frame=persistent,
        assembly_receipt=simulated.assembly_receipt,
        stage_receipts=receipts,
        simulation_frame=simulation,
        qbi_transition_authority_sha256=(simulated.qbi_transition_authority_sha256),
    )

    with pytest.raises(
        ValueError,
        match="independently carried transition authority",
    ):
        run_multispine_pool_path(
            None,
            None,
            **_fixture_pool_operators([]),
            agreement_gate=lambda _frame: GateResult("fixture", True),
            resume=forged,
        )


def test_fresh_pool_path_rejects_missing_source_frames() -> None:
    with pytest.raises(
        TypeError,
        match="Fresh multispine pool builds require ASEC and ACS Frames",
    ):
        run_multispine_pool_path(
            None,
            None,
            **_fixture_pool_operators([]),
            agreement_gate=lambda _frame: GateResult("fixture", True),
        )


@pytest.mark.parametrize(
    ("resume_stage", "expected_order", "expected_checkpoints"),
    (
        (
            "assembled",
            ["impute", "derive", "seed", "simulate"],
            ["transferred", "simulated"],
        ),
        ("transferred", ["derive", "seed", "simulate"], ["simulated"]),
        ("simulated", [], []),
    ),
)
def test_pool_resume_skips_completed_stages_and_reruns_gate(
    resume_stage: str,
    expected_order: list[str],
    expected_checkpoints: list[str],
) -> None:
    baseline_order: list[str] = []
    checkpoints: list[MultispinePoolCheckpoint] = []
    baseline = run_multispine_pool_path(
        _source_frame(),
        _source_frame(),
        **_fixture_pool_operators(baseline_order),
        agreement_gate=lambda _frame: GateResult("baseline_gate", True),
        checkpoint=checkpoints.append,
    )
    resume = next(item for item in checkpoints if item.stage == resume_stage)

    resumed_order: list[str] = []
    resumed_checkpoints: list[MultispinePoolCheckpoint] = []
    gate_frames: list[Frame] = []

    def fresh_gate(frame: Frame) -> GateResult:
        gate_frames.append(frame)
        return GateResult("fresh_resume_gate", True)

    resumed = run_multispine_pool_path(
        _source_frame(offset=1_000.0),
        _source_frame(offset=2_000.0),
        **_fixture_pool_operators(resumed_order),
        agreement_gate=fresh_gate,
        checkpoint=resumed_checkpoints.append,
        resume=resume,
    )

    assert resumed_order == expected_order
    assert [item.stage for item in resumed_checkpoints] == expected_checkpoints
    assert len(gate_frames) == 1
    assert resumed.agreement_gate.name == "fresh_resume_gate"
    assert resumed.assembly_receipt == baseline.assembly_receipt
    assert resumed.provenance_counts == baseline.provenance_counts
    assert resumed.stage_receipts == baseline.stage_receipts
    for entity in baseline.frame.entities:
        pd.testing.assert_frame_equal(
            resumed.frame.table(entity),
            baseline.frame.table(entity),
            check_exact=True,
        )


def test_agreement_failures_remain_batched_in_terminal_result() -> None:
    order: list[str] = []

    def imputed(person: pd.DataFrame) -> None:
        person["transferred"] = person["measured"]

    def derived(person: pd.DataFrame) -> None:
        person["derived"] = person["transferred"]

    def seeded(person: pd.DataFrame) -> None:
        person["seeded"] = person["measured"] > 0

    def simulated(person: pd.DataFrame) -> None:
        person["ssi"] = person["measured"]

    result = run_multispine_pool_path(
        _source_frame(),
        _source_frame(offset=99.0),
        impute=_operator("impute", order, imputed),
        derive=_operator("derive", order, derived),
        seed=_operator("seed", order, seeded),
        simulate=_operator("simulate", order, simulated),
        agreement_gate=lambda frame: spine_agreement_gate(
            frame,
            registry=_fixture_registry(),
        ),
    )

    assert not result.agreement_gate.passed
    assert not result.simulation_ready
    assert len(result.agreement_gate.failures) >= 3
    assert result.agreement_gate.details["tolerances"] == {
        "incidence_ratio_bounds": [0.8, 1.25],
        "max_quantile_envelope_distance": 0.25,
        "max_categorical_total_variation_distance": 0.25,
    }
    assert order == ["impute", "derive", "seed", "simulate"]


def test_operator_metadata_drop_surfaces_assembly_receipt_error() -> None:
    def no_op(frame: Frame) -> PoolStageOutput:
        return PoolStageOutput(frame)

    def drop_receipt(frame: Frame) -> PoolStageOutput:
        person = frame.table("person").copy()
        return PoolStageOutput(_replace_person(frame, person, metadata=False))

    with pytest.raises(
        ValueError,
        match="multispine pool derive output:.*no assembly manifest",
    ):
        run_multispine_pool_path(
            _source_frame(),
            _source_frame(),
            impute=no_op,
            derive=drop_receipt,
            seed=no_op,
            simulate=no_op,
            agreement_gate=lambda _frame: GateResult("fixture", True),
        )


def test_clone_safe_id_violation_surfaces_assembly_error() -> None:
    oversized = PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID + 1
    asec = _source_frame()
    tables = {entity: asec.table(entity).copy() for entity in asec.entities}
    tables["person"].loc[0, "person_id"] = oversized
    asec = Frame(
        tables,
        asec.schema,
        {"household": asec.weights_for("household")},
        asec.strata,
    )

    def unreachable(_frame: Frame) -> PoolStageOutput:
        raise AssertionError("Assembly violations must precede every operator.")

    with pytest.raises(ValueError, match="Spine 'asec'.*clone-safe bound"):
        run_multispine_pool_path(
            asec,
            _source_frame(),
            impute=unreachable,
            derive=unreachable,
            seed=unreachable,
            simulate=unreachable,
        )


def test_pool_transfer_plan_extends_legacy_except_receipted_asset_deferrals() -> None:
    legacy = declared_acs_transfer_target_families()
    pool = pool_transfer_target_families()
    deferred = frozenset(POOL_DEFERRED_TRANSFER_INPUTS)

    assert deferred == {
        "bank_account_assets",
        "bond_assets",
        "stock_assets",
    }

    for entity, families in legacy.items():
        for family, columns in families.items():
            assert pool[entity][family] == tuple(
                column for column in columns if column not in deferred
            )

    owners: dict[str, tuple[str, str]] = {}
    for entity, families in pool.items():
        for family, columns in families.items():
            for column in columns:
                assert column not in owners, (
                    f"{column} is duplicated by {owners[column]} and {(entity, family)}"
                )
                owners[column] = (entity, family)

    assert owners["takes_up_medicare_if_eligible"] == (
        "person",
        "source_operator_medicare_take_up",
    )
    assert owners["receives_housing_assistance"] == (
        "spm_unit",
        "source_operator_housing_inputs",
    )
    assert owners["immigration_status_str"] == (
        "person",
        "source_operator_immigration",
    )
    assert owners["hours_worked_last_week"] == (
        "person",
        "model_required_numeric",
    )
    assert owners["weekly_hours_worked_before_lsr"] == (
        "person",
        "source_operator_hours_worked",
    )
    assert owners["receives_tanf"] == (
        "spm_unit",
        "model_required_boolean",
    )
    assert owners["takes_up_wic_if_eligible"] == (
        "person",
        "source_operator_wic_claim",
    )
    assert owners["receives_snap"] == (
        "spm_unit",
        "model_required_boolean",
    )
    assert owners["receives_wic"] == (
        "person",
        "model_required_boolean",
    )
    assert owners["strike_benefits"] == (
        "person",
        "source_operator_cps_carried",
    )
    assert POOL_OPERATOR_CONTRACTS["derive_us_cps_carried_inputs"].phases == (
        "pre_clone",
    )
    assert "weeks_worked" not in owners
    assert "medicare_part_b_premiums_reported" not in owners
    assert "has_marketplace_health_coverage" not in owners

    target_names = sorted(owners)
    assert len(target_names) == 125
    assert (
        hashlib.sha256(("\n".join(target_names) + "\n").encode()).hexdigest()
        == "4bd97c3f8c794abaded5ed8bfbfe390a2d2e8d65e877ae1398c91c59ed381bb8"
    )


def test_pool_transfer_plan_partitions_at_the_declared_producer_boundary() -> None:
    def keys(target_families):
        return {
            (entity, family, target)
            for entity, families in target_families.items()
            for family, targets in families.items()
            for target in targets
        }

    full = keys(pool_transfer_target_families())
    early = keys(pool_pre_clone_gap_fill_target_families())
    late = keys(pool_post_puf_transfer_target_families())
    puf_producers = keys(pool_post_puf_puf_producer_target_families())
    source_producers = keys(pool_post_puf_source_producer_target_families())

    assert len(early) == 51
    assert len(late) == 74
    assert early.isdisjoint(late)
    assert early | late == full
    assert len(puf_producers) == 51
    assert len(source_producers) == 32
    assert len(puf_producers & source_producers) == 9
    assert puf_producers | source_producers == late
    assert ("person", "source_operator_cps_carried", "strike_benefits") in early
    assert ("person", "puf_tax_itemization", "taxable_federal_pension_income") in early
    assert ("person", "model_required_boolean", "is_pregnant") in late
    assert (
        "tax_unit",
        "puf_tax_itemization",
        "health_savings_account_ald",
    ) in late
    assert (
        "tax_unit",
        "puf_tax_itemization",
        "health_savings_account_ald",
    ) in puf_producers
    assert (
        "person",
        "model_required_boolean",
        "is_pregnant",
    ) in source_producers
    assert (
        "person",
        "puf_tax_itemization",
        "qualified_tuition_expenses",
    ) not in source_producers


def test_pool_input_surface_contains_only_placed_education_inputs() -> None:
    from microcosm.build.us_runtime.education_tuition import (
        EDUCATION_FACTS,
        EDUCATION_TOTALS,
        TUITION,
    )

    surface = {entry.variable: entry.entity for entry in pool_input_surface()}
    assert set(EDUCATION_TOTALS).isdisjoint(surface)
    for name in (TUITION, *EDUCATION_FACTS):
        assert surface[name] == "person"


def test_pool_input_surface_normalizes_all_four_source_registries() -> None:
    surface = pool_input_surface()
    by_name = {entry.variable: entry for entry in surface}

    assert len(surface) == len(by_name) == 154  # includes the derived disability subset
    assert [entry.variable for entry in surface] == sorted(by_name)
    assert Counter(
        provenance for entry in surface for provenance in entry.provenance
    ) == Counter(
        {
            "pool_transfer_target_families": 125,
            "derived_disability_subset": 1,
            "POOL_DEFERRED_TRANSFER_INPUTS": 3,
            "PRIMARY_QRF_TARGET_ORDER": 65,
            # takes_up_part_d_lis_if_eligible is the 23rd.
            "load_take_up_contract": 23,
        }
    )
    assert by_name["bank_account_assets"] == PoolInputSurfaceEntry(
        variable="bank_account_assets",
        entity="person",
        family="deferred_asset",
        provenance=("POOL_DEFERRED_TRANSFER_INPUTS",),
    )
    assert by_name["real_estate_taxes"] == PoolInputSurfaceEntry(
        variable="real_estate_taxes",
        entity="person",
        family="primary_puf_qrf_nontransfer",
        provenance=("PRIMARY_QRF_TARGET_ORDER",),
    )
    assert by_name["strike_benefits"] == PoolInputSurfaceEntry(
        variable="strike_benefits",
        entity="person",
        family="source_operator_cps_carried",
        provenance=("pool_transfer_target_families",),
    )
    assert by_name["first_home_mortgage_balance"] == PoolInputSurfaceEntry(
        variable="first_home_mortgage_balance",
        entity="tax_unit",
        family="puf_tax_itemization",
        provenance=(
            "pool_transfer_target_families",
            "PRIMARY_QRF_TARGET_ORDER",
        ),
    )
    assert by_name["takes_up_housing_assistance_if_eligible"] == (
        PoolInputSurfaceEntry(
            variable="takes_up_housing_assistance_if_eligible",
            entity="spm_unit",
            family="benefit_participation",
            provenance=(
                "pool_transfer_target_families",
                "load_take_up_contract",
            ),
        )
    )
    assert by_name["takes_up_aca_if_eligible"] == PoolInputSurfaceEntry(
        variable="takes_up_aca_if_eligible",
        entity="tax_unit",
        family="take_up_out_of_scope",
        provenance=("load_take_up_contract",),
    )
    for variable in ("receives_tanf", "receives_snap"):
        assert by_name[variable] == PoolInputSurfaceEntry(
            variable=variable,
            entity="spm_unit",
            family="model_required_boolean",
            provenance=("pool_transfer_target_families",),
        )
    assert by_name["receives_wic"] == PoolInputSurfaceEntry(
        variable="receives_wic",
        entity="person",
        family="model_required_boolean",
        provenance=("pool_transfer_target_families",),
    )
    assert {
        "has_marketplace_health_coverage",
        "medicare_part_b_premiums_reported",
        "schedule_d_capital_gain_distributions",
    }.isdisjoint(by_name)
    assert "has_marketplace_health_coverage_at_interview" in by_name


def test_pool_input_surface_rejects_conflicting_registry_entities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        multispine_pool_module,
        "POOL_DEFERRED_TRANSFER_INPUTS",
        {
            **POOL_DEFERRED_TRANSFER_INPUTS,
            "takes_up_housing_assistance_if_eligible": {"entity": "person"},
        },
    )

    with pytest.raises(
        ValueError,
        match="takes_up_housing_assistance_if_eligible.*conflicting entities",
    ):
        pool_input_surface()


def test_pool_input_surface_rejects_primary_qrf_target_without_entity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        multispine_pool_module,
        "PUF_TAX_DETAIL_PERSON_OUTPUTS",
        (*multispine_pool_module.PUF_TAX_DETAIL_PERSON_OUTPUTS, "orphan_qrf_target"),
    )

    with pytest.raises(
        ValueError,
        match="orphan_qrf_target.*no declared entity",
    ):
        pool_input_surface()


def test_ssi_static_dependency_closure_matches_pinned_engine_graph() -> None:
    closure = pool_ssi_dependency_closure(_installed_variable_metadata_index())

    assert closure.engine_version == POOL_SSI_DEPENDENCY_CONTRACT.engine_version
    assert closure.root == "ssi"
    # policyengine-us 2.145.3 computes SSI and Medicaid deeming month by month
    # (policyengine-us 2.144.2), so the closure grew from 54 input leaves, 63
    # formulas and 187 edges on 2.2.1. It has 983, 2,888 and 11,456 on
    # 2.247.2, up from 974, 2,851 and 11,348 on 2.239.23. The nine new leaves
    # come two ways. Five inputs for an earlier unemployment benefit year come
    # through SSI's unearned income. The other four come through the Social
    # Security COLA means test: other miscellaneous deductions, Nebraska's
    # child care hours, and the two inputs that link a spouse or partner to
    # the household head.
    assert len(closure.input_leaves) == 983
    assert len(closure.formula_nodes) == 2888
    assert len(closure.edges) == 11456
    assert closure.sha256 == POOL_SSI_DEPENDENCY_CONTRACT.sha256
    # Every leaf of the 2.2.1 closure is still read.
    assert set(closure.input_leaves) >= {
        "age",
        "alimony_income",
        "bank_account_assets",
        "bond_assets",
        "child_support_received",
        "disability_benefits",
        "employment_income_before_lsr",
        "financial_assistance",
        "gi_cash_assistance",
        "immigration_status_str",
        "is_blind",
        "is_full_time_college_student",
        "is_separated",
        "keogh_distributions",
        "meets_ssi_disability_criteria",
        "non_qualified_dividend_income",
        "own_children_in_household",
        "qualified_dividend_income",
        "rental_income",
        "self_employment_income_before_lsr",
        "social_security_dependents",
        "social_security_disability",
        "social_security_retirement",
        "social_security_survivors",
        "ssi_lives_in_another_persons_household",
        "ssi_lives_in_medical_treatment_facility",
        "ssi_medicaid_pays_majority_of_care",
        "ssi_others_pay_all_meals",
        "ssi_qualifying_quarters_earnings",
        "ssi_receives_food_from_others",
        "ssi_receives_outside_shelter_support",
        "ssi_receives_shelter_from_others_in_household",
        "ssi_shelter_support_value",
        "sstb_self_employment_income_before_lsr",
        "stock_assets",
        "survivor_benefits",
        "takes_up_ssi_if_eligible",
        "tax_exempt_401k_distributions",
        "tax_exempt_403b_distributions",
        "tax_exempt_interest_income",
        "tax_exempt_ira_distributions",
        "tax_exempt_private_pension_income",
        "tax_exempt_public_pension_income",
        "tax_exempt_sep_distributions",
        "taxable_401k_distributions",
        "taxable_403b_distributions",
        "taxable_interest_income",
        "taxable_ira_distributions",
        "taxable_private_pension_income",
        "taxable_public_pension_income",
        "taxable_sep_distributions",
        "unemployment_compensation",
        "veterans_benefits",
        "workers_compensation",
    }


def test_remaining_stage_manifest_covers_every_derive_read() -> None:
    manifest = pool_remaining_stage_input_manifest(_installed_variable_metadata_index())
    derive = [entry for entry in manifest if entry.stage == "derive"]
    by_consumer = {
        consumer: {
            (entry.entity, entry.variable)
            for entry in derive
            if entry.consumer == consumer
        }
        for consumer in {entry.consumer for entry in derive}
    }

    assert by_consumer == {
        "prepare_stacked_tail_derivation": {
            ("person", "person_support_clone_index"),
            ("person", "schedule_d_capital_gain_distributions"),
        },
        "_complete_schedule_d_input": {
            ("person", "long_term_capital_gains_before_response"),
            ("person", "non_sch_d_capital_gains"),
            ("person", "person_tax_unit_id"),
            ("person", "schedule_d_capital_gain_distributions"),
            ("tax_unit", "tax_unit_id"),
        },
        "with_us_qbi_input_reconciliation": {
            *{("person", variable) for variable in US_QBI_OUTPUT_COLUMNS},
            ("person", "self_employment_income_before_lsr"),
            ("person", "partnership_income"),
            ("person", "s_corp_income"),
            ("person", "estate_income"),
            ("person", "non_qualified_dividend_income"),
            ("person", "age"),
            ("person", "SEMP"),
            ("person", "person_tax_unit_id"),
            ("person", "person_support_clone_index"),
            ("person", "person_support_channel"),
            ("person", "person_source_id"),
            ("person", "person_id"),
        },
    }
    qbi_entries = {
        entry.variable: entry
        for entry in derive
        if entry.consumer == "with_us_qbi_input_reconciliation"
    }
    # microcosm#1258: S corporation income is an ordinary transferred pool
    # input, provisioned exactly like the partnership share it sits beside;
    # the exact-zero universe provision is retired.
    assert qbi_entries["s_corp_income"] == PoolRemainingStageInput(
        stage="derive",
        consumer="with_us_qbi_input_reconciliation",
        entity="person",
        variable="s_corp_income",
        execution_scope="whole_pool",
        provision=qbi_entries["partnership_income"].provision,
        available_by="transferred",
    )
    assert qbi_entries["partnership_income"].provision.startswith("pool_input_surface:")
    assert all(entry.provision != "primary_puf_exact_zero_universe" for entry in derive)
    assert set(ACS_PUMS_EARNINGS_UNIVERSE_PERSON_INPUTS).issubset(
        {
            variable
            for entity, variable in by_consumer["with_us_qbi_input_reconciliation"]
            if entity == "person"
        }
    )


def test_remaining_stage_manifest_covers_seed_programs_and_structure() -> None:
    manifest = pool_remaining_stage_input_manifest(_installed_variable_metadata_index())
    seed = [entry for entry in manifest if entry.stage == "seed"]
    program_names = {
        program.variable
        for program in load_take_up_contract().programs
        if program.engine_class != "model_simulated"
        and program.populace_treatment != "model_simulated"
    }
    programs = [entry for entry in seed if entry.variable in program_names]

    assert len(programs) == len(program_names) == 23
    assert {entry.variable for entry in programs} == program_names
    assert Counter(entry.provision for entry in programs) == Counter(
        {
            "administrative_seed_or_preserved_input": 2,
            "transferred_or_preserved_input": 3,
            "preserved_input_or_disclosed_engine_default": 18,
        }
    )
    structural = {
        (entry.entity, entry.variable, entry.provision)
        for entry in seed
        if entry.variable not in program_names
    }
    assert structural == {
        *{
            (
                entity,
                f"{entity}_source_id",
                "assembly_support_source_identity",
            )
            for entity in (
                "person",
                "household",
                "tax_unit",
                "spm_unit",
                "family",
                "marital_unit",
            )
        },
        ("person", "age", "assembled_native_person_input"),
        ("person", "person_spm_unit_id", "frame_membership"),
        ("person", "person_tax_unit_id", "frame_membership"),
        ("person", "source_household_id", "optional_assembled_source_identity"),
        ("person", "source_person_id", "optional_assembled_source_identity"),
        ("person", "source_year", "optional_assembled_source_identity"),
        (
            "spm_unit",
            "<resolved_weight>",
            "frame_resolve_weights_from_household_weight",
        ),
        ("spm_unit", "spm_unit_id", "frame_entity_id"),
        (
            "tax_unit",
            "<resolved_weight>",
            "frame_resolve_weights_from_household_weight",
        ),
        ("tax_unit", "tax_unit_id", "frame_entity_id"),
    }


def test_remaining_stage_manifest_provisions_every_ssi_leaf_by_seed() -> None:
    index = _installed_variable_metadata_index()
    manifest = pool_remaining_stage_input_manifest(index)
    closure = pool_ssi_dependency_closure(index)
    leaves = [
        entry for entry in manifest if entry.consumer == "ssi_static_dependency_closure"
    ]

    assert len(leaves) == 983
    assert tuple(sorted(entry.variable for entry in leaves)) == closure.input_leaves
    assert Counter(entry.provision for entry in leaves) == Counter(
        {
            "assembled_native_person_input": 1,
            "materialized_pool_input_surface": 117,
            "seed_stage_program_contract": 6,
            "declared_deferred_null_input": 3,
            "declared_absent_engine_input": 856,
        }
    )
    transferred_complete = sum(
        entry.provision
        in {"assembled_native_person_input", "materialized_pool_input_surface"}
        for entry in leaves
    )
    deferred = sum(
        entry.provision == "declared_deferred_null_input" for entry in leaves
    )
    transferred_absent = len(leaves) - transferred_complete - deferred
    seeded_complete = transferred_complete + sum(
        entry.provision == "seed_stage_program_contract" for entry in leaves
    )
    seeded_absent = len(leaves) - seeded_complete - deferred
    # 32/33 rather than 33/34 since policyengine-us 1.824.5: the SSI student
    # earned-income exclusion reads meets_ssi_disability_criteria instead of the
    # generic is_disabled flag, so is_disabled - a materialized pool input -
    # left the SSI closure. is_disabled remains an engine input elsewhere.
    # 108/114 since policyengine-us 2.145.3 computes SSI deeming month by
    # month: the closure read 689 input leaves then, and reads 983 on 2.247.2,
    # most at their engine default. microcosm#776 materializes
    # years_since_us_entry, which the closure reads.
    # 116/122 on policyengine-us 2.239.23: five materialized interview-coverage
    # reports (CHAMPVA, Marketplace, other direct purchase, TRICARE and VA)
    # joined the closure and receives_snap left it. The leaves with no source,
    # which keep their engine default, rose from 572 to 849. On 2.247.2 nine
    # more joined it, so they rose to 858.
    # The two Lifetime Learning facts join the pool with the tuition change
    # (microcosm#253), and the closure reads both.
    assert (transferred_complete, deferred, transferred_absent) == (118, 3, 862)
    assert (seeded_complete, deferred, seeded_absent) == (124, 3, 856)
    assert all(
        entry.fallback is not None
        for entry in leaves
        if entry.provision
        in {
            "seed_stage_program_contract",
            "declared_deferred_null_input",
            "declared_absent_engine_input",
        }
    )


def test_remaining_stage_manifest_enumerates_every_simulation_projection_input() -> (
    None
):
    index = _installed_variable_metadata_index()
    manifest = pool_remaining_stage_input_manifest(index)
    projection = [
        entry for entry in manifest if entry.consumer == "_simulation_projection"
    ]

    assert len(projection) == POOL_ENGINE_INPUT_PROJECTION_CONTRACT.input_count == 1837
    assert {(entry.entity, entry.variable) for entry in projection} == {
        (index.variable_metadata(variable).entity, variable)
        for variable in index.variables()
    }
    assert Counter(entry.provision for entry in projection) == Counter(
        {
            "materialized_pool_input_surface": 128,
            "seed_stage_program_contract": 23,
            "declared_deferred_null_input": 3,
            "assembled_native_engine_input": 7,
            "pre_clone_source_and_acs_native_engine_input": 2,
            "frame_structural_engine_input": 10,
            "preserved_stacked_engine_input": 5,
            "derived_schedule_d_input": 1,
            "declared_absent_engine_input": 1657,
            "unprovisioned_source_input": 1,
        }
    )
    preserved = {
        (entry.entity, entry.variable, entry.fallback)
        for entry in projection
        if entry.provision == "preserved_stacked_engine_input"
    }
    assert preserved == {
        (
            "person",
            "is_related_to_head_or_spouse",
            "ephemeral_simulation_projection_engine_default_if_present_null",
        ),
        (
            "household",
            "puma",
            "ephemeral_simulation_projection_engine_default_for_null",
        ),
        (
            "person",
            "ssi_reported",
            "ephemeral_simulation_projection_engine_default_for_null",
        ),
        (
            "household",
            "state_fips",
            "ephemeral_simulation_projection_engine_default_if_present_null",
        ),
        (
            "person",
            "tax_unit_role_input",
            "ephemeral_simulation_projection_engine_default_if_present_null",
        ),
    }
    assert all(entry.fallback is not None for entry in projection)


def test_remaining_stage_manifest_is_unique_complete_and_stable() -> None:
    manifest = pool_remaining_stage_input_manifest(_installed_variable_metadata_index())

    assert len(manifest) == 2905
    assert Counter(entry.stage for entry in manifest) == Counter(
        {"derive": 34, "seed": 39, "simulate": 2832}
    )
    assert len(
        {
            (entry.stage, entry.consumer, entry.entity, entry.variable)
            for entry in manifest
        }
    ) == len(manifest)
    assert all(entry.provision and entry.available_by for entry in manifest)

    receipt = pool_remaining_stage_input_manifest_receipt(
        _installed_variable_metadata_index()
    )
    assert receipt["entry_count"] == 2905
    assert receipt["stage_counts"] == {
        "derive": 34,
        "seed": 39,
        "simulate": 2832,
    }
    assert receipt["engine_input_projection_contract"] == {
        "engine_version": "2.247.2",
        "input_count": 1837,
        "default_count": 1836,
        "sha256": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.sha256,
        "defaults_sha256": POOL_ENGINE_INPUT_PROJECTION_CONTRACT.defaults_sha256,
    }
    assert receipt["manifest_sha256"] == POOL_REMAINING_STAGE_INPUT_MANIFEST_SHA256
    assert len(receipt["sha256"]) == 64


def test_remaining_stage_manifest_rejects_unreviewed_content_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        multispine_pool_module,
        "POOL_REMAINING_STAGE_INPUT_MANIFEST_SHA256",
        "0" * 64,
    )

    with pytest.raises(ValueError, match="Remaining-stage input manifest drifted"):
        pool_remaining_stage_input_manifest_receipt(
            _installed_variable_metadata_index()
        )


def test_every_pool_transfer_target_is_an_installed_engine_input_leaf() -> None:
    _installed_variable_metadata_index()
    targets = {
        target
        for families in pool_transfer_target_families().values()
        for columns in families.values()
        for target in columns
    }
    assert len(targets) == 125
    acs_transfer_module.assert_acs_transfer_targets_are_input_leaves(
        targets,
        require_known=True,
    )


def test_every_pool_transfer_family_accepts_its_produced_physical_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: Counter[str] = Counter()
    observations: list[dict[str, object]] = []
    produced = _run_pool_transfer_dtype_producers(
        monkeypatch,
        calls=calls,
        observations=observations,
    )

    targets, predictors, primary_predictor_sets = (
        _assert_pool_transfer_produced_encodings(
            produced,
            observations=observations,
        )
    )

    assert len(targets) == 125
    assert len(predictors) == 32 + len(
        acs_transfer_module._IMMIGRATION_REQUIRED_FEATURES
    )
    assert len(primary_predictor_sets) == 66
    primary_targets = tuple(
        (
            *puf_support_module.PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
            *puf_support_module.PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
        )
    )
    base_predictors = tuple(puf_support_module.PUF_TAX_DETAIL_DEFAULT_PREDICTORS)
    assert primary_predictor_sets == tuple(
        (target, (*base_predictors, *primary_targets[:position]))
        for position, target in enumerate(primary_targets)
    )
    assert len(primary_predictor_sets[0][1]) == 8
    assert len(primary_predictor_sets[-1][1]) == 73
    assert len(POOL_DEFERRED_TRANSFER_INPUTS) == 3
    assert len(targets) + len(POOL_DEFERRED_TRANSFER_INPUTS) == 128
    assert set(POOL_SOURCE_OPERATOR_ORDER) <= set(calls)
    assert all(calls[name] > 0 for name in POOL_SOURCE_OPERATOR_ORDER)
    assert calls["with_us_prior_year_income_inputs"] == 2
    assert calls["primary_puf_qrf.fit"] > 0
    assert calls["primary_puf_qrf.predict"] > 0
    assert sum(calls[name] for name in POOL_SOURCE_OPERATOR_ORDER) == 22


def test_object_backed_is_female_becomes_nullable_before_production_transfer_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: Counter[str] = Counter()
    observations: list[dict[str, object]] = []
    stages: dict[str, Frame] = {}
    produced = _run_pool_transfer_dtype_producers(
        monkeypatch,
        calls=calls,
        observations=observations,
        stages=stages,
    )

    assembled = stages["assembled"].person["is_female"]
    assert pd.api.types.is_object_dtype(assembled.dtype)
    assert assembled.isna().sum() == 4
    assert all(isinstance(value, (bool, np.bool_)) for value in assembled.dropna())
    for stage in (stages["prepared"], produced):
        is_female = stage.person["is_female"]
        assert is_female.dtype == pd.BooleanDtype()
        assert not is_female.isna().any()
        assert all(isinstance(value, (bool, np.bool_)) for value in is_female)

    donor, role = acs_transfer_module.resolve_acs_donor_channel(
        produced,
        acs_transfer_module.ACS_DONOR_CHANNEL_AUTO,
    )
    assert role == "puf_tax_detail"
    assert len(donor.person) == 6
    assert donor.person["is_female"].dtype == pd.BooleanDtype()

    monkeypatch.setattr(
        acs_transfer_module,
        "QRF",
        _producer_dtype_qrf_factory(
            calls,
            owner="acs_transfer",
            observations=observations,
        ),
    )
    result = acs_transfer_module.transfer_acs_inputs(
        produced,
        produced,
        target_families={
            "person": {
                "source_operator_hours_worked": ("hours_worked_last_week",),
            },
        },
        n_estimators=1,
    )

    transfer_observations = [
        observation
        for observation in observations
        if observation["owner"] == "acs_transfer"
    ]
    assert [observation["phase"] for observation in transfer_observations] == [
        "fit",
        "predict",
    ]
    for observation in transfer_observations:
        features = observation["features"]
        assert isinstance(features, pd.DataFrame)
        assert all(dtype == np.dtype("float64") for dtype in features.dtypes)
        assert np.isfinite(features.to_numpy()).all()
        assert "is_female" in features
    provenance = result.imputed_inputs[0]
    assert provenance.imputed_recipient_rows == 4
    assert provenance.unmodeled_recipient_rows == 0
    assert provenance.weight_kind == "importance"


def test_pool_transfer_dtype_guard_observes_hours_producer_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: Counter[str] = Counter()
    observations: list[dict[str, object]] = []
    producer = multispine_pool_module.with_us_hours_worked_inputs

    def emit_object_strings(*args: object, **kwargs: object) -> Frame:
        calls["mutated_hours_producer"] += 1
        outcome = producer(*args, **kwargs)
        person = outcome.table("person").copy()
        person["hours_worked_last_week"] = person["hours_worked_last_week"].map(str)
        return _replace_person(outcome, person)

    monkeypatch.setattr(
        multispine_pool_module,
        "with_us_hours_worked_inputs",
        emit_object_strings,
    )
    produced = _run_pool_transfer_dtype_producers(
        monkeypatch,
        calls=calls,
        observations=observations,
    )

    with pytest.raises(TypeError, match="hours_worked_last_week"):
        _assert_pool_transfer_produced_encodings(
            produced,
            observations=observations,
        )

    assert calls["with_us_hours_worked_inputs"] > 0
    assert calls["mutated_hours_producer"] > 0
    assert all(calls[name] > 0 for name in POOL_SOURCE_OPERATOR_ORDER)
    assert calls["primary_puf_qrf.fit"] > 0
    assert calls["primary_puf_qrf.predict"] > 0


def test_pool_transfer_dtype_guard_observes_predictor_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: Counter[str] = Counter()
    observations: list[dict[str, object]] = []
    producer = multispine_pool_module.derive_us_cps_carried_inputs

    def emit_mixed_boolean_integer(*args: object, **kwargs: object) -> Frame:
        calls["mutated_is_female_producer"] += 1
        outcome = producer(*args, **kwargs)
        person = outcome.table("person").copy()
        drifted = person["is_female"].astype(object)
        drifted.iloc[0] = int(bool(drifted.iloc[0]))
        person["is_female"] = drifted
        return _replace_person(outcome, person)

    monkeypatch.setattr(
        multispine_pool_module,
        "derive_us_cps_carried_inputs",
        emit_mixed_boolean_integer,
    )
    produced = _run_pool_transfer_dtype_producers(
        monkeypatch,
        calls=calls,
        observations=observations,
    )

    with pytest.raises(TypeError, match="is_female"):
        _assert_pool_transfer_produced_encodings(
            produced,
            observations=observations,
        )

    assert calls["derive_us_cps_carried_inputs"] > 0
    assert calls["mutated_is_female_producer"] > 0
    assert all(calls[name] > 0 for name in POOL_SOURCE_OPERATOR_ORDER)
    assert calls["primary_puf_qrf.fit"] > 0
    assert calls["primary_puf_qrf.predict"] > 0


def test_every_pool_transfer_target_has_a_registered_pool_producer() -> None:
    producer_families = {
        "primary_puf_qrf",
        *(
            POOL_OPERATOR_CONTRACTS[operator_name].family
            for operator_name in POOL_SOURCE_OPERATOR_ORDER
        ),
    }
    produced = {
        (entity, column)
        for family in producer_families
        for entity, columns in PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES[family].items()
        for column in columns
    }
    transferred = {
        (entity, column)
        for entity, families in pool_transfer_target_families().items()
        for columns in families.values()
        for column in columns
    }

    assert not transferred - produced


def test_pool_agreement_registry_exactly_covers_expanded_pool_charter() -> None:
    target_families = pool_transfer_target_families()

    assert POOL_SPINE_AGREEMENT_REGISTRY == default_spine_agreement_registry(
        target_families
    )
    assert (
        validate_spine_agreement_registry(
            POOL_SPINE_AGREEMENT_REGISTRY,
            target_families=target_families,
        )
        == POOL_SPINE_AGREEMENT_REGISTRY
    )
    registered = {
        (spec.entity, column)
        for spec in POOL_SPINE_AGREEMENT_REGISTRY
        for column in spec.columns
    }
    transferred = {
        (entity, column)
        for entity, families in target_families.items()
        for columns in families.values()
        for column in columns
    }
    take_up = {
        (program.entity, program.variable)
        for program in load_take_up_contract().programs
        if program.engine_class != "model_simulated"
        and program.populace_treatment != "model_simulated"
    }
    assert transferred | take_up | {("person", "ssi")} <= registered
    assert ("person", "has_marketplace_health_coverage") not in registered
    assert (
        "person",
        "has_marketplace_health_coverage_at_interview",
    ) in registered

    immigration_spec = next(
        spec
        for spec in POOL_SPINE_AGREEMENT_REGISTRY
        if (spec.entity, spec.family) == ("person", "source_operator_immigration")
    )
    assert immigration_spec.columns == (
        "immigration_status_str",
        "ssn_card_type",
        "years_since_us_entry",
    )
    assert immigration_spec.joint_categorical_groups == (
        ("ssn_card_type", "immigration_status_str"),
    )


def test_production_path_passes_fixed_pool_registry_to_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[object] = []

    def no_op(frame: Frame) -> PoolStageOutput:
        return PoolStageOutput(frame)

    def agreement_check(
        _frame: Frame,
        *,
        registry: object,
    ) -> GateResult:
        captured.append(registry)
        return GateResult("us_spine_agreement", True)

    # The pool's end stage runs the spine agreement through its entry's
    # reference to this module's function, with the pool's registry as
    # evidence the tool hands it.
    monkeypatch.setattr(spine_agreement_module, "spine_agreement_gate", agreement_check)

    result = run_multispine_pool_path(
        _source_frame(),
        _source_frame(),
        impute=no_op,
        derive=no_op,
        seed=no_op,
        simulate=no_op,
    )

    assert result.simulation_ready
    assert captured == [POOL_SPINE_AGREEMENT_REGISTRY]


def test_pool_source_operator_order_is_the_full_legacy_chain() -> None:
    assert POOL_SOURCE_OPERATOR_ORDER == _EXPECTED_POOL_SOURCE_OPERATOR_ORDER


def test_every_source_operator_has_an_executable_clone_phase_contract() -> None:
    assert POOL_SOURCE_OPERATOR_CONTRACTS is POOL_OPERATOR_CONTRACTS
    assert tuple(POOL_OPERATOR_CONTRACTS) == (
        *POOL_SOURCE_OPERATOR_ORDER,
        *POOL_DERIVE_OPERATOR_ORDER,
    )
    assert POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER == (
        _EXPECTED_PRE_CLONE_SOURCE_OPERATOR_ORDER
    )
    assert POOL_POST_CLONE_SOURCE_OPERATOR_ORDER == (
        _EXPECTED_POST_CLONE_SOURCE_OPERATOR_ORDER
    )
    assert {
        name
        for name, contract in POOL_OPERATOR_CONTRACTS.items()
        if len(contract.phases) == 2
    } == {"with_us_prior_year_income_inputs"}
    assert all(contract.mechanism for contract in POOL_OPERATOR_CONTRACTS.values())
    assert {
        name
        for name, contract in POOL_OPERATOR_CONTRACTS.items()
        if contract.execution_scope == "whole_pool"
    } == set(POOL_DERIVE_OPERATOR_ORDER)


def test_single_post_clone_source_entrypoint_dispatches_one_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []

    def observe_guarded_chain(
        frame: Frame,
        *,
        phase: str,
        operator_names: tuple[str, ...],
        operators: dict[str, Callable[[Frame], Frame]],
        **_kwargs: object,
    ) -> PoolStageOutput:
        observed.append((phase, operator_names, tuple(operators)))
        return PoolStageOutput(
            frame,
            {
                "phase": phase,
                "operator_order": list(operator_names),
                "suboperators": [{"operator": operator_names[0], "order_index": 0}],
            },
        )

    monkeypatch.setattr(
        multispine_pool_module,
        "_run_source_operator_chain",
        observe_guarded_chain,
    )

    result = run_multispine_post_clone_source_operator(
        _source_frame(),
        "with_us_adult_care_inputs",
    )

    assert result.receipt["operator_order"] == ["with_us_adult_care_inputs"]
    assert observed == [
        (
            "post_clone",
            ("with_us_adult_care_inputs",),
            ("with_us_adult_care_inputs",),
        )
    ]


def test_single_post_clone_source_entrypoint_rejects_unknown_operator_before_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        multispine_pool_module,
        "_run_source_operator_chain",
        lambda *_args, **_kwargs: pytest.fail("runner must not be called"),
    )

    with pytest.raises(ValueError, match="declared post-clone source operator"):
        run_multispine_post_clone_source_operator(
            _source_frame(),
            "with_us_housing_inputs",
        )


def _cloned_pool_with_asec_entry_codes(*, source_years: list[int] | None) -> Frame:
    """A cloned two-spine pool whose two ASEC persons are recent non-citizens.

    The first reports ``PEINUSYR`` 29 at age 30 and the second 27 at age 0.
    ``source_years`` is each person's ASEC income year; ``None`` builds the
    pool without the column.
    """

    asec = _source_frame()
    tables = {entity: asec.table(entity).copy() for entity in asec.entities}
    person = tables["person"]
    for column, value in {
        "PRCITSHP": 5,
        "PENATVTY": 303,
        "A_MARITL": 7,
        "A_SPOUSE": 0,
        "A_HSCOL": 0,
        "A_LFSR": 7,
        "WSAL_VAL": 0.0,
        "SEMP_VAL": 0.0,
        "MCARE": 2,
        "CAID": 2,
        "IHSFLG": 2,
        "CHAMPVA": 2,
        "MIL": 2,
        "PEN_SC1": 0,
        "PEN_SC2": 0,
        "RESNSS1": 0,
        "RESNSS2": 0,
        "SS_YN": 2,
        "SSI_YN": 2,
        "PEIO1COW": 0,
        "A_MJOCC": 0,
        "PEAFEVER": 2,
        "SPM_CAPHOUSESUB": 0.0,
    }.items():
        person[column] = value
    person["PEINUSYR"] = [29, 27]
    person["A_AGE"] = [30, 0]
    person["age"] = [30.0, 0.0]
    person["PERIDNUM"] = ["asec-1", "asec-2"]
    person["source_person_id"] = ["asec-1", "asec-2"]
    if source_years is not None:
        person["source_year"] = source_years
    asec = Frame(
        tables,
        asec.schema,
        {"household": asec.weights_for("household")},
        asec.strata,
    )
    return clone_us_frame_for_puf_support(
        assemble_spines(
            {"asec": asec, "acs": _source_frame(offset=100.0)},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )
    )


def test_post_clone_immigration_reads_each_asec_rows_own_source_year() -> None:
    """The post-clone projection keeps ``source_year`` for the entry clock.

    ``PEINUSYR`` 29 exists only in the ASEC 2026 codebook (income year 2025),
    where it is 2024-2026: zero years in the pool's 2024 period. Code 27 is
    2020-2023 in ASEC 2023 (income year 2022) and 2020-2021 in later vintages;
    a person aged 0 at that interview arrived in 2022 or 2023. Without
    ``source_year`` the stage reads every row in the ASEC 2025 codebook, which
    has no code 29.
    """

    result = run_multispine_post_clone_source_operator(
        _cloned_pool_with_asec_entry_codes(source_years=[2025, 2022]),
        "with_us_immigration_inputs",
    )

    person = result.frame.table("person")
    clock = person["years_since_us_entry"]
    asec_2026 = person["PERIDNUM"].eq("asec-1")
    asec_2023 = person["PERIDNUM"].eq("asec-2")
    assert int(asec_2026.sum()) == int(asec_2023.sum()) == 2
    assert clock[asec_2026].tolist() == [0.0, 0.0]
    assert set(clock[asec_2023]) <= {1.0, 2.0}
    assert clock[asec_2023].nunique() == 1
    assert clock[person["PERIDNUM"].isna()].isna().all()

    with pytest.raises(SourceRuntimeError, match=r"\(2025, 29\)"):
        run_multispine_post_clone_source_operator(
            _cloned_pool_with_asec_entry_codes(source_years=None),
            "with_us_immigration_inputs",
        )


def test_post_clone_immigration_keeps_the_cards_that_the_acs_transfer_reads() -> None:
    """The pool's ASEC rows teach the ACS transfer, which reads a permit card
    on a person who came young as DACA. A green card holder among them must
    keep the stage's card; a base writes the permit card's value instead."""

    pool = _cloned_pool_with_asec_entry_codes(source_years=[2025, 2022])
    documented = pool.table("person").copy()
    asec = documented["PERIDNUM"].notna()
    documented.loc[asec, "CAID"] = 1
    pool = _replace_person(pool, documented)

    result = run_multispine_post_clone_source_operator(
        pool, "with_us_immigration_inputs"
    )

    person = result.frame.table("person")
    donors = person.loc[person["PERIDNUM"].notna()]
    assert donors["immigration_status_str"].eq("LEGAL_PERMANENT_RESIDENT").all()
    assert donors["ssn_card_type"].eq("OTHER_NON_CITIZEN").all()


def test_source_output_merge_materializes_boolean_without_numeric_coercion() -> None:
    pool = _source_frame()
    operated = pool.select(np.asarray([True, False]))
    operated_person = operated.table("person").copy()
    operated_person["fixture_flag"] = pd.Series(
        [True],
        index=operated_person.index,
        dtype=bool,
    )
    operated = _replace_person(operated, operated_person)
    outputs = {"person": frozenset({"fixture_flag"})}

    merged, rows = multispine_pool_module._merge_source_operator_outputs(
        pool,
        operated,
        outputs,
        operator_name="fixture_boolean",
    )

    flag = merged.table("person")["fixture_flag"]
    assert rows == {"person": 1}
    assert pd.api.types.is_bool_dtype(flag.dtype)
    assert flag.tolist() == [True, pd.NA]

    incumbent_person = pool.table("person").copy()
    incumbent_person["fixture_flag"] = pd.Series(
        [pd.NA, False],
        index=incumbent_person.index,
        dtype=object,
    )
    incumbent = _replace_person(pool, incumbent_person)
    preserved, _rows = multispine_pool_module._merge_source_operator_outputs(
        incumbent,
        operated,
        outputs,
        operator_name="fixture_boolean",
    )
    preserved_flag = preserved.table("person")["fixture_flag"]
    assert pd.api.types.is_bool_dtype(preserved_flag.dtype)
    assert preserved_flag.tolist() == [True, False]

    numeric_person = pool.table("person").copy()
    numeric_person["fixture_flag"] = np.asarray([np.nan, 0.0])
    numeric = _replace_person(pool, numeric_person)
    with pytest.raises(
        TypeError,
        match=(
            r"fixture_boolean.*physical booleans for person\.fixture_flag.*"
            r"observed non-boolean values.*float64.*builtins\.float"
        ),
    ):
        multispine_pool_module._merge_source_operator_outputs(
            numeric,
            operated,
            outputs,
            operator_name="fixture_boolean",
        )


def test_puf_allocation_basis_maps_boolean_incidence_explicitly() -> None:
    declared_boolean_bases = (
        puf_support_module._PERSON_OUTPUT_BOOLEAN_INCIDENCE_DISTRIBUTION_BASES
    )
    assert declared_boolean_bases == {
        ("qualified_tuition_expenses", "is_full_time_college_student"),
        ("sstb_self_employment_income_before_lsr", "business_is_sstb"),
        ("sstb_unadjusted_basis_qualified_property", "business_is_sstb"),
        ("sstb_w2_wages_from_qualified_business", "business_is_sstb"),
    }
    metric_by_column = {
        (entity, column): metric
        for (
            entity,
            _family,
            column,
            _clone_index,
        ), metric in stacked_spine_module.CANONICAL_ORIGIN_BATTERY_METRIC_REGISTRY.items()
    }
    for output_column, basis_column in declared_boolean_bases:
        assert metric_by_column[("person", output_column)] == (
            "monetary_sign_separated"
        )
        assert metric_by_column[("person", basis_column)] == "boolean_incidence"

    boolean_basis = pd.Series([True, False, pd.NA], dtype="boolean")
    np.testing.assert_array_equal(
        puf_support_module._nonnegative_allocation_basis_values(
            boolean_basis,
            output_column="qualified_tuition_expenses",
            basis_column="is_full_time_college_student",
        ),
        np.asarray([1.0, 0.0, 0.0]),
    )
    object_boolean_basis = pd.Series(
        [np.bool_(True), None, False],
        dtype=object,
    )
    np.testing.assert_array_equal(
        puf_support_module._nonnegative_allocation_basis_values(
            object_boolean_basis,
            output_column="sstb_w2_wages_from_qualified_business",
            basis_column="business_is_sstb",
        ),
        np.asarray([1.0, 0.0, 0.0]),
    )
    np.testing.assert_array_equal(
        puf_support_module._nonnegative_allocation_basis_values(
            pd.Series([2.5, -1.0, pd.NA], dtype="Float64"),
            output_column="qualified_tuition_expenses",
            basis_column="fixture_amount",
        ),
        np.asarray([2.5, 0.0, 0.0]),
    )

    with pytest.raises(
        TypeError,
        match=(
            r"qualified_tuition_expenses.*fixture_amount.*"
            r"monetary_sign_separated.*real numeric values.*builtins\.str"
        ),
    ):
        puf_support_module._nonnegative_allocation_basis_values(
            pd.Series(["1.0"], dtype=object),
            output_column="qualified_tuition_expenses",
            basis_column="fixture_amount",
        )
    with pytest.raises(
        TypeError,
        match=(
            r"qualified_tuition_expenses.*fixture_amount.*"
            r"monetary_sign_separated.*physical booleans"
        ),
    ):
        puf_support_module._nonnegative_allocation_basis_values(
            pd.Series([True, 1.0], dtype=object),
            output_column="qualified_tuition_expenses",
            basis_column="fixture_amount",
        )
    with pytest.raises(
        TypeError,
        match=(
            r"qualified_tuition_expenses.*is_full_time_college_student.*"
            r"boolean_incidence.*physical booleans.*float64"
        ),
    ):
        puf_support_module._nonnegative_allocation_basis_values(
            pd.Series([0.0, 1.0], dtype=np.float64),
            output_column="qualified_tuition_expenses",
            basis_column="is_full_time_college_student",
        )
    np.testing.assert_array_equal(
        puf_support_module._nonnegative_allocation_basis_values(
            pd.Series([0.0, 1.0, np.nan], dtype=np.float64),
            output_column="qualified_tuition_expenses",
            basis_column="is_full_time_college_student",
            allow_legacy_numeric_boolean=True,
        ),
        np.asarray([0.0, 1.0, 0.0]),
    )
    with pytest.raises(
        ValueError,
        match=r"legacy allocation basis.*boolean_incidence.*outside exact \{0, 1\}",
    ):
        puf_support_module._nonnegative_allocation_basis_values(
            pd.Series([2.0], dtype=np.float64),
            output_column="qualified_tuition_expenses",
            basis_column="is_full_time_college_student",
            allow_legacy_numeric_boolean=True,
        )
    with pytest.raises(
        ValueError,
        match=r"qualified_tuition_expenses.*fixture_amount.*1 nonfinite",
    ):
        puf_support_module._nonnegative_allocation_basis_values(
            pd.Series([np.inf], dtype=np.float64),
            output_column="qualified_tuition_expenses",
            basis_column="fixture_amount",
        )

    person = pd.DataFrame(
        {
            "person_tax_unit_id": [10, 10, 20, 20],
            "tax_unit_role_input": ["HEAD", "DEPENDENT", "HEAD", "DEPENDENT"],
            "qualified_tuition_expenses": [np.nan, np.nan, np.nan, np.nan],
            "is_full_time_college_student": pd.Series(
                [False, True, pd.NA, False],
                dtype="boolean",
            ),
        }
    )
    student_basis = person["is_full_time_college_student"].copy()
    puf_support_module._write_person_tax_unit_totals(
        person,
        mask=np.ones(len(person), dtype=bool),
        column="qualified_tuition_expenses",
        totals=pd.Series({10: 100.0, 20: 50.0}),
        unit_weights=pd.Series({10: 1.0, 20: 1.0}),
        nonnegative=True,
        all_members=True,
        fallback_basis_columns=("is_full_time_college_student",),
    )
    np.testing.assert_array_equal(
        person["qualified_tuition_expenses"].to_numpy(),
        np.asarray([0.0, 100.0, 50.0, 0.0]),
    )
    pd.testing.assert_series_equal(
        person["is_full_time_college_student"],
        student_basis,
    )

    qbi_person = pd.DataFrame(
        {
            "person_tax_unit_id": [30, 30],
            "tax_unit_role_input": ["HEAD", "SPOUSE"],
            "sstb_w2_wages_from_qualified_business": [np.nan, np.nan],
            "business_is_sstb": pd.Series([False, True], dtype="boolean"),
        }
    )
    qbi_basis = qbi_person["business_is_sstb"].copy()
    puf_support_module._write_person_tax_unit_totals(
        qbi_person,
        mask=np.ones(len(qbi_person), dtype=bool),
        column="sstb_w2_wages_from_qualified_business",
        totals=pd.Series({30: 60.0}),
        unit_weights=pd.Series({30: 1.0}),
        nonnegative=True,
        fallback_basis_columns=("business_is_sstb",),
    )
    np.testing.assert_array_equal(
        qbi_person["sstb_w2_wages_from_qualified_business"].to_numpy(),
        np.asarray([0.0, 60.0]),
    )
    pd.testing.assert_series_equal(qbi_person["business_is_sstb"], qbi_basis)


def test_source_finalizer_requires_all_16_receipts_and_preserves_run_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution_order = tuple(reversed(POOL_POST_CLONE_SOURCE_OPERATOR_ORDER))
    receipts = {
        operator: _single_post_clone_source_receipt(operator)
        for operator in execution_order
    }
    deferred_calls: list[Frame] = []

    def materialize_once(frame: Frame) -> PoolStageOutput:
        deferred_calls.append(frame)
        return PoolStageOutput(frame, {"inputs": {"fixture": {"status": "pending"}}})

    monkeypatch.setattr(
        multispine_pool_module,
        "materialize_pool_deferred_transfer_inputs",
        materialize_once,
    )

    finalized = finalize_multispine_source_inputs(
        _source_frame(),
        operator_receipts=receipts,
    )

    assert deferred_calls == [finalized.frame]
    assert finalized.receipt["operator_order"] == list(execution_order)
    assert [item["order_index"] for item in finalized.receipt["suboperators"]] == list(
        range(16)
    )
    assert finalized.receipt["deferred_transfer_inputs"] == {
        "inputs": {"fixture": {"status": "pending"}}
    }


def test_source_finalizer_rejects_incomplete_receipts_before_deferred_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        multispine_pool_module,
        "materialize_pool_deferred_transfer_inputs",
        lambda _frame: pytest.fail("deferred inputs must not be materialized"),
    )
    receipts = {
        operator: _single_post_clone_source_receipt(operator)
        for operator in POOL_POST_CLONE_SOURCE_OPERATOR_ORDER[:-1]
    }

    with pytest.raises(ValueError, match=r"exactly.*16.*missing=.*education"):
        finalize_multispine_source_inputs(
            _source_frame(),
            operator_receipts=receipts,
        )


def test_source_finalizer_rejects_formula_owned_outputs_before_deferred_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _source_frame()
    frame = frame.with_columns("person", weeks_worked=52.0)
    receipts = {
        operator: _single_post_clone_source_receipt(operator)
        for operator in POOL_POST_CLONE_SOURCE_OPERATOR_ORDER
    }
    monkeypatch.setattr(
        multispine_pool_module,
        "materialize_pool_deferred_transfer_inputs",
        lambda _frame: pytest.fail("deferred inputs must not be materialized"),
    )

    with pytest.raises(ValueError, match="formula-owned source"):
        finalize_multispine_source_inputs(
            frame,
            operator_receipts=receipts,
        )


def test_prior_year_contract_fails_on_raw_clone_and_succeeds_in_clone_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prior_year_income_module, "QRF", _PriorYearQRF)
    asec = _prior_year_source_frame()
    acs = _source_frame(offset=100.0)
    assembled = assemble_spines(
        {"asec": asec, "acs": acs},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    cloned_raw = clone_us_frame_for_puf_support(assembled)
    prior_operator = {
        "with_us_prior_year_income_inputs": lambda frame: (
            with_us_prior_year_income_inputs(frame, seed=0, time_period=2024)
        )
    }

    with pytest.raises(
        SourceRuntimeError,
        match="must be derived before support cloning",
    ):
        multispine_pool_module._run_source_operator_chain(
            cloned_raw,
            phase="post_clone",
            operator_names=("with_us_prior_year_income_inputs",),
            operators=prior_operator,
        )

    def prepare_clone(frame: Frame) -> PoolStageOutput:
        return multispine_pool_module._run_source_operator_chain(
            frame,
            phase="pre_clone",
            operator_names=("with_us_prior_year_income_inputs",),
            operators=prior_operator,
        )

    def impute(frame: Frame) -> PoolStageOutput:
        return multispine_pool_module._run_source_operator_chain(
            frame,
            phase="post_clone",
            operator_names=("with_us_prior_year_income_inputs",),
            operators=prior_operator,
        )

    def no_op(frame: Frame) -> PoolStageOutput:
        return PoolStageOutput(frame)

    def run() -> MultispinePoolResult:
        return run_multispine_pool_path(
            asec,
            acs,
            prepare_clone=prepare_clone,
            impute=impute,
            derive=no_op,
            seed=no_op,
            simulate=no_op,
            agreement_gate=lambda _frame: GateResult("fixture", True),
        )

    first = run()
    second = run()
    for entity in first.frame.entities:
        pd.testing.assert_frame_equal(
            first.frame.table(entity),
            second.frame.table(entity),
        )

    person = first.frame.table("person")
    cps = person["PERIDNUM"].notna()
    assert "employment_income_last_year" not in person
    assert person.loc[cps, "self_employment_income_last_year"].notna().all()
    assert person.loc[~cps, "self_employment_income_last_year"].isna().all()
    assert (
        person.loc[cps]
        .groupby("person_source_id")["previous_year_income_available"]
        .nunique()
        .eq(1)
        .all()
    )
    assert first.stage_receipts["clone"]["source_preparation"][
        "transient_outputs_carried_through_clone"
    ] == {"person": ["employment_income_last_year"]}
    assert first.stage_receipts["impute"]["suboperators"][0][
        "formula_owned_outputs_removed"
    ] == {"person": ["employment_income_last_year"]}


def test_real_preclone_prefix_runs_before_physical_clone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(housing_inputs_module, "QRF", _RowSensitiveRentQRF)
    assembled = assemble_spines(
        {
            "asec": _real_pre_clone_source_frame(),
            "acs": _source_frame(offset=100.0),
        },
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    prepared = prepare_multispine_source_inputs_for_clone(
        assembled,
        acs_rent_donor=_rent_donor(),
    )

    assert prepared.receipt["operator_order"] == list(
        _EXPECTED_PRE_CLONE_SOURCE_OPERATOR_ORDER
    )
    suboperators = prepared.receipt["suboperators"]
    assert [receipt["operator"] for receipt in suboperators] == list(
        _EXPECTED_PRE_CLONE_SOURCE_OPERATOR_ORDER
    )
    assert [receipt["family"] for receipt in suboperators] == [
        "cps_carried",
        "hours_worked",
        "prior_year_income",
        "relationship_inputs",
        "housing_inputs",
        "eligibility_inputs",
    ]
    assert [receipt["phase"] for receipt in suboperators] == ["pre_clone"] * 6
    assert [receipt["order_index"] for receipt in suboperators] == list(range(6))
    assert prepared.receipt["transient_outputs_carried_through_clone"] == {
        "person": ["employment_income_last_year"]
    }
    hours_gate = suboperators[1]["kernel_receipt"]["hours_worked_signal_gate"]
    assert hours_gate["name"] == "hours_worked_signal"
    assert hours_gate["passed"] is True
    assert hours_gate["failures"] == []
    assert suboperators[1]["kernel_receipt"]["pool_excluded_outputs_removed"] == {
        "person": ["weeks_worked"]
    }

    prepared_person = prepared.frame.table("person")
    prepared_cps = prepared_person["PERIDNUM"].notna()
    assert prepared_person.loc[prepared_cps, "age"].tolist() == [40, 10, 41, 11]
    assert prepared_person.loc[
        prepared_cps, "previous_year_income_available"
    ].tolist() == [False, False, True, True]
    assert prepared_person.loc[prepared_cps, "hours_worked_last_week"].tolist() == [
        42.0,
        0.0,
        30.0,
        0.0,
    ]
    assert prepared_person["hours_worked_last_week"].dtype == np.dtype("float64")
    assert prepared_person.loc[~prepared_cps, "hours_worked_last_week"].isna().all()
    assert "weeks_worked" not in prepared_person
    assert prepared_person.loc[prepared_cps, "WKSWORK"].tolist() == [52, 0, 48, 0]
    assert "medicare_part_b_premiums_reported" not in prepared_person
    assert prepared_person.loc[prepared_cps, "PEMCPREM"].tolist() == [
        100.0,
        0.0,
        25.0,
        0.0,
    ]
    assert prepared_person.loc[prepared_cps, "receives_wic"].tolist() == [
        False,
        True,
        False,
        False,
    ]
    assert prepared_person.loc[~prepared_cps, "receives_wic"].isna().all()

    prepared_spm_unit = prepared.frame.table("spm_unit")
    assert prepared_spm_unit["receives_tanf"].dropna().tolist() == [True, False]
    assert prepared_spm_unit["receives_snap"].dropna().tolist() == [False, True]
    assert prepared_spm_unit["receives_tanf"].isna().sum() == 2
    assert prepared_spm_unit["receives_snap"].isna().sum() == 2

    cloned = clone_us_frame_for_puf_support(prepared.frame)
    person = cloned.table("person")
    cps = person["PERIDNUM"].notna()
    heads = cps & person["is_household_head"].eq(True)
    source_id = support_source_id_column("person")
    rent_variants = person.loc[heads].groupby(source_id)["pre_subsidy_rent"].nunique()
    assert rent_variants.eq(1).all()
    assert set(person.loc[heads, "pre_subsidy_rent"]) == {1_000.0, 1_001.0}

    parents = cps & person["A_LINENO"].eq(1)
    assert set(person.loc[parents, support_clone_index_column("person")]) == {0, 1}
    assert person.loc[parents, "own_children_in_household"].eq(1.0).all()
    wic_by_source = person.loc[cps].groupby(source_id)["receives_wic"]
    assert wic_by_source.nunique(dropna=False).eq(1).all()
    assert wic_by_source.first().to_dict() == {
        1: False,
        2: True,
        3: False,
        4: False,
    }

    spm_unit = cloned.table("spm_unit")
    spm_source_id = support_source_id_column("spm_unit")
    spm_clone_index = support_clone_index_column("spm_unit")
    expected = {
        "receives_tanf": {201: True, 202: False},
        "receives_snap": {201: False, 202: True},
    }
    for column, expected_by_source in expected.items():
        cps_spm_units = spm_unit.loc[spm_unit[column].notna()]
        assert (
            cps_spm_units.groupby(spm_source_id)[spm_clone_index].nunique().eq(2).all()
        )
        assert cps_spm_units.groupby(spm_source_id)[column].nunique().eq(1).all()
        assert cps_spm_units.groupby(spm_source_id)[column].first().to_dict() == (
            expected_by_source
        )


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("native_bedrooms", [0, 99])
def test_pool_bedroom_callback_projects_by_id_and_clones_native_and_drawn_counts(
    monkeypatch: pytest.MonkeyPatch,
    native_bedrooms: int,
    stacked: bool,
) -> None:
    from microcosm.build.us_runtime import acs_bedrooms
    from microcosm.build.us_runtime.stacked_spine import (
        assemble_stacked_spine,
        validate_stacked_spine_frame,
    )

    monkeypatch.setattr(housing_inputs_module, "QRF", _RowSensitiveRentQRF)
    donor = _bedroom_donor()
    calls: list[tuple[str, object]] = []

    class Classifier:
        def __init__(self, **kwargs):
            assert kwargs["seed"] == multispine_pool_module.POOL_RANDOM_SEED

        def fit(self, training, **kwargs):
            pd.testing.assert_frame_equal(training, donor)
            return self

        def predict_from_uniforms(self, features, uniforms):
            calls.append(("predict", features.copy()))
            assert features["rent_rank"].eq(0.5).all()
            assert features["rent_missing"].eq(False).all()
            return pd.DataFrame(
                {"bedrooms": features["state_fips"].map({6: 2, 36: 5})},
                index=features.index,
            )

    monkeypatch.setattr(acs_bedrooms, "CategoricalClassifier", Classifier)
    real_housing = multispine_pool_module.with_us_housing_inputs
    real_bedrooms = acs_bedrooms.with_cps_bedrooms

    def housing(frame, **kwargs):
        calls.append(("housing", frame.n("household")))
        return real_housing(frame, **kwargs)

    def bedrooms(frame, observed_donor, **kwargs):
        calls.append(("bedrooms", frame.n("household")))
        assert observed_donor is donor
        assert frame.table("person")["PERIDNUM"].notna().all()
        assert frame.table("household")["tenure_type"].eq("RENTED").all()
        heads = frame.table("person").loc[lambda rows: rows.is_household_head]
        assert set(heads["pre_subsidy_rent"]) == {1_000.0, 1_001.0}
        produced = real_bedrooms(frame, observed_donor, **kwargs)
        tables = {entity: produced.table(entity) for entity in produced.entities}
        # Frame requires sorted household IDs. Reverse only the pandas labels
        # so an index-based merge would give the two states each other's draw.
        household = tables["household"]
        tables["household"] = household.set_axis(household.index[::-1])
        return Frame(
            tables,
            produced.schema,
            {"household": produced.weights_for("household")},
            produced.strata,
            mass_log=produced.mass_log,
            metadata=produced.metadata,
        )

    monkeypatch.setattr(multispine_pool_module, "with_us_housing_inputs", housing)
    monkeypatch.setattr(multispine_pool_module, "with_cps_bedrooms", bedrooms)
    asec = _real_pre_clone_source_frame()
    acs = _bedroom_acs_source(native_bedrooms)
    if stacked:
        assembled = assemble_stacked_spine(
            asec, acs, sample_fraction=1.0, sample_seed=14
        ).frame
    else:
        assembled = assemble_spines(
            {"asec": asec, "acs": acs},
            household_mass_shares={"asec": 0.5, "acs": 0.5},
        )
    before = assembled.table("household").copy(deep=True)

    prepared = prepare_multispine_source_inputs_for_clone(
        assembled,
        acs_rent_donor=_rent_donor(),
        acs_bedroom_donor=donor,
    )

    if stacked:
        validate_stacked_spine_frame(
            prepared.frame, boundary="stacked pool source preparation output"
        )
    assert [name for name, _ in calls] == ["housing", "bedrooms", "predict"]
    household = prepared.frame.table("household")
    cps_ids = prepared.frame.table("person").loc[
        lambda rows: rows.PERIDNUM.astype("string").str.strip().ne("").fillna(False),
        "person_household_id",
    ]
    cps = household.household_id.isin(cps_ids)
    assert household.loc[cps].set_index("state_fips")["bedrooms"].to_dict() == {
        6: 2.0,
        36: 5.0,
    }
    pd.testing.assert_series_equal(
        household.loc[~cps, "bedrooms"], before.loc[~cps, "bedrooms"]
    )
    assert household.loc[~cps & household.TYPEHUGQ.eq(2), "bedrooms"].isna().all()
    assert set(housing_inputs_module.US_HOUSING_HOUSEHOLD_OUTPUT_COLUMNS) == {
        "tenure_type"
    }
    receipt = next(
        row
        for row in prepared.receipt["suboperators"]
        if row["family"] == "housing_inputs"
    )
    assert receipt["output_columns"]["household"] == ["bedrooms", "tenure_type"]
    assert receipt["kernel_receipt"]["bedrooms"] == {
        "eligible_households": 2,
        "excluded_households": 0,
        "drawn_households": 2,
        "complete_households": 2,
        "observed_support": [2, 5],
        "passed": True,
    }

    cloned = clone_us_frame_for_puf_support(prepared.frame)
    inherited = cloned.table("household").groupby(
        [support_channel_column("household"), support_source_id_column("household")]
    )["bedrooms"]
    assert inherited.nunique(dropna=False).eq(1).all()
    assert (
        cloned.table("household")
        .loc[lambda rows: rows.TYPEHUGQ.eq(2), "bedrooms"]
        .isna()
        .all()
    )
    assert len(calls) == 3


@pytest.mark.parametrize("tax", [5_600.0, 0.0])
def test_pool_property_tax_draw_preserves_native_taxamt_and_blanks(
    monkeypatch: pytest.MonkeyPatch, tax: float
) -> None:
    from microcosm.build.us_runtime.acs_inputs import map_acs_native_inputs
    from test_support.microcosm_build.us_housing_inputs import _RentQRF

    monkeypatch.setattr(housing_inputs_module, "QRF", _RentQRF)
    asec = _real_pre_clone_source_frame().with_columns("household", H_TENURE=[1, 2])
    acs = (
        _source_frame()
        .with_columns("person", RELSHIPP=[20, 20])
        .with_columns(
            "household", TEN=[1, 3], TAXAMT=[tax, np.nan], ADJHSG=[1_100_000, 1_100_000]
        )
    )
    assembled = assemble_spines(
        {"asec": asec, "acs": map_acs_native_inputs(acs).frame},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    before = assembled.table("person")
    native = before.PERIDNUM.isna()
    expected = before.loc[native, "real_estate_taxes"].copy()
    assert expected.iloc[0] == pytest.approx(tax * 1.1)
    assert pd.isna(expected.iloc[1])
    prepared = prepare_multispine_source_inputs_for_clone(
        assembled, acs_rent_donor=_rent_donor()
    )
    taxes = prepared.frame.table("person").real_estate_taxes
    pd.testing.assert_series_equal(taxes[native], expected)
    assert taxes[~native].tolist() == [4_000.0, 0.0, 0.0, 0.0]
    assert all(
        "real_estate_taxes" not in columns
        for columns in pool_transfer_target_families()["person"].values()
    )


def test_pool_without_bedroom_donor_keeps_original_housing_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(housing_inputs_module, "QRF", _RowSensitiveRentQRF)

    def unexpected(*args, **kwargs):
        raise AssertionError(
            "a caller without a bedroom donor must retain its old path"
        )

    monkeypatch.setattr(multispine_pool_module, "with_cps_bedrooms", unexpected)
    assembled = assemble_spines(
        {"asec": _real_pre_clone_source_frame(), "acs": _bedroom_acs_source(0)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    prepared = prepare_multispine_source_inputs_for_clone(
        assembled, acs_rent_donor=_rent_donor()
    )
    receipt = next(
        row
        for row in prepared.receipt["suboperators"]
        if row["family"] == "housing_inputs"
    )
    assert receipt["output_columns"]["household"] == ["tenure_type"]
    pd.testing.assert_series_equal(
        prepared.frame.table("household")["bedrooms"],
        assembled.table("household")["bedrooms"],
    )


def test_pool_draws_housing_again_and_then_adds_bedrooms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(housing_inputs_module, "QRF", _RowSensitiveRentQRF)
    assembled = assemble_spines(
        {"asec": _real_pre_clone_source_frame(), "acs": _bedroom_acs_source(0)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    prepared = prepare_multispine_source_inputs_for_clone(
        assembled, acs_rent_donor=_rent_donor()
    )
    # The pool holds its housing inputs already, and they pass the housing check.
    monkeypatch.setattr(
        housing_inputs_module,
        "us_housing_inputs_signal_gate",
        lambda _frame: GateResult("fixture_housing", True),
    )
    draw = housing_inputs_module._draw_acs_head_amount
    calls: list[str] = []

    def drawn(*args, target="rent", **kwargs):
        calls.append(target)
        return draw(*args, target=target, **kwargs)

    def bedrooms(frame, donor, **kwargs):
        calls.append("bedrooms")
        tables = {entity: frame.table(entity) for entity in frame.entities}
        tables["household"] = tables["household"].assign(bedrooms=2.0)
        return Frame(
            tables,
            frame.schema,
            {"household": frame.weights_for("household")},
            frame.strata,
            mass_log=frame.mass_log,
            metadata=frame.metadata,
        )

    monkeypatch.setattr(housing_inputs_module, "_draw_acs_head_amount", drawn)
    monkeypatch.setattr(multispine_pool_module, "with_cps_bedrooms", bedrooms)
    result = prepare_multispine_source_inputs_for_clone(
        prepared.frame,
        acs_rent_donor=_rent_donor(),
        acs_bedroom_donor=_bedroom_donor(),
    )
    assert calls == ["rent", "real_estate_taxes", "bedrooms"]
    assert result.frame.table("household")["bedrooms"].notna().sum() == 3


@pytest.mark.parametrize("excluded", ["tenure", "state", "age", "head", "gq"])
def test_pool_bedroom_cohort_requires_housing_and_classifier_eligibility(
    monkeypatch: pytest.MonkeyPatch,
    excluded: str,
) -> None:
    monkeypatch.setattr(housing_inputs_module, "QRF", _RowSensitiveRentQRF)
    real_housing = multispine_pool_module.with_us_housing_inputs
    observed: list[np.ndarray] = []

    def housing(frame, **kwargs):
        produced = real_housing(frame, **kwargs)
        person = produced.table("person")
        household = produced.table("household")
        excluded_id = household.iloc[1]["household_id"]
        if excluded == "tenure":
            household.loc[household.household_id.eq(excluded_id), "tenure_type"] = (
                "UNKNOWN"
            )
        elif excluded == "state":
            household.loc[household.household_id.eq(excluded_id), "state_fips"] = np.nan
        elif excluded == "age":
            person.loc[person.person_household_id.eq(excluded_id), "age"] = np.nan
        elif excluded == "head":
            person.loc[
                person.person_household_id.eq(excluded_id), "is_household_head"
            ] = False
        else:
            household.loc[household.household_id.eq(excluded_id), "TYPEHUGQ"] = 2
        produced = produced.replace_tables(household=household)
        return produced.replace_tables(person=person)

    def bedrooms(frame, donor, *, seed, household_mask):
        observed.append(household_mask.copy())
        tables = {entity: frame.table(entity) for entity in frame.entities}
        tables["household"] = tables["household"].assign(
            bedrooms=np.where(household_mask, 2.0, np.nan)
        )
        return Frame(
            tables,
            frame.schema,
            {"household": frame.weights_for("household")},
            frame.strata,
            mass_log=frame.mass_log,
            metadata=frame.metadata,
        )

    monkeypatch.setattr(multispine_pool_module, "with_us_housing_inputs", housing)
    monkeypatch.setattr(multispine_pool_module, "with_cps_bedrooms", bedrooms)
    assembled = assemble_spines(
        {"asec": _real_pre_clone_source_frame(), "acs": _bedroom_acs_source(99)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    prepared = prepare_multispine_source_inputs_for_clone(
        assembled,
        acs_rent_donor=_rent_donor(),
        acs_bedroom_donor=_bedroom_donor(),
    )
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0], [True, False])
    household = prepared.frame.table("household")
    assert household["bedrooms"].notna().sum() == 2
    assert set(household["bedrooms"].dropna()) == {2.0, 99.0}


def test_pool_bedroom_draws_match_assembled_resume_before_cloning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(housing_inputs_module, "QRF", _RowSensitiveRentQRF)
    observed: list[pd.Series] = []

    def bedrooms(frame, donor, *, seed, household_mask):
        household = frame.table("household")
        ids = household[support_source_id_column("household")]
        assert ids.is_unique
        observed.append(ids.copy())
        tables = {entity: frame.table(entity) for entity in frame.entities}
        tables["household"] = household.assign(bedrooms=ids.map({1: 2.0, 2: 5.0}))
        return Frame(
            tables,
            frame.schema,
            {"household": frame.weights_for("household")},
            frame.strata,
            mass_log=frame.mass_log,
            metadata=frame.metadata,
        )

    monkeypatch.setattr(multispine_pool_module, "with_cps_bedrooms", bedrooms)

    def prepare_clone(frame):
        return prepare_multispine_source_inputs_for_clone(
            frame,
            acs_rent_donor=_rent_donor(),
            acs_bedroom_donor=_bedroom_donor(),
        )

    def impute(person: pd.DataFrame) -> None:
        person["transferred"] = person["age"]
        # CPS preparation supplies dividends only for CPS rows. Stand in
        # for the ACS transfer before the whole-pool QBI check.
        dividends = "non_qualified_dividend_income"
        person[dividends] = person[dividends].fillna(0.0)

    def operators():
        order: list[str] = []
        return {
            **_fixture_pool_operators(order),
            "impute": _operator("impute", order, impute),
        }

    checkpoints: list[MultispinePoolCheckpoint] = []
    cold = run_multispine_pool_path(
        _real_pre_clone_source_frame(),
        _bedroom_acs_source(99),
        prepare_clone=prepare_clone,
        **operators(),
        agreement_gate=lambda _frame: GateResult("fixture", True),
        checkpoint=checkpoints.append,
    )
    resumed = run_multispine_pool_path(
        None,
        None,
        prepare_clone=prepare_clone,
        **operators(),
        agreement_gate=lambda _frame: GateResult("fixture", True),
        resume=next(item for item in checkpoints if item.stage == "assembled"),
    )
    assert len(observed) == 2
    pd.testing.assert_series_equal(observed[0], observed[1])
    assert resumed.stage_receipts == cold.stage_receipts
    for entity in cold.frame.entities:
        pd.testing.assert_frame_equal(
            resumed.frame.table(entity), cold.frame.table(entity)
        )
    pd.testing.assert_series_equal(resumed.frame.strata, cold.frame.strata)
    np.testing.assert_array_equal(
        resumed.frame.weights_for("household").values,
        cold.frame.weights_for("household").values,
    )


def test_pool_bedrooms_with_no_eligible_cps_households_preserve_nulls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from microcosm.build.us_runtime import acs_bedrooms

    monkeypatch.setattr(housing_inputs_module, "QRF", _RowSensitiveRentQRF)
    real_housing = multispine_pool_module.with_us_housing_inputs

    def housing(frame, **kwargs):
        produced = real_housing(frame, **kwargs)
        return produced.with_columns("household", state_fips=np.nan)

    def unexpected_classifier(*args, **kwargs):
        raise AssertionError("an empty recipient cohort must not fit a classifier")

    monkeypatch.setattr(multispine_pool_module, "with_us_housing_inputs", housing)
    monkeypatch.setattr(acs_bedrooms, "CategoricalClassifier", unexpected_classifier)
    assembled = assemble_spines(
        {"asec": _real_pre_clone_source_frame(), "acs": _bedroom_acs_source(0)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    result = prepare_multispine_source_inputs_for_clone(
        assembled,
        acs_rent_donor=_rent_donor(),
        acs_bedroom_donor=_bedroom_donor(),
    )
    pd.testing.assert_series_equal(
        result.frame.table("household")["bedrooms"],
        assembled.table("household")["bedrooms"],
    )
    receipt = next(
        row
        for row in result.receipt["suboperators"]
        if row["family"] == "housing_inputs"
    )
    assert receipt["kernel_receipt"]["bedrooms"] == {
        "eligible_households": 0,
        "excluded_households": 2,
        "drawn_households": 0,
        "complete_households": 0,
        "observed_support": [],
        "passed": True,
    }


def test_terminal_guard_rejects_stale_weeks_after_real_hours_projection() -> None:
    asec = _real_pre_clone_source_frame()
    asec_person = asec.table("person")
    asec_person["weeks_worked"] = asec_person["WKSWORK"].astype(np.float64)
    asec = asec.replace_tables(person=asec_person)
    assembled = assemble_spines(
        {"asec": asec, "acs": _source_frame(offset=100.0)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    with open_pool_check_run():
        projected = multispine_pool_module._run_source_operator_chain(
            assembled,
            phase="pre_clone",
            operator_names=("with_us_hours_worked_inputs",),
            operators={
                "with_us_hours_worked_inputs": (
                    multispine_pool_module._gated_us_hours_worked_operator(
                        pool_hours_worked_check
                    )
                )
            },
        )

    person = projected.frame.table("person")
    cps = person["PERIDNUM"].notna()
    assert person.loc[cps, "weeks_worked"].tolist() == [52.0, 0.0, 48.0, 0.0]
    assert person.loc[cps, "WKSWORK"].tolist() == [52, 0, 48, 0]
    with pytest.raises(ValueError, match=r"formula-owned source.*weeks_worked"):
        multispine_pool_module._assert_formula_owned_source_outputs_absent(
            projected.frame
        )


def test_formula_owned_source_boundary_matches_installed_source_index() -> None:
    from microcosm.build.us_runtime.hours_worked import (
        US_HOURS_WORKED_POOL_EXCLUDED_COLUMNS,
    )

    candidates = {
        column
        for by_entity in PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES.values()
        for columns in by_entity.values()
        for column in columns
    }
    classified = puf_support_module.resolve_formula_owned_outputs(
        candidates,
        engine=_installed_variable_metadata_index(),
    )
    guarded = {
        column
        for columns in FORMULA_OWNED_SOURCE_COLUMNS.values()
        for column in columns
    }

    # policyengine-us 2.145.3 dropped weeks_worked's formula (#9660 Part A1),
    # so the engine reads it as an input. The pool still leaves it out until a
    # follow-up enables the WKSWORK carry; the exclusion is reviewed, not a
    # formula-owned output.
    assert "weeks_worked" not in classified
    assert classified == guarded - US_HOURS_WORKED_POOL_EXCLUDED_COLUMNS


def test_preclone_hours_signal_gate_rejects_implausible_producer_surface() -> None:
    asec = _real_pre_clone_source_frame()
    person = asec.table("person")
    person["weekly_hours_worked_before_lsr"] = [60.0, 65.0, 70.0, 75.0]
    person["hours_worked_last_week"] = [55.0, 60.0, 65.0, 70.0]
    person["weeks_worked"] = [40.0, 44.0, 48.0, 52.0]
    asec = asec.replace_tables(person=person)
    assembled = assemble_spines(
        {"asec": asec, "acs": _source_frame(offset=100.0)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    with pytest.raises(
        StageBlockedError,
        match="Checks stopped the build at stage 'pool.hours_worked'",
    ) as exc_info:
        prepare_multispine_source_inputs_for_clone(
            assembled,
            acs_rent_donor=_rent_donor(),
        )

    assert "worked share 1.000 outside plausibility band" in str(exc_info.value)
    assert "mean weekly hours among workers 67.5 outside" in str(exc_info.value)


def test_row_sensitive_prefix_exposes_clone_first_defects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(housing_inputs_module, "QRF", _RowSensitiveRentQRF)
    donor = _rent_donor()

    old_order = multispine_pool_module.derive_us_cps_carried_inputs(
        _real_pre_clone_source_frame()
    )
    old_order = multispine_pool_module.with_us_prior_year_income_inputs(
        old_order,
        seed=0,
        time_period=2024,
    )
    old_order = multispine_pool_module.with_us_relationship_inputs(
        old_order,
        seed=0,
        time_period=2024,
    )
    old_order = clone_us_frame_for_puf_support(old_order)
    old_order = multispine_pool_module.with_us_housing_inputs(
        old_order,
        seed=0,
        time_period=2024,
        acs_rent_donor=donor,
    )
    person = old_order.table("person")
    source_id = support_source_id_column("person")
    heads = person["is_household_head"].eq(True)
    rent_variants = person.loc[heads].groupby(source_id)["pre_subsidy_rent"].nunique()
    assert rent_variants.eq(2).all()
    # Clone-first, the raw (PH_SEQ, A_LINENO) pointers are duplicated. The
    # count used to double silently; resolving the pointers to parent ids
    # (microcosm#884) now refuses the ambiguous line outright.
    with pytest.raises(SourceRuntimeError, match="repeats line"):
        multispine_pool_module.with_us_eligibility_inputs(
            old_order,
            seed=0,
            time_period=2024,
        )


def test_every_source_operator_output_has_a_pool_owner() -> None:
    transferred = {
        column
        for families in pool_transfer_target_families().values()
        for columns in families.values()
        for column in columns
    }
    native = {
        column
        for mapping in (
            multispine_pool_module._POOL_NATIVE_COMPLETE_OUTPUTS,
            multispine_pool_module._POOL_PRE_CLONE_NATIVE_COMPLETE_OUTPUTS,
        )
        for columns in mapping.values()
        for column in columns
    }
    formula_owned = {
        column
        for columns in multispine_pool_module._FORMULA_OWNED_SOURCE_OUTPUTS.values()
        for column in columns
    }
    seeded = {
        program.variable
        for program in load_take_up_contract().programs
        if program.is_seeded
    }

    unowned: list[str] = []
    for operator_name in POOL_SOURCE_OPERATOR_ORDER:
        family = multispine_pool_module._SOURCE_OPERATOR_FAMILIES[operator_name]
        for columns in PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES[family].values():
            for column in columns:
                if column not in transferred | native | formula_owned | seeded:
                    unowned.append(f"{family}.{column}")
    # This source output gets its ACS values after the total's transfer.
    assert unowned == ["disability_benefits.tax_exempt_disability_benefits"]
    assert {
        entry.variable
        for entry in pool_input_surface()
        if "derived_disability_subset" in entry.provenance
    } == {"tax_exempt_disability_benefits"}


def test_partner_flag_manifest_entry_uses_pre_clone_enriched_boundary() -> None:
    transferred = {
        column
        for families in pool_transfer_target_families().values()
        for columns in families.values()
        for column in columns
    }
    assert "is_unmarried_partner_of_household_head" not in transferred
    manifest = pool_remaining_stage_input_manifest(_installed_variable_metadata_index())
    partner_entries = [
        entry
        for entry in manifest
        if entry.entity == "person"
        and entry.variable == "is_unmarried_partner_of_household_head"
        and entry.consumer == "_simulation_projection"
    ]
    assert len(partner_entries) == 1
    assert (
        partner_entries[0].provision == "pre_clone_source_and_acs_native_engine_input"
    )
    assert partner_entries[0].available_by == "pre_clone_enriched"


@pytest.mark.parametrize(
    ("phase", "operator_names", "physically_clone"),
    [
        ("pre_clone", POOL_PRE_CLONE_SOURCE_OPERATOR_ORDER, False),
        ("post_clone", POOL_POST_CLONE_SOURCE_OPERATOR_ORDER, True),
    ],
)
def test_source_operator_chains_are_availability_aware_and_source_blind(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    operator_names: tuple[str, ...],
    physically_clone: bool,
) -> None:
    asec = _source_frame()
    asec_tables = {entity: asec.table(entity).copy() for entity in asec.entities}
    asec_tables["person"]["PERIDNUM"] = ["asec-1", "asec-2"]
    asec = Frame(
        asec_tables,
        asec.schema,
        {"household": asec.weights_for("household")},
        asec.strata,
    )
    acs = _source_frame(offset=100.0)
    acs_tables = {entity: acs.table(entity).copy() for entity in acs.entities}
    first_output = "fixture_source_output_00"
    acs_tables["person"][first_output] = [900.0, 901.0]
    acs = Frame(
        acs_tables,
        acs.schema,
        {"household": acs.weights_for("household")},
        acs.strata,
    )
    assembled = assemble_spines(
        {"asec": asec, "acs": acs},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    boundary_frame = (
        clone_us_frame_for_puf_support(assembled) if physically_clone else assembled
    )

    calls: list[str] = []
    output_families: dict[str, dict[str, frozenset[str]]] = {}
    operators: dict[str, Callable[[Frame], Frame]] = {}
    for index, operator_name in enumerate(operator_names):
        family = multispine_pool_module._SOURCE_OPERATOR_FAMILIES[operator_name]
        output = f"fixture_source_output_{index:02d}"
        output_families[family] = {"person": frozenset({output})}

        def apply(
            available: Frame,
            *,
            name: str = operator_name,
            column: str = output,
            value: float = float(index + 1),
            person_weight_scale: float = 1.0,
        ) -> Frame:
            calls.append(name)
            if name == "with_us_immigration_inputs":
                assert person_weight_scale > 1.0
            else:
                assert person_weight_scale == 1.0
            assert "us_spine_assembly_manifest" not in available.metadata
            assert not available.mass_log
            person = available.table("person")
            assert ("person_support_channel" in person.columns) is physically_clone
            assert ("person_support_clone_index" in person.columns) is physically_clone
            assert person["PERIDNUM"].notna().all()
            updated = person.copy()
            updated[column] = value
            return _replace_person(available, updated)

        operators[operator_name] = apply

    original_getitem = pd.DataFrame.__getitem__

    def reject_source_channel_read(
        table: pd.DataFrame,
        key: object,
    ) -> object:
        keys = (
            [key]
            if isinstance(key, str)
            else list(key)
            if isinstance(key, (list, tuple))
            else []
        )
        if any(str(column).endswith("_support_channel") for column in keys):
            raise AssertionError("population source channel was read")
        return original_getitem(table, key)

    monkeypatch.setattr(pd.DataFrame, "__getitem__", reject_source_channel_read)
    result = multispine_pool_module._run_source_operator_chain(
        boundary_frame,
        phase=phase,
        operator_names=operator_names,
        operators=operators,
        output_families=output_families,
    )

    pool_rows = 8 if physically_clone else 4
    cps_rows = 4 if physically_clone else 2
    assert calls == list(operator_names)
    assert result.receipt["operator_order"] == list(operator_names)
    assert result.receipt["cps_source_evidence"] == {
        "column": "PERIDNUM",
        "person_rows": cps_rows,
    }
    for index, receipt in enumerate(result.receipt["suboperators"]):
        assert receipt["order_index"] == index
        assert receipt["operator"] == operator_names[index]
        assert receipt["pool_input_rows"]["person"] == pool_rows
        assert receipt["cps_available_rows"]["person"] == cps_rows
        assert receipt["operator_output_rows"]["person"] == cps_rows
        assert receipt["merged_rows"]["person"] == cps_rows
        assert receipt["operator_projection"] == {
            "selection": "PERIDNUM",
            "lineage_state_persisted": False,
            "support_role_metadata_exposed": physically_clone,
        }

    person = result.frame.table("person")
    cps = person["PERIDNUM"].notna()
    assert person.loc[cps, first_output].tolist() == [1.0] * cps_rows
    expected_acs = [900.0, 900.0, 901.0, 901.0] if physically_clone else [900.0, 901.0]
    assert sorted(person.loc[~cps, first_output].tolist()) == expected_acs
    unavailable = "fixture_source_output_01"
    assert person.loc[cps, unavailable].tolist() == [2.0] * cps_rows
    assert person.loc[~cps, unavailable].isna().all()
    assert result.frame.metadata == boundary_frame.metadata
    assert result.frame.mass_log == boundary_frame.mass_log


def test_predictor_prep_fills_cps_rows_without_overwriting_acs_native() -> None:
    asec = _source_frame()
    asec_tables = {entity: asec.table(entity).copy() for entity in asec.entities}
    asec_person = asec_tables["person"].drop(columns=["age"])
    asec_person["PERIDNUM"] = ["asec-1", "asec-2"]
    asec_person["A_AGE"] = [31, 52]
    asec_person["A_SEX"] = [1, 2]
    asec_person["OI_VAL"] = [0.0, 25.0]
    asec_person["OI_OFF"] = [0, 20]
    asec_tables["person"] = asec_person
    asec = Frame(
        asec_tables,
        asec.schema,
        {"household": asec.weights_for("household")},
        asec.strata,
    )

    acs = _source_frame()
    acs_tables = {entity: acs.table(entity).copy() for entity in acs.entities}
    acs_tables["person"]["age"] = [70.0, 80.0]
    acs_tables["person"]["is_female"] = [True, False]
    acs = Frame(
        acs_tables,
        acs.schema,
        {"household": acs.weights_for("household")},
        acs.strata,
    )
    assembled = assemble_spines(
        {"asec": asec, "acs": acs},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    result = prepare_multispine_puf_predictors(assembled)

    person = result.frame.table("person")
    cps = person["PERIDNUM"].notna()
    assert sorted(person.loc[cps, "age"].tolist()) == [31.0, 52.0]
    assert sorted(person.loc[~cps, "age"].tolist()) == [70.0, 80.0]
    assert sorted(person.loc[cps, "is_female"].tolist()) == [
        False,
        True,
    ]
    assert sorted(person.loc[~cps, "is_female"].tolist()) == [
        False,
        True,
    ]
    assert result.receipt["operator_order"] == ["derive_us_cps_carried_inputs"]


def test_schedule_d_derivation_preserves_existing_values_and_receipt() -> None:
    assembled = assemble_spines(
        {"asec": _source_frame(), "acs": _source_frame()},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    from microcosm.build.us_runtime.puf_support import (
        clone_us_frame_for_puf_support,
    )

    frame = clone_us_frame_for_puf_support(assembled)
    person = frame.table("person").copy()
    person["long_term_capital_gains_before_response"] = 100.0
    person["non_sch_d_capital_gains"] = 0.0
    person["schedule_d_capital_gain_distributions"] = np.nan
    person.loc[person.index[0], "schedule_d_capital_gain_distributions"] = 7.0
    frame = _replace_person(frame, person)

    result = _complete_schedule_d_input(frame)
    completed = result.frame
    receipt = result.receipt

    output = completed.table("person")["schedule_d_capital_gain_distributions"]
    assert output.loc[person.index[0]] == 7.0
    assert not output.isna().any()
    assert (output.loc[person.index[1:]] > 0.0).all()
    assert completed.metadata == frame.metadata
    assert receipt["preserved_nonnull_rows"] == 1
    assert receipt["filled_rows"] == len(person) - 1


def test_schedule_d_derivation_follows_each_persons_own_gain() -> None:
    from microcosm.build.us_runtime.capital_gain_distributions import (
        load_capital_gain_distribution_shares,
    )

    # Two people per tax unit: gains, amounts reported outside Schedule D, any
    # memo already there, and the gain each person's memo is a share of.
    units = [
        # The person listed first has no gain (microcosm#2105).
        ([0.0, 10_000.0], 0.0, [np.nan, np.nan], [0.0, 10_000.0]),
        ([6_000.0, 4_000.0], 0.0, [np.nan, np.nan], [6_000.0, 4_000.0]),
        # The unit's memo comes from its net gain, 3,000.
        ([-2_000.0, 5_000.0], 0.0, [np.nan, np.nan], [0.0, 3_000.0]),
        # A net loss, and gains reported outside Schedule D, have no memo.
        ([1_000.0, -5_000.0], 0.0, [np.nan, np.nan], [0.0, 0.0]),
        ([8_000.0, 1_000.0], 3_000.0, [np.nan, np.nan], [0.0, 0.0]),
    ]
    unit_ids = np.arange(1, len(units) + 2, dtype=np.int64)
    person_units = np.repeat(unit_ids, 2)
    # The last unit keeps an observed memo even alongside a long-term loss.
    gains = np.asarray([*(unit[0] for unit in units), [1_000.0, -9_000.0]]).ravel()
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(gains) + 1, dtype=np.int64),
            **{
                f"person_{entity}_id": person_units
                for entity in US_SCHEMA.group_entities
            },
            "long_term_capital_gains_before_response": gains,
            "non_sch_d_capital_gains": np.asarray(
                [*([unit[1], 0.0] for unit in units), [0.0, 0.0]]
            ).ravel(),
            "schedule_d_capital_gain_distributions": np.asarray(
                [*(unit[2] for unit in units), [np.nan, 7.0]]
            ).ravel(),
        }
    )
    frame = Frame(
        {
            "person": person,
            **{
                entity: pd.DataFrame({f"{entity}_id": unit_ids})
                for entity in US_SCHEMA.group_entities
            },
        },
        US_SCHEMA,
        {"household": Weights(np.ones(len(unit_ids)), WeightKind.DESIGN)},
    )

    result = _complete_schedule_d_input(frame)

    share = load_capital_gain_distribution_shares().schedule_d_cgd_share_of_lt_net_gains
    memo = result.frame.table("person")["schedule_d_capital_gain_distributions"]
    np.testing.assert_allclose(
        memo, [*(share * np.asarray([unit[3] for unit in units]).ravel()), 0.0, 7.0]
    )
    # Only the estimated memos are bounded by positive gains.
    assert (memo.iloc[:-2] <= np.clip(gains[:-2], 0.0, None)).all()
    assert result.receipt["derived_tax_units"] == len(units)
    assert result.receipt["partially_observed_tax_units_filled_with_zero"] == 1


def test_pool_asset_deferrals_are_typed_null_receipted_and_fail_when_stale() -> None:
    frame = _assembled_cloned_with_partial_take_up()

    result = materialize_pool_deferred_transfer_inputs(frame)

    person = result.frame.table("person")
    assert set(result.receipt["inputs"]) == set(POOL_DEFERRED_TRANSFER_INPUTS)
    for column, declaration in POOL_DEFERRED_TRANSFER_INPUTS.items():
        assert person[column].dtype == np.dtype("float64")
        assert person[column].isna().all()
        assert result.receipt["inputs"][column] == {
            **declaration,
            "status": "deferred_pending_source_donor",
            "rows": len(person),
            "null_rows": len(person),
        }

    with pytest.raises(ValueError, match="already exists; retire the stale deferral"):
        materialize_pool_deferred_transfer_inputs(result.frame)


def test_pool_asset_deferrals_materialize_the_declared_physical_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    declarations = {
        column: {**declaration, "physical_dtype": "float32"}
        for column, declaration in POOL_DEFERRED_TRANSFER_INPUTS.items()
    }
    monkeypatch.setattr(
        multispine_pool_module,
        "POOL_DEFERRED_TRANSFER_INPUTS",
        declarations,
    )

    result = materialize_pool_deferred_transfer_inputs(
        _assembled_cloned_with_partial_take_up()
    )

    person = result.frame.table("person")
    assert all(person[column].dtype == np.dtype("float32") for column in declarations)
    assert all(
        receipt["physical_dtype"] == "float32"
        for receipt in result.receipt["inputs"].values()
    )


def test_pool_seed_stage_preserves_inputs_and_receipts_disclosed_defaults() -> None:
    frame = _assembled_cloned_with_partial_take_up()
    before_person = frame.table("person")
    before_spm = frame.table("spm_unit")
    engine = _FakeEngine()

    result = seed_multispine_pool_inputs(frame, engine=engine)

    after_person = result.frame.table("person")
    after_spm = result.frame.table("spm_unit")
    measured_person = before_person["takes_up_medicare_if_eligible"].notna()
    measured_spm = before_spm["takes_up_tanf_if_eligible"].notna()
    assert (
        after_person.loc[measured_person, "takes_up_medicare_if_eligible"].tolist()
        == before_person.loc[measured_person, "takes_up_medicare_if_eligible"].tolist()
    )
    assert (
        after_person["takes_up_wic_if_eligible"].tolist()
        == before_person["takes_up_wic_if_eligible"].tolist()
    )
    assert (
        after_spm.loc[measured_spm, "takes_up_tanf_if_eligible"].tolist()
        == before_spm.loc[measured_spm, "takes_up_tanf_if_eligible"].tolist()
    )

    contract = load_take_up_contract()
    for program in contract.programs:
        if program.engine_class == "model_simulated":
            assert program.variable not in result.frame.table(program.entity).columns
            assert (
                result.receipt["programs"][program.variable]["provenance_kind"]
                == "engine_formula_simulated"
            )
            continue
        assert not result.frame.table(program.entity)[program.variable].isna().any()
    tanf = result.receipt["programs"]["takes_up_tanf_if_eligible"]
    assert tanf["provenance_kind"] == "administrative_seed_or_preserved_input"
    medicare = result.receipt["programs"]["takes_up_medicare_if_eligible"]
    assert medicare["provenance_kind"] == ("transferred_or_preserved_input")
    assert medicare["defaulted_rows"] == 0
    wic = result.receipt["programs"]["takes_up_wic_if_eligible"]
    assert wic["provenance_kind"] == "transferred_or_preserved_input"
    assert wic["defaulted_rows"] == 0

    spm = result.frame.table("spm_unit")
    source_id = support_source_id_column("spm_unit")
    clone_index = support_clone_index_column("spm_unit")
    for _source, rows in spm.groupby(source_id):
        assert set(rows[clone_index]) == {0, 1}
        assert rows["takes_up_tanf_if_eligible"].nunique() == 1


def test_simulated_ssi_lives_only_on_receipt_preserving_gate_view() -> None:
    frame = seed_multispine_pool_inputs(
        _assembled_cloned_with_partial_take_up(),
        engine=_FakeEngine(),
    ).frame
    engine = _FakeEngine()

    result = materialize_multispine_agreement_outputs(frame, engine=engine)

    assert "ssi" not in frame.table("person")
    assert "ssi" in result.frame.table("person")
    assert result.frame.metadata == frame.metadata
    assert result.receipt["persisted_to_pool"] is False
    assert result.receipt["formula_outputs"]["ssi"]["rows"] == frame.n("person")
    assert sum(map(len, engine.materialized_person_ids)) == frame.n("person")


def test_simulation_defaults_are_disposable_and_receipted() -> None:
    frame = seed_multispine_pool_inputs(
        _assembled_cloned_with_partial_take_up(),
        engine=_FakeEngine(),
    ).frame
    person = frame.table("person").copy()
    person.loc[person.index[0], "age"] = np.nan
    frame = _replace_person(frame, person)

    class ProjectionEngine(_FakeEngine):
        def variables(self) -> list[str]:
            return ["age"]

        def variable_metadata(self, name: str) -> object:
            assert name == "age"
            return SimpleNamespace(entity="person")

        def default_values(self, names: list[str]) -> dict[str, object]:
            assert names == ["age"]
            return {"age": 0.0}

        def materialize(
            self,
            bundle: Frame,
            variables: list[str],
            period: int,
        ) -> dict[str, np.ndarray]:
            assert not bundle.table("person")["age"].isna().any()
            return super().materialize(bundle, variables, period)

    result = materialize_multispine_agreement_outputs(
        frame,
        engine=ProjectionEngine(),
    )

    assert result.frame.table("person")["age"].isna().sum() == 1
    assert result.frame.table("person").loc[person.index[0], "ssi"] == 0.0
    assert result.receipt["simulation_projection_default_fills"]["age"] == {
        "entity": "person",
        "rows": 1,
        "value": 0.0,
        "persisted_to_pool": False,
    }


def test_deferred_asset_defaults_exist_only_on_disposable_simulation_view() -> None:
    frame = materialize_pool_deferred_transfer_inputs(
        seed_multispine_pool_inputs(
            _assembled_cloned_with_partial_take_up(),
            engine=_FakeEngine(),
        ).frame
    ).frame

    class AssetProjectionEngine(_FakeEngine):
        def variables(self) -> list[str]:
            return list(POOL_DEFERRED_TRANSFER_INPUTS)

        def variable_metadata(self, name: str) -> object:
            assert name in POOL_DEFERRED_TRANSFER_INPUTS
            return SimpleNamespace(entity="person")

        def default_values(self, names: list[str]) -> dict[str, object]:
            assert names == list(POOL_DEFERRED_TRANSFER_INPUTS)
            return {name: 0.0 for name in names}

        def materialize(
            self,
            bundle: Frame,
            variables: list[str],
            period: int,
        ) -> dict[str, np.ndarray]:
            person = bundle.table("person")
            assert all(
                person[column].eq(0.0).all() for column in POOL_DEFERRED_TRANSFER_INPUTS
            )
            return super().materialize(bundle, variables, period)

    result = materialize_multispine_agreement_outputs(
        frame,
        engine=AssetProjectionEngine(),
    )

    assert all(
        result.frame.table("person")[column].isna().all()
        for column in POOL_DEFERRED_TRANSFER_INPUTS
    )
    expected_rows = frame.n("person")
    assert result.receipt["simulation_projection_default_fills"] == {
        column: {
            "entity": "person",
            "rows": expected_rows,
            "value": 0.0,
            "persisted_to_pool": False,
        }
        for column in POOL_DEFERRED_TRANSFER_INPUTS
    }
