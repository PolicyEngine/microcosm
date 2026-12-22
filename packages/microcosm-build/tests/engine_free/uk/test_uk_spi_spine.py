from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime import spi_income, spi_spine, spi_support
from microcosm.build.uk_runtime.content_identity import uk_frame_content_identity
from microcosm.build.uk_runtime.frs_hmrc_source import FRS_HMRC_RETAINED_LEAF_COLUMNS
from microcosm.build.uk_runtime.geographic_expand import expand_uk_geographic_clones
from microcosm.build.uk_runtime.hmrc_income import (
    HMRC_SPI_BUILD_PERIOD,
    HMRC_SPI_INCOME_BAND_LOWER_BOUNDS,
    HMRC_SPI_INCOME_COMPONENTS,
    HMRCIncomeBandTargetRecord,
    HMRCIncomeSourceProvenance,
    HMRCIncomeTargetSet,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.receipt_counts import rounded_count
from microcosm.build.uk_runtime.spi_income import (
    FRS_ONLY_SPI_FILL_PERSON_COLUMNS,
    SPI_DONOR_REQUIRED_COLUMNS,
    SPI_INCOME_BAND_CARRIER_COLUMN,
    SPI_INCOME_BAND_LOWER_BOUND_COLUMN,
    SPI_INCOME_QRF_OUTPUT_COLUMNS,
    SPIDonorAgeModel,
    SPIEmploymentPayFloor,
    impute_uk_spi_income_support,
)
from microcosm.build.uk_runtime.spi_spine import (
    EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN,
    SPI_SPINE_PENSION_AGE_PRIOR_MASS_SHARE,
    SPI_SPINE_SUPPORT_DRAW,
    UKFRSHMRCSpineLeavesStageTransform,
    UKSPIIncomeSpineStageTransform,
    UKSPISupportChannelStageTransform,
    _assert_income_stage_parameters,
    _support_stage_parameters,
)
from microcosm.build.uk_runtime.spi_support import (
    HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN,
    SPI_LOSS_DRAW_COLUMNS,
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    UKSPISupportResult,
    build_uk_spi_support_channel,
    support_channel_column,
    support_source_id_column,
)
from microcosm.build.uk_runtime.terminal_gates import UKZeroWeightStratumDeclaration
from microcosm.frame import WeightKind
from test_support.microcosm_build.frame_contents import (
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.step_table_sharing import (
    SharingStep,
    check_input_unchanged_and_receipts_carried,
    check_no_fragmentation_warning,
    check_recorded_contents,
    check_result_shares_unchanged_columns,
    on_this_machine,
)
from test_support.microcosm_build.uk_spi_income import SPIChainDouble


def _base_frame(*, time_period: str = "2023", with_child: bool = False) -> object:
    person = pd.DataFrame(
        {
            "person_id": [2001, 1001],
            "person_household_id": [2, 1],
            "person_benunit_id": [201, 101],
            "age": [44, 40],
            "gender": ["FEMALE", "MALE"],
            "is_uc_claimant": [True, True],
            "employment_income": [20.0, 10.0],
            "self_employment_income": [0.0, 0.0],
            "savings_interest_income": [2.0, 1.0],
            "dividend_income": [20.0, 10.0],
            "private_pension_income": [0.0, 0.0],
            "property_income": [0.0, 0.0],
            # The twin's other income locates the copy's draw (microcosm#1428).
            "other_investment_income": [0.0, 0.0],
            "employee_pension_contributions": [3.0, 2.0],
            "employer_pension_contributions": [9.0, 6.0],
            "hmrc_spi_pay": [0.0, 0.0],
            "hmrc_spi_unemployment_benefit_income": [0.0, 0.0],
            "hmrc_spi_incapacity_benefit_income": [0.0, 0.0],
            "ossben_identifiable_subset": [0.0, 0.0],
            "srp_regular_code5": [0.0, 0.0],
            "employment_status": ["FT_EMPLOYED", "FT_EMPLOYED"],
            # Annual usual hours, as frs_spine writes them.
            "hours_worked": [30 * 365.25 / 7, 0.0],
            "miscellaneous_income": [0.0, 0.0],
            **{
                column: [0.0, 0.0]
                for column in FRS_ONLY_SPI_FILL_PERSON_COLUMNS
                if column
                not in {
                    "employee_pension_contributions",
                    "maternity_allowance_reported",
                }
            },
        }
    )
    if with_child:
        # A dependent child in household 1, paid CHILD.CHEARNS (microcosm#1663).
        child = person.loc[person["person_id"] == 1001].assign(
            person_id=1002, age=17, employment_income=15.0 * 52.0
        )
        person = pd.concat([person, child], ignore_index=True)
    benunit = pd.DataFrame({"benunit_id": [101, 201]})
    household = pd.DataFrame(
        {
            "household_id": [1, 2],
            "household_weight": [10.0, 20.0],
            "region": ["LONDON", "SCOTLAND"],
        }
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period=time_period,
        weight_kind=WeightKind.DESIGN,
    )


def _leaves_stage(
    tmp_path: Path,
    *,
    extra_adult_rows: tuple[dict[str, object], ...] = (),
    child_rows: tuple[dict[str, object], ...] = (),
) -> SourceStageSpec:
    adult = pd.DataFrame(
        [
            {"sernum": 1, "person": 1, "inearns": 4.0},
            {"sernum": 2, "person": 1, "inearns": 5.0},
            *extra_adult_rows,
        ]
    )
    child = pd.DataFrame(list(child_rows), columns=["sernum", "person", "chearns"])
    benefits = pd.DataFrame(
        {
            "sernum": [1, 2, 2],
            "person": [1, 1, 1],
            "benefit": [14, 17, 5],
            "benamt": [1.0, 2.0, 3.0],
            "var2": [0, 0, 0],
        }
    )
    # Person 1001 (sernum 1) is in a public-sector occupational scheme; person
    # 2001 (sernum 2) has only a personal pension, no employer scheme.
    penprov = pd.DataFrame({"sernum": [1, 2], "person": [1, 1], "stemppen": [2, 5]})
    job = pd.DataFrame({"sernum": [1, 2], "person": [1, 1], "jobsect": [2, 1]})
    adult_path = tmp_path / "adult.tab"
    child_path = tmp_path / "child.tab"
    benefits_path = tmp_path / "benefits.tab"
    penprov_path = tmp_path / "penprov.tab"
    job_path = tmp_path / "job.tab"
    adult.to_csv(adult_path, sep="\t", index=False)
    child.to_csv(child_path, sep="\t", index=False)
    benefits.to_csv(benefits_path, sep="\t", index=False)
    penprov.to_csv(penprov_path, sep="\t", index=False)
    job.to_csv(job_path, sep="\t", index=False)

    def artifact(path: Path, table: str) -> dict[str, object]:
        import hashlib

        return {
            "role": "frs_table",
            "table": table,
            "kind": "licensed_microdata",
            "format": "tab",
            "locator": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
            "runtime_sha256_required": True,
        }

    return SourceStageSpec.from_mapping(
        {
            "stage": "frs_hmrc_spine_leaves",
            "survey": "Synthetic FRS",
            "source": "local synthetic tabs",
            "grain": "person",
            "artifacts": [
                artifact(adult_path, "adult"),
                artifact(child_path, "child"),
                artifact(benefits_path, "benefits"),
                artifact(penprov_path, "penprov"),
                artifact(job_path, "job"),
            ],
            "operations": [
                {"kind": "retain_adjudicated_frs_hmrc_leaves"},
                {
                    "kind": "draw_employer_pension_contributions_from_rate_bands",
                    "output": EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN,
                },
            ],
            "outputs": [
                "hmrc_spi_pay",
                "hmrc_spi_unemployment_benefit_income",
                "hmrc_spi_incapacity_benefit_income",
                "ossben_identifiable_subset",
                "srp_regular_code5",
                EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN,
            ],
        }
    )


def test_spine_leaves_align_by_raw_person_id_not_position(tmp_path: Path) -> None:
    transform = UKFRSHMRCSpineLeavesStageTransform(
        tmp_path,
        stage=_leaves_stage(tmp_path),
    )

    result = transform(_base_frame())
    person = result.table("person")

    assert person["person_id"].tolist() == [2001, 1001]
    assert person["hmrc_spi_pay"].tolist() == pytest.approx([5.0 * 52.0, 4.0 * 52.0])
    assert person["hmrc_spi_incapacity_benefit_income"].tolist() == pytest.approx(
        [2.0 * 52.0, 0.0]
    )
    # Employer contributions come from an ASHE rate draw on pay (microcosm#1069
    # c9): person 2001 has no employer scheme; person 1001's public-sector
    # occupational scheme pays between 0% and 30% of their 10 of pay.
    employer = person[EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN].tolist()
    assert employer[0] == 0.0
    assert 0.0 <= employer[1] <= 3.0
    evidence = transform.last_result.evidence()["employer_pension_contributions"]
    assert evidence["members_with_earnings"] == 1


def test_spine_leaves_give_a_dependent_child_their_pay(tmp_path: Path) -> None:
    # A dependent child's pay is CHILD.CHEARNS (PolicyEngine/microcosm#1663),
    # and the HMRC pay leaf carries it as it carries an adult's ADULT.INEARNS
    # (Vahid's final review of PolicyEngine/microcosm#1663).
    stage = _leaves_stage(
        tmp_path, child_rows=({"sernum": 1, "person": 2, "chearns": 15.0},)
    )

    result = UKFRSHMRCSpineLeavesStageTransform(tmp_path, stage=stage)(
        _base_frame(with_child=True)
    )
    pay = result.table("person").set_index("person_id")["hmrc_spi_pay"]

    assert pay.loc[1002] == pytest.approx(15.0 * 52.0)
    assert pay.loc[1001] == pytest.approx(4.0 * 52.0)
    assert pay.loc[2001] == pytest.approx(5.0 * 52.0)


def test_spine_leaves_need_the_child_tab(tmp_path: Path) -> None:
    stage = _leaves_stage(tmp_path)
    stage = replace(
        stage,
        artifacts=tuple(a for a in stage.artifacts if a.get("table") != "child"),
    )

    with pytest.raises(ValueError, match="child"):
        UKFRSHMRCSpineLeavesStageTransform(tmp_path, stage=stage)(_base_frame())


def test_spine_leaves_fail_closed_on_unknown_raw_person(tmp_path: Path) -> None:
    stage = _leaves_stage(
        tmp_path,
        extra_adult_rows=({"sernum": 9, "person": 1, "inearns": 1.0},),
    )

    with pytest.raises(ValueError, match="absent from the raw spine") as caught:
        UKFRSHMRCSpineLeavesStageTransform(tmp_path, stage=stage)(_base_frame())
    # The refusal counts the unknown people and names none (microcosm#931).
    assert str(caught.value).startswith("Raw FRS retained leaves contain 1 person")
    assert "9001" not in str(caught.value)


def test_spine_leaves_sampled_rung_restricts_to_surviving_people(
    tmp_path: Path,
) -> None:
    # A #627 rung subsamples households after frs_spine, so raw-tab person
    # coverage legitimately exceeds the frame; the sampled posture restricts
    # the raw surface to the survivors while f100 keeps the strict fence.
    stage = _leaves_stage(
        tmp_path,
        extra_adult_rows=({"sernum": 9, "person": 1, "inearns": 1.0},),
    )

    result = UKFRSHMRCSpineLeavesStageTransform(
        tmp_path, stage=stage, sampled_rung=True
    )(_base_frame())
    person = result.table("person")

    assert person["person_id"].tolist() == [2001, 1001]
    assert person["hmrc_spi_pay"].tolist() == pytest.approx([5.0 * 52.0, 4.0 * 52.0])


def _support_stage() -> SourceStageSpec:
    return SourceStageSpec.from_mapping(
        {
            "stage": "spi_support_channel",
            "survey": "Synthetic FRS",
            "source": "local synthetic frame",
            "grain": "household",
            "artifacts": [],
            "operations": [
                {
                    "kind": "stack_zero_weight_donors",
                    "count": 10000,
                    "seed": 42,
                    "salt": "spi_support_channel:inclusion",
                    "draw": SPI_SPINE_SUPPORT_DRAW,
                },
                {
                    "kind": "gate_zero_weight_strata",
                    "declarations": [
                        {
                            "name": "e7_spi_synthetic_share",
                            "selector": {HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN: True},
                            "maximum_zero_weight_rows_rule": {
                                "rule": "binomial_share_band",
                                "sigma": 4,
                            },
                            "reason": "synthetic fixture",
                        }
                    ],
                },
                {
                    "kind": "allocate_zero_weight_prior_mass",
                    "share": 0.5,
                    "strata": ["region"],
                },
            ],
            "outputs": ["household_is_spi_synthetic"],
        }
    )


def test_support_transform_refuses_manifest_code_drift() -> None:
    stage = SourceStageSpec.from_mapping(
        {
            **_support_stage().__dict__,
            "operations": [
                {"kind": "stack_zero_weight_donors", "count": 9999, "seed": 42},
                {"kind": "gate_zero_weight_strata", "declarations": []},
                {
                    "kind": "allocate_zero_weight_prior_mass",
                    "share": 0.5,
                    "strata": ["region"],
                },
            ],
        }
    )

    with pytest.raises(ValueError, match="count drifted"):
        UKSPISupportChannelStageTransform(stage=stage)(_base_frame())


def test_share_support_gate_fails_above_its_maximum() -> None:
    household = pd.DataFrame(
        {
            "household_id": [1, 2],
            "household_weight": [10.0, 20.0],
            "region": ["LONDON", "LONDON"],
        }
    )
    declaration = UKZeroWeightStratumDeclaration(
        name="e7_spi_synthetic_share",
        selector={HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN: True},
        maximum_zero_weight_rows=1,
        reason="synthetic fixture",
    )
    # An expected count of 2 over 2 households copies both.
    with pytest.raises(ValueError, match="exceed"):
        build_uk_spi_support_channel(
            person=_base_frame().table("person"),
            benunit=_base_frame().table("benunit"),
            household=household,
            expected_spi_households=2,
            zero_weight_declarations=(declaration,),
        )


def _fake_fit_label(targets: tuple[str, ...]) -> str:
    return (
        "stage1"
        if "gift_aid" in targets
        else "reference"
        if "hmrc_spi_pay" in targets
        else "stage2"
    )


class _FakeQRF(SPIChainDouble):
    events: list[tuple[str, tuple[str, ...], list[float]]] = []
    instances: list[_FakeQRF] = []

    def __init__(
        self,
        n_estimators: int,
        seed: int,
        gate_calibration: str = "in_sample",
        gate_level_columns: tuple[str | tuple[str, ...], ...] = (),
    ) -> None:
        self.seed = seed
        self.gate_calibration = gate_calibration
        self.gate_level_columns = tuple(gate_level_columns)
        # One-hot groups flattened, for the checks on what each forest got.
        self.level_column_names = tuple(
            name
            for entry in self.gate_level_columns
            for name in ((entry,) if isinstance(entry, str) else entry)
        )
        self.targets: tuple[str, ...] = ()
        self.weight_kind = "unknown"
        type(self).instances.append(self)

    def fit(self, frame, predictors, targets, weights, groups=None):
        self.targets = tuple(targets)
        self.weight_kind = weights
        label = _fake_fit_label(self.targets)
        dividend = (
            frame.table("person")["dividend_income"].tolist()
            if "dividend_income" in frame.table("person")
            else []
        )
        self.events.append((label, tuple(targets), dividend))
        return self

    def regimes(self):
        return dict.fromkeys(self.targets, "zero_inflated_positive")

    def gate_outcomes(self):
        outcome = None if self.gate_calibration == "in_sample" else "cross_fitted"
        return dict.fromkeys(self.targets, outcome)

    def gate_levels(self):
        # Every declared level column gets an offset on the first target only.
        levels = tuple(f"{column}=1" for column in self.level_column_names)
        return {
            target: levels if position == 0 else ()
            for position, target in enumerate(self.targets)
        }

    def gate_level_reports(self):
        if not self.gate_level_columns:
            return {}
        return {
            target: {
                "fit": "offsets" if position == 0 else "no_supported_level",
                "levels": list(levels),
                "reference_levels": [],
                "thin_levels": [],
            }
            for position, (target, levels) in enumerate(self.gate_levels().items())
        }

    def sign_classes(self, target):
        return (0, 1)

    def conditional_uniforms(self, frame, *, sign_placement, quantile_placement):
        from microcosm.fit import ConditionalUniforms

        return ConditionalUniforms(
            quantiles={t: np.asarray(quantile_placement[t]) for t in self.targets},
            sign_uniforms={t: np.asarray(sign_placement[t]) for t in self.targets},
            degenerate=(),
            ungated=(),
        )

    def predict_from_uniforms(self, predictors, *, quantiles, sign_uniforms):
        return self.predict(predictors)

    def predict(self, predictors):
        rows = len(predictors)
        values: dict[str, np.ndarray] = {}
        for column in self.targets:
            if column == "hmrc_spi_miscellaneous_employment_income":
                values[column] = np.zeros(rows)
            elif column == "dividend_income":
                values[column] = 100.0 + np.arange(rows, dtype=float)
            elif column in {"gift_aid", "charitable_investment_gifts"}:
                values[column] = np.ones(rows)
            elif column == "savings_interest_income":
                values[column] = np.full(rows, 5.0)
            else:
                values[column] = np.full(rows, 2.0)
        return pd.DataFrame(values)


def _donor_file(tmp_path: Path) -> Path:
    path = tmp_path / "put2324uk.tab"
    row = {column: 0.0 for column in SPI_DONOR_REQUIRED_COLUMNS}
    row.update(
        {
            "SEX": 1,
            "FACT": 1.0,
            "GORCODE": 8,
            "AGERANGE": 1,
            "PAY": 10.0,
            "TEI": 10.0,
            "TI": 10.0,
            # Annex A bridge codes consistent with the leaves: pay is the main
            # source, no trade pages, below State Pension age.
            "MAINSRCE": 1,
            "SEINC_NUM": 0,
            "SPA": 0,
        }
    )
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    return path


def _synthetic_hmrc_targets(path: Path) -> HMRCIncomeTargetSet:
    upper_bounds = (*HMRC_SPI_INCOME_BAND_LOWER_BOUNDS[1:], None)
    targets = tuple(
        HMRCIncomeBandTargetRecord(
            name=f"synthetic/{component}/{measure}/{lower_bound}",
            component=component,
            measure=measure,
            unit="people" if measure == "count" else "GBP",
            value=1_000.0 if measure == "count" else 1_000_000.0,
            period=HMRC_SPI_BUILD_PERIOD,
            total_income_lower_bound=lower_bound,
            total_income_upper_bound=upper_bound,
        )
        for lower_bound, upper_bound in zip(
            HMRC_SPI_INCOME_BAND_LOWER_BOUNDS,
            upper_bounds,
            strict=True,
        )
        for component in HMRC_SPI_INCOME_COMPONENTS
        for measure in ("count", "amount")
    )
    return HMRCIncomeTargetSet(
        source=HMRCIncomeSourceProvenance(
            local_path=path,
            sha256="0" * 64,
            publication_url="https://example.test/hmrc",
            ods_url="https://example.test/hmrc.ods",
            source_vintage="2023-24",
            source_tax_year="2023-24",
            source_tax_year_start=2023,
            build_period=HMRC_SPI_BUILD_PERIOD,
            table_names=("Table_3_6", "Table_3_7"),
            size_bytes=path.stat().st_size,
            mime_type="application/vnd.oasis.opendocument.spreadsheet",
        ),
        targets=targets,
    )


def test_spi_income_zero_initializes_frs_charity_and_keeps_frs_dividends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeQRF.events = []
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    monkeypatch.setattr(
        spi_income,
        "_verify_spi_donor_identity",
        lambda path: SimpleNamespace(path=path),
    )
    monkeypatch.setattr(
        spi_income,
        "_refresh_disability_derived_inputs",
        lambda person, *, spi_people, category_rates=None, flag_rates=None: person,
    )
    support = build_uk_spi_support_channel(
        person=_base_frame().table("person"),
        benunit=_base_frame().table("benunit"),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "household_weight": [10.0, 20.0],
                "region": ["LONDON", "SCOTLAND"],
            }
        ),
        expected_spi_households=2,
        zero_weight_declarations=(
            UKZeroWeightStratumDeclaration(
                name="e7_spi_synthetic_share",
                selector={HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN: True},
                maximum_zero_weight_rows=2,
                reason="synthetic fixture",
            ),
        ),
    )

    result = impute_uk_spi_income_support(
        support,
        _donor_file(tmp_path),
        donor_sample_size=None,
        state_pension_age=66,
        initialize_frs_channel_columns={
            "gift_aid": 0.0,
            "charitable_investment_gifts": 0.0,
        },
        allow_in_sample_reference=True,
    )
    person = result.person
    base = person[support_channel_column("person")] != SPI_SYNTHETIC_SUPPORT_CHANNEL
    spi = ~base

    assert person.loc[base, "gift_aid"].tolist() == [0.0, 0.0]
    assert person.loc[base, "charitable_investment_gifts"].tolist() == [0.0, 0.0]
    # Unmeasured on the FRS instrument, so the base channel carries the
    # stage-time zero — the explicit initialization above and this fill are
    # now the same semantics, and the artifact ships no NaN.
    assert person.loc[base, "hmrc_spi_employment_benefits"].eq(0.0).all()
    # FRS rows keep their reported dividends (uk-data#498, microcosm#1095).
    reported = support.person[support_channel_column("person")] != (
        SPI_SYNTHETIC_SUPPORT_CHANNEL
    )
    assert (
        person.loc[base, "dividend_income"].tolist()
        == support.person.loc[reported, "dividend_income"].tolist()
    )
    assert person.loc[spi, "dividend_income"].tolist() == [100.0, 101.0]
    # The tape forest, then one FRS reference forest per cross-fit fold
    # (microcosm#840), then the FRS-only fill; every FRS fit sees reported
    # dividends only.
    labels = [event[0] for event in _FakeQRF.events]
    assert labels[0] == "stage1" and labels[-1] == "stage2"
    assert labels[1:-1] and set(labels[1:-1]) == {"reference"}
    assert len(labels) - 2 == len(result.stage1_transport["fold_receipts"])
    for event in _FakeQRF.events[1:-1]:
        assert set(event[2]) <= {20.0, 10.0} and event[2]
    assert _FakeQRF.events[-1][2] == [20.0, 10.0]
    # Every stage-1 output stays, except the two loss draws the stage moves into
    # loss_relief and drops (microcosm#1095).
    assert set(SPI_INCOME_QRF_OUTPUT_COLUMNS) - set(SPI_LOSS_DRAW_COLUMNS) <= set(
        person.columns
    )
    assert not set(SPI_LOSS_DRAW_COLUMNS) & set(person.columns)


def test_reviewed_absent_incapacity_signal_raises(tmp_path: Path) -> None:
    _FakeQRF.events = []
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    monkeypatch.setattr(
        spi_income,
        "_verify_spi_donor_identity",
        lambda path: SimpleNamespace(path=path),
    )
    monkeypatch.setattr(
        spi_income,
        "_refresh_disability_derived_inputs",
        lambda person, *, spi_people, category_rates=None, flag_rates=None: person,
    )
    support = build_uk_spi_support_channel(
        person=_base_frame()
        .table("person")
        .assign(incapacity_benefit_reported=[1.0, 0.0]),
        benunit=_base_frame().table("benunit"),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "household_weight": [10.0, 20.0],
                "region": ["LONDON", "SCOTLAND"],
            }
        ),
        expected_spi_households=2,
        zero_weight_declarations=(
            UKZeroWeightStratumDeclaration(
                name="e7_spi_synthetic_share",
                selector={HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN: True},
                maximum_zero_weight_rows=2,
                reason="synthetic fixture",
            ),
        ),
    )

    with pytest.raises(ValueError, match="now carries non-default source signal"):
        try:
            impute_uk_spi_income_support(
                support,
                _donor_file(tmp_path),
                donor_sample_size=None,
                state_pension_age=66,
                allow_in_sample_reference=True,
            )
        finally:
            monkeypatch.undo()


def _committed_stage(name: str) -> SourceStageSpec:
    from microcosm.build.country_spec import load_country_spec

    spec = load_country_spec("uk")
    assert spec.sources is not None
    return spec.sources.stage_map()[name]


def _with_mutated_operation(
    stage: SourceStageSpec, kind: str, **overrides: object
) -> SourceStageSpec:
    operations = []
    for operation in stage.operations:
        payload: dict[str, object] = {
            "kind": operation.kind,
            **dict(operation.parameters),
        }
        if operation.kind == kind:
            payload.update(overrides)
        operations.append(payload)
    return SourceStageSpec.from_mapping({**stage.__dict__, "operations": operations})


def test_spi_spine_parsed_inputs_match_the_path_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _FakeQRF.events = []
    _FakeQRF.instances = []
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    monkeypatch.setattr(
        spi_income,
        "_refresh_disability_derived_inputs",
        lambda person, *, spi_people, category_rates=None, flag_rates=None: person,
    )

    # This test checks parsed/path source resolution, independently of the engine.
    # Real index coverage lives in test_uk_spi_income.py.
    def uprating_factors(year, *, rebased_columns=None):
        return (
            {column: 1.25 for column in SPI_INCOME_QRF_OUTPUT_COLUMNS},
            {"from_period": 2023, "to_period": year, "basis": "synthetic_test"},
        )

    monkeypatch.setattr(spi_income, "_spi_income_uprating_factors", uprating_factors)
    # State Pension age is an engine read; the engine lane covers the real
    # model (tests/engine/uk/test_uk_spi_state_pension_age.py).
    monkeypatch.setattr(
        spi_spine,
        "load_spi_donor_age_model",
        lambda _build_period: SPIDonorAgeModel(
            populations={
                (sex, age): 1.0 for sex in ("MALE", "FEMALE") for age in range(0, 91)
            },
            state_pension_age=66,
            source="engine-free fixture",
        ),
    )
    # The minimum wage is an engine read too; tests/engine/uk/
    # test_uk_spi_income.py reads the real parameter.
    monkeypatch.setattr(
        spi_spine,
        "load_spi_employment_pay_floor",
        lambda _build_period: SPIEmploymentPayFloor(
            age_thresholds=(0.0, 18.0, 21.0),
            hourly_rates=(6.40, 8.60, 11.44),
            weeks_in_year=52.0,
            instant="2024-04-30",
            source="engine-free fixture",
        ),
    )
    support_frame = UKSPISupportChannelStageTransform(
        stage=_committed_stage("spi_support_channel"),
        sample_fraction=0.0002,
        # The pension-age allocation stratum (microcosm#1069 c6) reads State
        # Pension age from the engine unless the test passes it.
        state_pension_age=66,
    )(_base_frame(time_period=HMRC_SPI_BUILD_PERIOD))
    income_stage = _with_mutated_operation(
        _committed_stage("hmrc_spi_income_spine"),
        "fit_weighted_qrf_stage1",
        sample_size=1,
    )
    donor_path = _donor_file(tmp_path)
    ods_path = tmp_path / "synthetic-hmrc.ods"
    ods_path.write_bytes(b"synthetic hmrc source")
    source_targets = _synthetic_hmrc_targets(ods_path)
    ods_identity = object()
    resolved: list[str] = []

    def verify_donor(path):
        assert path == donor_path
        resolved.append("donor")
        return SimpleNamespace(path=donor_path.resolve())

    def verify_targets(path):
        assert path == ods_path
        resolved.append("target identity")
        return ods_identity

    def materialize_targets(identity, *, build_period):
        assert identity is ods_identity
        assert build_period == HMRC_SPI_BUILD_PERIOD
        resolved.append("targets")
        return source_targets

    monkeypatch.setattr(spi_spine, "verify_spi_donor_identity", verify_donor)
    monkeypatch.setattr(spi_spine, "verify_hmrc_spi_collated_ods", verify_targets)
    monkeypatch.setattr(
        spi_spine,
        "materialize_hmrc_spi_income_band_targets",
        materialize_targets,
    )
    path_transform = UKSPIIncomeSpineStageTransform(
        donor_path,
        ods_path,
        stage=income_stage,
        donor_sample_size=1,
        sampled_rung=True,
    )
    from_path = path_transform(support_frame)
    assert resolved == ["donor", "target identity", "targets"]

    def unexpected_loader(*_args, **_kwargs):
        raise AssertionError("parsed inputs must bypass source resolution")

    monkeypatch.setattr(
        spi_spine,
        "verify_spi_donor_identity",
        unexpected_loader,
    )
    monkeypatch.setattr(
        spi_spine,
        "verify_hmrc_spi_collated_ods",
        unexpected_loader,
    )
    monkeypatch.setattr(
        spi_spine,
        "materialize_hmrc_spi_income_band_targets",
        unexpected_loader,
    )
    monkeypatch.setattr(
        spi_income,
        "_verify_spi_donor_identity",
        unexpected_loader,
    )
    seam_transform = UKSPIIncomeSpineStageTransform(
        donor_path,
        ods_path,
        stage=income_stage,
        donor_sample_size=1,
        sampled_rung=True,
        donor_table=pd.read_csv(donor_path, delimiter="\t"),
        source_targets=source_targets,
    )
    from_seam = seam_transform(support_frame)

    assert uk_frame_content_identity(from_path) == uk_frame_content_identity(from_seam)
    assert path_transform.checkpoint_metadata() == seam_transform.checkpoint_metadata()
    pay_floor = path_transform.checkpoint_metadata()["evidence"]["employment_pay_floor"]
    assert pay_floor["step"] == "spi_employment_pay_floor_before_stage2"
    assert pay_floor["source"] == "engine-free fixture"
    # The declared stage-1 level columns reach the tape forest and the
    # reference forests, encoded as the forests read them; stage 2 has none.
    by_fit: dict[str, list[_FakeQRF]] = {}
    for fit in _FakeQRF.instances:
        if fit.targets:
            by_fit.setdefault(_fake_fit_label(fit.targets), []).append(fit)
    assert set(by_fit) == {"stage1", "reference", "stage2"}
    for label in ("stage1", "reference"):
        for fit in by_fit[label]:
            # The binaries go as columns, each categorical's one-hots as a group.
            plain = [e for e in fit.gate_level_columns if isinstance(e, str)]
            grouped = [e for e in fit.gate_level_columns if not isinstance(e, str)]
            assert plain == ["has_pay", "has_trade"]
            assert [group[0].rsplit("_", 1)[0] for group in grouped] == [
                "spi_age_band",
                "main_source",
            ]
            names = fit.level_column_names
            assert any(column.startswith("spi_age_band_") for column in names)
            assert any(column.startswith("main_source_") for column in names)
    assert all(not fit.gate_level_columns for fit in by_fit["stage2"])
    # The levels they got are in the evidence.
    gate_level_evidence = path_transform.checkpoint_metadata()["evidence"][
        "gate_levels"
    ]
    assert gate_level_evidence["declared"] == [
        "spi_age_band",
        "main_source",
        "has_pay",
        "has_trade",
    ]
    offsets = gate_level_evidence["offset_levels"]
    assert any(key.startswith("uk_spi_2023_24_income:") for key in offsets)
    assert any(key.startswith("uk_frs_reference_conditional:") for key in offsets)
    # So does what each level fit came to, and the settings behind them.
    fits = gate_level_evidence["level_fits"]
    assert any(key.startswith("uk_spi_2023_24_income:") for key in fits)
    assert any(key.startswith("uk_frs_reference_conditional:") for key in fits)
    assert set(gate_level_evidence["settings"]) == {
        "min_rows_per_sign_class",
        "ridge",
        "balance_tolerance",
    }


def test_income_stage_parameters_accept_the_committed_manifest() -> None:
    _assert_income_stage_parameters(
        _committed_stage("hmrc_spi_income_spine"),
        seed=42,
        qrf_estimators=100,
        donor_sample_size=100_000,
    )


def test_income_stage_parameters_refuse_a_base_channel_redraw() -> None:
    stage = _committed_stage("hmrc_spi_income_spine")
    operations = [
        {"kind": operation.kind, **dict(operation.parameters)}
        for operation in stage.operations
    ]
    operations.append(
        {
            "kind": "redraw_columns_from_fitted_qrf",
            "fit": "stage1",
            "columns": ["dividend_income"],
            "rows": "base_support_channel",
        }
    )
    stage = SourceStageSpec.from_mapping({**stage.__dict__, "operations": operations})
    with pytest.raises(ValueError, match="must not redraw FRS-channel incomes"):
        _assert_income_stage_parameters(
            stage, seed=42, qrf_estimators=100, donor_sample_size=100_000
        )


@pytest.mark.parametrize(
    ("kind", "parameter", "value", "message"),
    [
        ("fit_weighted_qrf_stage1", "recipient_role_column", None, "recipient role"),
        ("fit_weighted_qrf_stage1", "recipient_role_column", "is_adult", "role"),
        (
            "fit_weighted_qrf_stage2",
            "target_population",
            "spi_synthetic_support_channel",
            "target population",
        ),
        (
            "floor_spi_employment_pay_at_minimum_wage",
            "weeks_in_year",
            365.25 / 7,
            "floor_spi_employment_pay_at_minimum_wage declaration drifted",
        ),
        (
            "redraw_dominant_spi_identity_draws",
            "maximum_copy_share",
            0.6,
            "redraw_dominant_spi_identity_draws declaration drifted",
        ),
    ],
)
def test_income_stage_parameters_refuse_a_recipient_domain_drift(
    kind, parameter, value, message
) -> None:
    stage = _with_mutated_operation(
        _committed_stage("hmrc_spi_income_spine"), kind, **{parameter: value}
    )
    with pytest.raises(ValueError, match=message):
        _assert_income_stage_parameters(
            stage, seed=42, qrf_estimators=100, donor_sample_size=100_000
        )


def test_income_stage_parameters_refuse_frs_initialization_drift() -> None:
    stage = _with_mutated_operation(
        _committed_stage("hmrc_spi_income_spine"),
        "fit_weighted_qrf_stage1",
        initialize_frs_channel_columns={
            "gift_aid": 1.0,
            "charitable_investment_gifts": 0.0,
        },
    )
    with pytest.raises(ValueError, match="initialization map drifted"):
        _assert_income_stage_parameters(
            stage, seed=42, qrf_estimators=100, donor_sample_size=100_000
        )


def test_income_stage_parameters_refuse_stage2_output_drift() -> None:
    committed = _committed_stage("hmrc_spi_income_spine")
    stage2 = next(
        operation
        for operation in committed.operations
        if operation.kind == "fit_weighted_qrf_stage2"
    )
    stage = _with_mutated_operation(
        committed,
        "fit_weighted_qrf_stage2",
        outputs=list(stage2.parameters["outputs"])[:-1],
    )
    with pytest.raises(ValueError, match="stage-2 outputs drifted"):
        _assert_income_stage_parameters(
            stage, seed=42, qrf_estimators=100, donor_sample_size=100_000
        )


def test_support_stage_parameters_accept_the_committed_manifest() -> None:
    count, share, strata, declarations, pension_age_share = _support_stage_parameters(
        _committed_stage("spi_support_channel"), seed=42
    )
    assert count == 10000
    assert share == 0.5
    assert strata == ("region",)
    # The one share gate, bounded by the four-sigma binomial band rather than
    # a fixed maximum (microcosm#931).
    (declaration,) = declarations
    assert declaration["name"] == "e7_spi_synthetic_share"
    assert declaration["selector"] == {HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN: True}
    assert declaration["maximum_zero_weight_rows_rule"] == {
        "rule": "binomial_share_band",
        "sigma": 4.0,
    }
    assert "maximum_zero_weight_rows" not in declaration
    assert pension_age_share == SPI_SPINE_PENSION_AGE_PRIOR_MASS_SHARE


@pytest.mark.parametrize(
    ("kind", "changes", "message"),
    [
        (
            "stack_zero_weight_donors",
            {"draw": "uniform_without_replacement"},
            "keyed Bernoulli share draw",
        ),
        ("stack_zero_weight_donors", {"salt": "spi_support_channel"}, "salt drifted"),
        ("stack_zero_weight_donors", {"salt": None}, "salt drifted"),
        (
            "allocate_zero_weight_prior_mass",
            {"geographic_clone_stratum": "clone_index"},
            "by geographic clone",
        ),
        (
            "allocate_zero_weight_prior_mass",
            {"geographic_clone_stratum": None},
            "by geographic clone",
        ),
    ],
)
def test_support_stage_parameters_refuse_draw_salt_and_clone_stratum_drift(
    kind: str, changes: dict, message: str
) -> None:
    committed = _committed_stage("spi_support_channel")
    operations = []
    for operation in committed.operations:
        payload = {"kind": operation.kind, **dict(operation.parameters)}
        if operation.kind == kind:
            payload.update(changes)
            payload = {
                key: value for key, value in payload.items() if value is not None
            }
        operations.append(payload)
    stage = SourceStageSpec.from_mapping(
        {**committed.__dict__, "operations": operations}
    )
    with pytest.raises(ValueError, match=message):
        _support_stage_parameters(stage, seed=42)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"pension_age_share": 0.31}, "pension-age prior-mass share drifted"),
        (
            {"pension_age_stratum": "household_head_at_state_pension_age"},
            "stratum must",
        ),
        (
            {"pension_age_share": None},
            "pension-age stratum declared without a share",
        ),
    ],
)
def test_support_stage_parameters_refuse_pension_age_drift(
    changes: dict, message: str
) -> None:
    committed = _committed_stage("spi_support_channel")
    operations = []
    for operation in committed.operations:
        payload = {"kind": operation.kind, **dict(operation.parameters)}
        if operation.kind == "allocate_zero_weight_prior_mass":
            payload.update(changes)
            payload = {
                key: value for key, value in payload.items() if value is not None
            }
        operations.append(payload)
    stage = SourceStageSpec.from_mapping(
        {**committed.__dict__, "operations": operations}
    )
    with pytest.raises(ValueError, match=message):
        _support_stage_parameters(stage, seed=42)


def test_support_transform_refuses_missing_builder_weight_kind(monkeypatch) -> None:
    frame = _base_frame()

    def _stub_builder(*_args, **_kwargs) -> UKSPISupportResult:
        return UKSPISupportResult(
            person=frame.table("person").copy(),
            benunit=frame.table("benunit").copy(),
            household=frame.table("household").copy(),
            id_multiplier=1,
            spi_household_ids=(),
            household_weight_kind=None,
        )

    monkeypatch.setattr(
        "microcosm.build.uk_runtime.spi_spine.build_uk_spi_support_channel",
        _stub_builder,
    )
    transform = UKSPISupportChannelStageTransform(
        stage=_committed_stage("spi_support_channel"), state_pension_age=66
    )

    with pytest.raises(ValueError, match="importance household weights"):
        transform(frame)


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "e7_spi_synthetic_preclone"},
        {"selector": {HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN: False}},
        {"maximum_zero_weight_rows": 20000},
        {"maximum_zero_weight_rows_rule": None, "maximum_zero_weight_rows": 10000},
        {"maximum_zero_weight_rows_rule": {"rule": "normal_band", "sigma": 4}},
        {"maximum_zero_weight_rows_rule": {"rule": "binomial_share_band", "sigma": 3}},
        {"maximum_zero_weight_rows_rule": {"rule": "binomial_share_band"}},
        {"reason": " "},
    ],
)
def test_support_stage_parameters_refuse_gate_declaration_drift(changes: dict) -> None:
    committed = _committed_stage("spi_support_channel")
    gate = next(
        operation
        for operation in committed.operations
        if operation.kind == "gate_zero_weight_strata"
    )
    declaration = {**dict(gate.parameters["declarations"][0]), **changes}
    declaration = {
        key: value for key, value in declaration.items() if value is not None
    }
    stage = _with_mutated_operation(
        committed, "gate_zero_weight_strata", declarations=[declaration]
    )
    with pytest.raises(ValueError, match="gate declaration drifted"):
        _support_stage_parameters(stage, seed=42)


def test_support_stage_parameters_refuse_id_remapping_drift() -> None:
    # The manifest restates the copy-id table's spi_support_channel rule
    # (microcosm#931); a drifted restatement is refused.
    stage = _with_mutated_operation(
        _committed_stage("spi_support_channel"),
        "stack_zero_weight_donors",
        id_remapping="__drift__",
    )
    with pytest.raises(ValueError, match="id_remapping drifted"):
        _support_stage_parameters(stage, seed=42)


def test_readers_of_the_support_record_take_the_declared_allocation_reason() -> None:
    """microcosm#1069 c6: the stratified sentence, not the 50% constant."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.release_input_coverage import (
        load_uk_release_input_coverage_manifest,
    )
    from microcosm.build.uk_runtime.spi_spine import (
        uk_spi_support_mass_change_reason,
    )
    from microcosm.build.uk_runtime.spi_support import (
        SPI_PRIOR_MASS_CHANGE_REASON,
        _spi_prior_mass_change_reason,
    )

    stage = load_country_spec("uk").sources.stage_map()["spi_support_channel"]
    reason = uk_spi_support_mass_change_reason(stage)

    # The record the support stage writes for the declared shares.
    assert reason == _spi_prior_mass_change_reason(0.5, pension_age_share=0.2)
    assert reason != SPI_PRIOR_MASS_CHANGE_REASON
    # The release-cut coverage gate requires that record on the final dataset.
    manifest = load_uk_release_input_coverage_manifest()
    family = manifest.family_coverage["hmrc_spi_income"]
    assert family["required_mass_change_reason"] == reason


# The keyed Bernoulli share at the stage (microcosm#931). Every frame below is
# synthetic.

_SHARE_REGIONS = np.asarray(["LONDON", "WALES", "SCOTLAND", "NORTH_EAST"])


def _share_frame(
    n_households: int = 400, *, source_years: tuple[int, ...] = ()
) -> object:
    """One-person households over four regions, some at State Pension age;
    with ``source_years``, the households pool those survey years in turn."""

    rng = np.random.default_rng(11)
    ids = np.arange(1, n_households + 1, dtype="int64")
    household = pd.DataFrame(
        {
            "household_id": ids,
            "household_weight": rng.uniform(50.0, 500.0, n_households),
            "region": _SHARE_REGIONS[ids % 4],
        }
    )
    if source_years:
        household["source_year"] = np.asarray(source_years, dtype=np.int64)[
            ids % len(source_years)
        ]
    return uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": ids * 1_000 + 1,
                "person_household_id": ids,
                "person_benunit_id": ids * 100 + 1,
                "age": 25 + ids % 60,
            }
        ),
        benunit=pd.DataFrame({"benunit_id": ids * 100 + 1}),
        household=household,
        time_period="2024",
        weight_kind=WeightKind.DESIGN,
    )


def _share_stage(frame, *, sample_fraction: float = 0.01):
    transform = UKSPISupportChannelStageTransform(
        stage=_committed_stage("spi_support_channel"),
        sample_fraction=sample_fraction,
        state_pension_age=66,
    )
    out = transform(frame)
    return out, transform.checkpoint_metadata()["evidence"]


def test_the_stage_draws_the_declared_count_times_the_sample_fraction() -> None:
    from microcosm.build.stochastic_assignment import binomial_share_tolerance

    out, evidence = _share_stage(_share_frame())
    copies = int(
        out.table("household")["household_support_channel"]
        .eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
        .sum()
    )

    # 10,000 x 0.01 = 100 expected copies over 400 sources: a share of 1/4.
    assert evidence["expected_spi_households"] == 100.0
    assert evidence["inclusion_probability"] == 0.25
    assert evidence["source_households"] == 400
    assert evidence["spi_households"] == copies
    # One survey year: the count is the declared one, and the allocation has
    # no year cells (microcosm#1765).
    assert evidence["source_years"] == 1
    assert evidence["source_year_cells_without_copy"] == 0
    assert abs(copies - 100) <= 400 * binomial_share_tolerance(
        target=0.25, rows=400, sigma=4.0
    )
    # The gate is recorded by its rule, not the maximum it resolved to.
    assert evidence["zero_weight_gate"] == {
        "name": "e7_spi_synthetic_share",
        "rule": "binomial_share_band",
        "sigma": 4.0,
    }
    # The receipt rounds the source count and floors the share.
    _, rounded = _share_stage(_share_frame(397), sample_fraction=0.0101)
    assert rounded["source_households"] == 400
    assert rounded["inclusion_probability"] == 0.25

    # Where 10,000 x f is no whole number, the expected count keeps its
    # fraction: it is the share's numerator, never rounded to a copy count.
    fraction = 0.012345
    transform = UKSPISupportChannelStageTransform(
        stage=_committed_stage("spi_support_channel"),
        sample_fraction=fraction,
        state_pension_age=66,
    )
    transform(_share_frame())
    fractional = transform.checkpoint_metadata()["evidence"]
    assert fractional["expected_spi_households"] == 10_000 * fraction
    assert not float(fractional["expected_spi_households"]).is_integer()
    assert transform.last_result.spi_inclusion_probability == 10_000 * fraction / 400


def test_an_expected_count_at_the_source_count_copies_every_household() -> None:
    # As in the H2 fixture: 10,000 x (135 / 10,000) is 135.0 in float, so the
    # share is one and every household is copied, as the count did before.
    fraction = 135 / 10_000
    assert 10_000 * fraction == 135.0
    out, evidence = _share_stage(_share_frame(135), sample_fraction=fraction)
    household = out.table("household")
    spi = household["household_support_channel"].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)

    assert evidence["inclusion_probability"] == 1.0
    assert evidence["spi_households"] == 135
    assert household.loc[spi, "household_source_id"].tolist() == list(range(1, 136))


def test_the_stage_scales_the_declared_count_by_the_pooled_survey_years() -> None:
    # Three survey years over 400 sources: 10,000 x 0.01 = 100 expected copies
    # a year, each year at 100 over its own sources, 300 in all and a share of
    # 3/4 on average (microcosm#1765).
    frame = _share_frame(source_years=(2022, 2023, 2024))
    out, evidence = _share_stage(frame)

    assert evidence["source_years"] == 3
    assert evidence["expected_spi_households"] == 300.0
    assert evidence["inclusion_probability"] == 0.75
    assert evidence["source_households"] == 400
    assert evidence["source_year_cells_without_copy"] == 0
    # The copies keep their source's year, and the stage keeps the mass.
    household = out.table("household")
    spi = household["household_support_channel"].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
    year_of = frame.table("household").set_index("household_id")["source_year"]
    np.testing.assert_array_equal(
        household.loc[spi, "source_year"].to_numpy(),
        year_of.loc[household.loc[spi, "household_source_id"]].to_numpy(),
    )
    assert out.weights_for("household").total == pytest.approx(
        frame.weights_for("household").total, rel=1e-12
    )


@pytest.mark.parametrize("clone_count", [3, 7])
def test_clone_zero_of_a_cloned_spine_is_the_one_clone_share(clone_count: int) -> None:
    from microcosm.build.stochastic_assignment import binomial_share_tolerance

    # The clones as geographic_expand writes them, source columns included,
    # which the stage reads and never defaults on a cloned frame (microcosm#931).
    one, one_evidence = _share_stage(
        expand_uk_geographic_clones(_share_frame(), clones=1).frame
    )
    many, many_evidence = _share_stage(
        expand_uk_geographic_clones(_share_frame(), clones=clone_count).frame
    )
    one_household = one.table("household")
    many_household = many.table("household")

    def copied(household, clone: int) -> set[int]:
        rows = household["household_clone_index"].eq(clone) & household[
            "household_support_channel"
        ].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
        return set(household.loc[rows, "source_household_id"].tolist())

    # The share divides by the sources, not the rows, so it is the same at
    # every clone count, and clone 0, whose ids are the one-clone ids, draws
    # exactly the one-clone copies. The other clones draw on their own ids.
    assert many_evidence["inclusion_probability"] == 0.25
    assert many_evidence["source_households"] == one_evidence["source_households"]
    reference = copied(one_household, 0)
    assert copied(many_household, 0) == reference
    for clone in range(1, clone_count):
        assert copied(many_household, clone) != reference
    rows = clone_count * 400
    copies = many_evidence["spi_households"]
    assert abs(copies - rows * 0.25) <= rows * binomial_share_tolerance(
        target=0.25, rows=rows, sigma=4.0
    )

    # Nested weights: K x every clone-0 row is the one-clone row, on these
    # small frames to rtol 1e-12, not bit for bit. The exact-total correction
    # moves one row by a few ulps of the total, at one clone and at K, and not
    # always in clone 0, and the 1/K split rounds when K is not a power of
    # two, as 3 and 7 are not, so uncorrected rows also miss by about one ulp.
    one_weights = pd.Series(
        np.asarray(one.weights_for("household").values),
        index=one_household["household_id"].to_numpy(),
    )
    many_weights = pd.Series(
        np.asarray(many.weights_for("household").values),
        index=many_household["household_id"].to_numpy(),
    )
    clone_zero = many_household.loc[
        many_household["household_clone_index"].eq(0), "household_id"
    ].to_numpy()
    assert set(clone_zero) == set(one_weights.index)
    np.testing.assert_allclose(
        clone_count * many_weights.loc[clone_zero].to_numpy(),
        one_weights.loc[clone_zero].to_numpy(),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("clone_count", [3, 7])
def test_stage_16_counts_its_pension_age_households_in_sources_at_any_clone_count(
    clone_count: int,
) -> None:
    """The receipt's two pension-age counts are of survey households, rounded
    (microcosm#931): the pension-age base households' distinct sources, which
    every clone shares, and clone 0's pension-age SPI copies' distinct
    sources, which a one-clone spine copies alike. So both are the same at
    every clone count where the share is below one, and the receipt gives the
    clone count beside them; the masses are as they were."""

    transforms = {}
    evidence = {}
    frames = {}
    for clones in (1, clone_count):
        transform = UKSPISupportChannelStageTransform(
            stage=_committed_stage("spi_support_channel"),
            sample_fraction=0.01,
            state_pension_age=66,
        )
        frames[clones] = transform(
            expand_uk_geographic_clones(_share_frame(), clones=clones).frame
        )
        transforms[clones] = transform
        evidence[clones] = transform.checkpoint_metadata()["evidence"]
    one = transforms[1].last_result.pension_age_allocation
    many = transforms[clone_count].last_result.pension_age_allocation
    counts = ("pension_age_households", "pension_age_spi_households")

    # 10,000 x 0.01 expected copies over 400 sources: a share of 1/4.
    assert evidence[clone_count]["inclusion_probability"] == 0.25
    assert evidence[1]["clone_count"] == 1
    assert evidence[clone_count]["clone_count"] == clone_count
    for key in counts:
        assert many[key] == one[key] > 0
        assert evidence[clone_count]["pension_age_allocation"][key] == rounded_count(
            one[key]
        )
        assert evidence[1]["pension_age_allocation"][key] == rounded_count(one[key])
    for key in set(one) - set(counts):
        assert many[key] == pytest.approx(one[key], rel=1e-12)
        assert evidence[clone_count]["pension_age_allocation"][key] == many[key]

    # Counted in rows, the base households would grow with the clone count,
    # and the SPI copies of every clone together count more sources than
    # clone 0's: each clone draws its copies on its own ids.
    household = frames[clone_count].table("household")
    person = frames[clone_count].table("person")
    pension_age = household["household_id"].isin(
        person.loc[person["age"].ge(66), "person_household_id"]
    )
    channel = household["household_support_channel"]
    base = channel.ne(SPI_SYNTHETIC_SUPPORT_CHANNEL)
    copies = channel.eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
    assert int((pension_age & base).sum()) == clone_count * one[counts[0]]
    assert (
        household.loc[pension_age & copies, "source_household_id"].nunique()
        > one[counts[1]]
    )
    assert (
        household.loc[
            pension_age & copies & household["household_clone_index"].eq(0),
            "source_household_id",
        ].nunique()
        == one[counts[1]]
    )


def test_stage_16_refuses_a_clone_stratum_its_share_left_without_a_copy(
    monkeypatch,
) -> None:
    """At any clone count, a clone's stratum with base mass and no SPI copy
    refuses the stage, as a one-clone spine's stratum would; it is never
    given its base mass back (microcosm#931). Here the share never draws
    clone 2's London households, while every other clone and region keeps
    its draws."""

    frame = expand_uk_geographic_clones(_share_frame(), clones=3).frame
    household = frame.table("household")
    emptied = household.loc[
        household["household_clone_index"].eq(2) & household["region"].eq("LONDON"),
        "household_id",
    ].to_numpy()
    drawn = spi_support.spi_share_inclusion

    def without_clone_two_london(household_ids, **arguments):
        return drawn(household_ids, **arguments) & ~np.isin(household_ids, emptied)

    # Unpatched, the share draws a copy in every clone stratum.
    _share_stage(frame)
    monkeypatch.setattr(spi_support, "spi_share_inclusion", without_clone_two_london)
    with pytest.raises(ValueError) as caught:
        _share_stage(frame)
    # London's two strata in clone 2, its pension-age households and the rest.
    assert str(caught.value) == (
        "Every positive-mass UK base stratum must have rebuilt SPI support; 2 of "
        "the 24 positive-mass strata have no SPI copy."
    )


def test_the_support_channel_writes_no_source_column_of_its_own() -> None:
    """The households' source columns are geographic_expand's (microcosm#931).

    spi_support_channel neither declares them nor writes them: it reads the
    ones geographic_expand wrote, keeps them on every base household, and its
    copies inherit their roots'. Its declared outputs, its runtime constant
    and its graph cells all leave them out.
    """

    from microcosm.build.uk_runtime.geographic_expand import (
        UK_GEOGRAPHIC_SOURCE_COLUMNS,
    )
    from microcosm.build.uk_runtime.graph import _STAGE_CELLS

    source = list(UK_GEOGRAPHIC_SOURCE_COLUMNS)
    assert source == ["source_household_id", "source_year", "source_household_key"]
    stage = _committed_stage("spi_support_channel")
    for declared in (
        stage.outputs,
        stage.nonnegative_outputs,
        UKSPISupportChannelStageTransform.output_columns(),
        tuple(cell.column for cell in _STAGE_CELLS["spi_support_channel"]),
    ):
        assert set(source).isdisjoint(declared)
    assert set(source) <= set(_committed_stage("geographic_expand").outputs)

    # 10,000 x 0.01 expected copies over 40 sources: every household is copied.
    cloned = expand_uk_geographic_clones(_share_frame(40), clones=2).frame
    before = cloned.table("household")
    out, _ = _share_stage(cloned)
    household = out.table("household")
    spi = household["household_support_channel"].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
    assert spi.any()
    pd.testing.assert_frame_equal(
        household.loc[~spi, source].reset_index(drop=True),
        before[source].reset_index(drop=True),
    )
    roots = before.set_index("household_id")[source]
    pd.testing.assert_frame_equal(
        household.loc[spi, source].reset_index(drop=True),
        roots.loc[household.loc[spi, "household_source_id"]].reset_index(drop=True),
    )


def _income_stage_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frame
) -> dict[str, object]:
    """``hmrc_spi_income_spine``'s checkpoint evidence on ``frame``, after the
    support channel.

    The forests, the uprating and the engine reads are the engine-free
    fixtures of test_spi_spine_parsed_inputs_match_the_path_resolution, and
    the donor and the targets are handed to the stage parsed.
    """

    _FakeQRF.events = []
    monkeypatch.setattr(spi_income, "QRF", _FakeQRF)
    monkeypatch.setattr(
        spi_income,
        "_refresh_disability_derived_inputs",
        lambda person, *, spi_people, category_rates=None, flag_rates=None: person,
    )
    monkeypatch.setattr(
        spi_income,
        "_spi_income_uprating_factors",
        lambda year, *, rebased_columns=None: (
            {column: 1.25 for column in SPI_INCOME_QRF_OUTPUT_COLUMNS},
            {"from_period": 2023, "to_period": year, "basis": "synthetic_test"},
        ),
    )
    monkeypatch.setattr(
        spi_spine,
        "load_spi_donor_age_model",
        lambda _build_period: SPIDonorAgeModel(
            populations={
                (sex, age): 1.0 for sex in ("MALE", "FEMALE") for age in range(0, 91)
            },
            state_pension_age=66,
            source="engine-free fixture",
        ),
    )
    monkeypatch.setattr(
        spi_spine,
        "load_spi_employment_pay_floor",
        lambda _build_period: SPIEmploymentPayFloor(
            age_thresholds=(0.0, 18.0, 21.0),
            hourly_rates=(6.40, 8.60, 11.44),
            weeks_in_year=52.0,
            instant="2024-04-30",
            source="engine-free fixture",
        ),
    )
    support_frame = UKSPISupportChannelStageTransform(
        stage=_committed_stage("spi_support_channel"),
        sample_fraction=0.0002,
        state_pension_age=66,
    )(frame)
    donor_path = _donor_file(tmp_path)
    ods_path = tmp_path / "synthetic-hmrc.ods"
    ods_path.write_bytes(b"synthetic hmrc source")
    transform = UKSPIIncomeSpineStageTransform(
        donor_path,
        ods_path,
        stage=_with_mutated_operation(
            _committed_stage("hmrc_spi_income_spine"),
            "fit_weighted_qrf_stage1",
            sample_size=1,
        ),
        donor_sample_size=1,
        sampled_rung=True,
        donor_table=pd.read_csv(donor_path, delimiter="\t"),
        source_targets=_synthetic_hmrc_targets(ods_path),
    )
    transform(support_frame)
    return transform.checkpoint_metadata()["evidence"]


@pytest.mark.parametrize("clones", [None, 1, 3])
def test_stage_18_records_its_forests_fold_only_on_more_than_one_clone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clones: int | None
) -> None:
    """The income stage's evidence gives how its forests' geographic fold met
    their survey records only on a frame of more than one clone, counted in
    rounded distinct source households; one clone's evidence is as it was,
    with or without the clone index (microcosm#931)."""

    from microcosm.build.uk_runtime.household_lineage import GEOGRAPHIC_FOLD_EVIDENCE

    frame = _base_frame(time_period=HMRC_SPI_BUILD_PERIOD)
    if clones is not None:
        frame = expand_uk_geographic_clones(frame, clones=clones).frame
    evidence = _income_stage_evidence(monkeypatch, tmp_path, frame)

    if clones in (None, 1):
        assert GEOGRAPHIC_FOLD_EVIDENCE not in evidence
        return
    # Two FRS households train the forests, and no clone differs from another.
    assert evidence[GEOGRAPHIC_FOLD_EVIDENCE] == {
        "clone_count": 3,
        "records": "<3",
        "varied_records": 0,
        "varied_share": 0,
    }


# --- the three stages share the columns they leave unchanged ----------------


def _spine_leaves_source():
    """``_base_frame`` without the retained HMRC leaves, which the stage adds."""

    frame = _base_frame()
    person = frame.table("person").drop(columns=list(FRS_HMRC_RETAINED_LEAF_COLUMNS))
    return with_receipts(
        with_platform_independent_floats(frame.replace_tables(person=person))
    )


def _retain_spine_leaves(frame):
    with tempfile.TemporaryDirectory() as directory:
        stage = _leaves_stage(Path(directory))
        return UKFRSHMRCSpineLeavesStageTransform(directory, stage=stage)(frame)


def _support_channel_source():
    return with_receipts(with_platform_independent_floats(_share_frame(200)))


def _stack_support_channel(frame):
    # 10,000 x 0.01 expected copies over 200 sources: a share of one half.
    return UKSPISupportChannelStageTransform(
        stage=_committed_stage("spi_support_channel"),
        sample_fraction=0.01,
        state_pension_age=66,
    )(frame)


#: The age given to person 2001 in the income stage's input: over the State
#: Pension age of 66 the support channel is built with.
_PENSIONER_AGE = 70


def _income_spine_source_with_pensioner():
    """The support channel's frame of ``_base_frame`` with person 2001 aged
    70, both households copied, with the copy of person 1001 flagged as a
    reserved carrier of the lowest income band, in the columns
    ``spi_income_band_donors`` writes.

    Person 2001's SPI copy is over State Pension age, so the income stage
    keeps the pension-age reports stage 2 imputes for it, and each column
    the stage writes holds values other than its input's."""

    base = _base_frame(time_period=HMRC_SPI_BUILD_PERIOD)
    base_person = base.table("person")
    pensioner_ages = np.where(
        base_person["person_id"].eq(2001), _PENSIONER_AGE, base_person["age"]
    )
    support = UKSPISupportChannelStageTransform(
        stage=_committed_stage("spi_support_channel"),
        sample_fraction=0.0002,
        state_pension_age=66,
    )(base.replace_tables(person=base_person.assign(age=pensioner_ages)))
    person = support.table("person")
    household = support.table("household")
    carrier = person[support_channel_column("person")].eq(
        SPI_SYNTHETIC_SUPPORT_CHANNEL
    ) & person[support_source_id_column("person")].eq(1001)
    carrier_households = person.loc[carrier, "person_household_id"]
    band_lower_bound = np.where(
        household["household_id"].isin(carrier_households), 200_000.0, 0.0
    )
    with_carrier = support.replace_tables(
        person=person.assign(**{SPI_INCOME_BAND_CARRIER_COLUMN: carrier.to_numpy()}),
        household=household.assign(
            **{SPI_INCOME_BAND_LOWER_BOUND_COLUMN: band_lower_bound}
        ),
    )
    return with_receipts(with_platform_independent_floats(with_carrier))


def _band_donor_tape() -> pd.DataFrame:
    """``_donor_file``'s record and one record in each reserved income band,
    from which the carrier's leaves are drawn."""

    records = []
    for pay in (10.0, 260_000.0, 620_000.0, 1_300_000.0, 2_600_000.0):
        record = dict.fromkeys(SPI_DONOR_REQUIRED_COLUMNS, 0.0)
        record.update(
            {
                "SEX": 1,
                "FACT": 1.0,
                "GORCODE": 8,
                "AGERANGE": 1 if pay < 200_000.0 else 4,
                "PAY": pay,
                "TEI": pay,
                "TI": pay,
                "MAINSRCE": 1,
                "SEINC_NUM": 0,
                "SPA": 0,
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def _use_engine_free_income_inputs(patch: pytest.MonkeyPatch) -> None:
    """The stand-in forests, uprating and engine reads of
    ``_income_stage_evidence``."""

    patch.setattr(_FakeQRF, "events", [])
    patch.setattr(_FakeQRF, "instances", [])
    patch.setattr(spi_income, "QRF", _FakeQRF)
    patch.setattr(
        spi_income,
        "_refresh_disability_derived_inputs",
        lambda person, *, spi_people, category_rates=None, flag_rates=None: person,
    )
    patch.setattr(
        spi_income,
        "_spi_income_uprating_factors",
        lambda year, *, rebased_columns=None: (
            {column: 1.25 for column in SPI_INCOME_QRF_OUTPUT_COLUMNS},
            {"from_period": 2023, "to_period": year, "basis": "synthetic_test"},
        ),
    )
    patch.setattr(
        spi_spine,
        "load_spi_donor_age_model",
        lambda _build_period: SPIDonorAgeModel(
            populations={
                (sex, age): 1.0 for sex in ("MALE", "FEMALE") for age in range(0, 91)
            },
            state_pension_age=66,
            source="engine-free fixture",
        ),
    )
    patch.setattr(
        spi_spine,
        "load_spi_employment_pay_floor",
        lambda _build_period: SPIEmploymentPayFloor(
            age_thresholds=(0.0, 18.0, 21.0),
            hourly_rates=(6.40, 8.60, 11.44),
            weeks_in_year=52.0,
            instant="2024-04-30",
            source="engine-free fixture",
        ),
    )


def _impute_spine_incomes(frame):
    with (
        tempfile.TemporaryDirectory() as directory,
        pytest.MonkeyPatch.context() as patch,
    ):
        _use_engine_free_income_inputs(patch)
        donor_path = Path(directory) / "put2324uk.tab"
        _band_donor_tape().to_csv(donor_path, sep="\t", index=False)
        tape = pd.read_csv(donor_path, delimiter="\t")
        ods_path = Path(directory) / "synthetic-hmrc.ods"
        ods_path.write_bytes(b"synthetic hmrc source")
        return UKSPIIncomeSpineStageTransform(
            donor_path,
            ods_path,
            stage=_with_mutated_operation(
                _committed_stage("hmrc_spi_income_spine"),
                "fit_weighted_qrf_stage1",
                sample_size=len(tape),
            ),
            donor_sample_size=len(tape),
            sampled_rung=True,
            donor_table=tape,
            source_targets=_synthetic_hmrc_targets(ods_path),
        )(frame)


#: The three stages. The support channel's stage also runs
#: ``spi_support.create_uk_spi_support_tables``,
#: ``spi_support._prepare_household_lineage``,
#: ``spi_support._clone_support_frame`` and
#: ``spi_support._allocate_spi_prior_mass``. The income stage also runs
#: ``spi_income.impute_uk_spi_income_support`` and, from it,
#: ``spi_income._initialize_frs_channel_columns``,
#: ``spi_income._seed_frs_hmrc_auxiliary_leaves``,
#: ``spi_income._resample_band_donor_leaves`` (the copy of person 1001 is a
#: band carrier), ``spi_income._floor_employment_pay_at_minimum_wage`` (the
#: copy of person 2001's drawn pay is below its floor),
#: ``spi_income._derive_policyengine_employment_input`` and
#: ``spi_income.derive_hmrc_income_auxiliaries``. The income stage fits
#: stand-in forests here, but places each tape record in an income band by a
#: matrix product (``spi_income._realised_total_income``), which decides the
#: leaves the carrier takes, so its digest is recorded per machine. The other
#: two stages fit nothing and compute no matrix product.
_SHARING_STEPS = {
    "spi_spine.UKFRSHMRCSpineLeavesStageTransform.__call__": SharingStep(
        run=_retain_spine_leaves,
        source=_spine_leaves_source,
        digest="63c91c108c0ffe69c446f2b10247b91b3808c4c83523a0f58652f1faa9fb1e6d",
    ),
    "spi_spine.UKSPISupportChannelStageTransform.__call__": SharingStep(
        run=_stack_support_channel,
        source=_support_channel_source,
        digest="0f84e3067b9166ba83215a961988e5ba85b45f46151468fc66ba7ca086c1ce79",
        written_entities=("person", "benunit", "household"),
    ),
    "spi_spine.UKSPIIncomeSpineStageTransform.__call__": SharingStep(
        run=_impute_spine_incomes,
        source=_income_spine_source_with_pensioner,
        digest=on_this_machine(
            "7c62df1860ca98c73124bcd51571fedcd4245a029723637667618849192c5509"
        ),
    ),
}


#: The support channel's stage joins every table's rows to their SPI copies
#: with ``pd.concat``, which puts every column in new memory, so its result
#: shares no column with its input whatever it copies. Its tables are longer
#: than the input's, so the sharing check, which compares columns of equal
#: values, would pass whatever the stage copied. The sharing check is not
#: run on it.
_ROWS_REBUILT = frozenset({"spi_spine.UKSPISupportChannelStageTransform.__call__"})


@pytest.mark.parametrize("step_name", sorted(set(_SHARING_STEPS) - _ROWS_REBUILT))
def test_step_result_shares_the_columns_it_leaves_unchanged(step_name) -> None:
    check_result_shares_unchanged_columns(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_leaves_its_input_unchanged_and_carries_its_receipts(step_name) -> None:
    check_input_unchanged_and_receipts_carried(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_adds_columns_to_a_table_of_many_blocks_without_a_warning(
    step_name,
) -> None:
    check_no_fragmentation_warning(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_has_the_recorded_contents(step_name) -> None:
    check_recorded_contents(step_name, _SHARING_STEPS[step_name])
