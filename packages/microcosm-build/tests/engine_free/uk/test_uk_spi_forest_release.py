"""The UK SPI income imputation frees each fitted model once it is finished with it.

``impute_uk_spi_income_support`` fits the stage-1 forests on the SPI tape, one
set of reference forests per cross-fitting fold on the FRS rows, then the
stage-2 forests. These tests pin that the stage-1 and reference forests are
dead when stage 2 starts, that each reference fold's forests are dead before
the next fold is fitted, that each stage-2 target's forests are dead before the
next target is fitted, and that the person table and every receipt do not
change.

Two kinds of comparison:

- In this process, against ``FitEveryTargetFirstQRF``: the real model with the
  lifetimes and order the stage used to have. The inputs the stage passes it
  and the receipts it reports are checked against expressions written out here
  from what the stage computed before. These run on every platform.
- Against SHA-256 digests recorded by running ``impute_uk_spi_income_support``
  on the fixture with scikit-learn 1.9.1 and quantile-forest 1.5.0
  (microcosm#1691). Before that they were recorded with quantile-forest 1.4.2
  (microcosm#1893), and until then they were the geography-first spine's
  (microcosm#931, at its merge of main 8c51b6eff) under scikit-learn 1.8.0;
  scikit-learn 1.9 moved the output and receipts (the sign classifier's
  ``HistGradientBoostingClassifier`` bins its inputs at new edges,
  scikit-learn PR 29641, and some tree splits moved). quantile-forest 1.5.0
  moved a few values in each of most income and benefit columns by
  floating-point rounding alone (at most 1.7e-13 of the value, none between
  zero and non-zero); that changed the in-sample scenario's digests but not
  the cross-fitted scenario's, which compare floats at eight significant
  digits (below). scikit-learn 1.10.0 (microcosm#2239) computes the sign
  classifier's weighted bin edges with one call per column instead of one
  per edge; on the same code it gives the same output and receipts as
  1.9.1, so only the recorded versions moved. QRF draws are bitwise
  reproducible only within one platform (``docs/graph-qrf-cross-platform.md``),
  so the digests are kept per operating system and machine. Only macOS arm64
  is recorded; Linux x86_64 (CI's platform) has no recording, so the
  frozen-digest tests skip there. On a platform without a recording the test
  warns with the digests it observed before it skips, and the run's warnings
  summary prints them, so a CI log can record the platform. They are checked
  only where the platform and the versions of the libraries that compute the
  draws match ``_RECORDED_DEPENDENCIES``; elsewhere those tests skip. Those
  versions must be the ones ``uv.lock`` holds, so a lock change that moves
  one of them fails here until the versions are recorded again, with the
  digests where the outputs move. The in-sample scenario's digests
  are exact to the bit. The cross-fitted scenario's compare floats at eight
  significant digits, because its gates are calibrated through BLAS and the
  kernel BLAS loads on a given CPU moves the last bits of the transport
  receipt; the same-run comparison stays exact.

A change that is meant to move these outputs records new digests from its own
code on each platform with
``python -m test_support.microcosm_build.uk_spi_forest_release``, says why the
outputs move, and renames what here says where the digests come from. Any
other change must leave them passing.
"""

from __future__ import annotations

import platform
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

from microcosm.build.gates import FitWeightRecord
from microcosm.build.stochastic_assignment import (
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime.qrf_gates import (
    UK_DEFAULT_GATE_CALIBRATION,
    gate_level_reports,
    gate_level_settings_receipt,
    gate_levels,
    gate_outcomes,
    pooled_gate_level_reports,
    pooled_gate_levels,
    pooled_gate_outcomes,
)
from microcosm.build.uk_runtime.spi_income import (
    FRS_ONLY_FIT_NAME,
    SPI_DONOR_FIT_NAME,
    SPI_INCOME_RECIPIENT_COLUMN,
    SPI_MINIMUM_RECIPIENT_AGE,
    SPI_STAGE2_REVIEWED_ABSENT_OUTPUTS,
    UKSPIIncomeImputationResult,
)
from microcosm.build.uk_runtime.spi_rank_transport import (
    SPI_TRANSPORT_FIT_NAME,
    SPI_TRANSPORT_SEED_OFFSET,
    analogue_targets,
)
from microcosm.build.uk_runtime.spi_support import (
    BASE_FRS_SUPPORT_CHANNEL,
    FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS,
    FRS_ONLY_SPI_FILL_PERSON_COLUMNS,
    SPI_INCOME_QRF_OUTPUT_COLUMNS,
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    support_channel_column,
)
from microcosm.fit import RegimeGatedQRF
from test_support.locked_versions import locked_versions
from test_support.microcosm_build.qrf_chain_doubles import STORED_LEAF_ARRAYS
from test_support.microcosm_build.uk_spi_forest_release import (
    REFERENCE_FIT,
    SPI_FOREST_ALL_SCENARIOS,
    SPI_FOREST_SCENARIOS,
    SPI_FOREST_SEED,
    SPI_FOREST_TREES,
    STAGE1_FIT,
    STAGE2_FIT,
    FitEveryTargetFirstQRF,
    RecordedStage2Start,
    RecordedStage2Step,
    SPIForestLifetimes,
    fitted_target_parts,
    receipt_digest,
    run_spi_forest_scenario,
    spi_forest_support,
    spi_frozen_digests,
    spi_result_digests,
    tracked_spi_forest_fits,
)

# ---------------------------------------------------------------------------
# The recorded digests, by platform
# ---------------------------------------------------------------------------

#: Recorded from the SPI stage with scikit-learn 1.9.1 (microcosm#1893) and
#: quantile-forest 1.5.0, which the forests ask to interpolate linearly
#: (microcosm#1691), with
#: ``python -m test_support.microcosm_build.uk_spi_forest_release``. Under
#: quantile-forest 1.5.0 the in-sample scenario's digests changed and the
#: cross-fitted scenario's person digest did not. The receipts' digests also
#: carry the gift anchor's basis text, which says that its factors are clone
#: 0's (microcosm#1815), and the dominant-draw redraw's receipt
#: (microcosm#1765), which is None without the rule: without it the earlier
#: receipts' digests come back and the person table does not move. The
#: receipts' digests again on the SPI 2023-24 tape's code (microcosm#1879),
#: with its fit name, tape year and bridge receipt, including the bridge's
#: excused share (the microcosm#2018 review); the person tables' did not move.
#: Linux x86_64 is not recorded.
_RECORDED_DIGESTS: dict[tuple[str, str], dict[str, dict[str, str]]] = {
    ("Darwin", "arm64"): {
        "in_sample": {
            "person": "c0b2e89071615ff012d0c63ca00a996eb0a718cb47a64d3b04f700aecf868260",
            "receipts": "725142490bfb7c0216d2c5e2209cfcb3712f9efef85e4dd446304436b9be1416",
        },
        "cross_fitted_levels": {
            "person": "cf62d8a754218d47a76226eb1dda4bff1399054ce74bcd3dc3d034a0d21a7135",
            "receipts": "8f4e8f6d57db29aca6707057c82918bb10d32c9510044ecb5552185d307ee73e",
        },
    },
}

#: The stage-2 uniform salts as released, written out so that a change to the
#: stage's constants, which would redraw every row, fails here.
_STAGE2_FIT_NAME_AS_RELEASED = "uk_frs_only_spi_fill"
_STAGE2_SALT_NAMES_AS_RELEASED = {
    "individual_savings_account_interest_income": "tax_free_savings_income"
}

#: Steps after stage 2 rewrite these on drawn rows, so the person table does not
#: show the value stage 2 read or drew. The owner-manager rule
#: (_owner_manager_flags_from_draws) keeps a company's trade and property
#: business to the owner's main employment, so it rewrites both flags.
_INCOMES_REWRITTEN_AFTER_STAGE2 = frozenset({"self_employment_income"})
_STAGE2_TARGETS_REWRITTEN_AFTER_THE_DRAW = frozenset(
    {
        "employee_pension_contributions",
        "employer_pension_contributions",
        "trading_loss",
        "owned_company_carries_on_trade",
        "owned_company_carries_on_property_business",
    }
)

#: Versions of the libraries that compute the draws, which the digests are
#: checked under: those ``uv.lock`` holds. The digests were recorded under
#: scikit-learn 1.9.1 and no longer match the current code on macOS arm64
#: (microcosm#2210). On the same code 1.10.0 gives the output and receipts
#: that 1.9.1 gives (microcosm#2239).
_RECORDED_DEPENDENCIES = {
    "numpy": "2.4.6",
    "pandas": "3.0.3",
    "scipy": "1.17.1",
    "scikit-learn": "1.10.0",
    "quantile-forest": "1.5.0",
}


def _recorded_digests(scenario: str, observed: dict[str, str]) -> dict[str, str]:
    """This platform's recorded digests, or a skip where they do not apply.

    On a platform without a recording, ``observed``, this run's digests, go
    out in a warning first: pytest's warnings summary prints it, from xdist's
    workers too, so a CI run on that platform reports what to record
    (microcosm#931). The digests are of the invented scenario's output.
    """

    here = (platform.system(), platform.machine())
    recorded = _RECORDED_DIGESTS.get(here)
    if recorded is None:
        warnings.warn(
            f"No SPI forest digests are recorded for {here}; the {scenario!r} "
            f"scenario gave {dict(observed)} with {_installed_dependencies()}.",
            stacklevel=2,
        )
        pytest.skip(
            f"The digests were recorded on {sorted(_RECORDED_DIGESTS)}, "
            f"not {here}; the same-run checks still run here."
        )
    installed = _installed_dependencies()
    if installed != _RECORDED_DEPENDENCIES:
        pytest.skip(
            f"The digests were recorded with {_RECORDED_DEPENDENCIES}, "
            f"not {installed}; the same-run checks still run here."
        )
    return recorded[scenario]


def _installed_dependencies() -> dict[str, str]:
    return {name: version(name) for name in _RECORDED_DEPENDENCIES}


def test_the_digests_were_recorded_with_the_locked_library_versions() -> None:
    """A lock change that moves these libraries must record the digests again.

    Where the installed versions differ from ``_RECORDED_DEPENDENCIES`` the
    digest tests skip, so without this check a lock change would leave them
    skipping on every platform.
    """

    assert _RECORDED_DEPENDENCIES == locked_versions(_RECORDED_DEPENDENCIES)


# ---------------------------------------------------------------------------
# One run of each scenario, under the lifetime check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TrackedRun:
    result: UKSPIIncomeImputationResult
    lifetimes: SPIForestLifetimes
    #: What was alive of each fit once the stage returned, read while the
    #: garbage collector was still off, so a model held only by a reference
    #: cycle counts as alive.
    alive_after_stage: tuple[tuple, ...]


@pytest.fixture(scope="module")
def tracked_run(tmp_path_factory) -> Callable[[str], _TrackedRun]:
    """Each scenario's run with real forests, made once for the tests that read it.

    Lifetime violations are recorded, not raised, so a kept model fails the
    lifetime test alone and the byte checks still report on the run's output.
    """

    runs: dict[str, _TrackedRun] = {}

    def run(scenario: str) -> _TrackedRun:
        if scenario not in runs:
            directory = tmp_path_factory.mktemp(scenario)
            with (
                pytest.MonkeyPatch.context() as monkeypatch,
                tracked_spi_forest_fits(
                    monkeypatch, stop_at_first_violation=False
                ) as lifetimes,
            ):
                result = run_spi_forest_scenario(scenario, directory, monkeypatch)
                alive_after_stage = tuple(
                    alive
                    for fit in (STAGE1_FIT, REFERENCE_FIT, STAGE2_FIT)
                    for alive in lifetimes.alive(fit)
                )
            runs[scenario] = _TrackedRun(result, lifetimes, alive_after_stage)
        return runs[scenario]

    return run


@dataclass(frozen=True)
class _ReferenceRun:
    result: UKSPIIncomeImputationResult
    kept_fits: list[object]
    chain_starts: list[RecordedStage2Start]
    steps: list[RecordedStage2Step]


@pytest.fixture(scope="module")
def reference_run(tmp_path_factory) -> Callable[[str], _ReferenceRun]:
    """Each scenario's run with ``FitEveryTargetFirstQRF``, made once."""

    runs: dict[str, _ReferenceRun] = {}

    def run(scenario: str) -> _ReferenceRun:
        if scenario not in runs:
            directory = tmp_path_factory.mktemp(f"reference_{scenario}")
            FitEveryTargetFirstQRF.forget_recorded()
            with pytest.MonkeyPatch.context() as monkeypatch:
                result = run_spi_forest_scenario(
                    scenario,
                    directory,
                    monkeypatch,
                    qrf_class=FitEveryTargetFirstQRF,
                )
            runs[scenario] = _ReferenceRun(
                result,
                list(FitEveryTargetFirstQRF.kept_fits),
                list(FitEveryTargetFirstQRF.chain_starts),
                list(FitEveryTargetFirstQRF.steps),
            )
            FitEveryTargetFirstQRF.forget_recorded()
        return runs[scenario]

    return run


# ---------------------------------------------------------------------------
# Output and receipts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", SPI_FOREST_SCENARIOS)
def test_output_and_receipts_reproduce_the_recording(scenario, tracked_run) -> None:
    observed = spi_frozen_digests(scenario, tracked_run(scenario).result)
    expected = _recorded_digests(scenario, observed)

    assert observed == expected


@pytest.mark.parametrize("scenario", SPI_FOREST_SCENARIOS)
def test_output_and_receipts_match_fitting_every_target_first(
    scenario, tracked_run, reference_run
) -> None:
    """Freeing models and drawing per target moves no value and no receipt."""

    reference = reference_run(scenario).result
    result = tracked_run(scenario).result

    pd.testing.assert_frame_equal(result.person, reference.person, check_exact=True)
    assert spi_result_digests(result) == spi_result_digests(reference)


@pytest.mark.parametrize("scenario", SPI_FOREST_ALL_SCENARIOS)
def test_receipts_equal_what_the_kept_models_report(scenario, reference_run) -> None:
    """The receipts, built as the stage built them from the models it held."""

    run = reference_run(scenario)
    options = SPI_FOREST_ALL_SCENARIOS[scenario]
    stage1, *reference_folds, stage2 = run.kept_fits
    stage1_gate = options.get("stage1_gate_calibration", UK_DEFAULT_GATE_CALIBRATION)
    stage2_gate = options.get("stage2_gate_calibration", UK_DEFAULT_GATE_CALIBRATION)
    level_columns = options.get("stage1_gate_level_columns", ())
    expected_outcomes = {
        **(
            {}
            if stage1_gate == UK_DEFAULT_GATE_CALIBRATION
            else {
                **gate_outcomes(SPI_DONOR_FIT_NAME, stage1),
                **pooled_gate_outcomes(SPI_TRANSPORT_FIT_NAME, reference_folds),
            }
        ),
        **(
            {}
            if stage2_gate == UK_DEFAULT_GATE_CALIBRATION
            else gate_outcomes(FRS_ONLY_FIT_NAME, stage2)
        ),
    }
    expected_levels = (
        {
            "declared": list(level_columns),
            "settings": gate_level_settings_receipt(),
            "offset_levels": {
                **gate_levels(SPI_DONOR_FIT_NAME, stage1),
                **pooled_gate_levels(SPI_TRANSPORT_FIT_NAME, reference_folds),
            },
            "level_fits": {
                **gate_level_reports(SPI_DONOR_FIT_NAME, stage1),
                **pooled_gate_level_reports(SPI_TRANSPORT_FIT_NAME, reference_folds),
            },
        }
        if level_columns
        else None
    )
    expected_weight_records = (
        FitWeightRecord(SPI_DONOR_FIT_NAME, stage1.weight_kind),
        FitWeightRecord(SPI_TRANSPORT_FIT_NAME, reference_folds[0].weight_kind),
        FitWeightRecord(FRS_ONLY_FIT_NAME, stage2.weight_kind),
    )

    assert len(reference_folds) == len(run.result.stage1_transport["fold_receipts"])
    assert run.result.gate_outcomes == expected_outcomes
    assert receipt_digest(run.result.gate_outcomes) == receipt_digest(expected_outcomes)
    assert receipt_digest(run.result.gate_levels) == receipt_digest(expected_levels)
    assert receipt_digest(run.result.fit_weight_records) == receipt_digest(
        expected_weight_records
    )


@pytest.mark.parametrize("scenario", SPI_FOREST_ALL_SCENARIOS)
def test_stage2_chain_gets_the_settings_and_inputs_of_the_whole_fit_and_draw(
    scenario, reference_run
) -> None:
    """Model settings, targets, rows, predictors, uniforms, groups and prior draws.

    The expected values are written out from what the stage passed to one fit
    over every target and one ``predict_from_uniforms``. The income predictors
    of the drawn rows hold stage-1 draws, which vary by platform, so
    ``test_stage2_reads_stage1_incomes_and_its_draws_reach_the_person_table``
    checks their values against the returned person table instead. The one
    the stage rewrites after stage 2, ``self_employment_income``, is covered
    only by the frozen-digest tests, where they run.
    """

    run = reference_run(scenario)
    options = SPI_FOREST_ALL_SCENARIOS[scenario]
    support = spi_forest_support()
    person = support.person
    channel = person[support_channel_column("person")]
    base_rows = channel == BASE_FRS_SUPPORT_CHANNEL
    drawn_rows = (channel == SPI_SYNTHETIC_SUPPORT_CHANNEL) & person["age"].ge(
        SPI_MINIMUM_RECIPIENT_AGE
    )
    drawn_people = person.loc[drawn_rows]
    drawn_regions = drawn_people["person_household_id"].map(
        support.household.set_index("household_id")["region"]
    )
    genders = sorted(person["gender"].unique())
    regions = sorted(support.household["region"].unique())
    expected_targets = tuple(
        column
        for column in FRS_ONLY_SPI_FILL_PERSON_COLUMNS
        if column not in SPI_STAGE2_REVIEWED_ABSENT_OUTPUTS
    )
    expected_predictors = tuple(
        sorted(
            [
                "age",
                *FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS,
                *(f"gender_{gender}" for gender in genders),
                *(f"region_{region}" for region in regions),
                *(
                    ["state_pension_receipt"]
                    if options.get("condition_on_state_pension_receipt")
                    else []
                ),
            ]
        )
    )
    expected_groups = person.loc[base_rows, "person_household_id"].to_numpy()
    record_keys = integer_record_keys(
        drawn_people["person_id"].to_numpy(), label="SPI stage-2 person_id"
    )
    stage2_seed = SPI_FOREST_SEED + 1

    assert len(run.chain_starts) == 1
    start = run.chain_starts[0]
    assert start.seed == stage2_seed
    assert start.n_estimators == SPI_FOREST_TREES
    assert start.gate_calibration == options.get(
        "stage2_gate_calibration", UK_DEFAULT_GATE_CALIBRATION
    )
    assert start.predictors == expected_predictors
    assert start.targets == expected_targets
    np.testing.assert_array_equal(start.groups, expected_groups)
    assert tuple(step.target for step in run.steps) == expected_targets
    for position, step in enumerate(run.steps):
        salt_name = _STAGE2_SALT_NAMES_AS_RELEASED.get(step.target, step.target)
        recipients = step.recipient_predictors
        assert recipients.index.equals(drawn_people.index)
        assert tuple(recipients.columns) == expected_predictors
        np.testing.assert_array_equal(recipients["age"], drawn_people["age"])
        for gender in genders:
            np.testing.assert_array_equal(
                recipients[f"gender_{gender}"], drawn_people["gender"].eq(gender)
            )
        for region in regions:
            np.testing.assert_array_equal(
                recipients[f"region_{region}"], drawn_regions.eq(region)
            )
        np.testing.assert_array_equal(step.groups, expected_groups)
        np.testing.assert_array_equal(
            step.quantiles,
            stable_identity_uniforms(
                record_keys,
                seed=stage2_seed,
                salt=f"{_STAGE2_FIT_NAME_AS_RELEASED}:{salt_name}",
            ),
        )
        np.testing.assert_array_equal(
            step.sign_uniforms,
            stable_identity_uniforms(
                record_keys,
                seed=stage2_seed,
                salt=f"{_STAGE2_FIT_NAME_AS_RELEASED}:{salt_name}:sign",
            ),
        )
        assert list(step.prior_draws.columns) == list(expected_targets[:position])
        for earlier in run.steps[:position]:
            assert (
                step.prior_draws[earlier.target].to_numpy().tobytes()
                == earlier.raw_draw.tobytes()
            )


def _float_values(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


@pytest.mark.parametrize("scenario", SPI_FOREST_ALL_SCENARIOS)
def test_stage2_fits_on_the_frs_rows_and_their_weights(scenario, reference_run) -> None:
    """The training table and weights are the FRS rows', as the whole fit had them."""

    run = reference_run(scenario)
    support = spi_forest_support()
    person = support.person
    base = person.loc[
        person[support_channel_column("person")].eq(BASE_FRS_SUPPORT_CHANNEL)
    ]
    households = support.household.set_index("household_id")
    regions = base["person_household_id"].map(households["region"])
    start = run.chain_starts[0]
    table = start.training_table

    assert start.weights == "importance"
    assert start.weight_kind == "importance"
    assert {step.weights for step in run.steps} == {"importance"}
    np.testing.assert_array_equal(
        start.training_weights,
        _float_values(base["person_household_id"].map(households["household_weight"])),
    )
    for target in start.targets:
        np.testing.assert_array_equal(
            _float_values(table[target]), _float_values(base[target])
        )
    np.testing.assert_array_equal(
        _float_values(table["age"]), _float_values(base["age"])
    )
    for column in FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS:
        expected = _float_values(base[column])
        if column == "savings_interest_income":
            # Training rows condition on gross interest, ISA interest included.
            expected = expected + _float_values(
                base["individual_savings_account_interest_income"]
            )
        np.testing.assert_array_equal(_float_values(table[column]), expected)
    for gender in person["gender"].unique():
        np.testing.assert_array_equal(
            table[f"gender_{gender}"], base["gender"].eq(gender)
        )
    for region in support.household["region"].unique():
        np.testing.assert_array_equal(table[f"region_{region}"], regions.eq(region))
    if "state_pension_receipt" in start.predictors:
        np.testing.assert_array_equal(
            table["state_pension_receipt"], base["state_pension_reported"].gt(0)
        )


@pytest.mark.parametrize("scenario", SPI_FOREST_ALL_SCENARIOS)
def test_stage2_reads_stage1_incomes_and_its_draws_reach_the_person_table(
    scenario, reference_run
) -> None:
    run = reference_run(scenario)
    recipients = run.steps[0].recipient_predictors
    person = run.result.person.loc[recipients.index]
    drawn = person[SPI_INCOME_RECIPIENT_COLUMN].to_numpy(dtype=bool)

    assert drawn.any()
    for column in FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS:
        if column not in _INCOMES_REWRITTEN_AFTER_STAGE2:
            np.testing.assert_array_equal(
                _float_values(recipients[column]), _float_values(person[column])
            )
    if "state_pension_receipt" in recipients:
        np.testing.assert_array_equal(
            recipients["state_pension_receipt"],
            person["hmrc_spi_state_pension_income"].gt(0),
        )
    for step in run.steps:
        if step.target not in _STAGE2_TARGETS_REWRITTEN_AFTER_THE_DRAW:
            np.testing.assert_array_equal(
                step.raw_draw[drawn], _float_values(person[step.target])[drawn]
            )


def test_the_cross_fitted_scenario_fills_every_receipt_read_from_a_model(
    tracked_run,
) -> None:
    """The byte checks above would prove little over empty receipts."""

    result = tracked_run("cross_fitted_levels").result

    every_fit = {SPI_DONOR_FIT_NAME, SPI_TRANSPORT_FIT_NAME, FRS_ONLY_FIT_NAME}
    assert {key.split(":", 1)[0] for key in result.gate_outcomes} == every_fit
    stage1_fits = {SPI_DONOR_FIT_NAME, SPI_TRANSPORT_FIT_NAME}
    for receipt in ("offset_levels", "level_fits"):
        keys = result.gate_levels[receipt]
        assert {key.split(":", 1)[0] for key in keys} == stage1_fits
    assert result.pension_receipt_bridge is not None


# ---------------------------------------------------------------------------
# Lifetimes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", SPI_FOREST_SCENARIOS)
def test_each_fit_starts_after_the_models_it_replaces_are_dead(
    scenario, tracked_run
) -> None:
    run = tracked_run(scenario)

    assert run.lifetimes.violations == []
    fits = Counter(fit for fit, _, _ in run.lifetimes.fitted)
    folds = len(run.result.stage1_transport["fold_receipts"])
    assert folds > 1
    assert fits[STAGE1_FIT] == len(SPI_INCOME_QRF_OUTPUT_COLUMNS)
    assert fits[REFERENCE_FIT] == folds * len(analogue_targets())
    assert fits[STAGE2_FIT] > 1


@pytest.mark.parametrize("scenario", SPI_FOREST_SCENARIOS)
def test_no_fitted_model_outlives_the_stage(scenario, tracked_run) -> None:
    """Nothing of any fit is alive once the stage returns, cycles included."""

    assert tracked_run(scenario).alive_after_stage == ()


def _fitted_forest_target(gate_calibration: str) -> object:
    """One real fitted target with a sign classifier and forests of both signs."""

    generator = np.random.default_rng(1)
    predictor = generator.random(300)
    target = np.select(
        [predictor < 1 / 3, predictor > 2 / 3],
        [-1.0 - predictor, 1.0 + predictor],
        default=0.0,
    )
    table = pd.DataFrame({"predictor": predictor, "target": target})
    fitted = RegimeGatedQRF(
        n_estimators=2, seed=SPI_FOREST_SEED, gate_calibration=gate_calibration
    ).fit(table, ["predictor"], ["target"], weights="none")
    return fitted._target_models["target"]


_IN_SAMPLE_GATE_PARTS = (
    "target model",
    "sign classifier",
    "sign classifier bins",
    "sign classifier tree",
    "sign classifier tree nodes",
    *(
        f"{sign} {part}"
        for sign in ("positive", "negative")
        for part in (
            "forest",
            "regressor",
            "tree",
            "compiled tree",
            "leaf sorter",
            *STORED_LEAF_ARRAYS,
        )
    ),
)
_CROSS_FITTED_GATE_PARTS = (
    "fold sign classifier",
    "fold sign classifier bins",
    "fold sign classifier tree",
    "fold sign classifier tree nodes",
)


@pytest.mark.parametrize(
    ("gate_calibration", "kept_kind"),
    [
        *(("in_sample", kind) for kind in _IN_SAMPLE_GATE_PARTS),
        *(("cross_fitted", kind) for kind in _CROSS_FITTED_GATE_PARTS),
    ],
)
def test_the_lifetime_check_notices_one_kept_part(gate_calibration, kept_kind) -> None:
    lifetimes = SPIForestLifetimes(seed=SPI_FOREST_SEED)
    model = _fitted_forest_target(gate_calibration)
    lifetimes.record(STAGE1_FIT, 0, "target", model)
    kept_parts = [
        part for kind, part in fitted_target_parts(model) if kind == kept_kind
    ]
    assert kept_parts, f"the fitted target has no {kept_kind}"
    kept = kept_parts[0]
    del model, kept_parts

    with pytest.raises(AssertionError, match=kept_kind):
        lifetimes.check_before_fit(STAGE2_FIT, 0, "next_target")

    assert lifetimes.violations
    del kept
    lifetimes.check_before_fit(STAGE2_FIT, 0, "next_target")


@pytest.mark.parametrize(
    ("kept_seed_offset", "kept_fit", "failing_fit"),
    [
        (0, STAGE1_FIT, STAGE2_FIT),
        (SPI_TRANSPORT_SEED_OFFSET, REFERENCE_FIT, REFERENCE_FIT),
    ],
    ids=["stage_1_kept", "reference_kept"],
)
def test_the_lifetime_check_notices_a_model_the_stage_keeps(
    kept_seed_offset, kept_fit, failing_fit, tmp_path, monkeypatch
) -> None:
    """The check run on the stage itself fails when one fit is held on to."""

    kept_fits: list[object] = []

    class KeepsOneFit(RegimeGatedQRF):
        def fit(self, *args, **kwargs):
            fitted = super().fit(*args, **kwargs)
            if self.seed == SPI_FOREST_SEED + kept_seed_offset:
                kept_fits.append(fitted)
            return fitted

    with (
        tracked_spi_forest_fits(monkeypatch) as lifetimes,
        pytest.raises(AssertionError, match=f"the {failing_fit} fit of"),
    ):
        run_spi_forest_scenario(
            "in_sample", tmp_path, monkeypatch, qrf_class=KeepsOneFit
        )

    assert kept_fits
    assert f"('{kept_fit}'," in lifetimes.violations[0]
