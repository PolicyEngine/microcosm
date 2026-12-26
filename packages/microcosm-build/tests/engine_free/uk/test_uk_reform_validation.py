"""The UK reform validation: HMRC's ready-reckoner changes scored on a build.

A UK national build scores a set of reforms on its finished file, as a US
build does, and writes ``reform_validation.json`` in the US file's schema 1:
each reform's simulated budget effect beside HMRC's published figure. The
certification refuses a build whose file is missing or incomplete; these
tests hold the configured reforms, the file's contents and the checks.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from microcosm.build.spec_release_files import REFORM_VALIDATION_SCHEMA_VERSION
from microcosm.build.uk_runtime.reform_validation import (
    UK_REFORM_VALIDATION_PERIOD,
    load_uk_reform_specs,
    uk_reform_validation_failures,
    uk_reform_validation_payload,
    write_uk_reform_validation,
)
from test_support.microcosm_build.uk_reform_validation import (
    STAND_IN_BASELINE_TOTALS,
    complete_uk_reform_validation,
    stand_in_simulate,
)
from tools import validate_uk_reforms

DATASET_SHA256 = "a" * 64
RELEASE_ID = "microcosm-uk-2024-25-national"

#: HMRC's June 2025 ready reckoner, 2026-27, signed as a budget effect:
#: positive raises revenue, negative costs it. HMRC prints magnitudes; the
#: two cost rows are the allowance and the benefit increases.
HMRC_2026_27 = {
    "uk_basic_rate_plus_1p": (
        "Change basic rate by 1p",
        {"gov.hmrc.income_tax.rates.uk[0].rate": 0.01},
        "income_tax",
        6.9e9,
    ),
    "uk_higher_rate_plus_1p": (
        "Change higher rate by 1p",
        {"gov.hmrc.income_tax.rates.uk[1].rate": 0.01},
        "income_tax",
        1.6e9,
    ),
    "uk_additional_rate_plus_1p": (
        "Increase additional rate by 1p (yield)",
        # The rUK scale's fourth band, from £10m, is held at the additional
        # rate in current law: HMRC's change raises it too.
        {
            "gov.hmrc.income_tax.rates.uk[2].rate": 0.01,
            "gov.hmrc.income_tax.rates.uk[3].rate": 0.01,
        },
        "income_tax",
        1.45e8,
    ),
    "uk_personal_allowance_plus_100": (
        "Change personal allowance by £100",
        {"gov.hmrc.income_tax.allowances.personal_allowance.amount": 100},
        "income_tax",
        -8.1e8,
    ),
    "uk_ni_class_1_employee_main_rate_plus_1pp": (
        "Change Class 1 employee main rate by 1 percentage point",
        {"gov.hmrc.national_insurance.class_1.employee_scale[1].rate": 0.01},
        "national_insurance",
        5.35e9,
    ),
    "uk_child_benefit_subsequent_child_plus_1_per_week": (
        "Increase subsequent child rate by £1 per week (cost)",
        {"gov.hmrc.child_benefit.amount.additional": 1},
        "child_benefit",
        -2.3e8,
    ),
    "uk_vat_standard_rate_plus_1pp": (
        "Change standard rate by 1 percentage point",
        {"gov.hmrc.vat.standard_rate": 0.01},
        "vat",
        8.8e9,
    ),
}


def test_the_configured_reforms_are_hmrc_s_seven_ready_reckoner_rows():
    specs = load_uk_reform_specs()
    assert [spec.id for spec in specs] == list(HMRC_2026_27)
    for spec in specs:
        label, changes, measure, score = HMRC_2026_27[spec.id]
        assert spec.hmrc_label == label
        assert dict(spec.parameter_changes) == changes
        assert spec.measure == measure
        assert spec.official_score == score
        # A benefit is a cost to the budget: its effect is baseline − reform.
        assert spec.effect_direction == (
            "baseline_minus_reform"
            if measure == "child_benefit"
            else "reform_minus_baseline"
        )


def test_each_reform_is_scored_against_hmrc_s_figure():
    payload = complete_uk_reform_validation(
        dataset_sha256=DATASET_SHA256, release_id="microcosm-uk-2024-25-national"
    )
    assert payload["schema_version"] == REFORM_VALIDATION_SCHEMA_VERSION
    assert payload["country"] == "uk"
    assert payload["currency"] == "GBP"
    assert payload["release_id"] == "microcosm-uk-2024-25-national"
    assert payload["dataset"] == {
        "filename": "microcosm_uk_2024_25.h5",
        "sha256": DATASET_SHA256,
    }
    assert payload["baseline_period"] == UK_REFORM_VALIDATION_PERIOD == 2026
    assert payload["scoring_window"] == "FY2026-27"
    assert payload["out_of_sample_simulated"] is True
    rows = {row["id"]: row for row in payload["reforms"]}
    assert list(rows) == list(HMRC_2026_27)
    for reform_id, (label, _changes, measure, score) in HMRC_2026_27.items():
        row = rows[reform_id]
        assert row["in_sample"] is False
        assert row["period"] == 2026
        assert row["jct"]["score"] == score
        assert row["jct"]["score_fy2027"] is None
        assert row["jct"]["window"] == "FY2026-27"
        assert "HMRC" in row["jct"]["source"] and label in row["jct"]["source"]
        assert row["jct"]["source_url"].startswith("https://www.gov.uk/")
        assert row["microcosm"]["measure"] == measure
        assert row["microcosm"]["budget_effect"] == pytest.approx(score)
        assert row["microcosm"]["baseline_total"] == STAND_IN_BASELINE_TOTALS[measure]
        assert row["microcosm"]["period"] == 2026
        assert row["microcosm"]["window"] == "FY2026-27"


def test_current_law_is_simulated_once_and_each_reform_once():
    seen = []

    def counting(spec):
        seen.append(None if spec is None else spec.id)
        return stand_in_simulate(spec)

    uk_reform_validation_payload(
        specs=load_uk_reform_specs(),
        simulate=counting,
        release_id="r",
        dataset_filename="d.h5",
        dataset_sha256=DATASET_SHA256,
    )
    assert seen == [None, *HMRC_2026_27]


def test_a_complete_file_has_no_failures():
    payload = complete_uk_reform_validation(dataset_sha256=DATASET_SHA256)
    assert (
        uk_reform_validation_failures(
            payload, dataset_sha256=DATASET_SHA256, release_id=RELEASE_ID
        )
        == []
    )


def _drop_a_reform(payload):
    payload["reforms"] = payload["reforms"][1:]


def _blank_an_effect(payload):
    payload["reforms"][2]["microcosm"]["budget_effect"] = None


def _nan_an_effect(payload):
    payload["reforms"][2]["microcosm"]["budget_effect"] = math.nan


def _blank_an_official_figure(payload):
    payload["reforms"][3]["jct"]["score"] = None


def _change_an_official_figure(payload):
    payload["reforms"][3]["jct"]["score"] = 1.0


def _skip_out_of_sample(payload):
    payload["out_of_sample_simulated"] = False


def _another_dataset(payload):
    payload["dataset"]["sha256"] = "b" * 64


def _another_schema(payload):
    payload["schema_version"] = 2


def _an_unconfigured_reform(payload):
    payload["reforms"].append({**payload["reforms"][0], "id": "uk_unknown"})


def _a_repeated_reform(payload):
    payload["reforms"].append(payload["reforms"][0])


def _an_effect_too_large_for_a_float(payload):
    payload["reforms"][2]["microcosm"]["budget_effect"] = 10**400


def _an_official_figure_too_large_for_a_float(payload):
    payload["reforms"][3]["jct"]["score"] = 10**400


def _another_release(payload):
    payload["release_id"] = "another-release"


def _a_list_for_an_id(payload):
    payload["reforms"][0]["id"] = ["uk_basic_rate_plus_1p"]


def _an_object_for_an_id(payload):
    payload["reforms"][0]["id"] = {"id": "uk_basic_rate_plus_1p"}


def _a_row_that_is_not_an_object(payload):
    payload["reforms"].append("uk_basic_rate_plus_1p")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_drop_a_reform, "uk_basic_rate_plus_1p"),
        (_blank_an_effect, "no finite simulated budget effect"),
        (_nan_an_effect, "no finite simulated budget effect"),
        (_blank_an_official_figure, "no finite official figure"),
        (_change_an_official_figure, "not the configured"),
        (_skip_out_of_sample, "out_of_sample_simulated"),
        (_another_dataset, "b" * 64),
        (_another_schema, "schema_version"),
        (_an_unconfigured_reform, "uk_unknown"),
        (_a_repeated_reform, "more than once"),
        (_an_effect_too_large_for_a_float, "no finite simulated budget effect"),
        (_an_official_figure_too_large_for_a_float, "no finite official figure"),
        (_another_release, "another-release"),
        (_a_list_for_an_id, "not a string"),
        (_an_object_for_an_id, "not a string"),
        (_a_row_that_is_not_an_object, "not an object"),
    ],
)
def test_an_incomplete_file_names_what_is_missing(change, message):
    payload = complete_uk_reform_validation(dataset_sha256=DATASET_SHA256)
    change(payload)
    failures = uk_reform_validation_failures(
        payload, dataset_sha256=DATASET_SHA256, release_id=RELEASE_ID
    )
    assert any(message in failure for failure in failures), failures


def test_a_file_that_is_not_an_object_is_incomplete():
    assert uk_reform_validation_failures(
        [], dataset_sha256=DATASET_SHA256, release_id=RELEASE_ID
    )


def test_the_written_file_refuses_a_non_finite_number(tmp_path):
    payload = complete_uk_reform_validation(dataset_sha256=DATASET_SHA256)
    payload["reforms"][0]["microcosm"]["budget_effect"] = math.inf
    with pytest.raises(ValueError):
        write_uk_reform_validation(payload, tmp_path / "reform_validation.json")
    assert not (tmp_path / "reform_validation.json").exists()


# --------------------------------------------------------------------------- #
# The command the cut runner calls                                            #
# --------------------------------------------------------------------------- #


def _candidate(tmp_path: Path) -> tuple[Path, str]:
    candidate = tmp_path / "microcosm_uk_2024_25.h5"
    candidate.write_bytes(b"candidate")
    return candidate, hashlib.sha256(b"candidate").hexdigest()


def _argv(candidate: Path, sha: str, output: Path) -> list[str]:
    return [
        "--candidate-h5", str(candidate),
        "--candidate-sha256", sha,
        "--release-id", "microcosm-uk-2024-25-national",
        "--output-json", str(output),
    ]  # fmt: skip


def test_the_command_writes_a_complete_file_for_the_candidate(tmp_path, capsys):
    candidate, sha = _candidate(tmp_path)
    output = tmp_path / "reform_validation.json"
    opened = []

    def factory(dataset: Path):
        opened.append(dataset)
        return stand_in_simulate

    assert (
        validate_uk_reforms.main(
            _argv(candidate, sha, output), simulator_factory=factory
        )
        == 0
    )
    assert opened == [candidate]
    payload = json.loads(output.read_text())
    assert payload["dataset"] == {"filename": candidate.name, "sha256": sha}
    assert (
        uk_reform_validation_failures(
            payload, dataset_sha256=sha, release_id=RELEASE_ID
        )
        == []
    )
    assert "uk_vat_standard_rate_plus_1pp" in capsys.readouterr().out


def test_the_command_refuses_a_candidate_that_is_not_the_pinned_one(tmp_path):
    candidate, _sha = _candidate(tmp_path)
    output = tmp_path / "reform_validation.json"

    def never_opened(dataset: Path):
        raise AssertionError("a mismatched candidate is never simulated")

    with pytest.raises(SystemExit, match="sha mismatch"):
        validate_uk_reforms.main(
            _argv(candidate, "c" * 64, output), simulator_factory=never_opened
        )
    assert not output.exists()


@pytest.mark.parametrize("spelling", ["same", "through_a_dot"])
def test_the_command_refuses_to_write_over_the_candidate(tmp_path, spelling):
    candidate, sha = _candidate(tmp_path)
    output = candidate if spelling == "same" else tmp_path / "." / candidate.name

    def never_opened(dataset: Path):
        raise AssertionError("a candidate the output would replace is never simulated")

    with pytest.raises(SystemExit, match="--output-json is the candidate"):
        validate_uk_reforms.main(
            _argv(candidate, sha, output), simulator_factory=never_opened
        )
    assert candidate.read_bytes() == b"candidate"


def test_a_simulation_that_fails_writes_no_file(tmp_path):
    candidate, sha = _candidate(tmp_path)
    output = tmp_path / "reform_validation.json"

    def failing(spec):
        if spec is not None and spec.measure == "vat":
            raise RuntimeError("engine refused the reform")
        return stand_in_simulate(spec)

    with pytest.raises(RuntimeError, match="engine refused"):
        validate_uk_reforms.main(
            _argv(candidate, sha, output), simulator_factory=lambda dataset: failing
        )
    assert not output.exists()


def test_a_simulation_without_a_finite_effect_writes_no_file(tmp_path):
    candidate, sha = _candidate(tmp_path)
    output = tmp_path / "reform_validation.json"

    def blank(spec):
        totals = stand_in_simulate(spec)
        if spec is not None and spec.measure == "vat":
            totals["vat"] = math.nan
        return totals

    with pytest.raises(SystemExit, match="uk_vat_standard_rate_plus_1pp"):
        validate_uk_reforms.main(
            _argv(candidate, sha, output), simulator_factory=lambda dataset: blank
        )
    assert not output.exists()
