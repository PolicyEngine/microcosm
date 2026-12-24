"""Three US stages take their QRF predictors from ``us/source_stages.json``."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime import (
    child_support,
    disability_benefits,
    prior_year_income,
)
from microcosm.build.us_runtime.puf_support import clone_us_frame_for_puf_support
from microcosm.fit import QRF
from microcosm.frame import Frame
from test_support.microcosm_build import (
    us_child_support,
    us_disability_benefits,
    us_prior_year_income,
)

SEED = 7


@dataclass(frozen=True)
class Stage:
    """One stage, its fixture and the ASEC amounts its model learns from."""

    name: str
    module: ModuleType
    #: The stage writes its predictors under this prefix.
    prefix: str
    run: Callable[..., Frame]
    build_predictors: Callable[[Frame], pd.DataFrame]
    frame: Callable[[], Frame]
    #: Source amounts to vary by person: the fixtures leave nearly all at zero.
    varied: tuple[str, ...]
    #: The model's targets, then the ones the stage drops afterwards.
    targets: tuple[str, ...]
    dropped: tuple[str, ...] = ()

    def expanded(self) -> Frame:
        """The fixture after its ASEC pass, with the PUF half added.

        The fixtures give most people the same value for most predictors, so
        each predictor's source is varied too, in a pattern of its own. The PUF
        half starts as a copy, so every predictor then moves there.
        """

        frame = self.frame()
        rows = np.arange(len(frame.table("person")))
        amounts = {
            column: 1_000.0 * ((rows * (3 + step)) % 5)
            for step, column in enumerate(self.varied)
        }
        frame = frame.with_columns(
            "person",
            **amounts,
            has_esi=rows % 3 == 1,
            self_employment_income_before_lsr=700.0 * (rows * 5 % 7),
            social_security_retirement=900.0 * (rows * 2 % 5),
            tax_unit_role_input=np.where(rows % 4 == 3, "DEPENDENT", "HEAD"),
        ).with_columns(
            "tax_unit", filing_status_input=np.where(rows % 5 < 2, "JOINT", "SINGLE")
        )
        cloned = clone_us_frame_for_puf_support(
            self.run(frame, seed=SEED, time_period=2024)
        )
        person, tax_unit = cloned.table("person"), cloned.table("tax_unit")
        puf = ~_asec(cloned)
        moved = {
            column: person[column].to_numpy() + np.where(puf, step, 0)
            for column, step in (
                ("age", 3),
                ("employment_income_before_lsr", 50.0),
                ("self_employment_income_before_lsr", 60.0),
                ("social_security_retirement", 70.0),
            )
        }
        for column in ("is_female", "has_esi"):
            moved[column] = person[column].to_numpy(dtype=bool) ^ puf
        head = person["tax_unit_role_input"].eq("HEAD").to_numpy() ^ puf
        joint = tax_unit["filing_status_input"].eq("JOINT").to_numpy() ^ (
            tax_unit["tax_unit_support_channel"].ne("asec").to_numpy()
        )
        return cloned.with_columns(
            "person", **moved, tax_unit_role_input=np.where(head, "HEAD", "DEPENDENT")
        ).with_columns(
            "tax_unit", filing_status_input=np.where(joint, "JOINT", "SINGLE")
        )


STAGES = (
    Stage(
        name="child_support_inputs",
        module=child_support,
        prefix=child_support._PREDICTOR_PREFIX,
        run=child_support.with_us_child_support_inputs,
        build_predictors=child_support._person_child_support_predictors,
        frame=us_child_support._frame,
        varied=("CSP_VAL", "CHSP_VAL"),
        targets=("child_support_received", "child_support_expense"),
    ),
    Stage(
        name="disability_benefits_input",
        module=disability_benefits,
        prefix=disability_benefits._PREDICTOR_PREFIX,
        run=disability_benefits.with_us_disability_benefits,
        build_predictors=disability_benefits._person_disability_benefits_predictors,
        frame=us_disability_benefits._frame,
        varied=("DIS_VAL1",),
        targets=("disability_benefits",),
    ),
    Stage(
        name="prior_year_income",
        module=prior_year_income,
        prefix=prior_year_income._PUF_PREDICTOR_PREFIX,
        run=prior_year_income.with_us_prior_year_income_inputs,
        build_predictors=prior_year_income._person_prior_year_income_predictors,
        frame=us_prior_year_income._source_frame,
        varied=(),
        targets=("employment_income_last_year", "self_employment_income_last_year"),
        dropped=("employment_income_last_year",),
    ),
)
each_stage = pytest.mark.parametrize("stage", STAGES, ids=lambda stage: stage.name)


def _asec(frame: Frame) -> np.ndarray:
    return frame.table("person")["person_support_channel"].eq("asec").to_numpy()


def _stage_file(stage: Stage) -> tuple[dict[str, object], dict[str, object]]:
    """The packaged stage file, and the stage's model entry inside it."""

    packaged = files("microcosm.build.us").joinpath("source_stages.json")
    manifest = json.loads(packaged.read_text(encoding="utf-8"))
    (operation,) = (
        operation
        for row in manifest["stages"]
        if row["stage"] == stage.name
        for operation in row["operations"]
        if "predictors" in operation
    )
    return manifest, operation


def _declare(
    stage: Stage,
    predictors: object,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Give the stage a copy of the stage file with another predictor list."""

    manifest, operation = _stage_file(stage)
    operation["predictors"] = predictors
    (folder / "source_stages.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(stage.module, "files", lambda _package: folder)


@each_stage
@pytest.mark.parametrize("kept", [3, None], ids=["three", "all"])
def test_the_model_gets_the_list_in_the_file(
    stage: Stage,
    kept: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expanded = stage.expanded()
    built = stage.build_predictors(expanded)
    asec = _asec(expanded)
    # A column written from another one's values, or from the other half's, must
    # show below.
    assert (built.nunique() > 1).all()
    assert not built.astype(np.float64).T.duplicated().any()
    assert (built[asec].to_numpy() != built[~asec].to_numpy()).any(axis=0).all()
    changed = list(reversed(built.columns))[:kept]
    calls: list[tuple[pd.DataFrame, list[str]]] = []
    tests: list[pd.DataFrame] = []

    class RecordingQRF:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(
            self,
            training: pd.DataFrame,
            predictors: list[str],
            targets: list[str],
            **_kwargs: object,
        ) -> RecordingQRF:
            calls.append((training.copy(), predictors))
            self.targets = targets
            return self

        def predict(self, test: pd.DataFrame) -> pd.DataFrame:
            tests.append(test.copy())
            return pd.DataFrame(0.0, index=test.index, columns=self.targets)

    monkeypatch.setattr(stage.module, "QRF", RecordingQRF)
    _declare(stage, changed, tmp_path, monkeypatch)

    result = stage.run(expanded, seed=SEED, time_period=2024)

    ((training, predictors),) = calls
    (test,) = tests
    assert predictors == changed
    assert list(training.columns) == [*changed, *stage.targets]
    assert list(test.columns) == changed
    pd.testing.assert_frame_equal(training[changed], built.loc[asec, changed])
    pd.testing.assert_frame_equal(test, built.loc[~asec, changed])
    assert not [name for name in result.table("person") if "_predictor_" in name]


@each_stage
def test_the_output_is_a_fit_on_the_listed_predictors(stage: Stage) -> None:
    """Fit the same model by hand on the file's list, and compare every value.

    Each stage's own test file pins the list itself.
    """

    expanded = stage.expanded()
    person = expanded.table("person")
    asec = _asec(expanded)
    predictors = _stage_file(stage)[1]["predictors"]
    targets = list(stage.targets)
    table = stage.build_predictors(expanded)[predictors].join(person[targets])
    drawn = (
        QRF(n_estimators=100, seed=SEED)
        .fit(
            table[asec],
            predictors,
            targets,
            weights=expanded.resolve_weights("person").values[asec],
        )
        .predict(table.loc[~asec, predictors])
    )
    assert (drawn.nunique() > 1).all(), "the fixture must give the model signal"
    expected = person.copy()
    expected.loc[~asec, targets] = drawn[targets].to_numpy()

    result = stage.run(expanded, seed=SEED, time_period=2024)

    pd.testing.assert_frame_equal(
        result.table("person"),
        expected.drop(columns=list(stage.dropped)),
        check_exact=True,
    )


@each_stage
@pytest.mark.parametrize(
    ("predictors", "message"),
    [
        ([], "one or more predictor names"),
        (["age", "is_male", "age"], r"\['age'\] more than once"),
        (["age", "emploment_income"], r"\['emploment_income'\] that the stage cannot"),
    ],
    ids=["empty", "repeated", "misspelled"],
)
def test_a_list_the_stage_cannot_use_stops_the_build(
    stage: Stage,
    predictors: list[str],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expanded = stage.expanded()
    _declare(stage, predictors, tmp_path, monkeypatch)

    with pytest.raises(SourceRuntimeError, match=message):
        stage.run(expanded, seed=SEED, time_period=2024)


@each_stage
def test_a_leftover_column_is_not_a_predictor(
    stage: Stage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A misspelled name stops the build even if the input holds such a column."""

    expanded = stage.expanded()
    leftover = np.arange(len(expanded.table("person")), dtype=np.float64)
    expanded = expanded.with_columns(
        "person", **{stage.prefix + "emploment_income": leftover}
    )
    _declare(stage, ["age", "emploment_income"], tmp_path, monkeypatch)

    with pytest.raises(SourceRuntimeError, match=r"\['emploment_income'\] that the"):
        stage.run(expanded, seed=SEED, time_period=2024)


@each_stage
@pytest.mark.parametrize("half", ["asec", "both"])
def test_a_leftover_column_changes_no_output(stage: Stage, half: str) -> None:
    frame = stage.expanded() if half == "both" else stage.frame()
    leftover = stage.prefix + "age"

    clean = stage.run(frame, seed=SEED, time_period=2024).table("person")
    result = stage.run(
        frame.with_columns("person", **{leftover: 1.0}), seed=SEED, time_period=2024
    ).table("person")

    # Prior-year income returns its whole table; the others add their outputs.
    assert (leftover in result) == (stage.module is not prior_year_income)
    pd.testing.assert_frame_equal(
        result.drop(columns=leftover, errors="ignore"), clean, check_exact=True
    )


@each_stage
@pytest.mark.parametrize("half", ["asec", "both"])
def test_a_column_label_that_is_not_text_changes_no_output(
    stage: Stage, half: str
) -> None:
    frame = stage.expanded() if half == "both" else stage.frame()
    person = frame.table("person")
    person[0] = 1.0

    clean = stage.run(frame, seed=SEED, time_period=2024).table("person")
    result = stage.run(
        frame.replace_tables(person=person), seed=SEED, time_period=2024
    ).table("person")

    # The mixed labels give the column index another dtype, not other columns.
    pd.testing.assert_frame_equal(
        result.drop(columns=0), clean, check_exact=True, check_column_type=False
    )
