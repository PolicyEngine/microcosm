"""tools/resolve_us_reference.py: the national line's current build, checked or
resolved into the record the US export input-mass check reads (microcosm#2088)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.input_mass import us_input_mass_totals
from microcosm.build.us_runtime.input_mass_reference import (
    load_us_input_mass_reference,
    us_input_mass_reference_label,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_certification_comparison import (
    CURRENT_BUILD,
    CURRENT_BYTES,
    DATASET_FILENAME,
    EARLIER_BUILD,
    EARLIER_BYTES,
    NationalRelease,
    sha256_of,
)
from tools import resolve_us_reference as tool

#: The engine input columns the stand-in engine declares. The frame also
#: holds a column the engine does not declare, which the record leaves out.
_INPUTS = ("employment_income", "partnership_income")


def _frame() -> Frame:
    ids = np.arange(1, 4, dtype=np.int64)
    person: dict[str, object] = {"person_id": ids}
    for entity in US_SCHEMA.group_entities:
        person[US_SCHEMA.membership_column(entity)] = ids
    person["employment_income"] = np.array([1.0e9, 2.0e9, 0.0])
    person["partnership_income"] = np.array([0.0, 3.0e9, 0.0])
    person["formula_owned_total"] = np.array([5.0, 5.0, 5.0])
    tables = {"person": pd.DataFrame(person)}
    for entity in US_SCHEMA.group_entities:
        tables[entity] = pd.DataFrame({US_SCHEMA.id_column(entity): ids})
    weights = Weights(np.array([1.0, 2.0, 1.0]), WeightKind.DESIGN)
    return Frame(tables, US_SCHEMA, {"household": weights})


@pytest.fixture
def national(tmp_path: Path, monkeypatch) -> NationalRelease:
    from microcosm.data import loader

    release = NationalRelease(tmp_path / "hub-root")
    monkeypatch.setattr(loader, "download_certified", release.download_certified)
    monkeypatch.setattr(loader, "resolve_certified", release.resolve_certified)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(variable, raising=False)
    return release


def _main(national: NationalRelease, argv: list[str], loaded: list[Path]) -> int:
    def load_frame(path: Path) -> Frame:
        loaded.append(path)
        return _frame()

    return tool.main(
        argv,
        hub_download=national.hub,
        load_frame=load_frame,
        input_variables=lambda: _INPUTS,
    )


def test_check_names_the_current_build_and_downloads_no_dataset(
    national, capsys
) -> None:
    loaded: list[Path] = []

    assert _main(national, ["--check"], loaded) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["build"] == CURRENT_BUILD
    assert summary["selection"] == "current"
    assert summary["sha256"] == sha256_of(CURRENT_BYTES)
    assert national.downloads == [] and loaded == []


def test_output_dir_writes_the_record_the_release_reads(
    national, tmp_path: Path, capsys
) -> None:
    out = tmp_path / "reference"
    loaded: list[Path] = []

    assert _main(national, ["--output-dir", str(out)], loaded) == 0

    [dataset] = loaded
    assert dataset.read_bytes() == CURRENT_BYTES
    record = load_us_input_mass_reference(out / tool.INPUT_MASS_REFERENCE_NAME)
    assert record.label == us_input_mass_reference_label(CURRENT_BUILD)
    assert record.revision == CURRENT_BUILD
    assert record.sha256 == sha256_of(CURRENT_BYTES)
    assert record.filename == DATASET_FILENAME
    # The release totals the engine's input columns, so the record does too.
    assert dict(record.totals) == us_input_mass_totals(_frame(), columns=_INPUTS)
    assert set(record.totals) == set(_INPUTS)
    resolution = json.loads((out / tool.REFERENCE_RECORD_NAME).read_text())
    assert resolution["reference"]["build"] == CURRENT_BUILD
    assert resolution["reference"]["selection"] == "current"
    assert (
        resolution["input_mass_reference"]["sha256"]
        == hashlib.sha256(
            (out / tool.INPUT_MASS_REFERENCE_NAME).read_bytes()
        ).hexdigest()
    )
    # No copy of the dataset is kept beside the records.
    assert sorted(path.name for path in out.iterdir()) == [
        tool.INPUT_MASS_REFERENCE_NAME,
        tool.REFERENCE_RECORD_NAME,
    ]
    assert json.loads(capsys.readouterr().out)["reference"] == record.label


def test_a_directory_that_holds_a_reference_is_refused(
    national, tmp_path: Path, capsys
) -> None:
    """A run keeps the reference it started with: a second resolution into
    its directory reads nothing from the Hub and changes nothing."""
    out = tmp_path / "reference"
    assert _main(national, ["--output-dir", str(out)], []) == 0
    capsys.readouterr()
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    national.current = EARLIER_BUILD

    assert _main(national, ["--output-dir", str(out)], []) == 1

    assert "already holds a reference" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    assert len(national.downloads) == 1


def test_a_stopped_resolution_is_written_again(national, tmp_path: Path) -> None:
    """The resolution record is written last: a directory with only an
    input-mass record holds no reference, and is resolved again."""
    out = tmp_path / "reference"
    out.mkdir()
    (out / tool.INPUT_MASS_REFERENCE_NAME).write_text("{}")

    assert _main(national, ["--output-dir", str(out)], []) == 0

    record = load_us_input_mass_reference(out / tool.INPUT_MASS_REFERENCE_NAME)
    assert record.revision == CURRENT_BUILD


def test_a_named_build_is_recorded_as_pinned(national, tmp_path: Path) -> None:
    out = tmp_path / "reference"

    assert (
        _main(national, ["--output-dir", str(out), "--build", EARLIER_BUILD], []) == 0
    )

    resolution = json.loads((out / tool.REFERENCE_RECORD_NAME).read_text())
    assert resolution["reference"]["selection"] == "pinned"
    record = load_us_input_mass_reference(out / tool.INPUT_MASS_REFERENCE_NAME)
    assert record.sha256 == sha256_of(EARLIER_BYTES)


@pytest.mark.parametrize("mode", [["--check"], ["--output-dir", "reference"]])
def test_a_withdrawn_named_build_is_refused(
    national, tmp_path: Path, capsys, mode: list[str]
) -> None:
    national.withdraw(EARLIER_BUILD)
    argv = [str(tmp_path / arg) if arg == "reference" else arg for arg in mode]

    assert _main(national, [*argv, "--build", EARLIER_BUILD], []) == 1

    assert "has been withdrawn" in capsys.readouterr().err
    assert not (tmp_path / "reference").exists()


@pytest.mark.parametrize("mode", [["--check"], ["--output-dir", "reference"]])
def test_offline_mode_is_refused_before_anything_is_read(
    national, tmp_path: Path, capsys, monkeypatch, mode: list[str]
) -> None:
    """A cached releases.json can name a build that is no longer current."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    argv = [str(tmp_path / arg) if arg == "reference" else arg for arg in mode]

    assert _main(national, argv, []) == 1

    assert "HF_HUB_OFFLINE is set" in capsys.readouterr().err
    assert national.downloads == [] and national.resolutions == []
    assert national.hub_reads == []
