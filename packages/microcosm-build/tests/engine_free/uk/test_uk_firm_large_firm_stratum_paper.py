"""The large-firm stratum against the re-baseline paper script, record for record.

The paper reference script (``paper/stratum.py`` of the re-baseline notes) is
vendored byte for byte under ``tests/golden/uk_firm_large_firm_stratum`` and
checked against its sealed sha256. Both it and ``firm_large_firm_stratum``
run on the same made-up cells (``test_support.microcosm_build.
uk_firm_stratum_tables``) at a made-up spread; no repository fixture is read.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.firm_large_firm_stratum import (
    build_uk_firm_large_firm_stratum,
    uk_firm_large_firm_stratum_target_parts,
)
from test_support.microcosm_build.uk_firm_stratum_tables import (
    PAPER_HMRC_BAND_COUNTS,
    PAPER_HMRC_BAND_VAT_MILLION,
    made_up_stratum_inputs,
    write_made_up_stratum_tables,
)
from test_support.paths import paths_for

#: The paper script's sha256, as sealed in the notes' ``part1.sha256``.
PAPER_SCRIPT_SHA256 = "1209ea3a8fcc168c8d703b45ef1f3c998cc27da7f0816ff0ad54e31d1d549800"
#: A made-up spread: the rule's own value is still open.
SPREAD = 0.85
#: The paper script's VAT threshold (thousands of pounds).
THRESHOLD_K = 90.0


def _paper_script() -> Path:
    return (
        paths_for("microcosm-build").tests
        / "golden/uk_firm_large_firm_stratum/paper_stratum.py.txt"
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("stratum_paper")
    repository = root / "repository"
    paths = write_made_up_stratum_tables(repository)
    script = root / "run" / "stratum.py"
    script.parent.mkdir()
    shutil.copyfile(_paper_script(), script)
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(repository),
            str(paths["bpe_large"]),
            str(SPREAD),
        ],
        cwd=script.parent,
        check=True,
        capture_output=True,
        text=True,
    )
    paper = pd.read_csv(
        paths["bpe_large"].with_name("stratum_last_sigma.csv"),
        dtype={"g": str, "s": str, "w": str, "sec": str},
        keep_default_na=False,
    )
    leftover = pd.read_csv(
        paths["bpe_large"].with_name("leftover_targets.csv"),
        dtype={"family": str, "cell": str},
    )
    stratum = build_uk_firm_large_firm_stratum(
        made_up_stratum_inputs(paths), spread=SPREAD
    )
    return paper, leftover, stratum


def test_the_vendored_paper_script_is_the_sealed_one() -> None:
    digest = hashlib.sha256(_paper_script().read_bytes()).hexdigest()
    assert digest == PAPER_SCRIPT_SHA256


def test_the_stratum_agrees_with_the_paper_record_for_record(runs) -> None:
    paper, _, stratum = runs
    rows = stratum.rows
    assert len(rows) == len(paper)
    assert rows.industry_group.tolist() == paper.g.tolist()
    assert rows.division.tolist() == paper.d.astype(int).tolist()
    assert rows.kind.tolist() == paper.s.tolist()
    assert rows.bpe_band.tolist() == paper.w.tolist()
    assert rows.ons_legal_status.tolist() == paper.status.astype(int).tolist()
    assert rows.section.tolist() == paper.sec.tolist()
    assert rows.registered.tolist() == paper.reg.astype(bool).tolist()
    np.testing.assert_array_equal(rows.staff.to_numpy(), paper.staff.to_numpy())
    np.testing.assert_allclose(rows.turnover_k, paper["T"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(rows.vat_base_k, paper.base, rtol=1e-12, atol=0)
    # The paper's VAT is 20% of the base less its section's input ratio, for
    # registered bodies: the recipe's VAT on standard-rated sales.
    vat = np.where(
        rows.registered,
        0.2 * rows.vat_base_k * (1 - rows.input_ratio),
        0.0,
    )
    np.testing.assert_allclose(vat, paper.vat, rtol=1e-12, atol=1e-9)


def test_the_stratum_parts_agree_with_the_paper_leftover_list(runs) -> None:
    _, leftover, stratum = runs
    rows = stratum.rows
    parts = uk_firm_large_firm_stratum_target_parts(
        stratum,
        vat_if_registered_k=0.2 * rows.vat_base_k * (1 - rows.input_ratio),
        threshold_k=THRESHOLD_K,
    )
    names = {
        "hmrc_vat_population": "hmrc_vat_population",
        "ons_firm_population": "ons_firm_population",
        "hmrc_vat_population_sector": "hmrc_vat_population_sector",
        "ons_firm_employment": "ons_firm_employment",
        "hmrc_vat_liability": "hmrc_vat_liability",
    }
    seen = 0
    for row in leftover.itertuples():
        family = names[row.family]
        cell = (
            str(int(row.cell)) if family == "hmrc_vat_population_sector" else row.cell
        )
        assert parts[family][cell] == pytest.approx(row.stratum, rel=0, abs=1e-3)
        seen += 1
    assert seen == sum(len(cells) for cells in parts.values())
    # The paper's published bands are its literals; the tables carry them.
    bands = leftover[leftover.family == "hmrc_vat_population"].published.tolist()
    assert bands == [float(v) for v in PAPER_HMRC_BAND_COUNTS]
    vat = leftover[leftover.family == "hmrc_vat_liability"].published.tolist()
    assert vat == [v * 1e3 for v in PAPER_HMRC_BAND_VAT_MILLION[2:]]
