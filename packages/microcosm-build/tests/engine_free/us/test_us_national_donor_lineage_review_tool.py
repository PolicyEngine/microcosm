"""The national donor's lineage review figures (microcosm#1661).

``tools/review_us_national_donor_lineage.py`` reads a national build folder
and prints the figures each inherited limitation is ruled on. These tests use
a synthetic build folder, H5 and feed, so no country engine is imported and
no published number is copied.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import pytest

from test_support.microcosm_build.us_acs_local_release_tool import load_tool_module
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
_BUILD = "populace-us-2024-0000000-000000000000-20260101T000000Z"
_RELEASE = "microcosm-us-2024-national"
_H5 = "microcosm_us_2024.h5"
_MISC = "miscellaneous_income_loss_side_donor_defect"
_TIPS = "tips_return_count_carrier_deficit_inherited"
_SSI = "ssi_aged_band_collapse_inherited"
_SPARSE = "donor_sparse_selection_training_set"
_SOCIAL_SECURITY = "social_security_cps_reporters_erased_inherited"


@pytest.fixture(scope="module")
def review():
    path = _TEST_PATHS.repository / "tools" / "review_us_national_donor_lineage.py"
    spec = importlib.util.spec_from_file_location("review_us_donor_lineage", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _households() -> pd.DataFrame:
    return pd.DataFrame(
        {"household_id": [1, 2, 3, 4], "household_weight": [10.0, 20.0, 30.0, 40.0]}
    )


def _people(*, support: bool = True) -> pd.DataFrame:
    """Eight people in four households and six tax units.

    Household 1 and 4 are native records, household 2 a primary PUF copy and
    household 3 a tail copy. Person C reports Social Security and holds no
    component; person E holds one without a report.
    """

    rows = [
        # name, household, tax unit, age, SS_VAL, retirement, disability,
        # survivors, miscellaneous income, tips
        ("A", 1, 11, 70, 1000, 900.0, 0.0, 0.0, -50.0, 0.0),
        ("B", 1, 11, 40, 0, 0.0, 0.0, 0.0, 20.0, 0.0),
        ("C", 2, 21, 66, 500, 0.0, 0.0, 0.0, 0.0, 100.0),
        ("D", 2, 22, 30, 0, 0.0, 0.0, 0.0, 40.0, 0.0),
        ("E", 3, 31, 80, 0, 0.0, 0.0, 300.0, -10.0, 0.0),
        ("F", 3, 31, 10, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ("G", 4, 41, 65, 200, 0.0, 250.0, 0.0, 0.0, 50.0),
        ("H", 4, 42, 64, 300, 280.0, 0.0, 0.0, 5.0, 25.0),
    ]
    table = pd.DataFrame(
        {
            "person_household_id": [row[1] for row in rows],
            "person_tax_unit_id": [row[2] for row in rows],
            "age": [float(row[3]) for row in rows],
            "SS_VAL": [row[4] for row in rows],
            "social_security_retirement": [row[5] for row in rows],
            "social_security_disability": [row[6] for row in rows],
            "social_security_dependents": [0.0 for _ in rows],
            "social_security_survivors": [row[7] for row in rows],
            "miscellaneous_income": [row[8] for row in rows],
            "tip_income": [row[9] for row in rows],
            "employment_income": [1.0 for _ in rows],
        }
    )
    if support:
        clone = {1: 0, 2: 1, 3: 2, 4: 0}
        table["person_support_clone_index"] = [clone[row[1]] for row in rows]
        table["person_support_channel"] = [
            "asec" if clone[row[1]] == 0 else "puf_tax_detail" for row in rows
        ]
    return table


def _feed_row(record_set: str, measure: str, source_row: str, value: float) -> str:
    return json.dumps(
        {
            "layout": {
                "record_set_id": record_set,
                "measure_id": measure,
                "source_row_id": source_row,
            },
            "value": value,
        }
    )


def _write_feed(path: Path) -> str:
    rows = [
        _feed_row(
            "irs_soi.ty2022.table_1_4", "other_income_net_loss_returns", "all", 5
        ),
        _feed_row(
            "irs_soi.ty2023.table_1_4", "other_income_net_loss_returns", "all", 8
        ),
        # Another row and another measure of the same table are not the count.
        _feed_row(
            "irs_soi.ty2023.table_1_4", "other_income_net_loss_returns", "joint", 3
        ),
        _feed_row("irs_soi.ty2023.table_1_4", "other_income_net_loss_amount", "all", 1),
        _feed_row(
            "irs_soi.ty2020.form_w2_social_security_tips",
            "return_count",
            "box_7_social_security_tips",
            400,
        ),
        _feed_row(
            "irs_soi.ty2020.form_w2_social_security_tips",
            "amount",
            "box_7_social_security_tips",
            9,
        ),
        _feed_row("census.pep.population", "population", "all", 7),
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_folder(
    folder: Path,
    *,
    people: pd.DataFrame | None = None,
    sparse: bool = False,
    table_format: str = "table",
    tips_error: float = 0.02,
) -> Path:
    folder.mkdir()
    h5 = folder / _H5
    with pd.HDFStore(h5, mode="w") as store:
        store.put("household", _households(), format=table_format)
        store.put(
            "person", _people() if people is None else people, format=table_format
        )
    sha256 = hashlib.sha256(h5.read_bytes()).hexdigest()
    gate = {
        "passed": True,
        "details": {
            "enforced_bands": [],
            "fenced_bands": [
                {
                    "age_band": "18_64",
                    "target": 50.0,
                    "selected_recipient_weight": 60.0,
                },
                {
                    "age_band": "65_plus",
                    "target": 1000.0,
                    "selected_recipient_weight": 900.0,
                },
            ],
        },
    }
    default_dataset = {
        "method": "l0_refit" if sparse else "dense_no_l0",
        "sparse": sparse,
        "n_candidate_households": 4,
        "n_exported_households": 3 if sparse else 4,
    }
    (folder / "release_manifest.json").write_text(
        json.dumps(
            {
                "release": _RELEASE,
                "build": _BUILD,
                "default_dataset": default_dataset,
                "ssi_take_up_delivery": gate,
                "artifacts": {
                    "microcosm_us_2024": {
                        "kind": "microdata",
                        "path": _H5,
                        "sha256": sha256,
                    },
                    "calibration_diagnostics": {
                        "kind": "diagnostics",
                        "path": "calibration_diagnostics.json",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (folder / "build_manifest.json").write_text(
        json.dumps(
            {
                "release": _RELEASE,
                "build": _BUILD,
                "code": {"git_commit": "0" * 40},
                "dataset": {
                    "filename": _H5,
                    "sha256": sha256,
                    "default": default_dataset,
                },
                "gates": {"ssi_take_up_delivery": gate},
            }
        ),
        encoding="utf-8",
    )
    (folder / "calibration_diagnostics.json").write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "name": (
                            "irs_soi.ty2020.form_w2_social_security_tips."
                            "box_7_social_security_tips.amount@2024"
                        ),
                        "target": 5000.0,
                        "final_estimate": 5000.0 * (1 + tips_error),
                        "relative_error": tips_error,
                        "within_tolerance": None,
                    },
                    {"name": "census.population@2024", "target": 1.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    diagnostics = (folder / "calibration_diagnostics.json").read_bytes()
    _record_diagnostics(folder, hashlib.sha256(diagnostics).hexdigest())
    return folder


def _record_diagnostics(folder: Path, digest: str | None, **outcome: object) -> None:
    path = folder / "release_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["artifacts"]["calibration_diagnostics"]["sha256"] = digest
    if outcome:
        manifest["calibration_diagnostics"] = outcome
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def folder(tmp_path) -> Path:
    return _write_folder(tmp_path / "build")


@pytest.fixture
def feed(tmp_path) -> tuple[Path, str]:
    path = tmp_path / "consumer_facts.jsonl"
    return path, _write_feed(path)


def _report(review, folder, feed, **options):
    path, sha256 = feed
    return review.build_report(folder, feed=path, feed_sha256=sha256, **options)


def test_the_limitations_are_the_release_tools_own(review) -> None:
    release = load_tool_module()

    assert review.LIMITATIONS == release.BUILD_O_LINEAGE_LIMITATIONS
    assert tuple(review.TESTS) == review.LIMITATIONS


def test_the_report_names_the_donor_as_the_manifests_do(review, folder, feed) -> None:
    report = _report(review, folder, feed)

    assert report["donor"]["release"] == _RELEASE
    assert report["donor"]["build"] == _BUILD
    assert report["donor"]["code_commit"] == "0" * 40
    assert (
        report["donor"]["h5"]["sha256"]
        == hashlib.sha256((folder / _H5).read_bytes()).hexdigest()
    )
    assert report["rows"] == {
        "households": 4,
        "people": 8,
        "tax_units": 6,
        "household_weight_total": 100.0,
    }
    assert report["rulings"] is None and report["register_entry"] is None


def test_the_aged_ssi_band_comes_from_the_delivery_gate(review, folder, feed) -> None:
    ssi = _report(review, folder, feed)["limitations"][_SSI]

    assert ssi["available"] is True
    assert ssi["recipients_aged_65_and_over"] == 900.0
    assert ssi["ssa_count"] == 1000.0
    assert ssi["relative_difference"] == pytest.approx(-0.1)
    assert ssi["band_is"] == "fenced"
    assert ssi["source"].startswith("release_manifest.json")


def test_miscellaneous_income_is_netted_within_each_tax_unit(
    review, folder, feed
) -> None:
    misc = _report(review, folder, feed)["limitations"][_MISC]

    # Tax unit 11 nets -30 at weight 10 and tax unit 31 nets -10 at weight 30.
    assert misc["weighted_tax_units_with_a_net_loss"] == 40.0
    assert misc["tax_unit_records_with_a_net_loss"] == 2
    assert misc["weighted_tax_units_with_net_income"] == 60.0
    assert misc["weighted_loss_total"] == -600.0
    assert misc["weighted_income_total"] == 1000.0
    assert misc["weighted_net_total"] == 400.0
    # The feed's latest Table 1.4 year, its all-returns row and its count.
    assert misc["soi_tax_year"] == 2023
    assert misc["soi_loss_returns"] == 8.0
    assert misc["times_soi_loss_returns"] == 5.0


def test_an_earlier_soi_tax_year_can_be_asked_for(review, folder, feed) -> None:
    misc = _report(review, folder, feed, soi_tax_year=2022)["limitations"][_MISC]

    assert (misc["soi_tax_year"], misc["soi_loss_returns"]) == (2022, 5.0)
    assert misc["times_soi_loss_returns"] == 8.0

    with pytest.raises(review.LineageReviewError, match="tax year 2019"):
        _report(review, folder, feed, soi_tax_year=2019)


def test_tip_carriers_are_tax_units_and_the_amount_target_is_read(
    review, folder, feed
) -> None:
    tips = _report(review, folder, feed)["limitations"][_TIPS]

    assert tips["weighted_tax_units_with_tips"] == 100.0
    assert tips["tax_unit_records_with_tips"] == 3
    assert tips["weighted_tip_income_total"] == 5000.0
    assert (tips["soi_tax_year"], tips["soi_tip_returns"]) == (2020, 400.0)
    assert tips["relative_difference"] == pytest.approx(-0.75)
    assert [target["name"] for target in tips["calibration_targets"]] == [
        "irs_soi.ty2020.form_w2_social_security_tips."
        "box_7_social_security_tips.amount@2024"
    ]
    assert tips["amount_target"]["target"] == 5000.0


def test_the_default_dataset_record_says_dense_or_sparse(
    review, tmp_path, feed
) -> None:
    dense = _report(review, _write_folder(tmp_path / "dense"), feed)
    sparse = _report(review, _write_folder(tmp_path / "sparse", sparse=True), feed)

    assert dense["limitations"][_SPARSE] == {
        "available": True,
        "source": "release_manifest.json",
        "sparse": False,
        "method": "dense_no_l0",
        "candidate_households": 4,
        "exported_households": 4,
        "h5_households": 4,
    }
    assert sparse["limitations"][_SPARSE]["sparse"] is True
    assert sparse["limitations"][_SPARSE]["exported_households"] == 3


def test_social_security_is_measured_build_wide_and_by_support_role(
    review, folder, feed
) -> None:
    security = _report(review, folder, feed)["limitations"][_SOCIAL_SECURITY]

    # Aged 65 and over: A (10), C (20), E (30) and G (40, aged exactly 65).
    whole = security["build_wide"]
    assert whole["weighted_people_aged_65_and_over"] == 100.0
    assert whole["share_aged_65_and_over_with_modelled_receipt"] == pytest.approx(0.8)
    assert whole["share_aged_65_and_over_with_cps_reported_receipt"] == pytest.approx(
        0.7
    )
    assert whole["cps_reporters"] == {"records": 4, "weighted": 110.0}
    assert whole["erased_reporters"] == {"records": 1, "weighted": 20.0}

    assert security["support_roles_marked"] is True
    native = security["by_support_role"]["asec"]
    copies = security["by_support_role"]["puf_tax_detail"]
    assert native["person_records"] == 4 and copies["person_records"] == 4
    assert native["share_aged_65_and_over_with_modelled_receipt"] == 1.0
    assert native["erased_reporters"]["records"] == 0
    assert copies["share_aged_65_and_over_with_modelled_receipt"] == pytest.approx(0.6)
    assert copies["share_aged_65_and_over_with_cps_reported_receipt"] == pytest.approx(
        0.4
    )
    assert copies["erased_reporters"] == {"records": 1, "weighted": 20.0}
    # Support clone 1 only: household 2.
    primary = security["primary_puf_copies"]
    assert primary["person_records"] == 2
    assert primary["weighted_people_aged_65_and_over"] == 20.0
    assert primary["erased_reporters"]["records"] == 1


def test_an_h5_without_support_roles_is_measured_build_wide_only(
    review, tmp_path, feed
) -> None:
    folder = _write_folder(tmp_path / "plain", people=_people(support=False))
    security = _report(review, folder, feed)["limitations"][_SOCIAL_SECURITY]

    assert security["support_roles_marked"] is False
    assert "no support-role columns" in security["support_roles_note"]
    assert "by_support_role" not in security
    assert security["build_wide"]["erased_reporters"]["records"] == 1


def test_inconsistent_support_roles_are_not_read(review, tmp_path, feed) -> None:
    people = _people()
    people["person_support_channel"] = "asec"
    folder = _write_folder(tmp_path / "mixed", people=people)
    security = _report(review, folder, feed)["limitations"][_SOCIAL_SECURITY]

    assert security["support_roles_marked"] is False
    assert "incomplete or inconsistent" in security["support_roles_note"]
    assert "by_support_role" not in security


def test_a_fixed_format_h5_is_read_whole(review, tmp_path, feed) -> None:
    table = _report(review, _write_folder(tmp_path / "table"), feed)
    fixed = _report(
        review, _write_folder(tmp_path / "fixed", table_format="fixed"), feed
    )

    assert fixed["limitations"] == table["limitations"]


def test_without_a_feed_the_donor_figures_stand_without_soi_counts(
    review, folder
) -> None:
    report = review.build_report(folder)

    assert report["feed"] is None
    misc = report["limitations"][_MISC]
    assert misc["weighted_tax_units_with_a_net_loss"] == 40.0
    assert "soi_loss_returns" not in misc
    assert "soi_tip_returns" not in report["limitations"][_TIPS]
    assert "SOI's two counts are not read" in review.render(report)

    with pytest.raises(review.LineageReviewError, match="Pass --feed"):
        review.build_report(folder, holds=[_MISC])


def test_the_entry_holds_only_the_limitations_ruled_to_hold(
    review, folder, feed
) -> None:
    # Given out of order: the entry keeps the register's order.
    report = _report(review, folder, feed, holds=[_TIPS, _MISC])

    rulings = report["rulings"]
    assert rulings["holds"] == [_MISC, _TIPS]
    assert rulings["add_to_donors_without_social_security_erasure"] is True
    entry = eval(  # noqa: S307 - the tool's own output, bound to one name
        "{" + report["register_entry"] + "}", {"MappingProxyType": MappingProxyType}
    )
    assert list(entry) == [_BUILD]
    assert dict(entry[_BUILD]) == rulings["draft_reasons"]
    assert list(entry[_BUILD]) == [_MISC, _TIPS]
    assert all(len(line) <= 88 for line in report["register_entry"].splitlines())
    text = review.render(report)
    assert report["register_entry"] in text
    assert f'Add "{_BUILD}" to DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE' in text
    # The register asks for the per-record check's pass before a build goes in
    # (microcosm#2111), so the line names it, and the tool is in the checkout.
    assert "once tools/check_us_donor_social_security.py has passed" in text
    assert (
        _TEST_PATHS.repository / "tools" / "check_us_donor_social_security.py"
    ).is_file()


def test_the_printed_entry_is_the_registers_own_source(review) -> None:
    """A pasted entry needs no reformatting: printed for a reviewed donor's
    own reasons, it is that donor's entry in the release tool, line for line."""

    release = load_tool_module()
    tool = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    source = tool.read_text()
    assert release.REVIEWED_DONOR_LINEAGES
    for build, reasons in release.REVIEWED_DONOR_LINEAGES.items():
        entry = review.register_entry_source(build, dict(reasons))
        assert entry in source
        assert entry.startswith(f'        "{build}": MappingProxyType(')


def test_a_donor_with_no_limitation_held_gets_an_empty_entry(
    review, folder, feed
) -> None:
    report = _report(review, folder, feed, holds=["none"])

    assert report["rulings"]["holds"] == []
    assert report["register_entry"].strip() == (f'"{_BUILD}": MappingProxyType({{}}),')


def test_a_held_erasure_keeps_the_donor_out_of_the_erasure_free_set(
    review, folder, feed
) -> None:
    report = _report(review, folder, feed, holds=[_SOCIAL_SECURITY])

    assert report["rulings"]["add_to_donors_without_social_security_erasure"] is False
    reason = report["rulings"]["draft_reasons"][_SOCIAL_SECURITY]
    assert "1 of its 1 PUF-support CPS reporters" in reason
    assert "Leave the build out of DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE" in (
        review.render(report)
    )


def test_the_two_held_drafts_keep_the_first_reviewed_donors_wording(review) -> None:
    figures = {
        _SSI: {"available": False},
        _MISC: {
            "weighted_tax_units_with_a_net_loss": 2_504_000.0,
            "times_soi_loss_returns": 5.008,
            "soi_loss_returns": 500_000.0,
            "soi_tax_year": 2031,
            "weighted_net_total": -3_214_000_000.0,
        },
        _TIPS: {
            "weighted_tax_units_with_tips": 1_250_000.0,
            "soi_tip_returns": 5_000_000.0,
            "relative_difference": -0.75,
            "amount_target": {
                "target": 20_000_000_000.0,
                "final_estimate": 20_400_000_000.0,
                "relative_error": 0.02,
            },
        },
        _SPARSE: {"available": False},
        _SOCIAL_SECURITY: {
            "build_wide": {
                "erased_reporters": {"records": 0},
                "cps_reporters": {"records": 10},
                "share_aged_65_and_over_with_modelled_receipt": 0.8,
                "share_aged_65_and_over_with_cps_reported_receipt": 0.7,
            }
        },
    }

    drafts = review.draft_reasons(figures)

    assert drafts[_MISC] == (
        "The donor's miscellaneous_income loss side remains distorted "
        "(microcosm#393, open): 2.50M weighted tax units carry a net loss, 5.0 "
        "times SOI's 500,000 TY2031 loss returns before aging, and the column "
        "nets -$3.21B. The QRF transfer replicates the donor distribution onto "
        "the ACS spine."
    )
    assert drafts[_TIPS] == (
        "The donor under-carries tip-return counts: 1.25M weighted tax units "
        "carry tips against SOI's 5.00M Form W-2 Box 7 returns (-75.0%), while "
        "the tips amount is calibrated ($20.40B against $20.00B). Donor rows "
        "keep their tips, but pooling and calibration change their weights. ACS "
        "tips come from the SIPP in a step of their own (microcosm#1720), so "
        "this count doesn't describe the whole file."
    )
    assert drafts[_SSI] is None and drafts[_SPARSE] is None
    # Without support roles the erasure draft speaks of the whole build.
    assert "0 of its 10 CPS reporters" in drafts[_SOCIAL_SECURITY]


def test_a_tips_amount_outside_the_diagnostics_band_is_not_called_calibrated(
    review, tmp_path, feed
) -> None:
    folder = _write_folder(tmp_path / "missed", tips_error=0.25)
    report = _report(review, folder, feed, holds=[_TIPS])

    reason = report["rulings"]["draft_reasons"][_TIPS]
    assert "the tips amount misses its target ($0.00B against $0.00B)" in reason
    assert "is calibrated" not in reason


def test_the_h5_must_be_the_one_the_manifests_record(review, folder, feed) -> None:
    with (folder / _H5).open("ab") as handle:
        handle.write(b"\0")

    with pytest.raises(review.LineageReviewError, match="the manifests record"):
        _report(review, folder, feed)


def test_manifests_that_disagree_on_the_build_are_refused(review, folder, feed) -> None:
    path = folder / "build_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["build"] = "populace-us-2024-another-build"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(review.LineageReviewError, match="disagree on the build ID"):
        _report(review, folder, feed)


def test_another_builds_diagnostics_are_refused(review, tmp_path, feed) -> None:
    ours = _write_folder(tmp_path / "ours")
    theirs = _write_folder(tmp_path / "theirs", tips_error=0.25)
    name = "calibration_diagnostics.json"
    own, other = (ours / name).read_bytes(), (theirs / name).read_bytes()
    digest = hashlib.sha256(own).hexdigest()
    found = _report(review, ours, feed)["donor"]["diagnostics"]
    assert found == {"sha256": digest, "recorded_by_the_release_manifest": True}

    (ours / name).write_bytes(other)
    with pytest.raises(review.LineageReviewError, match=f"records {digest}"):
        _report(review, ours, feed)
    # A manifest that says nothing about the file doesn't vouch for it.
    (ours / name).write_bytes(own)
    _record_diagnostics(ours, None)
    with pytest.raises(review.LineageReviewError, match="records None"):
        _report(review, ours, feed)
    # The manifest's two records must agree, and both must say the file is good.
    _record_diagnostics(ours, digest, status="available", sha256=digest)
    assert _report(review, ours, feed)["donor"]["diagnostics"] == found
    _record_diagnostics(ours, digest, status="failed")
    with pytest.raises(review.LineageReviewError, match="the status 'failed'"):
        _report(review, ours, feed)
    _record_diagnostics(ours, digest, status="available", sha256="f" * 64)
    with pytest.raises(review.LineageReviewError, match="records ffff"):
        _report(review, ours, feed)
    # An empty release manifest isn't a missing one.
    (ours / "release_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(review.LineageReviewError, match="records None"):
        _report(review, ours, feed)


def test_one_manifest_is_enough(review, folder, feed) -> None:
    both = _report(review, folder, feed)["limitations"]
    (folder / "release_manifest.json").unlink()

    report = _report(review, folder, feed)

    diagnostics = report["donor"]["diagnostics"]
    assert diagnostics["recorded_by_the_release_manifest"] is False
    assert report["donor"]["build"] == _BUILD
    assert report["limitations"][_SSI]["source"].startswith("build_manifest.json")
    assert report["limitations"][_SPARSE]["source"] == "build_manifest.json"
    assert report["limitations"][_MISC] == both[_MISC]


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        (("release_manifest.json", "build_manifest.json"), "holds neither"),
        (("calibration_diagnostics.json",), "has no calibration_diagnostics.json"),
        ((_H5,), f"has no {_H5}"),
    ],
)
def test_an_incomplete_folder_is_refused(
    review, folder, feed, missing, message
) -> None:
    for name in missing:
        (folder / name).unlink()

    with pytest.raises(review.LineageReviewError, match=message):
        _report(review, folder, feed)


def _certified_layout(folder: Path, root: Path) -> tuple[Path, Path]:
    """A certified build not yet published: its manifests in
    ``releases/<release>/`` and its H5 in ``artifacts/``, as the national
    build's certification leaves them before the publish command runs."""

    release_dir = root / "releases" / _RELEASE
    release_dir.parent.mkdir(parents=True)
    folder.rename(release_dir)
    artifacts = root / "artifacts"
    artifacts.mkdir()
    h5 = (release_dir / _H5).rename(artifacts / _H5)
    return release_dir, h5


def test_an_h5_in_the_artifact_root_is_read_where_h5_names_it(
    review, folder, feed, tmp_path, capsys
) -> None:
    beside = _report(review, folder, feed)
    release_dir, h5 = _certified_layout(folder, tmp_path / "release-out" / _BUILD)

    with pytest.raises(review.LineageReviewError, match="which --h5 names"):
        _report(review, release_dir, feed)

    report = _report(review, release_dir, feed, h5=h5)
    assert report["donor"]["h5"]["path"] == str(h5)
    assert report["donor"]["h5"]["sha256"] == beside["donor"]["h5"]["sha256"]
    assert report["limitations"] == beside["limitations"]

    path, sha256 = feed
    status = review.main(
        [
            "--release-dir",
            str(release_dir),
            "--h5",
            str(h5),
            "--feed",
            str(path),
            "--feed-sha256",
            sha256,
        ]
    )
    assert status == 0
    assert "REVIEWED_DONOR_LINEAGES entry" not in capsys.readouterr().out


def test_an_h5_named_by_h5_must_be_the_one_the_manifests_record(
    review, folder, feed, tmp_path
) -> None:
    release_dir, h5 = _certified_layout(folder, tmp_path / "release-out" / _BUILD)
    other = tmp_path / "base_populace_us_2024_puf_support.h5"
    other.write_bytes(h5.read_bytes() + b"\0")

    with pytest.raises(review.LineageReviewError, match="the manifests record"):
        _report(review, release_dir, feed, h5=other)
    with pytest.raises(review.LineageReviewError, match="is not a file"):
        _report(review, release_dir, feed, h5=tmp_path / "nowhere.h5")


def test_a_missing_person_column_is_named(review, tmp_path, feed) -> None:
    folder = _write_folder(
        tmp_path / "short", people=_people().drop(columns=["tip_income"])
    )

    with pytest.raises(review.LineageReviewError, match="tip_income"):
        _report(review, folder, feed)


def test_a_tax_unit_across_two_households_is_refused(review, tmp_path, feed) -> None:
    people = _people()
    people["person_tax_unit_id"] = 11
    folder = _write_folder(tmp_path / "wide", people=people)

    with pytest.raises(review.LineageReviewError, match="more than one household"):
        _report(review, folder, feed)


def test_the_feed_must_be_the_pinned_one_or_the_digest_given(
    review, folder, feed
) -> None:
    path, sha256 = feed

    with pytest.raises(review.LineageReviewError, match="--feed-sha256"):
        review.build_report(folder, feed=path)

    report = review.build_report(folder, feed=path, feed_sha256=sha256)
    assert report["feed"]["sha256"] == sha256
    assert report["feed"]["is_the_pinned_feed"] is False
    assert "not the checkout's pin" in review.render(report)


def test_a_feed_without_the_soi_rows_is_refused(review, folder, tmp_path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text(
        _feed_row("census.pep.population", "population", "all", 7) + "\n",
        encoding="utf-8",
    )
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(review.LineageReviewError, match="no row for SOI Table 1.4"):
        review.build_report(folder, feed=path, feed_sha256=sha256)


@pytest.mark.parametrize(
    ("holds", "message"),
    [
        (["not_a_limitation"], "names no inherited limitation"),
        (["none", _MISC], "cannot be combined"),
    ],
)
def test_a_ruling_must_name_an_inherited_limitation(
    review, folder, feed, holds, message
) -> None:
    with pytest.raises(review.LineageReviewError, match=message):
        _report(review, folder, feed, holds=holds)


def test_the_command_prints_the_review_and_writes_the_report(
    review, folder, feed, tmp_path, capsys
) -> None:
    path, sha256 = feed
    out = tmp_path / "review.json"

    status = review.main(
        [
            "--release-dir",
            str(folder),
            "--feed",
            str(path),
            "--feed-sha256",
            sha256,
            "--holds",
            _MISC,
            "--out",
            str(out),
        ]
    )

    assert status == 0
    printed = capsys.readouterr().out
    for number, limitation in enumerate(review.LIMITATIONS, start=1):
        assert f"{number}. {limitation}" in printed
    assert "40 weighted tax units carry a net loss (2 tax-unit records)" in printed
    assert "REVIEWED_DONOR_LINEAGES entry" in printed
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["schema_version"] == review.SCHEMA_VERSION
    assert written["rulings"]["holds"] == [_MISC]
    assert written["limitations"][_MISC]["weighted_net_total"] == 400.0


def test_the_command_exits_two_on_a_refusal(review, tmp_path, capsys) -> None:
    status = review.main(["--release-dir", str(tmp_path / "nowhere")])

    assert status == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Refused: ")
