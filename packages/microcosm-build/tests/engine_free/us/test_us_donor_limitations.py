"""The local-area build measures its donor's five inherited limitations
(tracker task 3.1 · 8).

``microcosm.build.us_runtime.donor_limitations`` reads the national donor a
staging run names, measures the five limitations a person used to rule on by
hand in the tool's list of reviewed donors, and grades each against a
threshold of ``us/checks.json``. These tests use the figures the two reviews
recorded, and a synthetic donor build folder, H5 and feed, so no country
engine is imported.
"""

from __future__ import annotations

import hashlib
import importlib.util

import pandas as pd
import pytest

from test_support.microcosm_build.us_donor_build import (
    DONOR_REVIEWS,
    donor_people,
    grade_donor_entry,
    write_donor_build,
    write_soi_feed,
)

requires_pytables = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="requires pytables (the build environment)",
)

_SSI = "ssi_aged_band_collapse_inherited"
_MISC = "miscellaneous_income_loss_side_donor_defect"
_TIPS = "tips_return_count_carrier_deficit_inherited"
_SPARSE = "donor_sparse_selection_training_set"
_SOCIAL_SECURITY = "social_security_cps_reporters_erased_inherited"


def _module():
    from microcosm.build.us_runtime import donor_limitations

    return donor_limitations


def test_the_five_limitations_are_five_diagnostic_entries_of_the_local_part() -> None:
    from microcosm.build.us_runtime.battery_bindings import us_part_manifest

    module = _module()
    entries = {entry.id: entry for entry in us_part_manifest("local").gates}

    assert tuple(module.DONOR_LIMITATION_ENTRIES) == (
        _SSI,
        _MISC,
        _TIPS,
        _SPARSE,
        _SOCIAL_SECURITY,
    )
    for entry_id in module.DONOR_LIMITATION_ENTRIES.values():
        entry = entries[entry_id]
        assert entry.criticality == "diagnostic", entry_id
        assert entry.phase == "local." + entry_id.removeprefix("us_local_")


@pytest.mark.parametrize("review", ["27_november", "16_december"])
def test_the_thresholds_reproduce_the_reviews(review) -> None:
    """Both reviews kept the miscellaneous-income loss side and the
    tip-return count and dropped the aged SSI band, the sparse selection and
    the Social Security erasure: a limitation holds exactly when its check
    fails."""

    module = _module()
    figures = DONOR_REVIEWS[review]
    holds = {
        limitation: not grade_donor_entry(entry_id, figures).passed
        for limitation, entry_id in module.DONOR_LIMITATION_ENTRIES.items()
    }

    assert holds == {
        _SSI: False,
        _MISC: True,
        _TIPS: True,
        _SPARSE: False,
        _SOCIAL_SECURITY: False,
    }


def _edge_cases() -> dict[str, tuple[str, dict, dict]]:
    """Per check: its entry, then figures just inside and just outside its
    threshold. The thresholds are us/checks.json's: 5% below SSA's count,
    1.25 times SOI's loss returns, 25% below SOI's tip returns, a sparse
    selection, the per-record check's pass, and 77.9% of people aged 65 and
    over receiving Social Security."""

    roles_marked = {"build_wide": {}, "support_roles_marked": True}

    def unmarked(share: float) -> dict:
        return {
            "build_wide": {"share_aged_65_and_over_with_modelled_receipt": share},
            "support_roles_marked": False,
        }

    return {
        "aged_ssi": (
            "us_local_donor_aged_ssi",
            {"recipients_aged_65_and_over": 950.0, "ssa_count": 1000.0},
            {"recipients_aged_65_and_over": 949.9, "ssa_count": 1000.0},
        ),
        "miscellaneous_loss": (
            "us_local_donor_miscellaneous_loss",
            {"weighted_tax_units_with_a_net_loss": 1250.0, "soi_loss_returns": 1000.0},
            {"weighted_tax_units_with_a_net_loss": 1250.1, "soi_loss_returns": 1000.0},
        ),
        "tip_returns": (
            "us_local_donor_tip_returns",
            {"weighted_tax_units_with_tips": 750.0, "soi_tip_returns": 1000.0},
            {"weighted_tax_units_with_tips": 749.9, "soi_tip_returns": 1000.0},
        ),
        "sparse_selection": (
            "us_local_donor_sparse_selection",
            {"sparse": False},
            {"sparse": True},
        ),
        "social_security_marked": (
            "us_local_donor_social_security",
            {**roles_marked, "erasure_check": {"status": "pass"}},
            {**roles_marked, "erasure_check": {"status": "inconclusive"}},
        ),
        "social_security_unmarked": (
            "us_local_donor_social_security",
            unmarked(0.779),
            unmarked(0.7789),
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "aged_ssi",
        "miscellaneous_loss",
        "tip_returns",
        "sparse_selection",
        "social_security_marked",
        "social_security_unmarked",
    ],
)
def test_each_check_decides_at_its_threshold(case) -> None:
    """Each check passes exactly up to its threshold, and records the figures
    it read, the threshold it applied and the value it compared."""

    entry_id, inside, outside = _edge_cases()[case]
    evidence = _module().DONOR_LIMITATION_EVIDENCE[entry_id]

    passing = grade_donor_entry(entry_id, {evidence: inside})
    failing = grade_donor_entry(entry_id, {evidence: outside})

    assert passing.passed is True, passing.failures
    assert failing.passed is False
    assert failing.failures
    for verdict, figures in ((passing, inside), (failing, outside)):
        assert verdict.details["figures"] == figures
        assert verdict.details["threshold"]
        assert "compared" in verdict.details
    if case == "social_security_marked":
        erased = {**inside, "erasure_check": {"status": "fail"}}
        assert grade_donor_entry(entry_id, {evidence: erased}).passed is False


@requires_pytables
@pytest.mark.parametrize("record", ["h5", "manifest"])
def test_a_donor_whose_bytes_differ_from_its_record_is_refused(
    tmp_path, record
) -> None:
    """An H5 whose bytes are not the staging's digest, and a release manifest
    whose microdata digest is not that digest, are refused, as R1 refuses
    them."""

    module = _module()
    if record == "h5":
        base = write_donor_build(tmp_path / "build")
        with pd.HDFStore(base["path"], mode="a") as store:
            store.put("extra", pd.DataFrame({"value": [1.0]}), format="table")
        match = "sha256"
    else:
        base = write_donor_build(tmp_path / "build", manifest_sha256="0" * 64)
        match = "microdata"

    with pytest.raises(module.DonorReadError, match=match):
        module.read_donor_build(base, consumer="test")


@requires_pytables
def test_what_the_donor_does_not_record_is_not_measured(tmp_path) -> None:
    """A manifest without the SSI delivery gate or the default dataset, an H5
    without tip_income and a feed without the tip-return count leave those
    measures out; the miscellaneous-income and Social Security figures are
    measured from the H5. A staging with no donor release measures nothing
    from a manifest."""

    module = _module()
    base = write_donor_build(
        tmp_path / "build",
        people=donor_people(tips=False),
        delivery_gate=False,
        default_dataset=False,
    )
    feed = write_soi_feed(tmp_path / "consumer_facts.jsonl", tips=False)

    soi = module.soi_reference_counts(feed)
    measured = module.donor_limitation_figures(
        module.read_donor_build(base, consumer="test"), soi
    )

    assert set(measured.figures) == {
        "donor_miscellaneous_loss",
        "donor_social_security",
    }
    assert set(measured.unmeasured) == {
        "donor_aged_ssi_band",
        "donor_tip_returns",
        "donor_dataset_selection",
    }
    misc = measured.figures["donor_miscellaneous_loss"]
    # Tax unit 11 nets -30 at weight 10 and tax unit 31 nets -10 at weight 30.
    assert misc["weighted_tax_units_with_a_net_loss"] == 40.0
    assert misc["weighted_net_total"] == 400.0
    # The feed's latest Table 1.4 year, its all-returns row, and the feed.
    assert (misc["soi_tax_year"], misc["soi_loss_returns"]) == (2023, 8.0)
    assert misc["times_soi_loss_returns"] == 5.0
    assert misc["feed_sha256"] == hashlib.sha256(feed.read_bytes()).hexdigest()
    security = measured.figures["donor_social_security"]
    assert security["support_roles_marked"] is True
    assert security["erasure_check"]["status"] == "pass"

    unrecorded = module.donor_limitation_figures(
        module.read_donor_build(
            {"path": base["path"], "sha256": base["sha256"], "donor_release": None},
            consumer="test",
        ),
        soi,
    )
    assert "donor_aged_ssi_band" in unrecorded.unmeasured
    assert "donor_dataset_selection" in unrecorded.unmeasured
    assert "donor_miscellaneous_loss" in unrecorded.figures
