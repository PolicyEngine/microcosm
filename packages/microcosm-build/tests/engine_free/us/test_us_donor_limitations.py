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
from pathlib import Path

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
    selection, the per-record check's pass, and, without role marks, 77.9%
    of people aged 65 and over receiving Social Security with no CPS reporter
    erased."""

    roles_marked = {"build_wide": {}, "support_roles_marked": True}

    def unmarked(share: float, erased: int = 0) -> dict:
        return {
            "build_wide": {
                "share_aged_65_and_over_with_modelled_receipt": share,
                "erased_reporters": {"records": erased},
            },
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
        "social_security_unmarked_erased": (
            "us_local_donor_social_security",
            unmarked(0.80),
            unmarked(0.80, erased=1),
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
        "social_security_unmarked_erased",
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


@pytest.mark.parametrize(
    "entry_id",
    [
        "us_local_donor_aged_ssi",
        "us_local_donor_miscellaneous_loss",
        "us_local_donor_tip_returns",
        "us_local_donor_sparse_selection",
        "us_local_donor_social_security",
    ],
)
def test_a_figure_not_measured_is_absent_evidence_that_says_why(entry_id) -> None:
    """Materialize hands a stage whose figures were not measured the reason
    they were not; its check records ``evidence_absent`` with that reason, so
    the register can say why (review round 1, bug 1)."""

    from microcosm.build.gate_battery import EvidenceAbsent

    evidence = _module().DONOR_LIMITATION_EVIDENCE[entry_id]
    why = "The donor H5 microcosm_us_2024.h5 is not on this machine."

    with pytest.raises(EvidenceAbsent) as absent:
        grade_donor_entry(entry_id, {evidence: {"not_measured": why}})

    assert absent.value.reason == f"not measured: {why}"


@requires_pytables
def test_each_figure_materialize_hands_its_stage_is_measured_or_says_why(
    tmp_path,
) -> None:
    module = _module()
    base = write_donor_build(tmp_path / "build", delivery_gate=False)
    soi = module.soi_reference_counts(write_soi_feed(tmp_path / "consumer_facts.jsonl"))
    measured = module.donor_limitation_figures(
        module.read_donor_build(base, consumer="test"), soi
    )

    artifacts = measured.artifacts()

    assert set(artifacts) == set(module.DONOR_LIMITATION_EVIDENCE.values())
    assert artifacts["donor_aged_ssi_band"] == {
        "not_measured": (
            "No donor manifest records a 65_plus band under ssi_take_up_delivery."
        )
    }
    assert (
        artifacts["donor_miscellaneous_loss"]
        == (measured.figures["donor_miscellaneous_loss"])
    )


@requires_pytables
def test_invalid_support_role_marks_leave_the_decision_to_the_per_record_check(
    tmp_path,
) -> None:
    """An H5 that marks support roles it cannot resolve (here a spine-record ID
    without the source ID an assembled table needs) is not graded by the
    build-wide share: the per-record check cannot run, and the Social Security
    limitation stays (review round 1, bug 2)."""

    module = _module()
    people = donor_people().assign(person_spine_source_id=range(8))
    base = write_donor_build(tmp_path / "build", people=people)
    soi = module.soi_reference_counts(write_soi_feed(tmp_path / "consumer_facts.jsonl"))
    figures = module.donor_limitation_figures(
        module.read_donor_build(base, consumer="test"), soi
    ).figures["donor_social_security"]

    # Every weighted person aged 65 and over receives it, above the floor.
    assert figures["build_wide"]["share_aged_65_and_over_with_modelled_receipt"] == 1.0
    assert figures["support_roles_marked"] is True
    assert figures["erasure_check"]["status"] == "error"
    assert "support-role" in figures["erasure_check"]["why"]
    assert (
        grade_donor_entry(
            "us_local_donor_social_security", {"donor_social_security": figures}
        ).passed
        is False
    )


@requires_pytables
def test_a_figure_whose_values_cannot_be_used_is_not_measured(tmp_path) -> None:
    """A missing tip_income value, or a manifest band without its target,
    leaves that one figure unmeasured, with why; it does not stop materialize
    (review round 1, bug 5)."""

    import json

    module = _module()
    people = donor_people()
    people.loc[2, "tip_income"] = float("nan")
    base = write_donor_build(tmp_path / "build", people=people)
    manifest_path = base["donor_release"]["manifest_path"]
    manifest = json.loads(open(manifest_path, encoding="utf-8").read())
    for band in manifest["ssi_take_up_delivery"]["details"]["enforced_bands"]:
        del band["target"]
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle)
    base["donor_release"]["sha256"] = base["sha256"]
    soi = module.soi_reference_counts(write_soi_feed(tmp_path / "consumer_facts.jsonl"))

    measured = module.donor_limitation_figures(
        module.read_donor_build(base, consumer="test"), soi
    )

    assert "tip_income" in measured.unmeasured["donor_tip_returns"]
    assert "65_plus" in measured.unmeasured["donor_aged_ssi_band"]
    assert {
        "donor_miscellaneous_loss",
        "donor_dataset_selection",
        "donor_social_security",
    } <= set(measured.figures)


@requires_pytables
def test_a_fixed_format_donor_storing_build_names_gives_the_same_figures(
    tmp_path,
) -> None:
    """Release files store their tables in either pandas format, and a donor
    written before the rename stores the four Social Security amounts under
    their build names: both read as the table-format donor does."""

    from test_support.microcosm_build.us_donor_build import donor_households

    module = _module()
    table_base = write_donor_build(tmp_path / "table")
    fixed_base = write_donor_build(tmp_path / "fixed")
    people = donor_people().rename(columns=lambda name: name.removesuffix("_reported"))
    fixed_h5 = fixed_base["path"]
    with pd.HDFStore(fixed_h5, mode="w") as store:
        store.put("household", donor_households(), format="fixed")
        store.put("person", people, format="fixed")
    fixed_base = {**fixed_base, "path": fixed_h5, "donor_release": None}
    fixed_base["sha256"] = hashlib.sha256(open(fixed_h5, "rb").read()).hexdigest()
    table_base = {**table_base, "donor_release": None}
    soi = module.soi_reference_counts(write_soi_feed(tmp_path / "consumer_facts.jsonl"))

    def figures(base):
        return dict(
            module.donor_limitation_figures(
                module.read_donor_build(base, consumer="test"), soi
            ).figures
        )

    assert figures(fixed_base) == figures(table_base)
    assert set(figures(fixed_base)) == {
        "donor_miscellaneous_loss",
        "donor_tip_returns",
        "donor_social_security",
    }


def _failed(entry_id: str, *, figures=None, failures=("a failure",)):
    from microcosm.build.gate_battery import GateOutcome, GateStatus
    from microcosm.build.gates import GateResult
    from microcosm.build.us_runtime.battery_bindings import us_part_manifest

    (entry,) = (
        entry for entry in us_part_manifest("local").gates if entry.id == entry_id
    )
    details = (
        {"evaluation_error": {"type": "ValueError"}}
        if figures is None
        else {"figures": figures}
    )
    return GateOutcome(
        entry=entry,
        status=GateStatus.FAILED,
        result=GateResult(
            name=entry.gate, passed=False, failures=failures, details=details
        ),
    )


def test_a_check_that_could_not_be_evaluated_keeps_its_limitation() -> None:
    """A check that raised fails with no figures; finalize keeps the
    limitation with the failure, and a figure the reason formats that is
    missing does not stop it (review round 1, bug 3)."""

    module = _module()
    error = "Gate evaluation failed closed with ValueError: no number"
    unevaluated = module.donor_limitation_reason(
        _SSI, _failed("us_local_donor_aged_ssi", failures=(error,))
    )
    misc = dict(DONOR_REVIEWS["16_december"]["donor_miscellaneous_loss"])
    misc.update(soi_loss_returns=0.0, times_soi_loss_returns=None)
    tips = dict(DONOR_REVIEWS["16_december"]["donor_tip_returns"])
    tips["amount_target"] = {"name": "tips.amount", "target": None}

    assert "could not be evaluated" in unevaluated
    assert error in unevaluated
    for limitation, entry_id, figures in (
        (_MISC, "us_local_donor_miscellaneous_loss", misc),
        (_TIPS, "us_local_donor_tip_returns", tips),
    ):
        reason = module.donor_limitation_reason(
            limitation, _failed(entry_id, figures=figures)
        )
        assert isinstance(reason, str) and reason, limitation


@pytest.mark.parametrize("status", ["inconclusive", "error"])
def test_an_undecided_per_record_check_is_not_reported_as_an_erasure(status) -> None:
    """When the per-record check cannot decide, the Social Security
    limitation stays, and its reason says the check could not decide, with
    the check's own explanation; it does not say the donor carries the
    erasure (review round 1, bug 4)."""

    module = _module()
    figures = dict(DONOR_REVIEWS["16_december"]["donor_social_security"])
    figures["erasure_check"] = {"status": status, "why": "No primary PUF copy."}

    reason = module.donor_limitation_reason(
        _SOCIAL_SECURITY,
        _failed("us_local_donor_social_security", figures=figures),
    )

    assert "carries the microcosm#1178 erasure" not in reason
    assert "could not decide" in reason
    assert repr(status) in reason
    if status == "error":
        assert "(No primary PUF copy)." in reason


def test_a_failed_per_record_check_names_what_it_found() -> None:
    """The per-record check fails on erased reporters in either role and on
    short primary PUF copies; the reason gives those counts, not the
    PUF-support erased count alone, which can be 0 (review round 2, bug 1)."""

    module = _module()
    figures = dict(DONOR_REVIEWS["16_december"]["donor_social_security"])
    figures["erasure_check"] = {
        "status": "fail",
        "erased_reporters": {"asec": 3, "puf_tax_detail": 0},
        "primary_puf_copies": {
            "reporters": 10,
            "short_reporters": 2,
            "undetermined_reporters": 0,
        },
    }

    reason = module.donor_limitation_reason(
        _SOCIAL_SECURITY,
        _failed("us_local_donor_social_security", figures=figures),
    )

    assert "3 ASEC and 0 PUF-support CPS reporters" in reason
    assert "2 reporters on primary PUF copies fall short" in reason
    assert "of its 74,883 PUF-support CPS reporters" not in reason
    assert "on its PUF-support rows" not in reason


def test_an_explanation_ends_its_sentence_once() -> None:
    module = _module()
    figures = dict(DONOR_REVIEWS["16_december"]["donor_social_security"])
    figures["erasure_check"] = {
        "status": "inconclusive",
        "why": "No primary PUF copy reports Social Security.",
    }

    reason = module.donor_limitation_reason(
        _SOCIAL_SECURITY,
        _failed("us_local_donor_social_security", figures=figures),
    )

    assert "(No primary PUF copy reports Social Security)." in reason


@requires_pytables
def test_donor_files_given_replace_the_recorded_paths(tmp_path) -> None:
    """Each donor file given replaces the path staging recorded, or the one
    beside the release manifest, and is checked as the recorded one is: a
    given file that is not there, or an H5 of another digest, is refused."""

    import json

    module = _module()
    base = write_donor_build(tmp_path / "build")
    given = tmp_path / "given"
    (tmp_path / "build").rename(given)
    (given / "build_manifest.json").write_text(
        json.dumps({"dataset": {"sha256": base["sha256"]}}), encoding="utf-8"
    )
    other = write_donor_build(
        tmp_path / "other", people=donor_people().assign(age=30.0)
    )

    donor = module.read_donor_build(
        base,
        consumer="test",
        h5=given / "microcosm_us_2024.h5",
        release_manifest=given / "release_manifest.json",
        build_manifest=given / "build_manifest.json",
        calibration_diagnostics=given / "calibration_diagnostics.json",
    )

    assert donor.h5_sha256 == base["sha256"]
    assert donor.release_manifest["build"] == base["donor_release"]["build"]
    assert donor.build_manifest == {"dataset": {"sha256": base["sha256"]}}
    assert donor.diagnostics is not None
    assert dict(donor.not_read) == {}
    with pytest.raises(module.DonorReadError, match="absent.json"):
        module.read_donor_build(
            base, consumer="test", build_manifest=tmp_path / "absent.json"
        )
    with pytest.raises(module.DonorReadError, match="sha256"):
        module.read_donor_build(base, consumer="test", h5=Path(other["path"]))


@requires_pytables
def test_files_missing_beside_the_release_manifest_are_noted(tmp_path) -> None:
    """A release manifest read from the Hugging Face cache resolves into its
    folder of content-named files, where nothing lies beside it: that is
    noted, so materialize can print it (review round 3)."""

    module = _module()
    base = write_donor_build(tmp_path / "build")
    (tmp_path / "build" / "calibration_diagnostics.json").unlink()

    donor = module.read_donor_build(base, consumer="test")

    assert "build_manifest.json" in donor.not_read["build_manifest"]
    assert "calibration_diagnostics.json" in donor.not_read["diagnostics"]


def test_a_failed_floor_without_an_erased_reporter_is_not_called_an_erasure() -> None:
    """Without role marks the check compares the modelled share of people
    aged 65 and over with the floor. A donor whose reporters all keep a
    component can still fall below it; its reason does not say it carries
    the erasure (review round 3)."""

    module = _module()
    group = {
        "person_records": 200,
        "weighted_people_aged_65_and_over": 1000.0,
        "share_aged_65_and_over_with_modelled_receipt": 0.70,
        "share_aged_65_and_over_with_cps_reported_receipt": 0.70,
        "cps_reporters": {"records": 100, "weighted": 700.0},
        "erased_reporters": {"records": 0},
    }
    figures = {
        "build_wide": group,
        "support_roles_note": "The donor H5 marks no PUF-support rows.",
        "support_roles_marked": False,
    }

    reason = module.donor_limitation_reason(
        _SOCIAL_SECURITY,
        _failed("us_local_donor_social_security", figures=figures),
    )

    assert "carries the microcosm#1178 erasure" not in reason
    assert "0 of its 100 CPS reporters" in reason
    assert "not shown absent" in reason


@requires_pytables
def test_a_band_list_that_is_not_a_list_is_not_measured(tmp_path) -> None:
    import json

    module = _module()
    base = write_donor_build(tmp_path / "build")
    manifest_path = Path(base["donor_release"]["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["ssi_take_up_delivery"]["details"]["enforced_bands"] = 7
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    measured = module.donor_limitation_figures(
        module.read_donor_build(base, consumer="test"),
        module.soi_reference_counts(write_soi_feed(tmp_path / "facts.jsonl")),
    )

    assert "65_plus" in measured.unmeasured["donor_aged_ssi_band"]


def test_a_tips_amount_without_its_relative_error_is_compared_by_its_figures() -> None:
    module = _module()
    tips = dict(DONOR_REVIEWS["27_november"]["donor_tip_returns"])
    tips["amount_target"] = {
        "name": "tips.amount",
        "target": 28.28e9,
        "final_estimate": 28.29e9,
    }

    reason = module.donor_limitation_reason(
        _TIPS, _failed("us_local_donor_tip_returns", figures=tips)
    )

    assert "while the tips amount is calibrated ($28.29B against $28.28B)" in reason


def test_the_support_role_columns_come_from_the_provenance_module() -> None:
    """The donor read names no source column itself: the module that owns
    support provenance lists every column role resolution reads, an
    assembled table's spine ID included, so the reader loads them all."""

    from microcosm.build.us_runtime.support_provenance import (
        support_role_metadata_columns,
    )

    assert support_role_metadata_columns("person") == (
        "person_support_channel",
        "person_support_clone_index",
        "person_source_id",
        "person_spine_source_id",
    )


def _unmarked_aged_reporters(*, kept: int, erased: int):
    """A donor of ``kept + erased`` people aged 70, one to a household of
    weight 1, who all report Social Security in the CPS (``SS_VAL``); only
    the ``kept`` have a positive component. Its H5 marks no PUF-support row."""

    from microcosm.build.us_runtime.donor_limitations import DonorBuild
    from microcosm.build.us_runtime.social_security_erasure_check import (
        US_SOCIAL_SECURITY_COMPONENTS,
    )

    people = kept + erased
    household_ids = list(range(1, people + 1))
    person = pd.DataFrame(
        {
            "person_household_id": household_ids,
            "person_tax_unit_id": household_ids,
            "age": [70] * people,
            "SS_VAL": [12_000.0] * people,
            **{
                component: [0.0] * people for component in US_SOCIAL_SECURITY_COMPONENTS
            },
            "miscellaneous_income": [0.0] * people,
            "tip_income": [0.0] * people,
        }
    )
    person.loc[: kept - 1, US_SOCIAL_SECURITY_COMPONENTS[0]] = 12_000.0
    household = pd.DataFrame(
        {"household_id": household_ids, "household_weight": [1.0] * people}
    )
    return DonorBuild(
        h5_sha256="0" * 64,
        household=household,
        person=person,
        release_manifest=None,
        build_manifest=None,
        diagnostics=None,
    )


def test_an_unmarked_donor_with_an_erased_reporter_keeps_the_limitation() -> None:
    """Vahid's example (microcosm#2420): 100 people aged 70 report Social
    Security, 90 keep it and 10 have it erased. 90% receive it, above the
    77.9% floor, but an erased reporter keeps the limitation, and its reason
    gives the count."""

    from microcosm.build.us_runtime.donor_limitations import (
        donor_limitation_figures,
        soi_reference_counts,
    )
    from test_support.microcosm_build.us_donor_build import donor_outcomes

    module = _module()
    figures = donor_limitation_figures(
        _unmarked_aged_reporters(kept=90, erased=10), soi_reference_counts(None)
    )
    measured = figures.figures["donor_social_security"]
    assert measured["support_roles_marked"] is False
    build_wide = measured["build_wide"]
    assert build_wide["share_aged_65_and_over_with_modelled_receipt"] == 0.9
    assert build_wide["erased_reporters"] == {"records": 10}

    outcome = donor_outcomes(figures.artifacts())["us_local_donor_social_security"]

    assert outcome.status.value == "failed"
    assert outcome.result.details["compared"]["erased_reporters"] == 10
    reason = module.donor_limitation_reason(_SOCIAL_SECURITY, outcome)
    assert "10 of its 100 CPS reporters have no Social Security component" in reason
    assert "90.0% of its weighted people aged 65 and over" in reason


def test_an_unmarked_donor_without_an_erased_count_does_not_pass() -> None:
    """Without role marks the check needs the count of erased reporters: a
    share at the floor alone does not drop the limitation. Like a missing
    share, a missing count is refused, so the check run records the check as
    not evaluated and the limitation stays."""

    figures = {
        "build_wide": {"share_aged_65_and_over_with_modelled_receipt": 0.90},
        "support_roles_marked": False,
    }

    with pytest.raises(ValueError, match="no count of erased CPS reporters"):
        grade_donor_entry(
            "us_local_donor_social_security", {"donor_social_security": figures}
        )
