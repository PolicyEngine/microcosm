"""The microcosm#1178 Social Security erasure check and its donor CLI.

Invariants the property tests execute, for every generated person table:

- erased reporters are a subset of reporters, which are a subset of people, in
  every support role and in every count (records, households, weighted people,
  weighted reported dollars);
- the roles partition the people and the reporters;
- the payload does not depend on row order;
- scaling every household weight by a power of two scales every weighted total
  by it exactly and leaves counts, shares and status alone;
- zeroing the components of one unerased reporter adds exactly one erased
  record, in that reporter's role only;
- restoring each reporter's reported amount into a component clears every
  erasure;
- the status is ``fail`` exactly when a role holds an erased reporter,
  ``inconclusive`` exactly when none does and no PUF-support reporter exists,
  and ``pass`` otherwise.

The differential tests run the real PUF finalizer: with microcosm#1186's
restoration the check never fails, and with the restoration patched out and
zero PUF predictions it counts every CPS reporter on the PUF arm as erased,
which is the #1178 behavior.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.puf_support as puf_support
from microcosm.build.us_runtime import (
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    clone_us_frame_for_puf_support,
    support_channel_column,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS,
    finalize_us_puf_tax_detail_predictions,
)
from microcosm.build.us_runtime.social_security_erasure_check import (
    US_SOCIAL_SECURITY_COMPONENTS,
    US_SOCIAL_SECURITY_ERASURE_CHECK_ID,
    us_social_security_erasure_check,
    us_social_security_erasure_check_frame,
)
from microcosm.frame import Frame
from test_support.microcosm_build.us_puf_support import _minimal_us_frame
from test_support.paths import paths_for

_ROLES = ("asec", "puf_tax_detail")
_TALLIES = ("people", "reporters", "erased_reporters")
_WEIGHTED = ("weighted_people", "weighted_reported_dollars")
_COMPONENTS = list(US_SOCIAL_SECURITY_COMPONENTS)

requires_pytables = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="requires pytables (the build environment)",
)
requires_h5py = pytest.mark.skipif(
    importlib.util.find_spec("h5py") is None,
    reason="requires h5py (the build environment)",
)


def _person(rows: list[tuple]) -> pd.DataFrame:
    """Rows of (household, clone index, SS_VAL, (four components), age)."""

    return pd.DataFrame(
        {
            "person_id": np.arange(len(rows), dtype=np.int64),
            "person_household_id": np.asarray(
                [100 + row[0] for row in rows], dtype=np.int64
            ),
            "person_support_channel": [
                "asec" if row[1] == 0 else "puf_tax_detail" for row in rows
            ],
            "person_support_clone_index": np.asarray(
                [row[1] for row in rows], dtype=np.int64
            ),
            "SS_VAL": np.asarray([row[2] for row in rows], dtype=np.float64),
            **{
                component: np.asarray([row[3][i] for row in rows], dtype=np.float64)
                for i, component in enumerate(_COMPONENTS)
            },
            "age": np.asarray([row[4] for row in rows], dtype=np.float64),
        }
    )


def _weights(values: list[float]) -> pd.Series:
    return pd.Series(
        np.asarray(values, dtype=np.float64),
        index=np.arange(100, 100 + len(values), dtype=np.int64),
    )


# One native ASEC reporter that kept its benefit, one PUF-support reporter the
# erasure hit (household 101), one PUF-support reporter that kept it, and a
# PUF-support nonreporter.
_EXAMPLE = [
    (0, 0, 1_200.0, (1_200.0, 0.0, 0.0, 0.0), 70.0),
    (1, 1, 900.0, (0.0, 0.0, 0.0, 0.0), 68.0),
    (2, 1, 600.0, (0.0, 600.0, 0.0, 0.0), 40.0),
    (2, 1, 0.0, (0.0, 0.0, 0.0, 0.0), 12.0),
]


def test_counts_an_erased_puf_support_reporter_and_fails() -> None:
    payload = us_social_security_erasure_check(
        _person(_EXAMPLE), _weights([10.0, 20.0, 40.0])
    )

    assert payload["check"] == US_SOCIAL_SECURITY_ERASURE_CHECK_ID
    assert payload["status"] == "fail"
    assert payload["passed"] is False
    puf = payload["by_support_role"]["puf_tax_detail"]
    assert puf["reporters"] == {
        "records": 2,
        "households": 2,
        "weighted_people": 60.0,
        "weighted_reported_dollars": 900.0 * 20.0 + 600.0 * 40.0,
    }
    assert puf["erased_reporters"] == {
        "records": 1,
        "households": 1,
        "weighted_people": 20.0,
        "weighted_reported_dollars": 18_000.0,
    }
    assert puf["people"]["records"] == 3
    asec = payload["by_support_role"]["asec"]
    assert asec["reporters"]["records"] == 1
    assert asec["erased_reporters"]["records"] == 0
    assert payload["people"] == 4
    assert payload["households"] == 3
    assert payload["weighted_people"] == 10.0 + 20.0 + 40.0 + 40.0
    # 65+: the ASEC reporter receives on both measures; the PUF-support 68-year
    # old reports on the CPS but carries no modeled benefit.
    assert payload["aged_65_plus"] == {
        "asec": {
            "weighted_people": 10.0,
            "cps_reported_receipt_share": 1.0,
            "modeled_receipt_share": 1.0,
        },
        "puf_tax_detail": {
            "weighted_people": 20.0,
            "cps_reported_receipt_share": 1.0,
            "modeled_receipt_share": 0.0,
        },
    }


def test_restored_reporters_pass() -> None:
    rows = list(_EXAMPLE)
    rows[1] = (1, 1, 900.0, (450.0, 0.0, 0.0, 450.0), 68.0)

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0, 1.0]))

    assert payload["status"] == "pass"
    assert payload["passed"] is True
    assert all(
        payload["by_support_role"][role]["erased_reporters"]["records"] == 0
        for role in _ROLES
    )


def test_a_frame_without_puf_support_reporters_is_inconclusive() -> None:
    rows = [
        (0, 0, 1_200.0, (1_200.0, 0.0, 0.0, 0.0), 70.0),
        (1, 1, 0.0, (300.0, 0.0, 0.0, 0.0), 70.0),
    ]

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0]))

    assert payload["status"] == "inconclusive"
    assert payload["passed"] is False


def test_an_erased_asec_reporter_also_fails() -> None:
    rows = [
        (0, 0, 1_200.0, (0.0, 0.0, 0.0, 0.0), 70.0),
        (1, 1, 500.0, (500.0, 0.0, 0.0, 0.0), 70.0),
    ]

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 1.0]))

    assert payload["status"] == "fail"
    assert payload["by_support_role"]["asec"]["erased_reporters"]["records"] == 1


def test_missing_values_follow_the_1186_reporter_rule() -> None:
    # A missing SS_VAL is no report (the #1186 rule fills it with zero); a
    # missing component counts as zero, so all-missing components erase.
    rows = [
        (0, 1, np.nan, (0.0, 0.0, 0.0, 0.0), 70.0),
        (1, 1, 800.0, (np.nan, np.nan, np.nan, np.nan), 70.0),
        (2, 1, 300.0, (np.nan, 300.0, np.nan, np.nan), np.nan),
    ]

    payload = us_social_security_erasure_check(_person(rows), _weights([1.0, 2.0, 4.0]))

    puf = payload["by_support_role"]["puf_tax_detail"]
    assert puf["reporters"]["records"] == 2
    assert puf["erased_reporters"]["records"] == 1
    assert puf["erased_reporters"]["weighted_reported_dollars"] == 1_600.0
    # The missing age is not 65+.
    assert payload["aged_65_plus"]["puf_tax_detail"]["weighted_people"] == 3.0


def test_age_is_optional_and_an_empty_band_has_no_share() -> None:
    person = _person(_EXAMPLE).drop(columns="age")
    assert (
        us_social_security_erasure_check(person, _weights([1.0, 1.0, 1.0]))[
            "aged_65_plus"
        ]
        is None
    )

    young = _person([(0, 1, 100.0, (100.0, 0.0, 0.0, 0.0), 30.0)])
    receipt = us_social_security_erasure_check(young, _weights([1.0]))["aged_65_plus"]
    assert receipt["puf_tax_detail"] == {
        "weighted_people": 0.0,
        "cps_reported_receipt_share": None,
        "modeled_receipt_share": None,
    }


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p, w: (p.drop(columns="SS_VAL"), w), "missing \\['SS_VAL'\\]"),
        (
            lambda p, w: (p.drop(columns="social_security_survivors"), w),
            "social_security_survivors",
        ),
        (
            lambda p, w: (
                p.drop(columns=["person_support_channel", "person_support_clone_index"]),
                w,
            ),
            "support-role metadata",
        ),
        (lambda p, w: (p, w.where(w.index != 100, -1.0)), "finite and nonnegative"),
        (lambda p, w: (p, w.where(w.index != 100, np.nan)), "finite and nonnegative"),
        (lambda p, w: (p, w.drop(index=101)), "household with no weight"),
        (
            lambda p, w: (p, pd.concat([w, pd.Series([1.0], index=[100])])),
            "repeat a household id",
        ),
        (
            lambda p, w: (p.assign(SS_VAL=p["SS_VAL"].where(p.index != 0, np.inf)), w),
            "SS_VAL holds an infinite value",
        ),
        (
            lambda p, w: (
                p.assign(
                    social_security_retirement=p["social_security_retirement"].where(
                        p.index != 0, -np.inf
                    )
                ),
                w,
            ),
            "social_security_retirement holds an infinite value",
        ),
    ],
)
def test_malformed_inputs_fail_closed(mutate, message: str) -> None:
    person, weights = mutate(_person(_EXAMPLE), _weights([1.0, 1.0, 1.0]))

    with pytest.raises(ValueError, match=message):
        us_social_security_erasure_check(person, weights)


def test_inconsistent_legacy_roles_fail_closed() -> None:
    person = _person(_EXAMPLE)
    person.loc[0, "person_support_clone_index"] = 1

    with pytest.raises(ValueError, match="inconsistent"):
        us_social_security_erasure_check(person, _weights([1.0, 1.0, 1.0]))


def test_components_are_the_leaves_1186_restores() -> None:
    assert US_SOCIAL_SECURITY_COMPONENTS == PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS


# --- properties -------------------------------------------------------------

_amount = st.one_of(
    st.just(np.nan), st.just(0.0), st.integers(1, 50_000).map(float)
)
_row = st.tuples(
    st.integers(0, 4),
    st.sampled_from([0, 1, 2]),
    _amount,
    st.tuples(_amount, _amount, _amount, _amount),
    st.one_of(st.just(np.nan), st.integers(0, 95).map(float)),
)
_rows = st.lists(_row, min_size=1, max_size=25)
_household_weights = st.lists(
    st.floats(0.0, 10_000.0, allow_nan=False, allow_infinity=False),
    min_size=5,
    max_size=5,
)


def _expected_status(payload: dict) -> str:
    erased = sum(
        payload["by_support_role"][role]["erased_reporters"]["records"]
        for role in _ROLES
    )
    if erased:
        return "fail"
    if payload["by_support_role"]["puf_tax_detail"]["reporters"]["records"] == 0:
        return "inconclusive"
    return "pass"


@settings(max_examples=200, deadline=None)
@given(rows=_rows, weights=_household_weights)
def test_subset_partition_and_status_invariants(rows, weights) -> None:
    person = _person(rows)
    payload = us_social_security_erasure_check(person, _weights(weights))

    for role in _ROLES:
        tallies = payload["by_support_role"][role]
        for smaller, larger in (
            ("erased_reporters", "reporters"),
            ("reporters", "people"),
        ):
            for field in ("records", "households", *_WEIGHTED):
                assert tallies[smaller][field] <= tallies[larger][field]
    reported = np.nan_to_num(person["SS_VAL"].to_numpy(), nan=0.0) > 0.0
    assert sum(
        payload["by_support_role"][role]["reporters"]["records"] for role in _ROLES
    ) == int(reported.sum())
    assert sum(
        payload["by_support_role"][role]["people"]["records"] for role in _ROLES
    ) == len(rows)
    assert payload["status"] == _expected_status(payload)
    assert payload["passed"] is (payload["status"] == "pass")


@settings(max_examples=150, deadline=None)
@given(rows=_rows, weights=_household_weights, data=st.data())
def test_payload_does_not_depend_on_row_order(rows, weights, data) -> None:
    order = data.draw(st.permutations(range(len(rows))))
    person = _person(rows)
    shuffled = person.iloc[list(order)]

    assert us_social_security_erasure_check(
        shuffled, _weights(weights)
    ) == us_social_security_erasure_check(person, _weights(weights))


@settings(max_examples=150, deadline=None)
@given(rows=_rows, weights=_household_weights, power=st.integers(-4, 4))
def test_power_of_two_weight_scaling_scales_only_weighted_totals(
    rows, weights, power
) -> None:
    factor = 2.0**power
    person = _person(rows)
    base = us_social_security_erasure_check(person, _weights(weights))
    scaled = us_social_security_erasure_check(person, _weights(weights) * factor)

    assert scaled["status"] == base["status"]
    assert scaled["weighted_people"] == base["weighted_people"] * factor
    for role in _ROLES:
        for tally in _TALLIES:
            before = base["by_support_role"][role][tally]
            after = scaled["by_support_role"][role][tally]
            assert after["records"] == before["records"]
            assert after["households"] == before["households"]
            for field in _WEIGHTED:
                assert after[field] == before[field] * factor
        assert scaled["aged_65_plus"][role]["cps_reported_receipt_share"] == (
            base["aged_65_plus"][role]["cps_reported_receipt_share"]
        )
        assert scaled["aged_65_plus"][role]["modeled_receipt_share"] == (
            base["aged_65_plus"][role]["modeled_receipt_share"]
        )


@settings(max_examples=150, deadline=None)
@given(rows=_rows, weights=_household_weights, data=st.data())
def test_erasing_one_more_reporter_adds_exactly_one_record(rows, weights, data) -> None:
    person = _person(rows)
    reported = np.nan_to_num(person["SS_VAL"].to_numpy(), nan=0.0) > 0.0
    modeled = (np.nan_to_num(person[_COMPONENTS].to_numpy(), nan=0.0) > 0.0).any(axis=1)
    candidates = np.flatnonzero(reported & modeled)
    assume(candidates.size > 0)
    target = int(data.draw(st.sampled_from(candidates.tolist())))
    role = person.loc[target, "person_support_channel"]
    before = us_social_security_erasure_check(person, _weights(weights))

    person.loc[target, _COMPONENTS] = 0.0
    after = us_social_security_erasure_check(person, _weights(weights))

    for each in _ROLES:
        added = (
            after["by_support_role"][each]["erased_reporters"]["records"]
            - before["by_support_role"][each]["erased_reporters"]["records"]
        )
        assert added == (1 if each == role else 0)
    assert after["status"] == "fail"


@settings(max_examples=150, deadline=None)
@given(rows=_rows, weights=_household_weights)
def test_restoring_each_reported_amount_clears_every_erasure(rows, weights) -> None:
    person = _person(rows)
    reported = np.nan_to_num(person["SS_VAL"].to_numpy(), nan=0.0) > 0.0
    person.loc[reported, "social_security_retirement"] = person.loc[reported, "SS_VAL"]

    payload = us_social_security_erasure_check(person, _weights(weights))

    assert all(
        payload["by_support_role"][role]["erased_reporters"]["records"] == 0
        for role in _ROLES
    )
    assert payload["status"] in {"pass", "inconclusive"}


# --- differential: the real PUF finalizer, with and without #1186 ------------


def _recipient_frame(components: np.ndarray) -> Frame:
    base = _minimal_us_frame()
    person = base.table("person")
    person["SS_VAL"] = components.sum(axis=1)
    person[_COMPONENTS] = components
    return clone_us_frame_for_puf_support(base)


def _finalize(frame: Frame, predictions: np.ndarray) -> Frame:
    tax_unit = frame.table("tax_unit")
    puf_index = tax_unit.index[
        tax_unit[support_channel_column("tax_unit")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    ]
    donor = pd.DataFrame({component: [0.0, 2_000.0] for component in _COMPONENTS})
    donor["weight"] = [1.0, 1.0]
    return finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        pd.DataFrame(predictions, columns=_COMPONENTS, index=puf_index),
        person_outputs=tuple(_COMPONENTS),
        tax_unit_outputs=(),
        absent_cells=PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
        recipient_share_bound_outputs=(),
    )


_cps_components = st.one_of(
    st.just((0, 0, 0, 0)), st.tuples(*(st.integers(0, 100_000) for _ in range(4)))
)
_puf_prediction = st.tuples(*(st.integers(0, 100_000) for _ in range(4)))


@settings(max_examples=60, deadline=None)
@given(
    cps=st.tuples(_cps_components, _cps_components, _cps_components),
    predictions=st.tuples(_puf_prediction, _puf_prediction),
)
def test_finalizer_with_1186_never_fails_the_check(cps, predictions) -> None:
    components = np.asarray(cps, dtype=np.float64)
    result = _finalize(
        _recipient_frame(components), np.asarray(predictions, dtype=np.float64)
    )

    payload = us_social_security_erasure_check_frame(result)

    reporters = int((components.sum(axis=1) > 0).sum())
    assert payload["status"] == ("pass" if reporters else "inconclusive")
    for role in _ROLES:
        assert payload["by_support_role"][role]["reporters"]["records"] == reporters
        assert payload["by_support_role"][role]["erased_reporters"]["records"] == 0


@settings(max_examples=60, deadline=None)
@given(cps=st.tuples(_cps_components, _cps_components, _cps_components))
def test_finalizer_without_1186_erases_every_puf_reporter_on_a_zero_prediction(
    cps,
) -> None:
    components = np.asarray(cps, dtype=np.float64)
    frame = _recipient_frame(components)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            puf_support,
            "_preserve_cps_reported_social_security",
            lambda *args, **kwargs: None,
        )
        result = _finalize(frame, np.zeros((2, 4)))

    payload = us_social_security_erasure_check_frame(result)

    reporters = int((components.sum(axis=1) > 0).sum())
    puf = payload["by_support_role"]["puf_tax_detail"]
    assert puf["reporters"]["records"] == reporters
    assert puf["erased_reporters"]["records"] == reporters
    assert payload["by_support_role"]["asec"]["erased_reporters"]["records"] == 0
    assert payload["status"] == ("fail" if reporters else "inconclusive")


def test_frame_entry_point_refuses_misaligned_weights() -> None:
    frame = _recipient_frame(np.zeros((3, 4)))

    class Misaligned:
        def table(self, entity: str) -> pd.DataFrame:
            return frame.table(entity)

        def weights_for(self, entity: str):
            class _W:
                values = np.ones(1)

            return _W()

    with pytest.raises(ValueError, match="household weights"):
        us_social_security_erasure_check_frame(Misaligned())


# --- the donor CLI ------------------------------------------------------------


def _load_cli():
    path = paths_for("microcosm-build").repository / "tools" / "check_us_donor_social_security.py"
    spec = importlib.util.spec_from_file_location("check_us_donor_social_security", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _household(weights: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_id": np.arange(100, 100 + len(weights), dtype=np.int64),
            "household_weight": np.asarray(weights, dtype=np.float64),
            "state_fips": np.full(len(weights), 6, dtype=np.int64),
        }
    )


@requires_pytables
def test_cli_checks_a_release_h5_and_exits_on_its_status(tmp_path: Path) -> None:
    cli = _load_cli()
    path = tmp_path / "populace_us_2024.h5"
    person = _person(_EXAMPLE).assign(employment_income=0.0)
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", person, format="table")
        store.put("household", _household([10.0, 20.0, 40.0]), format="table")
    out = tmp_path / "check.json"

    assert cli.main([str(path), "--out", str(out), "--label", "fixture"]) == 1

    payload = json.loads(out.read_text())
    assert payload["source"]["kind"] == "release_h5"
    assert payload["source"]["label"] == "fixture"
    assert len(payload["source"]["sha256"]) == 64
    assert payload["by_support_role"]["puf_tax_detail"]["erased_reporters"] == {
        "records": 1,
        "households": 1,
        "weighted_people": 20.0,
        "weighted_reported_dollars": 18_000.0,
    }

    restored = person.copy()
    restored.loc[1, "social_security_retirement"] = 900.0
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", restored, format="table")
        store.put("household", _household([10.0, 20.0, 40.0]), format="table")
    assert cli.main([str(path), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["status"] == "pass"


@requires_pytables
def test_cli_refuses_final_weights_for_a_release_h5(tmp_path: Path) -> None:
    cli = _load_cli()
    path = tmp_path / "populace_us_2024.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", _person(_EXAMPLE), format="table")
        store.put("household", _household([1.0, 1.0, 1.0]), format="table")

    with pytest.raises(SystemExit):
        cli.main([str(path), "--final-weights-dir", str(tmp_path)])


def _write_checkpoint(path: Path, identity: dict, household_weights: list[float]) -> None:
    import h5py

    cli = _load_cli()
    cli.sys.path.insert(0, str(cli._TOOLS_DIR))
    import build_us_fiscal_refresh_release as release_tool

    with h5py.File(path, "w") as h5:
        h5.attrs["identity_json"] = json.dumps(identity)
        h5.attrs["build_commit"] = "abc1234"
        tables = h5.create_group("tables")
        release_tool._write_checkpoint_dataframe(
            tables.create_group("person"), _person(_EXAMPLE)
        )
        release_tool._write_checkpoint_dataframe(
            tables.create_group("household"),
            _household(household_weights).drop(columns="household_weight"),
        )
        h5.create_group("weights").create_group("household").create_dataset(
            "values", data=np.asarray(household_weights, dtype=np.float64)
        )


@requires_h5py
def test_cli_reads_a_frame_checkpoint_at_stored_or_final_weights(tmp_path: Path) -> None:
    cli = _load_cli()
    identity = {"base_sha256": "b" * 64, "staged_frame_sha256": "s" * 64}
    checkpoint = tmp_path / "target_frame_checkpoint.h5"
    _write_checkpoint(checkpoint, identity, [1.0, 1.0, 1.0])
    out = tmp_path / "check.json"

    assert cli.main([str(checkpoint), "--out", str(out)]) == 1
    stored = json.loads(out.read_text())
    assert stored["source"]["kind"] == "target_frame_checkpoint"
    assert stored["source"]["checkpoint_identity"] == identity
    assert stored["source"]["weights_basis"].startswith("the checkpoint's stored")
    assert stored["by_support_role"]["puf_tax_detail"]["erased_reporters"][
        "weighted_people"
    ] == 1.0

    release = tmp_path / "release"
    release.mkdir()
    (release / "final_household_weights.json").write_text(
        json.dumps({"identity": identity, "measurement_phase": "release_final"})
    )
    # The sidecar's own order differs from the checkpoint's.
    np.save(release / "final_household_weight_ids.npy", np.asarray([102, 100, 101]))
    np.save(release / "final_household_weights.npy", np.asarray([40.0, 10.0, 20.0]))

    assert cli.main([str(checkpoint), "--final-weights-dir", str(release), "--out", str(out)]) == 1
    final = json.loads(out.read_text())
    assert final["source"]["weights_basis"] == "the release folder's final household weights"
    assert final["source"]["final_weights"]["measurement_phase"] == "release_final"
    assert final["by_support_role"]["puf_tax_detail"]["erased_reporters"] == {
        "records": 1,
        "households": 1,
        "weighted_people": 20.0,
        "weighted_reported_dollars": 18_000.0,
    }
    assert final["weighted_people"] == 110.0


@requires_h5py
def test_cli_refuses_a_sidecar_from_another_run(tmp_path: Path) -> None:
    cli = _load_cli()
    checkpoint = tmp_path / "target_frame_checkpoint.h5"
    _write_checkpoint(checkpoint, {"staged_frame_sha256": "s" * 64}, [1.0, 1.0, 1.0])
    release = tmp_path / "release"
    release.mkdir()
    (release / "final_household_weights.json").write_text(
        json.dumps({"identity": {"staged_frame_sha256": "t" * 64}})
    )
    np.save(release / "final_household_weight_ids.npy", np.asarray([100, 101, 102]))
    np.save(release / "final_household_weights.npy", np.ones(3))

    with pytest.raises(SystemExit, match="identity differs"):
        cli.main([str(checkpoint), "--final-weights-dir", str(release)])

    (release / "final_household_weights.json").write_text(
        json.dumps({"identity": {"staged_frame_sha256": "s" * 64}})
    )
    np.save(release / "final_household_weight_ids.npy", np.asarray([100, 101, 999]))
    with pytest.raises(SystemExit, match="households differ"):
        cli.main([str(checkpoint), "--final-weights-dir", str(release)])
