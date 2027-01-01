"""Sign selection on the national frame and the slim local calibration frame."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build import us_annual_static_aging as annual
from microcosm.calibrate.static_aging import _factors
from microcosm.frame import apply_scale
from test_support.microcosm_build.us_annual_local import Household, local_frame

PART = "tip_income"
WHOLE = annual.PART_TO_WHOLE[PART]
MAPPING = dict.fromkeys((PART, WHOLE), "wages")


@pytest.mark.parametrize("local", [False, True], ids=["national", "local"])
@pytest.mark.parametrize("weightless", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("mixed", [False, True])
def test_missing_sign(local, weightless, sign, mixed):
    # Local H5 files require positive weights. Exercise zero weights directly
    # on the calibration frame, before the file writer's separate guard.
    wages = [-100, 0] + ([15] if weightless else [])
    tips = [-5 if mixed else 0, 10] + ([0] if weightless else [])

    def frame(first_weight):
        households = [
            Household(6, 1, weight, ((40, False, True, 7860, 2310, sign * w, 0),))
            for w, weight in zip(wages, [first_weight, 1, 0], strict=False)
        ]
        full = local_frame(households).with_columns(
            "person", tip_income=sign * np.array(tips, dtype=float)
        )
        return annual.aging_frame(full, MAPPING) if local else full

    base = frame(1)
    own = {}
    pairs = annual._part_columns(
        base.person, MAPPING, base.resolve_weights("person").values, own
    )
    series = annual.SeriesProjection(totals={"wages": {2024: 100, 2025: 120}})
    factors = _factors(frame(2), base, 2024, 2025, series, MAPPING)
    annual._part_factors(factors, pairs, own)
    # 10 × 1.2 at unchanged weight. The whole's other sign gets 1.2 / 2.
    expected = [-3.0000 if mixed else 0.0000, 12.0000] + (
        [0.0000] if weightless else []
    )
    np.testing.assert_array_equal(
        apply_scale(base.person[PART].to_numpy(), factors[PART]),
        sign * np.array(expected),
    )


def test_series_need_to_match_only_for_a_shared_sign():
    person = pd.DataFrame({PART: [10.0, 0.0], WHOLE: [-100.0, 15.0]})
    mapping = {PART: "tips", WHOLE: "wages"}
    weights = np.array([1.0, 0.0])
    assert annual._part_columns(person, mapping, weights) == {}
    person.loc[1, PART] = -1.0
    with pytest.raises(ValueError, match="must follow the same series"):
        annual._part_columns(person, mapping, weights)


@pytest.mark.parametrize(
    ("tips", "wages", "mapping", "entry"),
    [
        ([10, 0], [100, 50], MAPPING, {"positive": "whole", "negative": "whole"}),
        ([10, 0], [-100, 50], MAPPING, {"positive": "whole", "negative": "whole"}),
        ([0, 10], [-100, 0], MAPPING, {"positive": "part", "negative": "whole"}),
        ([0, -10], [100, 0], MAPPING, {"positive": "whole", "negative": "part"}),
        (
            [10, 0],
            [0, 0],
            MAPPING,
            {"reason": "no_weighted_whole", "positive": "part", "negative": "part"},
        ),
        (
            [10, 0],
            [100, 0],
            {},
            {"reason": "no_series", "positive": None, "negative": None},
        ),
        (
            [10, 0],
            [-100, 0],
            {PART: "tips", WHOLE: "wages"},
            {"reason": "no_shared_sign", "positive": "part", "negative": "part"},
        ),
        (
            [10, 0],
            [-100, 0],
            {WHOLE: "wages"},
            {"reason": "no_shared_sign", "positive": None, "negative": None},
        ),
        (
            None,
            [100, 0],
            MAPPING,
            {"reason": "missing_column", "positive": None, "negative": None},
        ),
        (
            [10, 0],
            None,
            MAPPING,
            {"reason": "missing_column", "positive": "part", "negative": "part"},
        ),
    ],
)
def test_receipt_names_each_source_and_reason(tips, wages, mapping, entry):
    columns = {PART: tips, WHOLE: wages}
    person = pd.DataFrame(
        {name: np.array(v, dtype=float) for name, v in columns.items() if v is not None}
    )
    own, skipped = {}, {}
    pairs = annual._part_columns(person, mapping, np.ones(2), own, skipped)
    sources = annual._part_sources(person, mapping, pairs, own, skipped)
    assert sources.keys() == annual.PART_TO_WHOLE.keys()
    assert sources[PART] == {"whole": WHOLE} | entry
    assert (PART in pairs) == ("reason" not in entry)


def test_all_supported_parts_keep_exact_factors_and_amounts():
    person = pd.DataFrame(
        {name: [10.0, -7.0] for name in annual.PART_TO_WHOLE}
        | {name: [100.0, -20.0] for name in annual.PART_TO_WHOLE.values()}
    )
    own = {}
    pairs = annual._part_columns(
        person, dict.fromkeys(person, "total"), np.ones(2), own
    )
    assert pairs == annual.PART_TO_WHOLE
    factors = dict.fromkeys(pairs.values(), annual.SignedScale(1.125, 0.625))
    previous = factors | {part: factors[whole] for part, whole in pairs.items()}
    annual._part_factors(factors, pairs, own)
    assert factors == previous
    for name in person:
        values = person[name].to_numpy()
        np.testing.assert_array_equal(
            apply_scale(values, factors[name]), apply_scale(values, previous[name])
        )


@pytest.mark.parametrize(
    "guide", ["us-annual-static-aging", "us-local-annual-projection"]
)
def test_guides_identify_part_receipt_fields(guide):
    text = (Path(__file__).resolve().parents[5] / "docs" / f"{guide}.md").read_text()
    fields = ("part_to_whole", "part_factor_sources", "positive", "negative", "reason")
    for field in fields:
        assert f"`{field}`" in text
