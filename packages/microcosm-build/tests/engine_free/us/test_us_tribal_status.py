"""US tribal-status tests on made-up people (microcosm#1657)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import tribal_status
from microcosm.build.us_runtime.tribal_status import (
    US_TRIBAL_STATUS_AIAN_RACE_CODES,
    assign_us_tribal_status,
    us_tribal_status_draw_rates,
    us_tribal_status_groups,
)

#: A race code of each group, with the Hispanic code that puts it there. White
#: only, code 1, is no group.
_GROUP_CODES = {"A": (3, 0), "M": (7, 0), "H": (3, 1), "none": (1, 0)}


def _codes(groups: list[str]) -> tuple[np.ndarray, np.ndarray]:
    race, hispanic = zip(*(_GROUP_CODES[group] for group in groups), strict=True)
    return np.array(race), np.array(hispanic)


class TestTheDraw:
    def test_each_group_is_drawn_at_its_own_rate(self) -> None:
        people = pd.DataFrame(
            [
                ("a1", "A", 50, True, 0.90, True),
                ("a2", "A", 100, False, 0.20, True),
                ("a3", "A", 100, False, 0.30, False),
                ("m1", "M", 200, False, 0.12, False),
                ("m2", "M", 40, True, 0.90, True),
                ("h1", "H", 300, False, 0.04, False),
                ("h2", "H", 10, True, 0.90, True),
                ("h3", "H", 100, False, 0.02, True),
                ("w1", "none", 500, False, 0.00, False),
                ("w2", "none", 30, True, 0.00, False),
            ],
            columns=["person", "group", "weight", "ihs", "u", "status"],
        )
        race, hispanic = _codes(people["group"].tolist())
        targets = {"A": 100, "M": 60, "H": 20}

        assert us_tribal_status_draw_rates(
            us_tribal_status_groups(race, hispanic),
            people["ihs"].to_numpy(),
            people["weight"].to_numpy(dtype=np.float64),
            targets,
        ) == pytest.approx({"A": 0.25, "M": 0.10, "H": 0.025})
        status = assign_us_tribal_status(
            race=race,
            hispanic=hispanic,
            reports_ihs=people["ihs"].to_numpy(),
            weights=people["weight"].to_numpy(),
            u=people["u"].to_numpy(),
            targets=targets,
        )
        assert dict(zip(people["person"], status.tolist(), strict=True)) == dict(
            zip(people["person"], people["status"], strict=True)
        )

    @pytest.mark.parametrize(
        ("without_ihs", "with_ihs", "rate", "expected"),
        [
            # More people report IHS coverage than the target: nobody else.
            (180, 120, 0.0, [False, True]),
            # Fewer people than the target: everybody.
            (60, 20, 1.0, [True, True]),
            # Everybody reports IHS coverage: nobody is left to draw.
            (0, 50, 0.0, [True, True]),
        ],
    )
    def test_the_rate_stays_between_0_and_1(
        self, without_ihs: int, with_ihs: int, rate: float, expected: list[bool]
    ) -> None:
        # u is 0 for the person without IHS coverage where the rate is 0, the
        # draw that any positive rate would take, and just under 1 where the
        # rate is 1, the draw that any lower rate would miss.
        race, hispanic = _codes(["A", "A"])
        reports_ihs = np.array([without_ihs == 0, True])
        weights = np.array([without_ihs or 25, with_ihs - (0 if without_ihs else 25)])
        targets = {"A": 100, "M": 60, "H": 20}

        rates = us_tribal_status_draw_rates(
            us_tribal_status_groups(race, hispanic),
            reports_ihs,
            weights.astype(np.float64),
            targets,
        )
        assert rates["A"] == rate
        assert rates["M"] == rates["H"] == 0.0  # Empty groups.
        status = assign_us_tribal_status(
            race=race,
            hispanic=hispanic,
            reports_ihs=reports_ihs,
            weights=weights,
            u=np.array([np.nextafter(1.0, 0.0) if rate else 0.0, 0.5]),
            targets=targets,
        )
        assert status.tolist() == expected


class TestRaceCodes:
    def test_every_code_has_its_group(self) -> None:
        race = np.arange(1, 27)
        aian = set(US_TRIBAL_STATUS_AIAN_RACE_CODES)
        assert len(aian) == 13

        not_hispanic = us_tribal_status_groups(race, np.zeros(26, dtype=int))
        assert set(race[not_hispanic == "A"].tolist()) == {3}
        assert set(race[not_hispanic == "M"].tolist()) == aian - {3}
        assert set(race[not_hispanic == ""].tolist()) == set(range(1, 27)) - aian

        hispanic = us_tribal_status_groups(race, np.ones(26, dtype=int))
        assert set(race[hispanic == "H"].tolist()) == aian
        assert set(race[hispanic == ""].tolist()) == set(range(1, 27)) - aian


class TestHouseholdDraws:
    def test_the_salt_is_the_stages_own(self) -> None:
        persons = pd.DataFrame({"person_household_id": np.arange(10_000)})
        own = tribal_status._stable_household_draws(persons, seed=0)
        for salt in ("snap_abawd_discretionary_exemption", "pregnancy"):
            other = tribal_status.stable_identity_uniforms(
                persons["person_household_id"], seed=0, salt=salt
            )
            assert abs(np.corrcoef(own, other)[0, 1]) < 0.05
