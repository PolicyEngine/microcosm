"""Build the common scoring rows, leaving the December objective recoverable for each fit."""
import math

import numpy as np
import pandas as pd

from common import US, level
from districts import ROLES, SOI, measures

GROWTH = {"ctc_amount": .988502, "ctc_claims": .993808,
          "actc_amount": 1.024711, "actc_claims": .989453}
ANNUAL = 1.08721346938244
TANF = {"dollars": "snap", "families": "snap_households"}


def relevel(records, layout=US):
    assert len(records) == layout.rows
    rows = []
    for r, kind in zip(records, measures(records), strict=True):
        m = r["metadata"]
        district = int(m.get("congressional_district_geoid") or 0)
        state = int(m.get("state_fips") or district // 100)
        assert state in layout.states and (not district or district // 100 == state)
        target = float(r["target"])
        factor = 1.
        measure = m.get("source_measure_id")
        if measure in GROWTH:
            assert r["family"] == "irs_soi" and not kind
            assert level(m) == ("congressional_district" if district else "state")
            kind = measure
            factor = float(m["aging_factor"])
        rows.append(dict(name=r["name"], family=r["family"], kind=kind, state=state, district=district,
                         old_target=target, aging=factor, target=target / factor * GROWTH.get(kind, 1.),
                         weight=float(r["loss_weight"])))
    frame = pd.DataFrame(rows)
    check_original(frame, layout)
    return frame


def check_original(rows, layout):
    assert len(rows) == layout.rows and rows.name.is_unique and not rows.isna().any().any()
    assert np.isfinite(rows.select_dtypes("number")).all().all()
    assert (rows.weight >= 0).all() and rows.weight.sum() > 0
    assert not rows.kind.isin(TANF).any()
    ordinary = rows[~rows.kind.isin(GROWTH)]
    assert np.array_equal(ordinary.target, ordinary.old_target)
    assert set(rows.state) == set(layout.states)
    for kind, growth in GROWTH.items():
        all_rows = rows[rows.kind == kind]
        assert all_rows.family.eq("irs_soi").all() and (all_rows.old_target > 0).all()
        factor = ANNUAL if kind.endswith("_amount") else 1.
        np.testing.assert_allclose(all_rows.aging, factor, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(all_rows.target, all_rows.old_target / all_rows.aging * growth)
        states = all_rows[all_rows.district == 0]
        assert sorted(states.state) == list(layout.states)
        districts = all_rows[all_rows.district != 0]
        assert len(districts) and districts.district.is_unique
        assert (districts.district // 100 == districts.state).all()


def yardstick(records, controls, layout=US):
    rows = relevel(records, layout)
    for kind in (*SOI.values(), *ROLES.values()):
        if kind in ("ssi", "ssi_count") and not rows.family.eq("ssa").any():
            continue
        part = rows[rows.kind == kind]
        assert sorted(part.state) == list(layout.states) and part.district.eq(0).all(), kind
    extra = []
    for kind, template in TANF.items():
        snap = rows[rows.kind == template]
        match = (snap.name.str.endswith("total_benefits") if kind == "dollars"
                 else snap.name.str.contains("average_monthly_households", regex=False))
        assert match.all() and (snap.target > 0).all()
        rate = float(np.median(snap.weight / np.sqrt(snap.target)))
        assert rate > 0 and math.isfinite(rate)
        for state in layout.states:
            value = float(controls[kind][state])
            assert value > 0 and math.isfinite(value)
            extra.append(dict(name=f"hhs_acf_tanf.fy2024.{state:02d}.{kind}", state=state, district=0,
                              kind=kind, family="hhs_acf_tanf", aging=1., old_target=value, target=value,
                              weight=rate * math.sqrt(max(value, 1.))))
    result = pd.concat([rows, pd.DataFrame(extra)], ignore_index=True)
    assert result.name.is_unique and len(result) == layout.rows + 2 * len(layout.states)
    return result


def objective(rows, arm):
    assert arm in ("O", "T", "C", "J")
    stop = len(rows) if arm in ("T", "J") else int((~rows.kind.isin(TANF)).sum())
    target = rows.target if arm in ("C", "J") else rows.old_target
    return target.to_numpy(float)[:stop], rows.weight.to_numpy(float)[:stop]
