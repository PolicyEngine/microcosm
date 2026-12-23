"""Synthetic SCF contributors for source, pool and release tests."""

import pandas as pd

from microcosm.build.us_runtime.scf_retirement import (
    SCF_RETIREMENT_SOURCE_COLUMNS,
    extract_scf_retirement_donor,
)


def retirement_donor(
    *, roth_dc_share: float = 0.15, full_extract: object = None
) -> pd.DataFrame:
    """Cover the age groups, earnings types and two exclusions with one table.

    It stands in for ``load_scf_retirement_donor`` and reads no file.
    """

    common = dict.fromkeys(SCF_RETIREMENT_SOURCE_COLUMNS, 0.0)
    common.update(yy1=1, x42001=500, x8021=1, x4106=1, x8022=35)
    plan = dict(x4201=1, x11001=2, x11040=1, x11042=400, x11043=6)
    ira = dict(x6791=1, x6792=600, x6447=1, x6553=300)
    rows = [
        plan,
        plan | ira | dict(x8022=45, x4106=2),
        plan | ira | dict(x8022=55, x6444=1, x6551=300),
        ira | dict(x8022=25, x4106=0),
        ira | dict(x3605=1),
        plan | dict(x11043=-7),
    ]
    raw = pd.DataFrame(
        [common | fields | {"y1": i} for i, fields in enumerate(rows, 1)]
    )
    return extract_scf_retirement_donor(raw, roth_dc_share=roth_dc_share)
