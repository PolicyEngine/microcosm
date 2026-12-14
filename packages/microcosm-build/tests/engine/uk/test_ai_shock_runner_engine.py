"""Engine-facing smoke test for the AI shock runner.

A full engine run needs a real UK H5 dataset (licensed, not in the repo), so
this asserts the importable surface with policyengine_uk installed.
"""

from __future__ import annotations


def test_engine_smoke():
    import policyengine_uk  # noqa: F401

    from microcosm.build.uk_runtime.ai_shock_runner import run_ai_shock_analysis

    assert callable(run_ai_shock_analysis)
