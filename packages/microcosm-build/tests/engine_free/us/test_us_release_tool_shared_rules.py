"""The release tool reads its shared US engine rules from the data package.

``microcosm.data.us_engine_variables`` holds the signed-component rule that
scores SOI rows, the population-aggregate formulas a household-batch engine
refuses, and the walker that reads which of them an engine computed; the
household batches (``microcosm.build.us_runtime.household_batches``) read
the last two from it too. The data package cannot import the tool, so the
tool reads all three from there (microcosm#1585). These tests hold the
tool's names to them.
"""

from __future__ import annotations

import pytest

from test_support.microcosm_build.us_post_export_scoring import _load_builder_module


@pytest.fixture(scope="module")
def release_tool():
    return _load_builder_module()


def test_the_release_tool_reads_the_shared_rules(release_tool) -> None:
    from microcosm.data import us_engine_variables

    assert (
        release_tool.US_POPULATION_AGGREGATE_VARIABLES
        is us_engine_variables.POPULATION_AGGREGATE_VARIABLES
    )
    assert release_tool._signed_component is us_engine_variables.signed_component
    assert (
        release_tool._engine_known_periods is us_engine_variables.engine_known_periods
    )
