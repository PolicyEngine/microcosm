"""The US engine rules the release tool and the household batches share,
and the git blob hash upload compares Hub files with.

They lived in ``microcosm.data.compatibility_recertification`` while the
recertification scorer shared them; Microcosm no longer makes
recertifications, so they live in ``microcosm.data.us_engine_variables`` and
``microcosm.data.build_folder_manifests``. The names are imported inside each
test so a missing module fails that test, not the file's collection.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def test_engine_helpers_live_in_us_engine_variables() -> None:
    from microcosm.data.build_folder_manifests import git_blob_sha1
    from microcosm.data.us_engine_variables import (
        POPULATION_AGGREGATE_VARIABLES,
        engine_known_periods,
        signed_component,
    )

    assert "household_income_decile" in POPULATION_AGGREGATE_VARIABLES
    assert callable(engine_known_periods)
    assert callable(signed_component)
    # `printf 'hello\n' | git hash-object --stdin`
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_signed_component_scores_soi_rows_as_the_release_tool_does() -> None:
    from microcosm.data.us_engine_variables import signed_component

    values = np.array([-5.0, 0.0, 7.0])
    assert signed_component(values, "income_tax").tolist() == [0.0, 0.0, 7.0]
    assert signed_component(values, "adjusted_gross_income").tolist() == [
        -5.0,
        0.0,
        7.0,
    ]
    assert signed_component(values, "estate_losses").tolist() == [5.0, 0.0, 0.0]
    assert signed_component(values, "capital_gains_losses").tolist() == [
        0.0,
        0.0,
        7.0,
    ]


def _engine(aggregates, known, **links):
    """A fake engine defining ``aggregates`` and holding ``known`` periods."""

    def get_holder(name):
        if name not in aggregates:
            raise KeyError(name)
        return SimpleNamespace(get_known_periods=lambda: known.get(name, []))

    return SimpleNamespace(
        get_holder=get_holder,
        tax_benefit_system=SimpleNamespace(variables=set(aggregates)),
        **links,
    )


def test_engine_known_periods_walks_every_engine_it_reaches() -> None:
    """With its defaults, as the release tool and the household batches call
    it, the walk covers branches and raises on a variable an engine does not
    define."""
    from microcosm.data.us_engine_variables import engine_known_periods

    aggregates = ("household_income_decile", "medicaid_slcsp_state_denominator")
    branch = _engine(aggregates, {"household_income_decile": [2025]})
    root = _engine(
        aggregates,
        {"medicaid_slcsp_state_denominator": [2024]},
        branches={"b": branch},
    )

    assert engine_known_periods(root, aggregates) == {
        ("household_income_decile", "2025"),
        ("medicaid_slcsp_state_denominator", "2024"),
    }
    with pytest.raises(KeyError):
        engine_known_periods(root, (*aggregates, "undefined"))
