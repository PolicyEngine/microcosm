"""The US engine rules the release tool and the household batches share,
and the git blob hash upload compares Hub files with.

They lived in ``microcosm.data.compatibility_recertification`` while the
recertification scorer shared them; Microcosm no longer makes
recertifications, so they live in ``microcosm.data.us_engine_variables`` and
``microcosm.data.build_folder_manifests``. The names are imported inside each
test so a missing module fails that test, not the file's collection.
"""

from __future__ import annotations

from itertools import combinations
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


def test_signed_component_keeps_net_losses_on_the_net_income_lines() -> None:
    """Historic Table 2 and the district file net losses against income on
    these lines (microcosm#1228). Table 1.4's rental income leg takes the
    positive part, as its other income legs do."""
    from microcosm.data.us_engine_variables import (
        SOI_NET_INCOME_LESS_LOSS_VARIABLES,
        signed_component,
    )

    values = np.array([-5.0, 0.0, 7.0])
    assert SOI_NET_INCOME_LESS_LOSS_VARIABLES == {
        "business_net_income_less_loss",
        "partnership_and_s_corp_net_income_less_loss",
        "rent_and_royalty_net_income_less_loss",
    }
    for concept in SOI_NET_INCOME_LESS_LOSS_VARIABLES:
        assert signed_component(values, concept).tolist() == [-5.0, 0.0, 7.0]
    assert signed_component(values, "rent_and_royalty_net_income").tolist() == [
        0.0,
        0.0,
        7.0,
    ]


@pytest.mark.parametrize(
    "missing",
    [
        "files_return_for_aca_ptc",
        "would_file_taxes_voluntarily",
        "takes_up_aca_if_eligible",
    ],
)
def test_soi_filer_inputs_are_required(missing) -> None:
    """SOI rows count filing units only (microcosm#1644), so an engine
    without the filing variable, or a tax-unit table without one of the
    two filing flags, is refused by name."""
    from microcosm.data.us_engine_variables import (
        ACA_PRICE_RESPONSE_INPUTS,
        SOI_FILER_INPUTS,
        SOI_FILER_VARIABLE,
        require_soi_filer_inputs,
    )

    assert SOI_FILER_VARIABLE == "files_return_for_aca_ptc"
    system = SimpleNamespace(variables={SOI_FILER_VARIABLE} - {missing})
    columns = {*SOI_FILER_INPUTS, *ACA_PRICE_RESPONSE_INPUTS} - {missing}
    tax_units = SimpleNamespace(columns=columns)
    with pytest.raises(RuntimeError, match=rf"{missing}(.|\n)*#1644") as error:
        require_soi_filer_inputs(system, tax_units)
    if missing in SOI_FILER_INPUTS:
        message = str(error.value)
        assert "--soi-population all-tax-units" in message
        assert "score_us_fiscal_targets.py" in message
        assert "score_us_release_head_to_head.py" in message
        assert "audit_us_ctc_line19_proxies.py" in message
        assert "score_us_state_files.py" not in message


def test_soi_filers_require_all_or_none_of_the_aca_price_response_inputs() -> None:
    from microcosm.data.us_engine_variables import (
        ACA_PRICE_RESPONSE_INPUTS,
        SOI_FILER_INPUTS,
        SOI_FILER_VARIABLE,
        require_soi_filer_inputs,
    )

    system = SimpleNamespace(variables={SOI_FILER_VARIABLE})
    assert len(ACA_PRICE_RESPONSE_INPUTS) == 4
    for size in range(len(ACA_PRICE_RESPONSE_INPUTS) + 1):
        for subset in combinations(ACA_PRICE_RESPONSE_INPUTS, size):
            tax_units = SimpleNamespace(columns={*SOI_FILER_INPUTS, *subset})
            missing = [name for name in ACA_PRICE_RESPONSE_INPUTS if name not in subset]
            if subset and missing:
                with pytest.raises(
                    RuntimeError, match=f"or none; it lacks {', '.join(missing)}.*#1644"
                ):
                    require_soi_filer_inputs(system, tax_units)
            else:
                require_soi_filer_inputs(system, tax_units)


def _engine(aggregates, known, **links):
    """A fake engine defining ``aggregates`` and holding ``known`` periods."""

    def get_holder(name):
        if name not in aggregates:
            raise KeyError(name)
        return SimpleNamespace(get_known_periods=lambda: known.get(name, []))

    return SimpleNamespace(get_holder=get_holder, **links)


def test_engine_known_periods_walks_every_engine_it_reaches() -> None:
    """The walk covers branches, as the release tool and the household
    batches need, and raises on a variable an engine does not define."""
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


def _emptied_engine(counts=None):
    """A branch as policyengine-us leaves it: nothing held, no holder to ask, and
    still the count core gave it, if any."""

    def get_holder(name):
        raise AttributeError("tax_benefit_system")

    return SimpleNamespace(
        get_holder=get_holder, populations={}, branches={}, _calculation_counts=counts
    )


def _counts(*records):
    """Core's report of the formulas an engine and its branches ran."""
    names = ("variable", "period", "branch", "formula_runs")
    formulas = [dict(zip(names, record, strict=True)) for record in records]
    return SimpleNamespace(to_dict=lambda: {"formulas": formulas, "caches": []})


def test_engine_known_periods_reads_an_emptied_branch_from_the_count() -> None:
    """A branch emptied after a formula read it still counts what it computed
    (PolicyEngine/policyengine-us#12747), and its own live branches are walked."""
    from microcosm.data.us_engine_variables import engine_known_periods

    aggregates = ("household_income_decile", "medicaid_slcsp_state_denominator")
    counts = _counts(
        ("household_income_decile", "2024", "temporary", 1),
        # Asked for and answered from what the branch inherited.
        ("medicaid_slcsp_state_denominator", "2024", "temporary", 0),
        ("income_tax", "2024", "temporary", 1),
    )
    emptied = _emptied_engine(counts)
    emptied.branches["kept"] = _engine(
        aggregates, {"medicaid_slcsp_state_denominator": [2023]}
    )
    root = _engine(
        aggregates,
        {},
        _target_materialization_branches=[emptied],
        _target_materialization_counts=counts,
    )

    assert engine_known_periods(root, aggregates) == {
        ("household_income_decile", "2024"),
        ("medicaid_slcsp_state_denominator", "2023"),
    }


def test_engine_known_periods_refuses_an_emptied_engine_it_cannot_read() -> None:
    """Without the count nothing says what an emptied branch computed, and an
    emptied engine never passes for one that computed nothing."""
    from microcosm.data.us_engine_variables import engine_known_periods

    aggregates = ("household_income_decile",)
    root = _engine(aggregates, {}, branches={"temporary": _emptied_engine()})
    with pytest.raises(RuntimeError, match="emptied before it was checked"):
        engine_known_periods(root, aggregates)
    with pytest.raises(AttributeError):
        engine_known_periods(_emptied_engine(), aggregates)
