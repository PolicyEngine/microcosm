"""One transport operation resolves each reference-profile selection once.

Resolving a spec's reference profiles copies, adjusts and re-validates every
reference row; the packaged NZ spec takes about a second per resolution, and
one activation check used to resolve it 157 times. Inside a top-level
transport operation the spec does not change, so each (spec, selection) pair
resolves once and later reads reuse it. Outside an operation, and in the next
operation, reads resolve again.
"""

from __future__ import annotations

import copy

import pytest

from microcosm.build.transport import cli, compose
from microcosm.build.transport.compose import TransportGraphConfig
from microcosm.graph import Owned
from test_support.microcosm_build.reference_factor_transport import (
    factor_transport_fixture,
)


class _ReadsFinishedError(Exception):
    """Ends an entry point once the reads under test have run."""


@pytest.fixture
def profiled_spec(tmp_path) -> dict[str, object]:
    *_, spec = factor_transport_fixture(tmp_path)
    return spec


@pytest.fixture
def resolved_selections(monkeypatch) -> list[dict]:
    """Every selection the resolver is asked for, in call order."""

    selections: list[dict] = []
    resolve = compose.resolve_reference_profiles

    def recording_resolve(*args, **kwargs):
        selections.append(dict(args[2]))
        return resolve(*args, **kwargs)

    monkeypatch.setattr(compose, "resolve_reference_profiles", recording_resolve)
    return selections


def _read_references_twice(spec) -> None:
    compose.transport_resource(spec, "target_references")
    compose.transport_resource(spec, "target_references")


def _first_target_label(spec) -> str:
    references = compose.transport_resource(spec, "target_references")
    first_name = references["target_references"][0]["name"]
    return references["hierarchy"]["target_labels"][first_name]


def _relabel_first_target(spec, label: str) -> None:
    base = spec["resources"]["target_references"]
    base["hierarchy"]["target_labels"][base["target_references"][0]["name"]] = label


def test_reads_outside_an_operation_resolve_every_time(
    profiled_spec, resolved_selections
):
    _read_references_twice(profiled_spec)

    assert resolved_selections == [{}, {}]


def test_reads_inside_an_operation_resolve_each_selection_once(
    profiled_spec, resolved_selections
):
    with compose.shared_reference_profile_views():
        _read_references_twice(profiled_spec)
        compose.reference_profile_views(profiled_spec)
        compose.transport_resource(
            profiled_spec,
            "target_references",
            profile_selection={"index": "central"},
        )
        compose.transport_resource(
            profiled_spec,
            "target_references",
            profile_selection={"index": "central"},
        )

    assert resolved_selections == [{}, {"index": "central"}]


def test_an_edited_copy_inside_the_operation_resolves_its_own_view(
    profiled_spec, resolved_selections
):
    with compose.shared_reference_profile_views():
        original_label = _first_target_label(profiled_spec)
        edited = copy.deepcopy(profiled_spec)
        _relabel_first_target(edited, "Edited label")

        assert _first_target_label(edited) == "Edited label"
        assert _first_target_label(profiled_spec) == original_label

    assert resolved_selections == [{}, {}]


def test_the_next_operation_sees_an_edit_made_between_operations(
    profiled_spec, resolved_selections
):
    with compose.shared_reference_profile_views():
        _first_target_label(profiled_spec)
    _relabel_first_target(profiled_spec, "Edited between operations")
    with compose.shared_reference_profile_views():
        assert _first_target_label(profiled_spec) == "Edited between operations"

    assert resolved_selections == [{}, {}]


def test_a_nested_operation_reuses_the_outer_operations_views(
    profiled_spec, resolved_selections
):
    with compose.shared_reference_profile_views():
        compose.transport_resource(profiled_spec, "target_references")
        with compose.shared_reference_profile_views():
            compose.transport_resource(profiled_spec, "target_references")
        compose.transport_resource(profiled_spec, "target_references")

    assert resolved_selections == [{}]


def test_a_failed_resolution_is_not_kept(profiled_spec, monkeypatch):
    attempts = []

    def refusing_resolve(*args, **kwargs):
        attempts.append(args[2])
        raise ValueError("refused")

    monkeypatch.setattr(compose, "resolve_reference_profiles", refusing_resolve)
    with compose.shared_reference_profile_views():
        for _ in range(2):
            with pytest.raises(ValueError, match="refused"):
                compose.transport_resource(profiled_spec, "target_references")

    assert len(attempts) == 2


def _activation(spec) -> None:
    compose.validate_transport_activation(spec)


def _composition(spec) -> None:
    compose.compose_transport_graph(
        spec,
        TransportGraphConfig(
            engine_refs={}, create_outputs=(Owned("person", "age", "int64"),)
        ),
    )


def _build_preparation(spec) -> None:
    cli.prepare_transport_build(spec, sources={})


@pytest.mark.parametrize(
    ("entry_point", "module", "first_step"),
    [
        (_activation, compose, "reference_profile_views"),
        (_composition, compose, "validate_transport_activation"),
        (_build_preparation, cli, "_require_current_run_factors"),
    ],
    ids=["activation", "composition", "build_preparation"],
)
def test_each_entry_point_shares_views_across_its_reads(
    profiled_spec, resolved_selections, monkeypatch, entry_point, module, first_step
):
    def reads_then_stops(spec, *args, **kwargs):
        _read_references_twice(spec)
        raise _ReadsFinishedError

    monkeypatch.setattr(module, first_step, reads_then_stops)
    with pytest.raises(_ReadsFinishedError):
        entry_point(profiled_spec)

    assert resolved_selections == [{}]
