"""The UK full gate manifest must leave room under the graph schema's string
limit (microcosm#931, microcosm#1815).

``uk.full.gates.preflight`` and ``uk.full.gates.calibrated`` carry the
battery's manifest as one string parameter, and the graph schema refuses a
string longer than its limit. Past the limit no dense or national graph
composes, and the refusal names no gate. This test fails first, while there
is still room, and names the cause.

The parameter is the manifest without each gate's notes
(``gate_battery._gates_binding_payload``): the gate kernels build the
manifest again from the package and compare, and nothing reads a note from
the parameter. The notes were about two thirds of the string. They stay
bound: a report's manifest digest still takes them, and every gate kernel
keys on the packaged resources, the gate declarations among them.
"""

from __future__ import annotations

from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import (
    _gates_binding_payload,
    _gates_manifest_payload,
)
from microcosm.build.uk_runtime.full_gates import uk_full_gate_manifest
from microcosm.build.uk_runtime.solve_scope import (
    UK_GATE_ONLY_RESOURCES,
    UK_POST_SOLVE_RESOURCES,
)
from microcosm.graph import schema as graph_schema
from microcosm.graph.canonical import canonical_json

#: The room the manifest must leave, in characters: about one gate entry of
#: median length with its notes (1,061 characters at bdbaea313).
MINIMUM_ROOM = 1_024


def _manifest() -> str:
    return canonical_json(_gates_binding_payload(uk_full_gate_manifest())).decode()


def test_the_full_gate_manifest_leaves_room_under_the_graph_string_limit() -> None:
    manifest = _manifest()
    room = graph_schema._MAX_STRING - len(manifest)
    assert room >= MINIMUM_ROOM, (
        f"The UK full gate manifest is {len(manifest):,} characters, {room:,} "
        f"under the graph schema's string limit of {graph_schema._MAX_STRING:,} "
        f"and below the {MINIMUM_ROOM:,} this test keeps. Past the limit the "
        "full gate nodes cannot be declared and no dense or national graph "
        "composes. The parameter already leaves the notes out, so shorten a "
        "gate's parameters or carry the manifest by its hash."
    )


def test_the_room_is_measured_on_the_string_the_gate_nodes_carry() -> None:
    """The gate nodes compare their parameter with this string, so the test
    measures what the schema checks."""

    from microcosm.build.uk_runtime import graph_terminal

    source = graph_terminal.__loader__.get_source(graph_terminal.__name__)
    assert (
        "canonical_json(_gates_binding_payload(uk_full_gate_manifest())).decode()"
        in source
    )
    assert "_gates_manifest_payload" not in source


def test_the_parameter_is_the_manifest_without_its_notes() -> None:
    """Every field of every gate but its notes, in the manifest's order, so
    the parameter still states each gate's executable contract in full."""

    gates = uk_full_gate_manifest()
    whole = _gates_manifest_payload(gates)
    bound = _gates_binding_payload(gates)
    assert {key: value for key, value in bound.items() if key != "gates"} == {
        key: value for key, value in whole.items() if key != "gates"
    }
    assert len(bound["gates"]) == len(whole["gates"]) > 0
    for with_notes, without in zip(whole["gates"], bound["gates"], strict=True):
        assert "notes" in with_notes
        assert without == {
            key: value for key, value in with_notes.items() if key != "notes"
        }
    # The notes were most of the string: without them it is under half.
    assert 2 * len(_manifest()) < len(canonical_json(whole).decode())


def test_a_note_still_keys_the_gate_kernels_through_the_packaged_resources() -> None:
    """The gate kernels hash the country's packaged resources: the spine and
    preflight gates the solve fingerprint, the calibrated and national gates
    every resource. The gate declarations are a packaged resource outside
    both sets the solve fingerprint leaves out, so an edit to a note moves
    both fingerprints, and with them every gate kernel's key."""

    spec = load_country_spec("uk")
    assert "checks.json" in spec.resource_hashes
    assert "checks.json" not in UK_GATE_ONLY_RESOURCES | UK_POST_SOLVE_RESOURCES
    excluding_the_gates = spec.fingerprint_excluding({"checks.json"})
    assert excluding_the_gates != spec.fingerprint
    assert excluding_the_gates != spec.fingerprint_excluding(
        UK_GATE_ONLY_RESOURCES | UK_POST_SOLVE_RESOURCES
    )
