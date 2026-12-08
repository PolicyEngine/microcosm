"""The UK full gate manifest must leave room under the graph schema's string
limit (microcosm#931).

``uk.full.gates.preflight`` and ``uk.full.gates.calibrated`` carry the whole
battery's serialized manifest as one string parameter, and the graph schema
refuses a string longer than its limit. Past the limit no dense or national
graph composes, and the refusal names no gate. This test fails first, while
there is still room, and names the cause.
"""

from __future__ import annotations

from microcosm.build.gate_battery import _gates_manifest_payload
from microcosm.build.uk_runtime.full_gates import uk_full_gate_manifest
from microcosm.graph import schema as graph_schema
from microcosm.graph.canonical import canonical_json

#: The room the manifest must leave, in characters: about one gate entry of
#: median length (1,061 characters at bdbaea313).
MINIMUM_ROOM = 1_024


def _manifest() -> str:
    return canonical_json(_gates_manifest_payload(uk_full_gate_manifest())).decode()


def test_the_full_gate_manifest_leaves_room_under_the_graph_string_limit() -> None:
    manifest = _manifest()
    room = graph_schema._MAX_STRING - len(manifest)
    assert room >= MINIMUM_ROOM, (
        f"The UK full gate manifest is {len(manifest):,} characters, {room:,} "
        f"under the graph schema's string limit of {graph_schema._MAX_STRING:,} "
        f"and below the {MINIMUM_ROOM:,} this test keeps. Past the limit the "
        "full gate nodes cannot be declared and no dense or national graph "
        "composes. Shorten a gate's notes, or carry the manifest by its hash "
        "(microcosm#931)."
    )


def test_the_room_is_measured_on_the_string_the_gate_nodes_carry() -> None:
    """The gate nodes compare their parameter with this string, so the test
    measures what the schema checks."""

    from microcosm.build.uk_runtime import graph_terminal

    source = graph_terminal.__loader__.get_source(graph_terminal.__name__)
    assert (
        "canonical_json(_gates_manifest_payload(uk_full_gate_manifest())).decode()"
        in source
    )
