"""Release policy for transport donor profiles."""

from collections.abc import Mapping, Sequence

from microcosm.frame.transport import parse_donor_profile
from microcosm.graph import Node

from .unit_declarations import CREATE_REFS

# These fills may be used for measurement runs only.
MEASUREMENT_ONLY_DONOR_FILLS = frozenset(
    {("zero_rent_in_rented_tenure", "draw_from_paying_renters")}
)

# The population carries the selected fills through structural transforms.
MEASUREMENT_ONLY_DONOR_FILLS_METADATA = "measurement_only_donor_fills"


def measurement_only_donor_fills(choices: Mapping[str, object]) -> tuple[str, ...]:
    """Name the measurement-only fills selected by a profile or its receipt."""
    return tuple(
        sorted(
            f"{field}: {value}"
            for field, value in MEASUREMENT_ONLY_DONOR_FILLS
            if choices.get(field) == value
        )
    )


def check_measurement_only_donor_fills(nodes: Sequence[Node]) -> None:
    """Refuse release batteries when a resolved donor profile is measurement-only."""
    release_batteries = [
        node.id
        for node in nodes
        if node.kernel == "gates.battery@1"
        and node.params.get("release_candidate") is True
    ]
    if not release_batteries:
        return
    for node in nodes:
        if "donor_profile" not in node.params:
            continue
        profile = parse_donor_profile(node.params["donor_profile"])
        fills = measurement_only_donor_fills(profile.choices)
        if fills:
            label = "CREATE" if node.kernel in CREATE_REFS else "Node"
            raise ValueError(
                f"{label} {node.id!r} selects measurement-only donor fills "
                f"{', '.join(fills)}. Batteries {release_batteries} must set "
                "release_candidate to false."
            )
