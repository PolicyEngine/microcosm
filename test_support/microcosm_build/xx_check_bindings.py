"""Bindings for the made-up country ``xx`` of the shared runner tests.

A runner given no registry used four bindings before each country's checks
came from the check registry. The runner tests still run their manifests on
those four: three of the shared checks, and the fit weight audit over the
fits' weight records alone.
"""

from __future__ import annotations

from microcosm.build.check_registry import shared_check_bindings
from microcosm.build.gate_battery import FunctionBinding, GateBinding
from microcosm.build.gates import weights_audit_gate

#: The shared checks the runner bound when given no registry.
_SHARED_CHECKS = ("column_implication", "input_mass_parity", "tail_concentration")


def xx_check_bindings() -> dict[str, GateBinding]:
    """A new mapping of the four bindings, by check name."""

    shared = shared_check_bindings()
    return {
        **{name: shared[name] for name in _SHARED_CHECKS},
        "weights_audit": FunctionBinding(
            name="weights_audit",
            gate=weights_audit_gate,
            parameter_keys=frozenset({"allowed_unweighted"}),
            artifact_arguments={"fit_records": "fit_weight_records"},
        ),
    }
