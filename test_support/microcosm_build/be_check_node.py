"""One run of Belgium's check node over a small synthetic population.

:func:`be_check_node_context` gives ``gates.battery@1`` what the transport
graph gives ``be.gates.terminal``: the check document, its digest, the
person and household tables with calibrated household weights, and the
calibration diagnostics. The document is ``be/checks.json`` as commit
``2bd58a14c`` holds it, saved in ``tests/fixtures/be_checks_2bd58a14c.json``;
``tests/fixtures/be_check_node_report_2bd58a14c.json`` holds the bytes that
commit's kernel returns for this context as ``gate_report``, the kernel's one
output then. The outcomes are of every status an entry evaluated by a node
that reached its stage can have: passed, failed, ``evidence_absent`` and
``not_applicable``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import numpy as np
import pandas as pd

from microcosm.build.transport.artifact_types import (
    DIAGNOSTICS_TYPE,
    KERNEL_OUTPUTS,
)
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.graph import (
    ArtifactInput,
    ArtifactOutput,
    ArtifactValue,
    KernelContext,
    Node,
    NumericScope,
)
from microcosm.graph.canonical import canonical_json
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").package / "tests" / "fixtures"
#: ``be/checks.json`` at ``2bd58a14c``.
CHECKS_FILE = FIXTURES / "be_checks_2bd58a14c.json"
#: The ``gate_report`` that commit's kernel returns for this context.
REPORT_FILE = FIXTURES / "be_check_node_report_2bd58a14c.json"

ENTITIES = ("person", "household")
_PERIOD = 2026


def _frame() -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.arange(6, dtype=np.int64),
            "person_household_id": np.repeat(np.arange(3, dtype=np.int64), 2),
            # One negative age fails nonnegative_columns.
            "age": np.asarray([34, 5, 71, -1, 45, 17], dtype=np.int64),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": np.arange(3, dtype=np.int64),
            "source_household_id": np.asarray([11, 12, 13], dtype=np.int64),
        }
    )
    strata = pd.Series(["BE"] * len(person), index=person.index, dtype=object)
    return Frame(
        {"person": person, "household": household},
        EntitySchema(person_entity="person", group_entities=("household",)),
        {
            "household": Weights(
                np.asarray([1250.5, 980.25, 2010.0], dtype=np.float64),
                WeightKind.CALIBRATED,
            )
        },
        strata.rename("stratum"),
        metadata={"time_period": str(_PERIOD)},
    )


def _diagnostics() -> dict[str, object]:
    rows = (
        ("demography", "population_be1", 0.01, 1000.0, 1010.0),
        ("fiscal_income", "net_income_be", 0.2, 500.0, 600.0),
    )
    return {
        "schema_version": 8,
        "targets": [
            {
                "name": f"{name}@{_PERIOD}",
                "target_name": name,
                "period": _PERIOD,
                "relative_error": error,
                "target": target,
                "final_estimate": estimate,
                "registry": {"family": family},
            }
            for family, name, error, target, estimate in rows
        ],
    }


def be_check_node(document: Mapping[str, object], *, sha256: str) -> Node:
    """``be.gates.terminal`` with ``document`` as its check document."""

    return Node(
        "be.gates.terminal",
        "gates.battery@1",
        population="be.terminal",
        params={
            "entities": ENTITIES,
            "weight_entity": "household",
            "country": "be",
            "gates": canonical_json(dict(document)).decode("utf-8"),
            "gates_sha256": sha256,
            "phase": "build.end",
            "release_candidate": False,
        },
        artifact_inputs=(
            ArtifactInput(
                "diagnostics",
                "be.calibration.diagnostics",
                "diagnostics",
                DIAGNOSTICS_TYPE,
            ),
        ),
        artifact_outputs=tuple(
            ArtifactOutput(name, type_)
            for name, type_ in KERNEL_OUTPUTS["gates.battery@1"].items()
        ),
    )


def be_check_node_context() -> KernelContext:
    """The context the kernel is run with; the document is ``CHECKS_FILE``."""

    content = CHECKS_FILE.read_bytes()
    node = be_check_node(
        json.loads(content), sha256=hashlib.sha256(content).hexdigest()
    )
    frame = _frame()
    diagnostics = canonical_json(_diagnostics())
    return KernelContext(
        node=node,
        tables={entity: frame.table(entity) for entity in ENTITIES},
        weights={"household": frame.weights_for("household")},
        strata=frame.strata,
        params=node.params,
        rng=np.random.default_rng(0),
        artifacts={
            "diagnostics": ArtifactValue(
                payload=diagnostics,
                type=DIAGNOSTICS_TYPE,
                key="d" * 64,
                producer_key="e" * 64,
                numerics=NumericScope(),
            )
        },
    )
