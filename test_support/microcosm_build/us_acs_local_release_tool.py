"""Loaders for the ACS local release chain's two tools, and the gate battery
the release tool's stages arm.

``tools/`` is not a package, so tests in more than one category load the
tools by path through these helpers.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from test_support.paths import paths_for

_TOOLS = paths_for("microcosm-build").repository / "tools"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tool_module() -> ModuleType:
    """``tools/build_us_acs_local_release.py``, freshly executed."""

    return _load("build_us_acs_local_release")


def load_staging_builder_module() -> ModuleType:
    """``tools/build_us_acs_multispine_base.py``, the staging shim."""

    return _load("build_us_acs_multispine_base")


# ---------------------------------------------------------------------------
# The release tool's gate battery (us/gates.json, scope us_local)
# ---------------------------------------------------------------------------

#: Which stage evaluates each ``us_local`` entry (qa evaluates none). The
#: block location runs only on block_v1 staging.
US_LOCAL_STAGE_ENTRIES: Mapping[str, tuple[str, ...]] = {
    "materialize": (
        "us_local_hours_materialize",
        "us_local_self_employment_identity_materialize",
        "us_local_ssi_medicaid_take_up_materialize",
        "us_local_aca_take_up_materialize",
        "us_local_snap_take_up_materialize",
    ),
    "calibrate": (
        "us_local_hours_calibrate",
        "us_local_self_employment_identity_calibrate",
    ),
    "finalize": (
        "us_local_hours_finalize",
        "us_local_puma_ladder",
        "us_local_block_location",
        "us_local_hours_worked",
        "us_local_take_up",
        "us_local_immigration",
        "us_local_work_disability",
        "us_local_income_transfer",
        "us_local_ssi_disability",
        "us_local_ssi_medicaid_take_up_finalize",
        "us_local_receipt_anchors",
        "us_local_esi_premiums_signal",
        "us_local_esi_premiums_anchor",
        "us_local_spm_units",
        "us_local_reviewed_fill_consumers_finalize",
        "us_local_district_ess_collapse",
    ),
    "package": (
        "us_local_stored_inputs",
        "us_local_work_experience_inputs",
        "us_local_spm_measurement",
        "us_local_hours_package",
        "us_local_self_employment_identity_package",
        "us_local_reviewed_fill_consumers_package",
    ),
}


def passing_self_employment_identity(*_args, **_kwargs):
    """A stand-in for the release tool's ``_require_acs_self_employment_identity``
    in a test whose fixture it does not check.

    A passing verdict, since the gate battery's binding of the check reads
    its result: a stand-in that returns nothing fails the entry closed.
    """

    from microcosm.build.gates import GateResult

    return GateResult(name="acs_self_employment_identity", passed=True)


def _passing_registry():
    """A binding under each check name the ``us_local`` entries name, with
    which every entry passes on no evidence."""

    from microcosm.build.gate_battery import FunctionBinding
    from microcosm.build.gates import GateResult
    from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest

    entries = us_scoped_gate_manifest("us_local").gates
    keys = frozenset(key for entry in entries for key in entry.parameters)

    def passing_binding(check: str) -> FunctionBinding:
        return FunctionBinding(
            check,
            lambda **_: GateResult(name=check, passed=True),
            parameter_keys=keys,
        )

    return {
        check: passing_binding(check) for check in {entry.gate for entry in entries}
    }


def save_passing_local_gate_outcomes(
    checkpoint_dir: Path | str,
    stages: Iterable[str] = ("materialize", "calibrate", "finalize"),
    *,
    block_v1: bool = False,
) -> None:
    """Save, under ``checkpoint_dir``, the gate outcomes ``stages`` save when
    every gate they evaluate passes, as each stage process would.

    A test that runs a later stage on a checkpoint whose earlier stages it
    never ran calls it, since a full build cannot ship without them.
    ``block_v1`` is the staging's location rule: on legacy staging finalize
    does not evaluate the block location.
    """

    from microcosm.build.gate_battery import EvidenceContext
    from microcosm.build.us_runtime.gate_enforcement import (
        USGateEnforcement,
        gate_battery_report_path,
        stage_outcomes_path,
    )
    from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest
    from microcosm.data.contract import US_LOCAL_RELEASE_ID

    for stage in stages:
        battery = USGateEnforcement(
            us_scoped_gate_manifest("us_local"),
            scope="us_local",
            release_id=US_LOCAL_RELEASE_ID,
            report_path=gate_battery_report_path(checkpoint_dir, "us_local"),
            registry=_passing_registry(),
            release_candidate=True,
            conditions={"staging_location_rule_block_v1": block_v1},
        )
        battery.evaluate(
            [
                entry_id
                for entry_id in US_LOCAL_STAGE_ENTRIES[stage]
                if block_v1 or entry_id != "us_local_block_location"
            ],
            EvidenceContext(),
        )
        battery.save_outcomes(stage_outcomes_path(checkpoint_dir, stage))


@contextmanager
def armed_local_gate_battery(
    tool: ModuleType,
    directory: Path | str,
    *,
    release_candidate: bool = False,
    block_v1: bool = False,
    waivers: Mapping[str, tuple[str, ...]] | None = None,
) -> Iterator[object]:
    """Arm a ``us_local`` gate battery over ``tool``'s gates, for a test that
    calls one of its gate sites outside the stage that arms one.

    A sample build by default, so an entry the call gives no evidence does
    not stop it; its report goes under ``directory``. Each entry is
    evaluated once per battery, so a test that calls a site again arms a
    new one.
    """

    from microcosm.build.check_registry import check_bindings
    from microcosm.build.us_runtime.gate_enforcement import (
        USGateEnforcement,
        active_gate_enforcement,
        gate_battery_report_path,
    )
    from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest

    gates = us_scoped_gate_manifest("us_local")
    battery = USGateEnforcement(
        gates,
        scope="us_local",
        release_id=tool.US_LOCAL_RELEASE_ID,
        report_path=gate_battery_report_path(directory, "us_local"),
        registry=check_bindings(
            "us", checks={entry.gate for entry in gates.gates}, tool=vars(tool)
        ),
        release_candidate=release_candidate,
        conditions={"staging_location_rule_block_v1": block_v1},
        waivers=waivers,
    )
    with active_gate_enforcement(battery):
        yield battery
