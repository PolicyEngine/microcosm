"""Country-neutral mechanics for synthetic firm populations.

A country's firm build draws candidate firms from published band counts,
thins them for speed, calibrates them against a business register and a
tax-registration count, and hands them to a rule engine. The pieces here know
nothing about any country: band edges, band roles, registered counts and rule
engines all arrive as arguments. They come from the UK firm port, which
PolicyEngine/microcosm#1706 rebuilds on them.

- :mod:`.bands`: values drawn inside a band from uniforms the caller supplies;
- :mod:`.thinning`: stratified thinning with exact base weights;
- :mod:`.registration`: the two-universe treatment of a register and a
  tax-registration count, set by a :class:`RegistrationSpec`;
- :mod:`.rules`: the seam to a rule engine, with outputs keyed by firm id;
- :mod:`.engine_inputs`: a rule engine's entity inputs read from source, the
  input-status record a build keeps, and checks of an export against both;
- :mod:`.official_totals`: model totals beside sourced official figures, as a
  diagnostic table that never invents a gap.

A firm-only ``Frame`` now exists: ``EntitySchema.root("firm")``, one entity
and no groups (microcosm#2090, step B1). The rules seam has a ``Frame`` route,
:class:`~.rules.FirmRulesEngine`, which materializes but does not export. The
build still runs on plain arrays and data frames: it calls the array seam, and
the engine-input checks are still separate from ``microcosm.frame.rules``
(``ExportContract``). Folding those in waits for a rules engine with a firm
entity to export to.

Thinning and registration draw from one sequential ``numpy`` generator per
call, not the identity-keyed draws of ``microcosm.build.stochastic_assignment``:
the UK port has to keep the firm-microsim-paper's random streams to stay in
parity with it.
"""

from __future__ import annotations

from .bands import draw_in_band
from .engine_inputs import (
    EXPORTED_INPUT_STATUSES,
    INPUT_STATUSES,
    EntityVariables,
    export_schema_problems,
    input_status_problems,
    read_entity_variables,
)
from .official_totals import (
    INPUT_NOT_POPULATED,
    NO_MODEL_TOTAL,
    NO_OFFICIAL_FIGURE,
    OFFICIAL_FIGURE_SOURCE_COLUMNS,
    ComparisonRow,
    OfficialFigure,
    build_comparison_rows,
    compare_total,
    read_official_figures,
    render_comparison_markdown,
)
from .registration import (
    BAND_ROLES,
    RegistrationSpec,
    assign_scope_and_registration,
    registration_propensity,
    select_to_weighted_target,
)
from .rules import (
    FirmRuleOutputs,
    FirmRules,
    FirmRulesEngine,
    align_rule_outputs,
    weighted_totals,
)
from .thinning import stratified_thin

__all__ = [
    "BAND_ROLES",
    "ComparisonRow",
    "EXPORTED_INPUT_STATUSES",
    "EntityVariables",
    "FirmRuleOutputs",
    "FirmRules",
    "FirmRulesEngine",
    "INPUT_NOT_POPULATED",
    "INPUT_STATUSES",
    "NO_MODEL_TOTAL",
    "NO_OFFICIAL_FIGURE",
    "OFFICIAL_FIGURE_SOURCE_COLUMNS",
    "OfficialFigure",
    "RegistrationSpec",
    "align_rule_outputs",
    "assign_scope_and_registration",
    "build_comparison_rows",
    "compare_total",
    "draw_in_band",
    "export_schema_problems",
    "input_status_problems",
    "read_entity_variables",
    "read_official_figures",
    "registration_propensity",
    "render_comparison_markdown",
    "select_to_weighted_target",
    "stratified_thin",
    "weighted_totals",
]
