"""microcosm.frame: the kernel of the microcosm stack.

One datatype — the :class:`Frame`, a weighted sampling frame of entity
tables — holding explicit linkage, typed weights with conservation
invariants, and per-person strata; weighted accounting computed on it; the
US unit-structure operator that assembles it; and the :class:`RulesEngine`
protocol rules engines adapt to.
"""

from microcosm.frame.accounting import (
    gini,
    groupby_wsum,
    wmean,
    wmedian,
    wquantile,
    wsum,
)
from microcosm.frame.bundle import (
    CONSERVE_MASS,
    DEFAULT_STRATUM,
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.materialize import (
    PyTablesBooleanMaterialization,
    engine_tables,
    materialize_nullable_booleans_for_pytables,
    nullable_boolean_values_and_mask,
    put_frame_table,
    read_frame_table,
    table_with_weights,
)
from microcosm.frame.rules import ExportContract, RulesEngine
from microcosm.frame.scaling import ScaleFactor, SignedScale, apply_scale
from microcosm.frame.schema import EntitySchema, LinkSpec, VariableMetadata
from microcosm.frame.shared_columns import (
    SharedColumnChangedError,
    check_shared_columns,
)
from microcosm.frame.units import (
    MICROUNIT_REQUIRED_COLUMNS,
    TAX_UNIT_FILING_STATUS_COLUMN,
    US_GROUP_ENTITIES,
    US_SCHEMA,
    assign_us_unit_structure,
)
from microcosm.frame.weights import (
    MassChange,
    MassChangeRecord,
    WeightKind,
    Weights,
    assert_kind_transition,
)

__version__ = "0.1.0"

__all__ = [
    "CONSERVE_MASS",
    "DEFAULT_STRATUM",
    "MICROUNIT_REQUIRED_COLUMNS",
    "TAX_UNIT_FILING_STATUS_COLUMN",
    "US_GROUP_ENTITIES",
    "US_SCHEMA",
    "EntitySchema",
    "ExportContract",
    "Frame",
    "LinkSpec",
    "MassChange",
    "MassChangeRecord",
    "PyTablesBooleanMaterialization",
    "RulesEngine",
    "ScaleFactor",
    "SharedColumnChangedError",
    "SignedScale",
    "VariableMetadata",
    "WeightKind",
    "Weights",
    "assert_kind_transition",
    "apply_scale",
    "assign_us_unit_structure",
    "check_shared_columns",
    "copy_for_pandas_writes",
    "engine_tables",
    "fragmentation_warnings_silenced",
    "gini",
    "groupby_wsum",
    "materialize_nullable_booleans_for_pytables",
    "nullable_boolean_values_and_mask",
    "put_frame_table",
    "read_frame_table",
    "table_with_weights",
    "wmean",
    "wmedian",
    "wquantile",
    "wsum",
]
