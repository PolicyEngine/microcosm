"""The declared target sets of the US releases (microcosm#1728).

``us/spec/target_sets.yaml`` declares what each US product calibrates to in each
mode: the national release (``tools/build_us_fiscal_refresh_release.py``,
``--target-surface``) and the ACS local release
(``tools/build_us_acs_local_release.py``, ``--soi-mode``). The shared reader
and selector are in :mod:`microcosm.calibrate.target_sets`; this module names
the US file, products, predicates and rules. The file also declares the US
level rule, which gives every US target its geography level; the UK declares
its rule the same way, in ``uk/spec/target_sets.yaml`` (microcosm#1759).

The US level rule is closed: a compiled target has one of the declared levels.
The check runs once, where the targets are compiled
(:func:`require_declared_us_target_levels`, at the end of
``fiscal_targets.compile_us_fiscal_target_registry``), so a target at an
unknown level stops a build before the build spends any compute. Every later
step reads a level with :func:`us_target_level`, which does not refuse.

The file is a typed resource of the US spec bundle (kind ``target_sets``):
the spec engine reads it strictly, checks it against
``target_sets.schema.json`` and keeps its descriptions and rationales apart
from its content, which is part of the bundle's ``spec_sha256``. It is
written by hand: the constants-era code never held it, so
``tools/generate_us_bundle_from_constants.py`` does not write it.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from microcosm.calibrate.target_sets import (
    TargetSetDeclaration,
    TargetSetDeclarations,
    load_target_set_declarations,
    require_declared_levels,
)

__all__ = [
    "CONGRESSIONAL_DISTRICT_PREDICATE",
    "LOCAL_PRODUCT",
    "NATIONAL_PRODUCT",
    "US_TARGET_SETS_RESOURCE",
    "require_declared_us_target_levels",
    "us_target_level",
    "us_target_set_declaration",
    "us_target_set_declarations",
    "us_target_sets_path",
]

US_TARGET_SETS_RESOURCE = "spec/target_sets.yaml"
NATIONAL_PRODUCT = "national"
LOCAL_PRODUCT = "local"
#: The predicate the national ``national_state`` mode excludes by: the shared
#: congressional-district classifier
#: (``microcosm.data.us_critical_targets.is_congressional_district_target``).
CONGRESSIONAL_DISTRICT_PREDICATE = "congressional_district"


def us_target_sets_path() -> Path:
    return Path(str(files("microcosm.build.us").joinpath(US_TARGET_SETS_RESOURCE)))


@lru_cache(maxsize=1)
def us_target_set_declarations() -> TargetSetDeclarations:
    """The packaged US declarations, read and checked once.

    The shared bundle declares the baseline. Add the same optional state
    TANF clause after SSA in every local mode before validating the result.
    This keeps the national bundle and its field inventory unchanged.
    """

    # Imported here: the country spec module is large, and this module is
    # imported by modules that the country spec's own imports reach.
    from microcosm.build.country_spec import load_country_target_sets

    document = load_country_target_sets("us")
    if document is None:  # pragma: no cover - the package declares the resource
        raise RuntimeError("The US package declares no target_sets resource.")
    local = next(p for p in document["products"] if p["id"] == LOCAL_PRODUCT)
    for mode in local["modes"]:
        clauses = mode["compiled"]
        after_ssa = [c["id"] for c in clauses].index("ssa") + 1
        clauses.insert(
            after_ssa,
            {
                "id": "tanf",
                "families": ["hhs_acf_tanf"],
                "levels": ["state"],
                "metadata": {"state_fips": {"present": True}},
                "left_out_levels": [
                    {"level": "country", "rationale": "The US total has no state."}
                ],
                "rationale": "Fit FY2024 cash assistance and average monthly families.",
            },
        )
    return load_target_set_declarations(document)


def us_target_set_declaration(product: str, mode: str) -> TargetSetDeclaration:
    return us_target_set_declarations().declaration(product, mode)


def require_declared_us_target_levels(specs: Iterable[Any]) -> None:
    """Refuse the compiled US targets whose level the level rule refuses.

    The US compile calls this as its last step. One error lists every family
    and level that the rule does not accept: a level outside the declared
    ones, a target with no level, or two level keys that disagree.

    Raises:
        microcosm.calibrate.target_sets.TargetLevelError: If the rule refuses
            one or more targets.
    """

    require_declared_levels(
        us_target_set_declarations().level_rule,
        specs,
        what="compiled US targets",
    )


def us_target_level(spec: Any) -> str:
    """A US target's geography level, read by the keys of the declared rule.

    It does not check the level: :func:`require_declared_us_target_levels`
    does that where the targets are compiled. For a compiled target the two
    agree. A row that a tool makes for the solve alone (for example a
    selection-mass protection row) has no level and reads as ``"unspecified"``.
    """

    return us_target_set_declarations().level_rule.read(spec)
