import keyword
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.frame.adapters import policyengine_us as module

_EXPECTED_IN_STATE = frozenset(
    "AL AK AZ AR CA CO CT DC DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN "
    "MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA "
    "WV WI WY PR VI".split()
)
_EXPECTED_PUF = frozenset(
    "e02000 e26270 e19200 e18500 e19800 e20400 e20100 e00700 e03270 e24515 "
    "e03300 e07300 e62900 e32800 e87530 e03240 e01100 e01200 e24518 e09900 "
    "e27200 e03290 e58990 e03230 e11200 e07260 e07240 e03220 p08000 e03400 "
    "e09800 e09700 e03500 e87521".split()
)
_EXPECTED_STATE_MFS = frozenset(
    "ar_standard_deduction ar_itemized_deductions ar_taxable_income ar_agi "
    "dc_taxable_income de_standard_deduction de_itemized_deductions "
    "de_taxable_income de_agi ia_standard_deduction ia_itemized_deductions "
    "ia_taxable_income ia_agi ky_standard_deduction ky_itemized_deductions "
    "ky_taxable_income ms_standard_deduction ms_itemized_deductions "
    "ms_taxable_income mt_agi mt_standard_deduction mt_itemized_deductions "
    "mt_taxable_income".split()
)
# policyengine-us 2.x installs spm-calculator's measurement variables into the
# default system through ``build_policyengine_variables``. Seven are
# formula-owned. ``is_household_spouse`` is an ordinary input leaf, and
# ``is_spm_independent_minor_role`` is one too despite carrying the head/spouse
# fallback formula: ``policyengine_us.spm.DATASET_SOURCE_INPUTS`` declares it
# source-deliverable ("a population producer must retain its observed
# boolean"), and the audit snapshot records that declaration.
_EXPECTED_SPM_FORMULA_OWNED = frozenset(
    "spm_measurement_adults "
    "spm_measurement_children spm_unit_geographic_adjustment "
    "spm_unit_reference_spm_threshold spm_unit_spm_threshold "
    "spm_unit_spm_threshold_housing_portion "
    "spm_unit_unadjusted_spm_threshold".split()
)
_EXPECTED_SPM_INPUTS = frozenset(
    {"is_household_spouse", "is_spm_independent_minor_role"}
)
# policyengine-us 2.239.23 declares this input as a subclass of
# ``spm_unit_assets``, not of ``Variable``, so the snapshot records it.
_EXPECTED_OK_CCS_INPUTS = frozenset({"ok_ccs_certified_assets"})


def _write_variable_source(
    root: Path, source: str, *, name: str = "variables.py"
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(source)


def _installed_package() -> tuple[object, Path]:
    try:
        package = module.distribution("policyengine-us")
    except module.PackageNotFoundError:
        pytest.skip("requires the policyengine-us [us] extra")
    return package, Path(package.locate_file("policyengine_us"))


def _installed_spm_package() -> tuple[object, Path]:
    try:
        package = module.distribution("spm-calculator")
    except module.PackageNotFoundError:  # pragma: no cover - engine extra
        pytest.skip("requires the policyengine-us [us] extra")
    return package, Path(package.locate_file("spm_calculator"))


def _generated_sources(root: Path) -> dict[str, object]:
    """Keyword arguments naming both audited distributions at ``root``."""

    package, _installed_root = _installed_package()
    spm_package, _installed_spm_root = _installed_spm_package()
    return {
        "version": package.version,
        "spm_package_root": root / "spm_calculator",
        "spm_version": spm_package.version,
    }


def _copy_generated_sources(root: Path) -> tuple[object, Path]:
    package, installed_root = _installed_package()
    _spm_package, installed_spm_root = _installed_spm_package()
    copies = [
        (installed_root, root, module._GENERATED_SOURCE_SHA256),
        (
            installed_spm_root,
            root / "spm_calculator",
            module._GENERATED_SPM_SOURCE_SHA256,
        ),
    ]
    for source_root, target_root, digests in copies:
        for relative_path in digests:
            source = source_root / relative_path
            target = target_root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    return package, root


def test_source_index_classifies_leaf_and_formula_mutations(tmp_path: Path) -> None:
    _write_variable_source(
        tmp_path,
        """
class source_leaf(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR

class future_formula(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR

    def formula_2025(person, period, parameters):
        return 0

class aggregate_formula(Variable):
    value_type = bool
    entity = TaxUnit
    definition_period = MONTH
    adds = ["source_leaf"]
""",
    )

    indexed = module._index_policyengine_us_variable_sources(tmp_path)

    assert not indexed["source_leaf"].formula_owned
    assert indexed["future_formula"].formula_owned
    assert not indexed["future_formula"].computed_at(2024)
    assert indexed["future_formula"].computed_at(2025)
    assert indexed["aggregate_formula"].always_computed
    assert indexed["aggregate_formula"].metadata.entity == "tax_unit"
    assert indexed["aggregate_formula"].metadata.dtype == "bool"
    assert indexed["aggregate_formula"].metadata.period == "month"


def test_source_index_rejects_duplicate_variable_classes(tmp_path: Path) -> None:
    source = """
class duplicate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
"""
    _write_variable_source(tmp_path, source, name="first.py")
    _write_variable_source(tmp_path, source, name="second.py")

    with pytest.raises(RuntimeError, match="Duplicate.*duplicate"):
        module._index_policyengine_us_variable_sources(tmp_path)


def test_source_index_rejects_dynamic_required_metadata(tmp_path: Path) -> None:
    _write_variable_source(
        tmp_path,
        """
class dynamic_metadata(Variable):
    value_type = choose_value_type()
    entity = Person
    definition_period = YEAR
""",
    )

    with pytest.raises(RuntimeError, match="dynamic.*value_type"):
        module._index_policyengine_us_variable_sources(tmp_path)


def test_source_index_reads_static_units(tmp_path: Path) -> None:
    _write_variable_source(
        tmp_path,
        """
class dollars(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = USD

class share(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = PERCENT

class hours(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = "hour"

class unitless(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR

class explicit_none(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    unit = None
""",
    )

    indexed = module._index_policyengine_us_variable_sources(tmp_path)

    assert {name: definition.unit for name, definition in indexed.items()} == {
        "dollars": "currency-USD",
        "share": "/1",
        "hours": "hour",
        "unitless": None,
        "explicit_none": None,
    }


@pytest.mark.parametrize("unit", ["choose_unit()", "GBP", "1", "Unit.USD"])
def test_source_index_rejects_unsupported_unit_metadata(
    tmp_path: Path, unit: str
) -> None:
    _write_variable_source(
        tmp_path,
        f"""
class unsupported_unit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = {unit}
""",
    )

    with pytest.raises(RuntimeError, match="unsupported unit metadata"):
        module._index_policyengine_us_variable_sources(tmp_path)


def _indexed_unit(unit_source: str) -> str | None:
    """Index one variable class whose ``unit`` assignment is ``unit_source``."""

    with TemporaryDirectory() as directory:
        root = Path(directory)
        _write_variable_source(
            root,
            f"""
class sampled_unit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = {unit_source}
""",
        )
        return module._index_policyengine_us_variable_sources(root)["sampled_unit"].unit


@settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(unit=st.text())
def test_source_index_reads_any_string_unit_verbatim(unit: str) -> None:
    assert _indexed_unit(repr(unit)) == unit


@settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    name=st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,15}", fullmatch=True).filter(
        lambda name: not keyword.iskeyword(name) and name not in {"USD", "PERCENT"}
    )
)
def test_source_index_refuses_any_other_unit_name(name: str) -> None:
    with pytest.raises(RuntimeError, match="unsupported unit metadata"):
        _indexed_unit(name)


def test_generated_snapshot_covers_the_pinned_default_system() -> None:
    package, package_root = _installed_package()
    spm_package, spm_package_root = _installed_spm_package()
    generated = module._index_policyengine_us_generated_variable_sources(
        package_root,
        version=package.version,
        spm_package_root=spm_package_root,
        spm_version=spm_package.version,
    )
    formula_owned = (
        _EXPECTED_IN_STATE
        | _EXPECTED_STATE_MFS
        | {"mi_surtax"}
        | _EXPECTED_SPM_FORMULA_OWNED
    )

    inputs = _EXPECTED_PUF | _EXPECTED_SPM_INPUTS | _EXPECTED_OK_CCS_INPUTS
    assert set(generated) == formula_owned | inputs
    assert len(generated) == 121
    assert {name for name, item in generated.items() if item.formula_owned} == (
        formula_owned
    )
    assert {
        name for name, item in generated.items() if not item.formula_owned
    } == inputs

    expected_metadata = {
        "AK": ("household", "bool", "year"),
        "e00700": ("person", "float", "year"),
        "ar_agi": ("tax_unit", "float", "year"),
        "mi_surtax": ("tax_unit", "float", "year"),
        # ETERNITY roles are point-in-time state, not annual flows, and the
        # measurement counts are integers; the snapshot carries the period and
        # dtype per group rather than assuming year/float.
        "is_household_spouse": ("person", "bool", "point"),
        "is_spm_independent_minor_role": ("person", "bool", "point"),
        "spm_measurement_adults": ("spm_unit", "int", "year"),
        "spm_unit_spm_threshold": ("spm_unit", "float", "year"),
        "ok_ccs_certified_assets": ("spm_unit", "float", "month"),
    }
    for name, expected in expected_metadata.items():
        metadata = generated[name].metadata
        assert (metadata.entity, metadata.dtype, metadata.period) == expected

    index = module.PolicyEngineUSVariableMetadataIndex()
    assert len(index._definitions) == 9_169
    assert len(index.variables()) == 1_837
    assert len(index.formula_owned_outputs(index._definitions)) == 7_332
    assert index.formula_owned_outputs(["AK", "e00700", "ar_agi", "mi_surtax"]) == {
        "AK",
        "ar_agi",
        "mi_surtax",
    }
    # The SPM thresholds are formula-owned outputs: policyengine-us 2.0.0
    # rejects them as stored dataset inputs, and the export contract must
    # never carry them.
    assert index.formula_owned_outputs(
        [
            "spm_unit_spm_threshold",
            "is_household_spouse",
            "is_spm_independent_minor_role",
        ]
    ) == {"spm_unit_spm_threshold"}


@pytest.mark.parametrize(
    "relative_path",
    [
        *((path, False) for path in module._GENERATED_SOURCE_SHA256),
        *((path, True) for path in module._GENERATED_SPM_SOURCE_SHA256),
    ],
    ids=lambda item: ("spm:" if item[1] else "") + item[0],
)
def test_generated_snapshot_fails_closed_on_source_mutation(
    tmp_path: Path,
    relative_path: tuple[str, bool],
) -> None:
    path, is_spm = relative_path
    _package, package_root = _copy_generated_sources(tmp_path)
    root = package_root / "spm_calculator" if is_spm else package_root
    source = root / path
    source.write_bytes(source.read_bytes() + b"\n# metadata audit mutation\n")

    with pytest.raises(RuntimeError, match="source changed without a metadata audit"):
        module._index_policyengine_us_generated_variable_sources(
            package_root,
            **_generated_sources(package_root),
        )


def test_generated_snapshot_fails_closed_on_missing_source(tmp_path: Path) -> None:
    _package, package_root = _copy_generated_sources(tmp_path)
    (package_root / "system.py").unlink()

    with pytest.raises(RuntimeError, match="source is unavailable"):
        module._index_policyengine_us_generated_variable_sources(
            package_root,
            **_generated_sources(package_root),
        )


def test_generated_snapshot_fails_closed_on_unreviewed_version(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="has not been audited"):
        module._index_policyengine_us_generated_variable_sources(
            tmp_path,
            version="1.764.7",
            spm_package_root=tmp_path,
            spm_version=module._GENERATED_SPM_SOURCE_VERSION,
        )


def test_generated_snapshot_fails_closed_on_unreviewed_spm_version(
    tmp_path: Path,
) -> None:
    """A new spm-calculator alone can add a formula-owned SPM output."""

    package, package_root = _installed_package()
    with pytest.raises(RuntimeError, match="spm-calculator version"):
        module._index_policyengine_us_generated_variable_sources(
            package_root,
            version=package.version,
            spm_package_root=tmp_path,
            spm_version="0.3.1",
        )


def test_installed_index_distinguishes_absent_extra_from_broken_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class _BrokenDistribution:
        version = module._GENERATED_SOURCE_VERSION

        @staticmethod
        def locate_file(path: str) -> Path:
            return tmp_path / path

    module._installed_policyengine_us_variable_sources.cache_clear()
    monkeypatch.setattr(module, "distribution", lambda _name: _BrokenDistribution())
    with pytest.raises(RuntimeError, match="source tree is unavailable"):
        module._installed_policyengine_us_variable_sources()
    module._installed_policyengine_us_variable_sources.cache_clear()

    def _missing_distribution(_name: str) -> None:
        raise module.PackageNotFoundError("policyengine-us")

    monkeypatch.setattr(module, "distribution", _missing_distribution)
    with pytest.raises(ImportError, match="requires the 'policyengine-us' package"):
        module._installed_policyengine_us_variable_sources()
    module._installed_policyengine_us_variable_sources.cache_clear()


_MIGRATED_SOCIAL_SECURITY = frozenset(
    {
        "social_security_retirement",
        "social_security_disability",
        "social_security_survivors",
        "social_security_dependents",
    }
)


def test_engine_migrated_social_security_names_are_storable_inputs() -> None:
    """policyengine-us migrates the four public components to ``_reported``.

    Their classes have formulas, but the engine moves a stored component to
    its ``_reported`` source, so each is a storable input on its own and a
    formula-owned column next to its ``_reported`` input.
    """

    _installed_package()
    index = module.PolicyEngineUSVariableMetadataIndex()

    assert index._migrated_inputs == _MIGRATED_SOCIAL_SECURITY
    assert _MIGRATED_SOCIAL_SECURITY <= set(index.variables())
    assert {f"{name}_reported" for name in _MIGRATED_SOCIAL_SECURITY} <= set(
        index.variables()
    )
    assert not index.formula_owned_outputs(_MIGRATED_SOCIAL_SECURITY)
    # The total stays formula-owned.
    assert index.formula_owned_outputs(["social_security"]) == {"social_security"}

    import pandas as pd

    alone = {"person": pd.DataFrame({"social_security_retirement": [1.0]})}
    both = {
        "person": pd.DataFrame(
            {
                "social_security_retirement": [1.0],
                "social_security_retirement_reported": [1.0],
            }
        )
    }
    assert index._engine_computed_columns(alone, period=2024) == set()
    assert index._engine_computed_columns(both, period=2024) == {
        "social_security_retirement"
    }


def test_migrated_input_declaration_is_read_without_the_engine(tmp_path: Path) -> None:
    assert module._policyengine_us_migrated_inputs(tmp_path) == frozenset()

    declaration = tmp_path / module._MIGRATED_INPUTS_MODULE
    declaration.parent.mkdir(parents=True)
    declaration.write_text(
        'OTHER = "x"\nSOCIAL_SECURITY_COMPONENTS = ("first", "second")\n',
        encoding="utf-8",
    )
    assert module._policyengine_us_migrated_inputs(tmp_path) == {"first", "second"}

    declaration.write_text("OTHER = 1\n", encoding="utf-8")
    assert module._policyengine_us_migrated_inputs(tmp_path) == frozenset()

    declaration.write_text(
        "SOCIAL_SECURITY_COMPONENTS = tuple(name for name in NAMES)\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="not a literal collection"):
        module._policyengine_us_migrated_inputs(tmp_path)

    declaration.write_text("SOCIAL_SECURITY_COMPONENTS = (1, 2)\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="collection of variable names"):
        module._policyengine_us_migrated_inputs(tmp_path)


def test_a_migrated_name_conflicts_only_with_its_own_reported_input() -> None:
    migrated = frozenset({"first", "second"})

    assert module._migrated_input_conflicts(migrated, {"first", "second"}) == set()
    assert module._migrated_input_conflicts(
        migrated, {"first", "first_reported", "second_reported"}
    ) == {"first"}
