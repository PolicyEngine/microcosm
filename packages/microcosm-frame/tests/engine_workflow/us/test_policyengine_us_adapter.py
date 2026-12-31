"""PolicyEngine-US adapter behavior against the real engine.

The whole module skips when ``policyengine_us`` is not installed (it is not
a workspace dependency; install via ``microcosm-frame[policyengine]`` to run
these).
"""

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import (  # noqa: E402
    US_SCHEMA,
    ExportContract,
    Frame,
    WeightKind,
    Weights,
    wsum,
)
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine  # noqa: E402


@pytest.fixture(scope="module")
def adapter() -> PolicyEngineUSEngine:
    return PolicyEngineUSEngine()


@pytest.fixture
def us_bundle() -> Frame:
    """Two households (a married couple, a single filer) with full US linkage."""
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "person_household_id": [1, 1, 2],
            "person_tax_unit_id": [1, 1, 2],
            "person_spm_unit_id": [1, 1, 2],
            "person_family_id": [1, 1, 2],
            "person_marital_unit_id": [1, 1, 2],
            "age": [40.0, 38.0, 33.0],
            "employment_income_before_lsr": [70_000.0, 30_000.0, 48_000.0],
        }
    )
    group = lambda name: pd.DataFrame({f"{name}_id": [1, 2]})  # noqa: E731
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": [1, 2], "state_fips": [6, 36]}),
        "tax_unit": group("tax_unit"),
        "spm_unit": group("spm_unit"),
        "family": group("family"),
        "marital_unit": group("marital_unit"),
    }
    weights = {
        "household": Weights(values=np.array([1500.0, 900.0]), kind=WeightKind.DESIGN)
    }
    return Frame(tables, US_SCHEMA, weights)


@pytest.fixture
def us_bundle_with_person_and_household_weights(us_bundle: Frame) -> Frame:
    """US Frame whose two typed weight vectors test the household export pin."""

    return Frame(
        {name: us_bundle.table(name) for name in us_bundle.entities},
        US_SCHEMA,
        {
            "person": Weights(
                values=np.array([1500.0, 1500.0, 900.0]),
                kind=WeightKind.DESIGN,
            ),
            "household": us_bundle.weights_for("household"),
        },
    )


class TestVariableMetadata:
    def test_entity_dtype_period(self, adapter) -> None:
        meta = adapter.variable_metadata("employment_income")
        assert meta.entity == "person"
        assert meta.dtype == "float"
        assert meta.period == "year"
        assert adapter.variable_metadata("household_net_income").entity == "household"

    def test_enum_variable_reports_str_dtype(self, adapter) -> None:
        assert adapter.variable_metadata("filing_status").dtype == "str"

    def test_unknown_variable_is_named(self, adapter) -> None:
        with pytest.raises(ValueError, match="not_a_variable"):
            adapter.variable_metadata("not_a_variable")

    def test_variables_lists_inputs_not_outputs(self, adapter) -> None:
        names = adapter.variables()
        assert "employment_income_before_lsr" in names
        assert "employment_income" not in names  # adds-owned output
        assert "partnership_income" in names
        assert "s_corp_income" in names
        assert "partnership_self_employment_net_earnings" in names
        assert "partnership_s_corp_income" not in names
        assert "in_nyc" not in names
        assert "ssi" not in names  # formula-owned output
        assert "spm_unit_capped_work_childcare_expenses" not in names
        assert "income_tax" not in names  # formula-owned output

    def test_default_values_cover_scalar_bool_and_enum_inputs(self, adapter) -> None:
        defaults = adapter.default_values(
            [
                "weekly_hours_worked_before_lsr",
                "takes_up_snap_if_eligible",
                "ssn_card_type",
                "employment_income_before_lsr",
            ]
        )
        # PE-US 1.794.3 changed the missing-hours input default from 40 to 0.
        assert defaults["weekly_hours_worked_before_lsr"] == 0
        assert defaults["takes_up_snap_if_eligible"] is True
        # Enum defaults come back as the stored member name.
        assert defaults["ssn_card_type"] == "CITIZEN"
        assert defaults["employment_income_before_lsr"] == 0

    def test_default_values_skip_unknown_and_formula_owned_names(self, adapter) -> None:
        defaults = adapter.default_values(
            ["HRSWK", "not_a_variable", "income_tax", "snap"]
        )
        assert defaults == {}

    def test_formula_owned_outputs_flags_computed_names(self, adapter) -> None:
        # A requested output set mixing engine input leaves with formula-owned
        # aggregates: only the formula-owned names come back, so a caller can
        # reject them without maintaining a hand-written blocklist.
        flagged = adapter.formula_owned_outputs(
            [
                "employment_income_before_lsr",  # input leaf
                "qualified_dividend_income",  # input leaf
                "income_tax",  # formula (direct)
                "ssi",  # formula (mapping)
                "employment_income",  # adds-owned aggregate
                "self_employed_pension_contribution_ald",  # formula-owned ALD
            ]
        )
        assert flagged == {
            "income_tax",
            "ssi",
            "employment_income",
            "self_employed_pension_contribution_ald",
        }

    def test_formula_owned_outputs_flags_compat_aggregates(self, adapter) -> None:
        # The dividend/social-security/partnership aggregates the adapter refuses
        # to persist even when a published wheel still reports them as inputs.
        flagged = adapter.formula_owned_outputs(
            [
                "dividend_income",
                "social_security",
                "partnership_s_corp_income",
                "employment_income_before_lsr",
            ]
        )
        assert flagged == {
            "dividend_income",
            "social_security",
            "partnership_s_corp_income",
        }

    def test_formula_owned_outputs_ignores_unknown_names(self, adapter) -> None:
        # A name the engine does not know cannot be classified as formula-owned
        # here; the export/enum guards own unknown columns.
        assert adapter.formula_owned_outputs(["not_a_variable"]) == set()

    def test_formula_owned_outputs_is_disjoint_from_inputs(self, adapter) -> None:
        # The derived rejection set and the input surface partition the engine's
        # variables: nothing the engine accepts as an input is ever flagged.
        inputs = set(adapter.variables())
        flagged = adapter.formula_owned_outputs(inputs)
        assert flagged == set()


class TestMaterialize:
    def test_engine_tables_materializes_only_pinned_household_weights(
        self,
        adapter,
        us_bundle_with_person_and_household_weights,
    ) -> None:
        bundle = us_bundle_with_person_and_household_weights

        tables = adapter._engine_tables(bundle)

        assert "person" in bundle.weighted_entities
        assert "person_weight" not in tables["person"].columns
        np.testing.assert_array_equal(
            tables["household"]["household_weight"].to_numpy(),
            bundle.weights_for("household").values,
        )

    def test_materializes_row_aligned_arrays(self, adapter, us_bundle) -> None:
        results = adapter.materialize(
            us_bundle,
            ["employment_income", "household_net_income"],
            period=2024,
        )
        assert results["employment_income"].shape == (us_bundle.n("person"),)
        np.testing.assert_allclose(
            results["employment_income"], [70_000.0, 30_000.0, 48_000.0]
        )
        assert results["household_net_income"].shape == (us_bundle.n("household"),)

    def test_a_caller_owned_engine_gives_materializes_arrays(
        self, adapter, us_bundle
    ) -> None:
        """A caller that must check or release the engine builds it itself.

        ``materialize`` is these two calls, so the byte comparison checks the
        split's contract, not main's code; the comparison with main's
        ``materialize`` is microcosm-build's other-health byte-identity test.
        The engine holds the period alone.
        """

        variables = ["employment_income", "household_net_income", "aca_ptc"]
        expected = adapter.materialize(us_bundle, variables, period=2024)
        simulation = adapter.build_microsimulation(us_bundle, 2024)
        assert simulation.dataset.years == [2024]
        actual = adapter.calculate_variables(
            simulation, us_bundle, variables, period=2024
        )

        assert list(actual) == variables
        for name in variables:
            assert actual[name].dtype == expected[name].dtype, name
            assert actual[name].tobytes() == expected[name].tobytes(), name


class TestWriteDataset:
    def test_round_trips_and_carries_household_weight(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        from policyengine_us.data import USSingleYearDataset

        path = tmp_path / "bundle.h5"
        adapter.write_dataset(us_bundle, path, period=2024)
        reloaded = USSingleYearDataset(file_path=str(path))
        assert reloaded.household["household_weight"].tolist() == [1500.0, 900.0]
        assert reloaded.person["employment_income_before_lsr"].tolist() == [
            70_000.0,
            30_000.0,
            48_000.0,
        ]

    def test_missing_required_column_blocks_the_write(
        self, us_bundle, tmp_path
    ) -> None:
        contract = ExportContract(
            required=("definitely_absent_column",),
            forbidden=(),
            optional=(),
            formula_owned_excluded=(),
        )
        gated = PolicyEngineUSEngine(contract=contract)
        path = tmp_path / "gated.h5"
        with pytest.raises(ValueError, match="definitely_absent_column"):
            gated.write_dataset(us_bundle, path, period=2024)
        assert not path.exists()

    def test_forbidden_column_blocks_the_write(self, us_bundle, tmp_path) -> None:
        contract = ExportContract(
            required=(),
            forbidden=("employment_income_before_lsr",),
            optional=(),
            formula_owned_excluded=(),
        )
        gated = PolicyEngineUSEngine(contract=contract)
        path = tmp_path / "gated.h5"
        with pytest.raises(ValueError, match="employment_income_before_lsr"):
            gated.write_dataset(us_bundle, path, period=2024)
        assert not path.exists()

    def test_formula_owned_columns_block_the_write(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["ssi"] = [12_000.0, 0.0, 0.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "formula_blocked.h5"
        with pytest.raises(ValueError, match="ssi"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_adds_owned_columns_block_the_write(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["employment_income"] = [70_000.0, 30_000.0, 48_000.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "adds_owned_blocked.h5"
        with pytest.raises(ValueError, match="employment_income"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_redundant_dividend_total_blocks_the_write(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["qualified_dividend_income"] = [100.0, 0.0, 40.0]
        person["non_qualified_dividend_income"] = [25.0, 0.0, 10.0]
        person["dividend_income"] = [125.0, 0.0, 50.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "formula_blocked.h5"
        with pytest.raises(ValueError, match="dividend_income"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_dividend_leaf_inputs_round_trip_without_total(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        from policyengine_us.data import USSingleYearDataset

        person = us_bundle.person.copy()
        person["qualified_dividend_income"] = [100.0, 0.0, 40.0]
        person["non_qualified_dividend_income"] = [25.0, 0.0, 10.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "dividend_leaves.h5"
        adapter.write_dataset(rebuilt, path, period=2024)
        reloaded = USSingleYearDataset(file_path=str(path))
        assert reloaded.person["qualified_dividend_income"].tolist() == [
            100.0,
            0.0,
            40.0,
        ]
        assert reloaded.person["non_qualified_dividend_income"].tolist() == [
            25.0,
            0.0,
            10.0,
        ]
        assert "dividend_income" not in reloaded.person.columns
        assert "ordinary_dividend_income" not in reloaded.person.columns

    def test_redundant_social_security_total_blocks_the_write(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["social_security_retirement"] = [10_000.0, 0.0, 5_000.0]
        person["social_security_disability"] = [0.0, 2_000.0, 0.0]
        person["social_security_survivors"] = [0.0, 0.0, 0.0]
        person["social_security_dependents"] = [0.0, 0.0, 0.0]
        person["social_security"] = [10_000.0, 2_000.0, 5_000.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "social_security_aggregate.h5"
        with pytest.raises(ValueError, match="social_security"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_partnership_s_corp_leaf_inputs_round_trip(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        from policyengine_us.data import USSingleYearDataset

        person = us_bundle.person.copy()
        person["partnership_income"] = [1_500.0, 0.0, 400.0]
        person["s_corp_income"] = [500.0, 0.0, 100.0]
        person["partnership_self_employment_net_earnings"] = [900.0, 0.0, 250.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "partnership_s_corp_inputs.h5"
        adapter.write_dataset(rebuilt, path, period=2024)
        reloaded = USSingleYearDataset(file_path=str(path))
        assert reloaded.person["partnership_income"].tolist() == [1_500.0, 0.0, 400.0]
        assert reloaded.person["s_corp_income"].tolist() == [500.0, 0.0, 100.0]
        assert "partnership_s_corp_income" not in reloaded.person.columns
        assert reloaded.person["partnership_self_employment_net_earnings"].tolist() == [
            900.0,
            0.0,
            250.0,
        ]

    def test_partnership_s_corp_aggregate_blocks_the_write(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["partnership_s_corp_income"] = [2_000.0, 0.0, 500.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "partnership_s_corp_aggregate.h5"
        with pytest.raises(ValueError, match="partnership_s_corp_income"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_enum_domain_column_blocks_raw_source_codes(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["race"] = [0, 1, 10]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "enum_blocked.h5"
        with pytest.raises(ValueError, match="enum-domain.*race"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_enum_domain_names_round_trip_for_true_input(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        from policyengine_us.data import USSingleYearDataset

        household = us_bundle.table("household").copy()
        household["tenure_type"] = ["RENTED", "OWNED_WITH_MORTGAGE"]
        rebuilt = Frame(
            {
                name: (household if name == "household" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "enum_valid.h5"
        adapter.write_dataset(rebuilt, path, period=2024)
        reloaded = USSingleYearDataset(file_path=str(path))
        assert reloaded.household["tenure_type"].tolist() == [
            "RENTED",
            "OWNED_WITH_MORTGAGE",
        ]

    def test_in_nyc_formula_owned_column_blocks_the_write(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        household = us_bundle.table("household").copy()
        household["in_nyc"] = [False, True]
        rebuilt = Frame(
            {
                name: (household if name == "household" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "formula_blocked.h5"
        with pytest.raises(ValueError, match="in_nyc"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_spm_unit_formula_owned_column_blocks_the_write(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        spm_unit = us_bundle.table("spm_unit").copy()
        spm_unit["spm_unit_capped_work_childcare_expenses"] = [3_000.0, 0.0]
        rebuilt = Frame(
            {
                name: (spm_unit if name == "spm_unit" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "formula_blocked.h5"
        with pytest.raises(ValueError, match="spm_unit_capped_work_childcare_expenses"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_contract_listed_formula_owned_columns_still_block_the_write(
        self, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["ssi"] = [12_000.0, 0.0, 0.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )
        adapter = PolicyEngineUSEngine(
            contract=ExportContract(
                required=(),
                forbidden=(),
                optional=(),
                formula_owned_excluded=("ssi",),
            )
        )

        path = tmp_path / "formula_blocked.h5"
        with pytest.raises(ValueError, match="ssi"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_contract_formula_owned_exclusion_blocks_non_engine_column(
        self, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["legacy_formula_output"] = [1.0, 0.0, 1.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )
        adapter = PolicyEngineUSEngine(
            contract=ExportContract(
                required=(),
                forbidden=(),
                optional=(),
                formula_owned_excluded=("legacy_formula_output",),
            )
        )

        path = tmp_path / "contract_formula_blocked.h5"
        with pytest.raises(ValueError, match="legacy_formula_output"):
            adapter.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_future_formula_does_not_block_current_period_input(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        from policyengine_us.data import USSingleYearDataset

        person = us_bundle.person.copy()
        person["weeks_worked"] = [52, 26, 40]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )

        path = tmp_path / "future_formula_input.h5"
        adapter.write_dataset(rebuilt, path, period=2024)

        reloaded = USSingleYearDataset(file_path=str(path))
        assert reloaded.person["weeks_worked"].tolist() == [52, 26, 40]

    def test_closed_contract_blocks_unexpected_columns(
        self, us_bundle, tmp_path
    ) -> None:
        person = us_bundle.person.copy()
        person["internal_bookkeeping"] = [1.0, 0.0, 1.0]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )
        gated = PolicyEngineUSEngine(
            contract=ExportContract(
                required=(),
                forbidden=(),
                optional=("age", "employment_income", "state_fips"),
                formula_owned_excluded=(),
                closed=True,
            )
        )

        path = tmp_path / "closed.h5"
        with pytest.raises(ValueError, match="internal_bookkeeping"):
            gated.write_dataset(rebuilt, path, period=2024)
        assert not path.exists()

    def test_defaults_broadcast_onto_owning_entity(self, us_bundle, tmp_path) -> None:
        from policyengine_us.data import USSingleYearDataset

        contract = ExportContract(
            required=("takes_up_snap_if_eligible",),
            forbidden=(),
            optional=(),
            formula_owned_excluded=(),
        )
        defaulted = PolicyEngineUSEngine(
            contract=contract, defaults={"takes_up_snap_if_eligible": True}
        )
        path = tmp_path / "defaulted.h5"
        defaulted.write_dataset(us_bundle, path, period=2024)
        reloaded = USSingleYearDataset(file_path=str(path))
        meta = PolicyEngineUSEngine().variable_metadata("takes_up_snap_if_eligible")
        assert meta.entity == "spm_unit"
        assert reloaded.spm_unit["takes_up_snap_if_eligible"].all()

    def test_non_h5_path_is_rejected(self, adapter, us_bundle, tmp_path) -> None:
        with pytest.raises(ValueError, match=r"\.h5"):
            adapter.write_dataset(us_bundle, tmp_path / "bundle.csv", period=2024)


_SOCIAL_SECURITY_COMPONENTS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
)


def _stored_person_columns(path) -> list[str]:
    """The person table's column names, as the H5 stores them."""

    from microcosm.data.stored_inputs import h5_stored_tables

    return list(h5_stored_tables(path)["person"])


def _write_tables(tables: dict[str, pd.DataFrame], path, *, period: int) -> None:
    """Write entity tables under their own names, as an earlier release did."""

    from microcosm.frame.materialize import put_frame_table

    with pd.HDFStore(path, mode="w") as store:
        for name, table in tables.items():
            put_frame_table(
                store, name, table, preferred_format="table", data_columns=True
            )
        store.put("_time_period", pd.Series([period]), format="table")


def _three_household_bundle() -> Frame:
    """A retired couple, a widow and a disabled parent with a child, each
    household receiving a different Social Security amount."""

    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5],
            "person_household_id": [1, 1, 2, 3, 3],
            "person_tax_unit_id": [1, 1, 2, 3, 3],
            "person_spm_unit_id": [1, 1, 2, 3, 3],
            "person_family_id": [1, 1, 2, 3, 3],
            "person_marital_unit_id": [1, 1, 2, 3, 4],
            "age": [68.0, 66.0, 74.0, 48.0, 12.0],
            "employment_income_before_lsr": [0.0, 12_000.0, 0.0, 0.0, 0.0],
            "social_security_retirement": [21_000.0, 9_000.0, 0.0, 0.0, 0.0],
            "social_security_disability": [0.0, 0.0, 0.0, 16_800.0, 0.0],
            "social_security_survivors": [0.0, 0.0, 19_200.0, 0.0, 0.0],
            "social_security_dependents": [0.0, 0.0, 0.0, 0.0, 4_200.0],
        }
    )
    tables = {
        "person": person,
        "household": pd.DataFrame(
            {"household_id": [1, 2, 3], "state_fips": [6, 36, 48]}
        ),
        "tax_unit": pd.DataFrame({"tax_unit_id": [1, 2, 3]}),
        "spm_unit": pd.DataFrame({"spm_unit_id": [1, 2, 3]}),
        "family": pd.DataFrame({"family_id": [1, 2, 3]}),
        "marital_unit": pd.DataFrame({"marital_unit_id": [1, 2, 3, 4]}),
    }
    weights = {
        "household": Weights(
            values=np.array([1_200.0, 800.0, 400.0]), kind=WeightKind.DESIGN
        )
    }
    return Frame(tables, US_SCHEMA, weights)


def _with_person_columns(bundle: Frame, columns: dict[str, list[float]]) -> Frame:
    person = bundle.person.copy()
    for name, values in columns.items():
        person[name] = values
    return Frame(
        {
            name: (person if name == "person" else bundle.table(name))
            for name in bundle.entities
        },
        US_SCHEMA,
        {"household": bundle.weights_for("household")},
    )


class TestMigratedSocialSecurityInputs:
    """Microcosm's build code names the four Social Security amounts by their
    old names; every table the adapter hands policyengine-us, and every file it
    writes, names them ``<name>_reported``
    (:mod:`microcosm.data.us_stored_names`).

    The old names have formulas in policyengine-us, so the adapter lists them
    as storable inputs from Microcosm's own list, not from the engine's.
    """

    def test_the_adapter_lists_microcosm_s_four_names(self, adapter) -> None:
        from microcosm.data.us_stored_names import REPORTED_SOCIAL_SECURITY_NAMES
        from microcosm.frame.adapters.policyengine_us import (
            PolicyEngineUSVariableMetadataIndex,
        )

        migrated = adapter._migrated_inputs()
        assert migrated == set(REPORTED_SOCIAL_SECURITY_NAMES)
        assert migrated == set(_SOCIAL_SECURITY_COMPONENTS)
        assert PolicyEngineUSVariableMetadataIndex()._migrated_inputs == migrated

    def test_components_and_their_sources_are_storable_inputs(self, adapter) -> None:
        names = set(adapter.variables())
        for component in _SOCIAL_SECURITY_COMPONENTS:
            assert component in names
            assert f"{component}_reported" in names
        assert adapter.formula_owned_outputs(_SOCIAL_SECURITY_COMPONENTS) == set()
        assert adapter.formula_owned_outputs(["social_security"]) == {"social_security"}

    def test_components_have_their_declared_defaults_like_other_inputs(
        self, adapter
    ) -> None:
        # The input surface and the default surface agree: a pool that fills
        # a missing input cell finds a default for every listed input.
        defaults = adapter.default_values(
            [*_SOCIAL_SECURITY_COMPONENTS, "social_security"]
        )
        assert defaults == dict.fromkeys(_SOCIAL_SECURITY_COMPONENTS, 0)
        inputs = adapter.variables()
        assert set(adapter.default_values(inputs)) <= set(inputs)

    def test_a_component_stored_under_its_public_name_reaches_the_engine(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        amounts = [10_000.0, 0.0, 5_000.0]
        bundle = _with_person_columns(
            us_bundle,
            {
                "social_security_retirement": amounts,
                "social_security_disability": [0.0, 2_000.0, 0.0],
                "social_security_survivors": [0.0, 0.0, 0.0],
                "social_security_dependents": [0.0, 0.0, 0.0],
            },
        )

        path = tmp_path / "components.h5"
        adapter.write_dataset(bundle, path, period=2024)
        stored = _stored_person_columns(path)
        assert "social_security_retirement_reported" in stored
        assert "social_security_retirement" not in stored

        values = adapter.materialize(
            bundle,
            ["social_security_retirement", "social_security_retirement_reported"],
            2024,
        )
        np.testing.assert_allclose(values["social_security_retirement"], amounts)
        np.testing.assert_allclose(
            values["social_security_retirement_reported"], amounts
        )

    def test_a_component_stored_under_both_names_blocks_the_write(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        bundle = _with_person_columns(
            us_bundle,
            {
                "social_security_retirement": [10_000.0, 0.0, 5_000.0],
                "social_security_retirement_reported": [10_000.0, 0.0, 5_000.0],
            },
        )

        path = tmp_path / "both_names.h5"
        with pytest.raises(
            ValueError,
            match=(
                "both 'social_security_retirement' and "
                "'social_security_retirement_reported'"
            ),
        ):
            adapter.write_dataset(bundle, path, period=2024)
        assert not path.exists()

    def test_write_dataset_stores_the_reported_social_security_names(
        self, adapter, us_bundle, tmp_path
    ) -> None:
        amounts = {
            "social_security_retirement": [10_000.0, 0.0, 5_000.0],
            "social_security_disability": [0.0, 2_000.0, 0.0],
            "social_security_survivors": [0.0, 0.0, 1_500.0],
            "social_security_dependents": [250.0, 0.0, 0.0],
        }
        bundle = _with_person_columns(us_bundle, amounts)

        path = tmp_path / "reported_names.h5"
        adapter.write_dataset(bundle, path, period=2024)

        from microcosm.frame.materialize import read_frame_table

        with pd.HDFStore(path, mode="r") as store:
            person = read_frame_table(store, "person")
        for old_name, values in amounts.items():
            assert old_name not in person.columns
            stored = person[f"{old_name}_reported"]
            assert stored.dtype == bundle.person[old_name].dtype
            assert stored.tolist() == values
        assert _stored_person_columns(path)[-4:] == [
            f"{name}_reported" for name in amounts
        ]

    def test_both_stored_names_give_the_same_values(self, adapter, tmp_path) -> None:
        """policyengine-us 2.180.7 calculates the same arrays from a dataset
        storing the ``_reported`` names as from one storing the old names,
        whether the dataset is a written file or ``build_microsimulation``'s,
        in the dataset's own year and in a later year, which policyengine-us
        reaches by uprating whichever name the dataset stores."""

        from policyengine_us import Microsimulation
        from policyengine_us.data import USSingleYearDataset

        from microcosm.frame.adapters.policyengine_us import us_dataset_through
        from microcosm.frame.materialize import engine_tables

        bundle = _three_household_bundle()
        # The tables as the adapter handed them to policyengine-us before it
        # renamed the four amounts.
        old_name_tables = engine_tables(bundle, weighted_entities=("household",))
        variables = [
            "social_security",
            *_SOCIAL_SECURITY_COMPONENTS,
            *(f"{name}_reported" for name in _SOCIAL_SECURITY_COMPONENTS),
            "household_net_income",
        ]

        years = (2024, 2026)

        def arrays(simulation) -> dict[tuple[str, int], np.ndarray]:
            return {
                (name, year): np.asarray(simulation.calculate(name, year))
                for name in variables
                for year in years
            }

        def assert_identical(found, expected) -> None:
            for key in expected:
                assert found[key].dtype == expected[key].dtype, key
                assert np.array_equal(found[key], expected[key]), key

        written = tmp_path / "reported.h5"
        adapter.write_dataset(bundle, written, period=2024)
        assert "social_security_retirement_reported" in _stored_person_columns(written)
        old_names_file = tmp_path / "old_names.h5"
        _write_tables(old_name_tables, old_names_file, period=2024)
        assert "social_security_retirement" in _stored_person_columns(old_names_file)
        assert_identical(
            arrays(
                Microsimulation(dataset=USSingleYearDataset(file_path=str(written)))
            ),
            arrays(
                Microsimulation(
                    dataset=USSingleYearDataset(file_path=str(old_names_file))
                )
            ),
        )

        old_names_dataset = us_dataset_through(
            USSingleYearDataset(**old_name_tables, time_period=2024), 2024
        )
        assert_identical(
            arrays(adapter.build_microsimulation(bundle, 2024)),
            arrays(Microsimulation(dataset=old_names_dataset)),
        )


class TestEndToEnd:
    def test_weighted_accounting_matches_materialized_engine_totals(
        self, adapter, us_bundle
    ) -> None:
        """Materialized variables drop back onto the bundle and aggregate."""
        results = adapter.materialize(us_bundle, ["employment_income"], period=2024)
        person = us_bundle.person.copy()
        person["employment_income_2024"] = results["employment_income"]
        rebuilt = Frame(
            {
                name: (person if name == "person" else us_bundle.table(name))
                for name in us_bundle.entities
            },
            US_SCHEMA,
            {"household": us_bundle.weights_for("household")},
        )
        # 1500*(70k + 30k) + 900*48k = 193,200,000
        assert wsum(rebuilt, "employment_income_2024") == 193_200_000.0


class TestTakeUpContract:
    """Take-up variable discovery and classification (microcosm #312)."""

    def test_take_up_variables_are_discovered(self, adapter) -> None:
        names = adapter.take_up_variables()
        # Known take-up flags in the pinned engine.
        assert "takes_up_snap_if_eligible" in names
        assert "takes_up_eitc" in names
        assert "takes_up_tanf_if_eligible" in names
        # All discovered names carry the take-up marker.
        assert all(
            name.startswith("takes_up") or "take_up_seed" in name for name in names
        )
        assert names == sorted(names)

    def test_contract_covers_every_take_up_variable(self, adapter) -> None:
        contract = adapter.take_up_contract()
        assert set(contract) == set(adapter.take_up_variables())

    def test_data_seeded_flag_is_classified(self, adapter) -> None:
        # SNAP take-up has no formula and a True default -> data_seeded, and is
        # consumed by the snap formula.
        info = adapter.take_up_contract()["takes_up_snap_if_eligible"]
        assert info["engine_class"] == "data_seeded"
        assert info["default"] is True
        assert info["entity"] == "spm_unit"
        assert info["value_type"] == "bool"
        assert not info["engine_computed"]
        assert "snap" in info["consumers"]

    def test_enrolled_adds_consumer_is_detected(self, adapter) -> None:
        # Medicaid take-up is read through medicaid_enrolled's `adds`, not a
        # formula body -- the classifier must still see it as consumed.
        info = adapter.take_up_contract()["takes_up_medicaid_if_eligible"]
        assert "medicaid_enrolled" in info["consumers"]
        assert info["engine_class"] == "data_seeded"

    def test_no_take_up_flag_is_dead_in_pinned_engine(self, adapter) -> None:
        contract = adapter.take_up_contract()
        dead = [n for n, info in contract.items() if info["engine_class"] == "dead"]
        assert dead == [], f"unexpected dead take-up flags: {dead}"


def _held_through(simulation, last_year: int) -> dict[tuple[str, str, str], object]:
    """Every array a simulation and its branches hold for a period up to
    ``last_year``, by branch, variable and period."""

    from policyengine_core import periods

    held = {}
    pending = [("", simulation)]
    while pending:
        path, current = pending.pop()
        for population in current.populations.values():
            for name, holder in population._holders.items():
                for key, array in holder._memory_storage._arrays.items():
                    branch, period_text = key.split(":", 1)
                    if periods.period(period_text).start.year > last_year:
                        continue
                    held[(f"{path}{branch}", name, period_text)] = np.asarray(array)
        pending.extend(
            (f"{path}{name}/", branch) for name, branch in current.branches.items()
        )
    return held


class _RecordingMicrosimulation:
    """Stands in for ``policyengine_us.Microsimulation`` and records kwargs."""

    calls: list[dict[str, object]] = []

    def __init__(self, **kwargs: object) -> None:
        type(self).calls.append(dict(kwargs))

    def calculate(self, name: str, period: int) -> np.ndarray:  # noqa: ARG002
        assert name == "household_net_income"
        return np.zeros(2)


def _record_microsimulations(monkeypatch) -> None:
    """Put :class:`_RecordingMicrosimulation` in place of
    ``policyengine_us.Microsimulation``, naming, as the real class does, the
    system policyengine-us built on import, which the adapter's metadata
    reads (``policyengine_us_current_law_system``)."""

    import policyengine_us

    _RecordingMicrosimulation.calls = []
    monkeypatch.setattr(
        _RecordingMicrosimulation,
        "default_tax_benefit_system_instance",
        policyengine_us.Microsimulation.default_tax_benefit_system_instance,
        raising=False,
    )
    monkeypatch.setattr(policyengine_us, "Microsimulation", _RecordingMicrosimulation)


class TestSpmSelection:
    """The explicit SPM measurement selection reaches ``Microsimulation``.

    PolicyEngine-US 2.0.0 stopped inferring SPM geography from an absent
    county, so the adapter forwards a caller-declared selection verbatim and
    otherwise leaves the engine default untouched.
    """

    @pytest.fixture(autouse=True)
    def _record(self, monkeypatch) -> None:
        _record_microsimulations(monkeypatch)

    def test_none_keeps_the_engine_default_and_omits_the_kwarg(self, us_bundle) -> None:
        engine = PolicyEngineUSEngine()

        engine.materialize(us_bundle, ["household_net_income"], period=2024)

        (call,) = _RecordingMicrosimulation.calls
        assert "spm" not in call
        assert set(call) == {"dataset"}

    def test_mapping_is_forwarded_as_an_independent_copy(self, us_bundle) -> None:
        selection: dict[str, object] = {"geography_kind": "national"}
        engine = PolicyEngineUSEngine(spm=selection)
        selection["geography_kind"] = "mutated after construction"

        engine.materialize(us_bundle, ["household_net_income"], period=2024)

        (call,) = _RecordingMicrosimulation.calls
        assert call["spm"] == {"geography_kind": "national"}
        assert call["spm"] is not engine._spm

    def test_each_simulation_receives_its_own_copy(self, us_bundle) -> None:
        engine = PolicyEngineUSEngine(spm={"geography_kind": "national"})

        engine.materialize(us_bundle, ["household_net_income"], period=2024)
        engine.materialize(us_bundle, ["household_net_income"], period=2024)

        first, second = _RecordingMicrosimulation.calls
        assert first["spm"] == second["spm"] == {"geography_kind": "national"}
        assert first["spm"] is not second["spm"]


class TestReadYearWindow:
    """The engine holds the read year alone, not its projection to later years.

    Given a single-year dataset, ``Microsimulation`` adds an uprated copy of
    each year up to the last CPI-U year and stores all of them. ``materialize``
    reads only the dataset's own year, so the adapter stops the extension there.
    """

    @pytest.mark.parametrize("period", [2024, 2026])
    def test_the_engine_receives_the_read_year_alone(
        self, adapter, us_bundle, monkeypatch, period
    ) -> None:
        from policyengine_us.data import USMultiYearDataset

        _record_microsimulations(monkeypatch)

        adapter.materialize(us_bundle, ["household_net_income"], period=period)

        (call,) = _RecordingMicrosimulation.calls
        dataset = call["dataset"]
        assert isinstance(dataset, USMultiYearDataset)
        assert dataset.years == [period]

    def test_values_match_the_engine_default_window(self, adapter, us_bundle) -> None:
        from policyengine_us import Microsimulation

        variables = [
            "employment_income",
            "ssi",
            "snap",
            "income_tax",
            "state_income_tax",
            "household_net_income",
        ]
        tables = adapter._engine_tables(us_bundle)
        default = Microsimulation(dataset=adapter._build_dataset(tables, 2024))
        # The comparison is only meaningful while the engine still extends.
        assert len(default.get_holder("age").get_known_periods()) > 1

        results = adapter.materialize(us_bundle, variables, period=2024)

        for name in variables:
            np.testing.assert_array_equal(
                results[name],
                np.asarray(default.calculate(name, period=2024)),
                err_msg=name,
            )

        # Every array both engines hold through 2024, in every branch, is the
        # same: a formula that read a later year's data, or core filling 2024
        # from a later year, would show here and not only in the six outputs.
        cut = Microsimulation(dataset=adapter._read_year_dataset(tables, 2024))
        for name in variables:
            cut.calculate(name, period=2024)
        held_cut = _held_through(cut, 2024)
        held_default = _held_through(default, 2024)
        assert held_cut.keys() == held_default.keys()
        for key in sorted(held_default):
            np.testing.assert_array_equal(
                held_cut[key], held_default[key], err_msg=str(key)
            )
