"""The dense build's household land leaf (microcosm#1521), on synthetic data.

The properties: the leaf passes the overlay's values through and adds no
land rule of its own; land is zero for renters, never negative and never
above the home's value; a household the overlay does not cover carries the
stated sentinel, apart from a covered zero; every count is of distinct source
households, so copies and clones count once; the leaf changes no weight and
no column already on the frame, and no node appended before it depends on
it; what its inputs alone can refuse is refused when the graph is composed;
and the build writes its sidecar and report beside its other evidence, while
the release keeps only its column, as an allowed extra column.

Every MSOA, seat, value and count here is invented.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build import residual_land
from microcosm.build.area_comparison import AreaComparisonThresholds
from microcosm.build.uk_runtime import household_land_leaf as leaf
from microcosm.build.uk_runtime import household_land_overlay as overlay
from microcosm.build.uk_runtime import stock_cells
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.property_localisation import SLICE_POINT_COLUMN
from microcosm.build.uk_runtime.receipt_counts import (
    UK_BELOW_TEN_BAND,
    UK_WITHHELD,
    rounded_count,
)
from microcosm.build.uk_runtime.terminal_gates import (
    UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
    uk_export_surface_gate,
)
from microcosm.frame import MassChangeRecord, WeightKind
from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN

#: Invented MSOAs and the region code each sits in.
_MSOAS = {
    "E02999901": "E12000007",
    "E02999902": "E12000007",
    "E02999903": "E12000001",
    "W02999904": "W92000004",
}
_FRS_REGION = {"E12000007": "LONDON", "E12000001": "NORTH_EAST", "W92000004": "WALES"}
_SEATS = ("E14999901", "E14999902", "W07999903")
_OWNERS = ("OWNED_OUTRIGHT", "OWNED_WITH_MORTGAGE")
_RENTERS = ("RENT_PRIVATELY", "RENT_FROM_COUNCIL", "RENT_FROM_HA")


def _blocks(cells: list[dict], *, kappa: float = 0.9) -> leaf.HouseholdLandBlocks:
    """A value and a structure block; each cell's homes split over two seats."""

    rows = len(cells)
    msoa = np.array([cell["msoa"] for cell in cells])
    private = np.array([cell["private"] for cell in cells], dtype=float)
    mean_value = np.array([cell["mean_value"] for cell in cells], dtype=float)
    unit_cost = np.array([cell["unit_cost"] for cell in cells], dtype=float)
    seat_rows = np.repeat(np.arange(rows, dtype=np.int64), 2)
    seat_codes = np.array(
        [
            _SEATS[(i + j) % len(_SEATS)] if not code.startswith("W") else _SEATS[2]
            for i, code in enumerate(msoa)
            for j in (0, 1)
        ]
    )
    value = stock_cells.StockCellValues(
        msoa=msoa,
        band=np.array([cell["band"] for cell in cells]),
        voa_count=private,
        private_count=private,
        social_count=np.zeros(rows),
        homes_sold=np.full(rows, 100, dtype=np.int64),
        owner_share=np.array([cell["owner_share"] for cell in cells], dtype=float),
        mean_value=mean_value,
        knots=np.zeros((rows, 3)),
        knot_grid=np.array([0.0, 0.5, 1.0]),
        knot_cap=20_000_000.0,
        seat_rows=seat_rows,
        seat_codes=seat_codes,
        seat_shares=np.tile([0.25, 0.75], rows),
        social={},
        msoa_authority={code: "E09999999" for code in _MSOAS},
        msoa_region=dict(_MSOAS),
        inputs_sha256="synthetic",
        digest="synthetic-value-block",
    )
    structure = stock_cells.StockCellStructure(
        floor_area=np.full(rows, 80.0),
        retained_share=np.full(rows, 0.6),
        unit_cost=unit_cost,
        land_per_home=residual_land.land_per_unit(mean_value, unit_cost, kappa),
        social={},
        kappa=kappa,
        level_status="synthetic",
        value_block_sha256="synthetic-value-block",
        digest="synthetic-structure-block",
        value_by_rank_bin=np.array([cell["value_bins"] for cell in cells], dtype=float),
        unit_cost_by_rank_bin=np.array(
            [cell["cost_bins"] for cell in cells], dtype=float
        ),
    )
    return leaf.HouseholdLandBlocks(value, structure)


def _cell(msoa: str, band: str, **overrides) -> dict:
    cell = {
        "msoa": msoa,
        "band": band,
        "private": 400.0,
        "owner_share": 0.6,
        "mean_value": 300_000.0,
        "unit_cost": 150_000.0,
        "value_bins": np.linspace(100_000.0, 900_000.0, 10),
        "cost_bins": np.full(10, 140_000.0),
    }
    cell.update(overrides)
    return cell


@st.composite
def _synthetic_cells(draw) -> list[dict]:
    # One cell in each region first, so every region has a land share.
    keys = {("E02999901", "D"), ("E02999903", "C"), ("W02999904", "E")}
    keys |= set(
        draw(
            st.lists(
                st.tuples(st.sampled_from(sorted(_MSOAS)), st.sampled_from("ABCDEFGH")),
                max_size=5,
            )
        )
    )
    cells = []
    for msoa, band in sorted(keys):
        bins = np.sort(
            np.array(
                draw(st.lists(st.floats(50_000, 3_000_000), min_size=10, max_size=10))
            )
        )
        empty = np.array(draw(st.lists(st.booleans(), min_size=10, max_size=10)))
        cells.append(
            _cell(
                msoa,
                band,
                private=draw(st.sampled_from([0.0, 50.0, 2_000.0])),
                owner_share=draw(st.floats(0.0, 1.0)),
                mean_value=draw(st.floats(50_000, 3_000_000)),
                unit_cost=draw(st.floats(0, 500_000)),
                value_bins=np.where(empty, np.nan, bins),
                cost_bins=np.where(
                    empty,
                    np.nan,
                    draw(st.lists(st.floats(0, 500_000), min_size=10, max_size=10)),
                ),
            )
        )
    return cells


def _household_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_id": np.arange(1, len(rows) + 1, dtype=np.int64),
            "source_household_id": np.array(
                [row["source"] for row in rows], dtype=np.int64
            ),
            "tenure_type": pd.array([row["tenure"] for row in rows], dtype="string"),
            "region": pd.array([row["region"] for row in rows], dtype="string"),
            "msoa_code": pd.array([row["msoa"] for row in rows], dtype="string"),
            "council_tax_band": pd.array([row["band"] for row in rows], dtype="string"),
            "council_tax_band_observed": np.array(
                [row["observed"] for row in rows], dtype=bool
            ),
            "main_residence_value": np.array(
                [row["value"] for row in rows], dtype=float
            ),
            SLICE_POINT_COLUMN: np.array([row["rank"] for row in rows], dtype=float),
            "constituency_code": pd.array(
                [row["seat"] for row in rows], dtype="string"
            ),
        }
    )


@st.composite
def _households(draw, cells: list[dict]) -> tuple[pd.DataFrame, np.ndarray]:
    """Invented households in the cells, in a band with no cell and outside
    England and Wales, drawn from a few source households so that some rows
    are clones of one."""

    rows = []
    for _ in range(draw(st.integers(1, 30))):
        kind = draw(st.sampled_from(["cell", "cell", "no_cell", "outside"]))
        if kind == "cell":
            cell = draw(st.sampled_from(cells))
            msoa, band = cell["msoa"], cell["band"]
            region = _FRS_REGION[_MSOAS[msoa]]
        elif kind == "no_cell":
            msoa, band = draw(st.sampled_from(sorted(_MSOAS))), "Z"
            region = _FRS_REGION[_MSOAS[msoa]]
        else:
            msoa, band = "S02999999", "C"
            region = draw(st.sampled_from(["SCOTLAND", "NORTHERN_IRELAND"]))
        rows.append(
            {
                "source": draw(st.integers(1, 8)),
                "tenure": draw(st.sampled_from(_OWNERS + _RENTERS)),
                "region": region,
                "msoa": msoa,
                "band": band,
                "observed": draw(st.sampled_from([True, True, False])),
                "value": draw(st.one_of(st.just(0.0), st.floats(1.0, 5_000_000))),
                "rank": draw(st.floats(0.0, 1.0)),
                "seat": draw(st.sampled_from([*_SEATS, ""])),
            }
        )
    weights = np.array(
        draw(
            st.lists(
                st.one_of(st.just(0.0), st.floats(0.5, 500.0)),
                min_size=len(rows),
                max_size=len(rows),
            )
        )
    )
    return _household_table(rows), weights


def _overlay_on(households: pd.DataFrame, blocks, *, kappa=None):
    frame = households.set_index(pd.Index(households["household_id"]))
    cells = overlay.overlay_cells(blocks.value, blocks.structure, kappa=kappa)
    return overlay.main_residence_land(frame, cells).frame


# ----------------------------------------------------------------------------
# The values


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_the_leaf_passes_the_overlays_values_through_and_marks_uncovered_rows(
    data,
) -> None:
    """Land is the overlay's own on every covered row and the sentinel on
    every other: zero for renters, never negative and never above the home's
    value; the sidecar's variants are the overlay's too, keyed by household."""

    cells = data.draw(_synthetic_cells())
    blocks = _blocks(cells, kappa=data.draw(st.floats(0.4, 1.6)))
    households, weights = data.draw(_households(cells))
    result = leaf.household_land(households, weights, blocks)

    central = _overlay_on(households, blocks)
    at_kappa_1 = _overlay_on(households, blocks, kappa=leaf.VARIANT_KAPPA)
    source = central[overlay.SOURCE_COLUMN].astype(str).to_numpy()
    covered = np.isin(source, sorted(overlay.COVERED_SOURCES))
    land = result.land.to_numpy()
    value = households["main_residence_value"].to_numpy()
    renter = households["tenure_type"].isin(_RENTERS).to_numpy(dtype=bool)

    assert list(result.land.index) == list(households["household_id"])
    assert np.array_equal(covered, source != overlay.SOURCE_OUTSIDE_ENGLAND_WALES)
    assert np.all(land[~covered] == leaf.UNCOVERED_LAND_VALUE)
    assert np.array_equal(
        land[covered], central[overlay.LAND_COLUMN].to_numpy()[covered]
    )
    assert np.all((land[covered] >= 0) & (land[covered] <= value[covered]))
    assert np.all(land[covered & renter] == 0)
    assert leaf.UNCOVERED_LAND_VALUE < 0

    sidecar = result.sidecar
    assert sidecar["columns"] == ["household_id", *leaf.SIDECAR_COLUMNS]
    assert sidecar["household_id"] == households["household_id"].tolist()
    for column, frame in (
        (overlay.LAND_AT_RANK_COLUMN, central),
        (leaf.LAND_AT_KAPPA_1_COLUMN, at_kappa_1),
    ):
        expected = np.where(
            covered,
            frame[
                overlay.LAND_AT_RANK_COLUMN
                if column == overlay.LAND_AT_RANK_COLUMN
                else overlay.LAND_COLUMN
            ].to_numpy(),
            leaf.UNCOVERED_LAND_VALUE,
        )
        assert np.array_equal(np.array(sidecar[column]), expected)
    assert sidecar[overlay.SOURCE_COLUMN] == source.tolist()
    assert np.array_equal(
        np.array(sidecar[overlay.LAND_SHARE_COLUMN]),
        central[overlay.LAND_SHARE_COLUMN].to_numpy(),
    )
    assert sidecar[overlay.RANK_BIN_COLUMN] == central[overlay.RANK_BIN_COLUMN].tolist()
    # The payloads encode: every value is finite.
    json.dumps(sidecar, allow_nan=False)
    json.dumps(result.report, allow_nan=False)


# ----------------------------------------------------------------------------
# The counts


def _banded(value: object) -> bool:
    if value in (0, UK_WITHHELD, UK_BELOW_TEN_BAND):
        return True
    return isinstance(value, int) and value >= 10 and value % 10 == 0


_REPORT_KEYS = {
    "schema_version",
    "kind",
    "method",
    "overlay_method",
    "line",
    "kappa",
    "variant_kappa",
    "uncovered_land_value",
    "counted_in",
    "disclosure_floor",
    "households_by_source",
    "covered_households",
    "households_with_land",
    "households_with_land_without_seat",
    "seat_comparison",
    "stock_cells",
}


@settings(max_examples=80, deadline=None)
@given(data=st.data(), copies=st.integers(2, 4))
def test_every_count_is_of_distinct_source_households_and_clones_count_once(
    data, copies
) -> None:
    """The report's counts are banded counts of distinct source households
    of positive weight; copying every household, at a share of its weight,
    changes no count and no seat statistic. The report holds no other field,
    so it holds no household's value."""

    cells = data.draw(_synthetic_cells())
    blocks = _blocks(cells)
    households, weights = data.draw(_households(cells))
    report = leaf.household_land(households, weights, blocks).report
    assert set(report) == _REPORT_KEYS
    assert report["counted_in"] == "distinct_source_households"

    source = _overlay_on(households, blocks)[overlay.SOURCE_COLUMN].astype(str)
    for name in overlay.SOURCES:
        carriers = {
            int(key)
            for key, row_source, weight in zip(
                households["source_household_id"], source, weights, strict=True
            )
            if row_source == name and weight > 0
        }
        assert report["households_by_source"][name] == rounded_count(len(carriers))
    counts = [
        *report["households_by_source"].values(),
        report["covered_households"],
        report["households_with_land"],
        report["households_with_land_without_seat"],
    ]
    assert all(_banded(count) for count in counts)

    cloned = pd.concat([households] * copies, ignore_index=True)
    cloned["household_id"] = np.arange(1, len(cloned) + 1, dtype=np.int64)
    again = leaf.household_land(cloned, np.tile(weights / copies, copies), blocks)
    for key in (
        "households_by_source",
        "covered_households",
        "households_with_land",
        "households_with_land_without_seat",
    ):
        assert again.report[key] == report[key]
    first, second = report["seat_comparison"], again.report["seat_comparison"]
    for key in ("areas_compared", "areas_below_floor", "areas_only_observed"):
        assert second[key] == first[key]
    # The seat totals are summed in another order, so a statistic agrees to
    # rounding wherever both are defined.
    for key in ("rank_correlation", "largest_share_ratio"):
        if first[key] is not None and second[key] is not None:
            assert second[key] == pytest.approx(first[key], rel=1e-6, abs=1e-9)


def _fixed_households() -> tuple[pd.DataFrame, np.ndarray]:
    """Owners in two seats, each held by three source households, and one
    seat held by one; a renter and a Scottish owner beside them."""

    def owner(source, seat, *, msoa="E02999901", band="D", value=400_000.0):
        return {
            "source": source,
            "tenure": "OWNED_OUTRIGHT",
            "region": _FRS_REGION[_MSOAS.get(msoa, "E12000007")],
            "msoa": msoa,
            "band": band,
            "observed": True,
            "value": value,
            "rank": 0.5,
            "seat": seat,
        }

    rows = [
        *(owner(source, "E14999901") for source in (1, 2, 3)),
        *(
            owner(source, "E14999902", msoa="E02999903", band="C")
            for source in (4, 5, 6)
        ),
        owner(7, "W07999903", msoa="W02999904", band="E"),
        {**owner(8, "E14999901"), "tenure": "RENT_PRIVATELY"},
        {
            **owner(9, ""),
            "region": "SCOTLAND",
            "msoa": "S02999999",
            "band": "C",
        },
    ]
    return _household_table(rows), np.full(len(rows), 100.0)


def _fixed_blocks() -> leaf.HouseholdLandBlocks:
    return _blocks(
        [
            _cell("E02999901", "D"),
            _cell("E02999903", "C", mean_value=200_000.0),
            _cell("W02999904", "E", mean_value=250_000.0),
        ]
    )


def test_a_seat_fewer_than_three_source_households_carry_is_not_compared() -> None:
    households, weights = _fixed_households()
    comparison = leaf.household_land(households, weights, _fixed_blocks()).report[
        "seat_comparison"
    ]
    assert comparison["areas_compared"] == 2
    assert comparison["areas_below_floor"] == 1
    assert comparison["report_only"] is True
    assert comparison["status"] == "measured"
    stated = leaf.household_land(
        households,
        weights,
        _fixed_blocks(),
        thresholds=AreaComparisonThresholds(min_rank_correlation=2.0),
    ).report["seat_comparison"]
    # A threshold missed reads "outside" and refuses nothing.
    assert stated["status"] == "outside"


# ----------------------------------------------------------------------------
# The graph


def _frame(households: pd.DataFrame, weights: np.ndarray):
    rows = len(households)
    ids = households["household_id"].to_numpy()
    return uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": ids,
                "person_household_id": ids,
                "person_benunit_id": ids,
                "age": np.full(rows, 40, dtype=np.int64),
            }
        ),
        benunit=pd.DataFrame({"benunit_id": ids}),
        household=households,
        time_period="2024",
        weight_kind=WeightKind.CALIBRATED,
        household_weights=weights,
        mass_log=(
            MassChangeRecord(
                "household", float(weights.sum()), float(weights.sum()), 1.0, "solve"
            ),
        ),
    )


_IDENTIFIERS = {
    "person_id",
    "benunit_id",
    "household_id",
    "person_household_id",
    "person_benunit_id",
}


def _root_graph(frame, *, drop: str | None = None, band_dtype: str | None = None):
    from microcosm.graph import (
        Capabilities,
        Determinism,
        Graph,
        KernelBase,
        KernelResult,
        Node,
        Owned,
        SourceRef,
        StructuralDelta,
    )

    class Create(KernelBase):
        ref = "fixture.create@1"
        capabilities = Capabilities(
            Determinism.DETERMINISTIC, structural=StructuralDelta.CREATE
        )

        def run(self, context):
            return KernelResult(frame=frame)

    outputs = tuple(
        Owned(
            entity,
            column,
            band_dtype
            if band_dtype is not None and column == "council_tax_band_observed"
            else str(table[column].dtype),
        )
        for entity in frame.entities
        for table in (frame.table(entity),)
        for column in table.columns
        if column not in _IDENTIFIERS and column != drop
    )
    graph = Graph(
        "uk",
        (SourceRef("fixture", "raw-bytes-v1"),),
        (
            Node(
                id="root",
                kernel=Create.ref,
                structural=StructuralDelta.CREATE,
                sources=("fixture",),
                outputs=outputs,
            ),
        ),
    )
    return graph, Create()


def test_the_leaf_changes_no_weight_and_no_column_and_writes_its_evidence(
    tmp_path,
) -> None:
    from dataclasses import replace

    from microcosm.build.uk_runtime import full_build_cli
    from microcosm.build.uk_runtime.graph_population import population_slices
    from microcosm.graph import (
        ContentStore,
        KernelRegistry,
        Node,
        StructuralDelta,
        compile_graph,
        run_graph,
    )

    households, weights = _fixed_households()
    frame = _frame(households, weights)
    blocks = _fixed_blocks()
    root, create = _root_graph(frame)
    # A reader appended before the leaf, as the calibrated gates are: the
    # sub-graph through it, which the build runs for the solve, has no leaf.
    reader = Node(
        id="reader",
        kernel="fixture.reader@1",
        population="root",
        inputs=population_slices(
            {(o.entity, o.column): o.dtype for o in root.nodes[0].outputs}
        ),
    )
    with_reader = leaf.add_uk_household_land_leaf(
        replace(root, nodes=(*root.nodes, reader)),
        population="root",
        blocks=blocks,
    )
    assert leaf.NODE_ID in {node.id for node in with_reader.nodes}
    assert leaf.NODE_ID not in {
        node.id for node in full_build_cli._through(with_reader, "reader").nodes
    }

    graph = leaf.add_uk_household_land_leaf(root, population="root", blocks=blocks)
    node = graph.node(leaf.NODE_ID)
    assert node.structural is StructuralDelta.NONE
    assert node.weights is None
    assert [(o.entity, o.column, o.dtype) for o in node.outputs] == [
        ("household", overlay.LAND_COLUMN, "float64")
    ]
    registry = KernelRegistry()
    registry.register(create)
    leaf.register_uk_household_land_kernel(registry, blocks=lambda: blocks)
    source = tmp_path / "fixture.txt"
    source.write_text("household land leaf fixture")
    store = ContentStore(tmp_path / "store")
    manifest = run_graph(
        compile_graph(graph), sources={"fixture": source}, store=store, kernels=registry
    )
    after = manifest.population("root")
    assert np.array_equal(after.weights_for("household").values, weights)
    for entity in frame.entities:
        before_table, after_table = frame.table(entity), after.table(entity)
        added = set(after_table.columns) - set(before_table.columns)
        assert added == ({overlay.LAND_COLUMN} if entity == "household" else set())
        pd.testing.assert_frame_equal(
            after_table[list(before_table.columns)].reset_index(drop=True),
            before_table.reset_index(drop=True),
        )
    expected = leaf.household_land(households, weights, blocks)
    assert np.array_equal(
        after.table("household")[overlay.LAND_COLUMN].to_numpy(),
        expected.land.to_numpy(),
    )

    out = tmp_path / "out"
    full_build_cli._materialize_evidence(manifest, store, out)
    sidecar = json.loads((out / f"{leaf.NODE_ID}.sidecar.json").read_text())
    report = json.loads((out / f"{leaf.NODE_ID}.report.json").read_text())
    assert sidecar["kind"] == "uk_household_land_sidecar"
    assert sidecar["household_id"] == households["household_id"].tolist()
    assert report == json.loads(json.dumps(expected.report))


def test_a_population_without_the_keyed_point_composes_no_leaf() -> None:
    households, weights = _fixed_households()
    root, _ = _root_graph(_frame(households, weights), drop=SLICE_POINT_COLUMN)
    assert leaf.add_uk_household_land_leaf(root, population="root") is root


_OVERLAY_FIELDS = tuple(
    field.name for field in dataclasses.fields(overlay.OverlayColumns)
)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.text(alphabet="abcdefghij_", min_size=1, max_size=12),
        min_size=len(_OVERLAY_FIELDS),
        max_size=len(_OVERLAY_FIELDS),
        unique=True,
    )
)
def test_the_leaf_reads_every_column_the_overlay_names(names) -> None:
    # Whatever the overlay's columns are called, and however many its key
    # comes to read, the leaf reads each of them, and besides them only the
    # seat and the source household id its report reads.
    columns = overlay.OverlayColumns(**dict(zip(_OVERLAY_FIELDS, names, strict=True)))
    assert set(leaf.household_land_input_columns(columns)) == {
        *names,
        leaf.SEAT_COLUMN,
        SOURCE_HOUSEHOLD_ID_COLUMN,
    }


@pytest.mark.parametrize(
    "drop",
    sorted(set(leaf.household_land_input_columns()) - {SLICE_POINT_COLUMN}),
)
def test_composition_refuses_a_population_without_a_column_the_leaf_reads(
    drop,
) -> None:
    households, weights = _fixed_households()
    root, _ = _root_graph(_frame(households, weights), drop=drop)
    with pytest.raises(ValueError, match=drop):
        leaf.add_uk_household_land_leaf(root, population="root", blocks=_fixed_blocks())


def test_composition_refuses_a_band_flag_that_is_not_boolean() -> None:
    households, weights = _fixed_households()
    root, _ = _root_graph(_frame(households, weights), band_dtype="string")
    with pytest.raises(ValueError, match="boolean"):
        leaf.add_uk_household_land_leaf(root, population="root", blocks=_fixed_blocks())


def test_composition_refuses_blocks_that_do_not_align() -> None:
    from dataclasses import replace

    households, weights = _fixed_households()
    root, _ = _root_graph(_frame(households, weights))
    blocks = _fixed_blocks()
    other = leaf.HouseholdLandBlocks(
        blocks.value, replace(blocks.structure, value_block_sha256="another-block")
    )
    with pytest.raises(ValueError, match="another value block"):
        leaf.add_uk_household_land_leaf(root, population="root", blocks=other)


def test_the_node_binds_the_blocks_and_the_kernel_refuses_others() -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    households, weights = _fixed_households()
    root, _ = _root_graph(_frame(households, weights))
    blocks = _fixed_blocks()
    node = leaf.add_uk_household_land_leaf(root, population="root", blocks=blocks).node(
        leaf.NODE_ID
    )
    moved = leaf.HouseholdLandBlocks(
        blocks.value, replace(blocks.structure, digest="another-structure")
    )
    assert (
        leaf.add_uk_household_land_leaf(root, population="root", blocks=moved)
        .node(leaf.NODE_ID)
        .params
        != node.params
    )
    kernel = leaf.UKHouseholdLandKernel(lambda: moved)
    with pytest.raises(ValueError, match="differ from the ones"):
        kernel.run(SimpleNamespace(params=node.params))


# ----------------------------------------------------------------------------
# The release


def test_the_release_accepts_the_land_column_only_as_an_allowed_extra() -> None:
    reference = {"household.household_id", "household.main_residence_value"}
    candidate = reference | {f"household.{overlay.LAND_COLUMN}"}
    assert f"household.{overlay.LAND_COLUMN}" in UK_ALLOWED_EXTRA_EXPORT_COLUMNS
    assert uk_export_surface_gate(candidate, reference).passed
    assert not uk_export_surface_gate(
        candidate,
        reference,
        allowed_extra_columns=tuple(
            name
            for name in UK_ALLOWED_EXTRA_EXPORT_COLUMNS
            if name != f"household.{overlay.LAND_COLUMN}"
        ),
    ).passed
    # The sidecar's columns never reach the release: the leaf owns one column.
    for column in leaf.SIDECAR_COLUMNS:
        assert f"household.{column}" not in UK_ALLOWED_EXTRA_EXPORT_COLUMNS
