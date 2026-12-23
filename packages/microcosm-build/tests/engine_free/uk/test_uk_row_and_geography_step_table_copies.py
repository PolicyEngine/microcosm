"""UK steps that add rows or place households stop copying their input's tables.

Each of these steps used to copy every table of its input frame, and those
that kept their rows rebuilt the frame through the ``Frame`` constructor,
which copied every table again. A step now takes a table it writes to from
``copy_for_pandas_writes``, a new DataFrame over the same data, passes a table
it only reads as it is, and builds its result through ``Frame.replace_tables``
or ``uk_national_frame``, neither of which copies a table's data under pandas
copy-on-write.

For every step in :data:`STEPS`, the tests run it on invented records
(``test_support.microcosm_build.uk_row_and_geography_steps``) and check that:

- the input's contents are what they were before the step;
- the result's contents have the digest recorded at the commit before the step
  stopped copying, so no value, data type or row order moved;
- inserting its columns into a table of over 100 pandas blocks raises no
  warning.

For every step that keeps its rows, they also check that each column the step
leaves unchanged is the input's memory, and that a step on a frame calls the
``Frame`` constructor nowhere. A step that adds rows builds new tables, whose
columns hold their own memory; the scan of whole-table copies
(``test_runtime_table_copies``) checks that it copies none of its input's tables
on the way, and the capital gains clone's memory is traced at a build's size.

Several steps compute their floats with exponentials, logarithms or sums whose
last bit can depend on the machine; their results' floats are rounded before
they are digested.
"""

from __future__ import annotations

import gc
import tracemalloc
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import (
    assign_household_geography,
    assign_uk_geography_ladder,
    clone_entity_frame,
    expected_uk_rowwise_area_support,
)
from microcosm.build.uk_runtime.cgt_residential_split import (
    split_cgt_residential_households,
)
from microcosm.build.uk_runtime.cgt_structure import (
    anchor_cgt_incidence,
    clone_cgt_incidence,
    load_advani_summers_distribution,
)
from microcosm.build.uk_runtime.cgt_support import split_cgt_support_households
from microcosm.build.uk_runtime.geographic_expand import expand_uk_geographic_clones
from microcosm.build.uk_runtime.geographic_identity import (
    key_uk_households_by_clone_path,
)
from microcosm.build.uk_runtime.high_value_home_support import (
    split_high_value_support_households,
    support_uk_high_value_homes,
)
from microcosm.build.uk_runtime.spi_band_donors import stack_spi_income_band_donors
from microcosm.build.uk_runtime.spine_council_tax import localise_uk_spine_council_tax
from microcosm.build.uk_runtime.spine_private_rent import (
    load_committed_private_rent_resources,
    localise_uk_spine_private_rents,
)
from microcosm.frame import Frame, SharedColumnChangedError
from test_support.microcosm_build.fragmented_tables import (
    fragmentation_warning_messages,
    fragmented_table,
    with_fragmented_table,
)
from test_support.microcosm_build.frame_contents import (
    frame_columns_in_other_memory,
    frame_constructor_calls,
    frame_contents_sha256,
    platform_independent_floats,
    table_contents_sha256,
    unchanged_columns_in_other_memory,
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.uk_cgt_support import (
    PARAMETERS,
    support_distribution,
)
from test_support.microcosm_build.uk_conditioned_support_fixtures import (
    toy_conditioned_supports,
    toy_survey_frame,
)
from test_support.microcosm_build.uk_council_tax_fixtures import (
    council_tax_spine_frame,
    invented_band_d,
    toy_area_draw_definition,
)
from test_support.microcosm_build.uk_row_and_geography_steps import (
    BUILD_COLUMNS,
    SPINE_CLONES,
    band_donor_propensity,
    build_sized_gains_frame,
    column_kind,
    copy_area_arguments,
    gains_population,
    high_value_owners,
    ladder_households,
    private_renters,
    residential_split_facts,
    rowwise_crosswalk,
    rowwise_people,
    run_spine_step,
    spi_support_population,
    spine_at,
    toy_home_values,
    toy_ladder,
    without_capital_gains,
)
from test_support.microcosm_frame.table_layouts import column_arrays

#: Band masses the SPI support population can fund.
_BAND_TAXPAYERS = {200_000: 40.0, 500_000: 12.0, 1_000_000: 6.0, 2_000_000: 3.0}


@dataclass(frozen=True)
class _Step:
    """One step function: its input, how to call it and its result's digest.

    ``build`` returns the input frame (or, for a step on a table, the input
    table) before the fixture's receipts. ``keeps_rows`` is whether the
    result holds the input's rows. ``digest_rounded`` is whether the
    result's floats are rounded before they are digested; a step sets it when
    its floats pass through a NumPy routine whose last bit differs between
    macOS arm64 and Linux x86-64: exponentials, logarithms, sums of many
    terms, ``np.interp`` (one fused multiply-add on macOS arm64, two
    roundings on Linux x86-64) or ``Generator.normal`` and
    ``Generator.uniform``.
    """

    build: Callable[[], Frame | pd.DataFrame]
    run: Callable[[Frame | pd.DataFrame], Frame | pd.DataFrame]
    digest: str
    keeps_rows: bool
    digest_rounded: bool = False

    def input(self) -> Frame | pd.DataFrame:
        built = self.build()
        if isinstance(built, pd.DataFrame):
            return built.copy()
        return with_receipts(with_platform_independent_floats(built))

    def contents_sha256(self, result: Frame | pd.DataFrame) -> str:
        if isinstance(result, pd.DataFrame):
            return table_contents_sha256(
                _with_platform_independent_float_columns(result)
                if self.digest_rounded
                else result
            )
        if self.digest_rounded:
            result = with_platform_independent_floats(result)
        return frame_contents_sha256(result)


def _with_platform_independent_float_columns(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(
        **{
            str(column): platform_independent_floats(table[column].to_numpy())
            for column in table.columns
            if pd.api.types.is_float_dtype(table[column].dtype)
            and not isinstance(table[column].dtype, pd.api.extensions.ExtensionDtype)
        }
    )


def _contents_sha256(source: Frame | pd.DataFrame) -> str:
    if isinstance(source, pd.DataFrame):
        return table_contents_sha256(source)
    return frame_contents_sha256(source)


def _cloned_gains_population() -> Frame:
    """The gains population after the capital gains clone, as the anchor
    receives it."""

    return clone_cgt_incidence(
        without_capital_gains(gains_population()),
        distribution=load_advani_summers_distribution(),
    ).frame


def _spine_step(name: str, digest: str) -> _Step:
    return _Step(
        lambda: spine_at(name),
        lambda frame: run_spine_step(name, frame),
        digest=digest,
        keeps_rows=True,
    )


STEPS: dict[str, _Step] = {
    "spi_band_donors.stack_spi_income_band_donors": _Step(
        spi_support_population,
        lambda frame: (
            stack_spi_income_band_donors(
                frame,
                propensity=band_donor_propensity(frame),
                band_taxpayers=_BAND_TAXPAYERS,
                minimum_donors=3,
                maximum_donor_weight=10.0,
                taxpayer_period=2024,
            ).frame
        ),
        digest="47c531b259381809c53a950c51846ab5e9d6c67c2e1e49c2bbfa7f421fe2f794",
        keeps_rows=False,
        digest_rounded=True,
    ),
    "cgt_residential_split.split_cgt_residential_households": _Step(
        gains_population,
        lambda frame: (
            split_cgt_residential_households(
                frame, facts=residential_split_facts(frame), parameters=PARAMETERS
            ).frame
        ),
        digest="731b00b1bec753be2d230a0aaa61dd610bdd936b80d9894c93e2cefa7555b7a3",
        keeps_rows=False,
        digest_rounded=True,
    ),
    "cgt_structure.clone_cgt_incidence": _Step(
        lambda: without_capital_gains(gains_population()),
        lambda frame: (
            clone_cgt_incidence(
                frame, distribution=load_advani_summers_distribution()
            ).frame
        ),
        digest="89b10ee47ff1f2bb3151d10dc8b3edfe1639dc69972671a64beec4868c0bd2ae",
        keeps_rows=False,
        digest_rounded=True,
    ),
    "cgt_structure.anchor_cgt_incidence": _Step(
        _cloned_gains_population,
        lambda frame: (
            anchor_cgt_incidence(
                frame,
                distribution=load_advani_summers_distribution(),
                parameters=PARAMETERS,
            ).frame
        ),
        digest="1de17b3dfcc9633beda6e5fa03fc22f9e3c679ad6edbe37e1bf92a69549a0676",
        keeps_rows=True,
        digest_rounded=True,
    ),
    "cgt_support.split_cgt_support_households": _Step(
        lambda: without_capital_gains(gains_population()),
        lambda frame: (
            split_cgt_support_households(
                frame,
                distribution=support_distribution(
                    {125_140: {250_000: 2_000.0}, 200_000: {250_000: 3_000.0}}
                ),
                parameters=PARAMETERS,
                clone_count=1,
            ).frame
        ),
        digest="33d93ba9c17d99d5b71aadffeaf6eebd1645436477a88d48a4ba7fc73aa35662",
        keeps_rows=False,
        digest_rounded=True,
    ),
    "high_value_home_support.split_high_value_support_households": _Step(
        gains_population,
        lambda frame: split_high_value_support_households(frame).frame,
        digest="17ccb9648740d45664921857d7c3f14a5023ae03c2d02c515cd333fe5d8a2b15",
        keeps_rows=False,
        digest_rounded=True,
    ),
    "high_value_home_support.support_uk_high_value_homes": _Step(
        high_value_owners,
        lambda frame: (
            support_uk_high_value_homes(
                frame,
                **copy_area_arguments(),
                band_d=invented_band_d(),
                home_values=toy_home_values(),
                stratum_lower=0.5,
                copies=3,
            ).frame
        ),
        digest="a06d5a36d4fd6d51dbdc4630dab99e304d2573b8f9dda2efb1f0c27e3a265494",
        keeps_rows=False,
        digest_rounded=True,
    ),
    "geographic_expand.expand_uk_geographic_clones": _Step(
        toy_survey_frame,
        lambda frame: expand_uk_geographic_clones(frame, clones=SPINE_CLONES).frame,
        digest="04092c7446687a52be6f976db045f708d8f8bd8161226bc7a634fe3711bea98b",
        keeps_rows=False,
    ),
    "geographic_identity.key_uk_households_by_clone_path": _Step(
        lambda: (
            expand_uk_geographic_clones(toy_survey_frame(), clones=SPINE_CLONES).frame
        ),
        lambda frame: key_uk_households_by_clone_path(frame).frame,
        digest="ca360f00cbba7f7030228d1014f70000f798c73f3733078663d2a2338a97e0e9",
        keeps_rows=True,
    ),
    "spine_geography.assign_uk_spine_areas": _spine_step(
        "assign_uk_spine_areas",
        "07deb3ef4937652861067cc854aa1b547dfd8d5daf4f710675ef19f193474a75",
    ),
    "spine_geography.resolve_uk_spine_local_authorities": _spine_step(
        "resolve_uk_spine_local_authorities",
        "34ef862f9593d62fd38da23591d47a1043d35e88c88c5128774e30809540a8dc",
    ),
    "spine_geography.flag_uk_spine_rfdr": _spine_step(
        "flag_uk_spine_rfdr",
        "9c99031b59b1bbcbb7ca14c7c7063ef1c872d9f7f16eadccf9c7a834a03e3ca3",
    ),
    "spine_geography.assign_uk_spine_brmas": _spine_step(
        "assign_uk_spine_brmas",
        "8dc6797bd133481f2387ac687ef584059f4321e622ec5efccf39c46f59ca6a1f",
    ),
    "spine_geography.assign_uk_spi_copy_areas": _spine_step(
        "assign_uk_spi_copy_areas",
        "e5bd2a8b55ad489c1cf3f704b4c96df40716886647dce57278f688c601060b16",
    ),
    "spine_private_rent.localise_uk_spine_private_rents": _Step(
        private_renters,
        lambda frame: (
            localise_uk_spine_private_rents(
                frame, resources=load_committed_private_rent_resources()
            ).frame
        ),
        digest="93bf9f1abdd11f0bec2e813ee7e683c20dedba54e516336ab12d9d9f3bbe971d",
        keeps_rows=True,
        digest_rounded=True,
    ),
    "spine_council_tax.localise_uk_spine_council_tax": _Step(
        lambda: council_tax_spine_frame(clones=SPINE_CLONES),
        lambda frame: (
            localise_uk_spine_council_tax(
                frame,
                definition=toy_area_draw_definition(),
                supports=toy_conditioned_supports(),
                band_d=invented_band_d(),
            ).frame
        ),
        digest="92497652227cf458a7e8eaa5cdb2d874446dae5943fbc5bcd54d4b39cf63b0a2",
        keeps_rows=True,
    ),
    "geography_ladder.assign_uk_geography_ladder": _Step(
        ladder_households,
        lambda table: assign_uk_geography_ladder(table, toy_ladder(), seed=3),
        digest="760f62b4d8225081ab58917876af4d3a6878ee6628bd6cd9809388dca138b59f",
        keeps_rows=True,
    ),
    "rowwise_geography.assign_household_geography": _Step(
        ladder_households,
        lambda table: (
            assign_household_geography(
                table, rowwise_crosswalk(), n_clones=2, seed=5, source_year=2023
            ).household
        ),
        digest="7d5aa275522d6615ed41e77771747f4c024bc733fa9c0e7d533206814c149b61",
        keeps_rows=False,
    ),
    # Not a step, but it prepares the households as the step above does.
    "rowwise_geography.expected_uk_rowwise_area_support": _Step(
        ladder_households,
        lambda table: expected_uk_rowwise_area_support(
            table, rowwise_crosswalk(), n_clones=2, source_year=2023
        ),
        digest="f306c1c6bad4c51aed8e4125b7a0f21ecfc44da54cc1b46a74161ad89b1444d4",
        keeps_rows=False,
        digest_rounded=True,
    ),
    "rowwise_geography.clone_entity_frame": _Step(
        rowwise_people,
        lambda table: clone_entity_frame(
            table,
            id_columns=("person_id", "person_household_id"),
            n_clones=3,
            id_multiplier=1_000,
            clone_index_column="clone_index",
        ),
        digest="dbc129f776ba16bc8c9d935e0a4b2d76ccda4ba27652154db8846b2f2e79e884",
        keeps_rows=False,
    ),
}
_ROW_KEEPING_STEPS = [name for name, step in STEPS.items() if step.keeps_rows]
_ROW_KEEPING_FRAME_STEPS = [
    name for name in _ROW_KEEPING_STEPS if not name.startswith("geography_ladder.")
]


@pytest.fixture(params=STEPS)
def step_name(request) -> str:
    return request.param


def test_step_leaves_its_input_unchanged(step_name: str) -> None:
    step = STEPS[step_name]
    source = step.input()
    before = _contents_sha256(source)

    result = step.run(source)

    assert _contents_sha256(source) == before
    assert _contents_sha256(result) != before


def test_step_result_has_the_recorded_contents(step_name: str) -> None:
    step = STEPS[step_name]

    observed = step.contents_sha256(step.run(step.input()))

    assert observed == step.digest


def test_step_adds_columns_to_a_table_of_many_blocks_without_a_warning(
    step_name: str,
) -> None:
    """pandas warns when a column is inserted into a table of over 100 blocks.

    A build's person and household tables can hold one block per column, and a
    table from ``copy_for_pandas_writes`` keeps them.
    """

    step = STEPS[step_name]
    source = step.input()
    if isinstance(source, pd.DataFrame):
        fragmented_inputs = [fragmented_table(source)]
    else:
        fragmented_inputs = [
            with_fragmented_table(source, entity) for entity in ("person", "household")
        ]

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        for fragmented_input in fragmented_inputs:
            step.run(fragmented_input)

    assert fragmentation_warning_messages(recorded) == []


@pytest.mark.parametrize("row_keeping_step_name", _ROW_KEEPING_STEPS)
def test_step_result_shares_the_columns_it_leaves_unchanged(
    row_keeping_step_name: str,
) -> None:
    step = STEPS[row_keeping_step_name]
    source = step.input()

    result = step.run(source)

    if isinstance(source, pd.DataFrame):
        assert unchanged_columns_in_other_memory(result, source) == []
    else:
        assert len(result.table("household")) == len(source.table("household"))
        assert frame_columns_in_other_memory(result, source) == {}


@pytest.mark.parametrize("row_keeping_step_name", _ROW_KEEPING_FRAME_STEPS)
def test_step_builds_its_result_without_the_frame_constructor(
    row_keeping_step_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``Frame`` constructor copies every table it is given."""

    step = STEPS[row_keeping_step_name]
    source = step.input()
    calls = frame_constructor_calls(monkeypatch)

    step.run(source)

    assert calls == []


def _traced_bytes(tables) -> int:
    """The bytes of the NumPy arrays behind ``tables``' columns, which
    ``tracemalloc`` traces; pyarrow-backed text columns hold none."""

    return sum(
        array.nbytes
        for table in tables
        for _, column in table.items()
        for array in column_arrays(column)
    )


def test_spi_band_donors_refuse_a_raw_write_into_a_shared_column() -> None:
    """The band donors join their input's values into new tables, where no later
    comparison of shared columns can see a raw write made before the step, so
    the step compares its input's shared columns first, as ``engine_tables``
    did for it.
    """

    source = STEPS["spi_band_donors.stack_spi_income_band_donors"].input()
    shared = source.replace_tables()
    # np.add.at writes into the read-only memory the two frames share.
    np.add.at(source.table("person")["age"].to_numpy(), [0], 1)

    with pytest.raises(SharedColumnChangedError) as raised:
        STEPS["spi_band_donors.stack_spi_income_band_donors"].run(shared)

    assert ("person", "age") in raised.value.changed_columns


def test_capital_gains_clone_holds_its_result_and_a_fifth_of_its_input_at_its_peak() -> (
    None
):
    """The clone's own memory, with the build's columns.

    The clone builds every table again at twice its rows: that rebuilt frame
    is its result. Above it, the clone holds the ids it remaps, the carriers'
    columns it reads and what its checks allocate, not a copy of any table.
    """

    distribution = load_advani_summers_distribution()
    clone_cgt_incidence(
        build_sized_gains_frame(people=2_000), distribution=distribution
    )  # loads what the first call loads, outside the measurement
    frame = build_sized_gains_frame(people=200_000)
    tables = [frame.table(entity) for entity in BUILD_COLUMNS]
    assert [Counter(map(column_kind, table.dtypes)) for table in tables] == list(
        BUILD_COLUMNS.values()
    )
    assert len(tables[0]) == pytest.approx(200_000, rel=0.01)
    input_bytes = _traced_bytes(tables)

    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        result = clone_cgt_incidence(frame, distribution=distribution)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    rebuilt_bytes = _traced_bytes(
        result.frame.table(entity) for entity in BUILD_COLUMNS
    )
    assert result.carrier_count == len(tables[2])
    assert (peak - before - rebuilt_bytes) / input_bytes <= 0.2
