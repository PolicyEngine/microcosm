"""The US base H5 sampler (``tools/sample_us_base_households.py``).

A base H5 holds each source household in two or three copies that share
``household_source_id``. The sampler draws whole source households, so:

- a drawn or kept source household enters with every copy, and every copy
  with its persons and group units;
- source households with a capital-gains copy form their own groups, split
  by source year like the rest, and every group keeps its weight total;
- every copy of a drawn source household is scaled by its group's one factor,
  so the weight ratios between its copies are unchanged;
- a source household that carries a rare probe input on any copy, or that
  dominates a probe's (or the capital-gains amounts') weighted input, is kept
  with every copy at its source weights, a copy's amount weighted by that
  copy's own weight;
- the base's root attributes (the congressional-district crosswalk the
  release checks among them) are copied onto the sample;
- the command defaults to 5% and seed 0.
"""

# ruff: noqa: F403, F405
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_support.microcosm_build.us_base_subsample import *
from test_support.paths import paths_for

#: Positions of the source households with a capital-gains copy.
CAPITAL_GAINS_POSITIONS = (2, 5, 9, 14, 20, 27, 33, 38, 44, 51)


def _source_labels(frame) -> pd.Series:
    """Each source household's group label, from the frame itself."""
    household = frame.table("household")
    person = frame.table("person")
    year_of_household = (
        person.drop_duplicates("person_household_id")
        .set_index("person_household_id")["source_year"]
        .reindex(household["household_id"].to_numpy())
        .to_numpy()
    )
    table = pd.DataFrame(
        {
            "source": household["household_source_id"].to_numpy(),
            "year": year_of_household,
            "copy": household["household_support_clone_index"].to_numpy(),
        }
    )
    grouped = table.groupby("source")
    return pd.Series(
        {
            int(source): (
                f"source_year={int(rows['year'].iloc[0])}|capital_gains_copy="
                + ("yes" if (rows["copy"] == CAPITAL_GAINS_COPY).any() else "no")
            )
            for source, rows in grouped
        }
    )


def _source_weights(frame) -> pd.Series:
    household = frame.table("household")
    return (
        pd.Series(
            frame.weights_for("household").values,
            index=household["household_source_id"].to_numpy(),
        )
        .groupby(level=0)
        .sum()
    )


def test_whole_source_households_enter_with_every_copy(base_sampler, tmp_path) -> None:
    frame = synthetic_base_frame(60, seed=3, capital_gains_sources=(2, 5, 9, 14))
    path, receipt = sample_synthetic_base(
        base_sampler, tmp_path, frame, fraction=0.25, seed=0
    )
    written = load_table_h5(path)
    source_copies = copies_by_source(frame)
    written_copies = copies_by_source(written)
    assert written_copies, "the sample holds no household"
    for source_id, households in written_copies.items():
        assert households == source_copies[source_id], (
            f"source household {source_id} entered without all its copies"
        )
    # Every copy enters with its persons and their group units.
    base_sampler.export_sampler.assert_units_nest_in_households(written.table("person"))
    assert set(written.table("person")["person_household_id"]) == set(
        written.table("household")["household_id"]
    )
    assert receipt["verification"]["passed"] is True
    assert receipt["selection"]["source_households"] == len(written_copies)
    assert receipt["selection"]["households"] == sum(
        len(households) for households in written_copies.values()
    )


def test_each_group_draws_its_share_and_keeps_its_weight_total(
    base_sampler, tmp_path
) -> None:
    frame = synthetic_base_frame(
        80, seed=5, capital_gains_sources=CAPITAL_GAINS_POSITIONS
    )
    path, receipt = sample_synthetic_base(
        base_sampler, tmp_path, frame, fraction=0.2, seed=4
    )
    labels = _source_labels(frame)
    source_weights = _source_weights(frame)
    assert set(receipt["strata"]) == set(labels.unique())
    assert any(label.endswith("capital_gains_copy=yes") for label in receipt["strata"])
    written = load_table_h5(path)
    written_weights = household_weights(written)
    base_weights = household_weights(frame)
    written_source = pd.Series(
        written.table("household")["household_source_id"].to_numpy(),
        index=written.table("household")["household_id"].to_numpy(),
    )
    for label, record in receipt["strata"].items():
        members = labels.index[labels.to_numpy() == label]
        eligible = len(members)  # nothing is kept: no rare input, no size rule
        expected = min(eligible, max(2, math.floor(0.2 * eligible)))
        assert record["drawn_noncertainty_source_households"] == expected
        drawn = set(written_source[written_source.isin(members)].unique())
        assert len(drawn) == expected
        in_group = written_source.index[written_source.isin(members).to_numpy()]
        assert math.isclose(
            float(written_weights.reindex(in_group).sum()),
            float(source_weights.reindex(members).sum()),
            rel_tol=1e-9,
        )
        # The receipt's group total is the written weights' total.
        assert (
            record["sampled_weight_total"]
            == (receipt["verification"]["stratum_weight_totals"][label])
        )
        # One factor for every copy of every drawn source household in the group.
        factors = written_weights.reindex(in_group) / base_weights.reindex(in_group)
        assert np.allclose(
            factors.to_numpy(), record["noncertainty_weight_factor"], rtol=1e-12
        )


def test_rare_input_source_households_are_kept_whole_at_source_weight(
    base_sampler, tmp_path
) -> None:
    # Positions 4 and 41 carry the rare input on their PUF copy only.
    frame = synthetic_base_frame(60, seed=1, rare_sources=(4, 41))
    path, receipt = sample_synthetic_base(
        base_sampler, tmp_path, frame, fraction=0.2, seed=2
    )
    assert receipt["certainty"].get("source_household_ids") == [5, 42]
    assert receipt["certainty"].get("source_household_reasons") == {
        "5": ["rare_keogh"],
        "42": ["rare_keogh"],
    }
    written_weights = household_weights(load_table_h5(path))
    base_weights = household_weights(frame)
    for source_id in (5, 42):
        for copy_index in (0, 1):
            household_id = copy_household_id(source_id, copy_index)
            assert household_id in written_weights.index, (
                f"copy {copy_index} of kept source household {source_id} is missing"
            )
            assert written_weights[household_id] == base_weights[household_id]
    # A group holding both kept and drawn source households keeps its weight
    # total; its kept copies keep their weights and its drawn copies take the
    # group's factor.
    labels = _source_labels(frame)
    source_weights = _source_weights(frame)
    written = load_table_h5(path)
    written_source = pd.Series(
        written.table("household")["household_source_id"].to_numpy(),
        index=written.table("household")["household_id"].to_numpy(),
    )
    for kept_source in (5, 42):
        label = labels[kept_source]
        record = receipt["strata"][label]
        assert record["certainty_source_households"] >= 1
        assert record["drawn_noncertainty_source_households"] >= 1
        members = labels.index[labels.to_numpy() == label]
        in_group = written_source.index[written_source.isin(members).to_numpy()]
        assert math.isclose(
            float(written_weights.reindex(in_group).sum()),
            float(source_weights.reindex(members).sum()),
            rel_tol=1e-9,
        )
        drawn = in_group[~written_source.reindex(in_group).isin([5, 42]).to_numpy()]
        factors = written_weights.reindex(drawn) / base_weights.reindex(drawn)
        assert np.allclose(
            factors.to_numpy(), record["noncertainty_weight_factor"], rtol=1e-12
        )


def test_the_default_path_checks_the_base_against_the_deny_list(
    base_sampler, tmp_path, monkeypatch
) -> None:
    """``refuse_denied=True`` (the command's default) hashes the base through
    ``h5_io.refuse_denied_pool_h5`` and checks it again with
    ``assert_h5_unchanged`` after the reads, under the tool's consumer label.
    A stub module stands in for ``h5_io`` so the engine is not built."""
    import types

    frame = synthetic_base_frame(20, seed=4)
    source = write_synthetic_base(tmp_path, frame)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    calls: list[tuple[str, str]] = []

    def refuse_denied_pool_h5(path, *, consumer):
        calls.append(("refuse", consumer))
        assert Path(path) == source.resolve()
        return digest

    def assert_h5_unchanged(path, sha256, *, consumer):
        calls.append(("unchanged", consumer))
        assert Path(path) == source.resolve()
        assert sha256 == digest

    stub = types.ModuleType("microcosm.build.us_runtime.h5_io")
    stub.refuse_denied_pool_h5 = refuse_denied_pool_h5
    stub.assert_h5_unchanged = assert_h5_unchanged
    monkeypatch.setitem(sys.modules, "microcosm.build.us_runtime.h5_io", stub)
    receipt = base_sampler.sample_base(
        source,
        tmp_path / "out",
        fraction=0.5,
        probes=base_fixture_probes(),
        write_dataset=write_table_h5,
    )
    assert [kind for kind, _ in calls] == ["refuse", "unchanged"]
    assert {consumer for _, consumer in calls} == {
        "US base source-household sampler (tools/sample_us_base_households.py)"
    }
    assert receipt["source"]["sha256"] == digest


def test_the_dominant_household_rule_weights_each_copy_by_its_own_weight(
    base_sampler, tmp_path
) -> None:
    """Source household 4 (position 3) has 1e9 of capital gains on its
    capital-gains copy, whose weight is 2% of its PUF copy's; source household
    21 (position 20) has 4e9 on its PUF copy. Forty other source households
    have 5e6 each on their PUF copies. Each copy's amount counts at that
    copy's own weight, so 21 dominates and 4 does not; counted at the summed
    weight of its copies, 4's amount would weigh about a hundred times more."""
    frame = synthetic_base_frame(
        60,
        seed=7,
        capital_gains_sources=(3,),
        tail_gains={3: 1e9},
        puf_gains={20: 4e9}
        | {position: 5e6 for position in range(15, 56) if position != 20},
    )
    path, receipt = sample_synthetic_base(
        base_sampler,
        tmp_path,
        frame,
        fraction=0.1,
        seed=1,
        size_certainty_multiplier=2.0,
    )
    reasons = receipt["certainty"].get("source_household_reasons", {})
    assert "capital_gains:size" in reasons.get("21", [])
    assert "capital_gains:size" not in reasons.get("4", [])
    gains = receipt["capital_gains"]
    assert gains["inputs"] == [
        "long_term_capital_gains_before_response",
        "short_term_capital_gains",
    ]
    assert gains["size_certainty"]["source_households"] >= 1
    written_weights = household_weights(load_table_h5(path))
    base_weights = household_weights(frame)
    for copy_index in (0, 1):
        household_id = copy_household_id(21, copy_index)
        assert written_weights[household_id] == base_weights[household_id]


def test_root_attributes_are_copied_onto_the_sample(base_sampler, tmp_path) -> None:
    frame = synthetic_base_frame(40, seed=2)
    path, receipt = sample_synthetic_base(base_sampler, tmp_path, frame, fraction=0.3)
    assert read_root_attributes(path) == BASE_ROOT_ATTRIBUTES
    assert receipt["output"]["root_attributes"] == sorted(BASE_ROOT_ATTRIBUTES)
    assert receipt["source"]["root_attributes"] == BASE_ROOT_ATTRIBUTES


class _SampleBaseCalledError(Exception):
    pass


def test_the_cli_defaults_to_five_percent_and_seed_zero(
    base_sampler, tmp_path, monkeypatch
) -> None:
    passed: dict = {}

    def record_options(*arguments, **options):
        passed.update(options)
        passed["arguments"] = arguments
        raise _SampleBaseCalledError

    monkeypatch.setattr(base_sampler, "sample_base", record_options)
    with pytest.raises(_SampleBaseCalledError):
        base_sampler.main(
            ["--base", str(tmp_path / BASE_FILENAME), "--out", str(tmp_path / "out")]
        )
    assert passed["fraction"] == 0.05
    assert passed["seed"] == 0


def test_the_receipt_names_the_base_and_both_tools(base_sampler, tmp_path) -> None:
    frame = synthetic_base_frame(40, seed=4, capital_gains_sources=(1, 7))
    path, receipt = sample_synthetic_base(base_sampler, tmp_path, frame, fraction=0.3)
    source = tmp_path / "base" / BASE_FILENAME
    assert receipt.get("kind") == "us_base_source_household_sample"
    assert receipt["tool"] == "tools/sample_us_base_households.py"
    assert receipt["source"]["path"] == str(source.resolve())
    assert (
        receipt["source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert receipt["source"]["source_households"] == 40
    assert receipt["source"]["copies"]["2"]["households"] == 2
    assert receipt["output"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt["design"]["fraction"] == 0.3
    export_sampler = (
        paths_for("microcosm-build").repository
        / "tools"
        / ("sample_us_export_households.py")
    )
    assert receipt["tool_source"]["tools"] == {
        "tools/sample_us_export_households.py": hashlib.sha256(
            export_sampler.read_bytes()
        ).hexdigest()
    }
    written = json.loads((tmp_path / "base-sample" / "sample_receipt.json").read_text())
    assert written == receipt


def test_the_draw_depends_only_on_the_seed(base_sampler, tmp_path) -> None:
    frame = synthetic_base_frame(80, seed=6, capital_gains_sources=(4, 10, 30))
    source = write_synthetic_base(tmp_path, frame)
    first = sample_base_file(base_sampler, source, tmp_path / "first", seed=3)
    again = sample_base_file(base_sampler, source, tmp_path / "again", seed=3)
    other = sample_base_file(base_sampler, source, tmp_path / "other", seed=4)
    first_ids = first["selection"].get("selected_source_household_ids_sha256")
    assert first_ids is not None
    assert first_ids == again["selection"]["selected_source_household_ids_sha256"]
    assert first_ids != other["selection"]["selected_source_household_ids_sha256"]
    first_weights = household_weights(load_table_h5(Path(first["output"]["path"])))
    again_weights = household_weights(load_table_h5(Path(again["output"]["path"])))
    pd.testing.assert_series_equal(first_weights, again_weights)


def test_a_base_without_copy_columns_is_refused(base_sampler, tmp_path) -> None:
    frame = synthetic_base_frame(20, seed=1)
    tables = {entity: frame.table(entity) for entity in US_ENTITIES}
    tables["household"] = tables["household"].drop(
        columns=["household_source_id", "household_support_clone_index"]
    )
    source = tmp_path / "base" / BASE_FILENAME
    source.parent.mkdir()
    write_tables_h5(tables, frame.weights_for("household").values, source)
    write_root_attributes(source, BASE_ROOT_ATTRIBUTES)
    with pytest.raises(ValueError, match="household_source_id"):
        sample_base_file(base_sampler, source, tmp_path / "out")


def test_a_source_household_with_two_rows_of_one_copy_is_refused(
    base_sampler, tmp_path
) -> None:
    frame = synthetic_base_frame(20, seed=1)
    tables = {entity: frame.table(entity) for entity in US_ENTITIES}
    household = tables["household"].copy()
    # Copy 1 of source household 3 claims copy index 0, which copy 0 holds.
    household.loc[
        household["household_id"] == copy_household_id(3, 1),
        "household_support_clone_index",
    ] = 0
    tables["household"] = household
    source = tmp_path / "base" / BASE_FILENAME
    source.parent.mkdir()
    write_tables_h5(tables, frame.weights_for("household").values, source)
    write_root_attributes(source, BASE_ROOT_ATTRIBUTES)
    with pytest.raises(ValueError, match="more than one household"):
        sample_base_file(base_sampler, source, tmp_path / "out")


def test_copies_that_disagree_on_source_year_are_refused(
    base_sampler, tmp_path
) -> None:
    frame = synthetic_base_frame(20, seed=1)
    tables = {entity: frame.table(entity) for entity in US_ENTITIES}
    person = tables["person"].copy()
    copy_of_source_two = person["person_household_id"] == copy_household_id(2, 1)
    person.loc[copy_of_source_two, "source_year"] = 1999
    tables["person"] = person
    source = tmp_path / "base" / BASE_FILENAME
    source.parent.mkdir()
    write_tables_h5(tables, frame.weights_for("household").values, source)
    write_root_attributes(source, BASE_ROOT_ATTRIBUTES)
    with pytest.raises(ValueError, match="source_year"):
        sample_base_file(base_sampler, source, tmp_path / "out")


def _provenance_module():
    """``microcosm.build.us_runtime.support_provenance``, loaded from its file
    under a private name, so its package's init does not run."""
    import importlib.util

    path = (
        paths_for("microcosm-build").repository
        / "packages/microcosm-build/src/microcosm/build/us_runtime/support_provenance.py"
    )
    spec = importlib.util.spec_from_file_location("_base_sampler_provenance", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_copy_columns_match_the_provenance_module(base_sampler) -> None:
    """The tool spells the provenance module's names, and this test reads them
    without importing ``microcosm.build.us_runtime``, whose package init
    builds the engine wherever policyengine-us is installed."""
    before = set(sys.modules)
    provenance = _provenance_module()
    imported = sorted(
        name
        for name in set(sys.modules) - before
        if name == "microcosm.build.us_runtime"
        or name.startswith("microcosm.build.us_runtime.")
    )
    assert imported == []
    assert getattr(base_sampler, "SOURCE_ID_COLUMN", None) == (
        provenance.support_source_id_column("household")
    )
    assert getattr(base_sampler, "COPY_INDEX_COLUMN", None) == (
        provenance.support_clone_index_column("household")
    )
    assert getattr(base_sampler, "CAPITAL_GAINS_COPY_INDEX", None) == (
        provenance.PUF_CAPITAL_GAINS_TAIL_CLONE_INDEX
    )


_ENGINE_FREE_CHECK = r"""
import importlib.abc, json, sys
from pathlib import Path

repo, work, prefixes = sys.argv[1], sys.argv[2], tuple(sys.argv[3:])


class RefuseEngineImports(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            raise ImportError(f"the engine-free base sampler path imported {name}")
        return None


sys.meta_path.insert(0, RefuseEngineImports())
sys.path.insert(0, repo)
from test_support.microcosm_build import us_base_subsample as fixtures

base_sampler = fixtures._load_tool(
    "sample_us_base_households", "sample_us_base_households.py"
)
frame = fixtures.synthetic_base_frame(40, seed=1, capital_gains_sources=(3, 9))
_, receipt = fixtures.sample_synthetic_base(base_sampler, Path(work), frame)
print(
    json.dumps(
        {
            "kind": receipt.get("kind"),
            "verified": receipt["verification"]["passed"],
            "engine_modules": fixtures.loaded_engine_modules(),
        }
    )
)
"""


def test_the_fixture_path_imports_no_engine(tmp_path) -> None:
    """With probes and a writer passed and the deny-list check off, the
    sampler never imports policyengine-us or ``microcosm.build.us_runtime``
    (whose package init builds the engine's tax-benefit system)."""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _ENGINE_FREE_CHECK,
            str(paths_for("microcosm-build").repository),
            str(tmp_path),
            *ENGINE_MODULE_PREFIXES,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result == {
        "kind": "us_base_source_household_sample",
        "verified": True,
        "engine_modules": [],
    }
