"""Shared fixtures for the US base H5 sampler tests.

``tools/sample_us_base_households.py`` writes a seeded sample of a US base H5
(``tools/build_us_puf_support_base.py``'s output) for the 5% national run. A
base H5 holds each source household in two or three copies, told apart by
``household_support_clone_index`` and sharing ``household_source_id``: copy 0
is the ASEC record, copy 1 its PUF tax-detail copy and copy 2, on some source
households only, the capital-gains copy, whose weight is split off copy 1.
These helpers build a small base shaped that way, write it in
``USSingleYearDataset``'s layout with the base's root attributes, and run the
sampler on it without the engine.

Like ``us_export_subsample``, this module must never import
``microcosm.build.us_runtime`` (or anything that does): with policyengine-us
installed, that package's init builds the engine's whole tax-benefit system.
"""

# ruff: noqa: F401

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.units import US_SCHEMA
from test_support.microcosm_build.us_export_subsample import (
    ENGINE_MODULE_PREFIXES,
    US_ENTITIES,
    SamplerProbe,
    _load_tool,
    load_table_h5,
    loaded_engine_modules,
    write_table_h5,
    write_tables_h5,
)

SOURCE_YEARS = (2022, 2023, 2024)
STATES = (6, 24, 36, 48, 12)
#: The support channel of each copy index in a base H5.
COPY_CHANNELS = {0: "asec", 1: "puf_tax_detail", 2: "puf_tax_detail"}
CAPITAL_GAINS_COPY = 2
#: Copy ``k`` of source household ``s`` is base household ``k * stride + s``.
COPY_ID_STRIDE = 100_000
#: The share of a capital-gains source household's PUF copy weight that its
#: capital-gains copy takes.
CAPITAL_GAINS_COPY_WEIGHT_SHARE = 0.02
BASE_FILENAME = "base_populace_us_2024_puf_support.h5"
#: Root attributes shaped like the 19 October base H5's.
BASE_ROOT_ATTRIBUTES = {
    "populace_congressional_district_vintage_crosswalk_sha256": "a3" * 32,
    "populace_congressional_district_vintage_target": "119th_congress",
    "populace_geography_ladder_artifact_sha256": "68" * 32,
    "populace_geography_ladder_vintages": '{"block": "2020_tabulation_blocks"}',
}


@pytest.fixture(scope="module")
def base_sampler():
    return _load_tool("sample_us_base_households", "sample_us_base_households.py")


def copy_household_id(source_id: int, copy_index: int) -> int:
    return copy_index * COPY_ID_STRIDE + source_id


def synthetic_base_frame(
    n_sources: int = 40,
    *,
    seed: int = 0,
    capital_gains_sources: tuple[int, ...] = (),
    rare_sources: tuple[int, ...] = (),
    tail_gains: Mapping[int, float] | None = None,
    puf_gains: Mapping[int, float] | None = None,
) -> Frame:
    """A base frame: each source household as copies 0 and 1, plus copy 2 on
    ``capital_gains_sources`` (positions), stored copy by copy.

    - Every copy of a source household holds the same persons, source year
      and state; copies 0 and 1 hold the same wages.
    - ``keogh_distributions`` is nonzero only on the PUF tax-detail copy
      (copy 1) of ``rare_sources``: a rare input one copy carries.
    - ``long_term_capital_gains_before_response`` is ``puf_gains[position]``
      (default 0) on copy 1's first person and ``tail_gains[position]``
      (default 2,000,000) on copy 2's.
    - Copy 2 takes :data:`CAPITAL_GAINS_COPY_WEIGHT_SHARE` of copy 1's weight;
      the tax-unit table marks its tax units with the capital-gains transfer
      columns, as the base stage does.
    """
    rng = np.random.default_rng(seed)
    tail_gains = dict(tail_gains or {})
    puf_gains = dict(puf_gains or {})
    capital_gains = set(capital_gains_sources)
    sources = []
    for position in range(n_sources):
        size = int(rng.integers(1, 5))
        sources.append(
            {
                "position": position,
                "source_id": position + 1,
                "size": size,
                "split": size >= 2 and bool(rng.random() < 0.35),
                "year": SOURCE_YEARS[int(rng.integers(0, len(SOURCE_YEARS)))],
                "state": STATES[int(rng.integers(0, len(STATES)))],
                "weight": float(100.0 + rng.integers(0, 4_000) / 4.0),
                "wages": [
                    float(rng.integers(0, 90_000)) if index < 2 else 0.0
                    for index in range(size)
                ],
            }
        )
    person_rows, household_rows, tax_unit_rows = [], [], []
    spm_rows, family_rows, weights = [], [], []
    for copy_index in (0, 1, CAPITAL_GAINS_COPY):
        for source in sources:
            position = source["position"]
            if copy_index == CAPITAL_GAINS_COPY and position not in capital_gains:
                continue
            household_id = copy_household_id(source["source_id"], copy_index)
            tail_weight = source["weight"] * CAPITAL_GAINS_COPY_WEIGHT_SHARE
            if copy_index == 0:
                weight = source["weight"]
            elif copy_index == 1:
                weight = source["weight"] - (
                    tail_weight if position in capital_gains else 0.0
                )
            else:
                weight = tail_weight
            weights.append(weight)
            household_rows.append(
                {
                    "household_id": household_id,
                    "household_source_id": source["source_id"],
                    "household_support_channel": COPY_CHANNELS[copy_index],
                    "household_support_clone_index": copy_index,
                    "state_fips": source["state"],
                }
            )
            tax_units = 2 if source["split"] else 1
            for second in range(tax_units):
                tax_unit_rows.append(
                    {
                        "tax_unit_id": household_id * 10 + second,
                        "tax_unit_source_id": source["source_id"] * 10 + second,
                        "tax_unit_support_clone_index": copy_index,
                        "puf_capital_gains_tail_manifest_version": (
                            4 if copy_index == CAPITAL_GAINS_COPY else 0
                        ),
                        "puf_capital_gains_tail_transfer_applied": (
                            copy_index == CAPITAL_GAINS_COPY
                        ),
                        "puf_capital_gains_tail_donor_source_id": (
                            500_000 + source["source_id"] * 10 + second
                            if copy_index == CAPITAL_GAINS_COPY
                            else 0
                        ),
                    }
                )
            spm_rows.append({"spm_unit_id": household_id * 100})
            family_rows.append({"family_id": household_id * 1000})
            for index in range(source["size"]):
                person_id = household_id * 10 + index
                second = 1 if source["split"] and index >= source["size"] // 2 else 0
                if copy_index == 1 and index == 0:
                    gains = float(puf_gains.get(position, 0.0))
                elif copy_index == CAPITAL_GAINS_COPY and index == 0:
                    gains = float(tail_gains.get(position, 2_000_000.0))
                else:
                    gains = 0.0
                person_rows.append(
                    {
                        "person_id": person_id,
                        "tax_unit_role_input": (
                            "HEAD"
                            if index == 0 or (second and index == 1)
                            else "DEPENDENT"
                        ),
                        "charitable_cash_donations": 0.0,
                        "charitable_non_cash_donations": 0.0,
                        "person_household_id": household_id,
                        "person_tax_unit_id": household_id * 10 + second,
                        "person_spm_unit_id": household_id * 100,
                        "person_family_id": household_id * 1000,
                        "person_marital_unit_id": person_id * 10,
                        "age": float(40 + index),
                        "source_year": source["year"],
                        "employment_income_before_lsr": source["wages"][index],
                        "keogh_distributions": (
                            4_000.0
                            if copy_index == 1
                            and position in rare_sources
                            and index == 0
                            else 0.0
                        ),
                        "long_term_capital_gains_before_response": gains,
                        "short_term_capital_gains": 0.0,
                    }
                )
    person = pd.DataFrame(person_rows)
    tables = {
        "person": person,
        "household": pd.DataFrame(household_rows),
        "tax_unit": pd.DataFrame(tax_unit_rows),
        "spm_unit": pd.DataFrame(spm_rows),
        "family": pd.DataFrame(family_rows),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": person["person_marital_unit_id"].to_numpy()}
        ),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.asarray(weights), WeightKind.CALIBRATED)},
    )


def write_root_attributes(path: Path, attributes: Mapping[str, object]) -> None:
    """Write root attributes with h5py, as the base stage does."""
    import h5py

    with h5py.File(path, "a") as h5:
        for name, value in attributes.items():
            h5.attrs[name] = value


def read_root_attributes(path: Path) -> dict[str, str]:
    """The file's own root attributes (not PyTables'), as text."""
    with pd.HDFStore(str(path), mode="r") as store:
        root = store.get_node("/")._v_attrs
        return {name: str(root[name]) for name in root._f_list("user")}


def write_base_h5(
    frame: Frame,
    path: Path,
    *,
    root_attributes: Mapping[str, object] | None = None,
    period: int = 2024,
) -> None:
    """Write ``frame`` as the base stage does: ``USSingleYearDataset``'s
    layout plus the base's root attributes."""
    write_table_h5(frame, path, period)
    write_root_attributes(
        path, BASE_ROOT_ATTRIBUTES if root_attributes is None else root_attributes
    )


def base_fixture_probes() -> tuple[SamplerProbe, ...]:
    """A rare input on PUF copies, a common one and an absent one."""
    return (
        SamplerProbe("rare_keogh", ("keogh_distributions",)),
        SamplerProbe("common_wages", ("employment_income_before_lsr",)),
        SamplerProbe("absent_input", ("not_a_stored_column",)),
    )


def write_synthetic_base(
    tmp_path: Path,
    frame: Frame,
    *,
    name: str = "base",
    root_attributes: Mapping[str, object] | None = None,
) -> Path:
    source = tmp_path / name / BASE_FILENAME
    source.parent.mkdir(parents=True, exist_ok=True)
    write_base_h5(frame, source, root_attributes=root_attributes)
    return source


def sample_base_file(
    base_sampler,
    source: Path,
    out_dir: Path,
    *,
    fraction: float = 0.25,
    seed: int = 0,
    probes=None,
    chunk_rows: int | None = 7,
    size_certainty_multiplier: float = 0.0,
    certainty_threshold: float = 5.0,
) -> dict:
    """Sample a written base without the engine; return the receipt.

    ``chunk_rows`` defaults to 7 so every table is read in many chunks. The
    dominant-household rule is off and the rare-input threshold is 5 unless
    asked otherwise, so the kept sets the tests pin stay exact whatever the
    tool's defaults become.
    """
    return base_sampler.sample_base(
        source,
        out_dir,
        fraction=fraction,
        seed=seed,
        probes=base_fixture_probes() if probes is None else probes,
        write_dataset=lambda sample, path, period: write_table_h5(sample, path, period),
        chunk_rows=chunk_rows,
        refuse_denied=False,
        size_certainty_multiplier=size_certainty_multiplier,
        certainty_threshold=certainty_threshold,
    )


def sample_synthetic_base(
    base_sampler,
    tmp_path: Path,
    frame: Frame,
    *,
    name: str = "base",
    root_attributes: Mapping[str, object] | None = None,
    **options,
) -> tuple[Path, dict]:
    """Write ``frame`` as a base, sample it; return (sample path, receipt)."""
    source = write_synthetic_base(
        tmp_path, frame, name=name, root_attributes=root_attributes
    )
    receipt = sample_base_file(
        base_sampler, source, tmp_path / f"{name}-sample", **options
    )
    return Path(receipt["output"]["path"]), receipt


def household_weights(frame: Frame) -> pd.Series:
    """Household weights indexed by household id."""
    return pd.Series(
        frame.weights_for("household").values,
        index=frame.table("household")["household_id"].to_numpy(),
    )


def copies_by_source(frame: Frame) -> dict[int, set[int]]:
    """Each source household's base household ids."""
    household = frame.table("household")
    grouped: dict[int, set[int]] = {}
    for household_id, source_id in zip(
        household["household_id"].to_numpy(),
        household["household_source_id"].to_numpy(),
        strict=True,
    ):
        grouped.setdefault(int(source_id), set()).add(int(household_id))
    return grouped


__all__ = [name for name in globals() if not name.startswith("__")]
