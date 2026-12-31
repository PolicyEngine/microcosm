"""Optional SNAP utility input, with one common draw per source household."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.acs_pums import UTILITY_ANSWERS as CODES
from microcosm.build.us_runtime.acs_sources import load_acs_source_manifest
from microcosm.build.us_runtime.asec_household_type import ASEC_GROUP_QUARTERS_KINDS
from microcosm.build.us_runtime.household_batches import group_to_household_positions
from microcosm.calibrate.geography_constants import US_STATE_NUMERIC_FIPS_TO_POSTAL
from microcosm.frame.rules import ExportContract

MODES = ("off", "heating", "heating_or_electricity")
FLAG = "has_heating_cooling_expense"
OTHER = (
    "heating_type",
    "heating_expense",
    "has_heating_expense",
    "has_cooling_expense",
    "heating_cooling_expense",
)
REFERENCE = Path(__file__).with_name("heating_cost_2024.csv")
_FIRST_READ = {}  # Path of a table to the hash that this process read first.
ARCHIVE_SHA256 = load_acs_source_manifest().artifact("household").sha256
KEYS = ["state", "tenure", "building", "snap"]
ANSWERS = ["HFL", "ELEFP", "GASFP", "FULFP", "BLD", "TEN", "FS"]


def add_option(parser):
    parser.add_argument("--heating-cost", choices=MODES, default="off")


def _check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown heating cost setting {mode}")


def identity(mode):
    _check_mode(mode)
    if mode == "off":
        return {}
    return {
        "heating_cost": mode,
        "heating_cost_sha256": reference().attrs["csv_sha256"],
    }


def require_mode(metadata, mode):
    if metadata.get("heating_cost", "off") != mode:
        raise ValueError("Heating cost setting differs from staging or checkpoint")
    if (
        mode != "off"
        and metadata.get("heating_cost_sha256") != identity(mode)["heating_cost_sha256"]
    ):
        raise ValueError("Heating cost table differs from staging or checkpoint")


def input_list(mode):
    return {} if mode == "off" else {**identity(mode), "utility_inputs": [FLAG]}


def recorded(metadata, mode):
    """The setting and table that ``metadata`` names, whatever is on disk now."""
    if mode == "off":
        return {}
    return {
        **{key: metadata[key] for key in ("heating_cost", "heating_cost_sha256")},
        "utility_inputs": [FLAG],
    }


def contract(mode):
    if mode == "off":
        return ExportContract((), (FLAG,), (), ())
    return ExportContract((FLAG,), OTHER, (), ())


def reference(path=None):
    """Read and check a pair, by default the one that builds use."""
    path = REFERENCE if path is None else path
    if not path.is_file() or not path.with_suffix(".json").is_file():
        raise ValueError(
            "Run tools/build_us_heating_cost_reference.py on csv_hus.zip first."
        )
    meta = json.loads(path.with_suffix(".json").read_text())
    if (
        not isinstance(meta, dict)
        or meta.get("year") != 2024
        or meta.get("sha256") != ARCHIVE_SHA256
    ):
        raise ValueError("Wrong 2024 ACS heating cost archive")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if meta.get("csv_sha256") != digest:
        raise ValueError("Heating cost CSV SHA-256 mismatch")
    table = pd.read_csv(BytesIO(data)).set_index(KEYS)
    if not table.index.is_unique:
        raise ValueError("Duplicate heating cost rows")
    # Sparse building cells can fall back to these pooled rows.
    required = pd.MultiIndex.from_product(
        [[0, *US_STATE_NUMERIC_FIPS_TO_POSTAL], range(1, 5), [0], [1, 2]], names=KEYS
    )
    missing = required.difference(table.index)
    if len(missing):
        raise ValueError(
            f"Missing state or national heating cost rows: {missing.tolist()}"
        )
    # One run draws, checks and records with one table.
    if _FIRST_READ.setdefault(path, digest) != digest:
        raise ValueError("Heating cost table changed while the program ran")
    table.attrs["csv_sha256"] = digest
    return table


def cells(state, tenure, building, snap):
    b = pd.to_numeric(building, errors="coerce").fillna(0)
    category = np.select([b == 1, b.isin([2, 3]), b.between(4, 9)], [1, 2, 3])
    return pd.DataFrame(
        dict(state=state, tenure=tenure, building=category, snap=snap)
    ).astype(int)


def survey(homes):
    """Occupied housing only. Keep missing cost codes separate from no."""
    x = homes[ANSWERS].apply(pd.to_numeric, errors="coerce")
    electric = x.ELEFP == 3
    gas = (x.GASFP == 4) | ((x.GASFP == 2) & electric)
    paid = (
        (x.HFL.isin([1, 2]) & gas)
        | ((x.HFL == 2) & (x.GASFP == 3) & (x.FULFP == 3))
        | (x.HFL.isin([3, 7]) & electric)
        | (x.HFL.isin([4, 5, 6, 8]) & (x.FULFP == 3))
    )
    result = cells(homes.state_fips, x.TEN.fillna(0), x.BLD, x.FS.fillna(0))
    result["unknown"] = x.isna().any(axis=1)
    result["heating"] = paid
    result["heating_or_electricity"] = paid | electric
    return result


def check_unknown(counts):
    bad = counts.loc[counts["sum"] > 0.005 * counts["size"]]
    if not bad.empty:
        raise ValueError(
            f"Over 0.5% unknown ACS heating costs by state: {bad.to_dict('index')}"
        )


def draw(features, keys, table, mode):
    lookup = features[KEYS].copy()
    # An unknown matching code cannot be treated as a negative response.
    # Marginalize over that code using the same survey weights.
    for column in ("tenure", "snap"):
        if lookup[column].eq(0).any():
            rows = table.reset_index()
            rows[column] = 0
            rows[mode] *= rows.weight
            pooled = rows.groupby(KEYS).sum()
            pooled[mode] /= pooled.weight
            table = pd.concat([table, pooled])
    probability = np.full(len(keys), np.nan)
    for omit in (None, "building", "state"):
        if omit:
            lookup[omit] = 0
        rows = table.reindex(pd.MultiIndex.from_frame(lookup))
        use = np.isnan(probability)
        if omit != "state":
            use &= rows["count"].to_numpy() >= 50
        probability[use] = rows[mode].to_numpy()[use]
    if (
        not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Missing or invalid national heating cost share")
    return (
        stable_identity_uniforms(keys, seed=2024, salt="snap-utilities") < probability
    )


def validate(frame, mode, *, finished=True):
    _check_mode(mode)
    for entity in frame.schema.entities:
        columns = frame.table(entity).columns
        if mode != "off" and set(OTHER).intersection(columns):
            raise ValueError(f"Conflicting utility inputs on {entity}")
        if FLAG in columns and (mode == "off" or entity != "spm_unit"):
            raise ValueError(f"Unexpected {FLAG} on {entity}")
    if finished and mode != "off":
        units = frame.table("spm_unit")
        if FLAG not in units or units[FLAG].isna().any() or units[FLAG].dtype != bool:
            raise ValueError(f"Expected complete Boolean {FLAG}")


def household_features(frame):
    h = frame.table("household").reset_index(drop=True)
    p = frame.table("person")
    units = frame.table("spm_unit").set_index("spm_unit_id")
    order = ["person_id"]
    if "A_LINENO" in p:
        order.insert(0, "A_LINENO")
    if "is_household_head" in p:
        order.insert(0, "is_household_head")
    first = p[order + ["person_household_id"]].sort_values(
        order, ascending=[key != "is_household_head" for key in order]
    )
    fields = [
        "person_household_id",
        "person_spm_unit_id",
        "H_TENURE",
        "SPM_TENMORTSTATUS",
        "HRHTYPE",
        "source_household_id",
        "source_year",
        "PH_SEQ",
    ]
    first = p.loc[
        first.drop_duplicates("person_household_id").index,
        p.columns.intersection(fields),
    ]
    first = first.set_index("person_household_id")
    head = first.reindex(h.household_id).reset_index(drop=True)
    tenure = h.get("H_TENURE", h.get("tenure_type", head.get("H_TENURE")))
    codes = {
        1: 1,
        2: 3,
        3: 4,
        "OWNED_WITH_MORTGAGE": 1,
        "OWNED_OUTRIGHT": 2,
        "RENTED": 3,
        "NONE": 4,
    }
    ten = pd.Series(tenure, index=h.index).map(codes)
    if "tenure_type" in h:
        ten = ten.fillna(h.tenure_type.map(codes))
    if "spm_unit_tenure_type" in units:
        outright = head.person_spm_unit_id.map(units.spm_unit_tenure_type).eq(
            "OWNER_WITHOUT_MORTGAGE"
        )
    else:
        outright = head.get("SPM_TENMORTSTATUS", 0) == 2
    ten = ten.mask((ten == 1) & outright, 2)
    if "receives_snap" in units:
        reported = p.person_spm_unit_id.map(units.receives_snap)
    elif "SPM_SNAPSUB" in p:
        reported = p.SPM_SNAPSUB > 0
    else:
        reported = p.person_household_id.map(h.set_index("household_id").FS).eq(1)
    snap = h.household_id.map(reported.groupby(p.person_household_id).any())
    gq = h.get("HRHTYPE", head.get("HRHTYPE", pd.Series(index=h.index))).isin(
        ASEC_GROUP_QUARTERS_KINDS
    )
    source = h.get(
        "household_source_id",
        head.get("source_household_id", head.get("PH_SEQ", h.household_id)),
    )
    if "source_year" in head and "household_source_id" not in h:
        source = head.source_year.astype("string") + ":" + source.astype("string")
    bld = h.get("BLD", pd.Series(0, index=h.index))
    fs = pd.Series(np.where(snap, 1, 2), index=h.index)
    if "SERIALNO" in h:
        acs = h.SERIALNO.notna() & h.SERIALNO.ne("")
        gq = gq.where(~acs, h.TYPEHUGQ.ne(1))
        ten = ten.where(~acs, h.TEN.fillna(0))
        source = source.astype(object).where(~acs, h.SERIALNO)
        fs = fs.where(~acs, h.FS.fillna(0))
    if ten[~gq].isna().any() or source[~gq].isna().any():
        raise ValueError("Missing household tenure or source number")
    return cells(h.state_fips, ten.fillna(4), bld, fs), source, gq


def answers(frame, mode, table, *, audit=True):
    h = frame.table("household").reset_index(drop=True)
    features, keys, gq = household_features(frame)
    result = np.zeros(len(h), dtype=bool)
    missing = ~gq
    if "SERIALNO" in h:
        raw = h.loc[missing & h.SERIALNO.notna() & h.SERIALNO.ne("")]
        if not raw.empty:
            if not set(CODES).issubset(raw.columns):
                raise ValueError(
                    "Rebuild ACS staging with --heating-cost heating to retain survey codes"
                )
            observed = survey(raw)
            if audit:
                unique = observed.loc[~raw.SERIALNO.duplicated()]
                check_unknown(unique.groupby("state").unknown.agg(["sum", "size"]))
            known = observed.loc[~observed.unknown]
            result[known.index] = known[mode]
            missing.loc[known.index] = False
    if missing.any():
        result[missing] = draw(features.loc[missing], keys[missing], table, mode)
    return result


def with_heating_cost(frame, mode):
    validate(frame, mode, finished=False)
    if mode == "off":
        return frame
    values = answers(frame, mode, reference())
    positions = group_to_household_positions(frame, "spm_unit")
    return frame.with_columns("spm_unit", **{FLAG: values[positions]})
