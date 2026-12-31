"""Build the 2024 ACS SNAP utility shares from a local csv_hus.zip."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from microcosm.build.us_runtime import heating_cost as cost


def build(path, out=cost.REFERENCE, chunksize=100_000, check=None):
    """Write the pair. ``check`` reads the finished CSV before it replaces ``out``."""
    parts, counts = [], []
    columns = {*cost.CODES, "TEN", "FS", "ST", "STATE", "WGTP", "NP", "TYPEHUGQ"}
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != cost.ARCHIVE_SHA256:
            raise ValueError("Wrong SHA-256 for 2024 ACS csv_hus.zip")
        source.seek(0)
        with ZipFile(source) as archive:
            _collect(archive, columns, chunksize, parts, counts)
    by_state = pd.concat(counts).groupby(level=0).sum()
    cost.check_unknown(by_state)
    totals = pd.concat(parts).groupby(level=cost.KEYS).sum()
    for mode in cost.MODES[1:]:
        totals[mode] /= totals.weight
    provenance = {
        "source": "ACS 1-year housing PUMS, csv_hus.zip",
        "year": 2024,
        "sha256": cost.ARCHIVE_SHA256,
        "weight": "WGTP",
        "unknown_and_occupied_by_state": by_state.to_dict("index"),
    }
    with TemporaryDirectory(dir=out.parent) as directory:
        csv = Path(directory) / out.name
        meta = csv.with_suffix(".json")
        totals[["count", "weight", *cost.MODES[1:]]].to_csv(csv)
        provenance["csv_sha256"] = hashlib.sha256(csv.read_bytes()).hexdigest()
        meta.write_text(json.dumps(provenance, indent=2) + "\n")
        if check is not None:
            check(csv)
        # The JSON goes first and comes last, on the way in and on the way
        # back. A stop in between leaves a CSV without its JSON at most, which
        # no build reads.
        named = out.with_suffix(".json")
        previous = [(p, p.read_bytes()) for p in (out, named) if p.exists()]
        try:
            named.unlink(missing_ok=True)
            csv.replace(out)
            meta.replace(named)
        except BaseException:
            named.unlink(missing_ok=True)
            out.unlink(missing_ok=True)
            for path, data in previous:
                path.write_bytes(data)
            raise


def _collect(archive, columns, chunksize, parts, counts):
    for member in ("psam_husa.csv", "psam_husb.csv"):
        with archive.open(member) as stream:
            for chunk in pd.read_csv(
                stream, chunksize=chunksize, usecols=columns.__contains__
            ):
                h = chunk.loc[(chunk.TYPEHUGQ == 1) & (chunk.NP > 0)].copy()
                h["state_fips"] = h["ST" if "ST" in h else "STATE"]
                data = cost.survey(h)
                counts.append(data.groupby("state").unknown.agg(["sum", "size"]))
                data = data.loc[~data.unknown].copy()
                data["weight"] = h.WGTP
                data["count"] = 1
                for mode in cost.MODES[1:]:
                    data[mode] *= data.weight
                for omit in (None, "building", "state"):
                    if omit:
                        data[omit] = 0
                    rows = data if omit else data.loc[data.building != 0]
                    parts.append(rows.groupby(cost.KEYS).sum())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    # Read the pair as the builds do. This names a missing state row.
    build(parser.parse_args(argv).archive, cost.REFERENCE, check=cost.reference)
    table = cost.reference()
    print(f"{len(table)} rows, CSV SHA-256 {table.attrs['csv_sha256']}")


if __name__ == "__main__":
    main()
