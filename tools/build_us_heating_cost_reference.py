"""Build the 2024 ACS SNAP utility shares from a local csv_hus.zip."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from microcosm.build.us_runtime import heating_cost as cost


def build(path, out=cost.REFERENCE, chunksize=100_000):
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
        # The old JSON goes first and the new one comes last. A stop between
        # them leaves a CSV without its JSON, which no build reads.
        backup = Path(directory) / "previous"
        backup.mkdir()
        previous = [p for p in (out.with_suffix(".json"), out) if p.exists()]
        try:
            for path in previous:
                shutil.move(path, backup)
            csv.replace(out)
            meta.replace(out.with_suffix(".json"))
        except BaseException:
            out.unlink(missing_ok=True)
            for path in reversed(previous):
                if (backup / path.name).exists():
                    shutil.move(backup / path.name, path)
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
    build(parser.parse_args(argv).archive, cost.REFERENCE)
    # Read the pair back as the builds do. This names a missing state row.
    table = cost.reference()
    print(f"{len(table)} rows, CSV SHA-256 {table.attrs['csv_sha256']}")


if __name__ == "__main__":
    main()
