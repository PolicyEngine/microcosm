"""Tabulate large-family children from local, pinned March CPS ASEC ZIPs."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

from microcosm.build.us_runtime.education_assistance_source import (
    ASEC_EDUCATION_ASSISTANCE_ARCHIVES,
)
from microcosm.build.us_runtime.large_family import (
    BANDS,
    DEFINITION,
    averages,
    child_bands,
    provenance,
)


def count_archive(path):
    pin = next(
        (
            p
            for p in ASEC_EDUCATION_ASSISTANCE_ARCHIVES.values()
            if path.name == provenance(p)["archive"]
        ),
        None,
    )
    if pin is None:
        raise ValueError(f"No pinned survey year for {path.name}")
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != pin.zip_sha256:
            raise ValueError("Wrong archive hash")
        with zipfile.ZipFile(source) as archive:
            with archive.open(pin.member) as member:
                digest = hashlib.file_digest(member, "sha256").hexdigest()
                if digest != pin.member_sha256:
                    raise ValueError("Wrong person file hash")
            with archive.open(pin.member) as member:
                people = pd.read_csv(
                    member,
                    usecols=["SPM_ID", "PH_SEQ", "A_AGE", "WSAL_VAL", "MARSUPWT"],
                    dtype={"SPM_ID": str, "WSAL_VAL": float},
                )
    if len(people) != pin.rows:
        raise ValueError("Wrong person record count")
    if people[["A_AGE", "MARSUPWT"]].isna().any().any():
        raise ValueError("Missing age or person weight")
    masks = child_bands(
        people.PH_SEQ, people.SPM_ID, people.A_AGE, people.WSAL_VAL
    ).values()
    return str(pin.survey_year), {
        **provenance(pin),
        "counts": [round(people.MARSUPWT[m].sum() / 100) for m in masks],
        "records": [int(m.sum()) for m in masks],
        "families": [int(people.SPM_ID[m].nunique()) for m in masks],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    surveys = dict(map(count_archive, args.archive))
    if len(surveys) != len(args.archive):
        raise ValueError("Repeated survey year")
    data = {
        "definition": DEFINITION,
        "bands": BANDS,
        "surveys": surveys,
        "average": averages(surveys),
    }
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
