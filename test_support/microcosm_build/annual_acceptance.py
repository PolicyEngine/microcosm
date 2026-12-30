"""A small, assembly-ready county build and its real static-aging receipts."""

from pathlib import Path

import pandas as pd

from microcosm.build import us_annual_static_aging as annual
from test_support.microcosm_build import us_annual_local as aging
from test_support.microcosm_data import local_annual as local


def signed_uprating(columns, years, *, system):
    """Put the aggregate series on the column with both gains and losses."""
    totals, indices, mapping = aging.uprating_map(columns, years, system=system)
    wages, business = aging.MONETARY
    mapping[wages], mapping[business] = mapping[business], mapping[wages]
    return totals, indices, mapping


def acceptance_inputs(
    tmp_path: Path,
    monkeypatch,
    *,
    full_support=False,
    older_growth=1.1,
    id_offset=0,
    raking: str | None = None,
    person_dtypes: dict[str, str] | None = None,
    benefits: tuple[str, ...] = (),
) -> dict:
    """Use the assembler fixture's gates and the builder fixture's population."""
    root = tmp_path / "package"
    candidate = tmp_path / "candidate"
    report = tmp_path / "acceptance.json"
    evidence = tmp_path / "evidence.json"
    households = aging.default_households()
    if full_support:
        # Let the solver produce empty skipped-cell lists. Keep the original
        # earners in place for the signed total and index checks.
        ages = annual.age_cells(pd.Series(range(annual._SSA_AGE_TOP + 1)))
        households.extend(
            aging.Household(6, 1, 1.0, ((age, female, False, 0, 0, 0.0, 0.0),))
            for age in sorted(set(ages))
            for female in (False, True)
        )
    frame = aging.local_frame(households, id_offset=id_offset)
    if benefits:
        frame = frame.with_columns(
            "person",
            **{
                name: (frame.person.person_id * i).astype("float32")
                for i, name in enumerate(benefits, 1)
            },
        )
    if person_dtypes:
        # A column the builder only carries, such as a survey vintage.
        if "source_year" in person_dtypes:
            frame = frame.with_columns("person", source_year=2024)
        person = frame.person
        frame = frame.with_columns(
            "person",
            **{
                name: person[name].astype(dtype)
                for name, dtype in person_dtypes.items()
            },
        )
        assert dict(frame.person.dtypes[list(person_dtypes)]) == person_dtypes
    ssa = aging.write_ssa_csv(tmp_path / "ssa.csv")
    # Give the household with a gain different growth from the one with a loss.
    # The two are in different states and counties, so both share limits matter.
    population = pd.read_csv(ssa)
    older = (population.Year > 2024) & (population.Age >= 85)
    population.loc[older, ["M Tot", "F Tot"]] *= older_growth
    population.to_csv(ssa, index=False)

    with monkeypatch.context() as patch:
        aging.install_engine_stand_ins(patch)
        patch.setattr(annual, "uprating_series", signed_uprating)
        patch.setattr(
            local,
            "write_local_h5",
            lambda path, year, **_: aging.write_local_base(path, frame, period=year),
        )
        base = local.local_build_folder(root, households=len(households))
        # The stand-in builder and the local release fixture pin different Cores.
        runtime = annual._runtime_provenance()
        runtime["versions"]["policyengine-core"] = local.BUILT_WITH_CORE["version"]
        runtime["versions"]["pandas"] = pd.__version__
        patch.setattr(annual, "_runtime_provenance", lambda: runtime)
        solver = (
            {"epochs": 2}
            if raking is None
            else {"aging_method": "raking", "raking_bounds": raking}
        )
        annual.build_annual_static_aging(
            base_build_dir=base,
            base_artifact_root=root,
            output_dir=candidate,
            ssa_csv=ssa,
            ssa_sha256=local.sha256(ssa),
            model_source=tmp_path,
            model_commit="c" * 40,
            model_version=local.BUILT_WITH_MODEL["version"],
            years=[2026, 2027],
            end_year=2027,
            **solver,
        )

    return {
        "root": root,
        "base": base,
        "candidate": candidate,
        "report": report,
        "evidence": evidence,
        "argv": [
            "--base-build-dir",
            str(base),
            "--base-artifact-root",
            str(root),
            "--candidate-dir",
            str(candidate),
            "--out-report",
            str(report),
            "--out-evidence",
            str(evidence),
            "--max-state-share-change",
            "0.1",
            "--max-county-share-change",
            "0.1",
            "--max-demographic-relative-error",
            "0.2",
            "--max-total-relative-error",
            "1e-10",
        ],
    }
