"""The two rules beside the check constants (tracker task 2.1 · 6).

``least_strict_check_group_mode`` gives a build group's mode from its parts'
modes, and ``report_release_candidate`` gives a verification report's
``release_candidate`` from the release and its check results' parts.
"""

from __future__ import annotations

import pytest

from microcosm import diagnostics

US_NATIONAL = "microcosm-us-2024-national"
US_LOCAL = "microcosm-us-2024-local"
UK_NATIONAL = "microcosm-uk-2024-25-national"
UK_LOCAL = "microcosm-uk-2024-25-dense"
#: A sample build's reduction.
SAMPLED = {"sample_fraction": 0.05, "household_cap": None}


def test_least_strict_check_group_mode() -> None:
    least_strict = diagnostics.least_strict_check_group_mode

    assert least_strict(["enforce"]) == "enforce"
    assert least_strict(["enforce", "report"]) == "report"
    assert least_strict(["report", "skip", "enforce"]) == "skip"
    assert least_strict(mode for mode in ("enforce", "enforce")) == "enforce"
    with pytest.raises(ValueError, match="no mode"):
        least_strict([])
    with pytest.raises(ValueError, match="'strict'"):
        least_strict(["enforce", "strict"])


def _part(
    country: str,
    name: str,
    *,
    release_candidate: bool = True,
    reduced_build: dict | None = None,
) -> dict:
    """A finished part whose one stage passed."""

    return {
        "part": name,
        "checks_file": {
            "path": f"packages/microcosm-build/src/microcosm/build/{country}/checks.json",
            "sha256": "a" * 64,
            "version": 1,
        },
        "run": {
            "release_candidate": release_candidate,
            "reduced_build": reduced_build,
            "synthetic_smoke": False,
            "mode": "enforce",
            "conditions": {},
            "waivers": {},
            "policy_sha256": "b" * 64,
        },
        "finished": True,
        "stopped_at": None,
        "stages": [
            {
                "stage": f"{name}.end",
                "status": "passed",
                "decided_at": None,
                "outcomes": [
                    {
                        "entry": f"{country}_{name}_entry",
                        "check": f"{country}_{name}_check",
                        "criticality": "release_blocking",
                        "status": "passed",
                        "blocking": False,
                        "waived": False,
                        "reduced_build_record": None,
                        "reason": None,
                        "failures": [],
                        "details": {},
                        "evidence_sha256": None,
                    }
                ],
            }
        ],
    }


def _parts(country: str, *parts: dict) -> list[diagnostics.PartResultV1]:
    """The parts of a check results document holding ``parts``."""

    return diagnostics.CheckResultsV1.model_validate(
        {
            "schema_version": 1,
            "kind": "microcosm_check_results",
            "country": country,
            "parts": list(parts),
        }
    ).parts


def _uk_national_parts(**not_candidates: bool) -> list[diagnostics.PartResultV1]:
    names = ("spine", "calibration", "national_feed", "national", "national_release")
    return _parts(
        "uk",
        *(
            _part("uk", name, release_candidate=not not_candidates.get(name, False))
            for name in names
        ),
    )


@pytest.mark.parametrize(
    ("release", "parts", "expected"),
    [
        pytest.param(
            UK_NATIONAL,
            _uk_national_parts(calibration=True, national_feed=True),
            True,
            id="uk_national_calibration_not_a_candidate",
        ),
        pytest.param(
            US_NATIONAL,
            _parts(
                "us",
                _part("us", "base"),
                _part("us", "pool", release_candidate=False),
                _part("us", "national"),
                _part("us", "national_release"),
            ),
            True,
            id="us_national_pool_not_a_candidate",
        ),
        pytest.param(
            UK_LOCAL,
            _parts(
                "uk",
                *(
                    _part("uk", name, release_candidate=name == "local")
                    for name in (
                        "calibration",
                        "national",
                        "local",
                        "local_diagnostic",
                        "local_release",
                    )
                ),
            ),
            True,
            id="uk_local_area_local_part",
        ),
        pytest.param(
            US_LOCAL,
            _parts("us", _part("us", "local")),
            True,
            id="us_local_area_local_part",
        ),
        pytest.param(
            US_NATIONAL,
            _parts(
                "us",
                _part("us", "base"),
                _part("us", "pool"),
                _part("us", "national"),
                _part("us", "national_release", release_candidate=False),
            ),
            False,
            id="deciding_part_not_a_candidate",
        ),
        pytest.param(
            UK_NATIONAL,
            _parts(
                "uk",
                _part("uk", "spine"),
                _part("uk", "calibration"),
                _part("uk", "national"),
            ),
            False,
            id="deciding_part_missing",
        ),
        pytest.param(
            US_NATIONAL,
            _parts(
                "us",
                _part("us", "base"),
                _part("us", "pool", release_candidate=False, reduced_build=SAMPLED),
                _part("us", "national"),
                _part("us", "national_release"),
            ),
            False,
            id="a_part_reduced",
        ),
    ],
)
def test_report_release_candidate(
    release: str, parts: list[diagnostics.PartResultV1], expected: bool
) -> None:
    assert diagnostics.report_release_candidate(release, parts) is expected


def test_report_release_candidate_refuses_an_unknown_release() -> None:
    """The US evidence release has no deciding part, so the function gives it
    no value."""

    assert diagnostics.RELEASE_CANDIDACY_PARTS == {
        (US_NATIONAL, None): "national_release",
        (US_NATIONAL, "source_enrichment"): "source_enrichment",
        ("microcosm-us-2024-receipt-donor", "source_enrichment"): "source_enrichment",
        (US_LOCAL, None): "local",
        (UK_NATIONAL, None): "national_release",
        (UK_LOCAL, None): "local",
        ("microcosm-be-2025-national", None): "national_release",
        ("microcosm-be-2026-national", None): "national_release",
    }
    parts = _parts("us", _part("us", "national"), _part("us", "national_release"))
    with pytest.raises(ValueError, match="'microcosm-us-2024-evidence'"):
        diagnostics.report_release_candidate("microcosm-us-2024-evidence", parts)
    # The receipt donor's builds are source enrichments only.
    with pytest.raises(ValueError, match="'microcosm-us-2024-receipt-donor'"):
        diagnostics.report_release_candidate("microcosm-us-2024-receipt-donor", parts)


@pytest.mark.parametrize(
    ("release", "release_type", "deciding"),
    [
        (US_NATIONAL, None, "national_release"),
        (US_NATIONAL, "calibration", "national_release"),
        (US_NATIONAL, "source_enrichment", "source_enrichment"),
        ("microcosm-us-2024-receipt-donor", "source_enrichment", "source_enrichment"),
        ("microcosm-us-2024-receipt-donor", None, None),
        (US_LOCAL, "source_enrichment", "local"),
    ],
)
def test_the_release_type_selects_the_deciding_part(
    release: str, release_type: str | None, deciding: str | None
) -> None:
    """A source enrichment's builds are decided by the part its tool runs
    (tracker task 3.1 · 10); every other ``release_type`` by the release's
    own part."""

    assert diagnostics.release_candidacy_part(release, release_type) == deciding
    if deciding is None:
        return
    candidate = _parts("us", _part("us", deciding))
    assert (
        diagnostics.report_release_candidate(
            release, candidate, release_type=release_type
        )
        is True
    )
