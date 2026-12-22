"""A UK local-area release candidate's manifest that passes every data check.

The candidate preflight's tests and the ``local_release`` part's tests start
from this ``rowwise_candidate_manifest.json`` and change one field to make one
check fail. Its geography block is the stand-in spine's, whose supports
``uk_full_build_cli.patch_support_register`` registers.
"""

from __future__ import annotations

from test_support.microcosm_build.uk_full_build_cli import synthetic_geography_binding


def good_candidate_manifest(*, dataset_path: str, dataset_sha256: str) -> dict:
    """The manifest of a release candidate whose dataset is ``dataset_path``."""

    return {
        "release_role": "dense",
        "parameters": {
            "release_candidate": True,
            "epochs": 2000,
            "n_clones": 5,
            "skip_holdout": False,
            "doctrine": {
                "max_weight_ratio": 10.0,
                "target_weight_rule": "nation_nested_loss_family_sized_sqrt_count",
                "solve_epochs": 2000,
                "clone_count": 5,
                "frs_vintages": ["2022_23", "2023_24", "2024_25"],
            },
        },
        "releasable": True,
        "blocked_at_f100": False,
        "solve": {
            "measure_resolution": {"blocks": 1},
            "target_weight_rule_override": {},
        },
        "fit": {"rotated_holdout": {"n_folds": 5, "mean_holdout_loss": 0.2}},
        "census_household_uprating": {
            "applied": True,
            "grains": {
                "constituency": {"factor": 1.0335597414671631},
                "local_authority": {"factor": 1.0335595204737118},
            },
            "household_cells": {
                "applied": True,
                "cells": 1,
                "total_cells": 1,
                "attempted_cells": 1,
                "eligible_cells": 1,
                "skipped_cells": 0,
                "holds": [
                    {
                        "target_name": "ons.census.households@E14000001",
                        "geography_level": "constituency",
                        "from_period": 2021,
                        "to_period": 2025,
                        "attempted": True,
                        "eligible": True,
                        "applied": True,
                        "skipped": False,
                        "reason": "census_vintage_hold_uprated",
                    }
                ],
            },
            "tenure_cells": {
                "applied": True,
                "cells": 1,
                "total_cells": 1,
                "attempted_cells": 1,
                "eligible_cells": 1,
                "skipped_cells": 0,
                "holds": [
                    {
                        "attempted": True,
                        "eligible": True,
                        "applied": True,
                        "skipped": False,
                        "target_name": "ons.tenure.owned_outright@E14000001",
                        "geography_level": "constituency",
                        "from_period": 2021,
                        "to_period": 2025,
                        "reason": "census_vintage_hold_uprated",
                    }
                ],
            },
        },
        "measure_exclusions": {
            "obr.housing_benefit": {
                "reason": "synthetic gap",
                "tracking": "microcosm#869",
                "approved_by": "synthetic_reviewer",
                "adjudication": "synthetic decision",
                "approved_on": "2026-09-03",
                "expires_on": "2026-10-03",
            }
        },
        "identity": {"spine": {"pin_verified": True}, "ladder": {"pin_verified": True}},
        "geography": {"assignment": synthetic_geography_binding()},
        "outputs": {"dataset": {"path": dataset_path, "sha256": dataset_sha256}},
    }
