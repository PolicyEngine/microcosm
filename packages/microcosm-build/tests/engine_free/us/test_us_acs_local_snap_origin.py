"""The report materialize consumes must come from the staged national build."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from test_support.microcosm_build.us_acs_local_release_tool import load_tool_module


@pytest.mark.parametrize(
    "case",
    [
        "matching",
        "other_report",
        "other_dataset",
        "other_build",
        "missing_record",
        "edited_record",
        "missing_snap",
        "missing_base",
    ],
)
def test_snap_report_must_match_the_staged_donor(tmp_path, monkeypatch, case):
    tool = load_tool_module()
    import build_us_fiscal_refresh_release as national

    targets = pd.DataFrame({"state_fips": ["06"], "target": [100]})
    monkeypatch.setattr(national, "_snap_state_target_table", lambda specs: targets)
    monkeypatch.setattr(tool, "snap_fill_asset_propensity_from_record", dict)
    report = tmp_path / "releases" / "toy" / "us_snap_state_take_up.json"
    report.parent.mkdir(parents=True)
    snap = {"fill_propensity": {"factor": 1}, "states": []}
    record = {
        "kind": national.US_BUILD_RECORD_KIND,
        "build": "old" if case == "other_build" else "new",
        "files": {
            "dataset": {"sha256": "b" * 64 if case == "other_dataset" else "a" * 64}
        },
        "take_up": {} if case == "missing_snap" else {"snap_state": snap},
    }
    if case != "missing_record":
        path = national._write_us_build_record(tmp_path, record)
        if case == "edited_record":
            path.write_text(path.read_text().replace('"new"', '"edited"'))
    if case == "other_report":
        snap["fill_propensity"]["factor"] = 2
    report.write_text(json.dumps(snap))
    base = {"sha256": "a" * 64, "donor_release": {"build": "new"}}
    summary = tmp_path / "staging.summary.json"

    def read_targets():
        return tool.acs_local_snap_take_up_targets(
            "toy.jsonl",
            compiled=(SimpleNamespace(specs=[]), []),
            donor_snap_take_up=report,
            staged_donor=(summary, None if case == "missing_base" else base),
        )

    if case == "matching":
        result = read_targets()
        assert result["state_targets"] is targets
        assert result["fill_propensity"] == snap["fill_propensity"]
        assert result["fill_propensity_source"]["sha256"] == tool._sha256(report)
    else:
        with pytest.raises(SystemExit, match="materialize") as error:
            read_targets()
        assert str(report) in str(error.value)
        assert str(
            summary if case == "missing_base" else tmp_path / "build_record.json"
        ) in str(error.value)
