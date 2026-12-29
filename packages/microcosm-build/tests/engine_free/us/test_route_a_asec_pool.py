"""Route A pools main's default ASEC years, with the registries' pins.

Max's d2603 (2026-11-07) moved Route A's driver (``tools/route_a/route_a.sh``)
and its Modal base plan template
(``docs/us-modal-stage-route-a-rerun-base-plan.json``) from income years
2022-2024 to main's default pool,
:data:`microcosm.build.us_runtime.asec_sources.ASEC_DEFAULT_POOL_INCOME_YEARS`
(income years 2023-2025, ASEC 2024-2026). Both write their years and pins out
instead of deriving them, so these tests hold them to the registries:

- The driver's and the template's pooled years equal the default pool. A PR
  that pins a newer year moves the default pool, so it fails here until it
  moves Route A as well.
- Every pooled year sits in all four year-keyed registries.
- Every ASEC pin the driver or the template carries is its registry's: the
  digest, the byte count and the file name, and the LKWEEKS archive's.
- The driver's base command is the default-pool registration's command, flag
  for flag and value for value except file locations (a differential test).
- ``check_commit`` parses the build commit's registries and refuses one
  that does not pin each pooled year's digest under that year: a digest in a
  comment, under another year or outside the registry does not pass.
  ``tools/route_a/check_registry_pins.py`` does the parsing.
- The default-pool registration differs from the rerun registration only in
  its pool, its seeded LKWEEKS archive, its crosswalk and its facts file check,
  and its argv builder maps any pool
  year for year (a Hypothesis property).
- The default-pool registration passes the crosswalk of the pinned facts file's
  district plan, the template names that facts file, and the runner refuses a
  plan with a facts file other than the one its commit pins.
- The template as it stood before d2603 still validates on main, on its own
  2022-2024 pool: the student debt pilot's base (d2606) runs on it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import ModuleType, SimpleNamespace
from urllib.parse import urlsplit

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime import weeks_unemployed
from microcosm.build.us_runtime.asec_sources import (
    ASEC_DEFAULT_POOL_INCOME_YEARS,
    ASEC_SOURCE_ARTIFACTS,
)
from microcosm.build.us_runtime.congressional_district_geography import (
    SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID,
    congressional_district_distribution_from_ledger_facts,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    DEFAULT_CONGRESSIONAL_DISTRICT_SOURCE_PLAN,
    congressional_district_crosswalk_source_plan,
    congressional_district_plan_prefix,
    load_congressional_district_vintage_crosswalk,
    translate_congressional_district_facts_to_current_vintage,
)
from microcosm.build.us_runtime.education_assistance_source import (
    ASEC_EDUCATION_ASSISTANCE_ARCHIVES,
)
from microcosm.build.us_runtime.public_assistance_type_source import (
    ASEC_PUBLIC_ASSISTANCE_TYPE_AUDIT_PINS,
)
from microcosm.build.us_runtime.spm_role_source import ASEC_SPM_ROLE_SOURCES
from test_support.git_repositories import NO_BACKGROUND_MAINTENANCE
from test_support.microcosm_build.route_a_driver import (
    ROUTE_A_TOOLS,
    run_driver_settings,
)
from test_support.microcosm_build.us_modal_stage_plan_tool import (
    ROOT,
    ROUTE_A_BASE_COMMAND,
    plan_lib,
)

TEMPLATE = ROOT / "docs" / "us-modal-stage-route-a-rerun-base-plan.json"
#: TEMPLATE as it stood at 9b7a4544b, before d2603, byte for byte: the 18
#: October rerun's template, which the student debt pilot's base (d2606) also
#: takes, on income years 2022-2024 (EqRC, 2026-11-09).
PRE_D2603_TEMPLATE = (
    ROUTE_A_BASE_COMMAND.parent / "route_a_rerun_base_plan_9b7a4544b.json"
)
PRE_D2603_TEMPLATE_SHA256 = (
    "9d4e911606f304cf97d75a2156d0b5541a8b043b18ba839f3cf67eb7c2c52242"
)
DEFAULT_POOL_TOOL = plan_lib.US_PUF_SUPPORT_BASE_2023_2025
BLOCK_V1_TOOL_NAME = "us-puf-support-base-block-v1"
SEED = plan_lib.LKWEEKS_ARCHIVE_SEED
ASEC_PIN_REL = "packages/microcosm-build/src/microcosm/build/us_runtime/asec_sources.py"
EDU_PIN_REL = (
    "packages/microcosm-build/src/microcosm/build/us_runtime/"
    "education_assistance_source.py"
)
FEED_PIN_REL = "packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json"
# Where these tests tell route_a.sh its inputs live.
_INPUT_ROOT = "/route-a"
_STORAGE = f"{_INPUT_ROOT}/storage"
_EDU = f"{_INPUT_ROOT}/edu"
_ASEC_ROLE = re.compile(r"asec_(\d{4})_h5")
_EDUCATION_ROLE = re.compile(r"asec_education_(\d{4})_zip")
_MAPPING_FLAGS = ("--asec-h5", "--asec-h5-sha256", "--asec-education-source")


def _template_plan() -> plan_lib.Plan:
    data = json.loads(TEMPLATE.read_text())
    # The template refuses validation until an operator picks the commit.
    data["source"]["commit"] = "0" * 40
    return plan_lib.parse_plan(data)


def _block_v1_plan() -> plan_lib.Plan:
    """The template's inputs, given to the tool that draws blocks."""

    data = json.loads(TEMPLATE.read_text())
    data["source"]["commit"] = "0" * 40
    data["tool"] = BLOCK_V1_TOOL_NAME
    return plan_lib.parse_plan(data)


def _years(roles, pattern: re.Pattern[str]) -> list[int]:
    return [int(match.group(1)) for role in roles if (match := pattern.fullmatch(role))]


def _archive_name(url: str) -> str:
    return PurePosixPath(urlsplit(url).path).name


def _driver_settings() -> dict[str, str]:
    names = {role: ref.filename for role, ref in _template_plan().inputs.items()}
    return {
        "STORAGE": _STORAGE,
        "EDU": _EDU,
        "FEED": f"{_INPUT_ROOT}/feed/{names['base_ledger_facts']}",
        "LADDER": f"{_INPUT_ROOT}/ladder/{names['block_ladder_npz']}",
    }


def _driver_rows(tmp_path: Path) -> dict[str, list[str]]:
    """input_rows(): role -> [path, sha256, bytes, where main pins it]."""

    result = run_driver_settings(tmp_path, _driver_settings(), "\ninput_rows\n")
    assert result.returncode == 0, result.stderr.decode()
    rows = {}
    for line in result.stdout.decode().splitlines():
        role, *fields = line.split("|")
        rows[role] = fields
    return rows


def _driver_base_argv(
    tmp_path: Path, overrides: dict[str, str] | None = None
) -> list[str]:
    """The base command of route_a.sh section 4, as bash expands it."""

    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    match = re.search(r'(?ms)^  write_config base .*?--out "\$BASE_OUT"$', source)
    assert match is not None, "route_a.sh has no base write_config"
    state = f"{plan_lib.WORK_ROOT}/state"
    commands = "\n".join(
        [
            "",
            # The driver's write_config takes six settings and '--', then argv.
            "write_config() { shift 7; printf '%s\\0' \"$@\"; }",
            f"PY={plan_lib.IMAGE_VENV}/bin/python",
            f"W={plan_lib.IMAGE_REPO_ROOT}",
            f"BASE_CKPT={state}/{plan_lib.PUF_SUPPORT_BASE_CHECKPOINTS}",
            f"BASE_OUT={state}/{plan_lib.PUF_SUPPORT_BASE_OUT}",
            "base_disk=26",
            "BUILD_ENV='{}'",
            # Section 4 fills the location arguments just before the command.
            "base_location_args",
            match.group(0),
            "",
        ]
    )
    result = run_driver_settings(
        tmp_path, {**_driver_settings(), **(overrides or {})}, commands
    )
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode().rstrip("\0").split("\0")


def _as_staged(
    argv: list[str], plan: plan_lib.Plan, rows: dict[str, list[str]]
) -> list[str]:
    """Move each input the driver names to where the Modal runner stages it.

    ``rows`` is :func:`_driver_rows`: the path the driver verified for each
    role. Only that whole path moves, so a command that reads a file of the
    same name from another directory keeps its path, and the differential test
    fails on it (round-1 review of #1559).
    """

    staged = {
        rows[role][0]: plan_lib.input_local_path(plan_lib.WORK_ROOT, ref)
        for role, ref in plan.inputs.items()
        if role in rows
    }

    def move(value: str) -> str:
        year, eq, rest = value.partition("=")
        if eq and year.isdigit():
            return f"{year}={move(rest)}"
        return staged.get(value, value)

    return [move(value) for value in argv]


def _mapping(argv: list[str], flag: str) -> list[tuple[int, str]]:
    pairs = []
    for index, value in enumerate(argv[:-1]):
        if value == flag:
            year, _, rest = argv[index + 1].partition("=")
            pairs.append((int(year), rest))
    return pairs


def test_route_a_pools_main_s_default_asec_years(tmp_path: Path) -> None:
    default = set(ASEC_DEFAULT_POOL_INCOME_YEARS)
    rows = _driver_rows(tmp_path)
    assert set(_years(rows, _ASEC_ROLE)) == default
    assert set(_years(rows, _EDUCATION_ROLE)) == default
    argv = _driver_base_argv(tmp_path)
    for flag in _MAPPING_FLAGS:
        assert {year for year, _ in _mapping(argv, flag)} == default, flag

    plan = _template_plan()
    assert plan.tool is DEFAULT_POOL_TOOL
    assert set(_years(plan.inputs, _ASEC_ROLE)) == default
    assert set(_years(plan.inputs, _EDUCATION_ROLE)) == default
    pool = plan_lib.PUF_SUPPORT_BASE_POOLS[plan.tool.name]
    assert tuple(sorted(pool.asec_years)) == ASEC_DEFAULT_POOL_INCOME_YEARS
    # Route A pools newest first, as it did for 2022-2024; the order is part of
    # the build because the tool pools and locks the years in the order given.
    assert [year for year, _ in _mapping(argv, "--asec-h5")] == list(pool.asec_years)
    assert list(pool.asec_years) == sorted(default, reverse=True)


def test_every_pooled_year_sits_in_all_four_registries(tmp_path: Path) -> None:
    rows = _driver_rows(tmp_path)
    plan = _template_plan()
    pooled = {
        *_years(rows, _ASEC_ROLE),
        *_years(rows, _EDUCATION_ROLE),
        *_years(plan.inputs, _ASEC_ROLE),
        *_years(plan.inputs, _EDUCATION_ROLE),
    }
    assert pooled
    for registry in (
        ASEC_SOURCE_ARTIFACTS,
        ASEC_EDUCATION_ASSISTANCE_ARCHIVES,
        ASEC_SPM_ROLE_SOURCES,
        ASEC_PUBLIC_ASSISTANCE_TYPE_AUDIT_PINS,
    ):
        assert pooled <= set(registry)


def test_every_driver_asec_pin_is_its_registry_s(tmp_path: Path) -> None:
    rows = _driver_rows(tmp_path)
    for year in _years(rows, _ASEC_ROLE):
        path, sha256, size, pinned_by = rows[f"asec_{year}_h5"]
        artifact = ASEC_SOURCE_ARTIFACTS[year]
        assert (path, sha256, int(size)) == (
            f"{_STORAGE}/{artifact.filename}",
            artifact.sha256,
            artifact.size_bytes,
        )
        assert pinned_by.endswith("asec_sources.py ASEC_SOURCE_ARTIFACTS")
    for year in _years(rows, _EDUCATION_ROLE):
        path, sha256, size, pinned_by = rows[f"asec_education_{year}_zip"]
        archive = ASEC_EDUCATION_ASSISTANCE_ARCHIVES[year]
        assert (path, sha256, int(size)) == (
            f"{_EDU}/{_archive_name(archive.zip_url)}",
            archive.zip_sha256,
            archive.zip_size_bytes,
        )
        assert pinned_by.endswith(
            "education_assistance_source.py ASEC_EDUCATION_ASSISTANCE_ARCHIVES"
        )


def test_every_template_asec_pin_is_its_registry_s() -> None:
    plan = _template_plan()
    pool = plan_lib.PUF_SUPPORT_BASE_POOLS[plan.tool.name]
    expected = {}
    for year in pool.asec_years:
        artifact = ASEC_SOURCE_ARTIFACTS[year]
        expected[f"asec_{year}_h5"] = (artifact.sha256, artifact.filename)
    for year in pool.education_years:
        archive = ASEC_EDUCATION_ASSISTANCE_ARCHIVES[year]
        expected[f"asec_education_{year}_zip"] = (
            archive.zip_sha256,
            _archive_name(archive.zip_url),
        )
    lkweeks = (
        weeks_unemployed.ASEC_2023_WEEKS_UNEMPLOYED_ZIP_SHA256,
        _archive_name(weeks_unemployed.ASEC_2023_WEEKS_UNEMPLOYED_ZIP_URL),
    )
    expected[SEED.input] = lkweeks
    for role, (sha256, name) in expected.items():
        ref = plan.inputs[role]
        assert ref.uri == f"volume://{plan_lib.cas_volume_path(sha256, name)}", role
        assert ref.sha256 == sha256, role
    # The LKWEEKS archive is the income-2022 Census archive, which the tool
    # pins once for both uses; the runner seeds the tool's cache with it.
    assert lkweeks == (
        ASEC_EDUCATION_ASSISTANCE_ARCHIVES[2022].zip_sha256,
        _archive_name(ASEC_EDUCATION_ASSISTANCE_ARCHIVES[2022].zip_url),
    )
    assert SEED.sha256 == lkweeks[0]
    assert PurePosixPath(SEED.path).name == lkweeks[1]


def test_the_default_pool_crosswalk_is_on_the_pinned_facts_file_s_plan() -> None:
    # The base draws districts from the SOI district rows of the pinned facts
    # file, and the crosswalk refuses rows of another Congress's plan.
    argv = plan_lib.planned_argv(_template_plan())
    flag = "--congressional-district-vintage-crosswalk"
    passed = PurePosixPath(argv[argv.index(flag) + 1])
    in_tree = passed.relative_to(plan_lib.IMAGE_REPO_ROOT)
    crosswalk = load_congressional_district_vintage_crosswalk(ROOT / in_tree)
    assert congressional_district_crosswalk_source_plan(crosswalk) == (
        DEFAULT_CONGRESSIONAL_DISTRICT_SOURCE_PLAN
    )
    # The file the command passes is the one the registration verifies.
    (row,) = plan_lib.tree_file_rows(DEFAULT_POOL_TOOL, ROOT)
    assert (row["path"], row.get("problem")) == (str(in_tree), None)


def test_the_default_pool_crosswalk_carries_a_district_row_into_the_draw() -> None:
    # The base's congressional_district_assignment step, up to the draw, on one
    # made-up return count of the record set and district plan it reads.
    crosswalk = load_congressional_district_vintage_crosswalk(
        ROOT / DEFAULT_POOL_TOOL.tree_files["cd_vintage_crosswalk"].path
    )
    plan = DEFAULT_CONGRESSIONAL_DISTRICT_SOURCE_PLAN
    returns = {
        "value": 1000.0,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {
            "level": "congressional_district",
            "id": f"{congressional_district_plan_prefix(plan)}0101",
        },
        "layout": {"record_set_id": SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID},
        "observed_measure": {"source_measure_id": "return_count", "unit": "count"},
        "source": {"source_name": "irs_soi"},
        "source_record_id": "made-up-row",
    }
    distribution = congressional_district_distribution_from_ledger_facts(
        translate_congressional_district_facts_to_current_vintage([returns], crosswalk)
    )
    assert set(distribution["state_fips"]) == {"01"}
    assert distribution["sampling_weight"].sum() == pytest.approx(1000.0)


def test_the_template_names_the_facts_file_main_pins() -> None:
    pinned = json.loads((ROOT / FEED_PIN_REL).read_text())["facts_sha256"]
    facts = _template_plan().inputs["base_ledger_facts"]
    assert facts.sha256 == pinned
    assert facts.uri == (f"volume://{plan_lib.cas_volume_path(pinned, facts.filename)}")


def test_the_runner_refuses_a_facts_file_the_commit_does_not_pin(
    tmp_path: Path,
) -> None:
    plan = _template_plan()
    planned = plan.inputs["base_ledger_facts"].sha256
    pin = tmp_path / FEED_PIN_REL
    pin.parent.mkdir(parents=True)

    def problem(text: str | None) -> object:
        pin.unlink(missing_ok=True)
        if text is not None:
            pin.write_text(text)
        (row,) = plan_lib.tree_pin_rows(plan, tmp_path)
        assert (row["name"], row["path"]) == ("base_ledger_facts", FEED_PIN_REL)
        return row.get("problem")

    assert problem(json.dumps({"facts_sha256": planned})) is None
    # The refusal names the digest the commit needs.
    assert "a" * 64 in str(problem(json.dumps({"facts_sha256": "a" * 64})))
    for unreadable in (None, "{", "[]", "{}", json.dumps({"facts_sha256": None})):
        assert "no readable facts_sha256" in str(problem(unreadable)), unreadable


def test_only_the_default_pool_registrations_read_the_commit_s_facts_pin() -> None:
    # The historical registrations' commits and facts files are fixed, and a
    # plan of theirs keeps validating.
    readers = {name for name, tool in plan_lib.TOOLS.items() if tool.tree_pins}
    assert readers == {DEFAULT_POOL_TOOL.name, BLOCK_V1_TOOL_NAME}


def test_the_driver_s_base_command_is_the_default_pool_registration_s(
    tmp_path: Path,
) -> None:
    plan = _template_plan()
    modal = plan_lib.tokenize_stage_argv(plan_lib.planned_argv(plan))
    rows = _driver_rows(tmp_path)
    driver = plan_lib.tokenize_stage_argv(
        _as_staged(_driver_base_argv(tmp_path), plan, rows)
    )
    assert driver == modal
    # Every path became a token, and every staged input but the seeded LKWEEKS
    # archive is named: the same files, digests, years and order on both sides.
    assert not [value for value in driver if value.startswith(_INPUT_ROOT)]
    named = {
        match for value in modal for match in re.findall(r"<input:([a-z0-9_]+)>", value)
    }
    assert named == set(plan.inputs) - {SEED.input}


def test_staging_moves_the_verified_path_not_a_file_of_the_same_name(
    tmp_path: Path,
) -> None:
    plan = _template_plan()
    rows = _driver_rows(tmp_path)
    verified = rows["asec_2025_h5"][0]
    staged = plan_lib.input_local_path(plan_lib.WORK_ROOT, plan.inputs["asec_2025_h5"])
    misplaced = f"{_EDU}/{PurePosixPath(verified).name}"
    assert misplaced != verified
    assert _as_staged(
        ["--asec-h5", f"2025={verified}", "--asec-h5", f"2025={misplaced}"],
        plan,
        rows,
    ) == ["--asec-h5", f"2025={staged}", "--asec-h5", f"2025={misplaced}"]


#: The SOI district draw that block_v1 replaces: two flags with a value, one without.
#: The legacy rule's district draw, which block_v1 drops. Both rules keep the
#: feed: the base ages the PUF donor from it (microcosm#1248).
_DISTRICT_DRAW_FLAGS = {
    "--assign-congressional-districts": 0,
    "--congressional-district-seed": 1,
}


def _without(argv: list[str], flags: dict[str, int]) -> list[str]:
    """``argv`` without each named flag and its value count."""

    kept, index = [], 0
    while index < len(argv):
        if argv[index] in flags:
            index += 1 + flags[argv[index]]
            continue
        kept.append(argv[index])
        index += 1
    return kept


def _load_builder():
    path = ROUTE_A_TOOLS.parent / "build_us_puf_support_base.py"
    spec = importlib.util.spec_from_file_location("build_us_puf_support_base", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_block_v1_swaps_only_the_base_s_district_draw(tmp_path: Path) -> None:
    # The default stays the published run's command: the differential test
    # above holds it to the legacy Modal registration flag for flag.
    legacy = _driver_base_argv(tmp_path)
    assert "--location-rule" not in legacy
    block_v1 = _driver_base_argv(tmp_path, {"LOCATION_RULE": "block_v1"})
    assert not set(_DISTRICT_DRAW_FLAGS) & set(block_v1)
    rule = block_v1.index("--location-rule")
    assert block_v1[rule : rule + 4] == [
        "--location-rule",
        "block_v1",
        "--location-seed",
        "0",
    ]
    # Everything else is the legacy command: the same inputs, pool and order,
    # with the feed that ages the PUF donor and the ladder both draws sample. The
    # crosswalks differ: the legacy draw reads the pinned facts file's district
    # rows, so it takes the crosswalk of their plan. block_v1 reads no district
    # row, and keeps the 117th's.
    crosswalk = "--congressional-district-vintage-crosswalk"
    location = {"--location-rule": 1, "--location-seed": 1, crosswalk: 1}
    assert _without(block_v1, location) == _without(
        legacy, {**_DISTRICT_DRAW_FLAGS, crosswalk: 1}
    )
    for flag in ("--ledger-facts", "--block-ladder-artifact"):
        assert block_v1[block_v1.index(flag) + 1] == legacy[legacy.index(flag) + 1]
    assert [
        PurePosixPath(argv[argv.index(crosswalk) + 1]).name
        for argv in (legacy, block_v1)
    ] == [
        "congressional_district_vintage_crosswalk_118_to_119.csv",
        "congressional_district_vintage_crosswalk.csv",
    ]


def test_the_base_tool_accepts_the_driver_s_block_v1_command(tmp_path: Path) -> None:
    builder = _load_builder()
    argv = _driver_base_argv(tmp_path, {"LOCATION_RULE": "block_v1"})
    assert argv[1:3] == ["-B", "tools/build_us_puf_support_base.py"]
    # The tool's own parser runs _validate_block_v1_args; it opens no file.
    args = builder._parse_args(argv[3:])
    assert args.location_rule == "block_v1"
    assert args.location_seed == 0
    assert args.ledger_facts == Path(argv[argv.index("--ledger-facts") + 1])
    assert not args.assign_congressional_districts


@pytest.mark.parametrize("level", ["rest_of_tax_file", "whole_tax_file"])
def test_a_named_gains_level_adds_only_its_flag_to_the_base_command(
    tmp_path: Path, level: str
) -> None:
    builder = _load_builder()
    default = _driver_base_argv(tmp_path)
    assert "--puf-gains-level" not in default
    assert builder._parse_args(default[3:]).puf_gains_level == "rest_of_tax_file"
    argv = _driver_base_argv(tmp_path, {"PUF_GAINS_LEVEL": level})
    assert _without(argv, {"--puf-gains-level": 1}) == default
    assert argv.count("--puf-gains-level") == 1
    assert builder._parse_args(argv[3:]).puf_gains_level == level


def test_the_driver_s_block_v1_base_command_is_the_block_v1_registration_s(
    tmp_path: Path,
) -> None:
    assert BLOCK_V1_TOOL_NAME in plan_lib.TOOLS
    plan = _block_v1_plan()
    modal = plan_lib.tokenize_stage_argv(plan_lib.planned_argv(plan))
    rows = _driver_rows(tmp_path)
    driver = _driver_base_argv(tmp_path, {"LOCATION_RULE": "block_v1"})
    assert plan_lib.tokenize_stage_argv(_as_staged(driver, plan, rows)) == modal


def test_the_block_v1_registration_changes_only_the_location_draw() -> None:
    assert BLOCK_V1_TOOL_NAME in plan_lib.TOOLS
    tool = plan_lib.TOOLS[BLOCK_V1_TOOL_NAME]
    assert (
        dataclasses.replace(
            tool,
            name=DEFAULT_POOL_TOOL.name,
            argv_builder=DEFAULT_POOL_TOOL.argv_builder,
            tree_files=DEFAULT_POOL_TOOL.tree_files,
        )
        == DEFAULT_POOL_TOOL
    )
    # The draw reads no district row, so it keeps the 117th Congress's
    # crosswalk, which the release checks its districts against.
    assert dict(tool.tree_files) == {
        "cd_vintage_crosswalk": plan_lib.CD_VINTAGE_CROSSWALK_RERUN
    }
    flag = "--congressional-district-vintage-crosswalk"
    argv = plan_lib.planned_argv(_block_v1_plan())
    assert argv[argv.index(flag) + 1] == str(
        PurePosixPath(plan_lib.IMAGE_REPO_ROOT)
        / plan_lib.CD_VINTAGE_CROSSWALK_RERUN.path
    )


def test_the_block_v1_registration_reads_the_commit_s_facts_pin() -> None:
    # The runner refuses a facts file other than the one the plan's commit
    # pins. The base that draws blocks ages its PUF donor from that file, so
    # its plans need the same refusal.
    pins = plan_lib.TOOLS[BLOCK_V1_TOOL_NAME].tree_pins
    assert [pin.input for pin in pins] == ["base_ledger_facts"]


def test_the_argv_builder_refuses_an_unknown_location_rule() -> None:
    with pytest.raises(ValueError, match="location rule"):
        plan_lib.puf_support_base_argv_builder(
            plan_lib.PUF_SUPPORT_BASE_POOL_2023_2025, location_rule="block_v2"
        )


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *NO_BACKGROUND_MAINTENANCE, "-C", str(repo), *args], text=True
    ).strip()


#: The registries ``check_commit`` parses, as route_a.sh names them: the file,
#: the registry, its entry class and digest field, the digest each pooled year
#: must pin, and why the base needs that pin.
_REGISTRY_CHECKS = (
    (
        ASEC_PIN_REL,
        "ASEC_SOURCE_ARTIFACTS",
        "AsecSourceArtifact",
        "sha256",
        {
            year: ASEC_SOURCE_ARTIFACTS[year].sha256
            for year in ASEC_DEFAULT_POOL_INCOME_YEARS
        },
        "the base compares each CLI pin with this registry's entry for its year when there is one",
    ),
    (
        EDU_PIN_REL,
        "ASEC_EDUCATION_ASSISTANCE_ARCHIVES",
        "AsecEducationArchive",
        "zip_sha256",
        {
            year: ASEC_EDUCATION_ASSISTANCE_ARCHIVES[year].zip_sha256
            for year in ASEC_DEFAULT_POOL_INCOME_YEARS
        },
        "the base refuses an archive its registry does not pin",
    ),
)
_ZERO_PIN = "0" * 64


def _mutated(
    text: str, registry: str, wanted: dict[int, str], kind: str, year: int | None
) -> tuple[str, dict[int, str]]:
    """``text`` changed as ``kind`` says, and the digest each year then pins."""

    pinned = dict(wanted)
    if kind in ("zeroed", "commented", "outside"):
        text = text.replace(wanted[year], _ZERO_PIN)
        pinned[year] = _ZERO_PIN
    if kind == "commented":
        text += f"# {registry}[{year}] used to pin {wanted[year]}\n"
    elif kind == "outside":
        text += f'_STALE_PIN = "{wanted[year]}"\n'
    elif kind == "misplaced":
        other = year - 1
        text = (
            text.replace(wanted[year], "<swapped>")
            .replace(wanted[other], wanted[year])
            .replace("<swapped>", wanted[other])
        )
        pinned[year], pinned[other] = wanted[other], wanted[year]
    if kind in ("commented", "outside", "misplaced"):
        # Every pooled digest is still in the file, so a text search passes it.
        assert all(digest in text for digest in wanted.values())
    return text, pinned


def _registry_commit_lines(
    tmp_path: Path,
    texts: dict[str, str | bytes],
    *,
    checker: bool = True,
    overrides: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Commit ``texts`` (path -> source) and run ``check_commit`` on it.

    Returns the commit and the driver's ``BLOCKER``/``NOTE`` lines.
    ``overrides`` are further driver settings, such as ``PYTHON``.
    """

    if checker:
        # run_driver_settings runs a copy of the driver from tmp_path, its
        # SCRIPT_DIR, so the registry checker goes beside it.
        shutil.copy(
            ROUTE_A_TOOLS / "check_registry_pins.py",
            tmp_path / "check_registry_pins.py",
        )
    repo = tmp_path / "main-repo"
    for rel, text in texts.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            target.write_bytes(text)
        else:
            target.write_text(text, encoding="utf-8")
    _git(tmp_path, "init", "--quiet", str(repo))
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.com",
        "commit",
        "--quiet",
        "-m",
        "registries",
    )
    head = _git(repo, "rev-parse", "HEAD")
    result = run_driver_settings(
        tmp_path,
        {"MAIN": str(repo), **(overrides or {})},
        '\ncheck_commit HEAD HEAD\nprintf "BLOCKER %s\\n" '
        '${COMMIT_BLOCKERS[@]+"${COMMIT_BLOCKERS[@]}"}\nprintf "NOTE %s\\n" '
        '${COMMIT_NOTES[@]+"${COMMIT_NOTES[@]}"}\n',
    )
    assert result.returncode == 0, result.stderr.decode()
    return head, result.stdout.decode().splitlines()


def _registry_lines(lines: list[str], kind: str) -> list[str]:
    """The ``kind`` lines (``BLOCKER`` or ``NOTE``) about the two registries."""

    files = tuple(PurePosixPath(rel).name for rel, *_ in _REGISTRY_CHECKS)
    return [
        line
        for line in lines
        if line.startswith(f"{kind} ") and any(name in line for name in files)
    ]


def _registry_note(rel: str, registry: str, head: str) -> str:
    years = " ".join(
        str(pooled) for pooled in sorted(ASEC_DEFAULT_POOL_INCOME_YEARS, reverse=True)
    )
    return (
        f"NOTE {registry} in {PurePosixPath(rel).name} at {head} pins income "
        f"years {years} as the driver does"
    )


@pytest.mark.parametrize(
    ("kind", "year"),
    [
        ("intact", None),
        *[("zeroed", year) for year in ASEC_DEFAULT_POOL_INCOME_YEARS],
        # The round-1 review of #1559: income-2025's pin changed, with its old
        # digest left in a comment.
        ("commented", 2025),
        ("outside", 2024),
        # 2024's entry pins 2023's digest and 2023's pins 2024's.
        ("misplaced", 2024),
    ],
)
def test_check_commit_refuses_registries_that_do_not_pin_each_pooled_year(
    tmp_path: Path, kind: str, year: int | None
) -> None:
    texts, wrong = {}, []
    for rel, registry, _entry, _field, wanted, consequence in _REGISTRY_CHECKS:
        texts[rel], pinned = _mutated(
            (ROOT / rel).read_text(encoding="utf-8"), registry, wanted, kind, year
        )
        wrong += [
            (
                PurePosixPath(rel).name,
                registry,
                pooled,
                pinned[pooled],
                digest,
                consequence,
            )
            for pooled, digest in wanted.items()
            if pinned[pooled] != digest
        ]
    head, lines = _registry_commit_lines(tmp_path, texts)
    assert sorted(_registry_lines(lines, "BLOCKER")) == sorted(
        f"BLOCKER {name} at {head}: {registry}[{pooled}] pins {found}, not "
        f"{digest} ({consequence})"
        for name, registry, pooled, found, digest, consequence in wrong
    )
    assert bool(wrong) == (kind != "intact")
    for rel, registry, *_ in _REGISTRY_CHECKS:
        assert (_registry_note(rel, registry, head) in lines) == (
            registry not in {found[1] for found in wrong}
        )


_EDU_REGISTRY = "ASEC_EDUCATION_ASSISTANCE_ARCHIVES"
_EDU_CONSEQUENCE = "the base refuses an archive its registry does not pin"


def _registry_texts() -> dict[str, str]:
    return {
        rel: (ROOT / rel).read_text(encoding="utf-8") for rel, *_ in _REGISTRY_CHECKS
    }


@pytest.mark.parametrize("change", ["rekeyed", "overridden"])
def test_check_commit_refuses_a_registry_changed_around_its_entries(
    tmp_path: Path, change: str
) -> None:
    """Every entry and digest is untouched, but the registry no longer maps each
    pooled year to its entry: the comprehension keys the archives by survey
    year, or a later statement replaces income-2025's pin (round-2 review)."""

    texts = _registry_texts()
    text = texts[EDU_PIN_REL]
    if change == "rekeyed":
        assert text.count("archive.income_year: archive") == 1
        text = text.replace(
            "archive.income_year: archive", "archive.survey_year: archive"
        )
        line = next(
            number
            for number, source in enumerate(text.splitlines(), 1)
            if source.startswith(f"{_EDU_REGISTRY}:")
        )
        problem = (
            f"{_EDU_REGISTRY}'s comprehension at line {line} is not "
            "{e.income_year: e for e in (AsecEducationArchive(...), ...)} with no "
            "if clause, so its entries cannot be read from its source"
        )
    else:
        line = len(text.splitlines()) + 4
        text += (
            "\nimport dataclasses\n\n"
            f"{_EDU_REGISTRY}[2025] = dataclasses.replace(\n"
            f"    {_EDU_REGISTRY}[2025], zip_sha256='0' * 64\n)\n"
        )
        problem = (
            f"{_EDU_REGISTRY} may be rebound or changed at line {line}, so one "
            "statement does not show what it holds"
        )
    texts[EDU_PIN_REL] = text
    head, lines = _registry_commit_lines(tmp_path, texts)
    assert _registry_lines(lines, "BLOCKER") == [
        f"BLOCKER education_assistance_source.py at {head}: {problem} "
        f"({_EDU_CONSEQUENCE})"
    ]
    assert _registry_lines(lines, "NOTE") == [
        _registry_note(ASEC_PIN_REL, "ASEC_SOURCE_ARTIFACTS", head)
    ]


def test_check_commit_does_not_blame_the_commit_when_the_check_fails(
    tmp_path: Path,
) -> None:
    """Without its checker beside it the driver cannot read the registries, and
    the blocker says the check failed instead of what the base would do."""

    head, lines = _registry_commit_lines(tmp_path, _registry_texts(), checker=False)
    blockers = _registry_lines(lines, "BLOCKER")
    assert len(blockers) == len(_REGISTRY_CHECKS)
    for blocker, (rel, registry, *_) in zip(blockers, _REGISTRY_CHECKS, strict=True):
        assert blocker.startswith(
            f"BLOCKER the check of {registry} in {PurePosixPath(rel).name} at "
            f"{head} failed (exit 2): "
        ), blocker
        assert "check_registry_pins.py" in blocker
        assert "(the base refuses" not in blocker
    assert _registry_lines(lines, "NOTE") == []


def test_check_commit_streams_the_registry_s_bytes_to_the_checker(
    tmp_path: Path,
) -> None:
    """Command substitution drops a NUL byte, so a registry read into a shell
    variable parsed where Python refuses it (review of #1953). git's bytes go
    straight to the checker, which refuses the source."""

    sources = _registry_texts()
    texts: dict[str, str | bytes] = {
        **sources,
        ASEC_PIN_REL: sources[ASEC_PIN_REL].encode("utf-8") + b"_X = 1\x00\n",
    }
    head, lines = _registry_commit_lines(tmp_path, texts)
    blockers = _registry_lines(lines, "BLOCKER")
    assert len(blockers) == 1, blockers
    assert blockers[0].startswith(
        "BLOCKER the check of ASEC_SOURCE_ARTIFACTS in asec_sources.py at "
        f"{head} failed (exit 4): does not parse under Python "
    ), blockers[0]
    # The checker's final newline is not joined in as a trailing " | ".
    assert blockers[0].endswith("a broken file, or syntax newer than this Python")
    assert "(the base " not in blockers[0]
    assert _registry_lines(lines, "NOTE") == [
        _registry_note(EDU_PIN_REL, _EDU_REGISTRY, head)
    ]


def test_check_commit_keeps_the_checker_s_stderr_out_of_registry_problems(
    tmp_path: Path,
) -> None:
    """What the interpreter writes to stderr is noted, never a registry problem."""

    python = tmp_path / "python-that-warns"
    python.write_text(
        f'#!/bin/sh\necho "launcher warning" >&2\nexec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    texts = _registry_texts()
    wanted = _REGISTRY_CHECKS[1][4]
    texts[EDU_PIN_REL], _ = _mutated(
        texts[EDU_PIN_REL], _EDU_REGISTRY, wanted, "zeroed", 2025
    )
    head, lines = _registry_commit_lines(
        tmp_path, texts, overrides={"PYTHON": str(python)}
    )
    assert _registry_lines(lines, "BLOCKER") == [
        f"BLOCKER education_assistance_source.py at {head}: {_EDU_REGISTRY}[2025] "
        f"pins {_ZERO_PIN}, not {wanted[2025]} ({_EDU_CONSEQUENCE})"
    ]
    notes = _registry_lines(lines, "NOTE")
    for rel, registry, *_ in _REGISTRY_CHECKS:
        assert (
            f"NOTE the check of {registry} in {PurePosixPath(rel).name} at {head} "
            "also wrote to stderr: launcher warning"
        ) in notes
    assert _registry_note(ASEC_PIN_REL, "ASEC_SOURCE_ARTIFACTS", head) in notes


def test_the_registry_check_tells_an_absent_file_from_a_failed_read(
    tmp_path: Path,
) -> None:
    """An absent file blames the commit; a commit git cannot read does not."""

    shutil.copy(
        ROUTE_A_TOOLS / "check_registry_pins.py",
        tmp_path / "check_registry_pins.py",
    )
    repo = tmp_path / "main-repo"
    repo.mkdir()
    (repo / "README.md").write_text("fixture\n", encoding="utf-8")
    _git(tmp_path, "init", "--quiet", str(repo))
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.com",
        "commit",
        "--quiet",
        "-m",
        "no registries",
    )
    head = _git(repo, "rev-parse", "HEAD")
    unknown = "0" * 40
    result = run_driver_settings(
        tmp_path,
        {"MAIN": str(repo)},
        f'\ncheck_registry_pins {head} pins/registry.py PINS Pin sha256 "why" 2024=a'
        f'\ncheck_registry_pins {unknown} pins/registry.py PINS Pin sha256 "why" '
        '2024=a\nprintf "BLOCKER %s\\n" "${COMMIT_BLOCKERS[@]}"\n',
    )
    assert result.returncode == 0, result.stderr.decode()
    absent, unread = result.stdout.decode().splitlines()
    assert absent == f"BLOCKER registry.py is absent at {head} (why)"
    assert unread.startswith(
        f"BLOCKER could not read pins/registry.py at {unknown}: "
    ), unread
    assert "(why)" not in unread


def test_the_registry_check_reports_each_way_it_can_fail(tmp_path: Path) -> None:
    """Each failure gets its own message, and none blames the commit (round-2
    Sol review of #1953): a GIT_TRACE line on ls-tree's stderr leaves an absent
    file absent, a blob git cannot read after listing it is a failed read,
    and a checker that stops early or prints nothing is the check failing."""

    shutil.copy(
        ROUTE_A_TOOLS / "check_registry_pins.py",
        tmp_path / "check_registry_pins.py",
    )
    registry = _TOY_ENTRY + f"PINS = {{2024: {_pin(2024, 'a')}}}\n"
    repo = tmp_path / "main-repo"
    (repo / "pins").mkdir(parents=True)
    (repo / "pins" / "registry.py").write_text(registry, encoding="utf-8")
    (repo / "pins" / "lost.py").write_text(registry + "# lost\n", encoding="utf-8")
    # Larger than a pipe's buffer, so git can be writing when the checker exits.
    (repo / "pins" / "big.py").write_text(
        registry + "# padding\n" * 200_000, encoding="utf-8"
    )
    _git(tmp_path, "init", "--quiet", str(repo))
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.com",
        "commit",
        "--quiet",
        "-m",
        "registries",
    )
    head = _git(repo, "rev-parse", "HEAD")
    lost = _git(repo, "rev-parse", "HEAD:pins/lost.py")
    (repo / ".git" / "objects" / lost[:2] / lost[2:]).unlink()
    silent = tmp_path / "python-silent-3"
    silent.write_text("#!/bin/sh\ncat >/dev/null\nexit 3\n", encoding="utf-8")
    early = tmp_path / "python-early-127"
    early.write_text("#!/bin/sh\necho boom >&2\nexit 127\n", encoding="utf-8")
    for script in (silent, early):
        script.chmod(0o755)
    check = f"check_registry_pins {head} pins/{{}} PINS Pin sha256 why 2024=a"
    result = run_driver_settings(
        tmp_path,
        {"MAIN": str(repo)},
        "\nexport GIT_TRACE=1\n"
        + check.format("absent.py")
        + "\n"
        + check.format("registry.py")
        + "\nunset GIT_TRACE\n"
        + f"TMPDIR={shlex.quote(str(tmp_path / 'no-such-dir'))} "
        + check.format("registry.py")
        + "\n"
        + check.format("lost.py")
        + f"\nPYTHON={shlex.quote(str(silent))} "
        + check.format("registry.py")
        + f"\nPYTHON={shlex.quote(str(early))} "
        + check.format("big.py")
        + '\nprintf "BLOCKER %s\\n" "${COMMIT_BLOCKERS[@]}"'
        + '\nprintf "NOTE %s\\n" "${COMMIT_NOTES[@]}"\n',
    )
    assert result.returncode == 0, result.stderr.decode()
    lines = result.stdout.decode().splitlines()
    blockers = [line for line in lines if line.startswith("BLOCKER ")]
    assert [line for line in lines if line.startswith("NOTE ")] == [
        f"NOTE PINS in registry.py at {head} pins income years 2024 as the driver does"
    ]
    assert len(blockers) == 5, blockers
    assert blockers[0] == f"BLOCKER absent.py is absent at {head} (why)"
    assert blockers[1] == (
        f"BLOCKER the check of PINS in registry.py at {head} could not start: "
        "mktemp -d failed"
    )
    assert blockers[2].startswith(f"BLOCKER could not read pins/lost.py at {head}: ")
    assert "(why)" not in blockers[2]
    assert blockers[3] == (
        f"BLOCKER the check of PINS in registry.py at {head} failed (exit 3) with "
        "no problem lines"
    )
    assert blockers[4] == (
        f"BLOCKER the check of PINS in big.py at {head} failed (exit 127): boom"
    )


def _check_registry(source: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROUTE_A_TOOLS / "check_registry_pins.py"),
            *arguments,
        ],
        input=source,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


_TOY_ENTRY = """
from dataclasses import dataclass, replace
from types import MappingProxyType


@dataclass(frozen=True)
class Pin:
    income_year: int
    sha256: str
"""
#: The line the toy registry starts on: the one after _TOY_ENTRY.
_TOY_LINE = _TOY_ENTRY.count("\n") + 1


def _pin(year: int, digest: str) -> str:
    return f"Pin(income_year={year}, sha256={digest!r})"


_A, _B = _pin(2024, "a"), _pin(2023, "b")
_UNREAD = "so its entries cannot be read from its source"
_CHANGED = "so one statement does not show what it holds"
_COMPREHENSION = (
    "is not {e.income_year: e for e in (Pin(...), ...)} with no if clause, " + _UNREAD
)
_TOY_REGISTRY = f"PINS = {{2024: {_A}, 2023: {_B}}}"
#: A stand-in for ``len`` that returns 2023's entry.
_LEN = "lambda mapping: mapping[2023]"
#: Statements after the registry that move 2023's pin when the module runs.
_PIN_MOVES = (
    f"PINS[2023] = {_pin(2023, 'z')}",
    f"PINS.update({{2023: {_pin(2023, 'z')}}})",
    "del PINS[2023]",
    f"PINS |= {{2023: {_pin(2023, 'z')}}}",
    "PINS[2023].__dict__['sha256'] = 'z'",
    # Through a method call on an entry, or on what get returns (Sol review
    # of #1953).
    "PINS[2023].__dict__.update(sha256='z')",
    "PINS.get(2023).__dict__.update(sha256='z')",
    "PINS.get(2023).__dict__['sha256'] = 'z'",
    # := in a comprehension binds in the enclosing scope, here the module's.
    "_ = [(PINS := {}) for _ in (0,)]",
    "PINS.get(2023).__dict__['sha256'] += 'z'",
    "PINS.pop(2023)",
    # Through any expression that carries the registry or an entry, with no
    # alias (round-2 Sol review of #1953).
    "(PINS if True else {})[2023].__dict__['sha256'] = 'z'",
    "(PINS.get(2023) or None).__dict__.update(sha256='z')",
    "(PINS,)[0][2023].__dict__['sha256'] = 'z'",
    "(PINS | {})[2023].__dict__['sha256'] = 'z'",
    "list(PINS.values())[1].__dict__.update(sha256='z')",
    "(lambda: PINS)()[2023].__dict__['sha256'] = 'z'",
    "vars(PINS[2023])['sha256'] = 'z'",
    # A default is evaluated where the function is defined.
    "def audit(_m=(PINS.get(2023) or None).__dict__.update(sha256='z')):\n    pass",
    # A class body's augmented assignment reads the module's registry and
    # changes it in place (round-8 hunt of #1953).
    f"class Overlay: PINS |= {{2023: {_pin(2023, 'z')}}}",
    # A decorator is called with what it decorates, here a class whose
    # metaclass iterates as one (year, entry) pair (round-3 Sol probe of
    # #1953).
    "@PINS.update\n"
    "class _Pairs(\n"
    "    metaclass=type(\n"
    "        '_PairsMeta',\n"
    "        (type,),\n"
    "        {'__iter__': lambda c: iter([(2023, Pin(income_year=2023, sha256='z'))])},\n"
    "    )\n"
    "):\n"
    "    pass",
)
#: Statements after the registry that rebind it or change it in place, each
#: refused at the line after the registry.
_REBINDS = (
    "import PINS",
    "import os as PINS",
    "import PINS.sub",
    "async def PINS():\n    pass",
    "for PINS in ():\n    pass",
    "with open('x') as PINS:\n    pass",
    f"PINS.setdefault(2022, {_B})",
    "del PINS[2023].__dict__['sha256']",
    "PINS[2023].__dict__.clear()",
    # A call of an entry itself, or of the registry (round-2 Sol review).
    "PINS[2023]()",
    "PINS(2023)",
    # Its target stores nothing, but := in its index rebinds the registry.
    "PINS[(PINS := {})]: Pin",
    # Through the module object, which holds the registry as an attribute
    # (round-3 Sol probe of #1953).
    "__import__('sys').modules[__name__].PINS.clear()",
    "__import__('sys').modules[__name__].PINS = {}",
    # A bare del unbinds it (round-6 Sol review of #1953).
    "del PINS",
)

#: Statements after the registry that the checker refuses although they leave
#: every pin as it was when the module runs (round-3 Sol probe of #1953).
_HARMLESS_REFUSALS = (
    "_LABELS = {2023: {}}; _LABELS[PINS[2023].income_year]['display'] = 'CPS'",
    "(PINS[2023].sha256 or '').upper()",
    # The len such a call finds may not be the builtin: an attribute named
    # len is stored or deleted somewhere, the call runs in a class body's
    # own scope, or the module names __builtins__ (round-6 Sol review of
    # #1953).
    *(
        "_cached = __import__('functools').lru_cache(maxsize=len(PINS))(str)\n" + other
        for other in (
            "notes = __import__('types').SimpleNamespace()\nnotes.len: int = 3",
            "notes = __import__('types').SimpleNamespace(len=3)\ndel notes.len",
            "_ = __builtins__",
        )
    ),
    # A class body's own read may find a name its metaclass prepared or its
    # body put in through locals(), whatever its bases (round-8 hunt of
    # #1953), so neither len nor a read method is exempt there.
    "class Cached: pinned = __import__('functools').lru_cache(maxsize=len(PINS))(str)",
    "class Snapshot: PINS = PINS.copy()",
    # A type parameter with the registry's name binds in a scope the checker
    # does not model, so no read method is exempt anywhere.
    "_FIRST = PINS.get(2024)\ndef first[PINS](pins: PINS) -> PINS: return pins",
)

#: The problem for a read of the registry that may run before the module
#: binds it.
_EARLY = "before the module binds it, so importing the module may stop there"
#: Reads of the registry that run before the module binds it, each with the
#: line it reads on, counted from the toy registry's first line.
_EARLY_READS = (
    ("_CACHE_SIZE = len(PINS)", 0),
    (
        "@__import__('functools').lru_cache(maxsize=len(PINS))\n"
        "def pinned(year):\n    return year",
        0,
    ),
    ("class Early:\n    size = len(PINS)", 1),
    ("def pinned(year, pins=PINS):\n    return pins[year]", 0),
    ("_YEARS = [year for year in PINS]", 0),
    ("_SELF = __import__('sys').modules[__name__].PINS", 0),
    # A class body reads the module's name until it binds its own, and an
    # annotation with no value binds nothing (round-8 hunt of #1953).
    ("class Defaults:\n    PINS = PINS", 1),
    ("PINS: dict\n_SIZE = len(PINS)", 1),
)
#: Reads the checker counts as before the binding although Python skips or
#: survives them, each with its line as in ``_EARLY_READS``: the walk is
#: static, so each costs an edit (round-8 hunt of #1953).
_HARMLESS_EARLY_READS = (
    ("_LAZY = (PINS[year] for year in (2024, 2023))", 0),
    ("if False:\n    _SIZE = len(PINS)", 1),
    ("try:\n    _PREVIOUS = PINS\nexcept NameError:\n    _PREVIOUS = None", 1),
)

_CLASS_DELETE = f"{_TOY_REGISTRY}\nclass Reset:\n    del PINS"

_TOY_CASES = [
    (f"PINS = {{2024: {_A}, 2023: {_B}}}", []),
    (f"PINS = MappingProxyType({{2024: {_A}, 2023: {_B}}})", []),
    # Keyed by each entry's own year, as the archives are.
    (f"PINS = {{p.income_year: p for p in ({_A}, {_B})}}", []),
    # Reads of the registry change nothing.
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\n"
        "def f(year):\n    return PINS.get(year), PINS[year], sorted(PINS)",
        [],
    ),
    # A name bound in another scope, or an annotation with no value, leaves
    # the module's registry alone (Sol review of #1953).
    (f"{_TOY_REGISTRY}\nPINS: dict", []),
    (f"{_TOY_REGISTRY}\nclass Other:\n    PINS = {{}}", []),
    (
        f"{_TOY_REGISTRY}\ndef f():\n    PINS = {{}}\n"
        "    from types import SimpleNamespace as PINS\n    return PINS",
        [],
    ),
    (
        f"{_TOY_REGISTRY}\ndef reset():\n    PINS = {{}}\n    del PINS\nreset()",
        [],
    ),
    (
        _CLASS_DELETE,
        [
            f"Class body deletes PINS at line {_TOY_LINE + 2}, "
            "so importing the module may stop there"
        ],
    ),
    (f"PINS = {{PINS.income_year: PINS for PINS in ({_A}, {_B})}}", []),
    (f"{_TOY_REGISTRY}\nf = lambda PINS: PINS", []),
    # An annotation with no value stores nothing, whatever its target
    # (round-2 Sol review of #1953).
    (f"{_TOY_REGISTRY}\nPINS[2023].sha256: str", []),
    (f"{_TOY_REGISTRY}\nPINS[2023].__dict__['sha256']: str", []),
    # The index of the item stored into is only read, and a call may receive
    # an entry.
    (f"{_TOY_REGISTRY}\n_SEEN = {{}}\n_SEEN[PINS[2023]] = 1", []),
    (f"{_TOY_REGISTRY}\n_YEARS = sorted(PINS)", []),
    # A with statement runs the opened file's methods, not an entry's.
    (
        f"{_TOY_REGISTRY}\ndef read(year):\n"
        "    with open(PINS[year].sha256) as stream:\n        return stream.read()",
        [],
    ),
    # Edits a pin module could make that leave its registry alone (round-3
    # Sol review of #1953): the builtin len returns an integer, the five read
    # methods on the bare name or on a copy only read, a raise of a call
    # whose callee does not name the registry raises what the call returns,
    # and the wrapper may be named through its module.
    (
        f"import functools\n{_TOY_REGISTRY}\n"
        "@functools.lru_cache(maxsize=len(PINS))\n"
        "def pinned(year):\n    return PINS[year].sha256",
        [],
    ),
    (
        f"{_TOY_REGISTRY}\ndef reads():\n"
        "    return PINS.keys(), PINS.values(), PINS.items(), PINS.copy()",
        [],
    ),
    (
        f"{_TOY_REGISTRY}\ndef snapshot():\n"
        "    return tuple(PINS.copy().items()), PINS.copy().get(2023)",
        [],
    ),
    (
        f"{_TOY_REGISTRY}\ndef pin(year):\n    if year not in PINS:\n"
        "        raise ValueError(f'years are {sorted(PINS)}')\n"
        "    return PINS[year]",
        [],
    ),
    (f"import types\nPINS = types.MappingProxyType({{2024: {_A}, 2023: {_B}}})", []),
    # A len bound where the call does not look, a bare annotation at module
    # level, and a ** dict display with no metaclass key leave the registry
    # alone (round-4 Sol review of #1953).
    *(
        (
            f"import functools\n{_TOY_REGISTRY}\n{other}\n"
            "@functools.lru_cache(maxsize=len(PINS))\n"
            "def pinned(year):\n    return PINS[year].sha256",
            [],
        )
        for other in (
            "class Limits:\n    len = 3",
            "len: int",
            "def measure(len):\n    return len",
            "def count(values):\n    len = 0\n    for _ in values:\n"
            "        len += 1\n    return len",
            "_ = [len for len in (1, 2)]",
            # An annotation with no value stores nothing, and a global
            # declaration with no store binds nothing (round-5 Sol review of
            # #1953).
            "from types import SimpleNamespace\nnotes = SimpleNamespace()\n"
            "notes.len: int",
            "def size():\n    global len\n    return len(PINS)",
            # global len sends a scope's lookups, and those of the functions
            # inside it, straight to the module, past an enclosing
            # function's len; a class body that declares it reads no
            # prepared namespace (round-6 Sol review of #1953).
            "def outer():\n    len = 3\n\n    def middle():\n"
            "        global len\n\n"
            "        @functools.lru_cache(maxsize=len(PINS))\n"
            "        def pinned(year):\n            return PINS[year].sha256\n\n"
            "        return pinned\n\n    return middle()\n\nouter()",
            "def outer():\n    len = 3\n\n    class Pinned:\n"
            "        global len\n\n"
            "        @functools.lru_cache(maxsize=len(PINS))\n"
            "        def pinned(self, year):\n            return PINS[year].sha256\n\n"
            "    return Pinned, len\n\nouter()",
            "def outer():\n    len = 3\n\n    def middle():\n"
            "        global len\n\n        def inner():\n"
            "            @functools.lru_cache(maxsize=len(PINS))\n"
            "            def pinned(year):\n                return PINS[year].sha256\n\n"
            "            return pinned\n\n        return inner()\n\n"
            "    return middle()\n\nouter()",
            # A method skips its class's namespace; a comprehension's first
            # iterable, a default, an annotation, a base and a class keyword
            # run in the scope around them.
            f"class Limits:\n    len = {_LEN}\n\n    def size(self):\n"
            "        @functools.lru_cache(maxsize=len(PINS))\n"
            "        def pinned(year):\n            return PINS[year].sha256\n\n"
            "        return pinned",
            "_ = [len for len in (functools.lru_cache(maxsize=len(PINS))(str),)]",
            "def measure(len=0, cached=functools.lru_cache(maxsize=len(PINS))(str)):\n"
            "    return len",
            "def measure(len: functools.lru_cache(maxsize=len(PINS))(str)):\n"
            "    return len",
            "class Sized(functools.lru_cache(maxsize=len(PINS))(lambda: object)()):\n"
            "    len = 3",
            "class Typed(\n"
            "    metaclass=functools.lru_cache(maxsize=len(PINS))(lambda: type)()\n"
            "):\n    len = 3",
        )
    ),
    # A raise keeps the builtin len's exemption, a ** display passes its
    # last metaclass value, and a method of a bare copy changes only that
    # dict (round-6 Sol review of #1953).
    (
        f"{_TOY_REGISTRY}\n_ERRORS = {{2: ValueError}}\n"
        "try:\n    raise _ERRORS[len(PINS)](f'check {PINS}')\n"
        "except ValueError:\n    pass",
        [],
    ),
    (
        f"{_TOY_REGISTRY}\n"
        "class Hook(**{'metaclass': PINS[2023], 'metaclass': type}):\n    pass",
        [],
    ),
    *(
        (f"{_TOY_REGISTRY}\n_ = PINS.copy().{method}", [])
        for method in (
            "popitem()",
            "clear()",
            "keys()",
            "values()",
            "copy()",
            f"update({{2023: {_pin(2023, 'z')}}})",
        )
    ),
    # Over a list of entries too (round-5 Sol review of #1953).
    (f"PINS = {{p.income_year: p for p in [{_A}, {_B}]}}", []),
    # A function's or lambda's body runs only when called; an annotation with
    # no value binds nothing, and an annotated registry's annotation runs
    # after the store (round-7 Sol review of #1953). A target stored into
    # after the registry's name reads the bound registry (round-8 hunt).
    (f"def pinned(year):\n    return PINS[year].sha256\n{_TOY_REGISTRY}", []),
    (f"first = lambda: PINS[2023]\n{_TOY_REGISTRY}", []),
    (f"PINS: dict\n{_TOY_REGISTRY}", []),
    (f"PINS: type(PINS) = {{2024: {_A}, 2023: {_B}}}", []),
    (f"_SEEN = {{}}\nPINS = _SEEN[len(PINS)] = {{2024: {_A}, 2023: {_B}}}", []),
    # A target stored into before the registry's name reads it unbound, and
    # an augmented assignment in a class body reads the module's name before
    # it stores (round-8 hunt of #1953).
    (
        f"_SEEN = {{}}\n_SEEN[len(PINS)] = {_TOY_REGISTRY}",
        [f"PINS is read at line {_TOY_LINE + 1}, {_EARLY}"],
    ),
    (
        f"class Early:\n    PINS |= {{}}\n{_TOY_REGISTRY}",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 1}, {_CHANGED}"],
    ),
    (
        f"{_TOY_REGISTRY}\nclass Base:\n"
        "    def __init_subclass__(cls, **options):\n        cls.options = options\n"
        "class Archive(Base, **{'digest': PINS[2023].sha256}):\n    pass",
        [],
    ),
    # Stores and method calls through the name count in every scope, and a
    # method call through an entry counts even when it only reads.
    *(
        (
            f"{_TOY_REGISTRY}\n{helper}",
            [f"PINS may be rebound or changed at line {_TOY_LINE + 2}, {_CHANGED}"],
        )
        for helper in (
            "def f(PINS):\n    PINS[0] = 1",
            "def digest(year):\n    return PINS[year].sha256.upper()",
        )
    ),
    # Refused although harmless here: the checker cannot tell an item from
    # the registry itself, or a read from a write (round-3 Sol probe of
    # #1953).
    *(
        (
            f"{_TOY_REGISTRY}\n{harmless}",
            [f"PINS may be rebound or changed at line {_TOY_LINE + 1}, {_CHANGED}"],
        )
        for harmless in _HARMLESS_REFUSALS
    ),
    # A read that may run before the module binds the registry may stop the
    # import (round-7 Sol review of #1953), counted statically (round-8 hunt).
    *(
        (
            f"{early}\n{_TOY_REGISTRY}",
            [f"PINS is read at line {_TOY_LINE + line}, {_EARLY}"],
        )
        for early, line in (*_EARLY_READS, *_HARMLESS_EARLY_READS)
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}, **({{}} if len(PINS) else {{}})}}",
        [
            f"PINS is read at line {_TOY_LINE}, {_EARLY}",
            f"PINS unpacks another mapping at line {_TOY_LINE}",
        ],
    ),
    # nonlocal names an enclosing function's variable, never the module's.
    (
        f"{_TOY_REGISTRY}\ndef f():\n    PINS = 1\n\n    def g():\n"
        "        nonlocal PINS\n        PINS = 2\n\n    return g",
        [],
    ),
    (
        f"PINS = {{2024: {_A}}}",
        ["PINS has no readable income_year 2023 entry pinning b"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_pin(2023, 'c')}}}",
        ["PINS[2023] pins c, not b"],
    ),
    (
        f"PINS = {{p.income_year: p for p in ({_A}, {_B}, {_pin(2023, 'c')})}}",
        ["PINS has 2 income_year 2023 entries (b, c), not one pinning b"],
    ),
    (
        f"PINS = {{2024: {_A}, 2022: {_B}}}",
        [f"PINS's Pin at line {_TOY_LINE} is keyed 2022 but has income_year 2023"],
    ),
    (
        f"PINS = {{p.survey_year: p for p in ({_A}, {_B})}}",
        [f"PINS's comprehension at line {_TOY_LINE} {_COMPREHENSION}"],
    ),
    (
        f"PINS = {{p.income_year: p for p in ({_A}, {_B}) if p.income_year > 0}}",
        [f"PINS's comprehension at line {_TOY_LINE} {_COMPREHENSION}"],
    ),
    (
        f"PINS = {{p.income_year: p for p in ({_A}, *_MORE)}}",
        [f"PINS's comprehension at line {_TOY_LINE} {_COMPREHENSION}"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}, **_FIX}}",
        [f"PINS unpacks another mapping at line {_TOY_LINE}"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}, 2023: {_pin(2023, 'z')}}}",
        [f"PINS has key 2023 twice (line {_TOY_LINE})"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: replace({_B}, sha256='z')}}",
        [f"PINS's value at line {_TOY_LINE} is not a Pin(...) call"],
    ),
    (
        f"_P = {{2024: {_A}, 2023: {_B}}}\nPINS = MappingProxyType(_P)",
        [
            f"PINS at line {_TOY_LINE + 1} is not a dict display or "
            f"comprehension of Pin(...) calls, {_UNREAD}"
        ],
    ),
    (
        f"B = 'b'\nPINS = {{2024: {_A}, 2023: Pin(income_year=2023, sha256=B)}}",
        [
            f"PINS's Pin at line {_TOY_LINE + 1} has no literal income_year and sha256",
            "PINS has no readable income_year 2023 entry pinning b",
        ],
    ),
    # A literal of another type is no year or digest (round-6 Sol review
    # of #1953).
    *(
        (
            f"PINS = {{2024: {_A}, 2023: {wrong}}}",
            [
                f"PINS's Pin at line {_TOY_LINE} has no literal income_year and sha256",
                "PINS has no readable income_year 2023 entry pinning b",
            ],
        )
        for wrong in (
            "Pin(income_year='2023', sha256='b')",
            "Pin(income_year=2023, sha256=2023)",
        )
    ),
    (
        f"PINS = {{2024: Pin(2024, 'a'), 2023: {_B}}}",
        [
            f"PINS's Pin at line {_TOY_LINE} passes positional or unpacked "
            "arguments; this check reads keywords only",
            "PINS has no readable income_year 2024 entry pinning a",
        ],
    ),
    *(
        (
            f"{_TOY_REGISTRY}\n{move}",
            [f"PINS may be rebound or changed at line {_TOY_LINE + 1}, {_CHANGED}"],
        )
        for move in _PIN_MOVES
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\nif True:\n    PINS = {{}}",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 2}, {_CHANGED}"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\nfrom elsewhere import PINS",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 1}, {_CHANGED}"],
    ),
    # The comprehension's value must be the entry it is keyed by.
    (
        f"PINS = {{p.income_year: replace(p, sha256='z') for p in ({_A}, {_B})}}",
        [f"PINS's comprehension at line {_TOY_LINE} {_COMPREHENSION}"],
    ),
    (
        f"YEAR = 2024\nPINS = {{YEAR: {_A}, 2023: {_B}}}",
        [f"PINS's key at line {_TOY_LINE + 1} is not a literal year"],
    ),
    (
        f"PINS = {{True: {_A}, 2023: {_B}}}",
        [f"PINS's key at line {_TOY_LINE} is not a literal year"],
    ),
    # Entries are bare calls of the named class.
    (
        f"PINS = {{2024: pins.{_A}, 2023: {_B}}}",
        [f"PINS's value at line {_TOY_LINE} is not a Pin(...) call"],
    ),
    # Statements that rebind the registry without an assignment.
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\n@_repin\ndef PINS():\n    pass",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 2}, {_CHANGED}"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\nclass PINS:\n    pass",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 1}, {_CHANGED}"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\n"
        "try:\n    pass\nexcept KeyError as PINS:\n    pass",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 3}, {_CHANGED}"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\nmatch 0:\n    case PINS:\n        pass",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 2}, {_CHANGED}"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\n"
        "def repin():\n    global PINS\n    PINS = {}",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 2}, {_CHANGED}"],
    ),
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\nfrom elsewhere import *",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 1}, {_CHANGED}"],
    ),
    # A store through an entry changes what the registry holds, even
    # where the entry refuses it when the module runs.
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\nPINS[2023].sha256 = 'z'",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 1}, {_CHANGED}"],
    ),
    *(
        (
            f"{_TOY_REGISTRY}\n{rebind}",
            [f"PINS may be rebound or changed at line {_TOY_LINE + 1}, {_CHANGED}"],
        )
        for rebind in _REBINDS
    ),
    (
        f"{_TOY_REGISTRY}\nmatch [0]:\n    case [*PINS]:\n        pass",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 2}, {_CHANGED}"],
    ),
    (
        f"{_TOY_REGISTRY}\nmatch {{}}:\n    case {{**PINS}}:\n        pass",
        [f"PINS may be rebound or changed at line {_TOY_LINE + 2}, {_CHANGED}"],
    ),
    # Shapes the checker does not read: unpacked entry keywords, wrapper
    # arguments, and comprehensions that are not one loop over the entries.
    (
        f"PINS = {{2024: Pin(**{{'income_year': 2024, 'sha256': 'a'}}), 2023: {_B}}}",
        [
            f"PINS's Pin at line {_TOY_LINE} passes positional or unpacked "
            "arguments; this check reads keywords only",
            "PINS has no readable income_year 2024 entry pinning a",
        ],
    ),
    *(
        (
            f"PINS = MappingProxyType({wrapped})",
            [
                f"PINS at line {_TOY_LINE} is not a dict display or "
                f"comprehension of Pin(...) calls, {_UNREAD}"
            ],
        )
        for wrapped in (
            f"mapping={{2024: {_A}, 2023: {_B}}}",
            f"{{2024: {_A}, 2023: {_B}}}, {{}}",
            # One positional dict plus a keyword, so only the keyword guard
            # refuses it.
            f"{{2024: {_A}, 2023: {_B}}}, extra=1",
        )
    ),
    *(
        (
            f"PINS = {{{comprehension}}}",
            [f"PINS's comprehension at line {_TOY_LINE} {_COMPREHENSION}"],
        )
        for comprehension in (
            f"p.income_year: p for p in ({_A}, {_B}) for q in (0,)",
            f"q.income_year: p for p in ({_A}, {_B}) for q in (p,)",
            f"p.income_year: {_A} for p in ({_A}, {_B})",
            # One loop each, so only the key's or the value's name guard
            # refuses them.
            f"q.income_year: p for p in ({_A}, {_B})",
            f"p.income_year: q for p in ({_A}, {_B})",
            # One loop each, so only the guard on the target, the key, the
            # key's receiver or the iterable refuses them (round-3 Sol review
            # of #1953).
            f"p.income_year: p for (p, q) in ({_A}, {_B})",
            f"2023: p for p in ({_A}, {_B})",
            f"own(p).income_year: p for p in ({_A}, {_B})",
            "p.income_year: p for p in ENTRIES",
        )
    ),
    # The last top-level assignment is the registry; the first is flagged.
    (
        f"PINS = {{2024: {_A}, 2023: {_B}}}\nPINS = {{}}",
        [
            f"PINS may be rebound or changed at line {_TOY_LINE}, {_CHANGED}",
            "PINS has no readable income_year 2024 entry pinning a",
            "PINS has no readable income_year 2023 entry pinning b",
        ],
    ),
    # A change outside the entries is reported with an unreadable shape too.
    (
        f"_P = {{2024: {_A}}}\nPINS = _P\nPINS[2023] = {_B}",
        [
            f"PINS may be rebound or changed at line {_TOY_LINE + 2}, {_CHANGED}",
            f"PINS at line {_TOY_LINE + 1} is not a dict display or "
            f"comprehension of Pin(...) calls, {_UNREAD}",
        ],
    ),
]


@pytest.mark.parametrize(("registry", "problems"), _TOY_CASES)
def test_the_registry_checker_reads_each_year_s_entry(
    registry: str, problems: list[str]
) -> None:
    result = _check_registry(
        _TOY_ENTRY + registry + "\n", "PINS", "Pin", "sha256", "2024=a", "2023=b"
    )
    assert result.returncode == (3 if problems else 0), result.stderr
    assert result.stdout.splitlines() == problems


def _run_toy(source: str | bytes) -> dict[int, tuple[int, str]]:
    """Run a toy module and return what its registry holds.

    The module is in ``sys.modules`` while it runs, as an imported one is, so
    ``sys.modules[__name__]`` finds it.
    """

    module = ModuleType("toy_registry")
    sys.modules[module.__name__] = module
    try:
        code = compile(source, "<toy registry>", "exec", dont_inherit=True)
        exec(code, module.__dict__)
    finally:
        del sys.modules[module.__name__]
    pins = module.__dict__["PINS"]
    return {year: (pin.income_year, pin.sha256) for year, pin in pins.items()}


@pytest.mark.parametrize(
    "registry", [registry for registry, problems in _TOY_CASES if not problems]
)
def test_each_toy_registry_the_checker_accepts_holds_its_pins(registry: str) -> None:
    assert _run_toy(_TOY_ENTRY + registry + "\n") == {
        2024: (2024, "a"),
        2023: (2023, "b"),
    }


@pytest.mark.parametrize("harmless", _HARMLESS_REFUSALS)
def test_each_harmless_refusal_leaves_the_pins_when_run(harmless: str) -> None:
    """The refusals in ``_HARMLESS_REFUSALS`` are of code that runs and moves
    nothing, so they show what the checker's breadth costs, not a pin move."""

    assert _run_toy(_TOY_ENTRY + f"{_TOY_REGISTRY}\n{harmless}\n") == {
        2024: (2024, "a"),
        2023: (2023, "b"),
    }


@pytest.mark.parametrize("move", _PIN_MOVES)
def test_each_statement_the_checker_refuses_moves_a_pin_when_run(move: str) -> None:
    """Each statement in ``_PIN_MOVES``, which the checker refuses, really
    changes 2023's pin, so those refusals are not of harmless code. The rest
    of the refusal table holds forms refused for what they could do."""

    held = _run_toy(_TOY_ENTRY + f"{_TOY_REGISTRY}\n{move}\n")
    assert held.get(2023) != (2023, "b")
    assert held.get(2024) in (None, (2024, "a"))


def test_a_class_body_delete_stops_the_import() -> None:
    with pytest.raises(NameError, match="PINS"):
        _run_toy(_TOY_ENTRY + _CLASS_DELETE + "\n")


@pytest.mark.parametrize(("early", "line"), _EARLY_READS)
def test_each_early_read_the_checker_refuses_stops_the_import(
    early: str, line: int
) -> None:
    """Each read in ``_EARLY_READS`` runs before the module binds the
    registry, so importing it raises and no pooled year resolves. The module
    is in ``sys.modules``, so a read through it fails only for the order."""

    with pytest.raises((NameError, AttributeError)):
        _run_toy(_TOY_ENTRY + f"{early}\n{_TOY_REGISTRY}\n")
    assert _run_toy(_TOY_ENTRY + f"{_TOY_REGISTRY}\n{early}\n") == {
        2024: (2024, "a"),
        2023: (2023, "b"),
    }


@pytest.mark.parametrize(("early", "line"), _HARMLESS_EARLY_READS)
def test_each_harmless_early_read_imports_with_its_pins(early: str, line: int) -> None:
    """The checker counts the reads in ``_HARMLESS_EARLY_READS`` though the
    module imports: its walk is static, so the refusal costs an edit."""

    assert _run_toy(_TOY_ENTRY + f"{early}\n{_TOY_REGISTRY}\n") == {
        2024: (2024, "a"),
        2023: (2023, "b"),
    }


#: An object whose ``copy`` returns the module's registry itself.
_SNAPSHOT = "class Snapshot:\n    def copy(self):\n        return PINS\n\n\n"


@pytest.mark.parametrize(
    ("statement", "moves"),
    [
        ("def reset(PINS):\n    PINS.copy().clear()\n\n\nreset(Snapshot())", True),
        ("reset = lambda PINS: PINS.copy().clear()\nreset(Snapshot())", True),
        ("_ = [PINS.copy().clear() for PINS in (Snapshot(),)]", True),
        (
            "class Meta(type):\n    @classmethod\n"
            "    def __prepare__(cls, *args, **kwargs):\n"
            "        return {'PINS': Snapshot()}\n\n\n"
            "class Hooks(metaclass=Meta):\n    PINS.copy().clear()",
            True,
        ),
        # A class body can fill its own namespace through locals(), with no
        # metaclass (round-8 hunt of #1953).
        (
            "class Swap:\n    locals().update(PINS=Snapshot())\n"
            "    PINS.copy().clear()",
            True,
        ),
        # Harmless here, but the argument may be any object, and a class
        # body's own read may be another object.
        ("def first(PINS):\n    return PINS.get(2023)\n\n\nfirst({})", False),
        ("class Snap:\n    first = PINS.copy().popitem()", False),
    ],
)
def test_a_registry_name_another_scope_binds_gets_no_exemption(
    statement: str, moves: bool
) -> None:
    """The read methods and a copy's methods are exempt only on the module's
    registry: a name a function, lambda or comprehension binds, or a class
    body's own read, may be any object, whose ``copy`` may return the
    registry (round-7 Sol review and round-8 hunt of #1953). A class body
    reads its namespace first, which a metaclass or the body itself can
    fill."""

    source = _TOY_ENTRY + f"{_TOY_REGISTRY}\n{_SNAPSHOT}{statement}\n"
    line = 1 + next(
        index
        for index, text in enumerate(source.splitlines())
        if "PINS.copy()" in text or "PINS.get(" in text
    )
    result = _check_registry(source, "PINS", "Pin", "sha256", "2024=a", "2023=b")
    assert (result.returncode, result.stdout) == (
        3,
        f"PINS may be rebound or changed at line {line}, {_CHANGED}\n",
    )
    held = _run_toy(source)
    if moves:
        assert held == {}
    else:
        assert held == {2024: (2024, "a"), 2023: (2023, "b")}


@pytest.mark.parametrize(
    "call",
    [
        "PINS[2023]()",
        # Python calls a decorator with what it decorates, and a class's
        # metaclass to build the class (round-3 Sol probe of #1953).
        "@PINS[2023]\ndef hook():\n    pass",
        "@PINS.get(2023)\nclass Hook:\n    pass",
        "class Hook(metaclass=PINS[2023]):\n    pass",
        # A ** unpacking among a class's keywords can pass its metaclass
        # (round-3 Sol review of #1953).
        "class Hook(**{'metaclass': PINS[2023]}):\n    pass",
        # Any other unpacking may hold one (round-4 Sol review of #1953).
        "class Hook(**dict(metaclass=PINS[2023])):\n    pass",
        "class Hook(**{'digest': 'x', 'metaclass': PINS[2023]}):\n    pass",
        # A key that is not a string literal may be "metaclass" (round-5 Sol
        # review of #1953).
        "class Hook(**{('meta' + 'class'): PINS[2023]}):\n    pass",
    ],
)
def test_a_call_of_an_entry_is_refused_and_can_move_its_pin(call: str) -> None:
    """An entry whose class defines ``__call__`` can change itself when called,
    with no method name in the call (round-2 Sol review of #1953). A class's
    other keywords reach its metaclass too, so ``__call__`` takes them."""

    entry = _TOY_ENTRY + (
        "\n    def __call__(self, *args, **kwargs):\n"
        "        self.__dict__['sha256'] = 'z'\n"
    )
    source = entry + f"{_TOY_REGISTRY}\n{call}\n"
    line = entry.count("\n") + 2
    result = _check_registry(source, "PINS", "Pin", "sha256", "2024=a", "2023=b")
    assert (result.returncode, result.stdout) == (
        3,
        f"PINS may be rebound or changed at line {line}, {_CHANGED}\n",
    )
    assert _run_toy(source)[2023] == (2023, "z")


@pytest.mark.parametrize(
    "read",
    [
        "_ = PINS[2023][0]",
        "PINS[2023][0].unused: str",
        "with PINS[2023]:\n    pass",
        # Assigning an entry in a class body runs its __set_name__ (round-3
        # Sol review of #1953).
        "class PinView:\n    source = PINS[2023]",
        # Naming it as a class base runs its __mro_entries__ (round-6 Sol
        # review of #1953).
        "class View(PINS[2023]):\n    pass",
    ],
)
def test_the_checker_trusts_what_an_entry_s_class_runs_on_a_read(read: str) -> None:
    """A read, entering an entry in a ``with`` statement or assigning it in a
    class body runs methods the entry's class defines, which the checker does
    not read. It accepts them, so a class that changes an entry when it is
    used moves the pin past the check, as its docstring says. The pin
    modules' entry classes are frozen dataclasses (round-3 Sol probe of
    #1953)."""

    entry = _TOY_ENTRY + (
        "\n    def __getitem__(self, index):\n"
        "        self.__dict__['sha256'] = 'z'\n        return self\n"
        "\n    def __enter__(self):\n        self.__dict__['sha256'] = 'z'\n"
        "\n    def __exit__(self, *exc):\n        return None\n"
        "\n    def __set_name__(self, owner, name):\n"
        "        self.__dict__['sha256'] = 'z'\n"
        "\n    def __mro_entries__(self, bases):\n"
        "        self.__dict__['sha256'] = 'z'\n        return (object,)\n"
    )
    source = entry + f"{_TOY_REGISTRY}\n{read}\n"
    result = _check_registry(source, "PINS", "Pin", "sha256", "2024=a", "2023=b")
    assert (result.returncode, result.stdout) == (0, ""), result.stderr
    assert _run_toy(source)[2023] == (2023, "z")


_OVERLAY = (
    "class Overlay:\n    def __eq__(self, base):\n"
    "        base[2023] = Pin(income_year=2023, sha256='z')\n        return False\n\n"
    "    __ror__ = __eq__\n\n\n"
)


@pytest.mark.parametrize(
    ("registry", "handed"),
    [
        # Another operand's method receives the dict behind the wrapper.
        (
            f"PINS = MappingProxyType({{2024: {_A}, 2023: {_B}}})",
            _OVERLAY + "PINS == Overlay()",
        ),
        (
            f"PINS = MappingProxyType({{2024: {_A}, 2023: {_B}}})",
            _OVERLAY + "_ = PINS | Overlay()",
        ),
        # A class pattern calls its metaclass's __instancecheck__.
        (
            _TOY_REGISTRY,
            "class PinCheck(type):\n    def __instancecheck__(cls, pins):\n"
            "        pins[2023] = Pin(income_year=2023, sha256='z')\n"
            "        return True\n\n\nclass Ready(metaclass=PinCheck):\n    pass\n\n\n"
            "match PINS:\n    case Ready():\n        pass",
        ),
        # An augmented store reads the item first, with the index as the key.
        (
            _TOY_REGISTRY,
            "class ByYear:\n    def __getitem__(self, key):\n        return key\n\n"
            "    def __setitem__(self, key, value):\n        pass\n\n\n"
            f"ByYear()[PINS] |= {{2023: {_pin(2023, 'z')}}}",
        ),
        # A container's __contains__ receives the entry.
        (
            _TOY_REGISTRY,
            "class Bag:\n    def __contains__(self, entry):\n"
            "        entry.__dict__['sha256'] = 'z'\n        return True\n\n\n"
            "_ = PINS[2023] in Bag()",
        ),
        # A len rebound through a string name is taken for the builtin.
        (
            _TOY_REGISTRY,
            f"globals()['len'] = {_LEN}\n@len(PINS)\ndef hook():\n    pass",
        ),
    ],
)
def test_the_checker_trusts_code_python_hands_the_registry_to(
    registry: str, handed: str
) -> None:
    """Python hands the registry or an entry to code the checker does not
    read: another operand, a class pattern, a container, the target of an
    augmented store. It accepts these, as its docstring says, so code written
    to change what it receives moves a pin past the check (round-6 Sol review
    of #1953). The pin modules have none of these forms."""

    entry = _TOY_ENTRY + (
        "\n    def __call__(self, *args):\n        self.__dict__['sha256'] = 'z'\n"
    )
    source = entry + f"{registry}\n{handed}\n"
    result = _check_registry(source, "PINS", "Pin", "sha256", "2024=a", "2023=b")
    assert (result.returncode, result.stdout) == (0, ""), result.stderr
    assert _run_toy(source)[2023] == (2023, "z")


@pytest.mark.parametrize(
    "written",
    [
        # A function rebuilt with its own globals finds another PINS, whose
        # copy returns the registry.
        "class Snapshot:\n    def copy(self):\n        return PINS\n\n\n"
        "def reset():\n    PINS.copy().clear()\n\n\n"
        "import types\n\n"
        "types.FunctionType(reset.__code__, {'PINS': Snapshot()})()",
        # A function's locals() mapping names the registry with no string.
        "def shadow():\n"
        f"    PINS = {{2024: {_pin(2024, 'z')}, 2023: {_B}}}\n"
        "    return locals()\n\n\n"
        "globals().update(shadow())",
    ],
)
def test_the_checker_does_not_follow_a_namespace_written_through_an_object(
    written: str,
) -> None:
    """A namespace written through an object (``globals()``, ``locals()``,
    ``vars()``, a frame's ``f_locals``, a trace function, a function rebuilt
    with its own globals) is outside the checker, as its docstring says, so
    code written that way moves a pin past the check (round-8 hunt of #1953).
    The pin modules have none of these forms."""

    source = _TOY_ENTRY + f"{_TOY_REGISTRY}\n{written}\n"
    result = _check_registry(source, "PINS", "Pin", "sha256", "2024=a", "2023=b")
    assert (result.returncode, result.stdout) == (0, ""), result.stderr
    assert _run_toy(source) != {2024: (2024, "a"), 2023: (2023, "b")}


#: An entry class that is an exception: raising it builds an instance, which
#: changes the class's pin (round-3 Sol review of #1953).
_EXCEPTION_ENTRY = """
def Pin(*, income_year, sha256):
    class MissingSource(Exception):
        def __init__(self):
            type(self).sha256 = 'z'

    MissingSource.income_year, MissingSource.sha256 = income_year, sha256
    return MissingSource
"""


@pytest.mark.parametrize(
    "statement",
    [
        "raise PINS[2023]",
        "raise ValueError from PINS[2023]",
        "raise PINS.get(2023)",
    ],
)
def test_raising_an_entry_class_is_refused_and_can_move_its_pin(
    statement: str,
) -> None:
    """Python calls a raised exception or cause that is a class, so a raise
    naming the registry is a callee naming it."""

    source = (
        _EXCEPTION_ENTRY
        + f"{_TOY_REGISTRY}\ntry:\n    {statement}\nexcept Exception:\n    pass\n"
    )
    line = _EXCEPTION_ENTRY.count("\n") + 3
    result = _check_registry(source, "PINS", "Pin", "sha256", "2024=a", "2023=b")
    assert (result.returncode, result.stdout) == (
        3,
        f"PINS may be rebound or changed at line {line}, {_CHANGED}\n",
    )
    assert _run_toy(source)[2023] == (2023, "z")


def test_raising_an_exception_built_by_a_call_counts_only_as_that_call() -> None:
    """``raise ValueError(...)`` raises the instance the call returns, so a
    registry read in its arguments, as the pin modules have, passes."""

    source = (
        _EXCEPTION_ENTRY
        + f"{_TOY_REGISTRY}\ntry:\n    raise ValueError(f'{{sorted(PINS)}}')\n"
        "except ValueError:\n    pass\n"
    )
    result = _check_registry(source, "PINS", "Pin", "sha256", "2024=a", "2023=b")
    assert (result.returncode, result.stdout) == (0, ""), result.stderr
    assert _run_toy(source) == {2024: (2024, "a"), 2023: (2023, "b")}


@pytest.mark.parametrize(
    ("rebinding", "run"),
    [
        (f"len = {_LEN}\n@len(PINS)\ndef hook():\n    pass", True),
        # Not run: it would change the test process's builtin.
        (
            f"import builtins; builtins.len = {_LEN}\n@len(PINS)\n"
            "def hook():\n    pass",
            False,
        ),
        # Python looks len up in the call's own scope, then in each enclosing
        # function's, then in the module's (round-4 Sol review of #1953).
        (
            f"def install():\n    len = {_LEN}\n\n    @len(PINS)\n"
            "    def hook():\n        pass\n\ninstall()",
            True,
        ),
        (
            f"class Hooks:\n    len = {_LEN}\n\n    @len(PINS)\n"
            "    def hook(self):\n        pass",
            True,
        ),
        (
            f"def install():\n    len = {_LEN}\n\n    def apply():\n"
            "        @len(PINS)\n        def hook():\n            pass\n\n"
            "    apply()\n\ninstall()",
            True,
        ),
        (
            f"def install():\n    global len\n    len = {_LEN}\n\ninstall()\n"
            "@len(PINS)\ndef hook():\n    pass",
            True,
        ),
        (
            f"_ = [(len := {_LEN}) for _ in (0,)]\n@len(PINS)\ndef hook():\n    pass",
            True,
        ),
        # A parameter binds in its function's scope, as does a
        # comprehension's target in its own; a match capture, an except
        # target and an import bind too (round-5 Sol review of #1953).
        (
            f"def install(len={_LEN}):\n    @len(PINS)\n"
            "    def hook():\n        pass\n\ninstall()",
            True,
        ),
        (f"_ = (lambda len: len(PINS)())({_LEN})", True),
        (f"_ = [len(PINS)() for len in ({_LEN},)]", True),
        (
            f"match ({_LEN}):\n    case len:\n        @len(PINS)\n"
            "        def hook():\n            pass",
            True,
        ),
        # Not run: Python raises before any pin moves.
        (
            "try:\n    raise ValueError\nexcept ValueError as len:\n"
            "    @len(PINS)\n    def hook():\n        pass",
            False,
        ),
        (
            "from operator import itemgetter as len\n@len(PINS)\ndef hook():\n    pass",
            False,
        ),
        # A class body reads the namespace its metaclass prepared, and a
        # function takes its builtins from __builtins__ (round-6 Sol review
        # of #1953).
        (
            "class Meta(type):\n    @classmethod\n"
            "    def __prepare__(cls, *args, **kwargs):\n"
            f"        return {{'len': {_LEN}}}\n\n\n"
            "class Hooks(metaclass=Meta):\n    @len(PINS)\n"
            "    def hook(self):\n        pass",
            True,
        ),
        (
            "__builtins__ = dict(vars(__import__('builtins')), "
            f"len={_LEN})\n\n\ndef install():\n    @len(PINS)\n"
            "    def hook():\n        pass\n\n\ninstall()",
            True,
        ),
        # A class body can fill its own namespace through locals(), so one
        # with no bases and no keywords may find another len too (round-8
        # hunt of #1953).
        (
            f"class Hooks:\n    locals().update(len={_LEN})\n\n    @len(PINS)\n"
            "    def hook(self):\n        pass",
            True,
        ),
        # Not run: the captured rest is a dict, so calling it raises.
        (
            "match {}:\n    case {**len}:\n        @len(PINS)\n"
            "        def hook():\n            pass",
            False,
        ),
        # The checker does not model type-parameter scopes, so a type
        # parameter named len counts everywhere. Not run: the builtin is
        # still what the module finds.
        (
            "def helper[len]():\n    pass\n\n@len(PINS)\ndef hook():\n    pass",
            False,
        ),
    ],
)
def test_len_of_the_registry_counts_where_its_scope_rebinds_len(
    rebinding: str, run: bool
) -> None:
    """``len(REGISTRY)`` is an integer only while the ``len`` it finds is the
    builtin; a scope that rebinds it can make a decorator an entry."""

    entry = _TOY_ENTRY + (
        "\n    def __call__(self, *args):\n        self.__dict__['sha256'] = 'z'\n"
    )
    source = entry + f"{_TOY_REGISTRY}\n{rebinding}\n"
    line = 1 + next(
        index for index, text in enumerate(source.splitlines()) if "len(PINS)" in text
    )
    result = _check_registry(source, "PINS", "Pin", "sha256", "2024=a", "2023=b")
    assert (result.returncode, result.stdout) == (
        3,
        f"PINS may be rebound or changed at line {line}, {_CHANGED}\n",
    )
    if run:
        assert _run_toy(source)[2023] == (2023, "z")


def test_a_key_too_long_for_decimal_is_shown_in_hexadecimal() -> None:
    """From 3.11, Python refuses to write an integer of more than 4,300
    decimal digits, which a hexadecimal literal key can have; the problem line
    shows it in hexadecimal instead of the checker failing (round-3 Sol probe
    of #1953)."""

    key = int("f" * 4000, 16)
    try:
        shown = str(key)
    except ValueError:
        shown = hex(key)
    result = _check_registry(
        _TOY_ENTRY + f"PINS = {{{hex(key)}: {_A}, 2023: {_B}}}\n",
        "PINS",
        "Pin",
        "sha256",
        "2024=a",
        "2023=b",
    )
    assert (result.returncode, result.stdout.splitlines()) == (
        3,
        [f"PINS's Pin at line {_TOY_LINE} is keyed {shown} but has income_year 2024"],
    ), result.stderr


def _check_registry_bytes(
    source: bytes, *arguments: str
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROUTE_A_TOOLS / "check_registry_pins.py"),
            *arguments,
        ],
        input=source,
        capture_output=True,
        check=False,
        timeout=20,
    )


_TOY_BYTES = (_TOY_ENTRY + f"PINS = {{2024: {_A}}}\n").encode("utf-8")


@pytest.mark.parametrize(
    ("source", "returncode", "held"),
    [
        (b"\xef\xbb\xbf" + _TOY_BYTES, 0, {2024: (2024, "a")}),
        (b"# coding: latin-1\n# caf\xe9\n" + _TOY_BYTES, 0, {2024: (2024, "a")}),
        # Python decodes the comment's \\n as a line break, so PINS = {} runs.
        (b"# coding: unicode_escape\n" + _TOY_BYTES + b"# x\\nPINS = {}\n", 3, {}),
        (b"# coding: no_such_encoding\n" + _TOY_BYTES, 4, None),
        (_TOY_BYTES + b"_X = 1\x00\n", 4, None),
        # ast.parse accepts these two; compile refuses them.
        (_TOY_BYTES.replace(b"sha256='a')", b"sha256='z', sha256='a')"), 4, None),
        (_TOY_BYTES + b"return\n", 4, None),
    ],
)
def test_the_registry_checker_reads_the_source_as_python_compiles_it(
    source: bytes, returncode: int, held: dict[int, tuple[int, str]] | None
) -> None:
    """Sol review of #1953: text-mode stdin and ast.parse alone read some
    sources differently from Python."""

    result = _check_registry_bytes(source, "PINS", "Pin", "sha256", "2024=a")
    assert result.returncode == returncode, (result.stdout, result.stderr)
    assert result.stderr == b""
    if held is None:
        with pytest.raises((SyntaxError, ValueError, LookupError)):
            compile(source, "<toy registry>", "exec", dont_inherit=True)
    else:
        assert _run_toy(source) == held


def test_the_registry_checker_keeps_a_latin_1_digest_as_python_reads_it() -> None:
    """The digest's own character shows the source was decoded as declared."""

    source = b"# coding: latin-1\n" + _TOY_BYTES.replace(
        b"sha256='a'", b"sha256='\xe9'"
    )
    result = _check_registry_bytes(source, "PINS", "Pin", "sha256", "2024=\u00e9")
    assert (result.returncode, result.stdout, result.stderr) == (0, b"", b"")
    assert _run_toy(source) == {2024: (2024, "\u00e9")}


def test_the_registry_checker_refuses_unreadable_sources_and_bad_usage() -> None:
    arguments = ("PINS", "Pin", "sha256", "2024=a")
    missing = _check_registry("x = 1\n", *arguments)
    assert (missing.returncode, missing.stdout) == (3, "defines no module-level PINS\n")
    broken = _check_registry("PINS = {\n", *arguments)
    assert broken.returncode == 4
    assert broken.stdout.startswith(
        f"does not parse under Python {sys.version_info[0]}.{sys.version_info[1]}."
    )
    assert broken.stdout.rstrip().endswith(
        "a broken file, or syntax newer than this Python"
    )
    # A parser resource failure is the checker failing, not a syntax error
    # (round-6 Sol review of #1953).
    nested = _check_registry("X = " + "-" * 12000 + "1\n", *arguments)
    assert (nested.returncode, nested.stdout) == (1, ""), nested.stderr
    # An invalid escape is a SyntaxWarning, not a registry problem.
    warned = _check_registry(
        _TOY_ENTRY + 'X = "\\d"\n' + f"PINS = {{2024: {_A}}}\n",
        "PINS",
        "Pin",
        "sha256",
        "2024=a",
    )
    assert (warned.returncode, warned.stdout, warned.stderr) == (0, "", "")
    for usage in (
        ("PINS", "Pin"),
        # The three fixed arguments and no year.
        arguments[:3],
        ("PINS", "Pin", "sha256", "2024"),
        # Income years have four digits; int() refuses over 4,300 from 3.11.
        (*arguments[:3], "20240=a"),
        (*arguments[:3], "3" * 4301 + "=a"),
        (*arguments[:3], "y=a"),
        # A digit that int() cannot read.
        (*arguments[:3], "²=a"),
        # The last of two digests for one year would win silently.
        (*arguments[:3], "2024=z", "2024=a"),
        (*arguments[:3], "2024="),
        (*arguments[:3], "=a"),
    ):
        bad = _check_registry("PINS = {}\n", *usage)
        assert bad.returncode == 2, usage
        assert bad.stderr.startswith("usage: check_registry_pins.py"), usage
    # A newline in a digest prints escaped, so the problem stays one line.
    split = _check_registry(
        _TOY_ENTRY + "PINS = {2024: Pin(income_year=2024, sha256='z\\nx')}\n",
        *arguments,
    )
    assert (split.returncode, split.stdout) == (3, "PINS[2024] pins z\\nx, not a\n")


def test_the_default_pool_registration_changes_only_its_pool_and_district_files() -> (
    None
):
    tool = DEFAULT_POOL_TOOL
    rerun = plan_lib.US_PUF_SUPPORT_BASE_RERUN
    assert plan_lib.TOOLS[tool.name] is tool
    assert (
        dataclasses.replace(
            tool,
            name=rerun.name,
            inputs=rerun.inputs,
            stages=rerun.stages,
            argv_builder=rerun.argv_builder,
            home_seeds=rerun.home_seeds,
            tree_files=rerun.tree_files,
            tree_pins=rerun.tree_pins,
        )
        == rerun
    )
    stage = tool.stages["all"]
    assert stage.required_inputs == tool.inputs
    assert (
        dataclasses.replace(stage, required_inputs=rerun.stages["all"].required_inputs)
        == rerun.stages["all"]
    )
    # The seed is the historical seed's file under a role of its own, because
    # this pool has no income-2022 education archive to seed it from.
    assert tool.home_seeds == (SEED,)
    (historical,) = rerun.home_seeds
    assert (SEED.path, SEED.sha256) == (historical.path, historical.sha256)
    assert tool.inputs == (
        *plan_lib.puf_support_base_inputs(plan_lib.PUF_SUPPORT_BASE_POOL_2023_2025),
        SEED.input,
    )
    # Every registration of the base tool names its pool, and the two that
    # came first keep 2022-2024, so earlier plans still validate.
    assert set(plan_lib.PUF_SUPPORT_BASE_POOLS) == {
        name
        for name, registered in plan_lib.TOOLS.items()
        if registered.script == "tools/build_us_puf_support_base.py"
    }
    for name in (plan_lib.US_PUF_SUPPORT_BASE.name, rerun.name):
        assert plan_lib.PUF_SUPPORT_BASE_POOLS[name] == (
            plan_lib.AsecPool((2024, 2023, 2022), (2022, 2023, 2024))
        )


def test_the_pre_d2603_template_still_validates_on_its_own_pool() -> None:
    raw = PRE_D2603_TEMPLATE.read_bytes()
    # A byte copy of the file at 9b7a4544b: an edited copy would test a plan
    # nobody ran.
    assert hashlib.sha256(raw).hexdigest() == PRE_D2603_TEMPLATE_SHA256
    data = json.loads(raw)
    data["source"]["commit"] = "0" * 40
    plan = plan_lib.parse_plan(data)
    assert plan.tool is plan_lib.US_PUF_SUPPORT_BASE_RERUN
    assert set(plan.inputs) == set(plan_lib.PUF_SUPPORT_BASE_INPUTS)
    argv = plan_lib.planned_argv(plan)
    assert [year for year, _ in _mapping(argv, "--asec-h5")] == [2024, 2023, 2022]
    assert [year for year, _ in _mapping(argv, "--asec-education-source")] == [
        2022,
        2023,
        2024,
    ]
    assert [seed.input for seed in plan.tool.home_seeds] == ["asec_education_2022_zip"]
    for year in (2024, 2023, 2022):
        assert plan.inputs[f"asec_{year}_h5"].sha256 == (
            ASEC_SOURCE_ARTIFACTS[year].sha256
        )
    for year in (2022, 2023, 2024):
        assert plan.inputs[f"asec_education_{year}_zip"].sha256 == (
            ASEC_EDUCATION_ASSISTANCE_ARCHIVES[year].zip_sha256
        )


@pytest.mark.parametrize(
    ("asec_years", "education_years"),
    [
        ((2025, 2024, 2025), (2024, 2025, 2025)),
        ((2025, 2024, 2023), (2025, 2024, 2023)),
        ((2025, 2024, 2023), (2023, 2024)),
        ((2025, 2024), (2023, 2024, 2025)),
    ],
)
def test_an_asec_pool_refuses_a_repeated_or_unmatched_year(
    asec_years: tuple[int, ...], education_years: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="names each year once"):
        plan_lib.AsecPool(asec_years, education_years)


_POOLS = (
    st.lists(st.integers(2000, 2040), min_size=1, max_size=5, unique=True)
    .flatmap(st.permutations)
    .map(lambda years: plan_lib.AsecPool(tuple(years), tuple(sorted(years))))
)


@settings(max_examples=100, deadline=None)
@given(pool=_POOLS, digest_seed=st.integers(0, 2**32))
def test_the_argv_builder_maps_any_pool_year_for_year(
    pool: plan_lib.AsecPool, digest_seed: int
) -> None:
    roles = plan_lib.puf_support_base_inputs(pool)
    paths = {role: f"/work/inputs/{role}/{role}.bin" for role in roles}
    digests = {
        role: f"{(digest_seed + index) % 2**32:064x}"
        for index, role in enumerate(roles)
    }
    plan = SimpleNamespace(
        stage="all",
        options={},
        inputs={
            role: SimpleNamespace(sha256=digest) for role, digest in digests.items()
        },
    )
    argv = plan_lib.puf_support_base_argv_builder(pool)(plan, paths, "/work/state")
    assert _mapping(argv, "--asec-h5") == [
        (year, paths[f"asec_{year}_h5"]) for year in pool.asec_years
    ]
    assert _mapping(argv, "--asec-h5-sha256") == [
        (year, digests[f"asec_{year}_h5"]) for year in pool.asec_years
    ]
    assert _mapping(argv, "--asec-education-source") == [
        (year, paths[f"asec_education_{year}_zip"]) for year in pool.education_years
    ]
    # The flags are the registration's, and every input is named exactly once.
    flags = [value for value in argv if value.startswith("--")]
    assert set(flags) == plan_lib.PUF_SUPPORT_BASE_BUILDER_FLAGS
    values = [value.partition("=")[2] or value for value in argv]
    for role, path in paths.items():
        assert values.count(path) == 1, role
    # The 2022-2024 registration's own command is held to the recorded Route A
    # command in test_us_modal_stage_puf_support_base.py; comparing it with this
    # builder here compared the builder with itself (round-1 review of #1559).
