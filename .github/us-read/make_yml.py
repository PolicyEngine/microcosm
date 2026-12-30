"""Generate the test-branch workflow: the first checks, the eight runs of 1,500 steps with everything before them,
or the repeat, which is the eight fits with 3,000 steps on the inputs of a named earlier run."""
import json
from pathlib import Path
import sys

from common import ARMS, CHECKS, ENGINE, SOLVER, SURFACE_RUN, US

CHRONICLE = "00151520f356529d93725ccda1167d9fa2cb6454"
PART = "${{ matrix.part }}"
TEMP = "${{ runner.temp }}"
HEADER = """name: December TANF and credit test

# Copy only to a test branch. All interpretation stays off the runners.
on:
  push:
    branches: ["us-read-*"]

permissions:
  contents: read
  actions: read

jobs:
"""


def job(name, minutes, needs=(), get=(), put="", parts=None, args="", origin=None, keep=2):
    ref = SOLVER if name in ("solve", "solver") else ENGINE
    assert minutes < 200
    s = f"  {name}:\n"
    if needs:
        s += f"    needs: {json.dumps(needs)}\n"
    s += f"    runs-on: ubuntu-24.04\n    timeout-minutes: {minutes}\n"
    suffix = ""
    if parts:
        if isinstance(parts, int):
            assert 0 < parts <= len(US.lows)
            args = f"{PART} {parts}"
            parts = list(range(parts))
        args = args or f"{PART} {len(US.lows)}"
        suffix = "-" + PART
        s += f"""    strategy:
      fail-fast: false
      max-parallel: 16
      matrix:
        part: {json.dumps(parts)}
"""
    s += f"""    steps:
      - uses: actions/checkout@v4
        with:
          persist-credentials: false
      - uses: actions/checkout@v4
        with:
          ref: {ref}
          path: tree
          persist-credentials: false
"""
    if name == "districts":
        s += f"""      - uses: actions/checkout@v4
        with:
          repository: PolicyEngine/chronicle
          ref: {CHRONICLE}
          path: chronicle
          persist-credentials: false
"""
    s += """      - uses: astral-sh/setup-uv@v6
        with:
          python-version: "3.14"
          enable-cache: false
"""
    for source in get:
        s += "      - uses: actions/download-artifact@v4\n        with:\n"
        if source in ("units", "parts"):
            s += f"          pattern: {source}-*\n          merge-multiple: true\n"
        else:
            s += f"          name: {source}\n"
        run = SURFACE_RUN if source == "surface" else origin
        if run:
            s += f"          run-id: {run}\n          github-token: ${{{{ github.token }}}}\n"
        s += f"          path: {TEMP}/given/{source}\n"
    command = f"bash .github/us-read/run.sh {name} {ref} {args}".strip()
    s += f"""      - run: {command}
      - if: ${{{{ !cancelled() }}}}
        uses: actions/upload-artifact@v4
        with:
          name: sealed-{name}{suffix}
          path: {TEMP}/sealed/part.bin
          if-no-files-found: error
          compression-level: 0
          retention-days: 30
"""
    if put:
        s += f"""      - uses: actions/upload-artifact@v4
        with:
          name: {put}{suffix}
          path: {TEMP}/handed/
          if-no-files-found: error
          compression-level: 1
          retention-days: {keep}
"""
    return s + "\n"


def workflow(steps, first=False, origin=None):
    assert steps in CHECKS and len(ARMS) == 8 and (steps == 3000) == (origin is not None)
    if origin:  # Same inputs by construction: judge.py compares their hashes.
        return HEADER + job("solve", 198, get=["assembled"], parts=ARMS, args=f"{PART} {steps}", origin=int(origin))
    last = len(US.lows) - 1  # The first and the last block hold both kinds of homes.
    gates = (HEADER
             + job("districts", 95, get=["surface"], put="districts")
             + job("gate", 120, get=["surface"], parts=[0, last])
             + job("solver", 30))
    if first:
        return gates
    return (gates
            + job("payable", 180, ["districts", "gate", "solver"], put="units", parts=32)
            + job("draw", 65, ["payable"], ["surface", "units"], "draw")
            + job("remake", 195, ["draw"], ["draw"], "parts", parts=51)
            + job("assemble", 110, ["districts", "draw", "remake"],
                  ["surface", "draw", "parts", "districts"], "assembled", keep=21)
            + job("solve", 198, ["assemble"], ["assembled"], parts=ARMS, args=f"{PART} {steps}"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "1500"
    if len(sys.argv) != (3 if what == "3000" else 2) and sys.argv[1:]:
        raise SystemExit("Usage: make_yml.py [1500|gate|3000 <run id of the 1,500-step run>]")
    if what == "gate":
        sys.stdout.write(workflow(1500, first=True))  # Only the checks that come before the many jobs.
    elif what == "3000":
        sys.stdout.write(workflow(3000, origin=sys.argv[2]))
    else:
        Path(__file__).with_name("us-read.yml").write_text(workflow(int(what)).rstrip() + "\n")
