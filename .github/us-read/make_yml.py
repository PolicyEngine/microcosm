"""Generate the test-branch workflow for 1,500 steps or the full eight-run 3,000-step repeat."""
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


def job(name, minutes, needs=(), get=(), put="", parts=None, args=""):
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
        if source == "surface":
            s += f"          run-id: {SURFACE_RUN}\n          github-token: ${{{{ github.token }}}}\n"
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
          retention-days: 2
"""
    return s + "\n"


def workflow(steps, first=False):
    assert steps in CHECKS and len(ARMS) == 8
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
                  ["surface", "draw", "parts", "districts"], "assembled")
            + job("solve", 198, ["assemble"], ["assembled"], parts=ARMS, args=f"{PART} {steps}"))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("Usage: make_yml.py [1500|3000|gate]")
    what = sys.argv[1] if len(sys.argv) == 2 else "1500"
    text = workflow(1500, first=True) if what == "gate" else workflow(int(what))
    if what == "gate":
        sys.stdout.write(text)  # Only the three checks that come before the many jobs.
    else:
        Path(__file__).with_name("us-read.yml").write_text(text.rstrip() + "\n")
