"""Temporary, on a test branch only: which folder names pgrep finds here."""

import locale
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve()
while not (ROOT / "tools" / "route_a").is_dir():
    ROOT = ROOT.parent

NAMES = ["plain", "my runs", "é", "+(a)", "[b]*", "{2}|c?", "^$.", "\\d", "'q' \"r\"", "&;#%",
         "+(a) [b]* {2}|c? ^$. \\d 'q' \"r\" &;#%", "+(a) [b]* {2}|c? ^$. \\d é 'q' \"r\" &;#%"]


def test_zz_print_what_pgrep_finds(tmp_path):
    source = (ROOT / "tools" / "route_a" / "route_a.sh").read_text(encoding="utf-8")
    start = source.index("supervisor_running() {")
    function = source[start : source.index("\n}", start) + 2]
    lines = [subprocess.run(["pgrep", "--version"], capture_output=True, text=True).stdout.strip()]
    lines.append(f"runner LANG={os.environ.get('LANG')} LC_ALL={os.environ.get('LC_ALL')} {locale.getpreferredencoding()}")
    script = tmp_path / "supervise.py"
    script.write_text("print(flush=True)\ninput()\n")
    for number, name in enumerate(NAMES):
        run = tmp_path / f"{number}" / name / "run-0"
        (run / "release-sup").mkdir(parents=True)
        alive = subprocess.Popen(
            [sys.executable, str(script), str(run / "release-sup"), "config.json"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        alive.stdout.readline()
        found = {}
        for label, extra in {"none": {}, "C": {"LC_ALL": "C"}, "C.UTF-8": {"LC_ALL": "C.UTF-8"}}.items():
            code = subprocess.run(
                ["bash", "-c", f'{function}\nsupervisor_running release'],
                env={"PATH": os.environ["PATH"], "RUN": str(run), **extra},
                capture_output=True, text=True)
            found[label] = (code.returncode, code.stderr[-120:])
        alive.communicate(b"\n", timeout=20)
        lines.append(f"{name!r}: {found}")
    pytest.fail("\n".join(lines))
