"""Fake commands for the verification, staging and upload sequence (3.1 · 10).

``microcosm.build.verified_build_finish.finish_verified_build`` runs three
commands' ``main`` functions in its own process: verification, staging and
upload. These fakes replace each ``main`` on its module, record the
arguments it was given, and answer as the command would: the fake
verification writes a ``verification_report.json`` into the folder (a new one
on every call), staging and upload return their exit codes. Nothing reaches
the Hub or starts an emitter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from microcosm.build import (
    build_folder_staging,
    build_verification,
    release_publication,
)
from microcosm.build.release_publication import WriteAccessCheck

VERIFY = "verify"
STAGE = "stage"
UPLOAD = "upload"


@dataclass
class FakeCommands:
    """What the fake commands were asked, in order, and how they answer."""

    build_verdict: str = "passed"
    release_candidate: bool = True
    writes_report: bool = True
    verification_exit: int | None = None
    staged_state: str = "same_report"
    stage_exit: int = 0
    upload_exit: int = 0
    current_build: str | None = None
    write_access: list[WriteAccessCheck] = field(default_factory=list)
    calls: list[tuple[str, list[str]]] = field(default_factory=list)
    write_access_calls: list[tuple[tuple[str, ...], bool, bool]] = field(
        default_factory=list
    )
    _reports: int = 0

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def argv(self, name: str) -> list[str]:
        (found,) = [argv for called, argv in self.calls if called == name]
        return found

    # -- the commands -----------------------------------------------------

    def verify(self, argv):
        argv = [str(argument) for argument in argv]
        self.calls.append((VERIFY, argv))
        folder = Path(argv[0])
        if self.writes_report:
            self._reports += 1
            report = {
                "verdict": "failed",
                "release_candidate": self.release_candidate,
                "verified_at": f"2026-12-30T00:00:{self._reports:02d}Z",
                "groups": {
                    "build": {"mode": "enforce", "verdict": self.build_verdict},
                    "promotion": {"mode": "skip", "verdict": "failed"},
                },
            }
            (folder / "verification_report.json").write_text(json.dumps(report))
        if self.verification_exit is not None:
            return self.verification_exit
        # The promotion group is skipped, so the report fails: exit 1.
        return 1

    def stage(self, argv):
        self.calls.append((STAGE, [str(argument) for argument in argv]))
        return self.stage_exit

    def upload(self, argv):
        self.calls.append((UPLOAD, [str(argument) for argument in argv]))
        return self.upload_exit

    def checks(self, releases, *, staging, upload):
        self.write_access_calls.append((tuple(releases), staging, upload))
        return list(self.write_access)


def install_fake_commands(monkeypatch: pytest.MonkeyPatch, **answers) -> FakeCommands:
    """Replace the three commands, the staged-bundle reads, the current-build
    read and the start check with ``FakeCommands(**answers)``."""

    fakes = FakeCommands(**answers)
    monkeypatch.setattr(build_verification, "main", fakes.verify)
    monkeypatch.setattr(build_folder_staging, "main", fakes.stage)
    monkeypatch.setattr(
        build_folder_staging,
        "staged_report_state",
        lambda folder, *, run_id, repository=None: fakes.staged_state,
    )
    monkeypatch.setattr(
        build_folder_staging,
        "default_staged_run_id",
        lambda folder, *, artifact_root=None: "a-build-vfake",
    )
    monkeypatch.setattr(release_publication, "main", fakes.upload)
    monkeypatch.setattr(
        release_publication,
        "_current_build",
        lambda repository, release: fakes.current_build,
    )
    monkeypatch.setattr(
        release_publication, "release_write_access_checks", fakes.checks
    )
    return fakes
