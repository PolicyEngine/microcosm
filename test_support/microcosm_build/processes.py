"""Whether a process a test started, or one of its children, still runs."""

from __future__ import annotations

import subprocess


def process_running(pid: int) -> bool:
    """Whether ``pid`` is a process that has not exited.

    A process that has exited but that its parent has not yet collected still
    answers a signal 0, so ``ps`` reads its state instead: none for a process
    that is gone, ``Z`` for one that has exited and awaits collection.
    """

    answer = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    state = answer.stdout.strip()
    return answer.returncode == 0 and bool(state) and not state.startswith("Z")
