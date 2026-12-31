"""Run beside January's route_a.env with python3 -I smaller_file.py check."""

import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

COMMIT = "2c8afd253820f6627be7ca404971026cf1732088"  # Frozen laptop checkout.
NATIONAL = f"_route-a-runs-national-{COMMIT[:8]}"  # Full build root.
RUN = f"run-{COMMIT[:12]}"  # Driver's run directory.
WORKTREE = f"microcosm-route-a-{COMMIT[:12]}"  # Driver's own checkout.
PYTHON = ".venv/bin/python"  # Includes pandas and tables.
HOMES = 104000  # L0 search target, not an exact export size.
CAP = 8  # Maximum weight ratio.
SUFFIX = f"-sparse-cut-{HOMES}-x{CAP}"  # Separate each cut.
REFERENCE = "populace-us-2024-spm-20260915"  # Comparison build.
MOST = 6300  # Website limit per state.
ROOMY = 6200  # Warn above this many California homes.
LOGIN = "reporter_check.py"  # Check staging access.
STOP = "stop_step.py"  # Stop a detached step.

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
REPO = HERE / "microcosm"
JANUARY = HERE / "route_a.env"
NAME = f"smaller-file-{HOMES}"
MEMORY = HERE / f"{NAME}.json"
REPORT = HERE / f"{NAME}.txt"
OVERLAY = HERE / f"{NAME}.env"
BUILD = HERE / f"{NAME}-build.env"
ARCHIVE = HERE / f"{NAME}.tar.gz"
KEEP = "HOME PATH USER LOGNAME SHELL TMPDIR LANG LC_ALL SSH_AUTH_SOCK".split()
ENV = {key: os.environ[key] for key in KEEP if key in os.environ}


class StopError(Exception):
    """Only fixed check names and error kinds may go in the report."""


class RestartBuildError(StopError):
    """An interrupted build can simply be started again."""


class StartedError(StopError):
    """A certification can still run although its window was closed."""


class HelperError(StopError):
    """The line that a helper printed says what to do."""


class BusyError(Exception):
    """Another start holds the lock."""


def require(ok, reason):
    if not ok:
        raise StopError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 24):
            result.update(block)
    return result.hexdigest()


def write(path, text):
    with tempfile.NamedTemporaryFile(dir=HERE, mode="w", delete=False) as temp:
        temp.write(text)
    os.replace(temp.name, path)


def inside(root, path):
    resolved = (root / path).resolve()
    require(resolved.is_relative_to(root), "A file is outside the cut folder")
    return resolved


def cut_args(argv):
    flags = [arg.split("=")[0] for arg in argv]
    for flag, value in (("--l0-target-records", HOMES), ("--max-weight-ratio", CAP)):
        require(
            flags.count(flag) == 1
            and argv[flags.index(flag) : flags.index(flag) + 2] == [flag, str(value)],
            f"Check {flag}",
        )
    for flag in ("--dense-default-dataset", "--fence-ssi-adult-bands"):
        require(flag not in flags, f"Remove {flag}")


def dataset(root, state, late=False):
    """Use the same release path and ID that the driver will use.

    The driver removes ROUTE_A_BUILT.json once the build is certified. ``late``
    allows that; the saved hashes still have to match.
    """
    run = inside(root, RUN)
    supervisor = inside(root, run / "release-sup")
    accepted = inside(root, supervisor / "ACCEPTED")
    require(accepted.is_file(), "The release has no acceptance file")
    argv = read(inside(root, supervisor / "COMMAND.json"))["argv"]
    require(argv.count("--release-id") == 1, "The release command has no clear ID")
    rid = argv[argv.index("--release-id") + 1]
    require(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", rid), "Bad release ID")
    require(rid == state.get("release_id", rid), "The counted release changed")
    cut_args(argv)
    folder = inside(root, run / "release-out" / rid)
    require(folder == root / RUN / "release-out" / rid, "Wrong release folder")
    path = folder / "build_record.json"
    require(
        inside(root, run / "base.sha256").read_text()[:64] == state["base"],
        "The base changed",
    )
    handover = inside(root, "ROUTE_A_BUILT.json")
    if handover.exists() or not late:
        built = read(handover)
        require(built["release_id"] == rid, "The build and driver IDs differ")
        require(
            built["state"] == "built"
            and built["certified"] is False
            and built["release_gates_failed"] is False
            and built["build_commit"] == COMMIT,
            "The build did not pass",
        )
        require(built["base_sha256"] == state["base"], "The base changed")
        for key in ("preflight_base", "release_dry_run"):
            require(re.match(r"returncode=[02](?: |$)", built[key]), f"Check {key}")
        require(
            inside(root, built["build_record"]) == path, "Wrong build record folder"
        )
    raw = inside(root, path).read_bytes()
    record = json.loads(raw)
    expected = record.pop("record_sha256")
    body = json.dumps(record, sort_keys=True, allow_nan=False).encode()
    require(hashlib.sha256(body).hexdigest() == expected, "Bad record digest")
    require(
        record["kind"] == "microcosm_us_national_build_record"
        and record["schema_version"] == 7
        and record["build"] == rid
        and record["code"]["git_commit"] == COMMIT
        and record["terminal_gate_failures"] == []
        and "sample" not in record,
        "Wrong or failed build record",
    )
    layout = record["manifest"]["default_dataset"]
    require(layout["method"] == "l0_refit" and layout["sparse"] is True, "Wrong method")
    require(layout["l0_target_records"] == HOMES, "Wrong household target")
    file = record["files"]["dataset"]
    data = inside(root, folder / file["path"])
    require(data.is_relative_to(folder), "Wrong data folder")
    reference = read(inside(root, "reference/reference.json"))["reference"]
    require(
        reference["build"] == REFERENCE and reference["sha256"] == state["reference"],
        "The saved comparison changed",
    )
    hashes = {
        "release_id": rid,
        "digest": expected,
        "record_sha256": hashlib.sha256(raw).hexdigest(),
        "data_sha256": digest(data),
    }
    require(hashes["data_sha256"] == file["sha256"], "The data changed")
    for key, value in hashes.items():
        require(state.get(key, value) == value, "The counted files changed")
    return data, layout["n_exported_households"], hashes


def count(root, state):
    import pandas as pd

    path, size, result = dataset(root, state)
    homes = pd.read_hdf(path, "household")
    states = pd.to_numeric(homes["state_fips"], errors="coerce")
    valid = set(range(1, 57)) - {3, 7, 14, 43, 52}
    require(not homes.empty and len(homes) == size, "Wrong number of homes")
    require(states.isin(valid).all(), "Missing or unknown state")
    ids = homes["household_id"]
    require(ids.notna().all() and ids.is_unique, "Missing or repeated home ID")
    totals = states.value_counts()
    result.update(
        homes=size,
        california=int(totals.get(6, 0)),
        largest=int(totals.idxmax()),
        maximum=int(totals.max()),
    )
    print(json.dumps(result))
    if not result["california"]:
        return 2
    return int(result["maximum"] > MOST)


def idle(root):
    pid = root / ".route_a.lock/pid"
    if pid.parent.exists() and not pid.exists():
        # A closing window can end the driver after it removed its pid file and
        # before it removed the folder. A new driver writes the file at once.
        time.sleep(2)
        try:
            pid.parent.rmdir()  # Removes nothing but an empty folder.
        except OSError:
            pass
    require(not pid.parent.exists() or pid.is_file(), "The driver lock has no owner")
    if pid.exists():
        number = int(pid.read_text())
        require(number > 0, "Bad driver lock")
        owner = subprocess.run(
            ["/bin/ps", "-ww", "-p", str(number), "-o", "uid=,command="],
            capture_output=True,
            text=True,
            errors="replace",
            env=ENV,
        )
        if owner.returncode == 0:
            uid, command = owner.stdout.split(maxsplit=1)
            if int(uid) == os.getuid() and re.search(
                r"(?:^|[/\s])route_a\.sh(?:\s|$)", command
            ):
                raise BusyError
        else:
            require(
                owner.returncode == 1 and not owner.stderr and not owner.stdout,
                "Cannot inspect the driver lock",
            )
        # The driver itself would wait on a reused number. Recheck ownership
        # in case a new driver took the lock while ps was running.
        if int(pid.read_text()) != number:
            raise BusyError
        pid.unlink()
        pid.parent.rmdir()


def settings(path, extra):
    write(
        path,
        f"# January cut\n. {shlex.quote(str(extra))}\n"
        + (
            "ROUTE_A_CERTIFY=0\n" if path == BUILD else f"REFERENCE_BUILD={REFERENCE}\n"
        ),
    )


def manifests(folder, record_sha):
    """A crash before the second matching manifest still allows a retry."""
    for tier in ("national", "evidence"):
        directory = folder / "releases" / f"microcosm-us-2024-{tier}"
        try:
            release = read(directory / "release_manifest.json")
            build = read(directory / "build_manifest.json")
        except (OSError, ValueError):
            continue
        if not (
            all(
                isinstance(m, dict) and m.get("release") == directory.name
                for m in (release, build)
            )
            and isinstance(build.get("build"), str)
            and build["build"]
            and build["build"] == release.get("build")
        ):
            continue
        require(
            (folder.parents[1] / "certify-sup/RESULT.json").is_file(),
            "Certification manifests are complete but no result was written",
        )
        checks = build.get("build_checks")
        if checks is not None:
            require(
                isinstance(checks, dict) and checks.get("command"),
                "The final checks cannot be read",
            )
            if checks.get("build") == build["build"]:
                raise StopError("This build is already certified")
        failures = folder / "certification_failures.json"
        if failures.exists():
            try:
                attempts = read(failures)["attempts"]
                failed = any(
                    a.get("step") == "build_checks"
                    and a.get("record_sha256") in (None, record_sha)
                    for a in attempts
                )
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                failed = True
            require(not failed, "The final checks failed or stopped after scoring")
        raise StopError("This build is already certified")


def scored(run):
    """The certification ended well, also when no driver was left to accept it."""
    folder = run / "certify-sup"
    if (folder / "ACCEPTED").is_file():
        return True
    try:
        result = read(folder / "RESULT.json")
        return result["returncode"] == 0 and result["refusal"] is None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def evidence(root):
    if root is None:
        return
    patterns = (
        "route_a.log",
        "RESULT.json",
        "ACCEPTED",
        "ROUTE_A_*",
        "*.series.csv",
        "*.sha256",
        "*.key",
        "*.STOPPED",
        "*.BLOCKED",
    )
    for directory, folders, files in os.walk(root):
        folders[:] = [d for d in folders if d != "artifacts" and "checkpoints" not in d]
        for name in sorted(files):
            item = Path(directory) / name
            if item.is_symlink() or not item.is_file():
                continue
            if any(item.match(pattern) for pattern in patterns):
                yield item


def archive(root, certified):
    receipt = "ROUTE_A_DONE.json"
    receipts = [
        name
        for name in (receipt, "ROUTE_A_BUILT.json")
        if root and (root / name).is_file()
    ]
    expected = receipt in receipts
    require(expected or not certified, "The final receipt is missing")
    with tempfile.NamedTemporaryFile(dir=HERE, delete=False) as staged:
        path = Path(staged.name)
    with tarfile.open(path, "w:gz", dereference=True) as tar:
        for item in evidence(root):
            tar.add(item, arcname=item.relative_to(root), recursive=False)
        for item in (MEMORY, REPORT):
            require(not item.is_symlink(), "A report file is a link")
            tar.add(item, arcname=item.name)
    with tarfile.open(path, "r:gz") as tar:
        names = tar.getnames()
        require(
            MEMORY.name in names and REPORT.name in names, "Archive lacks the report"
        )
        for name in receipts:
            require(name in names, "Archive lacks the receipt")
            with tar.extractfile(name) as stream:
                require(
                    stream.read() == (root / name).read_bytes(),
                    "Archived receipt changed",
                )
    os.replace(path, ARCHIVE)
    return expected


class Run:
    def __init__(self, state, command, owner=True):
        self.state = state
        self.owner = owner  # No other window runs this program.
        self.event = {"command": command, "start": time.time(), "exits": []}
        state.setdefault("history", []).append(self.event)
        self.step = command

    def save(self):
        write(MEMORY, json.dumps(self.state, indent=2) + "\n")
        lines = [
            "Do not run the publishing or promotion commands.",
            "Left out: " + " ".join(sorted(set(os.environ) - ENV.keys())),
        ]
        if "targets" in self.state:
            lines.append(self.state["targets"])
        if "homes" in self.state:
            lines.append(summary(self.state))
        for entry in self.state["history"][-6:]:
            lines.append(entry["command"] + " " + entry.get("result", "started"))
        write(REPORT, "\n".join(lines) + "\n")

    def call(self, name, args, *, env=None, show=False, cwd=REPO):
        self.step = name
        result = subprocess.run(
            args,
            cwd=cwd,
            env=env or ENV,
            text=True,
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if show else subprocess.PIPE,
        )
        self.event["exits"].append([name, result.returncode])
        if show:
            print(result.stdout, end="")
        require(result.returncode == 0, f"{name} exited {result.returncode}")
        return result.stdout

    def locate(self):
        # Record nested settings paths separately from the three values.
        shell = r"""
set -eT
trap 'printf "%s\0" "${BASH_SOURCE[0]:-}" >&3' DEBUG
. "$1"
printf '\0%s\n' "$RUN_ROOT"
printf '%s\n' "$WT_ROOT" "$COMMIT"
"""
        self.step = "January settings"
        result = subprocess.run(
            ["bash", "-c", "exec 3>&2 2>/dev/null\n" + shell, "bash", JANUARY],
            cwd=REPO,
            env=ENV,
            capture_output=True,
        )
        self.event["exits"].append([self.step, result.returncode])
        require(result.returncode == 0, "January settings failed")
        require(result.stdout.startswith(b"\0"), "Unexpected settings output")
        values = result.stdout[1:].decode().splitlines()
        require(len(values) == 3, "Unexpected settings output")
        root, wt, commit = values
        require(commit == COMMIT, "Wrong settings commit")
        root = Path(root)
        require(
            root.is_absolute() and root.name.casefold() == NATIONAL.casefold(),
            "Wrong RUN_ROOT",
        )
        require(Path(wt).is_absolute(), "Wrong WT_ROOT")
        physical = self.call("Full build folder", ["/bin/pwd", "-P"], cwd=root)
        root = Path(physical.removesuffix("\n"))
        require(root.name == NATIONAL and "\n" not in str(root), "Wrong RUN_ROOT")
        self.full = root / RUN
        self.root = root.with_name(root.name + SUFFIX)
        self.work = Path(wt) / WORKTREE
        self.python = self.work / PYTHON
        self.sources = {JANUARY}
        for source in result.stderr.decode().split("\0"):
            if source:
                self.sources.add(REPO / source)

    def checkout(self):
        head = self.call("Checkout", ["git", "rev-parse", "HEAD"])
        require(head.strip() == COMMIT, "Wrong checkout commit")
        changes = self.call("Tracked files", ["git", "status", "--porcelain", "-uno"])
        require(not changes, "Tracked files changed")

    def check(self):
        state = self.state
        state["checked"] = False
        self.save()
        for name in (LOGIN, STOP):
            require((HERE / name).is_file(), f"{name} is missing")
        self.checkout()
        self.locate()
        self.step = "Full build receipt"
        done = read(self.full.parent / "ROUTE_A_DONE.json")
        require(done["state"] == "done", "The full build is unfinished")
        require(done["tier"] == "certified", "Wrong full build tier")
        require(
            done["release_id"] and done["release_id"] == done["build"],
            "Full build IDs differ",
        )
        require(done["build_commit"] == COMMIT, "Wrong full build commit")
        require(
            (self.full / "base-sup/ACCEPTED").is_file(), "The base was not accepted"
        )
        self.step = "Full base hash"
        base = (self.full / "base.sha256").read_text().split()[0]
        require(
            re.fullmatch("[0-9a-f]{64}", base) and base == done["base_sha256"],
            "Wrong full base hash",
        )
        self.step = "Full release settings"
        config = read(self.full / "release-config.json")
        require(
            config["source_identity"]["build_commit"] == COMMIT, "Wrong release commit"
        )
        idle(self.root)
        settings(OVERLAY, JANUARY)
        state.update(root=str(self.root), work=str(self.work), base=base)
        overlay = self.resolve()
        state["overlay"] = str(overlay)
        state["settings"] = {
            str(p): digest(p) for p in self.sources | {OVERLAY, overlay}
        }
        state["reference"] = self.references()
        try:
            login = self.call(
                "Login", ["python3", "-I", HERE / LOGIN, JANUARY], cwd=HERE, show=True
            )
        except StopError as error:
            raise HelperError(str(error)) from None
        require(
            any(line.startswith("READY:") for line in login.splitlines()),
            "Login is not ready",
        )
        self.step = "Disk space"
        require(
            shutil.disk_usage(self.root).free >= 100_000_000_000,
            "Less than 100 GB free",
        )
        state["checked"] = True
        return next_step("build")

    def resolve(self):
        env = dict(
            ENV,
            ROUTE_A_ENV=str(OVERLAY),
            SPARSE_CUT_FROM_RUN=str(self.full),
            SPARSE_CUT_HOUSEHOLDS=str(HOMES),
            SPARSE_CUT_MAX_WEIGHT_RATIO=str(CAP),
            SPARSE_CUT_FENCE_SSI_ADULT_BANDS="0",
        )
        output = self.call(
            "Resolve",
            ["bash", "tools/route_a/sparse_cut.sh", "--resolve"],
            env=env,
            show=True,
        )
        for bad in ("BLOCKER", "INPUT PROBLEM", "PREFLIGHT_NEW_LINEAGE_ARGS empty"):
            require(bad not in output, f"Resolve found {bad}")
        require("inputs: 0 problem(s)" in output, "No clean input check")

        def field(prefix):
            key = "sparse_cut.sh: " + prefix
            lines = [
                line[len(key) :] for line in output.splitlines() if line.startswith(key)
            ]
            require(len(lines) == 1, f"Check resolve line for {prefix.strip()}")
            return lines[0]

        require(
            field("build commit ")
            == f"{COMMIT[:12]}; the dense run {self.full} (build commit {COMMIT})",
            "Wrong resolved commits",
        )
        location = field("RUN_ROOT ")
        prefix = f"{self.root}; settings "
        require(location.startswith(prefix), "Wrong resolved root")
        overlay = Path(location[len(prefix) :])
        require(
            overlay.parent == self.root and not overlay.is_symlink(),
            "Wrong settings folder",
        )
        require(
            overlay.name == f"route_a.sparse_cut.{digest(overlay)[:12]}.env",
            "Wrong settings hash",
        )
        cut_args(field("release extra arguments: ").split())
        self.state["targets"] = (
            "The full build's targets can be reused if they match."
            if (self.full / "release-checkpoints/target_frame_checkpoint.h5").is_file()
            else "Making the targets again takes about three more hours."
        )
        return overlay

    def references(self):
        expected = self.state.get("reference") if self.state.get("started") else None
        for args in (["--build", REFERENCE], []):
            name = "Pinned reference" if args else "Current reference"
            output = self.call(
                name,
                [self.python, "tools/resolve_us_reference.py", "--check", *args],
                cwd=self.work,
            )
            info = json.loads(output)
            require(info["build"] == REFERENCE, f"{name} changed")
            sha = info["sha256"]
            require(re.fullmatch("[0-9a-f]{64}", sha), f"Bad hash for {name}")
            require(expected in (None, sha), f"{name} hash changed")
            expected = sha
        return expected

    def stop(self, asked=False):
        self.step = "Stop helper"
        # The driver writes its log before it starts a step.
        if not (self.root / "route_a.log").is_file():
            require(not asked, "There is no run folder")
            return None
        require((HERE / STOP).is_file(), f"{STOP} is missing")
        print(
            "Looking for a step that still runs. Ending one can take two minutes.",
            flush=True,
        )
        result = subprocess.run(
            ["python3", "-I", HERE / STOP, self.root],
            cwd=HERE,
            env=ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        if result.stdout:
            print(result.stdout.rstrip("\n"))
        rc = result.returncode
        self.event["exits"].append([self.step, rc])
        if rc == 1:
            raise HelperError("A step is still running")
        require(rc == 0, f"Stop helper exited {rc}")
        return f"No step is running, please send us {REPORT}"

    def driver(self, certify):
        args = ["bash", "tools/route_a/route_a.sh"]
        if certify:
            args.append("--certify")
            path = self.state["overlay"]
        else:
            path = str(BUILD)
        if shutil.which("caffeinate", path=ENV.get("PATH")):
            args[:0] = ["caffeinate", "-ims"]
        self.step = "Certification" if certify else "Build"
        self.save()
        try:
            rc = subprocess.run(
                args, cwd=REPO, env=dict(ENV, ROUTE_A_ENV=path)
            ).returncode
        except KeyboardInterrupt:
            rc = -2
        self.event["exits"].append([self.step, rc])
        if rc == 75:
            raise BusyError
        if rc in (-2, 130):
            try:
                self.stop()
            except HelperError:
                # The driver can need a moment longer. The next build looks again.
                if certify:
                    raise
            if not certify:
                raise RestartBuildError("Build interrupted")
            raise StopError("Certification interrupted")
        require(rc != 3, f"{self.step} checks failed")
        require(rc != 4, f"{self.step} was blocked")
        require(rc == 0, f"{self.step} exited {rc}")

    def build(self):
        state = self.state
        require(not state.get("attempts"), "Certification has already started")
        state["resume"] = True  # Unless main() sees this start fail.
        if not state.get("finished"):
            if state.get("started"):
                self.stop()
                idle(self.root)
            settings(BUILD, state["overlay"])
            state["started"] = True
            state["settings"][str(BUILD)] = digest(BUILD)
            self.driver(False)
            state["finished"] = True
        state["go"] = False
        self.save()
        self.step = "Home count"
        child = subprocess.run(
            [self.python, "-I", SCRIPT, "_count"],
            env=ENV,
            cwd=HERE,
            capture_output=True,
            text=True,
        )
        self.event["exits"].append([self.step, child.returncode])
        require(child.stdout, "The count gave no answer")
        result = json.loads(child.stdout)
        if "failure" in result:
            raise StopError(result["failure"])
        for key in (
            "release_id",
            "digest",
            "record_sha256",
            "data_sha256",
            "homes",
            "california",
            "largest",
            "maximum",
        ):
            state[key] = result[key]
        print(summary(state))
        require(child.returncode != 2, "Cannot count California homes")
        require(child.returncode != 1, "One state has too many homes")
        require(child.returncode == 0, f"Home count exited {child.returncode}")
        state["go"] = True
        return next_step("certify")

    def certify(self, again):
        state = self.state
        require(state.get("go"), "No passing count")
        require(
            all(
                state.get(k)
                for k in (
                    "release_id",
                    "data_sha256",
                    "record_sha256",
                    "reference",
                    "digest",
                )
            ),
            "Incomplete count record",
        )
        self.step = "Accepted release"
        run = inside(self.root, RUN)
        folder = inside(self.root, run / "release-out" / state["release_id"])
        # Scoring is over and only a later step failed or was cut off. The
        # driver keeps that certification and goes on after it.
        late = scored(run) and not state.get("certified")
        started = state.get("attempts", 0)
        if any(
            path.exists()
            for path in (
                run / "certify-sup",
                run / "certify-config.json",
                folder / "certification_failures.json",
                folder / "releases",
            )
        ):
            started = max(started, 1)
        self.step = "Earlier certification"
        if not late:
            manifests(folder, state["digest"])
        require(started < 2 or late, USED)
        if started and not again:
            raise StartedError(STARTED)
        self.step = "Counted files"
        dataset(self.root, state, late)
        require(
            inside(self.root, run / "release-inputs.key").is_file(),
            "Missing release input key",
        )
        self.references()
        if started:
            # The supervisor can be gone while its step goes on. End the step
            # only here, where nothing else can prevent the new start. It can
            # have finished since the look above.
            for end in (True, False):
                self.step = "Earlier certification"
                if not scored(run):
                    manifests(folder, state["digest"])
                if end:
                    self.stop()
        idle(self.root)
        state["attempts"] = started + 1
        try:
            self.driver(True)
        except BusyError:
            state["attempts"] = started
            raise
        self.step = "Final receipt"
        done = read(inside(self.root, "ROUTE_A_DONE.json"))
        require(done["state"] == "done", "Certification is unfinished")
        require(done["tier"] == "certified", "Wrong certification tier")
        require(done["published"] is False, "Publication was not ruled out")
        require(
            done["release_id"] == done["build"] == state["release_id"], "Wrong final ID"
        )
        verdict = done.get("publisher_preflight_only")
        require(isinstance(verdict, str) and verdict.strip(), "No publisher verdict")
        require(json.loads(verdict)["valid"] is True, "Publisher check failed")
        self.step = "Certification comparison"
        path = folder / "releases/microcosm-us-2024-national/release_certification.json"
        ref = read(inside(self.root, path))["comparison"]["reference"]
        require(
            ref["build"] == REFERENCE and ref["sha256"] == state["reference"],
            "Wrong comparison",
        )
        state["certified"] = True
        return next_step("pack")

    def execute(self, command, again):
        state = self.state
        if command == "check":
            return self.check()
        if command in ("pack", "stop"):
            if "root" in state:
                self.root = Path(state["root"])
            else:
                try:
                    self.locate()
                except (StopError, OSError, ValueError):
                    if command == "stop":
                        raise
                    # A failed settings check can leave only our own evidence.
                    self.root = None
            if command == "stop":
                try:
                    # The helper trusts a number used again. A driver that
                    # another window starts now takes the lock itself.
                    if self.owner:
                        idle(self.root)
                except (BusyError, StopError, OSError, ValueError):
                    pass  # The helper looks for steps whatever the lock says.
                return self.stop(asked=True)
            self.step = "Archive"
            if not MEMORY.exists() or not REPORT.exists():
                self.save()
            found = archive(self.root, state.get("certified"))
            if self.root is None:
                return f"Send us {ARCHIVE} with just the report and memory"
            note = "" if found else " without a final receipt"
            return f"Send us {ARCHIVE}{note}"
        require(state.get("checked"), "No successful check")
        self.step = "Settings"
        for path, sha in state["settings"].items():
            require(digest(Path(path)) == sha, "Settings changed")
        self.locate()
        require(
            str(self.root) == state["root"] and str(self.work) == state["work"],
            "Folders changed",
        )
        self.root = self.root.resolve()
        self.checkout()
        idle(self.root)
        if command == "build":
            return self.build()
        return self.certify(again)


def summary(state):
    text = (
        f"Homes {state['homes']:,}, California {state['california']:,}, "
        f"largest state {state['largest']:02d} with {state['maximum']:,} (limit {MOST:,})."
    )
    if ROOMY < state["california"] <= MOST:
        text += f" NOTE over {ROOMY:,} in California, with little room left."
    return text


def command_line(*args):
    return shlex.join(["python3", "-I", str(SCRIPT), *args])


def next_step(command):
    return "Run now " + command_line(command)


def reason(error, step):
    if isinstance(error, StopError):
        return str(error)
    return f"{step} failed ({type(error).__name__})"


STARTED = "Certification was started before, wait for our reply"
USED = "The extra attempt was used"


def finish(code, message, error=None):
    if code == 75:
        print(f"WAIT: Another start is running, try later with {message}")
    elif isinstance(error, RestartBuildError):
        print(
            f"STOP: {message}. Please send us {REPORT}. To resume, run "
            + command_line("build")
        )
    elif isinstance(error, StartedError):
        print(
            f"STOP: {message}. Please send us {REPORT}. Before that, run "
            + command_line("stop")
        )
    elif isinstance(error, HelperError):
        print(
            f"STOP: {message}. Please do what the line above says. "
            f"If that doesn't help, send us {REPORT}"
        )
    elif code:
        print(f"STOP: {message}, start nothing and send us {REPORT}")
    else:
        print(f"DONE: {message}")
    return code


def main(args):
    if args == ["_count"]:
        try:
            state = read(MEMORY)
            return count(Path(state["root"]).resolve(), state)
        except Exception as error:
            print(json.dumps({"failure": reason(error, "Home count")}))
            return 2
    command = args[0] if args else ""
    again = args == ["certify", "--again-after-we-wrote"]
    if not again and (
        len(args) != 1 or command not in ("check", "build", "certify", "pack", "stop")
    ):
        return finish(1, "Unknown command")
    with SCRIPT.open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner = True
        except BlockingIOError:
            if command not in ("stop", "pack"):
                return finish(75, command_line(*args))
            owner = False
        state = read(MEMORY) if MEMORY.exists() else {}
        if command == "check" and state.get("started"):
            idle(Path(state["root"]))
            if state.get("certified"):
                return finish(0, next_step("pack"))
            if state.get("attempts", 0) > 1:
                return finish(1, USED)
            if state.get("attempts"):
                return finish(1, STARTED, StartedError())
            if state.get("go"):
                return finish(0, next_step("certify"))
            if state.get("resume"):
                return finish(1, "Build unfinished", RestartBuildError())
            if not state.get("finished"):
                return finish(1, "The build stopped with an error")
            return finish(1, "The build has no passing count")
        run = Run(state, command, owner)
        error, before = None, state.get("resume", True)
        try:
            message = run.execute(command, again)
            code = 0
        except BusyError:
            code, message = 75, command_line(*args)
        except (Exception, KeyboardInterrupt) as caught:
            error = caught
            if command == "build" and isinstance(caught, KeyboardInterrupt):
                error = RestartBuildError("Build interrupted")
            code, message = 1, reason(error, run.step)
        if command == "build":
            # A later check repeats the advice of the last start that ran.
            restart = isinstance(error, RestartBuildError)
            state["resume"] = before if code == 75 else restart
        run.event.update(end=time.time(), exit=code, result=message)
        if owner:
            run.save()
        return finish(code, message, error)


if __name__ == "__main__":
    try:
        status = main(sys.argv[1:])
    except BusyError:
        status = finish(75, command_line("check"))
    except (Exception, KeyboardInterrupt) as exc:
        status = finish(1, reason(exc, "Local files"))
    sys.exit(status)
