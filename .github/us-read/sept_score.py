"""Score September's public US file on January's code, one chunk of targets at a time.

    sept_score.py prepare --h5 FILE --feed FILE --work DIR --out DIR [--households 300 --batch 150]
    sept_score.py score --work DIR --out DIR --chunk N|all

Run it in a microcosm checkout with PYTHONPATH=tools. The scoring is
tools/score_us_release_head_to_head.py's own: `prepare` calls its functions in
the order score_loaded_artifact does, and `score` runs its slice worker on its
worker pool with certification's settings. The scorer stops at the first bad
slice and names 20 targets. This driver goes on to the other slices, writes
down what the scorer returned or refused, and counts every target once.

It prints and keeps counts, target names, times and memory. No totals.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pickle
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import score_us_release_head_to_head as s

from microcosm.build.worker_pool import (
    WorkerPool,
    WorkerPoolError,
    WorkerPoolSettings,
    WorkerPoolUnitError,
)
from microcosm.calibrate import TargetRegistry

# The inputs the trial is about. tally.py holds the same values.
WANT = {
    "commit": "5668cd79f13a36fd04cdb61a79d32ceec6ccde13",
    "engine": "2.247.2",
    "core": "3.49.44",
    "h5_sha256": "6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84",
    "feed_sha256": "3b10aa4571220e634cd3b11f5096094eb8cd6a06775ed71c89525ce44b4b433e",
}
# Certification's options: _head_to_head_command and _comparison_worker_options
# in tools/build_us_fiscal_refresh_release.py, on a Route A build's settings.
OPTIONS = {"age_targets": True, "allow_unaged_dollar_targets": False}
SOI_POPULATION = "filers"
SLICE_HOUSEHOLDS = 2_000
SLICES_PER_WORKER = 2
WORKER_CAP = 6 * 1024**3
# Not certification's: this machine has 16 GB. The pool waits with new work
# while a worker of this size would not fit.
WORKERS = 2
WORKER_PLAN = 5 * 1024**3
# Slices lost to a dead worker before the job stops trying.
MAX_LOST = 3

ARTIFACT = "incumbent"
LABELS = ("scored", "nan_or_infinite", "skipped", "refused", "no_answer")


def say(text):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {text}", flush=True)


def digest(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(payload, allow_nan=False, indent=1))
    os.replace(part, path)


# --- prepare: the feed, the target list, the file, the household slices


def pinned_surface(registry):
    """The list as the repository's test pins it: the build's stand-in row for
    Rhode Island added (test_pinned_feed_national_surfaces_are_unchanged)."""
    with_stand_in, _ = s.release.apply_us_medicaid_enrollment_substitutions(registry)
    kept, _ = s.release._select_target_surface(with_stand_in.specs, "full")
    return len(kept), TargetRegistry(list(kept), country="us").version


def prepare(args):
    crosswalk = s.release.default_congressional_district_vintage_crosswalk_path()
    yardstick = s.compile_yardstick(
        ledger_facts=args.feed,
        congressional_district_vintage_crosswalk=crosswalk,
        **OPTIONS,
    )
    specs = tuple(yardstick.registry.specs)
    names = [spec.to_target().row_name for spec in specs]
    ranges = s._spec_chunk_ranges(specs)
    pin = pinned_surface(yardstick.registry)
    say(f"targets: {len(specs):,} in {len(ranges)} chunks; with the stand-in row {pin}")
    say(f"chunk sizes: {[stop - start for start, stop in ranges]}")

    artifact = s.load_artifact(args.h5)
    identity = {
        "commit": yardstick.identity["environment"]["microcosm_commit"],
        "engine": yardstick.identity["environment"]["policyengine_us_version"],
        "core": version("policyengine-core"),
        "h5_sha256": artifact.identity["sha256"],
        "feed_sha256": yardstick.identity["ledger_facts"]["sha256"],
        "crosswalk_sha256": yardstick.identity[
            "congressional_district_vintage_crosswalk"
        ]["sha256"],
        **OPTIONS,
        "soi_population": SOI_POPULATION,
        "targets": len(specs),
        "registry_version": yardstick.registry.version,
        "names_sha256": digest(names),
        "chunks": len(ranges),
    }
    wrong = {key: identity[key] for key in WANT if identity[key] != WANT[key]}
    if wrong:
        raise SystemExit(f"Not the trial's inputs: {wrong}")

    # score_loaded_artifact's own steps before the chunks, on the whole file.
    district = s._validate_cd_provenance(artifact, yardstick)
    battery = s._terminal_battery_payload(artifact)
    frame, repair = s.release._with_base_population_mass_repair(artifact.frame)
    gates = {
        "population": s.release._base_population_scale_gate(frame, mass_repair=repair),
        "health": s.release._health_input_signal_gate(frame),
    }
    say(
        f"district check: {district['mode']}; battery: {battery['status']}; "
        f"recorded gates: { {name: gate.passed for name, gate in gates.items()} }"
    )
    del artifact
    whole = frame.n("household")
    if args.households:
        step = whole // args.households
        positions = np.arange(0, whole, step)[: args.households]
        frame = s.select_households_by_position(frame, positions)

    # _score_chunks_parallel's steps: check, cut and write the slices.
    s.assert_group_entities_nest_in_households(frame)
    s.assert_medicaid_claiming_tax_units_local(
        frame, work=s.release.TARGET_MATERIALIZATION_PASS
    )
    sizes = [
        len(positions)
        for positions in s.household_position_batches(frame.n("household"), args.batch)
    ]
    folder = args.work / "slices"
    folder.mkdir(parents=True)
    files = s.HouseholdBatchFiles(
        folder,
        s._household_slices(frame, args.batch),
        label=s._SLICE_FILE_LABEL,
        writer=s._SLICE_FILE_WRITER,
    ).files
    say(
        f"households: {sum(sizes):,} of {whole:,} in {len(sizes)} slices, "
        f"{sum(Path(path).stat().st_size for path, _ in files) / 1e9:.2f} GB"
    )
    plan = {
        "specs": specs,
        "loss_weights": np.asarray(yardstick.loss_weights, dtype=np.float64),
        "names": names,
        "ranges": ranges,
        "files": files,
        "sizes": sizes,
        "batch": args.batch,
        "identity": identity,
        "sample": bool(args.households),
    }
    (args.work / "plan.pickle").write_bytes(pickle.dumps(plan))
    write_json(
        args.out / "registry.json",
        {
            "identity": identity,
            "pinned_surface": pin,
            "names": names,
            "ranges": ranges,
            "households": sum(sizes),
            "slices": len(sizes),
            "sample": plan["sample"],
            "python": platform.python_version(),
        },
    )


# --- the worker: the scorer's own slice worker, watched

SEEN = {}


@dataclasses.dataclass(frozen=True)
class SliceAnswer:
    """What the scorer did with one slice of one chunk."""

    seconds: float
    peak_bytes: int
    scored: object = None  # the scorer's ScoredSlice, when it accepted the slice
    problem: str = ""  # what it said, when it refused
    bad: dict = dataclasses.field(default_factory=dict)  # name: (NaN, infinite)
    skipped: tuple = ()  # (name, reason) of every target it skipped
    dropped: tuple = ()  # names it could not compile at all
    finite: tuple = ()  # names it scored although it refused the slice


def bad_values(targets, rows):
    """The households with a NaN and an infinite value, for each target whose
    stored row has any. `rows` holds one sparse row a measure."""
    if rows is None or bool(np.isfinite(rows.matrix.data).all()):
        return {}
    found = {}
    for target in targets:
        row = rows.row_for(target)
        if row is None:
            continue
        values = rows.matrix.data[rows.matrix.indptr[row] : rows.matrix.indptr[row + 1]]
        nan, infinite = int(np.isnan(values).sum()), int(np.isinf(values).sum())
        if nan or infinite:
            found[target.row_name] = (nan, infinite)
    return found


def watch_the_scorer():
    """Write down what two of the scorer's steps see. Both still run as they are."""
    score_targets, assert_nothing_dropped = s.score_targets, s._assert_nothing_dropped

    def watched_score_targets(frame, targets, *, target_rows=None, **options):
        # Before the call: it raises when every target of the chunk is bad.
        SEEN["bad"] = bad_values(targets, target_rows)
        result = score_targets(frame, targets, target_rows=target_rows, **options)
        SEEN["skipped"] = tuple(
            (item.target.row_name, str(item.reason)) for item in result.skipped
        )
        if result.skipped:
            SEEN["finite"] = tuple(
                row.name
                for row in result.diagnostics
                if math.isfinite(row.final_estimate)
            )
        return result

    def watched_nothing_dropped(*, artifact_name, compilation):
        SEEN["dropped"] = tuple(compilation.get("dropped_target_names") or ())
        assert_nothing_dropped(artifact_name=artifact_name, compilation=compilation)

    s.score_targets = watched_score_targets
    s._assert_nothing_dropped = watched_nothing_dropped


def start_worker(*initargs):
    watch_the_scorer()
    return s._initialize_slice_worker(*initargs)


def score_slice(state, task):
    """One slice through the scorer's worker. A refusal is an answer; only
    memory trouble is raised, so that the pool tries the slice again."""
    started = time.monotonic()
    SEEN.clear()
    scored, problem = None, ""
    try:
        scored = s._score_slice_worker(state, task)
    except Exception as error:
        cause = error.__cause__ or error
        if isinstance(cause, MemoryError):
            raise MemoryError(str(error)) from error
        problem = f"{type(cause).__name__}: {cause}"
    start, stop = state.chunk_ranges[task[0]]
    dropped = set(SEEN.get("dropped", ()))
    return SliceAnswer(
        seconds=time.monotonic() - started,
        peak_bytes=s._peak_rss_bytes(),
        scored=scored,
        problem=problem,
        bad=SEEN.get("bad", {}),
        skipped=SEEN.get("skipped", ()),
        dropped=tuple(
            spec.to_target().row_name
            for spec in state.specs[start:stop]
            if spec.name in dropped
        )
        if dropped
        else (),
        finite=SEEN.get("finite", ()),
    )


# --- the parent: hand out the slices, count every target


def answers(plan, tasks, notes, *, initializer=start_worker, workers=WORKERS):
    """Yield (task, SliceAnswer or None, why there is none), in task order.

    A slice whose worker dies twice stops a pool, so a new pool takes the rest.
    """
    left = list(tasks)
    lost = 0
    while left:
        done = 0
        try:
            with WorkerPool(
                WorkerPoolSettings(
                    workers=min(workers, len(left)),
                    memory_cap_bytes=WORKER_CAP,
                    max_units_per_worker=SLICES_PER_WORKER,
                    planned_worker_peak_bytes=WORKER_PLAN,
                    worker_environment=s.us_engine_abi_lock_check_environment() or None,
                ),
                initializer=initializer,
                initargs=(
                    tuple(plan["files"]),
                    plan["specs"],
                    plan["loss_weights"],
                    ARTIFACT,
                    plan["ranges"],
                    plan["batch"],
                    SOI_POPULATION,
                ),
                unit_function=score_slice,
                describe_unit=lambda _, task: (
                    f"chunk {task[0] + 1} slice {task[1] + 1}"
                ),
            ) as pool:
                try:
                    for answer in pool.map(left):
                        yield left[done], answer, ""
                        done += 1
                finally:
                    report = pool.report()
                    notes["peak"] = max(
                        notes.get("peak", 0), report.peak_worker_memory_bytes or 0
                    )
                    notes.setdefault("retries", []).extend(
                        f"{attempt.label}: {attempt.cause}"
                        for attempt in report.failed_attempts
                    )
            return
        except WorkerPoolUnitError as error:
            lost += 1
            yield left[error.unit_index], None, "; ".join(error.causes)
            left = [
                task
                for index, task in enumerate(left)
                if index >= done and index != error.unit_index
            ]
            why = f"not tried: {lost} slices were lost before it"
            if lost < MAX_LOST:
                continue
        except WorkerPoolError as error:
            left, why = left[done:], f"the pool failed: {error}"
        for task in left:
            yield task, None, why
        return


class ChunkCount:
    """Every target of one chunk, counted over all the slices."""

    def __init__(self, plan, index):
        self.plan, self.index = plan, index
        self.start, self.stop = plan["ranges"][index]
        self.names = plan["names"][self.start : self.stop]
        self.finite = dict.fromkeys(self.names, 0)
        self.bad, self.skipped, self.refused = {}, {}, set()
        self.accepted, self.problems, self.seconds = [], [], []
        self.households = self.answered = 0
        self.label = f"chunk {index + 1}/{len(plan['ranges'])}"

    def add(self, slice_index, answer, why):
        if answer is None:
            self.problems.append({"slice": slice_index + 1, "text": f"no answer: {why}"})
            return
        self.answered += 1
        self.households += self.plan["sizes"][slice_index]
        self.seconds.append(round(answer.seconds))
        if answer.scored is not None:
            self.accepted.append(answer.scored)
            for name in answer.scored.diagnostic_names:
                self.finite[name] += 1
            return
        self.problems.append({"slice": slice_index + 1, "text": answer.problem[:2000]})
        for name, (nan, infinite) in answer.bad.items():
            self.count_bad(name, slice_index, nan, infinite)
        for name, reason in answer.skipped:
            if name not in answer.bad and "non-finite" in reason:
                self.count_bad(name, slice_index, 0, 0)  # kind not split
            elif name not in answer.bad:
                self.skipped.setdefault(name, reason)
        for name in answer.dropped:
            self.skipped.setdefault(name, "the engine lacks a column it needs")
        if answer.skipped:
            # The refusal is about the skipped targets alone. The others have
            # a finite value here.
            for name in answer.finite:
                self.finite[name] += 1
        else:
            self.refused.update(self.names)

    def count_bad(self, name, slice_index, nan, infinite):
        entry = self.bad.setdefault(name, {"nan": 0, "infinite": 0, "slices": []})
        entry["nan"] += nan
        entry["infinite"] += infinite
        entry["slices"].append(slice_index + 1)

    def finish(self):
        """The scorer's steps after a chunk's slices: join them, check that no
        target went missing, and work out each target's error and loss."""
        plan, slices = self.plan, len(self.plan["sizes"])
        if len(self.accepted) != slices:
            return
        try:
            chunk = s._reduce_scored_slices(
                iter(self.accepted),
                slice_count=slices,
                artifact_name=ARTIFACT,
                chunk_label=self.label,
                maximum_microsim_batch_size=plan["batch"],
            )
            s._assert_nothing_dropped(
                artifact_name=f"{ARTIFACT} {self.label}", compilation=chunk.compilation
            )
            if list(chunk.diagnostic_names) != self.names:
                raise RuntimeError("the chunk's rows are not the list's rows")
            rows, _ = s._fiscal_rows_and_aggregate(
                yardstick=SimpleNamespace(
                    registry=SimpleNamespace(specs=plan["specs"][self.start : self.stop]),
                    loss_weights=plan["loss_weights"][self.start : self.stop],
                ),
                estimates=chunk.estimates,
                targets=chunk.targets,
                scales=chunk.scales,
            )
            json.dumps(rows, allow_nan=False)  # as write_scorecard does
        except Exception as error:
            self.problems.append(
                {"slice": 0, "text": f"after the slices: {type(error).__name__}: {error}"}
            )
            self.refused.update(self.names)

    def by_label(self):
        slices = len(self.plan["sizes"])
        found = {label: [] for label in LABELS}
        for name in self.names:
            if name in self.bad:
                label = "nan_or_infinite"
            elif name in self.skipped:
                label = "skipped"
            elif name in self.refused:
                label = "refused"
            elif self.finite[name] == slices:
                label = "scored"
            else:
                label = "no_answer"
            found[label].append(name)
        return found

    def record(self, notes):
        return {
            "identity": self.plan["identity"],
            "sample": self.plan["sample"],
            "chunk": self.index + 1,
            "start": self.start,
            "stop": self.stop,
            "slices": len(self.plan["sizes"]),
            "slices_answered": self.answered,
            "households_answered": self.households,
            "names": self.by_label(),
            "bad": self.bad,
            "skipped_why": self.skipped,
            "problems": self.problems,
            "slice_seconds": self.seconds,
            "peak_worker_gib": round(notes.get("peak", 0) / 1024**3, 2),
            "retries": notes.get("retries", []),
            "python": platform.python_version(),
        }


def score(args, *, initializer=start_worker):
    plan = pickle.loads((args.work / "plan.pickle").read_bytes())
    total = len(plan["ranges"])
    if args.chunk == "all":
        chunks = range(total)
    else:
        chunks = [int(args.chunk) - 1]
        if not 0 <= chunks[0] < total:
            raise SystemExit(f"There is no chunk {args.chunk}; the plan has {total}.")
    slices = len(plan["sizes"])
    tasks = [(chunk, index) for chunk in chunks for index in range(slices)]
    counts = {chunk: ChunkCount(plan, chunk) for chunk in chunks}
    notes = {}

    def keep(count):
        write_json(args.out / f"chunk-{count.index + 1:02d}.json", count.record(notes))

    for count in counts.values():
        keep(count)  # a job cut off before its first slice still says so
    seen = dict.fromkeys(chunks, 0)
    for (chunk, index), answer, why in answers(
        plan, tasks, notes, initializer=initializer
    ):
        count = counts[chunk]
        count.add(index, answer, why)
        if answer is None:
            say(f"{count.label} slice {index + 1}/{slices}: NO ANSWER: {why[:600]}")
        else:
            say(
                f"{count.label} slice {index + 1}/{slices}: "
                f"{'accepted' if answer.scored is not None else 'REFUSED'}, "
                f"{len(count.names):,} targets, {answer.seconds:.0f} s, "
                f"worker peak {answer.peak_bytes / 1024**3:.2f} GiB"
            )
        seen[chunk] += 1
        if seen[chunk] == slices:
            count.finish()
        keep(count)
    return conclude(plan, counts, notes)


def conclude(plan, counts, notes):
    """Print the counts and the names; the exit code for this job."""
    sums = dict.fromkeys(LABELS, 0)
    for count in counts.values():
        found = count.by_label()
        for label in LABELS:
            sums[label] += len(found[label])
        say(
            f"{count.label}: "
            + ", ".join(f"{label} {len(found[label]):,}" for label in LABELS)
        )
        for name in found["nan_or_infinite"]:
            entry = count.bad[name]
            print(
                f"  NAN OR INFINITE {name}: {entry['nan']} NaN, {entry['infinite']} "
                f"infinite, slices {entry['slices']}"
            )
        for name in found["skipped"]:
            print(f"  SKIPPED {name}: {count.skipped[name]}")
        for label in ("refused", "no_answer"):
            for name in found[label][:20]:
                print(f"  {label.upper()} {name}")
            if len(found[label]) > 20:
                print(f"  ... {len(found[label]):,} in all; the kept file names them")
        for problem in count.problems:
            print(f"  slice {problem['slice']}: {problem['text']}")
    for retry in notes.get("retries", []):
        print(f"  tried again: {retry}")
    print(
        f"TOTAL {sum(sums.values()):,} targets: "
        + ", ".join(f"{label} {number:,}" for label, number in sums.items())
        + f"; largest worker {notes.get('peak', 0) / 1024**3:.2f} GiB",
        flush=True,
    )
    unfinished = sums["refused"] + sums["no_answer"]
    if sums["nan_or_infinite"] or sums["skipped"]:
        print(
            f"::warning title=Targets without a value::{sums['nan_or_infinite']} NaN or "
            f"infinite, {sums['skipped']} skipped. The log names them."
        )
    if plan["sample"]:
        # The quick job asks whether the driver works, not whether values are fine.
        return 1 if unfinished else 0
    return 0 if sums["scored"] == sum(sums.values()) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    first = steps.add_parser("prepare")
    first.add_argument("--h5", type=Path, required=True)
    first.add_argument("--feed", type=Path, required=True)
    first.add_argument("--households", type=int, default=0, help="0: all of them")
    first.add_argument("--batch", type=int, default=SLICE_HOUSEHOLDS)
    second = steps.add_parser("score")
    second.add_argument("--chunk", required=True, help="a number from 1, or all")
    for step in (first, second):
        step.add_argument("--work", type=Path, required=True)
        step.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.step == "prepare":
        prepare(args)
        return 0
    return score(args)


if __name__ == "__main__":
    # Under its own name, so that workers find the same functions and classes.
    import sept_score

    sys.exit(sept_score.main())
