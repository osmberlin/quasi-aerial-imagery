#!/usr/bin/env python3
"""Run the section chain (section_step.sh) for many sections, some steps side by side, without exhausting the machine.

    nohup caffeinate -i python supervise.py CONFIG S002 S001 ... >> <DS>/sections/supervise.log 2>&1 &

Sections run in the given order; the steps of one section run one after the other. Two steps of different sections may
run together when all of this holds:
  - at most one of them uses the slow source disk (ingest, archive), one the GPU (labels, signs), one all CPU cores
    (poses, ground, align),
  - at most --lanes steps in total (default 2: one heavy step plus one disk step; 3 also pairs a CPU step with a GPU step),
  - enough memory and disk are free at the start (needs per step in STEPS, plus a reserve).
While steps run, memory and disk are checked every few seconds; when they get short, the youngest step ends (every step
can continue later; archive never ends for want of disk, it frees some). Each step also has its own watchdog (common/guarded_run.sh).

Load: from --night (22:00-04:45) steps start with full load, else with day load (fewer threads, low priority); a step keeps
the load it started with. Files in <DS>/sections/ steer the run:
  STOP         start nothing new, end when the running steps are finished
  STOP_NOW     end the running steps now (they can continue later)
  DAY          day load at any hour (the owner works on the machine)
Failures: a step that fails is tried again after --wait minutes, then after twice as long and so on; the --tries-th failure
of a step sets the section aside, the others go on (signs: marked signs.skip, the section goes on). A stop by the watchdog
(code 99) counts only after --watchdog-stops of them. Every such case, low disk and the end of the run go to ALERT.txt. No failure is retried silently.
State for a glance: <DS>/sections/state.json. Only one supervisor per dataset can run (lock file).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
# step: (uses, memory it needs in MB, disk it needs in GB besides the reserve)
STEPS = {
    "ingest": ({"disk"}, 2500, None),  # disk need: photos of the section
    "poses": ({"cpu"}, 3500, 2),
    "labels": ({"gpu"}, 2500, 1),
    "ground": ({"cpu"}, 3500, 2.5),  # 2.0 GB measured for 1842 photos
    "align": ({"cpu"}, 3000, 1),
    "signs": ({"gpu"}, 2500, 1),
    "archive": ({"disk"}, 500, 0),
}
ORDER = list(STEPS)
SKIPPABLE = {"signs"}  # nothing later needs it; can be caught up from the archive


def available_mb() -> float:
    """Free, inactive, speculative and purgeable memory (macOS), as in guarded_run.sh."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    return sum(int(n) for n in re.findall(r"Pages (?:free|inactive|speculative|purgeable):\s+(\d+)", out)) * page / 1e6


def in_window(now: str, window: str) -> bool:
    """HH:MM inside FROM-TO; the window may cross midnight."""
    a, b = window.split("-")
    return a <= now < b if a <= b else now >= a or now < b


def next_step(folder: Path) -> str | None:
    """First step without a marker; <step>.skip marks a step that failed but must not hold up the rest."""
    return next((s for s in ORDER if not (folder / f"{s}.done").exists() and not (folder / f"{s}.skip").exists()), None)


def old_chain() -> list[str]:
    """Processes of the first chain (outside the repository), which knows nothing of our lock."""
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    return [l.strip()[:120] for l in out.splitlines() if re.search(r"zsh\S* \S*/(loerrach_chain|run_all)\.sh", l)]


def choose(sections, folder_of, running, set_aside, lanes, avail_mb, free_gb, need_gb, reserve_mb, reserve_gb, waiting=()):
    """The next (section, step) that may start now, or None. Earlier sections first, archive before all; pure, for the tests."""
    free_gb -= sum(need_gb(s) if STEPS[step][2] is None else STEPS[step][2] for s, step in running.items())  # still to be written
    sections = sorted(sections, key=lambda s: next_step(folder_of(s)) != "archive")
    if len(running) >= lanes:
        return None
    used = set().union(*(STEPS[s][0] for s in running.values())) if running else set()
    for sec in sections:
        if sec in running or sec in set_aside or sec in waiting:
            continue
        step = next_step(folder_of(sec))
        if step is None:
            continue
        uses, mem, disk = STEPS[step]
        if uses & used:
            continue
        # one heavy step plus one disk step with two lanes; a CPU step next to a GPU step needs a third lane
        if lanes < 3 and "disk" not in uses and used - {"disk"}:
            continue
        if step == "ingest" and (folder_of(sec) / "ingest").exists() is False:
            # do not fetch far ahead: at most one section waits with its photos on the internal disk
            ahead = [s for s in sections if s not in set_aside and s != sec and (folder_of(s) / "ingest.done").exists()
                     and not (folder_of(s) / "poses.done").exists() and s not in running]
            if ahead:
                continue
        if avail_mb < mem + reserve_mb:
            continue
        if step != "archive" and free_gb < (need_gb(sec) if disk is None else disk) + reserve_gb:
            continue
        return sec, step
    return None


class Run:
    def __init__(self, proc, sec, step, log):
        self.proc, self.sec, self.step, self.log, self.start, self.ended_by_us = proc, sec, step, log, time.time(), False

    def end(self) -> None:
        """Ask the whole process group to stop, then make sure of it."""
        self.ended_by_us = True
        for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
            try:
                os.killpg(self.proc.pid, sig)
            except (ProcessLookupError, PermissionError):  # macOS: PermissionError when only ended processes are left
                break
            try:
                self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("sections", nargs="+")
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--night", default="22:00-04:45")
    ap.add_argument("--threads", type=int, nargs=2, default=(8, 3), metavar=("NIGHT", "DAY"))
    ap.add_argument("--jobs", type=int, nargs=2, default=(3, 1), metavar=("NIGHT", "DAY"))
    ap.add_argument("--reserve-mb", type=int, default=3500, help="memory that stays available when a step starts")
    ap.add_argument("--low-mb", type=int, default=2800, help="below this for 3 checks in a row the youngest of several steps ends")
    ap.add_argument("--reserve-gb", type=float, default=12, help="disk that stays free when a step starts")
    ap.add_argument("--low-gb", type=float, default=10, help="below this the youngest step ends")
    ap.add_argument("--mb-per-photo", type=float, default=5.5)
    ap.add_argument("--wait", type=float, default=5, help="minutes before a failed step is tried again, doubled each time")
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--watchdog-stops", type=int, default=8)
    ap.add_argument("--steps", nargs="+", choices=ORDER, help="stop a section after these steps (e.g. for a test)")
    args = ap.parse_args()

    ds = Path(subprocess.run(["zsh", "-c", 'source "$1" && print -r -- $DS', "-", str(args.config)],
                             capture_output=True, text=True, check=True).stdout.strip())
    table = Path(subprocess.run(["zsh", "-c", 'source "$1" && print -r -- $TABLE', "-", str(args.config)],
                                capture_output=True, text=True, check=True).stdout.strip())
    single = subprocess.run(["zsh", "-c", 'source "$1" && print -r -- ${VIDEO:+VIDEO} ${SKIP_STEPS:+SKIP_STEPS}', "-", str(args.config)],
                            capture_output=True, text=True, check=True).stdout.split()
    if single:
        sys.exit(f"{' and '.join(single)} in the config: only section_step.sh knows this, call it step by step")
    root = ds / "sections"
    if old_chain():
        sys.exit(f"the old chain is running: {old_chain()}")
    lock = open(root / "supervise.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("another supervisor is running for this dataset")
    os.set_inheritable(lock.fileno(), False)
    lock.truncate(0); lock.write(f"{os.getpid()}\n"); lock.flush()

    photos: dict[str, int] = {}
    with open(table) as f:
        import csv
        for r in csv.DictReader(f):
            photos[r["section_id"]] = photos.get(r["section_id"], 0) + 1
    unknown = [s for s in args.sections if s not in photos]
    if unknown:
        sys.exit(f"not in {table.name}: {' '.join(unknown)}")
    folder_of = lambda s: root / s
    need_gb = lambda s: photos[s] * args.mb_per_photo / 1000

    def say(msg: str) -> None:
        print(f"{datetime.now():%F %T} {msg}", flush=True)

    alerted: dict[str, float] = {}

    def alert(msg: str, key: str | None = None) -> None:
        """One line to ALERT.txt; the same key at most once per hour."""
        if key and time.time() - alerted.get(key, 0) < 3600:
            return
        alerted[key or msg] = time.time()
        say(f"ALERT {msg}")
        with open(root / "ALERT.txt", "a") as f:
            f.write(f"{datetime.now():%F %T} {msg}\n")

    runs: list[Run] = []
    failures: dict[tuple, int] = {}
    retry_at: dict[str, float] = {}
    set_aside: dict[str, str] = {}
    low = 0
    idle_since = None
    stopping = False

    def on_signal(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def loop() -> int:
        nonlocal low, idle_since, stopping
        say(f"start: {len(args.sections)} sections, lanes {args.lanes}")
        while True:
            now = f"{datetime.now():%H:%M}"
            night = in_window(now, args.night) and not (root / "DAY").exists()
            avail, free = available_mb(), shutil.disk_usage(ds).free / 1e9

            for r in list(runs):
                rc = r.proc.poll()
                if rc is None:
                    continue
                runs.remove(r)
                took = (time.time() - r.start) / 60
                if rc == 0 and (folder_of(r.sec) / f"{r.step}.done").exists():
                    say(f"{r.sec} {r.step} done in {took:.1f} min")
                    failures.pop((r.sec, r.step), None)
                    continue
                if r.ended_by_us:
                    say(f"{r.sec} {r.step} ended by the supervisor after {took:.1f} min, continues later")
                    retry_at[r.sec] = time.time() + args.wait * 60
                    continue
                n = failures[(r.sec, r.step)] = failures.get((r.sec, r.step), 0) + 1
                limit_n = args.watchdog_stops if rc == 99 else args.tries
                pause = min(args.wait * 2 ** (n - 1), 40)
                if rc == 75:
                    failures[(r.sec, r.step)] = n - 1
                    alert(f"{r.sec} {r.step}: another process works on this section, next look in {args.wait:g} min", f"lock-{r.sec}")
                    retry_at[r.sec] = time.time() + args.wait * 60
                elif rc == 78:
                    alert(f"{r.sec} {r.step}: a tool or path is missing, see {r.log}; nothing new starts")
                    stopping = True
                elif n >= limit_n and r.step in SKIPPABLE:
                    (folder_of(r.sec) / f"{r.step}.skip").write_text(f"failed {n} times, rc {rc}, see {r.log}\n")
                    alert(f"{r.sec}: {r.step} failed {n} times (rc {rc}), the section goes on without it, see {r.log}")
                elif n >= limit_n:
                    set_aside[r.sec] = r.step
                    alert(f"{r.sec} set aside: {r.step} failed {n} times (rc {rc}), see {r.log}")
                else:
                    alert(f"{r.sec} {r.step} failed (rc {rc}) after {took:.1f} min, failure {n} of {limit_n}, next try in {pause:g} min, see {r.log}")
                    retry_at[r.sec] = time.time() + pause * 60

            low = low + 1 if avail < args.low_mb else 0
            short = free < args.low_gb and any(r.step != "archive" for r in runs)
            if runs and ((root / "STOP_NOW").exists() or (low >= 3 and len(runs) > 1) or short):
                victim = max((r for r in runs if not short or r.step != "archive"), key=lambda r: r.start)
                why = "STOP_NOW" if (root / "STOP_NOW").exists() else f"{avail:.0f} MB memory, {free:.1f} GB disk left"
                say(f"end {victim.sec} {victim.step}: {why}")
                if short:
                    alert(f"disk short: {free:.1f} GB free, {victim.sec} {victim.step} ended", "disk")
                victim.end()
                low = 0
                continue

            halt = stopping or (root / "STOP").exists() or (root / "STOP_NOW").exists()
            if halt and not runs:
                alert("run stopped on request (STOP or STOP_NOW file, signal, or a missing tool)")
                return 0
            started = False
            if not halt:
                waiting = {s for s, t in retry_at.items() if t > time.time()}
                limit = [s for s in args.sections if args.steps is None or next_step(folder_of(s)) in args.steps]
                pick = choose(limit, folder_of, {r.sec: r.step for r in runs}, set_aside, args.lanes, avail, free, need_gb,
                              args.reserve_mb, args.reserve_gb, waiting)
                if pick:
                    sec, step = pick
                    folder_of(sec).mkdir(exist_ok=True)
                    log = folder_of(sec) / f"{step}.log"
                    k = 0 if night else 1
                    env = os.environ | {"THREADS": str(args.threads[k]), "JOBS": str(args.jobs[k]), "NICE": "0" if night else "10"}
                    with open(log, "a") as f:
                        proc = subprocess.Popen([str(HERE / "section_step.sh"), str(args.config), sec, step], stdout=f, stderr=f,
                                                stdin=subprocess.DEVNULL, env=env, start_new_session=True)
                    runs.append(Run(proc, sec, step, log))
                    say(f"{sec} {step} start ({'night' if night else 'day'} load, {avail:.0f} MB, {free:.1f} GB free)")
                    started = True
                elif not runs and not waiting:
                    left = [s for s in limit if s not in set_aside and next_step(folder_of(s))]
                    if not left:
                        alert(f"run finished: {sum(next_step(folder_of(s)) is None for s in args.sections)} of {len(args.sections)} sections complete"
                              + (f", set aside: {set_aside}" if set_aside else ""))
                        return 0 if not set_aside else 1
                    idle_since = idle_since or time.time()
                    if time.time() - idle_since > 600:
                        alert(f"nothing can start for 10 min: {avail:.0f} MB memory and {free:.1f} GB disk free, next {left[0]} {next_step(folder_of(left[0]))}", "idle")
                if runs:
                    idle_since = None
            state = {"time": f"{datetime.now():%F %T}", "pid": os.getpid(), "load": "night" if night else "day",
                     "available_mb": round(avail), "free_gb": round(free, 1),
                     "running": [{"section": r.sec, "step": r.step, "minutes": round((time.time() - r.start) / 60, 1)} for r in runs],
                     "complete": [s for s in args.sections if next_step(folder_of(s)) is None], "set_aside": set_aside}
            tmp = root / ".state.json.tmp"
            tmp.write_text(json.dumps(state, indent=1)); tmp.replace(root / "state.json")
            time.sleep(2 if started else 5)


    try:
        return loop()
    except BaseException as e:
        try:
            alert(f"supervisor crashed: {e!r}; its steps were ended")
        except OSError:
            pass  # disk full: ending the steps matters more
        raise
    finally:
        for r in runs:
            r.end()


if __name__ == "__main__":
    raise SystemExit(main())
