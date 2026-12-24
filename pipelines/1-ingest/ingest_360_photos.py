#!/usr/bin/env python3
"""Ingest GoPro MAX 2 360 photos (.36P) into a frames/ folder that pipelines/run_scene.sh accepts.

A .36P file is a plain JPEG that is already equirectangular (MAX 2: 7680x3840), with GPS and
DateTimeOriginal in the EXIF. So nothing is stitched. For each photo this tool makes
OUT_DIR/frames/<name>.jpg, which is a symlink to the source (default) or a downscaled copy
(--width). run_scene.sh globs *.jpg. It also writes OUT_DIR/photos.csv and ingest.json with the GPS
spacing between consecutive photos.

A run can be interrupted and started again with the same arguments: each frame is written under a
hidden temporary name and renamed when it is complete, existing frames are skipped.

The source folder is only read. Symlinks break when the card is ejected: use --copy or --width for
frames that must outlive the card.
"""

import argparse
import io
import json
import math
import multiprocessing
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

EARTH_RADIUS_M = 6371000.0
SUFFIXES = (".36p", ".jpg", ".jpeg")
TMP_PREFIX = ".ingest-tmp."
# our temporary files only, including what exiftool leaves behind when it is killed
TMP_PATTERN = re.compile(r"^\.ingest-tmp\..+\.(jpg(_exiftool_tmp)?|csv|json)$")
EXIF_BATCH = 100
MAX_FAILED_SHARE = 0.02
FAILED = "failed: "


def fail(msg):
    print(f"ingest_360_photos: error: {msg}", file=sys.stderr)
    sys.exit(1)


def haversine_m(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(h))


def read_exif(paths):
    """One exiftool call. Returns {path: dict} with numeric GPS and the capture time as text.

    exiftool exits non-zero if one file is unreadable; the records of the others are still there.
    """
    out = subprocess.run(
        ["exiftool", "-json", "-n", "-Model", "-ImageWidth", "-ImageHeight", "-ExifImageWidth",
         "-DateTimeOriginal", "-SubSecTimeOriginal", "-OffsetTimeOriginal", "-GPSLatitude",
         "-GPSLongitude", "-GPSAltitude", "-ProjectionType", "-@", "-"],
        input="".join(f"{p}\n" for p in paths), capture_output=True, text=True)
    if not out.stdout.strip():
        if out.returncode:
            print(out.stderr, file=sys.stderr, end="")
        return {}
    return {os.path.abspath(r["SourceFile"]): r for r in json.loads(out.stdout)}


def capture_seconds(rec):
    """DateTimeOriginal (+ sub-seconds, + offset) to Unix seconds, or None."""
    import calendar
    import datetime as dt
    text = rec.get("DateTimeOriginal")
    if not text:
        return None
    try:
        d = dt.datetime.strptime(text, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    off = rec.get("OffsetTimeOriginal") or "+00:00"
    sign = -1 if off.startswith("-") else 1
    hh, _, mm = off.lstrip("+-").partition(":")
    shift = sign * (int(hh) * 3600 + int(mm or 0) * 60)
    sub = str(rec.get("SubSecTimeOriginal") or "0").strip()
    # GoPro writes 4 digits (5400); read them as a fraction of a second digit by digit
    frac = float("0." + sub) if sub.isdigit() else 0.0
    return calendar.timegm(d.timetuple()) - shift + frac


def downscale(data, dst, width):
    """Decode the JPEG bytes, resize to width x width/2 and write dst with the EXIF bytes copied.

    The EXIF block still holds the original pixel size, see fix_exif_size().
    """
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        exif = im.info.get("exif")
        height = width // 2
        out = im.resize((width, height), Image.LANCZOS)
        kwargs = {"quality": 95, "subsampling": 0}
        if exif:
            kwargs["exif"] = exif
        out.save(dst, "JPEG", **kwargs)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def _exit_with_parent():
    """Worker initialiser: a killed parent must not leave workers behind that still write files."""
    parent = multiprocessing.parent_process()

    def watch():
        parent.join()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def encode_all(tasks, width, jobs, readers):
    """tasks: [(name, src, tmp)]. Yields (name, tmp, error or None) in task order.

    Reader threads load the source bytes, worker processes decode, resize and encode. At most
    2*jobs photos are held in memory.
    """
    if jobs == 1 and readers == 1:
        for name, src, tmp in tasks:
            try:
                downscale(read_bytes(src), tmp, width)
                error = None
            except Exception as e:
                error = str(e) or type(e).__name__
            yield name, tmp, error
        return

    slots = threading.BoundedSemaphore(2 * jobs)
    stop = threading.Event()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=_exit_with_parent) as workers, \
            ThreadPoolExecutor(readers) as threads:
        def load(src, tmp):
            slots.acquire()
            try:
                if stop.is_set():
                    raise RuntimeError("aborted")
                future = workers.submit(downscale, read_bytes(src), tmp, width)
            except BaseException:
                slots.release()
                raise
            future.add_done_callback(lambda _: slots.release())
            return future

        loads = [(name, tmp, threads.submit(load, src, tmp)) for name, src, tmp in tasks]
        try:
            for name, tmp, loaded in loads:
                try:
                    loaded.result().result()
                    error = None
                except BrokenExecutor:
                    raise
                except Exception as e:
                    error = str(e) or type(e).__name__
                yield name, tmp, error
        finally:
            stop.set()
            for _, _, loaded in loads:
                loaded.cancel()


def fix_exif_size(paths, width):
    """Write the new pixel size into the EXIF of all paths with one exiftool call.

    Returns {path: error} for the files that could not be changed.
    """
    def run(files):
        args = ["-q", "-m", "-overwrite_original", f"-ExifImageWidth={width}",
                f"-ExifImageHeight={width // 2}", *files]
        return subprocess.run(["exiftool", "-@", "-"], input="".join(f"{a}\n" for a in args),
                              capture_output=True, text=True)

    if not paths or run(paths).returncode == 0:
        return {}
    errors = {}
    for path in paths:  # find the culprit; writing the same value twice does no harm
        result = run([path])
        if result.returncode:
            errors[path] = result.stderr.strip() or "exiftool failed"
    return errors


def make_frames(todo, frames_dir, args):
    """todo: [(name, src)]. Creates the missing frames. Returns {name: error}."""
    def final(name):
        return os.path.join(frames_dir, os.path.splitext(name)[0] + ".jpg")

    def temp(name):
        return os.path.join(frames_dir, TMP_PREFIX + os.path.splitext(name)[0] + ".jpg")

    errors = {}
    if not args.width:
        for name, src in todo:
            try:
                if args.copy:
                    shutil.copy2(src, temp(name))
                else:
                    os.symlink(src, temp(name))
                os.replace(temp(name), final(name))
            except OSError as e:
                errors[name] = str(e)
        return errors

    batch = []

    def flush():
        bad = fix_exif_size([tmp for _, tmp in batch], args.width)
        for name, tmp in batch:
            if tmp in bad:
                errors[name] = bad[tmp]
                os.remove(tmp)
            else:
                os.replace(tmp, final(name))
        batch.clear()

    tasks = [(name, src, temp(name)) for name, src in todo]
    for name, tmp, error in encode_all(tasks, args.width, args.jobs, args.readers):
        if error:
            errors[name] = error
            if os.path.lexists(tmp):
                os.remove(tmp)
            continue
        batch.append((name, tmp))
        if len(batch) >= EXIF_BATCH:
            flush()
    flush()
    return errors


def existing_frames(rows, src, frames_dir, args):
    """Names of the photos whose frame is already there. Fails on frames of another run."""
    by_frame = {os.path.splitext(r["name"])[0] + ".jpg": r for r in rows}
    present = [n for n in os.listdir(frames_dir)
               if n.lower().endswith(".jpg") and not n.startswith(".")]
    foreign = sorted(n for n in present if n not in by_frame)
    if foreign:
        fail(f"{frames_dir} holds {len(foreign)} .jpg file(s) that do not belong to this photo list "
             f"(e.g. {foreign[0]}): another capture or other --spacing? Choose another OUT_DIR "
             "(existing output is never deleted)")
    other = f"{frames_dir}: existing frames do not match this run (%s: %s); choose another OUT_DIR"
    done, check = set(), []
    for n in present:
        path = os.path.join(frames_dir, n)
        source = os.path.join(src, by_frame[n]["name"])
        if not args.width and not args.copy:
            if not os.path.islink(path) or os.readlink(path) != source:
                fail(other % (n, "not a symlink to this source"))
            done.add(by_frame[n]["name"])
            continue
        if os.path.islink(path):
            fail(other % (n, "is a symlink"))
        if args.width:
            with open(path, "rb") as f:
                f.seek(max(os.path.getsize(path) - 2, 0))
                if f.read() != b"\xff\xd9":
                    continue  # cut off (written without temporary name): make it again
        check.append(n)
    exif = read_exif([os.path.join(frames_dir, n) for n in check]) if check else {}
    for n in check:
        rec, r = exif.get(os.path.join(frames_dir, n), {}), by_frame[n]
        if capture_seconds(rec) != r["t"]:
            fail(other % (n, "other capture time"))
        width = args.width or r["w"]
        if rec.get("ImageWidth") != width:
            fail(other % (n, f"width {rec.get('ImageWidth')}, wanted {width}"))
        if args.width and rec.get("ExifImageWidth") != width:
            continue  # interrupted before the EXIF fix: make it again
        done.add(r["name"])
    return done


def write_atomic(path, text):
    tmp = os.path.join(os.path.dirname(path), TMP_PREFIX + os.path.basename(path))
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def finished_summary(out, src, frames_dir, mode):
    """The text of ingest.json if a former run with the same source and mode is complete, else None."""
    try:
        with open(os.path.join(out, "ingest.json")) as f:
            text = f.read()
        summary = json.loads(text)
        with open(os.path.join(out, "photos.csv")) as f:
            names = [line.split(",")[0] for line in f.read().splitlines()[1:]]
        present = {n for n in os.listdir(frames_dir)
                   if n.lower().endswith(".jpg") and not n.startswith(".")}
    except (OSError, ValueError):
        return None
    if summary.get("source") != src or summary.get("mode") != mode:
        return None
    if any(s["reason"].startswith(FAILED) for s in summary.get("skipped", [])):
        return None
    if not names or present != {os.path.splitext(n)[0] + ".jpg" for n in names}:
        return None
    if not all(os.path.exists(os.path.join(frames_dir, n)) for n in present):
        return None
    return text


def main(argv=None):
    p = argparse.ArgumentParser(
        description=("GoPro MAX 2 360 photos (.36P, already equirectangular JPEG with EXIF GPS) to a "
                     "frames/ folder for pipelines/run_scene.sh, plus a GPS spacing summary."))
    p.add_argument("src", metavar="SRC", help="folder with .36P files (read only)")
    p.add_argument("out_dir", metavar="OUT_DIR", help="output folder, created if missing")
    p.add_argument("--width", type=int, default=None,
                   help="write downscaled JPEG copies of this width (height is half) with the EXIF "
                        "kept, instead of symlinks")
    p.add_argument("--jobs", type=int, default=1, metavar="N",
                   help="with --width: number of worker processes (default: 1)")
    p.add_argument("--readers", type=int, default=None, metavar="N",
                   help="with --width: threads reading the source files (default: min(jobs, 3))")
    p.add_argument("--copy", action="store_true", help="copy the files instead of symlinking")
    p.add_argument("--spacing", type=float, default=0.0, metavar="M",
                   help="keep a photo only if at least M metres from the last kept one (default: keep all)")
    args = p.parse_args(argv)

    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out_dir)
    if not os.path.isdir(src):
        fail(f"no such folder: {src}")
    if shutil.which("exiftool") is None:
        fail("exiftool not on PATH")
    if args.width is not None and (args.width <= 0 or args.width % 2):
        fail("--width must be a positive even number")
    if args.readers is None:
        args.readers = min(args.jobs, 3)
    if args.jobs < 1 or args.readers < 1:
        fail("--jobs and --readers must be at least 1")
    names = sorted(n for n in os.listdir(src) if n.lower().endswith(SUFFIXES) and not n.startswith("."))
    if not names:
        fail(f"no .36P or .jpg files in {src}")
    frames_dir = os.path.join(out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    for folder in (out, frames_dir):  # leftovers of an interrupted run
        for n in os.listdir(folder):
            if TMP_PATTERN.match(n):
                os.remove(os.path.join(folder, n))
    mode = (f"downscaled copy {args.width}x{args.width // 2}" if args.width
            else ("copy" if args.copy else "symlink"))
    finished = finished_summary(out, src, frames_dir, mode)
    if finished is not None:
        print(finished, end="")
        return

    exif = read_exif([os.path.join(src, n) for n in names])
    rows, skipped = [], []
    last = None
    for n in names:
        path = os.path.join(src, n)
        rec = exif.get(path)
        if rec is None or "Error" in rec:
            skipped.append((n, FAILED + (rec or {}).get("Error", "unreadable")))
            continue
        lat, lon = rec.get("GPSLatitude"), rec.get("GPSLongitude")
        if lat is None or lon is None or (lat == 0 and lon == 0):
            skipped.append((n, "no GPS"))
            continue
        w, h = rec.get("ImageWidth"), rec.get("ImageHeight")
        if w is None or h is None or w != 2 * h:
            skipped.append((n, f"not 2:1 ({w}x{h})"))
            continue
        if args.spacing > 0 and last is not None \
                and float(haversine_m(last[0], last[1], lat, lon)) < args.spacing:
            continue
        last = (lat, lon)
        rows.append({"name": n, "lat": lat, "lon": lon, "alt": rec.get("GPSAltitude"),
                     "t": capture_seconds(rec), "w": w, "h": h, "model": rec.get("Model", "")})
    if not rows:
        fail("no usable photos (every file lacks GPS or is not equirectangular)")

    done = existing_frames(rows, src, frames_dir, args)
    todo = [(r["name"], os.path.join(src, r["name"])) for r in rows if r["name"] not in done]
    if done:
        print(f"ingest_360_photos: {len(done)} frames exist, {len(todo)} to do", file=sys.stderr)
    errors = make_frames(todo, frames_dir, args)
    skipped += [(n, FAILED + why) for n, why in errors.items()]
    failed = sum(why.startswith(FAILED) for _, why in skipped)
    attempted = len(rows) + failed - len(errors)
    rows = [r for r in rows if r["name"] not in errors]
    if not rows:
        fail(f"no frame could be written: {next(iter(errors.values()), 'unknown')}")

    lat = np.array([r["lat"] for r in rows])
    lon = np.array([r["lon"] for r in rows])
    gaps = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:]) if len(rows) > 1 else np.array([])
    times = [r["t"] for r in rows]
    dts = np.array([b - a for a, b in zip(times[:-1], times[1:])]) if all(t is not None for t in times) else np.array([])
    with io.StringIO() as f:
        f.write("name,lat,lon,alt_m,capture_unix_s,gap_m_from_previous\n")
        for i, r in enumerate(rows):
            gap = "" if i == 0 else f"{gaps[i - 1]:.2f}"
            alt = "" if r["alt"] is None else f"{r['alt']:.1f}"
            t = "" if r["t"] is None else f"{r['t']:.3f}"
            f.write(f"{r['name']},{r['lat']:.8f},{r['lon']:.8f},{alt},{t},{gap}\n")
        write_atomic(os.path.join(out, "photos.csv"), f.getvalue())

    def stats(a):
        if not a.size:
            return None
        return {"median": round(float(statistics.median(a)), 2), "min": round(float(a.min()), 2),
                "max": round(float(a.max()), 2)}

    speed = gaps / dts if gaps.size and dts.size == gaps.size and (dts > 0).all() else np.array([])
    summary = {
        "source": src,
        "out_dir": out,
        "frames_dir": frames_dir,
        "mode": mode,
        "photos": len(rows),
        "skipped": [{"file": n, "reason": why} for n, why in skipped],
        "model": sorted({r["model"] for r in rows}),
        "source_size_px": sorted({f"{r['w']}x{r['h']}" for r in rows}),
        "gps_spacing_m": stats(gaps),
        "interval_s": stats(dts),
        "speed_ms": stats(speed),
        "path_length_m": round(float(gaps.sum()), 1),
        "gaps_over_10m": int((gaps > 10).sum()) if gaps.size else 0,
    }
    write_atomic(os.path.join(out, "ingest.json"), json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if failed > MAX_FAILED_SHARE * attempted:
        fail(f"{failed} of {attempted} photos failed (see \"skipped\" in ingest.json)")


if __name__ == "__main__":
    main()
