#!/usr/bin/env python3
"""Prototype: the quasi-aerial pipeline as one job with fixed if-then checks and a status file.

Concept: streetlevel-ortho/docs/plans/2026-12-20-quasi-aerial-webservice.md. The job writes
<job>/status.json after every check and step, in the shape a status endpoint would serve:
state (queued, checking, rejected, running, failed, done), the current step, every check with
result pass / warn / fail, its measured value, its threshold and a message for the uploader.

Subcommands
  check   --photos <dir> | --sections-csv <csv> --section <id> --photo-root <dir>
          Pre-flight checks on the EXIF of the uploaded photos (exiftool only, no image decoding).
          A single fail rejects the job before any compute.
  review  --section-dir <dir>
          Post-run checks on the outputs of a finished run (Lörrach chain layout): COLMAP models,
          registration share, GPS residual per model, render failures, alignment against DOP20.
  run     not wired in the prototype: the compute steps are those of
          imagery/2026-09-loerrach-max2/chain/loerrach_chain.sh. See the concept for the step list.

Thresholds are constants below; each cites the evidence it rests on (R-/D- rows in
quasi-aerial-imagery/docs/log). Nothing here writes outside --job.
"""

import argparse
import datetime as dt
import json
import math
import os
import re
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

# ---- thresholds -------------------------------------------------------------------------
SUPPORTED_MODELS = {"MAX2": "GoPro MAX 2", "GoPro Max": "GoPro MAX", "MAX": "GoPro MAX"}
MIN_PHOTOS = 50                    # fewer give no useful COLMAP model (R-084: 35 frames registered, but 1 street)
GPS_SHARE_PASS, GPS_SHARE_FAIL = 0.95, 0.80
SPACING_PASS_M, SPACING_FAIL_M = 3.0, 15.0   # video frames 1.5-2 m fit GPS to 1.4 m; photos 5-9 m split into models (R-108, D-134)
STOP_SPEED_MS = 3 / 3.6            # below 3 km/h: duplicates, no baseline (R-193)
STOP_SHARE_WARN = 0.30
DARK_ISO, DARK_EXPOSURE_S = 1600, 1 / 250    # Lörrach dusk sets (plan 2026-12-18, section 3)
DARK_SHARE_WARN, DARK_SHARE_FAIL = 0.10, 0.50
FIX_JUMP_M, FIX_JUMP_S = 200.0, 5.0          # a jump this far this fast: GPS before the 3D fix (R-181)
MIN_YEAR = 2020                    # MAX 2 writes a wrong date before the first fix (R-181)
CAMERA_HEIGHT_RANGE = (1.0, 3.0)   # helmet, stick or car roof; 10 cm error = 5 % scale (D-076)
SECTION_MAX_PHOTOS = 1500          # one section per COLMAP run (plan 2026-12-18, section 4)
MODEL_MIN_IMAGES = 20              # smaller models are not rendered (D-134)
REG_SHARE_PASS, REG_SHARE_FAIL = 0.80, 0.25  # Brombach pilot: 89 % in models >= 20 (R-243); Lörrach S013 gave a usable
                                             # 5 cm mosaic from 42 %, so only below a quarter is there no product
GPS_RESID_PASS_M, GPS_RESID_FAIL_M = 3.5, 10.0  # Alsace 0.5-3.2 m (R-200); 63 m = collapsed model (R-194)
# -------------------------------------------------------------------------------------------


class Job:
    """The status file. Every change is written at once, so a reader always sees the latest state."""

    def __init__(self, path: Path, job_id: str, kind: str):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.s = {"job_id": job_id, "kind": kind, "state": "queued", "step": None,
                  "created": now(), "updated": now(), "checks": [], "steps": [], "error": None, "result": None}
        self.save()

    def save(self):
        self.s["updated"] = now()
        tmp = self.path / "status.json.tmp"
        tmp.write_text(json.dumps(self.s, indent=1, ensure_ascii=False))
        os.replace(tmp, self.path / "status.json")   # atomic: a reader never sees half a file

    def state(self, state, step=None):
        self.s["state"], self.s["step"] = state, step
        self.save()

    def check(self, cid, result, message, value=None, threshold=None):
        assert result in ("pass", "warn", "fail", "info")
        self.s["checks"].append({"id": cid, "result": result, "value": value, "threshold": threshold, "message": message})
        self.save()
        print(f"  [{result:4}] {cid}: {message}")

    def failed(self):
        return [c for c in self.s["checks"] if c["result"] == "fail"]


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def haversine(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(h))


# ---- pre-flight ------------------------------------------------------------------------------

EXIF_TAGS = ["-Make", "-Model", "-SerialNumber", "-ImageWidth", "-ImageHeight", "-ProjectionType",
             "-GPSLatitude", "-GPSLongitude", "-GPSAltitude", "-DateTimeOriginal", "-SubSecTimeOriginal",
             "-ISO", "-ExposureTime", "-FileType"]


def read_exif(files):
    out = []
    for i in range(0, len(files), 500):   # exiftool batches; -fast2 stops before the image data
        r = subprocess.run(["exiftool", "-j", "-n", "-fast2", *EXIF_TAGS, *files[i:i + 500]],
                           capture_output=True, text=True)
        out += json.loads(r.stdout or "[]")
    return out


def capture_time(e):
    t = e.get("DateTimeOriginal")
    if not isinstance(t, str):
        return None
    try:
        d = dt.datetime.strptime(t[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    sub = str(e.get("SubSecTimeOriginal") or "0")
    return d.timestamp() + float("0." + re.sub(r"\D", "", sub) or 0)


def preflight(job: Job, files, camera_height):
    job.state("checking", "preflight")
    n = len(files)
    if n < MIN_PHOTOS:
        job.check("photo_count", "fail", f"{n} photos; at least {MIN_PHOTOS} are needed.", n, MIN_PHOTOS)
        return
    job.check("photo_count", "pass", f"{n} photos.", n, MIN_PHOTOS)

    lo, hi = CAMERA_HEIGHT_RANGE
    if camera_height is None or not lo <= camera_height <= hi:
        job.check("camera_height", "fail", f"Camera height {camera_height} m is missing or outside {lo} to {hi} m. "
                  "Measure from the ground to the middle of the lens.", camera_height, [lo, hi])
    else:
        job.check("camera_height", "pass", f"Camera height {camera_height} m.", camera_height, [lo, hi])

    ex = read_exif(files)
    # a missing or unreadable file must stop here, not stall a later step (Lörrach: renamed folder on SONNE)
    missing = sorted(set(files) - {e.get("SourceFile") for e in ex})
    if missing:
        job.check("readable", "fail", f"{len(missing)} files missing or unreadable (e.g. {missing[0]}).", len(missing), 0)
        return
    job.check("readable", "pass", "All files readable.", 0, 0)
    # camera: make, model, equirectangular 2:1
    models = {}
    for e in ex:
        models[(str(e.get("Make")), str(e.get("Model")))] = models.get((str(e.get("Make")), str(e.get("Model"))), 0) + 1
    bad = {f"{k[0]} {k[1]}": v for k, v in models.items() if k[1] not in SUPPORTED_MODELS}
    if bad:
        job.check("camera_supported", "fail", f"Unsupported camera(s): {bad}. Supported: {sorted(set(SUPPORTED_MODELS.values()))}.",
                  bad, sorted(SUPPORTED_MODELS))
    else:
        job.check("camera_supported", "pass", "Camera: " + ", ".join(f"{SUPPORTED_MODELS[k[1]]} ({v})" for k, v in models.items()),
                  {f"{k[0]} {k[1]}": v for k, v in models.items()})
    not_erp = [e["SourceFile"] for e in ex if str(e.get("ProjectionType", "")).lower() != "equirectangular"
               or not e.get("ImageWidth") or abs(e["ImageWidth"] / max(e.get("ImageHeight") or 1, 1) - 2) > 0.01]
    job.check("equirectangular", "fail" if not_erp else "pass",
              f"{len(not_erp)} photos are not 2:1 equirectangular (e.g. {Path(not_erp[0]).name})." if not_erp
              else "All photos are 2:1 equirectangular.", len(not_erp), 0)
    serials = sorted({str(e.get("SerialNumber")) for e in ex})
    job.check("camera_bodies", "info", f"{len(serials)} camera body/bodies: one helmet mask each.", len(serials))

    # GPS and time
    rows = []
    for e in ex:
        t = capture_time(e)
        lat, lon = e.get("GPSLatitude"), e.get("GPSLongitude")
        ok = isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and (lat, lon) != (0, 0)
        rows.append({"f": e["SourceFile"], "serial": str(e.get("SerialNumber")), "t": t, "lat": lat if ok else None,
                     "lon": lon if ok else None, "iso": e.get("ISO") or 0, "exp": e.get("ExposureTime") or 0})
    gps = [r for r in rows if r["lat"] is not None and r["t"] is not None]
    share = len(gps) / n
    res = "pass" if share >= GPS_SHARE_PASS else "warn" if share >= GPS_SHARE_FAIL else "fail"
    job.check("gps_present", res, f"{share:.0%} of the photos have GPS and a capture time; the rest are dropped.",
              round(share, 3), [GPS_SHARE_FAIL, GPS_SHARE_PASS])
    if res == "fail":
        return
    years = [dt.datetime.fromtimestamp(r["t"]).year for r in gps]
    early = sum(y < MIN_YEAR for y in years)
    job.check("capture_date", "warn" if early else "pass",
              f"{early} photos carry a date before {MIN_YEAR}: recorded before the GPS fix, dropped." if early
              else "Capture dates plausible.", early, MIN_YEAR)
    gps = [r for r in gps if dt.datetime.fromtimestamp(r["t"]).year >= MIN_YEAR]

    # sequences: per camera body, sorted by time, split at gaps over 60 s
    gps.sort(key=lambda r: (r["serial"], r["t"]))
    gaps, speeds, jumps, seqs = [], [], 0, 1
    for a, b in zip(gps, gps[1:]):
        if a["serial"] != b["serial"] or b["t"] - a["t"] > 60:
            seqs += 1
            continue
        d = float(haversine(a["lat"], a["lon"], b["lat"], b["lon"]))
        dtime = max(b["t"] - a["t"], 1e-3)
        if d > FIX_JUMP_M and dtime < FIX_JUMP_S:
            jumps += 1
            continue
        gaps.append(d)
        speeds.append(d / dtime)
    job.check("gps_jumps", "warn" if jumps else "pass",
              f"{jumps} jumps over {FIX_JUMP_M:.0f} m within {FIX_JUMP_S:.0f} s: GPS without a 3D fix; those photos are dropped."
              if jumps else "No GPS jumps.", jumps, FIX_JUMP_M)
    if not gaps:
        job.check("spacing", "fail", "No two photos of one sequence: nothing to reconstruct.", None, SPACING_FAIL_M)
        return
    moving = [g for g, s in zip(gaps, speeds) if s >= STOP_SPEED_MS]
    stop_share = 1 - len(moving) / len(gaps)
    job.check("stops", "warn" if stop_share > STOP_SHARE_WARN else "pass",
              f"{stop_share:.0%} of the photos were taken below 3 km/h and are dropped.", round(stop_share, 3), STOP_SHARE_WARN)
    med = statistics.median(moving) if moving else float("inf")
    if med <= SPACING_PASS_M:
        job.check("spacing", "pass", f"Median {med:.1f} m between photos: dense enough for one model.", round(med, 2), [SPACING_PASS_M, SPACING_FAIL_M])
    elif med <= SPACING_FAIL_M:
        job.check("spacing", "warn", f"Median {med:.1f} m between photos. Above {SPACING_PASS_M:.0f} m the street network "
                  "breaks into several models; turns and junctions may stay empty. A time-lapse video "
                  "with a frame every 0.5 s gives better results.", round(med, 2), [SPACING_PASS_M, SPACING_FAIL_M])
    else:
        job.check("spacing", "fail", f"Median {med:.1f} m between photos: too far apart for a reconstruction.",
                  round(med, 2), [SPACING_PASS_M, SPACING_FAIL_M])
    speed_kmh = statistics.median(speeds) * 3.6
    job.check("speed", "info", f"Median speed {speed_kmh:.0f} km/h, {seqs} sequence(s).", round(speed_kmh, 1))

    dark = sum(1 for r in gps if r["iso"] > DARK_ISO or r["exp"] > DARK_EXPOSURE_S) / len(gps)
    res = "pass" if dark <= DARK_SHARE_WARN else "warn" if dark <= DARK_SHARE_FAIL else "fail"
    job.check("light", res, f"{dark:.0%} of the photos are dark or long exposures (ISO > {DARK_ISO} or longer than 1/250 s) "
              "and are dropped.", round(dark, 3), [DARK_SHARE_WARN, DARK_SHARE_FAIL])

    lats, lons = [r["lat"] for r in gps], [r["lon"] for r in gps]
    track = sum(moving) / 1000
    keep = int(len(gps) * (1 - stop_share) * (1 - dark))
    parts = max(1, math.ceil(keep / SECTION_MAX_PHOTOS))
    job.check("area", "info", f"Track {track:.1f} km, bbox {min(lons):.5f},{min(lats):.5f},{max(lons):.5f},{max(lats):.5f}; "
              f"about {keep} usable photos -> {parts} section(s).", {"track_km": round(track, 2), "sections": parts,
              "bbox": [min(lons), min(lats), max(lons), max(lats)]})


# ---- post-run review --------------------------------------------------------------------------

def colmap_model_images(model_dir: Path):
    txt = model_dir / "txt/images.txt"
    if not txt.exists():
        return None
    lines = [l for l in open(txt) if not l.startswith("#")]
    cams = {}
    for l in lines[::2]:
        p = l.split()
        w, x, y, z, tx, ty, tz = map(float, p[1:8])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        cams[p[9]] = -R.T @ np.array([tx, ty, tz])
    return cams


def similarity_residual_xy(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    x, y = X - mx, Y - my
    U, S, Vt = np.linalg.svd(y.T @ x)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (x ** 2).sum()
    r = s * x @ R.T + my - Y
    return np.hypot(r[:, 0], r[:, 1])


def review(job: Job, sec: Path):
    from pyproj import Transformer
    job.state("checking", "review")
    run = sec / "scene/colmap/run"
    frames = sec / "ingest/frames"
    n_frames = len(list(frames.glob("*.jpg"))) if frames.exists() else None
    ing = json.loads((sec / "ingest/ingest.json").read_text()) if (sec / "ingest/ingest.json").exists() else {}
    n_frames = n_frames or ing.get("photos")
    job.check("ingest", "pass" if n_frames else "fail", f"{n_frames} frames ingested.", n_frames)
    if not n_frames:
        return

    # registration: per COLMAP model, from the mapper output
    sizes = {}
    for m in sorted((run / "sparse").glob("*")):
        if not m.is_dir():
            continue
        out = subprocess.run(["colmap", "model_analyzer", "--path", str(m)], capture_output=True, text=True)
        hit = re.search(r"Registered images: (\d+)", out.stdout + out.stderr)
        if hit:
            sizes[m.name] = int(hit.group(1))
    big = {k: v for k, v in sizes.items() if v >= MODEL_MIN_IMAGES}
    # one image can sit in two models (separate reconstructions): count each image once
    names = set()
    for k in big:
        cams = colmap_model_images(run / "sparse" / k)
        names |= set(cams) if cams else set()
    n_reg = len(names) or sum(big.values())
    share = n_reg / n_frames
    res = "pass" if share >= REG_SHARE_PASS else "warn" if share >= REG_SHARE_FAIL else "fail"
    job.check("registration", res, f"{n_reg} of {n_frames} frames ({share:.0%}) sit in {len(big)} model(s) of at least "
              f"{MODEL_MIN_IMAGES} images; {len(sizes) - len(big)} smaller models are dropped.",
              {"share": round(share, 3), "models": len(big), "largest": max(sizes.values(), default=0)}, [REG_SHARE_FAIL, REG_SHARE_PASS])
    if not big:
        return

    # GPS residual per rendered model: similarity of camera centres to the GPS priors (as evaluate/colmap_compare.py)
    db = sqlite3.connect(run / "database.db")
    names = dict(db.execute("select image_id, name from images"))
    T = Transformer.from_crs(4326, 25832, always_xy=True)
    prior = {}
    for i, pos in db.execute("select corr_data_id, position from pose_priors"):
        if i in names:
            lat, lon, alt = np.frombuffer(pos, "f8")
            prior[names[i]] = np.array([*T.transform(lon, lat), alt])
    worst, per_model = 0.0, {}
    for k in big:
        cams = colmap_model_images(run / "sparse" / k)
        if not cams:
            continue
        keys = [x for x in cams if x in prior]
        if len(keys) < 3:
            continue
        r = similarity_residual_xy(np.array([cams[x] for x in keys]), np.array([prior[x] for x in keys]))
        per_model[k] = round(float(np.median(r)), 2)
        worst = max(worst, per_model[k])
    # a collapsed model is dropped from the mosaic; the section fails only when no model is left (S031 m0: 31.7 m)
    collapsed = sorted(k for k, v in per_model.items() if v > GPS_RESID_FAIL_M)
    res = ("fail" if collapsed and len(collapsed) == len(per_model) else "warn" if collapsed or worst > GPS_RESID_PASS_M
           else "pass")
    msg = (f"Median GPS residual per model {min(per_model.values()):.1f} to {worst:.1f} m ({len(per_model)} models measured).")
    if collapsed:
        msg += f" Model(s) {', '.join(collapsed)} above {GPS_RESID_FAIL_M:.0f} m have collapsed (R-194) and must not enter the mosaic."
    job.check("gps_residual", res, msg, {"per_model": per_model, "drop": collapsed}, [GPS_RESID_PASS_M, GPS_RESID_FAIL_M])

    # render: models without a ground image, fallbacks without co-registration
    log = (sec / "timings.log").read_text() if (sec / "timings.log").exists() else ""
    fallback = sorted(set(re.findall(r"model (\d+): co-registration failed", log)))
    rendered = [m for m in big if (sec / f"models/m{m}/ground/ground_twoband.tif").exists()]
    failed = [m for m in big if m not in rendered]   # a failed first try that a retry rendered does not count
    res = "fail" if not rendered else "warn" if failed or len(rendered) < len(big) else "pass"
    job.check("render", res, f"{len(rendered)} of {len(big)} models rendered; {len(fallback)} without co-registration "
              f"(small models), {len(failed)} failed.", {"rendered": len(rendered), "fallback": fallback, "failed": failed})

    # alignment against the reference orthophoto
    sj = sec / "aligned/shifts.json"
    if not sj.exists():
        job.check("align", "fail", "No alignment result (aligned/shifts.json).")
        return
    shifts = json.loads(sj.read_text())["models"]
    area = sum(m["ground_m2"] for m in shifts)
    placed = sum(m["ground_m2"] for m in shifts if m.get("patch_shift_median") is not None or m.get("anchored_by"))
    moved = [m["name"] for m in shifts if any(abs(v) > 0 for v in m["shift"])]
    share = placed / area if area else 0
    job.check("align", "warn" if share < 0.5 else "pass",
              f"{area:,} m² of ground in {len(shifts)} models; {share:.0%} of it has a marking patch or anchor to check its "
              f"position against DOP20, {len(moved)} model(s) shifted. The rest stays at GPS level (1 to 3 m).",
              {"ground_m2": area, "checked_share": round(share, 3), "shifted": moved})
    mosaic = sec / "aligned/mosaic_5cm.tif"
    cars = sec / "aligned/cars.geojson"
    n_cars = len(json.loads(cars.read_text()).get("features", [])) if cars.exists() else 0
    job.check("output", "pass" if mosaic.exists() else "fail",
              f"Mosaic {mosaic.stat().st_size / 1e6:.0f} MB, {n_cars} car footprints." if mosaic.exists() else "No mosaic.",
              {"mosaic_mb": round(mosaic.stat().st_size / 1e6, 1) if mosaic.exists() else None, "cars": n_cars})
    job.s["result"] = {"mosaic": str(mosaic)} if mosaic.exists() else None


# ---- main ---------------------------------------------------------------------------------------

def finish(job: Job):
    bad = job.failed()
    if bad:
        job.s["error"] = "; ".join(f"{c['id']}: {c['message']}" for c in bad)
        job.state("rejected" if job.s["step"] == "preflight" else "failed", job.s["step"])
    else:
        job.state("done" if job.s["step"] == "review" else "accepted", job.s["step"])
    print(f"=> {job.s['state']}  ({job.path / 'status.json'})")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--job", required=True, type=Path)
    c.add_argument("--photos", type=Path)
    c.add_argument("--sections-csv", type=Path)
    c.add_argument("--section")
    c.add_argument("--photo-root", type=Path)
    c.add_argument("--camera-height", type=float)
    r = sub.add_parser("review")
    r.add_argument("--job", required=True, type=Path)
    r.add_argument("--section-dir", required=True, type=Path)
    a = ap.parse_args()

    if a.cmd == "check":
        if a.photos:
            files = sorted(str(p) for p in a.photos.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".36p"))
        else:
            import csv
            files = [str(a.photo_root / r["source_path"].removeprefix("./")) for r in csv.DictReader(open(a.sections_csv))
                     if r["section_id"] == a.section]
        job = Job(a.job, a.job.name, "preflight")
        preflight(job, files, a.camera_height)
    else:
        job = Job(a.job, a.job.name, "review")
        review(job, a.section_dir)
    sys.exit(finish(job))


if __name__ == "__main__":
    main()
