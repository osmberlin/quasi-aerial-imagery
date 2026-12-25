#!/usr/bin/env python3
"""Per-frame masks that keep licence plates out of the ground image. The frames themselves are not changed.

The plate detector of anonymise_frames.py runs on views that look down (the ground image only uses what lies below
the horizon). Found plates are painted black into a copy of the frame's render mask, so the renderer takes that
place from another frame or leaves it empty. Detection is generous: a false alarm costs a few pixels of one frame.

    pipelines/2-masks/anonymise/.venv/bin/python pipelines/2-masks/anonymise/plate_masks.py FRAMES OUT_DIR \
        [--base-masks DIR] [--static-mask helmet_mask.png] [--names-file posed-frames.txt] [--jobs 3]

Output: OUT_DIR/<frame file name>.png (white = usable, the convention of render_ground_ortho.py --mask-dir) and
plates.json with every box. A stopped run continues. When a base mask is newer, the plates already found are painted
into it again without another search. A folder made with other settings (settings.json) is refused. A plate the detector misses stays in the image: the result
still has to be looked at before it is published.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anonymise_frames import VIEW, YAWS, erp_to_view_maps, view_maps  # noqa: E402

DETECTOR = "yolo-v9-t-640-license-plate-end2end"
S: dict = {}  # per process: detector and pixel maps


def keep_box(w: float, h: float, max_width: float) -> bool:
    """A box a plate can produce (R-104: near the camera plates are large and nearly square)."""
    return 8 <= w <= max_width and 0.7 <= w / max(h, 1) <= 9


def setup(args, size):
    from open_image_models import create_detector
    cv2.setNumThreads(1)
    height, width = size
    rows = slice(int(height * 0.4), height)
    S.update(args=args, rows=rows, size=size, det=create_detector(DETECTOR, conf_thresh=args.threshold,
                                                       providers=["CPUExecutionProvider"]))
    # one set of maps: a view turned by yaw is the same view of the frame shifted sideways (all sets take 0.9 GB)
    mx, my, rot, f = view_maps(width, height, 0.0, args.pitch)
    S.update(view=(mx, my), back=erp_to_view_maps(width, height, rot, f, rows))


def base_path(args, name: str) -> Path | None:
    """The mask the plates of this frame are added to."""
    for path in (args.base_masks and args.base_masks / f"{name}.png", args.static_mask):
        if path and path.exists():
            return path
    return None


def base_mask(name: str, shape) -> np.ndarray:
    path = base_path(S["args"], name)
    if path is None:
        return np.full(shape, 255, np.uint8)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise SystemExit(f"cannot read mask {path}")
    return mask if mask.shape == shape else cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST)


def up_to_date(args, name: str) -> bool:
    out, base = args.out / f"{name}.png", base_path(args, name)
    return out.exists() and (base is None or base.stat().st_mtime <= out.stat().st_mtime)


def claim_folder(out: Path, settings: dict) -> None:
    """Write settings.json, or stop if the folder holds masks made with other settings."""
    path = out / "settings.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = [f"{k}: {old.get(k)} -> {settings.get(k)}" for k in sorted(old.keys() | settings.keys()) if old.get(k) != settings.get(k)]
        if diff:
            raise SystemExit(f"{out} was made with other settings ({', '.join(diff)}). Use the same settings or another folder.")
    elif next(out.glob("*.png"), None):
        raise SystemExit(f"{out} holds masks without settings.json. Use another folder.")
    path.write_text(json.dumps(settings, indent=1))


def find(name: str) -> list[dict]:
    """The plates in all views of a frame, boxes in pixels of the view."""
    args, found = S["args"], []
    erp = cv2.imread(str(args.frames / name))
    if erp is None:
        raise SystemExit(f"cannot read {args.frames / name}")
    mx, my = S["view"]
    for yaw in YAWS:
        shift = round(yaw / 360 * erp.shape[1])
        for d in S["det"].predict(cv2.remap(erp, (mx + shift) % erp.shape[1], my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)):
            b = d.bounding_box
            if keep_box(b.x2 - b.x1, b.y2 - b.y1, args.max_plate_px):
                found.append({"yaw": yaw, "box": [round(float(v)) for v in (b.x1, b.y1, b.x2, b.y2)], "score": round(float(d.confidence), 3)})
    return found


def one(job: tuple[str, list[dict] | None]):
    name, found = job
    args, rows, (height, width) = S["args"], S["rows"], S["size"]
    if found is None:
        found = find(name)
    plate = np.zeros((height, width), np.uint8)
    for yaw in sorted({f["yaw"] for f in found}):
        mask = np.zeros((VIEW, VIEW), np.uint8)
        for x1, y1, x2, y2 in (f["box"] for f in found if f["yaw"] == yaw):
            px, py = (x2 - x1) * args.pad, (y2 - y1) * args.pad
            cv2.rectangle(mask, (int(x1 - px), int(y1 - py)), (int(x2 + px), int(y2 + py)), 255, -1)
        plate[rows] |= np.roll(cv2.remap(mask, *S["back"], cv2.INTER_NEAREST, borderValue=0), round(yaw / 360 * width), axis=1)
    out = base_mask(name, (height, width)).copy()
    out[plate > 0] = 0
    tmp = args.out / f".{name}.part.png"
    cv2.imwrite(str(tmp), out)
    os.replace(tmp, args.out / f"{name}.png")
    return name, found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--base-masks", type=Path, help="per-frame masks the plates are added to (rig_zone_mask.py)")
    ap.add_argument("--static-mask", type=Path, help="used for frames without a file in --base-masks")
    ap.add_argument("--names-file", type=Path, help="only these frames, one name per line")
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--pitch", type=float, default=30.0, help="view pitch in degrees, positive = down")
    ap.add_argument("--pad", type=float, default=0.35, help="grow every box by this fraction on each side")
    ap.add_argument("--max-plate-px", type=float, default=700)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    names = args.names_file.read_text().split("\n") if args.names_file else [p.name for p in args.frames.iterdir()]
    names = sorted(n for n in names if n.lower().endswith((".jpg", ".jpeg")))
    if not names:
        raise SystemExit("no frames")
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {"detector": DETECTOR, "threshold": args.threshold, "pitch": args.pitch, "pad": args.pad, "max_plate_px": args.max_plate_px,
                "base_masks": args.base_masks and args.base_masks.name}
    claim_folder(args.out, settings)
    log = args.out / "plates.jsonl"  # one line per finished frame, so that a stopped run keeps its boxes
    done, known = {}, {}  # known: plates of frames whose mask has to be written again
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:  # cut off when the run was stopped
                continue
            (done if up_to_date(args, rec["frame"]) else known)[rec["frame"]] = rec["plates"]
    todo = [n for n in names if n not in done]
    size = cv2.imread(str(args.frames / names[0])).shape[:2]
    with open(log, "a") as fh, ProcessPoolExecutor(max(1, args.jobs), initializer=setup, initargs=(args, size)) as pool:
        for k, (name, found) in enumerate(pool.map(one, [(n, known.get(n)) for n in todo], chunksize=4), 1):
            done[name] = found
            fh.write(json.dumps({"frame": name, "plates": found}) + "\n")
            fh.flush()
            if k % 50 == 0:
                print(f"{k}/{len(todo)}", flush=True)
    summary = {"frames": len(names), "frames_with_plates": sum(bool(done[n]) for n in names), "boxes": sum(len(done[n]) for n in names)} | settings
    (args.out / "plates.json").write_text(json.dumps(summary | {"plates": {n: done[n] for n in names if done[n]}}, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
