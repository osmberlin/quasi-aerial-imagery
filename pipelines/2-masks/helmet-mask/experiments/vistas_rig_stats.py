#!/usr/bin/env python3
"""Rig-class frequency statistics over Mapillary Vistas label ERPs (segment_frames.py output).

RIG classes: 19 Person, 20 Bicyclist, 21 Motorcyclist, 22 Other Rider, 64 Ego Vehicle.
255 in a label map = not covered by any view.

    streetlevel-ortho/pipelines/splat/.venv/bin/python helmet-mask/experiments/vistas_rig_stats.py \
        LABELS_DIR --frames FRAMES_DIR

Writes into LABELS_DIR/.. (the mask-eval folder):
    vistas_rig_freq.png, vistas_coverage.png, vistas_rig_f50.png, vistas_rig_f20.png (COLMAP-style:
    255 = keep, 0 = rig), vistas_overlay.jpg, vistas_stats.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

RIG = {19: "Person", 20: "Bicyclist", 21: "Motorcyclist", 22: "Other Rider", 64: "Ego Vehicle"}
W, H = 2048, 1024
NOT_COVERED = 255
LOWER_FRAC = 0.30
OVERLAY_ALPHA = 0.5
BLUE = np.array([0, 0, 255], np.float32)
RED = np.array([255, 0, 0], np.float32)


def load_label(path: Path) -> np.ndarray:
    a = np.array(Image.open(path))
    if a.dtype != np.uint8 or a.shape != (H, W):
        raise SystemExit(f"{path}: expected uint8 {H}x{W}, got {a.dtype} {a.shape}")
    return a


def find_frame(frames: Path, stem: str) -> Path:
    for ext in (".jpg", ".jpeg", ".JPG", ".JPEG"):
        p = frames / (stem + ext)
        if p.exists():
            return p
    raise SystemExit(f"no source frame for {stem} in {frames}")


def row_runs(rows: np.ndarray) -> list[list[float]]:
    """Contiguous runs of row indices as [start_frac, end_frac) of the image height."""
    runs: list[list[float]] = []
    if rows.size == 0:
        return runs
    start = prev = int(rows[0])
    for r in map(int, rows[1:]):
        if r != prev + 1:
            runs.append([round(start / H, 4), round((prev + 1) / H, 4)])
            start = r
        prev = r
    runs.append([round(start / H, 4), round((prev + 1) / H, 4)])
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path, help="dir with <stem>.png label maps and labels.json")
    ap.add_argument("--frames", type=Path, required=True, help="dir with the source ERP JPEGs (same stems), for the overlay")
    args = ap.parse_args()

    labels_dir = args.labels
    out = labels_dir.parent
    names = {int(k): v for k, v in json.loads((labels_dir / "labels.json").read_text()).items()}
    for cid, cname in RIG.items():
        if names.get(cid) != cname:
            raise SystemExit(f"labels.json: class {cid} is {names.get(cid)!r}, expected {cname!r}")

    paths = sorted(labels_dir.glob("*.png"))
    if not paths:
        raise SystemExit(f"no label PNGs in {labels_dir}")
    n = len(paths)
    rig_ids = np.array(sorted(RIG))
    rig_count = np.zeros((H, W), np.int32)
    cov_count = np.zeros((H, W), np.int32)
    lower_row = round(H * (1 - LOWER_FRAC))
    class_lower_sum = np.zeros(256, np.float64)  # sum over frames of per-frame share in the lower rows
    lower_frames = 0
    per_frame = []

    for p in paths:
        lab = load_label(p)
        covered = lab != NOT_COVERED
        rig = np.isin(lab, rig_ids)
        rig_count += rig
        cov_count += covered

        n_cov = int(covered.sum())
        lower = lab[lower_row:]
        lower_cov_mask = lower != NOT_COVERED
        n_lower = int(lower_cov_mask.sum())
        rig_cov = {RIG[c]: round(float((lab == c).sum()) / n_cov, 5) if n_cov else 0.0 for c in RIG}
        rig_low = {RIG[c]: round(float((lower == c).sum()) / n_lower, 5) if n_lower else 0.0 for c in RIG}
        per_frame.append({
            "frame": p.stem,
            "covered_share": round(n_cov / (H * W), 5),
            "rig_share_of_covered": rig_cov,
            "rig_share_of_covered_total": round(sum(rig_cov.values()), 5),
            "rig_share_of_lower30": rig_low,
            "rig_share_of_lower30_total": round(sum(rig_low.values()), 5),
        })

        if n_lower:
            lower_frames += 1
            counts = np.bincount(lower[lower_cov_mask], minlength=256)
            class_lower_sum += counts / n_lower

    # frequency maps (integer comparisons avoid float edge cases at 0.5 and 0.2)
    freq = rig_count / n
    cov = cov_count / n
    Image.fromarray((freq * 255).round().astype(np.uint8), "L").save(out / "vistas_rig_freq.png")
    Image.fromarray((cov * 255).round().astype(np.uint8), "L").save(out / "vistas_coverage.png")
    m50 = rig_count * 2 >= n
    m20 = rig_count * 5 >= n
    Image.fromarray(np.where(m50, 0, 255).astype(np.uint8), "L").save(out / "vistas_rig_f50.png")
    Image.fromarray(np.where(m20, 0, 255).astype(np.uint8), "L").save(out / "vistas_rig_f20.png")

    # topmost F>=0.5 row per column, as fraction of height
    col_any = m50.any(axis=0)
    top = (np.argmax(m50, axis=0) / H)[col_any]
    topmost = {
        "columns_with_f50": int(col_any.sum()),
        "columns_without_f50": int((~col_any).sum()),
        "min": round(float(top.min()), 4) if top.size else None,
        "median": round(float(np.median(top)), 4) if top.size else None,
        "max": round(float(top.max()), 4) if top.size else None,
    }

    # zero-coverage (never covered in any frame) rows, the nadir hole
    never = cov_count == 0
    row_zero = never.mean(axis=1)
    full_rows = np.where(row_zero == 1.0)[0]
    part_rows = np.where((row_zero > 0) & (row_zero < 1.0))[0]
    zero_cov = {
        "pixel_share": round(float(never.mean()), 5),
        "fully_uncovered_row_runs_frac": row_runs(full_rows),
        "partially_uncovered_row_runs_frac": row_runs(part_rows),
        "fully_uncovered_rows": int(full_rows.size),
        "rows_with_any_uncovered": int((row_zero > 0).sum()),
    }

    # per-class mean share over frames in the lower 30 % rows, top 10 by share
    class_mean = class_lower_sum / lower_frames if lower_frames else class_lower_sum
    present = np.where(class_mean > 0)[0]
    ranked = sorted(present, key=lambda c: -class_mean[c])[:10]
    top_lower = [
        {"id": int(c), "name": names.get(int(c), "?"), "mean_share": round(float(class_mean[c]), 5)}
        for c in ranked
    ]

    # overlay: first / middle / last frame, F>=0.5 tinted red, per-frame RIG tinted blue
    pick = sorted({0, n // 2, n - 1})
    tiles = []
    src_sizes = {}
    for i in pick:
        stem = paths[i].stem
        src = Image.open(find_frame(args.frames, stem)).convert("RGB")
        src_sizes[stem] = list(src.size)
        base = np.asarray(src.resize((W, H), Image.BILINEAR), np.float32)
        lab = load_label(paths[i])
        rig_i = np.isin(lab, rig_ids)
        base[rig_i] = base[rig_i] * (1 - OVERLAY_ALPHA) + BLUE * OVERLAY_ALPHA
        base[m50] = base[m50] * (1 - OVERLAY_ALPHA) + RED * OVERLAY_ALPHA
        tiles.append(base.clip(0, 255).astype(np.uint8))
    Image.fromarray(np.concatenate(tiles, axis=0)).save(out / "vistas_overlay.jpg", quality=85)

    summary = {
        "labels_dir": str(labels_dir),
        "n_frames": n,
        "rig_classes": {str(k): v for k, v in RIG.items()},
        "masked_share": {"f50": round(float(m50.mean()), 5), "f20": round(float(m20.mean()), 5)},
        "f50_topmost_row_frac_per_column": topmost,
        "zero_coverage": zero_cov,
        "lower30_top10_classes_mean_share": top_lower,
        "rig_share_of_covered_mean_over_frames": round(
            float(np.mean([f["rig_share_of_covered_total"] for f in per_frame])), 5
        ),
        "overlay_frames": [paths[i].stem for i in pick],
        "overlay_source_sizes": src_sizes,
        "outputs": {
            "freq": str(out / "vistas_rig_freq.png"),
            "coverage": str(out / "vistas_coverage.png"),
            "f50": str(out / "vistas_rig_f50.png"),
            "f20": str(out / "vistas_rig_f20.png"),
            "overlay": str(out / "vistas_overlay.jpg"),
        },
        "per_frame": per_frame,
    }
    text = json.dumps(summary, indent=1)
    (out / "vistas_stats.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
