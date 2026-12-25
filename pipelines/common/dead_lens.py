"""Photos of a 360 degree camera in which one of the two lenses gave no picture: half of the panorama is black.

Seen on a GoPro MAX 2 (157 photos in a row, R-297). Black is not road: the ground renderer leaves that half out, and
the sign layer does not count such a photo as one that should have shown a sign there.

    dead_lens.py FRAMES --out dead_lens.json      {"<frame stem>": "front" or "rear"}, only photos with a dead lens
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BLACK = 3           # grey level; the dead half is 0 except for a smear of the other lens near the edge
SHARE = 0.5         # black share of the middle of a half; seen: below 0.02 or above 0.9, nothing between
MARGIN_DEG = 10.0   # the good half loses light near the edge: 60 % at the edge, 91 % after 10 degrees


def dead_lens(img: np.ndarray) -> str | None:
    """"front" (middle of the ERP), "rear" or None. A photo that is black on both sides is a night, not a lens."""
    h, w = img.shape[:2]
    a = img[h // 5:4 * h // 5:max(1, h // 256), ::max(1, w // 512)]
    m = (a if a.ndim == 2 else a.max(2)) <= BLACK
    q = m.shape[1] // 8
    front = m[:, 3 * q:5 * q].mean()
    rear = np.hstack([m[:, :q], m[:, -q:]]).mean()
    if (front > SHARE) == (rear > SHARE):
        return None
    return "front" if front > SHARE else "rear"


def usable_columns(dead: str, width: int, margin_deg: float = MARGIN_DEG) -> np.ndarray:
    """Which ERP columns show the good lens."""
    lon = np.abs((np.arange(width) + 0.5) / width - 0.5) * 360    # 0 in the middle, 180 behind
    return lon < 90 - margin_deg if dead == "rear" else lon > 90 + margin_deg


def scan(paths, jobs: int = 2) -> dict[str, str]:
    def one(p):
        img = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if img is None:
            raise SystemExit(f"cannot read {p}")
        return p.stem, dead_lens(img)
    with ThreadPoolExecutor(jobs) as pool:
        return {k: v for k, v in pool.map(one, paths) if v}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args(argv)
    cv2.setNumThreads(1)
    paths = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        sys.exit(f"no photos in {args.frames}")
    found = scan(paths, args.jobs)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(found, indent=0) + "\n")
    tmp.replace(args.out)
    print(f"{len(found)} of {len(paths)} photos have a dead lens")


if __name__ == "__main__":
    main()
