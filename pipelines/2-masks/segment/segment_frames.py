#!/usr/bin/env python3
"""Semantic labels for equirectangular frames (Mapillary Vistas classes).

Each ERP frame is cut into pinhole views around the camera, pitched down, every view is labelled with
Mask2Former trained on Mapillary Vistas, and the labels are mapped back to a reduced ERP grid.
Where views overlap, the view whose centre is closest to the ray wins. Output per frame:
`<out>/<stem>.png`, uint8 Vistas class id (255 = not covered), plus a colour preview of the first
frames, `labels.json` with the class names and `segment.json` with the settings. A stopped run resumes;
a folder labelled with other settings is refused.

    pipelines/2-masks/segment/.venv/bin/python pipelines/2-masks/segment/segment_frames.py FRAMES_DIR OUT_DIR --limit 5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anonymise"))
import anonymise_frames as af  # noqa: E402

MODEL = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
# `baseline` is what this script did before segment.json existed.
PRESETS = {
    "baseline": dict(yaws=[i * 45.0 for i in range(8)], pitch=35.0, fov=90.0, view=768, net_size=384, label_size=768,
                     dtype="fp32", batch=1),
    # Five views at 30 deg cover +12 to -71 deg (baseline: +9 to -79); the helmet mask hides what is below.
    # Wider or fewer views label vehicles and markings worse. A smaller label_size saves nothing and frays thin lines.
    "fast": dict(yaws=[i * 72.0 for i in range(5)], pitch=30.0, fov=90.0, view=768, net_size=384, label_size=768,
                 dtype="fp16", batch=5),
}
DEFAULT_PRESET = "fast"


def build_views(width: int, height: int, yaws, pitch: float, fov: float, view: int):
    """Per view: pixel maps to cut it from the ERP, rotation and focal length."""
    af.VIEW, af.FOV = view, fov
    return [af.view_maps(width, height, yaw, pitch) for yaw in yaws]


def erp_lookup(views, view: int, erp_width: int):
    """For every cell of the reduced ERP: the best view (-1 = not covered) and where it lands in it (px)."""
    ew, eh = erp_width, erp_width // 2
    best = np.full((eh, ew), -1, np.int16)
    bz = np.full((eh, ew), -np.inf, np.float32)
    bu = np.zeros((eh, ew), np.float32)
    bv = np.zeros((eh, ew), np.float32)
    xs, ys = np.meshgrid(np.arange(ew) + 0.5, np.arange(eh) + 0.5)
    lon, lat = (xs / ew - 0.5) * 2 * math.pi, (ys / eh - 0.5) * math.pi
    d = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    for k, (_, _, rot, f) in enumerate(views):
        v = d @ rot
        z = v[..., 2]
        u = f * v[..., 0] / np.maximum(z, 1e-3) + view / 2
        w = f * v[..., 1] / np.maximum(z, 1e-3) + view / 2
        ok = (z > 1e-3) & (u >= 0) & (u < view) & (w >= 0) & (w < view) & (z > bz)
        best[ok], bz[ok], bu[ok], bv[ok] = k, z[ok], u[ok], w[ok]
    return best, bu, bv


def to_erp(labels: np.ndarray, lookup, view: int) -> np.ndarray:
    """View labels (n, L, L) back to the reduced ERP; 255 where no view looks."""
    best, bu, bv = lookup
    size = labels.shape[-1]
    ui = (bu * size / view).astype(np.int32).clip(0, size - 1)
    vi = (bv * size / view).astype(np.int32).clip(0, size - 1)
    out = np.full(best.shape, 255, np.uint8)
    cov = best >= 0
    out[cov] = labels[best[cov], vi[cov], ui[cov]]
    return out


class Segmenter:
    """Mask2Former on pinhole views. Same steps as the Hugging Face image processor (antialiased bilinear
    resize, normalisation, semantic post-processing), but in batches and on the GPU."""

    def __init__(self, model: str, device: str, dtype: str, net_size: int, label_size: int, batch: int):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.torch, self.device, self.batch = torch, device, batch
        self.net_size, self.label_size = net_size, label_size
        self.dtype = torch.float16 if dtype == "fp16" else torch.float32
        proc = AutoImageProcessor.from_pretrained(model, use_fast=False)
        self.net = Mask2FormerForUniversalSegmentation.from_pretrained(model).to(device, self.dtype).eval()
        self.mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
        self.names = {int(k): v for k, v in self.net.config.id2label.items()}

    def scores(self, crops: np.ndarray):
        """BGR uint8 views (n, V, V, 3) -> class scores (n, classes, label_size, label_size) on the device."""
        torch, F = self.torch, self.torch.nn.functional
        x = torch.from_numpy(crops).to(self.device).permute(0, 3, 1, 2).flip(1).float()
        if x.shape[-1] != self.net_size:
            x = F.interpolate(x, size=(self.net_size,) * 2, mode="bilinear", antialias=True, align_corners=False)
        out = self.net(pixel_values=((x / 255 - self.mean) / self.std).to(self.dtype))
        cls = out.class_queries_logits.softmax(-1)[..., :-1]
        masks = F.interpolate(out.masks_queries_logits, size=(self.net_size,) * 2, mode="bilinear", align_corners=False)
        seg = torch.einsum("bqc,bqhw->bchw", cls, masks.sigmoid())
        if self.label_size != self.net_size:
            seg = F.interpolate(seg, size=(self.label_size,) * 2, mode="bilinear", align_corners=False)
        return seg

    def __call__(self, crops: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            parts = [self.scores(crops[i : i + self.batch]).argmax(1).to(self.torch.uint8).cpu().numpy()
                     for i in range(0, len(crops), self.batch)]
        return np.concatenate(parts)


def cut_views(path: Path, views, shape: tuple[int, int]):
    """Decode one frame and cut its views: (ERP, stacked BGR views)."""
    erp = cv2.imread(str(path))
    if erp is None:
        raise SystemExit(f"cannot read {path}")
    if erp.shape[:2] != shape:
        raise SystemExit(f"{path} is {erp.shape[1]} x {erp.shape[0]}, the first frame is {shape[1]} x {shape[0]}")
    return erp, np.stack([cv2.remap(erp, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for mx, my, _, _ in views])


def prefetch(items, load, ahead: int = 1):
    """Yield (item, load(item)) in order, with the next `ahead` items loading in a background thread."""
    items = list(items)
    with ThreadPoolExecutor(1) as pool:
        jobs = []
        for k, item in enumerate(items):
            while len(jobs) <= ahead and k + len(jobs) < len(items):
                jobs.append(pool.submit(load, items[k + len(jobs)]))
            yield item, jobs.pop(0).result()


def select_frames(frames_dir: Path, names, names_file: Path | None, limit: int) -> list[Path]:
    frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"})
    if names:
        frames = [p for p in frames if p.name in set(names)]
    if names_file:
        wanted = {ln.strip() for ln in names_file.read_text().splitlines() if ln.strip()}
        missing = wanted - {p.name for p in frames}
        if missing:
            raise SystemExit(f"{len(missing)} names of {names_file} are not in {frames_dir}, e.g. {sorted(missing)[0]}")
        frames = [p for p in frames if p.name in wanted]
    return frames[:limit] if limit else frames


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def claim_folder(out: Path, settings: dict) -> None:
    """Write segment.json, or stop if the folder holds labels made with other settings."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "segment.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: (old.get(k), settings.get(k)) for k in old.keys() | settings.keys() if old.get(k) != settings.get(k)}
        if diff:
            changes = ", ".join(f"{k}: {a} -> {b}" for k, (a, b) in sorted(diff.items()))
            raise SystemExit(f"{out} was labelled with other settings ({changes}). Use the same settings or another folder.")
        return
    # Folders from before segment.json: only the baseline pipeline can have made them.
    pipeline = ("view", "net_size", "label_size", "dtype")
    if any(settings[k] != PRESETS["baseline"][k] for k in pipeline) and any(
        not p.name.endswith(".tmp.png") for p in out.glob("*.png")
    ):
        raise SystemExit(f"{out} holds labels without segment.json (made by an older version). "
                         "Resume with --preset baseline or use another folder.")
    write_atomic(path, json.dumps(settings, indent=1))


def best_device() -> str | None:
    try:
        import torch
    except ModuleNotFoundError:  # the tests run without it; Segmenter needs it and says so
        return None
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--preset", choices=list(PRESETS), default=DEFAULT_PRESET,
                    help="defaults of the options below; baseline = the settings used until December 2026")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--view", type=int, help="size of the pinhole view cut from the frame, px")
    ap.add_argument("--net-size", type=int, help="the view is scaled to this size for the network, px")
    ap.add_argument("--label-size", type=int, help="size at which the winning class is picked per view, px")
    ap.add_argument("--fov", type=float)
    ap.add_argument("--yaws", type=float, nargs="+")
    ap.add_argument("--pitch", type=float, help="view pitch, positive = down")
    ap.add_argument("--dtype", choices=["fp16", "fp32"])
    ap.add_argument("--batch", type=int, help="views per network call")
    ap.add_argument("--erp-width", type=int, default=2048, help="width of the written label ERP")
    ap.add_argument("--names", nargs="*", help="only these frame file names")
    ap.add_argument("--names-file", type=Path, help="only the frame file names in this file, one per line")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", help="mps, cuda or cpu (default: the first one that is available)")
    args = ap.parse_args(argv)
    if args.device is None:
        args.device = best_device()
    if args.device == "cpu":  # half precision is slower than full precision there, and a batch only takes more memory
        args.dtype, args.batch = args.dtype or "fp32", args.batch or 1
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main() -> int:
    args = parse_args()
    frames = select_frames(args.frames, args.names, args.names_file, args.limit)
    keys = ("model", "view", "net_size", "label_size", "fov", "yaws", "pitch", "dtype", "erp_width")
    claim_folder(args.out, {k: getattr(args, k) for k in keys})
    # resume after a stop: labels are written atomically, so an existing file is complete
    todo = [p for p in frames if not (args.out / f"{p.stem}.png").exists()]
    if not todo:
        print(json.dumps({"frames": len(frames), "to_do": 0}), flush=True)
        return 0

    seg = Segmenter(args.model, args.device, args.dtype, args.net_size, args.label_size, args.batch)
    write_atomic(args.out / "labels.json", json.dumps(seg.names, indent=1))
    shape = cv2.imread(str(todo[0])).shape[:2]
    views = build_views(shape[1], shape[0], args.yaws, args.pitch, args.fov, args.view)
    lookup = erp_lookup(views, args.view, args.erp_width)
    palette = np.random.default_rng(0).integers(0, 255, (256, 3), dtype=np.uint8)
    t0 = time.time()
    for n, (path, (erp, crops)) in enumerate(prefetch(todo, lambda p: cut_views(p, views, shape))):
        lab = to_erp(seg(crops), lookup, args.view)
        tmp = args.out / f"{path.stem}.tmp.png"
        if not cv2.imwrite(str(tmp), lab):  # e.g. disk full: never move a broken label into place
            raise SystemExit(f"could not write {tmp}")
        tmp.replace(args.out / f"{path.stem}.png")
        if n < 3:
            small = cv2.resize(erp, lab.shape[::-1], interpolation=cv2.INTER_AREA)
            prev = cv2.addWeighted(small, 0.45, palette[lab][..., ::-1], 0.55, 0)
            cv2.imwrite(str(args.out / f"{path.stem}.preview.jpg"), prev, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(json.dumps({"frame": path.name, "n": n + 1, "of": len(todo), "s_per_frame": round((time.time() - t0) / (n + 1), 2)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
