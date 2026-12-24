"""Evaluation harness for automatic rig/helmet masks in ERP frames.

Methods
  M0*  existing PNG masks (evaluated only)
  M1a  texture stability, gradient-vector coherence R
  M1b  texture stability, local NCC against temporal median
  M1c  texture stability, mean of R and NCC            (main candidate)
  M2   M1c + colour-instability evidence on untextured pixels (hybrid)

Convention: PNG, 255 = keep, 0 = masked.  Work resolution = frame / 4
(JPEG DCT-scaled decode).  Run with
  streetlevel-ortho/pipelines/splat/.venv/bin/python   (has cv2 + scipy + numpy + PIL)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "helmet-mask"))
try:  # colour-stability score of the existing tool (used by M2)
    from helmet_mask.core import compute_pixel_variability
except Exception:  # pragma: no cover
    compute_pixel_variability = None

cv2.setNumThreads(2)

SCENES = {
    "elsass": dict(
        dir=WORKSPACE / "data/2026-10-23-elsass-max2/scene-messstelle",
        masks={"M0_hand": "colmap/helmet_mask.png", "M0_auto": "colmap/helmet_mask.auto.png"},
        roi_mask="M0_hand",
    ),
    "atelier": dict(
        dir=WORKSPACE / "data/2026-03-19-atelier",
        masks={"M0": "colmap/helmet_mask.png"},
        roi_mask="M0",
    ),
    "bruecke": dict(
        dir=WORKSPACE / "data/2026-03-20-bruecke",
        masks={"M0": "colmap/helmet_mask.png"},
        roi_mask="M0",
    ),
}

REDUCE = cv2.IMREAD_REDUCED_COLOR_4  # work res = full / 4


# ----------------------------------------------------------------- IO helpers
def frame_paths(scene_dir: Path) -> list[Path]:
    fs = sorted(p for p in (scene_dir / "frames").iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    return fs


def read_work(path: Path, color: bool = False) -> np.ndarray:
    im = cv2.imread(str(path), REDUCE)
    if im is None:
        raise IOError(path)
    if color:
        return im
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def read_mask(path: Path) -> np.ndarray:
    """Return bool array, True = masked (black)."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return m < 128


def sample_indices(n_total: int, n: int) -> np.ndarray:
    n = min(n, n_total)
    return np.unique(np.round(np.linspace(0, n_total - 1, n)).astype(int))


def mask_boundary(masked: np.ndarray) -> np.ndarray:
    """Per column: first row of the masked run that touches the bottom border (H if none)."""
    h, w = masked.shape
    # run length from bottom
    rev = masked[::-1]
    run = np.where(rev.all(axis=0), h, np.argmin(rev, axis=0))
    return (h - run).astype(np.int32)


def boundary_to_mask(boundary: np.ndarray, h: int) -> np.ndarray:
    rows = np.arange(h)[:, None]
    return rows >= boundary[None, :]


def wrap_median(v: np.ndarray, k: int) -> np.ndarray:
    from scipy.ndimage import median_filter

    return median_filter(v, size=k, mode="wrap")


def wrap_gauss(v: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(v.astype(np.float64), sigma, mode="wrap")


def wrap_rollmin(v: np.ndarray, k: int) -> np.ndarray:
    from scipy.ndimage import minimum_filter1d

    return minimum_filter1d(v, size=k, mode="wrap")


# ------------------------------------------------------------ shift measurement
def _grad_mag(g: np.ndarray) -> np.ndarray:
    gf = cv2.GaussianBlur(g.astype(np.float32) / 255.0, (0, 0), 1.0)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return cv2.magnitude(gx, gy)


def _subpix(c: np.ndarray, iy: int, ix: int) -> tuple[float, float]:
    def p(a, b, cc):
        d = a - 2 * b + cc
        return 0.0 if abs(d) < 1e-9 else 0.5 * (a - cc) / d

    dy = p(c[iy - 1, ix], c[iy, ix], c[iy + 1, ix]) if 0 < iy < c.shape[0] - 1 else 0.0
    dx = p(c[iy, ix - 1], c[iy, ix], c[iy, ix + 1]) if 0 < ix < c.shape[1] - 1 else 0.0
    return dy, dx


def match_sectors(gm_frame, gm_ref, top_rows, nsec=8, search=12, below=0):
    """Per-sector (dy, dx, score) of frame relative to ref; ROI = rows from sector top-12 to bottom."""
    h, w = gm_ref.shape
    out = []
    edges = np.linspace(0, w, nsec + 1).astype(int)
    for k in range(nsec):
        c0, c1 = edges[k], edges[k + 1]
        top = int(np.median(top_rows[c0:c1]))
        r0 = max(search, top - 12)
        r1 = h - search - 1 - below
        if r1 - r0 < 30:
            out.append((np.nan, np.nan, 0.0))
            continue
        tpl = gm_ref[r0:r1, c0:c1]
        cols = np.arange(c0 - search, c1 + search) % w
        win = gm_frame[r0 - search : r1 + search][:, cols]
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
        sy, sx = _subpix(res, iy, ix)
        out.append((iy - search + sy, ix - search + sx, float(res[iy, ix])))
    return np.array(out)  # (nsec,3): dy,dx,score  (frame displaced by +dy,+dx vs ref)


def measure_helmet_shift(paths, sample_idx, roi_boundary, work_scale, nsec=8, search=12):
    """Phase 1: median ref of sample frames.  Phase 2: re-estimate ref after aligning, then all frames."""
    gray_s = np.stack([read_work(paths[i]) for i in sample_idx])
    ref = np.median(gray_s, axis=0).astype(np.uint8)
    gm_ref = _grad_mag(ref)
    # iteration: align sample frames by their global shift and rebuild ref
    for it in range(2):
        shifts = []
        for g in gray_s:
            s = match_sectors(_grad_mag(g), gm_ref, roi_boundary, nsec, search)
            shifts.append((np.nanmedian(s[:, 0]), np.nanmedian(s[:, 1])))
        warped = []
        for g, (dy, dx) in zip(gray_s, shifts):
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            warped.append(cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        ref = np.median(np.stack(warped), axis=0).astype(np.uint8)
        gm_ref = _grad_mag(ref)
    del gray_s
    rows = []
    for p in paths:
        g = read_work(p)
        rows.append(match_sectors(_grad_mag(g), gm_ref, roi_boundary, nsec, search))
    A = np.stack(rows)  # (F,nsec,3)
    gdy = np.nanmedian(A[:, :, 0], axis=1)
    gdx = np.nanmedian(A[:, :, 1], axis=1)
    score = np.nanmedian(A[:, :, 2], axis=1)
    sec_dy_range = np.nanmax(A[:, :, 0], axis=1) - np.nanmin(A[:, :, 0], axis=1)
    # remove per-frame global shift -> within-frame (roll-like) spread
    resid = A[:, :, 0] - gdy[:, None]
    s = work_scale  # work px -> full-res px

    def st(v):
        v = np.asarray(v, float)
        return dict(
            min=float(np.nanmin(v)), p05=float(np.nanpercentile(v, 5)), median=float(np.nanmedian(v)),
            p95=float(np.nanpercentile(v, 95)), max=float(np.nanmax(v)), std=float(np.nanstd(v)),
        )

    return dict(
        unit="full-resolution px (positive dy = helmet appears lower than in the aligned reference)",
        n_frames=len(paths), n_sectors=nsec, search_work_px=search,
        global_dy_full_px=st(gdy * s), global_dx_full_px=st(gdx * s),
        sector_dy_range_full_px=st(sec_dy_range * s),
        within_frame_sector_dy_resid_std_full_px=float(np.nanstd(resid) * s),
        match_score_median=st(score),
        frac_frames_abs_dy_gt_4px_full=float(np.mean(np.abs(gdy * s) > 4)),
        frac_frames_abs_dx_gt_4px_full=float(np.mean(np.abs(gdx * s) > 4)),
        frac_search_edge_hits=float(np.mean(np.abs(A[:, :, :2]) > search - 1.5)),
        per_frame_dy_full_px=[round(float(x), 2) for x in gdy * s],
        per_frame_dx_full_px=[round(float(x), 2) for x in gdx * s],
    )


# ------------------------------------------------------------------ evidence
def compute_evidence(gray_stack: np.ndarray, p: dict):
    """gray_stack: (N,H,W) uint8.  Returns dict of float maps."""
    n, h, w = gray_stack.shape
    sig = p["pre_sigma"]
    gx_sum = np.zeros((h, w), np.float32)
    gy_sum = np.zeros((h, w), np.float32)
    g_sum = np.zeros((h, w), np.float32)
    med = np.median(gray_stack, axis=0).astype(np.float32) / 255.0
    ncc_sum = np.zeros((h, w), np.float32)
    ncc_cnt = np.zeros((h, w), np.float32)
    s_n = p["ncc_sigma"]
    mu_m = cv2.GaussianBlur(med, (0, 0), s_n)
    var_m = cv2.GaussianBlur(med * med, (0, 0), s_n) - mu_m * mu_m
    for g in gray_stack:
        f = cv2.GaussianBlur(g.astype(np.float32) / 255.0, (0, 0), sig)
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        gx_sum += gx
        gy_sum += gy
        g_sum += cv2.magnitude(gx, gy)
        # local NCC with temporal median (frames differ from median, so also noise)
        f2 = g.astype(np.float32) / 255.0
        mu_i = cv2.GaussianBlur(f2, (0, 0), s_n)
        var_i = cv2.GaussianBlur(f2 * f2, (0, 0), s_n) - mu_i * mu_i
        cov = cv2.GaussianBlur(f2 * med, (0, 0), s_n) - mu_i * mu_m
        den = np.sqrt(np.maximum(var_i, 0) * np.maximum(var_m, 0)) + p["ncc_eps"]
        ncc = np.clip(cov / den, -1, 1)
        wt = np.minimum(np.sqrt(np.maximum(var_i, 0)) / p["ncc_sd"], 1.0)  # downweight flat patches
        ncc_sum += ncc * wt
        ncc_cnt += wt
    mgx, mgy, mg = gx_sum / n, gy_sum / n, g_sum / n
    R = cv2.magnitude(mgx, mgy) / (mg + 1e-4)
    sm = p["R_sigma"]
    Rs = cv2.GaussianBlur(R * mg, (0, 0), sm) / (cv2.GaussianBlur(mg, (0, 0), sm) + 1e-6)
    ncc_m = ncc_sum / (ncc_cnt + 1e-6)
    tex = cv2.GaussianBlur(mg, (0, 0), p["tex_sigma"]) > p["tex_thr"]
    return dict(R=Rs, ncc=ncc_m, mg=mg, tex=tex, median=med)


def colour_instability(color_stack: np.ndarray, top_row: int):
    """Absolute colour variability (existing tool's MAD + chroma), computed in row chunks. Returns (mad_rgb, chroma)."""
    n, h, w, _ = color_stack.shape
    mad = np.zeros((h, w), np.float32)
    chroma = np.zeros((h, w), np.float32)
    rgb = color_stack[..., ::-1]
    for r0 in range(top_row, h, 48):
        r1 = min(h, r0 + 48)
        a, b = compute_pixel_variability(rgb[:, r0:r1].astype(np.float32))
        mad[r0:r1], chroma[r0:r1] = a, b
    return mad, chroma


# ---------------------------------------------------------- region derivation
def derive_boundary(score, tex, p):
    """Per-column boundary from signed votes: +1 static-textured, -lam moving-textured, 0 unknown.

    r* = lowest row maximising cumulative vote sum from the bottom up (so untextured stretches are
    never claimed unless bounded by static texture below them -> holes filled, uniform world not).
    """
    h, w = score.shape
    top = int(p["region_top_frac"] * h)
    bot = h - int(p["bottom_ignore_frac"] * h)
    v = np.zeros((h, w), np.float32)
    v[tex & (score >= p["thr_static"])] = 1.0
    v[tex & (score <= p["thr_moving"])] = -p["lam"]
    v[:top] = 0
    # unknown-bottom rows (nadir) count as rig by construction: start the sum at the bottom
    from scipy.ndimage import uniform_filter1d

    vs = uniform_filter1d(v, size=p["vote_win"], axis=1, mode="wrap")
    csum = np.cumsum(vs[::-1], axis=0)[::-1]  # c[r] = sum_{y>=r} vs[y]
    csum[:top] = -1e9
    best = csum.max(axis=0)
    ok = csum >= (best - p["tie_tol"])[None, :]
    rows = np.arange(h)[:, None]
    # lowest row (largest index) among near-ties
    r_star = np.where(ok, rows, -1).max(axis=0)
    r_star = np.where(best <= p["min_evidence"], h, r_star)  # no static evidence in this column
    return r_star.astype(np.float64), vs


def regularise(r_star, h, p, buffer_px=None):
    """Wrapped median -> hug-min -> gaussian -> buffer; unfilled columns interpolated from neighbours."""
    r = r_star.copy()
    bad = r >= h
    if bad.all():
        return np.full_like(r, h)
    if bad.any():
        idx = np.arange(len(r))
        r[bad] = np.interp(idx[bad], idx[~bad], r[~bad], period=len(r))
    r = wrap_median(r, p["med_win"])
    k = int(p["close_frac"] * len(r))
    if k > 1:  # morphological closing of the mask == bridge boundary notches narrower than k columns
        from scipy.ndimage import maximum_filter1d

        r = maximum_filter1d(wrap_rollmin(r, k), size=k, mode="wrap")
    r = wrap_rollmin(r, p["min_win"])
    r = wrap_gauss(r, p["smooth_sigma"])
    r = r - (p["buffer_px"] if buffer_px is None else buffer_px)
    return np.clip(r, int(p["region_top_frac"] * h), h)


DEFAULT = dict(
    n_frames=40, pre_sigma=1.0, ncc_sigma=3.0, ncc_eps=1e-4, ncc_sd=0.01, R_sigma=3.0, tex_sigma=2.0, tex_thr=0.012,
    region_top_frac=0.45, bottom_ignore_frac=0.0, thr_static=0.6, thr_moving=0.35, lam=1.0, vote_win=15,
    tie_tol=1.0, min_evidence=3.0, med_win=41, close_frac=0.18, min_win=15, smooth_sigma=6.0, buffer_px=6,
    colour_mad_thr=50.0, colour_chroma_thr=9.0, ext_open=2, ext_min_area=40, ext_enclosure=0.4,
)


def run_methods(scene, paths, sample_idx, work_shape, params, methods):
    h, w = work_shape
    gray = np.stack([read_work(paths[i]) for i in sample_idx])
    out = {}
    t0 = time.time()
    ev = compute_evidence(gray, params)
    t_ev = time.time() - t0
    del gray
    scores = {
        "M1a": ev["R"],
        "M1b": ev["ncc"],
        "M1c": 0.5 * (ev["R"] + ev["ncc"]),
    }
    for name in methods:
        if name == "M2":
            continue
        t1 = time.time()
        r_star, _ = derive_boundary(scores[name], ev["tex"], params)
        b = regularise(r_star, h, params)
        out[name] = dict(boundary=b, runtime_s=t_ev + time.time() - t1, raw=r_star)
    if "M2" in methods:
        t1 = time.time()
        col = np.stack([read_work(paths[i], color=True) for i in sample_idx])
        top = int(params["region_top_frac"] * h)
        mad, chroma = colour_instability(col, top)
        del col
        r_star, _ = derive_boundary(scores["M1c"], ev["tex"], params)
        b0 = regularise(r_star, h, params, buffer_px=0)
        base = boundary_to_mask(np.round(b0).astype(int), h)
        static = ev["tex"] & (scores["M1c"] >= params["thr_static"])
        moving = ev["tex"] & (scores["M1c"] <= params["thr_moving"])
        stable_col = (mad < params["colour_mad_thr"]) & (chroma < params["colour_chroma_thr"])
        ext, n_added = enclosed_stable_extension(base, static, moving, stable_col, top, params)
        r2 = mask_boundary(ext).astype(np.float64)
        r2[r2 >= h] = h
        b = regularise(r2, h, params)
        out["M2"] = dict(boundary=b, runtime_s=t_ev + time.time() - t1, raw=r2,
                         extra=dict(components_added=int(n_added), colour_stable_frac=float(stable_col[top:].mean())))
    return out, ev, scores



def enclosed_stable_extension(base, static, moving, stable_col, top, p):
    """Add colour-stable, non-moving blobs above the M1 mask when their outline is (mostly) static-edge or mask.

    Uniform world areas that merely stay colour-stable (grey path) have an outline made of moving texture,
    so they are not added; black helmet parts / straps with static silhouette are.
    """
    from scipy import ndimage as ndi

    h, w = base.shape
    cand = stable_col & ~moving & ~base
    cand[:top] = False
    cand = ndi.binary_opening(cand, iterations=p["ext_open"])
    lab, n = ndi.label(cand)
    support = static | base
    keep = np.zeros(n + 1, bool)
    struct = np.ones((3, 3), bool)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        r0, r1 = max(0, sl[0].start - 5), min(h, sl[0].stop + 5)
        c0, c1 = max(0, sl[1].start - 5), min(w, sl[1].stop + 5)
        comp = lab[r0:r1, c0:c1] == i
        if comp.sum() < p["ext_min_area"]:
            continue
        ring = ndi.binary_dilation(comp, struct, iterations=3) & ~comp
        rn = ring.sum()
        if rn == 0:
            continue
        touches_base = (ring & base[r0:r1, c0:c1]).any()
        frac = (ring & support[r0:r1, c0:c1]).sum() / rn
        if touches_base and frac >= p["ext_enclosure"]:
            keep[i] = True
    return base | keep[lab], int(keep.sum())

# -------------------------------------------------------------------- outputs
def boundary_stats(b, h):
    f = np.asarray(b, float) / h
    return dict(min=float(f.min()), median=float(np.median(f)), max=float(f.max()))


def upscale_mask(masked_work: np.ndarray, full_shape):
    m = masked_work.astype(np.uint8)
    return cv2.resize(m, (full_shape[1], full_shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def write_mask_png(masked_full: np.ndarray, path: Path):
    cv2.imwrite(str(path), np.where(masked_full, 0, 255).astype(np.uint8))


def write_overlay(masked_full, paths, out_path, width=2000, crop_top=0.45):
    tiles = []
    H, W = masked_full.shape
    for i in (0, len(paths) // 2, len(paths) - 1):
        im = cv2.imread(str(paths[i]), cv2.IMREAD_REDUCED_COLOR_2)
        h, w = im.shape[:2]
        scale = width / w
        im = cv2.resize(im, (width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        m = cv2.resize(masked_full.astype(np.uint8), (width, im.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        tint = im.copy()
        tint[m] = (0.45 * tint[m] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        b = mask_boundary(m)
        xs = np.arange(width)
        pts = np.stack([xs, np.minimum(b, im.shape[0] - 1)], 1).astype(np.int32)
        cv2.polylines(tint, [pts], False, (0, 255, 255), 2)
        r0 = int(crop_top * im.shape[0])
        tiles.append(tint[r0:])
        cv2.putText(tiles[-1], paths[i].name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(str(out_path), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


def evidence_diagnostics(ev, scores, masked_work, params):
    """Self-consistency numbers: moving texture inside mask, static texture directly above mask."""
    h, w = masked_work.shape
    top = int(params["region_top_frac"] * h)
    tex = ev["tex"]
    S = scores["M1c"]
    mov = tex & (S <= params["thr_moving"])
    sta = tex & (S >= params["thr_static"])
    inside = masked_work.copy()
    inside[:top] = False
    above = ~masked_work
    above[:top] = False
    b = mask_boundary(masked_work)
    rows = np.arange(h)[:, None]
    band = (rows < b[None, :]) & (rows >= (b[None, :] - 40))  # 40 work px above boundary
    band &= rows >= top
    return dict(
        moving_texture_frac_inside_mask=float(mov[inside].sum() / max(1, (tex & inside).sum())),
        static_texture_frac_above_mask=float(sta[above].sum() / max(1, (tex & above).sum())),
        static_texture_frac_40px_band_above=float(sta[band].sum() / max(1, (tex & band).sum())),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=list(SCENES))
    ap.add_argument("--stage", default="all", choices=["shift", "masks", "all"])
    ap.add_argument("--methods", default="M1a,M1b,M1c,M2")
    ap.add_argument("--param", action="append", default=[], help="key=value override")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    cfg = SCENES[a.scene]
    sd = cfg["dir"]
    out_dir = sd / "mask-eval"
    out_dir.mkdir(exist_ok=True)
    paths = frame_paths(sd)
    params = dict(DEFAULT)
    for kv in a.param:
        k, v = kv.split("=")
        params[k] = type(DEFAULT[k])(v)
    probe = cv2.imread(str(paths[0]), cv2.IMREAD_REDUCED_COLOR_4)
    wh, ww = probe.shape[:2]
    full = cv2.imread(str(paths[0]), cv2.IMREAD_REDUCED_COLOR_2).shape[:2]
    full = (full[0] * 2, full[1] * 2)
    scale = full[1] / ww
    sample_idx = sample_indices(len(paths), params["n_frames"])
    mpath = out_dir / f"metrics{a.out_suffix}.json"
    metrics = json.load(open(mpath)) if mpath.exists() else {}
    metrics.update(scene=a.scene, n_frames_total=len(paths), frame_size_full=list(full), work_size=[wh, ww],
                   sample_indices=sample_idx.tolist())
    metrics.setdefault("methods", {})

    # --- M0
    m0 = {}
    for name, rel in cfg["masks"].items():
        mm = read_mask(sd / rel)
        m0[name] = mm
        wm = cv2.resize(mm.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST).astype(bool)
        metrics["methods"][name] = dict(
            source=rel, masked_share=float(mm.mean()), top_boundary_row_frac=boundary_stats(mask_boundary(mm), full[0]),
            runtime_s=0.0, params={},
        )
        write_overlay(mm, paths, out_dir / f"{name}_overlay.jpg")
    roi_b = mask_boundary(cv2.resize(m0[cfg["roi_mask"]].astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST).astype(bool))

    m1c_boundary = None
    if a.stage in ("masks", "all"):
        methods = a.methods.split(",")
        m1c_boundary = None
        res, ev, scores = run_methods(a.scene, paths, sample_idx, (wh, ww), params, methods)
        ref_name = cfg["roi_mask"]
        for name, r in res.items():
            masked_w = boundary_to_mask(np.round(r["boundary"]).astype(int), wh)
            full_m = upscale_mask(masked_w, full)
            write_mask_png(full_m, out_dir / f"{name}.png")
            write_overlay(full_m, paths, out_dir / f"{name}_overlay.jpg")
            ref = m0[ref_name]
            inter = (full_m & ref).sum()
            union = (full_m | ref).sum()
            metrics["methods"][name] = dict(
                masked_share=float(full_m.mean()),
                top_boundary_row_frac=boundary_stats(mask_boundary(full_m), full[0]),
                runtime_s=round(r["runtime_s"], 2), params=params,
                iou_vs_ROI_reference=dict(reference=ref_name, iou=float(inter / max(1, union))),
                diagnostics=evidence_diagnostics(ev, scores, masked_w, params),
                **({"extra": r["extra"]} if "extra" in r else {}),
            )
            if name == "M1c":
                m1c_boundary = r["boundary"]
            print(name, "share=%.3f" % full_m.mean(), boundary_stats(mask_boundary(full_m), full[0]), "t=%.1fs" % r["runtime_s"])
        np.savez_compressed(out_dir / "evidence_work.npz", R=ev["R"].astype(np.float16), ncc=ev["ncc"].astype(np.float16), mg=ev["mg"].astype(np.float16))
        json.dump(metrics, open(mpath, "w"), indent=1)

    if a.stage in ("shift", "all"):
        t = time.time()
        roi_src = cfg["roi_mask"]
        if m1c_boundary is not None:
            roi_b, roi_src = np.round(m1c_boundary).astype(int), "M1c"
        sh = measure_helmet_shift(paths, sample_idx, roi_b, scale)
        sh["runtime_s"] = time.time() - t
        sh["roi"] = f"rows from {roi_src} top boundary - 12 work px to bottom, 8 horizontal sectors, gradient-magnitude template match vs temporal-median reference"
        metrics["helmet_shift"] = sh
        print(json.dumps({k: v for k, v in sh.items() if not k.startswith("per_frame")}, indent=1))
        json.dump(metrics, open(mpath, "w"), indent=1)



if __name__ == "__main__":
    main()
